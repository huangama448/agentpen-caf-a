"""7.3 节 步骤二：方向提问 + 隐藏状态 + 首词概率 P0（全部标题，一次前向，不生成）。

提示词 = A.2（不思考模板）+ 预填 "Direction:" / "方向："；
在最后一个输入 token 处取：
  1) 层 {N//2, 3N//4, N-2} 的隐藏状态（float16）
  2) 下一个 token 在 涨/跌/不确定 候选首 token 上的概率，归一化 → P0
输出（artifacts/{M}/llm/{tag}/）：
  hidden_L{l}.npy   形状 (标题数, 隐藏维度)，行顺序 = headlines.parquet 行顺序
  hidden_index.parquet   hid, row
  p0.parquet        hid, p0_up, p0_down, p0_unc, p_mass（三个候选在全词表上的原始概率之和，太小说明模型想说别的）
支持断点续跑（done.npy 记录已完成行）。

python llm/forward_hidden.py --market US --fwd-batch 16
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.common import (DEFAULT_MODEL, SEED, CostLog, dtype_kw, handoff, lang_of, llm_dir, load_headlines, maybe_limit,  # noqa: E402
                        pick_device, set_seed, stable_hash)
from llm.prompts import DIR_PREFIX, DIR_USER, DIRS  # noqa: E402
from llm.tokenizer_check import candidate_ids  # noqa: E402


def open_arrays(out: Path, n: int, layers: list[int], dim: int, fresh: bool):
    mode = "w+" if fresh else "r+"
    H = {l: np.lib.format.open_memmap(out / f"hidden_L{l}.npy", mode=mode, dtype=np.float16, shape=(n, dim))
         for l in layers}
    P = np.lib.format.open_memmap(out / "p0_raw.npy", mode=mode, dtype=np.float32, shape=(n, 4))
    done = np.lib.format.open_memmap(out / "done.npy", mode=mode, dtype=np.bool_, shape=(n,))
    if fresh:
        done[:] = False
    return H, P, done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", required=True)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--backend", default="hf", choices=["hf", "dummy"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--fwd-batch", type=int, default=16, help="显存不足时降到 8（第 14 节）")
    ap.add_argument("--layers", default="auto", help="auto = N//2,3N//4,N-2；或逗号分隔层号")
    a = ap.parse_args()
    set_seed(SEED)
    lang = lang_of(a.market)
    out = llm_dir(a.market, a.tag)

    df = maybe_limit(load_headlines(a.market), a.limit)
    n = len(df)
    users = [DIR_USER[lang].format(company=r.company, ticker=r.ticker, title=r.text) for r in df.itertuples()]

    if a.backend == "dummy":
        N, dim, tok, model = 8, 64, None, None
    else:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        cfg = AutoConfig.from_pretrained(a.model)
        N, dim = cfg.num_hidden_layers, cfg.hidden_size
        tok = AutoTokenizer.from_pretrained(a.model)
        tok.padding_side = "left"
        dev = pick_device()
        model = AutoModelForCausalLM.from_pretrained(
            a.model, **dtype_kw(torch.float32 if dev == "cpu" else torch.bfloat16)).to(dev).eval()
    layers = sorted({N // 2, 3 * N // 4, N - 2}) if a.layers == "auto" else [int(x) for x in a.layers.split(",")]

    meta_p = out / "hidden_meta.json"
    meta = dict(model=a.model, n=n, layers=layers, dim=dim, num_hidden_layers=N, hids_hash=stable_hash("".join(df.hid)))
    fresh = not meta_p.exists() or json.loads(meta_p.read_text()) != meta
    meta_p.write_text(json.dumps(meta))
    H, P, done = open_arrays(out, n, layers, dim, fresh)
    pd.DataFrame({"hid": df["hid"], "row": np.arange(n)}).to_parquet(out / "hidden_index.parquet", index=False)

    if a.backend != "dummy":
        prompts = [tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False) + DIR_PREFIX[lang]
                   for u in users]
        cids = candidate_ids(tok, prompts[0], lang)
        flat = [i for d in DIRS for i in cids[d]]
        assert len(flat) == len(set(flat)), f"候选首 token 有重复 {cids}，先跑 tokenizer_check.py"
        lens = np.array([len(p) for p in prompts])
        order = [i for i in np.argsort(-lens) if not done[i]]  # 按长度分批，减少填充
    else:
        order = [i for i in range(n) if not done[i]]
    print(f"[{a.market}] 标题 {n}，层 {layers}，待前向 {len(order)}")

    with CostLog(a.market, "forward", a.tag, model=a.model, backend=a.backend, layers=layers) as cl:
        for s in range(0, len(order), a.fwd_batch):
            idx = order[s:s + a.fwd_batch]
            if a.backend == "dummy":
                rng = np.random.default_rng(SEED + s)
                for l in layers:
                    H[l][idx] = rng.standard_normal((len(idx), dim)).astype(np.float16)
                p = rng.dirichlet([2, 2, 1], size=len(idx))
                P[idx] = np.c_[p, np.full(len(idx), 0.9)]
                cl.add(len(idx), 60 * len(idx), 0, len(idx))
            else:
                enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                          add_special_tokens=False).to(model.device)
                with torch.no_grad():
                    o = model(**enc, output_hidden_states=True, use_cache=False)
                for l in layers:  # hidden_states[0] 是词嵌入，hidden_states[l] 是第 l 层输出
                    H[l][idx] = o.hidden_states[l][:, -1, :].float().cpu().numpy().astype(np.float16)
                prob = torch.softmax(o.logits[:, -1, :].float(), dim=-1)
                mass = torch.stack([prob[:, cids[d]].sum(1) for d in DIRS], 1)
                tot = mass.sum(1, keepdim=True)
                P[idx] = torch.cat([mass / tot.clamp_min(1e-12), tot], 1).cpu().numpy()
                cl.add(len(idx), int(enc["attention_mask"].sum()), 0, len(idx))
            done[idx] = True
            if (s // a.fwd_batch) % 200 == 0:
                for l in layers:
                    H[l].flush()
                P.flush(); done.flush()
                print(f"  {s + len(idx)}/{len(order)}", flush=True)
        if a.backend != "dummy" and torch.cuda.is_available():
            cl.extra["peak_mem_gb_torch"] = torch.cuda.max_memory_allocated() / 2**30

    for l in layers:
        H[l].flush()
    P.flush(); done.flush()
    assert done.all(), "还有未完成的行，重新运行即可续跑"
    p0 = pd.DataFrame({"hid": df["hid"], "p0_up": P[:, 0], "p0_down": P[:, 1], "p0_unc": P[:, 2], "p_mass": P[:, 3]})
    p0.to_parquet(out / "p0.parquet", index=False)
    handoff(p0[["hid", "p0_up", "p0_down", "p0_unc"]], a.market, "p0", a.tag, a.limit)
    s = p0[["p0_up", "p0_down", "p0_unc"]].sum(1)
    print(f"P0 行和 ∈ [{s.min():.4f}, {s.max():.4f}]；候选概率质量中位数 {p0.p_mass.median():.3f}")
    print(p0[["p0_up", "p0_down", "p0_unc"]].describe().round(3).to_string())


if __name__ == "__main__":
    main()
