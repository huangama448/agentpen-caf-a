"""7.4 节 步骤三（计算部分）：语义聚类 → SE_P、SE_Q、D、标签熵；并生成人工质检表。

聚类规则：
  1. 方向不同 → 一定不同簇；
  2. 方向相同 → 理由语义等价才同簇（理由为空无法判断蕴含：同方向的空理由答案单独归入一个"缺理由"簇，不与有理由的答案合并）
       英文：microsoft/deberta-large-mnli 三分类，采用 Farquhar 等（2024）公开代码的默认非严格判据：
             两个方向都不是"矛盾"，且不是两个方向都"中性"（即至少一个方向蕴含）。
             v1 用的严格双向蕴含会把只多一个细节的同义句拆开，US 人工质检合理率仅 15%（docs/se_quality_check_US_v1.md），故改用此判据。
       中文：Qwen3 当裁判（不思考、贪心），"这两个理由是否表达同一原因？只回答是或否"，正反顺序各问一次，都答"是"才算；
  3. 贪心：按顺序放入第一个与其代表（簇内第一条）双向蕴含的簇，否则新建簇。
度量：
  P / Q = 不思考 / 思考答案的方向频率（各加 0.5 平滑）；D = JS(P, Q)（以 2 为底）
  P 或 Q 没有任何有效答案（全部未解析出方向）时 D 记为 NaN，探针训练时剔除该行（否则平滑后的均匀分布会让 D 虚高）
  SE = -Σ p(c) ln p(c)（自然对数，p(c) = 簇内答案比例）；SE_*_label = 只按方向的熵

输出：artifacts/{M}/llm/{tag}/labels.parquet；docs/se_quality_check_{M}.md
python complexity/semantic_entropy.py --market US            # 正式
python complexity/semantic_entropy.py --market US --handcrafted tests/se_handcrafted.json   # B-8 手工例子
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.common import (DEFAULT_MODEL, ROOT, SEED, Backend, CostLog, append_jsonl, chunks, lang_of,  # noqa: E402
                        llm_dir, load_headlines, pick_device, read_jsonl)
from llm.prompts import DIRS, JUDGE_ZH, parse_direction, parse_yes, split_think  # noqa: E402

NLI_EN = os.environ.get("CAF_NLI", "microsoft/deberta-large-mnli")  # 可设为本地路径


# ================================================================ 纯函数（tests/ 里有单元测试）
def norm_reason(r: str) -> str:
    return " ".join(r.strip().strip("。.!！").lower().split())


def cluster(answers: list[tuple[str, str]], equiv: Callable[[str, str], bool]) -> list[int]:
    """answers = [(方向, 理由)]，返回每条答案的簇编号。equiv(a, b) 判断两条理由是否双向蕴含。"""
    reps: list[tuple[str, str]] = []  # 每个簇的代表（第一条）
    ids = []
    for d, r in answers:
        k = None
        for j, (dj, rj) in enumerate(reps):
            if dj != d:
                continue  # 规则 1
            if norm_reason(r) == norm_reason(rj) or (r.strip() and rj.strip() and equiv(r, rj)):
                k = j  # 理由完全相同（两条都为空也算），或双向蕴含 → 同簇；一方为空一方非空 → 不同簇
                break
        if k is None:
            reps.append((d, r))
            k = len(reps) - 1
        ids.append(k)
    return ids


def entropy_from_ids(ids: list) -> float:
    if not ids:
        return float("nan")
    _, c = np.unique(np.asarray(ids, dtype=object).astype(str), return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log(p)).sum())


def dir_dist(dirs: list[str], smooth: float = 0.5) -> np.ndarray:
    c = np.array([sum(d == k for d in dirs) for k in DIRS], dtype=float) + smooth
    return c / c.sum()


def js_div(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen–Shannon 散度，以 2 为底，取值 [0, 1]。"""
    m = (p + q) / 2

    def kl(a, b):
        mask = a > 0
        return float((a[mask] * np.log2(a[mask] / b[mask])).sum())
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


# ================================================================ 蕴含判断（带缓存）
EN_LABELS = ("contradiction", "neutral", "entailment")


def equiv_rule(v_ab, v_ba) -> bool:
    """缓存值 → 是否同义。布尔（中文裁判 / dummy）：双向都为真；三分类字符串（英文 NLI）：非严格判据。"""
    if isinstance(v_ab, str):
        return "contradiction" not in (v_ab, v_ba) and (v_ab, v_ba) != ("neutral", "neutral")
    return bool(v_ab) and bool(v_ba)


class Entailer:
    """缓存 (a, b) 的判断：中文为裁判对 (a, b) 顺序是否答"是"（布尔）；英文为 NLI 三分类标签。equiv 见 equiv_rule。"""

    def __init__(self, lang: str, kind: str, cache: Path, model: str = DEFAULT_MODEL, batch: int = 64):
        self.lang, self.kind, self.cache_p, self.batch = lang, kind, cache, batch
        self.cache: dict = {r["k"]: r["v"] for r in read_jsonl(cache)}
        self.n_calls = self.in_tok = self.out_tok = 0
        self.model_name = NLI_EN if lang == "en" else model
        self._be = self._nli = None
        self._kind_model = kind

    @staticmethod
    def key(a, b):
        return a + "\t" + b

    def _load(self):
        if self.kind == "dummy" or self._be or self._nli:
            return
        if self.lang == "en":
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            dev = pick_device()
            self._tok = AutoTokenizer.from_pretrained(NLI_EN)
            self._nli = AutoModelForSequenceClassification.from_pretrained(NLI_EN).to(dev).eval()
            self._id2lab = {k: v.lower() for k, v in self._nli.config.id2label.items()}
            assert set(self._id2lab.values()) == set(EN_LABELS), self._id2lab
            self._torch, self._dev = torch, dev
        else:
            self._be = Backend(self.kind, self.model_name)

    def compute(self, pairs: list[tuple[str, str]]):
        todo = list({self.key(a, b): (a, b) for a, b in pairs if self.key(a, b) not in self.cache}.values())
        if not todo:
            return
        self._load()
        print(f"  蕴含判断：新增 {len(todo)} 个有序对")
        for part in chunks(todo, 4096):
            if self.kind == "dummy":  # 词重叠代替，只用于跑通流程
                vals = []
                for a, b in part:
                    sa, sb = set(norm_reason(a).split()) or set(a), set(norm_reason(b).split()) or set(b)
                    vals.append(len(sa & sb) / max(1, len(sa | sb)) > 0.5)
            elif self.lang == "en":
                vals = []
                for sub in chunks(part, self.batch):
                    enc = self._tok([a for a, _ in sub], [b for _, b in sub], return_tensors="pt", padding=True,
                                    truncation=True, max_length=256).to(self._dev)
                    with self._torch.no_grad():
                        pred = self._nli(**enc).logits.argmax(-1).tolist()
                    vals += [self._id2lab[p] for p in pred]
                    self.in_tok += int(enc["attention_mask"].sum())
            else:
                prompts = [self._be.chat(JUDGE_ZH.format(a=a, b=b), thinking=False) for a, b in part]
                res = self._be.generate(prompts, n=1, temperature=0.0, max_tokens=4)
                vals = [parse_yes(g["outs"][0]["text"]) for g in res]
                self.in_tok += sum(g["n_in"] for g in res)
                self.out_tok += sum(g["outs"][0]["n_tok"] for g in res)
            self.n_calls += len(part)
            recs = [{"k": self.key(a, b), "v": v if isinstance(v, str) else bool(v)} for (a, b), v in zip(part, vals)]
            for r in recs:
                self.cache[r["k"]] = r["v"]
            append_jsonl(self.cache_p, recs)

    def equiv(self, a: str, b: str) -> bool:
        return equiv_rule(self.cache[self.key(a, b)], self.cache[self.key(b, a)])


# ================================================================ 主流程
def cache_name(lang: str, kind: str) -> str:
    """英文 NLI 缓存三分类标签，与 v1 的布尔缓存（entail_cache_en.jsonl）分开：entail_cache_en3.jsonl。"""
    return "en3" if lang == "en" and kind != "dummy" else lang


def parse_samples(path: Path, lang: str, think: bool) -> dict:
    """hid -> dict(answers=[(dir, reason)], n_tok=[...], truncated=[...], n_total)"""
    out = {}
    for rec in read_jsonl(path):
        ans, ntok, trunc = [], [], []
        for o in rec["outs"]:
            text, closed = split_think(o["text"]) if think else (o["text"], True)
            t = (not closed) or (think and o.get("finish") == "length" and not text)
            d, r = parse_direction(text, lang) if text else (None, "")
            ntok.append(o["n_tok"])
            trunc.append(int(t))
            if d is not None:
                ans.append((d, r))
        out[rec["hid"]] = dict(answers=ans, n_tok=ntok, truncated=trunc, n_total=len(rec["outs"]))
    return out


def needed_pairs(answers: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """同方向、理由不同（且都非空）的所有有序对：贪心聚类只会用到其中一部分，但一次算完便于批处理。"""
    pairs = []
    for i, (di, ri) in enumerate(answers):
        for j, (dj, rj) in enumerate(answers):
            if i != j and di == dj and ri.strip() and rj.strip() and norm_reason(ri) != norm_reason(rj):
                pairs.append((ri, rj))
    return pairs


def compute_labels(S_P: dict, S_Q: dict, sub: pd.DataFrame, ent: Entailer) -> tuple[pd.DataFrame, dict]:
    pairs = []
    for h in sub.hid:
        for S in (S_P, S_Q):
            if h in S:
                pairs += needed_pairs(S[h]["answers"])
    ent.compute(pairs)
    rows, clusters = [], {}
    for h, split in zip(sub.hid, sub.sub_split):
        if h not in S_P or h not in S_Q:
            continue
        a_p, a_q = S_P[h]["answers"], S_Q[h]["answers"]
        cp, cq = cluster(a_p, ent.equiv), cluster(a_q, ent.equiv)
        clusters[h] = (cp, cq)
        P, Q = dir_dist([d for d, _ in a_p]), dir_dist([d for d, _ in a_q])
        rows.append(dict(
            hid=h, split=split,
            SE_P=entropy_from_ids(cp), SE_Q=entropy_from_ids(cq),
            SE_P_label=entropy_from_ids([d for d, _ in a_p]), SE_Q_label=entropy_from_ids([d for d, _ in a_q]),
            D=js_div(P, Q) if a_p and a_q else float("nan"),
            P_up=P[0], P_down=P[1], P_unc=P[2], Q_up=Q[0], Q_down=Q[1], Q_unc=Q[2],
            k_P=len(set(cp)), k_Q=len(set(cq)), n_valid_P=len(a_p), n_valid_Q=len(a_q),
            n_noreason_P=sum(not r.strip() for _, r in a_p), n_noreason_Q=sum(not r.strip() for _, r in a_q),
            think_tokens_mean=float(np.mean(S_Q[h]["n_tok"])), truncated_rate=float(np.mean(S_Q[h]["truncated"])),
        ))
    return pd.DataFrame(rows), clusters


def write_qc(market: str, labels: pd.DataFrame, S_P, S_Q, clusters, hl: pd.DataFrame, k: int = 20):
    """人工质检表：随机抽 k 条，列出全部答案与簇编号，留空让人填"聚类是否合理"。"""
    pick = labels.sample(min(k, len(labels)), random_state=SEED)
    title = dict(zip(hl.hid, hl.text))
    L = [f"# 语义聚类人工质检（{market}，{len(pick)} 条）", "",
         "每条看：方向不同是否分开、同义理由是否合并、不同原因是否分开。在「判断」处填 合理 / 不合理 + 原因。",
         "合理率 ≥ 70% 才通过检查点 2（否则改裁判提示词后重算）。", ""]
    for i, r in enumerate(pick.itertuples(), 1):
        cp, cq = clusters[r.hid]
        L += [f"## {i}. {r.hid}  SE_P={r.SE_P:.3f}  SE_Q={r.SE_Q:.3f}  D={r.D:.3f}", "", f"**标题**：{title.get(r.hid, '')}", "",
              "| 模式 | 簇 | 方向 | 理由 |", "|---|---|---|---|"]
        for mode, S, c in (("不思考", S_P, cp), ("思考", S_Q, cq)):
            for (d, rs), cid in sorted(zip(S[r.hid]["answers"], c), key=lambda x: x[1]):
                L.append(f"| {mode} | {cid} | {d} | {rs.replace('|', '/')} |")
        L += ["", "**判断**：", ""]
    L += ["## 汇总", "", "合理条数：__ / " + str(len(pick)), ""]
    p = ROOT / "docs" / f"se_quality_check_{market}.md"
    p.parent.mkdir(exist_ok=True)
    p.write_text("\n".join(L), encoding="utf-8")
    print(f"人工质检表 → {p}")


def run_handcrafted(path: Path, kind: str, model: str):
    """B-8：用手工例子检查等价判断。文件格式见 tests/se_handcrafted.json。"""
    items = json.loads(path.read_text(encoding="utf-8"))
    ok = 0
    for lang in ("en", "zh"):
        its = [x for x in items if x["lang"] == lang]
        if not its:
            continue
        ent = Entailer(lang, kind, ROOT / "logs" / f"handcrafted_cache_{cache_name(lang, kind)}_{kind}.jsonl", model)
        ent.compute([(x["a"], x["b"]) for x in its] + [(x["b"], x["a"]) for x in its])
        for x in its:
            got = ent.equiv(x["a"], x["b"])
            ok += got == x["same"]
            print(f"[{'对' if got == x['same'] else '错'}] {lang} 期望{'同' if x['same'] else '异'} 得到{'同' if got else '异'}："
                  f"{x['a']} ｜ {x['b']}")
    print(f"手工例子正确 {ok}/{len(items)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--market")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--backend", default="vllm", choices=["vllm", "hf", "dummy"],
                    help="中文裁判用的后端；英文 NLI 固定用 HF（dummy 时用词重叠代替）")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--qc", type=int, default=20)
    ap.add_argument("--handcrafted", type=Path)
    a = ap.parse_args()
    if a.handcrafted:
        return run_handcrafted(a.handcrafted, a.backend, a.model)

    lang = lang_of(a.market)
    d = llm_dir(a.market, a.tag)
    sub = pd.read_parquet(d / "subset.parquet")
    S_P = parse_samples(d / "sample_nothink.jsonl", lang, think=False)
    S_Q = parse_samples(d / "sample_think.jsonl", lang, think=True)
    kind = "dummy" if a.backend == "dummy" else ("hf" if lang == "en" else a.backend)
    ent = Entailer(lang, kind, d / f"entail_cache_{cache_name(lang, kind)}.jsonl", a.model)
    with CostLog(a.market, "semantic_cluster", a.tag, judge=ent.model_name) as cl:
        labels, clusters = compute_labels(S_P, S_Q, sub, ent)
        cl.add(len(labels), ent.in_tok, ent.out_tok, ent.n_calls)
    labels.to_parquet(d / "labels.parquet", index=False)

    print(f"标签 {len(labels)} 条（子集 {len(sub)}）")
    print(labels[["SE_P", "SE_Q", "SE_P_label", "SE_Q_label", "D", "k_P", "k_Q", "truncated_rate"]]
          .describe().round(3).to_string())
    for m in ("P", "Q"):
        nr, nv = labels[f"n_noreason_{m}"].sum(), labels[f"n_valid_{m}"].sum()
        print(f"缺理由答案（{m}）：{nr}/{nv}（{nr / max(nv, 1):.2%}），单独成簇")
    print(f"D 为 NaN（某一模式无有效答案）：{labels.D.isna().sum()} 条，探针训练时剔除")
    nz = (labels["D"] > 0.01).mean()
    print(f"D > 0.01 的比例 {nz:.1%}（检查点 2：D 不能几乎全为 0）；思考截断率 {labels.truncated_rate.mean():.1%}")
    write_qc(a.market, labels, S_P, S_Q, clusters, load_headlines(a.market), a.qc)


if __name__ == "__main__":
    main()
