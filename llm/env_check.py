"""B-1 验收：加载模型，思考关 / 思考开各生成一条方向回答，确认 enable_thinking 开关有效。

python llm/env_check.py --backend vllm --model /root/autodl-tmp/models/Qwen3-4B
结果写到 logs/env_check_{backend}.txt。
"""
from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.common import DEFAULT_MODEL, NOTHINK, ROOT, THINK, Backend  # noqa: E402
from llm.prompts import DIR_USER, parse_direction, split_think  # noqa: E402

EX = {"en": dict(company="Apple Inc.", ticker="AAPL", title="Apple beats quarterly earnings estimates on strong iPhone sales"),
      "zh": dict(company="贵州茅台", ticker="贵州茅台", title="贵州茅台三季度净利润同比增长超预期")}


def versions() -> str:
    out = [f"python {platform.python_version()}"]
    for m in ("torch", "transformers", "vllm"):
        try:
            out.append(f"{m} {__import__(m).__version__}")
        except Exception:  # noqa: BLE001
            out.append(f"{m} 未安装")
    try:
        import torch
        if torch.cuda.is_available():
            out.append(f"GPU {torch.cuda.get_device_name(0)}，{torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB")
    except Exception:  # noqa: BLE001
        pass
    return "，".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="vllm", choices=["vllm", "hf", "dummy"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    a = ap.parse_args()
    t0 = time.time()
    be = Backend(a.backend, a.model)
    lines = [f"backend={a.backend} model={a.model}", versions(), f"加载耗时 {time.time() - t0:.1f}s", ""]
    ok = True
    for lang in ("en", "zh"):
        for thinking, cfg in ((False, NOTHINK), (True, THINK)):
            p = be.chat(DIR_USER[lang].format(**EX[lang]), thinking=thinking)
            t1 = time.time()
            o = be.generate([p], n=1, **cfg)[0]["outs"][0]
            body, closed = split_think(o["text"])
            has_think = "<think>" in o["text"] or "</think>" in o["text"]
            d, reason = parse_direction(body, lang)
            # 思考关：模板已预填空 think 块，输出里不应再出现推理；思考开：应有 </think>
            mode_ok = (not thinking and not has_think) or (thinking and closed)
            ok &= mode_ok and d is not None
            lines += [f"[{lang}] 思考{'开' if thinking else '关'}：{o['n_tok']} token，{time.time() - t1:.1f}s，"
                      f"finish={o['finish']}，含推理={has_think}，方向={d}，开关{'有效' if mode_ok else '异常'}",
                      "  " + o["text"].strip().replace("\n", "\n  ")[:1500], ""]
    lines.append("结论：" + ("通过" if ok else "未通过，看上面哪一条异常"))
    out = ROOT / "logs" / f"env_check_{a.backend}.txt"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"→ {out}")


if __name__ == "__main__":
    main()
