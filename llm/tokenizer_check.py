"""B-3 分词检查（7.3 节）：确认 涨/跌/不确定（Up/Down/Uncertain）的首个 token 互不相同。

python llm/tokenizer_check.py            → logs/tokenizer_check.txt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.common import DEFAULT_MODEL, logs_dir  # noqa: E402
from llm.prompts import CANDS, DIR_PREFIX, DIRS, DIR_USER  # noqa: E402


def candidate_ids(tok, prefix_text: str, lang: str) -> dict[str, list[int]]:
    """对每个类别，取 '前缀 + 候选词' 分词后紧跟在前缀之后的第一个 token。"""
    base = tok(prefix_text, add_special_tokens=False)["input_ids"]
    out = {}
    for d in DIRS:
        ids = []
        for w in CANDS[lang][d]:
            full = tok(prefix_text + w, add_special_tokens=False)["input_ids"]
            if full[:len(base)] != base:  # 前缀最后一个 token 被合并，退回只看候选词本身
                first = tok(w, add_special_tokens=False)["input_ids"][0]
            else:
                first = full[len(base)]
            # 不完整的字节 token（解码含 �，例如 ' 涨' 的首 token 只是"空格+半个汉字"）被大量汉字共用，
            # 计入会把别的字的概率也算进来，所以丢掉
            if "�" in tok.decode([first]):
                continue
            if first not in ids:
                ids.append(first)
        out[d] = ids
    return out


def check(tok, lang: str) -> tuple[dict, bool, list[str]]:
    user = DIR_USER[lang].format(company="Apple", ticker="AAPL", title="Apple beats earnings") if lang == "en" \
        else DIR_USER[lang].format(company="贵州茅台", ticker="贵州茅台", title="贵州茅台业绩超预期")
    msgs = [{"role": "user", "content": user}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    prompt += DIR_PREFIX[lang]
    ids = candidate_ids(tok, prompt, lang)
    flat = [i for d in DIRS for i in ids[d]]
    ok = len(flat) == len(set(flat))
    lines = [f"[{lang}] 前缀结尾: {prompt[-60:]!r}"]
    for d in DIRS:
        lines.append(f"  {d:5s}: " + ", ".join(f"{i}={tok.decode([i])!r}" for i in ids[d]))
    lines.append(f"  互不相同: {ok}")
    return ids, ok, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    allok, lines = True, [f"model: {a.model}"]
    for lang in ["en", "zh"]:
        _, ok, ls = check(tok, lang)
        allok &= ok
        lines += ls
    lines.append("结论: " + ("通过" if allok else "未通过——按 7.3 节改用 A/B/C 选项字母"))
    txt = "\n".join(lines)
    print(txt)
    (logs_dir() / "tokenizer_check.txt").write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
