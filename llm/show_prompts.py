"""B-2 验收：把附录 A 的全部提示词按 Qwen3 对话模板展开，写成 docs/prompt_examples.md 供人工确认。
不需要 GPU，只用分词器。

python llm/show_prompts.py --model /root/autodl-tmp/models/Qwen3-4B
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.common import DEFAULT_MODEL, NOTHINK, ROOT, THINK  # noqa: E402
from llm.prompts import DIR_PREFIX, DIR_USER, JUDGE_ZH, MEM_USER, REL_SYS, REL_USER  # noqa: E402

EX = {
    "en": dict(ticker="AAPL", company="Apple Inc.", title="Apple beats quarterly earnings estimates on strong iPhone sales",
               date="2019-07-30"),
    "zh": dict(ticker="贵州茅台", company="贵州茅台", title="贵州茅台三季度净利润同比增长超预期", date="2019-10-17"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)

    def chat(user, system=None, thinking=False, prefix=""):
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=thinking) + prefix

    L = ["# 提示词示例（B-2 人工确认）", "",
         f"模型：`{a.model}`。下面每段是**实际送进模型的完整字符串**（已套对话模板），括号里是生成参数。",
         "看三点：① 内容与方案附录 A 一致；② 中文译文通顺、没有歧义；③ 思考开关：不思考模式结尾应是空的 `<think></think>`。", ""]
    for lang in ("en", "zh"):
        e = EX[lang]
        name = "英文（CMIN-US）" if lang == "en" else "中文（CMIN-CN）"
        items = [
            ("A.1 相关性打分（7.2 节，不思考，贪心，max_tokens 128）",
             chat(REL_USER[lang].format(**e), system=REL_SYS[lang])),
            ("A.2 方向提问 · 取首词概率与隐藏状态（7.3 节，只前向，末尾预填前缀）",
             chat(DIR_USER[lang].format(**e), prefix=DIR_PREFIX[lang])),
            (f"A.2 方向提问 · 不思考采样（7.4 节，N=10，{NOTHINK}）", chat(DIR_USER[lang].format(**e))),
            (f"A.2 方向提问 · 思考采样（7.4 / 7.6 节，N=5，{THINK}）", chat(DIR_USER[lang].format(**e), thinking=True)),
            ("A.3 记忆检验（10.7 节，不思考，贪心）", chat(MEM_USER[lang].format(ticker=e["ticker"], date=e["date"]))),
        ]
        if lang == "zh":
            items.append(("7.4 中文语义聚类裁判（不思考，贪心，max_tokens 4；正反顺序各问一次）",
                          chat(JUDGE_ZH.format(a="三季度业绩超出市场预期。", b="净利润增速好于分析师预测。"))))
        L += [f"## {name}", ""]
        for t, p in items:
            n = len(tok(p, add_special_tokens=False)["input_ids"])
            L += [f"### {t}", "", f"输入 token 数：{n}", "", "```text", p, "```", "", "**确认**：☐ 没问题　☐ 要改：", ""]
    out = ROOT / "docs" / "prompt_examples.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"→ {out}（{len(items)} 类 × 2 语言）")


if __name__ == "__main__":
    main()
