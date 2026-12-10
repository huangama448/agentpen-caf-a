"""附录 A 的全部提示词 + 输出解析（成员 B，任务 B-2）。

方向统一记为 'up' / 'down' / 'unc'，顺序固定为 DIRS。
"""
from __future__ import annotations

import json
import re

DIRS = ["up", "down", "unc"]

# ---------------------------------------------------------------- A.1 相关性打分
REL_SYS = {
    "en": (
        "As a stock trading news analyst, you are a helpful and precise assistant. Your task is to analyze "
        "the given text, including the correlation between the news and the given stock, the duration of the "
        "news impact, and the stocks that may be affected by the news. Output it in a standard parsable JSON "
        "format. Do not output extra information other than JSON."
    ),
    "zh": (
        "作为一名股票交易新闻分析师，你是一个乐于助人且严谨的助手。你的任务是分析给定文本，包括新闻与给定股票的相关性、"
        "新闻影响的持续时间，以及可能受该新闻影响的股票。请以标准可解析的 JSON 格式输出。除 JSON 外不要输出任何其他信息。"
    ),
}
REL_USER = {
    "en": (
        "[Stock Name]{ticker}\n[company]{company}\n[News Content]{title}\n[Publish Time]{date}\n"
        "I need you to analyze the provided stock-related news from three aspects:\n"
        "1. Correlation between the news and the given stock: Rate the correlation on a scale of 0 to 10, where a "
        "higher score indicates a stronger correlation between the news and the given stock.\n"
        "2. Duration of the news impact: Rate the duration on a scale of 0 to 30, where a higher score indicates a "
        "longer potential duration of the news impact.\n"
        "3. The potential stocks that may be affected by the news, separated by commas, must include {ticker} itself.\n"
        "(Please refrain from providing an analysis and simply provide the answer according to the following format.)\n"
        "Fill the results into JSON:\n"
        '{{"Correlation": , "Duration": , "Affected stocks": }}'
    ),
    "zh": (
        "[股票名称]{ticker}\n[公司]{company}\n[新闻内容]{title}\n[发布时间]{date}\n"
        "我需要你从三个方面分析所提供的股票相关新闻：\n"
        "1. 新闻与给定股票的相关性：按 0 到 10 打分，分数越高表示新闻与该股票的相关性越强。\n"
        "2. 新闻影响的持续时间：按 0 到 30 打分，分数越高表示新闻的潜在影响持续时间越长。\n"
        "3. 可能受该新闻影响的股票，用逗号分隔，必须包含 {ticker} 本身。\n"
        "（请不要提供分析，只需按以下格式给出答案。）\n"
        "将结果填入 JSON：\n"
        '{{"Correlation": , "Duration": , "Affected stocks": }}'
    ),
}

# ---------------------------------------------------------------- A.2 方向提问（不含发布时间）
DIR_USER = {
    "en": (
        "You are a financial analyst. Read the news headline about {company} ({ticker}).\n"
        "Headline: {title}\n"
        "Question: What is the most likely effect of this news on {ticker}'s stock price on the next trading day?\n"
        "Answer in exactly this format:\n"
        "Direction: <Up / Down / Uncertain>\n"
        "Reason: <one sentence>"
    ),
    "zh": (
        "你是一名金融分析师。阅读下面这条关于{company}的新闻标题。\n"
        "标题：{title}\n"
        "问题：这条新闻对{company}下一个交易日的股价最可能有什么影响？\n"
        "严格按以下格式回答：\n"
        "方向：<涨 / 跌 / 不确定>\n"
        "理由：<一句话>"
    ),
}
# 取首词概率时预先填入的前缀
DIR_PREFIX = {"en": "Direction:", "zh": "方向："}
# 首词候选：同一类别可有多个写法（带/不带前导空格），概率相加
CANDS = {
    "en": {"up": [" Up", "Up"], "down": [" Down", "Down"], "unc": [" Uncertain", "Uncertain"]},
    "zh": {"up": ["涨", " 涨"], "down": ["跌", " 跌"], "unc": ["不确定", " 不确定"]},
}

# ---------------------------------------------------------------- A.3 记忆检验
MEM_USER = {
    "en": (
        "Without any news, based only on your knowledge: did the stock {ticker} close higher on the trading day "
        "after {date} than on {date}? Answer Up or Down."
    ),
    "zh": "不看任何新闻，仅凭你已有的知识回答：股票{ticker}在{date}之后的下一个交易日收盘价是否高于{date}的收盘价？只回答涨或跌。",
}

# ---------------------------------------------------------------- 7.4 中文语义聚类裁判
JUDGE_ZH = "这两个理由是否表达同一原因？只回答是或否。\n理由一：{a}\n理由二：{b}"


# ================================================================ 解析
_DIR_RE = {
    "en": re.compile(r"Direction\s*[:：]\s*[*<\s]*(Up|Down|Uncertain)", re.I),
    "zh": re.compile(r"方向\s*[:：]\s*[*<\s]*(涨|跌|不确定)"),
}
_REASON_RE = {
    "en": re.compile(r"Reason\s*[:：]\s*\**\s*(.+)", re.I),
    "zh": re.compile(r"理由\s*[:：]\s*\**\s*(.+)"),
}
_WORD2DIR = {"up": "up", "down": "down", "uncertain": "unc", "涨": "up", "跌": "down", "不确定": "unc"}


def split_think(text: str) -> tuple[str, bool]:
    """返回 (</think> 之后的答案, 思考是否完整结束)。"""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].strip(), True
    if "<think>" in text:  # 开始思考但没结束 → 被截断
        return "", False
    return text.strip(), True  # 不思考模式（或模板已去掉 think 标签）


def parse_direction(text: str, lang: str) -> tuple[str | None, str]:
    """解析 '方向 + 理由'。方向解析失败返回 None。"""
    m = _DIR_RE[lang].search(text)
    d = _WORD2DIR[m.group(1).lower()] if m else None
    if d is None:  # 兜底：答案以候选词开头（例如首词概率前缀已填入）
        head = text.strip().lstrip("*<: ：").lower()
        for w, dd in _WORD2DIR.items():
            if head.startswith(w):
                d = dd
                break
    r = _REASON_RE[lang].search(text)
    reason = r.group(1).strip().splitlines()[0].strip() if r else ""
    return d, reason


def parse_relevance(text: str) -> dict | None:
    """解析 A.1 的 JSON；失败返回 None。"""
    text = split_think(text)[0]
    obj = None
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            obj = None
    if obj is None:  # 兜底正则
        c = re.search(r'"?Correlation"?\s*[:：]\s*(\d+(?:\.\d+)?)', text)
        if not c:
            return None
        du = re.search(r'"?Duration"?\s*[:：]\s*(\d+(?:\.\d+)?)', text)
        af = re.search(r'"?Affected stocks"?\s*[:：]\s*"?([^"}\n]*)', text)
        obj = {"Correlation": c.group(1), "Duration": du.group(1) if du else None,
               "Affected stocks": af.group(1) if af else ""}
    try:
        rel = float(obj.get("Correlation"))
    except (TypeError, ValueError):
        return None
    try:
        dur = float(obj.get("Duration"))
    except (TypeError, ValueError):
        dur = float("nan")
    aff = obj.get("Affected stocks", "")
    if isinstance(aff, list):
        aff = ",".join(map(str, aff))
    return {"relevance": max(0.0, min(10.0, rel)), "duration": dur, "affected": str(aff)}


def parse_updown(text: str, lang: str) -> str | None:
    """记忆检验：只要 Up/Down（涨/跌）。"""
    t = split_think(text)[0]
    pat = r"\b(Up|Down)\b" if lang == "en" else r"(涨|跌)"
    m = re.search(pat, t, re.I)
    return _WORD2DIR[m.group(1).lower()] if m else None


def parse_yes(text: str) -> bool:
    t = split_think(text)[0].strip().lstrip("“\"'* ")
    return t.startswith("是")
