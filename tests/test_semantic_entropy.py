"""B-8 单元测试：聚类规则、熵、JS 散度、解析。不需要模型。  pytest tests/"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from complexity.semantic_entropy import cluster, dir_dist, entropy_from_ids, js_div, needed_pairs  # noqa: E402
from llm.prompts import parse_direction, parse_relevance, parse_updown, parse_yes, split_think  # noqa: E402

SYN = {frozenset({"Earnings beat expectations.", "Profit exceeded forecasts."})}


def eq(a, b):
    return a == b or frozenset({a, b}) in SYN


def test_different_direction_never_same_cluster():
    ans = [("up", "Same reason."), ("down", "Same reason."), ("unc", "Same reason.")]
    assert len(set(cluster(ans, lambda a, b: True))) == 3


def test_synonyms_merge_and_different_reasons_split():
    ans = [("up", "Earnings beat expectations."), ("up", "Profit exceeded forecasts."), ("up", "New CEO hired.")]
    ids = cluster(ans, eq)
    assert ids[0] == ids[1] != ids[2]


def test_identical_reasons_merge_but_empty_reason_stays_apart():
    ans = [("up", "Good news."), ("up", "good news"), ("up", "")]
    assert cluster(ans, lambda a, b: False) == [0, 0, 1]


def test_empty_reason_order_does_not_absorb_others():
    # C 审查第 3 条的复现：空理由在最前面时，不同原因不能都并进它的簇
    ans = [("up", ""), ("up", "profit growth"), ("up", "lawsuit dismissed")]
    assert cluster(ans, lambda a, b: False) == [0, 1, 2]
    assert cluster(ans[1:] + ans[:1], lambda a, b: False) == [0, 1, 2]
    assert cluster([("up", ""), ("down", ""), ("up", " ")], lambda a, b: True) == [0, 1, 0]


def test_greedy_compares_with_representative():
    # b ~ a, c ~ b 但 c !~ a：c 只和代表 a 比，所以单独成簇
    rel = {frozenset({"a", "b"}), frozenset({"b", "c"})}
    ids = cluster([("up", "a"), ("up", "b"), ("up", "c")], lambda x, y: frozenset({x, y}) in rel)
    assert ids == [0, 0, 1]


def test_entropy_values():
    assert entropy_from_ids([0] * 10) == 0
    assert math.isclose(entropy_from_ids([0] * 5 + [1] * 5), math.log(2))
    assert math.isnan(entropy_from_ids([]))


def test_dir_dist_smoothing_and_js():
    p = dir_dist(["up"] * 10)
    assert np.isclose(p.sum(), 1) and np.allclose(p, [10.5 / 11.5, 0.5 / 11.5, 0.5 / 11.5])
    assert js_div(p, p) == 0
    q = dir_dist(["down"] * 5)
    assert 0 < js_div(p, q) <= 1
    assert math.isclose(js_div(np.array([1., 0, 0]), np.array([0, 1., 0])), 1.0)


def test_needed_pairs_only_same_direction():
    pairs = needed_pairs([("up", "a"), ("up", "b"), ("down", "c"), ("up", "a")])
    assert set(pairs) == {("a", "b"), ("b", "a")}


def test_parsers():
    assert parse_direction("Direction: Up\nReason: Strong sales.", "en") == ("up", "Strong sales.")
    assert parse_direction("Direction: **Uncertain**\nReason: mixed", "en")[0] == "unc"
    assert parse_direction("方向：跌\n理由：遭监管调查。", "zh") == ("down", "遭监管调查。")
    assert parse_direction("方向：不确定\n理由：影响不明", "zh")[0] == "unc"
    assert parse_direction("I think it goes", "en")[0] is None
    assert split_think("<think>abc</think>\n\nDirection: Up") == ("Direction: Up", True)
    assert split_think("<think>abc abc")[1] is False
    r = parse_relevance('{"Correlation": 8, "Duration": 5, "Affected stocks": ["AAPL", "MSFT"]}')
    assert r["relevance"] == 8 and r["affected"] == "AAPL,MSFT"
    assert parse_relevance('"Correlation": 7, "Duration": 3')["relevance"] == 7
    assert parse_relevance("no idea") is None
    assert parse_updown("Up.", "en") == "up" and parse_updown("跌", "zh") == "down"
    assert parse_yes("是") and not parse_yes("否")


def test_candidate_ids_drop_partial_byte_tokens():
    from llm.tokenizer_check import candidate_ids

    class Tok:  # 模拟 Qwen：' 涨' 的首 token 是不完整字节
        vocab = {"P": 1, "涨": 2, " �": 3, "跌": 4, "不确定": 5, " 不": 6}

        def __call__(self, s, add_special_tokens=False):
            ids = [1]
            rest = s[1:]
            for w, i in [("涨", 2), ("跌", 4), ("不确定", 5)]:
                if rest == w:
                    ids.append(i)
                elif rest == " " + w:
                    ids.append(6 if w == "不确定" else 3)
            return {"input_ids": ids if s.startswith("P") else [3]}

        def decode(self, ids):
            return {v: k for k, v in self.vocab.items()}[ids[0]]

    ids = candidate_ids(Tok(), "P", "zh")
    assert ids == {"up": [2], "down": [4], "unc": [5, 6]}


# ---- v2：英文非严格判据、D 缺失
def test_equiv_rule_nonstrict_en():
    from complexity.semantic_entropy import equiv_rule
    assert equiv_rule("entailment", "entailment")
    assert equiv_rule("entailment", "neutral")      # 多一个细节的同义句：单向蕴含即可合并
    assert equiv_rule("neutral", "entailment")
    assert not equiv_rule("neutral", "neutral")     # 两个方向都中性 → 不同原因
    assert not equiv_rule("entailment", "contradiction")
    assert not equiv_rule("contradiction", "contradiction")


def test_equiv_rule_bool_unchanged():
    from complexity.semantic_entropy import equiv_rule
    assert equiv_rule(True, True) and not equiv_rule(True, False) and not equiv_rule(False, False)


def test_cluster_with_nonstrict_en():
    from complexity.semantic_entropy import equiv_rule
    lab = {("a", "b"): "entailment", ("b", "a"): "neutral", ("a", "c"): "neutral", ("c", "a"): "neutral",
           ("b", "c"): "neutral", ("c", "b"): "neutral"}
    ids = cluster([("up", "a"), ("up", "b"), ("up", "c"), ("down", "a")], lambda x, y: equiv_rule(lab[x, y], lab[y, x]))
    assert ids == [0, 0, 1, 2]


def test_D_nan_when_no_valid_answers():
    import pandas as pd
    from complexity.semantic_entropy import compute_labels

    class E:
        n_calls = in_tok = out_tok = 0
        def compute(self, pairs): pass
        def equiv(self, a, b): return a == b
    S_P = {"h": dict(answers=[("up", "x")] * 3, n_tok=[1], truncated=[0])}
    S_Q = {"h": dict(answers=[], n_tok=[768], truncated=[1])}
    lab, _ = compute_labels(S_P, S_Q, pd.DataFrame({"hid": ["h"], "sub_split": ["train"]}), E())
    assert math.isnan(lab.D[0]) and math.isnan(lab.SE_Q[0]) and lab.SE_P[0] == 0
