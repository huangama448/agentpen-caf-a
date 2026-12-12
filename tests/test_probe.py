"""探针的阈值规则与嵌套折外预测（C 审查第 1、2 条）。  pytest tests/"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from complexity.probe import apply_rule, fit_probe, make_rule  # noqa: E402


def test_rule_fixed_on_train_and_reused():
    med, op = make_rule(pd.Series([0, 1, 2]))
    assert (med, op) == (1.0, ">")
    # 同一真实值 1 在训练和验证里都必须是"低"
    assert apply_rule(pd.Series([0, 1, 2]), med, op).tolist() == [0, 0, 1]
    assert apply_rule(pd.Series([0, 1]), med, op).tolist() == [0, 0]


def test_rule_switches_to_ge_only_from_train_ties():
    med, op = make_rule(pd.Series([0, 0, 0, 0.5]))  # 中位数 0，> 0 只有 1 个，仍两类 → 保持 >
    assert op == ">"
    med, op = make_rule(pd.Series([0.3, 0.3, 0.3, 0.3]))  # 全部并列 → 规则改 ≥（训练仍只有一类，主流程跳过）
    assert op == ">="


def test_fit_probe_oof_shape_and_range():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 6)).astype(np.float32)
    y = (X[:, 0] + 0.5 * rng.normal(size=120) > 0).astype(int)
    est, C, oof = fit_probe(X, y)
    assert C in (0.01, 0.1, 1) and oof.shape == (120,) and ((0 <= oof) & (oof <= 1)).all()
    assert est.predict_proba(X).shape == (120, 2)


def test_rule_ignores_nan_rows():
    import pandas as pd
    v = pd.Series([0.1, 0.2, float("nan"), 0.9])
    med, op = make_rule(v[v.notna()])
    assert med == 0.2 and op == ">"
