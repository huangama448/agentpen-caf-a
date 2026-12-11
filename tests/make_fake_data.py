"""造一份小的假数据（FAKE_US / FAKE_CN），格式与 12.2 节接口一致，只用来在没有 A 的数据、没有显卡时跑通 B 的流程。

python tests/make_fake_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.common import art_dir  # noqa: E402

EN = ["{c} beats quarterly earnings estimates", "{c} faces new lawsuit over patents", "{c} shares rise 3.2% after upgrade",
      "{c} announces CEO departure", "{c} Stock Falls on weak guidance", "{c} launches new product line",
      "Regulators probe {c} accounting practices", "{c} to buy rival for $2 billion"]
ZH = ["{c}业绩超预期", "{c}遭遇专利诉讼", "{c}今日收涨3.2%", "{c}宣布董事长辞职", "{c}股价跌停",
      "{c}发布新产品", "监管部门调查{c}财务问题", "{c}拟20亿元收购同行"]


def split_of(d: pd.Timestamp) -> str:
    return "train" if d < pd.Timestamp("2021-01-01") else ("val" if d < pd.Timestamp("2021-06-01") else "test")


def make(market: str, tickers: list[str], tpl: list[str], n: int, seed: int):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2018-01-01", "2021-12-31")
    rows = []
    for i in range(n):
        t = tickers[rng.integers(len(tickers))]
        d = days[rng.integers(len(days))]
        rows.append(dict(hid=f"{market}_{i + 1:06d}", ticker=t, date=d.strftime("%Y-%m-%d"),
                         text=tpl[rng.integers(len(tpl))].format(c=t) + f" #{i}", split=split_of(d), company=f"{t} Inc." if market.endswith("US") else t))
    hl = pd.DataFrame(rows)
    hl.to_parquet(art_dir(market) / "headlines.parquet", index=False)

    samples = []
    hl["d"] = pd.to_datetime(hl.date)
    for t, g in hl.groupby("ticker"):
        for T in days[::7]:
            w = g[(g.d <= T) & (g.d > T - pd.Timedelta(days=7))].head(10)
            if w.empty:
                continue
            hids = list(w.hid) + [""] * (10 - len(w))
            mask = [1] * len(w) + [0] * (10 - len(w))
            samples.append(dict(sid=f"{market}_S{len(samples):06d}", ticker=t, T=T.strftime("%Y-%m-%d"), split=split_of(T),
                                y=int(rng.random() < 0.52), price_feat=rng.normal(0, 0.01, 15).tolist(),
                                hids=hids, day_idx=[0] * 10, mask=mask))
    pd.DataFrame(samples).to_parquet(art_dir(market) / "samples.parquet", index=False)
    print(f"{market}: 标题 {len(hl)}，样本 {len(samples)}")


if __name__ == "__main__":
    make("FAKE_US", ["AAPL", "MSFT", "AMZN", "NFLX", "TSLA", "GOOG"], EN, 3000, 0)
    make("FAKE_CN", ["贵州茅台", "宁德时代", "招商银行", "比亚迪", "中国平安"], ZH, 2500, 1)
