"""Two independent alignment checks on examples printed on pp. 23 and 26."""

from pathlib import Path
import html, re, sys
import pandas as pd, numpy as np
from source_data.data import affected_set

hom = Path(__file__).resolve().parent
cases = [
    ("AAPL", 5, 19, "sets records with its best iphone"),
    ("AAPL", 6, 30, "new tax code will affect tech giants"),
    ("AAPL", 6, 28, "38 billion tax bill"),
    ("AAPL", 7, 17, "robust says moody"),
    ("AMZN", 6, 25, "swing into positive territory"),
    ("BA", 1, 28, "apple boost dow"),
    ("FB", 21, 30, "facebook s stock now the next apple"),
    ("MSFT", 14, 25, "micron technology lam research and asml"),
]


def run(src):
    df = pd.read_parquet(src / "headlines.parquet")
    df = df[(df.date >= "2018-01-20") & (df.date <= "2018-02-28")].merge(
        pd.read_parquet(src / "relevance.parquet"), on="hid", validate="1:1"
    )
    df["plain"] = df.text.map(
        lambda s: re.sub("[^a-z0-9]+", " ", html.unescape(s).lower())
    )
    p = pd.read_parquet(src / "prices.parquet")
    days = p.loc[p.ticker == "AAPL", "date"].sort_values().values
    selected = {}
    for v in ["data", "memory"]:
        k = pd.read_csv(hom / v / "CMIN-US_keys.csv")
        s = k[(k.ticker == "AAPL") & (k.D == "2018-02-23")].index
        t = pd.read_parquet(hom / v / "CMIN-US_chosen.parquet")
        selected[v] = set(t[t["sample"].isin(s)].hid)
        assert len(s) == 1
    rec = []
    for sym, dt, dur, match in cases:
        day = f"2018-02-{dt:02d}"
        g = df[(df.ticker == sym) & df.plain.str.contains(match, regex=False)]
        prev = days[np.searchsorted(days, day) - 1]
        z = g[g.date.between(prev, day, inclusive="left")]
        candidates = df[
            df.plain.str.contains(match, regex=False)
            & df.date.between(prev, day, inclusive="left")
        ]
        allhits = df[df.plain.str.contains(match, regex=False)]
        r = z[
            (z.relevance >= 5)
            & z.affected.map(
                lambda x: "AAPL" in affected_set(x) or sym == "AAPL"
            ).astype(bool)
        ]
        left = (pd.Timestamp("2018-02-22") - pd.Timestamp(day)).days
        rec.append(
            dict(
                stock=sym,
                paper_day=day,
                paper_duration=dur,
                phrase=match,
                feeds_all="|".join(sorted(candidates.ticker.unique())),
                title_in_top10=allhits.hid.isin(selected["memory"]).any(),
                matched_file_dates="|".join(sorted(g.date.unique())),
                strict_next=len(z) > 0,
                same_day=(g.date == day).any(),
                hid="|".join(z.hid),
                headline="|".join(z.text.unique()),
                qwen="|".join(map(str, z.relevance.unique())),
                qwen_duration="|".join(map(str, z.duration.unique())),
                routes_to_target=len(r) > 0,
                survives_to_T=(r.duration >= left).any(),
                five_day_top10=z.hid.isin(selected["data"]).any(),
                persistent_top10=z.hid.isin(selected["memory"]).any(),
            )
        )
    t = pd.DataFrame(rec)
    t.to_csv(hom / "audit/table5.csv", index=False)
    print(t.drop(columns=["headline", "hid", "phrase"]).to_string(index=False))
    table4 = pd.read_csv(hom / "audit/table4.csv")
    results = []
    for row in table4.itertuples():
        g = (
            df[
                (df.ticker == "AAPL")
                & df.date.between(row.prior_session, row.paper_day, inclusive="left")
            ]
            .sort_values("date", kind="stable")
            .reset_index(drop=True)
        )
        hit = g.hid.isin(row.matched_hids.split("|"))
        results.append(
            dict(
                row=row.table_row,
                count=len(g),
                rank_first=int(np.where(hit)[0].min() + 1),
                paper_score=row.paper_score,
                qwen=row.strict_next_scores,
                exact=row.strict_next_scores == row.paper_score,
                decision_same=(row.strict_next_scores >= 5) == (row.paper_score >= 5),
            )
        )
    pd.DataFrame(results).to_csv(hom / "audit/table4_order.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
