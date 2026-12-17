from pathlib import Path
import sys, re, html
import pandas as pd

# Disambiguating fragments from 15 rows of Table 4, in order.
refs = [
    "macbook pro s mistakes",
    "buffett takes a big bite",
    "now teaches stanford",
    "inch lcd iphone replace",
    "apple leak reveals significant iphone",
    "stock looks cheap but it",
    "spotify is about to start making",
    "shares rise on google pay debut",
    "officially taking over the watch",
    "fixed a big text message bug",
    "wireless carriers sold a third",
    "in talks with cobalt mines",
    "alphabet defy stock market dip",
    "oled screen iphone production",
    "network won t be speeding up",
]
scores = [10, 10, 3, 10, 10, 10, 3, 6, 10, 9, 8, 10, 10, 10, 3]


def run(a):
    h = pd.read_parquet(a / "headlines.parquet")
    q = pd.read_parquet(a / "relevance.parquet")
    p = pd.read_parquet(a / "prices.parquet")
    d = (
        p[(p.ticker == "AAPL") & p.date.between("2018-02-12", "2018-02-28")]
        .sort_values("date")
        .date.tolist()
    )
    df = h[(h.ticker == "AAPL") & h.date.between("2018-02-14", "2018-02-23")].merge(q, on="hid")
    df["normalized"] = df.text.map(lambda s: re.sub("[^a-z0-9]+", " ", html.unescape(s).lower()))
    rows = []
    for i, (r, s) in enumerate(zip(refs, scores)):
        g = df[df.normalized.str.contains(r, regex=False)]
        target = "2018-02-" + str(20 + i // 5)
        prev = d[d.index(target) - 1]
        z = g[(g.date >= prev) & (g.date < target)]
        rows.append(
            dict(
                table_row=i + 1,
                paper_day=target,
                paper_score=s,
                prior_session=prev,
                matched_dates="|".join(sorted(g.date.unique())),
                same=int((g.date == target).any()),
                strict_next=int(len(z) > 0),
                strict_next_scores="|".join(map(str, sorted(z.relevance.unique()))),
                matched_hids="|".join(z.hid),
                example=z.text.iloc[0] if len(z) else "",
            )
        )
    out = pd.DataFrame(rows)
    out.to_csv(Path(__file__).resolve().parent / "audit/table4.csv", index=False)
    print(out.drop(columns=["example", "matched_hids"]).to_string(index=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
