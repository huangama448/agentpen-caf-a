"""Independently check the three sample sets, daily score mapping and retrospective news dates."""

from windows import *
from diagnostic import keyset

out = []
for ds, ref in REF.items():
    df = pd.read_csv(H / f"retrospective/{ds}_keys.csv", keep_default_na=False)
    b = (
        pd.read_csv(H / "inverse/best.csv")
        .query('dataset==@ds and profile=="mapped_joint"')
        .iloc[0]
    )
    detail = pd.read_parquet(H / f"retrospective/{ds}_scoring.parquet")
    assert (
        (detail.file_day < detail["asof"])
        & (detail["asof"].values <= df["T"].values[detail["sample"]])
    ).all()
    assert (detail.groupby("sample").selected.sum().values == df.selected).all()
    edges = [int(i) for i in b.ends.split("-")]
    assert np.array_equal(
        np.digitize(detail.groupby("sample").qwen.max(), edges, right=True), df.bucket
    )
    assert np.array_equal(
        np.array([0, 2, 5, 8, 10])[np.digitize(detail.qwen, edges, right=True)],
        detail.mapped,
    )
    assert (detail.loc[detail.selected, "mapped"] >= 5).all()
    selected, split = keyset(ds, b)
    assert np.array_equal(selected.ticker, df.ticker) and np.array_equal(
        selected.D, df.D
    )
    assert np.array_equal(np.array(["train", "dev", "test"])[split], df.split)
    path = H / f"data/{ds}_windows.parquet"
    z = pd.read_parquet(path)
    assert (
        sha(path)
        == json.loads((H / f"audit/{ds}_universe.json").read_text())["data_sha256"]
    )
    for d in ["data", "memory", "retrospective"]:
        f = pd.read_csv(H / d / f"{ds}_keys.csv", keep_default_na=False)
        assert not f.duplicated(["ticker", "D"]).any()
        x = f.merge(
            z[["ticker", "D", "T", "ret", "y"]], on=["ticker", "T", "D"], validate="1:1"
        )
        assert (
            len(x) == len(f)
            and np.allclose(x.ret_x, x.ret_y)
            and (x.y_x == x.y_y).all()
        )
        assert (x.y_x == (x.ret_x > 0)).all()
        for s, g in f.groupby("split"):
            rec = dict(
                dataset=ds,
                source=d,
                split=s,
                n=len(g),
                symbols=g.ticker.nunique(),
                up=int(g.y.sum()),
                down=int((1 - g.y).sum()),
                abs_pct=g.ret.abs().mean(),
            )
            if d == "retrospective":
                r = detail[detail["sample"].isin(g.index)]
                rec.update(
                    candidate_occurrences=len(r),
                    raw_pass=int((r.qwen >= 5).sum()),
                    mapped_pass=int((r.mapped >= 5).sum()),
                    selected=int(r.selected.sum()),
                )
            out.append(rec)
t = pd.DataFrame(out)
print(t[t.split == "test"].to_string(index=False))
t.to_csv(H / "audit/alignment.csv", index=False)
