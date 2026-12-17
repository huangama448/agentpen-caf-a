"""Prospective five-session cohort. Keys depend only on day, history and raw article counts."""

from windows import *
from source_data.data import NewsMemory
from source_data.features import fingerprint
import gc


def cohort(df, ds):
    dates = REF[ds]["dates"]
    split = np.searchsorted(dates, df.D.to_numpy(), side="right") - 1
    counts = df.next_total.to_numpy()
    tr = counts[split == 0]
    feasible = np.bincount(tr)[::-1].cumsum()[::-1]
    cut = int(np.argmin(abs(feasible[1:] - sum(REF[ds]["counts"][0]))) + 1)
    keep = (counts >= cut) & (split >= 0) & (split < 3)
    return cut, keep, split[keep].astype("int8")


def build(ds, src, prev, tmp, persistent=False):
    dest = H / ("memory" if persistent else "data")
    dest.mkdir(exist_ok=True)
    f = H / "data" / f"{ds}_windows.parquet"
    df = pd.read_parquet(f)
    cut, keep, split = cohort(df[["D", "next_total"]], ds)
    ids = df[keep].copy().reset_index(drop=True)
    info = dict(
        dataset=ds,
        cut=cut,
        n=len(ids),
        splits=np.bincount(split).tolist(),
        trained_cutoff_using="training size only",
        news_assignment="file date -> next trading session strictly later; assigned sessions T-4..T",
    )
    print("RULE", info, flush=True)
    p, news, base = get(src, ds)
    old = json.loads((H / "audit" / f"{ds}_universe.json").read_text())
    assert all(base[k] == old[k] for k in base) and old["data_sha256"] == sha(f)
    dates_p = dates(p.date)
    t = ids.row.values
    m = NewsMemory(news, ids.ticker.unique(), threshold=5)
    # Rebase raw dates into the target stock's calendar, then apply the duration and the window.
    pick = np.zeros((len(ids), 10), "i")
    starts = dates_p[t - 5]
    ends = dates_p[t]
    if persistent:
        info["persistent_memory"] = True
        info["news_assignment"] = (
            "Next trading session; full active memory through T, membership uses last five sessions"
        )
    ticks = p.groupby("ticker").indices
    ndays = news.duration.to_numpy("i")
    attime = np.full_like(pick, -1)
    for sym, g in ids.groupby("ticker", sort=False):
        idx = ticks[sym]
        days = dates_p[idx]
        events = np.array(m.events.get(sym.upper(), []), dtype="i")
        de = m.days[events]
        assign = np.searchsorted(days, de, side="right")
        for i in g.index:
            lo, hi = np.searchsorted(de, [starts[i], ends[i]])
            if persistent:
                # Only events assigned at or after T - 30 calendar days can still be active.
                lo = np.searchsorted(assign, np.searchsorted(days, ends[i] - 30))
            inrange = events[lo:hi]
            av = days[assign[lo:hi]]
            assert np.all(
                (av >= (ends[i] - 30 if persistent else dates_p[t[i] - 4]))
                & (av <= ends[i])
            )
            selected = np.flatnonzero(av + ndays[inrange] >= ends[i])
            sortkey = lambda j: (
                -float(m.scores[inrange[j]]),
                -int(av[j]),
                m.sources[inrange[j]] != sym.upper(),
                -int(m.days[inrange[j]]),
                m.ids[inrange[j]],
            )
            seen = set()
            for j in sorted(selected, key=sortkey):
                r = inrange[j]
                if m.texts[r] in seen:
                    continue
                k = len(seen)
                pick[i, k] = r + 1
                attime[i, k] = av[j]
                seen.add(m.texts[r])
                if len(seen) == 10:
                    break
    a, b = np.nonzero(pick)
    r = pick[a, b] - 1
    assert (
        ((m.days[r] >= starts[a]) | persistent)
        & (m.days[r] < ends[a])
        & (attime[a, b] > m.days[r])
    ).all()
    assert (
        (attime[a, b] <= ends[a])
        & (attime[a, b] + ndays[r] >= ends[a])
        & (m.scores[r] >= 5)
    ).all()
    detail = pd.DataFrame(
        dict(
            sample=a,
            slot=b,
            hid=m.ids[r],
            source=m.sources[r],
            file_date=m.days[r].astype("datetime64[D]").astype(str),
            assigned=attime[a, b].astype("datetime64[D]").astype(str),
            q=m.scores[r],
            duration=ndays[r],
        )
    )
    if persistent:
        detail["outside_5"] = m.days[r] < starts[a]
        original = pd.read_parquet(H / "data" / f"{ds}_chosen.parquet")
        sets = original.groupby("sample").hid.agg(tuple).reindex(range(len(ids)))
        fresh = detail.groupby("sample").hid.agg(tuple).reindex(range(len(ids)))
        changed = ~(sets.eq(fresh) | (sets.isna() & fresh.isna()))
        info.update(
            older_slots=int(detail.outside_5.sum()),
            different=int(changed.sum()),
            different_test=int(changed[split == 2].sum()),
        )
        assert info["different"] > 0
    detail.to_parquet(dest / f"{ds}_chosen.parquet", index=False, compression="zstd")
    info.update(
        slots=len(a),
        cross=int((m.sources[r] != ids.ticker.values[a]).sum()),
        empty=int((pick[:, 0] == 0).sum()),
        title_after_cut=0,
    )
    del m
    gc.collect()
    px = prices(p, ds)
    x = px[t[:, None] + np.arange(-4, 1)].astype("f")
    assert np.isfinite(x).all() and np.all(px[t + 1, 0] * 100 == ids.ret)
    assert np.array_equal(px[t + 1, 0] > 0, ids.y) and np.array_equal(
        p.date.values[t + 1], ids.D
    )
    assert (p.ticker.values[t + 1] == ids.ticker.values).all()
    ix = np.unique(pick[pick > 0]) - 1
    vec = np.zeros((len(ix) + 1, 1024), "float16")
    if ds == DS[0]:
        bank = {}
        for path in [prev, tmp]:
            mat = np.load(path / "cache" / f"{ds}_gte.npy", mmap_mode="r")
            h = pd.read_parquet(path / "cache" / f"{ds}_articles.parquet")
            assert (
                fingerprint(h)
                == json.loads((path / "audit/encoding.json").read_text())[
                    "headline_hid_text_sha256"
                ]
            )
            bank.update({k: mat[v].copy() for k, v in zip(h.text, h.index)})
        for i, tit in enumerate(news.text.values[ix]):
            vec[i + 1] = bank[tit]
    else:
        ext = src / "artifacts" / ds[-2:] / "emb"
        idx = json.loads((ext / "hid_index.json").read_text())
        locs = np.array([idx[j] for j in news.hid])
        assert (
            fingerprint(news.iloc[np.argsort(locs)])
            == json.loads((ext / "gte_meta.json").read_text())["identity"][
                "headline_hid_text_sha256"
            ]
        )
        vec[1:] = np.load(ext / "gte.npy", mmap_mode="r")[locs[ix]]
    assert np.isfinite(vec).all() and np.allclose(
        np.linalg.norm(vec[1:].astype("f"), axis=1), 1, atol=0.003
    )
    vec, inv = np.unique(vec.view("V2048").ravel(), return_inverse=True)
    vec = vec.view("float16").reshape(-1, 1024)
    assert not vec[0].any()
    look = inv.ravel()[np.searchsorted(np.r_[0, ix + 1], pick)].astype("i")
    assert np.array_equal(look > 0, pick > 0)
    ids = ids[["ticker", "T", "D", "y", "ret", "next_total", "next_q"]].copy()
    ids.insert(0, "dataset", ds)
    ids["split"] = np.array(["train", "dev", "test"])[split]
    ids["selected"] = (look != 0).sum(1)
    k = dest / f"{ds}_keys.csv"
    ids.to_csv(k, index=False)
    target = dest / f"{ds}.npz"
    np.savez(
        target,
        price=x,
        valid=np.ones(x.shape[:2], bool),
        lookup=look,
        vectors=vec,
        y=ids.y.values.astype("int64"),
        split=split,
    )
    info.update(
        keys_sha256=sha(k),
        data_sha256=sha(target),
        vec=len(vec) - 1,
        chosen_sha=sha(dest / f"{ds}_chosen.parquet"),
    )
    (dest / f"{ds}.json").write_text(json.dumps(info, indent=2))
    print(ds, info["splits"], info["vec"], info["empty"], info["cross"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ["source", "previous", "temp"]:
        p.add_argument(key, type=Path)
    p.add_argument("datasets", nargs="*")
    p.add_argument("--persistent", action="store_true")
    a = p.parse_args()
    for ds in a.datasets or DS:
        build(ds, a.source, a.previous, a.temp, a.persistent)
