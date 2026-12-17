from experiment import *
from train import AgentPEN, batch, objective
from prepare import cohort
import pandas as pd

torch.set_num_threads(2)
tests = []
for ds in DS:
    data, rows, meta = getdata(ds)
    frame = pd.read_parquet(HERE / "data" / f"{ds}_windows.parquet")
    cap, keep, split = cohort(frame[["D", "next_total"]], ds)
    assert np.array_equal(split, data["split"])
    assert frame.loc[keep, "ticker"].tolist() == [r["ticker"] for r in rows]
    assert frame.loc[keep, "D"].tolist() == [r["D"] for r in rows]
    b = pd.read_parquet(HERE / "data" / f"{ds}_chosen.parquet")
    df = pd.DataFrame(rows)
    assert (b.file_date.values < b.assigned.values).all() and (
        b.assigned.values <= df["T"].values[b["sample"]]
    ).all()
    assert (b.q >= 5).all() and len(b) == np.count_nonzero(data["lookup"])
    assert np.array_equal(
        data["lookup"] != 0, np.arange(10) < df.selected.values.astype("i")[:, None]
    )
    assert np.array_equal(frame.loc[keep].y, data["y"])
    for arm in ARMS:
        d = arm_data(arm, data, rows)
        net = AgentPEN(Config(residual=False))
        torch.manual_seed(0)
        sel = np.where(d["split"] == 0)[0][:32]
        target = torch.from_numpy(d["y"][sel])
        out = net(**batch(d, sel), target=target)
        loss, _ = objective(out, target, 0)
        loss.backward()
        assert torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
        assert (arm == "price") == (net.fusion.text.weight.grad.norm().item() == 0)
        if arm == "text":
            assert not out["history"].any()
    info = dict(
        dataset=ds,
        threshold=cap,
        split=meta["splits"],
        checked_slots=len(b),
        future_titles=0,
        label_free_membership=True,
        arms=ARMS,
    )
    print(info, flush=True)
    tests.append(info)
write(HERE / "audit/input_checks.json", tests)
