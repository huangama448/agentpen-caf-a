# Codex: reproduce the legacy summary including the archived deterministic B4 row.
import json
import tempfile
from pathlib import Path
from zipfile import ZipFile
import pandas as pd
from scripts.stock_review import load, archive
from scripts.local_report import table
from scripts.c_pipeline import FROZEN, require


def main():
    key, ps = load()
    with tempfile.TemporaryDirectory() as t, ZipFile(archive()) as z:
        for f in ["frozen.json", "reference/A_config.json"]:
            old = json.loads(z.read(f).decode("utf-8-sig"))
            mismatch = [k for k, v in FROZEN.items() if k in old and old[k] != v]
            print(f, "mismatches:", mismatch, "extra configured keys:", sorted(set(FROZEN)-set(old)))
            require(not mismatch, f)
        dest = Path(t)/"US_test"
        b4 = json.loads(z.read("reference/B4_US_test.json"))
        require(b4["n"] == len(key), "archived B4 count")
        b4["mode"] = "historical summary only"
        table(dest, {m: {i: key.reset_index().assign(prediction=p)
                         for i, p in enumerate(v)} for m, v in ps.items()}, b4)
        for name, idx in [("summary", ["model"]), ("significance", ["baseline", "candidate", "method"])]:
            f = dest/(name+".csv")
            a = pd.read_csv(f).set_index(idx).sort_index()
            b = pd.read_csv(z.open("US_test/"+f.name)).set_index(idx).sort_index()
            pd.testing.assert_frame_equal(a[b.columns], b, atol=1e-12, rtol=1e-12)
            print("Verified local_report.table", name, len(a))


if __name__ == "__main__":
    main()
