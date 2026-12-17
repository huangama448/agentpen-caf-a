"""Fill missing exact English title vectors with the same GTE encoder as in the first run."""

from pathlib import Path
import argparse
import pandas as pd
from encode_ap import main, AP
import encode_ap


def run(score, previous, tmp, device):
    news = pd.read_parquet(score / "input/AgentPEN-US_Qwen3-4B.parquet")
    known = pd.read_parquet(previous / "cache" / f"{AP}_articles.parquet")
    h = (
        news.loc[
            ~news.misdated_future & news.relevance.ge(5) & ~news.text.isin(known.text),
            ["hid", "text"],
        ]
        .drop_duplicates("text")
        .reset_index(drop=True)
    )
    h.index += 1
    for name in ["cache", "audit"]:
        (tmp / name).mkdir(parents=True, exist_ok=True)
    h.to_parquet(tmp / "cache" / f"{AP}_articles.parquet")
    encode_ap.HERE = tmp
    print("Additional titles", len(h), flush=True)
    main(score / "gte", device)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for a in ["score", "previous", "tmp"]:
        p.add_argument(a, type=Path)
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    run(a.score, a.previous, a.tmp, a.device)
