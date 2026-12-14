"""Fixed-shape sample loader. GTE is supplied by C; never use random fallback."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .build_dataset import check_no_leak


class StockDataset(Dataset):
    def __init__(self, market_dir: Path, split: str,
                 sample_file: str = "samples.parquet", use_news: bool = True,
                 use_complexity: bool = False):
        market_dir = Path(market_dir)
        self.frame = pd.read_parquet(market_dir / sample_file)
        self.frame = self.frame.loc[self.frame.split == split].reset_index(drop=True)
        if self.frame.empty:
            raise ValueError(f"No {split} samples in {market_dir / sample_file}")
        headlines = pd.read_parquet(market_dir / "headlines.parquet")
        check_no_leak(self.frame, headlines)
        self.records = self.frame.to_dict("records")
        self.embeddings, self.hid_index = None, {}
        self.complexity = None
        if use_news:
            embedding_file = market_dir / "emb/gte.npy"
            index_file = market_dir / "emb/hid_index.json"
            if not embedding_file.exists() or not index_file.exists():
                raise FileNotFoundError(f"C's GTE files are required: {embedding_file}, {index_file}; no random fallback")
            self.embeddings = np.load(embedding_file, mmap_mode="r")
            self.hid_index = json.loads(index_file.read_text(encoding="utf-8"))
            if not isinstance(self.hid_index, dict) or set(self.hid_index) != set(headlines.hid):
                raise ValueError("hid_index must be a complete {hid: row_index} mapping")
            if self.embeddings.shape != (len(headlines), 1024):
                raise ValueError("GTE shape must be [headline_count,1024]")
            indices = list(self.hid_index.values())
            if any(type(x) is not int for x in indices) or set(indices) != set(range(len(headlines))):
                raise ValueError("Embedding indices must be a permutation of all row indices")
            for record in self.records:
                if any(hid and hid not in self.hid_index for hid in record["hids"]):
                    raise ValueError("Selected news missing from GTE index")
        if use_complexity:
            path = market_dir / "complexity.parquet"
            if not path.exists():
                raise FileNotFoundError(f"CAF@B3 requires B's real complexity table: {path}")
            table = pd.read_parquet(path)
            required = {"hid", "relevance", "s_hat_P", "s_hat_Q", "d_hat", "p0_up", "p0_down", "p0_unc",
                        "called", "q1_up", "q1_down", "q1_unc", "source"}
            if not required.issubset(table) or table.hid.duplicated().any() or set(table.hid) != set(headlines.hid):
                raise ValueError("Complexity schema/ID coverage mismatch")
            if not table.source.isin(["probe", "true"]).all() or not table.called.isin([0, 1]).all():
                raise ValueError("Invalid source/called flags")
            for col in ("s_hat_P", "s_hat_Q", "d_hat"):
                values = pd.to_numeric(table[col], errors="coerce").to_numpy(float)
                if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
                    raise ValueError(f"Invalid complexity probabilities: {col}")
            from .build_dataset import validate_p0, validate_relevance
            validate_relevance(headlines, table)
            validate_p0(headlines, table)
            called = table.called.to_numpy(bool)
            q = table[["q1_up", "q1_down", "q1_unc"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)[called]
            if q.size and (not np.isfinite(q).all() or not np.isin(q, [0, 1]).all() or not np.all(q.sum(1) == 1)):
                raise ValueError("Called headlines require one-hot Q1")
            self.complexity = table.set_index("hid").to_dict("index")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        embeddings = np.zeros((10, 1024), dtype=np.float32)
        if self.embeddings is not None:
            for position, (hid, mask) in enumerate(zip(row["hids"], row["mask"])):
                if mask:
                    embeddings[position] = self.embeddings[self.hid_index[hid]]
            if not np.isfinite(embeddings).all():
                raise ValueError(f"Non-finite GTE embedding in sample {row['sid']}")
        batch = {"price": torch.tensor(np.asarray(row["price_feat"], dtype=np.float32).reshape(5, 3)),
                "embeddings": torch.from_numpy(embeddings),
                "day_idx": torch.tensor(np.asarray(row["day_idx"]), dtype=torch.long),
                "mask": torch.tensor(np.asarray(row["mask"]), dtype=torch.bool),
                "y": torch.tensor(row["y"], dtype=torch.long),
                "sid": row["sid"], "ticker": row["ticker"], "T": row["T"]}
        if self.complexity is not None:
            complexity = np.zeros((10, 4), dtype=np.float32)
            direction = np.zeros((10, 3), dtype=np.float32)
            called = np.zeros(10, dtype=np.float32)
            for position, (hid, mask) in enumerate(zip(row["hids"], row["mask"])):
                if mask:
                    record = self.complexity[hid]
                    complexity[position] = [record["s_hat_P"], record["s_hat_Q"], record["d_hat"], record["relevance"] / 10]
                    called[position] = record["called"]
                    prefix = "q1" if record["called"] else "p0"
                    direction[position] = [record[f"{prefix}_up"], record[f"{prefix}_down"], record[f"{prefix}_unc"]]
            batch.update({"complexity": torch.from_numpy(complexity), "direction": torch.from_numpy(direction),
                          "called": torch.from_numpy(called)})
        return batch
