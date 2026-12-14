"""Shared compact arrays for C's training; million-row GTE stays memory-mapped."""
from __future__ import annotations
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from .contracts import COLUMNS_C, Q1_COLUMNS, validate_complexity, validate_embeddings, validate_headlines, require
from .build_dataset import split_for_date


def validate_samples(samples, headlines):
    required = {"sid", "ticker", "T", "split", "y", "price_feat", "hids", "day_idx", "mask"}
    require(required.issubset(samples), "samples: missing fields")
    require(samples.sid.notna().all() and samples.sid.is_unique, "samples: duplicate/null sid")
    lookup = pd.Index(headlines.hid)
    ticker, dates = headlines.ticker.to_numpy(), headlines.date.to_numpy()
    temporal_columns = {'sample_variant', 'target_date', 'asof_date', 'time_mask', 'auxiliary_y', 'auxiliary_mask'}
    temporal = bool(temporal_columns.intersection(samples.columns))
    require(not temporal or temporal_columns.issubset(samples.columns), 'samples: incomplete calendar input contract')
    for row in samples.itertuples(index=False):
        expected = split_for_date(row.T)
        require(expected is not None, "samples: target date outside course data range")
        require(row.split == expected and row.y in (0, 1), "samples: invalid split/label")
        require(len(row.price_feat) == 15 and np.isfinite(row.price_feat).all(), "samples: invalid five-day price features")
        require(len(row.hids) == len(row.day_idx) == len(row.mask) == 10, "samples: slots must have length 10")
        valid = np.asarray(row.mask)
        day = np.asarray(row.day_idx)
        require(np.isin(valid, [0, 1]).all() and np.isin(day, range(5)).all(), "samples: invalid mask/day_idx")
        valid = valid.astype(bool)
        hids = np.asarray(row.hids, dtype=object)
        require((hids[~valid] == "").all() and (day[~valid] == 0).all(), "samples: malformed padding")
        active = hids[valid]
        require(len(set(active)) == len(active), "samples: repeated active headline")
        idx = lookup.get_indexer(active)
        require((idx >= 0).all(), "samples: unknown headline ID")
        require((ticker[idx] == row.ticker).all(), "samples: wrong headline ticker")
        require((dates[idx] <= row.T).all(), "samples: future headline leak")
        if temporal:
            require(row.sample_variant == 'US-stocknet-rel8-aligned-v1', 'samples: unknown temporal variant')
            require(row.target_date == row.T and row.asof_date < row.T, 'samples: wrong prediction/cutoff dates')
            tm = np.asarray(row.time_mask)
            require(tm.shape == (5,) and np.isin(tm, [0, 1]).all(), 'samples: invalid time_mask')
            n = int(tm.sum())
            require(n >= 1 and tm.tolist() == [1]*n + [0]*(5-n), 'samples: time_mask must be valid prefix')
            require((day[valid] < n).all(), 'samples: news points to padded step')
            require((np.asarray(row.price_feat).reshape(5, 3)[n:] == 0).all(), 'samples: nonzero price padding')
            require(list(row.auxiliary_mask) == [1]*(n-1)+[0]*(6-n), 'samples: auxiliary uses main target/padding')
            require(len(row.auxiliary_y) == 5 and np.isin(row.auxiliary_y, [0, 1]).all(), 'samples: invalid auxiliary labels')
            lower = (date.fromisoformat(row.T) - timedelta(days=5)).isoformat()
            require(((dates[idx] >= lower) & (dates[idx] < row.T)).all(), 'samples: calendar-window news leak')


class MarketData:
    def __init__(self, directory, sample_file="samples.parquet", use_news=True,
                 use_complexity=False, complexity_file="complexity.parquet", shuffle_complexity=False,
                 seed=2026, smoke=False, asset_directory=None):
        self.directory = Path(directory)
        self.asset_directory = Path(asset_directory) if asset_directory is not None else self.directory
        if not smoke and (self.directory / "SYNTHETIC_ONLY.json").exists():
            raise ValueError("Synthetic fixture workspace is forbidden for formal experiments")
        if not smoke and "tmp" in sample_file:
            raise ValueError("Temporary samples require --smoke")
        self.headlines = pd.read_parquet(self.asset_directory / "headlines.parquet")
        validate_headlines(self.headlines)
        self.samples = pd.read_parquet(self.directory / sample_file)
        validate_samples(self.samples, self.headlines)
        self.embedding = self.complexity = self.direction = None
        self.hid_index = pd.Index(self.headlines.hid)
        self.embedding_rows = np.arange(len(self.headlines), dtype=np.int64)
        if use_news:
            validate_embeddings(self.asset_directory / "emb", self.headlines, check_finite=False)
            self.embedding = np.load(self.asset_directory / "emb/gte.npy", mmap_mode="r")
            index = json.loads((self.asset_directory / "emb/hid_index.json").read_text(encoding="utf-8"))
            self.embedding_rows = np.fromiter((index[h] for h in self.headlines.hid), dtype=np.int64)
        if use_complexity:
            frame = pd.read_parquet(self.asset_directory / complexity_file)
            validate_complexity(frame, self.headlines, "rho0" in complexity_file)
            frame = frame.set_index("hid").loc[self.headlines.hid]
            self.complexity = frame[COLUMNS_C].to_numpy(np.float32)
            self.complexity[:, 3] /= 10.
            self.direction = frame[Q1_COLUMNS].to_numpy(np.float32)
            if shuffle_complexity:
                # Preserve split boundaries: test/validation features never enter training.
                rng = np.random.default_rng(seed)
                for split in ("train", "val", "test"):
                    rows = np.flatnonzero(self.headlines.split.to_numpy() == split)
                    self.complexity[rows] = self.complexity[rng.permutation(rows)].copy()
        # Vectorized SID/slot lookup once, not millions of Python dictionaries.
        slot_ids = np.asarray(self.samples.hids.tolist(), dtype=object)
        self.slots = self.hid_index.get_indexer(slot_ids.ravel()).reshape(-1, 10)
        self.price = np.asarray(self.samples.price_feat.tolist(), dtype=np.float32).reshape(-1, 5, 3)
        self.mask = np.asarray(self.samples["mask"].tolist(), dtype=bool)
        self.day_idx = np.asarray(self.samples.day_idx.tolist(), dtype=np.int64)
        self.labels = self.samples.y.to_numpy(np.int64)
        self.temporal = {}
        if 'time_mask' in self.samples:
            for key, dtype in (('time_mask', bool), ('auxiliary_y', np.int64), ('auxiliary_mask', bool)):
                self.temporal[key] = np.asarray(self.samples[key].tolist(), dtype=dtype)

    def split(self, name):
        rows = np.flatnonzero(self.samples.split.to_numpy() == name)
        if not len(rows):
            raise ValueError(f"No {name} samples")
        return StockSplit(self, rows)

    def close(self):
        embedding = getattr(self, "embedding", None)
        mapping = getattr(embedding, "_mmap", None)
        if mapping is not None and not mapping.closed:
            mapping.close()
        self.embedding = None

    def __del__(self):
        self.close()


class StockSplit(Dataset):
    def __init__(self, store, rows):
        self.store, self.rows = store, rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, item):
        store, row = self.store, int(self.rows[item])
        valid = store.mask[row]
        ids = store.slots[row, valid]
        sample = store.samples.iloc[row]
        result = {"price": torch.from_numpy(store.price[row]), "day_idx": torch.from_numpy(store.day_idx[row]),
                  "mask": torch.from_numpy(valid), "y": torch.tensor(store.labels[row], dtype=torch.long),
                  "sid": sample.sid, "ticker": sample.ticker, "T": sample["T"],
                  "hids": json.dumps(list(sample.hids), ensure_ascii=False)}
        result.update({k: torch.from_numpy(v[row]) for k, v in store.temporal.items()})
        embedding = np.zeros((10, 1024), dtype=np.float32)
        if store.embedding is not None:
            embedding[valid] = store.embedding[store.embedding_rows[ids]]
            if not np.isfinite(embedding).all():
                raise ValueError(f"Non-finite embeddings in {sample.sid}")
        result["embeddings"] = torch.from_numpy(embedding)
        if store.complexity is not None:
            c, delta = np.zeros((10, 4), np.float32), np.zeros((10, 3), np.float32)
            c[valid], delta[valid] = store.complexity[ids], store.direction[ids]
            result.update(complexity=torch.from_numpy(c), direction=torch.from_numpy(delta))
        return result
