"""Shared compact arrays for C's training; million-row GTE stays memory-mapped."""
from __future__ import annotations
import json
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


class MarketData:
    def __init__(self, directory, sample_file="samples.parquet", use_news=True,
                 use_complexity=False, complexity_file="complexity.parquet", shuffle_complexity=False,
                 seed=2026, smoke=False, exclude_test=False):
        self.directory = Path(directory)
        if not smoke and (self.directory / "SYNTHETIC_ONLY.json").exists():
            raise ValueError("Synthetic fixture workspace is forbidden for formal experiments")
        if not smoke and "tmp" in sample_file:
            raise ValueError("Temporary samples require --smoke")
        self.headlines = pd.read_parquet(self.directory / "headlines.parquet")
        validate_headlines(self.headlines)
        # Codex: filter validation-only cohorts before materializing windows.
        filters = [("split", "in", ["train", "val"])] if exclude_test else None
        self.samples = pd.read_parquet(self.directory / sample_file, filters=filters)
        validate_samples(self.samples, self.headlines)
        self.embedding = self.complexity = self.direction = None
        self.hid_index = pd.Index(self.headlines.hid)
        self.embedding_rows = np.arange(len(self.headlines), dtype=np.int64)
        if use_news:
            validate_embeddings(self.directory / "emb", self.headlines, check_finite=False)
            self.embedding = np.load(self.directory / "emb/gte.npy", mmap_mode="r")
            index = json.loads((self.directory / "emb/hid_index.json").read_text(encoding="utf-8"))
            self.embedding_rows = np.fromiter((index[h] for h in self.headlines.hid), dtype=np.int64)
        if use_complexity:
            frame = pd.read_parquet(self.directory / complexity_file)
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


def cached_loaders(store, device, batch_size, generator, zero_text=False, include_test=False):
    """Keep one compact embedding table on device. Sample indices as in DataLoader."""
    from torch.utils.data import DataLoader
    emb = None if zero_text or store.embedding is None else torch.tensor(store.embedding, device=device)
    valid = store.mask
    slots = store.slots
    index = torch.as_tensor(store.embedding_rows[slots], device=device)
    arrays = dict(price=store.price, mask=valid, day_idx=store.day_idx)
    if store.complexity is not None:
        for key, table in [('complexity', store.complexity), ('direction', store.direction)]:
            arrays[key] = table[slots]
            arrays[key][~valid] = 0
    arrays = {k: torch.as_tensor(v, device=device) for k, v in arrays.items()}
    samples = store.samples
    meta = {k: samples[k].tolist() for k in ('sid', 'ticker', 'T')}
    meta['hids'] = [json.dumps(list(h), ensure_ascii=False) for h in samples.hids]

    def batch(rows):
        ids = torch.as_tensor(rows, device=device)
        result = {k: v[ids] for k, v in arrays.items()}
        result['embeddings'] = (torch.zeros((len(rows),10,1024),device=device) if emb is None
                                else emb[index[ids]].float().masked_fill_(~result['mask'][..., None], 0))
        result['y'] = torch.from_numpy(store.labels[rows])
        result.update({k: [v[i] for i in rows] for k, v in meta.items()})
        return result

    loaders = (DataLoader(store.split('train').rows, batch_size=batch_size, shuffle=True,
                       generator=generator, collate_fn=batch),
            DataLoader(store.split('val').rows, batch_size=batch_size, collate_fn=batch))
    if include_test:
        loaders += (DataLoader(store.split('test').rows, batch_size=batch_size, collate_fn=batch),)
    return loaders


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
