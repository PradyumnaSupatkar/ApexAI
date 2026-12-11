"""Model inputs: clean laps [256, C] with their condition labels.

Conditions: driver, team_season (e.g. "Ferrari 2025"), circuit, compound, session type, and
tyre age (a number). Vocabularies are built from the train split only. Index 0 of every
vocabulary is UNK: labels never seen in train map to it, and classifier-free guidance
training replaces labels with it at random (see `drop_conditions`).

  import cpu_guard; from data import load_split, LapDataset
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

ROOT = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(ROOT, "data", "clean")
INDEX = os.path.join(ROOT, "data", "splits", "laps.csv")
VOCAB = os.path.join(ROOT, "data", "splits", "vocab.json")

UNK = "<unk>"
COND_FIELDS = ["driver", "team_season", "circuit", "compound", "session"]
CHANNELS = ["speed", "throttle", "brake", "gear", "rpm", "drs", "lateral"]
TYRE_AGE_MAX = 40.0


def load_split(name: str | list[str] | None = None, index_path: str = INDEX) -> pd.DataFrame:
    d = pd.read_csv(index_path)
    if name is None:
        return d
    names = [name] if isinstance(name, str) else name
    return d[d["split"].isin(names)].reset_index(drop=True)


class Vocab:
    def __init__(self, tokens: list[str]):
        self.itos = [UNK] + sorted(t for t in set(tokens) if t != UNK)
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, values) -> np.ndarray:
        return np.array([self.stoi.get(str(v), 0) if pd.notna(v) else 0 for v in values], dtype=np.int64)


def build_vocabs(train: pd.DataFrame) -> dict[str, Vocab]:
    assert set(train["split"]) == {"train"}, "vocabularies come from the train split only"
    return {f: Vocab(train[f].dropna().astype(str).tolist()) for f in COND_FIELDS}


def save_vocabs(v: dict[str, Vocab], path: str = VOCAB):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({k: x.itos for k, x in v.items()}, f, indent=1)


def load_vocabs(path: str = VOCAB) -> dict[str, Vocab]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    out = {}
    for k, itos in raw.items():
        v = Vocab([])
        v.itos, v.stoi = itos, {t: i for i, t in enumerate(itos)}
        out[k] = v
    return out


def load_laps(index: pd.DataFrame, clean_dir: str = CLEAN) -> np.ndarray:
    """Laps for the rows of an index, in its order, as float32 [n, 256, C]. Each npz is opened once."""
    out = None
    for tag, g in index.groupby("tag", sort=False):
        with np.load(os.path.join(clean_dir, tag + ".npz")) as z:
            arr = z["laps"][g["row"].to_numpy()]
        if out is None:
            out = np.empty((len(index),) + arr.shape[1:], np.float32)
        out[index.index.get_indexer(g.index)] = arr
    return out


class LapDataset(Dataset):
    """Items: x [256, C] float32, labels per COND_FIELDS (int64), tyre_age in [0, 1], tyre_known."""

    def __init__(self, index: pd.DataFrame, vocabs: dict[str, Vocab], clean_dir: str = CLEAN):
        self.index = index.reset_index(drop=True)
        self.vocabs = vocabs
        self.x = torch.from_numpy(load_laps(self.index, clean_dir)).to(torch.float16)  # halves memory
        self.labels = {f: torch.from_numpy(vocabs[f].encode(self.index[f])) for f in COND_FIELDS}
        age = self.index["tyre_age"].to_numpy(dtype=float)
        self.tyre_known = torch.from_numpy(~np.isnan(age))
        self.tyre_age = torch.from_numpy(np.clip(np.nan_to_num(age, nan=0.0), 0, TYRE_AGE_MAX) / TYRE_AGE_MAX).float()

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        item = {f: self.labels[f][i] for f in COND_FIELDS}
        item["x"] = self.x[i].float()
        item["tyre_age"] = self.tyre_age[i]
        item["tyre_known"] = self.tyre_known[i]
        return item

    def conditions(self, rows) -> dict:
        """Labels for a list of rows, batched (for sampling the model at those conditions)."""
        rows = torch.as_tensor(rows)
        c = {f: self.labels[f][rows] for f in COND_FIELDS}
        c["tyre_age"], c["tyre_known"] = self.tyre_age[rows], self.tyre_known[rows]
        return c


def drop_conditions(batch: dict, p: float, generator: torch.Generator | None = None,
                    fields: list | None = None) -> dict:
    """Classifier-free guidance dropout. fields None (v1): each label independently becomes UNK with
    probability p, and with probability p all of them do at once (so the model also learns the
    unconditional lap). With a list of fields (e.g. ["driver"] for the anchor model), only those are
    dropped, each with probability p; everything else is always kept. "tyre" = tyre age."""
    out = dict(batch)
    n = batch["driver"].shape[0]
    if fields is None:
        all_drop = torch.rand(n, generator=generator) < p
        fields = list(COND_FIELDS) + ["tyre"]
    else:
        all_drop = torch.zeros(n, dtype=torch.bool)
    for f in fields:
        drop = ((torch.rand(n, generator=generator) < p) | all_drop).to(batch["driver"].device)
        if f == "tyre":
            out["tyre_known"] = batch["tyre_known"] & ~drop
        else:
            out[f] = torch.where(drop, torch.zeros_like(batch[f]), batch[f])
    return out


def encode_conditions(vocabs: dict[str, Vocab], n: int = 1, tyre_age: float | None = None, **labels) -> dict:
    """Condition batch from strings, e.g. encode_conditions(v, driver="HAM", team_season="Ferrari 2025", ...)."""
    c = {f: torch.full((n,), int(vocabs[f].encode([labels.get(f)])[0]), dtype=torch.long) for f in COND_FIELDS}
    known = tyre_age is not None
    c["tyre_age"] = torch.full((n,), min(max(tyre_age or 0.0, 0), TYRE_AGE_MAX) / TYRE_AGE_MAX)
    c["tyre_known"] = torch.full((n,), known, dtype=torch.bool)
    return c
