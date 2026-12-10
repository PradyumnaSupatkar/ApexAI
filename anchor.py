"""Session anchor: condition the lap model on the car's real pace in the same session.

The first model (v1) generated laps from labels only. It had no information about the session's
pace (fuel, track evolution, wind, temperature), while the car_only baseline uses a real lap
from the same session. The anchor model gets that information explicitly:

  input      a reference lap: a real lap of the other driver of the same car in the same session,
             concatenated to the noisy lap as extra channels (laps are aligned by distance), plus
             the reference driver's identity (so the model can take the teammate's style out and
             put the driver's style in)
  training   each train lap is paired with one of the teammate's REF_WINDOW laps nearest in lap
             number (similar fuel, tyres and track state), drawn at random each time it is seen;
             laps whose car had no other driver in that session are not used
  test       the reference is the teammate's representative lap (fastest in qualifying, median in
             the race): exactly the lap the car_only baseline uses, so the comparison stays fair
  guidance   classifier-free guidance on the driver label only; the reference, car and all other
             conditions are never dropped. Guidance 0 = the reference adjusted with no driver
             information (an ablation: does the driver embedding add anything?)
  residual   optional (--residual): predict lap - reference (scaled), not the whole lap

The question becomes: does adding the driver's embedding move the teammate's lap towards the
driver's real lap?
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

import data

REF_WINDOW = 3


def reference_candidates(index: pd.DataFrame, window: int = REF_WINDOW) -> list[np.ndarray]:
    """For each row of `index` (positional), the positions of up to `window` laps of other drivers of
    the same car in the same session, nearest in lap number. Empty where there is none."""
    out = [np.empty(0, dtype=np.int64)] * len(index)
    drv = index["driver"].to_numpy()
    lapno = index["lap_number"].to_numpy(dtype=float)
    for _, g in index.groupby(["tag", "team_season"]).indices.items():
        g = np.asarray(g)
        if len(set(drv[g])) < 2:
            continue
        for i in g:
            others = g[drv[g] != drv[i]]
            order = np.argsort(np.abs(lapno[others] - lapno[i]), kind="stable")
            out[i] = others[order[:window]]
    return out


class AnchorDataset(Dataset):
    """Laps with a teammate reference lap. Items: those of data.LapDataset plus 'ref' (raw lap
    [256, C]) and 'ref_driver' (driver label of the reference). fixed=True always takes the
    nearest reference (deterministic, for validation)."""

    def __init__(self, index: pd.DataFrame, vocabs: dict, window: int = REF_WINDOW, fixed: bool = False, seed: int = 0):
        self.base = data.LapDataset(index, vocabs)
        self.cands = reference_candidates(self.base.index, window)
        self.keep = np.array([i for i, c in enumerate(self.cands) if len(c)], dtype=np.int64)
        self.fixed = fixed
        self.rng = np.random.default_rng(seed)
        self.x = self.base.x[torch.from_numpy(self.keep)]   # targets, for channel statistics

    def restrict(self, n: int, seed: int = 0) -> "AnchorDataset":
        """Keep a random subset of n laps (smoke tests, a fixed validation subset)."""
        if n and n < len(self.keep):
            self.keep = np.sort(np.random.default_rng(seed).choice(self.keep, n, replace=False))
            self.x = self.base.x[torch.from_numpy(self.keep)]
        return self

    def __len__(self):
        return len(self.keep)

    def ref_of(self, k: int) -> int:
        c = self.cands[self.keep[k]]
        return int(c[0] if self.fixed else c[self.rng.integers(len(c))])

    def __getitem__(self, k):
        i = int(self.keep[k])
        item = self.base[i]
        j = self.ref_of(k)
        item["ref"] = self.base.x[j].float()
        item["ref_driver"] = self.base.labels["driver"][j]
        return item

    def conditions(self, rows) -> dict:
        """Labels and references for a list of positions (fixed: nearest reference)."""
        rows = list(rows)
        c = self.base.conditions([int(self.keep[k]) for k in rows])
        js = [int(self.cands[self.keep[k]][0]) for k in rows]
        c["ref"] = self.base.x[js].float()
        c["ref_driver"] = self.base.labels["driver"][js]
        return c


def residual_std(ds: AnchorDataset, mean: torch.Tensor, std: torch.Tensor, n: int = 4096, seed: int = 0) -> torch.Tensor:
    """Per-channel std of (lap - reference) in the standardised space, over a sample of pairs."""
    rng = np.random.default_rng(seed)
    ks = rng.choice(len(ds), min(n, len(ds)), replace=False)
    x = torch.stack([ds.base.x[int(ds.keep[k])].float() for k in ks])
    r = torch.stack([ds.base.x[ds.ref_of(int(k))].float() for k in ks])
    d = ((x - mean) / std - (r - mean) / std).reshape(-1, x.shape[-1])
    return d.std(0).clamp_min(1e-3)


def eval_extra(model, cs: pd.DataFrame, laps: np.ndarray, pos: dict, mean: torch.Tensor, std: torch.Tensor,
               vocab_driver):
    """For evaluate.generate: per case, the teammate's representative lap (cs['mate'], the car_only
    lap) as the reference, standardised, and its driver label."""
    refs = torch.from_numpy(np.stack([laps[pos[m]] for m in cs["mate"]])).float()
    refs = (refs - mean.cpu()) / std.cpu()
    ids = torch.from_numpy(vocab_driver.encode([cs_driver for cs_driver in cs["mate_driver"]]))

    def extra(rows: np.ndarray) -> dict:
        r = torch.from_numpy(np.asarray(rows))
        return {"ref": refs[r], "ref_driver": ids[r]}
    return extra
