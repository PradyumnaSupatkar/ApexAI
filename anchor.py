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

  wide       (v2b, --wide p) with probability p the reference is any of the teammate's laps in the
             session instead of a near one, so the model sees references from other phases of the
             session (fuel, tyres)
  ref_meta   (v2b, --ref-meta) the model also gets where the target and the reference sit in the
             session (lap numbers, their gap) and the reference's tyre age and compound, so it can
             correct a reference from another phase instead of copying its pace. These are query
             conditions like tyre age; at test the reference is still the car_only lap.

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


LAP_SCALE, GAP_SCALE = 70.0, 30.0


def meta_arrays(index: pd.DataFrame) -> dict:
    """Per row: lap number, tyre age (0 where unknown), age known, compound label source."""
    age = index["tyre_age"].to_numpy(dtype=float)
    return {"lap": index["lap_number"].to_numpy(dtype=np.float32), "age": np.nan_to_num(age, nan=0.0).astype(np.float32),
            "known": (~np.isnan(age)).astype(np.float32)}


def ref_meta(lap_t, lap_r, age_r, known_r):
    """Metadata vector [.., diffusion.META_DIM] (numpy or torch, broadcasting): target lap number,
    reference lap number, their gap, reference tyre age, whether it is known."""
    stack = torch.stack if isinstance(lap_t, torch.Tensor) else (lambda xs, dim: np.stack(xs, axis=dim))
    return stack([lap_t / LAP_SCALE, lap_r / LAP_SCALE, (lap_t - lap_r) / GAP_SCALE,
                  np.clip(age_r, 0, data.TYRE_AGE_MAX) / data.TYRE_AGE_MAX if not isinstance(age_r, torch.Tensor)
                  else age_r.clamp(0, data.TYRE_AGE_MAX) / data.TYRE_AGE_MAX, known_r], -1)


def reference_candidates(index: pd.DataFrame, window: int | None = None) -> list[np.ndarray]:
    """For each row of `index` (positional), the positions of the laps of other drivers of the same
    car in the same session, sorted by distance in lap number (all of them, or the first `window`).
    Empty where there is none."""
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
            out[i] = others[order[:window]] if window else others[order]
    return out


class AnchorDataset(Dataset):
    """Laps with a teammate reference lap. Items: those of data.LapDataset plus 'ref' (raw lap
    [256, C]) and 'ref_driver' (driver label of the reference). fixed=True always takes the
    nearest reference (deterministic, for validation)."""

    def __init__(self, index: pd.DataFrame, vocabs: dict, window: int = REF_WINDOW, fixed: bool = False, seed: int = 0,
                 wide: float = 0.0):
        self.base = data.LapDataset(index, vocabs)
        self.cands = reference_candidates(self.base.index)   # all teammate laps, nearest first
        self.window, self.wide = window, wide
        self.meta = meta_arrays(self.base.index)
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
        if self.fixed:
            return int(c[0])
        if self.wide and self.rng.random() < self.wide:
            return int(c[self.rng.integers(len(c))])
        return int(c[self.rng.integers(min(len(c), self.window))])

    def _ref_items(self, i: int, j: int) -> dict:
        m = self.meta
        return {"ref": self.base.x[j].float(), "ref_driver": self.base.labels["driver"][j],
                "ref_compound": self.base.labels["compound"][j],
                "ref_meta": torch.from_numpy(ref_meta(m["lap"][i], m["lap"][j], m["age"][j], m["known"][j]).astype(np.float32))}

    def __getitem__(self, k):
        i = int(self.keep[k])
        item = self.base[i]
        item.update(self._ref_items(i, self.ref_of(k)))
        return item

    def conditions(self, rows) -> dict:
        """Labels and references for a list of positions (fixed: nearest reference)."""
        rows = list(rows)
        c = self.base.conditions([int(self.keep[k]) for k in rows])
        items = [self._ref_items(int(self.keep[k]), int(self.cands[self.keep[k]][0])) for k in rows]
        for key in items[0]:
            c[key] = torch.stack([it[key] for it in items])
        return c


def padded_candidates(ds: "AnchorDataset") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference candidates of the kept laps (nearest first) as a padded [n_keep, max] tensor of base
    positions, with the number of all candidates and of the near ones (for drawing on the GPU)."""
    c = [ds.cands[i] for i in ds.keep]
    w = max(len(x) for x in c)
    pad = np.zeros((len(c), w), dtype=np.int64)
    for k, x in enumerate(c):
        pad[k, :len(x)] = x
        pad[k, len(x):] = x[0]
    n_all = torch.tensor([len(x) for x in c])
    return torch.from_numpy(pad), n_all, n_all.clamp(max=ds.window)


def residual_std(ds: AnchorDataset, mean: torch.Tensor, std: torch.Tensor, n: int = 4096, seed: int = 0) -> torch.Tensor:
    """Per-channel std of (lap - reference) in the standardised space, over a sample of pairs."""
    rng = np.random.default_rng(seed)
    ks = rng.choice(len(ds), min(n, len(ds)), replace=False)
    x = torch.stack([ds.base.x[int(ds.keep[k])].float() for k in ks])
    r = torch.stack([ds.base.x[ds.ref_of(int(k))].float() for k in ks])
    d = ((x - mean) / std - (r - mean) / std).reshape(-1, x.shape[-1])
    return d.std(0).clamp_min(1e-3)


def eval_extra(model, cs: pd.DataFrame, laps: np.ndarray, pos: dict, mean: torch.Tensor, std: torch.Tensor,
               vocabs: dict, index: pd.DataFrame):
    """For evaluate.generate: per case, the teammate's representative lap (cs['mate'], the car_only
    lap) as the reference, standardised, its driver label and (ref_meta models) its metadata
    relative to the target lap (cs rows)."""
    refs = torch.from_numpy(np.stack([laps[pos[m]] for m in cs["mate"]])).float()
    refs = (refs - mean.cpu()) / std.cpu()
    mates = index.loc[cs["mate"].to_numpy()]
    out = {"ref": refs, "ref_driver": torch.from_numpy(vocabs["driver"].encode(mates["driver"])),
           "ref_compound": torch.from_numpy(vocabs["compound"].encode(mates["compound"]))}
    mi, mr = meta_arrays(cs), meta_arrays(mates)
    out["ref_meta"] = torch.from_numpy(ref_meta(mi["lap"], mr["lap"], mr["age"], mr["known"]).astype(np.float32))

    def extra(rows: np.ndarray) -> dict:
        r = torch.from_numpy(np.asarray(rows))
        return {k: v[r] for k, v in out.items()}
    return extra
