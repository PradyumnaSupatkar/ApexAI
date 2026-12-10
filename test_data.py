"""CPU checks for splits.py and data.py.   .venv\\Scripts\\python test_data.py"""
from __future__ import annotations

import os

import cpu_guard  # noqa: F401  (hides the GPU, 4 threads)
import numpy as np
import torch

import data
import splits


def test_splits_have_no_leak():
    d = data.load_split()
    splits.check(d)
    tr = d[d["split"] == "train"]
    for drv, team, yr in splits.TEST_PAIRS + splits.QUARANTINE_PAIRS:
        assert not ((tr["driver"] == drv) & (tr["team"] == team) & (tr["year"] == yr)).any()
    assert not (set(tr["tag"]) & set(d[d["split"] == "val"]["tag"]))


def test_vocab_from_train_only_and_unknown():
    tr = data.load_split("train")
    v = data.build_vocabs(tr)
    assert v["driver"].itos[0] == data.UNK and v["driver"].encode(["NOBODY"])[0] == 0
    # test conditions are all known tokens: the combination is new, not the parts
    for drv, team, yr in splits.TEST_PAIRS:
        assert v["driver"].encode([drv])[0] > 0 and v["team_season"].encode([f"{team} {yr}"])[0] > 0
    try:
        data.build_vocabs(data.load_split(["train", "test"]))
        raise AssertionError("vocab built from test should fail")
    except AssertionError as e:
        assert "train split only" in str(e)


def test_dataset_items_match_files():
    tr = data.load_split("train")
    v = data.build_vocabs(tr)
    sub = tr.sample(300, random_state=0)
    ds = data.LapDataset(sub, v)
    assert len(ds) == 300
    it = ds[5]
    assert it["x"].shape == (256, len(data.CHANNELS)) and it["x"].dtype == torch.float32
    row = ds.index.iloc[5]
    with np.load(os.path.join(data.CLEAN, row["tag"] + ".npz")) as z:
        ref = z["laps"][row["row"]]
    assert np.allclose(it["x"].numpy(), ref, atol=2e-3)  # float16 storage
    assert v["driver"].itos[int(it["driver"])] == row["driver"]
    assert torch.isfinite(ds.x.float()).all()
    batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=64)))
    assert batch["x"].shape == (64, 256, len(data.CHANNELS))


def test_drop_conditions():
    n = 20000
    b = {f: torch.randint(1, 5, (n,)) for f in data.COND_FIELDS}
    b["tyre_age"], b["tyre_known"] = torch.rand(n), torch.ones(n, dtype=torch.bool)
    g = torch.Generator().manual_seed(0)
    out = data.drop_conditions(b, 0.1, g)
    frac = (out["driver"] == 0).float().mean().item()
    assert 0.17 < frac < 0.21, frac   # 1 - 0.9 * 0.9
    all_unk = torch.stack([out[f] == 0 for f in data.COND_FIELDS]).all(0).float().mean().item()
    assert 0.08 < all_unk < 0.12, all_unk


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
