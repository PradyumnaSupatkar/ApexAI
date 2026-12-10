"""CPU checks for clean.py. Plain script (pytest is not installed); also runs under pytest.

  .venv\\Scripts\\python test_clean.py
"""
from __future__ import annotations

import os
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # CPU only (an empty value is dropped on Windows)

import numpy as np
import pandas as pd

import clean

# Real pole times, to check the cleaned data against reality (fastest kept qualifying lap).
POLES = {"2023_Sakhir_Qualifying": ("VER", 89.708), "2023_Monte-Carlo_Qualifying": ("VER", 71.365),
         "2023_Silverstone_Qualifying": ("VER", 86.720)}
SESSIONS = ["2023_Sakhir_Qualifying", "2023_Sakhir_Race", "2023_Monte-Carlo_Qualifying",
            "2023_Monte-Carlo_Race", "2023_Silverstone_Qualifying", "2023_Silverstone_Race"]


def test_projection_on_a_circle():
    """Points 2 m left of a counter-clockwise circle give lateral +2, and progress matches angle."""
    r = 500.0
    a = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    ref = clean._resample_closed(np.stack([r * np.cos(a), r * np.sin(a), np.zeros_like(a)], 1), clean.REF_POINTS)
    b = np.linspace(0, 2 * np.pi, 256, endpoint=True)[:-1]
    pts = np.stack([(r - 2) * np.cos(b), (r - 2) * np.sin(b), np.zeros_like(b)], 1)[None]  # inside = left
    lat, s = clean.project(np.concatenate([pts, pts[:, :1]], axis=1), ref)
    assert np.allclose(lat, 2.0, atol=0.05), (lat.min(), lat.max())
    assert np.allclose(s[0, :-1], b / (2 * np.pi), atol=2e-3)


def test_flag_periods():
    t = "2023-01-01T12:{:02d}:00+00:00"
    rc = [
        {"date": t.format(0), "message": "YELLOW IN TRACK SECTOR 3", "flag": "YELLOW", "scope": "Sector", "sector": 3},
        {"date": t.format(1), "message": "CLEAR IN TRACK SECTOR 5", "flag": "CLEAR", "scope": "Sector", "sector": 5},
        {"date": t.format(2), "message": "CLEAR IN TRACK SECTOR 3", "flag": "CLEAR", "scope": "Sector", "sector": 3},
        {"date": t.format(10), "message": "SAFETY CAR DEPLOYED", "flag": None, "scope": None, "sector": None},
        {"date": t.format(14), "message": "SAFETY CAR IN THIS LAP", "flag": None, "scope": None, "sector": None},
        {"date": t.format(16), "message": "TRACK CLEAR", "flag": "CLEAR", "scope": "Track", "sector": None},
    ]
    p = clean.flag_periods(rc, pd.Timestamp("2023-01-01T14:00:00+00:00"))
    kinds = [(k, (b - a).total_seconds() / 60) for a, b, k in p]
    assert kinds == [("yellow", 2.0), ("sc", 6.0)], kinds


def test_normalise_roundtrip():
    raw = np.zeros((1, 4, 9), np.float32)
    raw[0, :, 0] = [100, 200, 300, 350]
    raw[0, :, 4] = 12000
    lat = np.array([[1.5, -2.0, 0, 3]], np.float32)
    back = clean.denormalise(clean.normalise(raw, lat))
    assert np.allclose(back["speed"], raw[0, :, 0]) and np.allclose(back["lateral"], lat)


def test_real_sessions():
    """Clean six 2023 sessions into a temporary folder and check the result against reality."""
    present = [s for s in SESSIONS if os.path.exists(os.path.join(clean.PROC, s + ".npz"))]
    assert present, "no 2023 sessions in data/processed"
    with tempfile.TemporaryDirectory() as tmp:
        allm, removed, lat = run_subset(present, tmp)
        # every lap gets exactly one label, counts add up
        assert removed[clean.FILTERS + ["kept"]].sum(axis=1).equals(allm.groupby("tag").size().loc[removed.index])
        for tag in present:
            with np.load(os.path.join(tmp, tag + ".npz")) as d:
                laps, xyz, s = d["laps"], d["xyz_m"], d["s_ref"]
            meta = pd.read_csv(os.path.join(tmp, tag + ".csv"))
            dry = meta[meta["split"] == "dry"]
            assert laps.shape == (len(dry), 256, len(clean.NORM_CHANNELS)), (tag, laps.shape)
            assert np.isfinite(laps).all() and np.isfinite(xyz).all()
            assert not dry["pit_in"].any() and not dry["pit_out"].any()
            assert laps[:, :, 0].max() < 1.05 and laps[:, :, 1].min() >= 0 and laps[:, :, 2].max() <= 1
            lat_m = laps[:, :, -1] * clean.SCALE["lateral"]
            assert np.median(np.abs(lat_m)) < 1.5, (tag, np.median(np.abs(lat_m)))
            assert np.percentile(np.abs(lat_m), 99) < 8, (tag, np.percentile(np.abs(lat_m), 99))
            assert (np.diff(np.unwrap(s * 2 * np.pi, axis=1), axis=1) > -0.05).mean() > 0.99  # progress moves forward
            if tag in POLES:
                drv, pole = POLES[tag]
                best = dry.loc[dry["lap_time"].idxmin()]
                assert best["driver"] == drv and abs(best["lap_time"] - pole) < 0.01, (tag, best["driver"],
                                                                                      best["lap_time"])
            if "Race" in tag:
                assert (dry["lap_number"] > 1).all()
        print(removed.to_string())
        print(lat.round(2).to_string())


def run_subset(tags, out_dir):
    """clean.run over exactly these tags (run() filters by prefix, so filter the glob here)."""
    orig = clean.glob.glob
    clean.glob.glob = lambda pattern: [os.path.join(clean.PROC, t + ".npz") for t in tags]
    try:
        return clean.run(out_dir=out_dir, report_path=None, verbose=False)
    finally:
        clean.glob.glob = orig


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
