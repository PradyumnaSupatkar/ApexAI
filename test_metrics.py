"""CPU checks for metrics.py on real laps.   .venv\\Scripts\\python test_metrics.py"""
from __future__ import annotations

import numpy as np

import data
import metrics

_cache = {}


def sample(n=2000, seed=0):
    if n not in _cache:
        idx = data.load_split("train").sample(n, random_state=seed).reset_index(drop=True)
        _cache[n] = (idx, data.load_laps(idx))
    return _cache[n]


def bands():
    idx, laps = sample()
    return metrics.fit_bands(laps, save=None)   # don't overwrite the real bands file


def test_profile_time_matches_real_lap_time():
    idx, laps = sample()
    t = np.array([metrics.profile_time(metrics.phys(l)["speed"], L) for l, L in zip(laps, idx["lap_length_m"])])
    err = 100 * np.abs(t - idx["lap_time"]) / idx["lap_time"]
    assert np.median(err) < 1.0 and np.percentile(err, 95) < 2.5, (np.median(err), np.percentile(err, 95))


def test_identical_and_shifted():
    idx, laps = sample()
    a, L = laps[0], float(idx["lap_length_m"][0])
    m = metrics.compare(a, a, L, bands())
    assert m["lap_time_s"] == 0 and m["rmse_speed"] == 0 and m["braking_point_m"] == 0 and m["apex_speed_kmh"] == 0
    b = a.copy()
    b[:, 0] += 10 / metrics.SCALE["speed"]
    assert abs(metrics.channel_rmse(b, a)["rmse_speed"] - 10) < 1e-3
    c = a.copy()
    c[:, 2] = np.roll(a[:, 2], -3)            # brake 3 points earlier
    e = metrics.corner_errors(c, a, L)
    assert abs(e["braking_point_m"] - 3 * L / 255) < 0.5 * L / 255 + 1e-6, e


def test_corner_errors_resolve_sub_grid_shifts():
    """A lap shifted by a fraction of a grid point must give about that fraction, not 0 or 1 grid step."""
    idx, laps = sample()
    a, L = laps[1], float(idx["lap_length_m"][1])
    ds = L / 255
    x = np.arange(256)
    for shift in (0.3, 0.5, 1.4):
        b = a.copy()
        b[:, 2] = np.interp(x + shift, x, a[:, 2], period=256)     # brake earlier by `shift` points
        e = metrics.corner_errors(b, a, L)
        assert abs(e["braking_point_m"] - shift * ds) < 0.15 * ds, (shift, e["braking_point_m"] / ds)
    v = np.array([200.0, 120.0, 100.0, 110.0, 180.0])            # minimum between grid points
    assert metrics.apex_speed(np.concatenate([v, np.full(251, 250.0)]), 2) < 100.0


def test_corners_are_plausible():
    idx, laps = sample()
    n = {}
    for circ in ("Monza", "Monte Carlo", "Spielberg"):
        rows = np.where(idx["circuit"] == circ)[0]
        assert len(rows), circ
        n[circ] = int(np.median([len(metrics.main_corners(metrics.phys(laps[r])["speed"])) for r in rows]))
    # Monza: T1, T4, Lesmo 1-2, Ascari, Parabolica; Monaco: many slow corners; Austria: T1, T3, T4 ...
    assert 4 <= n["Monza"] <= 8 and n["Monte Carlo"] >= 8 and 3 <= n["Spielberg"] <= 8, n


def test_realism_real_vs_noise():
    idx, laps = sample()
    b = bands()
    real = np.mean([metrics.realism(l, b)["realism"] for l in laps[:300]])
    rng = np.random.default_rng(0)
    noise = np.mean([metrics.realism(rng.uniform(0, 1, l.shape).astype(np.float32), b)["realism"] for l in laps[:50]])
    assert real > 0.95 and noise < 0.3, (real, noise)


def test_bootstrap_intervals():
    rng = np.random.default_rng(1)
    v = rng.normal(1.0, 1.0, 400)
    m, lo, hi = metrics.bootstrap_mean(v)
    assert lo < m < hi and lo < 1.0 < hi and 0.1 < hi - lo < 0.4, (m, lo, hi)
    assert metrics.bootstrap_mean([2.0, 2.0, 2.0]) == (2.0, 2.0, 2.0)
    a = v + rng.normal(-0.3, 0.1, 400)                 # a is better than v on every case, by ~0.3
    r = metrics.bootstrap_paired(a, v)
    assert r["hi"] < 0 and abs(r["diff"] + 0.3) < 0.05 and r["win_rate"] > 0.95 and r["n"] == 400
    r = metrics.bootstrap_paired([1.0, np.nan, 3.0], [1.5, 2.0, 2.0])
    assert r["n"] == 2 and r["win_rate"] == 0.5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
