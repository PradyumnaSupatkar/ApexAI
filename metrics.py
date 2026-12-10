"""Metrics for comparing a predicted lap with a real one. Used for baselines and the model.

Laps are in the normalised form of data/clean ([256, 7], channels clean.NORM_CHANNELS); the
functions convert to physical units. Points are evenly spaced in distance along the lap, so
point i is at distance i / 255 * lap_length.

  lap_time_error       |t(pred) - t(true)|, both from integrating the speed profile over the
                       same lap length, so it measures speed, not distance noise
  channel_rmse         RMSE along the lap: speed (km/h), throttle (%), brake (%), lateral (m)
  corner_errors        at the main corners of the real lap (speed minima after a drop of at
                       least MIN_DROP km/h): braking point (m) and apex (minimum) speed (km/h),
                       both interpolated between grid points
  realism              share of points that are physically possible: ranges, gear near an
                       integer, RPM/speed ratio inside the band seen in real laps for that gear,
                       no full throttle and full brake together, no gear jump over 2
"""
from __future__ import annotations

import json
import os

import numpy as np

SCALE = {"speed": 360.0, "throttle": 100.0, "brake": 100.0, "gear": 8.0, "rpm": 15000.0, "drs": 1.0,
         "lateral": 10.0}  # same as clean.SCALE
CH = ["speed", "throttle", "brake", "gear", "rpm", "drs", "lateral"]
N = 256
MIN_DROP = 40.0         # km/h of speed lost into a corner for it to count as a main corner
BRAKE_ON = 50.0         # brake channel (%) above which the driver is braking
ROOT = os.path.dirname(os.path.abspath(__file__))
BANDS = os.path.join(ROOT, "data", "splits", "realism_bands.json")


def phys(lap: np.ndarray) -> dict:
    """[256, 7] normalised -> dict of physical channels."""
    return {c: lap[..., i] * SCALE[c] for i, c in enumerate(CH)}


def profile_time(speed_kmh: np.ndarray, lap_length_m: float) -> float:
    v = np.maximum(speed_kmh, 5.0) / 3.6
    ds = lap_length_m / (len(v) - 1)
    return float(np.sum(ds / (0.5 * (v[1:] + v[:-1]))))


def lap_time_error(pred: np.ndarray, true: np.ndarray, lap_length_m: float) -> float:
    return abs(profile_time(phys(pred)["speed"], lap_length_m) - profile_time(phys(true)["speed"], lap_length_m))


def channel_rmse(pred: np.ndarray, true: np.ndarray) -> dict:
    p, t = phys(pred), phys(true)
    return {f"rmse_{c}": float(np.sqrt(np.mean((p[c] - t[c]) ** 2))) for c in ("speed", "throttle", "brake", "lateral")}


def main_corners(speed_kmh: np.ndarray, min_drop: float = MIN_DROP, window: int = 6) -> list[int]:
    """Indices of speed minima that follow a drop of at least min_drop km/h (lap treated as closed)."""
    v = speed_kmh
    n = len(v)
    ext = np.concatenate([v[-30:], v, v[:30]])
    out = []
    for i in range(n):
        j = i + 30
        if v[i] > ext[j - window:j + window + 1].min():
            continue
        if ext[j - 30:j].max() - v[i] < min_drop:
            continue
        if out and i - out[-1] <= window:      # flat minimum: keep the first index
            continue
        out.append(i)
    return out


def _vertex(y0: float, y1: float, y2: float) -> tuple[float, float]:
    """Offset (-0.5..0.5) and value of the extremum of the parabola through (-1, y0), (0, y1), (1, y2)."""
    den = y0 - 2 * y1 + y2
    if abs(den) < 1e-9:
        return 0.0, float(y1)
    off = float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))
    return off, float(y1 - 0.25 * (y0 - y2) * off)


def braking_point(lap_p: dict, corner: int, look_back: int = 30) -> float:
    """Fractional index where braking for this corner starts: where the brake trace crosses
    BRAKE_ON on the rising edge of the last brake-on run before the apex, interpolated linearly
    between the two samples around the crossing. If the brake never reaches BRAKE_ON, the peak of
    speed before the corner, refined by a parabola through its neighbours. Not wrapped to [0, N)."""
    idx = np.arange(corner - look_back, corner + 1) % N
    b = lap_p["brake"][idx]
    on = b > BRAKE_ON
    if on.any():
        k = np.where(on)[0][-1]
        while k > 0 and on[k - 1]:
            k -= 1
        if k == 0:
            return float(corner - look_back)
        b0, b1 = b[k - 1], b[k]
        frac = (BRAKE_ON - b0) / (b1 - b0) if b1 != b0 else 1.0
        return float(corner - look_back + k - 1 + np.clip(frac, 0, 1))
    sp = lap_p["speed"][idx]
    k = int(np.argmax(sp))
    off = _vertex(sp[k - 1], sp[k], sp[k + 1])[0] if 0 < k < len(sp) - 1 else 0.0
    return float(corner - look_back + k + off)


def apex_speed(speed: np.ndarray, corner: int, half: int = 4) -> float:
    """Minimum speed near the corner, refined by a parabola through the minimum and its neighbours."""
    w = np.arange(corner - half, corner + half + 1) % N
    v = speed[w]
    k = int(np.argmin(v))
    if 0 < k < len(v) - 1:
        return min(float(v[k]), _vertex(v[k - 1], v[k], v[k + 1])[1])
    return float(v[k])


def corner_errors(pred: np.ndarray, true: np.ndarray, lap_length_m: float) -> dict:
    """Braking-point (m) and apex-speed (km/h) errors at the main corners of the real lap, both
    located between grid points (linear crossing of the brake threshold, parabolic minimum), so
    the error is not limited to multiples of the grid spacing (lap_length / 255, about 20 m)."""
    p, t = phys(pred), phys(true)
    corners = main_corners(t["speed"])
    if not corners:
        return {"braking_point_m": np.nan, "apex_speed_kmh": np.nan, "braking_point_med_m": np.nan,
                "apex_speed_med_kmh": np.nan, "n_corners": 0}
    ds = lap_length_m / (N - 1)
    bp, ap = [], []
    for c in corners:
        d = (braking_point(p, c) - braking_point(t, c) + N / 2) % N - N / 2  # signed, wraps at the line
        bp.append(abs(d) * ds)
        ap.append(abs(apex_speed(p["speed"], c) - apex_speed(t["speed"], c)))
    # medians over corners as well: a few corners with an ambiguous braking zone (a brake dab,
    # a different brake run picked) give errors of 50+ m and dominate the mean
    return {"braking_point_m": float(np.mean(bp)), "apex_speed_kmh": float(np.mean(ap)),
            "braking_point_med_m": float(np.median(bp)), "apex_speed_med_kmh": float(np.median(ap)),
            "n_corners": len(corners)}


def fit_bands(laps: np.ndarray, save: str | None = BANDS) -> dict:
    """Per gear, the 0.5-99.5 percentile of rpm / speed above 60 km/h, from real (train) laps."""
    p = phys(laps)
    g, v, r = np.round(p["gear"]).ravel(), p["speed"].ravel(), p["rpm"].ravel()
    bands = {}
    for gear in range(1, 9):
        m = (g == gear) & (v > 60)
        if m.sum() > 100:
            ratio = r[m] / v[m]
            bands[str(gear)] = [float(np.percentile(ratio, 0.5)), float(np.percentile(ratio, 99.5))]
    if save:
        os.makedirs(os.path.dirname(save), exist_ok=True)
        with open(save, "w") as f:
            json.dump(bands, f, indent=1)
    return bands


def load_bands(path: str = BANDS) -> dict:
    with open(path) as f:
        return json.load(f)


def realism(lap: np.ndarray, bands: dict) -> dict:
    """Share of points passing each physical check, and all of them together."""
    p = phys(lap)
    g = p["gear"]
    gi = np.clip(np.round(g), 1, 8).astype(int)
    checks = {
        "range": (p["speed"] >= 0) & (p["speed"] <= 380) & (p["throttle"] >= -1) & (p["throttle"] <= 101)
                 & (p["brake"] >= -1) & (p["brake"] <= 101) & (p["rpm"] >= 0) & (p["rpm"] <= 15500),
        "gear_integer": (np.abs(g - np.round(g)) < 0.25) & (g > 0.5) & (g < 8.5),
        "pedals": ~((p["throttle"] > 80) & (p["brake"] > 80)),
        "gear_step": np.concatenate([[True], np.abs(np.diff(np.round(g))) <= 2]),
    }
    lo = np.array([bands.get(str(k), [0, np.inf])[0] for k in range(1, 9)])
    hi = np.array([bands.get(str(k), [0, np.inf])[1] for k in range(1, 9)])
    ratio = p["rpm"] / np.maximum(p["speed"], 1)
    slack = 0.05
    checks["rpm_speed"] = (p["speed"] <= 60) | ((ratio >= lo[gi - 1] * (1 - slack)) & (ratio <= hi[gi - 1] * (1 + slack)))
    out = {f"real_{k}": float(v.mean()) for k, v in checks.items()}
    out["realism"] = float(np.logical_and.reduce(list(checks.values())).mean())
    return out


def compare(pred: np.ndarray, true: np.ndarray, lap_length_m: float, bands: dict | None = None) -> dict:
    out = {"lap_time_s": lap_time_error(pred, true, lap_length_m)}
    out["lap_time_pct"] = 100 * out["lap_time_s"] / profile_time(phys(true)["speed"], lap_length_m)
    out.update(channel_rmse(pred, true))
    out.update(corner_errors(pred, true, lap_length_m))
    if bands is not None:
        out.update(realism(pred, bands))
    return out


# ---------------------------------------------------------------- bootstrap over cases

HEADLINE = ["lap_time_s", "braking_point_m", "apex_speed_kmh"]


def bootstrap_mean(values, n_boot: int = 10000, seed: int = 0, level: float = 0.95) -> tuple[float, float, float]:
    """Mean and percentile bootstrap interval, resampling cases with replacement."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    a = (1 - level) / 2
    return float(v.mean()), float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def bootstrap_paired(a_vals, b_vals, n_boot: int = 10000, seed: int = 0, level: float = 0.95) -> dict:
    """Paired comparison of two methods on the same cases (a - b; negative = a has the lower
    error): mean difference with its bootstrap interval, and the share of cases a wins."""
    a_vals, b_vals = np.asarray(a_vals, float), np.asarray(b_vals, float)
    ok = ~(np.isnan(a_vals) | np.isnan(b_vals))
    diff = a_vals[ok] - b_vals[ok]
    m, lo, hi = bootstrap_mean(diff, n_boot, seed, level)
    return {"diff": m, "lo": lo, "hi": hi, "win_rate": float((diff < 0).mean()) if len(diff) else float("nan"),
            "n": int(ok.sum())}


def fmt_ci(m: float, lo: float, hi: float, nd: int = 2) -> str:
    return f"{m:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"
