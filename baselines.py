"""Baselines without a neural network, scored on the held-out transfer pairs.

For each test pair (driver D, new team T, 2025) and each circuit and session type where D has
clean laps in T:
  target          D's real laps in T
  nearest_real    D's own laps at that circuit and session in the old car (2024, else 2023)
  car_only        the same session's laps of T's other driver (the 2025 teammate)
  blend           the average of nearest_real and car_only, channel by channel
  same_driver     another real lap of D in T in the same session: the noise floor (not a
                  baseline; no method can be expected to beat it)
Each set is reduced to one representative lap: the fastest in qualifying, the median lap time
in the race. The model will be scored the same way (its samples reduced by the same rule).

Output: reports/baselines.txt, reports/baselines_detail.csv

  .venv\\Scripts\\python baselines.py
  .venv\\Scripts\\python baselines.py --summary     # rewrite the report from the saved per-case CSV
"""
from __future__ import annotations

import io
import os

import numpy as np
import pandas as pd

import data
import metrics
import splits

ROOT = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(ROOT, "reports", "baselines.txt")
DETAIL = os.path.join(ROOT, "reports", "baselines_detail.csv")
METHODS = ["nearest_real", "car_only", "blend", "same_driver"]
SHOW = ["lap_time_s", "lap_time_pct", "rmse_speed", "rmse_throttle", "rmse_brake", "rmse_lateral",
        "braking_point_m", "apex_speed_kmh", "realism"]


def representative(g: pd.DataFrame, session: str, skip: int | None = None):
    """Index label of the representative lap: fastest (qualifying) or median lap time (race)."""
    g = g.sort_values("lap_time")
    if skip is not None:
        g = g.drop(index=skip)
    if g.empty:
        return None
    return g.index[0] if session == "Qualifying" else g.index[len(g) // 2]


def blend(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = 0.5 * (a + b)
    gi = data.CHANNELS.index("gear")
    out[:, gi] = np.round(out[:, gi] * metrics.SCALE["gear"]) / metrics.SCALE["gear"]
    di = data.CHANNELS.index("drs")
    out[:, di] = np.round(out[:, di])
    return out


def run():
    d = data.load_split()
    # laps that baselines may read: everything except other test laps (target sets come from test)
    laps = data.load_laps(d)
    bands = metrics.fit_bands(laps[(d["split"] == "train").to_numpy()][::20])
    rows = []
    for drv, team, yr in splits.TEST_PAIRS:
        old = splits.OLD_TEAM[drv]
        tgt_all = d[(d["split"] == "test") & (d["driver"] == drv) & (d["team"] == team) & (d["year"] == yr)]
        for (circ, sess), tgt in tgt_all.groupby(["circuit", "session"]):
            t_i = representative(tgt, sess)
            L = float(tgt.loc[t_i, "lap_length_m"])
            cand = {}
            for oy in (yr - 1, yr - 2):
                g = d[(d["driver"] == drv) & (d["team"] == old) & (d["year"] == oy) & (d["circuit"] == circ)
                      & (d["session"] == sess)]
                if len(g):
                    cand["nearest_real"] = laps[representative(g, sess)]
                    break
            mate = d[(d["team"] == team) & (d["year"] == yr) & (d["driver"] != drv) & (d["circuit"] == circ)
                     & (d["session"] == sess)]
            if len(mate):
                cand["car_only"] = laps[representative(mate, sess)]
            if "nearest_real" in cand and "car_only" in cand:
                cand["blend"] = blend(cand["nearest_real"], cand["car_only"])
            other = representative(tgt, sess, skip=t_i)
            if other is not None:
                cand["same_driver"] = laps[other]
            for name, pred in cand.items():
                m = metrics.compare(pred, laps[t_i], L, bands)
                rows.append({"driver": drv, "team": team, "circuit": circ, "session": sess, "method": name,
                             "target_lap_time": float(tgt.loc[t_i, "lap_time"]), **m})
    res = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    res.round(4).to_csv(DETAIL, index=False)
    text = summary(res)
    print(text)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write(text)
    return res


HEAD_NAMES = {"lap_time_s": "lap time error (s)", "braking_point_m": "braking point error (m)",
              "apex_speed_kmh": "apex speed error (km/h)"}
SECONDARY = ["lap_time_pct", "braking_point_med_m", "apex_speed_med_kmh", "rmse_speed", "rmse_throttle", "rmse_brake",
             "rmse_lateral", "realism"]


def complete_cases(res: pd.DataFrame, need=("nearest_real", "car_only", "blend")) -> pd.DataFrame:
    """Rows of the cases (driver, circuit, session) where every method in `need` exists."""
    full = res.groupby(["driver", "circuit", "session"])["method"].transform(lambda m: set(need) <= set(m))
    return res[full]


def headline_table(r: pd.DataFrame, methods: list[str], n_boot: int = 10000) -> str:
    """Headline metrics per method: mean over cases with a 95% bootstrap interval over cases."""
    rows = []
    for m in methods:
        g = r[r["method"] == m]
        rows.append({"method": m, **{HEAD_NAMES[k]: metrics.fmt_ci(*metrics.bootstrap_mean(g[k], n_boot))
                                     for k in metrics.HEADLINE}})
    return pd.DataFrame(rows).set_index("method").to_string()


def summary(res: pd.DataFrame) -> str:
    out = io.StringIO()
    out.write("Baselines on the held-out 2025 transfers (lower is better; realism higher is better)\n")
    out.write("One representative lap per circuit and session: fastest in qualifying, median in the race.\n")
    out.write("Only circuit-sessions where all three baselines exist are averaged, so rows are comparable.\n")
    out.write("Headline metrics: lap time and corner-level errors, mean over cases with a 95% bootstrap\n"
              "interval (10,000 resamples of cases). Cases of one driver are correlated (same car, same\n"
              "season), so the intervals are somewhat optimistic.\n\n")
    r = complete_cases(res)
    n_cases = r.groupby(["driver", "circuit", "session"]).ngroups
    out.write(f"Cases: {n_cases} circuit-sessions over {r['driver'].nunique()} pairs "
              f"(of {res.groupby(['driver', 'circuit', 'session']).ngroups} with a target)\n\n")
    methods = [m for m in METHODS if m in set(r["method"])]
    for sess in (None, "Qualifying", "Race"):
        part = r if sess is None else r[r["session"] == sess]
        title = "All sessions" if sess is None else sess
        out.write(f"{title}, headline (mean [95% CI] over {part.groupby(['driver', 'circuit', 'session']).ngroups} cases)\n")
        out.write(headline_table(part, methods) + "\n\n")
    t = r.groupby("method")[SECONDARY].mean().reindex(methods)
    out.write("All sessions, secondary metrics (mean over cases)\n" + t.round(2).to_string() + "\n\n")
    out.write("Per pair, all sessions: lap time error (s)\n")
    p = r.groupby(["driver", "method"])["lap_time_s"].mean().unstack("method").reindex(columns=methods)
    out.write(p.round(2).to_string() + "\n")
    out.write("""
Reading the numbers
- Lap time: the new car explains more than the driver. car_only (the teammate in the same car)
  is about 0.5 s off, nearest_real (the same driver in the old car) about 1.3 s.
- same_driver is the noise floor: two real laps of the same driver in the same car still differ
  by about 0.2 s and 20 m in braking points. Part of that is real lap-to-lap variation, part is
  distance alignment (points are about 20 m apart).
- Corner errors barely separate the baselines: their braking-point and apex-speed intervals
  overlap each other and sit close to the noise floor. Lap time is the metric that separates
  methods; the corner metrics are mainly a check that a method is not worse than real laps.
- Corner points are located between grid points (linear crossing of the brake threshold,
  parabolic apex), so they are not limited to the 256-point grid (about 20 m). That changed
  the noise floor only from 20.4 to 21.0 m: the grid was not the limit. On same-driver
  qualifying pairs the median braking-point error per corner is 10 m, the mean 20 m, because
  about 7% of corners are off by more than 50 m (an ambiguous braking zone: a dab of brake, a
  different brake run). The source also limits it: at a typical braking speed of 264 km/h one
  raw OpenF1 sample (3.7 Hz) covers 20 m. The per-case medians over corners
  (braking_point_med_m, apex_speed_med_kmh) lower the levels but do not separate the
  baselines either. Differences between drivers at single corners are below what this data
  can measure.
- Speed RMSE is reported but not a headline: it separates the methods by little (blend is only
  0.3 km/h from the noise floor) and it rewards averaged, smoothed laps over realistic ones.
""")
    return out.getvalue()


def summary_only():
    """Rewrite the report from the saved per-case results, without recomputing."""
    text = summary(pd.read_csv(DETAIL))
    print(text)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    import sys
    summary_only() if "--summary" in sys.argv else run()
