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


def summary(res: pd.DataFrame) -> str:
    out = io.StringIO()
    out.write("Baselines on the held-out 2025 transfers (lower is better; realism higher is better)\n")
    out.write("One representative lap per circuit and session: fastest in qualifying, median in the race.\n")
    out.write("Only circuit-sessions where all three baselines exist are averaged, so rows are comparable.\n\n")
    full = res.groupby(["driver", "circuit", "session"])["method"].transform(
        lambda m: {"nearest_real", "car_only", "blend"} <= set(m))
    r = res[full]
    n_cases = r.groupby(["driver", "circuit", "session"]).ngroups
    out.write(f"Cases: {n_cases} circuit-sessions over {r['driver'].nunique()} pairs "
              f"(of {res.groupby(['driver', 'circuit', 'session']).ngroups} with a target)\n\n")
    for sess in ("Qualifying", "Race", None):
        part = r if sess is None else r[r["session"] == sess]
        title = "All sessions" if sess is None else sess
        t = part.groupby("method")[SHOW].mean().reindex([m for m in METHODS if m in set(part["method"])])
        out.write(f"{title} (mean over {part.groupby(['driver', 'circuit', 'session']).ngroups} cases)\n")
        out.write(t.round(2).to_string() + "\n\n")
    out.write("Per pair, all sessions (lap time error s / speed RMSE km/h):\n")
    p = r.groupby(["driver", "method"])[["lap_time_s", "rmse_speed"]].mean().unstack("method")
    out.write(p.round(2).to_string() + "\n")
    out.write("""
Reading the numbers
- Lap time: the new car explains more than the driver. car_only (teammate, same car) is about
  0.5 s off, nearest_real (same driver, old car) about 1.3 s.
- same_driver is the noise floor: two real laps of the same driver in the same car still differ
  by about 0.2 s, 7 km/h speed RMSE and 20 m in braking points. Part of that is real lap-to-lap
  variation, part is distance alignment (points are about 20 m apart, so a few metres of
  misalignment in a braking zone moves speed a lot).
- RMSE rewards averages: blend beats same_driver on speed RMSE because averaging two laps smooths
  the profile. A generated lap must therefore also be judged on realism, corner errors and the
  driver-ID classifier, not on RMSE alone.
""")
    return out.getvalue()


if __name__ == "__main__":
    run()
