"""Export laps for the 3D web viewer (viewer/) as small JSON files.

  viewer/data/sessions.json       list of sessions: tag, year, circuit, session, number of laps
  viewer/data/<tag>.json          one session: reference line and laps

Lap format (the same for real and, later, generated laps; see viewer/README.md):
  {"id", "source": "real" | "generated", "driver", "team", "team_season", "lap_time",
   "compound", "tyre_age", "lap_number",
   "x", "y", "z"            metres, 256 points evenly spaced in distance,
   "speed" km/h, "throttle" %, "brake" %, "gear", "rpm", "drs" 0/1,
   "t"                      seconds from the start line at each point, ending at lap_time}
For each driver the fastest clean dry lap of the session is exported.

  .venv\\Scripts\\python export_viewer.py               # all sessions
  .venv\\Scripts\\python export_viewer.py --only 2025_
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

import metrics

ROOT = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(ROOT, "data", "clean")
OUT = os.path.join(ROOT, "viewer", "data")


def time_along(speed_kmh: np.ndarray, lap_length_m: float, lap_time: float) -> np.ndarray:
    """Cumulative time at each point from the speed profile, scaled to end at the real lap time."""
    v = np.maximum(speed_kmh, 5.0) / 3.6
    ds = lap_length_m / (len(v) - 1)
    t = np.concatenate([[0.0], np.cumsum(ds / (0.5 * (v[1:] + v[:-1])))])
    return t * (lap_time / t[-1])


def lap_record(lap_norm: np.ndarray, xyz: np.ndarray, meta: dict, source: str = "real") -> dict:
    p = metrics.phys(lap_norm)
    t = time_along(p["speed"], meta["lap_length_m"], meta["lap_time"])
    r1 = lambda a: [round(float(v), 1) for v in a]  # noqa: E731
    ri = lambda a: [int(round(float(v))) for v in a]  # noqa: E731
    return {"id": meta["id"], "source": source, "driver": meta["driver"], "team": meta["team"],
            "team_season": f"{meta['team']} {meta['year']}", "lap_time": round(float(meta["lap_time"]), 3),
            "compound": meta.get("compound"), "tyre_age": None if pd.isna(meta.get("tyre_age")) else int(meta["tyre_age"]),
            "lap_number": int(meta["lap_number"]),
            "x": r1(xyz[:, 0]), "y": r1(xyz[:, 1]), "z": r1(xyz[:, 2]),
            "speed": ri(p["speed"]), "throttle": ri(np.clip(p["throttle"], 0, 100)),
            "brake": ri(np.clip(p["brake"], 0, 100)), "gear": ri(p["gear"]), "rpm": ri(p["rpm"]),
            "drs": ri(p["drs"]), "t": [round(float(v), 3) for v in t]}


def offset_path(ref: np.ndarray, s: np.ndarray, lateral_m: np.ndarray) -> np.ndarray:
    """Positions [P, 3] at progress s (0..1) along a closed reference line [R, 3], shifted by a
    signed lateral offset (m, + = left; the convention of clean.project)."""
    R = len(ref)
    f = (np.asarray(s, float) % 1.0) * R
    j = np.floor(f).astype(int) % R
    u = (f - np.floor(f))[:, None]
    nxt = ref[(j + 1) % R]
    base = ref[j] * (1 - u) + nxt * u
    t = nxt[:, :2] - ref[j][:, :2]
    t = t / np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-6)[:, None]
    out = base.copy()
    out[:, 0] += -t[:, 1] * lateral_m
    out[:, 1] += t[:, 0] * lateral_m
    return out


def generated_record(lap_norm: np.ndarray, target: pd.Series, meta: dict) -> dict:
    """Viewer record for a generated lap. The model generates the lateral offset, not absolute
    coordinates: positions come from the circuit's reference line, at the progress of the target
    lap's points, shifted by the generated offset."""
    with np.load(os.path.join(CLEAN, target["tag"] + ".npz")) as z:
        s = z["s_ref"][int(target["row"])]
    with np.load(os.path.join(CLEAN, "reference", f"{int(target['circuit_key'])}_{int(target['year'])}.npz")) as z:
        ref = z["xyz_m"]
    xyz = offset_path(ref, s, metrics.phys(lap_norm)["lateral"])
    m = dict(meta, year=int(target["year"]), lap_number=0)
    rec = lap_record(lap_norm, xyz, m, source="generated")
    rec["lap_number"] = None
    rec["team_season"] = meta["team_season"]
    rec["label"] = meta.get("label")
    return rec


def export_session(tag: str) -> dict | None:
    meta = pd.read_csv(os.path.join(CLEAN, tag + ".csv"))
    dry = meta[meta["split"] == "dry"].reset_index(drop=True)
    if dry.empty:
        return None
    with np.load(os.path.join(CLEAN, tag + ".npz")) as z:
        laps, xyz = z["laps"], z["xyz_m"]
    ck, yr = int(dry["circuit_key"].iloc[0]), int(dry["year"].iloc[0])
    with np.load(os.path.join(CLEAN, "reference", f"{ck}_{yr}.npz")) as z:
        ref = z["xyz_m"][::2]  # 500 points is plenty for the ribbon
    best = dry.loc[dry.groupby("driver")["lap_time"].idxmin()].sort_values("lap_time")
    out_laps = []
    for i, r in best.iterrows():
        m = r.to_dict()
        m["id"] = f"{tag}:{r['driver']}:{int(r['lap_number'])}"
        out_laps.append(lap_record(laps[i], xyz[i], m))
    doc = {"tag": tag, "year": yr, "circuit": dry["circuit"].iloc[0], "session": dry["session"].iloc[0],
           "lap_length_m": round(float(dry["lap_length_m"].median()), 1),
           "reference": {"x": [round(float(v), 1) for v in ref[:, 0]], "y": [round(float(v), 1) for v in ref[:, 1]],
                         "z": [round(float(v), 1) for v in ref[:, 2]]},
           "laps": out_laps}
    with open(os.path.join(OUT, tag + ".json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, separators=(",", ":"))
    return {"tag": tag, "year": yr, "circuit": doc["circuit"], "session": doc["session"], "laps": len(out_laps)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tags = sorted(os.path.splitext(os.path.basename(f))[0] for f in glob.glob(os.path.join(CLEAN, "*.npz")))
    if a.only:
        tags = [t for t in tags if t.startswith(a.only)]
    index = [s for s in (export_session(t) for t in tags) if s]
    with open(os.path.join(OUT, "sessions.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=0)
    size = sum(os.path.getsize(os.path.join(OUT, x)) for x in os.listdir(OUT)) / 1e6
    print(f"{len(index)} sessions exported to {OUT} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
