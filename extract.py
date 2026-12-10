"""Turn one OpenF1 session into fixed-length lap tensors.

Each timed lap becomes N_POINTS samples spaced evenly by distance along the lap, with
channels CHANNELS. Distance comes from integrating speed over time; position (x, y, z)
is interpolated onto the car-data timestamps first, then everything onto distance.

Output: data/processed/<year>_<circuit>_<session>.npz  (laps: float16 [n, N_POINTS, C])
        data/processed/<year>_<circuit>_<session>.csv  (one metadata row per lap)

  .venv\\Scripts\\python extract.py --year 2023 --country Bahrain --session Qualifying
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

import openf1

N_POINTS = 256
CHANNELS = ["speed", "throttle", "brake", "gear", "rpm", "drs", "x", "y", "z"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "processed")


def resample_lap(car: pd.DataFrame, loc: pd.DataFrame, t0, t1):
    """Return (array [N_POINTS, C], quality dict) or (None, reason)."""
    pad = pd.Timedelta(seconds=1)
    c = car[(car["date"] >= t0 - pad) & (car["date"] <= t1 + pad)]
    l = loc[(loc["date"] >= t0 - pad) & (loc["date"] <= t1 + pad)]
    dur = (t1 - t0).total_seconds()
    if len(c) < dur * 2.5 or len(l) < dur * 2.5:
        return None, "sparse"
    tc = (c["date"] - t0).dt.total_seconds().to_numpy()
    tl = (l["date"] - t0).dt.total_seconds().to_numpy()
    speed = c["speed"].to_numpy(dtype=float)
    if np.nanmax(speed) < 100:
        return None, "slow"
    # distance by trapezoidal integration of speed (km/h -> m/s), clipped to the lap window
    grid_t = np.clip(tc, 0, dur)
    v = speed / 3.6
    dist = np.concatenate([[0.0], np.cumsum(np.diff(grid_t) * 0.5 * (v[1:] + v[:-1]))])
    inside = (tc >= 0) & (tc <= dur)
    if inside.sum() < 10:
        return None, "sparse"
    lap_len = dist[inside][-1] - dist[inside][0]
    if lap_len < 2500:
        return None, "short"
    frac = (dist - dist[inside][0]) / lap_len
    target = np.linspace(0, 1, N_POINTS)
    # make distance strictly increasing for interpolation
    frac_u, idx = np.unique(frac, return_index=True)
    cols = {}
    for name, src in [("speed", "speed"), ("throttle", "throttle"), ("brake", "brake"),
                      ("gear", "n_gear"), ("rpm", "rpm"), ("drs", "drs")]:
        cols[name] = np.interp(target, frac_u, c[src].to_numpy(dtype=float)[idx])
    t_at_target = np.interp(target, frac_u, tc[idx])
    for ax in ("x", "y", "z"):
        cols[ax] = np.interp(t_at_target, tl, l[ax].to_numpy(dtype=float))
    arr = np.stack([cols[k] for k in CHANNELS], axis=1)
    return arr, {"lap_length_m": lap_len, "n_car": int(inside.sum())}


def extract_session(year: int, country: str, session_name: str, verbose=True):
    sessions = openf1.get_json("sessions", year=year, country_name=country, session_name=session_name)
    if not sessions:
        raise SystemExit(f"no session {year} {country} {session_name}")
    return extract(sessions[0], verbose)


def extract(s: dict, verbose=True):
    """Extract one session given its OpenF1 session record. Returns the npz path or None."""
    year, session_name = int(s["year"]), s["session_name"]
    sk = s["session_key"]
    tag = f"{year}_{s['circuit_short_name'].replace(' ', '-')}_{session_name.replace(' ', '-')}"
    os.makedirs(OUT, exist_ok=True)
    out_npz = os.path.join(OUT, tag + ".npz")
    if os.path.exists(out_npz):
        print(f"skip {tag} (exists)")
        return out_npz

    drivers = {d["driver_number"]: d for d in openf1.get_json("drivers", session_key=sk)}
    laps = pd.DataFrame(openf1.get_json("laps", session_key=sk))
    stints = pd.DataFrame(openf1.get_json("stints", session_key=sk))
    pits = pd.DataFrame(openf1.get_json("pit", session_key=sk))
    if laps.empty:
        print(f"{tag}: no laps, skipped")
        return None
    laps["date_start"] = pd.to_datetime(laps["date_start"], utc=True, format="ISO8601")

    arrays, meta, skipped = [], [], {}
    t_start = time.time()
    for dn in sorted(laps["driver_number"].unique()):
        dl = laps[(laps["driver_number"] == dn)].sort_values("lap_number")
        timed = dl[dl["lap_duration"].notna() & dl["date_start"].notna()]
        if timed.empty:
            continue
        car = openf1.get_frame("car_data", session_key=sk, driver_number=int(dn))
        loc = openf1.get_frame("location", session_key=sk, driver_number=int(dn))
        if car.empty or loc.empty:
            skipped["no_stream"] = skipped.get("no_stream", 0) + 1
            continue
        pit_in_laps = set(pits[pits["driver_number"] == dn]["lap_number"].tolist()) if not pits.empty else set()
        ds = stints[stints["driver_number"] == dn] if not stints.empty else stints
        info = drivers.get(int(dn), {})
        for _, lap in timed.iterrows():
            t0 = lap["date_start"]
            t1 = t0 + pd.Timedelta(seconds=float(lap["lap_duration"]))
            arr, q = resample_lap(car, loc, t0, t1)
            if arr is None:
                skipped[q] = skipped.get(q, 0) + 1
                continue
            ln = int(lap["lap_number"])
            st = ds[(ds["lap_start"] <= ln) & (ds["lap_end"] >= ln)] if not ds.empty else ds
            compound, tyre_age, stint_no = None, None, None
            if len(st):
                r = st.iloc[0]
                compound, stint_no = r["compound"], int(r["stint_number"])
                if pd.notna(r["tyre_age_at_start"]):
                    tyre_age = int(r["tyre_age_at_start"] + ln - r["lap_start"])
            arrays.append(arr.astype(np.float16))
            meta.append({
                "year": year, "circuit": s["circuit_short_name"], "circuit_key": s["circuit_key"],
                "session": session_name, "session_key": sk, "driver_number": int(dn),
                "driver": info.get("name_acronym"), "team": info.get("team_name"),
                "lap_number": ln, "lap_time": float(lap["lap_duration"]),
                "pit_out": bool(lap.get("is_pit_out_lap")), "pit_in": ln in pit_in_laps,
                "compound": compound, "tyre_age": tyre_age, "stint": stint_no,
                "lap_length_m": round(q["lap_length_m"], 1), "n_samples": q["n_car"],
            })
        if verbose:
            print(f"  {tag} driver {dn:>2} {info.get('name_acronym','?')}: {len(timed)} timed laps, "
                  f"{len(arrays)} kept so far ({time.time()-t_start:.0f}s)", flush=True)

    if not arrays:
        print(f"{tag}: nothing extracted, skipped {skipped}")
        return None
    np.savez_compressed(out_npz, laps=np.stack(arrays), channels=np.array(CHANNELS))
    pd.DataFrame(meta).to_csv(os.path.join(OUT, tag + ".csv"), index=False)
    print(f"{tag}: {len(arrays)} laps saved, skipped {skipped}")
    return out_npz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--country", required=True)
    ap.add_argument("--session", default="Qualifying")
    a = ap.parse_args()
    extract_session(a.year, a.country, a.session)


if __name__ == "__main__":
    main()
