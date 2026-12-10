"""Turn one OpenF1 session into fixed-length lap tensors.

Each timed lap becomes N_POINTS samples spaced evenly by distance along the lap, with
channels CHANNELS. Distance comes from integrating speed over time; position (x, y, z)
is interpolated onto the car-data timestamps first, then everything onto distance.

Output: data/processed/<year>_<circuit>_<session>.npz  (laps: float32 [n, N_POINTS, C])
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


def _clean_pedal(x: np.ndarray) -> np.ndarray:
    """Throttle/brake are 0-100; OpenF1 uses 104 as a 'no data' code. Fill those from neighbours."""
    x = x.astype(float).copy()
    bad = (x > 100) | (x < 0)
    if bad.any() and (~bad).any():
        idx = np.arange(len(x))
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return np.clip(x, 0, 100)


def resample_lap(car: pd.DataFrame, loc: pd.DataFrame, t0, t1):
    """Return (array [N_POINTS, C], quality dict) or (None, reason).

    Distance is integrated over the car-data samples, then interpolated at exactly the
    lap start (t=0) and end (t=duration), so the partial intervals at both ends count.
    Continuous channels are interpolated linearly; gear and DRS take the nearest sample.
    """
    pad = pd.Timedelta(seconds=2)
    c = car[(car["date"] >= t0 - pad) & (car["date"] <= t1 + pad)]
    l = loc[(loc["date"] >= t0 - pad) & (loc["date"] <= t1 + pad)]
    dur = (t1 - t0).total_seconds()
    if len(c) < dur * 2.5 or len(l) < dur * 2.5:
        return None, "sparse"
    tc = (c["date"] - t0).dt.total_seconds().to_numpy()
    tl = (l["date"] - t0).dt.total_seconds().to_numpy()
    if tc[0] > 0.5 or tc[-1] < dur - 0.5 or tl[0] > 0.5 or tl[-1] < dur - 0.5:
        return None, "edge_gap"  # no samples near the start or end line
    if np.max(np.diff(tc)) > 3.0:
        return None, "gap"  # a hole in the car data inside the lap
    speed = c["speed"].to_numpy(dtype=float)
    if np.nanmax(speed) < 100:
        return None, "slow"
    v = speed / 3.6
    dist = np.concatenate([[0.0], np.cumsum(np.diff(tc) * 0.5 * (v[1:] + v[:-1]))])
    d0, d1 = np.interp(0.0, tc, dist), np.interp(dur, tc, dist)
    lap_len = d1 - d0
    if lap_len < 2500:
        return None, "short"
    frac = (dist - d0) / lap_len
    target = np.linspace(0, 1, N_POINTS)
    frac_u, idx = np.unique(frac, return_index=True)  # strictly increasing for interp
    t_at_target = np.interp(target, frac_u, tc[idx])

    cols = {"speed": np.interp(target, frac_u, speed[idx])}
    for name in ("throttle", "brake"):
        cols[name] = np.interp(target, frac_u, _clean_pedal(c[name].to_numpy())[idx])
    cols["rpm"] = np.interp(target, frac_u, c["rpm"].to_numpy(dtype=float)[idx])
    nearest = np.clip(np.searchsorted(tc, t_at_target), 0, len(tc) - 1)
    cols["gear"] = c["n_gear"].to_numpy(dtype=float)[nearest]
    cols["drs"] = (c["drs"].to_numpy(dtype=float)[nearest] >= 10).astype(float)  # 10/12/14 = open
    for ax in ("x", "y", "z"):
        cols[ax] = np.interp(t_at_target, tl, l[ax].to_numpy(dtype=float))
    arr = np.stack([cols[k] for k in CHANNELS], axis=1)
    return arr, {"lap_length_m": lap_len, "n_car": int(((tc >= 0) & (tc <= dur)).sum())}


def _weather_for(weather: pd.DataFrame, t0, t1) -> dict:
    """Weather is sampled about once a minute; take the samples around the lap."""
    if weather.empty:
        return {"rain": None, "track_temp": None, "air_temp": None}
    w = weather[(weather["date"] >= t0 - pd.Timedelta(minutes=2)) & (weather["date"] <= t1)]
    if w.empty:
        w = weather.iloc[[int(np.argmin(np.abs((weather["date"] - t0).dt.total_seconds())))]]
    return {"rain": bool(w["rainfall"].max() > 0), "track_temp": round(float(w["track_temperature"].mean()), 1),
            "air_temp": round(float(w["air_temperature"].mean()), 1)}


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
    weather = pd.DataFrame(openf1.get_json("weather", session_key=sk))
    if not weather.empty:
        weather["date"] = pd.to_datetime(weather["date"], utc=True, format="ISO8601")
    openf1.get_json("race_control", session_key=sk)  # cached for flag filtering later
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
            arrays.append(arr.astype(np.float32))
            meta.append({
                "year": year, "circuit": s["circuit_short_name"], "circuit_key": s["circuit_key"],
                "session": session_name, "session_key": sk, "driver_number": int(dn),
                "driver": info.get("name_acronym"), "team": info.get("team_name"),
                "lap_number": ln, "lap_time": float(lap["lap_duration"]),
                "pit_out": bool(lap.get("is_pit_out_lap")), "pit_in": ln in pit_in_laps,
                "compound": compound, "tyre_age": tyre_age, "stint": stint_no,
                "lap_length_m": round(q["lap_length_m"], 1), "n_samples": q["n_car"],
                "date_start": t0.isoformat(), "i1_speed": lap.get("i1_speed"),
                "i2_speed": lap.get("i2_speed"), "st_speed": lap.get("st_speed"),
                **_weather_for(weather, t0, t1),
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
