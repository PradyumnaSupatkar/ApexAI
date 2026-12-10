"""Clean the extracted laps and put them in a form a model can learn from.

Reads data/processed/<tag>.{npz,csv}; writes data/clean/ (gitignored):
  data/clean/<tag>.npz          dry laps that pass every filter
  data/clean/wet/<tag>.npz      wet laps (rain or intermediate/wet tyres) that pass the other filters
  data/clean/<tag>.csv          metadata for the kept laps (split = dry / wet)
  data/clean/reference/<circuit_key>_<year>.npz   reference line per circuit and season
  data/clean/removed.csv        one row per session: laps removed by each filter
and reports/clean_report.txt (a text summary).

Each npz holds:
  laps   float32 [n, 256, 7]  normalised channels, see NORM_CHANNELS
  xyz_m  float32 [n, 256, 3]  position in metres (for the 3D viewer and evaluation)
  s_ref  float32 [n, 256]     progress along the circuit's reference line, 0..1

Filters, applied in this order (a lap is counted under the first filter that removes it):
  pit      pit-in or pit-out lap (an in-lap is also any lap followed by the driver's pit-out lap)
  lap1     lap 1 of a race (standing start)
  flag     the lap overlaps a safety car, virtual safety car, red flag or yellow flag period
           (from the cached race_control messages, matched by wall-clock time)
  slow     qualifying: slower than 107% of the session's best lap;
           race: slower than 107% of the driver's own best remaining lap in that session
           (thresholds are computed separately for dry and wet laps)
  length   integrated lap length more than 3% away from the circuit-year median
  position the x/y path length disagrees with the distance from speed by more than 6% (broken
           position data, e.g. most of the 2026 Hungaroring race)
  offline  some point of the lap is more than 12 m from the reference line (pit lane, or a big
           excursion); catches in-laps the pit data misses, e.g. pit entry before the finish line
Wet laps are not removed; they are kept apart in data/clean/wet/.

Racing line: OpenF1 x/y/z are in decimetres. Per circuit and season, a reference line is the
median dry clean lap position at each of the 256 points, smoothed and resampled to REF_POINTS.
Per season, because the coordinate frame is not the same every year at some circuits (Suzuka,
Shanghai 2026, Hungaroring 2026): one line pooled over years put every Suzuka lap 10-30 m off.
Each sample's lateral offset is its signed distance from that line (metres, positive to
the left of the driving direction). The model learns the offset; the line gives x/y back.

  .venv\\Scripts\\python clean.py                 # all sessions
  .venv\\Scripts\\python clean.py --only 2023_    # sessions whose tag starts with 2023_
"""
from __future__ import annotations

import argparse
import glob
import io
import os

import numpy as np
import pandas as pd

import openf1

ROOT = os.path.dirname(os.path.abspath(__file__))
PROC = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "data", "clean")
REPORT = os.path.join(ROOT, "reports", "clean_report.txt")

RAW = ["speed", "throttle", "brake", "gear", "rpm", "drs", "x", "y", "z"]
NORM_CHANNELS = ["speed", "throttle", "brake", "gear", "rpm", "drs", "lateral"]
# Fixed physical scales, so normalising never depends on which laps are in the training set.
SCALE = {"speed": 360.0, "throttle": 100.0, "brake": 100.0, "gear": 8.0, "rpm": 15000.0, "drs": 1.0,
         "lateral": 10.0}  # lateral offset in metres / 10
FILTERS = ["pit", "lap1", "flag", "slow", "length", "position", "offline"]
POSITION_PCT = 6.0
OFFLINE_M = 12.0
SLOW_FACTOR = 1.07
LENGTH_PCT = 3.0
REF_POINTS = 1000
REF_SMOOTH = 5          # moving-average window (points) on the resampled reference line
SEARCH = 60             # reference points searched either side of the expected position
FLAG_FALLBACK_S = 120   # a yellow or VSC with no matching "clear" message ends after this long
WET_COMPOUNDS = {"INTERMEDIATE", "WET"}


# ---------------------------------------------------------------- flags from race control

def flag_periods(rc: list, session_end: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    """Turn race_control messages into (start, end, kind) periods, kind in sc/vsc/red/yellow."""
    if not rc:
        return []
    df = pd.DataFrame(rc)
    df["date"] = pd.to_datetime(df["date"], utc=True, format="ISO8601")
    df = df.sort_values("date").reset_index(drop=True)
    msg = df["message"].fillna("").str.upper()
    flag = df["flag"].fillna("").str.upper() if "flag" in df else pd.Series("", index=df.index)
    scope = df["scope"].fillna("") if "scope" in df else pd.Series("", index=df.index)
    sector = df["sector"] if "sector" in df else pd.Series(np.nan, index=df.index)
    track_clear = (msg.str.contains("TRACK CLEAR") | ((flag == "GREEN") & (scope == "Track"))
                   | msg.str.contains("GREEN LIGHT"))

    def first_after(i, mask, default):
        later = df.index[(df.index > i) & mask]
        return df.loc[later[0], "date"] if len(later) else default

    periods = []
    for i in df.index:
        t, m = df.loc[i, "date"], msg[i]
        if "VIRTUAL SAFETY CAR DEPLOYED" in m:
            end = first_after(i, msg.str.contains("VIRTUAL SAFETY CAR ENDING") | track_clear,
                              t + pd.Timedelta(seconds=FLAG_FALLBACK_S * 5))
            periods.append((t, end + pd.Timedelta(seconds=15), "vsc"))
        elif "SAFETY CAR DEPLOYED" in m:
            # the SC comes in at the end of the lap after "IN THIS LAP"; the next green/clear marks the restart
            end = first_after(i, track_clear, session_end)
            periods.append((t, end, "sc"))
        elif flag[i] == "RED":
            end = first_after(i, track_clear, session_end)
            periods.append((t, end, "red"))
        elif flag[i] in ("YELLOW", "DOUBLE YELLOW"):
            if scope[i] == "Sector" and pd.notna(sector[i]):
                same = (flag.isin(["CLEAR", "GREEN"]) & (sector == sector[i])) | track_clear
            else:
                same = flag.isin(["CLEAR", "GREEN"]) | track_clear
            end = first_after(i, same, t + pd.Timedelta(seconds=FLAG_FALLBACK_S))
            periods.append((t, end, "yellow"))
    return periods


def overlaps(starts: np.ndarray, ends: np.ndarray, periods) -> np.ndarray:
    """Kind of period each lap [start, end] overlaps, '' when none (red > sc > vsc > yellow)."""
    kind = np.full(len(starts), "", dtype=object)
    rank = {"red": 0, "sc": 1, "vsc": 2, "yellow": 3}
    for p0, p1, k in sorted(periods, key=lambda p: rank[p[2]]):
        hit = (starts < np.datetime64(p1.tz_convert(None))) & (ends > np.datetime64(p0.tz_convert(None)))
        kind[hit & (kind == "")] = k
    return kind


# ---------------------------------------------------------------- filters

def label_laps(meta: pd.DataFrame, rc: list) -> pd.DataFrame:
    """Add columns wet, flag_kind and removed_by ('' = kept) to the lap metadata."""
    m = meta.copy()
    m["wet"] = m["rain"].astype(str).eq("True") | m["compound"].isin(WET_COMPOUNDS)
    starts = pd.to_datetime(m["date_start"], utc=True, format="ISO8601")
    ends = starts + pd.to_timedelta(m["lap_time"], unit="s")
    m["flag_kind"] = overlaps(starts.dt.tz_convert(None).to_numpy(), ends.dt.tz_convert(None).to_numpy(),
                              flag_periods(rc, ends.max() + pd.Timedelta(hours=1)))
    is_race = m["session"].eq("Race")

    removed = pd.Series("", index=m.index, dtype=object)
    nxt = m.set_index(["driver_number", "lap_number"])["pit_out"]
    before_out = pd.Series([bool(nxt.get((d, n + 1), False)) for d, n in zip(m["driver_number"], m["lap_number"])],
                           index=m.index)
    removed[m["pit_in"] | m["pit_out"] | before_out] = "pit"
    removed[(removed == "") & is_race & (m["lap_number"] == 1)] = "lap1"
    removed[(removed == "") & (m["flag_kind"] != "")] = "flag"

    alive = removed == ""
    if is_race.iloc[0]:
        best = m[alive].groupby(["driver_number", "wet"])["lap_time"].transform("min")
        limit = pd.Series(np.inf, index=m.index)
        limit[alive] = SLOW_FACTOR * best
    else:
        best = m[alive].groupby("wet")["lap_time"].transform("min")
        limit = pd.Series(np.inf, index=m.index)
        limit[alive] = SLOW_FACTOR * best
    removed[alive & (m["lap_time"] > limit)] = "slow"

    m["removed_by"] = removed
    return m


def length_filter(meta: pd.DataFrame) -> pd.DataFrame:
    """Second pass, over all sessions: lap length far from the circuit-year median."""
    alive = meta["removed_by"] == ""
    med = meta[alive].groupby(["circuit_key", "year"])["lap_length_m"].transform("median")
    dev = 100 * (meta.loc[alive, "lap_length_m"] - med).abs() / med
    meta.loc[dev[dev > LENGTH_PCT].index, "removed_by"] = "length"
    bad_xy = (meta["removed_by"] == "") & ((100 * (meta["xy_ratio"] - 1).abs()) > POSITION_PCT)
    meta.loc[bad_xy, "removed_by"] = "position"
    return meta


def xy_ratio(raw: np.ndarray, lap_length_m: np.ndarray) -> np.ndarray:
    """Length of the x/y path through the 256 points over the distance integrated from speed."""
    path = np.hypot(np.diff(raw[:, :, 6], axis=1), np.diff(raw[:, :, 7], axis=1)).sum(axis=1) / 10.0
    return path / lap_length_m


# ---------------------------------------------------------------- reference line and offsets

def _resample_closed(xyz: np.ndarray, n: int) -> np.ndarray:
    """Resample a closed polyline [k, 3] to n points evenly spaced in x/y arc length."""
    pts = np.vstack([xyz, xyz[:1]])
    seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.stack([np.interp(t, s, pts[:, k]) for k in range(3)], axis=1)


def build_reference(xyz_laps: np.ndarray) -> np.ndarray:
    """Median lap position at each index, smoothed, resampled to REF_POINTS. Input/output in metres."""
    med = np.median(xyz_laps, axis=0)
    ref = _resample_closed(med, REF_POINTS)
    k = np.ones(REF_SMOOTH) / REF_SMOOTH
    pad = REF_SMOOTH
    ext = np.vstack([ref[-pad:], ref, ref[:pad]])
    sm = np.stack([np.convolve(ext[:, j], k, mode="same")[pad:-pad] for j in range(3)], axis=1)
    return _resample_closed(sm, REF_POINTS)


def project(xyz: np.ndarray, ref: np.ndarray):
    """Signed lateral offset (m, + = left) and progress s (0..1) of points [n, P, 3] on a closed ref.

    Searches only near the expected reference index (by the sample's position in the lap), so
    tracks that pass close to themselves (e.g. a crossover) do not snap to the wrong part.
    """
    n, P, _ = xyz.shape
    R = len(ref)
    tang = np.roll(ref[:, :2], -1, axis=0) - ref[:, :2]
    seg_len = np.hypot(tang[:, 0], tang[:, 1])
    tang = tang / seg_len[:, None]
    expect = np.round(np.linspace(0, 1, P, endpoint=True) * R).astype(int)
    cand = (expect[:, None] + np.arange(-SEARCH, SEARCH + 1)[None, :]) % R          # [P, W]
    p = xyz[:, :, None, :2]                                                         # [n, P, 1, 2]
    d2 = ((p - ref[cand][None, :, :, :2]) ** 2).sum(-1)                             # [n, P, W]
    j = cand[np.arange(P)[None, :], np.argmin(d2, axis=2)]                          # [n, P]
    rel = xyz[:, :, :2] - ref[j][..., :2]
    t = tang[j]
    along = (rel * t).sum(-1)
    # if the point is behind this reference point, measure from the previous segment instead
    back = along < 0
    jb = np.where(back, (j - 1) % R, j)
    rel = xyz[:, :, :2] - ref[jb][..., :2]
    t = tang[jb]
    along = (rel * t).sum(-1)
    lateral = t[..., 0] * rel[..., 1] - t[..., 1] * rel[..., 0]
    s = ((jb + np.clip(along / seg_len[jb], 0, 1)) / R) % 1.0
    return lateral.astype(np.float32), s.astype(np.float32)


def normalise(raw: np.ndarray, lateral: np.ndarray) -> np.ndarray:
    cols = [raw[:, :, RAW.index(c)] / SCALE[c] for c in NORM_CHANNELS[:-1]]
    cols.append(lateral / SCALE["lateral"])
    return np.stack(cols, axis=2).astype(np.float32)


def denormalise(laps: np.ndarray) -> dict:
    """Inverse of normalise, for inspection: channel name -> physical values."""
    return {c: laps[:, :, i] * SCALE[c] for i, c in enumerate(NORM_CHANNELS)}


# ---------------------------------------------------------------- driver

def load_session(tag: str):
    laps = np.load(os.path.join(PROC, tag + ".npz"))["laps"]
    meta = pd.read_csv(os.path.join(PROC, tag + ".csv"))
    assert len(laps) == len(meta), tag
    return laps, meta


def run(only: str | None = None, out_dir: str = OUT, report_path: str | None = REPORT, verbose=True):
    tags = sorted(os.path.splitext(os.path.basename(f))[0] for f in glob.glob(os.path.join(PROC, "*.npz")))
    if only:
        tags = [t for t in tags if t.startswith(only)]
    broken = [t for t in tags if not os.path.exists(os.path.join(PROC, t + ".csv"))
              or os.path.getsize(os.path.join(PROC, t + ".npz")) == 0]
    for t in broken:
        print(f"skipping {t}: empty npz or missing csv (an interrupted extraction; re-extract it)")
    tags = [t for t in tags if t not in broken]
    if not tags:
        raise SystemExit("no sessions found")

    # pass 1: labels for every lap (metadata only, plus race control from the cache)
    metas = []
    for tag in tags:
        meta = pd.read_csv(os.path.join(PROC, tag + ".csv"))
        meta["tag"] = tag
        meta["idx"] = np.arange(len(meta))
        with np.load(os.path.join(PROC, tag + ".npz")) as d:
            meta["xy_ratio"] = xy_ratio(d["laps"], meta["lap_length_m"].to_numpy())
        rc = openf1.get_json("race_control", session_key=int(meta["session_key"].iloc[0]))
        metas.append(label_laps(meta, rc))
    allm = length_filter(pd.concat(metas, ignore_index=True))

    # pass 2: reference line per circuit and season from dry kept laps (at most 400 each)
    rng = np.random.default_rng(0)
    refs = {}
    os.makedirs(os.path.join(out_dir, "reference"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "wet"), exist_ok=True)
    keep_dry = allm[(allm["removed_by"] == "") & ~allm["wet"]]
    for (ck, yr), g in keep_dry.groupby(["circuit_key", "year"]):
        pick = g.iloc[rng.permutation(len(g))[:400]]
        xyz = []
        for tag, gg in pick.groupby("tag"):
            with np.load(os.path.join(PROC, tag + ".npz")) as d:
                xyz.append(d["laps"][gg["idx"].to_numpy(), :, 6:9] / 10.0)
        refs[(ck, yr)] = build_reference(np.concatenate(xyz))
        np.savez_compressed(os.path.join(out_dir, "reference", f"{ck}_{yr}.npz"),
                            xyz_m=refs[(ck, yr)].astype(np.float32),
                            circuit=g["circuit"].iloc[0])

    # pass 3: project onto the reference, drop laps that leave it, write each session
    lat_stats = []
    for tag in tags:
        m = allm[allm["tag"] == tag]
        kept = m[m["removed_by"] == ""]
        ck = (int(m["circuit_key"].iloc[0]), int(m["year"].iloc[0]))
        if kept.empty or ck not in refs:
            continue
        with np.load(os.path.join(PROC, tag + ".npz")) as d:
            raw = d["laps"]
        lat_all, s_all = project(raw[kept["idx"].to_numpy(), :, 6:9] / 10.0, refs[ck])
        off = np.abs(lat_all).max(axis=1) > OFFLINE_M
        allm.loc[kept.index[off], "removed_by"] = "offline"
        pos = pd.Series(np.arange(len(kept)), index=kept.index)
        kept = kept[~off]
        for split, part in (("dry", kept[~kept["wet"]]), ("wet", kept[kept["wet"]])):
            if part.empty:
                continue
            r = raw[part["idx"].to_numpy()]
            xyz = r[:, :, 6:9] / 10.0
            lateral, s = lat_all[pos[part.index].to_numpy()], s_all[pos[part.index].to_numpy()]
            path = os.path.join(out_dir, "wet" if split == "wet" else "", tag + ".npz")
            np.savez_compressed(path, laps=normalise(r, lateral), xyz_m=xyz.astype(np.float32), s_ref=s,
                                channels=np.array(NORM_CHANNELS))
            lat_stats.append({"tag": tag, "circuit": m["circuit"].iloc[0], "year": int(m["year"].iloc[0]),
                              "split": split, "laps": len(part),
                              "abs_lat_median": float(np.median(np.abs(lateral))),
                              "abs_lat_p99": float(np.percentile(np.abs(lateral), 99)),
                              "abs_lat_max": float(np.abs(lateral).max())})
        out_meta = kept.drop(columns=["tag"]).assign(split=np.where(kept["wet"], "wet", "dry"))
        out_meta.rename(columns={"idx": "processed_index"}).to_csv(os.path.join(out_dir, tag + ".csv"), index=False)

    removed = (allm.assign(n=1).pivot_table(index="tag", columns="removed_by", values="n", aggfunc="sum")
               .fillna(0).astype(int).rename(columns={"": "kept"}))
    for c in FILTERS + ["kept"]:
        if c not in removed:
            removed[c] = 0
    removed = removed[FILTERS + ["kept"]]
    removed["kept_wet"] = allm[(allm["removed_by"] == "") & allm["wet"]].groupby("tag").size()
    removed = removed.fillna(0).astype(int)
    removed.to_csv(os.path.join(out_dir, "removed.csv"))
    text = summary(allm, removed, pd.DataFrame(lat_stats))
    if verbose:
        print(text)
    if report_path:
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(text)
    return allm, removed, pd.DataFrame(lat_stats)


def summary(allm: pd.DataFrame, removed: pd.DataFrame, lat: pd.DataFrame) -> str:
    out = io.StringIO()
    n = len(allm)
    out.write(f"Cleaning report: {allm['tag'].nunique()} sessions, {n:,} laps in\n\n")
    out.write("Removed by each filter (first filter that applies):\n")
    for sess in ("Qualifying", "Race"):
        part = allm[allm["session"] == sess]
        if part.empty:
            continue
        out.write(f"  {sess} ({len(part):,} laps)\n")
        for f in FILTERS:
            k = int((part["removed_by"] == f).sum())
            out.write(f"    {f:8s} {k:7,}  ({100 * k / len(part):5.1f}%)\n")
        kept = part["removed_by"] == ""
        out.write(f"    kept dry {int((kept & ~part['wet']).sum()):7,}   kept wet {int((kept & part['wet']).sum()):,}\n")
    fl = allm[allm["removed_by"] == "flag"]["flag_kind"].value_counts()
    out.write("\n  Flag removals by kind: " + ", ".join(f"{k} {v:,}" for k, v in fl.items()) + "\n")
    out.write("\nKept laps per year (dry / wet):\n")
    k = allm[allm["removed_by"] == ""]
    out.write(k.groupby(["year", "wet"]).size().unstack(fill_value=0).rename(columns={False: "dry", True: "wet"})
              .to_string() + "\n")
    if not lat.empty:
        out.write("\nLateral offset from the reference line, dry laps (metres; a track is about 12-15 m wide):\n")
        d = lat[lat["split"] == "dry"]
        g = d.groupby("circuit").apply(lambda x: pd.Series({
            "laps": x["laps"].sum(),
            "median_abs": np.average(x["abs_lat_median"], weights=x["laps"]),
            "p99_abs_worst_session": x["abs_lat_p99"].max(),
            "max_abs": x["abs_lat_max"].max()}), include_groups=False)
        out.write(g.round(1).to_string() + "\n")
    return out.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="only sessions whose tag starts with this, e.g. 2023_")
    a = ap.parse_args()
    run(a.only)


if __name__ == "__main__":
    main()
