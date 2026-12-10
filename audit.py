"""Audit the extracted dataset in data/processed/ (reads only the per-lap CSV metadata).

Prints a short report and saves it to reports/audit.txt:
  - build status and failed sessions (data/build.log, data/build_errors.log)
  - sessions and laps per year, skip reasons from the build log
  - laps per driver-team pair, with the held-out 2025 transfer pairs called out
  - lap-length outliers per circuit, and circuits whose length changed between years

  .venv\\Scripts\\python audit.py
"""
from __future__ import annotations

import ast
import glob
import io
import os
import re
from collections import Counter

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
PROC = os.path.join(ROOT, "data", "processed")
REPORT = os.path.join(ROOT, "reports", "audit.txt")

# Driver transfers held out of training: (driver, team name as OpenF1 writes it, year).
HELD_OUT = [
    ("HAM", "Ferrari", 2025),
    ("SAI", "Williams", 2025),
    ("OCO", "Haas F1 Team", 2025),
    ("HUL", "Kick Sauber", 2025),
    ("LAW", "Red Bull Racing", 2025),
    ("TSU", "Red Bull Racing", 2025),
    ("LAW", "Racing Bulls", 2025),
    ("TSU", "Racing Bulls", 2025),
]
OUTLIER_PCT = 3.0       # a lap is a length outlier if it is this far (%) from its circuit-year median
LAYOUT_PCT = 1.0        # a circuit-year median this far from the circuit median suggests a layout change


def load_meta() -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(PROC, "*.csv")))
    frames = []
    for f in files:
        d = pd.read_csv(f)
        d["file"] = os.path.splitext(os.path.basename(f))[0]
        frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def build_status(out):
    log = os.path.join(ROOT, "data", "build.log")
    lines = open(log, encoding="utf-8", errors="replace").read().splitlines() if os.path.exists(log) else []
    done = bool(lines) and lines[-1].strip() == "DATASET DONE"
    total = next((int(m.group(1)) for l in lines if (m := re.match(r"(\d+) sessions to process", l))), None)
    progress = [l for l in lines if l.startswith("[")]
    out.write(f"Build: {'finished (DATASET DONE)' if done else 'NOT finished'}; "
              f"{progress[-1].split(']')[0][1:] if progress else '?'} sessions processed of {total}\n")
    skips = Counter()
    for l in lines:
        m = re.search(r"laps saved, skipped (\{.*\})", l)
        if m:
            skips.update(ast.literal_eval(m.group(1)))
    out.write(f"Laps skipped during extraction: {dict(skips) or 'none'}\n")
    no_data = [l.split(":")[0] for l in lines if "nothing extracted" in l or "no laps" in l]
    if no_data:
        out.write(f"Sessions with nothing extracted: {', '.join(no_data)}\n")
    broken = [os.path.basename(f) for f in glob.glob(os.path.join(PROC, "*.npz"))
              if os.path.getsize(f) == 0 or not os.path.exists(f[:-4] + ".csv")]
    if broken:
        out.write(f"Broken outputs (empty npz or no csv; interrupted, then skipped as 'exists'): "
                  f"{', '.join(broken)}\n")
    failed = [l[len("FAILED "):] for l in lines if l.startswith("FAILED ")]
    err = os.path.join(ROOT, "data", "build_errors.log")
    if os.path.exists(err):
        heads = [l for l in open(err, encoding="utf-8", errors="replace").read().splitlines()
                 if l and not l.startswith((" ", "Traceback")) and ": " in l and l[:4].isdigit()]
        failed = sorted(set(failed) | set(heads))
    out.write(f"Failed sessions: {len(failed)}\n")
    for f in failed:
        out.write(f"  {f[:160]}\n")
    return done


def main():
    out = io.StringIO()
    out.write("Ghost laps dataset audit\n========================\n\n")
    build_status(out)
    m = load_meta()
    if m.empty:
        out.write("No sessions in data/processed.\n")
        print(out.getvalue())
        return
    out.write(f"\nTotal: {m['file'].nunique()} sessions, {len(m):,} laps\n\n")

    out.write("Sessions and laps per year\n")
    per = m.groupby(["year", "session"]).agg(sessions=("file", "nunique"), laps=("lap_number", "size"))
    out.write(per.unstack("session").fillna(0).astype(int).to_string() + "\n")
    both = m.groupby(["year", "circuit"])["session"].agg(lambda s: set(s))
    half = [f"{y} {c}: only {', '.join(sorted(s))}" for (y, c), s in both.items() if len(s) < 2]
    out.write("Weekends with only one of qualifying/race: " + ("; ".join(half) if half else "none") + "\n\n")

    out.write("Per lap flags (before cleaning)\n")
    wet = m["rain"].astype(str).eq("True") | m["compound"].isin(["INTERMEDIATE", "WET"])
    for name, mask in [("pit out", m["pit_out"]), ("pit in", m["pit_in"]), ("wet (rain or inter/wet tyre)", wet),
                       ("compound missing/unknown", m["compound"].isna() | m["compound"].eq("UNKNOWN"))]:
        out.write(f"  {name:30s} {int(mask.sum()):7,}  ({100 * mask.mean():.1f}%)\n")

    out.write("\nLaps per driver-team-season (all sessions, before cleaning)\n")
    pairs = m.groupby(["year", "team", "driver"]).size().rename("laps").reset_index()
    out.write(f"  {len(pairs)} driver-team-season pairs; laps per pair: median {int(pairs['laps'].median())}, "
              f"min {int(pairs['laps'].min())}, max {int(pairs['laps'].max())}\n")
    small = pairs[pairs["laps"] < 200].sort_values("laps")
    out.write(f"  Pairs with fewer than 200 laps ({len(small)}):\n")
    for _, r in small.iterrows():
        out.write(f"    {r['year']} {r['driver']} {r['team']}: {r['laps']}\n")
    wide = pairs.pivot_table(index=["driver"], columns="year", values="laps", aggfunc="sum").fillna(0).astype(int)
    out.write("\n  Laps per driver and year (all teams):\n" + wide.to_string() + "\n")

    out.write("\nHeld-out transfer pairs (2025)\n")
    sess = m.groupby(["year", "team", "driver"])["file"].nunique()
    for drv, team, yr in HELD_OUT:
        n = int(pairs[(pairs["driver"] == drv) & (pairs["team"] == team) & (pairs["year"] == yr)]["laps"].sum())
        ns = int(sess.get((yr, team, drv), 0))
        out.write(f"  {drv} x {team} {yr}: {n:5,} laps in {ns} sessions\n")
    out.write("  Other teams of these drivers, for the 'before' side:\n")
    for drv in sorted({d for d, _, _ in HELD_OUT}):
        rows = pairs[pairs["driver"] == drv]
        out.write("    " + drv + ": " + ", ".join(f"{r.year} {r.team} {r.laps}" for r in rows.itertuples()) + "\n")

    out.write(f"\nLap length per circuit (integrated from speed); outliers are > {OUTLIER_PCT}% "
              f"from the circuit-year median\n")
    rows = []
    for (ck, circ), g in m.groupby(["circuit_key", "circuit"]):
        med_all = g["lap_length_m"].median()
        by_year = g.groupby("year")["lap_length_m"].median()
        med = g.groupby("year")["lap_length_m"].transform("median")
        dev = 100 * (g["lap_length_m"] - med) / med
        n_out = int((dev.abs() > OUTLIER_PCT).sum())
        layout = [f"{y}:{v:.0f}" for y, v in by_year.items() if abs(100 * (v - med_all) / med_all) > LAYOUT_PCT]
        rows.append((circ, len(g), med_all, by_year.min(), by_year.max(), n_out, 100 * n_out / len(g),
                     " ".join(layout)))
    t = pd.DataFrame(rows, columns=["circuit", "laps", "median_m", "min_year_median", "max_year_median",
                                    "outliers", "outlier_pct", f"years >{LAYOUT_PCT}% off"])
    out.write(t.round(1).to_string(index=False) + "\n")
    worst = m.assign(dev=100 * (m["lap_length_m"] - m.groupby(["circuit_key", "year"])["lap_length_m"]
                                .transform("median")) / m.groupby(["circuit_key", "year"])["lap_length_m"]
                     .transform("median"))
    worst = worst.loc[worst["dev"].abs().sort_values(ascending=False).index[:10]]
    out.write("\n  Ten largest deviations:\n")
    for r in worst.itertuples():
        out.write(f"    {r.file} {r.driver} lap {r.lap_number}: {r.lap_length_m:.0f} m ({r.dev:+.1f}%), "
                  f"lap time {r.lap_time:.1f} s, pit_in={r.pit_in} pit_out={r.pit_out}\n")

    text = out.getvalue()
    print(text)
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"saved {REPORT}")


if __name__ == "__main__":
    main()
