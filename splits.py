"""Train / validation / test splits over the clean dry laps, saved as an index (no data copies).

  test        every lap of the four held-out 2025 driver transfers (that driver in that car)
  quarantine  the same drivers in the same teams in 2026; never trained on, because they would
              show the model how each test driver drives the new team's car
  val         every remaining lap of a fixed, seeded sample of sessions (no session is split
              between train and val)
  train       everything else

Output: data/splits/laps.csv (one row per dry clean lap: where it is stored and its labels)
        data/splits/vocab.json (condition vocabularies, from train only)
        reports/splits.txt

  .venv\\Scripts\\python splits.py
"""
from __future__ import annotations

import glob
import io
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(ROOT, "data", "clean")
OUT = os.path.join(ROOT, "data", "splits", "laps.csv")
REPORT = os.path.join(ROOT, "reports", "splits.txt")

TEST_PAIRS = [("HAM", "Ferrari", 2025), ("SAI", "Williams", 2025),
              ("OCO", "Haas F1 Team", 2025), ("HUL", "Kick Sauber", 2025)]
# The 2025 move continued into 2026 (Sauber became Audi).
QUARANTINE_PAIRS = [("HAM", "Ferrari", 2026), ("SAI", "Williams", 2026),
                    ("OCO", "Haas F1 Team", 2026), ("HUL", "Audi", 2026)]
# The old team of each test driver in 2024, and the 2025 teammate in the new car (for baselines).
OLD_TEAM = {"HAM": "Mercedes", "SAI": "Ferrari", "OCO": "Alpine", "HUL": "Haas F1 Team"}
# Phase C (PROMPT-driver-vs-car.md): a fresh held-out set of 2026 moves, and a validation set of
# held-out training-era moves that copies the test condition (driver-car pairs never trained on).
# Mid-season returns whose laps mix pre- and post-move stints (Lawson at Racing Bulls 2025/2026)
# are left out of both, as are stints of under 5 sessions.
TEST2026_PAIRS = [("BOT", "Cadillac", 2026), ("PER", "Cadillac", 2026), ("HAD", "Red Bull Racing", 2026),
                  ("LAW", "Red Bull Racing", 2026), ("TSU", "Racing Bulls", 2026)]
VALC_PAIRS = [("ALO", "Aston Martin", 2023), ("GAS", "Alpine", 2023), ("HUL", "Haas F1 Team", 2023),
              ("RIC", "AlphaTauri", 2023), ("COL", "Alpine", 2025), ("TSU", "Red Bull Racing", 2025)]
OUT_C = os.path.join(ROOT, "data", "splits", "laps_c.csv")
VOCAB_C = os.path.join(ROOT, "data", "splits", "vocab_c.json")
VAL_FRACTION = 0.12
SEED = 0


def load_index() -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(os.path.join(CLEAN, "*.csv"))):
        tag = os.path.splitext(os.path.basename(f))[0]
        if tag == "removed":
            continue
        m = pd.read_csv(f)
        m = m[m["split"] == "dry"].reset_index(drop=True)
        m["tag"] = tag
        m["row"] = np.arange(len(m))  # row in data/clean/<tag>.npz
        rows.append(m)
    d = pd.concat(rows, ignore_index=True)
    d["team_season"] = d["team"] + " " + d["year"].astype(str)
    keep = ["tag", "row", "year", "circuit", "circuit_key", "session", "session_key", "driver", "team",
            "team_season", "lap_number", "lap_time", "compound", "tyre_age", "stint", "lap_length_m",
            "track_temp", "air_temp"]
    return d[keep]


def pair_mask(d: pd.DataFrame, pairs) -> pd.Series:
    m = pd.Series(False, index=d.index)
    for drv, team, yr in pairs:
        m |= (d["driver"] == drv) & (d["team"] == team) & (d["year"] == yr)
    return m


def make_splits(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["split"] = "train"
    d.loc[pair_mask(d, QUARANTINE_PAIRS), "split"] = "quarantine"
    d.loc[pair_mask(d, TEST_PAIRS), "split"] = "test"
    rng = np.random.default_rng(SEED)
    sessions = d[["tag", "year", "session"]].drop_duplicates().sort_values("tag")
    val_tags = []
    for _, g in sessions.groupby(["year", "session"]):
        k = max(1, int(round(VAL_FRACTION * len(g))))
        val_tags += list(g["tag"].iloc[rng.permutation(len(g))[:k]])
    d.loc[d["tag"].isin(val_tags) & (d["split"] == "train"), "split"] = "val"
    return d


def check(d: pd.DataFrame):
    train = d[d["split"] == "train"]
    for drv, team, yr in TEST_PAIRS + QUARANTINE_PAIRS:
        n = ((train["driver"] == drv) & (train["team"] == team) & (train["year"] == yr)).sum()
        assert n == 0, f"{drv} {team} {yr} leaked into train ({n} laps)"
    for drv, team, yr in TEST_PAIRS:
        assert ((d["split"] == "test") & (d["driver"] == drv) & (d["team"] == team)).sum() > 0, (drv, team)
    # no session in both train and val
    both = set(d[d["split"] == "train"]["tag"]) & set(d[d["split"] == "val"]["tag"])
    assert not both, both
    # every test driver still has train laps in another car (otherwise the transfer is impossible)
    for drv, _, _ in TEST_PAIRS:
        assert (train["driver"] == drv).sum() > 500, drv


def report(d: pd.DataFrame) -> str:
    out = io.StringIO()
    out.write("Splits over clean dry laps\n\n")
    s = d.groupby("split").agg(laps=("row", "size"), sessions=("tag", "nunique"), drivers=("driver", "nunique"))
    out.write(s.loc[[x for x in ["train", "val", "test", "quarantine"] if x in s.index]].to_string() + "\n\n")
    out.write("Validation sessions: " + ", ".join(sorted(d[d["split"] == "val"]["tag"].unique())) + "\n\n")
    out.write("Test pairs (laps, qualifying laps, circuits):\n")
    for drv, team, yr in TEST_PAIRS:
        g = d[(d["split"] == "test") & (d["driver"] == drv) & (d["team"] == team)]
        out.write(f"  {drv} x {team} {yr}: {len(g):5,} laps, {int((g['session'] == 'Qualifying').sum()):4} qualifying, "
                  f"{g['circuit'].nunique()} circuits\n")
    out.write("Quarantined (not used for training or validation):\n")
    for drv, team, yr in QUARANTINE_PAIRS:
        g = d[(d["split"] == "quarantine") & (d["driver"] == drv) & (d["team"] == team)]
        out.write(f"  {drv} x {team} {yr}: {len(g):5,} laps\n")
    out.write("Train laps of the test drivers in other cars:\n")
    tr = d[d["split"] == "train"]
    for drv, _, _ in TEST_PAIRS:
        g = tr[tr["driver"] == drv].groupby("team_season").size()
        out.write(f"  {drv}: " + ", ".join(f"{k} {v}" for k, v in g.items()) + "\n")
    out.write("\nLawson/Tsunoda (Red Bull <-> Racing Bulls, 2025) is not a test pair: two races only. "
              "Their laps stay in train/val.\n")
    return out.getvalue()


def phase_c():
    """Phase C index: the phase B/v2 index with the validation and test moves taken out of train
    (and of val), as 'valc' and 'test2026'. Vocabularies from the remaining train laps."""
    d = pd.read_csv(OUT)
    d.loc[pair_mask(d, VALC_PAIRS) & d["split"].isin(["train", "val"]), "split"] = "valc"
    d.loc[pair_mask(d, TEST2026_PAIRS) & d["split"].isin(["train", "val"]), "split"] = "test2026"
    train = d[d["split"] == "train"]
    for drv, team, yr in VALC_PAIRS + TEST2026_PAIRS:
        assert not ((train["driver"] == drv) & (train["team"] == team) & (train["year"] == yr)).any()
    d.to_csv(OUT_C, index=False)
    import data
    data.save_vocabs(data.build_vocabs(train.reset_index(drop=True)), VOCAB_C)
    s = d.groupby("split").agg(laps=("row", "size"), sessions=("tag", "nunique"), drivers=("driver", "nunique"))
    text = "Phase C splits (data/splits/laps_c.csv)\n\n" + s.to_string() + "\n\n"
    for name, pairs in (("valc", VALC_PAIRS), ("test2026", TEST2026_PAIRS)):
        for drv, team, yr in pairs:
            g = d[(d["split"] == name) & (d["driver"] == drv) & (d["team"] == team) & (d["year"] == yr)]
            text += f"  {name:8s} {drv} x {team} {yr}: {len(g):5,} laps, {g['tag'].nunique()} sessions\n"
    with open(os.path.join(ROOT, "reports", "splits_c.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


def main():
    import sys
    if "--phase-c" in sys.argv:
        return phase_c()
    d = make_splits(load_index())
    check(d)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    d.to_csv(OUT, index=False)
    import data  # vocabularies for the model, from train only
    data.save_vocabs(data.build_vocabs(d[d["split"] == "train"].reset_index(drop=True)))
    text = report(d)
    print(text)
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
