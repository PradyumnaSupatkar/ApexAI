"""Jolpica <-> OpenF1 identifiers for 2023-2026, so phase C can join the historical pace model
(Jolpica driverId / constructorId) to the telemetry data (OpenF1 acronym / team name).

The team table is written by hand (TEAMS) and checked here against the data: every OpenF1
(year, team) must map to one Jolpica constructor in which each of its OpenF1 drivers raced that
year. Drivers are matched by Jolpica's three-letter code, which must be unique per season.
Output: reports/id_map_openf1.csv (identifiers only; no lap data).
"""
from __future__ import annotations

import os

import pandas as pd

import data

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "reports", "id_map_openf1.csv")
ENTRIES = os.path.join(ROOT, "data", "history", "entries.csv")

TEAMS = {   # OpenF1 team name -> Jolpica constructorId (hand-checked, 2023-2026)
    "Alfa Romeo": "alfa", "Kick Sauber": "sauber", "Audi": "audi",
    "AlphaTauri": "alphatauri", "RB": "rb", "Racing Bulls": "rb",
    "Red Bull Racing": "red_bull", "Haas F1 Team": "haas", "Alpine": "alpine",
    "Aston Martin": "aston_martin", "Cadillac": "cadillac", "Ferrari": "ferrari",
    "McLaren": "mclaren", "Mercedes": "mercedes", "Williams": "williams",
}


def build() -> pd.DataFrame:
    idx = data.load_split()
    of = idx.groupby(["year", "driver", "team"]).size().rename("openf1_laps").reset_index()
    en = pd.read_csv(ENTRIES)
    en = en[en["season"] >= of["year"].min()]
    codes = en.groupby(["season", "code"])["driver"].nunique()
    assert (codes == 1).all(), f"Jolpica codes not unique: {codes[codes > 1]}"
    drv = en.drop_duplicates(["season", "code"])[["season", "code", "driver"]]
    m = of.merge(drv, left_on=["year", "driver"], right_on=["season", "code"], how="left",
                 suffixes=("_openf1", "_jolpica"))
    assert m["driver_jolpica"].notna().all(), m[m["driver_jolpica"].isna()]
    m["constructor"] = m["team"].map(TEAMS)
    assert m["constructor"].notna().all(), f"teams without a mapping: {set(m.loc[m['constructor'].isna(), 'team'])}"
    raced = set(zip(en["season"], en["driver"], en["constructor"]))
    ok = [(y, d, c) in raced for y, d, c in zip(m["year"], m["driver_jolpica"], m["constructor"])]
    bad = m[[not x for x in ok]]
    out = m.rename(columns={"driver_openf1": "openf1_driver", "team": "openf1_team",
                            "driver_jolpica": "jolpica_driver", "constructor": "jolpica_constructor"})
    out["checked"] = ok
    return out[["year", "openf1_driver", "openf1_team", "jolpica_driver", "jolpica_constructor", "openf1_laps", "checked"]], bad


def main():
    out, bad = build()
    out.to_csv(OUT, index=False)
    print(f"{len(out)} driver-team-years -> {OUT}; not confirmed by a race entry: {len(bad)}")
    if len(bad):
        print(bad.to_string())


if __name__ == "__main__":
    main()
