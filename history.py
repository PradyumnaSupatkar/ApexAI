"""Phase A: tables of historical F1 results from Jolpica F1 data.

Source, primary: the free (14-day delayed) Jolpica database dump, CSV, downloaded once to
data/jolpica_dump/ (gitignored) and checked against its published SHA-256. Rounds the dump does
not have yet (the end of the current season) come from the cached API responses of jolpica.py.
Data licence: CC BY-NC-SA 4.0, non-commercial (Jolpica terms, checked 2026-12-11).

Writes to data/history/ (gitignored; derived, not published raw) and a summary to
reports/history.txt:

  races.csv        season, round, date, circuit, race name
  entries.csv      one row per driver and race: constructor, organisation (team lineage), grid,
                   finishing status class, laps completed
  qualifying.csv   one row per driver and qualifying session: best time per segment (q1, q2, q3, s),
                   the latest segment reached, and the format of that season
  quali_pairs.csv  teammate pairs per session, compared in their common segment (the latest segment
                   both reached; in 2006-2009 never Q3, which was run on race fuel)
  race_pace.csv    one row per driver and race: median of the clean laps and their number
  sessions.csv     per qualifying session: pole time, the probably-wet score and flag
  stints.csv       per driver and race: the stint with one organisation, races before in it, returning
  moves.csv        per driver, season and stint: first round, races before this season in the stint,
                   move (the stint starts this season after an earlier F1 race), mid-season, returning

Clean race laps: lap 1, pit-in and pit-out laps (from the pit-stop table where it exists) and laps
slower than 107% of the driver's median for that race are dropped; drivers with fewer than
MIN_CLEAN clean laps, or who retired with a mechanical failure, get no race pace.

Probably wet: the session's best time against the same circuit's best times in the two seasons
either side, minus that season's median of the same ratio (which removes rule changes that slow or
speed up every circuit at once). A score above WET_SCORE (log ratio) flags the session. A layout
change at a circuit also moves the score; the phase B fit uses a robust likelihood, so a missed or
false flag does little harm.
"""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(ROOT, "data", "jolpica")
DUMP = os.path.join(ROOT, "data", "jolpica_dump", "csv")
DUMP_SHA256 = "d5363cd63949a16ab25ab3486ce22d580df2b3bf81ca1daeeccca815cf7b486c"   # delayed dump of 2026-11-22
FIRST_SEASON = 1996
OUT = os.path.join(ROOT, "data", "history")
REPORT = os.path.join(ROOT, "reports", "history.txt")
MIN_CLEAN = 10
SLOW = 1.07
WET_SCORE = 0.04
OUTLIER_PCT = 5.0

# Constructor ids that are the same organisation (same factory and staff) under another name.
# A driver moving between two names of one organisation has not changed team. Hand-checked against
# the constructor ids present in the data (see check_lineage).
LINEAGE = {
    # Jordan -> Midland -> Spyker -> Force India -> Racing Point -> Aston Martin
    "jordan": "silverstone", "mf1": "silverstone", "spyker_mf1": "silverstone", "spyker": "silverstone",
    "force_india": "silverstone", "racing_point": "silverstone", "aston_martin": "silverstone",
    # Sauber -> BMW Sauber -> Sauber -> Alfa Romeo -> Kick Sauber -> Audi
    "sauber": "hinwil", "bmw_sauber": "hinwil", "alfa": "hinwil", "audi": "hinwil",
    # Minardi -> Toro Rosso -> AlphaTauri -> RB (Racing Bulls)
    "minardi": "faenza", "toro_rosso": "faenza", "alphatauri": "faenza", "rb": "faenza",
    # Stewart -> Jaguar -> Red Bull
    "stewart": "milton_keynes", "jaguar": "milton_keynes", "red_bull": "milton_keynes",
    # Tyrrell -> BAR -> Honda -> Brawn -> Mercedes
    "tyrrell": "brackley", "bar": "brackley", "honda": "brackley", "brawn": "brackley", "mercedes": "brackley",
    # Benetton -> Renault -> Lotus F1 -> Renault -> Alpine
    "benetton": "enstone", "renault": "enstone", "lotus_f1": "enstone", "alpine": "enstone",
    # Lotus Racing (2010) -> Caterham
    "lotus_racing": "caterham", "caterham": "caterham",
    # Virgin -> Marussia -> Manor
    "virgin": "banbury", "marussia": "banbury", "manor": "banbury",
    # Footwork -> Arrows
    "footwork": "arrows", "arrows": "arrows",
    # Prost (formerly Ligier)
    "ligier": "prost", "prost": "prost",
    # Toyota, Super Aguri, HRT, Arrows, Haas, McLaren, Ferrari, Williams, Cadillac: one name each
}

MECHANICAL = re.compile(r"engine|gearbox|transmission|hydraulic|electric|power|brake|suspension|clutch|"
                        r"fuel|oil|water|throttle|turbo|ers|battery|mechanical|exhaust|overheating|"
                        r"driveshaft|differential|wheel|tyre|puncture|steering|radiator|halfshaft|"
                        r"cooling|pneumatic|vibration|technical|retired|axle|spark|alternator|"
                        r"distributor|injection|launch|ignition|seat|safety concerns|water leak|"
                        r"electronics|cv joint|refuel|fire|chassis|front wing|rear wing|undertray|"
                        r"broken wing|out of fuel|stalled", re.I)
FINISHED = re.compile(r"^(finished|\+\d+ laps?|lapped)$", re.I)
NO_START = re.compile(r"did not (start|qualify|prequalify)|withdrew|not classified|excluded|107%", re.I)


def org(constructor: str) -> str:
    return LINEAGE.get(constructor, constructor)


def _races(stage: str, season: int, rnd: int | None = None) -> list[dict]:
    """API-cache pages (jolpica.py) of one stage, as Ergast 'Races' objects."""
    d = os.path.join(CACHE, str(season), *([str(rnd)] if rnd else []), stage)
    out = []
    for f in sorted(glob.glob(os.path.join(d, "o*.json"))):
        with open(f, encoding="utf-8") as fh:
            out += json.load(fh)["MRData"]["RaceTable"]["Races"]
    return out


def hms(t) -> float:
    """'00:01:32.509' (dump) or '1:32.509' (API) -> seconds."""
    if not isinstance(t, str) or not t.strip():
        return np.nan
    parts = t.strip().split(":")
    try:
        v = [float(x) for x in parts]
    except ValueError:
        return np.nan
    out = 0.0
    for x in v:
        out = out * 60 + x
    return out


def status_class(s: str) -> str:
    if FINISHED.match(s or ""):
        return "finished"
    if NO_START.search(s or ""):
        return "dns"
    if MECHANICAL.search(s or ""):
        return "mechanical"
    return "other"          # accident, collision, spun off, disqualified, ...


def quali_format(y: int) -> str:
    if y >= 2006:
        return "knockout"            # Q1/Q2/Q3 (2006-2009: Q3 on race fuel)
    if y >= 2003:
        return "single_lap_fuel"     # one flying lap, 2003-2005 on race fuel
    return "open_hour"               # up to 2002: best of 12 laps in one hour, low fuel


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(DUMP, f"formula_one_{name}.csv"), low_memory=False)


def load_dump() -> dict[str, pd.DataFrame]:
    """races, entries (all session types), laps, pits from the database dump."""
    sea = _read("season")[["id", "year"]].rename(columns={"id": "season_id", "year": "season"})
    circ = _read("circuit")[["id", "reference"]].rename(columns={"id": "circuit_id", "reference": "circuit"})
    rd = _read("round").merge(sea, on="season_id").merge(circ, on="circuit_id")
    rd = rd[rd["is_cancelled"] != "t"]
    races = rd.rename(columns={"number": "round", "name": "race"})[["id", "season", "round", "date", "circuit", "race"]]
    ses = _read("session")[["id", "round_id", "type", "has_time_data"]].rename(columns={"id": "session_id"})
    ses = ses.merge(races.rename(columns={"id": "round_id"})[["round_id", "season", "round"]], on="round_id")
    drv = _read("driver")[["id", "reference", "abbreviation", "date_of_birth"]].rename(
        columns={"id": "driver_id", "reference": "driver", "abbreviation": "code", "date_of_birth": "born"})
    team = _read("team")[["id", "reference"]].rename(columns={"id": "team_id", "reference": "constructor"})
    td = _read("teamdriver")[["id", "driver_id", "team_id"]].rename(columns={"id": "team_driver_id"})
    td = td.merge(drv, on="driver_id").merge(team, on="team_id")
    re_ = _read("roundentry")[["id", "team_driver_id"]].rename(columns={"id": "round_entry_id"}).merge(td, on="team_driver_id")
    se = _read("sessionentry").rename(columns={"id": "session_entry_id"})
    se = se.merge(ses, on="session_id").merge(re_, on="round_entry_id")
    lap = _read("lap")
    best = lap[lap["is_entry_fastest_lap"] == "t"].drop_duplicates("session_entry_id")[["session_entry_id", "time"]]
    se = se.merge(best.rename(columns={"time": "best_lap"}), on="session_entry_id", how="left")
    key = se[["session_entry_id", "season", "round", "driver", "type"]]
    laps = lap[lap["number"].notna()].merge(key, on="session_entry_id")
    laps = laps[laps["type"] == "R"]
    laps = pd.DataFrame({"season": laps["season"], "round": laps["round"], "driver": laps["driver"],
                         "lap": laps["number"].astype(int), "t": laps["time"].map(hms)})
    pit = _read("pitstop").merge(lap[["id", "number"]].rename(columns={"id": "lap_id", "number": "lap"}), on="lap_id", how="left")
    pit = pit.merge(key, on="session_entry_id")
    pits = pit[pit["type"] == "R"][["season", "round", "driver", "lap"]].dropna()
    return {"races": races.drop(columns="id"), "se": se, "laps": laps, "pits": pits.astype({"lap": int})}


def dump_tables(d: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    se = d["se"]
    se = se.assign(org=se["constructor"].map(org))
    r = se[se["type"] == "R"]
    entries = pd.DataFrame({"season": r["season"], "round": r["round"], "driver": r["driver"], "code": r["code"],
                            "born": r["born"], "constructor": r["constructor"], "org": r["org"],
                            "grid": pd.to_numeric(r["grid"], errors="coerce").fillna(0).astype(int),
                            "status": r["detail"].fillna(""), "laps": pd.to_numeric(r["laps_completed"], errors="coerce")})
    entries["status_class"] = entries["status"].map(status_class)
    q = se[se["type"].isin(["Q1", "Q2", "Q3", "QB", "QA"])].copy()
    q["t"] = q["best_lap"].map(hms)
    q["col"] = q["type"].map({"Q1": "q1", "Q2": "q2", "Q3": "q3", "QB": "s", "QA": "s_agg"})
    wide = q.pivot_table(index=["season", "round", "driver", "constructor", "org"], columns="col", values="t",
                         aggfunc="min").reset_index()
    for c in ("q1", "q2", "q3", "s", "s_agg"):
        if c not in wide:
            wide[c] = np.nan
    # single-session formats: the qualifying time goes in q1 (2005's aggregate rounds: the QA time)
    old = wide["season"] < 2006
    wide.loc[old, "q1"] = wide.loc[old, "s"].fillna(wide.loc[old, "s_agg"])
    return entries.reset_index(drop=True), wide.drop(columns=["s", "s_agg"])


def api_tables(missing: list[tuple[int, int]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """entries, qualifying, laps, pits for rounds the dump lacks, from the API cache."""
    E, Q, L, P = [], [], [], []
    for y, rd in missing:
        for r in _races("results", y):
            if int(r["round"]) != rd:
                continue
            for e in r.get("Results", []):
                c = e["Constructor"]["constructorId"]
                E.append({"season": y, "round": rd, "driver": e["Driver"]["driverId"], "code": e["Driver"].get("code", ""),
                          "born": e["Driver"].get("dateOfBirth", ""), "constructor": c, "org": org(c),
                          "grid": int(e.get("grid", 0) or 0), "status": e.get("status", ""),
                          "laps": int(e.get("laps", 0) or 0)})
        for r in _races("qualifying", y):
            if int(r["round"]) != rd:
                continue
            for e in r.get("QualifyingResults", []):
                c = e["Constructor"]["constructorId"]
                Q.append({"season": y, "round": rd, "driver": e["Driver"]["driverId"], "constructor": c, "org": org(c),
                          **{k.lower(): hms(e.get(k)) for k in ("Q1", "Q2", "Q3")}})
        L += [{"season": y, "round": rd, "driver": t["driverId"], "lap": int(l["number"]), "t": hms(t["time"])}
              for r in _races("laps", y, rd) for l in r.get("Laps", []) for t in l["Timings"]]
        P += [{"season": y, "round": rd, "driver": p["driverId"], "lap": int(p["lap"])}
              for r in _races("pitstops", y, rd) for p in r.get("PitStops", [])]
    e = pd.DataFrame(E)
    if len(e):
        e["status_class"] = e["status"].map(status_class)
    return e, pd.DataFrame(Q), pd.DataFrame(L), pd.DataFrame(P)


def load() -> dict[str, pd.DataFrame]:
    d = load_dump()
    entries, q = dump_tables(d)
    races, laps, pits = d["races"], d["laps"], d["pits"]
    # rounds that are in the schedule but have no race results in the dump: take them from the API cache
    have = set(zip(entries["season"], entries["round"]))
    today = pd.Timestamp.today().strftime("%Y-%m-%d")
    missing = [(int(y), int(r)) for y, r, dt in zip(races["season"], races["round"], races["date"])
               if (y, r) not in have and y >= FIRST_SEASON and str(dt) < today]
    if missing:
        e2, q2, l2, p2 = api_tables(missing)
        entries = pd.concat([entries, e2], ignore_index=True)
        q = pd.concat([q, q2], ignore_index=True)
        laps = pd.concat([laps, l2], ignore_index=True)
        pits = pd.concat([pits, p2], ignore_index=True)
    q["format"] = q["season"].map(quali_format)
    knock = q["format"] == "knockout"
    q["segment"] = np.where(knock, np.select([q["q3"].notna(), q["q2"].notna(), q["q1"].notna()], [3, 2, 1], 0),
                            np.where(q["q1"].notna(), 1, 0))
    q["best"] = q[["q1", "q2", "q3"]].min(axis=1)
    return {"races": races, "entries": entries, "qualifying": q, "laps": laps.dropna(), "pits": pits,
            "missing": pd.DataFrame(missing, columns=["season", "round"])}


def quali_pairs(q: pd.DataFrame) -> pd.DataFrame:
    """Teammates (same constructor, same session) in their common segment. In 2006-2009 the
    comparison never uses Q3 (race fuel), it falls back to Q2 when both reached Q3."""
    rows = []
    for (y, rd, c), g in q[q["segment"] > 0].groupby(["season", "round", "constructor"]):
        g = g.sort_values("driver")
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                a, b = g.iloc[i], g.iloc[j]
                seg = int(min(a["segment"], b["segment"]))
                if a["format"] == "knockout" and 2006 <= y <= 2009:
                    seg = min(seg, 2)
                col = f"q{seg}"
                ta, tb = a[col], b[col]
                if np.isnan(ta) or np.isnan(tb):
                    continue
                rows.append({"season": y, "round": rd, "constructor": c, "org": a["org"], "format": a["format"],
                             "segment": seg, "driver_a": a["driver"], "driver_b": b["driver"], "time_a": ta,
                             "time_b": tb, "gap_pct": 100 * np.log(ta / tb)})
    p = pd.DataFrame(rows)
    p["outlier"] = p["gap_pct"].abs() > OUTLIER_PCT   # flagged, not dropped: phase B uses a robust likelihood
    return p


def session_table(q: pd.DataFrame, races: pd.DataFrame) -> pd.DataFrame:
    s = q.groupby(["season", "round"])["best"].min().rename("pole").reset_index()
    s = s.merge(races[["season", "round", "circuit"]], on=["season", "round"], how="left")
    s["log_pole"] = np.log(s["pole"])
    ref = []
    for _, r in s.iterrows():
        nb = s[(s["circuit"] == r["circuit"]) & (s["season"] != r["season"]) & ((s["season"] - r["season"]).abs() <= 2)]
        ref.append(nb["log_pole"].median() if len(nb) else np.nan)
    s["ratio"] = s["log_pole"] - np.array(ref)
    s["score"] = s["ratio"] - s.groupby("season")["ratio"].transform("median")
    s["probably_wet"] = s["score"] > WET_SCORE
    return s


def race_pace(laps: pd.DataFrame, pits: pd.DataFrame, entries: pd.DataFrame) -> pd.DataFrame:
    """Median clean race lap per driver and race (see the module docstring for 'clean')."""
    lp = laps[(laps["lap"] > 1) & (laps["season"] >= FIRST_SEASON)]
    pit_rounds = set(zip(pits["season"], pits["round"]))
    bad = pd.concat([pits, pits.assign(lap=pits["lap"] + 1)])[["season", "round", "driver", "lap"]].drop_duplicates()
    lp = lp.merge(bad.assign(pit=True), on=["season", "round", "driver", "lap"], how="left")
    lp = lp[lp["pit"].isna()]
    lp = lp[lp["t"] <= SLOW * lp.groupby(["season", "round", "driver"])["t"].transform("median")]
    p = lp.groupby(["season", "round", "driver"])["t"].agg(pace="median", n_clean="size").reset_index()
    p["pit_data"] = [(y, r) in pit_rounds for y, r in zip(p["season"], p["round"])]
    p = p.merge(entries[["season", "round", "driver", "constructor", "org", "status_class"]],
                on=["season", "round", "driver"], how="left")
    return p[(p["n_clean"] >= MIN_CLEAN) & (p["status_class"] != "mechanical")].reset_index(drop=True)


def stints(entries: pd.DataFrame) -> pd.DataFrame:
    """Per driver and race: the stint (a run of consecutive races with one organisation) and the
    number of earlier races in that stint. A new stint after the driver's first race is a move:
    a change of team between seasons, a mid-season swap, or a return to an old team (returning)."""
    e = entries[entries["status_class"] != "dns"].sort_values(["season", "round"])
    out = []
    for d, g in e.groupby("driver", sort=False):
        orgs = g["org"].to_numpy()
        new = np.r_[True, orgs[1:] != orgs[:-1]]
        sid = np.cumsum(new)
        seen, ret = set(), []
        for o, n in zip(orgs, new):
            ret.append(n and o in seen)
            seen.add(o)
        h = g[["driver", "season", "round", "org", "constructor"]].copy()
        h["stint"] = sid
        h["race_in_stint"] = h.groupby("stint").cumcount()       # races before this one in the stint
        h["stint_is_move"] = sid > 1
        h["returning"] = pd.Series(ret, index=h.index).groupby(h["stint"]).transform("first")
        h["career_race"] = np.arange(len(h))
        out.append(h)
    return pd.concat(out, ignore_index=True)


def moves(st: pd.DataFrame) -> pd.DataFrame:
    """Per driver, season and stint: first round of the stint in that season, whether the stint
    started this season (a move this season), races before this season in the stint."""
    g = st.groupby(["driver", "season", "stint"], sort=False)
    m = g.agg(org=("org", "first"), constructors=("constructor", lambda c: "/".join(sorted(set(c)))),
              first_round=("round", "min"), races=("round", "size"), races_before_here=("race_in_stint", "min"),
              stint_is_move=("stint_is_move", "first"), returning=("returning", "first")).reset_index()
    m["move"] = m["stint_is_move"] & (m["races_before_here"] == 0)
    first_round_of_season = m.groupby(["driver", "season"])["first_round"].transform("min")
    m["mid_season_move"] = m["move"] & (m["first_round"] > first_round_of_season)
    return m.drop(columns="stint_is_move").sort_values(["season", "driver", "first_round"]).reset_index(drop=True)


def check_lineage(entries: pd.DataFrame) -> list[str]:
    seen = sorted(set(entries["constructor"]))
    return [c for c in LINEAGE if c not in seen]


def main():
    os.makedirs(OUT, exist_ok=True)
    d = load()
    races, entries_all, q_all = d["races"], d["entries"], d["qualifying"]
    st = stints(entries_all)   # the whole history since 1950, so experience before 1996 counts
    mv = moves(st)
    entries = entries_all[entries_all["season"] >= FIRST_SEASON].reset_index(drop=True)
    races = races[races["season"] >= FIRST_SEASON].sort_values(["season", "round"]).reset_index(drop=True)
    q = q_all[q_all["season"] >= FIRST_SEASON].reset_index(drop=True)
    pairs = quali_pairs(q)
    sess = session_table(q, races)
    pace = race_pace(d["laps"], d["pits"], entries)
    mv = mv[mv["season"] >= FIRST_SEASON].reset_index(drop=True)
    st = st[st["season"] >= FIRST_SEASON].reset_index(drop=True)
    for name, df in [("races", races), ("entries", entries), ("qualifying", q), ("quali_pairs", pairs),
                     ("sessions", sess), ("race_pace", pace), ("moves", mv), ("stints", st)]:
        df.to_csv(os.path.join(OUT, f"{name}.csv"), index=False)

    out = []
    w = out.append
    w("Historical tables from Jolpica F1 (data CC BY-NC-SA 4.0; https://github.com/jolpica/jolpica-f1)\n")
    w(f"Source: the delayed database dump (sha256 {DUMP_SHA256[:16]}...), plus the API cache for rounds the dump\n"
      f"lacks: {[(int(a), int(b)) for a, b in d["missing"].to_numpy()]}\n")
    w(f"seasons {races['season'].min()}-{races['season'].max()}, {len(races)} races, {entries['driver'].nunique()} drivers\n")
    per = pd.DataFrame({
        "races": races.groupby("season").size(),
        "quali_rounds": q.groupby("season")["round"].nunique(),
        "quali_rows": q.groupby("season").size(),
        "result_rows": entries.groupby("season").size(),
        "pace_rows": pace.groupby("season").size() if len(pace) else 0,
        "teammate_pairs": pairs.groupby("season").size() if len(pairs) else 0,
        "wet_flags": sess.groupby("season")["probably_wet"].sum(),
        "moves": mv[mv["move"]].groupby("season").size(),
        "mid_season": mv[mv["move"] & mv["mid_season_move"]].groupby("season").size(),
        "returning": mv[mv["move"] & mv["returning"]].groupby("season").size(),
    }).fillna(0).astype(int)
    w("\nPer season (quali_rounds = rounds with qualifying times; moves = new stints with a team after an\n"
      "earlier F1 race: changes between seasons, mid-season swaps and returns to an old team):\n")
    w(per.to_string() + "\n")
    w(f"\nLineage ids not present in the data (check spelling): {check_lineage(entries)}\n")
    w(f"Constructor ids in the data: {sorted(set(entries['constructor']))}\n")
    w(f"\nProbably wet (score > {WET_SCORE}): {int(sess['probably_wet'].sum())} of {len(sess)} qualifying sessions\n")
    top = sess.sort_values("score", ascending=False).head(25)
    w(top[["season", "round", "circuit", "pole", "score"]].round(3).to_string(index=False) + "\n")
    w("\nStatus classes (results): " + entries["status_class"].value_counts().to_string().replace("\n", ", ") + "\n")
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("".join(out))
    print("".join(out))


if __name__ == "__main__":
    main()
