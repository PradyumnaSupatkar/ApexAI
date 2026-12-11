"""Build the static showcase site (docs/, for GitHub Pages) from a finished test run.

The site is the 3D viewer (viewer/app.js in showcase mode) with curated test cases: for each
case, the driver's real lap, the 2025 teammate's lap in the same car and session (car_only), the
model's lap and the same model with the driver label dropped (guidance 0), plus a results panel
computed from the test run's detail CSV.

  docs/index.html, app.js, style.css    copied from viewer/ (showcase.html, app.js, style.css)
  docs/data/cases.json                  the case list: pair, circuit, session, file, errors
  docs/data/cases/<file>.json           one case: reference line and four laps
  docs/data/results.json                per-pair paired results with 95% bootstrap intervals

All lap times shown are integrated from each lap's speed trace, as in the evaluation, so real and
generated laps are compared like for like. No team colours or logos: laps use a neutral palette.

  .venv\\Scripts\\python build_showcase.py --samples runs/samples_test_v2.npz ^
      --detail reports/model_eval_test_v2_detail.csv --rule mean_profile --primary 1
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

import numpy as np
import pandas as pd

import cpu_guard  # noqa: F401  (thread caps)
import data
import evaluate
import export_viewer
import metrics
import splits

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_LICENSE = """# Showcase data

The files in this folder are the showcase cases only: resampled laps (256 points each) for the
held-out 2025 driver transfers, real and generated, built by `build_showcase.py`. The project's
raw dataset and OpenF1 downloads are not published.

Lap data derived from OpenF1 (openf1.org), licensed CC BY-NC-SA 4.0
(https://creativecommons.org/licenses/by-nc-sa/4.0/); this data is shared under the same
license, for non-commercial use. Generated laps are model outputs derived from that data and are
shared under the same license.

This license covers the data in this folder only. The code of the project is licensed
separately (see the repository README).

Unofficial project, not affiliated with Formula 1, the FIA or any team. F1 trademarks belong to
Formula One Licensing B.V.
"""
CLEAN = os.path.join(ROOT, "data", "clean")
OUT = os.path.join(ROOT, "docs")


def clean_lap(row: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    with np.load(os.path.join(CLEAN, row["tag"] + ".npz")) as z:
        return z["laps"][int(row["row"])], z["xyz_m"][int(row["row"])]


def reference(row: pd.Series) -> dict:
    with np.load(os.path.join(CLEAN, "reference", f"{int(row['circuit_key'])}_{int(row['year'])}.npz")) as z:
        ref = z["xyz_m"][::2]
    return {k: [round(float(v), 1) for v in ref[:, i]] for i, k in enumerate("xyz")}


def profile_time(lap: np.ndarray, L: float) -> float:
    return float(metrics.profile_time(metrics.phys(lap)["speed"], L))


def slim(rec: dict) -> dict:
    """Drop what the showcase never draws (rpm, DRS) to keep the site small."""
    return {k: v for k, v in rec.items() if k not in ("rpm", "drs")}


def real_record(row: pd.Series, short: str, desc: str, idx: str) -> dict:
    lap, xyz = clean_lap(row)
    L = float(row["lap_length_m"])
    meta = dict(row.to_dict(), id=idx, lap_time=profile_time(lap, L), lap_length_m=L)
    return slim(dict(export_viewer.lap_record(lap, xyz, meta), short=short, desc=desc))


def gen_record(lap: np.ndarray, target: pd.Series, short: str, desc: str, idx: str) -> dict:
    L = float(target["lap_length_m"])
    meta = {"id": idx, "driver": target["driver"], "team": target["team"], "team_season": target["team_season"],
            "lap_time": profile_time(lap, L), "compound": target["compound"], "tyre_age": target["tyre_age"],
            "lap_length_m": L, "label": desc}
    return slim(dict(export_viewer.generated_record(lap, target, meta), short=short, desc=desc))


def pick_cases(cs: pd.DataFrame, per_pair: int) -> pd.DataFrame:
    """Per pair, up to `per_pair` circuits with both a qualifying and a race case, evenly spread
    over the season; both sessions of each."""
    keep = []
    for drv, g in cs.groupby("driver", sort=False):
        both = g.groupby("circuit")["session"].nunique()
        circ = g[g["circuit"].isin(both[both == 2].index)].sort_values("session_key")["circuit"].drop_duplicates()
        if len(circ) > per_pair:
            circ = circ.iloc[np.linspace(0, len(circ) - 1, per_pair).round().astype(int)]
        keep.append(g[g["circuit"].isin(set(circ))])
    return pd.concat(keep)


def results(detail: pd.DataFrame, primary: str, ablation: str | None, names: dict) -> dict:
    """Per pair and overall: model minus car_only on lap time and braking point, paired, with
    95% bootstrap intervals; plus the averaging control and the driver ablation for the note."""
    r = detail
    def pair(a, b, metric, sel):
        x = r[sel & (r["method"] == a)].set_index(evaluate.KEYS)[metric]
        y = r[sel & (r["method"] == b)].set_index(evaluate.KEYS)[metric]
        x, y = x.align(y, join="inner")
        p = metrics.bootstrap_paired(x.to_numpy(), y.to_numpy())
        return {"mean": p["diff"], "lo": p["lo"], "hi": p["hi"], "wins": p["win_rate"], "n": p["n"]}
    groups = []
    for drv in list(names) + ["all"]:
        sel = (r["driver"] == drv) if drv != "all" else pd.Series(True, index=r.index)
        lt = pair(primary, "car_only", "lap_time_s", sel)
        groups.append({"name": names.get(drv, "All four pairs"), "cases": lt["n"], "lap_time": lt,
                       "braking": pair(primary, "car_only", "braking_point_m", sel)})
    everyone = pd.Series(True, index=r.index)
    avg = pair(primary, "car_only_mean", "braking_point_m", everyone) if "car_only_mean" in set(r["method"]) else None
    abl = pair(primary, ablation, "lap_time_s", everyone) if ablation in set(r["method"]) else None
    f = lambda x, d, u: f"{x['mean']:+.{d}f}{u} [{x['lo']:+.{d}f}, {x['hi']:+.{d}f}]"  # noqa: E731
    note = ["Intervals: 95% bootstrap over cases; cases of one driver are correlated, so they are somewhat optimistic."]
    if avg:
        note.append(f"Averaging control: the model's braking-point error minus that of an average of 16 of the "
                    f"teammate's own laps is {f(avg, 1, ' m')}; at this data resolution a smoother, averaged lap "
                    "gains on corner metrics without any driver information.")
    if abl:
        note.append(f"Driver-label ablation: the model's lap-time error minus that of the same model with the driver "
                    f"label dropped is {f(abl, 2, ' s')} (negative = the driver label helps).")
    return {"intro": "Each case is one driver at one circuit in one session type. The model's lap and the teammate's "
                     "real lap in the same car are both compared with the driver's real lap; negative numbers mean "
                     "the model is closer.",
            "groups": groups, "note": " ".join(note), "method": primary}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True, help="test samples saved by evaluate.py --save-samples")
    ap.add_argument("--detail", required=True, help="the same test run's detail CSV")
    ap.add_argument("--rule", required=True, help="reduction rule of the reported model")
    ap.add_argument("--primary", type=float, default=1.0)
    ap.add_argument("--per-pair", type=int, default=6, help="circuits per pair (both sessions each)")
    a = ap.parse_args()

    d = data.load_split()
    sm = np.load(a.samples)
    cs = evaluate.build_cases(d, "test").set_index("target").loc[sm["target"]].reset_index()
    cs["session_key"] = d.loc[cs["target"], "session_key"].to_numpy()
    cs["k"] = np.arange(len(cs))
    keyp, key0 = f"w{a.primary:g}", "w0"
    names = {drv: f"{drv} → {team.replace(' F1 Team', '')} ({yr})" for drv, team, yr in splits.TEST_PAIRS}
    rname = lambda w: f"model_w{w:g}_{a.rule}"  # noqa: E731
    detail = pd.read_csv(a.detail)
    methods = set(detail["method"])
    primary = rname(a.primary) if rname(a.primary) in methods else f"model_w{a.primary:g}"
    ablation = rname(0) if rname(0) in methods else "model_w0"

    shutil.rmtree(os.path.join(OUT, "data"), ignore_errors=True)
    os.makedirs(os.path.join(OUT, "data", "cases"), exist_ok=True)
    for src, dst in [("showcase.html", "index.html"), ("app.js", "app.js"), ("style.css", "style.css")]:
        shutil.copy(os.path.join(ROOT, "viewer", src), os.path.join(OUT, dst))
    open(os.path.join(OUT, ".nojekyll"), "w").close()
    with open(os.path.join(OUT, "data", "LICENSE.md"), "w", encoding="utf-8") as f:
        f.write(DATA_LICENSE)

    err = detail.set_index(["driver", "tag", "method"])["lap_time_s"]
    index = []
    for _, c in pick_cases(cs[cs["mate"] >= 0], a.per_pair).iterrows():   # cases with a teammate lap
        tgt, mate = d.loc[c["target"]], d.loc[c["mate"]]
        sess = c["session"]
        L = float(c["lap_length_m"])
        model = evaluate.reduce(sm[keyp][c["k"]].astype(np.float32), sess, L, a.rule)
        laps = [real_record(tgt, tgt["driver"], f"real lap, {tgt['team']}", "real"),
                real_record(mate, mate["driver"], f"teammate's real lap (car_only)", "mate"),
                gen_record(model, tgt, f"{tgt['driver']}", "model", "model")]
        if key0 in sm.files and key0 != keyp:
            nod = evaluate.reduce(sm[key0][c["k"]].astype(np.float32), sess, L, a.rule)
            laps.append(gen_record(nod, tgt, "no drv", "model, driver label dropped", "nodriver"))
        fname = f"{c['tag']}_{c['driver']}.json"
        doc = {"tag": c["tag"], "year": int(tgt["year"]), "circuit": c["circuit"], "session": sess,
               "lap_length_m": round(L, 1), "reference": reference(tgt), "laps": laps}
        with open(os.path.join(OUT, "data", "cases", fname), "w", encoding="utf-8") as f:
            json.dump(doc, f, separators=(",", ":"))
        get = lambda m: float(err.get((c["driver"], c["tag"], m), np.nan))  # noqa: E731
        e = {"model": get(primary), "car_only": get("car_only"), "no_driver": get(ablation)}
        index.append({"pair": names[c["driver"]], "driver": c["driver"], "circuit": c["circuit"], "session": sess,
                      "file": fname, "errors": {k: None if np.isnan(v) else round(v, 3) for k, v in e.items()}})
    with open(os.path.join(OUT, "data", "cases.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=0)
    with open(os.path.join(OUT, "data", "results.json"), "w", encoding="utf-8") as f:
        json.dump(results(detail, primary, ablation, names), f, indent=1)
    size = sum(os.path.getsize(os.path.join(dp, x)) for dp, _, fs in os.walk(OUT) for x in fs) / 1e6
    print(f"{len(index)} cases -> {OUT} ({size:.1f} MB); main method {primary}, ablation {ablation}")


if __name__ == "__main__":
    main()
