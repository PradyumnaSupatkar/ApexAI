"""Phase B development grid (pre-registered in reports/selection_network.txt).

Runs the rolling backtest for every setting of the grid on the development seasons only,
in parallel, and writes per-unit predictions to data/history/grid_dev.csv. Then picks the
setting with the lowest development MAE (ties within 0.002 -> simpler), and computes the nested
leave-one-season-out estimate used by the stop rule. Report: reports/network_dev.txt.

  .venv\\Scripts\\python network_grid.py --workers 15
"""
from __future__ import annotations

import argparse
import itertools
import os
import time
from dataclasses import asdict

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402

import network as N           # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "data", "history", "grid_dev.csv")
REPORT = os.path.join(ROOT, "reports", "network_dev.txt")
DEV = range(1997, 2010)
TIE = 0.002
_P = None


def grid() -> list[N.Config]:
    out = []
    for lik, tau, s0, fsd, pen, ex, wet, fuel in itertools.product(
            ["normal", "t4"], [0.05, 0.1, 0.2], [0.15, 0.25, 0.5], [0.0, 0.2, 0.3, 0.45],
            ["none", "season", "exp4", "exp12"], [0.0, 40.0], ["keep", "drop"], ["keep", "drop"]):
        penalty, h = (("exp", float(pen[3:])) if pen.startswith("exp") else (pen, 6.0))
        out.append(N.Config(nu=0.0 if lik == "normal" else 4.0, outliers="drop" if lik == "normal" else "keep",
                            tau=tau, sigma0=s0, fit_sd=fsd, penalty=penalty, half_life=h, experience=ex,
                            wet=wet, fuel_era=fuel))
    return out


def grid_amend1() -> list[N.Config]:
    out = []
    for tau, s0, fsd, pen, rw in itertools.product([0.05, 0.1], [0.1, 0.15, 0.25], [0.0, 0.3],
                                                    ["none", "exp4", "exp12"], [0.0, 0.5, 1.0]):
        penalty, h = (("exp", float(pen[3:])) if pen.startswith("exp") else (pen, 6.0))
        out.append(N.Config(nu=4.0, outliers="keep", tau=tau, sigma0=s0, fit_sd=fsd, penalty=penalty, half_life=h,
                            experience=0.0, wet="drop", fuel_era="keep", race_weight=rw))
    return out


def grid_race() -> list[N.Config]:
    out = []
    for lik, tau, s0, fsd, pen in itertools.product(["normal", "t4"], [0.05, 0.1, 0.2], [0.1, 0.15, 0.25, 0.5], [0.0, 0.3],
                                                    ["none", "exp4", "exp12"]):
        penalty, h = (("exp", float(pen[3:])) if pen.startswith("exp") else (pen, 6.0))
        out.append(N.Config(nu=0.0 if lik == "normal" else 4.0, outliers="drop" if lik == "normal" else "keep",
                            tau=tau, sigma0=s0, fit_sd=fsd, penalty=penalty, half_life=h, experience=0.0,
                            wet="keep", fuel_era="keep"))
    return out


GRIDS = {"main": (grid, "grid_dev.csv", "network_dev.txt", "quali"),
         "amend1": (grid_amend1, "grid_dev_amend1.csv", "network_dev_amend1.txt", "quali"),
         "race": (grid_race, "grid_dev_race.csv", "network_dev_race.txt", "race")}


def complexity(c: N.Config) -> tuple:
    """Simpler first: fewer terms, then more shrinkage (smaller sigma0, smaller tau)."""
    terms = (c.penalty != "none") + (c.experience > 0) + (c.fit_sd > 0) + (c.nu > 0) + (c.race_weight > 0)
    return (terms, c.sigma0, c.tau, c.fit_sd)


_R = None


def _init(kind="quali"):
    global _P, _R
    _P = N.load_pairs(kind)
    _R = N.load_pairs("race") if kind == "quali" else None


def _job(args):
    cfg, Y = args
    p = _P
    train = N.fit_rows(p[p["season"] < Y], cfg, _R[_R["season"] < Y] if _R is not None else None)
    us = N.units(p, Y)
    rows = []
    fit = None
    for u in us:
        gap, km, kf, mm, mf, cm, cmate = N.unit_target(p, u)
        if len(gap) < N.MIN_SESSIONS:
            continue
        if fit is None:
            fit = N.Fit(train, cfg, iters=20)
        if u["mover"] not in fit.last or u["mate"] not in fit.last:
            continue
        sess, var = fit.predict(u["mover"], u["mate"], Y, N.f_pen(km, kf, cfg), N.f_pen(mm, mf, cfg), cm, cmate)
        sd = float(np.sqrt(var + fit.noise_var / len(gap)))
        rows.append({"tag": cfg.tag(), "season": Y, "mover": u["mover"], "mate": u["mate"], "n": len(gap),
                     "actual": float(gap.mean()), "network": float(sess.mean()), "network_sd": sd,
                     "pi": fit.pi[0], "pi_sd": fit.pi[1]})
    return rows


def select(r: pd.DataFrame, cfgs: dict) -> str:
    r = r.assign(err=(r["network"] - r["actual"]).abs())
    mae = r.groupby("tag")["err"].mean()
    best = mae.min()
    cands = [t for t, v in mae.items() if v <= best + TIE]
    return min(cands, key=lambda t: complexity(cfgs[t]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--reuse", action="store_true", help="score an existing grid csv")
    ap.add_argument("--grid", default="main", choices=list(GRIDS))
    a = ap.parse_args()
    gfn, out_csv, rep_name, kind = GRIDS[a.grid]
    global OUT, REPORT
    OUT = os.path.join(ROOT, "data", "history", out_csv)
    REPORT = os.path.join(ROOT, "reports", rep_name)
    cfgs = {c.tag(): c for c in gfn()}
    t0 = time.time()
    if not a.reuse:
        from multiprocessing import Pool
        jobs = [(c, Y) for c in cfgs.values() for Y in DEV]
        rows = []
        with Pool(a.workers, initializer=_init, initargs=(kind,)) as pool:
            for i, rs in enumerate(pool.imap_unordered(_job, jobs, chunksize=4)):
                rows += rs
                if i % 2000 == 0:
                    print(f"{i}/{len(jobs)} fits, {(time.time() - t0) / 60:.1f} min", flush=True)
        pd.DataFrame(rows).to_csv(OUT, index=False)
    r = pd.read_csv(OUT)
    r["err"] = (r["network"] - r["actual"]).abs()
    r["zero_err"] = r["actual"].abs()

    chosen = select(r, cfgs)
    c = r[r["tag"] == chosen]
    # nested: for each development season, choose on the other seasons, score on this one
    nested = []
    for Y in sorted(r["season"].unique()):
        pick = select(r[r["season"] != Y], cfgs)
        nested.append(r[(r["tag"] == pick) & (r["season"] == Y)].assign(pick=pick))
    nested = pd.concat(nested)

    out = []
    w = out.append
    w(f"Phase B ({kind}), development era (1997-2009): grid of the pre-registered settings (reports/selection_network*.txt)\n")
    w(f"{len(cfgs)} settings, {r.groupby('tag').size().iloc[0]} units each; {(time.time() - t0) / 60:.1f} min\n\n")
    mae = r.groupby("tag")["err"].mean().sort_values()
    w(f"zero-gap MAE {c['zero_err'].mean():.3f}; network MAE over settings: best {mae.iloc[0]:.3f}, "
      f"median {mae.median():.3f}, worst {mae.iloc[-1]:.3f}\n")
    w("best 15 settings:\n" + mae.head(15).round(4).to_string() + "\n\n")
    w(f"CHOSEN: {chosen}\n{asdict(cfgs[chosen])}\n")
    for name, part in [("chosen setting, in-sample (optimistic)", c), ("nested leave-one-season-out (stop rule)", nested)]:
        d = (part["err"] - part["zero_err"]).to_numpy()
        m, lo, hi = N.boot_paired(d)
        cov = ((part["network"] - part["actual"]).abs() / part["network_sd"] <= 1.2816).mean()
        w(f"\n{name}: units {len(part)}, network MAE {part['err'].mean():.3f}, zero {part['zero_err'].mean():.3f}\n"
          f"  network minus zero {m:+.3f} [{lo:+.3f}, {hi:+.3f}], closer in {(d < 0).mean():.0%} -> "
          f"{N.word(lo, hi, 'zero')}; 80% interval coverage {cov:.0%}\n")
    w("\nnested picks per season: " + ", ".join(f"{y}: {t}" for y, t in nested.groupby("season")["pick"].first().items()) + "\n")
    # how much each choice matters: mean MAE by level
    lv = pd.DataFrame([{**asdict(cfgs[t]), "mae": v} for t, v in mae.items()])
    for col in ["nu", "tau", "sigma0", "fit_sd", "penalty", "half_life", "experience", "wet", "fuel_era"]:
        w(f"  mean MAE by {col}: " + ", ".join(f"{k} {v:.3f}" for k, v in lv.groupby(col)["mae"].mean().items()) + "\n")
    text = "".join(out)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
