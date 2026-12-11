"""Phase B figures and the final fit: driver effects (2026 grid, with intervals) and the new-team
penalty by races into the new stint. Also the teammate-graph connectivity the brief asks for.

Final fit: the pre-registered setting (reports/selection_network.txt) on all qualifying data
1996-2026, posterior by Gibbs sampling (network.Fit.gibbs). Driver effects are model estimates of
qualifying pace relative to the 2026 average of the drivers shown, with 80% and 95% intervals;
they are not verdicts on drivers.

  .venv\\Scripts\\python network_figures.py
"""
from __future__ import annotations

import os
from dataclasses import replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.sparse import coo_matrix  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402

import network as N  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(ROOT, "figures")
REPORT = os.path.join(ROOT, "reports", "network_final.txt")
CFG = N.Config(nu=4, tau=0.05, sigma0=0.1, penalty="exp", half_life=4, wet="drop", fuel_era="keep", outliers="keep")
BLUE, ORANGE, GREY, INK, INK2, GRID = "#257de0", "#f47230", "#8a8a8a", "#191919", "#666666", "#e6e6e6"
DRAWS = 3000


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def components(p: pd.DataFrame) -> tuple[int, list[int]]:
    drivers = sorted(set(p["driver_a"]) | set(p["driver_b"]))
    ix = {d: i for i, d in enumerate(drivers)}
    a = [ix[d] for d in p["driver_a"]]
    b = [ix[d] for d in p["driver_b"]]
    g = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(drivers), len(drivers)))
    n, lab = connected_components(g, directed=False)
    return n, sorted(np.bincount(lab).tolist(), reverse=True)


def name(d: str) -> str:
    return d.replace("max_", "").replace("_", " ").title().split()[-1]


def main():
    p = N.load_pairs("quali")
    out = []
    w = out.append
    w("Phase B final fit and figures (setting: " + CFG.tag() + ")\n\n")
    w("Teammate graph (drivers linked by at least one qualifying session as teammates):\n")
    for lo, hi in [(1996, 2009), (2010, 2024), (2025, 2026), (1996, 2026)]:
        n, sizes = components(p[p["season"].between(lo, hi)])
        w(f"  {lo}-{hi}: {n} connected component(s), sizes {sizes[:6]}{' ...' if len(sizes) > 6 else ''}\n")

    rows = N.fit_rows(p, CFG)
    fit = N.Fit(rows, CFG)
    draws = fit.gibbs(DRAWS + 500, 500, seed=0)
    pi = draws[:, fit.i_pi]
    w(f"\nNew-team penalty (all data 1996-2026, Gibbs, {len(draws)} draws): pi = {pi.mean():.3f}% "
      f"[{np.percentile(pi, 2.5):.3f}, {np.percentile(pi, 97.5):.3f}] at a mover's first race, "
      f"decaying as exp(-k/4); MAP {fit.pi[0]:.3f}, Laplace sd {fit.pi[1]:.3f}\n")
    lap = 90.0
    w(f"  on a 90 s lap: {pi.mean() / 100 * lap:.3f} s at the first race, "
      f"{pi.mean() * np.exp(-4 / 4) / 100 * lap:.3f} s at the fifth\n")

    # driver effects, 2026 grid
    cur = sorted({d for d, y in fit.col if y == 2026})
    idx = [fit.col[(d, 2026)] for d in cur]
    th = draws[:, idx]
    th = th - th.mean(1, keepdims=True)          # relative to the 2026 average of these drivers
    eff = pd.DataFrame({"driver": cur, "mean": th.mean(0), "lo80": np.percentile(th, 10, 0), "hi80": np.percentile(th, 90, 0),
                        "lo95": np.percentile(th, 2.5, 0), "hi95": np.percentile(th, 97.5, 0)}).sort_values("mean")
    w("\nDriver effects in 2026 (model estimate of qualifying pace, % vs the average of these drivers; "
      "negative = faster), mean [95%]:\n")
    for _, r in eff.iterrows():
        w(f"  {r['driver']:20s} {r['mean']:+.3f} [{r['lo95']:+.3f}, {r['hi95']:+.3f}]\n")

    fig, ax = plt.subplots(figsize=(7.2, 0.32 * len(eff) + 1.4))
    y = np.arange(len(eff))[::-1]
    ax.hlines(y, eff["lo95"], eff["hi95"], color=BLUE, lw=1.2, alpha=0.45)
    ax.hlines(y, eff["lo80"], eff["hi80"], color=BLUE, lw=4, alpha=0.9)
    ax.plot(eff["mean"], y, "o", color="white", mec=BLUE, mew=1.5, ms=5)
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([name(d) for d in eff["driver"]], color=INK, fontsize=9)
    ax.set_xlabel("Qualifying pace vs the 2026 average of these drivers (%, negative = faster)", color=INK2, fontsize=9)
    ax.set_title("Driver effects from 30 years of teammate comparisons (model estimates)", color=INK, fontsize=10.5,
                 loc="left")
    fig.text(0.01, 0.008, "Thick: 80% interval, thin: 95% interval. Car effects cancel within each team; "
             "drivers are linked through teammates and moves.", fontsize=7.5, color=INK2)
    style(ax)
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    fig.savefig(os.path.join(FIG, "driver_effects.png"), dpi=160)
    plt.close(fig)

    # penalty by races into the new stint (free bins) with the fitted exp curve
    bcfg = replace(CFG, penalty="bins")
    bfit = N.Fit(N.fit_rows(p, bcfg), bcfg)
    bd = bfit.gibbs(DRAWS + 500, 500, seed=1)[:, bfit.i_bins]
    labels = [f"{lo}" if lo == hi else f"{lo}-{hi}" for lo, hi in N.PEN_BINS]
    mids = np.array([(lo + hi) / 2 for lo, hi in N.PEN_BINS])
    w("\nPenalty by races into the new stint (free bins, relative to 20+ races and to non-movers), mean [95%]:\n")
    for lab, col in zip(labels, bd.T):
        w(f"  k {lab:6s} {col.mean():+.3f} [{np.percentile(col, 2.5):+.3f}, {np.percentile(col, 97.5):+.3f}]\n")
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.vlines(mids, np.percentile(bd, 2.5, 0), np.percentile(bd, 97.5, 0), color=BLUE, lw=1.2, alpha=0.45)
    ax.vlines(mids, np.percentile(bd, 10, 0), np.percentile(bd, 90, 0), color=BLUE, lw=4)
    ax.plot(mids, bd.mean(0), "o", color="white", mec=BLUE, mew=1.5, ms=5, label="free estimate per bin (80% / 95%)")
    k = np.linspace(0, 19, 200)
    ax.plot(k, pi.mean() * np.exp(-k / 4), color=ORANGE, lw=2, label=f"fitted curve {pi.mean():.2f}% x exp(-k/4)")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xticks(mids)
    ax.set_xticklabels(labels, color=INK2, fontsize=8.5)
    ax.set_xlabel("Races already done with the new team", color=INK2, fontsize=9)
    ax.set_ylabel("Slower than settled pace (%)", color=INK2, fontsize=9)
    ax.set_title("New-team penalty in qualifying, 1996-2026", color=INK, fontsize=10.5, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.spines["left"].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "new_team_penalty.png"), dpi=160)
    plt.close(fig)

    text = "".join(out)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
