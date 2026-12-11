"""README figures from an evaluation run's detail CSV.

  figures/lap_time_vs_baselines.png   per pair: lap-time error of the model minus the teammate's lap
                                      (car_only), minus the teammate's lap nearest in lap number
                                      (car_only_nearest) and minus the same model without the driver
                                      label (the ablation), paired, 95% bootstrap intervals
  figures/braking_points.png          braking-point error minus the teammate's lap's, paired, 95%
                                      intervals: the average of 16 of the teammate's laps (an
                                      averaging control), the model without the driver label, the model

  .venv\\Scripts\\python make_figures.py --detail reports/model_eval_test_v2_detail.csv ^
      --method model_w1_mean_profile --title "v2, test"
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import metrics  # noqa: E402
import splits  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
KEYS = ["driver", "tag"]
# validated categorical slots 1-2 (dataviz reference palette, light mode); text in neutral inks
AQUA = "#00b894"
BLUE, ORANGE, GREY, INK, INK2, GRID = "#257de0", "#f47230", "#8a8a8a", "#191919", "#666666", "#e6e6e6"


def paired(r: pd.DataFrame, a: str, b: str, metric: str, sel) -> dict | None:
    x = r[sel & (r["method"] == a)].set_index(KEYS)[metric]
    y = r[sel & (r["method"] == b)].set_index(KEYS)[metric]
    x, y = x.align(y, join="inner")
    if not len(x):
        return None
    return metrics.bootstrap_paired(x.to_numpy(), y.to_numpy())


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def groups(r: pd.DataFrame, split: str) -> list[tuple[str, pd.Series]]:
    if split == "test":
        g = [(f"{d} → {t.replace(' F1 Team', '')}", r["driver"] == d) for d, t, _ in splits.TEST_PAIRS]
    else:
        g = [(s, r["session"] == s) for s in ("Qualifying", "Race")]
    return g + [("All cases", pd.Series(True, index=r.index))]


def lap_time_figure(r, method, ablation, split, title, out):
    gs = groups(r, split)
    refs = [("car_only", "vs the teammate's lap (car_only)", BLUE, "o"),
            ("car_only_nearest", "vs the teammate's lap nearest in lap number", ORANGE, "D"),
            (ablation, "vs the same model without the driver label", AQUA, "s")]
    refs = [x for x in refs if x[0] in set(r["method"])]
    fig, ax = plt.subplots(figsize=(7.6, 0.75 * len(gs) + 1.7), dpi=150)
    style(ax)
    off = np.linspace(0.2, -0.2, len(refs)) if len(refs) > 1 else [0.0]
    for k, (ref, label, col, mk) in enumerate(refs):
        for i, (name, sel) in enumerate(gs):
            p = paired(r, method, ref, "lap_time_s", sel)
            if p is None:
                continue
            y = len(gs) - 1 - i + off[k]
            ax.plot([p["lo"], p["hi"]], [y, y], color=col, lw=2, solid_capstyle="round")
            ax.plot(p["diff"], y, mk, color=col, ms=7, mec="white", mew=1.5, label=label if i == 0 else None)
            if ref == "car_only":
                ax.text(1.01, y, f"{p['diff']:+.2f} s, wins {100 * p['win_rate']:.0f}%".replace("-", "\u2212"),
                        transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=INK2)
    ax.axvline(0, color=INK, lw=1)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_yticks(range(len(gs)))
    ax.set_yticklabels([g[0] for g in gs][::-1], color=INK, fontsize=9)
    ax.set_xlabel("lap-time error, model minus baseline (s); left of 0 = the model is closer",
                  color=INK2, fontsize=8.5)
    ax.set_title(f"Lap time: model vs the teammate in the same car ({title})", loc="left", color=INK, fontsize=11)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, frameon=False, fontsize=8, labelcolor=INK2)
    fig.tight_layout()
    fig.subplots_adjust(right=0.76)   # the value column
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def braking_figure(r, method, ablation, split, title, out):
    """Paired: each row's braking-point error minus the teammate's lap (car_only), same cases."""
    rows = [("car_only_mean", "Average of 16 of the teammate's laps", GREY),
            (ablation, "Model without the driver label", BLUE),
            (method, "Model", BLUE)]
    rows = [x for x in rows if x[0] in set(r["method"])]
    everyone = pd.Series(True, index=r.index)
    fig, ax = plt.subplots(figsize=(7.6, 0.6 * len(rows) + 1.5), dpi=150)
    style(ax)
    for i, (m, label, col) in enumerate(rows):
        p = paired(r, m, "car_only", "braking_point_m", everyone)
        y = len(rows) - 1 - i
        ax.plot([p["lo"], p["hi"]], [y, y], color=col, lw=2, solid_capstyle="round")
        ax.plot(p["diff"], y, "o", color=col, ms=7, mec="white", mew=1.5)
        ax.text(1.01, y, f"{p['diff']:+.1f} m, closer in {100 * p['win_rate']:.0f}%".replace("-", "\u2212"),
                transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=INK2)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([x[1] for x in rows][::-1], color=INK, fontsize=9)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_xlabel(f"braking-point error minus the teammate's lap's (m); {p['n']} cases; left of 0 = closer",
                  color=INK2, fontsize=8.5)
    ax.set_title(f"Braking points vs the teammate's lap ({title})", loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.subplots_adjust(right=0.76)   # the value column
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detail", required=True)
    ap.add_argument("--method", required=True, help="the reported model, e.g. model_w1_mean_profile")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--title", default="test")
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    r = pd.read_csv(a.detail)
    rest = a.method.split("_", 2)[2] if a.method.count("_") >= 2 else ""
    ablation = "model_w0" + (f"_{rest}" if rest else "")
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    f1 = os.path.join(ROOT, "figures", f"lap_time_vs_baselines{a.suffix}.png")
    f2 = os.path.join(ROOT, "figures", f"braking_points{a.suffix}.png")
    lap_time_figure(r, a.method, ablation, a.split, a.title, f1)
    braking_figure(r, a.method, ablation, a.split, a.title, f2)
    print(f1, f2, sep="\n")


if __name__ == "__main__":
    main()
