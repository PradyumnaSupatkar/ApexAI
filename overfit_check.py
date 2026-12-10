"""Check a checkpoint trained with `train.py --overfit N`: sample each training lap's conditions
and compare the sample with its own target and with the other targets.

  .venv\\Scripts\\python overfit_check.py --ckpt checkpoints/overfit/last.pt --n 8
Writes figures/overfit_samples.png and reports/overfit_check.txt.
"""
from __future__ import annotations

import argparse
import io
import os

import cpu_guard  # noqa: F401
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import anchor  # noqa: E402
import data  # noqa: E402
import diffusion  # noqa: E402
import metrics  # noqa: E402
import train  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "checkpoints", "overfit", "last.pt"))
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--name", default="", help="suffix for the report and figure")
    a = ap.parse_args()
    model, vocabs, mean, std, ck = train.load(a.ckpt)
    ref = None
    if model.cfg.anchor:   # the same laps and (nearest) references as `train.py --anchor --overfit n`
        ads = anchor.AnchorDataset(data.load_split("train"), vocabs, fixed=True, seed=a.seed).restrict(a.n, a.seed)
        idx = ads.base.index.iloc[ads.keep].reset_index(drop=True)
        cond = ads.conditions(list(range(len(ads))))
        ref = cond["ref"].numpy()
        cond = train.standardise_ref(cond, mean, std)
        real = ads.x.float().numpy()
    else:
        idx = data.load_split("train").sample(a.n, random_state=a.seed).reset_index(drop=True)  # same laps as training
        ds = data.LapDataset(idx, vocabs)
        cond = ds.conditions(list(range(len(ds))))
        real = ds.x.float().numpy()
    gen = diffusion.sample(model, cond, steps=a.steps, generator=torch.Generator().manual_seed(1))
    gen = model.decode(gen, cond, mean, std).numpy()
    bands = metrics.load_bands()
    out = io.StringIO()
    out.write(f"Overfit check: {a.n} training laps, checkpoint {a.ckpt}, step {ck['step']}"
              + (f", anchor model (residual {model.cfg.residual})" if model.cfg.anchor else "") + "\n")
    out.write("loss log: " + ", ".join(f"{e['step']}: {e['loss']:.3f}" for e in ck["log"]) + "\n\n")
    own, other, to_ref = [], [], []
    n = len(real)
    for i in range(n):
        r = [metrics.channel_rmse(gen[i], real[j])["rmse_speed"] for j in range(n)]
        own.append(r[i])
        other.append(min(r[j] for j in range(n) if j != i))
        if ref is not None:
            to_ref.append((metrics.channel_rmse(gen[i], ref[i])["rmse_speed"], metrics.channel_rmse(real[i], ref[i])["rmse_speed"]))
        m = metrics.compare(gen[i], real[i], float(idx.loc[i, "lap_length_m"]), bands)
        rp = metrics.realism(diffusion.postprocess(gen[i]), bands)["realism"]
        out.write(f"  {idx.loc[i, 'driver']} {idx.loc[i, 'team_season']} {idx.loc[i, 'circuit']} {idx.loc[i, 'session']}: "
                  f"speed RMSE to own target {r[i]:.1f} km/h, to closest other target {other[-1]:.1f}; "
                  f"lap time error {m['lap_time_s']:.2f} s; realism raw {m['realism']:.3f}, post-processed {rp:.3f}\n")
    out.write(f"\nmean speed RMSE: own target {np.mean(own):.1f} km/h, closest other {np.mean(other):.1f} km/h\n")
    if to_ref:
        out.write(f"anchor: sample to its reference lap {np.mean([x[0] for x in to_ref]):.1f} km/h; target to the same "
                  f"reference {np.mean([x[1] for x in to_ref]):.1f} km/h (the sample should follow the target, not copy "
                  "the reference)\n")
    text = out.getvalue()
    print(text)
    with open(os.path.join(ROOT, "reports", f"overfit_check{a.name}.txt"), "w", encoding="utf-8") as f:
        f.write(text)

    fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    x = np.linspace(0, 1, 256)
    for k, ax in enumerate(axes):
        i = k % n
        ax.plot(x, real[i, :, 0] * 360, label="real (training lap)", lw=1.5)
        ax.plot(x, gen[i, :, 0] * 360, label="sampled", lw=1.2, ls="--")
        if ref is not None:
            ax.plot(x, ref[i, :, 0] * 360, label="reference (teammate)", lw=0.9, alpha=0.6)
        ax.set_ylabel("km/h")
        ax.set_title(f"{idx.loc[i, 'driver']} {idx.loc[i, 'team_season']} {idx.loc[i, 'circuit']} "
                     f"{idx.loc[i, 'session']}", fontsize=9)
    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel("fraction of lap")
    fig.suptitle("Overfit check: samples for the conditions of training laps (speed)")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", f"overfit_samples{a.name}.png"), dpi=110)


if __name__ == "__main__":
    main()
