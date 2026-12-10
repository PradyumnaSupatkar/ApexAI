"""Driver-ID classifier: which driver drove this lap? The style judge for generated laps.

Input per lap: speed, throttle, brake and lateral offset (not gear, RPM or DRS, which mostly
describe the car), each minus the session's mean lap (mean of the non-test laps in that
session), so the track, the day's conditions and fuel/tyre trends are largely removed. A
circuit embedding is added. A small 1D CNN (about 0.4M parameters) classifies the driver.

Optional: a second head predicts the team-season through gradient reversal (--adv > 0), which
pushes the features to forget the car (domain-adversarial training). The test is whether the
judge recognises the held-out drivers in their new 2025 cars, which it has never seen.

  .venv\\Scripts\\python classifier.py --epochs 12            # CPU, 4 threads
  .venv\\Scripts\\python classifier.py --epochs 12 --adv 0.3
"""
from __future__ import annotations

import argparse
import io
import os
import time

import cpu_guard  # noqa: F401  (before torch: hides the GPU unless --device cuda)
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import data
import splits

ROOT = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(ROOT, "checkpoints", "driver_id{}.pt")
REPORT = os.path.join(ROOT, "reports", "classifier{}.txt")
STYLE = ["speed", "throttle", "brake", "lateral"]
STYLE_IDX = [data.CHANNELS.index(c) for c in STYLE]


def session_means(d: pd.DataFrame, laps: np.ndarray) -> dict:
    """Mean lap per session over its non-test laps (style channels only)."""
    out = {}
    for tag, g in d.groupby("tag"):
        src = g[g["split"] != "test"]
        src = src if len(src) else g
        out[tag] = laps[d.index.get_indexer(src.index)][:, :, STYLE_IDX].mean(0)
    return out


def style_inputs(d: pd.DataFrame, laps: np.ndarray, means: dict) -> np.ndarray:
    x = laps[:, :, STYLE_IDX].copy()
    for tag, g in d.groupby("tag"):
        x[d.index.get_indexer(g.index)] -= means[tag]
    # residuals are small: bring them to roughly unit scale
    return (x / np.array([0.05, 0.15, 0.15, 0.1], np.float32)).astype(np.float32)


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class DriverID(nn.Module):
    def __init__(self, n_drivers: int, n_circuits: int, n_teams: int, width: int = 96):
        super().__init__()
        c = len(STYLE)
        self.conv = nn.Sequential(
            nn.Conv1d(c, width // 2, 7, padding=3), nn.GELU(),
            nn.Conv1d(width // 2, width, 5, stride=2, padding=2), nn.BatchNorm1d(width), nn.GELU(),
            nn.Conv1d(width, width, 5, stride=2, padding=2), nn.BatchNorm1d(width), nn.GELU(),
            nn.Conv1d(width, 2 * width, 5, stride=2, padding=2), nn.BatchNorm1d(2 * width), nn.GELU(),
            nn.Conv1d(2 * width, 2 * width, 3, padding=1), nn.GELU(),
        )
        self.circ = nn.Embedding(n_circuits, 2 * width)
        self.head = nn.Sequential(nn.Linear(4 * width, 2 * width), nn.GELU(), nn.Dropout(0.2),
                                  nn.Linear(2 * width, n_drivers))
        self.team_head = nn.Sequential(nn.Linear(4 * width, 2 * width), nn.GELU(), nn.Linear(2 * width, n_teams))

    def features(self, x, circuit):
        h = self.conv(x.transpose(1, 2))                        # [B, 2w, 32]
        h = torch.cat([h.mean(-1), h.amax(-1)], 1) + torch.cat([self.circ(circuit)] * 2, 1)
        return h

    def forward(self, x, circuit, adv: float = 0.0):
        f = self.features(x, circuit)
        team = self.team_head(GradReverse.apply(f, adv)) if adv > 0 else None
        return self.head(f), team


def evaluate(model, x, circ, y, bs=1024):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            out.append(F.softmax(model(x[i:i + bs], circ[i:i + bs])[0], -1))
    model.train()
    p = torch.cat(out)
    rank = (p > p.gather(1, y[:, None])).sum(1)  # 0 = top-1
    return p, rank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--adv", type=float, default=0.0, help="gradient-reversal weight for the team-season head")
    ap.add_argument("--subset", type=int, default=0, help="train on this many laps only (smoke test)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-minutes", type=float, default=50)
    a = ap.parse_args()
    dev = cpu_guard.device(a.device)
    torch.manual_seed(0)
    suffix = f"_adv{a.adv:g}" if a.adv > 0 else ""

    d = data.load_split(["train", "val", "test"])
    laps = data.load_laps(d)
    v = data.load_vocabs()
    X = style_inputs(d, laps, session_means(d, laps))
    del laps
    y = torch.from_numpy(v["driver"].encode(d["driver"]))
    circ = torch.from_numpy(v["circuit"].encode(d["circuit"]))
    team = torch.from_numpy(v["team_season"].encode(d["team_season"]))
    X = torch.from_numpy(X)
    tr = np.where(d["split"] == "train")[0]
    va = np.where(d["split"] == "val")[0]
    te = np.where(d["split"] == "test")[0]
    if a.subset:
        tr = np.random.default_rng(0).permutation(tr)[:a.subset]

    model = DriverID(len(v["driver"]), len(v["circuit"]), len(v["team_season"])).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.02)
    steps = a.epochs * int(np.ceil(len(tr) / 256))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    t0, log = time.time(), []
    for ep in range(a.epochs):
        perm = torch.from_numpy(np.random.default_rng(ep).permutation(tr))
        tot, n = 0.0, 0
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            xb = X[b] + 0.05 * torch.randn_like(X[b])          # light noise augmentation
            logits, tlog = model(xb.to(dev), circ[b].to(dev), a.adv)
            loss = F.cross_entropy(logits, y[b].to(dev), label_smoothing=0.05)
            if tlog is not None:
                loss = loss + F.cross_entropy(tlog, team[b].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot, n = tot + loss.item() * len(b), n + len(b)
        _, rank = evaluate(model, X[va], circ[va], y[va])
        line = (f"epoch {ep + 1}: train loss {tot / n:.3f}, val top-1 {(rank == 0).float().mean():.3f}, "
                f"top-3 {(rank < 3).float().mean():.3f}  ({(time.time() - t0) / 60:.1f} min)")
        print(line, flush=True)
        log.append(line)
        if (time.time() - t0) / 60 > a.max_minutes:
            log.append("stopped early: time limit")
            break

    os.makedirs(os.path.dirname(CKPT), exist_ok=True)
    torch.save({"model": model.state_dict(), "vocab_driver": v["driver"].itos, "vocab_circuit": v["circuit"].itos,
                "vocab_team": v["team_season"].itos, "adv": a.adv}, CKPT.format(suffix))
    report(model, d, X, y, circ, va, te, v, n_par, log, a, suffix)


def report(model, d, X, y, circ, va, te, v, n_par, log, a, suffix):
    out = io.StringIO()
    out.write(f"Driver-ID classifier{' (adversarial team head, weight ' + str(a.adv) + ')' if a.adv else ''}\n")
    out.write(f"{n_par:,} parameters; inputs {', '.join(STYLE)} minus the session mean lap; CPU, "
              f"{torch.get_num_threads()} threads; {len(v['driver']) - 1} drivers (chance about 1/20 within a session)\n\n")
    out.write("\n".join(log) + "\n\n")
    p, rank = evaluate(model, X[va], circ[va], y[va])
    out.write(f"Validation (unseen sessions): top-1 {(rank == 0).float().mean():.3f}, top-3 {(rank < 3).float().mean():.3f}\n\n")
    out.write("Held-out transfers (real 2025 laps in the new car, never seen in training):\n")
    p, rank = evaluate(model, X[te], circ[te], y[te])
    dt = d.iloc[te].reset_index(drop=True)
    pred = [v["driver"].itos[i] for i in p.argmax(1).tolist()]
    for drv, team, yr in splits.TEST_PAIRS:
        m = (dt["driver"] == drv).to_numpy()
        r = rank[torch.from_numpy(m)]
        top = pd.Series(np.array(pred)[m]).value_counts().head(3)
        out.write(f"  {drv} in {team} {yr}: top-1 {(r == 0).float().mean():.3f}, top-3 {(r < 3).float().mean():.3f}, "
                  f"mean rank {r.float().mean():.1f}; most often predicted: "
                  + ", ".join(f"{k} {c / m.sum():.0%}" for k, c in top.items()) + "\n")
    out.write(f"  all four: top-1 {(rank == 0).float().mean():.3f}, top-3 {(rank < 3).float().mean():.3f}\n")
    text = out.getvalue()
    print(text)
    with open(REPORT.format(suffix), "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
