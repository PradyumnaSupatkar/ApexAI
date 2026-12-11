"""Within-car teammate judge: the style judge for generated laps.

The 31-way driver-ID classifier (classifier.py) partly identifies the car: it calls Hamilton's
real 2025 Ferrari laps "Leclerc". This judge can't use the car, because it only ever chooses
between drivers of the same car in the same session:

  training   every train lap whose car had two or more drivers in that session (train split),
             softmax over those teammates only (Hamilton vs Russell on Mercedes 2023-24 laps,
             Leclerc vs Sainz on Ferrari 2023-24 laps, ...). Everything that is the same for both
             teammates (car, track, day) carries no signal.
  judging    a lap in car T with candidates {test driver, 2025 teammate}: Hamilton vs Leclerc on
             Ferrari 2025, Sainz vs Albon on Williams 2025, Ocon vs Bearman on Haas 2025,
             Hulkenberg vs Bortoleto on Sauber 2025. Chance is 50%.

The test drivers' new-car laps are held out, and their 2025 teammates' laps never enter
training either (that car had no other train driver in those sessions), so real 2025 laps of
both drivers give a fair check of the judge before it scores generated laps. The pair
(test driver, new teammate) was never trained directly: the judge compares styles that it
learnt in other cars, which is the same transfer the generative model has to make.

Balancing: inside each car-session group every lap is weighted so that each driver of the
group carries the same total weight (a driver with more laps in that session does not dominate).

Calibration, per pair: z = log P(test driver) - log P(teammate). The threshold tau is the median
z of the teammate's real 2025 laps in those sessions, so the calibrated P = sigmoid(z - tau)
calls exactly half of the teammate's laps theirs. Only the teammate's laps are used (not the
test driver's). The judge's quality is the balanced accuracy at that threshold,
0.5 * (share of the test driver's laps above tau + 0.5), plus the threshold-free AUC.

Inputs and network are those of classifier.py (speed, throttle, brake, lateral minus the
session mean lap; 1D CNN with a circuit embedding). Only the loss is restricted to teammates.

  .venv\\Scripts\\python teammate_judge.py --epochs 12        # CPU, 4 threads
Outputs: checkpoints/teammate_judge.pt, reports/teammate_judge.txt
"""
from __future__ import annotations

import argparse
import io
import os
import time

import cpu_guard  # noqa: F401  (before torch)
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import classifier
import data
import splits

ROOT = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(ROOT, "checkpoints", "teammate_judge.pt")
REPORT = os.path.join(ROOT, "reports", "teammate_judge.txt")
NEG = -1e4


def candidate_mask(d: pd.DataFrame, rows: np.ndarray, pool: pd.DataFrame, vocab: data.Vocab) -> torch.Tensor:
    """Bool [len(rows), n_drivers]: drivers of the same car (team_season) in the same session, taken
    from `pool` (the laps allowed to define candidates), plus the lap's own driver."""
    sets = pool.groupby(["tag", "team_season"])["driver"].agg(lambda s: set(s)).to_dict()
    m = torch.zeros(len(rows), len(vocab), dtype=torch.bool)
    sub = d.iloc[rows]
    for i, (tag, ts, drv) in enumerate(zip(sub["tag"], sub["team_season"], sub["driver"])):
        for c in sets.get((tag, ts), set()) | {drv}:
            m[i, vocab.stoi.get(c, 0)] = True
    return m


def balance_weights(d: pd.DataFrame, rows: np.ndarray) -> torch.Tensor:
    """Per-lap weights: inside each (session, car) group, each driver gets the same total weight;
    mean weight 1."""
    sub = d.iloc[rows][["tag", "team_season", "driver"]]
    n_drv = sub.groupby(["tag", "team_season", "driver"])["driver"].transform("size").to_numpy(float)
    n_grp = sub.groupby(["tag", "team_season"])["driver"].transform("size").to_numpy(float)
    k = sub.groupby(["tag", "team_season"])["driver"].transform("nunique").to_numpy(float)
    w = n_grp / (k * n_drv)
    return torch.from_numpy(w / w.mean()).float()


def pair_logit(p: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """log P(target) - log P(any other candidate), from candidate-restricted probabilities."""
    pt = p.gather(1, target[:, None])[:, 0].clamp(1e-7, 1 - 1e-7)
    return torch.log(pt) - torch.log1p(-pt)


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score of a random positive > score of a random negative), ties count half."""
    allv = np.concatenate([pos, neg])
    ranks = pd.Series(allv).rank().to_numpy()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def masked_logits(model, x, circ, mask):
    return model(x, circ)[0].masked_fill(~mask, NEG)


@torch.no_grad()
def probs(model, x, circ, mask, bs=1024) -> torch.Tensor:
    model.eval()
    out = [F.softmax(masked_logits(model, x[i:i + bs], circ[i:i + bs], mask[i:i + bs]), -1)
           for i in range(0, len(x), bs)]
    return torch.cat(out)


def transfer_rows(d: pd.DataFrame, pairs=None) -> pd.DataFrame:
    """Real laps in the four new cars, in the sessions where the test driver has laps: the test
    driver's laps (test split) and the 2025 teammate's laps (train split, never trained on)."""
    parts = []
    for drv, team, yr, sp in pairs or [(*p, "test") for p in splits.TEST_PAIRS]:
        tgt = d[(d["split"] == sp) & (d["driver"] == drv) & (d["team"] == team) & (d["year"] == yr)]
        mates = d[(d["team"] == team) & (d["year"] == yr) & (d["driver"] != drv) & d["tag"].isin(set(tgt["tag"]))
                  & (d["split"] != "quarantine")]
        parts.append(pd.concat([tgt, mates]).assign(pair=drv, key=f"{drv} {team} {yr}"))
    return pd.concat(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--subset", type=int, default=0, help="train on this many laps only (smoke test)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-minutes", type=float, default=50)
    ap.add_argument("--phase-c", action="store_true", help="train on the phase C split (laps_c.csv), calibrate on "
                    "the valc and test2026 pairs; writes teammate_judge_c.pt and reports/teammate_judge_c.txt")
    a = ap.parse_args()
    ckpt, report, index, vocab, pairs = CKPT, REPORT, data.INDEX, data.VOCAB, None
    if a.phase_c:
        ckpt, report = CKPT.replace(".pt", "_c.pt"), REPORT.replace(".txt", "_c.txt")
        index, vocab = splits.OUT_C, splits.VOCAB_C
        pairs = [(*p, "valc") for p in splits.VALC_PAIRS] + [(*p, "test2026") for p in splits.TEST2026_PAIRS]
    dev = cpu_guard.device(a.device)
    torch.manual_seed(0)

    d = data.load_split(["train", "val", "test"] + (["valc", "test2026"] if a.phase_c else []), index)
    laps = data.load_laps(d)
    v = data.load_vocabs(vocab)
    X = torch.from_numpy(classifier.style_inputs(d, laps, classifier.session_means(d, laps)))
    del laps
    y = torch.from_numpy(v["driver"].encode(d["driver"]))
    circ = torch.from_numpy(v["circuit"].encode(d["circuit"]))

    tr_all = np.where(d["split"] == "train")[0]
    va_all = np.where(d["split"] == "val")[0]
    M_tr = candidate_mask(d, tr_all, d[d["split"] == "train"], v["driver"])
    M_va = candidate_mask(d, va_all, d[d["split"] == "val"], v["driver"])
    keep_tr, keep_va = M_tr.sum(1) >= 2, M_va.sum(1) >= 2
    tr, M_tr = tr_all[keep_tr.numpy()], M_tr[keep_tr]
    va, M_va = va_all[keep_va.numpy()], M_va[keep_va]
    # a driver with laps in a car shared with nobody contributes nothing; say how much was dropped
    dropped = d.iloc[tr_all[~keep_tr.numpy()]].groupby("team_season").size().sort_values(ascending=False)
    if a.subset:
        p = np.random.default_rng(0).permutation(len(tr))[:a.subset]
        tr, M_tr = tr[p], M_tr[torch.from_numpy(p)]
    W_tr = balance_weights(d, tr)
    W_va = balance_weights(d, va)

    tf = transfer_rows(d, pairs)
    te = d.index.get_indexer(tf.index)
    M_te = candidate_mask(d, te, tf, v["driver"])

    model = classifier.DriverID(len(v["driver"]), len(v["circuit"]), len(v["team_season"])).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.05)
    steps = a.epochs * int(np.ceil(len(tr) / 256))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    t0, log = time.time(), []
    trt = torch.from_numpy(tr)
    for ep in range(a.epochs):
        model.train()
        perm = torch.from_numpy(np.random.default_rng(ep).permutation(len(tr)))
        tot, n = 0.0, 0
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            rows = trt[b]
            xb = X[rows] + 0.05 * torch.randn_like(X[rows])
            logits = masked_logits(model, xb.to(dev), circ[rows].to(dev), M_tr[b].to(dev))
            wb = W_tr[b].to(dev)
            loss = (F.cross_entropy(logits, y[rows].to(dev), reduction="none") * wb).sum() / wb.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot, n = tot + loss.item() * len(b), n + len(b)
        p = probs(model, X[va].to(dev), circ[va].to(dev), M_va.to(dev)).cpu()
        ok = (p.argmax(1) == y[va]).float()
        acc = (ok * W_va).sum() / W_va.sum()
        line = f"epoch {ep + 1}: train loss {tot / n:.3f}, val within-car balanced accuracy {acc:.3f}  ({(time.time() - t0) / 60:.1f} min)"
        print(line, flush=True)
        log.append(line)
        if (time.time() - t0) / 60 > a.max_minutes:
            log.append("stopped early: time limit")
            break

    p = probs(model, X[te].to(dev), circ[te].to(dev), M_te.to(dev)).cpu()
    test_ids = torch.from_numpy(v["driver"].encode(tf["pair"]))
    z = pair_logit(p, test_ids, M_te).numpy()                  # log P(test driver) - log P(teammate)
    tf = tf.assign(z=z)
    calib, rows_q = {}, []
    for key, g in tf.groupby("key", sort=False):
        drv = g["pair"].iloc[0]
        own, mate = g[g["driver"] == drv], g[g["driver"] != drv]
        tau = float(np.median(mate["z"]))
        calib[drv if pairs is None else key] = tau
        tpr = float((own["z"] > tau).mean())
        raw = 0.5 * ((own["z"] > 0).mean() + (mate["z"] <= 0).mean())
        rows_q.append({"pair": drv, "mate": mate["driver"].mode().iloc[0], "team": g["key"].iloc[0].split(" ", 1)[1], "tau": tau,
                       "own_raw": float((own["z"] > 0).mean()), "mate_raw": float((mate["z"] <= 0).mean()),
                       "raw_bal": raw, "tpr": tpr, "bal": 0.5 * (tpr + 0.5),
                       "auc": auc(own["z"].to_numpy(), mate["z"].to_numpy()), "n_own": len(own), "n_mate": len(mate)})

    os.makedirs(os.path.dirname(CKPT), exist_ok=True)
    torch.save({"model": model.state_dict(), "vocab_driver": v["driver"].itos, "vocab_circuit": v["circuit"].itos,
                "vocab_team": v["team_season"].itos, "calibration": calib}, ckpt)

    out = io.StringIO()
    out.write("Within-car teammate judge (balanced per car-session, calibrated per pair)\n")
    out.write(f"{n_par:,} parameters (classifier.py network); softmax over the drivers of the same car in the same "
              f"session only; inputs {', '.join(classifier.STYLE)} minus the session mean lap; CPU\n")
    out.write(f"training laps {len(tr):,} (train laps whose car had another train driver in that session), "
              f"validation laps {len(va):,}; loss weighted so each driver of a car-session has equal weight\n")
    out.write("largest groups of train laps dropped (no teammate in that session): "
              + ", ".join(f"{k} {n}" for k, n in dropped.head(6).items()) + "\n\n")
    out.write("\n".join(log) + "\n\n")
    p = probs(model, X[va].to(dev), circ[va].to(dev), M_va.to(dev)).cpu()
    ok = (p.argmax(1) == y[va]).float()
    out.write(f"Validation (unseen sessions, teammates seen in training): within-car balanced accuracy "
              f"{(ok * W_va).sum() / W_va.sum():.3f} (chance 0.5)\n\n")
    out.write("Held-out transfers: real 2025 laps in the new car, test driver vs new teammate. Neither driver's\n"
              "laps in that car were used for training; the pair was never trained.\n"
              "Calibration: tau = median z of the teammate's laps (z = log P(test driver) - log P(teammate)), so\n"
              "half the teammate's laps score as the teammate. Quality = balanced accuracy at tau\n"
              "= 0.5 * (share of the test driver's laps above tau + 0.5); AUC is threshold-free.\n")
    for q in rows_q:
        out.write(f"  {q['pair']} vs {q['mate']} ({q['team']}): uncalibrated: {q['pair']} laps recognised "
                  f"{q['own_raw']:.3f}, {q['mate']} laps {q['mate_raw']:.3f}, balanced {q['raw_bal']:.3f}\n"
                  f"      calibrated (tau {q['tau']:+.2f}): {q['pair']} laps above tau {q['tpr']:.3f} "
                  f"(n={q['n_own']}), balanced accuracy {q['bal']:.3f}; AUC {q['auc']:.3f} (n={q['n_mate']} teammate laps)\n")
    out.write(f"  mean over the pairs: calibrated balanced accuracy {np.mean([q['bal'] for q in rows_q]):.3f}, "
              f"AUC {np.mean([q['auc'] for q in rows_q]):.3f}\n")
    text = out.getvalue()
    print(text)
    with open(report, "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
