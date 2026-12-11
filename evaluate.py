"""Generate ghost laps and score them against the baselines, on validation or on the held-out
transfers.

Cases
  test   every (test pair, circuit, session type) of baselines.py: the test driver in the new
         2025 car, target = his representative real lap there.
  val    validation sessions (never trained on): every driver who had a teammate in the same car
         in that session (a random subset with --n-val). Used to choose settings (reduction rule,
         guidance, model variants). The driver-car pairs are known to the model here, so
         validation is easier than test; it ranks settings, it does not replace the test.
For each case: the target is the driver's representative lap (fastest in qualifying, median lap
time in the race); car_only is the teammate's representative lap in the same session and car.

Generation: K samples at the target lap's conditions (DDIM, classifier-free guidance w), post-
processed to valid gear/DRS/pedal values. The raw samples can be saved (--save-samples) and
re-scored later without sampling again (--load-samples).

Reduction: K samples -> one lap per case, by a rule (RULES):
  fastest        fastest of the K by profile time (the rule for real qualifying laps; for samples
                 it picks an extreme value of K draws, so it is biased fast)
  nearest_median the sample whose profile time is nearest the median of the K
  median_profile pointwise median of the K laps
  mean_profile   pointwise mean of the K laps
  legacy         fastest in qualifying, the median-time sample in the race (model v1's rule)
  chosen         the per-session-type rule chosen on validation (data/splits/reduction.json)
  shrink         anchor models: reference + alpha * (median_profile - reference), alpha per session
                 type chosen on validation (--select-shrink -> data/splits/shrink.json). The model's
                 change to the teammate's lap carries signal but overshoots; alpha scales it back
                 (alpha 0 is car_only, alpha 1 is median_profile)
Several rules can be scored in one run (--rules); --select picks, per session type, the rule with
the lowest mean lap-time error and writes data/splits/reduction.json (validation only).

Main result (test): the model against car_only, paired over the same cases, on the headline
metrics (lap time, braking point, apex speed), with bootstrap intervals and win rates, per pair
and overall. Style: the within-car teammate judge (teammate_judge.py), P(driver) between the
driver and the teammate for every sample, with the real laps of both as references (calibrated
per test pair on test; uncalibrated on validation).

  .venv\\Scripts\\python evaluate.py --split val --n-val 200 --rules fastest nearest_median median_profile mean_profile --select --device cuda --tag _val_v1 --save-samples runs/samples_val_v1.npz
  .venv\\Scripts\\python evaluate.py --split test --rules chosen --device cuda --tag _v1_chosen --save-samples runs/samples_test_v1.npz
Outputs: reports/model_eval<tag>.txt and _detail.csv; with --viewer, generated laps for the
viewer in viewer/data/generated/.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import time

import cpu_guard
import numpy as np
import pandas as pd
import torch

import anchor
import baselines
import classifier
import data
import diffusion
import metrics
import splits
import teammate_judge
import train

ROOT = os.path.dirname(os.path.abspath(__file__))
JUDGE = teammate_judge.CKPT
CHOSEN = os.path.join(ROOT, "data", "splits", "reduction.json")
SHRINK = os.path.join(ROOT, "data", "splits", "shrink.json")
ALPHAS = [round(0.1 * i, 1) for i in range(11)]
KEYS = ["driver", "tag"]
HELD_OUT = {"test": splits.TEST_PAIRS, "quarantine": splits.QUARANTINE_PAIRS,   # pair-based held-out splits
            "valc": splits.VALC_PAIRS, "test2026": splits.TEST2026_PAIRS}       # phase C (laps_c.csv)
PHASE_C = ("valc", "test2026")


# ---------------------------------------------------------------- cases

MATE_K = 16   # laps averaged by car_only_mean, as many as the model's samples


def build_cases(d: pd.DataFrame, split: str, n_val: int = 0, seed: int = 0) -> pd.DataFrame:
    """Target rows (copies of index rows) with 'target' (index label of the driver's representative
    lap), 'mate' (the teammate's representative lap, or -1) and 'mates' (teammate names)."""
    rows = []
    if split in HELD_OUT:
        for drv, team, yr in HELD_OUT[split]:
            tgt_all = d[(d["split"] == split) & (d["driver"] == drv) & (d["team"] == team) & (d["year"] == yr)]
            for _, tgt in tgt_all.groupby(["circuit", "session"]):
                rows.append(baselines.representative(tgt, tgt["session"].iloc[0]))
        pool = d[d["split"] != "quarantine"]
    else:
        v = d[d["split"] == "val"]
        for (tag, drv), g in v.groupby(["tag", "driver"]):
            mates = v[(v["tag"] == tag) & (v["team_season"] == g["team_season"].iloc[0]) & (v["driver"] != drv)]
            if len(mates):
                rows.append(baselines.representative(g, g["session"].iloc[0]))
        if n_val and len(rows) > n_val:
            rows = list(np.random.default_rng(seed).choice(rows, n_val, replace=False))
        pool = v
    cs = d.loc[rows].copy()
    cs["target"] = rows
    mate, mates, near, group = [], [], [], []
    for _, r in cs.iterrows():
        g = pool[(pool["tag"] == r["tag"]) & (pool["team_season"] == r["team_season"]) & (pool["driver"] != r["driver"])]
        mates.append(sorted(set(g["driver"])))
        mate.append(baselines.representative(g, r["session"]) if len(g) else -1)
        # the teammate's lap nearest in lap number to the target lap (car_only_nearest baseline)
        near.append(int((g["lap_number"] - r["lap_number"]).abs().idxmin()) if len(g) else -1)
        # the teammate's MATE_K laps nearest in lap time to the car_only lap (car_only_mean baseline)
        group.append(list((g["lap_time"] - g.loc[mate[-1], "lap_time"]).abs().sort_values(kind="stable")
                          .index[:MATE_K]) if len(g) else [])
    cs["mate"], cs["mates"], cs["mate_near"], cs["mate_group"] = mate, mates, near, group
    return cs.reset_index(drop=True)


# ---------------------------------------------------------------- generation and reduction

def generate(model, vocabs, mean, std, cs: pd.DataFrame, K: int, steps: int, w: float, dev, chunk: int = 512,
             seed: int = 0, extra=None) -> np.ndarray:
    """K post-processed samples per case at the target laps' conditions: [n, K, 256, C] float32.
    `extra(case_rows) -> dict` adds model-specific inputs per sample (the anchor model's reference
    lap); such a model's `decode(x, cond, mean, std)` maps its output back to a lap."""
    ds = data.LapDataset(cs.drop(columns=["target", "mate", "mates", "mate_driver", "mate_near", "mate_group"], errors="ignore"), vocabs)
    base = ds.conditions(list(range(len(cs))))
    cond_all = {k: v.repeat_interleave(K) for k, v in base.items()}
    g = torch.Generator(device=dev).manual_seed(seed)
    out = []
    for i in range(0, len(cs) * K, chunk):
        c = {k: v[i:i + chunk].to(dev) for k, v in cond_all.items()}
        if extra is not None:
            c.update({k: v.to(dev) for k, v in extra(np.arange(i, min(i + chunk, len(cs) * K)) // K).items()})
        x = diffusion.sample(model, c, steps=steps, guidance=w, generator=g).float()
        x = model.decode(x, c, mean, std) if hasattr(model, "decode") else x * std + mean
        out.append(x.cpu())
    return diffusion.postprocess(torch.cat(out).numpy()).reshape(len(cs), K, 256, -1)


def _times(samples: np.ndarray, L: float) -> np.ndarray:
    return np.array([metrics.profile_time(metrics.phys(s)["speed"], L) for s in samples])


def _fastest(s, sess, L):
    return s[int(np.argmin(_times(s, L)))]


def _nearest_median(s, sess, L):
    t = _times(s, L)
    return s[int(np.argmin(np.abs(t - np.median(t))))]


def _legacy(s, sess, L):
    t = _times(s, L)
    o = np.argsort(t)
    return s[o[0] if sess == "Qualifying" else o[len(o) // 2]]


RULES = {
    "fastest": _fastest,
    "nearest_median": _nearest_median,
    "median_profile": lambda s, sess, L: diffusion.postprocess(np.median(s, axis=0)),
    "mean_profile": lambda s, sess, L: diffusion.postprocess(s.mean(0)),
    "legacy": _legacy,
}


def load_chosen() -> dict:
    with open(CHOSEN) as f:
        return json.load(f)


def shrink(samples: np.ndarray, ref: np.ndarray, alpha: float) -> np.ndarray:
    return diffusion.postprocess(ref + alpha * (np.median(samples, axis=0) - ref))


def reduce(samples: np.ndarray, session: str, L: float, rule: str, chosen: dict | None = None,
           ref: np.ndarray | None = None, alphas: dict | None = None) -> np.ndarray:
    if rule == "chosen":
        rule = (chosen or load_chosen())[session]
    if rule == "shrink":
        return shrink(samples, ref, (alphas or json.load(open(SHRINK)))[session])
    return RULES[rule](samples, session, L)


def select_shrink(gen, cs, mate_laps, tgt_laps, a) -> str:
    """Validation only: per session type, the alpha with the lowest mean lap-time error of
    shrink(samples, teammate lap, alpha); writes data/splits/shrink.json."""
    if a.split != "val":
        raise SystemExit("--select-shrink is for validation only")
    L = cs["lap_length_m"].to_numpy(float)
    t = lambda x, l: metrics.profile_time(metrics.phys(x)["speed"], l)  # noqa: E731
    err = np.array([[abs(t(shrink(gen[j], mate_laps[j], al), L[j]) - t(tgt_laps[j], L[j])) for j in range(len(cs))]
                    for al in ALPHAS])
    out = io.StringIO()
    out.write(f"Shrink selection on validation (guidance {a.primary:g}, mean lap-time error by alpha):\n")
    chosen = {}
    for sess in ("Qualifying", "Race"):
        m = (cs["session"] == sess).to_numpy()
        e = err[:, m].mean(1)
        out.write(f"  {sess}: " + ", ".join(f"{al:.1f} {v:.3f} s" for al, v in zip(ALPHAS, e)) + "\n")
        chosen[sess] = ALPHAS[int(np.argmin(e))]
    with open(SHRINK, "w") as f:
        json.dump({**chosen, "chosen_on": f"validation, {a.ckpt}, guidance {a.primary:g}, tag {a.tag}"}, f, indent=1)
    out.write(f"  chosen: {chosen} -> {SHRINK}\n")
    return out.getvalue()


# ---------------------------------------------------------------- judge

def load_judge(dev, path=JUDGE):
    ck = torch.load(path, map_location=dev, weights_only=False)
    m = classifier.DriverID(len(ck["vocab_driver"]), len(ck["vocab_circuit"]), len(ck["vocab_team"]))
    m.load_state_dict(ck["model"])
    return m.to(dev).eval(), ck


def judge_p(judge, ck, laps: np.ndarray, tags, circuits, candidates, drivers, means: dict, dev,
            calibrate: bool = True, keys=None) -> np.ndarray:
    """P(intended driver) from the within-car judge, choosing only among `candidates` (the driver
    and his teammates): sigmoid(z - tau), z = log P(driver) - log P(others), tau the test pair's
    calibration (0 when calibrate is False). NaN where there is no teammate."""
    x = laps[:, :, classifier.STYLE_IDX] - np.stack([means[t] for t in tags])
    x = torch.from_numpy((x / np.array([0.05, 0.15, 0.15, 0.1], np.float32)).astype(np.float32)).to(dev)
    dv = {t: i for i, t in enumerate(ck["vocab_driver"])}
    cv = {t: i for i, t in enumerate(ck["vocab_circuit"])}
    circ = torch.tensor([cv.get(c, 0) for c in circuits], device=dev)
    mask = torch.zeros(len(laps), len(dv), dtype=torch.bool, device=dev)
    for i, cands in enumerate(candidates):
        for c in cands:
            mask[i, dv.get(c, 0)] = True
    y = torch.tensor([dv.get(dr, 0) for dr in drivers], device=dev)
    z = teammate_judge.pair_logit(teammate_judge.probs(judge, x, circ, mask), y, mask).cpu().numpy()
    cal = ck.get("calibration", {})
    keys = keys if keys is not None else drivers
    tau = np.array([cal.get(k, cal.get(dr, 0.0)) if calibrate else 0.0 for k, dr in zip(keys, drivers)])
    p = 1 / (1 + np.exp(-(z - tau)))
    p[[len(c) < 2 for c in candidates]] = np.nan
    return p


# ---------------------------------------------------------------- phase C

def phase_c_rows(cs, d, gen, mate_laps, tgt_laps, bands, judge, jck, jargs, cands, means, dev, calib, jkeys) -> list:
    """netscale (model shape at the network's pace) and net_mate (teammate's lap at the network's
    pace), see phase_c.py. Also records the network gap per case."""
    import phase_c as pc
    tg = pc.Targets()
    rounds = pc.rounds_of(d)
    rows, laps_ns, laps_nm, info = [], [], [], []
    for j in range(len(cs)):
        r = cs.loc[j]
        L = float(r["lap_length_m"])
        g, known = tg.gap(r["driver"], r["mate_driver"], r["team"], int(r["year"]), r["session"],
                          rounds[(int(r["year"]), r["circuit"])])
        T = pc.lap_time(mate_laps[j], L) * np.exp(g / 100)
        ns, alpha = pc.netscale(gen[j], mate_laps[j], T, L)   # alpha: the speed factor applied
        laps_ns.append(ns)
        laps_nm.append(pc.to_time(mate_laps[j], T, L))
        info.append({"net_gap": g, "net_known": known, "alpha": alpha})
    for name, reps in (("netscale", laps_ns), ("net_mate", laps_nm)):
        reps = np.stack(reps)
        pj = judge_p(judge, jck, reps, *jargs, cands, list(cs["driver"]), means, dev, calib, jkeys)
        for j in range(len(cs)):
            rows.append({**{k: cs.loc[j, k] for k in ["driver", "team", "tag", "circuit", "session"]}, "method": name,
                         **score(reps[j], tgt_laps[j], float(cs.loc[j, "lap_length_m"]), bands), "judge_p": pj[j],
                         **info[j]})
    return rows


def phase_c_block(r: pd.DataFrame, split: str, primary: str) -> str:
    out = io.StringIO()
    nk = r[(r["method"] == "netscale")]
    out.write(f"PHASE C. Network gap known for {int(nk['net_known'].sum())} of {len(nk)} cases (others: gap 0, the "
              f"teammate's time). Network gap mean {nk['net_gap'].mean():+.3f}%; netscale speed factor median "
              f"{nk['alpha'].median():.4f}.\n\n")
    for a_, b_, what in [("netscale", "car_only", "MAIN (phase C): netscale minus car_only"),
                         ("net_mate", "car_only", "pace only: net_mate minus car_only (teammate's lap re-timed by the network)"),
                         ("netscale", "net_mate", "shape only: netscale minus net_mate (same lap time, model shape vs teammate shape)"),
                         ("netscale", primary, f"netscale minus {primary} (the model's own lap time)"),
                         ("netscale", "car_only_mean", "netscale minus car_only_mean (control for averaging)")]:
        out.write(what + "\n" + paired(r, a_, b_, groups_for(r, split)) + "\n\n")
    return out.getvalue()


# ---------------------------------------------------------------- main

def score(pred: np.ndarray, true: np.ndarray, L: float, bands) -> dict:
    m = metrics.compare(pred, true, L, bands)
    m["lap_time_signed_s"] = (metrics.profile_time(metrics.phys(pred)["speed"], L)
                              - metrics.profile_time(metrics.phys(true)["speed"], L))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "checkpoints", "dit", "best.pt"))
    ap.add_argument("--split", default="test", choices=["test", "quarantine", "val", "valc", "test2026"])
    ap.add_argument("--n-val", type=int, default=200, help="validation cases (random subset; 0 = all)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--guidance", type=float, nargs="+", default=[1.0])
    ap.add_argument("--primary", type=float, default=1.0, help="guidance value of the main result (fixed in advance)")
    ap.add_argument("--rules", nargs="+", default=["chosen"], help=f"reduction rules: {list(RULES)} or chosen")
    ap.add_argument("--select", action="store_true", help="validation: write the best rule per session type")
    ap.add_argument("--select-shrink", action="store_true", help="validation: write the shrink alpha per session type")
    ap.add_argument("--samples", type=int, default=16, help="samples per case")
    ap.add_argument("--steps", type=int, default=50, help="DDIM steps")
    ap.add_argument("--chunk", type=int, default=512, help="samples per sampler batch")
    ap.add_argument("--limit", type=int, default=0, help="first N cases only (smoke test)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--save-samples", help="write the raw samples (.npz)")
    ap.add_argument("--load-samples", help="score saved samples instead of sampling")
    ap.add_argument("--viewer", action="store_true", help="export generated laps for the viewer")
    a = ap.parse_args()
    dev = cpu_guard.device(a.device)
    t0 = time.time()

    model, vocabs, mean, std, ck = train.load(a.ckpt, dev)
    phase_c = a.split in PHASE_C
    d = data.load_split(None, splits.OUT_C if phase_c else data.INDEX)
    cs = build_cases(d, a.split, a.n_val)
    if a.limit:
        cs = cs.head(a.limit)
    n_all = len(cs)
    if model.cfg.anchor:   # the reference is the teammate's lap: cases without one can't be generated
        cs = cs[cs["mate"] >= 0].reset_index(drop=True)
    cs["mate_driver"] = [d.loc[m, "driver"] if m >= 0 else "" for m in cs["mate"]]
    sessions = d[d["tag"].isin(set(cs["tag"]))]
    pos = {lab: i for i, lab in enumerate(sessions.index)}
    laps = data.load_laps(sessions)
    means = classifier.session_means(sessions.reset_index(drop=True), laps)
    tgt_laps = laps[[pos[i] for i in cs["target"]]]
    has_mate = (cs["mate"] >= 0).to_numpy()
    mate_laps = np.stack([laps[pos[m]] if m >= 0 else np.full_like(tgt_laps[0], np.nan) for m in cs["mate"]])
    bands = metrics.load_bands()
    judge, jck = load_judge(dev, JUDGE.replace(".pt", "_c.pt") if phase_c else JUDGE)
    cands = [[r["driver"]] + r["mates"] for _, r in cs.iterrows()]
    jargs = (list(cs["tag"]), list(cs["circuit"]))
    calib = a.split in HELD_OUT   # quarantine: the 2025 per-pair calibration (same drivers)
    jkeys = [f"{r['driver']} {r['team']} {r['year']}" for _, r in cs.iterrows()]
    unknown = {f: int((vocabs[f].encode(cs[f]) == 0).sum()) for f in data.COND_FIELDS}
    K = a.samples
    chosen = load_chosen() if "chosen" in a.rules else None
    extra_fn = anchor.eval_extra(model, cs, laps, pos, mean, std, vocabs, d) if model.cfg.anchor else None

    saved = dict(np.load(a.load_samples)) if a.load_samples else {}
    rows, gen_keep, to_save = [], {}, {}
    for w in a.guidance:
        key = f"w{w:g}"
        if key in saved:
            gen = saved[key].astype(np.float32)[:len(cs)]
        else:
            gen = generate(model, vocabs, mean, std, cs, K, a.steps, w, dev, a.chunk, extra=extra_fn)
        to_save[key] = gen.astype(np.float16)
        if w == a.primary:
            gen_keep_raw = gen
        if a.select_shrink and w == a.primary:
            shrink_text = select_shrink(gen, cs, mate_laps, tgt_laps, a)
            print(shrink_text, flush=True)
        rep_k = lambda xs: [x for x in xs for _ in range(K)]  # noqa: E731
        pk = judge_p(judge, jck, gen.reshape(len(cs) * K, 256, -1), rep_k(jargs[0]), rep_k(jargs[1]),
                     rep_k(cands), rep_k(list(cs["driver"])), means, dev, calib, rep_k(jkeys)).reshape(len(cs), K)
        for rule in a.rules:
            name = f"model_w{w:g}" + ("" if len(a.rules) == 1 else f"_{rule}")
            reps = np.stack([reduce(gen[j], cs.loc[j, "session"], float(cs.loc[j, "lap_length_m"]), rule, chosen,
                                    ref=mate_laps[j])
                             for j in range(len(cs))])
            if w == a.primary and rule == a.rules[0]:
                gen_keep[w] = reps
            for j in range(len(cs)):
                rows.append({**{k: cs.loc[j, k] for k in ["driver", "team", "tag", "circuit", "session"]},
                             "method": name, **score(reps[j], tgt_laps[j], float(cs.loc[j, "lap_length_m"]), bands),
                             "judge_p": float(np.nanmean(pk[j])) if has_mate[j] else np.nan})
        print(f"guidance {w:g}: done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if phase_c:   # pace from the teammate network, shape from the model (phase_c.py)
        rows += phase_c_rows(cs, d, gen_keep_raw, mate_laps, tgt_laps, bands, judge, jck, jargs, cands, means, dev,
                             calib, jkeys)
    if a.save_samples:
        np.savez_compressed(a.save_samples, **to_save, target=cs["target"].to_numpy())

    # car_only (both splits) and real-lap judge references
    p_real = judge_p(judge, jck, tgt_laps, *jargs, cands, list(cs["driver"]), means, dev, calib, jkeys)
    p_mate = np.full(len(cs), np.nan)
    if has_mate.any():
        idx = np.where(has_mate)[0]
        p_mate[idx] = judge_p(judge, jck, mate_laps[idx], [jargs[0][i] for i in idx], [jargs[1][i] for i in idx],
                              [cands[i] for i in idx], list(cs["driver"].iloc[idx]), means, dev, calib,
                              [jkeys[i] for i in idx])
    for j in np.where(has_mate)[0]:
        rows.append({**{k: cs.loc[j, k] for k in ["driver", "team", "tag", "circuit", "session"]}, "method": "car_only",
                     **score(mate_laps[j], tgt_laps[j], float(cs.loc[j, "lap_length_m"]), bands), "judge_p": p_mate[j]})
        # stronger baseline: the teammate's lap nearest in lap number to the target lap (same fuel and tyre phase)
        rows.append({**{k: cs.loc[j, k] for k in ["driver", "team", "tag", "circuit", "session"]},
                     "method": "car_only_nearest", **score(laps[pos[cs.loc[j, "mate_near"]]], tgt_laps[j],
                                                           float(cs.loc[j, "lap_length_m"]), bands)})
        # control for averaging: the pointwise mean of the teammate's laps nearest in lap time to the
        # car_only lap, reduced like the model's mean_profile
        grp = np.stack([laps[pos[i]] for i in cs.loc[j, "mate_group"]])
        rows.append({**{k: cs.loc[j, k] for k in ["driver", "team", "tag", "circuit", "session"]},
                     "method": "car_only_mean", "n_avg": len(grp), **score(diffusion.postprocess(grp.mean(0)), tgt_laps[j],
                                                                             float(cs.loc[j, "lap_length_m"]), bands)})
    res = pd.DataFrame(rows)
    real = cs[["driver", "team", "tag", "circuit", "session"]].assign(judge_p=p_real, method="real_target")
    parts = [res, real]
    if a.split == "test":   # the other baselines from baselines.py, on the same cases
        other = pd.read_csv(baselines.DETAIL)
        other = other[other["method"] != "car_only"].merge(cs[["driver", "circuit", "session", "tag"]],
                                                            on=["driver", "circuit", "session"])
        parts.insert(1, other)
    allres = pd.concat(parts, ignore_index=True)
    allres.round(4).to_csv(os.path.join(ROOT, "reports", f"model_eval{a.tag}_detail.csv"), index=False)
    text = summary(allres, a, ck, unknown, len(cs), time.time() - t0)
    if len(cs) < n_all:
        text = text.replace("\n\n", f"\nanchor model: {n_all - len(cs)} of {n_all} cases have no teammate lap "
                            "(no reference) and are not generated; car_only has none there either\n\n", 1)
    if a.select:
        text += select_rules(allres, a)
    if a.select_shrink:
        text += shrink_text
    print(text)
    with open(os.path.join(ROOT, "reports", f"model_eval{a.tag}.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    if a.viewer:
        export_viewer(cs, gen_keep)


# ---------------------------------------------------------------- reporting

def paired(r: pd.DataFrame, model: str, ref: str, groups: list[tuple[str, pd.Series]]) -> str:
    """Model minus ref on the headline metrics per group (negative = model better)."""
    lines = []
    for name, sel in groups:
        part = r[sel]
        a = part[part["method"] == model].set_index(KEYS)
        b = part[part["method"] == ref].set_index(KEYS)
        idx = a.index.intersection(b.index)
        if not len(idx):
            continue
        row = {"group": name, "cases": len(idx)}
        for k in metrics.HEADLINE:
            pb = metrics.bootstrap_paired(a.loc[idx, k], b.loc[idx, k])
            row[baselines.HEAD_NAMES[k]] = f"{metrics.fmt_ci(pb['diff'], pb['lo'], pb['hi'])}, wins {pb['win_rate']:.0%}"
        lines.append(row)
    return pd.DataFrame(lines).set_index("group").to_string() if lines else "(no cases)"


def groups_for(r: pd.DataFrame, split: str) -> list[tuple[str, pd.Series]]:
    if split in HELD_OUT:
        g = [(p[0], r["driver"] == p[0]) for p in HELD_OUT[split]] + \
            [(s, r["session"] == s) for s in ("Qualifying", "Race")]
    else:
        g = [(s, r["session"] == s) for s in ("Qualifying", "Race")]
    return g + [("all", pd.Series(True, index=r.index))]


def judge_block(r: pd.DataFrame, models: list[str], split: str) -> str:
    lines = []
    for name, sel in groups_for(r, split):
        part = r[sel]
        if part.empty:
            continue
        row = {"group": name}
        for m, label in [("real_target", "real lap of the driver"), ("car_only", "teammate's real lap")] + \
                        [(m, m) for m in models]:
            row[label] = metrics.fmt_ci(*metrics.bootstrap_mean(part.loc[part["method"] == m, "judge_p"]))
        lines.append(row)
    return pd.DataFrame(lines).set_index("group").to_string()


def signed_block(r: pd.DataFrame, methods: list[str]) -> str:
    """Signed lap-time error (generated minus real): bias and spread per session type."""
    t = r[r["method"].isin(methods)].groupby(["method", "session"])["lap_time_signed_s"].agg(["mean", "std", "count"])
    return t.round(2).to_string()


def summary(res, a, ck, unknown, n_cases, secs) -> str:
    out = io.StringIO()
    out.write(f"Ghost laps on {dict(test='the held-out 2025 transfers', quarantine='the quarantine set (the four pairs in 2026)', valc='the phase C validation moves (2023, 2025)', test2026='the phase C test set (2026 moves)').get(a.split, 'validation sessions')} vs. baselines\n")
    out.write(f"checkpoint {a.ckpt} (step {ck['step']}), {a.samples} samples per case, {a.steps} DDIM steps; "
              f"reduction rules {a.rules}; {n_cases} cases; {secs / 60:.1f} min\n")
    if a.load_samples:
        out.write(f"samples loaded from {a.load_samples}\n")
    if a.split in HELD_OUT and any(unknown.values()):
        out.write(f"conditions unknown to the model (encoded as UNK): {unknown}\n")
    out.write("Intervals: 95% bootstrap over cases (10,000 resamples); cases of one driver are correlated, so the\n"
              "intervals are somewhat optimistic.\n\n")
    have = res.groupby(KEYS)["method"].transform(lambda m: "car_only" in set(m))
    r = res[have]
    models = [m for m in dict.fromkeys(res["method"]) if m.startswith("model_")]
    primary = next((m for m in models if m.startswith(f"model_w{a.primary:g}")), models[0])

    if a.split in PHASE_C:
        out.write(phase_c_block(r, a.split, primary))
    out.write(f"MAIN RESULT: {primary} minus car_only (the teammate's lap in the same car and session), same cases.\n"
              "Negative = the model is closer to the driver's real lap; 'wins' = share of cases where it is.\n")
    out.write(paired(r, primary, "car_only", groups_for(r, a.split)) + "\n\n")
    out.write("Signed lap-time error, generated (or baseline) minus real: mean (bias) and std (spread), seconds\n")
    out.write(signed_block(r, models + ["car_only", "car_only_nearest", "car_only_mean", "net_mate", "netscale"]) + "\n\n")
    out.write(f"Control for averaging: {primary} minus car_only_mean (the pointwise mean of up to {MATE_K} of the\n"
              "teammate's real laps nearest in lap time to the car_only lap). An averaged lap has smoother braking\n"
              "and apex traces; a corner-level gain over car_only that car_only_mean also has is an averaging\n"
              "effect, not driver style.\n" + paired(r, primary, "car_only_mean", groups_for(r, a.split)) + "\n\n")
    ablation = "model_w0" + primary[len(f"model_w{a.primary:g}"):]
    if ablation in models and ablation != primary:
        out.write(f"Driver ablation: {primary} minus {ablation} (the same model and rule with the driver label\n"
                  "dropped, guidance 0). Negative = the driver label brings the lap closer to the driver's real lap.\n"
                  + paired(r, primary, ablation, groups_for(r, a.split)) + "\n\n")
    out.write(f"Also: {primary} minus car_only_nearest (the teammate's lap nearest in lap number to the target lap,\n"
              "a stronger baseline that uses the target lap's place in the session)\n"
              + paired(r, primary, "car_only_nearest", groups_for(r, a.split)) + "\n\n")
    out.write("Style: within-car judge, mean P(driver) between the driver and the teammate"
              + (" (calibrated per test pair)" if a.split in HELD_OUT else " (uncalibrated)") + ".\n"
              "Read the model against the two real-lap columns.\n")
    out.write(judge_block(r, models + [m for m in ("netscale", "net_mate") if m in set(r["method"])], a.split) + "\n\n")

    methods = [m for m in baselines.METHODS + ["car_only_nearest", "car_only_mean", "net_mate", "netscale"] + models
               if m in set(r["method"])]
    for sess in (None, "Qualifying", "Race"):
        part = r if sess is None else r[r["session"] == sess]
        if part.empty:
            continue
        out.write(f"{'All sessions' if sess is None else sess}, headline (mean [95% CI] over "
                  f"{part.groupby(KEYS).ngroups} cases)\n")
        out.write(baselines.headline_table(part, methods) + "\n\n")
    t = r.groupby("method")[baselines.SECONDARY].mean().reindex(methods)
    out.write("All sessions, secondary metrics (mean over cases)\n" + t.round(2).to_string() + "\n\n")
    for m in models:
        if m == primary:
            continue
        out.write(f"Also: {m} minus car_only\n" + paired(r, m, "car_only", groups_for(r, a.split)) + "\n\n")
    return out.getvalue()


def select_rules(res: pd.DataFrame, a) -> str:
    """Per session type, the reduction rule with the lowest mean lap-time error (validation only)."""
    if a.split != "val":
        raise SystemExit("--select is for validation only")
    out = io.StringIO()
    out.write("Rule selection on validation (lowest mean lap-time error per session type):\n")
    chosen = {}
    for sess in ("Qualifying", "Race"):
        part = res[(res["session"] == sess) & res["method"].str.startswith(f"model_w{a.primary:g}")]
        t = part.groupby("method")["lap_time_s"].mean().sort_values()
        out.write(f"  {sess}: " + ", ".join(f"{m.split('_', 2)[-1]} {v:.3f} s" for m, v in t.items()) + "\n")
        chosen[sess] = t.index[0].split("_", 2)[-1]
    with open(CHOSEN, "w") as f:
        json.dump({**chosen, "chosen_on": f"validation, {a.ckpt}, tag {a.tag}"}, f, indent=1)
    out.write(f"  chosen: {chosen} -> {CHOSEN}\n")
    return out.getvalue()


def export_viewer(cs, gen_keep):
    """Generated representative laps in the viewer's lap format, one file per session:
    viewer/data/generated/<tag>.json = {"laps": [...]}; the viewer adds them to that session."""
    import export_viewer
    out_dir = os.path.join(ROOT, "viewer", "data", "generated")
    os.makedirs(out_dir, exist_ok=True)
    per_tag: dict[str, list] = {}
    for w, reps in gen_keep.items():
        for j in range(len(cs)):
            row = cs.loc[j]
            L = float(row["lap_length_m"])
            sp = metrics.phys(reps[j])["speed"]
            meta = {"id": f"gen:{row['tag']}:{row['driver']}:w{w:g}", "driver": row["driver"], "team": row["team"],
                    "team_season": row["team_season"], "lap_time": metrics.profile_time(sp, L),
                    "compound": row["compound"], "tyre_age": row["tyre_age"], "lap_length_m": L,
                    "label": f"{row['driver']} ghost, guidance {w:g}"}
            per_tag.setdefault(row["tag"], []).append(export_viewer.generated_record(reps[j], row, meta))
    for tag, recs in per_tag.items():
        with open(os.path.join(out_dir, f"{tag}.json"), "w", encoding="utf-8") as f:
            json.dump({"laps": recs}, f, separators=(",", ":"))
    print(f"viewer: {sum(map(len, per_tag.values()))} generated laps in {len(per_tag)} sessions -> {out_dir}")


if __name__ == "__main__":
    main()
