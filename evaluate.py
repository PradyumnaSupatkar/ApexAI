"""Generate ghost laps for the held-out transfers and score them against the baselines.

For every case of baselines.py (test pair x circuit x session type):
  - conditions: the test driver, the new 2025 car, the circuit, and the session type, compound
    and tyre age of the representative target lap (the "what would D do in car T here" query);
  - K samples from the diffusion model (DDIM, classifier-free guidance w), post-processed to
    valid gear/DRS/pedal values, then reduced to one lap with the baselines' rule (fastest by
    profile time in qualifying, median in the race);
  - the same metrics as the baselines (metrics.compare) against the same target lap.

Main result: the model against car_only (the new teammate's lap in the same car), paired over
the same cases, on the headline metrics (lap time, braking point, apex speed), with bootstrap
intervals and win rates, per pair and overall. car_only is the strongest baseline on lap time
and has the right car but the wrong driver, so beating it is evidence that the model adds the
driver, not only the car.

Style: the within-car teammate judge (teammate_judge.py) gives P(test driver) between the test
driver and the new teammate, for every generated sample, and for reference for the real target
lap and the teammate's real lap (the car_only lap).

The primary guidance value (--primary, fixed in advance, not chosen on the test set) carries
the main result; other values are reported as a sensitivity check.

  .venv\\Scripts\\python evaluate.py --device cuda --ckpt checkpoints/dit/best.pt --guidance 1 2 3 --viewer
  .venv\\Scripts\\python evaluate.py --limit 4 --samples 2 --steps 5 --ckpt checkpoints/overfit/last.pt --tag _smoke
Outputs: reports/model_eval<tag>.txt, reports/model_eval<tag>_detail.csv; with --viewer, generated
laps for the viewer in viewer/data/generated/.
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
import torch.nn.functional as F

import baselines
import classifier
import data
import teammate_judge
import diffusion
import metrics
import splits
import train

ROOT = os.path.dirname(os.path.abspath(__file__))
JUDGE = teammate_judge.CKPT


def cases(d: pd.DataFrame) -> pd.DataFrame:
    """One row per (pair, circuit, session): the representative target lap's index label."""
    rows = []
    for drv, team, yr in splits.TEST_PAIRS:
        tgt_all = d[(d["split"] == "test") & (d["driver"] == drv) & (d["team"] == team) & (d["year"] == yr)]
        for (circ, sess), tgt in tgt_all.groupby(["circuit", "session"]):
            rows.append({"driver": drv, "team": team, "circuit": circ, "session": sess,
                         "target": baselines.representative(tgt, sess)})
    return pd.DataFrame(rows)


def reduce(samples: np.ndarray, session: str, lap_length_m: float) -> np.ndarray:
    times = np.array([metrics.profile_time(metrics.phys(s)["speed"], lap_length_m) for s in samples])
    order = np.argsort(times)
    return samples[order[0] if session == "Qualifying" else order[len(order) // 2]]


def load_judge(dev):
    ck = torch.load(JUDGE, map_location=dev, weights_only=False)
    m = classifier.DriverID(len(ck["vocab_driver"]), len(ck["vocab_circuit"]), len(ck["vocab_team"]))
    m.load_state_dict(ck["model"])
    return m.to(dev).eval(), ck


def judge_p(judge, ck, laps: np.ndarray, tags, circuits, candidates, drivers, means: dict, dev) -> np.ndarray:
    """Calibrated P(intended driver) from the within-car judge, choosing only among `candidates`
    (per lap: the test driver and the new teammate): sigmoid(z - tau) with z = log P(driver) -
    log P(others) and tau the pair's calibration (teammate's real 2025 laps at 0.5).
    NaN where there is no teammate to compare with."""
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
    tau = np.array([ck.get("calibration", {}).get(dr, 0.0) for dr in drivers])
    p = 1 / (1 + np.exp(-(z - tau)))
    p[[len(c) < 2 for c in candidates]] = np.nan
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "checkpoints", "dit", "best.pt"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--guidance", type=float, nargs="+", default=[1.0, 2.0])
    ap.add_argument("--primary", type=float, default=1.0, help="guidance value of the main result (fixed in advance)")
    ap.add_argument("--samples", type=int, default=16, help="samples per case")
    ap.add_argument("--steps", type=int, default=50, help="DDIM steps")
    ap.add_argument("--chunk", type=int, default=512, help="samples per sampler batch")
    ap.add_argument("--limit", type=int, default=0, help="first N cases only (smoke test)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--viewer", action="store_true", help="export generated laps for the viewer")
    a = ap.parse_args()
    dev = cpu_guard.device(a.device)
    t0 = time.time()

    model, vocabs, mean, std, ck = train.load(a.ckpt, dev)
    d = data.load_split()
    cs = cases(d)
    if a.limit:
        cs = cs.head(a.limit)
    sessions = d[d["tag"].isin(d.loc[cs["target"], "tag"])]
    pos = {lab: i for i, lab in enumerate(sessions.index)}
    laps = data.load_laps(sessions)
    means = classifier.session_means(sessions.reset_index(drop=True), laps)
    tgt = d.loc[cs["target"]].reset_index(drop=True)
    tgt_laps = laps[[pos[i] for i in cs["target"]]]
    bands = metrics.load_bands()
    judge, jck = load_judge(dev)
    # the new teammate in each case's session (the car_only driver) and their representative lap
    mates, mate_laps = [], []
    for j in range(len(tgt)):
        r = tgt.loc[j]
        g = sessions[(sessions["tag"] == r["tag"]) & (sessions["team_season"] == r["team_season"])
                     & (sessions["driver"] != r["driver"]) & (sessions["split"] != "quarantine")]
        mates.append(sorted(set(g["driver"])))
        rep = baselines.representative(g, r["session"]) if len(g) else None
        mate_laps.append(laps[pos[rep]] if rep is not None else np.full_like(tgt_laps[j], np.nan))
    cands = [[tgt.loc[j, "driver"]] + mates[j] for j in range(len(tgt))]
    jargs = (list(tgt["tag"]), list(tgt["circuit"]))
    has_mate = np.array([len(m) > 0 for m in mates])
    mate_laps = np.stack(mate_laps)

    ds = data.LapDataset(tgt, vocabs)            # encodes the target laps' conditions with the model's vocabs
    base = ds.conditions(list(range(len(tgt))))
    unknown = {f: int((base[f] == 0).sum()) for f in data.COND_FIELDS}
    K = a.samples
    cond_all = {k: v.repeat_interleave(K) for k, v in base.items()}

    rows, gen_keep = [], {}
    for w in a.guidance:
        g = torch.Generator(device=dev).manual_seed(0)
        out = []
        for i in range(0, len(tgt) * K, a.chunk):
            c = {k: v[i:i + a.chunk].to(dev) for k, v in cond_all.items()}
            out.append(diffusion.sample(model, c, steps=a.steps, guidance=w, generator=g))
        gen = diffusion.postprocess((torch.cat(out) * std + mean).cpu().numpy()).reshape(len(tgt), K, 256, -1)
        reps = np.stack([reduce(gen[j], tgt.loc[j, "session"], float(tgt.loc[j, "lap_length_m"]))
                         for j in range(len(tgt))])
        gen_keep[w] = reps
        # judge every sample, not only the representative one
        rep_k = lambda xs: [x for x in xs for _ in range(K)]  # noqa: E731
        pk = judge_p(judge, jck, gen.reshape(len(tgt) * K, 256, -1), rep_k(jargs[0]), rep_k(jargs[1]),
                     rep_k(cands), rep_k(list(tgt["driver"])), means, dev).reshape(len(tgt), K)
        for j in range(len(tgt)):
            m = metrics.compare(reps[j], tgt_laps[j], float(tgt.loc[j, "lap_length_m"]), bands)
            rows.append({"driver": tgt.loc[j, "driver"], "team": tgt.loc[j, "team"], "circuit": tgt.loc[j, "circuit"],
                         "session": tgt.loc[j, "session"], "method": f"model_w{w:g}",
                         "target_lap_time": float(tgt.loc[j, "lap_time"]), **m, "judge_p": float(np.nanmean(pk[j])) if has_mate[j] else np.nan,
                         "judge_acc": float((pk[j] > 0.5).mean()) if has_mate[j] else np.nan})
        print(f"guidance {w:g}: done ({(time.time() - t0) / 60:.1f} min)", flush=True)

    p_real = judge_p(judge, jck, tgt_laps, *jargs, cands, list(tgt["driver"]), means, dev)
    p_mate = np.full(len(tgt), np.nan)
    if has_mate.any():
        p_mate[has_mate] = judge_p(judge, jck, mate_laps[has_mate], list(tgt["tag"][has_mate]),
                                   list(tgt["circuit"][has_mate]), [cands[j] for j in np.where(has_mate)[0]],
                                   list(tgt["driver"][has_mate]), means, dev)
    res = pd.DataFrame(rows)
    keys = ["driver", "circuit", "session"]
    base_res = pd.read_csv(baselines.DETAIL).merge(tgt[keys], on=keys)
    base_res = base_res.merge(tgt[keys].assign(p_real=p_real, p_mate=p_mate), on=keys)
    base_res.loc[base_res["method"] == "car_only", "judge_p"] = base_res["p_mate"]
    base_res.loc[base_res["method"] == "same_driver", "judge_p"] = np.nan
    real = tgt[keys].assign(judge_p=p_real, method="real_target")
    allres = pd.concat([base_res.drop(columns=["p_real", "p_mate"]), res, real], ignore_index=True)
    allres.round(4).to_csv(os.path.join(ROOT, "reports", f"model_eval{a.tag}_detail.csv"), index=False)
    text = summary(allres, a, ck, unknown, len(tgt), time.time() - t0)
    print(text)
    with open(os.path.join(ROOT, "reports", f"model_eval{a.tag}.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    if a.viewer:
        export_viewer(tgt, gen_keep)


def paired_block(r: pd.DataFrame, model: str, ref: str = "car_only") -> str:
    """Model minus ref on the headline metrics, per pair and overall (negative = model better)."""
    lines = []
    for drv in [p[0] for p in splits.TEST_PAIRS] + [None]:
        part = r if drv is None else r[r["driver"] == drv]
        a = part[part["method"] == model].set_index(["driver", "circuit", "session"])
        b = part[part["method"] == ref].set_index(["driver", "circuit", "session"])
        idx = a.index.intersection(b.index)
        if not len(idx):
            continue
        row = {"pair": drv or "all four", "cases": len(idx)}
        for k in metrics.HEADLINE:
            pb = metrics.bootstrap_paired(a.loc[idx, k], b.loc[idx, k])
            row[baselines.HEAD_NAMES[k]] = f"{metrics.fmt_ci(pb['diff'], pb['lo'], pb['hi'])}, wins {pb['win_rate']:.0%}"
        lines.append(row)
    return pd.DataFrame(lines).set_index("pair").to_string()


def judge_block(res: pd.DataFrame, models: list[str]) -> str:
    """Mean P(test driver) from the within-car judge, per pair, with bootstrap intervals over cases."""
    lines = []
    for drv in [p[0] for p in splits.TEST_PAIRS] + [None]:
        part = res if drv is None else res[res["driver"] == drv]
        if part.empty:
            continue
        row = {"pair": drv or "all four"}
        for m, name in [("real_target", "real lap of the driver"), ("car_only", "teammate's real lap")] + \
                       [(m, m) for m in models]:
            row[name] = metrics.fmt_ci(*metrics.bootstrap_mean(part.loc[part["method"] == m, "judge_p"]))
        lines.append(row)
    return pd.DataFrame(lines).set_index("pair").to_string()


def summary(res, a, ck, unknown, n_cases, secs) -> str:
    out = io.StringIO()
    out.write("Ghost laps on the held-out 2025 transfers vs. baselines\n")
    out.write(f"checkpoint {a.ckpt} (step {ck['step']}), {a.samples} samples per case, {a.steps} DDIM steps, "
              f"reduced by the baselines' rule; {n_cases} cases; {secs / 60:.1f} min\n")
    if any(unknown.values()):
        out.write(f"conditions unknown to the model (encoded as UNK): {unknown}\n")
    out.write("Intervals: 95% bootstrap over cases (10,000 resamples). Cases of one pair are correlated, so\n"
              "the intervals are somewhat optimistic.\n\n")
    r = baselines.complete_cases(res)
    models = sorted(m for m in set(res["method"]) if m.startswith("model_"))
    primary = f"model_w{a.primary:g}"
    if primary not in models:
        primary = models[0]

    out.write(f"MAIN RESULT: model ({primary}) minus car_only (the new teammate in the same car), same cases.\n"
              "Negative = the model is closer to the driver's real lap; 'wins' = share of cases where it is.\n")
    out.write(paired_block(r, primary) + "\n\n")
    out.write("Style: within-car judge, mean P(test driver) between the test driver and the new teammate\n"
              "Calibrated per pair so that half of the teammate's real 2025 laps score below 0.5; the judge's\n"
              "quality is in reports/teammate_judge.txt. Read the model against the two real-lap columns: a lap\n"
              "with the driver's style should score near the driver's real lap and above the teammate's.\n")
    out.write(judge_block(r if len(r) else res, [primary]) + "\n\n")

    methods = [m for m in baselines.METHODS + models if m in set(r["method"])]
    for sess in (None, "Qualifying", "Race"):
        part = r if sess is None else r[r["session"] == sess]
        if part.empty:
            continue
        out.write(f"{'All sessions' if sess is None else sess}, headline (mean [95% CI] over "
                  f"{part.groupby(['driver', 'circuit', 'session']).ngroups} cases)\n")
        out.write(baselines.headline_table(part, methods) + "\n\n")
    t = r.groupby("method")[baselines.SECONDARY].mean().reindex(methods)
    out.write("All sessions, secondary metrics (mean over cases)\n" + t.round(2).to_string() + "\n\n")
    others = [m for m in models if m != primary]
    if others:
        out.write("Sensitivity: other guidance values minus car_only (all four pairs)\n")
        for m in others:
            out.write(f"  {m}:\n" + "\n".join("    " + l for l in paired_block(r, m).splitlines()) + "\n")
        out.write("Judge P(test driver) for other guidance values:\n" + judge_block(r, others) + "\n")
    return out.getvalue()


def export_viewer(tgt, gen_keep):
    """Generated representative laps in the viewer's lap format, one file per session:
    viewer/data/generated/<tag>.json = {"laps": [...]}; the viewer adds them to that session."""
    import export_viewer
    out_dir = os.path.join(ROOT, "viewer", "data", "generated")
    os.makedirs(out_dir, exist_ok=True)
    per_tag: dict[str, list] = {}
    for w, reps in gen_keep.items():
        for j in range(len(tgt)):
            row = tgt.loc[j]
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
