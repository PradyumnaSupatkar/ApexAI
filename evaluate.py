"""Generate ghost laps for the held-out transfers and score them against the baselines.

For every case of baselines.py (test pair x circuit x session type):
  - conditions: the test driver, the new 2025 car, the circuit, and the session type, compound
    and tyre age of the representative target lap (the "what would D do in car T here" query);
  - K samples from the diffusion model (DDIM, classifier-free guidance w), post-processed to
    valid gear/DRS/pedal values, then reduced to one lap with the baselines' rule (fastest by
    profile time in qualifying, median in the race);
  - the same metrics as the baselines (metrics.compare) against the same target lap;
  - the driver-ID judge (classifier.py, adversarial variant): rank of the intended driver for
    the generated lap and, for reference, for the real target lap.
Rows are added to the baselines on the same cases and summarised.

  .venv\\Scripts\\python evaluate.py --device cuda --ckpt checkpoints/dit/best.pt --guidance 1 2 3
  .venv\\Scripts\\python evaluate.py --limit 4 --samples 2 --steps 5 --ckpt checkpoints/overfit/last.pt --tag smoke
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
import diffusion
import metrics
import splits
import train

ROOT = os.path.dirname(os.path.abspath(__file__))
JUDGE = os.path.join(ROOT, "checkpoints", "driver_id_adv0.3.pt")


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


def judge_ranks(judge, ck, laps: np.ndarray, tags: list[str], circuits: list[str], drivers: list[str],
                means: dict, dev) -> np.ndarray:
    """Rank (0 = top-1) of the intended driver for each lap, from the judge's style residuals."""
    x = laps[:, :, classifier.STYLE_IDX] - np.stack([means[t] for t in tags])
    x = torch.from_numpy((x / np.array([0.05, 0.15, 0.15, 0.1], np.float32)).astype(np.float32)).to(dev)
    dv = {t: i for i, t in enumerate(ck["vocab_driver"])}
    cv = {t: i for i, t in enumerate(ck["vocab_circuit"])}
    circ = torch.tensor([cv.get(c, 0) for c in circuits], device=dev)
    y = torch.tensor([dv.get(dr, 0) for dr in drivers], device=dev)
    with torch.no_grad():
        p = F.softmax(judge(x, circ)[0], -1)
    return (p > p.gather(1, y[:, None])).sum(1).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "checkpoints", "dit", "best.pt"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--guidance", type=float, nargs="+", default=[1.0, 2.0])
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
        rk = judge_ranks(judge, jck, reps, list(tgt["tag"]), list(tgt["circuit"]), list(tgt["driver"]), means, dev)
        for j in range(len(tgt)):
            m = metrics.compare(reps[j], tgt_laps[j], float(tgt.loc[j, "lap_length_m"]), bands)
            rows.append({"driver": tgt.loc[j, "driver"], "team": tgt.loc[j, "team"], "circuit": tgt.loc[j, "circuit"],
                         "session": tgt.loc[j, "session"], "method": f"model_w{w:g}",
                         "target_lap_time": float(tgt.loc[j, "lap_time"]), **m, "judge_rank": int(rk[j])})
        print(f"guidance {w:g}: done ({(time.time() - t0) / 60:.1f} min)", flush=True)

    real_rank = judge_ranks(judge, jck, tgt_laps, list(tgt["tag"]), list(tgt["circuit"]), list(tgt["driver"]),
                            means, dev)
    res = pd.DataFrame(rows)
    keys = ["driver", "circuit", "session"]
    real = tgt[keys].assign(real_judge_rank=real_rank)
    base_res = pd.read_csv(baselines.DETAIL).merge(tgt[keys], on=keys)
    allres = pd.concat([base_res, res], ignore_index=True)
    allres.round(4).to_csv(os.path.join(ROOT, "reports", f"model_eval{a.tag}_detail.csv"), index=False)
    text = summary(allres, real, a, ck, unknown, len(tgt), time.time() - t0)
    print(text)
    with open(os.path.join(ROOT, "reports", f"model_eval{a.tag}.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    if a.viewer:
        export_viewer(tgt, gen_keep)


def summary(res, real, a, ck, unknown, n_cases, secs) -> str:
    out = io.StringIO()
    out.write("Ghost laps on the held-out 2025 transfers vs. baselines (lower is better; realism higher)\n")
    out.write(f"checkpoint {a.ckpt} (step {ck['step']}), {a.samples} samples per case, {a.steps} DDIM steps, "
              f"reduced by the baselines' rule; {n_cases} cases; {secs / 60:.1f} min\n")
    if any(unknown.values()):
        out.write(f"conditions unknown to the model (encoded as UNK): {unknown}\n")
    out.write("\n")
    full = res.groupby(["driver", "circuit", "session"])["method"].transform(
        lambda m: {"nearest_real", "car_only", "blend"} <= set(m))
    r = res[full]
    order = [m for m in baselines.METHODS + sorted(set(res["method"]) - set(baselines.METHODS)) if m in set(r["method"])]
    for sess in ("Qualifying", "Race", None):
        part = r if sess is None else r[r["session"] == sess]
        if part.empty:
            continue
        t = part.groupby("method")[baselines.SHOW].mean().reindex([m for m in order if m in set(part["method"])])
        out.write(f"{'All sessions' if sess is None else sess} "
                  f"(mean over {part.groupby(['driver', 'circuit', 'session']).ngroups} cases)\n")
        out.write(t.round(2).to_string() + "\n\n")
    out.write("Per pair, all sessions (lap time error s / speed RMSE km/h):\n")
    p = r.groupby(["driver", "method"])[["lap_time_s", "rmse_speed"]].mean().unstack("method")
    out.write(p.round(2).to_string() + "\n\n")
    out.write("Driver-ID judge (adversarial variant): rank of the intended driver, 0 = recognised\n")
    jm = res[res["method"].str.startswith("model")].merge(real, on=["driver", "circuit", "session"])
    for drv, g in jm.groupby("driver"):
        line = f"  {drv}: real target laps top-1 {(g.drop_duplicates(['circuit', 'session'])['real_judge_rank'] == 0).mean():.2f}"
        for meth, h in g.groupby("method"):
            line += f"; {meth} top-1 {(h['judge_rank'] == 0).mean():.2f}, top-3 {(h['judge_rank'] < 3).mean():.2f}"
        out.write(line + "\n")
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
