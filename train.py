"""Train the conditional lap diffusion model.

CPU by default. The GPU is used only with an explicit `--device cuda` (cpu_guard refuses it
otherwise). Checkpoints (model, EMA weights, optimiser, step, config, vocabularies, channel
statistics) go to --out and training resumes from --out/last.pt with --resume.

  # smoke test on the CPU: overfit 8 laps, then sample them
  .venv\\Scripts\\python train.py --overfit 8 --steps 1500 --out checkpoints/overfit

  # real training, on the GPU, only when it is free
  .venv\\Scripts\\python train.py --device cuda --steps 200000 --batch 64 --amp --out checkpoints/dit

  # session anchor model (anchor.py): teammate reference lap as input, guidance on the driver only
  .venv\\Scripts\\python train.py --anchor --residual --device cuda --steps 60000 --batch 128 --amp --every 1000 --out checkpoints/anchor_res

Stop cleanly at any time by creating the file <out>/STOP: the run saves last.pt and exits; start
again with --resume (the STOP file is removed on start). Every --every steps it logs the train
loss and the EMA model's loss on a fixed validation subset, and keeps the best one as best.pt.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time

import cpu_guard  # noqa: F401  (before torch)
import numpy as np
import torch

import anchor
import data
import diffusion

ROOT = os.path.dirname(os.path.abspath(__file__))


def channel_stats(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    flat = x.float().reshape(-1, x.shape[-1])
    return flat.mean(0), flat.std(0).clamp_min(1e-3)


def save(path, model, ema, opt, step, cfg, vocabs, mean, std, log):
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step,
                "config": diffusion.config_dict(cfg), "vocabs": {k: v.itos for k, v in vocabs.items()},
                "mean": mean, "std": std, "log": log}, tmp)
    os.replace(tmp, path)  # never leave a half-written checkpoint


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = diffusion.Config(**ck["config"])
    model = diffusion.LapDiT(cfg)
    model.load_state_dict(ck["ema"])
    vocabs = {}
    for k, itos in ck["vocabs"].items():
        v = data.Vocab([])
        v.itos, v.stoi = itos, {t: i for i, t in enumerate(itos)}
        vocabs[k] = v
    return model.to(device), vocabs, ck["mean"].to(device), ck["std"].to(device), ck


def lr_at(step: int, base: float, warmup: int, total: int, floor: float = 0.1) -> float:
    """Linear warmup, then cosine decay to floor * base at `total`."""
    if step < warmup:
        return base * (step + 1) / warmup
    q = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * q)))


@torch.no_grad()
def val_loss(model, val, mean, std, dev, batch=256, seed=0) -> float:
    """Diffusion loss of `model` on a fixed set of laps with fixed times and noise, so values
    are comparable across checkpoints. Conditions are not dropped."""
    g = torch.Generator().manual_seed(seed)
    total, n = 0.0, 0
    model.eval()
    for i in range(0, len(val), batch):
        rows = list(range(i, min(i + batch, len(val))))
        cond = standardise_ref({k: v.to(dev) for k, v in val.conditions(rows).items()}, mean, std)
        x0 = model.target((val.x[rows].float().to(dev) - mean) / std, cond)
        t = torch.rand(len(rows), generator=g).to(dev)
        noise = torch.randn(x0.shape, generator=g).to(dev)
        a, s = diffusion.alpha_sigma(t)
        xt = a[:, None, None] * x0 + s[:, None, None] * noise
        v = a[:, None, None] * noise - s[:, None, None] * x0
        total += torch.nn.functional.mse_loss(model(xt, t, cond), v, reduction="sum").item()
        n += v.numel()
    return total / n


class DeviceBatches:
    """All training laps and labels held on the device; batches are gathered there by index, so no
    CPU data loader limits the GPU. Same items as LapDataset / AnchorDataset (random reference among
    the candidates for the anchor model)."""

    def __init__(self, ds, dev, seed: int = 0):
        self.anchor = isinstance(ds, anchor.AnchorDataset)
        base = ds.base if self.anchor else ds
        self.dev = dev
        self.x = base.x.to(dev)
        self.labels = {f: base.labels[f].to(dev) for f in data.COND_FIELDS}
        self.tyre_age, self.tyre_known = base.tyre_age.to(dev), base.tyre_known.to(dev)
        if self.anchor:
            self.keep = torch.from_numpy(ds.keep).to(dev)
            self.cands, self.n_all, self.n_near = (t.to(dev) for t in anchor.padded_candidates(ds))
            self.wide = ds.wide
            self.meta = {k: torch.from_numpy(v).to(dev) for k, v in ds.meta.items()}
        else:
            self.keep = torch.arange(len(base), device=dev)
        self.g = torch.Generator(device=dev).manual_seed(seed)

    def __len__(self):
        return len(self.keep)

    def epoch(self, batch: int):
        perm = torch.randperm(len(self.keep), device=self.dev, generator=self.g)
        for i in range(0, len(perm) - batch + 1, batch):
            yield self.gather(perm[i:i + batch])

    def gather(self, ks: torch.Tensor) -> dict:
        i = self.keep[ks]
        item = {f: self.labels[f][i] for f in data.COND_FIELDS}
        item["x"] = self.x[i].float()
        item["tyre_age"], item["tyre_known"] = self.tyre_age[i], self.tyre_known[i]
        if self.anchor:
            wide = torch.rand(len(ks), device=self.dev, generator=self.g) < self.wide
            n = torch.where(wide, self.n_all[ks], self.n_near[ks])
            r = (torch.rand(len(ks), device=self.dev, generator=self.g) * n).long().clamp(max=self.cands.shape[1] - 1)
            j = self.cands[ks, r]
            item["ref"] = self.x[j].float()
            item["ref_driver"] = self.labels["driver"][j]
            item["ref_compound"] = self.labels["compound"][j]
            m = self.meta
            item["ref_meta"] = anchor.ref_meta(m["lap"][i], m["lap"][j], m["age"][j], m["known"][j])
        return item


def standardise_ref(cond: dict, mean, std) -> dict:
    """The anchor reference lap enters the model standardised like the target lap."""
    if "ref" in cond:
        cond = dict(cond)
        cond["ref"] = (cond["ref"] - mean) / std
    return cond


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--p-drop", type=float, default=0.1, help="classifier-free guidance label dropout")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--overfit", type=int, default=0, help="train on this many laps only (smoke test)")
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--heads", type=int, default=5)
    ap.add_argument("--amp", action="store_true", help="bfloat16/float16 autocast (GPU)")
    ap.add_argument("--out", default=os.path.join(ROOT, "checkpoints", "dit"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--every", type=int, default=500, help="log and checkpoint interval")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--val-laps", type=int, default=2048, help="fixed validation subset (0 = none)")
    ap.add_argument("--index", default=data.INDEX, help="lap index (phase C: data/splits/laps_c.csv)")
    ap.add_argument("--vocab", default=data.VOCAB, help="vocabularies (phase C: data/splits/vocab_c.json)")
    ap.add_argument("--anchor", action="store_true", help="session anchor model: teammate reference lap as input")
    ap.add_argument("--residual", action="store_true", help="anchor: predict lap minus reference")
    ap.add_argument("--ref-meta", action="store_true", help="anchor: reference metadata (lap numbers, tyres) as inputs")
    ap.add_argument("--wide", type=float, default=0.0, help="anchor: share of references drawn from the whole session")
    ap.add_argument("--guided", nargs="+", default=None,
                    help="fields dropped for guidance (default: all for v1, driver only for --anchor)")
    a = ap.parse_args()
    dev = cpu_guard.device(a.device)
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)

    vocabs = data.load_vocabs(a.vocab)
    idx = data.load_split("train", a.index)
    if a.anchor:
        ds = anchor.AnchorDataset(idx, vocabs, fixed=bool(a.overfit), seed=a.seed, wide=a.wide).restrict(a.overfit, a.seed)
    else:
        if a.overfit:
            idx = idx.sample(a.overfit, random_state=a.seed).reset_index(drop=True)
        ds = data.LapDataset(idx, vocabs)
    mean, std = channel_stats(ds.x)
    guided = a.guided if a.guided is not None else (["driver"] if a.anchor else None)
    cfg = diffusion.Config(width=a.width, depth=a.depth, heads=a.heads, anchor=a.anchor,
                           residual=a.anchor and a.residual, guided=guided, ref_meta=a.anchor and a.ref_meta,
                           vocab_sizes={f: len(vocabs[f]) for f in data.COND_FIELDS})
    model = diffusion.LapDiT(cfg).to(dev)
    if cfg.residual:
        model.rstd.copy_(anchor.residual_std(ds, mean, std).to(dev))
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, fused=dev.type == "cuda")
    step, log = 0, []
    last = os.path.join(a.out, "last.pt")
    if a.resume and os.path.exists(last):
        ck = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        for grp in opt.param_groups:   # a checkpoint from a non-fused optimiser must not switch fusing off
            grp["fused"], grp["foreach"] = dev.type == "cuda", None
        step, log, mean, std = ck["step"], ck["log"], ck["mean"], ck["std"]
        print(f"resumed at step {step}")
    mean, std = mean.to(dev), std.to(dev)
    val = None
    if a.val_laps and not a.overfit:
        vi = data.load_split("val", a.index)
        if a.anchor:
            val = anchor.AnchorDataset(vi, vocabs, fixed=True).restrict(a.val_laps, 0)
        else:
            val = data.LapDataset(vi.sample(min(a.val_laps, len(vi)), random_state=0).reset_index(drop=True), vocabs)
    best = min((e["val"] for e in log if "val" in e), default=float("inf"))
    stop = os.path.join(a.out, "STOP")
    if os.path.exists(stop):
        os.remove(stop)
    print(f"{diffusion.n_params(model):,} parameters, {len(ds):,} laps, device {dev}", flush=True)

    bs = min(a.batch, len(ds))
    if dev.type == "cuda":
        dbatches = DeviceBatches(ds, dev, a.seed + step)
        loader_fn = lambda: dbatches.epoch(bs)  # noqa: E731
    else:
        loader = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=True, drop_last=True)
        loader_fn = lambda: iter(loader)  # noqa: E731
    g = torch.Generator().manual_seed(a.seed)
    amp = torch.autocast(dev.type, dtype=torch.bfloat16 if dev.type == "cpu" else torch.float16, enabled=a.amp)
    scaler = torch.amp.GradScaler(enabled=a.amp and dev.type == "cuda")
    ema_params, model_params = list(ema.parameters()), list(model.parameters())
    t0, run = time.time(), []
    while step < a.steps:
        for batch in loader_fn():
            batch = data.drop_conditions(batch, a.p_drop, g, fields=cfg.guided)
            cond = standardise_ref({k: v.to(dev) for k, v in batch.items() if k != "x"}, mean, std)
            x0 = model.target((batch["x"].to(dev) - mean) / std, cond)
            with amp:
                loss = diffusion.diffusion_loss(model, x0, cond)
            for grp in opt.param_groups:
                grp["lr"] = lr_at(step, a.lr, a.warmup, a.steps)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            with torch.no_grad():
                d = min(a.ema, (1 + step) / (10 + step))
                torch._foreach_lerp_(ema_params, model_params, 1 - d)   # one call instead of one per tensor
            run.append(loss.item())
            step += 1
            stopping = os.path.exists(stop)
            if step % a.every == 0 or step == a.steps or stopping:
                entry = {"step": step, "loss": float(np.mean(run)), "lr": opt.param_groups[0]["lr"],
                         "minutes": round((time.time() - t0) / 60, 2)}
                if val is not None:
                    entry["val"] = val_loss(ema, val, mean, std, dev)
                if dev.type == "cuda":
                    entry["gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                log.append(entry)
                run = []
                print(json.dumps(entry), flush=True)
                save(last, model, ema, opt, step, cfg, vocabs, mean.cpu(), std.cpu(), log)
                if val is not None and entry["val"] < best:
                    best = entry["val"]
                    save(os.path.join(a.out, "best.pt"), model, ema, opt, step, cfg, vocabs, mean.cpu(), std.cpu(), log)
            if stopping:
                os.remove(stop)
                print(f"stopped at step {step}, checkpoint saved", flush=True)
                return
            if step >= a.steps:
                break
    print("done")


if __name__ == "__main__":
    main()
