"""CPU checks for diffusion.py and train.py.   .venv\\Scripts\\python test_diffusion.py"""
from __future__ import annotations

import os
import tempfile

import cpu_guard
import numpy as np
import torch

import data
import diffusion
import train


def vocab_sizes():
    return {f: len(v) for f, v in data.load_vocabs().items()}


def fake_cond(n, sizes, seed=0):
    g = torch.Generator().manual_seed(seed)
    c = {f: torch.randint(0, sizes[f], (n,), generator=g) for f in data.COND_FIELDS}
    c["tyre_age"], c["tyre_known"] = torch.rand(n, generator=g), torch.rand(n, generator=g) > 0.3
    return c


def test_default_size_fits_the_plan():
    m = diffusion.LapDiT(diffusion.Config(vocab_sizes=vocab_sizes()))
    n = diffusion.n_params(m)
    assert 5e6 <= n <= 20e6, n
    print(f"    default model: {n / 1e6:.1f}M parameters")


def test_forward_loss_and_sampler_shapes():
    s = vocab_sizes()
    m = diffusion.LapDiT(diffusion.Config(width=64, depth=2, heads=2, vocab_sizes=s))
    c = fake_cond(3, s)
    x = torch.randn(3, 256, len(data.CHANNELS))
    assert m(x, torch.rand(3), c).shape == x.shape
    loss = diffusion.diffusion_loss(m, x, c)
    loss.backward()
    assert torch.isfinite(loss)
    out = diffusion.sample(m, c, steps=4, guidance=2.0, generator=torch.Generator().manual_seed(0))
    assert out.shape == x.shape and torch.isfinite(out).all()


def test_conditions_change_the_output_after_init_zero():
    """adaLN-Zero starts as identity; after one optimiser step the label embeddings must matter."""
    s = vocab_sizes()
    torch.manual_seed(0)
    m = diffusion.LapDiT(diffusion.Config(width=64, depth=2, heads=2, vocab_sizes=s))
    opt = torch.optim.Adam(m.parameters(), 1e-2)
    x, c = torch.randn(8, 256, 7), fake_cond(8, s)
    for _ in range(5):
        opt.zero_grad()
        diffusion.diffusion_loss(m, x, c).backward()
        opt.step()
    t = torch.full((8,), 0.5)
    a = m(x, t, c)
    c2 = dict(c)
    c2["driver"] = (c["driver"] + 1) % s["driver"]
    assert (a - m(x, t, c2)).abs().mean() > 1e-6


def test_cuda_is_refused_without_the_flag():
    assert not cpu_guard.WANTS_CUDA
    try:
        cpu_guard.device("cuda")
        raise AssertionError("cuda should be refused")
    except SystemExit as e:
        assert "refused" in str(e)
    assert not torch.cuda.is_available()  # GPU hidden from this process


def test_checkpoint_roundtrip():
    s = vocab_sizes()
    cfg = diffusion.Config(width=64, depth=2, heads=2, vocab_sizes=s)
    m = diffusion.LapDiT(cfg)
    opt = torch.optim.AdamW(m.parameters())
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "last.pt")
        train.save(p, m, m, opt, 7, cfg, data.load_vocabs(), torch.zeros(7), torch.ones(7), [])
        m2, v, mean, std, ck = train.load(p)
        assert ck["step"] == 7 and v["driver"].itos == data.load_vocabs()["driver"].itos
        x, c, t = torch.randn(2, 256, 7), fake_cond(2, s), torch.rand(2)
        assert torch.allclose(m(x, t, c), m2(x, t, c))


def test_postprocess_snaps_to_valid_values():
    import numpy as np
    lap = np.random.default_rng(0).normal(0.5, 0.4, (2, 256, 7)).astype(np.float32)
    out = diffusion.postprocess(lap)
    gi = data.CHANNELS.index("gear")
    g = out[..., gi] * 8
    assert np.allclose(g, np.round(g)) and g.min() >= 1 and g.max() <= 8
    assert set(np.unique(out[..., data.CHANNELS.index("drs")])) <= {0.0, 1.0}
    for c in ("throttle", "brake"):
        v = out[..., data.CHANNELS.index(c)]
        assert v.min() >= 0 and v.max() <= 1
    li = data.CHANNELS.index("lateral")
    assert np.array_equal(out[..., li], lap[..., li])


def anchor_cond(n, sizes, seed=0):
    c = fake_cond(n, sizes, seed)
    g = torch.Generator().manual_seed(seed + 1)
    c["ref"] = torch.randn(n, 256, 7, generator=g)
    c["ref_driver"] = torch.randint(1, sizes["driver"], (n,), generator=g)
    return c


def test_reference_candidates_are_teammates_in_the_same_session():
    import anchor
    idx = data.load_split("train")
    idx = idx[idx["tag"].isin(sorted(set(idx["tag"]))[:3])].reset_index(drop=True)
    cands = anchor.reference_candidates(idx)
    n_with = 0
    for i, c in enumerate(cands):
        for j in c:
            assert idx.loc[j, "tag"] == idx.loc[i, "tag"] and idx.loc[j, "team_season"] == idx.loc[i, "team_season"]
            assert idx.loc[j, "driver"] != idx.loc[i, "driver"]
        if len(c):
            n_with += 1
            # the nearest lap numbers among that teammate group
            others = idx[(idx["tag"] == idx.loc[i, "tag"]) & (idx["team_season"] == idx.loc[i, "team_season"])
                         & (idx["driver"] != idx.loc[i, "driver"])]
            best = np.sort(np.abs(others["lap_number"] - idx.loc[i, "lap_number"]).to_numpy())[:len(c)]
            got = np.sort(np.abs(idx.loc[c, "lap_number"] - idx.loc[i, "lap_number"]).to_numpy())
            assert np.array_equal(best, got)
    assert n_with > 0.8 * len(idx), (n_with, len(idx))


def test_anchor_model_shapes_residual_and_driver_only_guidance():
    s = vocab_sizes()
    cfg = diffusion.Config(width=64, depth=2, heads=2, vocab_sizes=s, anchor=True, residual=True, guided=["driver"])
    m = diffusion.LapDiT(cfg)
    m.rstd.fill_(0.5)
    c = anchor_cond(3, s)
    x = torch.randn(3, 256, 7)
    assert m(x, torch.rand(3), c).shape == x.shape
    tgt = m.target(x, c)
    assert torch.allclose(m.decode(tgt, c, torch.zeros(7), torch.ones(7)), x, atol=1e-5)   # round trip
    diffusion.diffusion_loss(m, tgt, c).backward()
    u = diffusion.uncond_like(c, cfg.guided)
    assert (u["driver"] == 0).all() and torch.equal(u["team_season"], c["team_season"])
    assert torch.equal(u["ref"], c["ref"]) and torch.equal(u["tyre_known"], c["tyre_known"])
    out = diffusion.sample(m, c, steps=3, guidance=2.0, generator=torch.Generator().manual_seed(0))
    assert out.shape == x.shape and torch.isfinite(out).all()
    b = data.drop_conditions({**c, "x": x}, 1.0, fields=["driver"])
    assert (b["driver"] == 0).all() and torch.equal(b["circuit"], c["circuit"]) and torch.equal(b["tyre_known"], c["tyre_known"])


def test_device_batches_match_the_datasets():
    import anchor
    idx = data.load_split("train")
    idx = idx[idx["tag"].isin(sorted(set(idx["tag"]))[:2])].reset_index(drop=True)
    v = data.load_vocabs()
    ads = anchor.AnchorDataset(idx, v)
    db = train.DeviceBatches(ads, torch.device("cpu"))
    b = next(db.epoch(16))
    assert b["x"].shape == (16, 256, 7) and b["ref"].shape == (16, 256, 7)
    # every reference is a teammate's lap from the same session
    for k in range(16):
        xi = b["x"][k]
        i = next(int(i) for i in ads.keep if torch.equal(ads.base.x[int(i)].float(), xi))
        js = [int(j) for j in ads.cands[i]]
        assert any(torch.equal(ads.base.x[j].float(), b["ref"][k]) for j in js)
        assert b["ref_driver"][k] != b["driver"][k]
    db1 = train.DeviceBatches(data.LapDataset(idx, v), torch.device("cpu"))
    n = sum(len(x["x"]) for x in db1.epoch(32))
    assert n == (len(idx) // 32) * 32


def test_wide_references_and_metadata():
    import anchor
    idx = data.load_split("train")
    idx = idx[idx["tag"].isin([t for t in sorted(set(idx["tag"])) if t.endswith("Race")][:2])].reset_index(drop=True)
    v = data.load_vocabs()
    ads = anchor.AnchorDataset(idx, v, wide=1.0)
    db = train.DeviceBatches(ads, torch.device("cpu"))
    lap = torch.from_numpy(ads.meta["lap"])
    far = 0
    for b in [next(db.epoch(256)) for _ in range(3)]:
        m = b["ref_meta"]
        assert m.shape == (256, 5) and torch.isfinite(m).all()
        lt, lr = m[:, 0] * anchor.LAP_SCALE, m[:, 1] * anchor.LAP_SCALE
        assert torch.allclose(m[:, 2] * anchor.GAP_SCALE, lt - lr, atol=1e-3)
        assert set(lt.round().long().tolist()) <= set(lap.round().long().tolist())
        far += int(((lt - lr).abs() > 10).sum())
    assert far > 50, far          # wide draws reach references from other phases of the race
    narrow = train.DeviceBatches(anchor.AnchorDataset(idx, v, wide=0.0), torch.device("cpu"))
    b = next(narrow.epoch(256))
    gap = (b["ref_meta"][:, 2] * anchor.GAP_SCALE).abs()
    assert gap.median() <= 3, gap.median()      # near in the typical case (the teammate may have no lap nearby)


def test_ref_meta_model():
    s = vocab_sizes()
    cfg = diffusion.Config(width=64, depth=2, heads=2, vocab_sizes=s, anchor=True, residual=True, guided=["driver"],
                           ref_meta=True)
    m = diffusion.LapDiT(cfg)
    c = anchor_cond(4, s)
    c["ref_meta"], c["ref_compound"] = torch.rand(4, 5), torch.randint(0, s["compound"], (4,))
    x = torch.randn(4, 256, 7)
    diffusion.diffusion_loss(m, x, c).backward()
    assert m.meta[0].weight.grad is not None
    u = diffusion.uncond_like(c, cfg.guided)
    assert torch.equal(u["ref_meta"], c["ref_meta"]) and torch.equal(u["ref_compound"], c["ref_compound"])


def test_v1_checkpoint_still_loads():
    p = os.path.join(train.ROOT, "checkpoints", "dit", "best.pt")
    if os.path.exists(p):
        m, v, mean, std, ck = train.load(p)
        assert not m.cfg.anchor and m.cfg.guided is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
