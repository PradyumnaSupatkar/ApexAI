"""CPU checks for diffusion.py and train.py.   .venv\\Scripts\\python test_diffusion.py"""
from __future__ import annotations

import os
import tempfile

import cpu_guard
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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
