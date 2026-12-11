"""Conditional diffusion transformer over lap sequences [256, C].

- The lap is cut into patches of PATCH points (64 tokens of PATCH * C values).
- Conditions (driver, team-season, circuit, compound, session, tyre age) and the diffusion
  time are embedded and summed into one vector that modulates every block (adaLN-Zero, as
  in DiT, Peebles & Xie 2023).
- v-prediction with a cosine noise schedule in continuous time; DDIM sampling.
- Classifier-free guidance (Ho & Salimans 2022): labels are dropped to UNK during training
  (data.drop_conditions); at sampling v = v_uncond + w * (v_cond - v_uncond).

The default size (width 320, depth 8) has about 15M parameters, which fits a 4 GB GPU for
training with batch 64 in mixed precision.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

import data


META_DIM = 5   # anchor.ref_meta: target lap no., reference lap no., their gap, reference tyre age, age known


@dataclass
class Config:
    channels: int = len(data.CHANNELS)
    length: int = 256
    patch: int = 4
    width: int = 320
    depth: int = 8
    heads: int = 5
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    vocab_sizes: dict | None = None   # field -> vocabulary size
    anchor: bool = False              # session anchor: a teammate reference lap as extra input (anchor.py)
    residual: bool = False            # anchor only: predict (lap - reference) / residual std
    guided: list | None = None        # condition fields dropped for guidance; None = all (v1)
    ref_meta: bool = False            # anchor: the reference's metadata (lap numbers, tyre age, compound) as inputs


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of continuous t in [0, 1]."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = (t[:, None] * 1000) * freqs[None]
    return torch.cat([a.cos(), a.sin()], 1)


def modulate(x, shift, scale):
    return x * (1 + scale[:, None]) + shift[:, None]


class Block(nn.Module):
    def __init__(self, w, heads, mlp_ratio, dropout):
        super().__init__()
        self.n1 = nn.LayerNorm(w, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(w, 3 * w)
        self.proj = nn.Linear(w, w)
        self.n2 = nn.LayerNorm(w, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(w, int(w * mlp_ratio)), nn.GELU(approximate="tanh"),
                                 nn.Linear(int(w * mlp_ratio), w))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(w, 6 * w))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)
        self.heads, self.dropout = heads, dropout

    def forward(self, x, c):
        s1, g1, a1, s2, g2, a2 = self.ada(c).chunk(6, 1)
        B, T, W = x.shape
        q, k, v = self.qkv(modulate(self.n1(x), s1, g1)).view(B, T, 3, self.heads, W // self.heads).permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        x = x + a1[:, None] * self.proj(h.transpose(1, 2).reshape(B, T, W))
        x = x + a2[:, None] * self.mlp(modulate(self.n2(x), s2, g2))
        return x


class LapDiT(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        w, p, C = cfg.width, cfg.patch, cfg.channels
        self.tokens = cfg.length // p
        self.inp = nn.Linear(p * C * (2 if cfg.anchor else 1), w)
        if cfg.anchor:
            self.ref_emb = nn.Embedding(cfg.vocab_sizes["driver"], w)   # who drove the reference lap
        if cfg.ref_meta:   # where the target and the reference sit in the session, and the reference's tyres
            self.meta = nn.Sequential(nn.Linear(META_DIM, w), nn.SiLU(), nn.Linear(w, w))
            self.ref_compound = nn.Embedding(cfg.vocab_sizes["compound"], w)
        if cfg.residual:
            self.register_buffer("rstd", torch.ones(C))
        self.pos = nn.Parameter(torch.randn(1, self.tokens, w) * 0.02)
        self.t_mlp = nn.Sequential(nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w))
        self.emb = nn.ModuleDict({f: nn.Embedding(n, w) for f, n in cfg.vocab_sizes.items()})
        self.tyre = nn.Sequential(nn.Linear(1, w), nn.SiLU(), nn.Linear(w, w))
        self.tyre_null = nn.Parameter(torch.zeros(w))
        self.blocks = nn.ModuleList([Block(w, cfg.heads, cfg.mlp_ratio, cfg.dropout) for _ in range(cfg.depth)])
        self.out_norm = nn.LayerNorm(w, elementwise_affine=False, eps=1e-6)
        self.out_ada = nn.Sequential(nn.SiLU(), nn.Linear(w, 2 * w))
        self.out = nn.Linear(w, p * C)
        for m in (self.out_ada[1], self.out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def cond_vector(self, t, cond):
        c = self.t_mlp(timestep_embedding(t, self.cfg.width))
        for f in self.emb:
            c = c + self.emb[f](cond[f])
        if self.cfg.anchor:
            c = c + self.ref_emb(cond["ref_driver"])
        if self.cfg.ref_meta:
            c = c + self.meta(cond["ref_meta"].float()) + self.ref_compound(cond["ref_compound"])
        tyre = self.tyre(cond["tyre_age"][:, None].float())
        return c + torch.where(cond["tyre_known"][:, None], tyre, self.tyre_null.expand_as(tyre))

    def forward(self, x, t, cond):
        """x [B, L, C] noisy lap, t [B] in [0, 1] -> v prediction [B, L, C]."""
        if self.cfg.anchor:
            x = torch.cat([x, cond["ref"].to(x.dtype)], -1)   # reference lap (standardised) as extra channels
        B, L, C = x.shape
        p = self.cfg.patch
        h = self.inp(x.reshape(B, L // p, p * C)) + self.pos
        c = self.cond_vector(t, cond)
        for blk in self.blocks:
            h = blk(h, c)
        sh, sc = self.out_ada(c).chunk(2, 1)
        return self.out(modulate(self.out_norm(h), sh, sc)).reshape(B, L, self.cfg.channels)

    def target(self, x_std: torch.Tensor, cond: dict) -> torch.Tensor:
        """What the diffusion models, from a standardised lap: the lap, or (anchor + residual) the
        scaled difference from the standardised reference."""
        return (x_std - cond["ref"]) / self.rstd if self.cfg.residual else x_std

    def decode(self, x: torch.Tensor, cond: dict, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        """Model output (as from `sample`) -> lap in data units."""
        if self.cfg.residual:
            x = x * self.rstd + cond["ref"]
        return x * std + mean


# ---------------------------------------------------------------- noise schedule (continuous, cosine)

def alpha_sigma(t: torch.Tensor):
    """Cosine schedule: alpha = cos(pi/2 * t'), sigma = sin(pi/2 * t'), t' kept away from 1."""
    ang = (t.clamp(0, 1) * 0.998 + 0.001) * math.pi / 2
    return ang.cos(), ang.sin()


def diffusion_loss(model: LapDiT, x0: torch.Tensor, cond: dict) -> torch.Tensor:
    t = torch.rand(x0.shape[0], device=x0.device)
    a, s = alpha_sigma(t)
    noise = torch.randn_like(x0)
    xt = a[:, None, None] * x0 + s[:, None, None] * noise
    v_target = a[:, None, None] * noise - s[:, None, None] * x0
    return F.mse_loss(model(xt, t, cond), v_target)


def uncond_like(cond: dict, fields: list | None = None) -> dict:
    """The condition batch with the guided fields set to UNK ("tyre" = tyre age unknown); everything
    else (including an anchor reference) is kept. fields None = all labels and tyre age (v1)."""
    fields = list(data.COND_FIELDS) + ["tyre"] if fields is None else fields
    out = dict(cond)
    for f in fields:
        if f == "tyre":
            out["tyre_known"] = torch.zeros_like(cond["tyre_known"])
        else:
            out[f] = torch.zeros_like(cond[f])
    return out


@torch.no_grad()
def sample(model: LapDiT, cond: dict, steps: int = 50, guidance: float = 1.0, generator=None) -> torch.Tensor:
    """DDIM (eta = 0) from noise to a lap in the model's (standardised) space. guidance 1 = plain
    conditional; > 1 strengthens the conditions (classifier-free guidance)."""
    model.eval()
    n = cond["driver"].shape[0]
    dev = next(model.parameters()).device
    x = torch.randn(n, model.cfg.length, model.cfg.channels, generator=generator, device=dev)
    ts = torch.linspace(1, 0, steps + 1, device=dev)
    unc = uncond_like(cond, model.cfg.guided) if guidance != 1.0 else None
    for i in range(steps):
        t, t_next = ts[i].expand(n), ts[i + 1].expand(n)
        v = model(x, t, cond)
        if unc is not None:
            vu = model(x, t, unc)
            v = vu + guidance * (v - vu)
        a, s = alpha_sigma(t)
        x0 = a[:, None, None] * x - s[:, None, None] * v
        eps = s[:, None, None] * x + a[:, None, None] * v
        a2, s2 = alpha_sigma(t_next)
        x = a2[:, None, None] * x0 + s2[:, None, None] * eps
    model.train()
    return x0


def config_dict(cfg: Config) -> dict:
    return asdict(cfg)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def postprocess(lap):
    """Snap a sampled lap (normalised data/clean form, numpy [..., 256, 7]) to valid values:
    integer gear 1-8, DRS 0/1, pedals in [0, 1], speed and rpm non-negative. The lateral
    offset and the continuous channels are otherwise untouched."""
    import numpy as np
    out = np.array(lap, dtype=np.float32, copy=True)
    i = {c: k for k, c in enumerate(data.CHANNELS)}
    out[..., i["gear"]] = np.clip(np.round(out[..., i["gear"]] * 8), 1, 8) / 8
    out[..., i["drs"]] = (out[..., i["drs"]] > 0.5).astype(np.float32)
    for c in ("throttle", "brake"):
        out[..., i[c]] = np.clip(out[..., i[c]], 0, 1)
    for c in ("speed", "rpm"):
        out[..., i[c]] = np.clip(out[..., i[c]], 0, None)
    return out
