"""Phase B: the teammate-network pace model and its rolling backtest.

Observation: the qualifying gap between two teammates in one session, in their common segment
(history.py), gap = 100 * log(t_a / t_b), i.e. percent. The car (and the session's track state)
is the same for both, so it cancels:

    gap[a,b,s] = theta[a,Y] - theta[b,Y] + pi * (f(k_a,s) - f(k_b,s)) + noise

  theta[d,Y]  the driver's pace in season Y (percent; lower is faster), a random walk across
              seasons: theta[d,Y] = theta[d,Y-1] + N(0, tau^2 * gap in years); first season
              N(0, sigma0^2), which anchors the level of each connected component
  pi * f(k)   the new-team penalty: k = races the driver has done in his current stint with this
              team before this one; f(k) = exp(-k / h) (or f = 1 in the stint's first season, or 0)
  noise       Student-t(nu, sigma) or normal; sigma fitted

This is the brief's y[d,s] = car[team,season(,circuit)] + driver[d,season] + penalty + noise
written in teammate differences: y_a - y_b removes the session reference and the car term
exactly, as if car[team,season,circuit] were left free. Drivers are identified only through
teammate pairings and moves, as in the brief.

Fit: MAP by iteratively reweighted least squares (the Student-t likelihood as a scale mixture),
with a Laplace (Gaussian) posterior at the mode for intervals; `gibbs` samples the full posterior
of the same model (used for the final figures). Numpy/scipy only.

Backtest (pre-registered in reports/selection_network.txt): for season Y, fit on seasons < Y
only and predict, for each unit (a driver in a new stint in Y and his teammate, both with
earlier qualifying data, at least MIN_SESSIONS sessions together in Y), the per-session gaps and
their season mean.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import linalg

ROOT = os.path.dirname(os.path.abspath(__file__))
H = os.path.join(ROOT, "data", "history")
PI_SD = 1.0           # prior sd of the penalty (percent)
PEN_BINS = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 5), (6, 9), (10, 19)]   # races into a new stint (figure)
MIN_SESSIONS = 3
OUTLIER_PCT = 5.0     # sessions with |gap| above this are not evaluation targets (history.py flags them)


@dataclass(frozen=True)
class Config:
    nu: float = 5.0            # Student-t degrees of freedom; 0 = normal
    tau: float = 0.1           # random-walk sd per season (percent)
    penalty: str = "exp"       # none | exp | season
    half_life: float = 6.0     # races (for exp: f = exp(-k / half_life); the e-folding scale)
    wet: str = "keep"          # keep | drop  (sessions flagged probably wet)
    fuel_era: str = "keep"     # keep | drop  (2003-2005 single lap on race fuel)
    outliers: str = "keep"     # keep | drop  (|gap| > 5% in fitting)
    sigma0: float = 1.0        # prior sd of a driver's first-season effect (percent): the shrinkage
    experience: float = 0.0    # 0 = none; else an experience curve exp(-career races / experience)
    fit_sd: float = 0.0        # sd of a driver-team-season offset (driver-car fit), 0 = none
    race_weight: float = 0.0   # 0 = qualifying only; else race-pace gaps join the fit as
                               # race_gap = race_weight * (the same driver terms) + race noise

    def tag(self) -> str:
        return (f"nu{self.nu:g}_tau{self.tau:g}_s0{self.sigma0:g}_{self.penalty}"
                + (f"{self.half_life:g}" if self.penalty == "exp" else "")
                + f"_exp{self.experience:g}_fit{self.fit_sd:g}" + (f"_race{self.race_weight:g}" if self.race_weight else "") + f"_wet{self.wet}_fuel{self.fuel_era}_out{self.outliers}")


# ---------------------------------------------------------------- data

def load_pairs(kind: str = "quali") -> pd.DataFrame:
    """Teammate pairs with the stint position k of both drivers and the session flags."""
    st = pd.read_csv(os.path.join(H, "stints.csv"))
    if kind == "quali":
        p = pd.read_csv(os.path.join(H, "quali_pairs.csv"))
        s = pd.read_csv(os.path.join(H, "sessions.csv"))[["season", "round", "probably_wet"]]
        p = p.merge(s, on=["season", "round"], how="left")
        p["probably_wet"] = p["probably_wet"].fillna(False).astype(bool)
    else:
        rp = pd.read_csv(os.path.join(H, "race_pace.csv"))
        rows = []
        for (y, rd, c), g in rp.groupby(["season", "round", "constructor"]):
            g = g.sort_values("driver")
            for i, j in itertools.combinations(range(len(g)), 2):
                a, b = g.iloc[i], g.iloc[j]
                rows.append({"season": y, "round": rd, "constructor": c, "org": a["org"], "driver_a": a["driver"],
                             "driver_b": b["driver"], "gap_pct": 100 * np.log(a["pace"] / b["pace"])})
        p = pd.DataFrame(rows)
        p["outlier"] = p["gap_pct"].abs() > OUTLIER_PCT
        p["probably_wet"] = False
        p["format"] = "race"
    p["round"] = p["round"].astype(int)
    st = st.assign(round=st["round"].astype(int))
    p = p.reset_index(drop=True)
    for side in ("a", "b"):
        k, first_season, career = _stint_position(st, p[f"driver_{side}"], p["season"], p["round"], p["org"])
        p[f"k_{side}"] = k
        p[f"stint_season_{side}"] = first_season
        p[f"career_{side}"] = career
    return p


def _stint_position(st, drivers, seasons, rounds, orgs):
    """Races in the current stint before (season, round), and whether this is the stint's first
    season. Uses the driver's latest race entry at or before that round with the same team."""
    st = st.sort_values(["driver", "season", "round"])
    key = st["season"] * 100 + st["round"]
    st = st.assign(key=key)
    first = st.groupby(["driver", "stint"])["season"].transform("min")
    st = st.assign(stint_first_season=first)
    out_k, out_f = np.zeros(len(drivers)), np.zeros(len(drivers), dtype=bool)
    q = pd.DataFrame({"driver": drivers.values, "key": (seasons * 100 + rounds).values, "org": orgs.values,
                      "i": np.arange(len(drivers))}).sort_values("key")
    m = pd.merge_asof(q, st.sort_values("key")[["driver", "key", "org", "race_in_stint", "stint_first_season", "season",
                                                "career_race", "stint_is_move"]],
                      on="key", by=["driver", "org"], direction="backward", suffixes=("", "_st"))
    m = m.sort_values("i")
    # a session before any race of this stint (rare): first race of the stint, k = 0
    out_k = m["race_in_stint"].fillna(0).to_numpy()
    same = (m["stint_first_season"] == seasons.values)
    # the penalty is for joining a new team: a rookie's first stint is not a move (that is experience)
    is_move = m["stint_is_move"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    out_f = same.astype("boolean").fillna(True).to_numpy(dtype=bool) & is_move
    out_k = np.where(is_move, out_k, np.inf)
    return out_k, out_f, m["career_race"].fillna(0).to_numpy()


def fit_rows(p: pd.DataFrame, cfg: Config, race: pd.DataFrame | None = None) -> pd.DataFrame:
    """Qualifying rows after the setting's filters, plus race-pace rows when race_weight > 0
    (race rows: outliers over 5% dropped, the other filters are qualifying-only)."""
    keep = np.ones(len(p), dtype=bool)
    if cfg.wet == "drop":
        keep &= ~p["probably_wet"].to_numpy()
    if cfg.fuel_era == "drop":
        keep &= ~p["season"].between(2003, 2005).to_numpy()
    if cfg.outliers == "drop":
        keep &= ~p["outlier"].to_numpy()
    q = p[keep].assign(kind="quali")
    if cfg.race_weight > 0 and race is not None:
        q = pd.concat([q, race[~race["outlier"]].assign(kind="race")], ignore_index=True)
    return q


def f_exp(career: np.ndarray, cfg: Config) -> np.ndarray:
    return np.exp(-np.asarray(career, float) / cfg.experience) if cfg.experience > 0 else np.zeros(len(career))


def f_pen(k: np.ndarray, first_season: np.ndarray, cfg: Config) -> np.ndarray:
    if cfg.penalty == "none":
        return np.zeros(len(k))
    if cfg.penalty == "season":
        return first_season.astype(float)
    return np.exp(-np.asarray(k, float) / cfg.half_life)


# ---------------------------------------------------------------- model

class Fit:
    """MAP fit of the network on rows `p` (already filtered), with a Laplace posterior."""

    def __init__(self, p: pd.DataFrame, cfg: Config, iters: int = 30):
        self.cfg = cfg
        ds = pd.concat([p[["driver_a", "season"]].set_axis(["driver", "season"], axis=1),
                        p[["driver_b", "season"]].set_axis(["driver", "season"], axis=1)]).drop_duplicates()
        ds = ds.sort_values(["driver", "season"]).reset_index(drop=True)
        self.ds = ds
        self.col = {(d, int(y)): i for i, (d, y) in enumerate(zip(ds["driver"], ds["season"]))}
        n_th = len(ds)
        one_pen = cfg.penalty not in ("none", "bins")
        self.i_pi = n_th if one_pen else None
        self.i_bins = list(range(n_th, n_th + len(PEN_BINS))) if cfg.penalty == "bins" else []
        n_pen = int(one_pen) + len(self.i_bins)
        self.i_ex = n_th + n_pen if cfg.experience > 0 else None
        n0 = n_th + n_pen + (cfg.experience > 0)
        if cfg.fit_sd > 0:   # driver-team-season offsets
            g = pd.concat([p[["driver_a", "org", "season"]].set_axis(["driver", "org", "season"], axis=1),
                           p[["driver_b", "org", "season"]].set_axis(["driver", "org", "season"], axis=1)]).drop_duplicates()
            self.gcol = {k: n0 + i for i, k in enumerate(zip(g["driver"], g["org"], g["season"].astype(int)))}
        else:
            self.gcol = {}
        n = n0 + len(self.gcol)
        # prior precision: first season N(0, SIGMA0^2), random-walk steps N(0, tau^2 * dyears)
        P = np.zeros((n, n))
        for d, g in ds.groupby("driver", sort=False):
            idx = g.index.to_numpy()
            yrs = g["season"].to_numpy()
            P[idx[0], idx[0]] += 1 / cfg.sigma0 ** 2
            for i, j, dy in zip(idx[:-1], idx[1:], np.diff(yrs)):
                w = 1 / (cfg.tau ** 2 * dy)
                P[i, i] += w; P[j, j] += w; P[i, j] -= w; P[j, i] -= w
        if self.i_pi is not None:
            P[self.i_pi, self.i_pi] = 1 / PI_SD ** 2
        if self.i_ex is not None:
            P[self.i_ex, self.i_ex] = 1 / PI_SD ** 2
        for j in self.i_bins:
            P[j, j] = 1 / PI_SD ** 2
        for j in self.gcol.values():
            P[j, j] = 1 / cfg.fit_sd ** 2
        self.P = P
        ia = np.array([self.col[(d, int(y))] for d, y in zip(p["driver_a"], p["season"])])
        ib = np.array([self.col[(d, int(y))] for d, y in zip(p["driver_b"], p["season"])])
        fa = f_pen(p["k_a"].to_numpy(), p["stint_season_a"].to_numpy(), cfg)
        fb = f_pen(p["k_b"].to_numpy(), p["stint_season_b"].to_numpy(), cfg)
        y = p["gap_pct"].to_numpy(float)
        m = len(y)
        X = np.zeros((m, n))
        X[np.arange(m), ia] += 1
        X[np.arange(m), ib] -= 1
        if self.i_pi is not None:
            X[:, self.i_pi] = fa - fb
        if self.i_ex is not None:
            X[:, self.i_ex] = f_exp(p["career_a"].to_numpy(), cfg) - f_exp(p["career_b"].to_numpy(), cfg)
        for j, (lo, hi) in zip(self.i_bins, PEN_BINS):
            ka, kb = p["k_a"].to_numpy(), p["k_b"].to_numpy()
            X[:, j] = ((ka >= lo) & (ka <= hi)).astype(float) - ((kb >= lo) & (kb <= hi)).astype(float)
        if self.gcol:
            ga = [self.gcol[k] for k in zip(p["driver_a"], p["org"], p["season"].astype(int))]
            gb = [self.gcol[k] for k in zip(p["driver_b"], p["org"], p["season"].astype(int))]
            X[np.arange(m), ga] += 1
            X[np.arange(m), gb] -= 1
        self.X, self.y = X, y
        is_race = (p["kind"] == "race").to_numpy() if "kind" in p else np.zeros(m, dtype=bool)
        if is_race.any():
            X[is_race] *= cfg.race_weight
        w = np.ones(m)
        kinds = [k for k in (~is_race, is_race) if k.any()]
        s2v = np.full(m, max(np.var(y), 1e-4))
        for _ in range(iters):
            A = (X * (w / s2v)[:, None]).T @ X + P
            b = (X * (w / s2v)[:, None]).T @ y
            cf = linalg.cho_factor(A)
            beta = linalg.cho_solve(cf, b)
            r = y - X @ beta
            if cfg.nu > 0:
                w = (cfg.nu + 1) / (cfg.nu + r ** 2 / s2v)
            for k in kinds:     # one noise scale per kind of gap
                s2v[k] = max(float(np.sum(w[k] * r[k] ** 2) / k.sum()), 1e-6)
        s2 = float(s2v[~is_race][0]) if (~is_race).any() else float(s2v[0])
        self.beta, self.s2, self.w = beta, s2, w
        self.is_race, self.s2v = is_race, s2v
        self.cov = linalg.cho_solve(cf, np.eye(n))
        # noise variance of one session's gap (Student-t: nu/(nu-2) sigma^2)
        self.noise_var = s2 * (cfg.nu / (cfg.nu - 2) if cfg.nu > 2 else (3.0 if cfg.nu > 0 else 1.0))
        self.last = ds.groupby("driver")["season"].max().to_dict()

    def gibbs(self, n_iter: int = 3000, burn: int = 500, seed: int = 0) -> np.ndarray:
        """Posterior draws of the coefficients for the same model, with sigma (per kind of gap) and,
        for Student-t, the latent per-observation precisions sampled too (scale mixture). Priors
        on sigma^2: Jeffreys. Returns [n_iter - burn, n_coef]."""
        rng = np.random.default_rng(seed)
        X, y, P, nu = self.X, self.y, self.P, self.cfg.nu
        m = len(y)
        kinds = [k for k in (~self.is_race, self.is_race) if k.any()]
        lam = np.ones(m)
        s2v = self.s2v.copy()
        beta = self.beta.copy()
        out = []
        for it in range(n_iter):
            prec = lam / s2v
            A = (X * prec[:, None]).T @ X + P
            L = linalg.cholesky(A, lower=True)
            mean = linalg.cho_solve((L, True), (X * prec[:, None]).T @ y)
            beta = mean + linalg.solve_triangular(L.T, rng.standard_normal(len(mean)), lower=False)
            r = y - X @ beta
            if nu > 0:
                lam = rng.gamma((nu + 1) / 2, 2 / (nu + r ** 2 / s2v))
            for k in kinds:
                s2v[k] = float(np.sum(lam[k] * r[k] ** 2)) / (2 * rng.gamma(k.sum() / 2))
            if it >= burn:
                out.append(beta.copy())
        return np.array(out)

    @property
    def pi(self) -> tuple[float, float]:
        if self.i_pi is None:
            return 0.0, 0.0
        return float(self.beta[self.i_pi]), float(np.sqrt(self.cov[self.i_pi, self.i_pi]))

    def predict(self, a: str, b: str, Y: int, fa: np.ndarray, fb: np.ndarray, ea=None, eb=None):
        """Per-session gap predictions for a vs b in season Y (both must be known), the season-mean
        prediction's sd from parameters and drift (without session noise)."""
        ia, ib = self.col[(a, self.last[a])], self.col[(b, self.last[b])]
        v = np.zeros(len(self.beta))
        v[ia] += 1; v[ib] -= 1
        d = float(v @ self.beta)
        pi = self.beta[self.i_pi] if self.i_pi is not None else 0.0
        sess = d + pi * (fa - fb)
        if self.i_pi is not None:
            v[self.i_pi] = float(np.mean(fa - fb))
        if self.i_ex is not None and ea is not None:
            ex = f_exp(ea, self.cfg) - f_exp(eb, self.cfg)
            sess = sess + self.beta[self.i_ex] * ex
            v[self.i_ex] = float(np.mean(ex))
        var = (float(v @ self.cov @ v) + self.cfg.tau ** 2 * ((Y - self.last[a]) + (Y - self.last[b]))
               + 2 * self.cfg.fit_sd ** 2)   # the new season's driver-car offsets of both drivers
        return sess, var


# ---------------------------------------------------------------- backtest

def units(p: pd.DataFrame, Y: int) -> list[dict]:
    """Evaluation units in season Y: a driver in a stint that starts in Y (a move) and a teammate,
    both with qualifying pairs before Y, at least MIN_SESSIONS sessions together in Y."""
    py = p[p["season"] == Y]
    before = p[p["season"] < Y]
    known = set(before["driver_a"]) | set(before["driver_b"])
    out = []
    for side, other in (("a", "b"), ("b", "a")):
        mv = py[py[f"stint_season_{side}"] & (py[f"k_{side}"] >= 0)]
        for (m_drv, mate), g in mv.groupby([f"driver_{side}", f"driver_{other}"]):
            # a move: the stint started this season, after an earlier F1 race (k counts from the stint start)
            if not _is_move(m_drv, Y, g["org"].iloc[0]):
                continue
            if m_drv not in known or mate not in known:
                continue
            sign = 1.0 if side == "a" else -1.0
            out.append({"mover": m_drv, "mate": mate, "season": Y, "org": g["org"].iloc[0], "rows": g.index.to_numpy(),
                        "sign": sign})
    # one unit per (mover, mate); merge if both directions came up (both new to the team)
    seen, res = set(), []
    for u in out:
        key = frozenset((u["mover"], u["mate"]))   # both new to the team: one unit, not two mirror images
        if key in seen:
            continue
        seen.add(key)
        res.append(u)
    return res


_MOVES = None


def _is_move(driver: str, Y: int, org: str) -> bool:
    global _MOVES
    if _MOVES is None:
        mv = pd.read_csv(os.path.join(H, "moves.csv"))
        _MOVES = set(zip(mv.loc[mv["move"], "driver"], mv.loc[mv["move"], "season"], mv.loc[mv["move"], "org"]))
    return (driver, Y, org) in _MOVES


def unit_target(p: pd.DataFrame, u: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Actual per-session gaps (mover minus mate, percent) of a unit, without outlier sessions,
    and the penalty inputs of both drivers."""
    g = p.loc[u["rows"]]
    g = g[~g["outlier"]]
    s = u["sign"]
    gap = s * g["gap_pct"].to_numpy()
    A, B = ("a", "b") if s > 0 else ("b", "a")
    return (gap, g[f"k_{A}"].to_numpy(), g[f"stint_season_{A}"].to_numpy(), g[f"k_{B}"].to_numpy(),
            g[f"stint_season_{B}"].to_numpy(), g[f"career_{A}"].to_numpy(), g[f"career_{B}"].to_numpy())


def chain(p: pd.DataFrame, a: str, b: str, Y: int) -> float:
    """One-step chain: a's mean gap to his teammates in his last season with data, minus b's."""
    def last_gap(d):
        q = p[(p["season"] < Y) & ((p["driver_a"] == d) | (p["driver_b"] == d)) & ~p["outlier"]]
        if q.empty:
            return 0.0
        q = q[q["season"] == q["season"].max()]
        return float(np.where(q["driver_a"] == d, q["gap_pct"], -q["gap_pct"]).mean())
    return last_gap(a) - last_gap(b)


def backtest_season(args) -> list[dict]:
    p, cfg, Y, race = args if len(args) == 4 else (*args, None)
    train = fit_rows(p[p["season"] < Y], cfg, race[race["season"] < Y] if race is not None else None)
    us = units(p, Y)
    if not us:
        return []
    fit = Fit(train, cfg)
    nopen = Fit(train, Config(**{**asdict(cfg), "penalty": "none"})) if cfg.penalty != "none" else fit
    rows = []
    for u in us:
        gap, km, kf, mm, mf, cm, cmate = unit_target(p, u)
        if len(gap) < MIN_SESSIONS or u["mover"] not in fit.last or u["mate"] not in fit.last:
            continue
        fa, fb = f_pen(km, kf, cfg), f_pen(mm, mf, cfg)
        sess, var = fit.predict(u["mover"], u["mate"], Y, fa, fb, cm, cmate)
        sess0, var0 = nopen.predict(u["mover"], u["mate"], Y, np.zeros(len(gap)), np.zeros(len(gap)), cm, cmate)
        n = len(gap)
        sd = np.sqrt(var + fit.noise_var / n)
        rows.append({"season": Y, "mover": u["mover"], "mate": u["mate"], "org": u["org"], "n": n,
                     "actual": gap.mean(), "network": sess.mean(), "network_sd": sd,
                     "no_penalty": sess0.mean(), "chain": chain(p, u["mover"], u["mate"], Y), "zero": 0.0,
                     "sess_err_network": np.abs(sess - gap).mean(), "sess_err_zero": np.abs(gap).mean(),
                     "sess_err_no_penalty": np.abs(sess0 - gap).mean(),
                     "sess_err_chain": np.abs(chain(p, u["mover"], u["mate"], Y) - gap).mean(),
                     "pi": fit.pi[0], "pi_sd": fit.pi[1], "sigma": np.sqrt(fit.s2)})
    return rows


def backtest(p: pd.DataFrame, cfg: Config, years, pool=None, race: pd.DataFrame | None = None) -> pd.DataFrame:
    jobs = [(p, cfg, Y, race) for Y in years]
    res = pool.map(backtest_season, jobs) if pool else list(map(backtest_season, jobs))
    return pd.DataFrame([r for rs in res for r in rs])


def boot_paired(d: np.ndarray, n: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def word(lo: float, hi: float, base: str) -> str:
    return f"beats {base}" if hi < 0 else (f"loses to {base}" if lo > 0 else f"matches {base}")


def summarise(r: pd.DataFrame, title: str) -> str:
    out = [f"{title}\n", f"units {len(r)}, seasons {r['season'].min()}-{r['season'].max()}, sessions {int(r['n'].sum())}\n"]
    err = {m: (r[m] - r["actual"]).abs() for m in ("network", "zero", "chain", "no_penalty")}
    out.append("MAE of the season-mean gap per unit (percent): " +
               ", ".join(f"{m} {e.mean():.3f}" for m, e in err.items()) + "\n")
    out.append("per-session MAE (percent): " + ", ".join(
        f"{m} {np.average(r[f'sess_err_{m}'], weights=r['n']):.3f}" for m in ("network", "zero", "chain", "no_penalty")) + "\n")
    for base in ("zero", "chain", "no_penalty"):
        d = (err["network"] - err[base]).to_numpy()
        m, lo, hi = boot_paired(d)
        out.append(f"network minus {base}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}], network closer in "
                   f"{(d < 0).mean():.0%} of units -> {word(lo, hi, base)}\n")
    z = np.abs(r["actual"] - r["network"]) / r["network_sd"]
    out.append(f"coverage of the 80% prediction intervals: {(z <= 1.2816).mean():.0%}\n")
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="quali", choices=["quali", "race"])
    ap.add_argument("--years", nargs=2, type=int, default=[1997, 2009])
    ap.add_argument("--config", default="{}", help="JSON of Config fields")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    p = load_pairs(a.kind)
    cfg = Config(**json.loads(a.config))
    race = load_pairs("race") if cfg.race_weight > 0 else None
    r = backtest(p, cfg, range(a.years[0], a.years[1] + 1), race=race)
    print(cfg.tag())
    print(summarise(r, f"{a.kind} backtest {a.years}"))
    if a.out:
        r.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
