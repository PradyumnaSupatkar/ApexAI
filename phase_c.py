"""Phase C, option 1: pace from the teammate network (phase B), shape from the ghost-lap model.

For a case (driver d, teammate m, season Y, session type), the phase B network fitted on seasons
before Y (qualifying network for qualifying, race-pace network for races) predicts the gap g (%)
between d and m at that point of the season (with the new-team penalty for the races d has done in
the new team). The target lap time is T = t(teammate's lap) * exp(g / 100).

  netscale   v2's lap (pointwise median of its samples), its speed trace scaled by one uniform
             factor so that the lap's time is T: the model's shape at the network's pace
  net_mate   control: the teammate's lap with its speed scaled so that its time is T (no model
             shape). netscale and net_mate have the same lap time by construction; they differ
             only in shape, so lap time measures the pace network and the corner metrics and the
             judge measure the shape.

Cases where the network has no estimate (a rookie on either side) get g = 0 (T = the teammate's
time), so netscale is then the shape at car_only's time.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

import diffusion
import history
import metrics
import network as N

ROOT = os.path.dirname(os.path.abspath(__file__))
QUALI_CFG = N.Config(nu=4, tau=0.05, sigma0=0.1, penalty="exp", half_life=4, wet="drop", fuel_era="keep", outliers="keep")
RACE_CFG = N.Config(nu=4, tau=0.1, sigma0=0.1, penalty="exp", half_life=4, wet="keep", fuel_era="keep", outliers="keep")


def lap_time(lap: np.ndarray, L: float) -> float:
    return metrics.profile_time(metrics.phys(lap)["speed"], L)


def scale_speed(lap: np.ndarray, factor: float) -> np.ndarray:
    out = lap.copy()
    out[..., 0] = out[..., 0] * factor
    return out


def to_time(lap: np.ndarray, T: float, L: float) -> np.ndarray:
    """Uniform speed factor so the lap's profile time is T (time scales as 1/speed above 5 km/h)."""
    for _ in range(3):
        lap = scale_speed(lap, lap_time(lap, L) / T)
    return lap


def netscale(samples: np.ndarray, ref: np.ndarray, T: float, L: float) -> tuple[np.ndarray, float]:
    """The model's lap (pointwise median of the samples, its full change to the teammate's lap),
    re-timed to T by one uniform speed factor. Returns the lap and the factor."""
    lap = diffusion.postprocess(np.median(samples, axis=0))
    t0 = lap_time(lap, L)
    return to_time(lap, T, L), t0 / T


class Targets:
    """Network gaps for ghost-lap cases (OpenF1 identifiers), fitted on seasons before Y."""

    def __init__(self):
        self.idmap = pd.read_csv(os.path.join(ROOT, "reports", "id_map_openf1.csv"))
        self.moves = pd.read_csv(os.path.join(N.H, "moves.csv"))
        self.pairs = {"Qualifying": N.load_pairs("quali"), "Race": N.load_pairs("race")}
        self.cfg = {"Qualifying": QUALI_CFG, "Race": RACE_CFG}
        self.fits = {}

    def fit(self, sess: str, Y: int) -> N.Fit:
        if (sess, Y) not in self.fits:
            p = self.pairs[sess]
            self.fits[(sess, Y)] = N.Fit(N.fit_rows(p[p["season"] < Y], self.cfg[sess]), self.cfg[sess])
        return self.fits[(sess, Y)]

    def jolpica(self, drv: str, team: str, Y: int) -> tuple[str, str] | None:
        r = self.idmap[(self.idmap["year"] == Y) & (self.idmap["openf1_driver"] == drv) & (self.idmap["openf1_team"] == team)]
        if r.empty:
            return None
        return r["jolpica_driver"].iloc[0], history.org(r["jolpica_constructor"].iloc[0])

    def k(self, jdrv: str, org: str, Y: int, rnd: int) -> float:
        m = self.moves[(self.moves["driver"] == jdrv) & (self.moves["season"] == Y) & (self.moves["org"] == org)
                       & self.moves["move"]]
        if m.empty:
            return np.inf      # not in a new stint this season: no penalty
        return max(0.0, rnd - float(m["first_round"].iloc[0]))

    def gap(self, drv: str, mate: str, team: str, Y: int, sess: str, rnd: int) -> tuple[float, bool]:
        a, b = self.jolpica(drv, team, Y), self.jolpica(mate, team, Y)
        if a is None or b is None:
            return 0.0, False
        fit = self.fit(sess, Y)
        if a[0] not in fit.last or b[0] not in fit.last:
            return 0.0, False
        cfg = self.cfg[sess]
        fa = N.f_pen(np.array([self.k(a[0], a[1], Y, rnd)]), np.array([False]), cfg)
        fb = N.f_pen(np.array([self.k(b[0], b[1], Y, rnd)]), np.array([False]), cfg)
        sess_pred, _ = fit.predict(a[0], b[0], Y, fa, fb)
        return float(sess_pred[0]), True


def rounds_of(index: pd.DataFrame) -> dict:
    """Round number per (year, circuit) from the order of the weekends in the data."""
    w = index.groupby(["year", "circuit"])["session_key"].min().reset_index().sort_values(["year", "session_key"])
    w["round"] = w.groupby("year").cumcount() + 1
    return {(int(y), c): int(r) for y, c, r in zip(w["year"], w["circuit"], w["round"])}
