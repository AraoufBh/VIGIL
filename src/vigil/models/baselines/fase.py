"""B9: forecasting-aided state estimation (FASE) with a normalized innovation test.

The AC WLS estimates of the W past steps are extrapolated with Holt's linear smoothing
(angles relative to the slack and magnitudes), and the current telemetry is compared with
the measurements of the forecast state. Each innovation is normalized by its standard
deviation on clean training steps. Without a trend term (a = 1, b = 0) the forecast is
the last estimate, which is the persistence forecast.

WLS estimates of the clean year are computed once per system and cached; history steps
whose telemetry differs from the clean telemetry (persistent attack episodes) are
re-estimated on the fly.
"""

from __future__ import annotations

import numpy as np

from vigil.data.measurements import GridModel, measure, noise_sigma
from vigil.models.baselines.bdd import WLSEstimator
from vigil.models.common import Detector, FitContext, ScoreInput, history
from vigil.models.vigil import aggregate
from vigil.utils import data_dir


def wls_states(grid: GridModel, z: np.ndarray, ok: np.ndarray, dcfg: dict, slack_angle: float,
               name: str) -> np.ndarray:
    """Cached WLS voltage estimates of every step of the year (NaN where not converged)."""
    path = data_dir() / f"{name}_wls_states.npy"
    if path.exists():
        return np.load(path)
    est = WLSEstimator(grid)
    out = np.full((len(z), grid.n), np.nan + 0j, dtype=np.complex128)
    v0 = np.full(grid.n, np.exp(1j * slack_angle), dtype=np.complex128)
    for t in range(len(z)):
        if not ok[t]:
            continue
        zt = z[t].astype(np.float64)
        sig = noise_sigma(zt[None, :], grid.ch_type, dcfg["noise_rel"], dcfg["noise_floor_pq"],
                          dcfg["noise_vm"])[0]
        v0, _, _ = est.estimate(zt, sig, None, v0)
        out[t] = v0
    np.save(path, out)
    return out


def holt(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """One-step forecast with Holt's linear method along axis 1 of x, shape (N, W, n)."""
    level = x[:, 0]
    trend = np.zeros_like(level)
    for k in range(1, x.shape[1]):
        prev = level
        level = a * x[:, k] + (1.0 - a) * (level + trend)
        trend = b * (level - prev) + (1.0 - b) * trend
    return level + trend


class FASEDetector(Detector):
    name = "FASE"

    def __init__(self, cfg: dict, hp: dict | None = None):
        self.cfg = cfg
        self.hp = {"a": 0.8, "b": 0.2, "aggregate": "mean", **(hp or {})}

    def fit(self, ctx: FitContext) -> dict:
        self.grid, self.window = ctx.grid, ctx.window
        self.dcfg = self.cfg["data"]
        self.est = WLSEstimator(ctx.grid)
        self.clean_z = ctx.z
        self.states = wls_states(ctx.grid, ctx.z, np.isfinite(ctx.z).all(axis=1), self.dcfg,
                                 ctx.slack_angle, ctx.grid.name)
        rng = np.random.default_rng(ctx.seed)
        idx = np.sort(rng.choice(ctx.splits["train"], min(4000, len(ctx.splits["train"])), replace=False))
        innov = ctx.z[idx].astype(np.float64) - self._forecast_meas(idx, self.states)
        self.scale = np.maximum(innov.std(axis=0), 1e-6)
        return {"train_seconds": 0.0}

    def __getstate__(self) -> dict:
        """Do not pickle the cached estimates and the telemetry; they are reloaded lazily."""
        state = dict(self.__dict__)
        state.pop("states", None)
        state.pop("clean_z", None)
        return state

    def _ensure_cache(self) -> None:
        if getattr(self, "states", None) is None:
            from vigil.data.measurements import load_telemetry
            self.states = np.load(data_dir() / f"{self.grid.name}_wls_states.npy")
            self.clean_z = load_telemetry(self.grid.name).z

    def _forecast_meas(self, idx: np.ndarray, states: np.ndarray) -> np.ndarray:
        hist = history(states, idx, self.window)
        rel = np.angle(hist) - np.angle(hist[:, :, [self.grid.slack]])
        th = holt(np.unwrap(rel, axis=1), self.hp["a"], self.hp["b"])
        vm = holt(np.abs(hist), self.hp["a"], self.hp["b"])
        return measure(self.grid, vm * np.exp(1j * th))

    def _states_for(self, zsrc: np.ndarray, steps: np.ndarray) -> np.ndarray:
        """Clean cached estimates, replaced by fresh estimates where zsrc differs."""
        states = self.states
        changed = [t for t in steps if not np.array_equal(zsrc[t], self.clean_z[t])]
        if not changed:
            return states
        states = states.copy()
        for t in sorted(changed):
            zt = zsrc[t].astype(np.float64)
            sig = noise_sigma(zt[None, :], self.grid.ch_type, self.dcfg["noise_rel"],
                              self.dcfg["noise_floor_pq"], self.dcfg["noise_vm"])[0]
            states[t], _, _ = self.est.estimate(zt, sig, None, states[t])
        return states

    def score(self, inp: ScoreInput) -> tuple[np.ndarray, np.ndarray]:
        self._ensure_cache()
        steps = np.unique((inp.idx[:, None] + np.arange(-self.window, 0)[None, :]).reshape(-1))
        states = self._states_for(inp.zsrc, steps)
        bus = np.zeros((len(inp.idx), self.grid.n))
        glob = np.zeros(len(inp.idx))
        onehot = np.zeros((self.grid.n_channels, self.grid.n))
        onehot[np.arange(self.grid.n_channels), self.grid.ch_bus] = 1.0
        cnt = onehot.sum(axis=0)
        for s in range(0, len(inp.idx), 1024):
            sl = slice(s, s + 1024)
            r2 = ((inp.zc[sl].astype(np.float64) - self._forecast_meas(inp.idx[sl], states)) / self.scale) ** 2
            bus[sl] = (r2 @ onehot) / cnt
            glob[sl] = r2.mean(axis=1)
        if self.hp["aggregate"] != "mean":
            glob = aggregate(bus, self.hp["aggregate"], self.cfg["score"]["topq"])
        return glob, bus
