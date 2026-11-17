"""VIGIL-linear: per-bus ridge regression with the same masking, scores, and conformal layer.

The prediction of bus i uses its own history window, the current telemetry of its
neighbors (all visible in the pass where the color class of bus i is masked), and the
calendar features, but never the current telemetry of bus i itself.
"""

from __future__ import annotations

import numpy as np

from vigil.models.common import Detector, FitContext, ScoreInput, calendar, history
from vigil.models.vigil import aggregate


class RidgeBase:
    """Per-bus ridge predictor of the current channels of bus i from its own history,
    the current channels of its neighbors, and calendar features (standardized units)."""

    def __init__(self, grid, window: int, ridge: float = 1.0, own_history: bool = True):
        self.grid, self.window, self.ridge = grid, window, ridge
        self.own_history = own_history
        self.nbr_ch = [np.concatenate([grid.bus_channels[j] for j in grid.neighbors[i]])
                       for i in range(grid.n)]

    def features(self, i: int, zc: np.ndarray, zh: np.ndarray, cal_c: np.ndarray) -> np.ndarray:
        parts = [zh[:, :, self.grid.bus_channels[i]].reshape(len(zc), -1)] if getattr(self, "own_history", True) else []
        return np.concatenate(parts + [zc[:, self.nbr_ch[i]], cal_c, np.ones((len(zc), 1), np.float32)], 1)

    def fit(self, zc: np.ndarray, zh: np.ndarray, cal_c: np.ndarray) -> np.ndarray:
        """Fit all buses; return the residual standard deviation of every channel."""
        self.coef = []
        sigma = np.zeros(self.grid.n_channels, dtype=np.float32)
        for i in range(self.grid.n):
            x = self.features(i, zc, zh, cal_c).astype(np.float64)
            y = zc[:, self.grid.bus_channels[i]].astype(np.float64)
            reg = self.ridge * np.eye(x.shape[1])
            reg[-1, -1] = 0.0
            b = np.linalg.solve(x.T @ x + reg, x.T @ y)
            self.coef.append(b.astype(np.float32))
            sigma[self.grid.bus_channels[i]] = np.maximum((y - x @ b).std(axis=0), 1e-3)
        return sigma

    def predict(self, zc: np.ndarray, zh: np.ndarray, cal_c: np.ndarray) -> np.ndarray:
        """Predictions of every channel, shape (N, D); inputs hold zeros for missing values."""
        out = np.empty_like(zc)
        for i in range(self.grid.n):
            out[:, self.grid.bus_channels[i]] = self.features(i, zc, zh, cal_c) @ self.coef[i]
        return out


class VigilLinear(Detector):
    name = "VIGIL-linear"

    def __init__(self, cfg: dict, ridge: float = 1.0, n_fit: int = 8000):
        self.cfg = cfg
        self.ridge = ridge
        self.n_fit = n_fit

    def n_params(self) -> int:
        return int(sum(b.size for b in self.base.coef))

    def fit(self, ctx: FitContext) -> dict:
        self.grid, self.scaler, self.window = ctx.grid, ctx.scaler, ctx.window
        self.base = RidgeBase(ctx.grid, ctx.window, self.ridge,
                              bool(self.cfg["model"].get("own_history", True)))
        rng = np.random.default_rng(ctx.seed)
        tr = ctx.splits["train"]
        idx = np.sort(rng.choice(tr, min(self.n_fit, len(tr)), replace=False))
        zs = ctx.scaler(ctx.z)
        _, cal_c = calendar(idx, ctx.window)
        self.sigma = self.base.fit(zs[idx], history(zs, idx, ctx.window), cal_c)
        return {}

    def score(self, inp: ScoreInput) -> tuple[np.ndarray, np.ndarray]:
        n = self.grid.n
        bus = np.zeros((len(inp.idx), n))
        for s in range(0, len(inp.idx), 1024):
            sl = slice(s, s + 1024)
            idx = inp.idx[sl]
            zc = self.scaler(inp.zc[sl])
            zh = self.scaler(history(inp.zsrc, idx, self.window))
            _, cal_c = calendar(idx, self.window)
            r2 = ((zc - self.base.predict(zc, zh, cal_c)) / self.sigma) ** 2
            for i in range(n):
                bus[sl, i] = r2[:, self.grid.bus_channels[i]].mean(axis=1)
        sc = self.cfg["score"]
        return aggregate(bus, sc["aggregate"], sc["topq"]), bus
