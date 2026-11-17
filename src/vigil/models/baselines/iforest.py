"""B2: Isolation Forest on standardized current telemetry and first differences."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest

from vigil.models.common import Detector, FitContext, ScoreInput


class IForestDetector(Detector):
    """Global anomaly score -score_samples; the forest gives no channel-level scores."""

    name = "IForest"
    has_bus_scores = False

    def __init__(self, cfg: dict, hp: dict):
        self.cfg = cfg
        self.hp = {"n_estimators": 200, "max_samples": 256, "max_features": 1.0, **hp}

    def _features(self, idx: np.ndarray, zc: np.ndarray, zsrc: np.ndarray) -> np.ndarray:
        cur = self.scaler(zc)
        prev = self.scaler(zsrc[idx - 1])
        return np.concatenate([cur, cur - prev], axis=1)

    def fit(self, ctx: FitContext) -> dict:
        self.scaler = ctx.scaler
        idx = ctx.splits["train"]
        self.model = IsolationForest(n_estimators=self.hp["n_estimators"],
                                     max_samples=self.hp["max_samples"],
                                     max_features=self.hp["max_features"], random_state=ctx.seed,
                                     n_jobs=1)
        self.model.fit(self._features(idx, ctx.z[idx], ctx.z))
        return {}

    def score(self, inp: ScoreInput) -> tuple[np.ndarray, None]:
        return -self.model.score_samples(self._features(inp.idx, inp.zc, inp.zsrc)), None
