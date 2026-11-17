"""B1: AC weighted least squares state estimation with the chi-square residual statistic."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from pandapower.pypower.dSbr_dV import dSbr_dV
from pandapower.pypower.dSbus_dV import dSbus_dV
from scipy.sparse.linalg import spsolve

from vigil.data.measurements import GridModel, measure, noise_sigma
from vigil.models.common import Detector, FitContext, ScoreInput, channel_to_bus_max


class WLSEstimator:
    """Gauss-Newton AC state estimation on the full channel set of one grid."""

    def __init__(self, grid: GridModel, tol: float = 1e-6, max_iter: int = 20):
        self.grid = grid
        self.tol = tol
        self.max_iter = max_iter
        self.ns = np.setdiff1d(np.arange(grid.n), [grid.slack])
        self.branch = np.column_stack([grid.f, grid.t]).astype(np.float64)
        self.ybus = grid.ybus.tocsr()
        self.yf = grid.yf.tocsr()
        self.yt = grid.yt.tocsr()

    def jacobian(self, volt: np.ndarray) -> sp.csr_matrix:
        """Measurement Jacobian with respect to [theta (non-slack), |V|]."""
        ds_dvm, ds_dva = dSbus_dV(self.ybus, volt)
        dsf_dva, dsf_dvm, dst_dva, dst_dvm, _, _ = dSbr_dV(self.branch, self.yf, self.yt, volt)
        ns = self.ns
        eye = sp.identity(self.grid.n, format="csr")
        zero = sp.csr_matrix((self.grid.n, len(ns)))
        blocks = [
            [ds_dva.real[:, ns], ds_dvm.real], [ds_dva.imag[:, ns], ds_dvm.imag], [zero, eye],
            [dsf_dva.real[:, ns], dsf_dvm.real], [dsf_dva.imag[:, ns], dsf_dvm.imag],
            [dst_dva.real[:, ns], dst_dvm.real], [dst_dva.imag[:, ns], dst_dvm.imag],
        ]
        return sp.bmat(blocks, format="csr")

    def estimate(self, z: np.ndarray, sigma: np.ndarray, avail: np.ndarray | None = None,
                 v_init: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, int]:
        """Return the estimated voltages, normalized residuals, and the iteration count."""
        grid = self.grid
        w = 1.0 / sigma ** 2
        if avail is not None:
            w = w * avail
        volt = np.ones(grid.n, dtype=np.complex128) if v_init is None else v_init.astype(np.complex128)
        theta, vm = np.angle(volt), np.abs(volt)
        n_iter = 0
        for n_iter in range(1, self.max_iter + 1):
            volt = vm * np.exp(1j * theta)
            r = z - measure(grid, volt[None, :])[0]
            h = self.jacobian(volt)
            hw = h.T.multiply(w[None, :]).tocsr()
            dx = spsolve((hw @ h).tocsc(), hw @ r)
            theta[self.ns] += dx[:len(self.ns)]
            vm += dx[len(self.ns):]
            if np.max(np.abs(dx)) < self.tol:
                break
        volt = vm * np.exp(1j * theta)
        r = (z - measure(grid, volt[None, :])[0]) * np.sqrt(w)
        return volt, r, n_iter


class BDDChi2(Detector):
    """Weighted residual sum of squares J(x_hat); bus score is the largest normalized
    residual among the channels of the bus. Gauss-Newton starts from the estimate of the
    first training step (a typical operating point), as an operator would warm-start."""

    name = "BDD"

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def fit(self, ctx: FitContext) -> dict:
        self.grid = ctx.grid
        self.est = WLSEstimator(ctx.grid)
        self.slack_angle = ctx.slack_angle
        z0 = ctx.z[ctx.splits["train"][0]].astype(np.float64)
        dcfg = self.cfg["data"]
        sig = noise_sigma(z0[None, :], ctx.grid.ch_type, dcfg["noise_rel"], dcfg["noise_floor_pq"],
                          dcfg["noise_vm"])[0]
        flat = np.full(ctx.grid.n, np.exp(1j * self.slack_angle), dtype=np.complex128)
        self.v_init, _, _ = self.est.estimate(z0, sig, None, flat)
        return {"train_seconds": 0.0}

    def score(self, inp: ScoreInput) -> tuple[np.ndarray, np.ndarray]:
        dcfg = self.cfg["data"]
        n_s = len(inp.idx)
        glob = np.empty(n_s)
        chan = np.empty((n_s, self.grid.n_channels))
        v0 = self.v_init
        for s in range(n_s):
            z = inp.zc[s].astype(np.float64)
            sig = noise_sigma(z[None, :], self.grid.ch_type, dcfg["noise_rel"],
                              dcfg["noise_floor_pq"], dcfg["noise_vm"])[0]
            avail = None if inp.oc is None else inp.oc[s].astype(np.float64)
            _, r, _ = self.est.estimate(z, sig, avail, v0)
            glob[s] = float(r @ r)
            chan[s] = np.abs(r)
        return glob, channel_to_bus_max(self.grid, chan)

