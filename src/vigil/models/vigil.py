"""VIGIL: physics-guided masked spatio-temporal graph model with conformal scoring.

The network predicts every telemetry channel of a masked bus from the current telemetry of
unmasked buses, the history window of all buses, and calendar features. Heteroscedastic
heads give a mean and a log-variance per channel, and a variance-weighted Kirchhoff current
law (KCL) projection makes the predicted injections and branch-end flows consistent.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from vigil.data.measurements import GridModel
from vigil.models.common import Detector, FitContext, ScoreInput, calendar, history, train_torch


def mlp(n_in: int, n_hidden: int, n_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, n_hidden), nn.GELU(), nn.Linear(n_hidden, n_out))


class GridTensors(nn.Module):
    """Index buffers, admittance weights, shunts, and standardization of one grid."""

    def __init__(self, grid: GridModel, mean: np.ndarray, std: np.ndarray, adjacency: str):
        super().__init__()
        n, m = grid.n, grid.m
        self.n, self.m, self.D = n, m, grid.n_channels
        ar_n, ar_m = np.arange(n), np.arange(m)

        def buf(name: str, arr: np.ndarray) -> None:
            self.register_buffer(name, torch.as_tensor(arr))

        buf("node_idx", np.stack([ar_n, n + ar_n, 2 * n + ar_n], 1).astype(np.int64))
        buf("ch_f", np.stack([3 * n + ar_m, 3 * n + m + ar_m], 1).astype(np.int64))
        buf("ch_t", np.stack([3 * n + 2 * m + ar_m, 3 * n + 3 * m + ar_m], 1).astype(np.int64))
        buf("f", grid.f.astype(np.int64))
        buf("t", grid.t.astype(np.int64))
        buf("end_p", grid.end_p.astype(np.int64))
        buf("end_q", grid.end_q.astype(np.int64))
        buf("end_bus", grid.end_bus.astype(np.int64))
        buf("ch_bus", grid.ch_bus.astype(np.int64))
        buf("ch_count", np.bincount(grid.ch_bus, minlength=n).astype(np.float32))
        buf("end_count", np.bincount(grid.end_bus, minlength=n).astype(np.float32))
        if adjacency == "admittance":
            w_to, w_from = grid.branch_weights
        else:
            deg = np.bincount(grid.end_bus, minlength=n).astype(np.float64)
            w_to, w_from = 1.0 / deg[grid.t], 1.0 / deg[grid.f]
        buf("w_to", w_to.astype(np.float32))
        buf("w_from", w_from.astype(np.float32))
        buf("g_sh", grid.ysh.real.astype(np.float32))
        buf("b_sh", grid.ysh.imag.astype(np.float32))
        buf("mean", mean.astype(np.float32))
        buf("std", std.astype(np.float32))
        var = std.astype(np.float64) ** 2
        s_p = var[:n].copy()
        s_q = var[n:2 * n].copy()
        np.add.at(s_p, grid.end_bus, var[grid.end_p])
        np.add.at(s_q, grid.end_bus, var[grid.end_q])
        buf("kcl_sp", s_p.astype(np.float32))
        buf("kcl_sq", s_q.astype(np.float32))


class TemporalEncoder(nn.Module):
    """Three dilated causal 1-D convolutions (kernel 3, dilations 1, 2, 4) with residuals.

    Only the positions on which the last output depends are evaluated, which gives the
    same result as the full causal convolution at a fraction of the cost.
    """

    def __init__(self, n_in: int, d: int, dilations: tuple[int, ...] = (1, 2, 4), kernel: int = 3):
        super().__init__()
        self.inp = nn.Linear(n_in, d)
        self.convs = nn.ModuleList(nn.Conv1d(d, d, kernel, dilation=dl) for dl in dilations)
        self.dilations, self.kernel = dilations, kernel
        self._plan: dict[int, list] = {}

    def plan(self, window: int) -> list:
        """Per layer: tap indices into the previous positions (last index = zero pad)."""
        if window not in self._plan:
            needed = [[window - 1]]
            for dl in reversed(self.dilations):
                prev = sorted({p - j * dl for p in needed[0] for j in range(self.kernel)} | set(needed[0]))
                needed.insert(0, [p for p in prev if p >= 0])
            needed[0] = list(range(window))
            steps = []
            for layer, dl in enumerate(self.dilations):
                prev, cur = needed[layer], needed[layer + 1]
                where = {p: i for i, p in enumerate(prev)}
                taps = [[where.get(p - (self.kernel - 1 - k) * dl, len(prev)) for k in range(self.kernel)]
                        for p in cur]
                steps.append((torch.tensor(taps), torch.tensor([where[p] for p in cur])))
            self._plan[window] = steps
        return self._plan[window]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x has shape (N, W, n_in); returns the encoding of the last step, shape (N, d)."""
        h = self.inp(x)
        n_seq, _, d = h.shape
        for conv, (taps, keep) in zip(self.convs, self.plan(x.shape[1])):
            padded = torch.cat([h, h.new_zeros(n_seq, 1, d)], 1)
            weight = conv.weight.permute(2, 1, 0).reshape(self.kernel * d, d)
            out = padded[:, taps].reshape(n_seq, len(keep), self.kernel * d) @ weight + conv.bias
            h = h[:, keep] + F.gelu(out)
        return h[:, -1]


class MessagePassing(nn.Module):
    """Admittance-weighted node and edge updates (message passing).

    The first linear layer of each MLP acts on a concatenation; it is split into one
    linear map per input so that node-level terms are computed once and gathered.
    """

    def __init__(self, d: int):
        super().__init__()
        self.phi_h = nn.Linear(d, d)
        self.phi_g = nn.Linear(d, d, bias=False)
        self.phi_out = nn.Linear(d, d)
        self.upd = mlp(2 * d, d, d)
        self.e_g = nn.Linear(d, d)
        self.e_f = nn.Linear(d, d, bias=False)
        self.e_t = nn.Linear(d, d, bias=False)
        self.e_out = nn.Linear(d, d)
        self.ln_h = nn.LayerNorm(d)
        self.ln_g = nn.LayerNorm(d)

    def forward(self, h: torch.Tensor, g: torch.Tensor, gt: GridTensors):
        a, bg = self.phi_h(h), self.phi_g(g)
        m_to = self.phi_out(F.gelu(a[:, gt.f] + bg)) * gt.w_to[None, :, None]
        m_from = self.phi_out(F.gelu(a[:, gt.t] + bg)) * gt.w_from[None, :, None]
        agg = torch.zeros_like(h).index_add_(1, gt.t, m_to).index_add_(1, gt.f, m_from)
        h = self.ln_h(h + self.upd(torch.cat([h, agg], -1)))
        e = self.e_g(g) + self.e_f(h)[:, gt.f] + self.e_t(h)[:, gt.t]
        g = self.ln_g(g + self.e_out(F.gelu(e)))
        return h, g


class VigilNet(nn.Module):
    """Masked spatio-temporal graph predictor with heteroscedastic heads and KCL projection."""

    def __init__(self, grid: GridModel, mean: np.ndarray, std: np.ndarray, mcfg: dict):
        super().__init__()
        self.gt = GridTensors(grid, mean, std, mcfg["adjacency"])
        d, n, m = mcfg["d"], grid.n, grid.m
        self.d = d
        self.temporal = TemporalEncoder(12, d) if mcfg["temporal"] else None
        self.node_tok = nn.Linear(6, d)
        self.edge_tok = nn.Linear(4, d)
        self.node_mask = nn.Parameter(torch.zeros(d))
        self.edge_mask = nn.Parameter(torch.zeros(d))
        self.bus_emb = nn.Parameter(0.1 * torch.randn(n, d))
        self.branch_emb = nn.Parameter(0.1 * torch.randn(m, d))
        self.cal = nn.Linear(4, d)
        self.edge_init = nn.Linear(2 * d, d)
        self.layers = nn.ModuleList(MessagePassing(d) for _ in range(mcfg["layers"]))
        self.node_head = mlp(d, d, 6)
        self.head_f = mlp(2 * d, d, 4)
        self.head_t = mlp(2 * d, d, 4)
        self.hetero = mcfg["hetero"]
        self.kcl_project = mcfg["kcl_project"]
        self.window = mcfg["window"]
        self.edge_hist = nn.Linear(8 * self.window, d) if mcfg["edge_history"] else None
        if not self.hetero:
            self.log_var = nn.Parameter(torch.zeros(grid.n_channels))

    def temporal_features(self, zh: torch.Tensor, oh: torch.Tensor, cal_h: torch.Tensor) -> torch.Tensor:
        gt = self.gt
        b, w, _ = zh.shape
        x = zh * oh
        node = x[:, :, gt.node_idx]
        stats = []
        for chans in (gt.end_p, gt.end_q):
            v, o = x[:, :, chans], oh[:, :, chans]
            cnt = torch.zeros(b, w, gt.n).index_add_(2, gt.end_bus, o).clamp(min=1.0)
            s1 = torch.zeros(b, w, gt.n).index_add_(2, gt.end_bus, v) / cnt
            s2 = torch.zeros(b, w, gt.n).index_add_(2, gt.end_bus, v * v) / cnt
            stats += [s1, (s2 - s1 * s1).clamp(min=0.0).add(1e-6).sqrt()]
        avail = torch.zeros(b, w, gt.n).index_add_(2, gt.ch_bus, oh) / gt.ch_count
        feats = torch.cat([node, torch.stack(stats + [avail], -1),
                           cal_h[:, :, None, :].expand(b, w, gt.n, 4)], -1)
        return feats.permute(0, 2, 1, 3).reshape(b * gt.n, w, 12)

    def encode_history(self, zh, oh, cal_h) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """History encodings of every bus (B, n, d) and every branch (B, m, d)."""
        gt = self.gt
        b = zh.shape[0]
        h_hist = None
        if self.temporal is not None:
            h_hist = self.temporal(self.temporal_features(zh, oh, cal_h)).view(b, gt.n, self.d)
        g_hist = None
        if self.edge_hist is not None:
            chans = torch.cat([gt.ch_f, gt.ch_t], 1)
            feats = torch.cat([zh[:, :, chans] * oh[:, :, chans], oh[:, :, chans]], -1)
            g_hist = self.edge_hist(feats.permute(0, 2, 1, 3).reshape(b, gt.m, -1))
        return h_hist, g_hist

    def forward(self, zc, oc, bus_mask, zh, oh, cal_h, cal_c, hist=None, base=None):
        """Return KCL-projected means, log-variances, and pre-projection KCL residuals.

        base, if given, holds the ridge-base predictions; the network then predicts the
        correction to the base before the KCL projection.
        """
        gt = self.gt
        b = zc.shape[0]
        eff = oc * (~bus_mask)[:, gt.ch_bus].float()
        x = zc * eff
        xn, on = x[:, gt.node_idx], eff[:, gt.node_idx]
        tok = torch.where(on.sum(-1, keepdim=True) > 0, self.node_tok(torch.cat([xn, on], -1)),
                          self.node_mask)
        ends = []
        for chans in (gt.ch_f, gt.ch_t):
            xe, oe = x[:, chans], eff[:, chans]
            ends.append(torch.where(oe.sum(-1, keepdim=True) > 0,
                                    self.edge_tok(torch.cat([xe, oe], -1)), self.edge_mask))
        g = self.edge_init(torch.cat(ends, -1)) + self.branch_emb
        h = tok + self.bus_emb + self.cal(cal_c)[:, None, :]
        h_hist, g_hist = self.encode_history(zh, oh, cal_h) if hist is None else hist
        if h_hist is not None:
            h = h + h_hist
        if g_hist is not None:
            g = g + g_hist
        for layer in self.layers:
            h, g = layer(h, g, gt)
        on_ = self.node_head(h)
        of_ = self.head_f(torch.cat([g, h[:, gt.f]], -1))
        ot_ = self.head_t(torch.cat([g, h[:, gt.t]], -1))
        mu = torch.cat([on_[..., 0], on_[..., 1], on_[..., 2], of_[..., 0], of_[..., 1],
                        ot_[..., 0], ot_[..., 1]], 1)
        if base is not None:
            mu = mu + base
        if self.hetero:
            lv = torch.cat([on_[..., 3], on_[..., 4], on_[..., 5], of_[..., 2], of_[..., 3],
                            ot_[..., 2], ot_[..., 3]], 1)
        else:
            lv = self.log_var.expand(b, -1)
        lv = lv.clamp(-7.0, 3.0)
        mu_proj, res_p, res_q = self.project(mu, lv)
        return (mu_proj if self.kcl_project else mu), lv, res_p, res_q

    def project(self, mu_std: torch.Tensor, lv: torch.Tensor):
        """Variance-weighted projection onto P_i = sum P_b + G|V|^2, Q_i = sum Q_b - B|V|^2."""
        gt = self.gt
        n = gt.n
        mu = mu_std * gt.std + gt.mean
        var = torch.exp(lv) * gt.std ** 2
        vm2 = mu[:, 2 * n:3 * n] ** 2
        out = mu.clone()
        residuals = []
        for k, chans, shunt in ((0, gt.end_p, gt.g_sh * vm2), (1, gt.end_q, -gt.b_sh * vm2)):
            sl = slice(k * n, (k + 1) * n)
            s_end = torch.zeros_like(vm2).index_add_(1, gt.end_bus, mu[:, chans])
            v_end = torch.zeros_like(vm2).index_add_(1, gt.end_bus, var[:, chans])
            res = mu[:, sl] - s_end - shunt
            lam = res / (var[:, sl] + v_end)
            out[:, sl] = mu[:, sl] - var[:, sl] * lam
            out[:, chans] = mu[:, chans] + var[:, chans] * lam[:, gt.end_bus]
            residuals.append(res)
        return (out - gt.mean) / gt.std, residuals[0], residuals[1]


def independent_set(neighbors: list[np.ndarray], n: int, ratio: float,
                    rng: np.random.Generator) -> np.ndarray:
    """Random greedy independent set covering about ratio * n buses."""
    target = max(1, int(round(ratio * n)))
    chosen = np.zeros(n, dtype=bool)
    blocked = np.zeros(n, dtype=bool)
    for i in rng.permutation(n):
        if not blocked[i]:
            chosen[i] = True
            blocked[i] = True
            blocked[neighbors[i]] = True
            if chosen.sum() >= target:
                break
    return chosen


def mask_pool(grid: GridModel, mode: str, lo: float, hi: float, size: int,
              rng: np.random.Generator) -> np.ndarray:
    """Pool of training masks: independent sets (coloring), random subsets, or none."""
    pool = np.zeros((size, grid.n), dtype=bool)
    if mode == "none":
        return pool
    for s in range(size):
        r = rng.uniform(lo, hi)
        if mode == "coloring":
            pool[s] = independent_set(grid.neighbors, grid.n, r, rng)
        else:
            pool[s, rng.choice(grid.n, max(1, int(round(r * grid.n))), replace=False)] = True
    return pool


def inference_passes(grid: GridModel, mode: str, forecast: bool,
                     seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Masks of the inference passes and, per bus, the pass that predicts it spatially.

    Coloring: one pass per color class. Random: a random partition into as many groups
    as there are colors. None: one unmasked pass. With forecast=True a final pass masks
    every bus, so its predictions use history and calendar features only.
    """
    k = grid.n_colors
    if mode == "coloring":
        owner = grid.coloring.copy()
    elif mode == "random":
        owner = np.random.default_rng(seed).permutation(np.arange(grid.n) % k)
    else:
        owner, k = np.zeros(grid.n, dtype=np.int64), 1
    masks = np.stack([owner == c for c in range(k)]) if mode != "none" else np.zeros((1, grid.n), bool)
    if forecast:
        masks = np.concatenate([masks, np.ones((1, grid.n), dtype=bool)])
    return masks, owner


class VigilDetector(Detector):
    """Training, coloring-based masked inference, and bus and global scores."""

    name = "VIGIL"
    handles_missing = True

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.mcfg = cfg["model"]
        self.net: VigilNet | None = None
        self.grid: GridModel | None = None

    def n_params(self) -> int:
        return sum(p.numel() for p in self.net.parameters()) if self.net is not None else 0

    def _tensors(self, idx, zc_std, oc, zh_std, oh):
        cal_h, cal_c = calendar(idx, self.window)
        oh = np.ones_like(zh_std) if oh is None else oh.astype(np.float32)
        oc = np.ones_like(zc_std) if oc is None else oc.astype(np.float32)
        return [torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
                for a in (zc_std, oc, zh_std * oh, oh, cal_h, cal_c)]

    def fit(self, ctx: FitContext) -> dict:
        torch.manual_seed(ctx.seed)
        m = self.mcfg
        if m["window"] > ctx.window:
            raise ValueError("model window exceeds the history window guaranteed by the splits")
        self.grid, self.window, self.scaler = ctx.grid, m["window"], ctx.scaler
        self.net = VigilNet(ctx.grid, ctx.scaler.mean, ctx.scaler.std, m)
        rng = np.random.default_rng(ctx.seed + 7)
        zs = ctx.scaler(ctx.z)
        self.base = None
        if m["linear_base"]:
            from vigil.models.baselines.linear import RidgeBase
            self.base = RidgeBase(ctx.grid, self.window)
            fit_idx = np.sort(rng.choice(ctx.splits["train"], min(8000, len(ctx.splits["train"])),
                                         replace=False))
            self.base.fit(zs[fit_idx], history(zs, fit_idx, self.window), calendar(fit_idx, self.window)[1])
        pool = mask_pool(ctx.grid, m["masking"], m["mask_ratio"][0], m["mask_ratio"][1], 4096, rng)
        train_idx = ctx.splits["train"]
        val_idx = np.sort(rng.choice(ctx.splits["val"], min(768, len(ctx.splits["val"])), replace=False))
        ch_bus = torch.as_tensor(ctx.grid.ch_bus)
        lam = m["lambda_kcl"]
        batch = m["batch"]
        full_prob = m["full_mask_prob"] if m["forecast_pass"] else 0.0

        def loss_on(idx, masks, drop):
            zc, oc, zh, oh, cal_h, cal_c = self._tensors(idx, zs[idx], None,
                                                         history(zs, idx, self.window), None)
            if drop is not None:
                oc = oc * torch.from_numpy(drop[0])
                oh = oh * torch.from_numpy(drop[1])
                zh = zh * oh
            bm = torch.from_numpy(masks)
            vis = oc * (~bm)[:, ch_bus].float()
            mu, lv, rp, rq = self.net(zc, oc, bm, zh, oh, cal_h, cal_c,
                                      base=self.base_tensor(zc * vis, zh, cal_c))
            target = torch.ones_like(zc) if m["masking"] == "none" else bm[:, ch_bus].float()
            nll = 0.5 * (lv + (zc - mu) ** 2 * torch.exp(-lv))
            nll = (nll * target).sum() / target.sum().clamp(min=1.0)
            bmf = bm.float() if m["masking"] != "none" else torch.ones_like(bm, dtype=torch.float32)
            kcl = ((rp ** 2 / self.net.gt.kcl_sp + rq ** 2 / self.net.gt.kcl_sq) * bmf).sum()
            return nll + lam * kcl / bmf.sum().clamp(min=1.0), nll

        def step(r: np.random.Generator):
            idx = r.choice(train_idx, batch)
            masks = pool[r.integers(0, len(pool), batch)].copy()
            masks[r.random(batch) < full_prob] = True
            p = r.uniform(0.0, m["drop_max"], batch)
            d_c = (r.random((batch, ctx.grid.n_channels)) >= p[:, None]).astype(np.float32)
            d_h = (r.random((batch, ctx.window, ctx.grid.n_channels)) >= p[:, None, None]).astype(np.float32)
            return loss_on(idx, masks, (d_c, d_h))[0]

        passes, _ = inference_passes(ctx.grid, m["masking"], m["forecast_pass"], ctx.seed)

        def val_loss() -> float:
            tot = 0.0
            for s in range(0, len(val_idx), 256):
                idx = val_idx[s:s + 256]
                zc, oc, zh, oh, cal_h, cal_c = self._tensors(idx, zs[idx], None,
                                                             history(zs, idx, self.window), None)
                hh = self.net.encode_history(zh, oh, cal_h)
                for pmask in passes:
                    bm = torch.from_numpy(np.repeat(pmask[None], len(idx), 0))
                    base = self.base_tensor(zc * (~bm)[:, ch_bus].float(), zh, cal_c)
                    mu, lv, _, _ = self.net(zc, oc, bm, None, None, None, cal_c, hh, base)
                    target = torch.ones_like(zc) if m["masking"] == "none" else bm[:, ch_bus].float()
                    nll = 0.5 * (lv + (zc - mu) ** 2 * torch.exp(-lv))
                    tot += float((nll * target).sum() / target.sum().clamp(min=1.0)) * len(idx)
            return tot / (len(val_idx) * len(passes))

        return train_torch(self.net, step, m["iters"], m["lr"], m["weight_decay"], ctx.seed,
                           ctx.log, val_loss, m["eval_every"])

    def base_tensor(self, zc: torch.Tensor, zh: torch.Tensor, cal_c: torch.Tensor) -> torch.Tensor | None:
        """Ridge-base predictions for inputs that already hold zeros for missing values."""
        if getattr(self, "base", None) is None:
            return None
        return torch.from_numpy(self.base.predict(zc.numpy(), zh.numpy(), cal_c.numpy()))

    @torch.no_grad()
    def residuals(self, inp: ScoreInput, batch: int = 96) -> dict[str, np.ndarray]:
        """Squared standardized residuals of the spatial and forecast predictions."""
        m = self.mcfg
        passes, owner = inference_passes(self.grid, m["masking"], m["forecast_pass"], 0)
        n_sp = passes.shape[0] - (1 if m["forecast_pass"] else 0)
        own_ch = torch.as_tensor(owner[self.grid.ch_bus])
        self.ch_bus_t = torch.as_tensor(self.grid.ch_bus)
        r2_sp = np.empty(inp.zc.shape, dtype=np.float32)
        r2_fc = np.empty(inp.zc.shape, dtype=np.float32) if m["forecast_pass"] else None
        n_pass = passes.shape[0]
        pm = torch.from_numpy(passes)
        for s in range(0, len(inp.idx), batch):
            sl = slice(s, s + batch)
            idx = inp.idx[sl]
            zc_std = self.scaler(inp.zc[sl])
            oc = None if inp.oc is None else inp.oc[sl]
            zh_std = self.scaler(history(inp.zsrc, idx, self.window))
            oh = None if inp.osrc is None else history(inp.osrc, idx, self.window)
            zc, occ, zh, oh, cal_h, cal_c = self._tensors(idx, zc_std, oc, zh_std, oh)
            nb = zc.shape[0]

            def rep(a: torch.Tensor) -> torch.Tensor:
                return a.repeat_interleave(n_pass, 0)

            bm = pm.repeat(nb, 1)
            hh = [None if a is None else rep(a) for a in self.net.encode_history(zh, oh, cal_h)]
            vis = rep(occ) * (~bm)[:, self.ch_bus_t].float()
            base = self.base_tensor(rep(zc) * vis, rep(zh), rep(cal_c))
            mu, lv, _, _ = self.net(rep(zc), rep(occ), bm, None, None, None, rep(cal_c), hh, base)
            r2 = ((rep(zc) - mu) ** 2 * torch.exp(-lv)).view(nb, n_pass, -1)
            sp = torch.gather(r2[:, :n_sp], 1, own_ch.view(1, 1, -1).expand(nb, 1, -1)).squeeze(1)
            r2_sp[sl] = sp.numpy()
            if r2_fc is not None:
                r2_fc[sl] = r2[:, -1].numpy()
        return {"sp": r2_sp, "fc": r2_fc}

    def bus_scores(self, inp: ScoreInput, res: dict[str, np.ndarray] | None = None) -> np.ndarray:
        """Bus score s_i: mean squared standardized residual over available channels of C_i."""
        res = self.residuals(inp) if res is None else res
        avail = np.ones_like(res["sp"]) if inp.oc is None else inp.oc.astype(np.float32)
        onehot = np.zeros((self.grid.n_channels, self.grid.n), dtype=np.float32)
        onehot[np.arange(self.grid.n_channels), self.grid.ch_bus] = 1.0
        cnt = avail @ onehot

        def per_bus(r2: np.ndarray) -> np.ndarray:
            acc = (r2 * avail) @ onehot
            return np.where(cnt > 0, acc / np.maximum(cnt, 1.0), 0.0)

        s = per_bus(res["sp"])
        if res["fc"] is not None:
            s_fc = per_bus(res["fc"])
            s = np.maximum(s, s_fc) if self.mcfg["pass_combine"] == "max" else 0.5 * (s + s_fc)
        return s

    def score(self, inp: ScoreInput) -> tuple[np.ndarray, np.ndarray]:
        bus = self.bus_scores(inp)
        return aggregate(bus, self.cfg["score"]["aggregate"], self.cfg["score"]["topq"]), bus


def aggregate(bus: np.ndarray, how: str, q: int = 3) -> np.ndarray:
    """Global score from bus scores: mean of the q largest, maximum, or sum."""
    if how == "max":
        return bus.max(axis=1)
    if how == "sum":
        return bus.sum(axis=1)
    return np.sort(bus, axis=1)[:, -q:].mean(axis=1)
