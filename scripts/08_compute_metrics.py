"""Metrics of the article from cached scores, written to results/metrics/.

detection     AUROC, AUPRC, TPR, FPR for all, stealthy (F1-F3), and non-stealthy (F4, F5)
              families; per-family metrics including F1R and F6
bootstrap     day-block 95% intervals of the AUROC difference between VIGIL and every method
bands         binomial, calibration-aware, and day-block permutation bands of the test FPR
operator      alarms per day, alarm runs, positive predictive value at given base rates
localization  BH at every step on a common step set (micro precision, recall, F1; FDR with
              the BH convention; FDR outside the one-hop influence region; target recall;
              empty sets; clean-step behavior), BY and e-BH resolution checks
episodes      persistent and ramped episodes: TPR against the steps since onset, cumulative
              detection, and a CUSUM on conformal p-values calibrated on the calibration stream
chrono        chronological split: weekly FPR with fixed and rolling calibration
ablation      IEEE 118 ablation at the full budget, aggregation and constant-variance variants
selection     label-free (validation NLL) against label-based (validation AUROC) selection
stealth       total-variation bound for snapshot tests on the stealthy test families
mechanism     mean squared standardized residual per channel type, clean and attacked
sensitivity   TPR against the attack magnitude (IEEE 118)
calibration   empirical against nominal FPR for several thresholding rules (IEEE 118)

Usage: python scripts/08_compute_metrics.py [--only part ...] [--systems ...]
"""

from __future__ import annotations

import argparse
import importlib.util

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from vigil.conformal import (binomial_interval, bus_pvalues, calibration_aware_interval,
                             conformal_pvalues)
from vigil.data.measurements import noise_sigma
from vigil.evaluate import load_scores, make_input, score_path
from vigil.localization import benjamini_hochberg
from vigil.metrics import detection_metrics
from vigil.models.common import calendar, history
from vigil.models.vigil import aggregate, inference_passes
from vigil.train import SUPERVISED, load_system, model_path
from vigil.utils import REPO_ROOT, SYSTEMS, data_dir, get_logger, load_config, load_json, results_dir, save_json


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


exp = _load("experiments", "06_train_experiments.py")
scoring = _load("scoring", "07_score_models.py")

FAMS_MAIN = ("F1", "F2", "F3", "F4", "F5")
STEALTHY = ("F1", "F2", "F3")
NONSTEALTHY = ("F4", "F5")
FAMS_ALL = ("F1", "F1R", "F2", "F3", "F6", "F4", "F5")
LABELS = ("VIGIL", "VIGIL-GNN", "VIGIL-linear", "BDD", "FASE", "BDD+FASE", "IForest", "USAD",
          "GDN", "TranAD", "CR-GAE", "ARMA-GNN", "DLLD")
KAPPA = 2.0
DETERMINISTIC = ("BDD", "FASE", "BDD+FASE")
BASE_RATES = (1e-2, 1e-3, 1e-4)


def out_dir():
    path = results_dir() / "metrics"
    path.mkdir(parents=True, exist_ok=True)
    return path


# --------------------------------------------------------------------------- loading

def model_index(system: str) -> dict[str, tuple[str, str, bool]]:
    """Label -> (method directory, tag, deterministic)."""
    sel = load_json(results_dir() / "selected.json")[system]
    idx = {"VIGIL": ("VIGIL", sel["VIGIL"]["tag"], False), "VIGIL-GNN": ("VIGIL", "gnn", False),
           "VIGIL-linear": ("VIGIL-linear", "c1", False),
           "VIGIL-linear-S": ("VIGIL-linear", "spatial", False),
           "BDD": ("BDD", "c1", True), "IForest": ("IForest", sel["IForest"]["tag"], False)}
    fb = scoring.fase_best(system)
    if fb is not None:
        idx["FASE"] = ("FASE", fb[0], True)
    for method in exp.LEARNED:
        best = exp.best_config(system, method)
        if best is not None:
            idx[method] = (method, best[0], False)
    return idx


def hybrid(sa: dict, sb: dict) -> dict:
    """BDD+FASE: Fisher combination of p-values against clean validation scores."""
    out = {}
    for name in set(sa) & set(sb):
        g = -np.log(conformal_pvalues(sa["val"][0], sa[name][0])) - np.log(conformal_pvalues(sb["val"][0], sb[name][0]))
        b = None
        if sa[name][1] is not None and sb[name][1] is not None:
            b = -np.log(bus_pvalues(sa["val"][1], sa[name][1])) - np.log(bus_pvalues(sb["val"][1], sb[name][1]))
        out[name] = (g, b)
    return out


class LazyScores:
    """Read-only view of a score cache that loads each array only when it is used."""

    def __init__(self, path):
        self._data = np.load(path) if path.exists() else None
        files = [] if self._data is None else self._data.files
        self._names = {k.split("__")[0] for k in files}
        self._files = set(files)

    def __contains__(self, name) -> bool:
        return name in self._names

    def __iter__(self):
        return iter(self._names)

    def __getitem__(self, name):
        bus = self._data[f"{name}__b"] if f"{name}__b" in self._files else None
        return self._data[f"{name}__g"], bus

    def get(self, name, default=None):
        return self[name] if name in self else default


def load_runs(system: str, seeds=(0, 1, 2, 3, 4)) -> dict[str, dict[int, dict]]:
    runs: dict[str, dict[int, dict]] = {}
    for label, (meth, tag, det) in model_index(system).items():
        by = {}
        for seed in seeds:
            sc = LazyScores(score_path(system, meth, tag, 0 if det else seed))
            if "cal" in sc and "test" in sc:
                by[seed] = sc
        if by:
            runs[label] = by
    if "BDD" in runs and "FASE" in runs and "val" in runs["BDD"][0] and "val" in runs["FASE"][0]:
        h = hybrid(runs["BDD"][0], runs["FASE"][0])
        runs["BDD+FASE"] = {s: h for s in seeds}
    return runs


def has(sc: dict, names) -> bool:
    return all(n in sc for n in names)


# --------------------------------------------------------------------------- detection

def detection(system: str, runs: dict, alpha: float) -> tuple[list, list]:
    rows, fam_rows = [], []
    for label, by in runs.items():
        for seed, sc in by.items():
            if not has(sc, [f"test_{f}" for f in FAMS_MAIN]):
                continue
            cal, neg = sc["cal"][0], sc["test"][0]
            row = {"system": system, "method": label, "seed": seed}
            for key, fams in (("", FAMS_MAIN), ("_st", STEALTHY), ("_ns", NONSTEALTHY)):
                m = detection_metrics(cal, neg, np.concatenate([sc[f"test_{f}"][0] for f in fams]), alpha)
                row.update({f"{k}{key}": v for k, v in m.items()})
            rows.append(row)
            for fam in FAMS_ALL:
                if f"test_{fam}" in sc:
                    m = detection_metrics(cal, neg, sc[f"test_{fam}"][0], alpha)
                    fam_rows.append({"system": system, "method": label, "seed": seed, "family": fam, **m})
    return rows, fam_rows


class SortedAUC:
    """AUROC with sample weights for one fixed set of scores (sorted once)."""

    def __init__(self, neg: np.ndarray, pos: np.ndarray):
        s = np.concatenate([neg, pos])
        is_pos = np.concatenate([np.zeros(len(neg), bool), np.ones(len(pos), bool)])
        self.order = np.argsort(s, kind="mergesort")
        self.is_pos = is_pos[self.order]
        _, self.start = np.unique(s[self.order], return_index=True)

    def __call__(self, w_neg: np.ndarray, w_pos: np.ndarray) -> float:
        w = np.concatenate([w_neg, w_pos]).astype(np.float64)[self.order]
        wn = np.add.reduceat(np.where(self.is_pos, 0.0, w), self.start)
        wp = np.add.reduceat(np.where(self.is_pos, w, 0.0), self.start)
        cum = np.cumsum(wn) - wn
        return float((wp * (cum + 0.5 * wn)).sum() / (wn.sum() * wp.sum()))


def bootstrap(system: str, runs: dict, sd, n_boot: int, seed: int = 7) -> list:
    """Day-block 95% intervals of AUROC(VIGIL) - AUROC(method), mixed and stealthy."""
    rows = []
    neg_t = sd.splits["test"]
    days_all = np.unique(neg_t // 96)
    day_pos = {d: i for i, d in enumerate(days_all)}
    rng = np.random.default_rng(seed)
    mults = [np.bincount(rng.integers(0, len(days_all), len(days_all)), minlength=len(days_all))
             for _ in range(n_boot)]
    for key, fams in (("all", FAMS_MAIN), ("stealthy", STEALTHY)):
        pos_t = np.concatenate([sd.sets[f"test_{f}"].idx for f in fams])
        dn = np.array([day_pos[d] for d in neg_t // 96])
        dp = np.array([day_pos[d] for d in pos_t // 96])

        def aucs(label):
            out = {}
            for s, sc in runs[label].items():
                if has(sc, [f"test_{f}" for f in fams]):
                    out[s] = SortedAUC(sc["test"][0], np.concatenate([sc[f"test_{f}"][0] for f in fams]))
            return out

        ref = aucs("VIGIL")
        for label in runs:
            if label == "VIGIL":
                continue
            other = aucs(label)
            seeds = sorted(set(ref) & set(other))
            if not seeds:
                continue
            ones_n, ones_p = np.ones(len(neg_t)), np.ones(len(pos_t))
            point = np.mean([ref[s](ones_n, ones_p) - other[s](ones_n, ones_p) for s in seeds])
            diffs = np.array([np.mean([ref[s](m[dn], m[dp]) - other[s](m[dn], m[dp]) for s in seeds])
                              for m in mults])
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            rows.append({"system": system, "metric": key, "method": label, "diff": float(point),
                         "lo": float(lo), "hi": float(hi), "n_seeds": len(seeds)})
    return rows


# --------------------------------------------------------------------------- FPR bands, operator

def day_permutation_band(cal_t, cal_s, test_t, test_s, alpha, n_perm=2000, seed=3) -> tuple[float, float]:
    """Band of the test FPR when whole days are exchanged between calibration and test."""
    t = np.concatenate([cal_t, test_t])
    s = np.concatenate([cal_s, test_s])
    day = t // 96
    days = np.unique(day)
    n_cal_days = len(np.unique(cal_t // 96))
    rng = np.random.default_rng(seed)
    pos = np.searchsorted(days, day)
    out = np.empty(n_perm)
    for b in range(n_perm):
        is_cal = np.zeros(len(days), bool)
        is_cal[rng.permutation(len(days))[:n_cal_days]] = True
        m = is_cal[pos]
        out[b] = (conformal_pvalues(s[m], s[~m]) <= alpha).mean()
    lo, hi = np.quantile(out, [0.025, 0.975])
    return float(lo), float(hi)


def runs_of(flags: np.ndarray, t: np.ndarray) -> list[int]:
    """Lengths of runs of consecutive alarmed steps (t sorted)."""
    lengths, cur, prev = [], 0, None
    for f, tt in zip(flags, t):
        if f and prev is not None and cur > 0 and tt == prev + 1:
            cur += 1
        elif f:
            if cur:
                lengths.append(cur)
            cur = 1
        else:
            if cur:
                lengths.append(cur)
            cur = 0
        prev = tt
    if cur:
        lengths.append(cur)
    return lengths


def bands_and_operator(system: str, runs: dict, sd, alpha: float) -> tuple[list, list]:
    band_rows, op_rows = [], []
    cal_t, test_t = sd.splits["cal"], sd.splits["test"]
    for label, by in runs.items():
        sc = by[min(by)]
        lo, hi = day_permutation_band(cal_t, sc["cal"][0], test_t, sc["test"][0], alpha)
        band_rows.append({"system": system, "method": label, "perm_lo": lo, "perm_hi": hi,
                          "fpr_seed0": float((conformal_pvalues(sc["cal"][0], sc["test"][0]) <= alpha).mean())})
        for seed, sc in by.items():
            if not has(sc, [f"test_{f}" for f in FAMS_MAIN]):
                continue
            alarm = conformal_pvalues(sc["cal"][0], sc["test"][0]) <= alpha
            lengths = runs_of(alarm, test_t)
            pos = np.concatenate([sc[f"test_{f}"][0] for f in FAMS_MAIN])
            tpr = float((conformal_pvalues(sc["cal"][0], pos) <= alpha).mean())
            fpr = float(alarm.mean())
            row = {"system": system, "method": label, "seed": seed, "fpr": fpr, "tpr": tpr,
                   "alarms_per_day": 96 * fpr, "alarm_events_per_day": 96 * len(lengths) / len(test_t),
                   "mean_run": float(np.mean(lengths)) if lengths else 0.0,
                   "max_run": int(max(lengths)) if lengths else 0}
            for pi in BASE_RATES:
                row[f"ppv_{pi:g}"] = pi * tpr / (pi * tpr + (1 - pi) * fpr) if tpr + fpr > 0 else 0.0
            op_rows.append(row)
    return band_rows, op_rows


# --------------------------------------------------------------------------- localization

def adjacency(grid) -> np.ndarray:
    a = np.zeros((grid.n, grid.n), dtype=bool)
    for i, nb in enumerate(grid.neighbors):
        a[i, nb] = True
    return a


def flags_for(label: str, sc: dict, name: str, q: float, rule: str = "bh") -> np.ndarray | None:
    bus = sc[name][1]
    if bus is None:
        return None
    if label in SUPERVISED:
        return bus > 0.5
    p = bus_pvalues(sc["cal"][1], bus)
    n = p.shape[1]
    if rule == "bh":
        return benjamini_hochberg(p, q)
    if rule == "by":
        return benjamini_hochberg(p, q / np.sum(1.0 / np.arange(1, n + 1)))
    if rule == "ebh":  # e-BH with the calibrator e = 1 / (2 sqrt(p))
        e = 0.5 / np.sqrt(p)
        order = np.argsort(-e, axis=1)
        es = np.take_along_axis(e, order, axis=1)
        ok = es >= n / (q * np.arange(1, n + 1))[None, :]
        k = np.where(ok.any(axis=1), n - np.argmax(ok[:, ::-1], axis=1), 0)
        rej = np.arange(n)[None, :] < k[:, None]
        out = np.zeros_like(rej)
        np.put_along_axis(out, order, rej, axis=1)
        return out
    raise ValueError(rule)


def loc_stats(flag, labels, targets, infl) -> dict:
    tp = (flag & labels).sum(1)
    nf = flag.sum(1)
    prec = tp.sum() / max(nf.sum(), 1)
    rec = tp.sum() / max(labels.sum(), 1)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    fdp = np.where(nf > 0, (nf - tp) / np.maximum(nf, 1), 0.0)
    fdp_ext = np.where(nf > 0, (flag & ~infl).sum(1) / np.maximum(nf, 1), 0.0)
    return {"precision": float(prec), "recall": float(rec), "f1": float(f1), "fdr": float(fdp.mean()),
            "fdr_ext": float(fdp_ext.mean()), "target_recall": float((flag & targets).sum() / max(targets.sum(), 1)),
            "empty": float((nf == 0).mean()), "mean_size": float(nf.mean()), "n": int(len(nf))}


def localization(system: str, runs: dict, sd, alpha: float, q: float) -> tuple[list, list, list]:
    adj = adjacency(sd.tel.grid)
    tg = np.load(data_dir() / f"{system}_targets.npz")
    rows, krows, clean_rows = [], [], []
    for label, by in runs.items():
        for seed, sc in by.items():
            if not has(sc, [f"test_{f}" for f in FAMS_MAIN]) or sc["test"][1] is None:
                continue
            rules = ("bh", "by", "ebh") if label in ("VIGIL", "VIGIL-linear") and seed == 0 else ("bh",)
            for rule in rules:
                parts = {"all": [], "gated": []}
                for fam in FAMS_MAIN:
                    name = f"test_{fam}"
                    aset = sd.sets[name]
                    flag = flags_for(label, sc, name, q, rule)
                    keep = aset.labels.sum(1) > 0
                    alarm = conformal_pvalues(sc["cal"][0], sc[name][0]) <= alpha
                    infl = aset.labels | ((aset.labels.astype(np.int32) @ adj.astype(np.int32)) > 0)
                    for key, m in (("all", keep), ("gated", keep & alarm)):
                        parts[key].append((flag[m], aset.labels[m], tg[name][m], infl[m]))
                for key, lst in parts.items():
                    st = loc_stats(*(np.concatenate([x[i] for x in lst]) for i in range(4)))
                    rows.append({"system": system, "method": label, "seed": seed, "rule": rule,
                                 "steps": key, **st})
                clean_flag = flags_for(label, sc, "test", q, rule)
                alarm = conformal_pvalues(sc["cal"][0], sc["test"][0]) <= alpha
                nf = clean_flag.sum(1)
                clean_rows.append({"system": system, "method": label, "seed": seed, "rule": rule,
                                   "p_nonempty": float((nf > 0).mean()), "mean_size": float(nf.mean()),
                                   "p_alarm_and_nonempty": float(((nf > 0) & alarm).mean()),
                                   "nonempty_given_false_alarm": float((nf[alarm] > 0).mean()) if alarm.any() else np.nan,
                                   "size_given_false_alarm": float(nf[alarm].mean()) if alarm.any() else np.nan})
            for k, kk in enumerate((1, 2, 4, 8)):
                name = f"e5k_{k}"
                if name not in sc:
                    continue
                aset = sd.sets[name]
                flag = flags_for(label, sc, name, q)
                keep = aset.labels.sum(1) > 0
                infl = aset.labels | ((aset.labels.astype(np.int32) @ adj.astype(np.int32)) > 0)
                st = loc_stats(flag[keep], aset.labels[keep], tg[name][keep], infl[keep])
                krows.append({"system": system, "method": label, "seed": seed, "k": kk, **st})
    return rows, krows, clean_rows


# --------------------------------------------------------------------------- episodes

def blocks(t: np.ndarray) -> list[np.ndarray]:
    cut = np.flatnonzero(np.diff(t) != 1) + 1
    return np.split(np.arange(len(t)), cut)


def cusum(p: np.ndarray, kappa: float = KAPPA, c0: float = 0.0) -> np.ndarray:
    c, out = c0, np.empty(len(p))
    for i, v in enumerate(-np.log(p)):
        c = max(0.0, c + v - kappa)
        out[i] = c
    return out


def cusum_threshold(cal_t: np.ndarray, cal_s: np.ndarray, alpha: float) -> float:
    """(1 - alpha) conformal quantile of the CUSUM of leave-one-out calibration p-values."""
    order = np.argsort(cal_t)
    t, s = cal_t[order], cal_s[order]
    srt = np.sort(s)
    n = len(s)
    p = (n - np.searchsorted(srt, s, side="left")) / n  # (1 + #{others >= s}) / n
    vals = np.concatenate([cusum(p[b]) for b in blocks(t)])
    k = int(np.ceil((1 - alpha) * (n + 1)))
    return float(np.sort(vals)[min(k, n) - 1])


def episodes(system: str, runs: dict, sd, alpha: float, seeds=(0, 1, 2)) -> tuple[list, list]:
    ep_data = np.load(data_dir() / f"{system}_attacks_extended.npz")
    onsets = ep_data["onsets"]
    test_t = sd.splits["test"]
    pos_in_test = {int(t): i for i, t in enumerate(test_t)}
    rows, summ = [], []
    for label, by in runs.items():
        for seed in seeds:
            sc = by.get(seed)
            if sc is None or not has(sc, scoring.EPISODES) or (label in DETERMINISTIC and seed != 0):
                continue
            cal, clean = sc["cal"][0], sc["test"][0]
            h = cusum_threshold(sd.splits["cal"], cal, alpha)
            p_clean = conformal_pvalues(cal, clean)
            c_clean = np.concatenate([cusum(p_clean[b]) for b in blocks(test_t)])
            fpr_cusum = float((c_clean > h).mean())
            burn_idx = np.array([[pos_in_test[int(t0) - j] for j in range(96, 0, -1)] for t0 in onsets])
            for name in scoring.EPISODES:
                g = sc[name][0].reshape(len(onsets), -1)
                L = g.shape[1]
                p = conformal_pvalues(cal, g.reshape(-1)).reshape(g.shape)
                det = p <= alpha
                c = np.array([cusum(np.concatenate([p_clean[burn_idx[e]], p[e]]))[-L:] for e in range(len(onsets))])
                cdet = c > h
                for k in range(L):
                    rows.append({"system": system, "method": label, "seed": seed, "set": name, "k": k + 1,
                                 "tpr": float(det[:, k].mean()), "cum": float(det[:, :k + 1].any(1).mean()),
                                 "tpr_cusum": float(cdet[:, k].mean()), "cum_cusum": float(cdet[:, :k + 1].any(1).mean())})
                summ.append({"system": system, "method": label, "seed": seed, "set": name,
                             "tpr_onset": float(det[:, 0].mean()), "tpr_after": float(det[:, 1:].mean()),
                             "tpr_late": float(det[:, 8:].mean()), "detected_by_8": float(det[:, :8].any(1).mean()),
                             "detected_by_24": float(det.any(1).mean()),
                             "cusum_tpr_after": float(cdet[:, 1:].mean()), "cusum_detected_by_8": float(cdet[:, :8].any(1).mean()),
                             "cusum_detected_by_24": float(cdet.any(1).mean()), "cusum_fpr": fpr_cusum,
                             "cusum_h": h})
    return rows, summ


# --------------------------------------------------------------------------- chrono

def chrono(system: str, alpha: float) -> tuple[list, list]:
    cfg = load_config(system)
    sd = load_system(system, cfg, chrono=True)
    sel = load_json(results_dir() / "selected.json")[system]
    weekly, summ = [], []
    test_t = sd.splits["test"]
    for method in ("VIGIL", "VIGIL-linear", "BDD"):
        sc = load_scores(score_path(system, method, f"chrono_{sel[method]['tag']}", 0))
        if not has(sc, ["cal", "test"] + [f"chrono_{f}" for f in FAMS_MAIN]):
            continue
        cal_s, test_s = sc["cal"][0], sc["test"][0]
        n_cal = len(cal_s)
        stream_t = np.concatenate([sd.splits["cal"], test_t])
        stream_s = np.concatenate([cal_s, test_s])
        week = (test_t - test_t.min()) // (7 * 96)
        fixed = conformal_pvalues(cal_s, test_s) <= alpha
        rolling = np.zeros(len(test_t), bool)
        for w in np.unique(week):
            m = week == w
            start = test_t[m].min()
            ref = stream_s[stream_t < start][-n_cal:]
            rolling[m] = conformal_pvalues(ref, test_s[m]) <= alpha
            weekly.append({"system": system, "method": method, "week": int(w), "fpr_fixed": float(fixed[m].mean()),
                           "fpr_rolling": float(rolling[m].mean()), "n": int(m.sum())})
        pos = np.concatenate([sc[f"chrono_{f}"][0] for f in FAMS_MAIN])
        pos_t = np.concatenate([sd.sets[f"chrono_{f}"].idx for f in FAMS_MAIN])
        week_p = (pos_t - test_t.min()) // (7 * 96)
        tpr_roll = []
        for w in np.unique(week_p):
            start = test_t[week == w].min() if (week == w).any() else pos_t[week_p == w].min()
            ref = stream_s[stream_t < start][-n_cal:]
            tpr_roll.append(conformal_pvalues(ref, pos[week_p == w]) <= alpha)
        y = np.r_[np.zeros(len(test_s)), np.ones(len(pos))]
        summ.append({"system": system, "method": method, "auroc": float(roc_auc_score(y, np.r_[test_s, pos])),
                     "fpr_fixed": float(fixed.mean()), "fpr_rolling": float(rolling.mean()),
                     "tpr_fixed": float((conformal_pvalues(cal_s, pos) <= alpha).mean()),
                     "tpr_rolling": float(np.concatenate(tpr_roll).mean()), "n_test": int(len(test_s)),
                     "n_cal": n_cal, "weeks": int(len(np.unique(week))),
                     "max_week_fpr_fixed": float(max(r["fpr_fixed"] for r in weekly if r["method"] == method and r["system"] == system)),
                     "max_week_fpr_rolling": float(max(r["fpr_rolling"] for r in weekly if r["method"] == method and r["system"] == system))})
    return weekly, summ


# --------------------------------------------------------------------------- ablation

@torch.no_grad()
def vigil_raw(det, inp, batch: int = 96) -> tuple[np.ndarray, np.ndarray]:
    """Squared raw residuals (z - mu)^2 and predicted log-variances of every channel."""
    m = det.mcfg
    passes, owner = inference_passes(det.grid, m["masking"], m["forecast_pass"], 0)
    own_ch = torch.as_tensor(owner[det.grid.ch_bus])
    ch_bus = torch.as_tensor(det.grid.ch_bus)
    pm = torch.from_numpy(passes)
    n_pass = passes.shape[0]
    d2 = np.empty(inp.zc.shape, dtype=np.float32)
    lvs = np.empty(inp.zc.shape, dtype=np.float32)
    for s in range(0, len(inp.idx), batch):
        sl = slice(s, s + batch)
        idx = inp.idx[sl]
        zc, occ, zh, oh, cal_h, cal_c = det._tensors(idx, det.scaler(inp.zc[sl]), None,
                                                    det.scaler(history(inp.zsrc, idx, det.window)), None)
        nb = zc.shape[0]
        rep = lambda a: a.repeat_interleave(n_pass, 0)  # noqa: E731
        bm = pm.repeat(nb, 1)
        hh = [None if a is None else rep(a) for a in det.net.encode_history(zh, oh, cal_h)]
        vis = rep(occ) * (~bm)[:, ch_bus].float()
        base = det.base_tensor(rep(zc) * vis, rep(zh), rep(cal_c))
        mu, lv, _, _ = det.net(rep(zc), rep(occ), bm, None, None, None, rep(cal_c), hh, base)
        r = ((rep(zc) - mu) ** 2).view(nb, n_pass, -1)
        lvv = lv.view(nb, n_pass, -1)
        sel = own_ch.view(1, 1, -1).expand(nb, 1, -1)
        d2[sl] = torch.gather(r, 1, sel).squeeze(1).numpy()
        lvs[sl] = torch.gather(lvv, 1, sel).squeeze(1).numpy()
    return d2, lvs


def ablation(alpha: float) -> list:
    system = "case118"
    cfg = load_config(system)
    q = cfg["score"]["topq"]
    sel = load_json(results_dir() / "selected.json")[system]["VIGIL"]
    rows = []
    sets = ["cal", "test"] + [f"test_{f}" for f in FAMS_MAIN]

    def add(variant, seed, sc, extra=None):
        if not has(sc, sets):
            return
        pos = np.concatenate([sc[f"test_{f}"][0] for f in FAMS_MAIN])
        st = np.concatenate([sc[f"test_{f}"][0] for f in STEALTHY])
        m = detection_metrics(sc["cal"][0], sc["test"][0], pos, alpha)
        m_st = detection_metrics(sc["cal"][0], sc["test"][0], st, alpha)
        rows.append({"variant": variant, "seed": seed, **m, "auroc_st": m_st["auroc"], **(extra or {})})

    def nll(meth, tag, seed):
        path = model_path(system, meth, tag, seed)
        if not path.exists():
            return {}
        info = torch.load(path, weights_only=False)["info"]
        return {"val_nll": float(info["best_val"])} if "best_val" in info and info["best_val"] is not None else {}

    variants = ["full", "gnn-only", "linear", "linear-spatial"] + list(exp.exp_cfg()["ablation118"]["variants"])
    for seed in (0, 1, 2):
        for variant in variants:
            meth, tag = {"full": ("VIGIL", sel["tag"]), "gnn-only": ("VIGIL", "gnn"),
                         "linear": ("VIGIL-linear", "c1"), "linear-spatial": ("VIGIL-linear", "spatial")}.get(
                variant, ("VIGIL", f"abl_{variant}"))
            sc = load_scores(score_path(system, meth, tag, seed))
            add(variant, seed, sc, nll(meth, tag, seed) if meth == "VIGIL" else None)
            if variant == "full" and has(sc, sets):
                for how in ("max", "sum"):
                    agg = {n: (aggregate(sc[n][1], how, q), sc[n][1]) for n in sets}
                    add(f"agg-{how}", seed, agg)
        # constant per-channel variance (validation residuals) on the reference model, post hoc
        path = model_path(system, "VIGIL", sel["tag"], seed)
        cache = data_dir() / "scores" / system / "VIGIL" / f"constvar_{sel['tag']}_s{seed}.npz"
        if path.exists() and seed == 0:
            if cache.exists():
                with np.load(cache) as d:
                    sc = {n: (d[f"{n}__g"], d[f"{n}__b"]) for n in sets}
            else:
                det = torch.load(path, weights_only=False)["detector"]
                sd = load_system(system, cfg)
                d2v, _ = vigil_raw(det, make_input(sd, "val"))
                var = np.maximum(d2v.mean(axis=0), 1e-8)
                onehot = np.zeros((det.grid.n_channels, det.grid.n), dtype=np.float32)
                onehot[np.arange(det.grid.n_channels), det.grid.ch_bus] = 1.0
                cnt = onehot.sum(0)
                sc, arrays = {}, {}
                for n in sets:
                    d2, _ = vigil_raw(det, make_input(sd, n))
                    bus = ((d2 / var) @ onehot) / cnt
                    sc[n] = (aggregate(bus, "topq", q), bus)
                    arrays[f"{n}__g"], arrays[f"{n}__b"] = sc[n]
                np.savez(cache, **arrays)
            add("const-var", seed, sc)
    return rows


# --------------------------------------------------------------------------- selection, stealth

def selection() -> list:
    df = pd.read_csv(results_dir() / "selection.csv")
    rows = []
    for system, grp in df[df.method == "VIGIL"].groupby("system"):
        by_auc = grp.sort_values(["auroc", "tag"], ascending=[False, True]).iloc[0]
        by_nll = grp.sort_values(["best_val", "tag"], ascending=[True, True]).iloc[0]
        rows.append({"system": system, "runs": int(len(grp)), "by_auroc": by_auc["tag"], "by_nll": by_nll["tag"],
                     "auroc_of_nll_pick": float(by_nll["auroc"]), "auroc_of_auc_pick": float(by_auc["auroc"]),
                     "nll_of_nll_pick": float(by_nll["best_val"])})
    return rows


def linear_val_nll(system: str) -> dict:
    """Validation NLL of VIGIL-linear (Gaussian with its per-channel residual variance) and of
    VIGIL (predicted variances) on the whole validation split, standardized units."""
    cfg = load_config(system)
    sd = load_system(system, cfg)
    sel = load_json(results_dir() / "selected.json")[system]["VIGIL"]
    inp = make_input(sd, "val")
    lin = torch.load(model_path(system, "VIGIL-linear", "c1", 0), weights_only=False)["detector"]
    zc = lin.scaler(inp.zc)
    zh = lin.scaler(history(inp.zsrc, inp.idx, lin.window))
    pred = lin.base.predict(zc, zh, calendar(inp.idx, lin.window)[1])
    r2 = ((zc - pred) / lin.sigma) ** 2
    nll_lin = float(0.5 * (r2 + np.log(lin.sigma ** 2)[None, :]).mean())
    det = torch.load(model_path(system, "VIGIL", sel["tag"], 0), weights_only=False)["detector"]
    d2, lv = vigil_raw(det, inp)
    nll_vig = float(0.5 * (lv + d2 * np.exp(-lv)).mean())
    return {"system": system, "nll_vigil": nll_vig, "nll_linear": nll_lin}


def stealth_bound(system: str) -> list:
    cfg = load_config(system)
    dcfg = cfg["data"]
    sd = load_system(system, cfg)
    rows = []
    for fam in ("F1", "F1R", "F2", "F3", "F6"):
        aset = sd.sets[f"test_{fam}"]
        z = sd.tel.z[aset.idx].astype(np.float64)
        s0 = noise_sigma(z, sd.tel.grid.ch_type, dcfg["noise_rel"], dcfg["noise_floor_pq"], dcfg["noise_vm"])
        s1 = noise_sigma(aset.za.astype(np.float64), sd.tel.grid.ch_type, dcfg["noise_rel"],
                         dcfg["noise_floor_pq"], dcfg["noise_vm"])
        r2 = (s0 / s1) ** 2
        tv = 0.5 * np.sqrt(np.maximum((r2 - 1.0 - np.log(r2)).sum(axis=1), 0.0))
        rows.append({"system": system, "family": fam, "tv_median": float(np.median(tv)),
                     "tv_p95": float(np.quantile(tv, 0.95)), "tv_max": float(tv.max()),
                     "frac_below_0.05": float((tv < 0.05).mean())})
    return rows


# --------------------------------------------------------------------------- sensitivity, calibration

E3_RHO = (0.05, 0.1, 0.2, 0.3, 0.5)
E3_TAU = (0.1, 0.2, 0.3, 0.4, 0.5)


def sensitivity(runs: dict, alpha: float) -> list:
    rows = []
    names = [f"e3rho_{k}" for k in range(5)] + [f"e3tau_{k}" for k in range(5)]
    for label, by in runs.items():
        for seed in (0, 1, 2):
            sc = by.get(seed)
            if sc is None or not has(sc, names) or (label in DETERMINISTIC and seed != 0):
                continue
            for kind, values in (("rho", E3_RHO), ("tau", E3_TAU)):
                for k, v in enumerate(values):
                    p = conformal_pvalues(sc["cal"][0], sc[f"e3{kind}_{k}"][0])
                    rows.append({"method": label, "seed": seed, "kind": kind, "value": v,
                                 "tpr": float((p <= alpha).mean())})
    return rows


def calibration(runs: dict, sd, alphas) -> list:
    """FPR on clean test steps against alpha: conformal thresholds, and native rules."""
    from scipy.stats import chi2, norm
    rows = []
    n_neg = len(sd.splits["test"])
    for label, by in runs.items():
        for seed in (0, 1, 2):
            sc = by.get(seed)
            if sc is None or (label in DETERMINISTIC and seed != 0):
                continue
            neg = sc["test"][0]
            for a in alphas:
                row = {"method": label, "seed": seed, "alpha": a, "n": n_neg}
                rows.append({**row, "variant": "conformal",
                             "fpr": float((conformal_pvalues(sc["cal"][0], neg) <= a).mean())})
                if label == "VIGIL":
                    old = load_scores(score_path("case118", "VIGIL", model_index("case118")["VIGIL"][1], seed))
                    if "trainsub" in old:
                        thr = np.quantile(old["trainsub"][0], 1.0 - a)
                        rows.append({**row, "variant": "train-quantile", "fpr": float((neg > thr).mean())})
                if label == "BDD":
                    dof = sd.tel.grid.n_channels - (2 * sd.tel.grid.n - 1)
                    rows.append({**row, "variant": "native", "fpr": float((neg > chi2.ppf(1.0 - a, dof)).mean())})
                if label == "CR-GAE" and "val" in sc:
                    v = sc["val"][0]
                    thr = v.mean() + norm.ppf(1.0 - a) * v.std()
                    rows.append({**row, "variant": "native", "fpr": float((neg > thr).mean())})
    return rows


# --------------------------------------------------------------------------- mechanism

CH_TYPES = ("P", "Q", "V", "Pf", "Qf", "Pt", "Qt")


def channel_type_slices(grid) -> dict[str, slice]:
    n, m = grid.n, grid.m
    bounds = [0, n, 2 * n, 3 * n, 3 * n + m, 3 * n + 2 * m, 3 * n + 3 * m, 3 * n + 4 * m]
    return {t: slice(bounds[k], bounds[k + 1]) for k, t in enumerate(CH_TYPES)}


def mechanism(system: str) -> list:
    """Mean squared standardized residual per channel type (VIGIL and VIGIL-linear, seed 0)
    on clean test steps and on every attacked test family."""
    cfg = load_config(system)
    sd = load_system(system, cfg)
    sel = load_json(results_dir() / "selected.json")[system]["VIGIL"]
    sl = channel_type_slices(sd.tel.grid)
    rows = []
    det = torch.load(model_path(system, "VIGIL", sel["tag"], 0), weights_only=False)["detector"]
    lin = torch.load(model_path(system, "VIGIL-linear", "c1", 0), weights_only=False)["detector"]
    for name in ["test"] + [f"test_{f}" for f in FAMS_ALL]:
        inp = make_input(sd, name)
        r2_v = det.residuals(inp)["sp"]
        zc = lin.scaler(inp.zc)
        zh = lin.scaler(history(inp.zsrc, inp.idx, lin.window))
        r2_l = ((zc - lin.base.predict(zc, zh, calendar(inp.idx, lin.window)[1])) / lin.sigma) ** 2
        for model, r2 in (("VIGIL", r2_v), ("VIGIL-linear", r2_l)):
            rows.append({"system": system, "model": model, "set": name,
                         **{t: float(r2[:, s].mean()) for t, s in sl.items()}})
    return rows


# --------------------------------------------------------------------------- main

def main(parts: list[str], systems: list[str]) -> None:
    log = get_logger("metrics", "metrics.log")
    cfg0 = load_config("case118")
    alpha, q = cfg0["conformal"]["alpha"], cfg0["conformal"]["q_fdr"]
    acc: dict[str, list] = {}

    def put(key, rows):
        acc.setdefault(key, []).extend(rows)

    for system in systems:
        cfg = load_config(system)
        need = {"detection", "bootstrap", "bands", "operator", "localization", "episodes", "sensitivity",
                "calibration"} & set(parts)
        if need:
            sd = load_system(system, cfg)
            runs = load_runs(system)
            log.info("%s methods: %s", system, {k: sorted(v) for k, v in runs.items()})
        if "detection" in parts:
            d, f = detection(system, runs, alpha)
            put("detection", d)
            put("family", f)
        if "bootstrap" in parts:
            put("bootstrap", bootstrap(system, runs, sd, cfg["eval"]["bootstrap"]))
        if "bands" in parts or "operator" in parts:
            b, o = bands_and_operator(system, runs, sd, alpha)
            put("bands", b)
            put("operator", o)
        if "localization" in parts:
            a, k, c = localization(system, runs, sd, alpha, q)
            put("localization", a)
            put("localization_k", k)
            put("localization_clean", c)
        if "sensitivity" in parts and system == "case118":
            put("sensitivity", sensitivity(runs, alpha))
        if "calibration" in parts and system == "case118":
            put("calibration", calibration(runs, sd, cfg0["conformal"]["alphas"]))
        if "episodes" in parts:
            e, s = episodes(system, runs, sd, alpha)
            put("episodes", e)
            put("episodes_summary", s)
        if "chrono" in parts:
            w, s = chrono(system, alpha)
            put("chrono_weekly", w)
            put("chrono", s)
        if "stealth" in parts:
            put("stealth", stealth_bound(system))
        if "selection" in parts:
            put("nll_compare", [linear_val_nll(system)])
        if "mechanism" in parts:
            put("mechanism", mechanism(system))
    if "ablation" in parts:
        put("ablation", ablation(alpha))
    if "selection" in parts:
        put("selection_nll", selection())
    for key, rows in acc.items():
        df = pd.DataFrame(rows)
        path = out_dir() / f"{key}.csv"
        if path.exists() and "system" in df.columns and key not in ("selection_nll", "ablation"):
            old = pd.read_csv(path)
            if "system" in old.columns:
                # keep the rows of the systems that were not recomputed in this run
                df = pd.concat([old[~old.system.isin(systems)], df], ignore_index=True)
        df.to_csv(path, index=False)
        log.info("wrote %s (%d rows)", key, len(df))
    if "bands" in parts:
        prev = out_dir() / "fpr_bands.json"
        bands = load_json(prev)["bands"] if prev.exists() else {}
        for system in systems:
            sp = load_system(system, load_config(system)).splits
            n_cal, n_test = len(sp["cal"]), len(sp["test"])
            bands[system] = {"n_cal": n_cal, "n_test": n_test, "binomial": list(binomial_interval(n_test, alpha)),
                             "calibration_aware": list(calibration_aware_interval(n_cal, n_test, alpha))}
        save_json({"alpha": alpha, "bands": bands}, out_dir() / "fpr_bands.json")


ALL_PARTS = ["detection", "bootstrap", "bands", "operator", "localization", "episodes", "chrono",
             "ablation", "selection", "stealth", "mechanism", "sensitivity", "calibration"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=ALL_PARTS)
    ap.add_argument("--systems", nargs="*", default=list(SYSTEMS))
    args = ap.parse_args()
    torch.set_num_threads(1)
    main(args.only, args.systems)
