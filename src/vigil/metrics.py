"""Detection metrics and the day-block bootstrap for AUROC differences."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from vigil.conformal import conformal_pvalues


def detection_metrics(cal: np.ndarray, neg: np.ndarray, pos: np.ndarray,
                      alpha: float) -> dict[str, float]:
    """AUROC, AUPRC, and conformal TPR and FPR at level alpha."""
    y = np.concatenate([np.zeros(len(neg)), np.ones(len(pos))])
    s = np.concatenate([neg, pos])
    p_neg = conformal_pvalues(cal, neg)
    p_pos = conformal_pvalues(cal, pos)
    return {"auroc": float(roc_auc_score(y, s)), "auprc": float(average_precision_score(y, s)),
            "tpr": float((p_pos <= alpha).mean()), "fpr": float((p_neg <= alpha).mean())}


def _weighted_auroc(neg: np.ndarray, pos: np.ndarray, w_neg: np.ndarray,
                    w_pos: np.ndarray) -> float:
    """AUROC with integer sample weights (bootstrap multiplicities), ties counted as 1/2."""
    s = np.concatenate([neg, pos])
    w = np.concatenate([w_neg, w_pos]).astype(np.float64)
    is_pos = np.concatenate([np.zeros(len(neg), bool), np.ones(len(pos), bool)])
    order = np.argsort(s, kind="mergesort")
    s, w, is_pos = s[order], w[order], is_pos[order]
    uniq, start = np.unique(s, return_index=True)
    w_n = np.add.reduceat(np.where(is_pos, 0.0, w), start)
    w_p = np.add.reduceat(np.where(is_pos, w, 0.0), start)
    cum_n = np.cumsum(w_n) - w_n
    total = (w_p * (cum_n + 0.5 * w_n)).sum()
    denom = w_n.sum() * w_p.sum()
    return float(total / denom) if denom > 0 else float("nan")


def day_block_bootstrap(neg_t: np.ndarray, pos_t: np.ndarray, scores_a: list[tuple],
                        scores_b: list[tuple], n_boot: int, seed: int,
                        steps_per_day: int = 96) -> dict[str, float]:
    """95% CI of AUROC(a) - AUROC(b) by resampling test days, averaged over seeds.

    scores_a and scores_b hold one (neg_scores, pos_scores) pair per seed, aligned with
    the time indices neg_t and pos_t.
    """
    rng = np.random.default_rng(seed)
    day_neg = neg_t // steps_per_day
    day_pos = pos_t // steps_per_day
    days = np.unique(np.concatenate([day_neg, day_pos]))
    pos_of_day = {d: i for i, d in enumerate(days)}
    dn = np.array([pos_of_day[d] for d in day_neg])
    dp = np.array([pos_of_day[d] for d in day_pos])
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        mult = np.bincount(rng.integers(0, len(days), len(days)), minlength=len(days))
        w_n, w_p = mult[dn], mult[dp]
        vals = [_weighted_auroc(a[0], a[1], w_n, w_p) - _weighted_auroc(c[0], c[1], w_n, w_p)
                for a, c in zip(scores_a, scores_b)]
        diffs[b] = np.mean(vals)
    point = np.mean([_weighted_auroc(a[0], a[1], np.ones(len(neg_t)), np.ones(len(pos_t)))
                     - _weighted_auroc(c[0], c[1], np.ones(len(neg_t)), np.ones(len(pos_t)))
                     for a, c in zip(scores_a, scores_b)])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(point), "lo": float(lo), "hi": float(hi),
            "excludes_zero": bool(lo > 0 or hi < 0)}
