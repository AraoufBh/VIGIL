"""Benjamini-Hochberg localization on bus-level conformal p-values."""

from __future__ import annotations

import numpy as np


def benjamini_hochberg(pvals: np.ndarray, q: float) -> np.ndarray:
    """BH step-up rule applied row-wise; returns a boolean rejection mask of pvals' shape."""
    p = np.atleast_2d(pvals)
    n = p.shape[1]
    order = np.argsort(p, axis=1)
    sorted_p = np.take_along_axis(p, order, axis=1)
    below = sorted_p <= q * np.arange(1, n + 1)[None, :] / n
    k = np.where(below.any(axis=1), n - np.argmax(below[:, ::-1], axis=1), 0)
    reject_sorted = np.arange(n)[None, :] < k[:, None]
    reject = np.zeros_like(reject_sorted)
    np.put_along_axis(reject, order, reject_sorted, axis=1)
    return reject.reshape(np.shape(pvals))


def localization_metrics(flagged: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Mean bus-level precision, recall, F1, and false discovery proportion.

    Rows are alarmed attacked samples with at least one compromised bus. The FDP of an
    empty flagged set is zero, and its precision is counted as zero.
    """
    tp = (flagged & truth).sum(axis=1)
    n_flag = flagged.sum(axis=1)
    n_true = truth.sum(axis=1)
    prec = np.where(n_flag > 0, tp / np.maximum(n_flag, 1), 0.0)
    rec = tp / np.maximum(n_true, 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    fdp = np.where(n_flag > 0, (n_flag - tp) / np.maximum(n_flag, 1), 0.0)
    return {"precision": float(prec.mean()), "recall": float(rec.mean()), "f1": float(f1.mean()),
            "fdr": float(fdp.mean()), "n": int(len(tp))}
