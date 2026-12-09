"""Metrics for rare-failure detection.

Accuracy is meaningless at 3-7 % prevalence (predicting "pass" always scores 93 %+), so the experiments report:
- PR-AUC (average precision): ranking quality on the rare class; a random model scores the prevalence.
- Recall at a fixed false-alarm rate: of the real failures, how many are flagged when at most X % of good units are.
- Brier score / expected calibration error: whether a predicted 0.3 really means about 30 %.
- Expected cost at the alert threshold, under stated costs for a missed failure and a false alarm.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def recall_at_fpr(y, p, fpr: float = 0.05) -> float:
    """Recall when the alarm threshold is set so that at most `fpr` of negatives score above it."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    neg = np.sort(p[y == 0])[::-1]
    k = int(np.floor(fpr * len(neg)))  # negatives allowed above the threshold
    thr = neg[k] if k < len(neg) else -np.inf  # alarm when p > thr: at most k negatives exceed it
    return float(np.mean(p[y == 1] > thr))


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    """ECE with equal-frequency bins (equal-width bins are almost all empty at low prevalence)."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    order = np.argsort(p)
    bins = np.array_split(order, n_bins)
    return float(sum(len(b) / len(p) * abs(p[b].mean() - y[b].mean()) for b in bins if len(b)))


def cost_curve(y, p, cost_fn: float, cost_fp: float):
    """Expected cost per 1000 units for every candidate threshold (alarm when p >= t)."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    thresholds = np.unique(np.concatenate([p, [np.inf]]))
    pos, neg = p[y == 1], p[y == 0]
    pos_s, neg_s = np.sort(pos), np.sort(neg)
    # missed failures: positives below t; false alarms: negatives at or above t
    fn = np.searchsorted(pos_s, thresholds, side="left")
    fp = len(neg_s) - np.searchsorted(neg_s, thresholds, side="left")
    cost = (cost_fn * fn + cost_fp * fp) / len(p) * 1000
    return thresholds, cost


def cost_threshold(y, p, cost_fn: float, cost_fp: float) -> float:
    """Threshold minimising expected cost; returned as the midpoint to the next lower score for stability."""
    thresholds, cost = cost_curve(y, p, cost_fn, cost_fp)
    i = int(np.argmin(cost))
    t = thresholds[i]
    if not np.isfinite(t):
        return 1.0
    lower = np.asarray(p)[np.asarray(p) < t]
    return float((t + lower.max()) / 2) if len(lower) else float(t)


def cost_at(y, p, threshold: float, cost_fn: float, cost_fp: float) -> dict:
    y, alarm = np.asarray(y), np.asarray(p) >= threshold
    tp, fp = int((alarm & (y == 1)).sum()), int((alarm & (y == 0)).sum())
    fn, tn = int((~alarm & (y == 1)).sum()), int((~alarm & (y == 0)).sum())
    return {
        "threshold": round(float(threshold), 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "recall": round(tp / max(tp + fn, 1), 3),
        "precision": round(tp / max(tp + fp, 1), 3),
        "false_alarm_rate": round(fp / max(fp + tn, 1), 3),
        "cost_per_1000": round((cost_fn * fn + cost_fp * fp) / len(y) * 1000, 1),
        "cost_never_alarm_per_1000": round(cost_fn * int((y == 1).sum()) / len(y) * 1000, 1),
        "cost_always_alarm_per_1000": round(cost_fp * int((y == 0).sum()) / len(y) * 1000, 1),
    }


def score(y, p, fpr: float = 0.05) -> dict:
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "recall_at_fpr": recall_at_fpr(y, p, fpr),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
    }


def bootstrap_ci(y, p, fn, n: int = 1000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI, resampling units with replacement (resamples without a positive are skipped)."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0 or y[idx].sum() == len(idx):
            continue
        vals.append(fn(y[idx], p[idx]))
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)
