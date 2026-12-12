"""Metrics, confidence intervals and paired tests for rare-failure detection.

Accuracy is meaningless at 3-7 % prevalence (always predicting "pass" scores 93 %+), so the experiments report:
- PR-AUC (average precision): ranking quality on the rare class; a random ranking scores the prevalence.
- Recall at a fixed false-alarm rate: of the real failures, how many are flagged when at most X % of good units are.
- Brier score / expected calibration error: whether a predicted 0.3 really means about 30 %.
- Expected cost (engineer-minutes per 1000 units) at the alert threshold, under the stated cost assumptions.

Uncertainty: stratified bootstrap (positives and negatives resampled separately, so every resample has failures).
Paired comparisons reuse the same resamples for both models, which is what makes them paired.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

Metric = Callable[[np.ndarray, np.ndarray], float]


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
    order = np.argsort(p, kind="stable")
    bins = np.array_split(order, n_bins)
    return float(sum(len(b) / len(p) * abs(p[b].mean() - y[b].mean()) for b in bins if len(b)))


def pr_auc(y, p) -> float:
    """Average precision, identical to `sklearn.metrics.average_precision_score` (tied scores form one step).

    Written in NumPy because the bootstrap calls it hundreds of thousands of times and scikit-learn's input
    validation dominated the run time; `tests/test_metrics.py` checks equality with scikit-learn."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return float(average_precision_score(y, p))  # undefined; keep scikit-learn's behaviour and warning
    order = np.argsort(-p, kind="mergesort")
    ys, ps = y[order] == 1, p[order]
    last = np.r_[np.flatnonzero(np.diff(ps)), len(ps) - 1]  # last index of each distinct score
    tps = np.cumsum(ys)[last]
    precision = tps / (last + 1)
    recall = tps / n_pos
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def roc_auc(y, p) -> float:
    """ROC-AUC via the Mann-Whitney rank statistic (ties count one half); equals `sklearn.metrics.roc_auc_score`."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    pos = y == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float(roc_auc_score(y, p))  # raises, as scikit-learn does
    ranks = rankdata(p)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def score(y, p, fpr: float = 0.05) -> dict:
    return {
        "pr_auc": pr_auc(y, p),
        "roc_auc": roc_auc(y, p),
        "recall_at_fpr": recall_at_fpr(y, p, fpr),
        "brier": float(np.mean((np.clip(p, 0, 1) - np.asarray(y)) ** 2)),
        "ece": expected_calibration_error(y, p),
    }


# ---------------------------------------------------------------- cost


def cost_per_1000(y, alarm, costs: dict) -> float:
    y, alarm = np.asarray(y), np.asarray(alarm, dtype=bool)
    fn = int((~alarm & (y == 1)).sum())
    fp = int((alarm & (y == 0)).sum())
    return (costs["missed_failure"] * fn + costs["false_alarm"] * fp) / len(y) * 1000


def trivial_cost_per_1000(y, costs: dict) -> float:
    """Cost of the better of 'never alarm' and 'always alarm'."""
    y = np.asarray(y)
    return min(cost_per_1000(y, np.zeros(len(y), bool), costs), cost_per_1000(y, np.ones(len(y), bool), costs))


def cost_curve(y, p, costs: dict):
    """Expected cost per 1000 units for every candidate threshold (alarm when p >= t)."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    thresholds = np.unique(np.concatenate([p, [np.inf]]))
    pos_s, neg_s = np.sort(p[y == 1]), np.sort(p[y == 0])
    fn = np.searchsorted(pos_s, thresholds, side="left")  # positives below t are missed
    fp = len(neg_s) - np.searchsorted(neg_s, thresholds, side="left")  # negatives at or above t alarm
    cost = (costs["missed_failure"] * fn + costs["false_alarm"] * fp) / len(p) * 1000
    return thresholds, cost


def cost_threshold(y, p, costs: dict) -> float:
    """Threshold minimising expected cost; the midpoint to the next lower score, for stability."""
    thresholds, cost = cost_curve(y, p, costs)
    t = thresholds[int(np.argmin(cost))]
    if not np.isfinite(t):
        return float(np.max(p)) + 1e-9  # never alarm
    lower = np.asarray(p)[np.asarray(p) < t]
    return float((t + lower.max()) / 2) if len(lower) else float(t)


def confusion_at(y, p, threshold: float, costs: dict) -> dict:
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
        "cost_min_per_1000": round(cost_per_1000(y, alarm, costs), 1),
        "cost_never_alarm_min_per_1000": round(cost_per_1000(y, np.zeros(len(y), bool), costs), 1),
        "cost_always_alarm_min_per_1000": round(cost_per_1000(y, np.ones(len(y), bool), costs), 1),
    }


# ---------------------------------------------------------------- bootstrap


def boot_indices(y, n: int, seed: int) -> list[np.ndarray]:
    """Stratified bootstrap resamples (positives and negatives resampled separately)."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    return [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(n)]


def _ci(vals, alpha: float = 0.05) -> list[float]:
    lo, hi = np.quantile(np.asarray(vals, dtype=float), [alpha / 2, 1 - alpha / 2])
    return [float(lo), float(hi)]


def bootstrap_ci(y, p, fn: Metric, idx: list[np.ndarray]) -> list[float]:
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    return _ci([fn(y[i], p[i]) for i in idx])


def paired_bootstrap(y, p_a, p_b, fn: Metric, idx: list[np.ndarray]) -> dict:
    """Difference fn(a) - fn(b) on the same resamples. Two-sided p-value for 'no difference'."""
    y, a, b = np.asarray(y), np.asarray(p_a, dtype=float), np.asarray(p_b, dtype=float)
    d = np.array([fn(y[i], a[i]) - fn(y[i], b[i]) for i in idx])
    p = 2 * min(np.mean(d <= 0), np.mean(d >= 0))
    return {"delta": float(fn(y, a) - fn(y, b)), "ci95": _ci(d), "p_value": float(max(min(p, 1.0), 1 / len(idx)))}


def cost_vs_trivial(y, p, threshold: float, costs: dict, idx: list[np.ndarray]) -> dict:
    """Model cost minus the better trivial policy's cost (negative = the model saves minutes), with a CI.
    The trivial policy is re-chosen in every resample, which is the conservative comparison."""
    y, alarm = np.asarray(y), np.asarray(p) >= threshold
    d = np.array([cost_per_1000(y[i], alarm[i], costs) - trivial_cost_per_1000(y[i], costs) for i in idx])
    return {"delta_min_per_1000": float(cost_per_1000(y, alarm, costs) - trivial_cost_per_1000(y, costs)), "ci95": _ci(d)}


def paired_cost(y, alarm_a, alarm_b, costs: dict, idx: list[np.ndarray]) -> dict:
    """Cost of policy a minus policy b, minutes per 1000 units, on the same resamples (negative = a is cheaper)."""
    y, a, b = np.asarray(y), np.asarray(alarm_a, bool), np.asarray(alarm_b, bool)
    d = np.array([cost_per_1000(y[i], a[i], costs) - cost_per_1000(y[i], b[i], costs) for i in idx])
    return {"delta_min_per_1000": float(cost_per_1000(y, a, costs) - cost_per_1000(y, b, costs)), "ci95": _ci(d)}


def random_ranking_null(y, observed: float, n: int = 10000, seed: int = 0) -> dict:
    """PR-AUC of uniformly random rankings of the same test rows: expected value, central 95 % range and the one-sided
    p-value of the observed PR-AUC (with the +1 correction). For few positives the expected value lies above the
    prevalence, which is the PR-AUC of a constant score."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    v = np.array([pr_auc(y, rng.random(len(y))) for _ in range(n)])
    return {
        "expected_pr_auc": float(v.mean()),
        "range95": _ci(v),
        "p_value_one_sided": float((np.sum(v >= observed) + 1) / (n + 1)),
        "n_draws": n,
    }


def wilson(k: int, n: int, z: float = 1.959964) -> list[float]:
    """95 % Wilson score interval for a proportion k/n (used for realised recall and false-alarm rates)."""
    if n == 0:
        return [0.0, 1.0]
    ph = k / n
    centre = (ph + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(max(0.0, centre - half)), float(min(1.0, centre + half))]


def scored_with_ci(y, p, idx: list[np.ndarray], fpr: float = 0.05) -> dict:
    """Point estimates and 95 % bootstrap CIs for the ranking and calibration metrics."""
    s = score(y, p, fpr)
    out: dict[str, float | list[float]] = {k: float(v) for k, v in s.items()}
    fns: dict[str, Metric] = {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "recall_at_fpr": lambda a, b: recall_at_fpr(a, b, fpr),
        "brier": lambda a, b: float(np.mean((np.clip(b, 0, 1) - np.asarray(a)) ** 2)),
        "ece": expected_calibration_error,
    }
    for k, fn in fns.items():
        out[f"{k}_ci95"] = bootstrap_ci(y, p, fn, idx)
    return out
