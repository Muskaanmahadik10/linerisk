import numpy as np
import pytest

from linerisk.metrics import bootstrap_ci, cost_at, cost_curve, cost_threshold, expected_calibration_error, recall_at_fpr, score


def test_recall_at_fpr_respects_false_alarm_budget():
    y = np.array([0] * 100 + [1] * 10)
    p = np.r_[np.linspace(0, 0.5, 100), np.linspace(0.3, 0.9, 10)]
    r = recall_at_fpr(y, p, 0.05)
    thr = np.sort(p[:100])[::-1][5]
    assert (p[:100] > thr).sum() <= 5
    assert r == pytest.approx(np.mean(p[100:] > thr))


def test_recall_at_fpr_perfect_and_useless():
    y = np.array([0, 0, 0, 0, 1, 1])
    assert recall_at_fpr(y, np.array([0.1, 0.2, 0.3, 0.4, 0.9, 0.8]), 0.0) == 1.0
    assert recall_at_fpr(y, np.array([0.9, 0.9, 0.9, 0.9, 0.1, 0.1]), 0.0) == 0.0


def test_cost_threshold_minimises_cost():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.1).astype(int)
    p = np.clip(0.1 + 0.3 * y + rng.normal(0, 0.1, 2000), 0, 1)
    t = cost_threshold(y, p, 10, 1)
    _, cost = cost_curve(y, p, 10, 1)
    assert cost_at(y, p, t, 10, 1)["cost_per_1000"] == pytest.approx(cost.min(), abs=0.1)


def test_cost_at_counts_and_trivial_policies():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.6, 0.4, 0.9])
    c = cost_at(y, p, 0.5, 10, 1)
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (1, 1, 1, 1)
    assert c["cost_per_1000"] == pytest.approx((10 + 1) / 4 * 1000)
    assert c["cost_never_alarm_per_1000"] == pytest.approx(20 / 4 * 1000)
    assert c["cost_always_alarm_per_1000"] == pytest.approx(2 / 4 * 1000)


def test_ece_near_zero_when_calibrated():
    rng = np.random.default_rng(1)
    p = rng.random(20000)
    y = (rng.random(20000) < p).astype(int)
    assert expected_calibration_error(y, p) < 0.02
    assert expected_calibration_error(y, np.clip(p * 0.3, 0, 1)) > 0.2


def test_score_random_pr_auc_is_prevalence():
    rng = np.random.default_rng(2)
    y = (rng.random(20000) < 0.07).astype(int)
    s = score(y, rng.random(20000))
    assert s["pr_auc"] == pytest.approx(0.07, abs=0.01)
    assert s["roc_auc"] == pytest.approx(0.5, abs=0.02)


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(3)
    y = (rng.random(400) < 0.2).astype(int)
    p = np.clip(0.4 * y + rng.random(400) * 0.6, 0, 1)
    lo, hi = bootstrap_ci(y, p, lambda a, b: score(a, b)["pr_auc"], n=200)
    assert lo <= score(y, p)["pr_auc"] <= hi
