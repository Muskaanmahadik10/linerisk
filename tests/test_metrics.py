import numpy as np
import pytest

from linerisk.metrics import (
    boot_indices,
    bootstrap_ci,
    confusion_at,
    cost_curve,
    cost_threshold,
    cost_vs_trivial,
    expected_calibration_error,
    paired_bootstrap,
    pr_auc,
    recall_at_fpr,
    roc_auc,
    score,
    scored_with_ci,
)

COSTS = {"missed_failure": 10.0, "false_alarm": 1.0}


@pytest.mark.parametrize("seed", range(20))
def test_fast_pr_auc_and_roc_auc_equal_scikit_learn(seed):
    from sklearn.metrics import average_precision_score, roc_auc_score

    rng = np.random.default_rng(seed)
    n = int(rng.integers(20, 400))
    y = (rng.random(n) < rng.uniform(0.03, 0.5)).astype(int)
    y[:2] = [0, 1]
    p = rng.random(n)
    if seed % 2:  # heavy ties, as isotonic calibration and heuristics produce
        p = np.round(p * 5) / 5
    assert pr_auc(y, p) == pytest.approx(average_precision_score(y, p), abs=1e-12)
    assert roc_auc(y, p) == pytest.approx(roc_auc_score(y, p), abs=1e-12)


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
    t = cost_threshold(y, p, COSTS)
    _, cost = cost_curve(y, p, COSTS)
    assert confusion_at(y, p, t, COSTS)["cost_min_per_1000"] == pytest.approx(cost.min(), abs=0.1)


def test_cost_threshold_never_alarm_when_alarms_never_pay():
    y = np.array([0] * 99 + [1])
    p = np.r_[np.linspace(0.5, 0.9, 99), [0.1]]  # the failure scores lowest: alarming only adds false alarms
    t = cost_threshold(y, p, COSTS)
    assert confusion_at(y, p, t, COSTS)["fp"] == 0


def test_confusion_counts_and_trivial_policies():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.6, 0.4, 0.9])
    c = confusion_at(y, p, 0.5, COSTS)
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (1, 1, 1, 1)
    assert c["cost_min_per_1000"] == pytest.approx((10 + 1) / 4 * 1000)
    assert c["cost_never_alarm_min_per_1000"] == pytest.approx(20 / 4 * 1000)
    assert c["cost_always_alarm_min_per_1000"] == pytest.approx(2 / 4 * 1000)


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


def test_stratified_bootstrap_keeps_class_counts():
    y = np.array([0] * 90 + [1] * 10)
    for idx in boot_indices(y, 50, 0):
        assert y[idx].sum() == 10 and len(idx) == 100


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(3)
    y = (rng.random(400) < 0.2).astype(int)
    p = np.clip(0.4 * y + rng.random(400) * 0.6, 0, 1)
    lo, hi = bootstrap_ci(y, p, pr_auc, boot_indices(y, 300, 0))
    assert lo <= pr_auc(y, p) <= hi


def test_paired_bootstrap_detects_real_difference_and_not_a_fake_one():
    rng = np.random.default_rng(4)
    y = (rng.random(1000) < 0.1).astype(int)
    good = np.clip(0.5 * y + rng.random(1000) * 0.6, 0, 1)
    noise = rng.random(1000)
    idx = boot_indices(y, 500, 0)
    real = paired_bootstrap(y, good, noise, pr_auc, idx)
    assert real["delta"] > 0 and real["ci95"][0] > 0 and real["p_value"] < 0.01
    same = paired_bootstrap(y, good, good + 1e-12, pr_auc, idx)
    assert same["p_value"] > 0.5


def test_cost_vs_trivial_negative_for_useful_model():
    rng = np.random.default_rng(5)
    y = (rng.random(2000) < 0.1).astype(int)
    p = np.clip(0.6 * y + rng.random(2000) * 0.5, 0, 1)
    r = cost_vs_trivial(y, p, cost_threshold(y, p, COSTS), COSTS, boot_indices(y, 200, 0))
    assert r["delta_min_per_1000"] < 0 and r["ci95"][1] < 0


def test_scored_with_ci_has_every_interval():
    rng = np.random.default_rng(6)
    y = (rng.random(300) < 0.2).astype(int)
    s = scored_with_ci(y, rng.random(300), boot_indices(y, 50, 0))
    for k in ("pr_auc", "roc_auc", "recall_at_fpr", "brier", "ece"):
        assert s[f"{k}_ci95"][0] <= s[f"{k}_ci95"][1]


def test_paired_cost_and_wilson():
    from linerisk.metrics import boot_indices, paired_cost, wilson

    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    costs = {"false_alarm": 1.0, "missed_failure": 10.0}
    a = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0], bool)  # perfect
    b = np.zeros(10, bool)  # never alarm: 2 misses -> 20 per 10 units = 2000 per 1000
    d = paired_cost(y, a, b, costs, boot_indices(y, 50, 0))
    assert d["delta_min_per_1000"] == -2000 and d["ci95"][1] <= 0
    lo, hi = wilson(27, 39)
    assert 0.53 < lo < 0.54 and 0.81 < hi < 0.82  # textbook Wilson interval for 27/39
    assert wilson(0, 10)[0] == 0.0 and wilson(0, 0) == [0.0, 1.0]


def test_random_ranking_null_is_above_prevalence_for_few_positives():
    from linerisk.metrics import random_ranking_null

    y = np.r_[np.ones(24), np.zeros(368)]
    rn = random_ranking_null(y, observed=0.078, n=2000, seed=0)
    assert 0.070 < rn["expected_pr_auc"] < 0.079 and rn["expected_pr_auc"] > 24 / 392
    assert 0.2 < rn["p_value_one_sided"] < 0.45
    assert random_ranking_null(y, observed=0.9, n=500, seed=0)["p_value_one_sided"] == 1 / 501
