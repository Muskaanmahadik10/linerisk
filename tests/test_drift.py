import numpy as np
import pandas as pd

from linerisk.drift import DriftReference, adversarial_auc, score_psi


def _df(rng, n, shift=0.0):
    return pd.DataFrame({"a": rng.normal(shift, 1, n), "b": rng.normal(0, 1, n)})


def test_psi_small_for_same_distribution_large_for_shift():
    rng = np.random.default_rng(0)
    ref = DriftReference.fit(_df(rng, 5000))
    same = ref.psi(_df(rng, 5000))
    shifted = ref.psi(_df(rng, 5000, shift=1.5))
    assert same.max() < 0.02
    assert shifted["a"] > 0.25 and shifted["b"] < 0.02


def test_missing_values_count_as_drift():
    rng = np.random.default_rng(1)
    ref = DriftReference.fit(_df(rng, 2000))
    new = _df(rng, 2000)
    new.loc[:1000, "b"] = np.nan  # a sensor stops reporting
    assert ref.psi(new)["b"] > 0.25


def test_report_and_categorical_columns_ignored():
    rng = np.random.default_rng(2)
    X = _df(rng, 500).assign(kind=["L"] * 500)
    ref = DriftReference.fit(X)
    assert "kind" not in ref.edges
    r = ref.report(_df(rng, 500, shift=2))
    assert r["features_large_shift"] == 1 and r["top"][0]["feature"] == "a"


def test_adversarial_auc_and_score_psi():
    rng = np.random.default_rng(3)
    assert adversarial_auc(_df(rng, 300), _df(rng, 300)) < 0.65
    assert adversarial_auc(_df(rng, 300), _df(rng, 300, shift=3)) > 0.95
    assert score_psi(rng.random(1000), rng.random(1000)) < 0.05
