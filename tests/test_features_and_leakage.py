"""Cleaning and selection must be learned from training rows only."""

import numpy as np
import pandas as pd
import pytest

from linerisk.data import AI4I_FAILURE_MODES
from linerisk.experiment import cv_splits, oof_predictions
from linerisk.features import Ai4iFeatures, CorrelationFilter, DropSparseColumns, missingness_summary
from linerisk.pipelines import build_secom, get_config, make_estimator, split


def test_drop_sparse_decided_on_training_rows():
    train = pd.DataFrame({"a": [1.0, np.nan, np.nan, np.nan], "b": [1.0, 2.0, 3.0, 4.0]})
    test = pd.DataFrame({"a": [1.0, 2.0], "b": [np.nan, np.nan]})  # test missingness must not matter
    t = DropSparseColumns(0.5).fit(train)
    assert list(t.transform(test).columns) == ["b"]


def test_correlation_filter_drops_near_duplicates():
    rng = np.random.default_rng(0)
    a = rng.normal(size=200)
    X = pd.DataFrame({"a": a, "a_copy": a * 2 + 0.001 * rng.normal(size=200), "b": rng.normal(size=200)})
    assert list(CorrelationFilter(0.95).fit(X).transform(X).columns) == ["a", "b"]


def test_imputer_statistics_come_from_training_fold_only(secom_ds):
    X, y = secom_ds.X, secom_ds.y
    tr = np.arange(0, 150)
    X_shift = X.copy()
    X_shift.iloc[150:, :] = 1e6  # validation rows: if they leaked into the medians we would see it
    pipe = build_secom(get_config("secom", "logreg_all"), pos_weight=5.0).fit(X_shift.iloc[tr], y.iloc[tr])
    kept = pipe.named_steps["drop_sparse"].get_feature_names_out()
    np.testing.assert_allclose(pipe.named_steps["impute"].statistics_, X.iloc[tr][kept].median().to_numpy())


def test_oof_predicts_every_row_once_per_repeat(secom_ds):
    splits = cv_splits(secom_ds.y, 3, 2)
    oof = oof_predictions(lambda: make_estimator("secom", "logreg_all", 5.0), secom_ds.X, secom_ds.y, splits, 3)
    assert oof.shape == (2, len(secom_ds.y))
    assert not np.isnan(oof).any()


def test_splits_preserve_order(secom_ds, ai4i_ds):
    for name, ds in (("secom", secom_ds), ("ai4i", ai4i_ds)):
        dev, test, desc = split(name, ds.y)
        assert dev.max() < test.min() and len(dev) + len(test) == len(ds.y)
        assert "ordered" in desc


def test_ai4i_inputs_exclude_failure_mode_flags(ai4i_ds):
    assert not set(AI4I_FAILURE_MODES) & set(ai4i_ds.X.columns)
    Z = Ai4iFeatures(physics=True).fit(ai4i_ds.X).transform(ai4i_ds.X)
    assert not set(AI4I_FAILURE_MODES) & set(Z.columns)
    row = ai4i_ds.X.iloc[0]
    assert Z["power_w"].iloc[0] == pytest.approx(row["torque_nm"] * row["rotational_speed_rpm"] * 2 * np.pi / 60)
    assert Z["temp_diff_k"].iloc[0] == pytest.approx(row["process_temp_k"] - row["air_temp_k"])
    assert set(Z["machine_type"].unique()) <= {0.0, 1.0, 2.0}


def test_missingness_summary_buckets(secom_ds):
    s = missingness_summary(secom_ds.X)
    assert s["columns_missing_over_50pct"] >= 1
    assert s["columns_constant"] >= 1
    assert (
        s["columns_no_missing"] + s["columns_missing_0_5pct"] + s["columns_missing_5_50pct"] + s["columns_missing_over_50pct"]
        == s["columns"]
    )
