"""Feature transformers. Every step is a scikit-learn transformer, so it is fitted inside each CV fold
(column drops, imputation statistics and correlation decisions never see the validation fold)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


def _as_frame(X, names=None) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X
    X = np.asarray(X, dtype=float)
    return pd.DataFrame(X, columns=names if names is not None else [f"x{i}" for i in range(X.shape[1])])


class DropSparseColumns(TransformerMixin, BaseEstimator):
    """Drop columns whose missing fraction in the training fold exceeds `max_missing`."""

    def __init__(self, max_missing: float = 0.5):
        self.max_missing = max_missing

    def fit(self, X, y=None):
        X = _as_frame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.missing_frac_ = X.isna().mean().to_numpy()
        self.keep_ = self.missing_frac_ <= self.max_missing
        return self

    def transform(self, X):
        check_is_fitted(self, "keep_")
        X = _as_frame(X, self.feature_names_in_)
        return X.loc[:, self.feature_names_in_[self.keep_]]

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_[self.keep_]


class CorrelationFilter(TransformerMixin, BaseEstimator):
    """Greedy filter: walk columns in order and drop any whose |Pearson r| with an already kept column exceeds
    `threshold`. Many SECOM sensors are near-duplicates; this removes them before the model sees them."""

    def __init__(self, threshold: float = 0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = _as_frame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.abs(np.corrcoef(X.to_numpy(dtype=float), rowvar=False))
        corr = np.nan_to_num(corr, nan=0.0)
        keep: list[int] = []
        for j in range(corr.shape[0]):
            if not keep or corr[j, keep].max() <= self.threshold:
                keep.append(j)
        self.keep_ = np.zeros(corr.shape[0], dtype=bool)
        self.keep_[keep] = True
        return self

    def transform(self, X):
        check_is_fitted(self, "keep_")
        X = _as_frame(X, self.feature_names_in_)
        return X.loc[:, self.feature_names_in_[self.keep_]]

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_[self.keep_]


AI4I_TYPE_CODE = {"L": 0, "M": 1, "H": 2}


PHYSICS_FEATURES = ("temp_diff_k", "power_w", "wear_x_torque")


class Ai4iFeatures(TransformerMixin, BaseEstimator):
    """Encode the product quality variant (L/M/H, ordered) and add physically motivated features: temperature
    difference (heat dissipation), mechanical power (power failure) and tool wear x torque (overstrain). These are
    the quantities the dataset's documentation says its failure modes depend on. `physics` selects which to add
    (True = all, False = none), so each can be ablated."""

    def __init__(self, physics: bool | tuple[str, ...] = True):
        self.physics = physics

    def _which(self) -> tuple[str, ...]:
        if self.physics is True:
            return PHYSICS_FEATURES
        if self.physics is False:
            return ()
        return tuple(f for f in PHYSICS_FEATURES if f in self.physics)

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = X.copy()
        X["machine_type"] = X["machine_type"].map(AI4I_TYPE_CODE).astype(float)
        which = self._which()
        if "temp_diff_k" in which:
            X["temp_diff_k"] = X["process_temp_k"] - X["air_temp_k"]
        if "power_w" in which:
            X["power_w"] = X["torque_nm"] * X["rotational_speed_rpm"] * 2 * np.pi / 60
        if "wear_x_torque" in which:
            X["wear_x_torque"] = X["tool_wear_min"] * X["torque_nm"]
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(list(self.feature_names_in_) + list(self._which()), dtype=object)


def missingness_summary(X: pd.DataFrame) -> dict:
    frac = X.isna().mean()
    nunique = X.nunique(dropna=True)
    return {
        "rows": int(X.shape[0]),
        "columns": int(X.shape[1]),
        "missing_cell_share": round(float(X.isna().to_numpy().mean()), 4),
        "columns_no_missing": int((frac == 0).sum()),
        "columns_missing_0_5pct": int(((frac > 0) & (frac <= 0.05)).sum()),
        "columns_missing_5_50pct": int(((frac > 0.05) & (frac <= 0.5)).sum()),
        "columns_missing_over_50pct": int((frac > 0.5).sum()),
        "columns_constant": int((nunique <= 1).sum()),
    }
