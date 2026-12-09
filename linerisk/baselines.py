"""Non-ML rungs of the baseline ladder. Each behaves like a scikit-learn classifier so it goes through exactly the
same cross-validation, threshold and test code as the models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin


class SpcLimitCount(ClassifierMixin, BaseEstimator):
    """SPC-style domain heuristic: how many inputs are outside +/- `k` robust standard deviations of the *passing*
    training units? Robust sigma = 1.4826 x MAD. Missing values count as in-limits. Columns that are constant or
    more than half missing among passing units are ignored. Score in [0, 1] = share of inputs out of limits, with a
    tiny tie-break on the mean robust z so the ranking is not mostly ties."""

    def __init__(self, k: float = 3.0):
        self.k = k

    def fit(self, X: pd.DataFrame, y):
        Xn = X.select_dtypes("number")
        ok = Xn[np.asarray(y) == 0]
        med, mad = ok.median(), (ok - ok.median()).abs().median() * 1.4826
        keep = (mad > 0) & (ok.isna().mean() <= 0.5)
        self.columns_ = list(Xn.columns[keep.to_numpy()])
        self.median_, self.sigma_ = med[self.columns_].to_numpy(), mad[self.columns_].to_numpy()
        self.classes_ = np.array([0, 1])
        return self

    def decision(self, X: pd.DataFrame) -> np.ndarray:
        z = np.abs((X[self.columns_].to_numpy(dtype=float) - self.median_) / self.sigma_)
        z = np.nan_to_num(z, nan=0.0)
        return (z > self.k).mean(axis=1) * 0.999 + np.clip(z, 0, 10).mean(axis=1) / 10 * 0.001

    def predict_proba(self, X):
        s = self.decision(X)
        return np.column_stack([1 - s, s])

    def predict(self, X):
        return (self.decision(X) > 0).astype(int)


class Ai4iDocumentedRules(ClassifierMixin, BaseEstimator):
    """Reference, not a fair rung: the failure rules published in the AI4I 2020 documentation (heat dissipation,
    power, overstrain, tool wear window). They are close to the rules that generated the labels, so they show how
    much of the signal is recoverable from domain knowledge alone. Learns nothing from the training data.
    Score = rules violated (0-4) plus how close the nearest rule is, scaled into [0, 1]."""

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def decision(self, X: pd.DataFrame) -> np.ndarray:
        diff = X["process_temp_k"] - X["air_temp_k"]
        rpm, torque, wear = X["rotational_speed_rpm"], X["torque_nm"], X["tool_wear_min"]
        power = torque * rpm * 2 * np.pi / 60
        strain_limit = X["machine_type"].map({"L": 11000, "M": 12000, "H": 13000}).astype(float)
        closeness = np.column_stack(
            [
                np.clip(8.6 / diff.clip(lower=1e-6), 0, 1) * (rpm < 1380),  # heat dissipation
                np.clip(np.maximum(3500 / power.clip(lower=1e-6), power / 9000), 0, 1),  # power outside 3500-9000 W
                np.clip(wear * torque / strain_limit, 0, 1),  # overstrain
                np.clip(wear / 200, 0, 1),  # tool wear window starts at 200 min
            ]
        )
        violated = np.column_stack(
            [(diff < 8.6) & (rpm < 1380), (power < 3500) | (power > 9000), wear * torque > strain_limit, wear >= 200]
        ).sum(axis=1)
        return (violated + closeness.max(axis=1)) / 5

    def predict_proba(self, X):
        s = self.decision(X)
        return np.column_stack([1 - s, s])

    def predict(self, X):
        return (self.decision(X) >= 0.2).astype(int)
