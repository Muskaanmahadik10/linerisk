"""A simple drift check: Population Stability Index per feature against a training reference, plus adversarial
validation (can a classifier tell the reference period from the new period?).

PSI rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 large shift. These cut-offs are conventions
from credit scoring, not statistical tests; with small batches PSI is noisy.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

EPS = 1e-4


def _psi(ref_frac: np.ndarray, new_frac: np.ndarray) -> float:
    r, n = np.clip(ref_frac, EPS, None), np.clip(new_frac, EPS, None)
    return float(np.sum((n - r) * np.log(n / r)))


@dataclass
class DriftReference:
    """Quantile bin edges and bin shares of each feature in the reference (training) data. Missing values get
    their own bin, so a sensor that suddenly stops reporting shows up as drift."""

    edges: dict[str, list[float]] = field(default_factory=dict)
    shares: dict[str, list[float]] = field(default_factory=dict)

    @classmethod
    def fit(cls, X: pd.DataFrame, n_bins: int = 10) -> DriftReference:
        ref = cls()
        for c in X.select_dtypes("number").columns:  # categorical inputs are not binned
            v = X[c].to_numpy(dtype=float)
            finite = v[~np.isnan(v)]
            if len(np.unique(finite)) < 2:
                continue
            edges = np.unique(np.quantile(finite, np.linspace(0, 1, n_bins + 1)[1:-1]))
            ref.edges[c] = edges.tolist()
            ref.shares[c] = cls._shares(v, edges).tolist()
        return ref

    @staticmethod
    def _shares(v: np.ndarray, edges) -> np.ndarray:
        nan = np.isnan(v)
        counts = np.bincount(np.searchsorted(np.asarray(edges), v[~nan], side="right"), minlength=len(edges) + 1)
        counts = np.append(counts, nan.sum())  # last bin = missing
        return counts / max(len(v), 1)

    def psi(self, X: pd.DataFrame) -> pd.Series:
        out = {}
        for c, edges in self.edges.items():
            if c in X.columns:
                out[c] = _psi(np.asarray(self.shares[c]), self._shares(X[c].to_numpy(dtype=float), edges))
        return pd.Series(out, dtype=float).sort_values(ascending=False)

    def report(self, X: pd.DataFrame, top: int = 10) -> dict:
        s = self.psi(X)
        return {
            "rows": int(len(X)),
            "features_checked": int(len(s)),
            "features_moderate_shift": int(((s > 0.1) & (s <= 0.25)).sum()),
            "features_large_shift": int((s > 0.25).sum()),
            "top": [{"feature": k, "psi": round(float(v), 3)} for k, v in s.head(top).items()],
            "note": "PSI > 0.25 is a conventional 'large shift' flag, not a significance test; small batches are noisy.",
        }


def score_psi(ref_scores, new_scores, n_bins: int = 10) -> float:
    ref = DriftReference.fit(pd.DataFrame({"score": np.asarray(ref_scores, dtype=float)}), n_bins)
    return float(ref.psi(pd.DataFrame({"score": np.asarray(new_scores, dtype=float)})).get("score", 0.0))


def adversarial_auc(X_ref: pd.DataFrame, X_new: pd.DataFrame, seed: int = 0) -> float:
    """Cross-validated ROC-AUC of a classifier separating reference rows from new rows. ~0.5 = indistinguishable."""
    X = pd.concat([X_ref, X_new], ignore_index=True).select_dtypes("number")
    y = np.r_[np.zeros(len(X_ref)), np.ones(len(X_new))]
    clf = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        RandomForestClassifier(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=seed),
    )
    p = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))
