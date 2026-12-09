"""Per-prediction explanations.

For tree boosters the contributions are exact TreeSHAP values computed by the booster itself (LightGBM
`pred_contrib`, XGBoost `pred_contribs`), so serving does not need the `shap` package. For logistic regression the
contribution of a feature is coefficient x standardised value. Contributions are in log-odds of the *uncalibrated*
model; calibration is a monotone map applied afterwards, so the ranking of reasons is unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV


def base_pipeline(est):
    """The fitted feature pipeline + model inside a CalibratedClassifierCV(ensemble=False), or `est` itself."""
    if isinstance(est, CalibratedClassifierCV):
        return est.calibrated_classifiers_[0].estimator
    return est


def transform(pipe, X: pd.DataFrame) -> pd.DataFrame:
    """Run X through every step except the model (samplers such as SMOTE are skipped at transform time)."""
    Z = X
    for _, step in pipe.steps[:-1]:
        if hasattr(step, "fit_resample") or step is None or step == "passthrough":
            continue
        Z = step.transform(Z)
    return Z if isinstance(Z, pd.DataFrame) else pd.DataFrame(Z)


def contributions(est, X: pd.DataFrame) -> pd.DataFrame | None:
    """Per-row feature contributions (log-odds), columns = model input features. None if unsupported."""
    pipe = base_pipeline(est)
    model = pipe.steps[-1][1]
    Z = transform(pipe, X)
    kind = type(model).__name__
    if kind == "LGBMClassifier":
        c = model.booster_.predict(Z, pred_contrib=True)[:, :-1]
    elif kind == "XGBClassifier":
        import xgboost as xgb

        c = model.get_booster().predict(xgb.DMatrix(Z), pred_contribs=True)[:, :-1]
    elif kind == "LogisticRegression":
        c = Z.to_numpy(dtype=float) * model.coef_[0]
    else:
        try:
            import shap
        except ImportError:
            return None
        sv = shap.TreeExplainer(model).shap_values(Z)
        c = sv[1] if isinstance(sv, list) else (sv[..., 1] if np.ndim(sv) == 3 else sv)
    return pd.DataFrame(c, columns=list(Z.columns), index=X.index)


def top_reasons(est, X: pd.DataFrame, k: int = 5) -> list[list[dict]]:
    contrib = contributions(est, X)
    if contrib is None:
        return [[] for _ in range(len(X))]
    pipe = base_pipeline(est)
    Z = transform(pipe, X)
    out = []
    for i in range(len(X)):
        row = contrib.iloc[i]
        idx = row.abs().sort_values(ascending=False).index[:k]
        out.append(
            [
                {
                    "feature": f,
                    "contribution_log_odds": round(float(row[f]), 4),
                    "model_input_value": round(float(Z.iloc[i][f]), 4),
                    "direction": "raises risk" if row[f] > 0 else "lowers risk",
                }
                for f in idx
            ]
        )
    return out
