"""Model configurations. Each config builds a fresh, unfitted imbalanced-learn Pipeline, so cleaning, feature
selection and any resampling are refitted inside every training fold.

The hyperparameters are fixed, sensible defaults chosen before looking at results (no tuning loop), so the
comparison is between modelling choices, not tuning effort. That is a deliberate limitation."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from linerisk.config import N_JOBS, SEED
from linerisk.features import Ai4iFeatures, CorrelationFilter, DropSparseColumns


def _model(kind: str, balanced: bool, pos_weight: float):
    if kind == "logreg":
        return LogisticRegression(C=0.1, class_weight="balanced" if balanced else None, max_iter=5000)
    if kind == "random_forest":
        return RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample" if balanced else None, n_jobs=N_JOBS, random_state=SEED
        )
    if kind == "lightgbm":
        return LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=10,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.5,
            reg_lambda=1.0,
            scale_pos_weight=pos_weight if balanced else 1.0,
            random_state=SEED,
            n_jobs=N_JOBS,
            verbose=-1,
        )
    if kind == "xgboost":
        from xgboost import XGBClassifier  # optional dependency (experiments only)

        return XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=0.5,
            reg_lambda=1.0,
            scale_pos_weight=pos_weight if balanced else 1.0,
            eval_metric="aucpr",
            random_state=SEED,
            n_jobs=N_JOBS,
        )
    raise ValueError(kind)


def _selector(kind: str, k: int):
    if kind == "none":
        return None
    if kind == "anova":
        return SelectKBest(f_classif, k=k)
    if kind == "l1":
        return SelectFromModel(LogisticRegression(l1_ratio=1.0, solver="liblinear", C=0.05, class_weight="balanced", random_state=SEED))
    if kind == "lgbm_importance":
        return SelectFromModel(
            LGBMClassifier(
                n_estimators=100,
                learning_rate=0.1,
                num_leaves=15,
                colsample_bytree=0.5,
                class_weight="balanced",
                random_state=SEED,
                n_jobs=N_JOBS,
                verbose=-1,
            ),
            max_features=k,
            threshold=-float("inf"),
        )
    raise ValueError(kind)


@dataclass(frozen=True)
class Config:
    name: str
    model: str
    selector: str = "none"
    k: int = 40
    imbalance: str = "class_weight"  # class_weight | smote | none
    physics: bool = True  # AI4I only
    description: str = ""
    params: dict = field(default_factory=dict, compare=False, hash=False)

    def as_params(self) -> dict:
        return {"model": self.model, "selector": self.selector, "k": self.k, "imbalance": self.imbalance, "physics": self.physics}


def build_secom(cfg: Config, pos_weight: float) -> Pipeline:
    steps = [
        ("drop_sparse", DropSparseColumns(max_missing=0.5)),
        ("impute", SimpleImputer(strategy="median")),
        ("drop_constant", VarianceThreshold(0.0)),
        ("decorrelate", CorrelationFilter(threshold=0.95)),
        ("scale", StandardScaler()),
    ]
    sel = _selector(cfg.selector, cfg.k)
    if sel is not None:
        steps.append(("select", sel))
    if cfg.imbalance == "smote":
        steps.append(("smote", SMOTE(k_neighbors=5, random_state=SEED)))
    steps.append(("model", _model(cfg.model, cfg.imbalance == "class_weight", pos_weight)))
    return Pipeline(steps).set_output(transform="pandas")


def build_ai4i(cfg: Config, pos_weight: float) -> Pipeline:
    steps = [
        ("features", Ai4iFeatures(physics=cfg.physics)),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]
    if cfg.imbalance == "smote":
        steps.append(("smote", SMOTE(k_neighbors=5, random_state=SEED)))
    steps.append(("model", _model(cfg.model, cfg.imbalance == "class_weight", pos_weight)))
    return Pipeline(steps).set_output(transform="pandas")


SECOM_CONFIGS = [
    Config("logreg_all", "logreg", description="Logistic regression (L2), all cleaned features"),
    Config("logreg_anova40", "logreg", "anova", 40, description="Logistic regression on the 40 best ANOVA-F features"),
    Config("logreg_l1select", "logreg", "l1", description="Logistic regression on L1-selected features"),
    Config("rf_all", "random_forest", description="Random forest, all cleaned features"),
    Config("lgbm_all", "lightgbm", description="LightGBM, all cleaned features"),
    Config("lgbm_anova40", "lightgbm", "anova", 40, description="LightGBM on the 40 best ANOVA-F features"),
    Config("lgbm_imp40", "lightgbm", "lgbm_importance", 40, description="LightGBM on its own top-40 importance features"),
    Config("lgbm_smote", "lightgbm", imbalance="smote", description="LightGBM, SMOTE oversampling instead of class weights"),
    Config("lgbm_unweighted", "lightgbm", imbalance="none", description="LightGBM, no imbalance handling"),
    Config("xgb_all", "xgboost", description="XGBoost, all cleaned features"),
]

AI4I_CONFIGS = [
    Config("logreg_raw", "logreg", physics=False, description="Logistic regression, 6 raw inputs"),
    Config("logreg_physics", "logreg", physics=True, description="Logistic regression, raw + 3 physics features"),
    Config("rf_raw", "random_forest", physics=False, description="Random forest, raw inputs"),
    Config("lgbm_raw", "lightgbm", physics=False, description="LightGBM, raw inputs"),
    Config("lgbm_physics", "lightgbm", physics=True, description="LightGBM, raw + physics features"),
    Config("lgbm_physics_smote", "lightgbm", physics=True, imbalance="smote", description="LightGBM, physics features, SMOTE"),
    Config("xgb_physics", "xgboost", physics=True, description="XGBoost, raw + physics features"),
]

BUILDERS = {"secom": build_secom, "ai4i": build_ai4i}
CONFIGS = {"secom": SECOM_CONFIGS, "ai4i": AI4I_CONFIGS}


def get_config(dataset: str, name: str) -> Config:
    return next(c for c in CONFIGS[dataset] if c.name == name)


def split(dataset: str, y: pd.Series) -> tuple[np.ndarray, np.ndarray, str]:
    """Order-preserving hold-out split. Rows are already in time order: SECOM by its timestamp; AI4I by record id
    (UDI), which acts as a time axis (air and process temperature follow a random walk along it, lag-1
    autocorrelation 0.999, and tool wear accumulates), so a random split would put near-duplicate neighbours of
    test rows into training."""
    idx = np.arange(len(y))
    frac = {"secom": 0.75, "ai4i": 0.80}[dataset]
    cut = int(len(y) * frac)
    order = "timestamp" if dataset == "secom" else "record id (UDI)"
    return idx[:cut], idx[cut:], f"ordered by {order}: earliest {frac:.0%} development, latest {1 - frac:.0%} test"


def make_estimator(dataset: str, config_name: str, pos_weight: float, calibration: str = "none"):
    pipe = BUILDERS[dataset](get_config(dataset, config_name), pos_weight)
    if calibration == "none":
        return pipe
    # ensemble=False: the calibrator is fitted on 3-fold out-of-fold predictions, then ONE model is refitted on all
    # the data it was given. One model keeps per-prediction explanations simple.
    return CalibratedClassifierCV(pipe, method=calibration, cv=StratifiedKFold(3, shuffle=True, random_state=SEED), ensemble=False)
