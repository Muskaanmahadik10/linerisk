"""Model configurations and the baseline ladder. Each config builds a fresh, unfitted imbalanced-learn Pipeline, so
cleaning, feature selection and any resampling are refitted inside every training fold.

Hyperparameters are fixed defaults chosen before looking at results (no tuning loop), so the comparison is between
modelling choices, not tuning effort. That is a deliberate limitation.

Ladder rungs (docs/PROBLEM.md): 1 dummy, 2 domain heuristic, 3 linear model, 4 gradient boosting. A deep model is
not included: with 1.5k rows (SECOM) or six inputs (AI4I) it would not earn its cost. Rung 0 marks a reference
that is not a fair competitor (AI4I's documented generating rules); other configs are alternatives within a rung.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from linerisk.baselines import Ai4iDocumentedRules, SpcLimitCount
from linerisk.config import N_JOBS, SEED
from linerisk.features import Ai4iFeatures, CorrelationFilter, DropSparseColumns


@dataclass(frozen=True)
class Config:
    name: str
    model: str  # dummy | spc | doc_rules | logreg | random_forest | lightgbm
    rung: int  # ladder position (see module docstring)
    description: str = ""
    selector: str = "none"  # none | anova | l1
    k: int = 40
    imbalance: str = "class_weight"  # class_weight | smote | none
    physics: bool | tuple[str, ...] = True  # AI4I only
    drop_sparse: bool = True  # SECOM ablation switches
    decorrelate: bool = True
    impute: bool = True

    def as_params(self) -> dict:
        return {k: str(v) for k, v in self.__dict__.items() if k != "description"}


def _model(kind: str, balanced: bool, pos_weight: float, seed: int):
    if kind == "dummy":
        return DummyClassifier(strategy="prior")
    if kind == "spc":
        return SpcLimitCount(k=3.0)
    if kind == "doc_rules":
        return Ai4iDocumentedRules()
    if kind == "logreg":
        return LogisticRegression(C=0.1, class_weight="balanced" if balanced else None, max_iter=5000, random_state=seed)
    if kind == "random_forest":
        return RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample" if balanced else None, n_jobs=N_JOBS, random_state=seed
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
            random_state=seed,
            n_jobs=N_JOBS,
            verbose=-1,
        )
    raise ValueError(kind)


def _selector(kind: str, k: int, seed: int):
    if kind == "none":
        return None
    if kind == "anova":
        return SelectKBest(f_classif, k=k)
    if kind == "l1":
        return SelectFromModel(LogisticRegression(l1_ratio=1.0, solver="liblinear", C=0.05, class_weight="balanced", random_state=seed))
    raise ValueError(kind)


HEURISTICS = {"dummy", "spc", "doc_rules"}


def build_secom(cfg: Config, pos_weight: float, seed: int = SEED) -> Pipeline:
    if cfg.model in HEURISTICS:  # raw measurements in, no learned preprocessing
        return Pipeline([("model", _model(cfg.model, False, pos_weight, seed))])
    steps: list = []
    if cfg.drop_sparse:
        steps.append(("drop_sparse", DropSparseColumns(max_missing=0.5)))
    if cfg.impute:
        steps.append(("impute", SimpleImputer(strategy="median")))
    steps.append(("drop_constant", VarianceThreshold(0.0)))
    if cfg.decorrelate:
        steps.append(("decorrelate", CorrelationFilter(threshold=0.95)))
    steps.append(("scale", StandardScaler()))
    sel = _selector(cfg.selector, cfg.k, seed)
    if sel is not None:
        steps.append(("select", sel))
    if cfg.imbalance == "smote":
        steps.append(("smote", SMOTE(k_neighbors=5, random_state=seed)))
    steps.append(("model", _model(cfg.model, cfg.imbalance == "class_weight", pos_weight, seed)))
    return Pipeline(steps).set_output(transform="pandas")


def build_ai4i(cfg: Config, pos_weight: float, seed: int = SEED) -> Pipeline:
    if cfg.model in HEURISTICS:
        return Pipeline([("model", _model(cfg.model, False, pos_weight, seed))])
    steps: list = [
        ("features", Ai4iFeatures(physics=cfg.physics)),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]
    if cfg.imbalance == "smote":
        steps.append(("smote", SMOTE(k_neighbors=5, random_state=seed)))
    steps.append(("model", _model(cfg.model, cfg.imbalance == "class_weight", pos_weight, seed)))
    return Pipeline(steps).set_output(transform="pandas")


SECOM_CONFIGS = [
    Config("dummy_prior", "dummy", 1, "Dummy: predicts the training failure rate for every unit"),
    Config("spc_limits", "spc", 2, "Heuristic: share of measurements outside 3 robust sigma of passing units"),
    Config("logreg_all", "logreg", 3, "Logistic regression (L2), all cleaned features"),
    Config("logreg_l1select", "logreg", 3, "Logistic regression on L1-selected features", selector="l1"),
    Config("rf_all", "random_forest", 4, "Random forest, all cleaned features"),
    Config("lgbm_all", "lightgbm", 4, "LightGBM, all cleaned features"),
    Config("lgbm_anova40", "lightgbm", 4, "LightGBM on the 40 best ANOVA-F features", selector="anova"),
    Config("lgbm_smote", "lightgbm", 4, "LightGBM, SMOTE oversampling instead of class weights", imbalance="smote"),
]

AI4I_CONFIGS = [
    Config("dummy_prior", "dummy", 1, "Dummy: predicts the training failure rate for every record"),
    Config("spc_limits", "spc", 2, "Heuristic: share of inputs outside 3 robust sigma of non-failing records"),
    Config("doc_rules", "doc_rules", 0, "Reference: failure rules from the dataset documentation (close to the generator)"),
    Config("logreg_raw", "logreg", 3, "Logistic regression, 6 raw inputs", physics=False),
    Config("logreg_physics", "logreg", 3, "Logistic regression, raw + 3 physics features"),
    Config("rf_physics", "random_forest", 4, "Random forest, raw + physics features"),
    Config("lgbm_raw", "lightgbm", 4, "LightGBM, raw inputs", physics=False),
    Config("lgbm_physics", "lightgbm", 4, "LightGBM, raw + physics features"),
    Config("lgbm_physics_smote", "lightgbm", 4, "LightGBM, physics features, SMOTE", imbalance="smote"),
]

BUILDERS = {"secom": build_secom, "ai4i": build_ai4i}
CONFIGS = {"secom": SECOM_CONFIGS, "ai4i": AI4I_CONFIGS}


def get_config(dataset: str, name: str) -> Config:
    return next(c for c in CONFIGS[dataset] if c.name == name)


def ablations(dataset: str, cfg: Config) -> dict[str, Config]:
    """Variants of the selected configuration with one component removed."""
    out: dict[str, Config] = {}
    if cfg.model in HEURISTICS:
        return out
    if cfg.imbalance == "class_weight":
        out["- class weights"] = replace(cfg, imbalance="none")
    if cfg.imbalance == "smote":
        out["- SMOTE"] = replace(cfg, imbalance="none")
    if dataset == "secom":
        out["- sparse-column drop"] = replace(cfg, drop_sparse=False)
        out["- correlation filter"] = replace(cfg, decorrelate=False)
        if cfg.model == "lightgbm":
            out["- median imputation (LightGBM native missing handling)"] = replace(cfg, impute=False)
        if cfg.selector != "none":
            out["- feature selection"] = replace(cfg, selector="none")
    else:
        if cfg.physics:
            out["- all physics features"] = replace(cfg, physics=False)
            for f in ("temp_diff_k", "power_w", "wear_x_torque"):
                out[f"- {f}"] = replace(cfg, physics=tuple(x for x in ("temp_diff_k", "power_w", "wear_x_torque") if x != f))
    return out


def split(dataset: str, y: pd.Series) -> tuple[np.ndarray, np.ndarray, str]:
    """Order-preserving hold-out split. Rows are already in time order: SECOM by its timestamp; AI4I by record id
    (UDI), which acts as a time axis (air and process temperature follow a random walk along it, lag-1
    autocorrelation 0.999, and tool wear accumulates), so a random split would put near-identical neighbours of
    test rows into training."""
    idx = np.arange(len(y))
    frac = {"secom": 0.75, "ai4i": 0.80}[dataset]
    cut = int(len(y) * frac)
    order = "timestamp" if dataset == "secom" else "record id (UDI)"
    return idx[:cut], idx[cut:], f"ordered by {order}: earliest {frac:.0%} development, latest {1 - frac:.0%} test"


def make_estimator(dataset: str, config: str | Config, pos_weight: float, calibration: str = "none", seed: int = SEED):
    cfg = get_config(dataset, config) if isinstance(config, str) else config
    pipe = BUILDERS[dataset](cfg, pos_weight, seed)
    if calibration == "none":
        return pipe
    # ensemble=False: the calibrator is fitted on 3-fold out-of-fold predictions, then ONE model is refitted on all
    # the data it was given. One model keeps per-prediction explanations simple.
    return CalibratedClassifierCV(pipe, method=calibration, cv=StratifiedKFold(3, shuffle=True, random_state=SEED), ensemble=False)
