"""Paths, seeds and the cost assumptions every experiment shares (see docs/PROBLEM.md)."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("LINERISK_DATA_DIR", ROOT / "data" / "raw"))
MODELS_DIR = Path(os.environ.get("LINERISK_MODELS_DIR", ROOT / "models"))
RESULTS_DIR = Path(os.environ.get("LINERISK_RESULTS_DIR", ROOT / "results"))

SEED = 42  # data splits, CV folds and the primary model fit
MODEL_SEEDS = [42, 1, 2, 3, 4]  # the final model is refitted with each; spread across seeds is reported
CV_FOLDS = 5
CV_REPEATS = 2
N_BOOT = 1000  # bootstrap resamples for every CI and paired test
N_JOBS = int(os.environ.get("LINERISK_N_JOBS", "2"))  # small data: more threads mostly add overhead

# Assumed costs in engineer-minutes (docs/PROBLEM.md section 3). Correct decisions cost 0.
COSTS = {
    "secom": {"false_alarm": 15.0, "missed_failure": 150.0},
    "ai4i": {"false_alarm": 30.0, "missed_failure": 300.0},
}

# "Recall at a fixed false-alarm rate": share of failures caught when at most this fraction of good units is flagged.
FALSE_ALARM_RATE = 0.05

# Retraining trigger evaluated in the backtest (docs/PROBLEM.md, results "decay"): retrain when more than this share
# of input features shows PSI > 0.25 against the training window.
FEATURE_SHIFT_TRIGGER = 0.20

MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
