"""Paths, seeds and the cost assumptions every experiment shares."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("LINERISK_DATA_DIR", ROOT / "data" / "raw"))
MODELS_DIR = Path(os.environ.get("LINERISK_MODELS_DIR", ROOT / "models"))
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
RESULTS_JSON = REPORTS_DIR / "results.json"

SEED = 42
CV_FOLDS = 5
CV_REPEATS = 2
N_JOBS = int(os.environ.get("LINERISK_N_JOBS", "2"))  # small data: more threads mostly add overhead

# Alert threshold: chosen to minimise expected cost on out-of-fold development predictions.
# These are stated assumptions, not measured plant costs: a missed failure is taken to cost
# COST_FN units and a false alarm (an unnecessary inspection or stop) COST_FP units.
COST_FN = 10.0
COST_FP = 1.0

# "Recall at a fixed false-alarm rate": the share of failures caught when at most this
# fraction of good units/cycles is flagged.
FALSE_ALARM_RATE = 0.05

MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
