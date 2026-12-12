"""Build the serving models from the choices recorded in results/<dataset>.json.

The experiment (linerisk.experiment) decides the configuration, the calibration method and the alert threshold.
This script refits exactly that recipe on the same development split with the same seed and compares its test
predictions row by row with results/<dataset>_test_predictions.csv (probabilities to 1e-6, and every alert at the
recorded threshold). Only if they match does it save a versioned bundle (model, threshold, input schema, drift
reference, model card) for the API; otherwise it raises ParityError and leaves any existing bundle untouched.

    python -m linerisk.train
"""

from __future__ import annotations

import hashlib
import json
import pickle
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from linerisk import config as C
from linerisk.data import load_ai4i, load_secom
from linerisk.drift import DriftReference
from linerisk.metrics import pr_auc
from linerisk.model_card import build_card
from linerisk.pipelines import make_estimator, split

MODEL_NAMES = {"secom": "secom_yield", "ai4i": "ai4i_failure"}
LOADERS = {"secom": load_secom, "ai4i": load_ai4i}
PARITY_TOLERANCE = 1e-6  # same machine and library versions: predictions should match to float precision


class ParityError(RuntimeError):
    """The refitted model does not reproduce the experiment's test predictions; no bundle is written."""


def check_parity(dataset: str, saved: pd.DataFrame, y_test: np.ndarray, p: np.ndarray, threshold: float) -> float:
    """Raise ParityError unless labels, probabilities (within PARITY_TOLERANCE) and alerts match the saved rows."""
    problems = []
    if len(p) != len(saved):
        raise ParityError(f"{dataset}: {len(p)} refit predictions vs {len(saved)} saved rows")
    if not np.array_equal(np.asarray(y_test), saved["y"].to_numpy()):
        problems.append("test labels differ from the saved rows")
    max_diff = float(np.max(np.abs(p - saved["p"].to_numpy())))
    if not max_diff <= PARITY_TOLERANCE:  # also catches NaN
        problems.append(f"max |probability diff| {max_diff:.2e} > {PARITY_TOLERANCE:g}")
    if "alarm" in saved:
        changed = int(np.sum((p >= threshold) != saved["alarm"].astype(bool).to_numpy()))
        if changed:
            problems.append(f"{changed} alerts differ at threshold {threshold}")
    if problems:
        raise ParityError(f"{dataset}: refit does not reproduce the experiment ({'; '.join(problems)}); bundle not written")
    return max_diff


def train(dataset: str, results: dict, loader=None, models_dir: Path | None = None, results_dir: Path | None = None) -> Path:
    models_dir = models_dir or C.MODELS_DIR
    results_dir = results_dir or C.RESULTS_DIR
    r = results[dataset]
    ds = (loader or LOADERS[dataset])()
    X, y = ds.X, ds.y
    dev, _, _ = split(dataset, y)
    saved = pd.read_csv(results_dir / f"{dataset}_test_predictions.csv")
    test = saved["row"].to_numpy()  # exactly the test rows the experiment scored (after any de-duplication)
    Xd, yd, Xt, yt = X.iloc[dev], y.iloc[dev], X.iloc[test], y.iloc[test]
    pos_weight = float((yd == 0).sum() / max((yd == 1).sum(), 1))
    est = make_estimator(dataset, r["selected"], pos_weight, r["calibration"]["chosen"], seed=r["test"]["model_seed"]).fit(Xd, yd)
    p = est.predict_proba(Xt)[:, 1]
    threshold = float(r["threshold"]["value"])
    max_diff = check_parity(dataset, saved, yt.to_numpy(), p, threshold)  # raises before anything is written
    name = MODEL_NAMES[dataset]
    model_hash = hashlib.sha256(pickle.dumps(est)).hexdigest()[:12]
    bundle = {
        "name": name,
        "version": f"{name}-{r.get('code_commit', 'unknown')}-{model_hash}",
        "dataset": dataset,
        "estimator": est,
        "threshold": threshold,
        "input_features": list(X.columns),
        "drift_reference": DriftReference.fit(Xd),
        "card": build_card(dataset, name, r, retrained_test_pr_auc=round(pr_auc(yt.to_numpy(), p), 4), parity_max_abs_diff=max_diff),
        "trained_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__},
    }
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / f"{name}.joblib"
    joblib.dump(bundle, path)
    print(f"{bundle['version']}: saved {path}; test predictions and alerts match the experiment's (max |diff| {max_diff:.2e})")
    return path


def load_results(results_dir: Path | None = None) -> dict:
    results_dir = results_dir or C.RESULTS_DIR
    return {
        d: json.loads((results_dir / f"{d}.json").read_text(encoding="utf-8"))
        for d in ("secom", "ai4i")
        if (results_dir / f"{d}.json").exists()
    }


if __name__ == "__main__":
    res = load_results()
    if not res:
        sys.exit(f"no results in {C.RESULTS_DIR}: run `python -m linerisk.experiment` first")
    for d in sys.argv[1:] or list(res):
        train(d, res)
