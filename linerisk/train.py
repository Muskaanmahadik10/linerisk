"""Build the serving models from the choices recorded in reports/results.json.

The experiment (linerisk.experiment) decides the configuration, the calibration method and the alert threshold.
This script refits exactly that recipe on the same development split, checks that it reproduces the reported test
PR-AUC, and saves a bundle (model + threshold + input schema + drift reference + model card) for the API.

    python -m linerisk.train
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import sklearn

from linerisk.config import MODELS_DIR, RESULTS_JSON
from linerisk.data import load_ai4i, load_secom
from linerisk.drift import DriftReference
from linerisk.metrics import score
from linerisk.model_card import build_card
from linerisk.pipelines import make_estimator, split

MODEL_NAMES = {"secom": "secom_yield", "ai4i": "ai4i_failure"}
LOADERS = {"secom": load_secom, "ai4i": load_ai4i}


def train(dataset: str, results: dict, loader=None, models_dir: Path = MODELS_DIR) -> Path:
    r = results[dataset]
    ds = (loader or LOADERS[dataset])()
    X, y = ds.X, ds.y
    dev, test, _ = split(dataset, y)
    Xd, yd, Xt, yt = X.iloc[dev], y.iloc[dev], X.iloc[test], y.iloc[test]
    pos_weight = float((yd == 0).sum() / max((yd == 1).sum(), 1))
    est = make_estimator(dataset, r["selected"], pos_weight, r["calibration"]["chosen"]).fit(Xd, yd)
    p_test = est.predict_proba(Xt)[:, 1]
    pr_auc = score(yt, p_test)["pr_auc"]
    reproduced = bool(np.isclose(pr_auc, r["test"]["pr_auc"], atol=1e-3))
    name = MODEL_NAMES[dataset]
    bundle = {
        "name": name,
        "dataset": dataset,
        "estimator": est,
        "threshold": float(r["threshold"]["value"]),
        "input_features": list(X.columns),
        "drift_reference": DriftReference.fit(Xd),
        "card": build_card(dataset, name, r, retrained_test_pr_auc=round(pr_auc, 4), reproduced=reproduced),
        "trained_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__},
    }
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / f"{name}.joblib"
    joblib.dump(bundle, path)
    status = "matches" if reproduced else "DOES NOT match"
    print(f"{name}: saved {path} (test PR-AUC {pr_auc:.4f}, {status} results.json {r['test']['pr_auc']:.4f})")
    return path


if __name__ == "__main__":
    if not RESULTS_JSON.exists():
        sys.exit(f"{RESULTS_JSON} missing: run `python -m linerisk.experiment` first")
    res = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    for d in sys.argv[1:] or [d for d in ("secom", "ai4i") if d in res]:
        train(d, res)
