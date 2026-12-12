"""Training/serving parity: the API, fed the raw test rows, returns exactly the probabilities the experiment
computed for those rows (same feature code, same fitted model)."""

import json
import os

import pandas as pd
import pytest

from linerisk.config import MODELS_DIR, RESULTS_DIR


def _records(dataset, X: pd.DataFrame) -> list[dict]:
    if dataset == "ai4i":
        return [{k: (v if isinstance(v, str) else float(v)) for k, v in row.items()} for row in X.to_dict("records")]
    return [{"features": {k: (None if pd.isna(v) else float(v)) for k, v in row.items()}} for row in X.to_dict("records")]


@pytest.mark.parametrize("dataset,model", [("secom", "secom_yield"), ("ai4i", "ai4i_failure")])
def test_api_reproduces_experiment_predictions(pipeline_run, client, dataset, model):
    saved = pd.read_csv(pipeline_run["results_dir"] / f"{dataset}_test_predictions.csv")
    X = pipeline_run[f"{dataset}_ds"].X.iloc[saved["row"]]
    got = []
    for i in range(0, len(X), 200):
        r = client.post("/predict", json={"model": model, "records": _records(dataset, X.iloc[i : i + 200]), "explain": False})
        assert r.status_code == 200
        got += [p["probability"] for p in r.json()["predictions"]]
    assert max(abs(a - b) for a, b in zip(got, saved["p"], strict=True)) < 1e-9


@pytest.mark.parametrize("dataset,model", [("secom", "secom_yield"), ("ai4i", "ai4i_failure")])
def test_real_api_reproduces_experiment_predictions(monkeypatch, dataset, model):  # pragma: no cover - needs real data
    """Raw data -> API -> the experiment's saved test probabilities and alerts. CI runs it on the smoke run's output
    with LINERISK_REQUIRE_REAL_MODELS=1, so a missing bundle fails instead of skipping."""
    if not (MODELS_DIR / f"{model}.joblib").exists() or not (RESULTS_DIR / f"{dataset}_test_predictions.csv").exists():
        if os.environ.get("LINERISK_REQUIRE_REAL_MODELS"):
            pytest.fail(f"no real {model} bundle or saved predictions under {MODELS_DIR} / {RESULTS_DIR}")
        pytest.skip("real models not trained locally")
    from fastapi.testclient import TestClient

    from linerisk import api
    from linerisk.data import load_ai4i, load_secom

    monkeypatch.setattr(api, "MODELS_DIR", MODELS_DIR)
    api._bundle.cache_clear()
    saved = pd.read_csv(RESULTS_DIR / f"{dataset}_test_predictions.csv")
    X = (load_secom() if dataset == "secom" else load_ai4i()).X.iloc[saved["row"]]
    with TestClient(api.app) as c:
        got, alerts = [], []
        for i in range(0, len(X), 200):
            r = c.post("/predict", json={"model": model, "records": _records(dataset, X.iloc[i : i + 200]), "explain": False})
            assert r.status_code == 200, r.text
            got += [p["probability"] for p in r.json()["predictions"]]
            alerts += [p["alert"] for p in r.json()["predictions"]]
    api._bundle.cache_clear()
    assert max(abs(a - b) for a, b in zip(got, saved["p"], strict=True)) < 1e-6
    assert alerts == saved["alarm"].astype(bool).tolist()
    assert json.loads((RESULTS_DIR / f"{dataset}.json").read_text(encoding="utf-8"))["selected"]


def _corrupt_copy(pipeline_run, tmp_path, dataset: str, how: str):
    """Copy the synthetic run's results and break the saved test predictions of one dataset."""
    import shutil

    out = tmp_path / "results"
    shutil.copytree(pipeline_run["results_dir"], out)
    f = out / f"{dataset}_test_predictions.csv"
    saved = pd.read_csv(f)
    if how == "probability":
        saved["p"] = 0.5  # a different model's scores, as in the audit probe
    else:  # one alert flipped, probabilities untouched
        saved.loc[0, "alarm"] = not bool(saved.loc[0, "alarm"])
    saved.to_csv(f, index=False)
    return out


@pytest.mark.parametrize("how", ["probability", "alert"])
def test_train_rejects_mismatched_predictions_without_writing_bundle(pipeline_run, tmp_path, how):
    from linerisk import train

    results_dir = _corrupt_copy(pipeline_run, tmp_path, "ai4i", how)
    models = tmp_path / "models"
    with pytest.raises(train.ParityError):
        train.train("ai4i", pipeline_run["results"], loader=lambda: pipeline_run["ai4i_ds"], models_dir=models, results_dir=results_dir)
    assert not (models / "ai4i_failure.joblib").exists()


def test_train_leaves_existing_bundle_untouched_on_parity_failure(pipeline_run, tmp_path):
    import shutil

    from linerisk import train

    results_dir = _corrupt_copy(pipeline_run, tmp_path, "secom", "probability")
    models = tmp_path / "models"
    models.mkdir()
    existing = models / "secom_yield.joblib"
    shutil.copy(pipeline_run["models_dir"] / "secom_yield.joblib", existing)
    before = existing.read_bytes()
    with pytest.raises(train.ParityError):
        train.train("secom", pipeline_run["results"], loader=lambda: pipeline_run["secom_ds"], models_dir=models, results_dir=results_dir)
    assert existing.read_bytes() == before


def test_check_parity_accepts_matching_rows():
    import numpy as np

    from linerisk.train import check_parity

    saved = pd.DataFrame({"row": [0, 1, 2], "y": [0, 1, 0], "p": [0.1, 0.9, 0.2], "alarm": [False, True, False]})
    assert check_parity("x", saved, np.array([0, 1, 0]), np.array([0.1, 0.9 + 1e-9, 0.2]), threshold=0.5) < 1e-6
