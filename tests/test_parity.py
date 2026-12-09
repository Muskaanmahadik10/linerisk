"""Training/serving parity: the API, fed the raw test rows, returns exactly the probabilities the experiment
computed for those rows (same feature code, same fitted model)."""

import json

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


@pytest.mark.skipif(
    not (MODELS_DIR / "ai4i_failure.joblib").exists() or not (RESULTS_DIR / "ai4i_test_predictions.csv").exists(),
    reason="real models not trained locally",
)
@pytest.mark.parametrize("dataset,model", [("secom", "secom_yield"), ("ai4i", "ai4i_failure")])
def test_real_api_reproduces_experiment_predictions(monkeypatch, dataset, model):  # pragma: no cover - local only
    from fastapi.testclient import TestClient

    from linerisk import api
    from linerisk.data import load_ai4i, load_secom

    monkeypatch.setattr(api, "MODELS_DIR", MODELS_DIR)
    api._bundle.cache_clear()
    saved = pd.read_csv(RESULTS_DIR / f"{dataset}_test_predictions.csv")
    X = (load_secom() if dataset == "secom" else load_ai4i()).X.iloc[saved["row"]]
    with TestClient(api.app) as c:
        got = []
        for i in range(0, len(X), 200):
            got += [
                p["probability"]
                for p in c.post(
                    "/predict", json={"model": model, "records": _records(dataset, X.iloc[i : i + 200]), "explain": False}
                ).json()["predictions"]
            ]
    api._bundle.cache_clear()
    assert max(abs(a - b) for a, b in zip(got, saved["p"], strict=True)) < 1e-6
    assert json.loads((RESULTS_DIR / f"{dataset}.json").read_text(encoding="utf-8"))["selected"]
