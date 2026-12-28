import numpy as np

AI4I_ROW = {
    "machine_type": "L",
    "air_temp_k": 300.1,
    "process_temp_k": 309.9,
    "rotational_speed_rpm": 1500,
    "torque_nm": 40.0,
    "tool_wear_min": 100,
}


def test_health_and_models(client):
    assert client.get("/health").json() == {"status": "ok", "models": ["ai4i_failure", "secom_yield"]}
    models = {m["model"]: m for m in client.get("/models").json()}
    assert set(models) == {"ai4i_failure", "secom_yield"}
    assert 0 <= models["secom_yield"]["threshold"] <= 1


def test_predict_ai4i_with_reasons(client):
    r = client.post("/predict", json={"model": "ai4i_failure", "records": [AI4I_ROW, AI4I_ROW | {"torque_nm": 75.0, "tool_wear_min": 240}]})
    assert r.status_code == 200
    preds = r.json()["predictions"]
    assert len(preds) == 2 and all(0 <= p["probability"] <= 1 for p in preds)
    assert preds[1]["probability"] > preds[0]["probability"]  # overstrain + power region is riskier
    assert preds[0]["alert"] == (preds[0]["probability"] >= r.json()["threshold"])
    assert len(preds[0]["top_reasons"]) == 5 and {"feature", "contribution", "units", "direction"} <= set(preds[0]["top_reasons"][0])


def test_predict_secom_allows_missing_values(client):
    r = client.post("/predict", json={"model": "secom_yield", "records": [{"features": {"f005": 2.0, "f017": None}}], "explain": False})
    assert r.status_code == 200
    assert r.json()["predictions"][0]["top_reasons"] == []


def test_predict_validation_errors(client):
    assert client.post("/predict", json={"model": "secom_yield", "records": [{"features": {"sensor_x": 1.0}}]}).status_code == 422
    assert client.post("/predict", json={"model": "ai4i_failure", "records": [AI4I_ROW | {"machine_type": "Z"}]}).status_code == 422
    assert (
        client.post("/predict", json={"model": "ai4i_failure", "records": [AI4I_ROW | {"TWF": 1}]}).status_code == 422
    )  # leakage column refused
    assert client.post("/predict", json={"model": "nope", "records": [AI4I_ROW]}).status_code == 422
    assert client.post("/predict", json={"model": "ai4i_failure", "records": []}).status_code == 422


def test_model_card_json_and_markdown(client):
    card = client.get("/model-card/secom_yield").json()
    assert card["model"] == "secom_yield" and card["limitations"]
    md = client.get("/model-card/ai4i_failure", params={"format": "markdown"})
    assert md.status_code == 200 and md.text.startswith("# Model card: ai4i_failure")


def test_drift_endpoint_flags_shift(client):
    rng = np.random.default_rng(0)
    rows = [
        AI4I_ROW
        | {
            "air_temp_k": float(310 + rng.normal()),  # 10 K hotter than anything in training
            "process_temp_k": float(320 + rng.normal()),
            "rotational_speed_rpm": float(rng.normal(1540, 180)),
            "torque_nm": float(rng.normal(40, 10)),
            "tool_wear_min": float(rng.integers(0, 250)),
        }
        for _ in range(300)
    ]
    r = client.post("/drift", json={"model": "ai4i_failure", "records": rows})
    assert r.status_code == 200
    psi = {t["feature"]: t["psi"] for t in r.json()["top"]}
    assert psi["air_temp_k"] > 0.25 and psi["process_temp_k"] > 0.25
    assert psi.get("torque_nm", 0) < 0.25 and psi.get("tool_wear_min", 0) < 0.25
    assert client.post("/drift", json={"model": "ai4i_failure", "records": rows[:5]}).status_code == 422


def test_missing_model_returns_503(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from linerisk import api

    monkeypatch.setattr(api, "MODELS_DIR", tmp_path)
    api._bundle.cache_clear()
    with TestClient(api.app) as c:
        assert c.get("/health").json()["models"] == []
        assert c.post("/predict", json={"model": "ai4i_failure", "records": [AI4I_ROW]}).status_code == 503
    api._bundle.cache_clear()


def test_api_enforces_the_training_data_contract(client):
    """The code review's out-of-contract requests (LR-09) are refused, not scored."""
    from linerisk.schemas import AI4I_RANGES

    def ai4i(row):
        return client.post("/predict", json={"model": "ai4i_failure", "records": [row]}).status_code

    def secom(features):
        return client.post("/predict", json={"model": "secom_yield", "records": [{"features": features}]}).status_code

    assert ai4i(AI4I_ROW | {"air_temp_k": 300.0, "process_temp_k": 295.0}) == 422  # process colder than air
    for k, (lo, hi) in AI4I_RANGES.items():
        assert ai4i(AI4I_ROW | {k: hi + 1}) == 422, k
        if lo > 0:
            assert ai4i(AI4I_ROW | {k: lo - 1}) == 422, k
    assert secom({"f000": 1e7}) == 422  # training contract: |x| < 1e6
    assert secom({"f000": None}) == 422  # no observed measurement at all
    assert secom({"f000": None, "f005": 2.0}) == 200  # partially observed rows are fine
