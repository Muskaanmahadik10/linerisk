"""CheckList-style behavioral tests: invariance, directional expectations, minimum functionality.

They run on the models trained in the shared fixture (synthetic data that follows AI4I's documented rules) and,
when `python -m linerisk.train` has been run locally, also on the real serving models in models/."""

import joblib
import numpy as np
import pandas as pd
import pytest

from linerisk.config import MODELS_DIR
from linerisk.pipelines import make_estimator, split

SAFE = {
    "machine_type": "M",
    "air_temp_k": 300.0,
    "process_temp_k": 311.0,
    "rotational_speed_rpm": 1550.0,
    "torque_nm": 38.0,
    "tool_wear_min": 30.0,
}


def _bundles(pipeline_run):
    out = [("synthetic", joblib.load(pipeline_run["models_dir"] / "ai4i_failure.joblib"))]
    real = MODELS_DIR / "ai4i_failure.joblib"
    if real.exists():
        out.append(("real", joblib.load(real)))
    return out


def _p(bundle, **changes) -> float:
    return float(bundle["estimator"].predict_proba(pd.DataFrame([SAFE | changes]))[0, 1])


# ---------------------------------------------------------------- directional


def test_directional_overstrain_raises_risk(pipeline_run):
    for name, b in _bundles(pipeline_run):
        assert _p(b, tool_wear_min=225.0, torque_nm=62.0, machine_type="L") > _p(b, tool_wear_min=30.0, torque_nm=38.0, machine_type="L"), (
            name
        )


def test_directional_power_out_of_band_raises_risk(pipeline_run):
    for name, b in _bundles(pipeline_run):
        high = _p(b, torque_nm=72.0, rotational_speed_rpm=1300.0)  # ~9.8 kW, above the 9 kW limit
        low = _p(b, torque_nm=9.0, rotational_speed_rpm=2800.0)  # ~2.6 kW, below 3.5 kW
        assert high > _p(b) and low > _p(b), name


def test_directional_heat_dissipation_raises_risk(pipeline_run):
    for name, b in _bundles(pipeline_run):
        assert _p(b, process_temp_k=307.5, rotational_speed_rpm=1300.0, torque_nm=50.0) > _p(
            b, process_temp_k=312.0, rotational_speed_rpm=1300.0, torque_nm=50.0
        ), name


def test_directional_more_tool_wear_never_much_safer(pipeline_run):
    """Along tool wear at high torque, risk may plateau but should not drop materially as wear grows."""
    for name, b in _bundles(pipeline_run):
        ps = [_p(b, tool_wear_min=w, torque_nm=60.0, machine_type="L") for w in (20.0, 80.0, 140.0, 200.0, 240.0)]
        assert ps[-1] > ps[0], name
        assert min(np.diff(ps)) > -0.1, (name, ps)


# ---------------------------------------------------------------- minimum functionality


def test_minimum_functionality_cases(pipeline_run):
    for name, b in _bundles(pipeline_run):
        thr = b["threshold"]
        assert _p(b) < thr, f"{name}: a normal operating point must not alarm"
        assert _p(b, tool_wear_min=235.0, torque_nm=70.0, machine_type="L") >= thr, f"{name}: clear overstrain must alarm"
        assert _p(b, torque_nm=76.0, rotational_speed_rpm=1250.0) >= thr, f"{name}: clear power failure must alarm"


# ---------------------------------------------------------------- invariance


@pytest.mark.parametrize("config", ["logreg_all", "lgbm_all"])
def test_invariant_to_rescaling_measurement_units(secom_ds, config):
    """Retrain with 100 measurements expressed in different units (x1000, e.g. V -> mV): same predictions."""
    X, y = secom_ds.X, secom_ds.y
    dev, test, _ = split("secom", y)
    scaled = X.copy()
    cols = scaled.columns[:100]
    scaled[cols] = scaled[cols] * 1000.0
    a = make_estimator("secom", config, 5.0).fit(X.iloc[dev], y.iloc[dev]).predict_proba(X.iloc[test])[:, 1]
    b = make_estimator("secom", config, 5.0).fit(scaled.iloc[dev], y.iloc[dev]).predict_proba(scaled.iloc[test])[:, 1]
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_ai4i_invariant_to_rpm_in_rev_per_second(ai4i_ds):
    """Speed in rev/s instead of rpm (and power computed from it) gives the same model after retraining."""
    X, y = ai4i_ds.X, ai4i_ds.y
    dev, test, _ = split("ai4i", y)
    other = X.assign(rotational_speed_rpm=X["rotational_speed_rpm"] / 60.0)
    a = make_estimator("ai4i", "lgbm_physics", 20.0).fit(X.iloc[dev], y.iloc[dev]).predict_proba(X.iloc[test])[:, 1]
    b = make_estimator("ai4i", "lgbm_physics", 20.0).fit(other.iloc[dev], y.iloc[dev]).predict_proba(other.iloc[test])[:, 1]
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_api_invariances(client):
    rec = {"features": {"f005": 1.2, "f017": -0.4, "f100": 0.0}}
    one = client.post("/predict", json={"model": "secom_yield", "records": [rec]}).json()["predictions"][0]["probability"]
    reordered = {"features": dict(reversed(list(rec["features"].items())))}
    explicit_null = {"features": rec["features"] | {"f200": None, "f300": None}}
    batch = client.post("/predict", json={"model": "secom_yield", "records": [reordered, explicit_null, rec]}).json()["predictions"]
    assert all(abs(p["probability"] - one) < 1e-12 for p in batch)  # key order, explicit null, batching: no effect
    ai = client.post("/predict", json={"model": "ai4i_failure", "records": [SAFE]}).json()["predictions"][0]["probability"]
    ai_int = client.post(
        "/predict", json={"model": "ai4i_failure", "records": [SAFE | {"rotational_speed_rpm": 1550, "tool_wear_min": 30}]}
    ).json()["predictions"][0]["probability"]
    assert abs(ai - ai_int) < 1e-12  # 1550 vs 1550.0
