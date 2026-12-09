"""Small synthetic stand-ins with the same schema as SECOM and AI4I, so the whole pipeline (experiment -> train ->
API -> Factory Copilot adapter) is tested without downloading data. Real-data checks live in test_real_data.py
and are skipped when the files are absent."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from linerisk.data import AI4I_FAILURE_MODES, SECOM_FEATURES, Dataset


def make_secom(n: int = 240, seed: int = 0) -> Dataset:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, len(SECOM_FEATURES)))
    y = (rng.random(n) < 0.12).astype(int)
    X[:, 5] += 1.5 * y  # a few informative sensors
    X[:, 17] -= 1.2 * y
    X[:, 30] = X[:, 5] * 0.99 + rng.normal(scale=0.01, size=n)  # near-duplicate of f005
    X[:, 40] = 3.0  # constant column
    X[rng.random((n, len(SECOM_FEATURES))) < 0.03] = np.nan  # scattered missing values
    X[: int(n * 0.8), 50] = np.nan  # a mostly empty column
    df = pd.DataFrame(X, columns=SECOM_FEATURES)
    ts = pd.date_range("2008-07-19", periods=n, freq="2h")
    return Dataset(X=df, y=pd.Series(y, name="fail"), meta=pd.DataFrame({"timestamp": ts}))


def make_ai4i(n: int = 1500, seed: int = 0) -> Dataset:
    """Follows the generating rules described in the AI4I documentation (simplified)."""
    rng = np.random.default_rng(seed)
    t = rng.choice(["L", "M", "H"], size=n, p=[0.6, 0.3, 0.1])
    air = 300 + np.cumsum(rng.normal(scale=0.05, size=n))
    proc = air + 10 + rng.normal(scale=1.0, size=n)
    rpm = rng.normal(1540, 180, size=n).clip(1150, 2900)
    torque = rng.normal(40, 10, size=n).clip(3, 77)
    wear = rng.integers(0, 250, size=n).astype(float)
    power = torque * rpm * 2 * np.pi / 60
    hdf = ((proc - air) < 8.6) & (rpm < 1380)
    pwf = (power < 3500) | (power > 9000)
    osf = wear * torque > pd.Series(t).map({"L": 11000, "M": 12000, "H": 13000}).to_numpy()
    twf = wear > 240
    rnf = rng.random(n) < 0.001
    modes = pd.DataFrame({"TWF": twf, "HDF": hdf, "PWF": pwf, "OSF": osf, "RNF": rnf}).astype(int)
    y = (modes.sum(axis=1) > 0).astype(int)
    X = pd.DataFrame(
        {
            "machine_type": t,
            "air_temp_k": air,
            "process_temp_k": proc,
            "rotational_speed_rpm": rpm,
            "torque_nm": torque,
            "tool_wear_min": wear,
        }
    )
    meta = pd.concat(
        [pd.DataFrame({"UDI": np.arange(1, n + 1), "Product ID": [f"{a}{i}" for i, a in enumerate(t)]}), modes[AI4I_FAILURE_MODES]], axis=1
    )
    return Dataset(X=X, y=y.rename("failure"), meta=meta)


@pytest.fixture(scope="session")
def secom_ds():
    return make_secom()


@pytest.fixture(scope="session")
def ai4i_ds():
    return make_ai4i()


@pytest.fixture(scope="session")
def pipeline_run(tmp_path_factory, secom_ds, ai4i_ds):
    """Run the real experiment + training code once on the synthetic data (the CI smoke training run); reused by the
    API, parity, behavioral and adapter tests."""
    from linerisk import config, experiment, train

    tmp = tmp_path_factory.mktemp("run")
    out = tmp / "results"
    mp = pytest.MonkeyPatch()
    mp.setattr(experiment, "LOADERS", {"secom": lambda: secom_ds, "ai4i": lambda: ai4i_ds})
    mp.setattr(config, "MLFLOW_TRACKING_URI", f"sqlite:///{(tmp / 'mlflow.db').as_posix()}")
    common = dict(folds=2, repeats=1, seeds=[42, 1], n_boot=100, out_dir=out)
    results = {
        "secom": experiment.run("secom", configs=["dummy_prior", "spc_limits", "logreg_all", "lgbm_all"], **common),
        "ai4i": experiment.run("ai4i", configs=["dummy_prior", "spc_limits", "doc_rules", "logreg_physics", "lgbm_physics"], **common),
    }
    for d, r in results.items():
        experiment.save(d, r, out)
    models = tmp / "models"
    train.train("secom", results, loader=lambda: secom_ds, models_dir=models, results_dir=out)
    train.train("ai4i", results, loader=lambda: ai4i_ds, models_dir=models, results_dir=out)
    yield {"results": results, "models_dir": models, "results_dir": out, "tmp": tmp, "secom_ds": secom_ds, "ai4i_ds": ai4i_ds}
    mp.undo()


@pytest.fixture()
def client(pipeline_run, monkeypatch):
    from fastapi.testclient import TestClient

    from linerisk import api

    monkeypatch.setattr(api, "MODELS_DIR", pipeline_run["models_dir"])
    api._bundle.cache_clear()
    with TestClient(api.app) as c:
        yield c
    api._bundle.cache_clear()
