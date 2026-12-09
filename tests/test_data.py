"""Data contract: checksums, pandera schemas, leakage list, cross-split duplicates. Checks on the real UCI files are
skipped when they have not been downloaded (`python -m linerisk.data`); CI downloads them."""

import numpy as np
import pandas as pd
import pandera.errors
import pytest

from linerisk.config import DATA_DIR
from linerisk.data import AI4I_FAILURE_MODES, REJECTED_FEATURES, SOURCES, cross_split_duplicates, load_ai4i, load_secom, sha256
from linerisk.pipelines import split
from linerisk.schemas import AI4I_X, SECOM_X, validate

have = {n: all((DATA_DIR / f).exists() for f in s["files"]) for n, s in SOURCES.items()}


def _ai4i_frame(ds):
    X = ds.X.copy()
    X["rotational_speed_rpm"] = X["rotational_speed_rpm"].round().astype(int)
    X["tool_wear_min"] = X["tool_wear_min"].astype(int)
    return X


# ---------------------------------------------------------------- real data


@pytest.mark.skipif(not have["secom"], reason="SECOM not downloaded")
def test_secom_checksums_schema_and_shape():
    for f, h in SOURCES["secom"]["files"].items():
        assert sha256(DATA_DIR / f) == h
    ds = load_secom()  # validates the pandera schema
    assert ds.X.shape == (1567, 590) and int(ds.y.sum()) == 104


@pytest.mark.skipif(not have["ai4i"], reason="AI4I not downloaded")
def test_ai4i_checksums_schema_and_shape():
    for f, h in SOURCES["ai4i"]["files"].items():
        assert sha256(DATA_DIR / f) == h
    ds = load_ai4i()
    assert ds.X.shape == (10000, 6) and int(ds.y.sum()) == 339


@pytest.mark.skipif(not all(have.values()), reason="data not downloaded")
def test_no_duplicates_across_the_real_splits():
    for name, loader in (("secom", load_secom), ("ai4i", load_ai4i)):
        ds = loader()
        dev, test, _ = split(name, ds.y)
        assert cross_split_duplicates(ds.X.iloc[dev], ds.X.iloc[test]) == {"exact": 0, "rounded_2dp": 0}


# ---------------------------------------------------------------- the contract itself


def test_schema_accepts_clean_synthetic(secom_ds, ai4i_ds):
    validate("secom", secom_ds.X, secom_ds.y, secom_ds.meta.assign(timestamp=secom_ds.meta["timestamp"].astype("datetime64[ns]")))
    meta = ai4i_ds.meta.copy()
    meta["Product ID"] = [f"{t}{i:05d}" for i, t in enumerate(ai4i_ds.X["machine_type"])]
    validate("ai4i", _ai4i_frame(ai4i_ds), ai4i_ds.y, meta)


def test_schema_rejects_celsius_and_bad_types(ai4i_ds):
    X = _ai4i_frame(ai4i_ds)
    celsius = X.assign(air_temp_k=X["air_temp_k"] - 273.15)
    with pytest.raises(pandera.errors.SchemaErrors):
        AI4I_X.validate(celsius, lazy=True)
    with pytest.raises(pandera.errors.SchemaErrors):
        AI4I_X.validate(X.assign(machine_type="X"), lazy=True)
    with pytest.raises(pandera.errors.SchemaErrors):
        AI4I_X.validate(X.assign(TWF=0), lazy=True)  # strict: a leaky extra column is refused


def test_secom_schema_rejects_extra_columns_and_too_many_missing(secom_ds):
    with pytest.raises(pandera.errors.SchemaErrors):
        SECOM_X.validate(secom_ds.X.assign(extra=1.0), lazy=True)
    with pytest.raises(pandera.errors.SchemaErrors):
        SECOM_X.validate(secom_ds.X.mask(np.random.default_rng(0).random(secom_ds.X.shape) < 0.3), lazy=True)


def test_leakage_list_and_inputs_are_disjoint(secom_ds, ai4i_ds):
    assert set(AI4I_FAILURE_MODES) <= set(REJECTED_FEATURES["ai4i"])
    assert not set(REJECTED_FEATURES["ai4i"]) & set(ai4i_ds.X.columns)
    assert not set(REJECTED_FEATURES["secom"]) & set(secom_ds.X.columns)


def test_cross_split_duplicates_finds_exact_and_near():
    dev = pd.DataFrame({"a": [1.0, 2.0, np.nan], "b": [3.0, 4.0, 5.0]})
    test = pd.DataFrame({"a": [1.0, 2.001, np.nan, 9.0], "b": [3.0, 4.0, 5.0, 9.0]})
    assert cross_split_duplicates(dev, test) == {"exact": 2, "rounded_2dp": 3}
