"""Checks on the real UCI files; skipped when they have not been downloaded (`python -m linerisk.data`)."""

import pytest

from linerisk.config import DATA_DIR
from linerisk.data import SOURCES, load_ai4i, load_secom, sha256

have = {n: all((DATA_DIR / f).exists() for f in s["files"]) for n, s in SOURCES.items()}


@pytest.mark.skipif(not have["secom"], reason="SECOM not downloaded")
def test_secom_shape_labels_order_checksums():
    for f, h in SOURCES["secom"]["files"].items():
        assert sha256(DATA_DIR / f) == h
    ds = load_secom()
    assert ds.X.shape == (1567, 590)
    assert int(ds.y.sum()) == 104
    assert ds.meta["timestamp"].is_monotonic_increasing


@pytest.mark.skipif(not have["ai4i"], reason="AI4I not downloaded")
def test_ai4i_shape_and_labels():
    ds = load_ai4i()
    assert ds.X.shape == (10000, 6)
    assert int(ds.y.sum()) == 339
    assert list(ds.meta["UDI"]) == sorted(ds.meta["UDI"])
