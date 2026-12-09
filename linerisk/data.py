"""Download (checksum-verified) and load the two public UCI datasets.

SECOM  https://archive.ics.uci.edu/dataset/179/secom  (McCann & Johnston, 2008; CC BY 4.0)
AI4I   https://archive.ics.uci.edu/dataset/601        (Matzka, 2020; CC BY 4.0)
"""

from __future__ import annotations

import hashlib
import io
import sys
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from linerisk.config import DATA_DIR

SOURCES: dict[str, dict[str, Any]] = {
    "secom": {
        "url": "https://archive.ics.uci.edu/static/public/179/secom.zip",
        "files": {
            "secom.data": "20f0e7ee434f7dcbae0eea9ffff009a2b57f42d6b0dc9a5bd4f00782c0a3374c",
            "secom_labels.data": "126884cf453705c9e61a903fe906f0665a3b45ce3639e621edc5c93c89627e03",
        },
    },
    "ai4i": {
        "url": "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip",
        "files": {"ai4i2020.csv": "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"},
    },
}

SECOM_FEATURES = [f"f{i:03d}" for i in range(590)]

AI4I_RENAME = {
    "Type": "machine_type",
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "machine_failure",
}
AI4I_RAW_FEATURES = ["machine_type", "air_temp_k", "process_temp_k", "rotational_speed_rpm", "torque_nm", "tool_wear_min"]
# Leakage audit (docs/DATASET_CARD.md): columns rejected as model inputs, with the reason.
REJECTED_FEATURES = {
    "secom": {
        "timestamp": "identifies the period, not the unit; using it would let the model memorise when fails clustered",
    },
    "ai4i": {
        "TWF": "failure-mode outcome flag: part of the label definition",
        "HDF": "failure-mode outcome flag: part of the label definition",
        "PWF": "failure-mode outcome flag: part of the label definition",
        "OSF": "failure-mode outcome flag: part of the label definition",
        "RNF": "failure-mode outcome flag: part of the label definition",
        "UDI": "row id; it orders records in time, so it would encode the period",
        "Product ID": "unique serial per record (its first letter duplicates machine_type)",
    },
}

# The five failure-mode flags define the label (machine_failure is their OR, with exceptions); using them as
# inputs would leak the answer, so they are kept only for per-mode analysis.
AI4I_FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(name: str, data_dir: Path = DATA_DIR) -> None:
    """Fetch a dataset zip from UCI and extract only the expected files, verifying their SHA-256."""
    src = SOURCES[name]
    data_dir.mkdir(parents=True, exist_ok=True)
    if all((data_dir / f).exists() and sha256(data_dir / f) == h for f, h in src["files"].items()):
        return
    with urllib.request.urlopen(src["url"], timeout=120) as r:  # noqa: S310 - fixed https URL
        blob = r.read()
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for fname, expected in src["files"].items():
            content = z.read(fname)
            got = hashlib.sha256(content).hexdigest()
            if got != expected:
                raise RuntimeError(f"{fname}: checksum mismatch ({got}), refusing to use it")
            (data_dir / fname).write_bytes(content)


def _require(name: str, data_dir: Path) -> None:
    missing = [f for f in SOURCES[name]["files"] if not (data_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"{missing} not found in {data_dir}; run `python -m linerisk.data` first")


@dataclass
class Dataset:
    X: pd.DataFrame
    y: pd.Series
    meta: pd.DataFrame  # columns not used as features (timestamps, ids, failure modes)


def cross_split_duplicates(X_dev: pd.DataFrame, X_test: pd.DataFrame, decimals: int = 2) -> dict:
    """Test rows that duplicate a development row exactly, or after rounding every value to `decimals` places
    (a near-duplicate check). Missing values compare equal to missing values."""

    def keys(X: pd.DataFrame, rounded: bool) -> pd.Series:
        Z = X.round(decimals) if rounded else X
        return pd.util.hash_pandas_object(Z.astype(str), index=False)

    out = {}
    for name, rounded in (("exact", False), (f"rounded_{decimals}dp", True)):
        dev_keys = set(keys(X_dev, rounded))
        out[name] = int(keys(X_test, rounded).isin(dev_keys).sum())
    return out


def load_secom(data_dir: Path = DATA_DIR) -> Dataset:
    """SECOM, sorted by test timestamp. y = 1 for an in-house line-test fail (the file uses -1 pass / 1 fail)."""
    _require("secom", data_dir)
    X = pd.read_csv(data_dir / "secom.data", sep=r"\s+", header=None, na_values="NaN", dtype=float)
    X.columns = SECOM_FEATURES
    lab = pd.read_csv(data_dir / "secom_labels.data", sep=" ", header=None, names=["label", "timestamp"], quotechar='"')
    lab["timestamp"] = pd.to_datetime(lab["timestamp"], format="%d/%m/%Y %H:%M:%S")
    order = np.argsort(lab["timestamp"].to_numpy(), kind="stable")
    X = X.iloc[order].reset_index(drop=True)
    lab = lab.iloc[order].reset_index(drop=True)
    y = (lab["label"] == 1).astype(int).rename("fail")
    ds = Dataset(X=X, y=y, meta=lab[["timestamp"]])
    _validate("secom", ds)
    return ds


def load_ai4i(data_dir: Path = DATA_DIR) -> Dataset:
    _require("ai4i", data_dir)
    df = pd.read_csv(data_dir / "ai4i2020.csv", encoding="utf-8-sig").rename(columns=AI4I_RENAME)
    ds = Dataset(
        X=df[AI4I_RAW_FEATURES].copy(),
        y=df["machine_failure"].astype(int).rename("failure"),
        meta=df[["UDI", "Product ID", *AI4I_FAILURE_MODES]].copy(),
    )
    _validate("ai4i", ds)
    return ds


def _validate(name: str, ds: Dataset) -> None:
    from linerisk.schemas import validate  # pandera is imported only when real data is loaded

    validate(name, ds.X, ds.y, ds.meta)


if __name__ == "__main__":
    for n in sys.argv[1:] or list(SOURCES):
        download(n)
        print(f"{n}: ok ({', '.join(SOURCES[n]['files'])} in {DATA_DIR})")
