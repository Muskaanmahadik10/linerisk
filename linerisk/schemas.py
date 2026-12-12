"""Data contracts (pandera). Run on every load, and in CI by tests/test_data.py.

Ranges are physical or documented limits widened slightly, not the observed min/max, so they catch unit or parsing
errors (Celsius instead of Kelvin, a shifted column) without rejecting normal variation."""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa

from linerisk.data import AI4I_FAILURE_MODES, AI4I_RAW_FEATURES, SECOM_FEATURES

# One contract for training data and API requests (linerisk.api imports these).
SECOM_ABS_MAX = 1e6
AI4I_RANGES: dict[str, tuple[float, float]] = {
    "air_temp_k": (280, 320),  # Kelvin; ~300 K in the data
    "process_temp_k": (290, 330),
    "rotational_speed_rpm": (500, 4000),
    "torque_nm": (0, 120),
    "tool_wear_min": (0, 300),
}

SECOM_X = pa.DataFrameSchema(
    {
        c: pa.Column(float, nullable=True, checks=pa.Check(lambda s: s.dropna().abs() < SECOM_ABS_MAX, element_wise=False))
        for c in SECOM_FEATURES
    },
    strict=True,
    ordered=True,
    checks=[pa.Check(lambda df: df.isna().to_numpy().mean() < 0.10, error="more than 10 % of SECOM values missing")],
)

SECOM_META = pa.DataFrameSchema(
    {"timestamp": pa.Column("datetime64[ns]", checks=[pa.Check.in_range(pd.Timestamp("2008-01-01"), pd.Timestamp("2009-01-01"))])},
    checks=[pa.Check(lambda df: df["timestamp"].is_monotonic_increasing, error="SECOM rows must be in time order")],
)

AI4I_X = pa.DataFrameSchema(
    {
        "machine_type": pa.Column(str, pa.Check.isin(["L", "M", "H"])),
        "air_temp_k": pa.Column(float, pa.Check.in_range(*AI4I_RANGES["air_temp_k"])),
        "process_temp_k": pa.Column(float, pa.Check.in_range(*AI4I_RANGES["process_temp_k"])),
        "rotational_speed_rpm": pa.Column(int, pa.Check.in_range(*AI4I_RANGES["rotational_speed_rpm"])),
        "torque_nm": pa.Column(float, pa.Check.in_range(*AI4I_RANGES["torque_nm"])),
        "tool_wear_min": pa.Column(int, pa.Check.in_range(*AI4I_RANGES["tool_wear_min"])),
    },
    strict=True,
    ordered=True,
    checks=[pa.Check(lambda df: (df["process_temp_k"] > df["air_temp_k"]).all(), error="process temperature must exceed air temperature")],
)

AI4I_META = pa.DataFrameSchema(
    {
        "UDI": pa.Column(int, [pa.Check(lambda s: s.is_monotonic_increasing), pa.Check(lambda s: s.is_unique)]),
        "Product ID": pa.Column(str, [pa.Check.str_matches(r"^[LMH]\d{5}$"), pa.Check(lambda s: s.is_unique)]),
        **{m: pa.Column(int, pa.Check.isin([0, 1])) for m in AI4I_FAILURE_MODES},
    },
    strict=True,
)

LABEL = pa.SeriesSchema(int, pa.Check.isin([0, 1]))

assert list(AI4I_X.columns) == AI4I_RAW_FEATURES


def validate(dataset: str, X: pd.DataFrame, y: pd.Series, meta: pd.DataFrame) -> None:
    """Raise pandera.errors.SchemaErrors listing every violation (lazy=True)."""
    if dataset == "secom":
        SECOM_X.validate(X, lazy=True)
        SECOM_META.validate(meta, lazy=True)
    else:
        AI4I_X.validate(X, lazy=True)
        AI4I_META.validate(meta, lazy=True)
        # the type letter is also the first character of the product id: both must agree
        if not (meta["Product ID"].str[0] == X["machine_type"]).all():
            raise ValueError("AI4I machine_type disagrees with Product ID prefix")
    LABEL.validate(y)
