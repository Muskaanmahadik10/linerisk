"""FastAPI service.

    uvicorn linerisk.api:app --port 8000      # docs at http://localhost:8000/docs

GET  /health                    which models are loaded
GET  /models                    threshold, version and headline test metrics per model
GET  /model-card/{model}        the model card (JSON, or ?format=markdown)
POST /predict                   calibrated failure probability, alert flag and top reasons per record
POST /drift                     PSI of a batch of records against the model's training reference
"""

from __future__ import annotations

import math
from functools import cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from linerisk.config import MODELS_DIR
from linerisk.data import SECOM_FEATURES
from linerisk.explain import top_reasons
from linerisk.model_card import to_markdown

ModelName = Literal["secom_yield", "ai4i_failure"]

app = FastAPI(
    title="LineRisk",
    version="0.1.0",
    description="Yield and machine-failure risk models trained on public UCI data (SECOM, AI4I 2020). Portfolio project: outputs are screening signals for a person, not automatic decisions.",
)


class Ai4iRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    machine_type: Literal["L", "M", "H"]
    air_temp_k: float = Field(ge=250, le=350)
    process_temp_k: float = Field(ge=250, le=350)
    rotational_speed_rpm: float = Field(gt=0, le=10000)
    torque_nm: float = Field(ge=0, le=200)
    tool_wear_min: float = Field(ge=0, le=1000)


_SECOM_SET = set(SECOM_FEATURES)


class SecomRecord(BaseModel):
    """Measurements keyed f000..f589. Omitted or null measurements are treated as missing."""

    model_config = ConfigDict(extra="forbid")
    features: dict[str, float | None] = Field(min_length=1)

    @field_validator("features")
    @classmethod
    def known_names(cls, v: dict[str, float | None]):
        unknown = sorted(set(v) - _SECOM_SET)
        if unknown:
            raise ValueError(f"unknown feature names {unknown[:5]}; expected f000..f589")
        bad = [k for k, x in v.items() if x is not None and not math.isfinite(x)]
        if bad:
            raise ValueError(f"non-finite values for {bad[:5]}; use null for missing")
        return v


class PredictRequest(BaseModel):
    model: ModelName
    records: list[dict] = Field(min_length=1, max_length=1000)
    explain: bool = True
    top_k: int = Field(default=5, ge=1, le=20)


class DriftRequest(BaseModel):
    model: ModelName
    records: list[dict] = Field(min_length=30, max_length=20000)


class Prediction(BaseModel):
    probability: float
    alert: bool
    top_reasons: list[dict] = []


class PredictResponse(BaseModel):
    model: str
    model_version: str
    threshold: float
    predictions: list[Prediction]
    note: str


@cache
def _bundle(name: str, models_dir: str) -> dict:
    path = Path(models_dir) / f"{name}.joblib"
    if not path.exists():
        raise HTTPException(503, f"model {name} not trained; run `python -m linerisk.train`")
    return joblib.load(path)


def bundle(name: str) -> dict:
    return _bundle(name, str(MODELS_DIR))


def available() -> list[str]:
    return sorted(p.stem for p in Path(MODELS_DIR).glob("*.joblib"))


def to_frame(name: str, records: list[dict]) -> pd.DataFrame:
    from pydantic import ValidationError

    try:
        if name == "ai4i_failure":
            rows = [Ai4iRecord(**r).model_dump() for r in records]
            return pd.DataFrame(rows)
        rows = [SecomRecord(**r).features for r in records]
        return pd.DataFrame(rows, columns=SECOM_FEATURES, dtype=float)
    except ValidationError as e:
        raise HTTPException(422, e.errors(include_url=False, include_context=False)) from None
    except TypeError as e:
        raise HTTPException(422, str(e)) from None


@app.get("/health")
def health():
    return {"status": "ok", "models": available()}


@app.get("/models")
def models():
    out = []
    for name in available():
        b = bundle(name)
        t = b["card"]["metrics"]["test"]
        out.append(
            {
                "model": name,
                "title": b["card"]["title"],
                "threshold": b["threshold"],
                "trained_utc": b["trained_utc"],
                "version": b["version"],
                "test_pr_auc": t["pr_auc"],
                "test_prevalence": b["card"]["metrics"]["test_prevalence"],
            }
        )
    return out


@app.get("/model-card/{name}")
def model_card(name: ModelName, format: Literal["json", "markdown"] = Query("json")):
    card = bundle(name)["card"]
    return PlainTextResponse(to_markdown(card), media_type="text/markdown") if format == "markdown" else card


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    b = bundle(req.model)
    X = to_frame(req.model, req.records)
    p = b["estimator"].predict_proba(X)[:, 1]
    reasons = top_reasons(b["estimator"], X, req.top_k) if req.explain else [[] for _ in range(len(X))]
    return PredictResponse(
        model=req.model,
        model_version=b["version"],
        threshold=b["threshold"],
        predictions=[
            Prediction(probability=float(pi), alert=bool(pi >= b["threshold"]), top_reasons=r) for pi, r in zip(p, reasons, strict=True)
        ],
        note="Probability from the model and calibration chosen on development data (see the model card). Reasons are SHAP or linear contributions of the uncalibrated model (units given per reason). A screening signal for a person to review, not a decision.",
    )


@app.post("/drift")
def drift(req: DriftRequest):
    b = bundle(req.model)
    X = to_frame(req.model, req.records)
    return {"model": req.model} | b["drift_reference"].report(X)
