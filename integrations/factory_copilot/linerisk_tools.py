"""Expose the LineRisk models as read-only tools for Factory Copilot's agent.

Factory Copilot (github.com/Muskaanmahadik10/factory-copilot) registers tools as
`Tool(name, description, schema, handler, permission)`, where `schema` is a pydantic model and `handler` receives
the validated arguments and returns a dict. This module builds tools of exactly that shape that call the LineRisk
HTTP API, so the agent can ask "what is the failure risk at this operating point?" and cite a
probability, the model's alert threshold and the features behind it.

    from integrations.factory_copilot.linerisk_tools import register_linerisk_tools
    register_linerisk_tools(registry, base_url="http://localhost:8000")   # registry = Factory Copilot ToolRegistry

Nothing here imports Factory Copilot unless `register_linerisk_tools` is called, and Factory Copilot itself is not
modified. Both tools are "read" tools: they return a prediction and never create a work order; in Factory Copilot
any action still goes through its human approval gate.
"""

from __future__ import annotations

from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

NOTE = "Probability (calibrated where the model card says so) from a LineRisk model trained on public UCI data; a screening signal, not a diagnosis."


class MachineFailureRiskIn(BaseModel):
    machine_type: Literal["L", "M", "H"] = Field(description="Product quality variant: L, M or H")
    air_temp_k: float = Field(ge=250, le=350)
    process_temp_k: float = Field(ge=250, le=350)
    rotational_speed_rpm: float = Field(gt=0, le=10000)
    torque_nm: float = Field(ge=0, le=200)
    tool_wear_min: float = Field(ge=0, le=1000)


class YieldRiskIn(BaseModel):
    features: dict[str, float | None] = Field(min_length=1, description="SECOM measurements keyed f000..f589; null = missing")


def _client(base_url: str, client: httpx.Client | None) -> httpx.Client:
    return client or httpx.Client(base_url=base_url, timeout=10.0)


def _call(http: httpx.Client, model: str, record: dict[str, Any]) -> dict:
    try:
        r = http.post("/predict", json={"model": model, "records": [record], "explain": True, "top_k": 5})
    except httpx.HTTPError as e:
        return {"error": f"linerisk unreachable: {type(e).__name__}"}
    if r.status_code != 200:
        return {
            "error": f"linerisk returned {r.status_code}",
            "details": r.json() if r.headers.get("content-type", "").startswith("application/json") else r.text[:300],
        }
    body = r.json()
    p = body["predictions"][0]
    return {
        "model": body["model"],
        "failure_probability": p["probability"],
        "alert": p["alert"],
        "alert_threshold": body["threshold"],
        "top_factors": [
            {"feature": t["feature"], "direction": t["direction"], "contribution": t["contribution"], "units": t["units"]}
            for t in p["top_reasons"]
        ],
        "model_card": f"/model-card/{body['model']}",
        "note": NOTE,
    }


def make_tool_specs(base_url: str = "http://localhost:8000", client: httpx.Client | None = None) -> list[dict]:
    """Tool specs as plain dicts with the fields of Factory Copilot's `Tool` dataclass."""
    http = _client(base_url, client)
    return [
        {
            "name": "predict_machine_failure_risk",
            "description": "Probability that a machine at this operating point (type, temperatures, speed, torque, tool wear) fails, with the alert threshold and the top contributing factors. Read-only.",
            "schema": MachineFailureRiskIn,
            "handler": lambda a: _call(http, "ai4i_failure", a.model_dump()),
            "permission": "read",
        },
        {
            "name": "predict_yield_risk",
            "description": "Probability that a wafer lot fails line test given its process measurements (SECOM f000..f589; missing allowed), with the alert threshold and top contributing measurements. Read-only.",
            "schema": YieldRiskIn,
            "handler": lambda a: _call(http, "secom_yield", {"features": a.features}),
            "permission": "read",
        },
    ]


def register_linerisk_tools(registry, base_url: str = "http://localhost:8000", client: httpx.Client | None = None) -> list[str]:
    """Register both tools on a Factory Copilot ToolRegistry. Returns the tool names."""
    from factory_copilot.tools.registry import Tool  # imported here so this module works without Factory Copilot

    specs = make_tool_specs(base_url, client)
    for s in specs:
        registry.register(Tool(**s))
    return [s["name"] for s in specs]
