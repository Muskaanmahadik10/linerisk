"""The Factory Copilot adapter, called through the real API (FastAPI TestClient as the HTTP client)."""

import importlib.util
from dataclasses import dataclass, field

import httpx
import pytest

from integrations.factory_copilot.linerisk_tools import MachineFailureRiskIn, YieldRiskIn, make_tool_specs, register_linerisk_tools

ROW = {
    "machine_type": "M",
    "air_temp_k": 300.0,
    "process_temp_k": 310.0,
    "rotational_speed_rpm": 1400,
    "torque_nm": 60.0,
    "tool_wear_min": 200,
}


def test_specs_match_factory_copilot_tool_fields(client):
    specs = make_tool_specs(client=client)
    assert {s["name"] for s in specs} == {"predict_machine_failure_risk", "predict_yield_risk"}
    for s in specs:
        assert set(s) == {"name", "description", "schema", "handler", "permission"}
        assert s["permission"] == "read"


def test_machine_failure_tool_returns_citable_result(client):
    spec = next(s for s in make_tool_specs(client=client) if s["name"] == "predict_machine_failure_risk")
    out = spec["handler"](MachineFailureRiskIn(**ROW))
    assert 0 <= out["failure_probability"] <= 1
    assert out["model"] == "ai4i_failure" and out["model_card"] == "/model-card/ai4i_failure"
    assert isinstance(out["alert"], bool) and out["top_factors"]


def test_yield_tool_and_errors(client):
    spec = next(s for s in make_tool_specs(client=client) if s["name"] == "predict_yield_risk")
    assert "failure_probability" in spec["handler"](YieldRiskIn(features={"f005": 1.0}))
    assert spec["handler"](YieldRiskIn(features={"bogus": 1.0}))["error"] == "linerisk returned 422"


def test_unreachable_service_is_an_error_not_an_exception():
    def boom(request):
        raise httpx.ConnectError("down")

    spec = make_tool_specs(client=httpx.Client(base_url="http://x", transport=httpx.MockTransport(boom)))[0]
    assert spec["handler"](MachineFailureRiskIn(**ROW)) == {"error": "linerisk unreachable: ConnectError"}


@pytest.mark.skipif(importlib.util.find_spec("factory_copilot") is None, reason="Factory Copilot not installed")
def test_registers_on_real_factory_copilot_registry(client):  # pragma: no cover - needs the other repo
    from factory_copilot.guardrails import ApprovalGate
    from factory_copilot.tools.registry import ToolRegistry

    reg = ToolRegistry(gate=ApprovalGate())
    register_linerisk_tools(reg, client=client)
    out = reg.call("predict_machine_failure_risk", ROW)
    assert 0 <= out["failure_probability"] <= 1
    assert reg.call("predict_machine_failure_risk", ROW | {"machine_type": "Q"})["error"] == "invalid arguments"


def test_register_with_stub_tool(monkeypatch, client):
    """Without Factory Copilot installed: a stub module with the same Tool dataclass."""
    import sys
    import types

    @dataclass
    class Tool:
        name: str
        description: str
        schema: type
        handler: object
        permission: str = "read"

    @dataclass
    class Reg:
        tools: dict = field(default_factory=dict)

        def register(self, t):
            self.tools[t.name] = t

    mod = types.ModuleType("factory_copilot.tools.registry")
    mod.Tool = Tool
    for name in ("factory_copilot", "factory_copilot.tools"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "factory_copilot.tools.registry", mod)
    reg = Reg()
    assert register_linerisk_tools(reg, client=client) == ["predict_machine_failure_risk", "predict_yield_risk"]
    assert reg.tools["predict_yield_risk"].permission == "read"
