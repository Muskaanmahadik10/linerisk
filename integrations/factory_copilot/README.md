# Using LineRisk models as Factory Copilot tools

[Factory Copilot](https://github.com/Muskaanmahadik10/factory-copilot) is a prototype agent (a portfolio project) that investigates production-line
incidents by calling tools (sensor query, RUL model, maintenance history, SOP search) and drafts a report that a
person approves. [`linerisk_tools.py`](linerisk_tools.py) adds two **read-only** tools that call this repo's API:

| Tool | Calls | Returns |
|---|---|---|
| `predict_machine_failure_risk` | `POST /predict` with `model=ai4i_failure` | failure probability (isotonic-calibrated for this synthetic-data model), alert flag, the model's threshold, top 5 contributing factors, link to the model card |
| `predict_yield_risk` | `POST /predict` with `model=secom_yield` | the same for one SECOM unit's measurements (missing values allowed; this model has no calibration step and did not pass its offline screening criteria) |

The tools have the exact shape of Factory Copilot's `Tool` dataclass (`name, description, schema, handler,
permission`), so registering them is one call:

```python
from factory_copilot.tools.registry import build_default_registry
from integrations.factory_copilot.linerisk_tools import register_linerisk_tools

registry = build_default_registry()
register_linerisk_tools(registry, base_url="http://localhost:8000")  # LineRisk API running (docker run -p 8000:8000 linerisk)
registry.call(
    "predict_machine_failure_risk",
    {
        "machine_type": "M",
        "air_temp_k": 300.0,
        "process_temp_k": 310.0,
        "rotational_speed_rpm": 1400,
        "torque_nm": 60.0,
        "tool_wear_min": 200,
    },
)
```

What carries over from Factory Copilot's design without changes:

- Arguments are validated by the registry's pydantic step before the handler runs (an unknown machine type is an
  `invalid arguments` error, not a request).
- Outputs pass through the registry's injection scan like every other tool output.
- Both tools are `read`: they never open a work order. Any action still goes through the approval gate.
- An unreachable service or a 4xx/5xx becomes an `{"error": ...}` result the agent can report, not an exception.

## Limits, stated plainly

- **The data do not line up.** Factory Copilot's machines are synthetic C-MAPSS-style units with 12 sensors
  (vibration, temperatures, coolant flow...). The LineRisk models expect AI4I operating-point inputs or SECOM's 590
  anonymised measurements. Nothing maps one to the other, so the agent could not call these tools on its own
  incidents without a feature mapping that does not exist yet. The adapter shows the integration contract; it is
  not an end-to-end feature.
- Factory Copilot itself was **not modified**. Adding the tools to its default registry or its prompts would be a
  separate change in that repo, together with evaluation cases that use them.
- Tested here: the tool specs, both handlers against the real API (FastAPI test client), error handling, and
  registration on a stub with Factory Copilot's `Tool` fields. When Factory Copilot is importable, a test also
  registers the tools on its real `ToolRegistry` and calls one through `registry.call`.
