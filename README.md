# LineRisk

**Yield and machine-failure risk models on public manufacturing data, built the way a production ML model should be
checked: leakage-safe cleaning, time-ordered evaluation, imbalance-aware metrics, calibrated probabilities, a
cost-based alert threshold, SHAP explanations, a drift check, and a small API with a model card.**

Portfolio project (classical ML, no LLMs). Two public UCI datasets:

- **SECOM**: 1,567 semiconductor units, 590 anonymised process measurements, pass/fail at line test, 6.6 % fails, 4.5 % of values missing.
- **AI4I 2020**: 10,000 synthetic milling-machine records, 3.4 % failures across five failure modes.

**SECOM:** <!-- SUMMARY:secom:start -->
<!-- SUMMARY:secom:end -->

**AI4I:** <!-- SUMMARY:ai4i:start -->
<!-- SUMMARY:ai4i:end -->

## Results

All numbers below are written into this file by `python -m linerisk.report` from `reports/results.json`, which
`python -m linerisk.experiment` produces. Nothing in these tables is typed by hand.

### SECOM: semiconductor line-test fail (yield)

<!-- RESULTS:secom:start -->
<!-- RESULTS:secom:end -->

### AI4I 2020: machine failure

<!-- RESULTS:ai4i:start -->
<!-- RESULTS:ai4i:end -->

## Serving latency

<!-- LATENCY:start -->
<!-- LATENCY:end -->

## Method

## Run it

```bash
python -m venv .venv && .venv/Scripts/activate        # Windows; source .venv/bin/activate elsewhere
pip install -r requirements-dev.txt && pip install -e .
python -m linerisk.data          # download SECOM + AI4I from UCI, SHA-256 verified
python -m linerisk.experiment    # CV comparison, calibration, threshold, test, SHAP, drift -> reports/, MLflow
python -m linerisk.report        # results tables -> README.md, reports/results.md
python -m linerisk.train         # serving bundles -> models/
python -m pytest --cov           # tests (synthetic stand-ins; real-data checks run when the files exist)
uvicorn linerisk.api:app --port 8000    # http://localhost:8000/docs
mlflow ui --backend-store-uri sqlite:///mlflow.db                # browse the logged runs
```

Docker (downloads the data and fits the recorded recipe at build time):

```bash
docker build -t linerisk .
docker run --rm -p 8000:8000 linerisk
curl -X POST localhost:8000/predict -H "content-type: application/json" \
  -d '{"model":"ai4i_failure","records":[{"machine_type":"L","air_temp_k":300,"process_temp_k":310,"rotational_speed_rpm":1400,"torque_nm":55,"tool_wear_min":200}]}'
curl "localhost:8000/model-card/secom_yield?format=markdown"
```

## API

| Endpoint | What it does |
|---|---|
| `GET /health` | loaded models |
| `GET /models` | threshold, training time and headline test metrics per model |
| `GET /model-card/{model}` | model card generated from the measured results (`?format=markdown` for text) |
| `POST /predict` | `{"model": "secom_yield" \| "ai4i_failure", "records": [...]}` → calibrated probability, alert flag, top contributing features (TreeSHAP log-odds) per record |
| `POST /drift` | PSI of a batch (≥ 30 records) against the training reference |

Inputs are validated: unknown SECOM feature names, AI4I failure-mode flags (they would leak the label) and
out-of-range values return 422.

## Factory Copilot tie-in

[`integrations/factory_copilot/`](integrations/factory_copilot/) exposes both models as read-only tools with the
exact `Tool` shape of my [Factory Copilot](https://github.com/Muskaanmahadik10/factory-copilot) agent, so its
investigation loop could ask for a calibrated failure probability and cite the model card. The README there states
the gap honestly: Factory Copilot's synthetic machines do not have these input features, so this is an integration
contract, tested against the real API, not an end-to-end feature.

## Repository map

```
linerisk/
  data.py         download + SHA-256 check, loaders (SECOM sorted by timestamp)
  features.py     fold-safe transformers: sparse-column drop, correlation filter, AI4I physics features; missingness summary
  pipelines.py    the configurations, ordered split, make_estimator (shared by experiment and serving)
  metrics.py      PR-AUC, recall at a fixed false-alarm rate, ECE, cost curve and cost-optimal threshold, bootstrap CIs
  drift.py        PSI reference (missing values get their own bin), adversarial validation
  explain.py      TreeSHAP / linear contributions per prediction
  experiment.py   CV comparison, selection, calibration study, threshold, test, SHAP, drift, figures, MLflow
  train.py        refit the recorded recipe, verify it reproduces the test score, save the serving bundle
  model_card.py   model card built from the results
  report.py       results.json -> Markdown tables in this README
  api.py          FastAPI service
integrations/factory_copilot/   tool adapter + notes
tests/            synthetic SECOM/AI4I stand-ins; end-to-end experiment -> train -> API -> adapter
docs/ARCHITECTURE.md            diagram and design decisions
```

## Limitations

## Data and licence

SECOM (McCann & Johnston, 2008) and AI4I 2020 (Matzka, 2020) are from the UCI Machine Learning Repository under
CC BY 4.0. They are downloaded at run time, not stored in this repository. Code: MIT.
