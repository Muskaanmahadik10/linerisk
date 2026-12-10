# Interview story

A short, honest walk-through of this project in the order an interviewer usually asks. Every number comes from
`results/*.json` (commit given in the README tables) and can be regenerated with `make reproduce`.

## 1. The problem

There is no client: this is a solo portfolio project on public data. It is framed as two decisions an engineer in a
plant would actually make (written down in [PROBLEM.md](PROBLEM.md) before the final run):

- **SECOM (semiconductor line):** which units get an extra inspection before line test? 6.6 % of units fail; 590
  anonymised process measurements, 4.5 % of values missing.
- **AI4I 2020 (milling machines):** which machine gets a maintenance stop now? 3.4 % failures, five failure modes.

The requirements I set: rare positives, a missed failure assumed to cost 10x a false alarm, probabilities a person can
act on, a reason for each alert, and evidence that the model still works on *later* data than it was trained on.

## 2. Technology, and why

| Choice | Why |
|---|---|
| scikit-learn + imbalanced-learn Pipelines | Imputation, column drops, correlation filter, feature selection and SMOTE are refitted inside every CV fold, so the validation fold never leaks into training. |
| Logistic regression, random forest, LightGBM | A baseline ladder: each model has to beat the simpler one below it, not just a dummy. Trees fit tabular sensor data well and have exact TreeSHAP. |
| pandera | Data contracts (types, ranges, no leaking columns) checked in CI. |
| MLflow (local SQLite) | Every configuration's parameters and metrics are logged and exported to `results/mlflow_runs.csv`. |
| FastAPI + pydantic | Strict input validation: unknown sensors, out-of-range values and AI4I failure-mode flags (they would leak the label) return 422. |
| Docker, GitHub Actions, pytest, ruff, mypy, Locust | The same checks run on every push; latency is measured under load, not guessed. |

## 3. Approach, step by step

1. Download from UCI with SHA-256 checks; validate schemas; audit leakage (AI4I failure-mode flags and ids removed);
   check that no test row duplicates a development row (0 found in both datasets).
2. Split by time: SECOM by timestamp (latest 25 % is test), AI4I by record id (latest 20 %).
3. Repeated stratified 5-fold CV (2 repeats) on the development part for the whole ladder: dummy, SPC-style
   heuristic, logistic regression, random forest / LightGBM.
4. Select by CV PR-AUC; choose calibration (none / sigmoid / isotonic) by out-of-fold Brier score; set the alert
   threshold where expected cost is lowest on out-of-fold predictions.
5. Score the test split with 1000-resample bootstrap CIs, paired bootstrap tests between rungs, 5 model seeds,
   ablations, slices, error examples, SHAP, drift (PSI, adversarial validation) and a forward backtest with a
   retraining trigger.
6. Refit the recorded recipe for serving and check it reproduces the test predictions exactly.

## 4. My role

Solo portfolio project, built end to end: problem framing, data checks, modelling, evaluation, API, Docker, CI and
documentation. It was developed with an AI coding assistant (Claude Code); the results are regenerated from raw data
by one command, so they do not depend on anyone's word. It is not work done for an employer or a client.

## 5. How it was delivered

- `make reproduce` runs everything from raw data (about 7 minutes on a 2-core laptop CPU) and rewrites the README
  tables; CI fails if the README and `results/*.json` disagree.
- pytest: data contracts, leakage, metrics, an end-to-end run on synthetic data, the API, behavioural tests
  (directional, invariance, minimum functionality) and a training/serving parity test.
- GitHub Actions: ruff, mypy, pytest with coverage, a small smoke training run, and the Docker build.
- FastAPI service with `/predict` (probability, alert, top reasons), `/model-card`, `/drift`; versioned model bundles.

## 6. Results (test split = the latest data, 95 % bootstrap CIs)

| | SECOM (yield) | AI4I (machine failure) |
|---|---|---|
| Selected model | random forest, no calibration step | LightGBM + physics features + SMOTE, isotonic calibration |
| Test PR-AUC | 0.078 (0.063-0.112), prevalence 0.061 | 0.770 (0.651-0.877), prevalence 0.019 |
| Recall at 5 % false alarms | 0.000 (0.000-0.000) | 0.872 (0.744-0.974) |
| ΔPR-AUC vs logistic regression (paired bootstrap) | -0.018 (-0.062 to +0.014), p 0.210: not better | +0.335 (+0.213 to +0.451), p < 0.001 |
| Cost vs best trivial policy (min / 1000 units) | +727 (-765 to +2067): no saving shown | -4020 (-4800 to -3135) |
| Same recipe on a random split | PR-AUC 0.207 (0.145-0.345) | PR-AUC 0.881 (0.813-0.938) |
| Verdict (pre-registered criteria) | **not ready to ship** | ready as a screening aid |

Serving latency (Locust, 10 concurrent users, one uvicorn worker, Intel i3-1115G4 laptop, explanations on): AI4I
p50 410 ms / p95 570 ms; SECOM p50 1500 ms / p95 1800 ms. One worker saturates at about 4-5 requests/s, so most of
this is queueing; it varied about 2x between runs with background load.

The honest headline: on AI4I the model clearly beats every simpler rung and saves cost under the assumed costs. On
SECOM nothing I tried beats the simple heuristic or the linear model on later data. The process drifts so much
that a classifier can tell development from test units with an adversarial AUC of 0.993, so I report SECOM as not
ready to ship.

## 7. Three hook phrases

**"Time-ordered split."** A random split made SECOM look about 2.7 times better than it is: PR-AUC 0.207 versus 0.078 on
the latest units. Because a deployed model only ever sees future data, I test on the latest data and report the
random-split number only to show how much it would flatter.

**"Cost-based threshold."** I did not use 0.5. I wrote down assumed costs first (a missed failure costs 10x a false
alarm) and chose the threshold with the lowest expected cost on out-of-fold predictions. For AI4I that saves about
4,000 engineer-minutes per 1,000 readings against the best trivial policy (CI -4800 to -3135).

**"Leakage audit."** AI4I ships five failure-mode flags that are only known after the failure, so a model using them
would be reading the answer. I removed them and the ids, rejected them at the API, and checked that no test row duplicates a
training row. All preprocessing is refitted inside each fold, and a test checks the imputer sees training rows only.
