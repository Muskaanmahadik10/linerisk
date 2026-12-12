# Interview story

A short, honest walk-through of this project in the order an interviewer usually asks. Every number comes from
`results/*.json` (commit given in the README tables), can be regenerated with `python -m linerisk.reproduce`, and is
checked against those files by `tests/test_claims.py`. AI4I numbers are always from **synthetic** data.

## 1. The problem

There is no client: this is a solo portfolio project on public data. It is framed as two decisions an engineer in a
plant would actually make (written down in [PROBLEM.md](PROBLEM.md) before the final run):

- **SECOM (semiconductor line):** which units get an extra inspection before line test? 6.6 % of units fail; 590
  anonymised process measurements, 4.5 % of values missing.
- **AI4I 2020 (milling machines, synthetic data from a published simulator):** which machine gets a maintenance stop
  now? 3.4 % failures, five failure modes.

The requirements I set: rare positives, a missed failure assumed to cost 10x a false alarm, probabilities a person can
act on, a reason for each alert, and evidence that the model still works on *later* data than it was trained on.

## 2. Technology, and why

| Choice | Why |
|---|---|
| scikit-learn + imbalanced-learn Pipelines | Imputation, column drops, correlation filter, feature selection and SMOTE are refitted inside every CV fold, so the validation fold never leaks into training. |
| Logistic regression, random forest, LightGBM | A baseline ladder: each model has to beat the simpler one below it, not just a dummy. Trees fit tabular sensor data well and have exact TreeSHAP. |
| pandera | Data contracts (types, ranges, no leaking columns) checked in CI. |
| MLflow (local SQLite) | Every configuration's parameters and metrics are logged and exported to `results/mlflow_runs.csv`. |
| FastAPI + pydantic | The same data contract as training: unknown sensors, out-of-range values, a process temperature below the air temperature, an all-missing SECOM row and AI4I failure-mode flags (they would leak the label) return 422. |
| Docker, GitHub Actions, pytest, ruff, mypy, Locust | Lint, types, tests, a smoke run and the Docker build run on every push; latency is measured in a Locust run, not guessed. |

## 3. Approach, step by step

1. Download from UCI with SHA-256 checks; validate schemas; audit leakage (AI4I failure-mode flags and ids removed);
   check that no test row duplicates a development row (0 found in both datasets).
2. Split by time: SECOM by timestamp (latest 25 % is test), AI4I by record id (latest 20 %).
3. Repeated stratified 5-fold CV (2 repeats) on the development part for the whole ladder: dummy, SPC-style
   heuristic, logistic regression, random forest / LightGBM.
4. Select by CV PR-AUC; choose calibration (none / sigmoid / isotonic) by out-of-fold Brier score; set the alert
   threshold where expected cost is lowest on out-of-fold predictions.
5. Score the test split with 1000-resample bootstrap CIs, paired bootstrap tests between rungs, 5 model seeds,
   ablations, slices, error examples, SHAP, covariate shift (PSI, adversarial validation) and a descriptive forward
   backtest with a logged retraining trigger.
6. Refit the recorded recipe for serving. Training refuses to save the bundle unless it reproduces the test labels,
   probabilities (to 1e-6) and alerts.

## 4. My role

Solo portfolio project, built end to end: problem framing, data checks, modelling, evaluation, API, Docker, CI and
documentation. It was developed with an AI coding assistant (Claude Code); the results are regenerated from raw data
by one command, so they do not depend on anyone's word. It is not work done for an employer or a client.

## 5. How it was delivered

- `python -m linerisk.reproduce` runs everything from raw data (about 7 minutes on a quiet 2-core laptop, about 24
  minutes when the same laptop was busy) and rewrites the README tables; CI fails if the generated tables and
  `results/*.json` disagree, and a test checks the hand-written numbers.
- pytest: data contracts, leakage, metrics, an end-to-end run on synthetic data, the API, behavioural tests
  (directional, invariance, minimum functionality) and a training/serving parity test.
- GitHub Actions: ruff, mypy, pytest with coverage, a small smoke training run, and the Docker build.
- FastAPI service with `/predict` (probability, alert, top reasons), `/model-card`, `/drift`; versioned model bundles.

## 6. Results (test split = the latest data, 95 % bootstrap CIs)

| | SECOM (yield, real data) | AI4I (machine failure, synthetic data) |
|---|---|---|
| Selected model | random forest, no calibration step | LightGBM + physics features + SMOTE, isotonic calibration |
| Test PR-AUC | 0.078 (0.063-0.112), prevalence 0.061; a random ranking averages 0.0745 | 0.770 (0.651-0.877), prevalence 0.019 |
| At the alert threshold chosen on development data | 4 of 24 failures caught, 59 false alarms on 368 good units (16 %) | 27 of 39 failures caught (69 %), 2 false alarms on 1961 good units (0.10 %) |
| Recall at 5 % false alarms (ranking diagnostic, cut-off from test negatives) | 0.000 (0.000-0.000) | 0.872 (0.744-0.974) |
| ΔPR-AUC vs logistic regression (paired bootstrap) | -0.018 (-0.062 to +0.014), p 0.21: not better | +0.335 (+0.213 to +0.451), p ≤ 0.001 (no resample of 1000 went the other way) |
| Cost vs best trivial policy (assumed costs, min / 1000 units) | +727 (-765 to +2067): no saving shown | -4020 (-4800 to -3135) |
| Same recipe on a random split | PR-AUC 0.207 (0.145-0.345) | PR-AUC 0.881 (0.813-0.938) |
| Verdict (offline screening criteria) | **did not pass: not ready to ship** | passed, on synthetic data only |

Serving latency (one Locust run: 10 simulated clients sending both request types, one uvicorn worker, Intel
i3-1115G4 laptop, explanations on): AI4I p50 410 ms / p95 570 ms; SECOM p50 1500 ms / p95 1800 ms; 9.0 requests/s
in total. That is one concurrency level, not a load sweep, so I make no saturation claim, and repeat runs on the
same laptop moved a lot with background load.

The honest headline: on synthetic AI4I the model clearly beats the heuristic and linear rungs and, under the assumed
costs, beats the trivial policies; the dataset's documented failure rules come close to it on cost at their own
threshold. On real SECOM no model I tried reliably beat the simple heuristic or the linear model on later data. A
classifier tells development from test units apart with an adversarial AUC of 0.993, so the inputs clearly shifted;
the evaluation cannot say whether that shift is why performance dropped. I report SECOM as not ready to ship.

## 7. Three hook phrases

**"Time-ordered split."** A random split made SECOM look much better: PR-AUC 0.207 versus 0.078 on the latest units
(a gap of 0.13; the two test sets hold different units). A model in use only ever sees later units, so I test on
the latest data and report the random-split number only to show how much it would flatter.

**"Cost-based threshold."** I did not use 0.5. I wrote down assumed costs first (a missed failure costs 10x a false
alarm) and chose the threshold with the lowest expected cost on out-of-fold predictions. On synthetic AI4I that
saves about 4,000 engineer-minutes per 1,000 readings against the best trivial policy (CI -4800 to -3135), under
those assumed costs.

**"Leakage audit."** AI4I ships five failure-mode flags that are only known after the failure, so a model using them
would be reading the answer. I removed them and the ids, rejected them at the API, and checked that no test row duplicates a
training row. All preprocessing is refitted inside each fold, and a test checks the imputer sees training rows only.
