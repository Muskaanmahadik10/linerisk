# Architecture

LineRisk has two halves that share one library: an **offline experiment** that decides *what* would be served, and a
**local FastAPI service** (a portfolio prototype, not deployed anywhere) that serves exactly that decision. The only hand-off between them is `results/<dataset>.json` (plus the saved test predictions, used for the parity check).

```mermaid
flowchart LR
    subgraph offline["Offline: python -m linerisk.experiment"]
        D[UCI download<br/>SHA-256 verified,<br/>pandera schema] --> S[ordered split dev / test<br/>+ cross-split dedup]
        S --> CV[2x5 stratified CV on dev, cached folds<br/>baseline ladder: dummy, SPC heuristic,<br/>linear, RF / LightGBM]
        CV --> SEL[select by CV PR-AUC<br/>among rungs 3-4]
        SEL --> CAL[calibration study<br/>none / sigmoid / isotonic]
        CAL --> THR[cost-based threshold<br/>on dev out-of-fold]
        THR --> TEST[score once on test<br/>bootstrap CIs, paired tests,<br/>5 model seeds, ship criteria]
        TEST --> X[ablations, slices, error examples,<br/>SHAP, drift, forward backtest]
    end
    CV -. params, metrics .-> ML[(MLflow)]
    TEST -. metrics, figures .-> ML
    X --> R[results/dataset.json<br/>+ test predictions + figures]
    R --> RM[README + ERROR_ANALYSIS tables<br/>python -m linerisk.report, checked in CI]
    R --> T
    subgraph online["Local service: Docker image"]
        T[python -m linerisk.train<br/>refit recorded recipe and seed,<br/>parity check vs saved test predictions] --> B[(versioned bundle:<br/>model, threshold, schema,<br/>drift reference, model card)]
        B --> API[FastAPI<br/>/predict /model-card /drift]
    end
    API --> FC[Factory Copilot agent<br/>read-only tools]
```

## Decisions

| Decision | Why |
|---|---|
| Every cleaning step is a scikit-learn transformer inside one `imblearn` Pipeline | Column drops, median imputation, the correlation filter, feature selection and SMOTE are refitted inside each training fold, so nothing about the validation fold leaks into training. A test checks the imputer's medians come from training rows only. |
| Ordered hold-out split for both datasets | SECOM is timestamped; AI4I has no timestamp but its record id behaves like one (temperatures random-walk along it). A model in use only sees *later* units, so the test set is the latest 25 % / 20 %. A random split of the same size is reported next to it to show the difference. |
| Baseline ladder, and model selection by CV PR-AUC among the learned rungs | Each rung (dummy, SPC-style heuristic, logistic regression, RF / LightGBM) has to beat the one below it on the same test rows by a paired bootstrap. PR-AUC measures ranking of the rare class; ROC-AUC looks good at 6 % prevalence even for weak models. The test set is scored after every choice is fixed. The ship criteria were committed in `docs/PROBLEM.md` before the final run. |
| Calibration chosen by out-of-fold Brier score | Class weighting and SMOTE inflate predicted probabilities. A cost threshold is easiest to read on calibrated probabilities, but it is found empirically on out-of-fold scores, so it also works without calibration; "none" is a valid choice and SECOM selected it. `CalibratedClassifierCV(ensemble=False)` keeps one model, so explanations stay simple. |
| Threshold = argmin of expected cost on development out-of-fold predictions | Turns "how many false alarms can we afford?" into an explicit, stated assumption (missed failure = 10 x false alarm) instead of a default 0.5. |
| Explanations from TreeSHAP | LightGBM's own `pred_contrib` (log-odds) needs no extra dependency at serving time; a random forest is explained with `shap.TreeExplainer` (probability units). Each reason in the API says which units it is in. |
| Training and serving share `linerisk.pipelines.make_estimator` | The served model is built by the same function and seed the experiment evaluated. `train` compares the refit's test labels, probabilities (tolerance 1e-6) and alerts with the experiment's saved ones and raises `ParityError` before writing anything if they differ; the bundle version is `<model>-<commit>-<hash>`. In CI, the API is then checked against the saved predictions of the smoke run. |
| MLflow for run tracking, not for serving | The experiment logs every configuration's parameters and CV/test metrics to a local SQLite store, exported to `results/mlflow_runs.csv`; the serving image does not install MLflow. |
| The API validates inputs strictly | Unknown SECOM feature names, AI4I failure-mode flags (label leakage) and out-of-range values get a 422, not a silent prediction. |

## What is deliberately not here

- No hyperparameter search: configurations use fixed defaults so the comparison is between modelling choices, not
  tuning budgets. With 104 SECOM failures, a nested search would mostly fit noise.
- No scheduled retraining or monitoring service: `/drift` is an on-demand check against the training reference, and the
  retraining trigger (more than 20 % of features with PSI > 0.25) is only evaluated in the offline backtest.
- No real plant data, and no claim that these numbers transfer to one.
