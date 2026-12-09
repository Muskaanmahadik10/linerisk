# Architecture

LineRisk has two halves that share one library: an **offline experiment** that decides *what* to deploy, and an
**online service** that serves exactly that decision. The only hand-off between them is `reports/results.json`.

```mermaid
flowchart LR
    subgraph offline["Offline: python -m linerisk.experiment"]
        D[UCI download<br/>SHA-256 verified] --> S[ordered split<br/>dev / test]
        S --> CV[repeated stratified CV on dev<br/>10 SECOM + 7 AI4I configs]
        CV --> SEL[select by CV PR-AUC]
        SEL --> CAL[calibration study<br/>none / sigmoid / isotonic]
        CAL --> THR[cost-based threshold<br/>on dev out-of-fold]
        THR --> TEST[score once on test<br/>bootstrap CIs]
        TEST --> X[SHAP + drift<br/>PSI, adversarial AUC]
    end
    CV -. params, metrics .-> ML[(MLflow)]
    TEST -. metrics, figures .-> ML
    X --> R[reports/results.json<br/>+ figures]
    R --> RM[README tables<br/>python -m linerisk.report]
    R --> T
    subgraph online["Online: Docker image"]
        T[python -m linerisk.train<br/>refit recorded recipe,<br/>check test PR-AUC reproduces] --> B[(model bundle:<br/>model, threshold, schema,<br/>drift reference, model card)]
        B --> API[FastAPI<br/>/predict /model-card /drift]
    end
    API --> FC[Factory Copilot agent<br/>read-only tools]
```

## Decisions

| Decision | Why |
|---|---|
| Every cleaning step is a scikit-learn transformer inside one `imblearn` Pipeline | Column drops, median imputation, the correlation filter, feature selection and SMOTE are refitted inside each training fold, so nothing about the validation fold leaks into training. A test checks the imputer's medians come from training rows only. |
| Ordered hold-out split for both datasets | SECOM is timestamped; AI4I has no timestamp but its record id behaves like one (temperatures random-walk along it). A model is deployed on *future* units, so the test set is the latest 25 % / 20 %. A random split of the same size is reported next to it to show the difference. |
| Model selection by CV PR-AUC, decided before the test set is scored | PR-AUC measures ranking of the rare class; ROC-AUC looks good at 6 % prevalence even for weak models. The test set is scored once, after every choice is fixed. |
| Calibration chosen by out-of-fold Brier score | Class weighting and SMOTE inflate predicted probabilities. A threshold expressed as a cost trade-off only makes sense on calibrated probabilities. `CalibratedClassifierCV(ensemble=False)` keeps one model, so explanations stay simple. |
| Threshold = argmin of expected cost on development out-of-fold predictions | Turns "how many false alarms can we afford?" into an explicit, stated assumption (missed failure = 10 x false alarm) instead of a default 0.5. |
| Explanations from the booster's own TreeSHAP (`pred_contrib`) | Exact for tree models and needs no extra dependency at serving time. |
| Training and serving share `linerisk.pipelines.make_estimator` | The served model is built by the same function the experiment evaluated; `train` refuses to hide a mismatch: the model card records whether the refit reproduces the reported test PR-AUC. |
| MLflow is optional | The experiment logs every configuration's parameters and CV/test metrics; the serving image does not install MLflow. |
| The API validates inputs strictly | Unknown SECOM feature names, AI4I failure-mode flags (label leakage) and out-of-range values get a 422, not a silent prediction. |

## What is deliberately not here

- No hyperparameter search: configurations use fixed defaults so the comparison is between modelling choices, not
  tuning budgets. With 104 SECOM failures, a nested search would mostly fit noise.
- No scheduled retraining or monitoring service: `/drift` is an on-demand check against the training reference.
- No real plant data, and no claim that these numbers transfer to one.
