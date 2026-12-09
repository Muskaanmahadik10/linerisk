# Résumé bullets (LineRisk, portfolio project)

Personal portfolio project on public UCI data, not employment or client work. Numbers are from `results/*.json`;
regenerate with `make reproduce`. Use 3-4 of these under "Projects", not "Experience".

- **LineRisk: manufacturing failure-risk models (Python, scikit-learn, LightGBM, FastAPI, Docker).** Built leakage-safe
  pipelines on SECOM (590 sensors, 6.6 % fails) and AI4I 2020 (3.4 % failures), with in-fold imputation, feature
  filtering and SMOTE, evaluated on a time-ordered hold-out against a dummy → SPC-heuristic → linear → boosting ladder
  with paired bootstrap tests.
- **Machine-failure model:** test PR-AUC 0.770 (95 % CI 0.651-0.877) at 1.9 % prevalence and 87 % recall at a 5 %
  false-alarm rate (CI 74-97 %). Beats logistic regression by +0.335 PR-AUC (p < 0.001). Isotonic calibration (test ECE
  0.003) and a cost-based alert threshold cut expected cost by about 4,000 engineer-minutes per 1,000 readings vs the
  best trivial policy, under stated cost assumptions.
- **Honest negative result:** on SECOM no model beat the SPC heuristic or the linear baseline on later data (test
  PR-AUC 0.078, CI 0.063-0.112). A random split would have reported 0.207, and adversarial validation (AUC 0.993) showed
  the drift, so I documented the model as not ready to ship, with a backtest and a PSI-based retraining trigger.
- **MLOps:** pandera data contracts, MLflow tracking, a FastAPI service with SHAP reasons, a model card and a
  training/serving parity test; Docker; GitHub Actions CI (ruff, mypy, pytest, smoke training run); p50/p95 latency
  measured with Locust; one-command reproduction that regenerates every README table.
