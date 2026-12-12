# Résumé bullets (LineRisk, portfolio project)

Personal portfolio project on public UCI data, not employment or client work. Numbers are from `results/*.json`;
regenerate with `python -m linerisk.reproduce`; `tests/test_claims.py` checks them. Use 3-4 of these under
"Projects", not "Experience". Keep "synthetic" next to every AI4I number when a bullet is copied on its own.

- **LineRisk: manufacturing failure-risk models (Python, scikit-learn, LightGBM, FastAPI, Docker).** Built leakage-safe
  pipelines on real SECOM data (590 sensors, 6.6 % fails) and synthetic AI4I 2020 data (3.4 % failures), with in-fold imputation, feature
  filtering and SMOTE, evaluated on a time-ordered hold-out against a dummy → SPC-heuristic → linear → boosting ladder
  with paired bootstrap tests.
- **Machine-failure model (synthetic AI4I simulator data):** test PR-AUC 0.770 (95 % CI 0.651-0.877) at 1.9 %
  prevalence; at the alert threshold chosen on development data it caught 27 of 39 failures with 2 false alarms in
  1,961 good records. Beats logistic regression by +0.335 PR-AUC (paired bootstrap, p ≤ 0.001). Isotonic calibration
  (test ECE 0.003) and a cost-based threshold cut simulated expected cost by about 4,000 engineer-minutes per 1,000
  readings vs the best trivial policy, under assumed costs.
- **Honest negative result (real SECOM data):** no model reliably beat the SPC heuristic or the linear baseline on
  later units (test PR-AUC 0.078, CI 0.063-0.112, close to a random ranking). A random split would have reported
  0.207, and adversarial validation (AUC 0.993) showed the inputs shifted between periods, so I documented the model
  as not ready to ship.
- **MLOps:** pandera data contracts, MLflow tracking, a FastAPI service with SHAP reasons, a model card and a
  training/serving parity gate that refuses to save a model whose predictions or alerts differ; Docker; GitHub Actions
  CI (ruff, mypy, pytest, smoke training run); p50/p95 latency from a Locust run; one-command reproduction that
  regenerates the README tables.
