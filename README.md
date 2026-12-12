# LineRisk

[![CI](https://github.com/Muskaanmahadik10/linerisk/actions/workflows/ci.yml/badge.svg)](https://github.com/Muskaanmahadik10/linerisk/actions/workflows/ci.yml)

<!-- KEYFINDING:start -->
> **Key finding: I would not ship the SECOM yield model.** (offline evaluation of a portfolio prototype on real semiconductor data)
>
> - A *random* split would report test PR-AUC **0.207** (0.145-0.345). The time-ordered hold-out (the latest 392 units, all later than the development data) gives **0.078** (0.063-0.112), against a prevalence of 0.061 and an expected 0.0745 for a random ranking of the same units (one-sided p 0.32). The two test sets hold different units (24 failures in the ordered one), so the gap is split sensitivity, not a controlled effect.
> - No reliable improvement over the simple baselines. ΔPR-AUC vs the SPC-style heuristic: +0.005 (95 % CI -0.053 to +0.039), p 0.80. vs logistic regression: -0.018 (95 % CI -0.062 to +0.014), p 0.21.
> - Expected cost vs the best trivial policy, under assumed costs: +727 engineer-minutes per 1000 units (-765 to +2067), so no saving is shown.
> - What changed: a classifier separates development units from test units with AUC 0.993, so the inputs shifted between the periods. This evaluation cannot isolate why performance dropped (shift, a small test set or untuned models).
> - **Evidence that would change this:** a later window where the model beats both baselines with p < 0.05 and the cost CI lies below zero. Process context (tool, recipe and maintenance logs) would help explain the shift.
<!-- KEYFINDING:end -->

**Yield and machine-failure risk models on public manufacturing data, evaluated offline the way a production ML model
should be checked: leakage-safe cleaning, time-ordered evaluation, imbalance-aware metrics, calibration where it
helps, a cost-based alert threshold, SHAP explanations, a covariate-shift check, and a local API with a model card.**

Portfolio project (classical ML, no LLMs). Two public UCI datasets:

- **SECOM**: 1,567 semiconductor units, 590 anonymised process measurements, pass/fail at line test, 6.6 % fails, 4.5 % of values missing.
- **AI4I 2020**: 10,000 **synthetic** milling-machine records from a published simulator, 3.4 % failures across five failure
  modes. Its results show the method works when there is signal; they are not evidence about real machines.

**SECOM (real data):** <!-- SUMMARY:secom:start -->
Selected `rf_all` (no calibration step). Test PR-AUC 0.078 (95 % CI 0.063-0.112) against a prevalence of 0.061. At the alert threshold chosen on development data: 4 of 24 failures flagged (recall 16.7 %, 95 % CI 6.7 %-35.9 %), 59 false alarms on 368 good units (false-alarm rate 16.03 %, 95 % CI 12.64 %-20.13 %). Verdict: **did not pass the offline screening criteria** on real semiconductor data, so it is not ready to ship (failed: `2_beats_heuristic_p_lt_0.05`, `2_beats_linear_p_lt_0.05`, `3_cost_ci_below_trivial`).
<!-- SUMMARY:secom:end -->

**AI4I (synthetic data):** <!-- SUMMARY:ai4i:start -->
Selected `lgbm_physics_smote` (isotonic calibration). Test PR-AUC 0.770 (95 % CI 0.651-0.877) against a prevalence of 0.019. At the alert threshold chosen on development data: 27 of 39 failures flagged (recall 69.2 %, 95 % CI 53.6 %-81.4 %), 2 false alarms on 1961 good units (false-alarm rate 0.10 %, 95 % CI 0.03 %-0.37 %). Verdict: **passed the offline screening criteria** on synthetic data from a published simulator, which is evidence about the simulator, not about real machines.
<!-- SUMMARY:ai4i:end -->

## What I found

- **AI4I (synthetic): the model earns its place in the simulator.** Each rung of the ladder beats the one below it on the same test rows (paired
  bootstrap), and under the assumed costs the whole CI of the expected-cost difference lies below the best trivial policy. It also ranks
  failures better than the documented failure rules, but at each policy's alert threshold the rules' expected cost is
  close to the model's (see the cost line under the AI4I ladder), so a ranking win is not automatically a cost win. The three physics
  features (temperature difference, mechanical power, tool wear x torque) matter most: removing them costs more
  PR-AUC than any other ablation. Most misses are tool-wear failures, which the dataset's generator triggers at a
  random wear time between 200 and 240 minutes ([error analysis](docs/ERROR_ANALYSIS.md)).
- **SECOM (real): not ready to ship.** Cross-validation on the development period ranks the random forest first. On the
  latest 25 % of units, no reliable improvement over logistic regression or an SPC-style heuristic was established, and
  none of the LightGBM variants is clearly better either. The drop from cross-validation to the later units coincides
  with a strong covariate shift: a classifier can tell development units from test units almost perfectly (adversarial
  AUC in the table) and more than half of the features have PSI > 0.25. The same recipe on a random split scores far
  higher. This evaluation shows the shift; it cannot say which process change caused the drop, or rule out that tuning
  would help. A random-split benchmark would have hidden all of this.
- **Calibration is what makes the threshold meaningful.** SMOTE and class weights inflate probabilities. For AI4I,
  isotonic calibration roughly halves the out-of-fold Brier score (ablation table), so the cost-based threshold is
  set on probabilities that can be read as probabilities. For SECOM no calibration step had the lowest Brier score,
  so its output is an uncalibrated risk score, and the model card says so.
- **The input-shift trigger is too blunt for AI4I.** Air temperature random-walks along the record id, so 2 of the 5
  numeric inputs shift and the trigger (more than 20 % of features with PSI > 0.25) fires on every backtest block. The
  backtest is descriptive: the frozen and retrained PR-AUCs have overlapping CIs, the recipe was chosen on the whole
  development period, and the trigger is only logged, so it cannot show whether trigger-driven retraining helps. With
  production data I would trigger on labelled performance and test the policy on windows it never saw.

## Results

The tables between the generated markers are written into this file by `python -m linerisk.report` from
`results/<dataset>.json`, which `python -m linerisk.experiment` produces; `python -m linerisk.reproduce` runs the whole
chain from raw data. CI fails if a generated table, a results file or a marker is missing or out of date, and
`tests/test_claims.py` checks the hand-written numbers in this README, the interview story and the résumé bullets
against the same files. Model, calibration and threshold choices were made on development data only. The test split
was scored for every configuration and several diagnostics in one final round (all printed below), and two earlier
exploratory looks are disclosed in [docs/PROBLEM.md](docs/PROBLEM.md).

### SECOM (real data): semiconductor line-test fail (yield)

<!-- RESULTS:secom:start -->
**Data.** 1175 development rows (80 failures) and 392 test rows (24 failures, prevalence 0.061); split ordered by timestamp: earliest 75% development, latest 25% test. Test rows duplicating a development row: 0 exact, 0 after rounding. CV: 2x repeated stratified 5-fold on the development split (10 folds). CIs: 1000 class-stratified bootstrap resamples of the test rows, so they describe uncertainty on this one hold-out (fixed prevalence, rows treated as independent, no period-to-period variation); p-values are paired bootstrap, two-sided, floored at 1/1000. Generated 2026-12-12T14:02:37Z from commit `14decdf`.

**Headline.** Selected `rf_all` (no calibration step). Test PR-AUC 0.078 (95 % CI 0.063-0.112) against a prevalence of 0.061. At the alert threshold chosen on development data: 4 of 24 failures flagged (recall 16.7 %, 95 % CI 6.7 %-35.9 %), 59 false alarms on 368 good units (false-alarm rate 16.03 %, 95 % CI 12.64 %-20.13 %). Verdict: **did not pass the offline screening criteria** on real semiconductor data, so it is not ready to ship (failed: `2_beats_heuristic_p_lt_0.05`, `2_beats_linear_p_lt_0.05`, `3_cost_ci_below_trivial`).

Baseline ladder on the test split. Each rung is compared with the rung below by a paired bootstrap on the same test rows. Recall @ 5 % FA is a ranking diagnostic: its cut-off is set on the test negatives, so it is not the alert rule (that is the threshold row further down).

| Rung | Configuration | Test PR-AUC (95 % CI) | Test ROC-AUC (95 % CI) | Recall @ 5 % FA, ranking diagnostic (95 % CI) | vs rung below: ΔPR-AUC (95 % CI), p |
|---|---|---|---|---|---|
| 1. dummy | `dummy_prior` | 0.061 (0.061-0.061) | 0.500 (0.500-0.500) | 0.000 (0.000-0.000) |  |
| 2. domain heuristic | `spc_limits` | 0.074 (0.056-0.136) | 0.532 (0.424-0.638) | 0.042 (0.000-0.167) | +0.012 (-0.006 to +0.074), p 0.210 |
| 3. linear model | `logreg_all` | 0.096 (0.076-0.146) | 0.665 (0.569-0.760) | 0.042 (0.000-0.167) | +0.022 (-0.028 to +0.069), p 0.286 |
| 4. gradient boosting / trees | `rf_all` (selected, no calibration step) | 0.078 (0.063-0.112) | 0.595 (0.486-0.697) | 0.000 (0.000-0.000) | -0.018 (-0.062 to +0.014), p 0.210 |

All configurations, cross-validated on development (mean ± std over 10 folds; stratified folds, not time-ordered). The paired column is the selected model minus this configuration on the same out-of-fold rows; test columns are uncalibrated fits shown for transparency and were not used for any choice.

| Configuration | Rung | CV PR-AUC | CV ROC-AUC | CV recall @ 5 % FA | Selected minus this: ΔPR-AUC (95 % CI), p | Test PR-AUC (95 % CI) |
|---|---|---|---|---|---|---|
| **rf_all**: Random forest, all cleaned features | 4 | 0.233 ± 0.093 | 0.768 ± 0.061 | 0.237 ± 0.101 | selected | 0.078 (0.063-0.112) |
| lgbm_smote: LightGBM, SMOTE oversampling instead of class weights | 4 | 0.218 ± 0.080 | 0.732 ± 0.080 | 0.206 ± 0.093 | +0.014 (-0.024 to +0.051), p 0.380 | 0.097 (0.065-0.183) |
| lgbm_all: LightGBM, all cleaned features | 4 | 0.211 ± 0.065 | 0.733 ± 0.061 | 0.225 ± 0.119 | +0.024 (-0.018 to +0.068), p 0.214 | 0.075 (0.062-0.108) |
| lgbm_anova40: LightGBM on the 40 best ANOVA-F features | 4 | 0.209 ± 0.052 | 0.729 ± 0.058 | 0.194 ± 0.108 | +0.003 (-0.053 to +0.050), p 0.848 | 0.084 (0.061-0.160) |
| logreg_all: Logistic regression (L2), all cleaned features | 3 | 0.167 ± 0.080 | 0.618 ± 0.068 | 0.163 ± 0.099 | +0.076 (+0.022 to +0.143), p 0.008 | 0.096 (0.076-0.146) |
| spc_limits: Heuristic: share of measurements outside 3 robust sigma of passing units | 2 | 0.163 ± 0.063 | 0.583 ± 0.078 | 0.138 ± 0.097 | +0.043 (-0.030 to +0.123), p 0.272 | 0.074 (0.056-0.136) |
| logreg_l1select: Logistic regression on L1-selected features | 3 | 0.146 ± 0.055 | 0.602 ± 0.062 | 0.144 ± 0.084 | +0.086 (+0.036 to +0.151), p 0.002 | 0.103 (0.070-0.212) |
| dummy_prior: Dummy: predicts the training failure rate for every unit | 1 | 0.068 ± 0.000 | 0.500 ± 0.000 | 0.000 ± 0.000 | +0.119 (+0.076 to +0.191), p ≤ 0.001 | 0.061 (0.061-0.061) |

Selected model on test (`rf_all`, no calibration step, model seed 42, threshold 0.091 from development out-of-fold predictions):

| Metric | Value (95 % CI) |
|---|---|
| PR-AUC | 0.078 (0.063-0.112); across 5 model seeds 0.084 ± 0.012 |
| ROC-AUC | 0.595 (0.486-0.697); across seeds 0.591 ± 0.015 |
| PR-AUC of a random ranking of the same test rows (10000 draws) | expected 0.0745 (95 % range 0.049-0.130); one-sided p of the model's PR-AUC 0.3162 |
| Recall @ 5 % false alarms (ranking diagnostic, cut-off from test negatives) | 0.000 (0.000-0.000); across seeds 0.058 ± 0.070 |
| Brier score | 0.0578 (0.0569-0.0587) |
| Expected calibration error | 0.042 (0.038-0.067) |
| At the alert threshold (the alert rule, chosen on development data) | 4 of 24 failures flagged (recall 16.7 %, 95 % CI 6.7 %-35.9 %), 59 false alarms on 368 good units (false-alarm rate 16.03 %, 95 % CI 12.64 %-20.13 %) |
| Expected cost, minutes per 1000 units (miss 150, false alarm 15) | model 9911; never alarm 9184; always alarm 14082 |
| Cost minus the better trivial policy | +727 (-765 to +2067) |
| Same recipe on a *random* split of the same size | PR-AUC 0.207 (0.145-0.345), recall @ 5 % FA 0.346 (0.000-0.538) |
| Covariate shift, development vs test | 256 of 468 numeric features with PSI > 0.25; adversarial AUC 0.993; model-score PSI 0.662 |

Offline screening criteria on real semiconductor data (written in [docs/PROBLEM.md](docs/PROBLEM.md) before the final run; the exploratory looks before that are disclosed there):

| Criterion | What it checks | Met |
|---|---|---|
| `1_pr_auc_ci_above_prevalence` | PR-AUC 95 % CI lower bound above the test prevalence (the PR-AUC of a constant score; not a test against random ranking) | yes |
| `2_beats_heuristic_p_lt_0.05` | beats the SPC-style heuristic on PR-AUC, paired p < 0.05 | no |
| `2_beats_linear_p_lt_0.05` | beats the best linear model on PR-AUC, paired p < 0.05 (or is that model) | no |
| `3_cost_ci_below_trivial` | expected-cost CI below the best trivial policy (assumed costs) | no |
| `4_ece_below_0.05` | expected calibration error below 0.05 | yes |

Calibration of `rf_all` (development out-of-fold, chosen by lowest Brier):

| Calibration | PR-AUC | Brier | ECE |
|---|---|---|---|
| none (chosen) | 0.187 | 0.0600 | 0.025 |
| sigmoid | 0.193 | 0.0601 | 0.025 |
| isotonic | 0.154 | 0.0603 | 0.020 |

Ablations: one component removed from `rf_all`, cross-validated on the first repeat's folds, paired bootstrap against the full model (full model out-of-fold PR-AUC 0.187).

| Removed | Out-of-fold metric | Δ vs full (95 % CI), p |
|---|---|---|
| - class weights | PR-AUC 0.173 | -0.014 (-0.058 to +0.026), p 0.408 |
| - sparse-column drop | PR-AUC 0.158 | -0.029 (-0.063 to -0.009), p ≤ 0.001 |
| - correlation filter | PR-AUC 0.177 | -0.009 (-0.044 to +0.014), p 0.414 |

Slices on test, by number of missing measurements per unit (tercile cut points from development):

| Segment | Units | Failures | PR-AUC (95 % CI) | Recall at threshold (point estimate) | False-alarm rate at threshold (point estimate) |
|---|---|---|---|---|---|
| <= 24 missing | 311 | 23 | 0.099 (0.081-0.141) vs prevalence 0.074 | 0.17 | 0.167 |
| 25-32 missing | 46 | 1 | too few failures | 0.00 | 0.156 |
| > 32 missing | 35 | 0 | too few failures | n/a | 0.114 |

Forward backtest, descriptive only (blocks 0-1 (rows 0-521); trigger: retrain when more than 20% of input features have PSI > 0.25 against the training window). The recipe was chosen on the whole development period, so the earlier blocks overlap model selection; the trigger is logged, not acted on; the CIs are per block and the columns are not a paired comparison. It cannot show whether trigger-driven retraining helps.

| Block | Units | Failures | Frozen model PR-AUC (95 % CI) | Retrained model PR-AUC (95 % CI) | Features PSI > 0.25 | Retrain trigger |
|---|---|---|---|---|---|---|
| 29 Aug-11 Sep | 261 | 6 | 0.034 (0.019-0.111) | 0.034 (0.019-0.111) | 42% | fires |
| 11 Sep-23 Sep | 261 | 10 | 0.117 (0.053-0.340) | 0.160 (0.036-0.382) | 57% | fires |
| 23 Sep-05 Oct | 261 | 13 | 0.078 (0.050-0.184) | 0.057 (0.043-0.111) | 58% | fires |
| 05 Oct-17 Oct | 262 | 14 | 0.189 (0.084-0.387) | 0.145 (0.082-0.345) | 69% | fires |

Largest mean |SHAP| on test (probability, 274 model inputs): `f059`, `f033`, `f205`, `f103`, `f460`, `f079`, `f290`, `f247`.

Missingness (development): 4.8 % of cells; 24 columns over 50 % missing (dropped inside each fold), 28 between 5 and 50 %, 122 constant.

[calibration_oof](results/figures/secom_calibration_oof.png) [cost_threshold](results/figures/secom_cost_threshold.png) [decay](results/figures/secom_decay.png) [drift_psi](results/figures/secom_drift_psi.png) [missingness](results/figures/secom_missingness.png) [pr_test](results/figures/secom_pr_test.png) [shap_test](results/figures/secom_shap_test.png)
<!-- RESULTS:secom:end -->

### AI4I 2020 (synthetic data): machine failure

<!-- RESULTS:ai4i:start -->
**Data.** 8000 development rows (300 failures) and 2000 test rows (39 failures, prevalence 0.019); split ordered by record id (UDI): earliest 80% development, latest 20% test. Test rows duplicating a development row: 0 exact, 0 after rounding. CV: 2x repeated stratified 5-fold on the development split (10 folds). CIs: 1000 class-stratified bootstrap resamples of the test rows, so they describe uncertainty on this one hold-out (fixed prevalence, rows treated as independent, no period-to-period variation); p-values are paired bootstrap, two-sided, floored at 1/1000. Generated 2026-12-12T14:05:08Z from commit `14decdf`.

**Headline.** Selected `lgbm_physics_smote` (isotonic calibration). Test PR-AUC 0.770 (95 % CI 0.651-0.877) against a prevalence of 0.019. At the alert threshold chosen on development data: 27 of 39 failures flagged (recall 69.2 %, 95 % CI 53.6 %-81.4 %), 2 false alarms on 1961 good units (false-alarm rate 0.10 %, 95 % CI 0.03 %-0.37 %). Verdict: **passed the offline screening criteria** on synthetic data from a published simulator, which is evidence about the simulator, not about real machines.

Baseline ladder on the test split. Each rung is compared with the rung below by a paired bootstrap on the same test rows. Recall @ 5 % FA is a ranking diagnostic: its cut-off is set on the test negatives, so it is not the alert rule (that is the threshold row further down).

| Rung | Configuration | Test PR-AUC (95 % CI) | Test ROC-AUC (95 % CI) | Recall @ 5 % FA, ranking diagnostic (95 % CI) | vs rung below: ΔPR-AUC (95 % CI), p |
|---|---|---|---|---|---|
| 1. dummy | `dummy_prior` | 0.019 (0.019-0.019) | 0.500 (0.500-0.500) | 0.000 (0.000-0.000) |  |
| 2. domain heuristic | `spc_limits` | 0.091 (0.058-0.178) | 0.834 (0.780-0.882) | 0.308 (0.154-0.487) | +0.072 (+0.038 to +0.158), p ≤ 0.001 |
| 3. linear model | `logreg_physics` | 0.435 (0.301-0.575) | 0.916 (0.865-0.958) | 0.744 (0.564-0.872) | +0.344 (+0.201 to +0.471), p ≤ 0.001 |
| 4. gradient boosting / trees | `lgbm_physics_smote` (selected, isotonic calibration) | 0.770 (0.651-0.877) | 0.971 (0.945-0.992) | 0.872 (0.744-0.974) | +0.335 (+0.213 to +0.451), p ≤ 0.001 |
| reference | `doc_rules`: Reference: failure rules from the dataset documentation (close to the generator) | 0.637 (0.521-0.753) | 0.978 (0.957-0.991) | 0.513 (0.385-1.000) | reference minus selected: -0.133 (-0.226 to -0.045), p ≤ 0.001 |

Expected cost, each policy at its own development-chosen threshold: selected `lgbm_physics_smote` 1830 vs reference `doc_rules` 1725 minutes per 1000 units (assumed costs). Selected minus reference: +105 (95 % CI -690 to +975); a positive value means the reference rules are cheaper. A better ranking (PR-AUC) does not by itself mean a lower cost at the alert threshold.

All configurations, cross-validated on development (mean ± std over 10 folds; stratified folds, not time-ordered). The paired column is the selected model minus this configuration on the same out-of-fold rows; test columns are uncalibrated fits shown for transparency and were not used for any choice.

| Configuration | Rung | CV PR-AUC | CV ROC-AUC | CV recall @ 5 % FA | Selected minus this: ΔPR-AUC (95 % CI), p | Test PR-AUC (95 % CI) |
|---|---|---|---|---|---|---|
| **lgbm_physics_smote**: LightGBM, physics features, SMOTE | 4 | 0.906 ± 0.033 | 0.982 ± 0.014 | 0.922 ± 0.029 | selected | 0.786 (0.673-0.890) |
| rf_physics: Random forest, raw + physics features | 4 | 0.901 ± 0.033 | 0.980 ± 0.013 | 0.923 ± 0.039 | +0.010 (-0.002 to +0.024), p 0.130 | 0.775 (0.661-0.887) |
| lgbm_physics: LightGBM, raw + physics features | 4 | 0.892 ± 0.051 | 0.980 ± 0.014 | 0.913 ± 0.034 | +0.013 (-0.001 to +0.029), p 0.060 | 0.757 (0.637-0.876) |
| lgbm_raw: LightGBM, raw inputs | 4 | 0.747 ± 0.064 | 0.971 ± 0.012 | 0.877 ± 0.054 | +0.166 (+0.127 to +0.210), p ≤ 0.001 | 0.660 (0.524-0.808) |
| logreg_physics: Logistic regression, raw + 3 physics features | 3 | 0.492 ± 0.050 | 0.919 ± 0.012 | 0.637 ± 0.053 | +0.422 (+0.372 to +0.471), p ≤ 0.001 | 0.435 (0.301-0.575) |
| doc_rules: Reference: failure rules from the dataset documentation (close to the generator) | 0 | 0.491 ± 0.019 | 0.962 ± 0.010 | 0.240 ± 0.020 | +0.417 (+0.380 to +0.454), p ≤ 0.001 | 0.637 (0.521-0.753) |
| logreg_raw: Logistic regression, 6 raw inputs | 3 | 0.440 ± 0.071 | 0.896 ± 0.017 | 0.585 ± 0.057 | +0.475 (+0.426 to +0.525), p ≤ 0.001 | 0.434 (0.298-0.576) |
| spc_limits: Heuristic: share of inputs outside 3 robust sigma of non-failing records | 2 | 0.170 ± 0.037 | 0.758 ± 0.017 | 0.187 ± 0.040 | +0.740 (+0.694 to +0.779), p ≤ 0.001 | 0.091 (0.058-0.178) |
| dummy_prior: Dummy: predicts the training failure rate for every record | 1 | 0.037 ± 0.000 | 0.500 ± 0.000 | 0.000 ± 0.000 | +0.870 (+0.839 to +0.895), p ≤ 0.001 | 0.019 (0.019-0.019) |

Selected model on test (`lgbm_physics_smote`, isotonic calibration, model seed 42, threshold 0.0829 from development out-of-fold predictions):

| Metric | Value (95 % CI) |
|---|---|
| PR-AUC | 0.770 (0.651-0.877); across 5 model seeds 0.768 ± 0.009 |
| ROC-AUC | 0.971 (0.945-0.992); across seeds 0.974 ± 0.002 |
| PR-AUC of a random ranking of the same test rows (10000 draws) | expected 0.0231 (95 % range 0.016-0.043); one-sided p of the model's PR-AUC ≤ 0.0001 |
| Recall @ 5 % false alarms (ranking diagnostic, cut-off from test negatives) | 0.872 (0.744-0.974); across seeds 0.846 ± 0.036 |
| Brier score | 0.0060 (0.0034-0.0088) |
| Expected calibration error | 0.003 (0.002-0.006) |
| At the alert threshold (the alert rule, chosen on development data) | 27 of 39 failures flagged (recall 69.2 %, 95 % CI 53.6 %-81.4 %), 2 false alarms on 1961 good units (false-alarm rate 0.10 %, 95 % CI 0.03 %-0.37 %) |
| Expected cost, minutes per 1000 units (miss 300, false alarm 30) | model 1830; never alarm 5850; always alarm 29415 |
| Cost minus the better trivial policy | -4020 (-4800 to -3135) |
| Same recipe on a *random* split of the same size | PR-AUC 0.881 (0.813-0.938), recall @ 5 % FA 0.882 (0.794-0.956) |
| Covariate shift, development vs test | 2 of 5 numeric features with PSI > 0.25; adversarial AUC 0.971; model-score PSI 2.121 |

Offline screening criteria on synthetic data from a published simulator (written in [docs/PROBLEM.md](docs/PROBLEM.md) before the final run; the exploratory looks before that are disclosed there):

| Criterion | What it checks | Met |
|---|---|---|
| `1_pr_auc_ci_above_prevalence` | PR-AUC 95 % CI lower bound above the test prevalence (the PR-AUC of a constant score; not a test against random ranking) | yes |
| `2_beats_heuristic_p_lt_0.05` | beats the SPC-style heuristic on PR-AUC, paired p < 0.05 | yes |
| `2_beats_linear_p_lt_0.05` | beats the best linear model on PR-AUC, paired p < 0.05 (or is that model) | yes |
| `3_cost_ci_below_trivial` | expected-cost CI below the best trivial policy (assumed costs) | yes |
| `4_ece_below_0.05` | expected calibration error below 0.05 | yes |

Calibration of `lgbm_physics_smote` (development out-of-fold, chosen by lowest Brier):

| Calibration | PR-AUC | Brier | ECE |
|---|---|---|---|
| none | 0.907 | 0.0155 | 0.030 |
| sigmoid | 0.906 | 0.0078 | 0.002 |
| isotonic (chosen) | 0.900 | 0.0075 | 0.002 |

Ablations: one component removed from `lgbm_physics_smote`, cross-validated on the first repeat's folds, paired bootstrap against the full model (full model out-of-fold PR-AUC 0.907).

| Removed | Out-of-fold metric | Δ vs full (95 % CI), p |
|---|---|---|
| - SMOTE | PR-AUC 0.899 | -0.008 (-0.027 to +0.005), p 0.288 |
| - all physics features | PR-AUC 0.756 | -0.151 (-0.191 to -0.114), p ≤ 0.001 |
| - temp_diff_k | PR-AUC 0.857 | -0.051 (-0.070 to -0.034), p ≤ 0.001 |
| - power_w | PR-AUC 0.853 | -0.055 (-0.077 to -0.035), p ≤ 0.001 |
| - wear_x_torque | PR-AUC 0.871 | -0.036 (-0.051 to -0.023), p ≤ 0.001 |
| - calibration | Brier 0.0155 | Brier +0.0079 (+0.0065 to +0.0094), p ≤ 0.001; ECE +0.028 (+0.025 to +0.029) |

Slices on test, by machine type:

| Segment | Units | Failures | PR-AUC (95 % CI) | Recall at threshold (point estimate) | False-alarm rate at threshold (point estimate) |
|---|---|---|---|---|---|
| H | 221 | 0 | too few failures | n/a | 0.000 |
| L | 1184 | 32 | 0.778 (0.649-0.892) vs prevalence 0.027 | 0.66 | 0.001 |
| M | 595 | 7 | 0.886 (0.646-1.000) vs prevalence 0.012 | 0.86 | 0.002 |

Failures caught at the threshold, by failure mode (test): TWF 1/10, HDF 0/0, PWF 9/10, OSF 21/21, RNF 0/0. Label notes (whole dataset): 9 failures have no mode flag, 18 mode flags have no failure.

Forward backtest, descriptive only (blocks 0-1 (rows 0-3999); trigger: retrain when more than 20% of input features have PSI > 0.25 against the training window). The recipe was chosen on the whole development period, so the earlier blocks overlap model selection; the trigger is logged, not acted on; the CIs are per block and the columns are not a paired comparison. It cannot show whether trigger-driven retraining helps.

| Block | Units | Failures | Frozen model PR-AUC (95 % CI) | Retrained model PR-AUC (95 % CI) | Features PSI > 0.25 | Retrain trigger |
|---|---|---|---|---|---|---|
| UDI 4001-6000 | 2000 | 154 | 0.842 (0.798-0.889) | 0.842 (0.798-0.889) | 40% | fires |
| UDI 6001-8000 | 2000 | 45 | 0.831 (0.735-0.921) | 0.813 (0.715-0.906) | 40% | fires |
| UDI 8001-10000 | 2000 | 39 | 0.758 (0.636-0.878) | 0.786 (0.673-0.895) | 40% | fires |

Largest mean |SHAP| on test (log-odds, 9 model inputs): `rotational_speed_rpm`, `power_w`, `temp_diff_k`, `wear_x_torque`, `torque_nm`, `tool_wear_min`, `air_temp_k`, `machine_type`.

[calibration_oof](results/figures/ai4i_calibration_oof.png) [cost_threshold](results/figures/ai4i_cost_threshold.png) [decay](results/figures/ai4i_decay.png) [drift_psi](results/figures/ai4i_drift_psi.png) [pr_test](results/figures/ai4i_pr_test.png) [shap_test](results/figures/ai4i_shap_test.png)
<!-- RESULTS:ai4i:end -->

## Serving latency

<!-- LATENCY:start -->
Measured 2026-12-09T21:38:05Z with Locust: one run of 60 s, 10 simulated clients, one uvicorn worker, on 11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz, 4 logical CPUs, Windows 11, Python 3.13.14. Each client sends both request types in one mixed scenario (equal task weights), so the per-type rates are shares of one run and the total is the throughput measured at this single concurrency level. It is one run, not a load sweep, so it does not show where the worker saturates.

| Request | Requests | Failures | p50 ms | p95 ms | p99 ms | Requests/s |
|---|---|---|---|---|---|---|
| predict ai4i_failure (1 record, explain) | 271 | 0 | 410 | 570 | 1500 | 4.6 |
| predict secom_yield (1 record, 590 inputs, explain) | 256 | 0 | 1500 | 1800 | 3400 | 4.4 |
| **Total, mixed run** | 527 | 0 | | | | 9.0 |
<!-- LATENCY:end -->

## Method

The problem, cost matrix and ship criteria were committed in [docs/PROBLEM.md](docs/PROBLEM.md) before the final
run. Design decisions are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md); data sources, hashes, the schema and the
leakage audit are in [docs/DATASET_CARD.md](docs/DATASET_CARD.md).

1. **Data contract.** Download from UCI with SHA-256 checks, then validate with pandera schemas. Remove columns that
   leak the label: AI4I's five failure-mode flags and its ids. Check that no test row duplicates a development row,
   exactly or after rounding.
2. **Split by time.** SECOM is sorted by timestamp and AI4I by record id; the latest 25 % / 20 % is the test split.
   The same recipe on a random split is reported only to show how much it would flatter.
3. **Baseline ladder.** Dummy (prior), an SPC-style heuristic (how many inputs lie outside 3 robust sigma of passing
   training units), logistic regression, then random forest / LightGBM. For AI4I, the failure rules from the
   dataset's documentation are a reference, not a rung.
4. **Fold-safe preprocessing.** Sparse-column drop, median imputation, near-constant and correlation filters,
   feature selection and SMOTE all live inside one imbalanced-learn Pipeline, so they are refitted in every fold.
5. **Selection.** 2 x repeated stratified 5-fold CV on development, with cached folds, scored by PR-AUC. Calibration
   (none, sigmoid or isotonic) is chosen by out-of-fold Brier score. The alert threshold minimises the expected cost
   ([cost matrix](docs/PROBLEM.md#3-cost-matrix-assumptions-as-parameters)) on out-of-fold predictions.
6. **Test, with uncertainty.** 1000 class-stratified bootstrap resamples of the test rows for every CI (uncertainty on
   this one hold-out; they ignore serial dependence and period-to-period variation), paired bootstrap p-values between
   models (two-sided, floored at 1/1000, so the smallest is printed as p ≤ 0.001), 5 model seeds, ablations with
   paired deltas, slices, and error examples (real for SECOM, simulated for AI4I).
7. **Explanations and drift.** TreeSHAP (LightGBM `pred_contrib`; `shap.TreeExplainer` for the random forest),
   per-feature PSI with a missing-value bin, adversarial validation, and a descriptive forward backtest: a frozen
   model against an expanding-window retrain, with a PSI-based retraining trigger that is logged, not acted on.
8. **Serving.** `python -m linerisk.train` refits the recorded recipe and seed. It raises `ParityError`, and writes
   nothing, unless the refit reproduces the experiment's test labels, probabilities (to 1e-6) and every alert at the
   recorded threshold; then it saves a versioned bundle with a
   [model card](linerisk/model_card.py) (intended use, out-of-scope use, metrics with CIs, limitations, ethical notes).

Every configuration's parameters and metrics are logged to MLflow (local SQLite) and exported to
[`results/mlflow_runs.csv`](results/mlflow_runs.csv).

## Run it

Windows (PowerShell), no activation and no `make` needed:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-lock.txt   # the Windows / Python 3.13 versions behind results/
.venv\Scripts\python.exe -m pip install -e .
.venv\Scripts\python.exe -m linerisk.report --check                # seconds: tables match the committed results
.venv\Scripts\python.exe -m linerisk.reproduce --smoke smoke_out    # the reduced real-data run that CI uses
.venv\Scripts\python.exe -m linerisk.reproduce                     # full chain: data -> experiment -> train -> load test -> tables
.venv\Scripts\python.exe -m pytest --cov                            # tests
.venv\Scripts\python.exe -m uvicorn linerisk.api:app --port 8000    # http://localhost:8000/docs
```

Linux / macOS: `python3 -m venv .venv && source .venv/bin/activate`, then `pip install -r requirements.txt -r
requirements-dev.txt && pip install -e .` and `make reproduce` (the same as `python -m linerisk.reproduce`). CI and
Docker use Python 3.12 with the direct pins in `requirements*.txt`; `requirements-lock.txt` is a Windows pip freeze
of the environment that produced `results/`. The UCI files are downloaded once into `data/raw` (or
`LINERISK_DATA_DIR`) and checked against SHA-256 pins, so later runs work offline.

The steps also run one at a time: `python -m linerisk.data`, `python -m linerisk.experiment`,
`python -m linerisk.train`, `python -m linerisk.report`. Timing on the i3-1115G4 laptop in the latency section,
after setup: the full chain took about 7 minutes with nothing else running and about 24 minutes in an audit run
alongside other jobs; the smoke run takes about 1-3 minutes. A cold setup (venv plus the locked packages) can take
longer than the run itself.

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
| `POST /predict` | `{"model": "secom_yield" \| "ai4i_failure", "records": [...]}` → model probability (calibrated if the model card says so), alert flag, model version, top contributing features per record (SHAP; each reason states its units) |
| `POST /drift` | PSI of a batch (≥ 30 records) against the training reference |

Inputs are validated against the same data contract as the training data (`linerisk/schemas.py`): unknown SECOM
feature names, SECOM rows with no observed value or |value| ≥ 1e6, AI4I failure-mode flags (they would leak the
label), out-of-range AI4I values and a process temperature not above the air temperature all return 422.

## Factory Copilot tie-in

[`integrations/factory_copilot/`](integrations/factory_copilot/) exposes both models as read-only tools with the
exact `Tool` shape of my [Factory Copilot](https://github.com/Muskaanmahadik10/factory-copilot) prototype agent, so its
investigation loop could ask for a failure probability and cite the model card. The README there states
the gap honestly: Factory Copilot's synthetic machines do not have these input features, so this is an integration
contract, tested against the real API, not an end-to-end feature.

## Repository map

```
linerisk/
  config.py       seeds, CV settings, assumed costs, paths
  data.py         download + SHA-256 check, loaders (SECOM sorted by timestamp), cross-split dedup
  schemas.py      pandera data contracts
  features.py     fold-safe transformers: sparse-column drop, correlation filter, AI4I physics features; missingness summary
  baselines.py    SPC-style heuristic and the AI4I documented-rules reference
  pipelines.py    the configurations, ordered split, make_estimator (shared by experiment and serving)
  metrics.py      PR-AUC, recall at a fixed false-alarm rate, ECE, cost curve and cost-optimal threshold, bootstrap CIs
  drift.py        PSI reference (missing values get their own bin), adversarial validation
  explain.py      TreeSHAP / linear contributions per prediction
  experiment.py   ladder, selection, calibration, threshold, test with CIs, ablations, slices, SHAP, drift, backtest, MLflow
  train.py        refit the recorded recipe and seed, parity check against the saved test predictions, versioned bundle
  model_card.py   model card built from the results
  report.py       results/*.json -> the tables in this README and docs/ERROR_ANALYSIS.md (--check for CI)
  reproduce.py    the whole chain, plus the Locust load test (--smoke for CI)
  api.py          FastAPI service
results/          <dataset>.json, test predictions, latency.json, mlflow_runs.csv, figures/
loadtest/         Locust scenario
integrations/factory_copilot/   tool adapter + notes
tests/            data contracts, leakage, metrics, behavioural (CheckList-style), parity, API, end-to-end on synthetic data
docs/             PROBLEM, DATASET_CARD, ARCHITECTURE, ERROR_ANALYSIS, INTERVIEW_STORY
```

## Limitations

- **Public data, assumed costs.** No plant data, real users or deployment. The costs in engineer-minutes are
  assumptions chosen before the final run, not measured; the cost results change if they change.
- **AI4I is synthetic.** Its labels come from a few published rules (the `doc_rules` reference row shows how close
  simple rules get), so a high score says more about recovering the generator than about real machines. There is also
  label noise: some failures have no failure-mode flag, and some flags have no failure ([dataset card](docs/DATASET_CARD.md)).
- **Small positive counts.** The SECOM test split has 24 failures and the AI4I test split 39, so the CIs are wide, and
  slices with fewer than 2 failures get no PR-AUC.
- **One forward period.** Each dataset has a single ordered hold-out and a short backtest. SECOM features are
  anonymised, so no root-cause claims are possible.
- **No hyperparameter search.** The configurations use fixed, modest defaults so that the comparison is between
  modelling choices. Tuning might move single numbers; whether it would change the SECOM verdict is not tested.
- **Latency is a laptop number from one run.** One uvicorn worker served 10 simulated Locust clients sending both
  request types with explanations on; the total throughput in that run is the last row of the latency table, and the
  per-type rates are its shares. One concurrency level is not a load sweep, so it does not show where the worker
  saturates. Other runs on the same laptop gave different numbers under different background load (an audit repeat
  next to other jobs was several times slower). SECOM is slower because it sends 590 inputs and explains a random
  forest with `shap.TreeExplainer`. More workers, or explanations only on request, would be the first things to try.
- **Model-score PSI mixes two effects.** It compares development out-of-fold scores with test scores. AI4I's test
  period has about half the development failure rate, so label shift may explain part of its large score PSI; the
  comparison of out-of-fold scores with one refit also differs, and the effects are not separated.
- **The Factory Copilot adapter is an integration contract,** tested against this API but not wired to real machines.
- **One evaluation round.** The ship criteria were written before the final run, but two earlier exploratory runs had
  already shown SECOM's direction, and the test split was scored for every configuration in the final round. There
  is no second untouched window, so the verdicts are offline evidence, not a release decision.

## What I would do with production data

- **Real costs and capacity.** Replace the assumed costs with real ones from the line, and add the inspection or
  maintenance capacity per shift as a constraint on the alert rate.
- **Splits that match how data arrives.** Group by lot, wafer, tool or machine so the same group never lands on both
  sides, and account for label delay (for example, a line-test result that arrives days after the measurements).
- **Shadow mode first.** Log predictions without acting on them for several weeks. Compare them with the SPC rules
  already in use on the same units, and only then let alerts reach people.
- **Monitor what matters.** Track calibration and recall on labelled outcomes as they arrive, plus the alert rate and
  per-feature PSI split by tool and recipe. Trigger retraining on a performance drop or a known process change (a
  recipe, maintenance event or new tool), not on input PSI alone. Promote models champion/challenger.
- **Work with process engineers on SECOM-like data.** Ask what the sensors mean, join maintenance and recipe-change
  logs, and consider per-tool or per-chamber models.
- **Contracts upstream.** Check schemas at the MES / data-platform boundary, and use one point-in-time feature
  definition for training and serving.

## Data and licence

SECOM (McCann & Johnston, 2008) and AI4I 2020 (Matzka, 2020) are from the UCI Machine Learning Repository under
CC BY 4.0. They are downloaded at run time, not stored in this repository. Code: MIT.
