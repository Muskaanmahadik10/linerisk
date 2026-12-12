# Error analysis

The tables are generated from `results/<dataset>.json` by `python -m linerisk.report`; the hypotheses under
them are written by hand after reading the tables. SECOM rows are real units; **AI4I rows are synthetic records**
from the dataset's simulator. SHAP values describe what the model used, not what caused a failure.

## SECOM

<!-- ERRORS:secom:start -->
Alert threshold 0.091. Missed failures (lowest predicted probability first), then false alarms (highest first). Top reasons are the three largest SHAP contributions (probability of the uncalibrated model).

**Missed failures** (10 shown)

| Row | Timestamp | p | Missing values | Top reasons |
|---|---|---|---|---|
| 1211 | 2008-10-01 05:56:00 | 0.025 | 28 | f059 -0.048; f129 -0.021; f460 -0.019 |
| 1185 | 2008-09-29 21:48:00 | 0.043 | 16 | f059 -0.049; f129 -0.026; f205 -0.014 |
| 1342 | 2008-10-06 03:50:00 | 0.048 | 20 | f059 -0.051; f091 -0.015; f205 -0.014 |
| 1302 | 2008-10-04 23:18:00 | 0.048 | 16 | f059 -0.034; f129 -0.020; f460 -0.019 |
| 1238 | 2008-10-02 09:10:00 | 0.050 | 8 | f059 -0.055; f079 -0.016; f563 -0.012 |
| 1189 | 2008-09-30 02:44:00 | 0.052 | 12 | f033 -0.028; f247 -0.026; f129 -0.017 |
| 1443 | 2008-10-09 15:55:00 | 0.068 | 24 | f059 -0.043; f033 -0.037; f172 -0.013 |
| 1325 | 2008-10-05 15:35:00 | 0.069 | 20 | f059 -0.052; f460 -0.021; f144 -0.011 |
| 1400 | 2008-10-07 13:10:00 | 0.071 | 12 | f059 -0.047; f172 -0.011; f079 -0.010 |
| 1363 | 2008-10-06 13:38:00 | 0.072 | 16 | f059 -0.054; f079 -0.014; f562 -0.011 |

**False alarms** (10 shown)

| Row | Timestamp | p | Missing values | Top reasons |
|---|---|---|---|---|
| 1326 | 2008-10-05 16:15:00 | 0.174 | 8 | f059 +0.021; f488 -0.020; f079 -0.015 |
| 1397 | 2008-10-07 11:16:00 | 0.163 | 20 | f213 -0.021; f172 -0.020; f144 -0.017 |
| 1458 | 2008-10-11 07:39:00 | 0.152 | 28 | f059 -0.047; f079 -0.017; f121 -0.013 |
| 1435 | 2008-10-08 23:13:00 | 0.142 | 16 | f065 +0.021; f488 -0.017; f205 -0.015 |
| 1304 | 2008-10-05 00:33:00 | 0.139 | 16 | f121 -0.017; f213 -0.015; f059 -0.015 |
| 1223 | 2008-10-01 22:47:00 | 0.137 | 16 | f019 -0.019; f182 -0.018; f563 -0.017 |
| 1192 | 2008-09-30 08:44:00 | 0.137 | 8 | f121 -0.019; f059 +0.017; f124 -0.011 |
| 1230 | 2008-10-02 04:23:00 | 0.136 | 28 | f182 -0.018; f144 -0.012; f079 -0.011 |
| 1344 | 2008-10-06 04:26:00 | 0.134 | 24 | f182 -0.016; f200 -0.012; f205 -0.012 |
| 1253 | 2008-10-02 20:54:00 | 0.132 | 12 | f460 -0.026; f562 -0.013; f000 -0.011 |
<!-- ERRORS:secom:end -->

### Reading the SECOM errors

**Worst slice.** Units with the fewest missing measurements hold almost all test failures (see the slice table in
the README). There, PR-AUC is only a little above the slice's prevalence, and at the threshold the model catches about
one failure in six. The other two missingness slices have too few failures to judge.

| Pattern | Rows | Hypothesis | What was tried | Result |
|---|---|---|---|---|
| Missed failures sit just below the threshold, and the same feature pushes them down | all 10 missed rows; `f059` is the top reason in 9 | Hypothesis: the forest learned a development-period range of `f059` (and a few others) that went with passing units, and in the test period the inputs have shifted (adversarial AUC 0.993; more than half of the features have PSI > 0.25), so that range may no longer separate pass from fail. The anonymised data cannot confirm this. | The ladder already covers different model families and selectors: LightGBM, ANOVA-40, L1 selection, SMOTE, and L2 logistic regression. A forward backtest compared a frozen model with an expanding-window retrain. | No configuration is clearly better on the test split. In the descriptive backtest, retraining on more recent blocks does not consistently beat the frozen model. A different learner from this ladder did not fix the problem; untuned or other models were not tested. |
| False alarms are spread near the threshold with no dominant reason | all 10 false-alarm rows | The top contributions are tiny (a few hundredths of probability), so no single measurement drives these alerts. The model ranks test units only weakly (test ROC-AUC near 0.6), and the false alarms are the noise around a threshold set on development data. | The threshold minimises expected cost on development out-of-fold predictions; calibration was chosen by out-of-fold Brier (no calibration step won). | At that threshold the test false-alarm rate is about 0.16, and the expected cost is not below "never alarm" within the CI. That is why SECOM is reported as not ready to ship. |
| Missingness is not the signal | slice table | Units with many missing values could be units that were handled differently. | Missingness slices; sparse-column drop inside folds (its ablation is the only one with a CI excluding zero). | Dropping sparse columns helps in CV. On test, almost all failures fall in the low-missingness slice; the other two slices have 1 and 0 failures, too few to say whether they are risk groups. |

**What I would try next with real access:** ask what the top drifting measurements are (they are anonymised here),
align them with tool maintenance and recipe changes, and train per tool or per period. With only one 3-month window
and 104 failures in total, I did not try to model the drift itself.

## AI4I

<!-- ERRORS:ai4i:start -->
Alert threshold 0.0829. Missed failures (lowest predicted probability first), then false alarms (highest first). Top reasons are the three largest SHAP contributions (log-odds of the uncalibrated model).

**Missed failures** (10 shown)

| UDI | p | Modes | Type | Air K | Process K | rpm | Torque Nm | Wear min | Top reasons |
|---|---|---|---|---|---|---|---|---|---|
| 8507 | 0.001 | none | L | 298.4 | 309.6 | 1710 | 27.3 | 163 | rotational_speed_rpm -1.077; torque_nm -0.987; temp_diff_k -0.986 |
| 8691 | 0.004 | TWF | L | 297.1 | 308.5 | 1323 | 44.4 | 207 | temp_diff_k -1.985; tool_wear_min +1.459; air_temp_k -1.148 |
| 9175 | 0.004 | TWF | L | 297.8 | 308.9 | 1871 | 25.6 | 200 | rotational_speed_rpm -1.250; temp_diff_k -0.946; torque_nm -0.940 |
| 8358 | 0.005 | TWF | L | 298.5 | 309.5 | 1385 | 46.3 | 203 | temp_diff_k -1.422; power_w -0.879; tool_wear_min +0.701 |
| 9577 | 0.007 | TWF | L | 299.6 | 310.7 | 1922 | 23.3 | 205 | tool_wear_min +1.603; rotational_speed_rpm -1.196; temp_diff_k -0.982 |
| 9016 | 0.023 | none | L | 297.2 | 308.1 | 1431 | 49.7 | 210 | tool_wear_min +1.766; power_w -1.248; air_temp_k -0.927 |
| 8200 | 0.025 | TWF | L | 299.2 | 310.7 | 1737 | 27.0 | 225 | tool_wear_min +2.863; rotational_speed_rpm -1.182; temp_diff_k -1.084 |
| 8610 | 0.025 | TWF | L | 297.4 | 308.3 | 1475 | 40.5 | 222 | tool_wear_min +2.296; torque_nm -0.942; temp_diff_k -0.879 |
| 8112 | 0.054 | TWF | M | 300.4 | 311.8 | 1553 | 33.1 | 209 | tool_wear_min +2.286; temp_diff_k -1.101; rotational_speed_rpm -0.934 |
| 9759 | 0.054 | TWF | L | 298.6 | 309.8 | 2271 | 16.2 | 218 | tool_wear_min +2.163; temp_diff_k -1.010; wear_x_torque -0.831 |

**False alarms** (2 shown)

| UDI | p | Modes | Type | Air K | Process K | rpm | Torque Nm | Wear min | Top reasons |
|---|---|---|---|---|---|---|---|---|---|
| 8605 | 0.450 | none | L | 297.4 | 308.2 | 1297 | 52.1 | 211 | wear_x_torque +2.723; tool_wear_min +1.489; temp_diff_k -0.902 |
| 9497 | 0.450 | none | M | 299.2 | 310.0 | 1349 | 50.4 | 226 | wear_x_torque +2.328; tool_wear_min +2.016; machine_type -1.407 |
<!-- ERRORS:ai4i:end -->

### Reading the AI4I errors

**Worst slices.** By failure mode, tool-wear failures (TWF): 1 of 10 caught at the threshold, against all
overstrain (OSF) and 9 of 10 power (PWF) failures. By machine type, type L has the most failures and the lowest
recall at the threshold. Type H has no failures in the test period, and heat-dissipation failures (HDF) do not occur
there either, so neither is evaluated on test (README slice table).

| Pattern | Rows (UDI) | Hypothesis | What was tried | Result |
|---|---|---|---|---|
| Tool-wear failures are missed | 8691, 9175, 8358, 9577, 8200, 8610, 8112, 9759 | The dataset's documentation says a tool is replaced or fails at a *random* wear time between 200 and 240 minutes. From one snapshot the model can only see that the tool is inside that window, which is also true of many records that do not fail. SHAP agrees: on 7 of these 8 rows `tool_wear_min` is among the top three reasons and pushes risk up, while temperature difference and speed pull it back down. | The physics features (they help overstrain and power failures, not TWF); SMOTE (its ablation shows no significant change); isotonic calibration. | TWF stays mostly undetectable from these inputs. That follows from how the simulator is documented; with real data, tool-change logs or a hazard model on time since the last tool change would be worth trying before a stronger classifier. |
| Failures with no failure-mode flag | 8507, 9016 | Label noise: across the dataset, 9 failures have no mode flag and 18 mode flags have no failure ([dataset card](DATASET_CARD.md)). The model gives them low probabilities (0.001 and 0.023). | Labels were kept as published. The test set was not relabelled, so the numbers are not flattered. | Counted as misses. They cap recall slightly. |
| Two false alarms just below the overstrain limit | 8605 (type L), 9497 (type M) | Tool wear x torque is about 10,990 minNm for 8605, just under the documented 11,000 limit for type L. For 9497 it is about 11,390, between the L and M limits (M is 12,000). The model learned a smooth version of a hard rule, so it is cautious near the edge. Both get the same probability because isotonic calibration maps nearby scores onto one step. | The `wear_x_torque` feature (removing it costs PR-AUC in the ablation). | Under the assumed costs these are cheap mistakes: 2 false alarms in 1,961 non-failing test records. |

**What was ruled out, and what was not:** the model never sees the failure-mode flags or ids, and no test record
duplicates a development record, so those two leakage routes are closed. That does not make the AI4I numbers evidence
about real machines: the labels come from a generator that uses the same physical variables the model sees, and
neighbouring records are strongly correlated (see Limitations in the README).
