# Problem framing

**When this was written.** On 10 Dec 2026, after two short exploratory smoke runs (2-fold CV, two configurations
per dataset) and **before** the final reported run. The smoke runs had already shown that SECOM drifts strongly
over time and that a SECOM model scores far lower on the latest units than in cross-validation. The ship criteria
below were fixed with that knowledge, but before any final number existed. They were not adjusted afterwards.

## 1. SECOM: which units get an extra inspection?

| | |
|---|---|
| **Decision** | After the in-line process measurements of a unit are complete, flag it for an extra engineering inspection before it reaches the in-house line test, or let it pass. |
| **ML task** | Binary classification: will this unit fail line test? Output a calibrated probability. |
| **Prediction time** | When all 590 measurements are recorded. The label (line-test result) comes later. |
| **Primary metric** | PR-AUC on units from a later period than training (fails are 6.6 %; accuracy and ROC-AUC flatter weak models at this prevalence). |
| **Operating metrics** | Recall at a 5 % false-alarm rate; expected cost per 1000 units at the alert threshold. |
| **Threshold** | The probability that minimises expected cost on development out-of-fold predictions (never 0.5 by default). |

## 2. AI4I: which machines get a maintenance stop?

| | |
|---|---|
| **Decision** | Given a machine's current operating point (type, temperatures, speed, torque, tool wear), stop it for maintenance now, or keep running. |
| **ML task** | Binary classification: will this operating point end in a machine failure? Calibrated probability. |
| **Prediction time** | At the reading. The five failure-mode flags are outcomes, not inputs (see the leakage audit in [DATASET_CARD.md](DATASET_CARD.md)). |
| **Metrics and threshold** | As for SECOM. Slices by machine type (L/M/H). |

## 3. Cost matrix (assumptions, as parameters)

These are **assumed** costs in engineer-minutes, not measured plant costs. They live in `linerisk/config.py`
(`COSTS`) and every cost number in the results is recomputed if they change.

| Dataset | False alarm | Missed failure | Ratio |
|---|---|---|---|
| SECOM | 15 min: an extra inspection of a good unit | 150 min: a failed unit reaches line test and has to be dispositioned and reworked or scrapped | 1 : 10 |
| AI4I | 30 min: an unnecessary stop and inspection | 300 min: an unplanned breakdown, repair and lost production | 1 : 10 |

Correct decisions cost 0 here. That is a simplification: a correctly caught failure still costs the inspection.

## 4. What "good enough to ship" means (fixed before the final run)

A model is worth handing to a person as a screening aid only if **all** of these hold on the forward (latest)
test split:

1. **It beats random ranking:** the lower end of the 95 % bootstrap CI of PR-AUC is above the test prevalence.
2. **It beats the simple rungs below it:** a paired bootstrap shows higher PR-AUC than the domain heuristic and the
   linear model, with p < 0.05. The domain heuristic for both datasets is an SPC-style rule: count how many inputs
   lie outside 3 robust standard deviations of the passing training units. For AI4I the failure rules published
   in the dataset's documentation are also reported, as a reference ceiling rather than a rung, because they are
   close to the rules that generated the labels.
3. **It saves money under the assumed costs:** the 95 % CI of the expected-cost difference to the better trivial
   policy (never alarm or always alarm) lies entirely below zero.
4. **Its probabilities can be read as probabilities:** test ECE below 0.05.

If a criterion fails, the README says "not ready to ship" for that dataset and explains why, rather than moving
the bar.

## 5. Out of scope

- Real deployment, real users, real plant costs. These are public datasets; the project is portfolio work.
- Root-cause claims about SECOM sensors (the features are anonymised).
- Automatic scrapping or automatic machine stops: every output is for a person to review.
