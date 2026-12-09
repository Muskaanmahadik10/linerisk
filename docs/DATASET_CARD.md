# Dataset card

Both datasets are downloaded at run time by `python -m linerisk.data`. Only the files listed below are extracted,
and each must match its SHA-256 or the download is refused. The data is not stored in this repository.

## SECOM

| | |
|---|---|
| Source | UCI Machine Learning Repository, dataset 179: <https://archive.ics.uci.edu/dataset/179/secom> (zip: `https://archive.ics.uci.edu/static/public/179/secom.zip`) |
| Creators | Michael McCann, Adrian Johnston (2008) |
| Licence | CC BY 4.0 |
| Downloaded | 9 Dec 2026 |
| `secom.data` SHA-256 | `20f0e7ee434f7dcbae0eea9ffff009a2b57f42d6b0dc9a5bd4f00782c0a3374c` |
| `secom_labels.data` SHA-256 | `126884cf453705c9e61a903fe906f0665a3b45ce3639e621edc5c93c89627e03` |
| Rows | 1,567 units, 104 fails at line test (6.6 %) |
| Inputs | 590 anonymised process measurements `f000`-`f589` (float, 4.5 % of cells missing) |
| Label | `-1` pass / `1` fail at in-house line test, mapped to 0/1 |
| Time | One timestamp per unit, 19 Jul 2008 11:55 to 17 Oct 2008 06:07. Rows are sorted by it on load. |

## AI4I 2020 Predictive Maintenance

| | |
|---|---|
| Source | UCI Machine Learning Repository, dataset 601: <https://archive.ics.uci.edu/dataset/601> |
| Creator | Stephan Matzka (2020) |
| Licence | CC BY 4.0 |
| Downloaded | 9 Dec 2026 |
| `ai4i2020.csv` SHA-256 | `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e` |
| Rows | 10,000 **synthetic** records, 339 machine failures (3.4 %) |
| Inputs | `machine_type` L/M/H (6,000 / 2,997 / 1,003), air temperature 295.3-304.5 K, process temperature 305.7-313.8 K, rotational speed 1,168-2,886 rpm, torque 3.8-76.6 Nm, tool wear 0-253 min |
| Label | `Machine failure`; failure modes TWF 46, HDF 115, PWF 95, OSF 98, RNF 19 (a record can have several) |
| Time | No timestamp. Air and process temperature follow a random walk along the record id `UDI` (lag-1 autocorrelation 0.999), so the id is used as a time axis for splitting. |
| Label noise | 9 failures have no failure-mode flag, and 18 records have a mode flag but no failure (the 27 inconsistencies are counted in results/ai4i.json). They are kept as published. |

## Data contract (checked on every load and in CI)

Defined in [`linerisk/schemas.py`](../linerisk/schemas.py) with pandera; tested in
[`tests/test_data.py`](../tests/test_data.py), which also runs against the real files in CI.

- **SECOM:** exactly the 590 float columns in order (an extra column fails); values finite and below 1e6 in
  magnitude; under 10 % of cells missing; timestamps in 2008 and in increasing order; label in {0, 1}.
- **AI4I:** exactly the six inputs in order; `machine_type` in {L, M, H} and equal to the first letter of
  `Product ID`; temperatures in Kelvin ranges (a Celsius file fails); process temperature above air temperature;
  speed 500-4,000 rpm; torque 0-120 Nm; tool wear 0-300 min; `UDI` increasing and unique; `Product ID` unique and
  matching `^[LMH]\d{5}$`; mode flags in {0, 1}.

Ranges are physical or documented limits widened slightly, not the observed min and max, so they catch unit and
parsing errors without rejecting normal variation.

## Leakage audit

Every model input must be known at prediction time (point-in-time). Rejected columns, also listed in
`linerisk.data.REJECTED_FEATURES` and enforced by the experiment and a test:

| Dataset | Column | Why it is not an input |
|---|---|---|
| SECOM | `timestamp` | Identifies the period, not the unit. Fails cluster in time, so the model could learn "when" instead of "what". It is used only to order and split. |
| AI4I | `TWF`, `HDF`, `PWF`, `OSF`, `RNF` | Failure-mode outcomes: the label is defined from them. |
| AI4I | `UDI` | Row id that orders records in time; it would encode the period. Used only to split. |
| AI4I | `Product ID` | Unique serial per record; its first letter duplicates `machine_type`. |

Kept, with the assumption stated:

- **SECOM measurements** are assumed to be recorded before the line test. They are anonymised, so this cannot
  be verified. If any of them were taken at or after the test, the results would be optimistic.
- **AI4I operating-point inputs** describe the machine state at the reading, before the failure outcome.
- Learned preprocessing (column drops, medians, correlation filter, feature selection, SMOTE, scaling) is fitted
  inside each training fold. A test checks that imputation medians come from training rows only.

## Splits and duplicates

- Ordered hold-out: SECOM earliest 75 % of units (to 29 Sep 2008) for development, latest 25 % for test; AI4I first
  80 % by `UDI` for development, last 20 % for test. Model selection, calibration and the threshold use
  development data only; the test split is scored after those choices.
- No group split: every AI4I `Product ID` is unique and SECOM has no unit or tool identifier.
- Duplicate check between development and test (`linerisk.data.cross_split_duplicates`, AI4Bharat-style dedup):
  0 exact duplicates and 0 near-duplicates (all values equal after rounding to 2 decimals) in both datasets.
  The experiment would drop exact duplicates from test if any appeared; the counts are recorded in each results file.
