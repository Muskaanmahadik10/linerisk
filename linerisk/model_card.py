"""Model cards, generated from the measured results (nothing here is typed in by hand except the fixed text on
intended use and known limitations)."""

from __future__ import annotations

DATA = {
    "secom": {
        "title": "SECOM yield (line-test fail) risk",
        "source": "UCI SECOM (McCann & Johnston, 2008), CC BY 4.0. 1,567 units from a semiconductor process, 590 anonymised sensor/process measurements, pass/fail at in-house line test, timestamped July-October 2008.",
        "inputs": "Any subset of the 590 measurements f000..f589 (missing values allowed; the model imputes them with training medians).",
        "intended_use": "Rank units by risk of failing line test so an engineer can prioritise extra inspection. A screening signal for a human, not an automatic scrap or hold decision.",
        "limitations": [
            "Measured on one fab's 2008 data with anonymised features: the model cannot say which physical sensor a feature is.",
            "Strong drift over time: the latest 25 % of units differ sharply from the earlier units (see drift section). Performance on the later period is far below the cross-validated estimate.",
            "Only 104 failures in total, 24 in the test period, so every test metric has a wide confidence interval.",
            "Costs used for the threshold are assumptions (missed fail = 10 x false alarm), not measured plant costs.",
            "No retraining schedule or monitoring service is implemented; the drift endpoint is a manual check.",
        ],
    },
    "ai4i": {
        "title": "AI4I machine failure risk",
        "source": "UCI AI4I 2020 Predictive Maintenance (Matzka, 2020), CC BY 4.0. 10,000 synthetic records modelled on a real milling process; 339 failures across five failure modes.",
        "inputs": "machine_type (L/M/H), air_temp_k, process_temp_k, rotational_speed_rpm, torque_nm, tool_wear_min.",
        "intended_use": "Estimate the probability that the current operating point leads to a machine failure, to support a maintenance decision by a person.",
        "limitations": [
            "The dataset is synthetic: its failure modes follow fixed rules (e.g. power or overstrain thresholds), so high scores here say little about a real machine.",
            "Random failures (RNF, 0.1 % of records) are random by construction and cannot be predicted.",
            "Labels are not fully consistent: some records have a failure flag with no failure mode, or a mode flag with no failure (counts in the card).",
            "Records have no timestamps; the split follows the record id, which behaves like a time axis in this data (temperatures follow a random walk along it).",
            "Costs used for the threshold are assumptions (missed failure = 10 x false alarm), not measured costs.",
        ],
    },
}


def build_card(dataset: str, name: str, r: dict, retrained_test_pr_auc: float, reproduced: bool) -> dict:
    d = DATA[dataset]
    cv = r["configs"][r["selected"]]["cv"]
    card = {
        "model": name,
        "title": d["title"],
        "code_commit_of_results": r.get("code_commit"),
        "results_generated_utc": r.get("generated_utc"),
        "data": {
            "source": d["source"],
            "split": r["split"],
            "n_dev": r["n_dev"],
            "n_test": r["n_test"],
            "positives_dev": r["positives_dev"],
            "positives_test": r["positives_test"],
        },
        "inputs": d["inputs"],
        "output": "Calibrated probability of failure, an alert flag (probability >= threshold) and the features that pushed this prediction up or down.",
        "intended_use": d["intended_use"],
        "model_details": {
            "configuration": r["selected"],
            "description": r["configs"][r["selected"]]["description"],
            "selection_rule": r["selection_rule"],
            "calibration": r["calibration"]["chosen"],
            "alert_threshold": r["threshold"]["value"],
            "threshold_rule": r["threshold"]["rule"],
        },
        "metrics": {
            "cross_validated_dev": {
                "cv": r["cv"],
                "pr_auc": [cv["pr_auc_mean"], cv["pr_auc_std"]],
                "roc_auc": [cv["roc_auc_mean"], cv["roc_auc_std"]],
                f"recall_at_{int(r['false_alarm_rate_for_recall'] * 100)}pct_false_alarms": [
                    cv["recall_at_fpr_mean"],
                    cv["recall_at_fpr_std"],
                ],
            },
            "test": {k: v for k, v in r["test"].items() if k != "recall_by_failure_mode"},
            "test_prevalence": r["prevalence_test"],
            "retrained_test_pr_auc": retrained_test_pr_auc,
            "retrained_model_reproduces_reported_test_pr_auc": reproduced,
        },
        "explanations": r.get("explanations", {}),
        "drift_dev_vs_test": {k: v for k, v in r.get("drift_dev_vs_test", {}).items() if k != "top"},
        "limitations": d["limitations"] + ([f"Label notes: {r['label_notes']}"] if "label_notes" in r else []),
    }
    if "recall_by_failure_mode" in r.get("test", {}):
        card["metrics"]["test_recall_by_failure_mode"] = r["test"]["recall_by_failure_mode"]
    return card


def to_markdown(card: dict) -> str:
    m, md = card["metrics"], card["model_details"]
    t = m["test"]
    lines = [
        f"# Model card: {card['model']}",
        "",
        f"**{card['title']}.** Results from commit `{card['code_commit_of_results']}`, generated {card['results_generated_utc']}.",
        "",
        "## Intended use",
        card["intended_use"],
        "",
        "## Data",
        card["data"]["source"],
        "",
        f"Split: {card['data']['split']}. Development {card['data']['n_dev']} rows ({card['data']['positives_dev']} failures), test {card['data']['n_test']} rows ({card['data']['positives_test']} failures).",
        "",
        "## Inputs and output",
        f"- Inputs: {card['inputs']}",
        f"- Output: {card['output']}",
        "",
        "## Model",
        f"- Configuration: `{md['configuration']}` ({md['description']}); chosen by {md['selection_rule']}.",
        f"- Calibration: {md['calibration']}. Alert threshold {md['alert_threshold']} ({md['threshold_rule']}).",
        "",
        "## Measured performance",
        f"- Cross-validated on development ({m['cross_validated_dev']['cv']}): PR-AUC {m['cross_validated_dev']['pr_auc'][0]:.3f} ± {m['cross_validated_dev']['pr_auc'][1]:.3f}.",
        f"- Test: PR-AUC {t['pr_auc']:.3f} (95 % bootstrap CI {t['pr_auc_ci95'][0]:.3f}-{t['pr_auc_ci95'][1]:.3f}; a random ranking scores the prevalence, {m['test_prevalence']:.3f}), ROC-AUC {t['roc_auc']:.3f}, recall at 5 % false alarms {t['recall_at_fpr']:.3f}, Brier {t['brier']:.4f}.",
        f"- At the alert threshold on test: {t['at_threshold']['tp']} of {t['at_threshold']['tp'] + t['at_threshold']['fn']} failures flagged, {t['at_threshold']['fp']} false alarms; cost {t['at_threshold']['cost_per_1000']} per 1000 units vs {t['at_threshold']['cost_never_alarm_per_1000']} for never alarming.",
        f"- Serving model refitted from the recorded recipe: test PR-AUC {m['retrained_test_pr_auc']} (reproduces the reported value: {m['retrained_model_reproduces_reported_test_pr_auc']}).",
        "",
        "## Limitations",
        *[f"- {x}" for x in card["limitations"]],
        "",
    ]
    return "\n".join(lines)
