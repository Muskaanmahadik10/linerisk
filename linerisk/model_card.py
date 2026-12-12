"""Model cards, generated from the measured results. Only the fixed text (intended use, out-of-scope use, known
limitations, ethical notes) is written by hand; every number comes from results/<dataset>.json."""

from __future__ import annotations

DATA = {
    "secom": {
        "title": "SECOM yield (line-test fail) risk",
        "source": "UCI SECOM (McCann & Johnston, 2008), CC BY 4.0. 1,567 units from a semiconductor process, 590 anonymised measurements, pass/fail at in-house line test, timestamped July-October 2008.",
        "inputs": "Any subset of the 590 measurements f000..f589 (missing values allowed; the model imputes them with training medians).",
        "intended_use": "Rank units by risk of failing line test so an engineer can prioritise an extra inspection. A screening signal for a person.",
        "out_of_scope": [
            "Automatic scrap, hold or release decisions.",
            "Any process other than the one that produced this 2008 data, or the same process after it drifted (see drift).",
            "Root-cause statements about physical sensors: the features are anonymised.",
        ],
        "limitations": [
            "Strong drift over time: the latest 25 % of units differ sharply from earlier units; see the drift and backtest sections.",
            "Only 104 failures in total, so every metric has a wide confidence interval.",
            "Costs behind the threshold are assumptions (missed fail 150 min, false alarm 15 min), not measured plant costs.",
            "No scheduled retraining or monitoring service; /drift is an on-demand check.",
        ],
    },
    "ai4i": {
        "title": "AI4I machine failure risk",
        "source": "UCI AI4I 2020 Predictive Maintenance (Matzka, 2020), CC BY 4.0. 10,000 synthetic records modelled on a milling process; 339 failures across five failure modes.",
        "inputs": "machine_type (L/M/H), air_temp_k, process_temp_k, rotational_speed_rpm, torque_nm, tool_wear_min.",
        "intended_use": "Estimate the probability that the current operating point ends in a machine failure, to support a maintenance decision by a person.",
        "out_of_scope": [
            "Real machines: the dataset is synthetic and its failure rules are fixed formulas.",
            "Automatic machine stops.",
            "Predicting random failures (RNF), which are random by construction.",
        ],
        "limitations": [
            "Synthetic data: high scores here say little about a real machine; the documented generating rules are reported as a reference.",
            "Records have no timestamps; the split follows the record id, which behaves like a time axis (temperatures random-walk along it).",
            "Costs behind the threshold are assumptions (missed failure 300 min, false alarm 30 min).",
        ],
    },
}

ETHICS = "No personal data. Risk of over-trust: a probability can look more certain than the evidence; the CIs and the drift section are there to prevent that. Every output is advisory."


def build_card(dataset: str, name: str, r: dict, retrained_test_pr_auc: float, parity_max_abs_diff: float) -> dict:
    d = DATA[dataset]
    cv = r["configs"][r["selected"]]["cv"]
    t = r["test"]
    keys = (
        "pr_auc",
        "pr_auc_ci95",
        "roc_auc",
        "roc_auc_ci95",
        "recall_at_fpr",
        "recall_at_fpr_ci95",
        "brier",
        "brier_ci95",
        "ece",
        "ece_ci95",
        "across_seeds",
        "at_threshold",
        "cost_vs_trivial",
    )
    return {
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
        "output": (
            "Probability of failure from the selected model"
            + (
                " (no calibration step: read it as a risk score)"
                if r["calibration"]["chosen"] == "none"
                else f" ({r['calibration']['chosen']} calibration)"
            )
            + ", an alert flag (probability >= threshold) and the features that pushed this prediction up or down."
        ),
        "intended_use": d["intended_use"],
        "out_of_scope_use": d["out_of_scope"],
        "model_details": {
            "configuration": r["selected"],
            "description": r["configs"][r["selected"]]["description"],
            "selection_rule": r["selection_rule"],
            "calibration": r["calibration"]["chosen"],
            "alert_threshold": r["threshold"]["value"],
            "threshold_rule": r["threshold"]["rule"],
            "seeds": r["seeds"],
        },
        "metrics": {
            "cross_validated_dev": {
                "cv": r["cv"],
                "pr_auc_mean_std": [cv["pr_auc_mean"], cv["pr_auc_std"]],
                "roc_auc_mean_std": [cv["roc_auc_mean"], cv["roc_auc_std"]],
            },
            "test": {k: t[k] for k in keys},
            "test_prevalence": r["prevalence_test"],
            "ship_criteria": {k: v for k, v in r["ship_criteria"].items() if not k.startswith("vs_")},
            "serving_refit": {"test_pr_auc": retrained_test_pr_auc, "max_abs_prediction_diff_vs_experiment": parity_max_abs_diff},
        },
        "explanations": r.get("explanations", {}),
        "drift_dev_vs_test": {k: v for k, v in r.get("drift_dev_vs_test", {}).items() if k != "top"},
        "limitations": d["limitations"],
        "ethical_notes": ETHICS,
    }


def _ci(v) -> str:
    return f"{v[0]:.3f}-{v[1]:.3f}"


def to_markdown(card: dict) -> str:
    m, md = card["metrics"], card["model_details"]
    t = m["test"]
    a = t["at_threshold"]
    cvt = t["cost_vs_trivial"]
    lines = [
        f"# Model card: {card['model']}",
        "",
        f"**{card['title']}.** Results from commit `{card['code_commit_of_results']}`, generated {card['results_generated_utc']}.",
        "",
        "## Intended use",
        card["intended_use"],
        "",
        "## Out of scope",
        *[f"- {x}" for x in card["out_of_scope_use"]],
        "",
        "## Data",
        card["data"]["source"],
        "",
        f"Split: {card['data']['split']}. Development {card['data']['n_dev']} rows ({card['data']['positives_dev']} failures), test {card['data']['n_test']} rows ({card['data']['positives_test']} failures).",
        "",
        "## Model",
        f"- `{md['configuration']}` ({md['description']}); chosen by {md['selection_rule']}.",
        f"- Calibration: {md['calibration']}. Alert threshold {md['alert_threshold']} ({md['threshold_rule']}).",
        "",
        "## Measured performance (test split, 95 % bootstrap CIs)",
        f"- PR-AUC {t['pr_auc']:.3f} ({_ci(t['pr_auc_ci95'])}); a random ranking scores the prevalence, {m['test_prevalence']:.3f}.",
        f"- ROC-AUC {t['roc_auc']:.3f} ({_ci(t['roc_auc_ci95'])}); recall at 5 % false alarms {t['recall_at_fpr']:.3f} ({_ci(t['recall_at_fpr_ci95'])}).",
        f"- Brier {t['brier']:.4f} ({t['brier_ci95'][0]:.4f}-{t['brier_ci95'][1]:.4f}); ECE {t['ece']:.3f} ({_ci(t['ece_ci95'])}).",
        f"- Across {len(md['seeds']['model_seeds'])} model seeds: PR-AUC {t['across_seeds']['pr_auc']['mean']:.3f} ± {t['across_seeds']['pr_auc']['std']:.3f}.",
        f"- At the threshold: {a['tp']} of {a['tp'] + a['fn']} failures flagged, {a['fp']} false alarms. Cost minus the better trivial policy: {cvt['delta_min_per_1000']:+.0f} min per 1000 units (95 % CI {cvt['ci95'][0]:+.0f} to {cvt['ci95'][1]:+.0f}).",
        f"- Ready to ship under the docs/PROBLEM.md criteria: **{'yes' if m['ship_criteria']['ready_to_ship'] else 'no'}**.",
        f"- The serving refit reproduces the experiment's test predictions (max |diff| {m['serving_refit']['max_abs_prediction_diff_vs_experiment']:.1e}).",
        "",
        "## Limitations",
        *[f"- {x}" for x in card["limitations"]],
        "",
        "## Ethical notes",
        card["ethical_notes"],
        "",
    ]
    return "\n".join(lines)
