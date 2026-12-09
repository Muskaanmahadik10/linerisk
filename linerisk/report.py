"""Render reports/results.json as Markdown tables and write them into the README between marker comments, so every
number in the README results section comes from the experiment output.

    python -m linerisk.report
"""

from __future__ import annotations

import json
import re

from linerisk.config import RESULTS_JSON, ROOT

README = ROOT / "README.md"
TITLES = {"secom": "SECOM: semiconductor line-test fail (yield)", "ai4i": "AI4I 2020: machine failure"}


def _pm(cv: dict, key: str) -> str:
    return f"{cv[f'{key}_mean']:.3f} ± {cv[f'{key}_std']:.3f}"


def render(dataset: str, r: dict) -> str:
    fa = int(r["false_alarm_rate_for_recall"] * 100)
    sel, base = r["selected"], r["baseline"]
    out = [
        f"**Data.** {r['n_dev']} development rows ({r['positives_dev']} failures, prevalence {r['prevalence_dev']:.3f}) and "
        f"{r['n_test']} test rows ({r['positives_test']} failures, prevalence {r['prevalence_test']:.3f}); split {r['split']}. "
        f"Model comparison: {r['cv']}. Results file generated {r['generated_utc']} from commit `{r['code_commit']}`.",
        "",
        f"| Configuration | CV PR-AUC | CV ROC-AUC | CV recall @ {fa} % false alarms | Test PR-AUC | Test recall @ {fa} % false alarms |",
        "|---|---|---|---|---|---|",
    ]
    for name, c in sorted(r["configs"].items(), key=lambda kv: -kv[1]["cv"]["pr_auc_mean"]):
        cv, t = c["cv"], c["test_uncalibrated"]
        label = f"**{name}** (selected)" if name == sel else (f"{name} (baseline)" if name == base else name)
        out.append(
            f"| {label}: {c['description']} | {_pm(cv, 'pr_auc')} | {_pm(cv, 'roc_auc')} | {_pm(cv, 'recall_at_fpr')} | {t['pr_auc']:.3f} | {t['recall_at_fpr']:.3f} |"
        )
    out += [
        "",
        f"A model that ranks at random scores PR-AUC equal to the prevalence ({r['prevalence_dev']:.3f} dev, {r['prevalence_test']:.3f} test). "
        "Selection used CV PR-AUC only; the test columns are shown for transparency (uncalibrated models fitted on the full development split) and did not influence any choice.",
        "",
    ]
    t, a = r["test"], r["test"]["at_threshold"]
    cal = r["calibration"]
    out += [
        f"**Selected model on test** (`{sel}` + {cal['chosen']} calibration, alert threshold {r['threshold']['value']} chosen on development out-of-fold predictions):",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| PR-AUC (95 % bootstrap CI) | {t['pr_auc']:.3f} ({t['pr_auc_ci95'][0]:.3f} to {t['pr_auc_ci95'][1]:.3f}) |",
        f"| ROC-AUC | {t['roc_auc']:.3f} |",
        f"| Recall @ {fa} % false alarms (95 % CI) | {t['recall_at_fpr']:.3f} ({t['recall_at_fpr_ci95'][0]:.3f} to {t['recall_at_fpr_ci95'][1]:.3f}) |",
        f"| Brier score / ECE | {t['brier']:.4f} / {t['ece']:.4f} |",
        f"| At the alert threshold | {a['tp']} of {a['tp'] + a['fn']} failures flagged, {a['fp']} false alarms (false-alarm rate {a['false_alarm_rate']:.3f}, precision {a['precision']:.3f}) |",
        f"| Expected cost per 1000 units (missed failure = {r['costs']['missed_failure']:g}, false alarm = {r['costs']['false_alarm']:g}) | model {a['cost_per_1000']}, never alarm {a['cost_never_alarm_per_1000']}, always alarm {a['cost_always_alarm_per_1000']} |",
    ]
    rs = r.get("random_split_comparison")
    if rs:
        out.append(
            f"| Same recipe on a *random* split of the same size (not used for anything) | PR-AUC {rs['pr_auc']:.3f}, recall @ {fa} % false alarms {rs['recall_at_fpr']:.3f} |"
        )
    d = r["drift_dev_vs_test"]
    out.append(
        f"| Drift, development vs test | {d['features_large_shift']} of {d['features_checked']} features PSI > 0.25; adversarial AUC {d['adversarial_auc_dev_vs_test']:.3f}; model-score PSI {d['score_psi_dev_oof_vs_test']:.3f} |"
    )
    if "recall_by_failure_mode" in t:
        modes = ", ".join(f"{m} {v['caught']}/{v['total']}" for m, v in t["recall_by_failure_mode"].items())
        out.append(f"| Failures caught at the threshold, by failure mode | {modes} |")
    out += ["", f"Calibration of `{sel}` (development, out-of-fold):", "", "| Calibration | PR-AUC | Brier | ECE |", "|---|---|---|---|"]
    for m, s in cal["oof_scores"].items():
        out.append(
            f"| {m}{' (chosen: lowest Brier)' if m == cal['chosen'] else ''} | {s['pr_auc']:.3f} | {s['brier']:.4f} | {s['ece']:.4f} |"
        )
    if "explanations" in r:
        feats = ", ".join(f"`{f['feature']}`" for f in r["explanations"]["top_features"][:8])
        out += ["", f"Largest mean |SHAP| on test (log-odds): {feats}."]
    if "missingness_dev" in r:
        m = r["missingness_dev"]
        out += [
            "",
            f"Missingness (development): {m['missing_cell_share'] * 100:.1f} % of cells; {m['columns_missing_over_50pct']} columns over 50 % missing (dropped inside each fold), {m['columns_missing_5_50pct']} between 5 and 50 %, {m['columns_constant']} constant columns.",
        ]
    return "\n".join(out)


def update_readme(results: dict) -> None:
    text = README.read_text(encoding="utf-8")
    for d, r in results.items():
        start, end = f"<!-- RESULTS:{d}:start -->", f"<!-- RESULTS:{d}:end -->"
        if start in text:
            text = re.sub(re.escape(start) + r".*?" + re.escape(end), lambda _: f"{start}\n{render(d, r)}\n{end}", text, flags=re.S)
    README.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    res = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    (ROOT / "reports" / "results.md").write_text(
        "\n\n".join(f"## {TITLES[d]}\n\n{render(d, r)}" for d, r in res.items()) + "\n", encoding="utf-8"
    )
    update_readme(res)
    print("wrote reports/results.md and updated README.md")
