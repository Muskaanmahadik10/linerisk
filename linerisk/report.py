"""Render results/*.json as Markdown and write it into README.md and docs/ERROR_ANALYSIS.md between marker
comments, so every number in those sections comes from the experiment output.

    python -m linerisk.report           # rewrite the generated sections
    python -m linerisk.report --check   # exit 1 if any generated section is out of date, or a results file, target
                                        # document or required marker is missing (used in CI)

Hand-written numbers outside the markers are checked separately by tests/test_claims.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from linerisk import config as C
from linerisk.metrics import wilson

TARGETS = [C.ROOT / "README.md", C.ROOT / "docs" / "ERROR_ANALYSIS.md"]
# Every marker the public documents must contain; --check fails if one is missing or has no source data.
REQUIRED = {
    "README.md": ["KEYFINDING", "SUMMARY:secom", "SUMMARY:ai4i", "RESULTS:secom", "RESULTS:ai4i", "LATENCY"],
    "ERROR_ANALYSIS.md": ["ERRORS:secom", "ERRORS:ai4i"],
}
SOURCE = {"secom": "real semiconductor data", "ai4i": "synthetic data from a published simulator"}
CRITERIA = {  # display names: say what each mechanical check actually tests
    "1_pr_auc_ci_above_prevalence": "PR-AUC 95 % CI lower bound above the test prevalence (the PR-AUC of a constant score; not a test against random ranking)",
    "2_beats_heuristic_p_lt_0.05": "beats the SPC-style heuristic on PR-AUC, paired p < 0.05",
    "2_beats_linear_p_lt_0.05": "beats the best linear model on PR-AUC, paired p < 0.05 (or is that model)",
    "3_cost_ci_below_trivial": "expected-cost CI below the best trivial policy (assumed costs)",
    "4_ece_below_0.05": "expected calibration error below 0.05",
}


def ci(v, nd: int = 3) -> str:
    return f"{v[0]:.{nd}f}-{v[1]:.{nd}f}"


def p_fmt(p: float, n_boot: int, nd: int = 3) -> str:
    """Resampling p-values are floored at 1/n (no resample as extreme), so the smallest value is printed as
    '≤ 1/n', never as a strict inequality or a zero below the method's resolution."""
    return f"≤ {1 / n_boot:.{nd}f}" if p <= 1 / n_boot + 1e-12 else f"{p:.{nd}f}"


def pct(v: float, nd: int = 1) -> str:
    return f"{v * 100:.{nd}f} %"


def at_threshold(a: dict) -> str:
    """Realised operating point at the development-chosen threshold, with 95 % Wilson intervals."""
    pos, neg = a["tp"] + a["fn"], a["fp"] + a["tn"]
    rl, rh = wilson(a["tp"], pos)
    fl, fh = wilson(a["fp"], neg)
    return (
        f"{a['tp']} of {pos} failures flagged (recall {pct(a['tp'] / pos)}, 95 % CI {pct(rl)}-{pct(rh)}), "
        f"{a['fp']} false alarms on {neg} good units (false-alarm rate {pct(a['fp'] / neg, 2)}, 95 % CI {pct(fl, 2)}-{pct(fh, 2)})"
    )


def cv_pm(cv: dict, key: str) -> str:
    return f"{cv[f'{key}_mean']:.3f} ± {cv[f'{key}_std']:.3f}"


def cal_words(chosen: str) -> str:
    return "no calibration step" if chosen == "none" else f"{chosen} calibration"


def summary(r: dict) -> str:
    t, s = r["test"], r["ship_criteria"]
    src = SOURCE.get(r["dataset"], r["dataset"])
    if s["ready_to_ship"]:
        verdict = f"**passed the offline screening criteria** on {src}" + (
            ", which is evidence about the simulator, not about real machines" if r["dataset"] == "ai4i" else ""
        )
    else:
        verdict = f"**did not pass the offline screening criteria** on {src}, so it is not ready to ship"
    failed = [k for k, v in s.items() if k[0].isdigit() and not v]
    why = f" (failed: {', '.join(f'`{k}`' for k in failed)})" if failed else ""
    return (
        f"Selected `{r['selected']}` ({cal_words(r['calibration']['chosen'])}). Test PR-AUC {t['pr_auc']:.3f} (95 % CI {ci(t['pr_auc_ci95'])}) "
        f"against a prevalence of {r['prevalence_test']:.3f}. At the alert threshold chosen on development data: {at_threshold(t['at_threshold'])}. "
        f"Verdict: {verdict}{why}."
    )


def render_main(r: dict) -> str:
    nb = r["n_bootstrap"]
    sel = r["selected"]
    out = [
        f"**Data.** {r['n_dev']} development rows ({r['positives_dev']} failures) and {r['n_test']} test rows ({r['positives_test']} failures, prevalence {r['prevalence_test']:.3f}); "
        f"split {r['split']}. Test rows duplicating a development row: {r['cross_split_duplicates']['exact']} exact, {list(r['cross_split_duplicates'].values())[1]} after rounding. "
        f"CV: {r['cv']}. CIs: {nb} class-stratified bootstrap resamples of the test rows, so they describe uncertainty on this one hold-out "
        f"(fixed prevalence, rows treated as independent, no period-to-period variation); p-values are paired bootstrap, two-sided, floored at 1/{nb}. "
        f"Generated {r['generated_utc']} from commit `{r['code_commit']}`.",
        "",
        f"**Headline.** {summary(r)}",
        "",
        "Baseline ladder on the test split. Each rung is compared with the rung below by a paired bootstrap on the same test rows. "
        "Recall @ 5 % FA is a ranking diagnostic: its cut-off is set on the test negatives, so it is not the alert rule (that is the threshold row further down).",
        "",
        "| Rung | Configuration | Test PR-AUC (95 % CI) | Test ROC-AUC (95 % CI) | Recall @ 5 % FA, ranking diagnostic (95 % CI) | vs rung below: ΔPR-AUC (95 % CI), p |",
        "|---|---|---|---|---|---|",
    ]
    for e in r["ladder"]:
        t = e["test"]
        cmp = (
            ""
            if "vs_rung_below" not in e
            else f"{e['vs_rung_below']['delta']:+.3f} ({e['vs_rung_below']['ci95'][0]:+.3f} to {e['vs_rung_below']['ci95'][1]:+.3f}), p {p_fmt(e['vs_rung_below']['p_value'], nb)}"
        )
        name = f"`{e['config']}`" + (f" (selected, {cal_words(r['calibration']['chosen'])})" if e["config"] == sel else "")
        out.append(
            f"| {e['rung']}. {e['rung_name']} | {name} | {t['pr_auc']:.3f} ({ci(t['pr_auc_ci95'])}) | {t['roc_auc']:.3f} ({ci(t['roc_auc_ci95'])}) | {t['recall_at_fpr']:.3f} ({ci(t['recall_at_fpr_ci95'])}) | {cmp} |"
        )
    for n, ref in r.get("references", {}).items():
        t = r["configs"][n]["test_uncalibrated"]
        out.append(
            f"| reference | `{n}`: {ref['note']} | {t['pr_auc']:.3f} ({ci(t['pr_auc_ci95'])}) | {t['roc_auc']:.3f} ({ci(t['roc_auc_ci95'])}) | {t['recall_at_fpr']:.3f} ({ci(t['recall_at_fpr_ci95'])}) | reference minus selected: {ref['delta']:+.3f} ({ref['ci95'][0]:+.3f} to {ref['ci95'][1]:+.3f}), p {p_fmt(ref['p_value'], nb)} |"
        )
    for n, ref in r.get("references", {}).items():
        if "cost_selected_minus_reference" in ref:
            c, own = ref["cost_selected_minus_reference"], r["configs"][n]["test_uncalibrated"]["at_own_threshold"]
            out += [
                "",
                f"Expected cost, each policy at its own development-chosen threshold: selected `{sel}` {r['test']['at_threshold']['cost_min_per_1000']:.0f} "
                f"vs reference `{n}` {own['cost_min_per_1000']:.0f} minutes per 1000 units (assumed costs). Selected minus reference: "
                f"{c['delta_min_per_1000']:+.0f} (95 % CI {c['ci95'][0]:+.0f} to {c['ci95'][1]:+.0f}); a positive value means the reference rules are cheaper. "
                "A better ranking (PR-AUC) does not by itself mean a lower cost at the alert threshold.",
            ]
    out += [
        "",
        f"All configurations, cross-validated on development (mean ± std over {r['configs'][sel]['cv']['n_folds']} folds; stratified folds, not time-ordered). The paired column is the selected model minus this configuration on the same out-of-fold rows; test columns are uncalibrated fits shown for transparency and were not used for any choice.",
        "",
        "| Configuration | Rung | CV PR-AUC | CV ROC-AUC | CV recall @ 5 % FA | Selected minus this: ΔPR-AUC (95 % CI), p | Test PR-AUC (95 % CI) |",
        "|---|---|---|---|---|---|---|",
    ]
    for n, c in sorted(r["configs"].items(), key=lambda kv: -kv[1]["cv"]["pr_auc_mean"]):
        cv, t, pv = c["cv"], c["test_uncalibrated"], c["cv_paired_vs_selected"]
        cmp = (
            "selected" if pv is None else f"{pv['delta']:+.3f} ({pv['ci95'][0]:+.3f} to {pv['ci95'][1]:+.3f}), p {p_fmt(pv['p_value'], nb)}"
        )
        label = f"**{n}**" if n == sel else n
        out.append(
            f"| {label}: {c['description']} | {c['rung']} | {cv_pm(cv, 'pr_auc')} | {cv_pm(cv, 'roc_auc')} | {cv_pm(cv, 'recall_at_fpr')} | {cmp} | {t['pr_auc']:.3f} ({ci(t['pr_auc_ci95'])}) |"
        )

    t, a, cvt, seeds = r["test"], r["test"]["at_threshold"], r["test"]["cost_vs_trivial"], r["test"]["across_seeds"]
    costs = r["costs_minutes"]
    rs = r["random_split_comparison"]
    d = r["drift_dev_vs_test"]
    out += [
        "",
        f"Selected model on test (`{sel}`, {cal_words(r['calibration']['chosen'])}, model seed {t['model_seed']}, threshold {r['threshold']['value']} from development out-of-fold predictions):",
        "",
        "| Metric | Value (95 % CI) |",
        "|---|---|",
        f"| PR-AUC | {t['pr_auc']:.3f} ({ci(t['pr_auc_ci95'])}); across {t['n_seeds']} model seeds {seeds['pr_auc']['mean']:.3f} ± {seeds['pr_auc']['std']:.3f} |",
        f"| ROC-AUC | {t['roc_auc']:.3f} ({ci(t['roc_auc_ci95'])}); across seeds {seeds['roc_auc']['mean']:.3f} ± {seeds['roc_auc']['std']:.3f} |",
    ]
    if "random_ranking_null" in r:
        rn = r["random_ranking_null"]
        out.append(
            f"| PR-AUC of a random ranking of the same test rows ({rn['n_draws']} draws) | expected {rn['expected_pr_auc']:.4f} "
            f"(95 % range {ci(rn['range95'])}); one-sided p of the model's PR-AUC {p_fmt(rn['p_value_one_sided'], rn['n_draws'], 4)} |"
        )
    out += [
        f"| Recall @ 5 % false alarms (ranking diagnostic, cut-off from test negatives) | {t['recall_at_fpr']:.3f} ({ci(t['recall_at_fpr_ci95'])}); across seeds {seeds['recall_at_fpr']['mean']:.3f} ± {seeds['recall_at_fpr']['std']:.3f} |",
        f"| Brier score | {t['brier']:.4f} ({ci(t['brier_ci95'], 4)}) |",
        f"| Expected calibration error | {t['ece']:.3f} ({ci(t['ece_ci95'])}) |",
        f"| At the alert threshold (the alert rule, chosen on development data) | {at_threshold(a)} |",
        f"| Expected cost, minutes per 1000 units (miss {costs['missed_failure']:g}, false alarm {costs['false_alarm']:g}) | model {a['cost_min_per_1000']:.0f}; never alarm {a['cost_never_alarm_min_per_1000']:.0f}; always alarm {a['cost_always_alarm_min_per_1000']:.0f} |",
        f"| Cost minus the better trivial policy | {cvt['delta_min_per_1000']:+.0f} ({cvt['ci95'][0]:+.0f} to {cvt['ci95'][1]:+.0f}) |",
        f"| Same recipe on a *random* split of the same size | PR-AUC {rs['pr_auc']:.3f} ({ci(rs['pr_auc_ci95'])}), recall @ 5 % FA {rs['recall_at_fpr']:.3f} ({ci(rs['recall_at_fpr_ci95'])}) |",
        f"| Covariate shift, development vs test | {d['features_large_shift']} of {d['features_checked']} numeric features with PSI > 0.25; adversarial AUC {d['adversarial_auc_dev_vs_test']:.3f}; model-score PSI {d['score_psi_dev_oof_vs_test']:.3f} |",
        "",
        f"Offline screening criteria on {SOURCE.get(r['dataset'], r['dataset'])} (written in [docs/PROBLEM.md](docs/PROBLEM.md) before the final run; "
        "the exploratory looks before that are disclosed there):",
        "",
        "| Criterion | What it checks | Met |",
        "|---|---|---|",
    ]
    for k, v in r["ship_criteria"].items():
        if k[0].isdigit():
            out.append(f"| `{k}` | {CRITERIA.get(k, k)} | {'yes' if v else 'no'} |")

    cal = r["calibration"]
    out += [
        "",
        f"Calibration of `{sel}` (development out-of-fold, chosen by lowest Brier):",
        "",
        "| Calibration | PR-AUC | Brier | ECE |",
        "|---|---|---|---|",
    ]
    for m, s in cal["oof_scores"].items():
        out.append(f"| {m}{' (chosen)' if m == cal['chosen'] else ''} | {s['pr_auc']:.3f} | {s['brier']:.4f} | {s['ece']:.3f} |")

    if r.get("ablations"):
        out += [
            "",
            f"Ablations: one component removed from `{sel}`, cross-validated on the first repeat's folds, paired bootstrap against the full model (full model out-of-fold PR-AUC {r['ablations_full_cv_oof_pr_auc']:.3f}).",
            "",
            "| Removed | Out-of-fold metric | Δ vs full (95 % CI), p |",
            "|---|---|---|",
        ]
        for label, ab in r["ablations"].items():
            if "delta_vs_full" in ab:
                dv = ab["delta_vs_full"]
                out.append(
                    f"| {label} | PR-AUC {ab['cv_oof_pr_auc']:.3f} | {dv['delta']:+.3f} ({dv['ci95'][0]:+.3f} to {dv['ci95'][1]:+.3f}), p {p_fmt(dv['p_value'], nb)} |"
                )
            else:
                db, de = ab["delta_brier_vs_full"], ab["delta_ece_vs_full"]
                out.append(
                    f"| {label} | Brier {ab['cv_oof_brier']:.4f} | Brier {db['delta']:+.4f} ({db['ci95'][0]:+.4f} to {db['ci95'][1]:+.4f}), p {p_fmt(db['p_value'], nb)}; ECE {de['delta']:+.3f} ({de['ci95'][0]:+.3f} to {de['ci95'][1]:+.3f}) |"
                )

    sl = r["slices"]
    out += [
        "",
        f"Slices on test, by {sl['by']}:",
        "",
        "| Segment | Units | Failures | PR-AUC (95 % CI) | Recall at threshold (point estimate) | False-alarm rate at threshold (point estimate) |",
        "|---|---|---|---|---|---|",
    ]
    for g, s in sl["segments"].items():
        prc = f"{s['pr_auc']:.3f} ({ci(s['pr_auc_ci95'])}) vs prevalence {s['prevalence']:.3f}" if "pr_auc" in s else "too few failures"
        rec = f"{s['recall_at_threshold']:.2f}" if "recall_at_threshold" in s else "n/a"
        out.append(f"| {g} | {s['n']} | {s['positives']} | {prc} | {rec} | {s['false_alarm_rate_at_threshold']:.3f} |")
    if "recall_by_failure_mode" in sl:
        modes = ", ".join(f"{m} {v['caught']}/{v['total']}" for m, v in sl["recall_by_failure_mode"].items())
        out += [
            "",
            f"Failures caught at the threshold, by failure mode (test): {modes}. Label notes (whole dataset): {sl['label_notes']['failure_without_mode_flag']} failures have no mode flag, {sl['label_notes']['mode_flag_without_failure']} mode flags have no failure.",
        ]

    if "backtest" in r and r["backtest"]["blocks"]:
        bt = r["backtest"]
        out += [
            "",
            f"Forward backtest, descriptive only ({bt['training_window']}; trigger: {bt['trigger_rule']}). The recipe was chosen on the whole "
            "development period, so the earlier blocks overlap model selection; the trigger is logged, not acted on; the CIs are per block "
            "and the columns are not a paired comparison. It cannot show whether trigger-driven retraining helps.",
            "",
            "| Block | Units | Failures | Frozen model PR-AUC (95 % CI) | Retrained model PR-AUC (95 % CI) | Features PSI > 0.25 | Retrain trigger |",
            "|---|---|---|---|---|---|---|",
        ]
        for b in bt["blocks"]:
            out.append(
                f"| {b['label']} | {b['n']} | {b['positives']} | {b['static']['pr_auc']:.3f} ({ci(b['static']['pr_auc_ci95'])}) | {b['expanding']['pr_auc']:.3f} ({ci(b['expanding']['pr_auc_ci95'])}) | {b['share_features_psi_gt_0.25']:.0%} | {'fires' if b['retrain_trigger_fired'] else '-'} |"
            )

    if "explanations" in r:
        feats = ", ".join(f"`{f['feature']}`" for f in r["explanations"]["top_features"][:8])
        out += [
            "",
            f"Largest mean |SHAP| on test ({r['explanations'].get('units', 'log-odds')}, {r['explanations']['model_input_features']} model inputs): {feats}.",
        ]
    if "missingness_dev" in r:
        m = r["missingness_dev"]
        out += [
            "",
            f"Missingness (development): {m['missing_cell_share'] * 100:.1f} % of cells; {m['columns_missing_over_50pct']} columns over 50 % missing (dropped inside each fold), {m['columns_missing_5_50pct']} between 5 and 50 %, {m['columns_constant']} constant.",
        ]
    if r.get("figures"):
        out += ["", " ".join(f"[{Path(f).stem.replace(r['dataset'] + '_', '')}](results/{f})" for f in r["figures"])]
    return "\n".join(out)


def render_errors(r: dict) -> str:
    ex = r["error_examples"]
    unit = r.get("explanations", {}).get("units", "log-odds")
    out = [
        f"Alert threshold {ex['threshold']}. Missed failures (lowest predicted probability first), then false alarms (highest first). Top reasons are the three largest SHAP contributions ({unit} of the uncalibrated model).",
        "",
    ]
    for title, key in (("Missed failures", "missed_failures"), ("False alarms", "false_alarms")):
        rows = ex[key]
        out += [f"**{title}** ({len(rows)} shown)", ""]
        if r["dataset"] == "ai4i":
            out += [
                "| UDI | p | Modes | Type | Air K | Process K | rpm | Torque Nm | Wear min | Top reasons |",
                "|---|---|---|---|---|---|---|---|---|---|",
            ]
            for e in rows:
                i = e["inputs"]
                reasons = "; ".join(f"{t['feature']} {t['contribution']:+.3f}" for t in e["top_reasons"])
                out.append(
                    f"| {e['udi']} | {e['p']:.3f} | {', '.join(e['failure_modes']) or 'none'} | {i['machine_type']} | {i['air_temp_k']:.1f} | {i['process_temp_k']:.1f} | {i['rotational_speed_rpm']:.0f} | {i['torque_nm']:.1f} | {i['tool_wear_min']:.0f} | {reasons} |"
                )
        else:
            out += ["| Row | Timestamp | p | Missing values | Top reasons |", "|---|---|---|---|---|"]
            for e in rows:
                reasons = "; ".join(f"{t['feature']} {t['contribution']:+.3f}" for t in e["top_reasons"])
                out.append(f"| {e['row']} | {e['timestamp']} | {e['p']:.3f} | {e['n_missing']} | {reasons} |")
        out.append("")
    return "\n".join(out).rstrip()


def render_latency(lat: dict) -> str:
    eps = lat["endpoints"]
    total_n, total_f, total_rps = (sum(s[k] for s in eps.values()) for k in ("requests", "failures", "rps"))
    out = [
        f"Measured {lat['measured_utc']} with Locust: one run of {lat['duration_s']} s, {lat['users']} simulated clients, "
        f"one uvicorn worker, on {lat['hardware']}. Each client sends both request types in one mixed scenario (equal task weights), "
        "so the per-type rates are shares of one run and the total is the throughput measured at this single concurrency level. "
        "It is one run, not a load sweep, so it does not show where the worker saturates.",
        "",
        "| Request | Requests | Failures | p50 ms | p95 ms | p99 ms | Requests/s |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, s in eps.items():
        out.append(
            f"| {name} | {s['requests']} | {s['failures']} | {s['p50_ms']:.0f} | {s['p95_ms']:.0f} | {s['p99_ms']:.0f} | {s['rps']:.1f} |"
        )
    out.append(f"| **Total, mixed run** | {total_n} | {total_f} | | | | {total_rps:.1f} |")
    return "\n".join(out)


def pval(p: float, n_boot: int) -> str:
    return f"p ≤ {1 / n_boot:.3f}" if p <= 1 / n_boot else f"p {p:.2f}"


def delta_ci(d: dict | None, n_boot: int, fmt: str = "+.3f") -> str:
    if not d:
        return "not applicable (the selected model is this baseline)"
    lo, hi = d["ci95"]
    return f"{d['delta']:{fmt}} (95 % CI {lo:{fmt}} to {hi:{fmt}}), {pval(d['p_value'], n_boot)}"


def render_key_finding(secom: dict) -> str:
    """The headline decision, as a quoted box at the top of the README."""
    t, rs, sc = secom["test"], secom["random_split_comparison"], secom["ship_criteria"]
    cost = t["cost_vs_trivial"]
    nb = secom["n_bootstrap"]
    verdict = (
        "I would not ship the SECOM yield model" if not sc["ready_to_ship"] else "The SECOM yield model passed every screening criterion"
    )
    return "\n".join(
        [
            f"> **Key finding: {verdict}.** (offline evaluation of a portfolio prototype on real semiconductor data)",
            ">",
            f"> - A *random* split would report test PR-AUC **{rs['pr_auc']:.3f}** ({ci(rs['pr_auc_ci95'])}). The time-ordered hold-out "
            f"(the latest {secom['n_test']} units, all later than the development data) gives **{t['pr_auc']:.3f}** ({ci(t['pr_auc_ci95'])}), "
            f"against a prevalence of {secom['prevalence_test']:.3f}"
            + (
                f" and an expected {secom['random_ranking_null']['expected_pr_auc']:.4f} for a random ranking of the same units "
                f"(one-sided p {secom['random_ranking_null']['p_value_one_sided']:.2f})"
                if "random_ranking_null" in secom
                else ""
            )
            + ". The two test sets hold different units "
            f"({secom['positives_test']} failures in the ordered one), so the gap is split sensitivity, not a controlled effect.",
            f"> - No reliable improvement over the simple baselines. ΔPR-AUC vs the SPC-style heuristic: {delta_ci(sc['vs_heuristic'], nb)}. "
            f"vs logistic regression: {delta_ci(sc['vs_linear'], nb)}.",
            f"> - Expected cost vs the best trivial policy, under assumed costs: {cost['delta_min_per_1000']:+.0f} engineer-minutes per 1000 units "
            f"({cost['ci95'][0]:+.0f} to {cost['ci95'][1]:+.0f}), so no saving is shown.",
            f"> - What changed: a classifier separates development units from test units with AUC "
            f"{secom['drift_dev_vs_test']['adversarial_auc_dev_vs_test']:.3f}, so the inputs shifted between the periods. This evaluation "
            "cannot isolate why performance dropped (shift, a small test set or untuned models).",
            "> - **Evidence that would change this:** a later window where the model beats both baselines with p < 0.05 and "
            "the cost CI lies below zero. Process context (tool, recipe and maintenance logs) would help explain the shift.",
        ]
    )


def sections(results_dir: Path | None = None) -> dict[str, str]:
    results_dir = results_dir or C.RESULTS_DIR
    out = {}
    for d in ("secom", "ai4i"):
        p = results_dir / f"{d}.json"
        if p.exists():
            r = json.loads(p.read_text(encoding="utf-8"))
            out[f"RESULTS:{d}"] = render_main(r)
            out[f"SUMMARY:{d}"] = summary(r)
            out[f"ERRORS:{d}"] = render_errors(r)
    if (results_dir / "secom.json").exists():
        out["KEYFINDING"] = render_key_finding(json.loads((results_dir / "secom.json").read_text(encoding="utf-8")))
    lat = results_dir / "latency.json"
    if lat.exists():
        out["LATENCY"] = render_latency(json.loads(lat.read_text(encoding="utf-8")))
    return out


def apply(text: str, secs: dict[str, str]) -> str:
    for key, body in secs.items():
        start, end = f"<!-- {key}:start -->", f"<!-- {key}:end -->"
        if start in text:
            replacement = f"{start}\n{body}\n{end}"
            i, j = text.index(start), text.index(end, text.index(start)) + len(end)
            text = text[:i] + replacement + text[j:]
    return text


def missing_parts(secs: dict[str, str], targets: list[Path], required: dict[str, list[str]]) -> list[str]:
    """Required documents, markers and their source data that are absent (each makes --check fail)."""
    problems = []
    for path in targets:
        keys = required.get(path.name, [])
        if not path.exists():
            problems.append(f"{path.name}: file missing")
            continue
        text = path.read_text(encoding="utf-8")
        for key in keys:
            if f"<!-- {key}:start -->" not in text or f"<!-- {key}:end -->" not in text:
                problems.append(f"{path.name}: marker {key} missing")
            if key not in secs:
                problems.append(f"{path.name}: no results to render {key}")
    return problems


def main(
    check: bool = False, targets: list[Path] | None = None, results_dir: Path | None = None, required: dict[str, list[str]] | None = None
) -> int:
    secs = sections(results_dir)
    if required is None:
        required = REQUIRED if targets is None else {}
    targets = targets or TARGETS
    problems = missing_parts(secs, targets, required)
    if problems:
        print("report: " + "; ".join(problems))
        return 1
    stale = []
    for path in targets:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        new = apply(text, secs)
        if new != text:
            stale.append(path.name)
            if not check:
                path.write_text(new, encoding="utf-8")
    if check and stale:
        print(f"generated sections out of date in {stale}: run `python -m linerisk.report`")
        return 1
    print("generated sections up to date" if check else f"updated {stale or 'nothing'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(check="--check" in sys.argv))
