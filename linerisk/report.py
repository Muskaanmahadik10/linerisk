"""Render results/*.json as Markdown and write it into README.md and docs/ERROR_ANALYSIS.md between marker
comments, so every number in those sections comes from the experiment output.

    python -m linerisk.report           # rewrite the generated sections
    python -m linerisk.report --check   # exit 1 if any generated section is out of date (used in CI)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from linerisk import config as C

TARGETS = [C.ROOT / "README.md", C.ROOT / "docs" / "ERROR_ANALYSIS.md"]


def ci(v, nd: int = 3) -> str:
    return f"{v[0]:.{nd}f}-{v[1]:.{nd}f}"


def p_fmt(p: float, n_boot: int) -> str:
    return f"< {1 / n_boot:.3f}" if p <= 1 / n_boot else f"{p:.3f}"


def cv_pm(cv: dict, key: str) -> str:
    return f"{cv[f'{key}_mean']:.3f} ± {cv[f'{key}_std']:.3f}"


def cal_words(chosen: str) -> str:
    return "no calibration step" if chosen == "none" else f"{chosen} calibration"


def summary(r: dict) -> str:
    t, s = r["test"], r["ship_criteria"]
    verdict = (
        "**ready to ship** as a screening aid under the pre-registered criteria"
        if s["ready_to_ship"]
        else "**not ready to ship** under the pre-registered criteria"
    )
    failed = [k for k, v in s.items() if k[0].isdigit() and not v]
    why = f" (failed: {', '.join(f'`{k}`' for k in failed)})" if failed else ""
    return (
        f"Selected `{r['selected']}` ({cal_words(r['calibration']['chosen'])}). Test PR-AUC {t['pr_auc']:.3f} (95 % CI {ci(t['pr_auc_ci95'])}) "
        f"against a prevalence of {r['prevalence_test']:.3f}; recall at 5 % false alarms {t['recall_at_fpr']:.3f} ({ci(t['recall_at_fpr_ci95'])}). "
        f"Verdict: {verdict}{why}."
    )


def render_main(r: dict) -> str:
    nb = r["n_bootstrap"]
    sel = r["selected"]
    out = [
        f"**Data.** {r['n_dev']} development rows ({r['positives_dev']} failures) and {r['n_test']} test rows ({r['positives_test']} failures, prevalence {r['prevalence_test']:.3f}); "
        f"split {r['split']}. Test rows duplicating a development row: {r['cross_split_duplicates']['exact']} exact, {list(r['cross_split_duplicates'].values())[1]} after rounding. "
        f"CV: {r['cv']}. CIs: {nb} stratified bootstrap resamples. Generated {r['generated_utc']} from commit `{r['code_commit']}`.",
        "",
        f"**Headline.** {summary(r)}",
        "",
        "Baseline ladder on the test split. Each rung is compared with the rung below by a paired bootstrap on the same test rows.",
        "",
        "| Rung | Configuration | Test PR-AUC (95 % CI) | Test ROC-AUC (95 % CI) | Recall @ 5 % false alarms (95 % CI) | vs rung below: ΔPR-AUC (95 % CI), p |",
        "|---|---|---|---|---|---|",
    ]
    for e in r["ladder"]:
        t = e["test"]
        cmp = (
            ""
            if "vs_rung_below" not in e
            else f"{e['vs_rung_below']['delta']:+.3f} ({e['vs_rung_below']['ci95'][0]:+.3f} to {e['vs_rung_below']['ci95'][1]:+.3f}), p {p_fmt(e['vs_rung_below']['p_value'], nb)}"
        )
        name = f"`{e['config']}`" + (" (selected, calibrated)" if e["config"] == sel else "")
        out.append(
            f"| {e['rung']}. {e['rung_name']} | {name} | {t['pr_auc']:.3f} ({ci(t['pr_auc_ci95'])}) | {t['roc_auc']:.3f} ({ci(t['roc_auc_ci95'])}) | {t['recall_at_fpr']:.3f} ({ci(t['recall_at_fpr_ci95'])}) | {cmp} |"
        )
    for n, ref in r.get("references", {}).items():
        t = r["configs"][n]["test_uncalibrated"]
        out.append(
            f"| reference | `{n}`: {ref['note']} | {t['pr_auc']:.3f} ({ci(t['pr_auc_ci95'])}) | {t['roc_auc']:.3f} ({ci(t['roc_auc_ci95'])}) | {t['recall_at_fpr']:.3f} ({ci(t['recall_at_fpr_ci95'])}) | vs selected: {ref['delta']:+.3f} ({ref['ci95'][0]:+.3f} to {ref['ci95'][1]:+.3f}), p {p_fmt(ref['p_value'], nb)} |"
        )
    out += [
        "",
        f"All configurations, cross-validated on development (mean ± std over {r['configs'][sel]['cv']['n_folds']} folds). The paired column compares each with the selected model on the same out-of-fold rows; test columns are uncalibrated fits shown for transparency and were not used for any choice.",
        "",
        "| Configuration | Rung | CV PR-AUC | CV ROC-AUC | CV recall @ 5 % FA | ΔPR-AUC vs selected (95 % CI), p | Test PR-AUC (95 % CI) |",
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
        f"| Recall @ 5 % false alarms | {t['recall_at_fpr']:.3f} ({ci(t['recall_at_fpr_ci95'])}); across seeds {seeds['recall_at_fpr']['mean']:.3f} ± {seeds['recall_at_fpr']['std']:.3f} |",
        f"| Brier score | {t['brier']:.4f} ({ci(t['brier_ci95'], 4)}) |",
        f"| Expected calibration error | {t['ece']:.3f} ({ci(t['ece_ci95'])}) |",
        f"| At the alert threshold | {a['tp']} of {a['tp'] + a['fn']} failures flagged, {a['fp']} false alarms (false-alarm rate {a['false_alarm_rate']:.3f}) |",
        f"| Expected cost, minutes per 1000 units (miss {costs['missed_failure']:g}, false alarm {costs['false_alarm']:g}) | model {a['cost_min_per_1000']:.0f}; never alarm {a['cost_never_alarm_min_per_1000']:.0f}; always alarm {a['cost_always_alarm_min_per_1000']:.0f} |",
        f"| Cost minus the better trivial policy | {cvt['delta_min_per_1000']:+.0f} ({cvt['ci95'][0]:+.0f} to {cvt['ci95'][1]:+.0f}) |",
        f"| Same recipe on a *random* split of the same size | PR-AUC {rs['pr_auc']:.3f} ({ci(rs['pr_auc_ci95'])}), recall @ 5 % FA {rs['recall_at_fpr']:.3f} ({ci(rs['recall_at_fpr_ci95'])}) |",
        f"| Drift, development vs test | {d['features_large_shift']} of {d['features_checked']} features with PSI > 0.25; adversarial AUC {d['adversarial_auc_dev_vs_test']:.3f}; model-score PSI {d['score_psi_dev_oof_vs_test']:.3f} |",
        "",
        "Pre-registered ship criteria ([docs/PROBLEM.md](docs/PROBLEM.md)):",
        "",
        "| Criterion | Met |",
        "|---|---|",
    ]
    for k, v in r["ship_criteria"].items():
        if k[0].isdigit():
            out.append(f"| `{k}` | {'yes' if v else 'no'} |")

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
        "| Segment | Units | Failures | PR-AUC (95 % CI) | Recall at threshold | False-alarm rate at threshold |",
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
            f"Forward backtest ({bt['training_window']}; trigger: {bt['trigger_rule']}):",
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
    out = [
        f"Measured {lat['measured_utc']} with Locust ({lat['users']} concurrent users, {lat['duration_s']} s, one uvicorn worker) on {lat['hardware']}.",
        "",
        "| Request | Requests | Failures | p50 ms | p95 ms | p99 ms | Requests/s |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, s in lat["endpoints"].items():
        out.append(
            f"| {name} | {s['requests']} | {s['failures']} | {s['p50_ms']:.0f} | {s['p95_ms']:.0f} | {s['p99_ms']:.0f} | {s['rps']:.1f} |"
        )
    return "\n".join(out)


def pval(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p {p:.2f}"


def delta_ci(d: dict | None, fmt: str = "+.3f") -> str:
    if not d:
        return "not applicable (the selected model is this baseline)"
    lo, hi = d["ci95"]
    return f"{d['delta']:{fmt}} (95 % CI {lo:{fmt}} to {hi:{fmt}}), {pval(d['p_value'])}"


def render_key_finding(secom: dict) -> str:
    """The headline decision, as a quoted box at the top of the README."""
    t, rs, sc = secom["test"], secom["random_split_comparison"], secom["ship_criteria"]
    cost = t["cost_vs_trivial"]
    verdict = (
        "I decided not to ship the SECOM yield model" if not sc["ready_to_ship"] else "The SECOM yield model passed every ship criterion"
    )
    return "\n".join(
        [
            f"> **Key finding: {verdict}.** (real semiconductor data)",
            ">",
            f"> - A *random* split would report test PR-AUC **{rs['pr_auc']:.3f}** ({ci(rs['pr_auc_ci95'])}). The time-ordered hold-out "
            f"(the latest {secom['n_test']} units, which is what a deployed model sees) gives **{t['pr_auc']:.3f}** ({ci(t['pr_auc_ci95'])}), "
            f"against a prevalence of {secom['prevalence_test']:.3f}.",
            f"> - It does not reliably beat the simple baselines. ΔPR-AUC vs the SPC-style heuristic: {delta_ci(sc['vs_heuristic'])}. "
            f"vs logistic regression: {delta_ci(sc['vs_linear'])}.",
            f"> - Expected cost vs the best trivial policy: {cost['delta_min_per_1000']:+.0f} engineer-minutes per 1000 units "
            f"({cost['ci95'][0]:+.0f} to {cost['ci95'][1]:+.0f}), so no saving is shown.",
            f"> - Why: the process drifted. A classifier separates development units from test units with AUC "
            f"{secom['drift_dev_vs_test']['adversarial_auc_dev_vs_test']:.3f}.",
            "> - **Evidence that would change this:** a later window where the model beats both baselines with p < 0.05 and "
            "the cost CI lies below zero. Process context (tool, recipe and maintenance logs) to model the drift would also help.",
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


def main(check: bool = False, targets: list[Path] | None = None, results_dir: Path | None = None) -> int:
    secs = sections(results_dir)
    stale = []
    for path in targets or TARGETS:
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
