"""The experiment. Everything a README number depends on is computed here and written to results/<dataset>.json.

    python -m linerisk.experiment            # both datasets
    python -m linerisk.experiment secom

Order of operations (the test split is used only in step 6 onwards, after every choice is fixed):
 1. Load (schema-validated), ordered split, remove test rows duplicating development rows, leakage check.
 2. Cache the CV folds once: repeated stratified K-fold on the development split.
 3. Cross-validate every configuration, ladder rungs included -> per-fold mean +/- std, out-of-fold predictions.
 4. Select the model with the highest mean CV PR-AUC among rungs 3-4; paired bootstrap against every other config.
 5. Calibration study (none / sigmoid / isotonic, chosen by OOF Brier) and the cost-optimal alert threshold.
 6. Score once on the test split: bootstrap CIs, paired tests up the ladder, 5 model seeds, cost vs trivial policies.
 7. Ablations (one component removed, CV, paired bootstrap), slices, error examples, SHAP.
 8. Drift (dev vs test) and a forward backtest over time blocks: frozen vs retrained model, retraining trigger.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
import warnings
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

from linerisk import config as C
from linerisk.config import COSTS, CV_FOLDS, CV_REPEATS, FALSE_ALARM_RATE, FEATURE_SHIFT_TRIGGER, MODEL_SEEDS, N_BOOT, SEED
from linerisk.data import AI4I_FAILURE_MODES, REJECTED_FEATURES, SOURCES, cross_split_duplicates, load_ai4i, load_secom, sha256
from linerisk.drift import DriftReference, adversarial_auc, score_psi
from linerisk.explain import base_pipeline, contributions, top_reasons, transform
from linerisk.explain import units as explain_units
from linerisk.features import missingness_summary
from linerisk.metrics import (
    boot_indices,
    bootstrap_ci,
    confusion_at,
    cost_curve,
    cost_threshold,
    cost_vs_trivial,
    expected_calibration_error,
    paired_bootstrap,
    paired_cost,
    pr_auc,
    random_ranking_null,
    recall_at_fpr,
    score,
    scored_with_ci,
)
from linerisk.pipelines import CONFIGS, ablations, get_config, make_estimator, split

warnings.filterwarnings("ignore", message=".*X does not have valid feature names.*")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

LOADERS = {"secom": load_secom, "ai4i": load_ai4i}
CALIBRATION_METHODS = ["none", "sigmoid", "isotonic"]
BLOCKS = {"secom": 6, "ai4i": 5}  # time blocks for the forward backtest
RUNG_NAMES = {1: "dummy", 2: "domain heuristic", 3: "linear model", 4: "gradient boosting / trees"}


# ---------------------------------------------------------------- helpers


def rnd(obj, nd: int = 4):
    if isinstance(obj, float):
        return round(obj, nd)
    if isinstance(obj, dict):
        return {k: rnd(v, nd) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rnd(v, nd) for v in obj]
    return obj


def cv_splits(y: pd.Series, folds: int, repeats: int) -> list[tuple[np.ndarray, np.ndarray]]:
    return list(RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=SEED).split(np.zeros(len(y)), y))


def oof_predictions(make, X: pd.DataFrame, y: pd.Series, splits, folds: int) -> np.ndarray:
    """Out-of-fold probabilities, shape (repeats, n). Every model (and its cleaning) is fitted on training folds only."""
    out = np.full((len(splits) // folds, len(y)), np.nan)
    for i, (tr, va) in enumerate(splits):
        est = make()
        est.fit(X.iloc[tr], y.iloc[tr])
        out[i // folds, va] = est.predict_proba(X.iloc[va])[:, 1]
    return out


def fold_summary(y: pd.Series, oof: np.ndarray, splits, folds: int) -> dict:
    """Mean and std over all folds x repeats (each fold scored on its own validation rows)."""
    yv = y.to_numpy()
    per = []
    for i, (_, va) in enumerate(splits):
        p = oof[i // folds, va]
        per.append(
            {
                "pr_auc": pr_auc(yv[va], p),
                "roc_auc": score(yv[va], p)["roc_auc"],
                "recall_at_fpr": recall_at_fpr(yv[va], p, FALSE_ALARM_RATE),
            }
        )
    out: dict = {"n_folds": len(per)}
    for k in per[0]:
        vals = [m[k] for m in per]
        out[f"{k}_mean"], out[f"{k}_std"] = float(np.mean(vals)), float(np.std(vals, ddof=1))
    return out


class Tracker:
    """MLflow logging; a no-op when mlflow is not installed (the serving image)."""

    def __init__(self, experiment: str):
        try:
            import mlflow
        except ImportError:
            self.mlflow = None
            return
        self.mlflow = mlflow
        mlflow.set_tracking_uri(C.MLFLOW_TRACKING_URI)
        mlflow.set_experiment(experiment)

    @contextmanager
    def run(self, name: str, tags: dict | None = None):
        if self.mlflow is None:
            yield None
            return
        with self.mlflow.start_run(run_name=name, tags=tags or {}) as r:
            yield r

    def log(self, params: dict | None = None, metrics: dict | None = None, artifacts: list | None = None):
        if self.mlflow is None:
            return
        if params:
            self.mlflow.log_params({k: str(v)[:500] for k, v in params.items()})
        if metrics:
            self.mlflow.log_metrics({k: float(v) for k, v in metrics.items() if isinstance(v, int | float)})
        for a in artifacts or []:
            if Path(a).exists():
                self.mlflow.log_artifact(str(a))


# Files the pipeline itself writes; changes to them do not make the *code* dirty.
GENERATED_PATHS = ("results", "README.md", "docs/ERROR_ANALYSIS.md")


def git_commit() -> str:
    """Short commit of the code, with "-dirty" if any tracked file other than the generated outputs has changed."""
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True, cwd=C.ROOT)
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", ".", *[f":(exclude){g}" for g in GENERATED_PATHS]],
            capture_output=True,
            text=True,
            check=True,
            cwd=C.ROOT,
        )
        return head.stdout.strip() + ("-dirty" if status.stdout.strip() else "")
    except Exception:  # noqa: BLE001
        return "unknown"


# ---------------------------------------------------------------- the experiment


def run(
    dataset: str,
    folds: int = CV_FOLDS,
    repeats: int = CV_REPEATS,
    seeds: list[int] | None = None,
    n_boot: int = N_BOOT,
    configs: list[str] | None = None,
    do_ablations: bool = True,
    do_backtest: bool = True,
    figures: bool = True,
    out_dir: Path | None = None,
) -> dict:
    t0 = time.time()
    out_dir = out_dir or C.RESULTS_DIR
    fig_dir = out_dir / "figures"
    seeds = seeds or MODEL_SEEDS
    costs = COSTS[dataset]
    ds = LOADERS[dataset]()
    X, y = ds.X, ds.y

    # 1. split, dedup, leakage check
    leaked = set(REJECTED_FEATURES[dataset]) & set(X.columns)
    if leaked:
        raise RuntimeError(f"rejected (leaky) columns among inputs: {leaked}")
    dev, test, split_desc = split(dataset, y)
    dups = cross_split_duplicates(X.iloc[dev], X.iloc[test])
    if dups["exact"]:
        dev_keys = set(pd.util.hash_pandas_object(X.iloc[dev].astype(str), index=False))
        test = test[~pd.util.hash_pandas_object(X.iloc[test].astype(str), index=False).isin(dev_keys).to_numpy()]
    Xd, yd, Xt, yt = X.iloc[dev], y.iloc[dev], X.iloc[test], y.iloc[test]
    pos_weight = float((yd == 0).sum() / max((yd == 1).sum(), 1))
    tracker = Tracker(f"linerisk-{dataset}")
    res: dict = {
        "dataset": dataset,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "code_commit": git_commit(),
        "python": platform.python_version(),
        "seeds": {"split_and_folds": SEED, "model_seeds": seeds, "bootstrap": SEED},
        "split": split_desc,
        "cv": f"{repeats}x repeated stratified {folds}-fold on the development split ({folds * repeats} folds)",
        "n_bootstrap": n_boot,
        "n_dev": len(dev),
        "n_test": len(test),
        "positives_dev": int(yd.sum()),
        "positives_test": int(yt.sum()),
        "prevalence_dev": float(yd.mean()),
        "prevalence_test": float(yt.mean()),
        "costs_minutes": costs,
        "false_alarm_rate_for_recall": FALSE_ALARM_RATE,
        "cross_split_duplicates": dups,
        "rejected_features": REJECTED_FEATURES[dataset],
    }
    if dataset == "secom":
        ts = ds.meta["timestamp"]
        res["missingness_dev"] = missingness_summary(Xd)
        res["dev_period"] = [str(ts.iloc[dev[0]]), str(ts.iloc[dev[-1]])]
        res["test_period"] = [str(ts.iloc[test[0]]), str(ts.iloc[test[-1]])]

    # 2-3. cross-validate every configuration on cached folds
    splits = cv_splits(yd, folds, repeats)
    names = configs or [c.name for c in CONFIGS[dataset]]
    oofs: dict[str, np.ndarray] = {}
    res["configs"] = {}
    for name in names:
        cfg = get_config(dataset, name)
        t = time.time()
        oofs[name] = oof_predictions(lambda: make_estimator(dataset, name, pos_weight), Xd, yd, splits, folds)
        cv = fold_summary(yd, oofs[name], splits, folds)
        cv["fit_seconds"] = round(time.time() - t, 1)
        res["configs"][name] = {"description": cfg.description, "rung": cfg.rung, "cv": cv}
        with tracker.run(name, {"dataset": dataset, "stage": "cv"}):
            tracker.log(params=cfg.as_params() | {"folds": folds, "repeats": repeats}, metrics={f"cv_{k}": v for k, v in cv.items()})
        print(f"[{dataset}] {name:20s} CV PR-AUC {cv['pr_auc_mean']:.3f} +/- {cv['pr_auc_std']:.3f}  ({cv['fit_seconds']} s)", flush=True)

    # 4. selection (fixed rule) and paired CV comparisons on the first repeat's OOF predictions
    candidates = [n for n in names if get_config(dataset, n).rung >= 3]
    best = max(candidates, key=lambda n: res["configs"][n]["cv"]["pr_auc_mean"])
    linear = max((n for n in names if get_config(dataset, n).rung == 3), key=lambda n: res["configs"][n]["cv"]["pr_auc_mean"], default=None)
    res["selected"], res["best_linear"] = best, linear
    res["selection_rule"] = "highest mean cross-validated PR-AUC among linear and tree models (rungs 3-4)"
    idx_dev = boot_indices(yd, n_boot, SEED)
    for name in names:
        res["configs"][name]["cv_paired_vs_selected"] = (
            paired_bootstrap(yd, oofs[best][0], oofs[name][0], pr_auc, idx_dev) if name != best else None
        )

    # 5. calibration study (calibration fitted inside each training fold of the first repeat) and threshold
    first = splits[:folds]
    cal_oof = {"none": oofs[best][0]}
    for method in ("sigmoid", "isotonic"):
        cal_oof[method] = oof_predictions(lambda: make_estimator(dataset, best, pos_weight, method), Xd, yd, first, folds)[0]
    cal_scores = {m: score(yd, p, FALSE_ALARM_RATE) for m, p in cal_oof.items()}
    calibration = min(CALIBRATION_METHODS, key=lambda m: cal_scores[m]["brier"])
    res["calibration"] = {"oof_scores": cal_scores, "chosen": calibration, "rule": "lowest out-of-fold Brier score"}
    p_oof = cal_oof[calibration]
    thr = cost_threshold(yd, p_oof, costs)
    res["threshold"] = {
        "value": thr,
        "rule": f"minimise {costs['missed_failure']:g} min x missed failures + {costs['false_alarm']:g} min x false alarms on development OOF predictions",
        "dev_oof": confusion_at(yd, p_oof, thr, costs),
    }

    # 6. test split, touched from here on only
    idx_test = boot_indices(yt, n_boot, SEED + 1)
    test_p: dict[str, np.ndarray] = {}
    for name in names:
        est = make_estimator(dataset, name, pos_weight).fit(Xd, yd)
        p = est.predict_proba(Xt)[:, 1]
        test_p[name] = p
        t_name = cost_threshold(yd, oofs[name][0], costs)  # each config's own cost threshold, from its own OOF
        res["configs"][name]["test_uncalibrated"] = scored_with_ci(yt, p, idx_test, FALSE_ALARM_RATE) | {
            "at_own_threshold": confusion_at(yt, p, t_name, costs),
            "cost_vs_trivial": cost_vs_trivial(yt, p, t_name, costs, idx_test),
        }

    seed_p = {}
    for s in seeds:
        seed_p[s] = make_estimator(dataset, best, pos_weight, calibration, seed=s).fit(Xd, yd).predict_proba(Xt)[:, 1]
    final_est = make_estimator(dataset, best, pos_weight, calibration, seed=seeds[0]).fit(Xd, yd)
    p_test = final_est.predict_proba(Xt)[:, 1]
    assert np.allclose(p_test, seed_p[seeds[0]])
    per_seed = [score(yt, p, FALSE_ALARM_RATE) for p in seed_p.values()]
    res["test"] = scored_with_ci(yt, p_test, idx_test, FALSE_ALARM_RATE) | {
        "model_seed": seeds[0],
        "across_seeds": {
            k: {
                "mean": float(np.mean([m[k] for m in per_seed])),
                "std": float(np.std([m[k] for m in per_seed], ddof=1)) if len(per_seed) > 1 else 0.0,
            }
            for k in per_seed[0]
        },
        "n_seeds": len(seeds),
        "at_threshold": confusion_at(yt, p_test, thr, costs),
        "cost_vs_trivial": cost_vs_trivial(yt, p_test, thr, costs, idx_test),
    }

    # The ladder: best config of each rung (by CV), each compared with the rung below on test (paired bootstrap).
    ladder: list[dict] = []
    preds: list[np.ndarray] = []
    for rung in (1, 2, 3, 4):
        in_rung = [n for n in names if get_config(dataset, n).rung == rung]
        if not in_rung:
            continue
        rep = best if get_config(dataset, best).rung == rung else max(in_rung, key=lambda n: res["configs"][n]["cv"]["pr_auc_mean"])
        p_rep = p_test if rep == best else test_p[rep]
        entry = {
            "rung": rung,
            "rung_name": RUNG_NAMES[rung],
            "config": rep,
            "calibrated": rep == best and calibration != "none",
            "test": scored_with_ci(yt, p_rep, idx_test, FALSE_ALARM_RATE),
        }
        if ladder:
            entry["vs_rung_below"] = {"below": ladder[-1]["config"]} | paired_bootstrap(yt, p_rep, preds[-1], pr_auc, idx_test)
        ladder.append(entry)
        preds.append(p_rep)
    res["ladder"] = ladder
    refs = [n for n in names if get_config(dataset, n).rung == 0]
    thr_sel = res["threshold"]["value"]
    res["references"] = {
        n: paired_bootstrap(yt, test_p[n], p_test, pr_auc, idx_test)
        | {
            "note": get_config(dataset, n).description,
            # expected cost of the selected model at its threshold minus the reference at its own development-chosen
            # threshold (negative = the model is cheaper); a rank-metric win need not be a cost win
            "cost_selected_minus_reference": paired_cost(
                yt,
                p_test >= thr_sel,
                test_p[n] >= res["configs"][n]["test_uncalibrated"]["at_own_threshold"]["threshold"],
                costs,
                idx_test,
            ),
        }
        for n in refs
    }

    # Ship criteria from docs/PROBLEM.md, evaluated mechanically.
    heuristic = next((n for n in names if get_config(dataset, n).rung == 2), None)
    vs_h = paired_bootstrap(yt, p_test, test_p[heuristic], pr_auc, idx_test) if heuristic else None
    vs_l = paired_bootstrap(yt, p_test, test_p[linear], pr_auc, idx_test) if linear and linear != best else None
    crit = {
        "1_pr_auc_ci_above_prevalence": bool(res["test"]["pr_auc_ci95"][0] > res["prevalence_test"]),
        "2_beats_heuristic_p_lt_0.05": bool(vs_h and vs_h["delta"] > 0 and vs_h["p_value"] < 0.05),
        "2_beats_linear_p_lt_0.05": bool(vs_l is None or (vs_l["delta"] > 0 and vs_l["p_value"] < 0.05)),
        "3_cost_ci_below_trivial": bool(res["test"]["cost_vs_trivial"]["ci95"][1] < 0),
        "4_ece_below_0.05": bool(res["test"]["ece"] < 0.05),
    }
    res["ship_criteria"] = crit | {"ready_to_ship": all(crit.values()), "vs_heuristic": vs_h, "vs_linear": vs_l}
    # criterion 1 compares with a constant score; this is the finite-sample comparison with a random ranking
    res["random_ranking_null"] = random_ranking_null(yt, res["test"]["pr_auc"], seed=SEED)
    print(f"[{dataset}] selected {best}+{calibration}: test PR-AUC {res['test']['pr_auc']:.3f} {res['test']['pr_auc_ci95']}", flush=True)

    # 7a. ablations: one component removed from the selected config, CV on the first repeat, paired vs the full model
    res["ablations"] = {}
    if do_ablations:
        full = oofs[best][0]
        res["ablations_full_cv_oof_pr_auc"] = pr_auc(yd.to_numpy(), full)
        for label, cfg in ablations(dataset, get_config(dataset, best)).items():
            p = oof_predictions(lambda: make_estimator(dataset, cfg, pos_weight), Xd, yd, first, folds)[0]
            res["ablations"][label] = {
                "cv_oof_pr_auc": pr_auc(yd.to_numpy(), p),
                "delta_vs_full": paired_bootstrap(yd, p, full, pr_auc, idx_dev),
            }
        if calibration != "none":
            res["ablations"]["- calibration"] = {
                "cv_oof_brier": cal_scores["none"]["brier"],
                "delta_brier_vs_full": paired_bootstrap(
                    yd, cal_oof["none"], p_oof, lambda a, b: float(np.mean((np.clip(b, 0, 1) - a) ** 2)), idx_dev
                ),
                "delta_ece_vs_full": paired_bootstrap(yd, cal_oof["none"], p_oof, expected_calibration_error, idx_dev),
            }

    # 7b-d. slices, error examples, explanations
    res["slices"] = slices(dataset, ds, Xd, Xt, yt, p_test, thr, n_boot)
    res["error_examples"] = error_examples(dataset, ds, test, Xt, yt, p_test, thr, final_est)
    contrib = contributions(final_est, Xt)
    if contrib is not None:
        mean_abs = contrib.abs().mean().sort_values(ascending=False)
        res["explanations"] = {
            "method": "TreeSHAP (LightGBM pred_contrib or shap.TreeExplainer) or coefficient x standardised value; uncalibrated model; mean |value| on the test split",
            "units": explain_units(final_est),
            "model_input_features": int(transform(base_pipeline(final_est), Xt.head(2)).shape[1]),
            "top_features": [{"feature": k, "mean_abs_contribution": float(v)} for k, v in mean_abs.head(15).items()],
        }

    # 8. drift and forward backtest
    ref = DriftReference.fit(Xd)
    drift = ref.report(Xt, top=10)
    drift["adversarial_auc_dev_vs_test"] = adversarial_auc(Xd, Xt, seed=SEED)
    drift["score_psi_dev_oof_vs_test"] = score_psi(p_oof, p_test)
    res["drift_dev_vs_test"] = drift
    if do_backtest:
        res["backtest"] = backtest(dataset, ds, best, pos_weight, n_boot)

    # Random split of the same size, same recipe: how much ignoring time order would flatter the result.
    r_dev, r_test = train_test_split(np.arange(len(y)), test_size=len(test) / len(y), stratify=y, random_state=SEED)
    r_p = make_estimator(dataset, best, pos_weight, calibration).fit(X.iloc[r_dev], y.iloc[r_dev]).predict_proba(X.iloc[r_test])[:, 1]
    res["random_split_comparison"] = scored_with_ci(
        y.iloc[r_test], r_p, boot_indices(y.iloc[r_test], n_boot, SEED + 2), FALSE_ALARM_RATE
    ) | {
        "positives_test": int(y.iloc[r_test].sum()),
        "note": "same config and calibration, random stratified split of the same size instead of the ordered split; not used for any choice",
    }

    # Outputs: per-row test predictions (for the training/serving parity test), figures, MLflow.
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"row": test, "y": yt.to_numpy(), "p": p_test, "alarm": p_test >= thr}).to_csv(
        out_dir / f"{dataset}_test_predictions.csv", index=False
    )
    if figures:
        res["figures"] = make_figures(
            dataset,
            res,
            fig_dir,
            yd,
            yt,
            cal_oof,
            calibration,
            p_oof,
            p_test,
            test_p,
            heuristic,
            linear,
            best,
            thr,
            costs,
            contrib,
            final_est,
            Xd,
            Xt,
            ref,
        )
    res["data_sha256"] = {f: sha256(C.DATA_DIR / f) for f in SOURCES[dataset]["files"] if (C.DATA_DIR / f).exists()}
    res["runtime_seconds"] = round(time.time() - t0, 1)
    with tracker.run(f"{best}+{calibration}", {"dataset": dataset, "stage": "final"}):
        tracker.log(
            params={"config": best, "calibration": calibration, "threshold": thr, "split": split_desc, "seeds": seeds},
            metrics={f"test_{k}": v for k, v in res["test"].items() if isinstance(v, float)} | {"threshold": thr},
            artifacts=[out_dir / f for f in res.get("figures", [])],
        )
    return rnd(res)


def slices(dataset, ds, Xd, Xt, yt, p_test, thr, n_boot) -> dict:
    """Per-segment metrics on test. AI4I: machine type. SECOM: how many measurements the unit is missing (terciles
    with cut points from the development split)."""
    if dataset == "ai4i":
        groups = Xt["machine_type"].astype(str).to_numpy()
        order = sorted(set(groups))
        title = "machine type"
    else:
        miss_d, miss_t = Xd.isna().sum(axis=1), Xt.isna().sum(axis=1)
        q1, q2 = np.quantile(miss_d, [1 / 3, 2 / 3])
        order = [f"<= {q1:.0f} missing", f"{np.floor(q1) + 1:.0f}-{q2:.0f} missing", f"> {q2:.0f} missing"]
        groups = np.where(miss_t <= q1, order[0], np.where(miss_t <= q2, order[1], order[2]))
        title = "number of missing measurements per unit (tercile cut points from development)"
    out: dict = {"by": title, "segments": {}}
    yv = yt.to_numpy()
    for g in [g for g in order if g in set(groups)]:
        m = groups == g
        seg: dict = {"n": int(m.sum()), "positives": int(yv[m].sum()), "prevalence": float(yv[m].mean())}
        if 2 <= seg["positives"] < seg["n"]:
            seg["pr_auc"] = pr_auc(yv[m], p_test[m])
            seg["pr_auc_ci95"] = bootstrap_ci(yv[m], p_test[m], pr_auc, boot_indices(yv[m], n_boot, SEED + 3))
        if seg["positives"]:
            seg["recall_at_threshold"] = float(((p_test[m] >= thr) & (yv[m] == 1)).sum() / yv[m].sum())
        seg["false_alarm_rate_at_threshold"] = float(((p_test[m] >= thr) & (yv[m] == 0)).sum() / max((yv[m] == 0).sum(), 1))
        out["segments"][str(g)] = seg
    if dataset == "ai4i":  # which failure modes are caught at the threshold
        modes = ds.meta.loc[Xt.index]
        alarm = p_test >= thr
        out["recall_by_failure_mode"] = {
            m: {"caught": int((alarm & (modes[m].to_numpy() == 1)).sum()), "total": int(modes[m].sum())} for m in AI4I_FAILURE_MODES
        }
        out["label_notes"] = {
            "failure_without_mode_flag": int(((ds.meta[AI4I_FAILURE_MODES].sum(axis=1) == 0) & (ds.y == 1)).sum()),
            "mode_flag_without_failure": int(((ds.meta[AI4I_FAILURE_MODES].sum(axis=1) > 0) & (ds.y == 0)).sum()),
        }
    return out


def error_examples(dataset, ds, test_rows, Xt, yt, p_test, thr, est, k: int = 10) -> dict:
    yv = yt.to_numpy()
    fn = [int(i) for i in np.argsort(p_test, kind="stable") if yv[i] == 1 and p_test[i] < thr][:k]
    fp = [int(i) for i in np.argsort(-p_test, kind="stable") if yv[i] == 0 and p_test[i] >= thr][:k]
    rows = sorted(set(fn) | set(fp))
    reasons = dict(zip(rows, top_reasons(est, Xt.iloc[rows], 3), strict=True)) if rows else {}

    def describe(i: int) -> dict:
        r = int(test_rows[i])
        d: dict = {"row": r, "p": float(p_test[i]), "top_reasons": reasons.get(i, [])}
        if dataset == "ai4i":
            d["inputs"] = {c: (v if isinstance(v, str) else float(v)) for c, v in ds.X.iloc[r].items()}
            d["udi"] = int(ds.meta["UDI"].iloc[r])
            d["failure_modes"] = [m for m in AI4I_FAILURE_MODES if ds.meta[m].iloc[r] == 1]
        else:
            d["timestamp"] = str(ds.meta["timestamp"].iloc[r])
            d["n_missing"] = int(ds.X.iloc[r].isna().sum())
        return d

    return {"threshold": thr, "missed_failures": [describe(i) for i in fn], "false_alarms": [describe(i) for i in fp]}


def backtest(dataset, ds, best, pos_weight, n_boot) -> dict:
    """Forward in time over equal blocks of the ordered data. 'static': trained once on the first two blocks.
    'expanding': retrained on every block before the one scored. Uncalibrated selected config (PR-AUC depends only on
    the ranking). Trigger: share of features with PSI > 0.25 against the static training window."""
    X, y = ds.X, ds.y
    edges = np.linspace(0, len(y), BLOCKS[dataset] + 1).astype(int)
    blocks = [np.arange(edges[i], edges[i + 1]) for i in range(BLOCKS[dataset])]
    train0 = np.concatenate(blocks[:2])
    static = make_estimator(dataset, best, pos_weight).fit(X.iloc[train0], y.iloc[train0])
    ref = DriftReference.fit(X.iloc[train0])
    out = []
    for k in range(2, len(blocks)):
        b = blocks[k]
        yb = y.iloc[b].to_numpy()
        if yb.sum() < 2:
            continue
        idx = boot_indices(yb, n_boot, SEED + 10 + k)
        prev = np.concatenate(blocks[:k])
        expanding = make_estimator(dataset, best, pos_weight).fit(X.iloc[prev], y.iloc[prev]) if k > 2 else static
        entry: dict = {"block": k, "rows": [int(b[0]), int(b[-1])], "n": len(b), "positives": int(yb.sum()), "prevalence": float(yb.mean())}
        if dataset == "secom":
            ts = ds.meta["timestamp"]
            entry["label"] = f"{ts.iloc[b[0]]:%d %b}-{ts.iloc[b[-1]]:%d %b}"
        else:
            entry["label"] = f"UDI {int(ds.meta['UDI'].iloc[b[0]])}-{int(ds.meta['UDI'].iloc[b[-1]])}"
        for name, est in (("static", static), ("expanding", expanding)):
            p = est.predict_proba(X.iloc[b])[:, 1]
            entry[name] = {"pr_auc": pr_auc(yb, p), "pr_auc_ci95": bootstrap_ci(yb, p, pr_auc, idx)}
        psi = ref.psi(X.iloc[b])
        entry["share_features_psi_gt_0.25"] = float((psi > 0.25).mean())
        entry["retrain_trigger_fired"] = bool(entry["share_features_psi_gt_0.25"] > FEATURE_SHIFT_TRIGGER)
        out.append(entry)
    return {
        "blocks": out,
        "training_window": f"blocks 0-1 (rows 0-{int(train0[-1])})",
        "trigger_rule": f"retrain when more than {FEATURE_SHIFT_TRIGGER:.0%} of input features have PSI > 0.25 against the training window",
    }


def make_figures(
    dataset,
    res,
    fd,
    yd,
    yt,
    cal_oof,
    calibration,
    p_oof,
    p_test,
    test_p,
    heuristic,
    linear,
    best,
    thr,
    costs,
    contrib,
    final_est,
    Xd,
    Xt,
    ref,
):
    from linerisk import plots

    D = dataset.upper()
    curves = {f"{best} (selected, {'no calibration step' if calibration == 'none' else calibration + ' calibration'})": p_test}
    if linear and linear != best:
        curves[f"{linear} (linear)"] = test_p[linear]
    if heuristic:
        curves[f"{heuristic} (heuristic)"] = test_p[heuristic]
    plots.pr_curves(yt.to_numpy(), curves, fd / f"{dataset}_pr_test.png", f"{D}: precision-recall on the test split")
    shown = calibration if calibration != "none" else "sigmoid"
    plots.reliability(
        yd.to_numpy(),
        {"uncalibrated": cal_oof["none"], shown: cal_oof[shown]},
        fd / f"{dataset}_calibration_oof.png",
        f"{D}: calibration of {best} (dev OOF)",
    )
    th, cost = cost_curve(yd.to_numpy(), p_oof, costs)
    plots.cost_vs_threshold(th, cost, thr, fd / f"{dataset}_cost_threshold.png", f"{D}: alert cost vs threshold (dev OOF)")
    if contrib is not None:
        plots.shap_beeswarm(
            contrib, transform(base_pipeline(final_est), Xt), fd / f"{dataset}_shap_test.png", f"{D}: what drives the selected model (test)"
        )
    psi = ref.psi(Xt).head(15)
    plots.hbar(
        {k: float(v) for k, v in psi.items()},
        fd / f"{dataset}_drift_psi.png",
        f"{D}: largest feature shifts, dev vs test",
        "population stability index (PSI)",
        {"0.25": 0.25},
    )
    if "backtest" in res and res["backtest"]["blocks"]:
        plots.decay(res["backtest"]["blocks"], fd / f"{dataset}_decay.png", f"{D}: PR-AUC over time, frozen vs retrained")
    if dataset == "secom":
        plots.missingness_hist(Xd.isna().mean().to_numpy(), fd / "secom_missingness.png", "SECOM: missing values per sensor column (dev)")
    return sorted(f"{fd.name}/{p.name}" for p in fd.glob(f"{dataset}_*.png"))


def save(dataset: str, results: dict, out_dir: Path | None = None) -> Path:
    out_dir = out_dir or C.RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{dataset}.json"
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    for d in sys.argv[1:] or ["secom", "ai4i"]:
        print(f"wrote {save(d, run(d))}")
