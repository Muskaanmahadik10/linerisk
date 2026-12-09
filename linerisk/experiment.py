"""The experiment: compare configurations with cross-validation on the development split, pick one by CV PR-AUC,
calibrate it, choose a cost-based alert threshold on out-of-fold predictions, then score it once on the held-out
test split. Writes reports/results.json and figures; logs every configuration to MLflow.

    python -m linerisk.experiment            # both datasets
    python -m linerisk.experiment secom

Splits
- SECOM has a timestamp per unit. Development = the earliest 75 %, test = the latest 25 % (time-aware: the model
  never trains on the future). Within development, repeated stratified 5-fold CV.
- AI4I has no timestamp, but its record id behaves like one (temperatures follow a random walk along it). Earliest
  80 % development, latest 20 % test, then the same CV within development.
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

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

from linerisk import plots
from linerisk.config import (
    COST_FN,
    COST_FP,
    CV_FOLDS,
    CV_REPEATS,
    FALSE_ALARM_RATE,
    FIGURES_DIR,
    MLFLOW_TRACKING_URI,
    RESULTS_JSON,
    SEED,
)
from linerisk.data import AI4I_FAILURE_MODES, load_ai4i, load_secom, sha256
from linerisk.drift import DriftReference, adversarial_auc, score_psi
from linerisk.explain import base_pipeline, contributions, transform
from linerisk.features import missingness_summary
from linerisk.metrics import bootstrap_ci, cost_at, cost_curve, cost_threshold, recall_at_fpr, score
from linerisk.pipelines import CONFIGS, get_config, make_estimator, split

warnings.filterwarnings("ignore", message=".*X does not have valid feature names.*")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

LOADERS = {"secom": load_secom, "ai4i": load_ai4i}
CALIBRATION_METHODS = ["none", "sigmoid", "isotonic"]


# ---------------------------------------------------------------- splits & model factories


def oof_predictions(make, X: pd.DataFrame, y: pd.Series, folds: int, repeats: int) -> np.ndarray:
    """Out-of-fold probabilities, shape (repeats, n). Every model (and its cleaning) is fitted on training folds only."""
    out = np.full((repeats, len(y)), np.nan)
    cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=SEED)
    for i, (tr, va) in enumerate(cv.split(X, y)):
        est = make()
        est.fit(X.iloc[tr], y.iloc[tr])
        out[i // folds, va] = est.predict_proba(X.iloc[va])[:, 1]
    return out


def summarise(y, oof: np.ndarray) -> dict:
    per = [score(y, p, FALSE_ALARM_RATE) for p in oof]
    return {f"{k}_mean": float(np.mean([m[k] for m in per])) for k in per[0]} | {
        f"{k}_std": float(np.std([m[k] for m in per])) for k in per[0]
    }


# ---------------------------------------------------------------- MLflow (optional)


class Tracker:
    def __init__(self, experiment: str):
        try:
            import mlflow
        except ImportError:  # serving image does not install mlflow
            self.mlflow = None
            return
        self.mlflow = mlflow
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(experiment)

    @contextmanager
    def run(self, name: str, tags: dict | None = None):
        if self.mlflow is None:
            yield None
            return
        with self.mlflow.start_run(run_name=name, tags=tags or {}) as r:
            yield r

    def log(self, params: dict | None = None, metrics: dict | None = None, artifacts: list | None = None, run_id: str | None = None):
        if self.mlflow is None:
            return
        if run_id is not None:
            client = self.mlflow.tracking.MlflowClient()
            for k, v in (metrics or {}).items():
                client.log_metric(run_id, k, float(v))
            return
        if params:
            self.mlflow.log_params({k: str(v) for k, v in params.items()})
        if metrics:
            self.mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        for a in artifacts or []:
            if os.path.exists(a):
                self.mlflow.log_artifact(str(a))


def git_commit() -> str:
    try:
        return subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def r3(d: dict) -> dict:
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


# ---------------------------------------------------------------- the experiment


def run(dataset: str, folds: int = CV_FOLDS, repeats: int = CV_REPEATS, figures: bool = True, configs: list[str] | None = None) -> dict:
    t0 = time.time()
    ds = LOADERS[dataset]()
    X, y = ds.X, ds.y
    dev, test, split_desc = split(dataset, y)
    Xd, yd, Xt, yt = X.iloc[dev], y.iloc[dev], X.iloc[test], y.iloc[test]
    pos_weight = float((yd == 0).sum() / max((yd == 1).sum(), 1))
    tracker = Tracker(f"linerisk-{dataset}")
    res: dict = {
        "dataset": dataset,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "code_commit": git_commit(),
        "python": platform.python_version(),
        "split": split_desc,
        "cv": f"{repeats}x repeated stratified {folds}-fold on the development split",
        "n_dev": int(len(dev)),
        "n_test": int(len(test)),
        "positives_dev": int(yd.sum()),
        "positives_test": int(yt.sum()),
        "prevalence_dev": round(float(yd.mean()), 4),
        "prevalence_test": round(float(yt.mean()), 4),
        "costs": {"missed_failure": COST_FN, "false_alarm": COST_FP},
        "false_alarm_rate_for_recall": FALSE_ALARM_RATE,
    }
    if dataset == "secom":
        res["missingness_dev"] = missingness_summary(Xd)
        res["test_period"] = [str(ds.meta["timestamp"].iloc[test[0]]), str(ds.meta["timestamp"].iloc[test[-1]])]
        res["dev_period"] = [str(ds.meta["timestamp"].iloc[dev[0]]), str(ds.meta["timestamp"].iloc[dev[-1]])]

    # 1. Cross-validated comparison of every configuration (development split only).
    names = configs or [c.name for c in CONFIGS[dataset]]
    cv_rows, run_ids, oofs = {}, {}, {}
    for name in names:
        cfg = get_config(dataset, name)
        t = time.time()
        oof = oof_predictions(lambda: make_estimator(dataset, name, pos_weight), Xd, yd, folds, repeats)
        m = summarise(yd, oof)
        m["fit_seconds"] = round(time.time() - t, 1)
        cv_rows[name], oofs[name] = r3(m), oof
        with tracker.run(name, {"dataset": dataset, "stage": "cv"}) as r:
            tracker.log(params=cfg.as_params() | {"folds": folds, "repeats": repeats}, metrics={f"cv_{k}": v for k, v in m.items()})
            run_ids[name] = r.info.run_id if r is not None else None
        print(
            f"[{dataset}] {name:22s} CV PR-AUC {m['pr_auc_mean']:.3f} +/- {m['pr_auc_std']:.3f}  recall@{FALSE_ALARM_RATE:.0%}FPR {m['recall_at_fpr_mean']:.3f}  ({m['fit_seconds']} s)",
            flush=True,
        )
    res["configs"] = {n: {"description": get_config(dataset, n).description, "cv": cv_rows[n]} for n in names}

    # 2. Selection rule, fixed in advance: highest mean CV PR-AUC.
    best = max(names, key=lambda n: cv_rows[n]["pr_auc_mean"])
    baseline = "logreg_all" if "logreg_all" in names else ("logreg_raw" if "logreg_raw" in names else names[0])
    res["selected"] = best
    res["baseline"] = baseline
    res["selection_rule"] = "highest mean cross-validated PR-AUC on the development split"

    # 3. Calibration study on the selected config: one 5-fold pass, calibration fitted inside each training fold.
    cal_oof, cal_scores = {}, {}
    for method in CALIBRATION_METHODS:
        p = oof_predictions(lambda: make_estimator(dataset, best, pos_weight, method), Xd, yd, folds, 1)[0]
        cal_oof[method], cal_scores[method] = p, r3(score(yd, p, FALSE_ALARM_RATE))
    calibration = min(CALIBRATION_METHODS, key=lambda m: cal_scores[m]["brier"])
    res["calibration"] = {"oof_scores": cal_scores, "chosen": calibration, "rule": "lowest out-of-fold Brier score"}

    # 4. Cost-based alert threshold on out-of-fold calibrated predictions (still no test data).
    p_oof = cal_oof[calibration]
    thr = cost_threshold(yd, p_oof, COST_FN, COST_FP)
    res["threshold"] = {
        "value": round(thr, 4),
        "rule": f"minimise {COST_FN:g} x missed failures + {COST_FP:g} x false alarms on development OOF predictions",
        "dev_oof": cost_at(yd, p_oof, thr, COST_FN, COST_FP),
    }

    # 5. One final fit on the whole development split, scored once on the test split.
    final = make_estimator(dataset, best, pos_weight, calibration).fit(Xd, yd)
    p_test = final.predict_proba(Xt)[:, 1]
    tm = score(yt, p_test, FALSE_ALARM_RATE)
    tm["pr_auc_ci95"] = [round(v, 3) for v in bootstrap_ci(yt, p_test, lambda a, b: score(a, b)["pr_auc"], seed=SEED)]
    tm["recall_at_fpr_ci95"] = [
        round(v, 3) for v in bootstrap_ci(yt, p_test, lambda a, b: recall_at_fpr(a, b, FALSE_ALARM_RATE), seed=SEED)
    ]
    res["test"] = r3(tm) | {"at_threshold": cost_at(yt, p_test, thr, COST_FN, COST_FP)}
    if dataset == "ai4i":  # which failure modes are caught at the alert threshold
        modes = ds.meta.iloc[test]
        alarm = p_test >= thr
        res["test"]["recall_by_failure_mode"] = {
            m: {"caught": int((alarm & (modes[m].to_numpy() == 1)).sum()), "total": int(modes[m].sum())} for m in AI4I_FAILURE_MODES
        }
        res["label_notes"] = {
            "failure_without_mode_flag": int(((ds.meta[AI4I_FAILURE_MODES].sum(axis=1) == 0) & (y == 1)).sum()),
            "mode_flag_without_failure": int(((ds.meta[AI4I_FAILURE_MODES].sum(axis=1) > 0) & (y == 0)).sum()),
        }

    # The same recipe evaluated on a RANDOM stratified split of all rows (same test size), to show how much a split
    # that ignores time order would flatter the model. Not used for any choice.
    r_dev, r_test = train_test_split(np.arange(len(y)), test_size=len(test) / len(y), stratify=y, random_state=SEED)
    r_est = make_estimator(dataset, best, pos_weight, calibration).fit(X.iloc[r_dev], y.iloc[r_dev])
    r_p = r_est.predict_proba(X.iloc[r_test])[:, 1]
    res["random_split_comparison"] = r3(
        {
            "pr_auc": score(y.iloc[r_test], r_p)["pr_auc"],
            "roc_auc": score(y.iloc[r_test], r_p)["roc_auc"],
            "recall_at_fpr": recall_at_fpr(y.iloc[r_test], r_p, FALSE_ALARM_RATE),
            "positives_test": int(y.iloc[r_test].sum()),
            "note": "same config and calibration, random stratified split of the same size instead of the ordered split",
        }
    )

    # Every configuration on the test split too (uncalibrated, fitted on development), for transparency only:
    # these numbers did not influence any choice above.
    test_by_cfg, test_preds = {}, {}
    for name in names:
        est = make_estimator(dataset, name, pos_weight).fit(Xd, yd)
        p = est.predict_proba(Xt)[:, 1]
        test_preds[name] = p
        test_by_cfg[name] = r3(
            {"pr_auc": score(yt, p)["pr_auc"], "roc_auc": score(yt, p)["roc_auc"], "recall_at_fpr": recall_at_fpr(yt, p, FALSE_ALARM_RATE)}
        )
        res["configs"][name]["test_uncalibrated"] = test_by_cfg[name]
        if run_ids.get(name):
            tracker.log(metrics={f"test_{k}": v for k, v in test_by_cfg[name].items()}, run_id=run_ids[name])

    # 6. Explanations: TreeSHAP / linear contributions of the final model on the test split.
    contrib = contributions(final, Xt)
    if contrib is not None:
        mean_abs = contrib.abs().mean().sort_values(ascending=False)
        res["explanations"] = {
            "method": "TreeSHAP (booster pred_contrib) or coef x value, log-odds of the uncalibrated model, mean |value| on the test split",
            "top_features": [{"feature": k, "mean_abs_contribution": round(float(v), 4)} for k, v in mean_abs.head(15).items()],
        }
        n_inputs = int(transform(base_pipeline(final), Xt.head(2)).shape[1])
        res["explanations"]["model_input_features"] = n_inputs

    # 7. Drift between development and test (meaningful for SECOM, which is time-ordered).
    ref = DriftReference.fit(Xd)
    drift = ref.report(Xt, top=10)
    drift["adversarial_auc_dev_vs_test"] = round(adversarial_auc(Xd, Xt, seed=SEED), 3)
    drift["score_psi_dev_oof_vs_test"] = round(score_psi(p_oof, p_test), 3)
    res["drift_dev_vs_test"] = drift

    # 8. Figures.
    if figures:
        fd = FIGURES_DIR
        plots.pr_curves(
            yt.to_numpy(),
            {f"{best} (selected, calibrated)": p_test, f"{baseline} (baseline)": test_preds[baseline]},
            fd / f"{dataset}_pr_test.png",
            f"{dataset.upper()}: precision-recall on the test split",
        )
        plots.reliability(
            yd.to_numpy(),
            {
                "uncalibrated": cal_oof["none"],
                f"{calibration if calibration != 'none' else 'sigmoid'}": cal_oof[calibration if calibration != "none" else "sigmoid"],
            },
            fd / f"{dataset}_calibration_oof.png",
            f"{dataset.upper()}: calibration of {best} (dev OOF)",
        )
        th, cost = cost_curve(yd.to_numpy(), p_oof, COST_FN, COST_FP)
        plots.cost_vs_threshold(
            th, cost, thr, fd / f"{dataset}_cost_threshold.png", f"{dataset.upper()}: alert cost vs threshold (dev OOF)"
        )
        if contrib is not None:
            Z = transform(base_pipeline(final), Xt)
            plots.shap_beeswarm(
                contrib, Z, fd / f"{dataset}_shap_test.png", f"{dataset.upper()}: what drives the selected model (test split)"
            )
        psi = ref.psi(Xt).head(15)
        plots.hbar(
            {k: float(v) for k, v in psi.items()},
            fd / f"{dataset}_drift_psi.png",
            f"{dataset.upper()}: largest feature shifts, dev vs test",
            "population stability index (PSI)",
            {"0.25": 0.25},
        )
        if dataset == "secom":
            plots.missingness_hist(
                Xd.isna().mean().to_numpy(), fd / "secom_missingness.png", "SECOM: missing values per sensor column (dev)"
            )
        res["figures"] = sorted(str(p.relative_to(FIGURES_DIR.parent.parent)).replace("\\", "/") for p in fd.glob(f"{dataset}_*.png"))

    res["data_sha256"] = {f: sha256(p) for f, p in _data_files(dataset).items() if p.exists()}
    res["runtime_seconds"] = round(time.time() - t0, 1)
    with tracker.run(f"{best}+{calibration}", {"dataset": dataset, "stage": "final"}):
        tracker.log(
            params={"config": best, "calibration": calibration, "threshold": thr, "split": split_desc},
            metrics={f"test_{k}": v for k, v in res["test"].items() if isinstance(v, float)} | {"threshold": thr},
            artifacts=[FIGURES_DIR.parent.parent / f for f in res.get("figures", [])],
        )
    return res


def _data_files(dataset: str):
    from linerisk.config import DATA_DIR
    from linerisk.data import SOURCES

    return {f: DATA_DIR / f for f in SOURCES[dataset]["files"]}


def save(results: dict) -> None:
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(RESULTS_JSON.read_text(encoding="utf-8")) if RESULTS_JSON.exists() else {}
    existing.update(results)
    RESULTS_JSON.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    which = sys.argv[1:] or ["secom", "ai4i"]
    for d in which:
        save({d: run(d)})  # saved per dataset, so a later failure does not lose earlier results
    print(f"wrote {RESULTS_JSON}")
