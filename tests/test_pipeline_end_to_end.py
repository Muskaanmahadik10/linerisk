"""The experiment, training and report code on synthetic data: results structure, ladder, ablations, model cards,
README generation."""

import joblib

from linerisk.model_card import to_markdown


def test_experiment_results_structure(pipeline_run):
    for name in ("secom", "ai4i"):
        r = pipeline_run["results"][name]
        assert r["selected"] in r["configs"] and r["configs"][r["selected"]]["rung"] >= 3
        assert r["calibration"]["chosen"] in {"none", "sigmoid", "isotonic"}
        t = r["test"]
        for k in ("pr_auc", "roc_auc", "recall_at_fpr", "brier", "ece"):
            assert t[f"{k}_ci95"][0] <= t[f"{k}_ci95"][1]
        assert t["n_seeds"] == 2 and "std" in t["across_seeds"]["pr_auc"]
        assert {"tp", "fp", "fn", "tn", "cost_min_per_1000"} <= set(t["at_threshold"])
        assert set(t["cost_vs_trivial"]) == {"delta_min_per_1000", "ci95"}
        for cfg in r["configs"].values():
            assert cfg["cv"]["n_folds"] == 2 and "pr_auc_std" in cfg["cv"]
        assert r["cross_split_duplicates"]["exact"] == 0
        assert "ready_to_ship" in r["ship_criteria"]
        assert r["backtest"]["blocks"] and "retrain_trigger_fired" in r["backtest"]["blocks"][0]
        assert r["error_examples"]["missed_failures"] or r["error_examples"]["false_alarms"]


def test_ladder_is_ordered_and_paired(pipeline_run):
    for name in ("secom", "ai4i"):
        ladder = pipeline_run["results"][name]["ladder"]
        assert [e["rung"] for e in ladder] == [1, 2, 3, 4]
        assert ladder[0]["config"] == "dummy_prior"
        for e in ladder[1:]:
            assert {"delta", "ci95", "p_value", "below"} <= set(e["vs_rung_below"])
    assert "doc_rules" in pipeline_run["results"]["ai4i"]["references"]


def test_dummy_pr_auc_equals_prevalence(pipeline_run):
    r = pipeline_run["results"]["secom"]
    assert abs(r["configs"]["dummy_prior"]["test_uncalibrated"]["pr_auc"] - r["prevalence_test"]) < 1e-3


def test_ablations_present_for_selected_model(pipeline_run):
    r = pipeline_run["results"]["ai4i"]
    if r["selected"] == "lgbm_physics":
        assert {"- all physics features", "- power_w", "- class weights"} <= set(r["ablations"])
    for ab in r["ablations"].values():
        assert "delta_vs_full" in ab or "delta_brier_vs_full" in ab


def test_informative_synthetic_sensors_are_found(pipeline_run):
    top = [f["feature"] for f in pipeline_run["results"]["secom"]["explanations"]["top_features"][:5]]
    assert "f005" in top or "f017" in top


def test_figures_written(pipeline_run):
    figs = pipeline_run["results"]["secom"]["figures"]
    assert any("pr_test" in f for f in figs) and any("missingness" in f for f in figs) and any("decay" in f for f in figs)
    for f in figs:
        assert (pipeline_run["results_dir"] / f).exists()


def test_mlflow_runs_logged(pipeline_run):
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{(pipeline_run['tmp'] / 'mlflow.db').as_posix()}")
    runs = mlflow.search_runs(experiment_names=["linerisk-secom"])
    assert {"cv", "final"} <= set(runs["tags.stage"])
    assert runs["metrics.cv_pr_auc_mean"].notna().any()


def test_model_card_versioned_and_complete(pipeline_run):
    for name in ("secom_yield", "ai4i_failure"):
        b = joblib.load(pipeline_run["models_dir"] / f"{name}.joblib")
        assert b["version"].startswith(f"{name}-")
        card = b["card"]
        assert card["metrics"]["serving_refit"]["max_abs_prediction_diff_vs_experiment"] < 1e-6
        assert card["out_of_scope_use"] and card["ethical_notes"]
        md = to_markdown(card)
        assert md.startswith(f"# Model card: {name}") and "95 % bootstrap CIs" in md and "Out of scope" in md


def test_report_fills_markers_and_check_mode(pipeline_run, tmp_path):
    from linerisk import report

    readme = tmp_path / "README.md"
    readme.write_text(
        "intro\n<!-- KEYFINDING:start -->\n<!-- KEYFINDING:end -->\n<!-- RESULTS:secom:start -->\nSTALE-TABLE\n<!-- RESULTS:secom:end -->\n<!-- RESULTS:ai4i:start -->\n<!-- RESULTS:ai4i:end -->\n"
        "<!-- ERRORS:ai4i:start -->\n<!-- ERRORS:ai4i:end -->\nend\n",
        encoding="utf-8",
    )
    args = dict(targets=[readme], results_dir=pipeline_run["results_dir"])
    assert report.main(check=True, **args) == 1  # stale
    assert report.main(**args) == 0
    assert report.main(check=True, **args) == 0  # now up to date
    text = readme.read_text(encoding="utf-8")
    assert "STALE-TABLE" not in text and text.startswith("intro") and text.rstrip().endswith("end")
    r = pipeline_run["results"]["ai4i"]
    assert f"{r['test']['pr_auc']:.3f} ({r['test']['pr_auc_ci95'][0]:.3f}-{r['test']['pr_auc_ci95'][1]:.3f})" in text
    assert "by failure mode" in text and "Missed failures" in text and "Baseline ladder" in text
    rs = pipeline_run["results"]["secom"]["random_split_comparison"]
    assert "**Key finding:" in text and f"**{rs['pr_auc']:.3f}**" in text  # random-split number in the headline box
