"""The experiment and training code on synthetic data: structure of results, model cards, reproducibility."""

import joblib

from linerisk.model_card import to_markdown


def test_experiment_results_structure(pipeline_run):
    for name in ("secom", "ai4i"):
        r = pipeline_run["results"][name]
        assert r["selected"] in r["configs"]
        assert r["calibration"]["chosen"] in {"none", "sigmoid", "isotonic"}
        assert 0 <= r["threshold"]["value"] <= 1
        t = r["test"]
        assert 0 <= t["pr_auc"] <= 1 and t["pr_auc_ci95"][0] <= t["pr_auc_ci95"][1]
        assert {"tp", "fp", "fn", "tn", "cost_per_1000"} <= set(t["at_threshold"])
        assert "random_split_comparison" in r and "drift_dev_vs_test" in r
        for cfg in r["configs"].values():
            assert {"cv", "test_uncalibrated"} <= set(cfg)
    assert "recall_by_failure_mode" in pipeline_run["results"]["ai4i"]["test"]
    assert "missingness_dev" in pipeline_run["results"]["secom"]


def test_informative_synthetic_sensors_are_found(pipeline_run):
    top = [f["feature"] for f in pipeline_run["results"]["secom"]["explanations"]["top_features"][:5]]
    assert "f005" in top or "f017" in top


def test_figures_written(pipeline_run):
    figs = pipeline_run["results"]["secom"]["figures"]
    assert any("pr_test" in f for f in figs) and any("missingness" in f for f in figs)
    for f in figs:
        assert (pipeline_run["tmp"] / f).exists()


def test_mlflow_runs_logged(pipeline_run):
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{(pipeline_run['tmp'] / 'mlflow.db').as_posix()}")
    runs = mlflow.search_runs(experiment_names=["linerisk-secom"])
    assert {"cv", "final"} <= set(runs["tags.stage"])
    assert runs["metrics.cv_pr_auc_mean"].notna().any()


def test_train_reproduces_reported_test_score_and_card(pipeline_run):
    for name in ("secom_yield", "ai4i_failure"):
        b = joblib.load(pipeline_run["models_dir"] / f"{name}.joblib")
        card = b["card"]
        assert card["metrics"]["retrained_model_reproduces_reported_test_pr_auc"] is True
        md = to_markdown(card)
        assert md.startswith(f"# Model card: {name}") and "Limitations" in md


def test_report_renders_tables_into_readme_markers(pipeline_run, tmp_path, monkeypatch):
    from linerisk import report

    readme = tmp_path / "README.md"
    readme.write_text(
        "intro\n<!-- RESULTS:secom:start -->\nSTALE-TABLE\n<!-- RESULTS:secom:end -->\n<!-- RESULTS:ai4i:start -->\n<!-- RESULTS:ai4i:end -->\nend\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(report, "README", readme)
    report.update_readme(pipeline_run["results"])
    text = readme.read_text(encoding="utf-8")
    assert "STALE-TABLE" not in text and text.startswith("intro") and text.rstrip().endswith("end")
    sel = pipeline_run["results"]["secom"]["selected"]
    assert f"**{sel}** (selected)" in text and "Recall @ 5 % false alarms" in text
    assert f"{pipeline_run['results']['ai4i']['test']['pr_auc']:.3f}" in text
    assert "by failure mode" in text
