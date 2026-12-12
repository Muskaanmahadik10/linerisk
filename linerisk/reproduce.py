"""Regenerate every number in the README from the raw data with one command.

    python -m linerisk.reproduce                  # full run (about 7 minutes on a quiet 2-core laptop; ~25 under load)
    python -m linerisk.reproduce --smoke OUT_DIR  # small run on the real data for CI (2 folds, 1 seed, 4 configs)

Full run: download + verify data -> experiment (both datasets) -> serving bundles (with the parity check) ->
load test (Locust against a local uvicorn) -> MLflow run export -> README / ERROR_ANALYSIS tables.
"""

from __future__ import annotations

import csv
import json
import os
import platform
import subprocess
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from linerisk import config as C
from linerisk import data, experiment, report, train

SMOKE_CONFIGS = {
    "secom": ["dummy_prior", "spc_limits", "logreg_all", "lgbm_all"],
    "ai4i": ["dummy_prior", "spc_limits", "logreg_physics", "lgbm_physics"],
}


def hardware() -> str:
    cpu = platform.processor() or "unknown CPU"
    try:
        if sys.platform == "win32":
            cpu = (
                subprocess.run(
                    ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                    capture_output=True,
                    text=True,
                    timeout=30,
                ).stdout.strip()
                or cpu
            )
        elif Path("/proc/cpuinfo").exists():
            cpu = next(
                line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")
            )
    except Exception:  # noqa: BLE001
        pass
    return f"{cpu}, {os.cpu_count()} logical CPUs, {platform.system()} {platform.release()}, Python {platform.python_version()}"


def load_test(users: int = 10, duration_s: int = 60, port: int = 8010) -> dict:
    """Start the API, run Locust headless against it, return p50/p95/p99 per request type."""
    out = C.RESULTS_DIR / "locust"
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "linerisk.api:app", "--port", str(port), "--log-level", "warning"], cwd=C.ROOT
    )
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
                break
            except OSError:
                time.sleep(1)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "locust",
                "-f",
                str(C.ROOT / "loadtest" / "locustfile.py"),
                "--headless",
                "-u",
                str(users),
                "-r",
                str(users),
                "-t",
                f"{duration_s}s",
                "--host",
                f"http://127.0.0.1:{port}",
                "--csv",
                str(out),
                "--only-summary",
            ],
            check=True,
            cwd=C.ROOT,
        )
    finally:
        server.terminate()
        server.wait(timeout=30)
    rows = list(csv.DictReader(open(f"{out}_stats.csv", encoding="utf-8")))
    endpoints = {
        r["Name"]: {
            "requests": int(r["Request Count"]),
            "failures": int(r["Failure Count"]),
            "p50_ms": float(r["50%"]),
            "p95_ms": float(r["95%"]),
            "p99_ms": float(r["99%"]),
            "rps": float(r["Requests/s"]),
        }
        for r in rows
        if r["Name"] and r["Type"]
    }
    for f in C.RESULTS_DIR.glob("locust_*.csv"):
        f.unlink()
    return {
        "measured_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "users": users,
        "duration_s": duration_s,
        "hardware": hardware(),
        "endpoints": endpoints,
    }


def export_mlflow_runs() -> None:
    try:
        import mlflow
    except ImportError:
        return
    mlflow.set_tracking_uri(C.MLFLOW_TRACKING_URI)
    frames = [mlflow.search_runs(experiment_names=[f"linerisk-{d}"]) for d in ("secom", "ai4i")]
    keep = lambda df: df[[c for c in df.columns if c.startswith(("run_id", "tags.mlflow.runName", "tags.stage", "params.", "metrics."))]]  # noqa: E731
    import pandas as pd

    pd.concat([keep(f).assign(dataset=d) for f, d in zip(frames, ("secom", "ai4i"), strict=True)]).to_csv(
        C.RESULTS_DIR / "mlflow_runs.csv", index=False
    )


def full() -> None:
    t0 = time.time()
    for d in ("secom", "ai4i"):
        data.download(d)
    for d in ("secom", "ai4i"):
        experiment.save(d, experiment.run(d))
    res = train.load_results()
    for d in res:
        train.train(d, res)
    (C.RESULTS_DIR / "latency.json").write_text(json.dumps(load_test(), indent=2) + "\n", encoding="utf-8")
    export_mlflow_runs()
    report.main()
    print(f"reproduce: done in {(time.time() - t0) / 60:.1f} min")


def smoke(out_dir: Path) -> None:
    t0 = time.time()
    for d in ("secom", "ai4i"):
        data.download(d)
        r = experiment.run(
            d,
            folds=2,
            repeats=1,
            seeds=[C.SEED],
            n_boot=200,
            configs=SMOKE_CONFIGS[d],
            do_ablations=False,
            do_backtest=False,
            figures=False,
            out_dir=out_dir,
        )
        experiment.save(d, r, out_dir)
        print(f"[smoke] {d}: selected {r['selected']}, test PR-AUC {r['test']['pr_auc']:.3f} {r['test']['pr_auc_ci95']}")
    res = train.load_results(out_dir)
    for d in res:
        train.train(d, res, models_dir=out_dir / "models", results_dir=out_dir)
    print(f"[smoke] done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        i = sys.argv.index("--smoke")
        smoke(Path(sys.argv[i + 1]) if len(sys.argv) > i + 1 else C.ROOT / "smoke_out")
    else:
        full()
