"""linerisk.report: p-value display at bootstrap resolution, the realised alert operating point, the latency total,
and --check failing on missing inputs as well as stale tables (code review findings LR-02, LR-03, LR-07, LR-08)."""

import json
import shutil

from linerisk import report
from linerisk.config import RESULTS_DIR


def test_smallest_bootstrap_p_value_is_not_printed_as_strictly_smaller():
    assert report.p_fmt(0.001, 1000) == "≤ 0.001"
    assert report.p_fmt(0.21, 1000) == "0.210"
    assert report.pval(0.001, 1000) == "p ≤ 0.001"
    assert "<" not in report.p_fmt(0.001, 1000)
    assert report.p_fmt(0.0001, 10000, 4) == "≤ 0.0001"  # random-ranking null with 10000 draws (stored rounded)


def test_at_threshold_reports_realised_rates_with_wilson_cis():
    text = report.at_threshold({"tp": 27, "fn": 12, "fp": 2, "tn": 1959})
    assert text.startswith("27 of 39 failures flagged (recall 69.2 %, 95 % CI ")
    assert "2 false alarms on 1961 good units (false-alarm rate 0.10 %" in text


def test_latency_table_has_the_mixed_run_total():
    lat = json.loads((RESULTS_DIR / "latency.json").read_text(encoding="utf-8"))
    text = report.render_latency(lat)
    total = sum(s["rps"] for s in lat["endpoints"].values())
    assert f"| **Total, mixed run** | {sum(s['requests'] for s in lat['endpoints'].values())} |" in text
    assert f"{total:.1f} |" in text and "not a load sweep" in text


def _copy_docs(tmp_path):
    for name in ("README.md", "ERROR_ANALYSIS.md"):
        src = report.C.ROOT / ("docs" if name == "ERROR_ANALYSIS.md" else "") / name
        shutil.copy(src, tmp_path / name)
    return [tmp_path / "README.md", tmp_path / "ERROR_ANALYSIS.md"]


def test_check_passes_on_the_committed_documents(tmp_path):
    targets = _copy_docs(tmp_path)
    assert report.main(check=True, targets=targets, required=report.REQUIRED) == 0


def test_check_fails_on_a_stale_generated_number(tmp_path):
    targets = _copy_docs(tmp_path)
    text = targets[0].read_text(encoding="utf-8")
    assert "**0.078**" in text
    targets[0].write_text(text.replace("**0.078**", "**0.999**", 1), encoding="utf-8")
    assert report.main(check=True, targets=targets, required=report.REQUIRED) == 1


def test_check_fails_on_missing_marker_document_or_results(tmp_path, capsys):
    targets = _copy_docs(tmp_path)
    text = targets[0].read_text(encoding="utf-8")
    targets[0].write_text(text.replace("<!-- LATENCY:start -->", ""), encoding="utf-8")
    assert report.main(check=True, targets=targets, required=report.REQUIRED) == 1
    assert "marker LATENCY missing" in capsys.readouterr().out

    targets = _copy_docs(tmp_path)
    targets[1].unlink()
    assert report.main(check=True, targets=targets, required=report.REQUIRED) == 1

    targets = _copy_docs(tmp_path)
    empty = tmp_path / "no_results"
    empty.mkdir()
    assert report.main(check=True, targets=targets, results_dir=empty, required=report.REQUIRED) == 1
