"""Hand-written numbers in the public documents must match results/*.json (code review finding LR-08). The generated
README tables are checked by `linerisk.report --check`; this covers the prose around them, the walkthrough and
the key results, and a few phrasings the code review showed to be wrong."""

import json

import pytest

from linerisk.config import RESULTS_DIR, ROOT

R = {d: json.loads((RESULTS_DIR / f"{d}.json").read_text(encoding="utf-8")) for d in ("secom", "ai4i")}
LAT = json.loads((RESULTS_DIR / "latency.json").read_text(encoding="utf-8"))
DOCS = {
    "walkthrough": (ROOT / "docs" / "WALKTHROUGH.md").read_text(encoding="utf-8"),
    "key_results": (ROOT / "docs" / "KEY_RESULTS.md").read_text(encoding="utf-8"),
    "readme": (ROOT / "README.md").read_text(encoding="utf-8"),
}


def ci(v) -> str:
    return f"{v[0]:.3f}-{v[1]:.3f}"


def delta(d) -> str:
    return f"{d['delta']:+.3f} ({d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f})"


def claims() -> list[tuple[str, str]]:
    s, a = R["secom"], R["ai4i"]
    st, at = s["test"], a["test"]
    sa, aa = st["at_threshold"], at["at_threshold"]
    lat = LAT["endpoints"]
    ai4i_lat = next(v for k, v in lat.items() if "ai4i" in k)
    secom_lat = next(v for k, v in lat.items() if "secom" in k)
    cost_a, cost_s = at["cost_vs_trivial"], st["cost_vs_trivial"]
    walkthrough = [
        f"{st['pr_auc']:.3f} ({ci(st['pr_auc_ci95'])}), prevalence {s['prevalence_test']:.3f}",
        f"{at['pr_auc']:.3f} ({ci(at['pr_auc_ci95'])}), prevalence {a['prevalence_test']:.3f}",
        f"a random ranking averages {s['random_ranking_null']['expected_pr_auc']:.4f}" if "random_ranking_null" in s else "",
        f"{sa['tp']} of {sa['tp'] + sa['fn']} failures caught, {sa['fp']} false alarms on {sa['fp'] + sa['tn']} good units",
        f"{aa['tp']} of {aa['tp'] + aa['fn']} failures caught ({round(100 * aa['tp'] / (aa['tp'] + aa['fn']))} %), {aa['fp']} false alarms on {aa['fp'] + aa['tn']} good units",
        f"{st['recall_at_fpr']:.3f} ({ci(st['recall_at_fpr_ci95'])})",
        f"{at['recall_at_fpr']:.3f} ({ci(at['recall_at_fpr_ci95'])})",
        delta(s["ship_criteria"]["vs_linear"]) + f", p {s['ship_criteria']['vs_linear']['p_value']:.2f}",
        delta(a["ship_criteria"]["vs_linear"]) + ", p ≤ 0.001",
        f"{cost_s['delta_min_per_1000']:+.0f} ({cost_s['ci95'][0]:+.0f} to {cost_s['ci95'][1]:+.0f})",
        f"{cost_a['delta_min_per_1000']:+.0f} ({cost_a['ci95'][0]:+.0f} to {cost_a['ci95'][1]:+.0f})",
        f"PR-AUC {s['random_split_comparison']['pr_auc']:.3f} ({ci(s['random_split_comparison']['pr_auc_ci95'])})",
        f"PR-AUC {a['random_split_comparison']['pr_auc']:.3f} ({ci(a['random_split_comparison']['pr_auc_ci95'])})",
        f"adversarial AUC of {s['drift_dev_vs_test']['adversarial_auc_dev_vs_test']:.3f}",
        f"p50 {ai4i_lat['p50_ms']:.0f} ms / p95 {ai4i_lat['p95_ms']:.0f} ms",
        f"p50 {secom_lat['p50_ms']:.0f} ms / p95 {secom_lat['p95_ms']:.0f} ms",
        f"{sum(v['rps'] for v in lat.values()):.1f} requests/s",
        f"0.207 versus {st['pr_auc']:.3f}",
        f"CI {cost_a['ci95'][0]:.0f} to {cost_a['ci95'][1]:.0f}",
    ]
    key_results = [
        f"test PR-AUC {at['pr_auc']:.3f} (95 % CI {ci(at['pr_auc_ci95'])})",
        f"caught {aa['tp']} of {aa['tp'] + aa['fn']} failures with {aa['fp']} false alarms in {aa['fp'] + aa['tn']:,} good records",
        f"by {a['ship_criteria']['vs_linear']['delta']:+.3f} PR-AUC (paired bootstrap, p ≤ 0.001)",
        f"(test ECE {at['ece']:.3f})",
        f"PR-AUC {st['pr_auc']:.3f}, CI {ci(st['pr_auc_ci95'])}",
        f"would have reported {s['random_split_comparison']['pr_auc']:.3f}",
        f"(AUC {s['drift_dev_vs_test']['adversarial_auc_dev_vs_test']:.3f})",
        f"about {round(-cost_a['delta_min_per_1000'], -3):,.0f} engineer-minutes",
    ]
    return [("walkthrough", c) for c in walkthrough if c] + [("key_results", c) for c in key_results]


def _flat(text: str) -> str:
    return " ".join(text.split())


@pytest.mark.parametrize("doc,claim", claims())
def test_hand_written_number_matches_results(doc, claim):
    assert _flat(claim) in _flat(DOCS[doc]), f"{doc}: '{claim}' not found; update the text or the results"


@pytest.mark.parametrize(
    "doc,phrase",
    [
        ("readme", "p < 0.001"),
        ("walkthrough", "p < 0.001"),
        ("key_results", "p < 0.001"),
        ("readme", "saturates it at"),
        ("walkthrough", "saturates at"),
        ("readme", "(selected, calibrated)"),
        ("readme", "ready to ship** as a screening aid"),
        ("walkthrough", "ready as a screening aid"),
        ("readme", "the reason is drift"),
        ("key_results", "87 % recall"),
    ],
)
def test_phrases_the_code_review_showed_to_be_wrong_are_gone(doc, phrase):
    assert phrase not in DOCS[doc]


def test_readme_prose_matches_the_data():
    s, a = R["secom"], R["ai4i"]
    n_s, pos_s = s["n_dev"] + s["n_test"], s["positives_dev"] + s["positives_test"]
    n_a, pos_a = a["n_dev"] + a["n_test"], a["positives_dev"] + a["positives_test"]
    text = DOCS["readme"]
    assert f"{n_s:,} semiconductor units" in text and f"{pos_s / n_s:.1%}".replace("%", " %") in text
    assert f"{n_a:,} **synthetic** milling-machine records" in text and f"{pos_a / n_a:.1%}".replace("%", " %") in text
