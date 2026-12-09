"""Static report figures (PNG for the README). At most three series per chart, fixed colour order, thin marks,
recessive grid, legend plus direct labels where it helps."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3, always in this order
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax, title: str, xlabel: str, ylabel: str):
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.set_xlabel(xlabel, color=TEXT2, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)
    ax.tick_params(colors=TEXT2, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def pr_curves(y, curves: dict[str, np.ndarray], path: Path, title: str):
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for (name, p), color in zip(curves.items(), SERIES, strict=False):
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, color=color, linewidth=2, label=name, drawstyle="steps-post")
    prev = float(np.mean(y))
    ax.axhline(prev, color=TEXT2, linewidth=1, linestyle="--")
    ax.text(1.0, prev, f" prevalence {prev:.3f}", color=TEXT2, fontsize=8, va="bottom", ha="right")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.01)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    _style(ax, title, "recall (share of failures flagged)", "precision (share of flags that are failures)")
    _save(fig, path)


def reliability(y, curves: dict[str, np.ndarray], path: Path, title: str, n_bins: int = 10):
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    hi = 0.0
    for (name, p), color in zip(curves.items(), SERIES, strict=False):
        order = np.argsort(p)
        bins = [b for b in np.array_split(order, n_bins) if len(b)]
        mp = [p[b].mean() for b in bins]
        fy = [np.asarray(y)[b].mean() for b in bins]
        hi = max(hi, max(mp), max(fy))
        ax.plot(mp, fy, color=color, linewidth=2, marker="o", markersize=4, label=name)
    lim = min(1.0, hi * 1.1 + 0.02)
    ax.plot([0, lim], [0, lim], color=TEXT2, linewidth=1, linestyle="--")
    ax.text(lim, lim, "perfect calibration ", color=TEXT2, fontsize=8, ha="right", va="top")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax, title, "mean predicted probability (equal-count bins)", "observed failure rate")
    _save(fig, path)


def cost_vs_threshold(thresholds, cost, chosen: float, path: Path, title: str):
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    finite = np.isfinite(thresholds)
    ax.plot(thresholds[finite], cost[finite], color=SERIES[0], linewidth=2)
    i = int(np.argmin(np.abs(thresholds[finite] - chosen)))
    ax.plot([chosen], [cost[finite][i]], marker="o", markersize=8, color=SERIES[0], markeredgecolor="white", markeredgewidth=2)
    ax.annotate(
        f"chosen threshold {chosen:.3f}", (chosen, cost[finite][i]), xytext=(8, 10), textcoords="offset points", fontsize=8, color=TEXT
    )
    ax.set_xlim(0, min(1.0, float(np.quantile(thresholds[finite], 0.995)) + 0.05))
    _style(ax, title, "alert threshold on calibrated probability", "expected cost, engineer-minutes per 1000 units")
    _save(fig, path)


def hbar(values: dict[str, float], path: Path, title: str, xlabel: str, ref_lines: dict[str, float] | None = None):
    names = list(values)[::-1]
    vals = [values[n] for n in names]
    fig, ax = plt.subplots(figsize=(5.2, 0.28 * len(names) + 1.2))
    ax.barh(names, vals, color=SERIES[0], height=0.6)
    for n, v in zip(names, vals, strict=True):
        ax.text(v, n, f" {v:.3g}", va="center", fontsize=7, color=TEXT2)  # type: ignore[arg-type]  # categorical y
    for label, x in (ref_lines or {}).items():
        ax.axvline(x, color=TEXT2, linewidth=1, linestyle="--")
        ax.text(x, len(names) - 0.4, f" {label}", fontsize=7, color=TEXT2)
    _style(ax, title, xlabel, "")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def missingness_hist(frac: np.ndarray, path: Path, title: str):
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.hist(frac[frac > 0], bins=np.linspace(0, 1, 41).tolist(), color=SERIES[0], edgecolor="white", linewidth=1)
    ax.axvline(0.5, color=TEXT2, linewidth=1, linestyle="--")
    ax.text(0.505, ax.get_ylim()[1] * 0.9, "drop above 50 % missing", fontsize=8, color=TEXT2)
    _style(ax, title, "share of rows missing (columns with any missing value)", "number of sensor columns")
    _save(fig, path)


def shap_beeswarm(contrib, Z, path: Path, title: str, top: int = 12):
    try:
        import shap
    except ImportError:
        return False
    shap.summary_plot(contrib.to_numpy(), Z, max_display=top, show=False, plot_size=(6.0, 0.32 * top + 1.4))
    fig = plt.gcf()
    fig.axes[0].set_title(title, loc="left", fontsize=11, color=TEXT)
    _save(fig, path)
    return True


def decay(blocks: list[dict], path: Path, title: str):
    """PR-AUC per later time block for a model frozen after the first blocks vs one retrained on all earlier blocks,
    with 95 % bootstrap intervals, and the block's prevalence (= a random ranking's PR-AUC) for reference."""
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    x = np.arange(len(blocks))
    for (key, label), color, off in zip(
        (("static", "frozen after training window"), ("expanding", "retrained on all earlier blocks")), SERIES, (-0.08, 0.08), strict=False
    ):
        y = np.array([b[key]["pr_auc"] for b in blocks])
        lo = np.array([b[key]["pr_auc_ci95"][0] for b in blocks])
        hi = np.array([b[key]["pr_auc_ci95"][1] for b in blocks])
        ax.errorbar(x + off, y, yerr=[y - lo, hi - y], color=color, linewidth=2, marker="o", markersize=5, capsize=3, label=label)
    prev = [b["prevalence"] for b in blocks]
    ax.plot(x, prev, color=TEXT2, linewidth=1, linestyle="--", label="prevalence (random ranking)")
    ax.set_xticks(x, [b["label"] for b in blocks], fontsize=7)
    ax.set_ylim(0, 1.0)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    _style(ax, title, "later time block (not seen in training)", "PR-AUC")
    _save(fig, path)
