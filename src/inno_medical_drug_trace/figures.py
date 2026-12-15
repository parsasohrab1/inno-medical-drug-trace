"""Generate manuscript figures from real evaluation outputs."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_incidence_series(dates, y_total, out: Path):
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.plot(dates, y_total, color="#1f4e79", lw=2.0, marker="o", ms=3.5)
    ax.set_title("New FDA shortage presentations per week (ShortSupply snapshot diffs)")
    ax.set_xlabel("Snapshot week")
    ax.set_ylabel("Newly appeared package keys")
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    _save(fig, out)


def fig_resolution_pr(y, scores_model, scores_age, scores_avail, out: Path):
    def pr_curve(y_true, scores):
        order = np.argsort(-scores)
        y_s = y_true[order]
        tp = np.cumsum(y_s)
        fp = np.cumsum(1 - y_s)
        recall = tp / max(y_true.sum(), 1)
        precision = tp / np.maximum(tp + fp, 1)
        return recall, precision

    y_arr = np.asarray(y, int)
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    for name, scores, color in [
        ("logistic ridge", scores_model, "#1f4e79"),
        ("younger-age baseline", scores_age, "#b85c38"),
        ("less-severe availability", scores_avail, "#5b8c5a"),
    ]:
        r, p = pr_curve(y_arr, np.asarray(scores, float))
        ax.plot(r, p, label=name, color=color, lw=2)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Resolution/delisting ranking PR curves (walk-forward)")
    ax.legend(frameon=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3)
    _save(fig, out)


def fig_metric_bars(persistence_results: dict, horizon: str, out: Path):
    h = persistence_results["horizons"][horizon]
    labels = ["logistic", "younger age", "avail", "prevalence"]
    keys = [
        "resolution_model_logistic_ridge",
        "resolution_baseline_younger_age",
        "resolution_baseline_less_severe_availability",
        "resolution_baseline_prevalence",
    ]
    aucs = [h[k]["auroc"]["point"] for k in keys]
    aps = [h[k]["ap"]["point"] for k in keys]
    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.8, 4.5))
    ax.bar(x - width / 2, aucs, width, label="AUROC", color="#1f4e79")
    ax.bar(x + width / 2, aps, width, label="AP", color="#7aa6c2")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(f"Walk-forward resolution ranking ({horizon}-day horizon)")
    ax.legend(frameon=False)
    ax.grid(True, axis="y", alpha=0.3)
    _save(fig, out)


def fig_wape_categories(incidence_results: dict, out: Path):
    per = incidence_results.get("shortsupply_weekly_top_categories") or {}
    cats = list(per.keys())
    if not cats:
        return
    gains = [per[c]["wape_gain_ma_vs_last"] for c in cats]
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    colors = ["#1f4e79" if g > 0 else "#b85c38" for g in gains]
    ax.barh(cats[::-1], gains[::-1], color=colors[::-1])
    ax.axvline(0, color="#333", lw=1)
    ax.set_xlabel("WAPE gain of moving average vs last-value (positive = better)")
    ax.set_title("Short-horizon incidence forecast gain by therapeutic category")
    ax.grid(True, axis="x", alpha=0.3)
    _save(fig, out)


def fig_category_ranking(persistence_results: dict, out: Path):
    cat = persistence_results.get("category_incidence_ranking") or {}
    rows = cat.get("per_origin") or []
    if not rows:
        return
    origins = [r["origin"] for r in rows]
    spear = [r.get("spearman_recent", r.get("spearman")) for r in rows]
    p3 = [r.get("precision_at_3_recent", r.get("precision_at_3")) for r in rows]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.plot(origins, spear, marker="o", color="#1f4e79", label="Spearman")
    ax.plot(origins, p3, marker="s", color="#b85c38", label="Precision@3")
    ax.set_ylim(-0.2, 1.05)
    ax.set_title("Category next-week incidence ranking (walk-forward weeks)")
    ax.set_xlabel("Origin snapshot")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    _save(fig, out)


def write_all_figures(persistence, persistence_fig, incidence, incidence_fig, fig_dir: Path):
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    if incidence_fig.get("dates") is not None:
        p = fig_dir / "fig1_incidence_weekly.png"
        fig_incidence_series(incidence_fig["dates"], incidence_fig["y_total"], p)
        paths["fig1"] = str(p)
    horizon = "28" if "28" in (persistence.get("horizons") or {}) else (
        next(iter(persistence.get("horizons") or {}), None)
    )
    if horizon and horizon in persistence_fig:
        payload = persistence_fig[horizon]
        p2 = fig_dir / "fig2_resolution_pr.png"
        fig_resolution_pr(
            payload["y_resolve"],
            payload["scores_model_resolve"],
            payload["scores_age_resolve"],
            payload["scores_avail_resolve"],
            p2,
        )
        paths["fig2"] = str(p2)
        p3 = fig_dir / "fig3_resolution_metrics.png"
        fig_metric_bars(persistence, horizon, p3)
        paths["fig3"] = str(p3)
    p4 = fig_dir / "fig4_incidence_wape_gain.png"
    fig_wape_categories(incidence, p4)
    if p4.exists():
        paths["fig4"] = str(p4)
    p5 = fig_dir / "fig5_category_ranking.png"
    fig_category_ranking(persistence, p5)
    if p5.exists():
        paths["fig5"] = str(p5)
    return paths
