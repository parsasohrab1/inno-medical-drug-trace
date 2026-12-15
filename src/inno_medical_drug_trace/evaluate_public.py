"""One-command maturity level 5 evaluation on real public FDA shortage data."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from . import figures
from .fda_data import ensure_openfda, ensure_shortsupply
from .incidence import run_incidence_study
from .persistence import run_persistence_study


def run(repo_root: Path | None = None, seed: int = 0) -> dict:
    root = Path(repo_root or Path.cwd())
    openfda_dir = root / "data" / "raw" / "openfda"
    short_dir = root / "data" / "raw" / "shortsupply"
    results_dir = root / "results"
    fig_dir = root / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    openfda_meta = ensure_openfda(openfda_dir)
    short_meta = ensure_shortsupply(short_dir)

    persistence, persistence_fig = run_persistence_study(short_dir, seed=seed)
    incidence, incidence_fig = run_incidence_study(openfda_dir, short_dir, seed=seed)
    fig_paths = figures.write_all_figures(
        persistence, persistence_fig, incidence, incidence_fig, fig_dir
    )

    h28 = (persistence.get("horizons") or {}).get("28") or {}
    model28 = h28.get("resolution_model_logistic_ridge") or {}
    age28 = h28.get("resolution_baseline_younger_age") or {}
    persist28 = h28.get("persistence_risk_from_model") or {}
    cat = persistence.get("category_incidence_ranking") or {}
    weekly = (incidence.get("shortsupply_weekly_total") or {}).get("evaluation") or {}

    results = {
        "product": "DrugTrace",
        "package": "inno_medical_drug_trace",
        "maturity_level": 5,
        "maturity_claim": (
            "Maturity level 5: validated prototype for short-horizon FDA drug-shortage "
            "resolution/persistence risk ranking and therapeutic-category incidence "
            "monitoring on public openFDA + ShortSupply snapshot archives "
            "(not clinical deployment, not inventory control, not procurement automation)."
        ),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": {
            "openfda": openfda_meta,
            "shortsupply": {
                "source_name": short_meta["source_name"],
                "source_repo": short_meta["source_repo"],
                "license_note": short_meta["license_note"],
                "download_date_utc": short_meta["download_date_utc"],
                "n_snapshots_used": len(short_meta.get("snapshots_selected") or []),
                "snapshot_dates": [s["date"] for s in short_meta.get("snapshots_selected") or []],
                "changelog_sha256": short_meta.get("changelog_sha256"),
                "latest_sha256": short_meta.get("latest_sha256"),
            },
        },
        "persistence_ranking": persistence,
        "incidence_forecasting": incidence,
        "headline": {
            "resolution_28d_auroc_model": (model28.get("auroc") or {}).get("point"),
            "resolution_28d_auroc_model_ci95": {
                "lo": (model28.get("auroc") or {}).get("lo"),
                "hi": (model28.get("auroc") or {}).get("hi"),
            },
            "resolution_28d_ap_model": (model28.get("ap") or {}).get("point"),
            "resolution_28d_auroc_age_baseline": (age28.get("auroc") or {}).get("point"),
            "resolution_28d_prevalence": model28.get("prevalence"),
            "resolution_28d_n_test": model28.get("n"),
            "persistence_risk_28d_auroc": (persist28.get("auroc") or {}).get("point"),
            "category_ranking_mean_spearman": cat.get("mean_spearman"),
            "category_ranking_mean_precision_at_3": cat.get("mean_precision_at_3"),
            "incidence_weekly_wape_ma": weekly.get("wape_primary"),
            "incidence_weekly_wape_last": weekly.get("wape_last_value"),
            "incidence_weekly_wape_gain_ma_vs_last": weekly.get("wape_gain_ma_vs_last"),
            "incidence_weekly_wape_ma_ci95": weekly.get("wape_primary_ci95"),
        },
        "figures": fig_paths,
        "limits": [
            "Public shortage list timelines are not hospital inventory or demand telemetry.",
            "Most Current listings persist over 14–28 days; resolution is a rare event in this window.",
            "openFDA purges many resolved shortages; monthly incidence from the live feed is survivor-biased.",
            "ShortSupply window used here is weekly snapshots from 2026-08-25 to 2026-12-15.",
            "Moving-average is the primary incidence model on short bursty weekly diffs; harmonic may underperform.",
            "Models are decision-support ranking/forecast prototypes only — not clinical or procurement systems.",
            "No closed-loop ordering, no patient-level data, no claim of shortage prevention.",
        ],
    }

    out_json = results_dir / "results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    (results_dir / "RESULTS.md").write_text(_to_markdown(results), encoding="utf-8")
    return results


def _to_markdown(results: dict) -> str:
    h = results["headline"]
    lines = [
        "# Maturity level 5 evidence — DrugTrace public validation",
        "",
        results["maturity_claim"],
        "",
        "## Datasets",
        f"- openFDA bulk: `{results['datasets']['openfda']['source_url']}` "
        f"(sha256 `{results['datasets']['openfda']['sha256']}`, "
        f"n={results['datasets']['openfda']['records']})",
        f"- ShortSupply weekly snapshots: {results['datasets']['shortsupply']['n_snapshots_used']} files "
        f"from `{results['datasets']['shortsupply']['source_repo']}`",
        "",
        "## Headline metrics",
        f"- 28-day resolution/delisting AUROC (logistic): **{h.get('resolution_28d_auroc_model')}** "
        f"(95% bootstrap CI {h.get('resolution_28d_auroc_model_ci95')})",
        f"- 28-day resolution AP (logistic): **{h.get('resolution_28d_ap_model')}** "
        f"(prevalence **{h.get('resolution_28d_prevalence')}**)",
        f"- 28-day resolution AUROC (younger-age baseline): **{h.get('resolution_28d_auroc_age_baseline')}**",
        f"- Category next-week ranking mean Spearman / P@3: "
        f"**{h.get('category_ranking_mean_spearman')}** / "
        f"**{h.get('category_ranking_mean_precision_at_3')}**",
        f"- Weekly incidence WAPE (MA / last-value / gain): "
        f"**{h.get('incidence_weekly_wape_ma')}** / "
        f"**{h.get('incidence_weekly_wape_last')}** / "
        f"**{h.get('incidence_weekly_wape_gain_ma_vs_last')}**",
        "",
        "## Reproduce",
        "```bash",
        "pip install -r requirements.txt",
        "export PYTHONPATH=src",
        "python -m inno_medical_drug_trace evaluate-public",
        "```",
        "",
        "## Limits",
    ]
    lines += [f"- {x}" for x in results["limits"]]
    lines.append("")
    return "\n".join(lines)
