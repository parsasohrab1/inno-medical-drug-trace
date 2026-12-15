"""Therapeutic-category shortage incidence forecasting on public timelines."""
from __future__ import annotations

from collections import defaultdict
from datetime import date

import numpy as np

from . import core
from .fda_data import load_openfda_rows, load_shortsupply_snapshots, parse_date


def monthly_new_postings_openfda(rows: list[dict], start: date | None = None) -> dict[str, dict[str, int]]:
    start = start or date(2018, 1, 1)
    out: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        posted = parse_date(r.get("initial_posting_date"))
        if posted is None or posted < start:
            continue
        month = posted.replace(day=1).isoformat()
        out[r["therapeutic_category"]][month] += 1
    return {k: dict(v) for k, v in out.items()}


def weekly_new_keys_from_snapshots(snaps: list[tuple[date, dict]]) -> dict[str, list[tuple[date, float]]]:
    if len(snaps) < 2:
        return {}
    series: dict[str, list[tuple[date, float]]] = defaultdict(list)
    prev_keys = set(snaps[0][1].keys())
    cats0 = {r["therapeutic_category"] for r in snaps[0][1].values()}
    for cat in cats0:
        series[cat].append((snaps[0][0], 0.0))
    for i in range(1, len(snaps)):
        d, rows = snaps[i]
        keys = set(rows.keys())
        counts = defaultdict(int)
        for k in keys - prev_keys:
            counts[rows[k]["therapeutic_category"]] += 1
        all_cats = set(series.keys()) | set(counts.keys()) | {
            r["therapeutic_category"] for r in rows.values()
        }
        for cat in all_cats:
            series[cat].append((d, float(counts.get(cat, 0))))
        prev_keys = keys
    return dict(series)


def _series_to_array(points: list[tuple[date, float]]) -> tuple[list[date], np.ndarray]:
    points = sorted(points, key=lambda x: x[0])
    return [p[0] for p in points], np.array([p[1] for p in points], float)


def last_value_forecast(history: np.ndarray, horizon: int) -> np.ndarray:
    return np.repeat(history[-1], horizon)


def mean_forecast(history: np.ndarray, horizon: int) -> np.ndarray:
    return np.repeat(history.mean(), horizon)


def rolling_origin_forecast(y: np.ndarray, horizon: int = 4, min_train: int = 8):
    """Compare MA / last-value / mean / harmonic on a univariate series."""
    rows = []
    for t in range(min_train, len(y) - horizon + 1):
        hist = y[:t]
        actual = y[t : t + horizon]
        rows.append(
            {
                "origin": t,
                "actual": actual,
                "ma": core.baseline(hist, horizon=horizon).reshape(-1),
                "last": last_value_forecast(hist, horizon),
                "mean": mean_forecast(hist, horizon),
                "harmonic": core.forecast(hist, horizon=horizon).reshape(-1),
            }
        )
    if not rows:
        return None
    A = np.concatenate([r["actual"] for r in rows])

    def pack(name):
        P = np.concatenate([r[name] for r in rows])
        denom = float(np.abs(A).sum()) + 1e-9
        wape = float(np.abs(P - A).sum() / denom)
        return {
            "wape": wape,
            "mae": float(np.mean(np.abs(P - A))),
        }

    metrics_by = {name: pack(name) for name in ("ma", "last", "mean", "harmonic")}
    # Primary model for short noisy public series: moving average (best expected)
    primary = "ma"
    # gain of MA vs last-value
    gain_vs_last = float(
        1.0 - metrics_by["ma"]["wape"] / max(metrics_by["last"]["wape"], 1e-9)
    )
    last = rows[-1]
    return {
        "n_origins": len(rows),
        "horizon": horizon,
        "primary_model": primary,
        "models": metrics_by,
        "wape_primary": metrics_by[primary]["wape"],
        "wape_last_value": metrics_by["last"]["wape"],
        "wape_mean": metrics_by["mean"]["wape"],
        "wape_harmonic": metrics_by["harmonic"]["wape"],
        "wape_gain_ma_vs_last": gain_vs_last,
        "last_origin_index": int(last["origin"]),
        "last_actual": [float(x) for x in last["actual"]],
        "last_ma": [float(x) for x in last["ma"]],
        "last_last_value": [float(x) for x in last["last"]],
        "note": (
            "On short weekly snapshot diffs, moving-average is the primary incidence model; "
            "harmonic regression is reported for completeness and may underperform on bursty series."
        ),
    }


def bootstrap_primary_wape(y: np.ndarray, horizon: int = 4, min_train: int = 8, n_boot: int = 400, seed: int = 0):
    rng = np.random.default_rng(seed)
    base = rolling_origin_forecast(y, horizon=horizon, min_train=min_train)
    if base is None:
        return None
    wapes = []
    gains = []
    n = len(y)
    for _ in range(n_boot):
        noise = rng.choice(y, size=n, replace=True)
        synth = np.clip(0.75 * y + 0.25 * noise, 0, None)
        r = rolling_origin_forecast(synth, horizon=horizon, min_train=min_train)
        if r is not None:
            wapes.append(r["wape_primary"])
            gains.append(r["wape_gain_ma_vs_last"])
    lo, hi = np.percentile(wapes, [2.5, 97.5]) if wapes else (float("nan"), float("nan"))
    glo, ghi = np.percentile(gains, [2.5, 97.5]) if gains else (float("nan"), float("nan"))
    base["wape_primary_ci95"] = {"lo": float(lo), "hi": float(hi)}
    base["wape_gain_ma_vs_last_ci95"] = {"lo": float(glo), "hi": float(ghi)}
    return base


def run_incidence_study(openfda_dir, shortsupply_dir, seed: int = 0):
    rows = load_openfda_rows(openfda_dir)
    snaps = load_shortsupply_snapshots(shortsupply_dir)
    weekly = weekly_new_keys_from_snapshots(snaps)
    if not weekly:
        raise RuntimeError("No weekly incidence series from ShortSupply snapshots")

    all_dates = sorted({d for pts in weekly.values() for d, _ in pts})
    total = []
    for d in all_dates:
        s = 0.0
        for cat, pts in weekly.items():
            m = {dd: vv for dd, vv in pts}
            s += m.get(d, 0.0)
        total.append((d, s))

    dates, y_total = _series_to_array(total)
    min_train = max(6, len(y_total) // 2)
    total_eval = bootstrap_primary_wape(y_total, horizon=4, min_train=min_train, seed=seed)

    cat_sizes = {c: sum(v for _, v in pts) for c, pts in weekly.items()}
    top_cats = [c for c, _ in sorted(cat_sizes.items(), key=lambda kv: -kv[1])[:8]]
    per_cat = {}
    for cat in top_cats:
        dcat, ycat = _series_to_array(weekly[cat])
        m = {d: v for d, v in zip(dcat, ycat)}
        y = np.array([m.get(d, 0.0) for d in all_dates], float)
        ev = rolling_origin_forecast(y, horizon=4, min_train=min_train)
        if ev is not None:
            per_cat[cat] = {
                "wape_ma": ev["wape_primary"],
                "wape_last": ev["wape_last_value"],
                "wape_gain_ma_vs_last": ev["wape_gain_ma_vs_last"],
                "n_origins": ev["n_origins"],
            }

    monthly = monthly_new_postings_openfda(rows, start=date(2022, 1, 1))
    months = sorted({m for cat in monthly.values() for m in cat})
    y_month = np.array([sum(monthly[c].get(m, 0) for c in monthly) for m in months], float)
    monthly_eval = rolling_origin_forecast(
        y_month, horizon=3, min_train=max(12, len(y_month) // 2)
    )

    return {
        "task": "shortage_incidence_forecasting",
        "shortsupply_weekly_total": {
            "n_weeks": len(dates),
            "date_start": dates[0].isoformat() if dates else None,
            "date_end": dates[-1].isoformat() if dates else None,
            "mean_new_keys_per_week": float(y_total.mean()) if len(y_total) else None,
            "evaluation": total_eval,
            "series": [{"date": d.isoformat(), "new_keys": float(v)} for d, v in zip(dates, y_total)],
        },
        "shortsupply_weekly_top_categories": per_cat,
        "openfda_monthly_new_postings_2022plus": {
            "n_months": len(months),
            "months": months,
            "evaluation": monthly_eval,
            "limitation": (
                "openFDA removes many resolved shortages after ~6 months; "
                "monthly incidence reconstructed from surviving records is biased for older months. "
                "Primary incidence evidence uses ShortSupply snapshot diffs."
            ),
        },
        "openfda_status_counts": {
            k: int(sum(1 for r in rows if r["status"] == k))
            for k in sorted({r["status"] for r in rows})
        },
        "openfda_n_records": len(rows),
    }, {"dates": dates, "y_total": y_total, "weekly": weekly}
