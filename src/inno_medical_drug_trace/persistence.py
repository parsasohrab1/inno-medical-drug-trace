"""Short-horizon FDA shortage resolution / persistence ranking on ShortSupply snapshots."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, timedelta

import numpy as np

from . import metrics
from .fda_data import availability_severity, load_shortsupply_snapshots


HORIZONS = (14, 28)


def _company_counts(rows: dict[str, dict]) -> Counter:
    return Counter(r["company_name"] or "Unknown" for r in rows.values())


def _category_counts(rows: dict[str, dict]) -> Counter:
    return Counter(r["therapeutic_category"] for r in rows.values())


def build_features(row: dict, company_n: Counter, cat_n: Counter, as_of: date) -> dict:
    age = row.get("age_days")
    if age is None and row.get("initial_posting_date"):
        age = max((as_of - date.fromisoformat(row["initial_posting_date"])).days, 0)
    age = float(age if age is not None else 365.0)
    company = row.get("company_name") or "Unknown"
    cat = row.get("therapeutic_category") or "Unknown"
    avail = row.get("availability") or "unknown"
    form = (row.get("dosage_form") or "Unknown").lower()
    return {
        "intercept": 1.0,
        "log_age": float(np.log1p(age)),
        "avail_sev": availability_severity(avail),
        "unavailable": 1.0 if avail == "unavailable" else 0.0,
        "limited": 1.0 if avail == "limited" else 0.0,
        "available": 1.0 if avail == "available" else 0.0,
        "company_share": float(company_n[company]) / max(sum(company_n.values()), 1),
        "category_share": float(cat_n[cat]) / max(sum(cat_n.values()), 1),
        "injectable": 1.0 if any(k in form for k in ("inject", "iv", "intravenous", "syringe")) else 0.0,
        "tablet_oral": 1.0 if any(k in form for k in ("tablet", "capsule", "oral")) else 0.0,
    }


FEATURE_NAMES = [
    "intercept",
    "log_age",
    "avail_sev",
    "unavailable",
    "limited",
    "available",
    "company_share",
    "category_share",
    "injectable",
    "tablet_oral",
]


def label_resolved_or_gone(future_rows: dict, key: str) -> int:
    """1 if listing is no longer Current at horizon (resolved, discontinued, or removed)."""
    fut = future_rows.get(key)
    if fut is None:
        return 1
    return 0 if fut["status"] == "current" else 1


def nearest_snapshot(snaps: list[tuple[date, dict]], target: date, max_lag_days: int = 3):
    best = None
    best_abs = None
    for d, rows in snaps:
        lag = abs((d - target).days)
        if best_abs is None or lag < best_abs:
            best_abs = lag
            best = (d, rows)
    if best is None or best_abs is None or best_abs > max_lag_days:
        return None
    return best


def build_cases(snaps: list[tuple[date, dict]], horizon_days: int) -> list[dict]:
    cases = []
    for as_of, rows in snaps:
        target = as_of + timedelta(days=horizon_days)
        future = nearest_snapshot(snaps, target, max_lag_days=3)
        if future is None:
            continue
        fut_date, fut_rows = future
        company_n = _company_counts(rows)
        cat_n = _category_counts(rows)
        for key, row in rows.items():
            if row["status"] != "current":
                continue
            feats = build_features(row, company_n, cat_n, as_of)
            y_resolve = label_resolved_or_gone(fut_rows, key)
            cases.append(
                {
                    "key": key,
                    "origin": as_of.isoformat(),
                    "horizon_days": horizon_days,
                    "future_date": fut_date.isoformat(),
                    "y_resolve": y_resolve,
                    "y_persist": 1 - y_resolve,
                    "features": feats,
                    "generic_name": row.get("generic_name"),
                    "therapeutic_category": row.get("therapeutic_category"),
                    "availability": row.get("availability"),
                    "age_days": row.get("age_days"),
                }
            )
    return cases


def cases_to_xy(cases: list[dict], label_key: str = "y_resolve"):
    X = np.array([[c["features"][n] for n in FEATURE_NAMES] for c in cases], float)
    y = np.array([c[label_key] for c in cases], int)
    origins = np.array([c["origin"] for c in cases])
    return X, y, origins


def standardize_train_apply(X_train: np.ndarray, X_other: np.ndarray):
    """Standardize continuous columns; leave intercept (col 0) and binary-ish cols untouched-ish.

    Simple approach: z-score all columns except intercept.
    """
    mu = X_train.copy()
    mean = mu.mean(axis=0)
    std = mu.std(axis=0)
    std[std < 1e-6] = 1.0
    mean[0] = 0.0
    std[0] = 1.0
    return (X_train - mean) / std, (X_other - mean) / std, mean, std


def evaluate_scores(y, scores, seed: int = 0):
    return {
        "n": int(len(y)),
        "prevalence": float(np.mean(y)) if len(y) else float("nan"),
        "auroc": metrics.bootstrap_metric(y, scores, metrics.roc_auc, seed=seed),
        "ap": metrics.bootstrap_metric(y, scores, metrics.average_precision, seed=seed + 1),
        "precision_at_50": float(metrics.precision_at_k(y, scores, 50)),
        "precision_at_100": float(metrics.precision_at_k(y, scores, 100)),
        "brier": float(metrics.brier_score(y, np.clip(scores, 0, 1))),
    }


def walk_forward_eval(cases: list[dict], min_train_origins: int = 4, seed: int = 0):
    """Train on earlier origin weeks; score later weeks (temporal held-out).

    Primary label: resolution/delisting within horizon (rare). Persistence risk score = 1 - p_resolve.
    """
    X, y, origins = cases_to_xy(cases, label_key="y_resolve")
    uniq = sorted(set(origins.tolist()))
    if len(uniq) < min_train_origins + 1:
        raise RuntimeError(
            f"Need at least {min_train_origins + 1} origin weeks with paired horizons; got {len(uniq)}"
        )

    pred_resolve = np.full(len(y), np.nan)
    age_score = np.full(len(y), np.nan)  # higher age -> lower resolution chance -> invert for resolve score
    avail_score = np.full(len(y), np.nan)
    used_test_origins = []

    for i in range(min_train_origins, len(uniq)):
        train_set = set(uniq[:i])
        test_origin = uniq[i]
        tr = np.array([o in train_set for o in origins])
        te = origins == test_origin
        if tr.sum() < 50 or te.sum() < 20:
            continue
        Xtr, Xte, _, _ = standardize_train_apply(X[tr], X[te])
        w = metrics.fit_logistic_ridge(Xtr, y[tr], l2=1.0)
        pred_resolve[te] = metrics.predict_proba(Xte, w)
        # baselines for resolution: younger listings & more-available more likely to resolve
        age_score[te] = -X[te][:, FEATURE_NAMES.index("log_age")]
        avail_score[te] = -X[te][:, FEATURE_NAMES.index("avail_sev")]
        used_test_origins.append(test_origin)

    mask = ~np.isnan(pred_resolve)
    if mask.sum() == 0:
        raise RuntimeError("No walk-forward test rows produced")

    y_te = y[mask]
    p_res = pred_resolve[mask]
    p_persist = 1.0 - p_res
    y_persist = 1 - y_te

    out = {
        "protocol": "walk_forward_temporal",
        "label_primary": "resolved_or_delisted_within_horizon",
        "train_min_origins": min_train_origins,
        "test_origins": used_test_origins,
        "n_test": int(mask.sum()),
        "resolution_model_logistic_ridge": evaluate_scores(y_te, p_res, seed=seed),
        "resolution_baseline_younger_age": evaluate_scores(y_te, age_score[mask], seed=seed + 10),
        "resolution_baseline_less_severe_availability": evaluate_scores(
            y_te, avail_score[mask], seed=seed + 20
        ),
        "resolution_baseline_prevalence": evaluate_scores(
            y_te, np.full(mask.sum(), float(y_te.mean())), seed=seed + 30
        ),
        "persistence_risk_from_model": evaluate_scores(y_persist, p_persist, seed=seed + 40),
    }
    last = uniq[-1]
    tr_final = origins != last
    Xtr, Xte, _, _ = standardize_train_apply(X[tr_final], X[origins == last])
    w_final = metrics.fit_logistic_ridge(Xtr, y[tr_final], l2=1.0)
    out["coefficients_standardized"] = {n: float(v) for n, v in zip(FEATURE_NAMES, w_final)}
    out["heldout_last_origin_resolution"] = {
        "origin": last,
        "model": evaluate_scores(
            y[origins == last], metrics.predict_proba(Xte, w_final), seed=seed + 50
        ),
    }
    return out, {
        "y_resolve": y_te,
        "scores_model_resolve": p_res,
        "scores_age_resolve": age_score[mask],
        "scores_avail_resolve": avail_score[mask],
        "y_persist": y_persist,
        "scores_model_persist": p_persist,
    }


def category_incidence_ranking(snaps: list[tuple[date, dict]], horizon_snapshots: int = 1):
    """Each week, rank therapeutic categories by recent risk features; label = next-period new keys."""
    if len(snaps) < horizon_snapshots + 3:
        return {"error": "insufficient_snapshots"}

    # Precompute new keys per category between consecutive snapshots
    new_by_step = []
    prev_keys = set(snaps[0][1].keys())
    for i in range(1, len(snaps)):
        d, rows = snaps[i]
        keys = set(rows.keys())
        counts = Counter()
        for k in keys - prev_keys:
            counts[rows[k]["therapeutic_category"]] += 1
        new_by_step.append((d, counts))
        prev_keys = keys

    results_rows = []
    # For snapshot index i (features from snaps[i]), predict new keys at step i->i+1 encoded in new_by_step[i]
    for i in range(1, len(snaps) - 1):
        as_of, rows = snaps[i]
        # recent new keys from previous step
        prev_new = new_by_step[i - 1][1]
        fut_new = new_by_step[i][1]
        cat_n = _category_counts(rows)
        company_n = _company_counts(rows)
        # per-category features among current listings
        cats = sorted(set(cat_n) | set(prev_new) | set(fut_new))
        feats = []
        labels = []
        for cat in cats:
            members = [r for r in rows.values() if r["therapeutic_category"] == cat and r["status"] == "current"]
            if not members and fut_new.get(cat, 0) == 0 and prev_new.get(cat, 0) == 0:
                continue
            unavail = np.mean([1.0 if m["availability"] == "unavailable" else 0.0 for m in members]) if members else 0.0
            mean_age = np.mean([m["age_days"] or 0 for m in members]) if members else 0.0
            share = cat_n[cat] / max(sum(cat_n.values()), 1)
            recent = float(prev_new.get(cat, 0))
            # Primary transparent score: recent incidence (persistence of category bursts)
            score_recent = recent
            score_blend = recent + 0.15 * (100 * share) + 0.10 * (10 * unavail)
            feats.append((cat, score_recent, score_blend, recent, share, unavail, mean_age))
            labels.append(float(fut_new.get(cat, 0)))
        if len(feats) < 5:
            continue
        y = np.array(labels, float)
        scores_recent = np.array([f[1] for f in feats], float)
        scores_blend = np.array([f[2] for f in feats], float)

        def _spearman(scores):
            if np.allclose(scores, scores[0]) or np.allclose(y, y[0]):
                return float("nan")
            rs = np.argsort(np.argsort(scores))
            ry = np.argsort(np.argsort(y))
            return float(np.corrcoef(rs, ry)[0, 1])

        def _p_at_3(scores):
            top_s = set(np.argsort(-scores)[:3])
            top_y = set(np.argsort(-y)[:3])
            return len(top_s & top_y) / 3.0

        results_rows.append(
            {
                "origin": as_of.isoformat(),
                "n_categories": len(feats),
                "spearman_recent": _spearman(scores_recent),
                "spearman_blend": _spearman(scores_blend),
                "precision_at_3_recent": _p_at_3(scores_recent),
                "precision_at_3_blend": _p_at_3(scores_blend),
                "max_true_new": float(y.max()),
            }
        )
    if not results_rows:
        return {"error": "no_category_rows"}
    spear = np.array([r["spearman_recent"] for r in results_rows], float)
    p3 = np.array([r["precision_at_3_recent"] for r in results_rows], float)
    return {
        "task": "category_next_week_incidence_ranking",
        "n_origins": len(results_rows),
        "mean_spearman": float(np.nanmean(spear)),
        "mean_precision_at_3": float(np.nanmean(p3)),
        "mean_spearman_blend": float(np.nanmean([r["spearman_blend"] for r in results_rows])),
        "mean_precision_at_3_blend": float(np.nanmean([r["precision_at_3_blend"] for r in results_rows])),
        "spearman_ci95": metrics.bootstrap_ci(spear, seed=1),
        "precision_at_3_ci95": metrics.bootstrap_ci(p3, seed=2),
        "per_origin": results_rows,
        "baseline_note": (
            "Primary category score = prior-week new-key count (recent incidence). "
            "Blend score adds active-list share and unavailable fraction."
        ),
    }


def run_persistence_study(shortsupply_dir, horizons=HORIZONS, seed: int = 0):
    snaps = load_shortsupply_snapshots(shortsupply_dir)
    results = {
        "task": "short_horizon_shortage_resolution_and_persistence_ranking",
        "snapshot_dates": [d.isoformat() for d, _ in snaps],
        "n_snapshots": len(snaps),
        "horizons": {},
        "category_incidence_ranking": category_incidence_ranking(snaps),
    }
    figure_payload = {}
    for h in horizons:
        cases = build_cases(snaps, h)
        if len(cases) < 100:
            results["horizons"][str(h)] = {"error": "insufficient_cases", "n_cases": len(cases)}
            continue
        summary, fig = walk_forward_eval(cases, min_train_origins=4, seed=seed + h)
        summary["n_cases_total"] = len(cases)
        by_origin = defaultdict(list)
        for c in cases:
            by_origin[c["origin"]].append(c["y_resolve"])
        summary["resolution_prevalence_by_origin"] = {
            k: float(np.mean(v)) for k, v in sorted(by_origin.items())
        }
        results["horizons"][str(h)] = summary
        figure_payload[str(h)] = fig
    return results, figure_payload
