"""Lightweight ranking / classification metrics (numpy only)."""
from __future__ import annotations

import numpy as np


def _ranks_for_ties(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=float)
    # average ties
    sorted_scores = scores[order]
    i = 0
    n = len(scores)
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            avg = 0.5 * (ranks[order[i]] + ranks[order[j]])
            ranks[order[i : j + 1]] = avg
        i = j + 1
    return ranks


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, float)
    n_pos = int(y.sum())
    n_neg = int((1 - y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _ranks_for_ties(s)
    sum_ranks_pos = ranks[y == 1].sum()
    return float((sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, float)
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s)
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    precision = tp / np.maximum(tp + fp, 1)
    return float((precision * y_sorted).sum() / n_pos)


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, float)
    k = min(int(k), len(y))
    if k <= 0:
        return float("nan")
    order = np.argsort(-s)[:k]
    return float(y[order].mean())


def brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    y = np.asarray(y_true, float)
    p = np.asarray(probs, float)
    return float(np.mean((p - y) ** 2))


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, float)
    if len(values) == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan")}
    boots = []
    for _ in range(n_boot):
        sample = values[rng.integers(0, len(values), len(values))]
        boots.append(np.nanmean(sample))
    lo, hi = np.nanpercentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"mean": float(np.nanmean(values)), "lo": float(lo), "hi": float(hi)}


def bootstrap_metric(y_true, scores, fn, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, float)
    point = fn(y, s)
    boots = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        boots.append(fn(y[idx], s[idx]))
    lo, hi = np.nanpercentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def sigmoid(x):
    x = np.clip(x, -35, 35)
    return 1.0 / (1.0 + np.exp(-x))


def fit_logistic_ridge(X: np.ndarray, y: np.ndarray, l2: float = 1.0, n_iter: int = 40):
    """Binary logistic regression with L2 penalty via IRLS / Newton steps."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, p = X.shape
    w = np.zeros(p)
    for _ in range(n_iter):
        eta = X @ w
        p_hat = sigmoid(eta)
        w_diag = p_hat * (1 - p_hat) + 1e-6
        grad = X.T @ (p_hat - y) + l2 * w
        H = X.T @ (X * w_diag[:, None]) + l2 * np.eye(p)
        step = np.linalg.solve(H, grad)
        w = w - step
        if np.linalg.norm(step) < 1e-8:
            break
    return w


def predict_proba(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    return sigmoid(np.asarray(X, float) @ np.asarray(w, float))
