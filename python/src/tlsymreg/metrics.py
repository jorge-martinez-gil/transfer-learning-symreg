"""Evaluation metrics for semantic similarity models (NumPy-only)."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def pearson(predicted: Sequence[float], gold: Sequence[float]) -> float:
    """Pearson correlation coefficient; 0.0 when undefined."""
    x = np.asarray(predicted, dtype=float)
    y = np.asarray(gold, dtype=float)
    if x.size < 2 or x.size != y.size:
        return 0.0
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        return 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        sx = x.std()
        sy = y.std()
        if sx == 0.0 or sy == 0.0 or not (np.isfinite(sx) and np.isfinite(sy)):
            return 0.0
        r = float(np.mean((x - x.mean()) * (y - y.mean())) / (sx * sy))
    if not np.isfinite(r):
        return 0.0
    return max(-1.0, min(1.0, r))


def _rankdata(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(a.size, dtype=float)
    sorted_a = a[order]
    i = 0
    n = a.size
    while i < n:
        j = i
        while j + 1 < n and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1
    return ranks


def spearman(predicted: Sequence[float], gold: Sequence[float]) -> float:
    x = np.asarray(predicted, dtype=float)
    y = np.asarray(gold, dtype=float)
    if x.size < 2 or x.size != y.size:
        return 0.0
    return pearson(_rankdata(x), _rankdata(y))


def mse(predicted: Sequence[float], gold: Sequence[float]) -> float:
    x = np.asarray(predicted, dtype=float)
    y = np.asarray(gold, dtype=float)
    return float(np.mean((x - y) ** 2))


def all_metrics(predicted: Sequence[float], gold: Sequence[float]) -> dict:
    return {
        "pearson": pearson(predicted, gold),
        "spearman": spearman(predicted, gold),
        "mse": mse(predicted, gold),
    }
