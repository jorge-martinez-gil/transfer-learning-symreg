"""Fair-comparison baselines for semantic-similarity models.

These baselines answer the question *"does symbolic regression actually beat the
simple alternatives?"* — the comparison a reviewer will ask for. They are
computed directly from the four base similarity measures already present in the
data (columns 1–4: ``a, b, c, d``), so no extra resources are needed.

Baselines provided
------------------
* **Single measure** — each base measure used on its own (``a``, ``b``, ``c``,
  ``d``). The *best single measure* is the natural "did we even need to combine
  them?" baseline.
* **Mean / Max / Min** — parameter-free aggregations of the four measures.
* **Linear regression** — the least-squares *linear* combination of the four
  measures (plus an intercept). A strong, interpretable baseline; the evolved
  symbolic model has to justify its non-linear operators (``max``, ``min``,
  ``pow``, division) by beating it.

> The base measures encode whatever upstream methods produced them (lexical,
> knowledge-based or embedding similarities). This module therefore compares the
> *combination* strategy, holding the base measures fixed. It does **not**
> recompute embeddings from raw text — the data ships only the base scores.
>
> Like the genetic algorithm's fitness, these baselines are measured *in-sample*
> on the dataset, so the comparison is apples-to-apples.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .data import Dataset
from .metrics import all_metrics

MEASURE_NAMES: List[str] = ["a", "b", "c", "d"]


def single_measure(dataset: Dataset, index: int) -> np.ndarray:
    """Predictions equal to the raw base measure at ``index`` (0=a … 3=d)."""
    return dataset.operands_f[:, index]


def mean_combination(dataset: Dataset) -> np.ndarray:
    return dataset.operands_f.mean(axis=1)


def max_combination(dataset: Dataset) -> np.ndarray:
    return dataset.operands_f.max(axis=1)


def min_combination(dataset: Dataset) -> np.ndarray:
    return dataset.operands_f.min(axis=1)


def linear_regression(dataset: Dataset) -> Tuple[np.ndarray, np.ndarray]:
    """Least-squares linear combination of the four measures (+ intercept).

    Returns ``(predictions, coefficients)`` where ``coefficients`` has length 5
    (one per measure plus the intercept).
    """
    x = dataset.operands_f
    design = np.column_stack([x, np.ones(x.shape[0])])
    coef, *_ = np.linalg.lstsq(design, dataset.gold, rcond=None)
    return design @ coef, coef


def best_single_measure(dataset: Dataset) -> Tuple[str, Dict[str, float]]:
    """The single base measure with the highest Pearson correlation."""
    best_name, best = None, None
    for i, name in enumerate(MEASURE_NAMES):
        m = all_metrics(single_measure(dataset, i), dataset.gold)
        if best is None or m["pearson"] > best["pearson"]:
            best_name, best = name, m
    return best_name, best


def all_baselines(dataset: Dataset) -> Dict[str, Dict[str, float]]:
    """All baselines for one dataset, as ``{name: {pearson, spearman, mse}}``."""
    out: Dict[str, Dict[str, float]] = {}
    for i, name in enumerate(MEASURE_NAMES):
        out[f"measure_{name}"] = all_metrics(single_measure(dataset, i), dataset.gold)
    out["mean"] = all_metrics(mean_combination(dataset), dataset.gold)
    out["max"] = all_metrics(max_combination(dataset), dataset.gold)
    out["min"] = all_metrics(min_combination(dataset), dataset.gold)
    lin_pred, _ = linear_regression(dataset)
    out["linear"] = all_metrics(lin_pred, dataset.gold)
    return out
