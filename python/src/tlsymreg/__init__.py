"""tlsymreg -- Transfer learning for semantic similarity via symbolic regression."""

from __future__ import annotations

from . import baselines, data, expression, ga, metrics, transfer
from .baselines import all_baselines, best_single_measure, linear_regression
from .data import Dataset, load, load_all, load_file
from .expression import Formula, evaluate_genes, predict
from .ga import GAConfig, RunResult, evolve, fitness, predict_all
from .metrics import all_metrics, mse, pearson, spearman
from .transfer import TransferResult, transfer_experiment, train_source

__version__ = "0.1.0"

__all__ = [
    "baselines", "data", "expression", "ga", "metrics", "transfer",
    "all_baselines", "best_single_measure", "linear_regression",
    "Dataset", "load", "load_all", "load_file",
    "Formula", "evaluate_genes", "predict",
    "GAConfig", "RunResult", "evolve", "fitness", "predict_all",
    "all_metrics", "mse", "pearson", "spearman",
    "TransferResult", "transfer_experiment", "train_source",
    "__version__",
]
