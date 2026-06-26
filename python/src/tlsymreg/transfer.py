"""High-level transfer-learning workflows.

These helpers implement the two transfer modes from the paper:

* **Mode 1 (warm-start adaptation).** Evolve a model on a *source* benchmark,
  transplant its best chromosome into the initial population of a *target*
  benchmark, and keep evolving.  We compare this against a *target-only* run
  (no transfer) to measure transfer gain and convergence speed-up, and to flag
  negative transfer.
* **Mode 2 (cross-corpus generalisation).** Apply the source model directly to
  the target benchmark with no further training.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .data import Dataset
from .ga import GAConfig, RunResult, evolve, fitness


def generations_to_threshold(history: List[float], target_value: float) -> Optional[int]:
    """First generation index (1-based) whose best fitness reaches ``target_value``.

    Returns ``None`` if the threshold is never reached.
    """
    for i, v in enumerate(history):
        if v >= target_value:
            return i + 1
    return None


@dataclass
class TransferResult:
    """Result of a source -> target transfer experiment."""

    source_key: str
    target_key: str
    source_fitness: float
    target_only: RunResult = field(repr=False)
    transfer: RunResult = field(repr=False)
    cross_corpus_fitness: float = 0.0

    @property
    def transfer_gain(self) -> float:
        """Final-fitness advantage of transfer over the target-only run."""
        return self.transfer.best_fitness - self.target_only.best_fitness

    @property
    def negative_transfer(self) -> bool:
        """True when transfer ends up *worse* than training from scratch."""
        return self.transfer_gain < 0.0

    def speedup(self, fraction: float = 0.99) -> Optional[float]:
        """Convergence speed-up: (target-only gens) / (transfer gens) to reach
        ``fraction`` of the target-only final fitness.

        Returns ``None`` when the threshold is unreachable for either run.
        """
        target_value = fraction * self.target_only.best_fitness
        g_base = generations_to_threshold(self.target_only.train_history, target_value)
        g_xfer = generations_to_threshold(self.transfer.train_history, target_value)
        if not g_base or not g_xfer:
            return None
        return g_base / g_xfer

    def summary(self) -> dict:
        return {
            "source": self.source_key,
            "target": self.target_key,
            "source_fitness": round(self.source_fitness, 4),
            "cross_corpus_fitness": round(self.cross_corpus_fitness, 4),
            "target_only_fitness": round(self.target_only.best_fitness, 4),
            "transfer_fitness": round(self.transfer.best_fitness, 4),
            "transfer_gain": round(self.transfer_gain, 4),
            "negative_transfer": self.negative_transfer,
            "speedup_x": (round(self.speedup(), 2) if self.speedup() else None),
            "target_only_runtime_s": round(self.target_only.runtime_s, 3),
            "transfer_runtime_s": round(self.transfer.runtime_s, 3),
        }


def train_source(source: Dataset, config: Optional[GAConfig] = None,
                 seed: int = 0) -> RunResult:
    """Evolve a model on the source benchmark (Mode 1, step 1)."""
    return evolve(source, config=config, seed=seed)


def transfer_experiment(
    source: Dataset,
    target: Dataset,
    config: Optional[GAConfig] = None,
    seed: int = 0,
    source_result: Optional[RunResult] = None,
) -> TransferResult:
    """Run the full source -> target transfer comparison.

    Steps: (1) evolve on ``source``; (2) evolve on ``target`` from scratch;
    (3) evolve on ``target`` warm-started with the source model; (4) apply the
    source model directly to ``target`` (cross-corpus, no training).
    """
    src = source_result or train_source(source, config, seed)
    target_only = evolve(target, config=config, seed=seed)
    transfer = evolve(target, seed_genes=src.best_genes, config=config, seed=seed)
    cross = fitness(src.best_genes, target)
    return TransferResult(
        source_key=source.key,
        target_key=target.key,
        source_fitness=src.best_fitness,
        target_only=target_only,
        transfer=transfer,
        cross_corpus_fitness=cross,
    )
