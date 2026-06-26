"""Genetic algorithm for evolving symbolic similarity models.

Faithful Python port of ``Algorithm.java``, ``Population.java``,
``Individual.java`` and ``FitnessCalc.java``.  The fitness of a chromosome is
the Pearson correlation between its predicted similarities and the human gold
scores on the training set.

Differences from the Java engine (all documented and behaviour-preserving):

* A user-supplied ``seed`` makes runs reproducible (the Java code used an
  unseeded RNG).
* A fitness cache avoids re-evaluating identical chromosomes; this is a pure
  speed-up and does not change results.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .data import Dataset
from .expression import GENE_COUNT, Formula, predict
from .metrics import pearson


@dataclass
class GAConfig:
    """Genetic-algorithm hyper-parameters (defaults mirror the paper)."""

    population_size: int = 25
    max_generations: int = 300
    crossover_rate: float = 0.7
    mutation_rate: float = 0.2
    tournament_size: int = 5
    elitism: bool = True
    gene_max: int = 6  # genes are drawn from 0..gene_max (Java nextInt(7))


@dataclass
class RunResult:
    """Outcome of one GA run."""

    best_genes: List[int]
    best_fitness: float
    train_history: List[float] = field(repr=False, default_factory=list)
    val_history: List[float] = field(repr=False, default_factory=list)
    best_val_fitness: float = 0.0
    generations: int = 0
    runtime_s: float = 0.0
    evaluations: int = 0
    seed_genes: Optional[List[int]] = field(repr=False, default=None)

    @property
    def formula(self) -> Formula:
        return Formula(list(self.best_genes))


def predict_all(genes: Sequence[int], dataset: Dataset) -> np.ndarray:
    """Vector of predicted similarities for every pair in ``dataset``."""
    return np.array([predict(genes, ops) for ops in dataset.operands], dtype=float)


def fitness(genes: Sequence[int], dataset: Dataset) -> float:
    """Pearson correlation of the model's predictions with the gold scores."""
    return pearson(predict_all(genes, dataset), dataset.gold)


def random_genes(rng: random.Random, gene_max: int = 6) -> List[int]:
    return [rng.randint(0, gene_max) for _ in range(GENE_COUNT)]


class _Cache:
    """Memoises fitness by gene tuple for one (training) dataset."""

    def __init__(self, dataset: Dataset):
        self.dataset = dataset
        self._store: Dict[Tuple[int, ...], float] = {}
        self.calls = 0

    def fitness(self, genes: Sequence[int]) -> float:
        key = tuple(genes)
        val = self._store.get(key)
        if val is None:
            self.calls += 1
            val = fitness(genes, self.dataset)
            self._store[key] = val
        return val


def _tournament(pop: List[List[int]], cache: _Cache, rng: random.Random,
                size: int) -> List[int]:
    best = None
    best_fit = -np.inf
    for _ in range(size):
        cand = pop[rng.randrange(len(pop))]
        f = cache.fitness(cand)
        if f >= best_fit:
            best_fit = f
            best = cand
    return list(best)


def _crossover(p1: Sequence[int], p2: Sequence[int], rng: random.Random,
               rate: float) -> List[int]:
    return [p1[i] if rng.random() <= rate else p2[i] for i in range(GENE_COUNT)]


def _mutate(genes: List[int], rng: random.Random, rate: float, gene_max: int) -> None:
    for i in range(GENE_COUNT):
        if rng.random() <= rate:
            genes[i] = rng.randint(0, gene_max)


def evolve(
    train: Dataset,
    validation: Optional[Dataset] = None,
    seed_genes: Optional[Sequence[int]] = None,
    config: Optional[GAConfig] = None,
    seed: Optional[int] = 0,
    verbose: bool = False,
) -> RunResult:
    """Evolve a symbolic similarity model on ``train``.

    Parameters
    ----------
    train, validation :
        Training set (fitness is measured here) and optional validation set
        (tracked but never optimised on -- this is the held-out target used for
        cross-corpus transfer).
    seed_genes :
        If given, this chromosome is transplanted into slot 0 of the initial
        population (warm-start transfer); the rest is random.
    config :
        :class:`GAConfig` hyper-parameters.
    seed :
        RNG seed for reproducibility.
    """
    cfg = config or GAConfig()
    rng = random.Random(seed)
    cache = _Cache(train)

    # --- initial population ------------------------------------------------ #
    pop: List[List[int]] = []
    if seed_genes is not None:
        pop.append(list(seed_genes))
    while len(pop) < cfg.population_size:
        pop.append(random_genes(rng, cfg.gene_max))

    best_genes = list(pop[0])
    best_fit = cache.fitness(best_genes)
    best_val = -np.inf
    train_hist: List[float] = []
    val_hist: List[float] = []

    t0 = time.perf_counter()
    for gen in range(cfg.max_generations):
        # fittest of the current generation
        fittest = max(pop, key=cache.fitness)
        f_train = cache.fitness(fittest)
        train_hist.append(f_train)
        if f_train > best_fit:
            best_fit = f_train
            best_genes = list(fittest)
        if validation is not None:
            f_val = pearson(predict_all(fittest, validation), validation.gold)
            val_hist.append(f_val)
            best_val = max(best_val, f_val)
        if verbose:
            msg = f"gen {gen + 1:3d}  train={f_train:.4f}"
            if validation is not None:
                msg += f"  val={val_hist[-1]:.4f}"
            print(msg)

        # --- produce next generation --------------------------------------- #
        new_pop: List[List[int]] = []
        if cfg.elitism:
            new_pop.append(list(fittest))
        while len(new_pop) < cfg.population_size:
            p1 = _tournament(pop, cache, rng, cfg.tournament_size)
            p2 = _tournament(pop, cache, rng, cfg.tournament_size)
            new_pop.append(_crossover(p1, p2, rng, cfg.crossover_rate))
        start = 1 if cfg.elitism else 0
        for i in range(start, len(new_pop)):
            _mutate(new_pop[i], rng, cfg.mutation_rate, cfg.gene_max)
        pop = new_pop

    runtime = time.perf_counter() - t0
    return RunResult(
        best_genes=best_genes,
        best_fitness=best_fit,
        train_history=train_hist,
        val_history=val_hist,
        best_val_fitness=(best_val if validation is not None else 0.0),
        generations=cfg.max_generations,
        runtime_s=runtime,
        evaluations=cache.calls,
        seed_genes=list(seed_genes) if seed_genes is not None else None,
    )
