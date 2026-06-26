"""Tests for the genetic algorithm, data loading and transfer workflows."""

import pytest

from tlsymreg import data
from tlsymreg.ga import GAConfig, evolve, fitness, predict_all, random_genes
from tlsymreg.transfer import transfer_experiment


@pytest.fixture(scope="module")
def rg():
    return data.load("rg")


@pytest.fixture(scope="module")
def mc():
    return data.load("mc")


def test_datasets_load(rg, mc):
    assert len(rg) == 65  # RG-65
    assert len(mc) == 30  # MC-30
    assert rg.gold.shape[0] == len(rg)
    assert rg.operands_f.shape[1] == 4


def test_predict_all_shape(rg):
    genes = [0, 0, 2, 0, 4, 0, 6, 0, 1, 0, 0, 0, 2, 4, 5]
    preds = predict_all(genes, rg)
    assert preds.shape[0] == len(rg)


def test_fitness_in_range(rg):
    genes = random_genes(__import__("random").Random(1))
    f = fitness(genes, rg)
    assert -1.0 <= f <= 1.0


def test_evolution_improves_or_holds(rg):
    cfg = GAConfig(max_generations=30, population_size=20)
    result = evolve(rg, config=cfg, seed=0)
    # The best-so-far fitness must be non-decreasing across the run.
    assert result.train_history[-1] >= result.train_history[0] - 1e-9
    assert result.best_fitness >= max(result.train_history) - 1e-9
    assert -1.0 <= result.best_fitness <= 1.0


def test_reproducible_with_seed(rg):
    cfg = GAConfig(max_generations=20, population_size=15)
    r1 = evolve(rg, config=cfg, seed=42)
    r2 = evolve(rg, config=cfg, seed=42)
    assert r1.best_genes == r2.best_genes
    assert r1.best_fitness == r2.best_fitness


def test_warm_start_seeds_population(rg):
    cfg = GAConfig(max_generations=10, population_size=12)
    seed_genes = [0, 0, 2, 0, 4, 0, 6, 0, 1, 0, 0, 0, 2, 4, 5]
    result = evolve(rg, seed_genes=seed_genes, config=cfg, seed=0)
    # Warm-started best is at least as good as the transplanted chromosome.
    assert result.best_fitness >= fitness(seed_genes, rg) - 1e-9


def test_transfer_experiment_runs(rg, mc):
    cfg = GAConfig(max_generations=15, population_size=15)
    res = transfer_experiment(rg, mc, config=cfg, seed=0)
    s = res.summary()
    assert s["source"] == "rg" and s["target"] == "mc"
    assert "transfer_gain" in s
    assert isinstance(res.negative_transfer, bool)
