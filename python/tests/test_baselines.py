"""Tests for the baselines module."""

import numpy as np
import pytest

from tlsymreg import data
from tlsymreg import baselines as bl


@pytest.fixture(scope="module")
def rg():
    return data.load("rg")


def test_all_baselines_keys(rg):
    out = bl.all_baselines(rg)
    for key in ["measure_a", "measure_b", "measure_c", "measure_d",
                "mean", "max", "min", "linear"]:
        assert key in out
        assert set(out[key]) == {"pearson", "spearman", "mse"}
        assert -1.0 <= out[key]["pearson"] <= 1.0


def test_best_single_measure(rg):
    name, m = bl.best_single_measure(rg)
    assert name in ("a", "b", "c", "d")
    # The best single measure must be at least as good as every single measure.
    allb = bl.all_baselines(rg)
    singles = [allb[f"measure_{n}"]["pearson"] for n in ("a", "b", "c", "d")]
    assert m["pearson"] == pytest.approx(max(singles))


def test_linear_regression_beats_or_matches_best_single(rg):
    # An in-sample least-squares fit cannot do worse than the best single
    # predictor in terms of R^2 / |Pearson| on the training data.
    _, best = bl.best_single_measure(rg)
    lin_pred, coef = bl.linear_regression(rg)
    from tlsymreg.metrics import pearson
    assert len(coef) == 5
    assert pearson(lin_pred, rg.gold) >= best["pearson"] - 1e-6


def test_single_measure_shapes(rg):
    for i in range(4):
        v = bl.single_measure(rg, i)
        assert v.shape[0] == len(rg)
