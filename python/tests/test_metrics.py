"""Tests for evaluation metrics."""

import numpy as np
import pytest

from tlsymreg import metrics


def test_pearson_perfect_correlation():
    x = [0.1, 0.2, 0.3, 0.4]
    assert metrics.pearson(x, x) == pytest.approx(1.0)


def test_pearson_anticorrelation():
    x = [1, 2, 3, 4]
    y = [4, 3, 2, 1]
    assert metrics.pearson(x, y) == pytest.approx(-1.0)


def test_pearson_zero_variance_returns_zero():
    assert metrics.pearson([0.5, 0.5, 0.5], [1, 2, 3]) == 0.0


def test_spearman_monotone_but_nonlinear():
    x = [1, 2, 3, 4, 5]
    y = [1, 4, 9, 16, 25]  # monotone increasing -> Spearman == 1
    assert metrics.spearman(x, y) == pytest.approx(1.0)


def test_spearman_handles_ties():
    x = [1, 1, 2, 3]
    y = [2, 2, 3, 4]
    # Should not raise and should be a valid correlation in [-1, 1].
    r = metrics.spearman(x, y)
    assert -1.0 <= r <= 1.0


def test_mse():
    assert metrics.mse([1, 2, 3], [1, 2, 3]) == 0.0
    assert metrics.mse([0, 0], [1, 1]) == pytest.approx(1.0)


def test_pearson_matches_numpy_corrcoef():
    rng = np.random.default_rng(0)
    x = rng.random(50)
    y = 0.5 * x + rng.random(50)
    assert metrics.pearson(x, y) == pytest.approx(np.corrcoef(x, y)[0, 1], abs=1e-9)
