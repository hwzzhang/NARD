"""Prediction when no input or kernel centre is selected."""

import numpy as np
import pytest
from scipy.linalg import hadamard

from nard.linear_model import ARDRegressor, NARDRegressor, RVMRegressor


def problem():
    H = hadamard(16).astype(float)
    return H[:, 1:4], 2.0 + H[:, 5] / 8, H[:, 6]


@pytest.mark.parametrize(
    "solver", ["em", "mackay", "minmin", "reweighted_l1", "sequential"]
)
def test_ard_fits_empty_support_with_nonconstant_response(solver):
    X, y, _ = problem()
    prune = None if solver in ("reweighted_l1", "sequential") else 1.0
    m = ARDRegressor(solver, noise_variance=1.0, prune_threshold=prune).fit(X, y)
    assert m.converged_ and m.active_set_.size == 0
    assert not m.get_support().any()
    assert m.posterior_covariance_.shape == (0, 0)
    np.testing.assert_array_equal(m.coef_, np.zeros(X.shape[1]))
    mean, std = m.predict(X[:3] * 5, return_std=True)
    np.testing.assert_allclose(mean, 2.0)
    np.testing.assert_allclose(std, 1.0)
    expected = len(y) * np.log(2 * np.pi) + np.sum((y - 2) ** 2)
    assert m.evidence_ == pytest.approx(-0.5 * expected)


@pytest.mark.parametrize("kernel", ["linear", "rbf"])
def test_rvm_fits_without_centres(kernel):
    X, y, _ = problem()
    m = RVMRegressor(kernel, noise_variance=1.0).fit(X, y)
    assert m.converged_ and m.relevance_indices_.size == 0
    assert m.relevance_vectors_.shape == (0, X.shape[1])
    assert m.posterior_covariance_.shape == (0, 0)
    mean, std = m.predict(X[:3] * 5, return_std=True)
    np.testing.assert_allclose(mean, 2.0)
    np.testing.assert_allclose(std, 1.0)


@pytest.mark.parametrize("solver", ["basic", "sequential", "surrogate", "hybrid"])
def test_multioutput_empty_support(solver):
    X, y, z = problem()
    Y = np.column_stack([y, z])
    m = NARDRegressor(solver, network_penalty=0.04).fit(X, Y)
    assert m.converged_ and m.network_converged_ and m.active_set_.size == 0
    V = np.diag(Y.var(axis=0) + m.covariance_floor)
    np.testing.assert_allclose(m.covariance_, V, atol=1e-12)
    mean, std = m.predict(X[:3], return_std=True)
    np.testing.assert_allclose(mean, np.tile(Y.mean(axis=0), (3, 1)))
    np.testing.assert_allclose(std**2, np.tile(V.diagonal(), (3, 1)))
