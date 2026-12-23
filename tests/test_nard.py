"""Analytic checks of feature selection and network estimation."""

import numpy as np
import pytest
from scipy.linalg import hadamard
from sklearn.exceptions import ConvergenceWarning, NotFittedError

from nard.linear_model import NARDRegressor

SOLVERS = ("basic", "sequential", "surrogate", "hybrid")


@pytest.mark.parametrize("solver", SOLVERS)
def test_orthogonal_design(solver):
    """Two independent output pairs with opposite residual correlations."""
    H = hadamard(32).astype(float)
    X = H[:, 1:4]
    B = np.array([[1, 1, 0, 0], [0, 0, 0.65, -0.65], [0, 0, 0, 0]])
    edges = np.diag([1, 0, -1], 1)
    signs = edges + edges.T
    L = np.linalg.cholesky(np.eye(4) + 0.35 * signs)
    Y = X @ B + H[:, 4:8] @ L.T
    fit = NARDRegressor(
        solver,
        network_penalty=0.1,
        fit_intercept=False,
        alpha_max=1000,
        tol=1e-12,
        network_tol=1e-10,
    ).fit(X, Y)
    assert fit.network_converged_ and fit.converged_
    np.testing.assert_array_equal(fit.active_set_, [0, 1])

    # X.T @ X = n I and the graphical lasso soft-thresholds each pair by 0.1.
    # u_j = 1 + n g_j has an independent optimum along each signal direction.
    n, m = Y.shape
    residual = (1 + fit.covariance_floor) * np.eye(m) + 0.25 * signs
    energy = np.diag(B @ np.linalg.solve(residual, B.T))
    u = np.maximum(1, (n - m) * energy / m)
    covariance = residual + B.T @ (B / u[:, None])
    np.testing.assert_allclose(fit.feature_variance_, (u - 1) / n, atol=1e-6)
    np.testing.assert_allclose(fit.coef_.T, B * (1 - 1 / u[:, None]), atol=1e-6)
    np.testing.assert_allclose(fit.precision_, np.linalg.inv(covariance), atol=1e-6)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("penalize", [False, True])
def test_diagonal_certificate_at_exact_boundary(solver, penalize):
    X = np.zeros((4, 1))
    Y = np.array(
        [[1.0, 1.0, 0.0], [-1.0, -1.0, 0.0], [0.0, 1.0, 1.0], [0.0, -1.0, -1.0]]
    )
    m = NARDRegressor(solver, network_penalty=0.5, penalize_diagonal=penalize).fit(X, Y)
    expected = np.mean(Y**2, axis=0) + m.covariance_floor + 0.5 * penalize
    assert m.network_n_iter_ == 0 and m.network_dual_gap_ == 0
    assert m.converged_ and m.network_converged_ and not m.get_support().any()
    np.testing.assert_allclose(m.covariance_, np.diag(expected))
    np.testing.assert_allclose(m.precision_, np.diag(1 / expected))
    assert m.network_inverse_error_ < 1e-12


@pytest.mark.parametrize("penalize", [False, True])
def test_two_outputs_below_diagonal_threshold(penalize):
    X = np.zeros((4, 1))
    Y = np.array([[1.0, 1.0], [-1.0, -1.0], [0.0, 1.0], [0.0, -1.0]])
    m = NARDRegressor(network_penalty=0.4, penalize_diagonal=penalize).fit(X, Y)
    expected = np.array([[0.5, 0.1], [0.1, 1.0]]) + (1e-8 + 0.4 * penalize) * np.eye(2)
    np.testing.assert_allclose(m.covariance_, expected, atol=1e-12)
    np.testing.assert_allclose(m.precision_, np.linalg.inv(expected), atol=1e-12)
    assert m.network_n_iter_ > 0 and m.network_inverse_error_ < 1e-10


def test_invalid_initialization_clears_previous_result():
    rng = np.random.default_rng(4)
    X, Y = rng.normal(size=(35, 2)), rng.normal(size=(35, 2))
    m = NARDRegressor(network_penalty=0.1, max_iter=5000).fit(X, Y)
    with pytest.raises(ValueError, match="initial_precision"):
        m.fit(X, Y, initial_precision=np.eye(2))
    with pytest.raises(NotFittedError):
        m.predict(X)


def test_explicit_outer_budget_still_warns():
    rng = np.random.default_rng(17)
    X, Y = rng.normal(size=(15, 4)), rng.normal(size=(15, 2))
    with pytest.warns(ConvergenceWarning):
        m = NARDRegressor(network_penalty=1.0, max_iter=1).fit(X, Y)
    assert m.stop_reason_ == "max_iter" and not m.converged_ and m.network_converged_


@pytest.mark.parametrize("solver", SOLVERS)
def test_m1_network_penalty_inactive(solver):
    rng = np.random.default_rng(4)
    X = rng.normal(size=(40, 2))
    y = X @ np.array([[1.0], [-0.5]]) + 0.3 * rng.normal(size=(40, 1))
    ref = NARDRegressor(solver).fit(X, y)
    m = NARDRegressor(solver, network_penalty=1e4).fit(X, y)
    assert m.network_dual_gap_ == 0 and m.network_n_iter_ == 0
    assert m.converged_ and m.predict(X).shape == (40, 1)
    np.testing.assert_allclose(m.predict(X, True), ref.predict(X, True))
    np.testing.assert_allclose(m.precision_, ref.precision_)


def test_surrogate_checks_inactive_features_at_fixed_curvature():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 3))
    Y = X[:, :2] + rng.normal(size=(30, 2))
    model = NARDRegressor("surrogate", network_penalty=0.1, record_history=True).fit(
        X, Y
    )
    assert model.converged_ and model.active_set_.size < X.shape[1]
    rho = np.linalg.norm(X - X.mean(0), 2) ** 2
    np.testing.assert_allclose([step["rho"] for step in model.history_], rho)
    removed = (X - X.mean(0))[:, ~model.get_support()]
    q = removed.T @ (Y - model.predict(X))
    ratios = np.sum((q @ model.precision_) * q, axis=1) / (Y.shape[1] * rho)
    assert ratios.max() <= 1 + model.tol
    assert model.inactive_residual_ <= model.tol
