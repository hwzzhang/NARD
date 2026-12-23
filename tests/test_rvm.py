"""Check RVM predictions against the full training dictionary."""

import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning, NotFittedError

from nard.linear_model import RVMRegressor


def sample():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(20, 2))
    T = rng.normal(size=(8, 2))
    return X, np.cos(X[:, 0]), T


def test_translated_rbf_training_and_prediction():
    X, y, T = sample()
    X += 1e8
    T += 1e8
    params = dict(gamma=0.5, noise_variance=0.01, tol=1e-7)
    m = RVMRegressor(**params).fit(X, y)
    # Recenter by a representable translation before constructing a second fit.
    origin = X[0]
    other = RVMRegressor(**params).fit(X - origin, y)
    radial = np.exp(-0.5 * np.sum((T[:, None, :] - m.relevance_vectors_) ** 2, axis=2))
    np.testing.assert_allclose(
        m.predict(T), radial @ m.coef_ + m.intercept_, atol=1e-12
    )
    np.testing.assert_array_equal(m.relevance_indices_, other.relevance_indices_)
    np.testing.assert_allclose(
        m.predict(T, True), other.predict(T - origin, True), atol=1e-11
    )


@pytest.mark.parametrize("kernel", ["rbf", "linear"])
@pytest.mark.parametrize(
    "solver", ["em", "mackay", "minmin", "reweighted_l1", "sequential"]
)
def test_dense_kernel_posterior(kernel, solver):
    X, y, T = sample()
    m = RVMRegressor(
        kernel=kernel,
        solver=solver,
        noise_variance=0.08,
        standardize=True,
        tol=1e-5,
        max_iter=5000,
    )
    m = pickle.loads(pickle.dumps(clone(m).fit(X, y)))
    assert m.converged_

    def basis(A):
        if kernel == "linear":
            return A @ X.T
        return np.exp(-np.sum((A[:, None, :] - X) ** 2, axis=2) / X.shape[1])

    K = basis(X)
    D = (K - K.mean(axis=0)) / K.std(axis=0)
    Z = (basis(T) - K.mean(axis=0)) / K.std(axis=0)
    G = np.diag(m.feature_variance_)
    C = D @ G @ D.T + 0.08 * np.eye(len(X))
    mu = G @ D.T @ np.linalg.solve(C, y - y.mean())
    cov = G - G @ D.T @ np.linalg.solve(C, D @ G)
    indices = np.flatnonzero(m.feature_variance_)
    np.testing.assert_array_equal(m.relevance_indices_, indices)
    np.testing.assert_array_equal(m.relevance_vectors_, X[indices])
    np.testing.assert_allclose(
        m.posterior_covariance_, cov[np.ix_(indices, indices)], atol=1e-10
    )
    mean, std = m.predict(T, return_std=True)
    np.testing.assert_allclose(mean, Z @ mu + y.mean(), atol=1e-9)
    np.testing.assert_allclose(std**2, 0.08 + np.diag(Z @ cov @ Z.T), atol=1e-9)


def test_kernel_lasso_budget_and_failure_state():
    X, y, _ = sample()
    m = RVMRegressor(solver="reweighted_l1", noise_variance=0.01, inner_max_iter=1)
    with pytest.raises(NotFittedError):
        _ = m.posterior_covariance_
    with pytest.warns(ConvergenceWarning, match="inner_not_converged"):
        m.fit(X, y)
    assert not m.converged_ and m.inner_n_iter_ == 1
    assert m.inner_dual_gap_ > 0 and m.inner_kkt_ > 0
    m.set_params(solver="sequential", block_size=1, prune_threshold=0.01).fit(X, y)
    assert not hasattr(m, "inner_kkt_")
    assert m.converged_ and m.max_coordinate_gain_ <= m.tol
    assert np.all(m.feature_variance_[m.relevance_indices_] >= 0.01)
