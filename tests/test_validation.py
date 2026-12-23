"""Estimator validation, stopping and failed refits."""

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning, NotFittedError
from sklearn.utils.validation import check_is_fitted

from nard.linear_model import ARDRegressor, NARDRegressor, RVMRegressor


@pytest.mark.parametrize("s", ["em", "mackay", "minmin", "reweighted_l1", "sequential"])
def test_trajectory_with_fixed_design(s):
    rng = np.random.default_rng(40)
    X = rng.normal(size=(48, 6))
    X[:, 2] = 0.3
    y = X[:, 1] + rng.normal(size=len(X)) * 0.4
    model = ARDRegressor(
        s,
        standardize=True,
        noise_variance=0.16,
        record_history=True,
        max_iter=5000,
        tol=1e-5,
    ).fit(X, y)
    assert model.converged_
    assert not model.get_support()[2]
    cost = np.array([item["objective"] for item in model.history_])
    assert np.all(np.diff(cost) < 1e-8)
    assert cost[-1] == pytest.approx(model.objective_)
    assert model.n_iter_ == len(cost)
    assert np.isfinite(model.predict(X, True)).all()


def test_low_budget_marked():
    rng = np.random.default_rng(401)
    X = rng.normal(size=(35, 110))
    y = rng.normal(size=35)
    m = ARDRegressor("reweighted_l1", noise_variance=0.2, inner_max_iter=1)
    with pytest.warns(ConvergenceWarning, match="inner_not_converged"):
        m.fit(X, y)
    assert not m.converged_
    with pytest.raises(ValueError):
        m.fit(X, y[:-1])
    with pytest.raises(NotFittedError):
        check_is_fitted(m, "coef_")


def test_feature_contracts():
    X = np.eye(6)
    with pytest.raises(ValueError, match="network_penalty"):
        NARDRegressor().fit(X, X)
    with pytest.raises(ValueError, match="kernel"):
        RVMRegressor("poly").fit(X, X[:, 0])
    with pytest.raises(ValueError, match="prune_threshold"):
        ARDRegressor("reweighted_l1", prune_threshold=0.1, noise_variance=1.0).fit(
            X, X[:, 0]
        )
    model = ARDRegressor().fit(X, np.full(6, 0.3))
    assert model.n_iter_ == 0
    assert model.history_ == []
    np.testing.assert_allclose(model.predict(X), 0.3)


@pytest.mark.parametrize(
    "name", ["fit_intercept", "standardize", "record_history", "penalize_diagonal"]
)
def test_nard_requires_boolean_options(name):
    model = NARDRegressor(network_penalty=0.1, **{name: "False"})
    with pytest.raises(ValueError, match=name):
        model.fit(np.eye(4), np.eye(4)[:, :2])


@pytest.mark.parametrize("solver", ["basic", "sequential", "surrogate", "hybrid"])
def test_nard_array_protocol(solver):
    class Design:
        def __array__(self, dtype=None, copy=None):
            return np.ones((6, 2), dtype=dtype)

    Y = np.arange(12.0).reshape(6, 2)
    model = NARDRegressor(solver, network_penalty=0.1).fit(Design(), Y)
    assert model.converged_
    np.testing.assert_allclose(model.predict(Design()), np.tile(Y.mean(0), (6, 1)))
