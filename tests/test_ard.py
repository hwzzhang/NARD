"""Likelihood, variances and noise limits for scalar regression."""

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from nard.linear_model import ARDRegressor


def cost(X, y, g, v):
    C = v * np.eye(len(y)) + (X * g) @ X.T
    return np.linalg.slogdet(C)[1] + y @ np.linalg.solve(C, y)


@pytest.mark.parametrize("fixed", [True, False])
def test_greedy_trajectory(fixed):
    rng = np.random.default_rng(43)
    X = rng.normal(size=(35, 47))
    y = X[:, 4] - 0.7 * X[:, 8] + rng.normal(size=35) * 0.3
    model = ARDRegressor(
        "sequential",
        fit_intercept=False,
        noise_variance=0.12 if fixed else None,
        block_size=5,
        record_history=True,
        tol=1e-5,
        max_iter=1000,
    ).fit(X, y)
    assert model.converged_
    assert model.max_coordinate_gain_ <= model.tol
    g = np.zeros(47)
    v = 0.12 if fixed else y @ y / len(y)
    for row in model.history_:
        before = cost(X, y, g, v)
        if row["action"] != "noise":
            g[row["feature"]] = row["variance"]
        v = row["noise_variance"]
        after = cost(X, y, g, v)
        assert before >= after - 1e-8
        assert before - after == pytest.approx(row["gain"], abs=1e-8)
        assert after == pytest.approx(row["objective"], abs=1e-8)
    np.testing.assert_allclose(g, model.feature_variance_)
    assert abs(model.objective_ - after) < 1e-8


@pytest.mark.parametrize("fixed", [None, 0.1])
@pytest.mark.parametrize("intercept", [False, True])
def test_minmin_constant_null_model(fixed, intercept):
    X = np.arange(6.0).reshape(3, 2)
    y = np.full(3, 2.0 if intercept else 0.0)
    m = ARDRegressor(
        "minmin",
        noise_variance=fixed,
        fit_intercept=intercept,
        initial_noise_variance=0.2 if fixed is None else None,
    ).fit(X, y)
    c, b = 2.00002, 0.00002
    v = fixed if fixed is not None else b / (len(y) + c)
    assert m.constant_target_ and m.converged_ and m.n_iter_ == 0
    assert m.noise_variance_ == pytest.approx(v, rel=1e-13)
    assert not m.noise_floor_reached_ and not m.get_support().any()
    assert m.objective_ == pytest.approx((len(y) + c) * np.log(v) + b / v, abs=1e-12)
    assert m.evidence_ == pytest.approx(-len(y) * np.log(2 * np.pi * v) / 2, abs=1e-12)
    mean, std = m.predict(X, return_std=True)
    np.testing.assert_allclose(mean, y)
    np.testing.assert_allclose(std, np.sqrt(v))


def test_minmin_pruning_and_noise_only_limit():
    # Removing all columns leaves a one-variable problem with a known optimum.
    X = np.eye(4)
    y = np.array([0.1, -0.2, 0.1, 0.2])
    model = ARDRegressor(
        "minmin",
        fit_intercept=False,
        initial_variance=0.1,
        prune_threshold=0.5,
        record_history=True,
        tol=1e-10,
    ).fit(X, y)
    assert model.converged_ and model.n_iter_ > 1
    assert all(step["n_active"] == 0 for step in model.history_)
    v = (y @ y + 2e-5) / (len(y) + 2.00002)
    assert model.noise_variance_ == pytest.approx(v, rel=2e-10)
    assert model.objective_ == pytest.approx(
        (len(y) + 2.00002) * (np.log(v) + 1), abs=1e-12
    )


@pytest.mark.parametrize("solver", ["em", "mackay", "minmin", "reweighted_l1"])
def test_orthogonal_response(solver):
    X = np.array([[1.0, 1.0], [4.0, 4.0]])
    y = np.array([4.0, -1.0])
    v = 1e-15
    m = ARDRegressor(solver, noise_variance=v, fit_intercept=False).fit(X, y)
    np.testing.assert_allclose(m.coef_, 0, atol=1e-12)
    expected = np.log(v) + np.log(v + 17 * m.feature_variance_.sum()) + 17 / v
    assert -2 * m.evidence_ - 2 * np.log(2 * np.pi) == pytest.approx(
        expected, rel=1e-13
    )
    assert m.converged_


def test_reweighted_l1_first_step():
    # With X = I and unit initial variances the weighted lasso separates.
    y = np.array([1.0, -2.0, 0.1])
    model = ARDRegressor(
        "reweighted_l1",
        fit_intercept=False,
        initial_variance=1,
        noise_variance=1,
        max_iter=1,
    )
    with pytest.warns(ConvergenceWarning, match="max_iter"):
        model.fit(np.eye(len(y)), y)
    weight = np.sqrt(0.5)
    expected = np.maximum(abs(y) - weight, 0) / weight
    np.testing.assert_allclose(model.feature_variance_, expected, atol=1e-12)
    np.testing.assert_allclose(model.coef_, y * expected / (1 + expected))


@pytest.mark.parametrize(
    "solver", ["em", "mackay", "minmin", "sequential", "reweighted_l1"]
)
def test_standardization_preserves_signal_across_units(solver):
    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = 0.3 * X[:, 0]
    model = ARDRegressor(solver, standardize=True, noise_variance=0.01)
    reference = model.fit(X, y).predict(X, return_std=True)
    for scale in (1e154, 1e-170):
        model.fit(X * scale, y)
        assert model.converged_
        np.testing.assert_array_equal(model.active_set_, [0])
        np.testing.assert_allclose(model.x_scale_ / scale, np.sqrt(2.5))
        np.testing.assert_allclose(
            model.predict(X * scale, True), reference, atol=1e-10
        )


@pytest.mark.parametrize(
    "solver", ["em", "mackay", "minmin", "sequential", "reweighted_l1"]
)
def test_prediction_after_large_translation(solver):
    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = 0.3 * X[:, 0]
    model = ARDRegressor(solver, noise_variance=0.01)
    reference = model.fit(X, y).predict(X, return_std=True)
    shifted = X + 2**51
    model.fit(shifted, y)
    np.testing.assert_allclose(model.predict(shifted), reference[0], atol=1e-12)
    np.testing.assert_allclose(model.predict(shifted, True), reference, atol=1e-12)


def test_reweighted_l1_zero_projected_response():
    # The response lies entirely outside the column space of X.
    X = np.array([[1.0], [-1.0], [0.0], [0.0]])
    y = np.array([0.0, 0.0, 1.0, -1.0])
    model = ARDRegressor("reweighted_l1", noise_variance=1.0).fit(X, y)
    assert model.converged_ and model.active_set_.size == 0
    assert model.inner_n_iter_ == 0
    assert model.objective_ == pytest.approx(2.0)
    np.testing.assert_allclose(model.predict([[1.0]], True), [[0.0], [1.0]])
