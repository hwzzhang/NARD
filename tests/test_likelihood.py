"""Training evidence and held-out Gaussian likelihood."""

import numpy as np
import pytest
from scipy.stats import multivariate_normal
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nard.linear_model import NARDRegressor
from nard.metrics import network_log_likelihood


@pytest.mark.parametrize("diagonal", [False, True])
def test_basic_likelihood_before_first_feature_update(diagonal):
    rng = np.random.default_rng(13)
    X = rng.normal(size=(10, 3))
    Y = rng.normal(size=(10, 2))
    Y[:, 1] += Y[:, 0]
    penalty, floor = 0.08, 0.03
    fit = NARDRegressor(
        network_penalty=penalty,
        penalize_diagonal=diagonal,
        fit_intercept=False,
        covariance_floor=floor,
        record_history=True,
    ).fit(X, Y)

    # Initial feature variances are one in the RMS-scaled design.
    Z = X / np.sqrt(np.mean(X**2, axis=0))
    C = np.eye(len(X)) + Z @ Z.T
    V = Y.T @ np.linalg.solve(C, Y) / len(Y)
    V += (floor + penalty * diagonal) * np.eye(2)
    assert V[0, 1] > penalty
    V[0, 1] = V[1, 0] = V[0, 1] - penalty
    logpdf = multivariate_normal.logpdf(Y.ravel(), cov=np.kron(C, V))
    row = fit.history_[0]
    assert row["log_marginal_likelihood"] == pytest.approx(logpdf, abs=1e-8)

    P = np.linalg.inv(V)
    penalty_norm = np.abs(P).sum() if diagonal else 2 * abs(P[0, 1])
    expected = 2 * logpdf + Y.size * np.log(2 * np.pi)
    expected -= len(Y) * (penalty * penalty_norm + floor * np.trace(P))
    assert row["evidence_before_alpha_update"] == pytest.approx(expected, abs=1e-8)


def test_basic_final_likelihood_after_refinement():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(24, 4))
    Y = X[:, :2] + rng.normal(size=(24, 2))
    fit = NARDRegressor(network_penalty=0.1, record_history=True).fit(X, Y)
    assert fit.converged_ and fit.coordinate_converged_
    Z = X - X.mean(axis=0)
    C = np.eye(len(X)) + (Z * fit.feature_variance_) @ Z.T
    ref = multivariate_normal.logpdf(
        (Y - Y.mean(axis=0)).ravel(), cov=np.kron(C, fit.covariance_)
    )
    assert fit.history_[-1]["log_marginal_likelihood"] == pytest.approx(ref, abs=1e-8)


def data():
    rng = np.random.default_rng(20)
    X = rng.normal(size=(90, 3))
    y = X @ rng.normal(size=(3, 2)) + rng.normal(size=(90, 2))
    return X, y


def test_held_out_log_likelihood():
    X, y = data()
    m = make_pipeline(StandardScaler(), NARDRegressor(network_penalty=0.05)).fit(
        X[:60], y[:60]
    )
    ref = multivariate_normal.logpdf(
        y[60:] - m.predict(X[60:]), cov=np.linalg.inv(m[-1].precision_)
    )
    assert network_log_likelihood(m, X[60:], y[60:]) == pytest.approx(ref.mean())
    m[-1].converged_ = False
    with pytest.raises(ValueError):
        network_log_likelihood(m, X[60:], y[60:])
