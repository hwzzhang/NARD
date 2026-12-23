"""Check one update against an independent dense posterior in weight space."""

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from nard.linear_model import ARDRegressor


@pytest.mark.parametrize("solver", ["em", "mackay", "minmin"])
@pytest.mark.parametrize("n,p", [(103, 31), (40, 160)])
@pytest.mark.parametrize("learn_noise", [False, True])
def test_correlated_first_update(solver, n, p, learn_noise):
    rng = np.random.default_rng(173)
    groups = rng.normal(size=(n, 8))
    X = groups[:, np.arange(p) % 8] + 0.15 * rng.normal(size=(n, p))
    X[:, -1] = X[:, 1]
    y = X[:, 0] - 0.6 * X[:, 3] + rng.standard_t(5, n) * 0.3
    g, v = 0.15, 0.27

    # Use the weight-space posterior as an independent reference.
    cov = np.linalg.inv(X.T @ X / v + np.eye(p) / g)
    mean = cov @ X.T @ y / v
    rss = np.linalg.norm(y - X @ mean) ** 2
    leverage = 1 - np.diag(cov) / g
    if solver == "em":
        variance = mean**2 + np.diag(cov)
        noise = (rss + np.trace(X @ cov @ X.T)) / n
    elif solver == "mackay":
        variance = mean**2 / leverage
        noise = rss / (n - leverage.sum())
    else:
        c, b = 2.00002, 0.00002
        variance = np.sqrt((mean**2 + b) / ((leverage + c) / g))
        noise = np.sqrt((rss + b) / ((n - leverage.sum() + c) / v))
    if not learn_noise:
        noise = v

    model = ARDRegressor(
        solver,
        max_iter=1,
        fit_intercept=False,
        initial_variance=g,
        initial_noise_variance=v if learn_noise else None,
        noise_variance=None if learn_noise else v,
    )
    with pytest.warns(ConvergenceWarning, match="max_iter"):
        model.fit(X, y)
    np.testing.assert_allclose(model.feature_variance_, variance, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(model.noise_variance_, noise, rtol=1e-10)
    C = noise * np.eye(n) + (X * variance) @ X.T
    loss = np.linalg.slogdet(C)[1] + y @ np.linalg.solve(C, y)
    if solver == "minmin":
        values = np.append(variance, noise)
        loss += np.sum(c * np.log(values) + b / values)
    np.testing.assert_allclose(model.objective_, loss, rtol=1e-10, atol=1e-10)
