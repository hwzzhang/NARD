"""Network validation on held-out observations."""

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_array, check_is_fitted


def network_log_likelihood(estimator, X, y):
    """Average conditional Gaussian log likelihood, higher is better."""
    m = estimator.steps[-1][1] if isinstance(estimator, Pipeline) else estimator
    check_is_fitted(m, "precision_")
    if not (m.network_converged_ and m.converged_):
        raise ValueError("Unconverged model cannot score this fold")
    observed = check_array(y, dtype=float)
    predicted = estimator.predict(X)
    if observed.shape != predicted.shape:
        raise ValueError("Output shapes differ")
    E = observed - predicted
    L = np.linalg.cholesky(m.precision_)
    return float(
        np.log(L.diagonal()).sum()
        - 0.5 * (np.sum((E @ L) ** 2) / len(E) + E.shape[1] * np.log(2 * np.pi))
    )
