"""Wipf & Nagarajan (2007), Lemma 2. Noise is fixed."""

import warnings

import numpy as np
from scipy.linalg import solve_triangular
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso


def _face_start(X, y, u, v):
    """Improve a stalled warm start on a small signed support.

    Follow the restricted quadratic minimum only up to the first zero.
    No column is removed from the subsequent full coordinate descent.
    """
    active = np.flatnonzero(u)
    if not 2 <= active.size <= min(64, len(y)):
        return u
    A = X[:, active]
    Q, R = np.linalg.qr(A, mode="reduced")
    if np.min(abs(R.diagonal())) <= np.finfo(float).eps * max(A.shape) * abs(R).max():
        return u
    current = u[active]
    # A.T A w = A.T y - v sign(u), solved without forming the Gram matrix.
    penalty = solve_triangular(R, v * np.sign(current), trans="T")
    target = solve_triangular(R, Q.T @ y - penalty)
    if not np.isfinite(target).all():
        return u
    crossing = np.flatnonzero(np.sign(current) != np.sign(target))
    if len(crossing):
        direction = target - current
        steps = -current[crossing] / direction[crossing]
        first = np.argmin(steps)
        target = current + steps[first] * direction
        target[crossing[first]] = 0.0
    proposal = u.copy()
    proposal[active] = target
    return proposal


def _sweep(inner, X, y):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        inner.fit(X, y)
    failed = False
    for warning in caught:
        if issubclass(warning.category, ConvergenceWarning):
            failed = True
        else:
            warnings.warn(warning.message, stacklevel=2)
    return failed


def weighted_step(design, s, v, live, model):
    # QR stores the orthogonal residual separately. With a zero projected
    # response the weighted Lasso has its unique minimum at zero.
    if not live.any() or not design.y.any():
        return np.zeros_like(s.z), 0, 0.0, 0.0, True
    d = np.sqrt(s.z[live])
    if not np.all(d > 0):
        raise FloatingPointError("Singular weighted Lasso design")
    X = np.asfortranarray(design.X[:, live] / d)
    y = design.y
    inner = Lasso(
        alpha=v / len(y),
        fit_intercept=False,
        warm_start=True,
        copy_X=False,
        tol=model.inner_tol,
        max_iter=min(256, model.inner_max_iter),
    )
    # Previous weights must be expressed in the NEW weighted coordinates.
    inner.coef_ = s.mean[live] * d
    # Reserve the remainder of large budgets for a single restart if
    # cyclic coordinate descent stalls on nearly proportional columns.
    failed = _sweep(inner, X, y)
    sweeps = inner.n_iter_
    if failed and sweeps < model.inner_max_iter:
        inner.coef_ = _face_start(X, y, inner.coef_, v)
        inner.max_iter = model.inner_max_iter - sweeps
        failed = _sweep(inner, X, y)
        sweeps += inner.n_iter_
    u = inner.coef_
    scores = X.T @ (y - X @ u)
    violation = np.where(
        u != 0, abs(scores - v * np.sign(u)), np.maximum(abs(scores) - v, 0)
    )
    kkt = float(violation.max() / max(v, np.max(abs(X.T @ y))))
    gap = float(abs(inner.dual_gap_) * len(y))
    ok = (
        not failed
        and kkt <= np.sqrt(model.inner_tol)
        and gap <= model.inner_tol * design.energy
    )
    g = np.zeros_like(s.z)
    g[live] = abs(u) / s.z[live]
    return g, sweeps, gap, kkt, ok
