"""Surrogate NARD, Eqs. (37)--(42), with smaller-space initialization."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigvalsh

from ._base import BaseNARD, residual_scatter


def ridge_mean(X, Y, alpha):
    """Algorithm 3's exact ridge mean, without a full posterior covariance."""
    n, p = X.shape
    if not p:
        return np.empty((0, Y.shape[1]))
    if p <= n:
        return cho_solve(cho_factor(X.T @ X + alpha * np.eye(p), lower=True), X.T @ Y)
    return X.T @ cho_solve(cho_factor(X @ X.T + alpha * np.eye(n), lower=True), Y)


def spectral_bound(X):
    """Exact largest eigenvalue; only form a min(n,p)-square matrix."""
    n, p = X.shape
    if not p:
        return 0.
    gram = X.T @ X if p <= n else X @ X.T
    size = len(gram)
    return max(0., float(eigvalsh(gram, subset_by_index=[size-1, size-1])[0]))


def surrogate_step(X, cross, gram, B, alpha, rho):
    """Eq. (38) via residual correction, without a full Gram for wide designs."""
    diagonal = 1 / (rho + alpha)
    product = gram @ B if gram is not None else X.T @ (X @ B)
    correction = cross - product - alpha[:, None] * B
    return B + diagonal[:, None] * correction, diagonal


def fixed_point_residuals(X, Y, cross, B, alpha, precision, rho):
    """Check the returned normal equations and dimensionless variance equation."""
    gradient = X.T @ (X @ B - Y) + alpha[:, None] * B
    normal = np.linalg.norm(gradient) / max(1., np.linalg.norm(cross))
    energy = np.einsum('ij,ij->i', B @ precision, B) / len(precision)
    relative = np.max(np.abs(alpha * energy - rho / (rho + alpha)), initial=0.)
    return float(normal), float(relative)


class SurrogateNARD(BaseNARD):
    """Algorithm 3 on active features; matrix-free when features exceed samples.

    adaptive_rho tightens the valid MM curvature bound when pruning halves the
    active set (default). False retains the paper's fixed initial rho and recurrence.
    Both use the exact ridge initialization and a network update every round.

    stopping_rule='joint' checks steps and the returned fixed-point residuals. 'paper'
    uses Algorithm3's weight norm after at least one full hyperparameter
    update; it exposes alpha_converged_ separately. A caller requiring a joint
    numerical certificate must verify the returned graph/hyperparameter point.
    """

    def __init__(self, lambda_=0.05, max_iter=500, tol=1e-6,
                 alpha_init=1.0, alpha_max=1e9, fit_intercept=True,
                 standardize=True, covariance_floor=1e-8,
                 glasso_tol=1e-5, glasso_max_iter=200, random_state=None,
                 gamma_shape=1.0, gamma_rate=0.0,
                 glasso_backend='fortran', glasso_penalize_diagonal=True,
                 adaptive_rho=True, stopping_rule='joint'):
        super().__init__(lambda_, max_iter, tol, alpha_init, alpha_max,
                         fit_intercept, standardize, covariance_floor,
                         glasso_tol, glasso_max_iter, random_state,
                         gamma_shape, gamma_rate, glasso_backend,
                         glasso_penalize_diagonal)
        self.adaptive_rho = adaptive_rho
        self.stopping_rule = stopping_rule

    def fit(self, X, y, *, initial_coef=None):
        """Fit with the default ridge start or a supplied (outputs, features) start."""
        if not isinstance(self.adaptive_rho, (bool, np.bool_)):
            raise ValueError('adaptive_rho must be boolean')
        if self.stopping_rule not in ('joint','paper'):
            raise ValueError('stopping_rule must be joint or paper')
        if initial_coef is not None:
            raw = np.asarray(initial_coef)
            target = np.asarray(y)
            outputs = target.shape[1] if target.ndim == 2 else 1
            design = np.asarray(X)
            message = 'initial_coef must be finite, real, and shaped (outputs, features)'
            if design.ndim != 2 or raw.shape != (outputs, design.shape[1]) or np.iscomplexobj(raw):
                raise ValueError(message)
            try:
                raw = np.asarray(raw, dtype=float)
            except (TypeError, ValueError) as error:
                raise ValueError(message) from error
            if not np.isfinite(raw).all():
                raise ValueError(message)
        X, Y = self._prepare(X, y)
        self._require_flat_prior()
        n, d = X.shape
        alpha = np.full(d, self.alpha_init, dtype=float)
        alpha[np.einsum('ij,ij->j', X, X) == 0] = np.inf
        active = np.flatnonzero(np.isfinite(alpha))
        Xa = X[:, active]
        if initial_coef is None:
            B = ridge_mean(Xa, Y, self.alpha_init)
            self.initialization_space_ = 'features' if len(active) <= n else 'samples'
        else:
            B = raw[:, active].T * self.x_scale_[active, None]
            if not np.isfinite(B).all():
                raise ValueError('initial_coef exceeds floating-point range after standardization')
            self.initialization_space_ = 'provided'
        self.rho_ = spectral_bound(Xa)
        self.initial_rho_ = self.rho_
        self.n_spectral_updates_ = 1
        spectral_size = len(active)
        cross = Xa.T @ Y
        gram = Xa.T @ Xa if len(active) <= n else None
        self.max_gram_dimension_ = min(n, len(active))
        self.n_network_updates_ = 0
        for iteration in range(1, self.max_iter + 1):
            old_B = B
            old_variance = 1 / alpha[active]
            B, diagonal = surrogate_step(Xa, cross, gram, B, alpha[active], self.rho_)
            scatter = residual_scatter(Xa, Y, B, alpha[active])
            covariance, precision = self._network(scatter, n)
            self.n_network_updates_ += 1
            # An uncertified graph must not trigger irreversible pruning.
            if self.network_converged_:
                updated = self._alpha_update(B, diagonal, precision)
                if not np.isfinite(updated).all() or np.any(updated <= 0):
                    raise FloatingPointError("Invalid surrogate precision; rescale the data")
                alpha[active] = updated
            keep = alpha[active] < self.alpha_max
            alpha[active[~keep]] = np.inf
            # Include weights removed by pruning in the stopping diagnostic.
            difference = B - old_B
            difference[~keep] = -old_B[~keep]
            change = float(np.linalg.norm(difference))
            variance_change = float(np.max(np.abs(1 / alpha[active] - old_variance), initial=0.))
            self.history_.append({'iteration': iteration, 'weight_change': change,
                                  'variance_change': variance_change, 'rho': self.rho_,
                                  'network_converged': self.network_converged_,
                                  'network_dual_gap': self.network_dual_gap_,
                                  'n_active': int(keep.sum())})
            pruned = not keep.all()
            if pruned:
                active, B = active[keep], B[keep]
                Xa, cross = X[:, active], cross[keep]
                gram = gram[np.ix_(keep, keep)] if gram is not None else (
                    Xa.T @ Xa if len(active) <= n else None)

            # Also refresh before accepting a stop after a smaller reduction:
            # a single discarded column can dominate the old spectral bound.
            paper = self.stopping_rule == 'paper'
            ready = iteration > 1 if paper else variance_change <= self.tol
            small_step = not pruned and change <= self.tol and ready
            refresh = (self.adaptive_rho and len(active) < spectral_size
                       and (len(active) <= spectral_size // 2 or small_step))
            if refresh:
                self.rho_ = spectral_bound(Xa)
                spectral_size = len(active)
                self.n_spectral_updates_ += 1
            # Small MM steps can be an artifact of an oversized curvature bound.
            candidate = not refresh and small_step and self.network_converged_
            if candidate and not paper:
                # Reject obviously large relative steps before another GLasso.
                relative_step = np.max(np.abs(alpha[active] * old_variance - 1.), initial=0.)
                candidate = relative_step <= self.tol
            if candidate or iteration == self.max_iter:
                # Check exactly the state we return, including the new alpha.
                scatter = residual_scatter(Xa, Y, B, alpha[active])
                covariance, precision = self._network(scatter, n)
                self.n_network_updates_ += 1
                self.normal_residual_, self.alpha_residual_ = fixed_point_residuals(
                    Xa, Y, cross, B, alpha[active], precision, self.rho_)
                self.history_[-1].update(normal_residual=self.normal_residual_,
                                         alpha_residual=self.alpha_residual_,
                                         network_converged=self.network_converged_,
                                         network_dual_gap=self.network_dual_gap_)
                certified = (self.normal_residual_ <= self.tol
                             and self.alpha_residual_ <= self.tol)
                if candidate and self.network_converged_ and (paper or certified):
                    self.converged_ = True
                    break
        self._check_final_network(covariance, precision)
        full_B = np.zeros((d, Y.shape[1]))
        full_B[active] = B
        self.posterior_variance_ = 1 / (self.rho_ + alpha)
        self.weight_converged_ = change <= self.tol and (paper or self.normal_residual_ <= self.tol)
        self.alpha_converged_ = variance_change <= self.tol and self.alpha_residual_ <= self.tol
        self.n_iter_ = iteration
        return self._finish(full_B, alpha, covariance, precision)
