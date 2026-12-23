"""Shared numerical routines; public arrays use samples along axis zero."""

import warnings

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.covariance import graphical_lasso
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.validation import check_is_fitted

from ._glasso import screened_fortran_glasso


def posterior(X, Y, alpha, gram=None, cross=None):
    """Exact posterior on a finite active set (Eqs. 8, 10, 13).

    Return B=W.T, Sigma, scatter Y.T C^-1 Y, and log|C| without
    constructing the N by N matrix C. Empty active sets are supported.
    """
    p = X.shape[1]
    if not p:
        return np.empty((0, Y.shape[1])), np.empty((0, 0)), Y.T @ Y, 0.0
    gram = X.T @ X if gram is None else gram
    cross = X.T @ Y if cross is None else cross
    factor = cho_factor(gram + np.diag(alpha), lower=True, check_finite=False)
    B = cho_solve(factor, cross, check_finite=False)
    sigma = cho_solve(factor, np.eye(p), check_finite=False)
    scatter = residual_scatter(X, Y, B, alpha)
    logdet = 2 * np.log(np.diag(factor[0])).sum() - np.log(alpha).sum()
    return B, sigma, scatter, float(logdet)


def residual_scatter(X, Y, B, alpha):
    residual = Y - X @ B
    return residual.T @ residual + (B.T * alpha) @ B


def penalized_evidence(scatter, logdet_c, precision, n, lambda_, floor,
                       penalize_diagonal=False):
    """Twice log evidence, up to constants, including GLasso and ridge.

    The N multiplier matches the normalized GLasso objective; the diagonal
    penalty is optional. A fixed floor*I is added to covariance.
    """
    m = precision.shape[0]
    penalty = np.abs(precision).sum() - np.abs(np.diag(precision)).sum()
    if penalize_diagonal:
        penalty += np.abs(np.diag(precision)).sum()
    return float(n * np.linalg.slogdet(precision)[1] - m * logdet_c
                 - np.sum(scatter * precision.T)
                 - n * lambda_ * penalty - n * floor * np.trace(precision))


class BaseNARD(RegressorMixin, BaseEstimator):
    """Common parameters and sklearn-style interface for all methods.

    lambda_: graphical lasso penalty, including the diagonal by default.
    alpha_init, alpha_max: initial precision and pruning threshold.
    covariance_floor: fixed positive diagonal regularizer for output covariance.
    gamma_shape, gamma_rate: Gamma hyperprior parameters (basic NARD only);
        (1, 0) denotes the flat prior, not a proper Gamma distribution.
    max_iter: full iterations for basic/surrogate; feature/network block cycles for sequential.
    """

    def __init__(self, lambda_=0.05, max_iter=500, tol=1e-6,
                 alpha_init=1.0, alpha_max=1e9, fit_intercept=True,
                 standardize=True, covariance_floor=1e-8,
                 glasso_tol=1e-5, glasso_max_iter=200, random_state=None,
                 gamma_shape=1.0, gamma_rate=0.0,
                 glasso_backend='fortran', glasso_penalize_diagonal=True):
        self.lambda_ = lambda_
        self.max_iter = max_iter
        self.tol = tol
        self.alpha_init = alpha_init
        self.alpha_max = alpha_max
        self.fit_intercept = fit_intercept
        self.standardize = standardize
        self.covariance_floor = covariance_floor
        self.glasso_tol = glasso_tol
        self.glasso_max_iter = glasso_max_iter
        self.random_state = random_state
        self.gamma_shape = gamma_shape
        self.gamma_rate = gamma_rate
        self.glasso_backend = glasso_backend
        self.glasso_penalize_diagonal = glasso_penalize_diagonal

    def _prepare(self, X, y):
        if self.glasso_backend not in ('fortran', 'sklearn'):
            raise ValueError('glasso_backend must be "fortran" or "sklearn"')
        if not isinstance(self.glasso_penalize_diagonal, (bool, np.bool_)):
            raise ValueError('glasso_penalize_diagonal must be boolean')
        for name in ('max_iter', 'glasso_max_iter'):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        for name in ('tol', 'alpha_init', 'alpha_max', 'covariance_floor',
                     'glasso_tol', 'gamma_shape'):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be finite and positive')
        for name in ('lambda_', 'gamma_rate'):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if self.alpha_init >= self.alpha_max:
            raise ValueError('alpha_init must be smaller than alpha_max')
        if np.iscomplexobj(X) or np.iscomplexobj(y):
            raise ValueError('X and y must be real-valued')
        X = np.array(X, dtype=float, copy=True)
        Y = np.array(y, dtype=float, copy=True)
        if X.ndim != 2 or min(X.shape) < 1 or X.shape[0] < 2:
            raise ValueError('X must have shape (n_samples >= 2, n_features >= 1)')
        single_output = Y.ndim == 1
        if single_output:
            Y = Y[:, None]
        if Y.ndim != 2 or Y.shape[0] != X.shape[0] or Y.shape[1] < 1:
            raise ValueError('y must have shape (n_samples,) or (n_samples, n_outputs)')
        if not np.isfinite(X).all() or not np.isfinite(Y).all():
            raise ValueError('X and y must contain only finite values')
        if Y.shape[1] + 2 * self.gamma_shape - 2 <= 0:
            raise ValueError('Gamma prior requires n_outputs + 2*gamma_shape - 2 > 0')
        # Validate/preprocess locally so a rejected input cannot corrupt an
        # already fitted estimator's offsets or output dimensionality.
        with np.errstate(over='ignore', invalid='ignore'):
            x_offset = X.mean(axis=0) if self.fit_intercept else np.zeros(X.shape[1])
            y_offset = Y.mean(axis=0) if self.fit_intercept else np.zeros(Y.shape[1])
            X -= x_offset
            Y -= y_offset
        if not np.isfinite(X).all() or not np.isfinite(Y).all():
            raise ValueError('Centering exceeded floating-point range; rescale X or y')
        x_scale = np.ones(X.shape[1])
        if self.standardize:
            with np.errstate(over='ignore', under='ignore'):
                x_scale = np.sqrt(np.mean(X * X, axis=0))
            # Recompute unstable column norms in units of the column maximum.
            unstable = ~np.isfinite(x_scale) | (x_scale < np.sqrt(np.finfo(float).tiny))
            if unstable.any():
                columns = X[:, unstable]
                maximum = np.max(np.abs(columns), axis=0)
                divisor = np.where(maximum > 0, maximum, 1.)
                rms = np.sqrt(np.mean((columns / divisor)**2, axis=0))
                x_scale[unstable] = maximum * rms
            x_scale[x_scale == 0] = 1.
            X /= x_scale
        # From here on a new fit has begun: numerical failure must not leave
        # old coefficients available alongside the new fit's metadata.
        parameters = self.get_params(deep=False)
        for name in list(vars(self)):
            if name.endswith('_') and name not in parameters:
                delattr(self, name)
        self._single_output = single_output
        self.n_features_in_, self.n_outputs_ = X.shape[1], Y.shape[1]
        self.x_offset_, self.y_offset_, self.x_scale_ = x_offset, y_offset, x_scale
        self.history_ = []
        self.converged_ = False
        self.network_converged_ = True
        self.network_dual_gap_ = None
        self.network_n_iter_ = 0
        return X, Y

    def _require_flat_prior(self):
        if self.gamma_shape != 1 or self.gamma_rate != 0:
            raise ValueError('Gamma hyperprior is supported only by basic NARD')

    def _network(self, scatter, n):
        self.network_converged_ = False
        self.network_dual_gap_ = None
        self.network_n_iter_ = 0
        empirical = (scatter + scatter.T) / (2 * n)
        empirical = empirical + self.covariance_floor * np.eye(len(empirical))
        if self.lambda_ == 0 or len(empirical) == 1:
            if self.glasso_penalize_diagonal:
                empirical = empirical + self.lambda_ * np.eye(len(empirical))
            factor = cho_factor(empirical, lower=True)
            precision = cho_solve(factor, np.eye(len(empirical)))
            self.network_converged_ = True
            self.network_dual_gap_ = 0.
            return empirical, precision
        if self.glasso_backend == 'fortran':
            covariance, precision, gap, iterations = screened_fortran_glasso(
                empirical, self.lambda_, self.glasso_tol, self.glasso_max_iter,
                self.glasso_penalize_diagonal)
            self.network_dual_gap_ = gap
            self.network_n_iter_ = iterations
            self.network_converged_ = bool(abs(gap) < self.glasso_tol)
            return covariance, precision
        # A diagonal L1 penalty is exactly a diagonal shift of S for SPD Omega.
        if self.glasso_penalize_diagonal:
            empirical = empirical + self.lambda_ * np.eye(len(empirical))
        covariance, precision, costs, iterations = graphical_lasso(
            empirical, alpha=self.lambda_, tol=self.glasso_tol,
            enet_tol=min(1e-8, self.glasso_tol * 0.01),
            max_iter=self.glasso_max_iter, return_costs=True, return_n_iter=True)
        self.network_dual_gap_ = float(costs[-1][1])
        self.network_n_iter_ = int(iterations)
        self.network_converged_ = bool(
            np.isfinite(self.network_dual_gap_) and abs(self.network_dual_gap_) < self.glasso_tol)
        return covariance, precision

    def _alpha_update(self, B, diagonal, precision):
        energy = np.einsum('ij,ij->i', B @ precision, B)
        return (self.n_outputs_ + 2 * self.gamma_shape - 2) / (
            self.n_outputs_ * diagonal + energy + 2 * self.gamma_rate)

    def _check_final_network(self, covariance, precision):
        """Assess the returned pair without changing the GLasso objective."""
        self.network_condition_estimate_ = float(
            np.linalg.norm(covariance, np.inf) * np.linalg.norm(precision, np.inf))
        self.network_inverse_error_ = float(np.max(np.abs(
            covariance @ precision - np.eye(len(precision)))))
        if not np.isfinite(self.network_condition_estimate_ + self.network_inverse_error_):
            raise FloatingPointError("Nonfinite network diagnostics; rescale the outputs")
        if self.network_condition_estimate_ > 1 / np.sqrt(np.finfo(float).eps):
            warnings.warn("Ill-conditioned output network; check constant or redundant "
                          "outputs and covariance_floor.", RuntimeWarning, stacklevel=3)
        if self.network_inverse_error_ > max(1e-6, np.sqrt(self.glasso_tol)):
            self.network_converged_ = False
            warnings.warn("Inconsistent network inverse; tighten glasso_tol or check "
                          "the output scale.", ConvergenceWarning, stacklevel=3)

    def _finish(self, B, alpha, covariance, precision):
        self.alpha_ = alpha.copy()
        self.active_set_ = np.flatnonzero(np.isfinite(alpha))
        self.coef_ = B.T / self.x_scale_[None, :]
        self.intercept_ = self.y_offset_ - self.coef_ @ self.x_offset_
        self.covariance_ = covariance
        self.precision_ = precision
        scale = np.sqrt(np.diag(precision))
        self.partial_correlation_ = -precision / np.outer(scale, scale)
        np.fill_diagonal(self.partial_correlation_, 1.0)
        self.converged_ = bool(self.converged_ and self.network_converged_)
        if not self.converged_:
            warnings.warn('Optimization did not converge; inspect history_ and '
                          'network_converged_, or increase max_iter/glasso_max_iter.', ConvergenceWarning, stacklevel=2)
        return self

    def predict(self, X):
        check_is_fitted(self, 'coef_')
        if np.iscomplexobj(X):
            raise ValueError('X must be real-valued')
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_ or not np.isfinite(X).all():
            raise ValueError('X must be finite and match the training feature dimension')
        result = X @ self.coef_.T + self.intercept_
        return result[:, 0] if self._single_output else result

    def get_support(self, indices=False):
        check_is_fitted(self, 'alpha_')
        support = np.isfinite(self.alpha_)
        return np.flatnonzero(support) if indices else support
