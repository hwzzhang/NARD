"""Dense single-response sparse Bayesian regression."""

import warnings
from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.validation import check_is_fitted, validate_data

from .._core.gaussian import Conditional, squares
from .._solvers import batch, sequential


def positive(value, name, kind=Real):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, kind)
        or not np.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be positive and finite")


class ARDRegressor(RegressorMixin, BaseEstimator):
    """Fit a scalar Gaussian regression with independent feature variances.

    noise_variance=None learns noise, otherwise holds its variance fixed.
    initial_variance and prune_threshold refer to training-scale variances.
    Units of coef_ and predict are always those of the input data. Statistics
    of the weight prior and posterior refer to the transformed design.
    """

    def __init__(
        self,
        solver="mackay",
        *,
        noise_variance=None,
        fit_intercept=True,
        standardize=False,
        max_iter=None,
        tol=1e-6,
        initial_variance=None,
        prune_threshold=None,
        record_history=False,
        block_size=32,
        initial_noise_variance=None,
        inner_max_iter=10000,
        inner_tol=1e-9,
    ):
        self.solver = solver
        self.noise_variance = noise_variance
        self.fit_intercept = fit_intercept
        self.standardize = standardize
        self.max_iter = max_iter
        self.tol = tol
        self.initial_variance = initial_variance
        self.prune_threshold = prune_threshold
        self.record_history = record_history
        self.block_size = block_size
        self.initial_noise_variance = initial_noise_variance
        self.inner_max_iter = inner_max_iter
        self.inner_tol = inner_tol

    def _validate(self):
        if self.solver not in ("em", "mackay", "reweighted_l1", "minmin", "sequential"):
            raise ValueError(f"Unsupported ARD solver {self.solver!r}")
        if self.solver == "sequential" and self.initial_variance is not None:
            raise ValueError(
                "sequential starts empty; initial_variance is not applicable"
            )
        if self.solver == "reweighted_l1":
            if self.noise_variance is None:
                raise ValueError("reweighted_l1 requires a fixed noise_variance")
            if self.prune_threshold is not None:
                raise ValueError("reweighted_l1 does not support prune_threshold")
        if self.max_iter is not None:
            positive(self.max_iter, "max_iter", Integral)
        for name in ("inner_max_iter", "block_size"):
            positive(getattr(self, name), name, Integral)
        for name in ("fit_intercept", "standardize", "record_history"):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise ValueError(f"{name} must be boolean")
        positive(self.tol, "tol")
        positive(self.inner_tol, "inner_tol")
        if self.initial_noise_variance is not None and self.noise_variance is not None:
            raise ValueError(
                "initial_noise_variance cannot accompany fixed noise_variance"
            )
        for name in (
            "noise_variance",
            "initial_variance",
            "prune_threshold",
            "initial_noise_variance",
        ):
            value = getattr(self, name)
            if value is not None:
                positive(value, name)

    def fit(self, X, y):
        """Fit one Gaussian response. A failed refit invalidates old results."""
        for key in list(vars(self)):
            if key.endswith("_"):
                delattr(self, key)
        self._validate()
        self.iteration_budget_ = (
            self.max_iter
            if self.max_iter is not None
            else (5000 if self.solver == "em" else 1000)
        )
        X, y = validate_data(
            self,
            X,
            y,
            dtype=np.float64,
            y_numeric=True,
            ensure_min_samples=2,
            copy=True,
        )
        y = y.astype(float, copy=False)
        n, p = X.shape
        self.x_offset_ = X.mean(0) if self.fit_intercept else np.zeros(p)
        if self.fit_intercept:
            # Repeated decimal values can leave a tiny centred constant.
            constant = X.max(0) == X.min(0)
            self.x_offset_[constant] = X[0, constant]
        self.y_offset_ = (
            float(y[0] if y.max() == y.min() else y.mean())
            if self.fit_intercept
            else 0.0
        )
        X -= self.x_offset_
        y = y - self.y_offset_
        self.x_scale_ = np.ones(p)
        if self.standardize:
            with np.errstate(over="ignore", under="ignore"):
                scale = np.sqrt(squares(X) / n)
            # Recompute only columns whose mean square lost precision.
            unstable = ~np.isfinite(scale) | (scale < np.sqrt(np.finfo(float).tiny))
            if unstable.any():
                columns = X[:, unstable]
                peak = np.max(np.abs(columns), axis=0)
                peak[peak == 0] = 1.0
                scale[unstable] = peak * np.sqrt(squares(columns / peak) / n)
            scale[scale == 0] = 1.0
            self.x_scale_ = scale
            X /= self.x_scale_
        energy = float(y @ y / n)
        if not np.isfinite(energy) or not np.isfinite(X).all():
            raise ValueError("Centering or scaling overflowed; rescale inputs")
        floor = np.finfo(float).eps * (energy or 1.0)
        if energy == 0:
            result = batch.zero_response(n, p, floor, self)
        else:
            v = float(
                self.noise_variance
                if self.noise_variance is not None
                else max(self.initial_noise_variance or energy, floor)
            )
            solver = sequential if self.solver == "sequential" else batch
            result = solver.solve(X, y, v, floor, self)
        g = result.g
        if not np.isfinite(result.cost) or not np.isfinite(result.mean).all():
            raise FloatingPointError("Invalid final posterior; rescale the data")
        self.active_set_ = A = np.flatnonzero(g)
        self.feature_variance_ = g
        self.feature_precision_ = np.divide(1.0, g, out=np.full(p, np.inf), where=g > 0)
        self.noise_floor_reached_ = self.noise_variance is None and result.v <= floor
        self.noise_variance_ = result.v
        self.noise_precision_ = 1 / result.v
        self._conditional_ = Conditional(X[:, A], g[A], result.v)
        self.evidence_ = -0.5 * (result.cost + n * np.log(2 * np.pi))
        self.objective_ = result.objective
        self.n_iter_ = result.n_iter
        self.history_ = result.history
        self.stop_reason_ = result.reason
        self.converged_ = result.reason in ("tolerance", "no_evidence_gain")
        vars(self).update(result.info)
        self.coef_ = result.mean / self.x_scale_
        self.intercept_ = float(self.y_offset_ - self.x_offset_ @ self.coef_)
        if not self.converged_:
            warnings.warn(
                f"ARD {self.solver} did not converge ({result.reason})",
                ConvergenceWarning,
                stacklevel=2,
            )
        return self

    @property
    def posterior_covariance_(self):
        """Dense covariance on active features, materialized on demand."""
        return self._conditional_.covariance()

    def get_support(self, indices=False):
        check_is_fitted(self, "coef_")
        return self.active_set_.copy() if indices else self.feature_variance_ > 0

    def predict(self, X, return_std=False):
        """Return expected values and optionally observation standard deviations."""
        check_is_fitted(self, "coef_")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        j = self.active_set_
        if not j.size:
            mean = np.full(len(X), self.y_offset_)
            if return_std:
                return mean, np.full(len(X), np.sqrt(self.noise_variance_))
            return mean
        # Bound the temporary centred design for large prediction batches.
        rows = max(1, (1 << 20) // j.size)
        mean = np.empty(len(X))
        if return_std:
            std = np.empty(len(X))
        coef, offset = self.coef_[j], self.x_offset_[j]
        for start in range(0, len(X), rows):
            block = slice(start, start + rows)
            Z = X[block, j]
            Z -= offset
            mean[block] = Z @ coef + self.y_offset_
            if return_std:
                Z /= self.x_scale_[j]
                std[block] = np.sqrt(
                    self.noise_variance_ + self._conditional_.variance(Z)
                )
        return (mean, std) if return_std else mean
