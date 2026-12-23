"""Kernel dictionary wrapper for scalar sparse Bayesian regression."""

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted, validate_data

from .ard import ARDRegressor, positive


class RVMRegressor(RegressorMixin, BaseEstimator):
    """Linear or RBF training-centre dictionary, O(n²) training kernel.

    Only the selected centres are needed when predicting. gamma=None uses
    1/n_features. Intercepts centre basis columns, not both kernel axes.
    """

    def __init__(
        self,
        kernel="rbf",
        *,
        gamma=None,
        solver="sequential",
        noise_variance=None,
        fit_intercept=True,
        standardize=False,
        max_iter=None,
        tol=1e-6,
        record_history=False,
        prune_threshold=None,
        block_size=32,
        inner_max_iter=10000,
        inner_tol=1e-9,
    ):
        self.kernel = kernel
        self.gamma = gamma
        self.solver = solver
        self.noise_variance = noise_variance
        self.fit_intercept = fit_intercept
        self.standardize = standardize
        self.max_iter = max_iter
        self.tol = tol
        self.record_history = record_history
        self.prune_threshold = prune_threshold
        self.block_size = block_size
        self.inner_max_iter = inner_max_iter
        self.inner_tol = inner_tol

    def _basis(self, X, centres):
        if self.kernel_ == "linear":
            rows = X if self._origin_ is None else X - self._origin_
            return rows @ centres.T
        gamma = self.gamma_
        power = self._distance_power_
        if power:
            # Centres stay finite. An overflowing query is at infinite
            # distance in kernel units and has zero RBF weight.
            with np.errstate(over="ignore"):
                X = np.ldexp(X, power)
            centres = np.ldexp(centres, power)
            gamma = np.ldexp(gamma, -2 * power)
        # Norm expansions lose small distances after a large translation.
        # Form pairwise differences directly, reusing the distance buffer.
        K = cdist(X, centres, metric="sqeuclidean")
        with np.errstate(over="ignore"):
            K *= -gamma
        return np.expm1(K, out=K) if self._shift_rbf_ else np.exp(K, out=K)

    def fit(self, X, y):
        """Fit the dictionary on this training fold alone."""
        for key in list(vars(self)):
            if key.endswith("_"):
                delattr(self, key)
        if self.kernel not in ("linear", "rbf"):
            raise ValueError("kernel must be linear or rbf")
        if self.gamma is not None:
            positive(self.gamma, "gamma")
        model = ARDRegressor(
            solver=self.solver,
            noise_variance=self.noise_variance,
            fit_intercept=self.fit_intercept,
            standardize=self.standardize,
            max_iter=self.max_iter,
            tol=self.tol,
            record_history=self.record_history,
            prune_threshold=self.prune_threshold,
            block_size=self.block_size,
            inner_max_iter=self.inner_max_iter,
            inner_tol=self.inner_tol,
        )
        model._validate()
        X, y = validate_data(
            self, X, y, dtype=np.float64, y_numeric=True, ensure_min_samples=2
        )
        self.gamma_ = float(self.gamma) if self.gamma is not None else 1 / X.shape[1]
        positive(self.gamma_, "gamma")
        self.kernel_ = self.kernel
        self._distance_power_ = 0
        if self.kernel == "rbf" and not 2.0**-512 <= self.gamma_ <= 2.0**512:
            # Freeze the binary rescaling at fit time, independent of the
            # other samples in a prediction batch.
            power = int(np.frexp(self.gamma_)[1]) // 2
            bound = max(X.max(), -X.min())
            self._distance_power_ = min(power, max(0, 1023 - int(np.frexp(bound)[1])))
        # With a free intercept, subtract a column constant before rounding
        # the kernel. Keep the dictionary centres in the original coordinates.
        self._origin_ = (
            X[0].copy() if self.fit_intercept and self.kernel == "linear" else None
        )
        self._shift_rbf_ = self.fit_intercept and self.kernel == "rbf"
        model.fit(self._basis(X, X), y)
        j = model.active_set_
        self.relevance_indices_ = j
        self.relevance_vectors_ = X[j]
        self._shifted_offset_ = model.x_offset_[j]
        self._shifted_intercept_ = model.intercept_
        self.coef_ = model.coef_[j]
        shift = (
            self.relevance_vectors_ @ self._origin_
            if self._origin_ is not None
            else np.full(len(j), float(self._shift_rbf_))
        )
        self.basis_offset_ = self._shifted_offset_ + shift
        self.intercept_ = float(self._shifted_intercept_ - shift @ self.coef_)
        self.basis_scale_ = model.x_scale_[j]
        self._conditional_ = model._conditional_
        for name in (
            "feature_variance_",
            "feature_precision_",
            "noise_variance_",
            "noise_precision_",
            "evidence_",
            "objective_",
            "history_",
            "n_iter_",
            "converged_",
            "stop_reason_",
            "noise_floor_reached_",
            "iteration_budget_",
            "inner_n_iter_",
            "inner_dual_gap_",
            "inner_kkt_",
            "max_coordinate_gain_",
            "n_updates_",
            "n_noise_updates_",
            "n_full_recomputations_",
        ):
            if hasattr(model, name):
                setattr(self, name, getattr(model, name))
        return self

    @property
    def posterior_covariance_(self):
        check_is_fitted(self, "coef_")
        return self._conditional_.covariance()

    def predict(self, X, return_std=False):
        """Predict using only relevance vectors, including zero-vector models."""
        check_is_fitted(self, "coef_")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        n, k = len(X), self.coef_.size
        if not k:
            mean = np.full(n, self.intercept_)
            if return_std:
                return mean, np.full(n, np.sqrt(self.noise_variance_))
            return mean
        mean = np.empty(n)
        if return_std:
            std = np.empty(n)
        # Reuse the same kernel block for the posterior variance.
        rows = max(1, (1 << 18) // max(k, X.shape[1]))
        for start in range(0, n, rows):
            b = slice(start, start + rows)
            K = self._basis(X[b], self.relevance_vectors_)
            mean[b] = K @ self.coef_ + self._shifted_intercept_
            if return_std:
                K -= self._shifted_offset_
                K /= self.basis_scale_
                std[b] = np.sqrt(self.noise_variance_ + self._conditional_.variance(K))
        return (mean, std) if return_std else mean
