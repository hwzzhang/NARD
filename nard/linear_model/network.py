"""Multi-response sparse Bayesian regression."""

from numbers import Real
import warnings

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted, validate_data

from .. import HybridNARD, SequentialNARD, SurrogateNARD
from .._solvers._network_batch import Basic, Surrogate
from .._solvers._network_greedy import Sequential, Hybrid


def _constant_columns(A):
    """Zero exact constants before centering, including repeated decimals."""
    cols = np.flatnonzero(A.max(axis=0) == A.min(axis=0))
    if not cols.size:
        return A, cols
    clean = A.copy()
    clean[:, cols] = 0
    return clean, cols


class _MultiResponse(RegressorMixin, BaseEstimator):
    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.multi_output = True
        tags.target_tags.single_output = False
        return tags

    def _clear_fit(self):
        for key in list(vars(self)):
            if key.endswith("_"):
                delattr(self, key)

    def _fit(self, X, y, **initial):
        X, Y = validate_data(
            self,
            X,
            y,
            multi_output=True,
            y_numeric=True,
            dtype=np.float64,
            ensure_min_samples=2,
        )
        if Y.ndim != 2:
            raise ValueError("y must be a 2D array of shape (n_samples, n_outputs)")
        engine = self._engine(Y.shape[1])
        if (
            X.shape[1] > X.shape[0]
            and self.max_iter is None
            and isinstance(engine, (Sequential, Hybrid))
        ):
            engine.max_iter = 2000
        Y = Y.astype(float, copy=False)
        if self.fit_intercept:
            design, constant_x = _constant_columns(X)
            response, constant_y = _constant_columns(Y)
            engine.fit(design, response, **initial)
            engine.x_offset_[constant_x] = X[0, constant_x]
            engine.intercept_[constant_y] = Y[0, constant_y]
            engine.y_offset_[constant_y] = Y[0, constant_y]
        else:
            engine.fit(X, Y, **initial)
        if not hasattr(engine, "network_inverse_error_"):
            engine._check_final_network(engine.covariance_, engine.precision_)
            engine.converged_ = bool(engine.converged_ and engine.network_converged_)
            if not engine.network_converged_ and hasattr(
                engine, "coordinate_converged_"
            ):
                engine.coordinate_converged_ = False
        for name in (
            "intercept_",
            "y_offset_",
            "rho_",
            "alpha_residual_",
            "normal_residual_",
            "n_pruning_rejections_",
            "n_reactivations_",
            "n_ridge_refreshes_",
            "inactive_residual_",
            "n_updates_",
            "n_surrogate_accepted_",
            "n_rejections_",
            "n_full_recomputations_",
            "covariance_",
            "precision_",
            "partial_correlation_",
            "n_outputs_",
            "network_converged_",
            "network_dual_gap_",
            "network_n_iter_",
            "converged_",
            "x_offset_",
            "x_scale_",
            "active_set_",
            "n_iter_",
            "posterior_variance_",
            "posterior_covariance_",
            "network_initialization_",
            "n_network_recoveries_",
            "n_network_updates_",
            "max_coordinate_gain_",
            "coordinate_converged_",
            "best_coordinate_",
            "n_refinements_",
            "network_condition_estimate_",
            "network_inverse_error_",
        ):
            if hasattr(engine, name):
                setattr(self, name, getattr(engine, name))
        if hasattr(engine, "evidence_"):
            self.objective_ = -engine.evidence_
        self.feature_precision_ = engine.alpha_
        self.feature_variance_ = 1 / engine.alpha_
        self.history_ = engine.history_ if self.record_history else []
        self.approximate_posterior_ = isinstance(engine, SurrogateNARD)
        if not self.network_converged_:
            self.stop_reason_ = "network_not_converged"
        elif self.converged_:
            self.stop_reason_ = (
                "no_evidence_gain"
                if isinstance(engine, (SequentialNARD, HybridNARD))
                or getattr(engine, "refinement", False)
                else "tolerance"
            )
        elif (
            isinstance(engine, HybridNARD)
            and engine.history_
            and engine.history_[-1]["accepted"] is None
        ):
            self.stop_reason_ = "proposal_rejected"
        else:
            self.stop_reason_ = "max_iter"
        self.iteration_budget_ = engine.max_iter
        self.coef_ = engine.coef_
        return X.shape[0]

    def get_support(self, indices=False):
        check_is_fitted(self, "coef_")
        return (
            self.active_set_.copy() if indices else np.isfinite(self.feature_precision_)
        )

    def predict(self, X, return_std=False):
        """Marginal observation std uses plug-in V and fixed intercept.

        Surrogate uses only its approximate posterior diagonal.
        """
        check_is_fitted(self, "coef_")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        j = self.active_set_
        centered = X[:, j] - self.x_offset_[j]
        mean = centered @ self.coef_[:, j].T + self.y_offset_
        if not return_std:
            return mean
        Z = centered / self.x_scale_[j]
        if self.approximate_posterior_:
            factor = (Z * Z) @ self.posterior_variance_[j]
        else:
            factor = np.einsum("ij,ij->i", Z @ self.posterior_covariance_, Z)
        return mean, np.sqrt((1 + factor[:, None]) * self.covariance_.diagonal())


class NARDRegressor(_MultiResponse):
    """Network ARD with explicit graph penalty and off-diagonal default.

    The supported network solver is Fortran GLASSOFAST. The explicit
    "sklearn" backend is retained for experimental comparisons only.
    There is no automatic switch between these backends.

    network_penalty controls off-diagonal sparsity. diagonal_loading adds
    a nonnegative multiple of the identity to the sample covariance, in
    addition to covariance_floor. penalize_diagonal=True ties the loading
    to network_penalty and cannot be combined with an explicit loading.
    diagonal_loading_ records the effective loading without the floor.

    With alpha_max=None, initialize in RMS units (one common input scale
    for surrogate and hybrid). The precision threshold is 1e9 in those
    units for exact solvers. Surrogate uses a fixed spectral bound and
    checks removed rows before stopping. On a small stable support it
    periodically minimizes the same objective in the coefficients
    (n_ridge_refreshes_). A numeric alpha_max requests
    pruning in the supplied design units, after optional standardization.
    With a numeric alpha_max, Surrogate can reduce the spectral bound after
    pruning. Its stopping checks cover the retained features only. Removed
    features cannot re-enter and inactive_residual_ is None.
    Basic and surrogate reject deletions that worsen their objective.

    n_network_recoveries_ counts small GLASSOFAST problems recovered by
    a certified dual solve after the inner coordinate limit. The dual
    solve itself contributes no native matrix sweeps.

    With record_history=True, each Basic entry includes the Gaussian
    log_marginal_likelihood after the network step, before the feature
    update. It includes the normalizing constant and excludes penalties.

    Basic starts with EM. By default, when alpha_max is None, it checks
    all coordinate gains at EM tolerance and every fourth iteration from
    step 64. Profitable variance changes are checked together at fixed
    precision before trying a single coordinate. n_refinements_ counts
    accepted corrections. Set basic_refinement=False to stop on the EM
    variance change, or True to refine even with an explicit alpha_max.
    Basic treats alpha_max as a pruning proposal, not a hard constraint.

    max_coordinate_gain_ for Basic covers all nonnegative single variance
    changes at fixed precision, including pruned columns. With refinement,
    converged_ requires coordinate_converged_ (a valid graph and gain
    <= n_outputs * tol). This tests coordinate optimality only.

    For sequential and hybrid, network_initialization="auto" starts with
    marginal variances if n_outputs >= n_samples, "empirical" otherwise.
    "diagonal" always uses marginal variances. initial_precision overrides
    the pilot. Every final network uses the full graph objective.

    max_iter=None allows 10000 basic steps, 1000 sequential blocks, 5000
    surrogate steps or 1000 hybrid proposals. When features outnumber
    samples the sequential and hybrid limits rise to 2000.
    Surrogate objective_ uses
    the spectral bound, so compare it only at the same curvature.
    """

    def __init__(
        self,
        solver="basic",
        *,
        network_penalty=None,
        network_backend="fortran",
        network_initialization="auto",
        basic_refinement=None,
        penalize_diagonal=False,
        diagonal_loading=None,
        fit_intercept=True,
        standardize=False,
        alpha_max=None,
        covariance_floor=1e-8,
        max_iter=None,
        tol=1e-6,
        network_tol=1e-5,
        network_max_iter=200,
        record_history=False,
    ):
        self.solver = solver
        self.network_penalty = network_penalty
        self.network_backend = network_backend
        self.network_initialization = network_initialization
        self.basic_refinement = basic_refinement
        self.penalize_diagonal = penalize_diagonal
        self.diagonal_loading = diagonal_loading
        self.fit_intercept = fit_intercept
        self.standardize = standardize
        self.alpha_max = alpha_max
        self.covariance_floor = covariance_floor
        self.max_iter = max_iter
        self.tol = tol
        self.network_tol = network_tol
        self.network_max_iter = network_max_iter
        self.record_history = record_history

    def _engine(self, m):
        engines = dict(
            basic=Basic,
            sequential=Sequential,
            surrogate=Surrogate,
            hybrid=Hybrid,
        )
        if self.solver not in engines:
            raise ValueError(f"Unsupported NARD solver {self.solver!r}")
        if self.network_penalty is None and m > 1:
            raise ValueError("network_penalty is required for multiple outputs")
        floor = self.covariance_floor
        loading = self.diagonal_loading
        if loading is not None:
            if self.penalize_diagonal:
                raise ValueError(
                    "diagonal_loading conflicts with penalize_diagonal=True"
                )
            if (
                not isinstance(loading, Real)
                or isinstance(loading, bool)
                or not np.isfinite(loading)
                or loading < 0
            ):
                raise ValueError("diagonal_loading must be finite and nonnegative")
            if not np.isfinite(floor) or floor <= 0:
                raise ValueError("covariance_floor must be finite and positive")
            floor = float(floor) + float(loading)
        limit = self.max_iter
        if limit is None:
            limit = dict(basic=10000, sequential=1000, surrogate=5000, hybrid=1000)[
                self.solver
            ]
        engine = engines[self.solver](
            lambda_=0.0 if self.network_penalty is None else self.network_penalty,
            fit_intercept=self.fit_intercept,
            standardize=self.standardize,
            max_iter=limit,
            tol=self.tol,
            alpha_max=1e9 if self.alpha_max is None else self.alpha_max,
            covariance_floor=floor,
            glasso_backend=self.network_backend,
            glasso_tol=self.network_tol,
            glasso_max_iter=self.network_max_iter,
            glasso_penalize_diagonal=self.penalize_diagonal,
        )

        if self.network_initialization not in ("auto", "empirical", "diagonal"):
            raise ValueError(
                "network_initialization must be auto, empirical or diagonal"
            )
        if self.solver in ("sequential", "hybrid"):
            engine.pilot_mode = self.network_initialization
        elif self.network_initialization != "auto":
            raise ValueError("network_initialization requires sequential or hybrid")
        engine.raw_cutoff = self.alpha_max is not None
        if self.basic_refinement is not None:
            if self.solver != "basic" or not isinstance(
                self.basic_refinement, (bool, np.bool_)
            ):
                raise ValueError(
                    "basic_refinement requires a boolean for solver='basic'"
                )
        if self.solver == "basic":
            engine.refinement = (
                not engine.raw_cutoff
                if self.basic_refinement is None
                else self.basic_refinement
            )
        engine.record_steps = self.record_history
        return engine

    def fit(self, X, y, *, initial_alpha=None, initial_precision=None):
        """Use optional initial_alpha for basic or initial_precision for greedy engines."""
        self._clear_fit()
        for name in (
            "fit_intercept",
            "standardize",
            "record_history",
            "penalize_diagonal",
        ):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise ValueError(f"{name} must be boolean")
        params = {}
        if initial_alpha is not None:
            if self.solver != "basic":
                raise ValueError("initial_alpha requires basic")
            params["initial_alpha"] = initial_alpha
        if initial_precision is not None:
            if self.solver not in ("sequential", "hybrid"):
                raise ValueError("initial_precision requires sequential or hybrid")
            params["initial_precision"] = initial_precision
        n = self._fit(X, y, **params)
        value = (
            self.network_penalty if self.penalize_diagonal else self.diagonal_loading
        )
        self.diagonal_loading_ = float(value or 0.0)
        if (
            self.converged_
            and not self.active_set_.size
            and (
                (self.solver == "surrogate" and self.n_features_in_ > n)
                or (self.solver in ("sequential", "hybrid") and self.n_outputs_ > n)
            )
        ):
            warnings.warn(
                f"{self.solver} selected no active features. Predictions are constant. "
                "Compare held-out performance with solver='basic'.",
                UserWarning,
                stacklevel=2,
            )
        return self
