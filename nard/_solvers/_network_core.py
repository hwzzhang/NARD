"""Numerical conditioning for network ARD in the public regression API."""

from collections import deque
import warnings
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from scipy.linalg import cho_factor, cho_solve, solve_triangular, svd
from sklearn.covariance import graphical_lasso

from scipy.sparse.csgraph import connected_components

from .._glasso import _refine_dense_dual, fortran_glasso
from .._base import residual_scatter


def _units(X, common):
    """Preserve relative column lengths for the spectral surrogate."""
    peak = np.max(np.abs(X), axis=0)
    rms = peak * np.sqrt(np.mean((X / np.where(peak > 0, peak, 1)) ** 2, axis=0))
    if common:
        rms.fill(rms.max())
    scale = np.where(rms > 0, rms, 1.0)
    if np.any((scale < 1e-145) | (scale > 1e145)):
        raise ValueError("Feature variance outside floating-point range. Rescale X.")
    return scale


class Conditioned:
    common_scale = False
    raw_cutoff = False
    record_steps = False
    n_network_recoveries_ = 0

    def _prepare(self, X, y, *, allow_rotation=True):
        X, Y = super()._prepare(X, y)
        self._n = len(X)
        self._output_basis = None
        # The unpenalized likelihood and isotropic floor are invariant to
        # orthogonal output rotations. Separate nearly null contrasts before
        # forming a scatter matrix, where their small variances can be lost.
        if allow_rotation and not self.lambda_ and 1 < Y.shape[1] < len(Y):
            threshold = np.sqrt(np.finfo(float).eps)
            floor = len(Y) * self.covariance_floor
            if np.sum(Y**2) * threshold > floor:
                _, d, vt = svd(Y, full_matrices=False, check_finite=False)
                if d[-1] ** 2 + floor < threshold * (d[0] ** 2 + floor):
                    self._output_basis = vt
                    Y = Y @ vt.T
        self.n_network_recoveries_ = 0
        if not self.record_steps:
            self.history_ = deque(maxlen=1)
        self.units_ = _units(X, self.common_scale)
        if self.raw_cutoff:
            self.units_ = np.exp2(np.rint(np.log2(self.units_)))
        self.cutoff_ = (
            self.alpha_max / self.units_**2
            if self.raw_cutoff
            else np.full(X.shape[1], self.alpha_max)
        )
        X /= self.units_
        return X, Y

    def _finish(self, B, alpha, covariance, precision):
        if self._output_basis is not None:
            vt = self._output_basis
            B = B @ vt
            covariance = vt.T @ covariance @ vt
            precision = vt.T @ precision @ vt
            covariance = 0.5 * (covariance + covariance.T)
            precision = 0.5 * (precision + precision.T)
        units = self.units_
        if hasattr(self, "posterior_covariance_"):
            u = units[np.isfinite(alpha)]
            self.posterior_covariance_ /= u[:, None]
            self.posterior_covariance_ /= u[None, :]
        if hasattr(self, "posterior_variance_"):
            self.posterior_variance_ /= units**2
        return super()._finish(
            B / units[:, None], alpha * units**2, covariance, precision
        )

    def _fortran_network(self, scatter, n, S, peak):
        # The native off-diagonal sum subtracts large diagonal terms.
        # Keep warm starts for well-scaled problems.
        scale = S.diagonal().max()
        try:
            if (
                scale < 1e-6
                or scale > 1e6
                or min(peak, S.diagonal().min()) < 1e-8 * scale
            ):
                return self._scaled_components(S)
            return super()._network(scatter, n)
        except RuntimeError as exc:
            if not isinstance(exc.__cause__, (OSError, AttributeError)):
                raise
            raise RuntimeError(
                "Fortran GLASSOFAST is unavailable. Install gfortran and run "
                "python -m nard.build_fortran from the project root."
            ) from exc.__cause__
        except FloatingPointError as exc:
            self.network_converged_ = False
            if "(info=1)" not in str(exc) or len(S) > 256:
                raise
            self.network_n_iter_ = 0
            recovered = self._recover_network(S)
            if recovered is None:
                raise
            return recovered

    def _recover_network(self, S):
        """Refine the original dual box when native precision is unreliable."""
        self.network_converged_ = False
        candidate = S - self.lambda_ * np.sign(S)
        np.fill_diagonal(candidate, S.diagonal())
        # A loose graph solve can mask a small improvement in the outer loop.
        tol = min(1e-8, self.glasso_tol)
        try:
            result = _refine_dense_dual(S, candidate, self.lambda_, tol)
        except np.linalg.LinAlgError:
            return None
        if result is None:
            return None
        V, P, gap = result
        error = np.max(np.abs(V @ P - np.eye(len(S))))
        if not (error <= 1e-8 and abs(gap) < tol):
            return None
        self.network_dual_gap_ = abs(gap)
        self.network_converged_ = True
        self.n_network_recoveries_ += 1
        return V, P

    def _scaled_components(self, S):
        """Separate independent blocks before scaling each GLasso problem."""
        count, labels = connected_components(np.abs(S) > self.lambda_, directed=False)
        V, P = diagonal_pair(self, S.diagonal())
        sizes = np.bincount(labels, minlength=count)
        for label in np.flatnonzero(sizes > 1):
            nodes = np.flatnonzero(labels == label)
            ix = np.ix_(nodes, nodes)
            block = S[ix]
            scale = block.diagonal().max()
            lam = self.lambda_ / scale
            if not lam:
                raise FloatingPointError("Network penalty underflow. Rescale outputs.")
            # Diagonal loading is already in S. Each nontrivial connected
            # component must contain at least one edge at the optimum.
            W, Q, gap, steps = fortran_glasso(
                block / scale,
                lam,
                self.glasso_tol * len(nodes) / len(S),
                self.glasso_max_iter,
                False,
            )
            if not steps:
                raise FloatingPointError(
                    "GLASSOFAST lost nonzero edges. Rescale outputs."
                )
            V[ix], P[ix] = W * scale, Q / scale
            self.network_dual_gap_ += abs(gap)
            self.network_n_iter_ = max(self.network_n_iter_, steps)
        self.network_converged_ = bool(self.network_dual_gap_ < self.glasso_tol)
        return V, P

    def _network(self, scatter, n):
        if not self.lambda_ or len(scatter) == 1:
            return super()._network(scatter, n)
        S = (scatter + scatter.T) / (2 * n)
        diagonal = np.diag_indices_from(S)
        diag = S.diagonal() + self.covariance_floor
        if self.glasso_penalize_diagonal:
            diag += self.lambda_
        S[diagonal] = 0
        peak = np.max(np.abs(S))
        if peak <= self.lambda_:
            return diagonal_pair(self, diag)
        S[diagonal] = diag
        if self.glasso_backend == "fortran":
            V, P = self._fortran_network(scatter, n, S, peak)
            # The diagonal product is a lower bound on the condition number
            # for an inverse pair. Avoid another matrix product on large graphs.
            if (
                self.network_converged_
                and len(S) <= 256
                and diag.max() * P.diagonal().max() > 1 / np.sqrt(self.glasso_tol)
                and np.max(np.abs(V @ P - np.eye(len(S)))) > max(1e-8, self.glasso_tol)
            ):
                recovered = self._recover_network(S)
                if recovered is not None:
                    return recovered
            return V, P
        # Homogeneity of GLasso permits a single common rescaling, including lambda.
        scale = diag.max()
        sample = S / scale
        penalty = self.lambda_ / scale
        # Coordinate-descent warnings alone do not establish a failed graph.
        # Accept only with a feasible dual, a small gap and consistent inverse.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            _, P, costs, count = graphical_lasso(
                sample,
                alpha=penalty,
                tol=self.glasso_tol,
                enet_tol=min(1e-10, self.glasso_tol * 0.001),
                max_iter=self.glasso_max_iter,
                return_costs=True,
                return_n_iter=True,
            )
        self.network_n_iter_ = int(count)
        reported = float(costs[-1][1])
        factor = cho_factor(P)
        inverse = cho_solve(factor, np.eye(len(P)))
        dual = sample + np.clip(inverse - sample, -penalty, penalty)
        dual[diagonal] = sample[diagonal]
        # Complementary slackness fixes the box endpoints on nonzero edges.
        endpoint = np.where(P != 0, sample + penalty * np.sign(P), dual)
        endpoint[diagonal] = sample[diagonal]
        try:
            logdet = 2 * np.log(cho_factor(endpoint)[0].diagonal()).sum()
        except np.linalg.LinAlgError:
            try:
                logdet = 2 * np.log(cho_factor(dual)[0].diagonal()).sum()
            except np.linalg.LinAlgError:
                logdet = -np.inf
        off = np.abs(P)
        off[diagonal] = 0.0
        gap = (
            np.sum(sample * P)
            + penalty * off.sum()
            - len(P)
            - 2 * np.log(factor[0].diagonal()).sum()
            - logdet
        )
        self.network_dual_gap_ = float(gap)
        self.network_converged_ = bool(
            abs(gap) < self.glasso_tol and abs(reported) < self.glasso_tol
        )
        return inverse * scale, P / scale

    def evidence(self, scatter, logdet, precision):
        return self._evidence_terms(scatter, logdet, precision)[1]

    def _evidence_terms(self, scatter, logdet, precision):
        """Twice the log evidence before and after penalties, up to constants."""
        # Subtracting the trace from a large L1 norm can erase small
        # edges and even assign a nonzero penalty to an empty graph.
        penalty = 0.0
        if self.lambda_:
            weights = np.abs(precision)
            if not self.glasso_penalize_diagonal:
                np.fill_diagonal(weights, 0.0)
            penalty = self.lambda_ * weights.sum()
        data = (
            self._n * np.linalg.slogdet(precision)[1]
            - len(precision) * logdet
            - np.sum(scatter * precision.T)
        )
        return data, float(
            data - self._n * penalty
            - self._n * self.covariance_floor * np.trace(precision)
        )


def diagonal_pair(engine, diag):
    if not np.isfinite(diag).all() or (diag <= 0).any():
        raise FloatingPointError("Invalid noise variances")
    with np.errstate(over="ignore"):
        inverse = 1 / diag
    if not np.isfinite(inverse).all():
        raise FloatingPointError("Noise precision overflow. Rescale outputs.")
    engine.network_converged_ = True
    engine.network_dual_gap_ = 0.0
    engine.network_n_iter_ = 0
    return np.diag(diag), np.diag(inverse)


def _spectral(X, Y, g, full):
    """Ridge filter with a direct sum of squares for the diagonal."""
    root = np.sqrt(g)
    A = X * root
    U, s, Vt = svd(A, full_matrices=False, check_finite=False)
    keep = s > np.finfo(float).eps * max(A.shape) * s[0]
    s, Vt = s[keep], Vt[keep]
    inv = 1 / (1 + s * s)
    B = root[:, None] * (Vt.T @ ((s * inv)[:, None] * (U[:, keep].T @ Y)))
    H = Vt * root
    null = 1 - np.sum(Vt**2, axis=0)
    if len(s) == len(g):
        null.fill(0)
    else:
        for j in np.flatnonzero(null < 1e-6):
            r = -Vt[:, j] @ Vt
            r[j] += 1
            null[j] = r @ r
    diag = g * null + inv @ (H * H)
    if full:
        cov = (H.T * inv) @ H
        if len(s) < len(g):
            cov += np.diag(g) - H.T @ H
        np.fill_diagonal(cov, diag)
    else:
        cov = diag
    return B, cov, residual_scatter(X, Y, B, 1 / g), float(np.log1p(s * s).sum())


def ridge(X, Y, g, full=False, gram=None, cross=None, *, objective_tol=None):
    """B, posterior covariance (or diagonal), scatter and log determinant."""
    n, k = X.shape
    if not k:
        return np.empty((0, Y.shape[1])), np.empty((0, 0) if full else 0), Y.T @ Y, 0.0
    root = np.sqrt(g)
    if k <= n:
        if gram is None:
            gram = X.T @ X
        A = root[:, None] * gram * root
    else:
        A = (X * g) @ X.T
    # A large Gram matrix can lose the identity shift in null directions.
    # Resolve log-determinant differences at the requested objective scale.
    limit = 1e8
    if objective_tol is not None:
        limit = min(limit, objective_tol / np.finfo(float).eps)
    if np.max(A.diagonal()) > limit:
        return _spectral(X, Y, g, full)
    A.flat[:: len(A) + 1] += 1
    try:
        factor = cho_factor(A, lower=True, check_finite=False)
    except np.linalg.LinAlgError:
        return _spectral(X, Y, g, full)
    logdet = float(2 * np.log(factor[0].diagonal()).sum())
    if k <= n:
        if cross is None:
            cross = X.T @ Y
        B = root[:, None] * cho_solve(factor, root[:, None] * cross, check_finite=False)
        inv = solve_triangular(factor[0], np.diag(root), lower=True, check_finite=False)
        cov = inv.T @ inv if full else np.einsum("ij,ij->j", inv, inv)
    else:
        Z = solve_triangular(factor[0], X * g, lower=True, check_finite=False)
        B = Z.T @ solve_triangular(factor[0], Y, lower=True, check_finite=False)
        diag = g - np.einsum("ij,ij->j", Z, Z)
        if np.any(diag < 1e-7 * g):
            return _spectral(X, Y, g, full)
        if full:
            cov = Z.T @ Z
            cov *= -1
            np.fill_diagonal(cov, diag)
        else:
            cov = diag
    return B, cov, residual_scatter(X, Y, B, 1 / g), logdet
