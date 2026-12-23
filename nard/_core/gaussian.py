"""Scalar Gaussian evidence. All inverse operations use factorizations."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky, qr, solve_triangular, svd


def squares(X):
    return np.einsum("ij,ij->j", X, X)


@dataclass
class Statistics:
    mean: np.ndarray
    diag: np.ndarray
    cost: float
    z: np.ndarray
    trace: float
    rss: float
    fitted: np.ndarray


class Design:
    """Tall design: QR once, keep orthogonal residual and its multiplicity.

    In both spaces only min(n,p) x min(n,p) matrices are factored.
    """

    def __init__(self, X, y, compress=True):
        self.n = len(y)
        self.energy = y @ y
        self.perp = 0.0
        self.X, self.y = X, y
        if X.shape[1] == 0:
            self.eye = np.empty((0, 0))
            return
        if compress and len(y) > X.shape[1]:
            Q, self.X = qr(X, mode="economic", check_finite=False)
            self.y = Q.T @ y
            residual = y - Q @ self.y
            self.perp = residual @ residual
        self.eye = np.eye(len(self.y))

    def _spectral(self, H, g, v, width, active):
        """Filter the weighted design before forming any inverse-noise products."""
        X, y = self.X, self.y
        U, s, Vt = svd(H, full_matrices=False, check_finite=False)
        rtol = max(H.shape) * np.finfo(float).eps
        cutoff = rtol * s[0]
        rank = np.count_nonzero(s > cutoff)
        keep = slice(0, rank)
        if rank < len(s) and s[rank] > 0:
            # The largest column may be unrelated to a small singular pair.
            # Bound cancellation using only columns involved in that pair.
            norms = np.sqrt(squares(H))
            resolved = s > cutoff
            for start in range(rank, len(s), 64):
                b = slice(start, start + 64)
                scale = abs(Vt[b]) @ norms
                resolved[b] = (scale > 0) & (s[b] > rtol * scale)
            if resolved[rank:].any():
                keep = np.flatnonzero(resolved)
                rank = len(keep)
        U, s, Vt = U[:, keep], s[keep], Vt[keep]
        eigen = s * s + v
        projected = U.T @ y
        # Even a roundoff-sized spurious singular value can give a large
        # filter s/v in a null direction. Only use resolved singular pairs.
        mu = np.zeros_like(g, dtype=float)
        mu[active] = np.sqrt(g[active]) * (Vt.T @ ((s / eigen) * projected))
        fitted = X @ mu
        residual = y - fitted
        rss = residual @ residual + self.perp
        perp = self.perp
        if rank < len(y):
            outside = y - U @ projected
            perp += outside @ outside
        remaining = self.n - rank
        cost = (
            np.log(eigen).sum()
            + remaining * np.log(v)
            + projected @ (projected / eigen)
            + perp / v
        )
        trace = np.sum(1 / eigen) + remaining / v

        # In prior-whitened coordinates the null space retains unit variance.
        # Recover small null projections as squared norms, without 1-leverage.
        null = 1 - squares(Vt)
        if rank == H.shape[1]:
            null.fill(0)
        else:
            weak = np.flatnonzero(null < 1e-7)
            for start in range(0, len(weak), 128):
                j = weak[start : start + 128]
                err = -(Vt.T @ Vt[:, j])
                err[j, np.arange(len(j))] += 1
                null[j] = squares(err)
        diag = np.zeros_like(g, dtype=float)
        diag[active] = g[active] * (null + np.einsum("ij,i,ij->j", Vt, v / eigen, Vt))

        # g_j*z_j is the leverage in the retained right singular space.
        # For inactive or very weak columns, dividing this by g_j is
        # unreliable. Project X directly, retaining resolved components
        # outside the weighted column space for possible re-entry.
        z = np.zeros_like(g, dtype=float)
        z[active] = np.einsum("ij,i,ij->j", Vt, s * s / eigen, Vt)
        resolved = (g > 0) & (z >= 1e-7)
        z[resolved] /= g[resolved]
        other = np.flatnonzero(~resolved)
        for start in range(0, len(other), width):
            j = other[start : start + width]
            block = X[:, j]
            scores = U.T @ block
            z[j] = squares(scores / np.sqrt(eigen)[:, None])
            if rank < len(y):
                residual = block - U @ scores
                outside = squares(residual)
                norms2 = squares(block)
                # Reproject almost parallel columns before dividing by v.
                near = (outside < 1e-7 * norms2) & (outside > rtol**2 * norms2)
                if near.any():
                    r = residual[:, near]
                    outside[near] = squares(r - U @ (U.T @ r))
                outside[outside <= rtol**2 * norms2] = 0
                z[j] += outside / v
        if (
            not np.isfinite(cost + rss + trace)
            or not np.isfinite(z).all()
            or not np.isfinite(diag).all()
        ):
            raise FloatingPointError("Gaussian SVD failed; rescale the design")
        return Statistics(mu, diag, cost, z, trace, rss, fitted)

    def evaluate(self, g, v):
        if v <= 0 or not np.isfinite(v) or not np.isfinite(g).all() or (g < 0).any():
            raise FloatingPointError("Invalid ARD variances")
        X, y = self.X, self.y
        if X.shape[1] == 0:
            # With no bases, the observation covariance is v I.
            cost = self.n * np.log(v) + self.energy / v
            trace = self.n / v
            if not np.isfinite(cost) or not np.isfinite(trace):
                raise FloatingPointError("Nonfinite noise-only posterior")
            return Statistics(
                np.empty(0),
                np.empty(0),
                cost,
                np.empty(0),
                trace,
                self.energy,
                np.zeros_like(y),
            )
        # Bound transient design-size workspaces in the common wide case.
        scale = np.sqrt(g)
        width = max(128, 1048576 // len(y))
        if X.shape[1] <= width:
            H = X * scale
            C = H @ H.T
        else:
            H = None
            C = np.zeros_like(self.eye)
            for start in range(0, len(g), width):
                b = slice(start, start + width)
                block = X[:, b] * scale[b]
                C += block @ block.T
        C.flat[:: len(y) + 1] += v
        # Near interpolation avoid squaring the condition number. QR/SVD
        # works on the weighted design before normal equations are formed.
        if v < np.max(C.diagonal()) * 1e-10:
            # Zero-prior columns add only null directions. Their scores are
            # still needed for re-entry and are projected in blocks below.
            active = slice(None)
            if np.count_nonzero(g) < len(g):
                active = np.flatnonzero(g)
                H = X[:, active] * scale[active]
            elif H is None:
                H = X * scale
            return self._spectral(H, g, v, width, active)
        L = cholesky(C, lower=True, check_finite=False)
        root = solve_triangular(L, self.eye, lower=True, check_finite=False)
        w = root @ y
        logdet = 2 * np.log(L.diagonal()).sum()
        trace = np.sum(root * root)
        z = np.empty_like(g)
        mu = np.empty_like(g)
        for start in range(0, len(g), width):
            b = slice(start, start + width)
            Z = root @ X[:, b]
            z[b] = squares(Z)
            mu[b] = g[b] * (Z.T @ w)
        fitted = X @ mu
        e = y - fitted
        remaining = self.n - len(y)
        rss = e @ e + self.perp
        cost = logdet + remaining * np.log(v) + w @ w + self.perp / v
        diag = g * (1 - g * z)
        # Cancellation in nearly identified coefficients. Use the residual
        # form of the conditional variance only for the affected columns.
        weak = np.flatnonzero((g > 0) & (diag < 1e-7 * g))
        for start in range(0, len(weak), 128):
            j = weak[start : start + 128]
            a = (root.T @ (root @ X[:, j])) * g[j]
            residual = -(X.T @ a) * scale[:, None]
            residual[j, np.arange(len(j))] += np.sqrt(g[j])
            diag[j] = squares(residual) + v * squares(a)
        if not np.isfinite(cost + rss + trace) or not np.isfinite(z).all():
            raise FloatingPointError("Gaussian solve failed; rescale the design")
        return Statistics(mu, diag, cost, z, trace + remaining / v, rss, fitted)


class Conditional:
    """Final posterior, with lazy materialization of dense covariance.

    Tall: a precision square root in prior-whitened coordinates.
    Wide: a sample-space factor and blocked predictive variance solves.
    """

    def __init__(self, X, g, v):
        self.scale = np.sqrt(g)
        self.v = v
        H = X * self.scale
        n, p = X.shape
        self.wide = p > n
        if p == 0:
            self.R = np.empty((0, 0), dtype=H.dtype)
            return
        if not self.wide:
            self.R = qr(
                np.vstack((H, np.sqrt(v) * np.eye(p))), mode="r", check_finite=False
            )[0][:p].copy()
        else:
            self.X = X
            self.R = qr(
                np.vstack((H.T, np.sqrt(v) * np.eye(n))), mode="r", check_finite=False
            )[0][:n].copy()

    def variance(self, X):
        if not self.scale.size:
            return np.zeros(len(X))
        result = np.empty(len(X))
        for start in range(0, len(X), 128):
            block = X[start : start + 128]
            if self.wide:
                u = solve_triangular(
                    self.R,
                    self.X @ (block * self.scale**2).T,
                    trans="T",
                    check_finite=False,
                )
                a = solve_triangular(self.R, u, check_finite=False)
                residual = block.T - self.X.T @ a
                residual *= self.scale[:, None]
                value = squares(residual) + self.v * squares(a)
            else:
                B = block * self.scale
                value = self.v * squares(
                    solve_triangular(self.R, B.T, trans="T", check_finite=False)
                )
            result[start : start + len(block)] = value
        return result

    def covariance(self):
        if not self.scale.size:
            return np.empty((0, 0))
        if self.wide:
            T = solve_triangular(
                self.R, self.X * self.scale**2, trans="T", check_finite=False
            )
            S = -(T.T @ T)
            S.flat[:: len(S) + 1] += self.scale**2
            small = np.flatnonzero(S.diagonal() < 1e-7 * self.scale**2)
            if len(small):
                # Write S = E.T E + v A.T A with E = diag(scale) - H.T A.
                # Only form residuals for the nearly determined directions.
                A = solve_triangular(self.R, T, check_finite=False, overwrite_b=True)
                a = A[:, small]
                # Subtract before scaling so identical design columns retain
                # identical residuals even when their fitted variances differ.
                E = -(self.X.T @ a)
                E[small, np.arange(len(small))] += 1
                E *= self.scale[:, None]
                weighted = E.T * self.scale
                S[small] = weighted + (self.v * a.T - weighted @ self.X.T) @ A
                S[:, small] = S[small].T
                S[np.ix_(small, small)] = E.T @ E + self.v * (a.T @ a)
            return S
        T = solve_triangular(self.R, np.diag(self.scale), trans="T", check_finite=False)
        return self.v * (T.T @ T)
