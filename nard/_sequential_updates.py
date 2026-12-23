"""Exact rank-one sequential updates for the matrix-normal NARD model.

Independent derivation: docs/sequential_derivation.md. All sample arrays
are row-oriented. No d*d Gram matrix or N*N sample inverse is maintained.
"""

import numpy as np
from scipy.linalg import cholesky

from ._base import posterior


class SequentialState:
    """Cached posterior, all-candidate statistics, and output scatter.

    active: ordered feature indices; alpha: precisions in that order.
    Sigma: active posterior column covariance; B: posterior mean W.T.
    G: X.T @ X_active; S: diag(X.T @ C^-1 @ X).
    Q: X.T @ C^-1 @ Y; R: Y.T @ C^-1 @ Y.
    F=Q@L and M=B@L, with L@L.T=Omega, avoid q*q products per candidate.
    """

    def __init__(self, X, Y, precision):
        self.X, self.Y = X, Y
        self.norms = np.einsum('ij,ij->j', X, X)
        self.cross = X.T @ Y
        self.active = np.empty(0, dtype=int)
        self.alpha = np.empty(0)
        self.Sigma = np.empty((0, 0))
        self.B = np.empty((0, Y.shape[1]))
        self.G = np.empty((X.shape[1], 0))
        self.S = self.norms.copy()
        self.Q = self.cross.copy()
        self.R = Y.T @ Y
        self.logdet_C = 0.0
        self.n_rebuilds = 0
        self.since_rebuild = 0
        self.set_precision(precision)

    def set_precision(self, precision):
        self.precision = precision
        if np.count_nonzero(precision) == len(precision):
            self.L = np.sqrt(np.diag(precision))  # diagonal fast path
        else:
            self.L = cholesky(precision, lower=True, check_finite=False)
        self.F = self.whiten(self.Q)
        self.M = self.whiten(self.B)

    def whiten(self, values):
        return values * self.L if self.L.ndim == 1 else values @ self.L

    def rebuild(self):
        """Occasional drift control, never part of the rank-one action itself."""
        self.B, self.Sigma, self.R, self.logdet_C = posterior(
            self.X[:, self.active], self.Y, self.alpha,
            self.G[self.active], self.cross[self.active])
        self.S = self.norms - np.einsum('ij,ij->i', self.G @ self.Sigma, self.G)
        self.Q = self.cross - self.G @ self.B
        self.F = self.whiten(self.Q)
        self.M = self.whiten(self.B)
        self.since_rebuild = 0
        self.n_rebuilds += 1
        self._anchor_active_statistics()

    def _anchor_active_statistics(self):
        # For an included basis S_i=a_i(1-a_i*Sigma_ii), Q_i=a_i*B_i.
        # These equivalent expressions reduce cancellation in strong bases.
        if len(self.active):
            self.S[self.active] = self.alpha * (1 - self.alpha * np.diag(self.Sigma))
            self.Q[self.active] = self.alpha[:, None] * self.B
            self.F[self.active] = self.alpha[:, None] * self.M

    def candidates(self, alpha_max=np.inf):
        """All exact coordinate optima and twice-log-evidence gains.

        The empty-model value is represented by alpha=inf. A proposed
        finite precision above alpha_max becomes a deletion candidate;
        it is performed only if it actually improves the objective.
        """
        m = self.Y.shape[1]
        energy = np.einsum('ij,ij->i', self.F, self.F)
        s = self.S.copy()
        conditional_energy = energy.copy()
        if len(self.active):
            diagonal = np.diag(self.Sigma)
            s[self.active] = 1 / diagonal - self.alpha
            conditional_energy[self.active] = np.einsum('ij,ij->i', self.M, self.M) / diagonal**2
        eta = conditional_energy - m * s
        new_alpha = np.full(len(s), np.inf)
        good = (eta > 0) & (s > 0) & (self.norms > 0)
        new_alpha[good] = m * s[good]**2 / eta[good]
        new_alpha[new_alpha >= alpha_max] = np.inf
        gains = np.zeros(len(s))
        finite = np.isfinite(new_alpha)
        gains[finite] = energy[finite] / (new_alpha[finite] + self.S[finite]) - m * np.log1p(self.S[finite] / new_alpha[finite])
        if len(self.active):
            diagonal = np.diag(self.Sigma)
            row_energy = np.einsum('ij,ij->i', self.M, self.M)
            proposed = new_alpha[self.active]
            deleting = ~np.isfinite(proposed)
            active_gain = np.empty(len(self.active))
            active_gain[deleting] = (-m * np.log(self.alpha[deleting] * diagonal[deleting])
                                      - row_energy[deleting] / diagonal[deleting])
            keep = ~deleting
            delta = proposed[keep] - self.alpha[keep]
            denominator = 1 + delta * diagonal[keep]
            active_gain[keep] = (m * (np.log(proposed[keep] / self.alpha[keep])
                                       - np.log1p(delta * diagonal[keep]))
                                  - (delta / denominator) * row_energy[keep])
            gains[self.active] = active_gain
        if not np.isfinite(gains).all():
            raise FloatingPointError('Nonfinite sequential evidence gain; rebuild statistics')
        return new_alpha, gains

    def apply(self, feature, new_alpha):
        """Apply one add / reestimate / delete using only rank-one algebra."""
        positions = np.flatnonzero(self.active == feature)
        if not len(positions):
            if not np.isfinite(new_alpha) or new_alpha <= 0:
                raise ValueError('An addition requires a finite positive precision')
            gram_column = self.X.T @ self.X[:, feature]
            u = self.Sigma @ gram_column[self.active]
            c = gram_column - self.G @ u
            variance = 1 / (new_alpha + self.S[feature])
            q = self.Q[feature].copy()
            f = self.F[feature].copy()
            b, b_white = variance * q, variance * f
            r = len(self.active)
            sigma = np.empty((r + 1, r + 1))
            sigma[:r, :r] = self.Sigma + variance * np.outer(u, u)
            sigma[:r, r] = sigma[r, :r] = -variance * u
            sigma[r, r] = variance
            self.B = np.vstack((self.B - np.outer(u, b), b))
            self.M = np.vstack((self.M - np.outer(u, b_white), b_white))
            self.Sigma = sigma
            self.S -= variance * c**2
            self.Q -= np.outer(c, b)
            self.F -= np.outer(c, b_white)
            self.R -= variance * np.outer(q, q)
            # S has already changed, so use the Schur complement 1/variance.
            self.logdet_C += -np.log(new_alpha * variance)
            self.G = np.column_stack((self.G, gram_column))
            self.active = np.append(self.active, feature)
            self.alpha = np.append(self.alpha, new_alpha)
            action = 'add'
        else:
            j = int(positions[0])
            v = self.Sigma[:, j].copy()
            b, b_white = self.B[j].copy(), self.M[j].copy()
            t = self.G @ v
            if np.isfinite(new_alpha):
                if new_alpha <= 0:
                    raise ValueError('Precision must be positive')
                delta = new_alpha - self.alpha[j]
                denominator = 1 + delta * v[j]
                kappa = delta / denominator
                self.Sigma -= kappa * np.outer(v, v)
                self.B -= kappa * np.outer(v, b)
                self.M -= kappa * np.outer(v, b_white)
                self.S += kappa * t**2
                self.Q += kappa * np.outer(t, b)
                self.F += kappa * np.outer(t, b_white)
                self.R += kappa * np.outer(b, b)
                self.logdet_C += np.log1p(delta * v[j]) - np.log(new_alpha / self.alpha[j])
                self.alpha[j] = new_alpha
                action = 'reestimate'
            else:
                variance = v[j]
                keep = np.arange(len(v)) != j
                self.Sigma = (self.Sigma - np.outer(v, v) / variance)[np.ix_(keep, keep)]
                self.B = (self.B - np.outer(v, b) / variance)[keep]
                self.M = (self.M - np.outer(v, b_white) / variance)[keep]
                self.S += t**2 / variance
                self.Q += np.outer(t, b) / variance
                self.F += np.outer(t, b_white) / variance
                self.R += np.outer(b, b) / variance
                self.logdet_C += np.log(self.alpha[j] * variance)
                self.G = self.G[:, keep]
                self.active = self.active[keep]
                self.alpha = self.alpha[keep]
                action = 'delete'
        self.since_rebuild += 1
        self._anchor_active_statistics()
        return action
