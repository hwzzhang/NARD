"""Full-matrix NARD, Algorithm 1 and Eqs. (15)--(18)."""

import numpy as np

from ._base import BaseNARD, penalized_evidence, posterior


class NARD(BaseNARD):
    """Evidence approximation with an exact posterior and optional Gamma prior."""

    def fit(self, X, y, *, initial_alpha=None):
        """Fit the model, optionally with one initial precision per feature."""
        if initial_alpha is not None:
            design = np.asarray(X)
            values = np.asarray(initial_alpha)
            message = "initial_alpha must contain one finite positive value below alpha_max per feature"
            if design.ndim != 2 or values.shape != (design.shape[1],) or np.iscomplexobj(values):
                raise ValueError(message)
            try:
                initial_alpha = values.astype(float, copy=True)
            except (TypeError, ValueError) as error:
                raise ValueError(message) from error
            if (not np.isfinite(initial_alpha).all() or np.any(initial_alpha <= 0)
                    or np.any(initial_alpha >= self.alpha_max)):
                raise ValueError(message)
        X, Y = self._prepare(X, y)
        n, d = X.shape
        gram, cross = X.T @ X, X.T @ Y
        alpha = np.full(d, self.alpha_init, dtype=float) if initial_alpha is None else initial_alpha
        alpha[np.sum(X * X, axis=0) == 0] = np.inf
        for iteration in range(1, self.max_iter + 1):
            active = np.flatnonzero(np.isfinite(alpha))
            B, sigma, scatter, logdet = posterior(
                X[:, active], Y, alpha[active], gram[np.ix_(active, active)], cross[active])
            covariance, precision = self._network(scatter, n)
            evidence = penalized_evidence(scatter, logdet, precision, n,
                                          self.lambda_, self.covariance_floor,
                                          self.glasso_penalize_diagonal)
            old_variance = 1 / alpha
            alpha[active] = self._alpha_update(B, np.diag(sigma), precision)
            alpha[alpha >= self.alpha_max] = np.inf
            change = float(np.max(np.abs(1 / alpha - old_variance)))
            self.history_.append({'iteration': iteration, 'variance_change': change,
                                  'evidence_before_alpha_update': evidence,
                                  'network_converged': self.network_converged_,
                                  'network_dual_gap': self.network_dual_gap_,
                                  'n_active': int(np.isfinite(alpha).sum())})
            if change <= self.tol and self.network_converged_:
                self.converged_ = True
                break
        # Align the returned posterior and covariance with the final alpha.
        active = np.flatnonzero(np.isfinite(alpha))
        B_active, sigma, scatter, logdet = posterior(
            X[:, active], Y, alpha[active], gram[np.ix_(active, active)], cross[active])
        covariance, precision = self._network(scatter, n)
        B = np.zeros((d, Y.shape[1]))
        B[active] = B_active
        self.posterior_covariance_ = sigma
        self.n_iter_ = iteration
        self.evidence_ = penalized_evidence(scatter, logdet, precision, n,
                                            self.lambda_, self.covariance_floor,
                                            self.glasso_penalize_diagonal)
        return self._finish(B, alpha, covariance, precision)
