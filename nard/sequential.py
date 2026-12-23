"""Fast Sequential NARD: exact cached rank-one feature moves and network BCD."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from ._base import BaseNARD, penalized_evidence
from ._sequential_updates import SequentialState


def conditional_statistics(X_active, Y, feature, B, sigma):
    """Direct reference formula for excluded-basis statistics (not the fit loop)."""
    cross = X_active.T @ feature
    s = feature @ feature - cross @ sigma @ cross
    q = Y.T @ feature - B.T @ cross
    return float(max(s, 0.0)), q


def optimal_alpha(s, q, precision):
    """Theorem 3.1 under a flat prior."""
    m = len(q)
    eta = float(q @ precision @ q - m * s)
    return m * s * s / eta if s > 0 and eta > 0 else np.inf


class SequentialNARD(BaseNARD):
    """Greedy evidence maximization with exact fast sequential updates.

    max_iter counts network/feature block cycles, not random sweeps.
    max_inner_iter bounds rank-one feature actions before updating Omega.
    Set max_inner_iter=1 for a network update after every accepted action.
    refresh_interval controls occasional full recomputation against drift.
    tol bounds twice-log-evidence coordinate gain divided by n_outputs.
    All candidates are assessed; ties use the lowest feature index.
    selection='random' samples uniformly among improving coordinates;
    max_inner_iter=1 then gives the paper's per-action network schedule.
    network_initialization='empirical' starts from regularized V_MLE.
    """

    def __init__(self, lambda_=0.05, max_iter=500, tol=1e-6,
                 alpha_init=1.0, alpha_max=1e9, fit_intercept=True,
                 standardize=True, covariance_floor=1e-8,
                 glasso_tol=1e-5, glasso_max_iter=200, random_state=None,
                 gamma_shape=1.0, gamma_rate=0.0,
                 max_inner_iter=100, refresh_interval=100,
                 glasso_backend='fortran', glasso_penalize_diagonal=True,
                 selection='greedy', network_initialization='empirical'):
        super().__init__(lambda_, max_iter, tol, alpha_init, alpha_max,
                         fit_intercept, standardize, covariance_floor,
                         glasso_tol, glasso_max_iter, random_state,
                         gamma_shape, gamma_rate, glasso_backend,
                         glasso_penalize_diagonal)
        self.max_inner_iter = max_inner_iter
        self.refresh_interval = refresh_interval
        self.selection = selection
        self.network_initialization = network_initialization

    def fit(self, X, y, *, initial_precision=None):
        """Fit, optionally starting Omega at a supplied SPD output precision.

        The initial feature set remains empty. All feature candidates and
        subsequent network blocks optimize the same penalized evidence.
        The supplied matrix uses the original output units and is copied.
        """
        start = None
        start_covariance = None
        if initial_precision is not None:
            raw = np.asarray(initial_precision)
            outputs = 1 if np.ndim(y) == 1 else np.shape(y)[1] if np.ndim(y) == 2 else None
            message = 'initial_precision must be finite, real, symmetric positive definite, and shaped (outputs, outputs)'
            if np.iscomplexobj(raw) or raw.shape != (outputs, outputs):
                raise ValueError(message)
            start = np.array(raw, dtype=float, copy=True)
            if not np.isfinite(start).all() or not np.allclose(start, start.T, rtol=1e-10, atol=1e-10):
                raise ValueError(message)
            start = (start + start.T) / 2
            try:
                start_covariance = cho_solve(cho_factor(start), np.eye(outputs))
            except np.linalg.LinAlgError as error:
                raise ValueError(message) from error
        if self.selection not in ('greedy', 'random'):
            raise ValueError('selection must be "greedy" or "random"')
        if self.network_initialization not in ('empirical', 'diagonal'):
            raise ValueError('network_initialization must be "empirical" or "diagonal"')
        X, Y = self._prepare(X, y)
        self._require_flat_prior()
        for name in ('max_inner_iter', 'refresh_interval'):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        n, d = X.shape
        m = Y.shape[1]
        variance = np.mean(Y * Y, axis=0) + self.covariance_floor
        if self.glasso_penalize_diagonal:
            variance += self.lambda_
        covariance, precision = np.diag(variance), np.diag(1 / variance)
        self.n_network_updates_ = 0
        if start is not None:
            covariance, precision = start_covariance, start
        elif self.network_initialization == 'empirical':
            covariance, precision = self._network(Y.T @ Y, n)
            self.n_network_updates_ += 1
        state = SequentialState(X, Y, precision)
        rng = np.random.default_rng(self.random_state) if self.selection == 'random' else None
        def evidence(omega):
            return penalized_evidence(state.R, state.logdet_C, omega, n,
                                      self.lambda_, self.covariance_floor,
                                      self.glasso_penalize_diagonal)
        score = evidence(precision)
        self.initial_evidence_ = score
        self.coordinate_history_ = []
        self.n_steps_ = self.n_updates_ = 0
        def candidates():
            self.n_steps_ += 1
            return state.candidates(self.alpha_max)
        threshold = self.tol * m
        for iteration in range(1, self.max_iter + 1):
            start_score = score
            accepted = 0
            for _ in range(self.max_inner_iter):
                if state.since_rebuild >= self.refresh_interval:
                    state.rebuild()
                    score = evidence(precision)
                new_alpha, gains = candidates()
                feature = int(np.argmax(gains))
                gain = float(gains[feature])
                if gain <= threshold:
                    break
                if rng is not None:
                    feature = int(rng.choice(np.flatnonzero(gains > threshold)))
                    gain = float(gains[feature])
                before = score
                action = state.apply(feature, float(new_alpha[feature]))
                score += gain
                self.n_updates_ += 1
                accepted += 1
                self.coordinate_history_.append({
                    'iteration': iteration, 'feature': feature, 'action': action,
                    'accepted': True, 'alpha': float(new_alpha[feature]),
                    'evidence_gain': gain, 'evidence_before': before,
                    'evidence_proposed': score,
                })
            # S, Q, Sigma and B do not depend on Omega in the NARD prior.
            # Changing Omega only requires refreshing the whitened row caches.
            old_score = evidence(precision)
            new_covariance, new_precision = self._network(state.R, n)
            self.n_network_updates_ += 1
            candidate_score = evidence(new_precision)
            network_gain = candidate_score - old_score
            network_accepted = network_gain >= 0
            if network_accepted:
                covariance, precision = new_covariance, new_precision
                state.set_precision(precision)
                score = candidate_score
            else:
                # An inexact GLasso solve must never undo feature improvements.
                score = old_score
            _, gains = candidates()
            max_gain = max(0.0, float(gains.max()))
            numerical_tolerance = 100 * np.finfo(float).eps * (1 + abs(score))
            network_ok = (network_gain >= -numerical_tolerance
                          and self.network_converged_)
            # Recompute before declaring convergence, to rule out stale caches.
            if max_gain <= threshold and network_ok and state.since_rebuild:
                state.rebuild()
                score = evidence(precision)
                _, gains = candidates()
                max_gain = max(0.0, float(gains.max()))
            self.history_.append({
                'iteration': iteration, 'evidence': score,
                'evidence_gain': score - start_score, 'accepted_updates': accepted,
                'network_gain': max(0.0, network_gain),
                'network_accepted': network_accepted,
                'network_converged': self.network_converged_,
                'network_dual_gap': self.network_dual_gap_,
                'max_coordinate_gain': max_gain, 'n_active': len(state.active),
            })
            if max_gain <= threshold and network_ok:
                self.converged_ = True
                break
        if state.since_rebuild:
            state.rebuild()
            # Align the returned network with the final rebuilt scatter.
            new_covariance, new_precision = self._network(state.R, n)
            self.n_network_updates_ += 1
            candidate_score = evidence(new_precision)
            old_score = evidence(precision)
            tolerance = 100 * np.finfo(float).eps * (1 + abs(old_score))
            if candidate_score >= old_score - tolerance:
                covariance, precision = new_covariance, new_precision
                state.set_precision(precision)
        alpha = np.full(d, np.inf)
        alpha[state.active] = state.alpha
        B = np.zeros((d, m))
        B[state.active] = state.B
        order = np.argsort(state.active)
        self.posterior_covariance_ = state.Sigma[np.ix_(order, order)]
        self.n_full_recomputations_ = state.n_rebuilds
        self.n_iter_ = iteration
        self.evidence_ = evidence(precision)
        self.max_coordinate_gain_ = max(0.0, float(candidates()[1].max()))
        if self.max_coordinate_gain_ > threshold:
            self.converged_ = False
        return self._finish(B, alpha, covariance, precision)
