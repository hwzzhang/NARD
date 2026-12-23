"""Hybrid NARD with exact evidence checks on complete active-set proposals."""

from copy import copy

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from ._base import BaseNARD, penalized_evidence, residual_scatter
from ._glasso import fortran_glasso
from ._sequential_updates import SequentialState
from .surrogate import spectral_bound, surrogate_step


class HybridNARD(BaseNARD):
    """Greedy coordinate selection with guarded surrogate refinement (Section 5).

    A block of improving coordinates shares one precision matrix. Screen
    tentative MM refinements by exact evidence at that precision. Only then
    solve the network and verify the complete penalized evidence. Fall back
    to the best single coordinate on failure. The final scan is unbatched
    over all features. max_iter counts proposals and tol bounds the largest
    twice-log-evidence coordinate gain per output.
    """

    def __init__(
        self,
        lambda_=0.05,
        max_iter=500,
        tol=1e-6,
        alpha_init=1.0,
        alpha_max=1e9,
        fit_intercept=True,
        standardize=True,
        covariance_floor=1e-8,
        glasso_tol=1e-5,
        glasso_max_iter=200,
        random_state=None,
        gamma_shape=1.0,
        gamma_rate=0.0,
        glasso_backend="fortran",
        glasso_penalize_diagonal=True,
        surrogate_steps=2,
        block_size=100,
    ):
        super().__init__(
            lambda_,
            max_iter,
            tol,
            alpha_init,
            alpha_max,
            fit_intercept,
            standardize,
            covariance_floor,
            glasso_tol,
            glasso_max_iter,
            random_state,
            gamma_shape,
            gamma_rate,
            glasso_backend,
            glasso_penalize_diagonal,
        )
        self.surrogate_steps = surrogate_steps
        self.block_size = block_size

    def _graph(self, scatter, n, previous=None):
        self.n_network_updates_ += 1
        self._previous_pair = previous
        try:
            return self._network(scatter, n)
        finally:
            self._previous_pair = None

    def _network(self, scatter, n):
        """Warm starts must be feasible for the new covariance, even on retries."""
        pair = getattr(self, "_previous_pair", None)
        if (
            pair is None
            or self.glasso_backend != "fortran"
            or not self.lambda_
            or len(scatter) < 32
        ):
            return super()._network(scatter, n)
        sample = (scatter + scatter.T) / (2 * n)
        diag = np.diag_indices(len(sample))
        sample[diag] += self.covariance_floor
        covariance, precision = pair
        dual = np.clip(covariance, sample - self.lambda_, sample + self.lambda_)
        dual[diag] = sample[diag] + (
            self.lambda_ if self.glasso_penalize_diagonal else 0.0
        )
        try:
            cho_factor(dual)
        except np.linalg.LinAlgError:
            return super()._network(scatter, n)
        self.n_warm_starts_ += 1
        v, p, gap, sweeps = fortran_glasso(
            sample,
            self.lambda_,
            self.glasso_tol,
            self.glasso_max_iter,
            self.glasso_penalize_diagonal,
            warm_start=(dual, precision),
        )
        self.network_dual_gap_ = gap
        self.network_n_iter_ = sweeps
        self.network_converged_ = bool(abs(gap) < self.glasso_tol)
        return v, p

    def _score(self, state, precision):
        return penalized_evidence(
            state.R,
            state.logdet_C,
            precision,
            len(state.X),
            self.lambda_,
            self.covariance_floor,
            self.glasso_penalize_diagonal,
        )

    def _refine(self, proposal, rho):
        """Run the MM steps with fixed Omega. Defer deletions to selection."""
        xa = proposal.X[:, proposal.active]
        gram = proposal.G[proposal.active]
        cross = proposal.cross[proposal.active]
        alpha = proposal.alpha
        # Start jointly added rows at their conditional ridge mean. Starting
        # them at zero biases the short MM refinement toward large precisions.
        b = cho_solve(cho_factor(gram + np.diag(alpha)), cross)
        for _ in range(self.surrogate_steps):
            b, diagonal = surrogate_step(xa, cross, gram, b, alpha, rho)
            alpha = self._alpha_update(b, diagonal, proposal.precision)
            if (
                not np.isfinite(alpha).all()
                or np.any(alpha <= 0)
                or np.any(alpha >= self.alpha_max)
            ):
                return None
        return alpha

    @staticmethod
    def _propose(state, features, values):
        # Share immutable training statistics only. Never modify incumbent
        # arrays until the complete proposal passes both checks.
        trial = copy(state)
        added = np.setdiff1d(features, state.active)
        keep = ~np.isin(state.active, features[~np.isfinite(values[features])])
        trial.active = np.concatenate((state.active[keep], added))
        trial.alpha = np.concatenate((state.alpha[keep], values[added]))
        changed = np.isin(trial.active, features)
        trial.alpha[changed] = values[trial.active[changed]]
        trial.G = state.G[:, keep]
        if len(added):
            trial.G = np.column_stack((trial.G, state.X.T @ state.X[:, added]))
        return trial

    @staticmethod
    def _feature_score(state):
        # Y' C^-1 Y = Y'Y - cross' B. At fixed Omega the large Y'Y term
        # and all graph penalties cancel, leaving only active-row products.
        return (
            float(np.sum((state.B @ state.precision) * state.cross[state.active]))
            - state.Y.shape[1] * state.logdet_C
        )

    def _screen(self, proposal, alpha, old_feature_score):
        trial = copy(proposal)
        trial.alpha = alpha
        a = trial.active
        if len(a):
            factor = cho_factor(trial.G[a] + np.diag(alpha), lower=True)
            trial.B = cho_solve(factor, trial.cross[a])
            trial.Sigma = cho_solve(factor, np.eye(len(a)))
            trial.logdet_C = 2 * np.log(np.diag(factor[0])).sum() - np.log(alpha).sum()
        else:
            trial.B = np.empty((0, trial.Y.shape[1]))
            trial.Sigma = np.empty((0, 0))
            trial.logdet_C = 0.0
        return trial, self._feature_score(trial) - old_feature_score

    def _evaluate(self, trial, covariance, warm):
        # Use the stable residual form for the accepted candidate. Delay all
        # full-design Q/F cache updates until the graph is actually accepted.
        trial.R = residual_scatter(
            trial.X[:, trial.active], trial.Y, trial.B, trial.alpha
        )
        previous = (covariance, trial.precision) if warm else None
        v, p = self._graph(trial.R, len(trial.X), previous)
        if not self.network_converged_:
            return None
        score = self._score(trial, p)
        if not np.isfinite(score):
            return None
        return v, p, score

    @staticmethod
    def _refresh(state, precision):
        state.S = state.norms - np.einsum("ij,ij->i", state.G @ state.Sigma, state.G)
        state.Q = state.cross - state.G @ state.B
        state.set_precision(precision)
        state._anchor_active_statistics()

    def fit(self, X, y, *, initial_precision=None):
        """Fit from an empty support and optionally a training-only SPD pilot."""
        for name in ("surrogate_steps", "block_size"):
            value = getattr(self, name)
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer")
        if initial_precision is not None:
            raw = np.asarray(initial_precision)
            outputs = (
                1 if np.ndim(y) == 1 else np.shape(y)[1] if np.ndim(y) == 2 else None
            )
            msg = "initial_precision must be real, finite, symmetric positive definite and shaped (outputs, outputs)"
            if raw.shape != (outputs, outputs) or np.iscomplexobj(raw):
                raise ValueError(msg)
            precision = np.array(raw, dtype=float, copy=True)
            if not np.isfinite(precision).all() or not np.allclose(
                precision, precision.T, rtol=1e-10, atol=1e-10
            ):
                raise ValueError(msg)
            precision = (precision + precision.T) * 0.5
            try:
                covariance = cho_solve(cho_factor(precision), np.eye(outputs))
            except np.linalg.LinAlgError as error:
                raise ValueError(msg) from error
        X, Y = self._prepare(X, y)
        self._require_flat_prior()
        n, d = X.shape
        m = Y.shape[1]
        self.n_network_updates_ = self.n_updates_ = self.n_warm_starts_ = 0
        self.n_surrogate_accepted_ = self.n_rejections_ = self.n_screened_ = 0
        pilot = initial_precision is not None
        if not pilot:
            covariance, precision = self._graph(Y.T @ Y, n)
        state = SequentialState(X, Y, precision)
        score = self.initial_evidence_ = self._score(state, precision)
        threshold = self.tol * m
        values, gains = state.candidates(self.alpha_max)
        # A pilot cannot certify the empty model. Optimize its graph before
        # declaring convergence, and re-scan under that graph.
        if pilot and gains.max() <= threshold:
            covariance, precision = self._graph(state.R, n)
            state.set_precision(precision)
            score = self.initial_evidence_ = self._score(state, precision)
            values, gains = state.candidates(self.alpha_max)
            pilot = False
        for iteration in range(1, self.max_iter + 1):
            feature = int(np.argmax(gains))
            gain = float(gains[feature])
            if gain <= threshold or not self.network_converged_:
                break
            # Do not sum individual gains: correlated proposals can interfere.
            order = np.argsort(-gains, kind="stable")[: self.block_size]
            block = order[(gains[order] > threshold) & (gains[order] >= 0.1 * gain)]
            action = (
                "add"
                if feature not in state.active
                else ("reestimate" if np.isfinite(values[feature]) else "delete")
            )
            proposal = self._propose(state, block, values)
            rho = spectral_bound(X[:, proposal.active])
            before = score
            old_feature_score = self._feature_score(state)
            graph_info = (
                self.network_converged_,
                self.network_dual_gap_,
                self.network_n_iter_,
            )
            required = max(100 * np.finfo(float).eps * (1 + abs(score)), 0.5 * gain)
            accepted = None
            refined_score = None
            fixed_gain = None
            modes = ["surrogate"]
            if len(block) > 1:
                modes.append("block")
            modes.append("coordinate")
            for mode in modes:
                try:
                    if mode == "surrogate":
                        if not len(proposal.active):
                            continue
                        alpha = self._refine(proposal, rho)
                    elif mode == "block":
                        alpha = proposal.alpha
                    else:
                        proposal = self._propose(state, np.array([feature]), values)
                        alpha = proposal.alpha
                    candidate = None
                    if alpha is not None:
                        trial, fixed_gain = self._screen(
                            proposal, alpha, old_feature_score
                        )
                        if fixed_gain > required:
                            candidate = self._evaluate(trial, covariance, not pilot)
                        else:
                            self.n_screened_ += 1
                except (np.linalg.LinAlgError, FloatingPointError):
                    candidate = None
                if candidate is not None:
                    if mode == "surrogate":
                        refined_score = candidate[2]
                    if candidate[2] - before > required:
                        covariance, precision, score = candidate
                        self._refresh(trial, precision)
                        state = trial
                        pilot = False
                        accepted = mode
                        self.n_updates_ += 1
                        self.n_surrogate_accepted_ += int(mode == "surrogate")
                        break
                self.n_rejections_ += 1
            if accepted is None:
                (
                    self.network_converged_,
                    self.network_dual_gap_,
                    self.network_n_iter_,
                ) = graph_info
                if pilot:
                    self.network_converged_ = False
            self.history_.append(
                dict(
                    iteration=iteration,
                    feature=feature,
                    action=action,
                    block=block.tolist(),
                    rho=rho,
                    predicted_gain=gain,
                    fixed_gain=fixed_gain,
                    refined_score=refined_score,
                    accepted=accepted,
                    evidence=score,
                    evidence_gain=score - before,
                    n_active=len(state.active),
                    network_converged=self.network_converged_,
                    network_dual_gap=self.network_dual_gap_,
                )
            )
            if accepted is None:
                break
            values, gains = state.candidates(self.alpha_max)
        self._check_final_network(covariance, state.precision)
        self.max_coordinate_gain_ = max(0.0, float(gains.max()))
        self.converged_ = (
            not pilot
            and self.network_converged_
            and self.max_coordinate_gain_ <= threshold
        )
        self.n_iter_ = len(self.history_)
        self.evidence_ = score
        alpha = np.full(d, np.inf)
        alpha[state.active] = state.alpha
        B = np.zeros((d, m))
        B[state.active] = state.B
        order = np.argsort(state.active)
        self.posterior_covariance_ = state.Sigma[np.ix_(order, order)]
        return self._finish(B, alpha, covariance, state.precision)
