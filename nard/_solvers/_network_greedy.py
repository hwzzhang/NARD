"""Exact coordinate scans and guarded block proposals for network ARD."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .._sequential_updates import SequentialState
from ..sequential import SequentialNARD
from ..hybrid import HybridNARD
from ..surrogate import spectral_bound
from ._network_core import Conditioned, diagonal_pair, ridge


def _pilot(omega, m):
    P = np.asarray(omega)
    msg = (
        "initial_precision must be a finite, symmetric positive definite output matrix"
    )
    if P.shape != (m, m) or np.iscomplexobj(P):
        raise ValueError(msg)
    P = P.astype(float)
    if not np.isfinite(P).all() or not np.allclose(P, P.T, rtol=1e-10, atol=1e-10):
        raise ValueError(msg)
    P = (P + P.T) / 2
    try:
        return cho_solve(cho_factor(P), np.eye(m)), P
    except np.linalg.LinAlgError as exc:
        raise ValueError(msg) from exc


def _factor(state):
    a = state.active
    state.B, state.Sigma, state.R, state.logdet_C = ridge(
        state.X[:, a], state.Y, 1 / state.alpha, True, state.G[a], state.cross[a]
    )
    state.n_rebuilds += 1
    state.since_rebuild = 0


def _refresh(state, P):
    state.S = state.norms - np.einsum("ij,ij->i", state.G @ state.Sigma, state.G)
    state.Q = state.cross - state.G @ state.B
    state.set_precision(P)
    state._anchor_active_statistics()


def _repair_aligned(state):
    """Evaluate nearly projected columns with augmented ridge residuals."""
    a = state.active
    if not a.size:
        return
    suspect = state.S < 1e-7 * state.norms
    suspect[a] = False
    idx = np.flatnonzero(suspect)
    if not len(idx):
        return
    A = state.X[:, a]
    R = state.Y - A @ state.B
    for start in range(0, len(idx), 128):
        b = idx[start : start + 128]
        w = state.Sigma @ state.G[b].T
        residual = state.X[:, b] - A @ w
        penalty = state.alpha[:, None] * w
        state.S[b] = np.sum(residual**2, axis=0) + np.sum(w * penalty, axis=0)
        state.Q[b] = residual.T @ R + penalty.T @ state.B
        state.F[b] = state.whiten(state.Q[b])


def scan(state, cap):
    """Use a rank-one variance increment d/S at current-model S and Q."""
    _repair_aligned(state)
    a = state.active
    m = state.Y.shape[1]
    S = state.S
    energy = np.einsum("ij,ij->i", state.F, state.F)
    ratio = np.divide(energy, m * S, out=np.zeros_like(S), where=S > 0)
    # At the lower endpoint 1 + d = alpha * H_jj. Use that product
    # directly when deleting a high-leverage feature.
    remaining = np.ones(len(S))
    remaining[a] = state.alpha * state.Sigma.diagonal()
    delete = np.zeros_like(S)
    delete[a] = (
        -m * np.log(remaining[a])
        - np.einsum("ij,ij->i", state.M, state.M) / state.Sigma.diagonal()
    )
    alpha = np.full_like(S, np.inf)
    gains = delete.copy()
    j = np.flatnonzero((ratio > remaining) & (S > 0))
    limit = np.nextafter(cap[j], 0.0)
    alpha[j] = np.minimum(S[j] / (ratio[j] - remaining[j]), limit)
    # If the unconstrained solution is below the variance threshold,
    # evaluate both feasible endpoints. Avoid differencing large scores.
    t = np.maximum(ratio[j], remaining[j] + S[j] / limit)
    gain = m * (ratio[j] * ((t - 1) / t) - np.log(t))
    take = gain > delete[j]
    gains[j[take]] = gain[take]
    alpha[j[~take]] = np.inf
    if not np.isfinite(gains).all():
        raise FloatingPointError("Nonfinite NARD coordinate gain")
    return alpha, gains


class Greedy(Conditioned):
    pilot_mode = "auto"

    def fit(self, X, y, *, initial_precision=None):
        X, Y = self._prepare(
            X,
            y,
            allow_rotation=initial_precision is None and self.pilot_mode != "diagonal",
        )
        n, d = X.shape
        m = Y.shape[1]
        self.n_network_updates_ = self.n_updates_ = self.n_warm_starts_ = 0
        self.n_rejections_ = self.n_surrogate_accepted_ = self.n_screened_ = 0
        mode = self.pilot_mode
        if initial_precision is not None:
            mode = "provided"
        elif mode == "auto":
            mode = "diagonal" if m >= n else "empirical"
        self.network_initialization_ = mode
        pilot = mode != "empirical"
        if mode == "provided":
            V, P = _pilot(initial_precision, m)
        elif mode == "diagonal":
            diag = np.einsum("ij,ij->j", Y, Y) / n + self.covariance_floor
            if self.glasso_penalize_diagonal:
                diag += self.lambda_
            V, P = diagonal_pair(self, diag)
        else:
            V, P = self._graph(Y.T @ Y, n)
        state = SequentialState(X, Y, P)
        threshold = m * self.tol
        values, gains = scan(state, self.cutoff_)
        if pilot and gains.max() <= threshold:
            V, P = self._graph(state.R, n)
            state.set_precision(P)
            values, gains = scan(state, self.cutoff_)
            pilot = False
        score = self.evidence(state.R, 0.0, P)
        self.n_iter_ = 0
        for i in range(1, self.max_iter + 1):
            if gains.max() <= threshold or not self.network_converged_:
                break
            result = self._move(state, V, score, values, gains, pilot)
            state, V, new_score, row = result
            row.update(
                iteration=i,
                evidence=new_score,
                evidence_gain=new_score - score,
                n_active=len(state.active),
                network_converged=self.network_converged_,
                network_dual_gap=self.network_dual_gap_,
            )
            score = new_score
            self.n_iter_ = i
            self.history_.append(row)
            if row["accepted"] is None:
                if pilot:
                    self.network_converged_ = False
                break
            pilot = False
            values, gains = scan(state, self.cutoff_)
            row["max_coordinate_gain"] = float(max(0.0, gains.max()))
        self.max_coordinate_gain_ = float(max(0.0, gains.max()))
        self.converged_ = bool(
            not pilot
            and self.network_converged_
            and self.max_coordinate_gain_ <= threshold
        )
        self.n_full_recomputations_ = state.n_rebuilds
        self.evidence_ = score
        alpha = np.full(d, np.inf)
        alpha[state.active] = state.alpha
        B = np.zeros((d, m))
        B[state.active] = state.B
        order = np.argsort(state.active)
        self.posterior_covariance_ = state.Sigma[np.ix_(order, order)]
        return self._finish(B, alpha, V, state.precision)


class Sequential(Greedy, SequentialNARD):
    def _graph(self, R, n):
        self.n_network_updates_ += 1
        return self._network(R, n)

    def _move(self, state, V, score, values, gains, pilot):
        m = state.Y.shape[1]
        moves = 0
        for k in range(self.max_inner_iter):
            j = int(gains.argmax())
            if gains[j] <= m * self.tol:
                break
            value = values[j]
            state.apply(j, value)
            moves += 1
            if k + 1 == self.max_inner_iter:
                break
            if state.since_rebuild >= self.refresh_interval or np.any(
                state.norms[state.active] * state.Sigma.diagonal() > 1e5
            ):
                _factor(state)
                _refresh(state, state.precision)
            values, gains = scan(state, self.cutoff_)
        self.n_updates_ += moves
        # Rank-one downdates can cancel the entire scatter near interpolation.
        _factor(state)
        fixed = self.evidence(state.R, state.logdet_C, state.precision)
        previous = V
        V, P = self._graph(state.R, len(state.X))
        updated = self.evidence(state.R, state.logdet_C, P)
        slack = 500 * np.finfo(float).eps * (1 + abs(score))
        if fixed < score - slack:
            raise FloatingPointError("Sequential feature block decreased the evidence")
        if updated < fixed - slack:
            self.network_converged_ = False
            V, P, updated = previous, state.precision, fixed
        _refresh(state, P)
        return (
            state,
            V,
            updated,
            dict(
                accepted="coordinate",
                accepted_updates=moves,
                network_gain=updated - fixed,
                network_accepted=self.network_converged_,
            ),
        )


class Hybrid(Greedy, HybridNARD):
    common_scale = True

    def _move(self, state, V, score, values, gains, pilot):
        j = int(gains.argmax())
        gain = float(gains[j])
        order = np.argsort(-gains, kind="stable")[: self.block_size]
        block = order[
            (gains[order] > len(state.precision) * self.tol)
            & (gains[order] >= 0.1 * gain)
        ]
        proposal = self._propose(state, block, values)
        rho = spectral_bound(state.X[:, proposal.active])
        info = self.network_converged_, self.network_dual_gap_, self.network_n_iter_
        required = max(100 * np.finfo(float).eps * (1 + abs(score)), 0.5 * gain)
        row = dict(
            feature=j,
            block=block.tolist(),
            predicted_gain=gain,
            action="add"
            if j not in state.active
            else ("delete" if np.isinf(values[j]) else "reestimate"),
            accepted=None,
            refined_score=None,
            fixed_gain=None,
            rho=rho * self.units_[0] ** 2,
        )
        modes = (
            ["surrogate", "block", "coordinate"]
            if len(block) > 1
            else ["surrogate", "coordinate"]
        )
        for mode in modes:
            if mode == "coordinate":
                trial = self._propose(state, np.array([j]), values)
            else:
                trial = (
                    self._propose(state, block, values) if mode == "block" else proposal
                )
            try:
                if mode == "surrogate":
                    if not trial.active.size:
                        continue
                    alpha = self._refine(trial, rho)
                    if alpha is None or np.any(alpha >= self.cutoff_[trial.active]):
                        continue
                    trial.alpha = alpha
                _factor(trial)
                fixed = self.evidence(trial.R, trial.logdet_C, state.precision)
                row["fixed_gain"] = fixed - score
                if fixed - score <= required:
                    self.n_screened_ += 1
                    self.n_rejections_ += 1
                    continue
                previous = None if pilot else (V, state.precision)
                cov, P = self._graph(trial.R, len(state.X), previous)
                value = self.evidence(trial.R, trial.logdet_C, P)
                if mode == "surrogate":
                    row["refined_score"] = value
                if self.network_converged_ and value - score > required:
                    _refresh(trial, P)
                    self.n_updates_ += 1
                    self.n_surrogate_accepted_ += int(mode == "surrogate")
                    row["accepted"] = mode
                    return trial, cov, value, row
            except (np.linalg.LinAlgError, FloatingPointError):
                if mode == "coordinate":
                    raise
            self.n_rejections_ += 1
        self.network_converged_, self.network_dual_gap_, self.network_n_iter_ = info
        return state, V, score, row
