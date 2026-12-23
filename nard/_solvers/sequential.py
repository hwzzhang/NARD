"""Tipping & Faul (2003) scalar Gaussian rank-one optimization."""

import numpy as np
from scipy.linalg import qr, solve_triangular

from .._sequential_updates import SequentialState
from .batch import Solution


class ScalarState:
    """Use the existing rank-one algebra at a=v/gamma and Omega=1/v.

    Noise changes invalidate the relative precisions. The Gram columns
    survive a refresh, but the entire posterior and S/Q are recomputed.
    """

    def __init__(self, X, y, v):
        self.cache = SequentialState(X, y[:, None], np.array([[1 / v]]))
        self.v = v
        self.g = np.zeros(X.shape[1])
        self._projection = None

    def refresh(self, v):
        state = self.cache
        state.alpha = v / self.g[state.active]
        if np.any(state.alpha < 1e-7 * state.norms[state.active]):
            self._refresh_qr()
        else:
            self._projection = None
            state.rebuild()
        state.set_precision(np.array([[1 / v]]))
        self.v = v

    def _refresh_qr(self):
        """Rebuild from the augmented ridge problem before forming a Gram matrix."""
        state = self.cache
        n, k = len(state.X), len(state.active)
        if not k:
            self._projection = None
            state.rebuild()
            return
        A = np.vstack((state.X[:, state.active], np.diag(np.sqrt(state.alpha))))
        Q, R = qr(A, mode="economic", check_finite=False)
        rhs = Q[:n].T @ state.Y
        state.B = solve_triangular(R, rhs, check_finite=False)
        root = solve_triangular(R, np.eye(k), check_finite=False)
        state.Sigma = root @ root.T
        residual = -(Q @ rhs)
        residual[:n] += state.Y
        state.R = residual.T @ residual
        state.logdet_C = 2 * np.log(abs(R.diagonal())).sum() - np.log(state.alpha).sum()
        self._projection = Q
        state.Q = state.X.T @ (residual[:n] - Q[:n] @ (Q.T @ residual))
        for start in range(0, len(state.S), 1024):
            b = slice(start, start + 1024)
            scores = Q[:n].T @ state.X[:, b]
            state.S[b] = state.norms[b] - np.einsum("ij,ij->j", scores, scores)
        state.S[state.active] = state.alpha * (1 - state.alpha * state.Sigma.diagonal())
        state.Q[state.active] = state.alpha[:, None] * state.B
        state.since_rebuild = 0
        state.n_rebuilds += 1

    def change(self, j, gamma):
        state = self.cache
        old = self.g[j]
        if old > 0 and gamma > 1e6 * old:
            # A near-unit leverage in the prior can make the rank-one
            # denominator 1 + (new_alpha - old_alpha) Sigma_jj round to zero.
            self.g[j] = gamma
            self.refresh(self.v)
            return "reestimate"
        action = state.apply(j, self.v / gamma if gamma > 0 else np.inf)
        self.g[j] = gamma
        check = (
            self._projection is not None
            or state.norms[j] * max(gamma, old) > 1e7 * self.v
        )
        self._projection = None
        if check:
            # A large variance alone is harmless on orthogonal designs.
            # norm_j^2 * Sigma_jj grows when the active columns align.
            inflation = state.norms[state.active] * state.Sigma.diagonal()
            if action == "delete" or np.any(inflation > 1e4):
                self.refresh(self.v)
        return action

    def cost(self):
        state = self.cache
        scatter = state.R[0, 0]
        if state.since_rebuild:
            # Rank-one scatter subtraction may lose the entire residual
            # near interpolation. Only history requests intermediate costs.
            beta = state.B[:, 0]
            residual = state.Y[:, 0] - state.X[:, state.active] @ beta
            scatter = residual @ residual + (beta * state.alpha) @ beta
        return float(state.logdet_C + len(state.X) * np.log(self.v) + scatter / self.v)

    def _aligned(self):
        # After a nearly exact projection, subtracting two Gram diagonals
        # loses the small residual. Recompute only suspect inactive bases
        # via inner products of augmented ridge residuals.
        state = self.cache
        a = state.active
        if not len(a):
            return []
        j = np.flatnonzero(
            (self.g == 0) & (state.norms > 0) & (state.S < 1e-7 * state.norms)
        )
        if not len(j):
            return []
        X = state.X[:, a]
        yres = state.Y[:, 0] - X @ state.B[:, 0]
        redundant = []
        for start in range(0, len(j), 64):
            b = j[start : start + 64]
            if self._projection is not None:
                Q = self._projection
                n = len(X)
                residual = -(Q @ (Q[:n].T @ state.X[:, b]))
                residual[:n] += state.X[:, b]
                state.S[b] = np.einsum("ij,ij->j", residual, residual)
            else:
                weights = state.Sigma @ state.G[b].T
                residual = state.X[:, b] - X @ weights
                ridge = weights * state.alpha[:, None]
                state.S[b] = np.sum(residual**2, axis=0) + np.sum(
                    ridge * weights, axis=0
                )
                state.Q[b, 0] = residual.T @ yres + ridge.T @ state.B[:, 0]
            state.F[b, 0] = state.Q[b, 0] / np.sqrt(self.v)
            # A proportional column only changes the total variance along
            # an existing basis. Its gain is already offered by reestimation.
            for i in b:
                pos = np.argmax(np.abs(state.G[i]) / np.sqrt(state.norms[a]))
                x = X[:, pos]
                scale = state.G[i, pos] / state.norms[a[pos]]
                if np.linalg.norm(state.X[:, i] - scale * x) <= 64 * np.finfo(
                    float
                ).eps * np.sqrt(state.norms[i]):
                    redundant.append(i)
        return redundant

    def candidates(self, threshold):
        state = self.cache
        redundant = self._aligned()
        # Use incremental gains to avoid cancellation between scores of order 1/v.
        alpha, gains = state.candidates()
        u = self.v / alpha
        if threshold is not None:
            clipped = (u > 0) & (u < threshold)
            if clipped.any():
                self._constrain(u, gains, clipped, threshold)
        if redundant:
            u[redundant] = 0.0
            gains[redundant] = 0.0
        return u, gains

    def _constrain(self, u, gains, clipped, threshold):
        """For a positive optimum below the threshold compare tau with zero."""
        state = self.cache
        # s is the leave-one-out sparsity statistic times v. At an interior
        # optimum q^2 = s' (1 + u*s') where s' = s/v. Moving from u to tau
        # thus adds r/(1+r) - log(1+r) to the gain, r=(tau-u)/(v/s+u).
        s = state.S.copy()
        a = state.active
        diag = state.Sigma.diagonal()
        s[a] = 1 / diag - state.alpha
        r = (threshold - u[clipped]) / (self.v / s[clipped] + u[clipped])
        gains[clipped] += r / (1 + r) - np.log1p(r)
        u[clipped] = threshold

        delete = np.zeros_like(gains)
        delete[a] = -np.log(state.alpha * diag) - state.M[:, 0] ** 2 / diag
        drop = clipped & (delete >= gains)
        u[drop] = 0.0
        gains[drop] = delete[drop]


def solve(X, y, v, floor, model):
    n = len(y)
    state = ScalarState(X, y, v)
    cache = state.cache
    history = []
    reason = "max_iter"
    actions = noise_steps = noise_at_last_refresh = 0
    dv = 0.0
    while actions + noise_steps < model.iteration_budget_:
        candidate, gains = state.candidates(model.prune_threshold)
        j = int(np.argmax(gains))
        # Certify every attempted stop from a fresh factorization.
        if gains[j] <= model.tol and cache.since_rebuild:
            state.refresh(v)
            candidate, gains = state.candidates(model.prune_threshold)
            j = int(np.argmax(gains))
        if gains[j] > model.tol and (
            model.noise_variance is not None
            or actions - noise_at_last_refresh < model.block_size
        ):
            action = state.change(j, candidate[j])
            actions += 1
            if cache.since_rebuild >= 100:
                state.refresh(v)
            if model.record_history:
                history.append(
                    dict(
                        iteration=actions + noise_steps,
                        action=action,
                        feature=j,
                        variance=float(candidate[j]),
                        gain=float(gains[j]),
                        noise_variance=v,
                        objective=state.cost(),
                        n_active=len(cache.active),
                    )
                )
            continue
        if model.noise_variance is not None:
            reason = "no_evidence_gain"
            break
        noise_at_last_refresh = actions
        noise_steps += 1
        if cache.since_rebuild:
            state.refresh(v)
        residual = y - X[:, cache.active] @ cache.B[:, 0]
        denom = n - len(cache.active) + cache.alpha @ cache.Sigma.diagonal()
        if denom <= 0:
            raise FloatingPointError("Invalid effective noise degrees of freedom")
        u = max(float((residual @ residual) / denom), floor)
        dv = abs(np.log(u) - np.log(v))
        before = state.cost()
        state.refresh(u)
        gain = before - state.cost()
        if gain < -1e-8 * (1 + abs(before)):
            raise FloatingPointError("Noise update decreased the marginal likelihood")
        v = u
        if model.record_history:
            history.append(
                dict(
                    iteration=actions + noise_steps,
                    action="noise",
                    gain=gain,
                    noise_variance=v,
                    objective=state.cost(),
                    n_active=len(cache.active),
                    noise_step=dv,
                )
            )
        if (
            dv <= model.tol
            and np.max(state.candidates(model.prune_threshold)[1]) <= model.tol
        ):
            reason = "no_evidence_gain"
            break
    if cache.since_rebuild:
        state.refresh(v)
    gap = max(0.0, float(np.max(state.candidates(model.prune_threshold)[1])))
    if gap > model.tol:
        reason = "max_iter"
    elif model.noise_variance is not None:
        reason = "no_evidence_gain"
    mu = np.zeros_like(state.g)
    mu[cache.active] = cache.B[:, 0]
    info = dict(
        max_coordinate_gain_=gap,
        n_updates_=actions,
        n_noise_updates_=noise_steps,
        n_full_recomputations_=cache.n_rebuilds,
    )
    return Solution(
        state.g,
        mu,
        v,
        state.cost(),
        state.cost(),
        actions + noise_steps,
        reason,
        history,
        info,
    )
