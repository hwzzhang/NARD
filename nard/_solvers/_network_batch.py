"""Flat-prior EM and fixed-curvature surrogate updates."""

from functools import partial

import numpy as np

from ..basic import NARD
from .._base import residual_scatter
from ..surrogate import SurrogateNARD, spectral_bound, surrogate_step, ridge_mean
from ._network_core import Conditioned, ridge


def _start(engine, initial, d):
    if initial is None:
        return (
            np.clip(engine.units_**2, 1.0, 1.0e4) if engine.raw_cutoff else np.ones(d)
        )
    a = np.asarray(initial)
    msg = "initial_alpha must contain one finite positive precision per feature"
    if np.iscomplexobj(a) or a.shape != (d,):
        raise ValueError(msg)
    a = a.astype(float)
    if not np.all(np.isfinite(a) & (a > 0)):
        raise ValueError(msg)
    if engine.raw_cutoff and np.any(a >= engine.alpha_max):
        raise ValueError("initial_alpha must be below alpha_max")
    g = engine.units_**2 / a
    if not np.all(np.isfinite(g) & (g > 0)):
        raise ValueError(msg)
    return g


def _stalled_step(A, B, g, P, trial, tol, gram):
    """A small variance can mask positive evidence gain since EM steps scale as g²."""
    j = np.flatnonzero(
        (g <= np.sqrt(tol)) & ((trial >= g) | (g < np.sqrt(np.finfo(float).eps)))
    )
    if not len(j):
        return None
    # The augmented residual norm avoids (g-Hjj)/g² near zero.
    best = tol
    move = None
    for start in range(0, len(j), 64):
        idx = j[start : start + 64]
        T = A[:, idx]
        W, _, _, _ = ridge(A, T, g, gram=gram)
        S = np.sum((T - A @ W) ** 2, axis=0) + np.sum(W**2 / g[:, None], axis=0)
        q = B[idx] / g[idx, None]
        excess = np.maximum(0.0, np.einsum("ij,ij->i", q @ P, q) / (len(P) * S) - 1)
        gain = excess - np.log1p(excess)
        k = int(gain.argmax())
        if gain[k] > best:
            best = gain[k]
            move = (idx[k], excess[k] / S[k])
    return move


def _coordinate_scan(X, Y, active, g, B, diag, P):
    """Gains and variance optima at fixed precision, including removed rows."""
    m = len(P)
    remaining = np.ones(X.shape[1])
    remaining[active] = diag / g
    S = np.zeros_like(remaining)
    S[active] = (1 - remaining[active]) / g
    Q = np.zeros((len(S), m))
    Q[active] = B / g[:, None]

    # Near g=0, 1-Hjj/g loses curvature. Whiten all weak or removed
    # columns in blocks, including the orthogonal complement for tall X.
    check = np.flatnonzero(remaining > 1 - 1e-6)
    if check.size:
        U, d, _ = np.linalg.svd(X[:, active] * np.sqrt(g), full_matrices=False)
        scale = np.hypot(1, d)[:, None]
        proj_y = U.T @ Y
        Z = proj_y / scale
        tall = U.shape[1] < len(X)
        if tall:
            residual = Y - U @ proj_y
        for start in range(0, len(check), 128):
            j = check[start : start + 128]
            T = X[:, j]
            proj = U.T @ T
            W = proj / scale
            S[j] = np.sum(W * W, axis=0)
            Q[j] = W.T @ Z
            if tall:
                E = T - U @ proj
                S[j] += np.sum(E * E, axis=0)
                Q[j] += E.T @ residual

    energy = np.einsum("ij,ij->i", Q @ P, Q)
    r = np.divide(energy, m * S, out=np.zeros_like(S), where=S > 0)
    # t = 1 + S * delta_g. The lower endpoint is Hjj/g, even when
    # 1 - S*g would round to zero for a high-leverage column.
    t = np.maximum(remaining, r)
    gain = m * ((r / t) * (t - 1) - np.log(t))
    if not np.isfinite(gain).all():
        raise FloatingPointError("Nonfinite Basic coordinate gain")
    target = np.divide(
        np.maximum(r - remaining, 0.0), S, out=np.zeros_like(S), where=S > 0
    )
    return gain, target


def _coordinate_gain(X, Y, active, g, B, H, P):
    gain, _ = _coordinate_scan(X, Y, active, g, B, H.diagonal(), P)
    j = int(gain.argmax())
    return j, max(0.0, float(gain[j]))


def _whitened_loss(A, Y, g, B, L):
    """Trace of the augmented residual scatter against P = L @ L.T."""
    residual = (Y - A @ B) @ L
    prior = (B @ L) / np.sqrt(g[:, None])
    return np.sum(residual**2) + np.sum(prior**2)


def _refine(X, Y, active, g, B, diag, P, R, ld, threshold, solve=ridge):
    """Accept a joint proposal only if it realizes a substantial gain at fixed P."""
    gain, target = _coordinate_scan(X, Y, active, g, B, diag, P)
    j = int(gain.argmax())
    if gain[j] <= threshold:
        return None
    current = np.zeros(X.shape[1])
    current[active] = g
    moves = np.flatnonzero(gain > threshold)
    # A joint update may overshoot on correlated features. A single best
    # coordinate always has a known improvement in exact arithmetic.
    groups = (moves, [j]) if len(moves) > 1 else ([j],)
    # If trace cancellation can mask the gain, contract the residuals
    # with the precision factor before forming any squares.
    scale = np.sum(np.abs(R) * np.abs(P))
    whiten = 64 * np.finfo(float).eps * scale >= 0.01 * gain[j]
    if whiten:
        L = np.linalg.cholesky((P + P.T) * 0.5)
        old_loss = _whitened_loss(X[:, active], Y, g, B, L)
    for group in groups:
        trial = current.copy()
        trial[group] = target[group]
        a = np.flatnonzero(trial)
        posterior = solve(X[:, a], Y, trial[a])
        _, _, scatter, det = posterior
        if whiten:
            delta = old_loss - _whitened_loss(X[:, a], Y, trial[a], posterior[0], L)
        else:
            delta = np.sum((R - scatter) * P)
        improvement = len(P) * (ld - det) + delta
        if improvement >= 0.5 * gain[j]:
            return a, trial[a], np.abs(trial - current), len(group), posterior
    raise FloatingPointError("Could not verify Basic coordinate improvement")


class Basic(Conditioned, NARD):
    refinement = False

    def fit(self, X, y, *, initial_alpha=None):
        X, Y = self._prepare(X, y)
        n, d = X.shape
        solve = partial(ridge, objective_tol=self.tol) if self.refinement else ridge
        self.n_refinements_ = 0
        g = _start(self, initial_alpha, d)
        active = np.flatnonzero(np.any(X, axis=0))
        g = g[active]
        self.n_network_updates_ = 0
        self.n_pruning_rejections_ = 0
        refresh = True
        cached = None
        for iteration in range(1, self.max_iter + 1):
            if refresh:
                A = X[:, active]
                gram = A.T @ A if len(active) <= n else None
                cross = A.T @ Y if gram is not None else None
                refresh = False
            if cached is None:
                B, diag, R, ld = solve(A, Y, g, gram=gram, cross=cross)
            else:
                B, diag, R, ld = cached
                cached = None
            V, P = self._network(R, n)
            self.n_network_updates_ += 1
            data, before = self._evidence_terms(R, ld, P)
            llh = 0.5 * (data - n * len(P) * np.log(2 * np.pi))
            if not self.network_converged_:
                break
            new = 1 / self._alpha_update(B, diag, P)
            if not np.all(np.isfinite(new) & (new > 0)):
                raise FloatingPointError("Invalid EM variance")
            correction = None
            keep = new > 1 / self.cutoff_[active]
            small = np.all(abs(new - g) <= self.tol)
            if self.refinement and (small or (iteration >= 64 and iteration % 4 == 0)):
                proposal = _refine(
                    X, Y, active, g, B, diag, P, R, ld, len(P) * self.tol, solve
                )
                if proposal is None:
                    self.converged_ = True
                    delta = np.zeros(d)
                    count = 0
                else:
                    a, g, delta, count, cached = proposal
                    refresh = not np.array_equal(active, a)
                    active = a
                    self.n_refinements_ += 1
                self.history_.append(
                    dict(
                        iteration=iteration,
                        variance_change=float(np.max(delta / self.units_**2)),
                        scaled_variance_change=float(np.max(delta)),
                        refined_coordinates=count,
                        corrected_feature=None,
                        evidence_before_alpha_update=before,
                        log_marginal_likelihood=llh,
                        network_converged=True,
                        network_dual_gap=self.network_dual_gap_,
                        n_active=len(active),
                    )
                )
                if self.converged_:
                    break
                continue
            if small or not keep.all():
                correction = _stalled_step(A, B, g, P, new, self.tol, gram)
                if correction is not None:
                    j, increment = correction
                    new = g.copy()
                    new[j] += increment
                    _, _, trial, det = solve(A, Y, new, gram=gram, cross=cross)
                    if self.evidence(trial, det, P) < before:
                        raise FloatingPointError(
                            "Stalled EM correction decreased evidence"
                        )
                    keep[:] = True
            if not keep.all():
                # Check the complete deletion proposal at the current precision.
                _, _, trial, det = solve(A[:, keep], Y, new[keep])
                if self.evidence(trial, det, P) >= before:
                    new[~keep] = 0
                    refresh = True
                else:
                    self.n_pruning_rejections_ += 1
                    keep[:] = True
            delta = np.abs(new - g)
            change = float(delta.max(initial=0.0))
            public_change = float(np.max(delta / self.units_[active] ** 2, initial=0.0))
            self.history_.append(
                dict(
                    iteration=iteration,
                    variance_change=public_change,
                    scaled_variance_change=change,
                    corrected_feature=int(active[correction[0]])
                    if correction is not None
                    else None,
                    evidence_before_alpha_update=before,
                    log_marginal_likelihood=llh,
                    network_converged=True,
                    network_dual_gap=self.network_dual_gap_,
                    n_active=int(keep.sum()),
                )
            )
            g = new[keep]
            if refresh:
                active = active[keep]
            if (
                not self.refinement
                and change <= self.tol
                and not refresh
                and correction is None
            ):
                self.converged_ = True
                break
        A = X[:, active]
        B, H, R, ld = solve(A, Y, g, full=True)
        if self.network_converged_:
            V, P = self._network(R, n)
            self.n_network_updates_ += 1
        self.evidence_ = self.evidence(R, ld, P)
        self.n_iter_ = iteration
        self.best_coordinate_, self.max_coordinate_gain_ = _coordinate_gain(
            X, Y, active, g, B, H, P
        )
        self.coordinate_converged_ = bool(
            self.network_converged_ and self.max_coordinate_gain_ <= len(P) * self.tol
        )
        if self.refinement:
            self.converged_ = self.coordinate_converged_
        self.posterior_covariance_ = H
        alpha = np.full(d, np.inf)
        alpha[active] = 1 / g
        coef = np.zeros((d, Y.shape[1]))
        coef[active] = B
        return self._finish(coef, alpha, V, P)


class Surrogate(Conditioned, SurrogateNARD):
    common_scale = True

    def fit(self, X, y):
        X, Y = self._prepare(X, y)
        n, d = X.shape
        active = np.flatnonzero(np.any(X, axis=0))
        A = X[:, active]
        alpha = 1 / _start(self, None, d)[active]
        rho = spectral_bound(A)
        B = ridge_mean(A, Y, alpha[0]) if len(active) else np.empty((0, Y.shape[1]))
        if A.shape[1] <= n and rho < 100:
            B = A.T @ (Y - A @ B) / alpha[:, None]
        spectral_size = len(active)
        cross = A.T @ Y
        gram = A.T @ A if len(active) <= n else None
        self.n_network_updates_ = 0
        self.n_pruning_rejections_ = 0
        norm_cross = np.linalg.norm(cross)
        auto = not self.raw_cutoff
        self.n_reactivations_ = 0
        self.n_ridge_refreshes_ = 0
        stable_steps = 0
        self.inactive_residual_ = None
        y_scale = np.linalg.norm(Y) / np.sqrt(Y.size)
        if y_scale == 0 or not auto:
            y_scale = 1.0
        for iteration in range(1, self.max_iter + 1):
            old = B
            # A fixed global curvature can be much larger than the curvature
            # on the surviving columns. Minimize in B at fixed alpha without
            # changing the spectral penalty or its variance update.
            if (
                auto
                and 0 < len(active) <= min(n, 32, spectral_size // 4)
                and stable_steps >= 128
                and stable_steps % 32 == 0
            ):
                B, _, R, _ = ridge(A, Y, 1 / alpha, gram=gram, cross=cross)
                diag = 1 / (rho + alpha)
                self.n_ridge_refreshes_ += 1
            else:
                B, diag = surrogate_step(A, cross, gram, B, alpha, rho)
                R = residual_scatter(A, Y, B, alpha)
            V, P = self._network(R, n)
            self.n_network_updates_ += 1
            if not self.network_converged_:
                break
            new = self._alpha_update(B, diag, P)
            if not np.all(np.isfinite(new) & (new > 0)):
                raise FloatingPointError("Invalid surrogate precision")
            keep = (
                np.ones(len(active), dtype=bool) if auto else new < self.cutoff_[active]
            )
            # In the quadratic upper bound, optimizing a coefficient row
            # leaves m*log(1+rho*g) - g*||q||_P^2/(1+rho*g).
            if auto and np.any(alpha >= rho) and rho > 0:
                q = B * (alpha + rho)[:, None]
                energy = np.einsum("ij,ij->i", q @ P, q)
                keep &= (alpha < rho) | (energy > len(P) * rho)
            if not keep.all():
                trial = residual_scatter(A[:, keep], Y, B[keep], new[keep])
                score = self.evidence(trial, np.log1p(rho / new[keep]).sum(), P)
                if score < self.evidence(R, np.log1p(rho / alpha).sum(), P):
                    self.n_pruning_rejections_ += 1
                    keep[:] = True
            step = B - old
            step[~keep] = -old[~keep]
            change = float(np.linalg.norm(step))
            previous, proposed = 1 / alpha, keep / new
            difference = np.abs(proposed - previous)
            var_change = float(difference.max(initial=0.0))
            variance_stable = np.all(
                difference <= self.tol * (1.0 + np.maximum(previous, proposed))
            )
            relative = float(np.max(abs(new / alpha - 1.0), initial=0.0))
            self.history_.append(
                dict(
                    iteration=iteration,
                    weight_change=change,
                    variance_change=var_change,
                    rho=rho * self.units_[0] ** 2,
                    network_converged=True,
                    network_dual_gap=self.network_dual_gap_,
                    n_active=int(keep.sum()),
                )
            )
            if self.record_steps:
                self.history_[-1]["objective_before_alpha_update"] = -self.evidence(
                    R, np.log1p(rho / alpha).sum(), P
                )
            stable_steps = stable_steps + 1 if keep.all() else 0
            alpha = new[keep]
            if not keep.all():
                active, B = active[keep], B[keep]
                A, cross = X[:, active], cross[keep]
                gram = A.T @ A if len(active) <= n else None
                norm_cross = np.linalg.norm(cross)
            ready = (
                keep.all()
                and variance_stable
                and max(change / y_scale, relative) <= self.tol
            )
            if (
                not auto
                and len(active) < spectral_size
                and (len(active) <= spectral_size // 2 or ready)
            ):
                rho = spectral_bound(A)
                spectral_size = len(active)
                ready = False
            if ready or iteration == self.max_iter:
                R = residual_scatter(A, Y, B, alpha)
                V, P = self._network(R, n)
                self.n_network_updates_ += 1
                if not self.network_converged_:
                    break
                normal, ar = self._residuals(A, Y, B, alpha, P, rho, norm_cross)
                self.history_[-1].update(normal_residual=normal, alpha_residual=ar)
                if ready and max(normal, ar) <= self.tol:
                    if auto:
                        add, q, g, self.inactive_residual_ = self._inactive(
                            X, Y, A, B, P, active, rho
                        )
                        if len(add):
                            if iteration == self.max_iter:
                                break
                            # Reinsert violating rows using the same separable bound.
                            B = np.vstack((B, q * (g / (1 + rho * g))[:, None]))
                            active = np.r_[active, add]
                            order = np.argsort(active)
                            active, B = active[order], B[order]
                            alpha = np.r_[alpha, 1 / g][order]
                            A = X[:, active]
                            cross = A.T @ Y
                            norm_cross = np.linalg.norm(cross)
                            gram = A.T @ A if len(active) <= n else None
                            self.n_reactivations_ += len(add)
                            stable_steps = 0
                            continue
                    self.converged_ = True
                    break
        self.normal_residual_, self.alpha_residual_ = self._residuals(
            A, Y, B, alpha, P, rho, norm_cross
        )
        self.rho_ = rho * self.units_[0] ** 2
        self.evidence_ = self.evidence(R, np.log1p(rho / alpha).sum(), P)
        coef = np.zeros((d, Y.shape[1]))
        coef[active] = B
        full = np.full(d, np.inf)
        full[active] = alpha
        self.posterior_variance_ = 1 / (rho + full)
        self.n_iter_ = iteration
        return self._finish(coef, full, V, P)

    def _inactive(self, X, Y, A, B, P, active, rho):
        if rho == 0 or len(active) == X.shape[1]:
            return [], None, None, 0.0
        inactive = np.ones(X.shape[1], dtype=bool)
        inactive[active] = False
        j = np.flatnonzero(inactive)
        q = X[:, j].T @ (Y - A @ B)
        excess = np.einsum("ij,ij->i", q @ P, q) / (len(P) * rho) - 1
        add = excess > self.tol
        return j[add], q[add], excess[add] / rho, float(np.max(excess, initial=0.0))

    @staticmethod
    def _residuals(A, Y, B, alpha, P, rho, norm_cross):
        normal = np.linalg.norm(A.T @ (A @ B - Y) + alpha[:, None] * B)
        energy = np.einsum("ij,ij->i", B @ P, B) / len(P)
        ar = np.max(abs(alpha * energy - rho / (rho + alpha)), initial=0.0)
        return float(normal / max(np.finfo(float).tiny, norm_cross)), float(ar)
