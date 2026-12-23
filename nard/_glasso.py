"""Standalone Fortran GLASSOFAST with explicit ABI and convergence checks."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import warnings

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.csgraph import connected_components
from sklearn.exceptions import ConvergenceWarning


@lru_cache(maxsize=1)
def _solver():
    path = Path(__file__).resolve().parent / '_vendor' / 'glassofast.so'
    try:
        library = ct.CDLL(str(path))
        function = library.nard_glassofast_warm
    except (OSError, AttributeError) as error:
        raise RuntimeError('Fortran GLASSOFAST is unavailable. Run '
                           '`python -m nard.build_fortran` with gfortran, or '
                           'explicitly select glasso_backend="sklearn".') from error
    pointer = ct.POINTER(ct.c_double)
    function.argtypes = [ct.c_int, pointer, pointer, ct.c_double,
                         ct.POINTER(ct.c_int), pointer, pointer, ct.POINTER(ct.c_int), ct.c_int]
    function.restype = None
    # ctypes functions retain their loaded library through _objects.
    return function


def fortran_glasso(empirical, alpha, tol, max_iter, penalize_diagonal, *, warm_start=None):
    """Return covariance, precision, dual gap and actual matrix sweeps.

    Inputs are copied into float64 column-major buffers. No process working
    directory assumption and no writes to the caller's covariance matrix.
    """
    n = len(empirical)
    covariance_input = np.array(empirical, dtype=np.float64, order='F', copy=True)
    penalty = np.full((n, n), alpha, dtype=np.float64, order='F')
    if not penalize_diagonal:
        np.fill_diagonal(penalty, 0.)
    if warm_start is None:
        covariance = np.zeros((n, n), dtype=np.float64, order='F')
        precision = np.zeros_like(covariance, order='F')
    else:
        covariance, precision = (
            np.array(matrix, dtype=np.float64, order='F', copy=True) for matrix in warm_start
        )
        if covariance.shape != (n, n) or precision.shape != (n, n):
            raise ValueError("GLasso warm-start matrix sizes must match the scatter")
        np.fill_diagonal(covariance, covariance_input.diagonal() + penalty.diagonal())
        cho_factor(covariance)
        cho_factor(precision)
    info = ct.c_int(0)
    pointer = ct.POINTER(ct.c_double)
    def address(array):
        return array.ctypes.data_as(pointer)
    # Covariance changes and the objective gap have different scales. Avoid
    # forcing every (possibly ill-conditioned) inner coordinate solve to 1e-12
    # when the requested objective gap is 1e-5. Tighten with warm restarts until
    # that same full gap passes, within one shared matrix-sweep budget.
    threshold = min(1e-4, tol * .1)
    total = 0
    warm = int(warm_start is not None)
    while True:
        remaining = max_iter-total
        # Reserve work for refinement: a loose coordinate tolerance can stall
        # matrix sweeps at a gap above the requested accuracy.
        iterations = ct.c_int(remaining if threshold <= 1e-12 else min(10,remaining))
        _solver()(n, address(covariance_input), address(penalty), threshold,
                  ct.byref(iterations), address(precision), address(covariance), ct.byref(info), warm)
        total += iterations.value
        if info.value:
            raise FloatingPointError(f'Fortran GLASSOFAST failed (info={info.value})')
        if not np.isfinite(covariance).all() or not np.isfinite(precision).all():
            raise FloatingPointError('Fortran GLASSOFAST returned nonfinite matrices')
        cho_factor(covariance)
        try:
            precision_factor = cho_factor(precision)[0]
        except np.linalg.LinAlgError:
            # The columnwise inverse can be indefinite before the dual sweeps
            # settle. Its positive diagonal still defines warm lasso ratios.
            if total >= max_iter or not iterations.value or np.any(precision.diagonal() <= 0.):
                raise
            threshold = max(1e-12, threshold * .01)
            warm = 1
            continue
        # Approximate coordinate solves can put W slightly outside its dual
        # box. Project a separate dual certificate, preserving the warm-start
        # state. Otherwise a negative "gap" could incorrectly pass abs(gap).
        dual = np.clip(covariance, covariance_input-penalty, covariance_input+penalty)
        projected = dual
        for fraction in (0., .01, .1, .5, 1.):
            if fraction:
                # S is SPD and feasible; convex mixing keeps box feasibility.
                dual = (1-fraction)*projected + fraction*covariance_input
            try:
                covariance_factor = cho_factor(dual)[0]
                break
            except np.linalg.LinAlgError:
                if fraction == 1.:
                    raise
        # Retain both log determinants, even before P and W are inverses.
        gap = float(np.sum(covariance_input * precision) - n
                    + np.sum(penalty * np.abs(precision))
                    - 2 * np.log(np.diag(covariance_factor)).sum()
                    - 2 * np.log(np.diag(precision_factor)).sum())
        if abs(gap) < tol or total >= max_iter or not iterations.value:
            break
        threshold = max(1e-12, threshold * .01)
        warm = 1
    if abs(gap) >= tol:
        warnings.warn(f'Fortran GLASSOFAST did not converge: dual gap {gap:.3g}',
                      ConvergenceWarning, stacklevel=2)
    return covariance, precision, gap, total


def screened_fortran_glasso(empirical, alpha, tol, max_iter, penalize_diagonal):
    """Solve exactly independent GLasso blocks using the covariance threshold.

    Across components, zero covariance is dual feasible because |S_ij| <=
    alpha. The block dual gaps add and sweeps are counted per component.
    """
    size = len(empirical)
    if size < 32 or alpha <= 0:
        return fortran_glasso(empirical, alpha, tol, max_iter, penalize_diagonal)
    count, labels = connected_components(np.abs(empirical) > alpha, directed=False)
    if count == 1:
        return fortran_glasso(empirical, alpha, tol, max_iter, penalize_diagonal)

    covariance = np.zeros_like(empirical)
    precision = np.zeros_like(empirical)
    gap = 0.
    sweeps = 0
    for label in range(count):
        nodes = np.flatnonzero(labels == label)
        if len(nodes) == 1:
            i = nodes[0]
            value = empirical[i, i] + (alpha if penalize_diagonal else 0.)
            if not np.isfinite(value) or value <= 0.:
                raise np.linalg.LinAlgError("Invalid graphical lasso singleton covariance")
            covariance[i, i] = value
            precision[i, i] = 1 / value
            continue
        block = np.ix_(nodes, nodes)
        sample = empirical[block]
        block_tol = tol * len(nodes) / size
        trial = _sign_consistent_block(sample, alpha, penalize_diagonal, block_tol)
        if trial is None:
            w, p, block_gap, iterations = fortran_glasso(
                sample, alpha, block_tol, max_iter, penalize_diagonal)
        else:
            w, p, block_gap = trial
            iterations = 0
        covariance[block] = w
        precision[block] = p
        gap += abs(block_gap)
        sweeps = max(sweeps, iterations)
    return covariance, precision, gap, sweeps


def _sign_consistent_block(empirical, alpha, penalize_diagonal, tol):
    """Try a dual box corner and refine it for strongly coupled small blocks."""
    size = len(empirical)
    if size > 256:
        return None
    signs = np.sign(empirical)
    np.fill_diagonal(signs, -float(penalize_diagonal))
    covariance = empirical - alpha * signs
    try:
        covariance_factor = cho_factor(covariance)
        precision = cho_solve(covariance_factor, np.eye(size))
        precision = (precision + precision.T) / 2
        precision_factor = cho_factor(precision)
    except np.linalg.LinAlgError:
        return None
    off_diagonal = ~np.eye(size, dtype=bool)
    bad_sign = (precision[off_diagonal] * signs[off_diagonal] > 0)
    bad_zero = ((signs[off_diagonal] == 0) & (precision[off_diagonal] != 0))
    if np.any(bad_sign | bad_zero):
        if size >= 16 and np.mean(np.abs(empirical[off_diagonal]) > alpha) > .9:
            return _refine_dense_dual(empirical, covariance, alpha, tol)
        return None
    gap = (np.sum(covariance * precision) - size
           - 2 * np.log(np.diag(covariance_factor[0])).sum()
           - 2 * np.log(np.diag(precision_factor[0])).sum())
    if not np.isfinite(gap) or abs(gap) >= tol:
        return None
    return covariance, precision, float(gap)


def _refine_dense_dual(empirical, covariance, alpha, tol):
    """Projected ascent of the dual logdet, accepted with a primal/dual gap."""
    size = len(covariance)
    rows, columns = np.triu_indices(size, 1)
    identity = np.eye(size)
    original = empirical[rows, columns]
    point = np.clip(covariance[rows, columns] - original, -alpha, alpha)
    factor = cho_factor(covariance)
    logdet = 2 * np.log(np.diag(factor[0])).sum()
    step = .01
    for _ in range(120):
        precision = cho_solve(factor, identity)
        gradient = precision[rows, columns]
        complementarity = 2 * np.sum(alpha * np.abs(gradient) - point * gradient)
        if complementarity < tol * .5:
            free = np.abs(point) < alpha - 1e-9
            precision[rows[free], columns[free]] = 0.
            precision[columns[free], rows[free]] = 0.
            precision = (precision + precision.T) / 2
            try:
                precision_factor = cho_factor(precision)
            except np.linalg.LinAlgError:
                return None
            gap = (np.sum(empirical * precision) - size - logdet
                   + 2 * alpha * np.abs(precision[rows, columns]).sum()
                   + np.dot(np.diag(covariance) - np.diag(empirical), np.diag(precision))
                   - 2 * np.log(np.diag(precision_factor[0])).sum())
            if np.isfinite(gap) and abs(gap) < tol:
                return covariance, precision, float(gap)

        for _ in range(24):
            candidate = np.clip(point + step * gradient, -alpha, alpha)
            covariance[rows, columns] = covariance[columns, rows] = original + candidate
            try:
                candidate_factor = cho_factor(covariance)
                candidate_logdet = 2 * np.log(np.diag(candidate_factor[0])).sum()
            except np.linalg.LinAlgError:
                candidate_logdet = -np.inf
            if candidate_logdet >= logdet + .02 * np.dot(gradient, candidate - point):
                break
            step *= .5
        else:
            return None
        point, factor, logdet = candidate, candidate_factor, candidate_logdet
        step = min(1., 1.4 * step)
    return None
