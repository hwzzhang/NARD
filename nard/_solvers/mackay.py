"""MacKay fixed-point updates and the boundary check for Gaussian ARD."""

import numpy as np


def mackay_step(s, g, v, n):
    """Update g_j to mean_j² / r_j and v to RSS / (n - sum(r)).

    For an active feature r_j = 1 - Σ_jj / g_j. With C = v I + X diag(g) Xᵀ,
    use r_j = g_j x_jᵀ C⁻¹ x_j and n - sum(r) = v tr(C⁻¹) to avoid cancellation.
    """
    r = g * s.z
    variance = np.zeros_like(g)
    active = r > 0
    variance[active] = (s.mean[active] / np.sqrt(r[active])) ** 2
    noise = s.rss / (v * s.trace)
    return variance, noise


def boundary_step(design, s, g, v, tol):
    """Test positive variance increments on nearly excluded MacKay bases."""
    j = np.flatnonzero((s.z > 0) & (g * s.z <= np.sqrt(tol)))
    if not len(j):
        return None
    q = np.empty(len(j))
    present = g[j] > 0
    a = j[present]
    q[present] = s.mean[a] / g[a]
    if not present.all():
        cross = design.X.T @ (design.y - s.fitted)
        q[~present] = cross[j[~present]] / v
    # For an increment d/z, the optimal d is q^2/z - 1 and the improvement
    # in twice the log evidence is d - log(1+d).
    d = np.maximum(0.0, (q / np.sqrt(s.z[j])) ** 2 - 1)
    i = np.argmax(d)
    if d[i] - np.log1p(d[i]) <= tol:
        return None
    trial = g.copy()
    trial[j[i]] += d[i] / s.z[j[i]]
    return trial
