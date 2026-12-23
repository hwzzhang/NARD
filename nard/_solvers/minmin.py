"""Min-Min sparse Bayesian learning (Wang et al., ICML 2024, Algorithm 1)."""

import numpy as np

# For each variance u the prior adds C log(u) + B / u to the cost.
_C = 2 + 2 * 1e-5
_B = 2 * 1e-5


def minmin_step(s, g, v, n):
    """Return the joint variance proposal using the current posterior.

    With C_y = v I + X diag(g) Xᵀ and z_j = x_jᵀ C_y⁻¹ x_j,
    g'_j² = (mean_j² + B) / (z_j + C / g_j).
    The noise analogue uses RSS and tr(C_y⁻¹). Factoring out the old
    variance avoids division by tiny g_j and keeps pruned features at zero.
    """
    variance = np.sqrt(g) * np.sqrt((s.mean**2 + _B) / (s.z * g + _C))
    noise = np.sqrt(v) * np.sqrt((s.rss + _B) / (v * s.trace + _C))
    return variance, noise


def empty_noise_variance(n):
    """Minimize (n + C) log(v) + B / v for a zero response and no features."""
    return _B / (n + _C)


def noise_prior_cost(v):
    return float(_C * np.log(v) + _B / v)


def prior_cost(g, v):
    """Exclude inactive features and, when v is None, the fixed noise term."""
    values = g[g > 0]
    cost = np.sum(_C * np.log(values) + _B / values)
    if v is not None:
        cost += noise_prior_cost(v)
    return float(cost)
