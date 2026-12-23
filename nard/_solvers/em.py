"""Expectation maximization for Gaussian ARD (Tipping, 2001)."""


def em_step(s, g, v, n):
    """Return the next prior variances and noise variance.

    The weight update is E[w_j² | y]. The expected residual sum of
    squares adds tr(X Σ Xᵀ) = v * sum(g_j z_j) to the squared residual
    at the posterior mean. Here z_j = x_jᵀ C⁻¹ x_j and C = v I + X diag(g) Xᵀ.
    """
    variance = s.mean**2 + s.diag
    noise = (s.rss + v * (g @ s.z)) / n
    return variance, noise
