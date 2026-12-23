"""Compare four NARD solvers on a sparse, signed output network."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import AsinhNorm
from threadpoolctl import threadpool_limits

from nard.linear_model import NARDRegressor

SOLVERS = ("basic", "sequential", "surrogate", "hybrid")


def make_problem(full=False):
    """Generate a sparse coefficient matrix and a signed residual network."""
    n, p, k = (1500, 5000, 20) if full else (480, 960, 12)
    m = 30
    rng = np.random.RandomState(42)
    X = rng.standard_normal((p, n)).T
    signals = rng.choice(p, k, replace=False)
    weights = np.zeros((m, p))
    weights[:, signals] = rng.uniform(-2, 2, size=(m, k))

    # A random graph with signed edges and a strictly dominant diagonal.
    values = rng.uniform(-1, 1, size=(m, m))
    mask = rng.random_sample((m, m)) < 0.05
    values *= mask | mask.T
    precision = (values + values.T) / 2
    np.fill_diagonal(precision, 0)
    np.fill_diagonal(precision, np.abs(precision).sum(axis=1) + 0.1)
    noise = rng.multivariate_normal(np.zeros(m), np.linalg.inv(precision), n)
    Y = (weights @ X.T).T + noise
    return X, Y, signals, precision


def fit_all(X, Y):
    models = {}
    for solver in SOLVERS:
        model = NARDRegressor(
            solver,
            network_penalty=0.1,
            penalize_diagonal=True,
            fit_intercept=False,
            alpha_max=None if solver == "surrogate" else 1000,
            tol=1e-8,
            max_iter=1000,
            record_history=True,
        )
        model.fit(X, Y)
        if not (model.converged_ and model.network_converged_):
            raise RuntimeError(f"{solver}: {model.stop_reason_}")
        if solver == "surrogate" and model.inactive_residual_ > model.tol:
            raise RuntimeError("Surrogate failed the inactive feature check")
        models[solver] = model
    return models


def plot_recovery(X, Y, signals, precision, models):
    fig = plt.figure(figsize=(12, 6))
    maps = fig.add_gridspec(
        1, 5, left=0.025, right=0.975, bottom=0.58, top=0.94, wspace=0.09
    )
    plots = fig.add_gridspec(
        1, 2, left=0.071, right=0.975, bottom=0.10, top=0.395, wspace=0.23
    )
    labels = [s.capitalize() for s in SOLVERS]
    matrices = [precision] + [models[s].precision_ for s in SOLVERS]
    off_diag = ~np.eye(len(precision), dtype=bool)
    limit = max(abs(matrix[off_diag]).max() for matrix in matrices)
    norm = AsinhNorm(linear_width=0.04, vmin=-limit, vmax=limit)
    for i, (label, matrix) in enumerate(zip(["Ground truth"] + labels, matrices)):
        ax = fig.add_subplot(maps[i])
        image = ax.imshow(
            np.where(off_diag, matrix, 0),
            interpolation="nearest",
            cmap="RdBu_r",
            norm=norm,
        )
        ax.set(title=label, xticks=[], yticks=[])
        ax.spines[:].set_color("0.8")
    fig.text(
        0.36,
        0.52,
        "Off-diagonal precision (asinh scale)",
        ha="right",
        va="center",
        fontsize=11,
    )
    fig.colorbar(
        image,
        cax=fig.add_axes([0.38, 0.511, 0.44, 0.021]),
        orientation="horizontal",
        ticks=[-0.8, -0.3, -0.1, -0.03, 0, 0.03, 0.1, 0.3, 0.8],
        format="%g",
    )

    relevance, trace = [fig.add_subplot(plots[i]) for i in range(2)]
    basic = models["basic"]
    active = basic.active_set_
    g = basic.feature_variance_
    relevance.scatter(active, g[active], s=16, label="Active")
    hits = np.intersect1d(active, signals)
    relevance.scatter(
        hits,
        g[hits],
        s=76,
        facecolors="none",
        lw=1.6,
        edgecolors="tab:orange",
        label="True signal",
    )
    relevance.set(
        title="Feature relevance · Basic",
        xlabel="Input index",
        ylabel="Prior variance",
        xlim=(-0.03 * X.shape[1], 1.03 * X.shape[1]),
        yscale="log",
    )
    relevance.legend(loc="center", ncols=2, fontsize=9)

    steps = [row["iteration"] for row in basic.history_]
    llh = [row["log_marginal_likelihood"] / len(Y) for row in basic.history_]
    trace.semilogx(steps, llh, linewidth=2)
    trace.set(
        title="Log marginal likelihood · Basic",
        xlabel="Iteration",
        ylabel="Nats per sample",
    )
    for ax in (relevance, trace):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)

    return fig


def report(signals, truth, models):
    upper = np.triu_indices_from(truth, k=1)
    edges = truth[upper] != 0
    print(
        f"True inputs: {len(signals)}, true edges: {edges.sum()} (estimated if |P_ij| > 1e-6)"
    )
    print("Solver       Input TP      FP Edge TP      FP   Relative precision error")
    for solver in SOLVERS:
        model = models[solver]
        hits = len(np.intersect1d(model.active_set_, signals))
        extra = len(model.active_set_) - hits
        selected = np.abs(model.precision_[upper]) > 1e-6
        error = np.linalg.norm(model.precision_ - truth) / np.linalg.norm(truth)
        print(
            f"{solver:12s} {hits:8} {extra:7}"
            f" {(selected & edges).sum():7} {(selected & ~edges).sum():7} {error:25.1%}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full", action="store_true", help="Use 1,500 samples and 5,000 inputs"
    )
    parser.add_argument(
        "--save", metavar="PATH", help="Write the figure instead of opening a window"
    )
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        X, Y, signals, truth = make_problem(args.full)
        models = fit_all(X, Y)
    report(signals, truth, models)
    fig = plot_recovery(X, Y, signals, truth, models)
    if args.save:
        fig.savefig(args.save, dpi=170)
    else:
        plt.show()
