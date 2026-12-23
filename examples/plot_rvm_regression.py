"""Fit a noisy sinc curve using a sparse set of radial basis functions."""

import matplotlib.pyplot as plt
import numpy as np

from nard.linear_model import RVMRegressor


def plot_regression():
    rng = np.random.default_rng(42)
    X = np.linspace(-4, 4, 75)[:, None]
    y = np.sinc(X[:, 0] / 1.8) + rng.normal(scale=0.075, size=len(X))
    model = RVMRegressor(kernel="rbf", gamma=0.5).fit(X, y)
    if not model.converged_:
        raise RuntimeError(model.stop_reason_)

    grid = np.linspace(-4.3, 4.3, 400)
    mean, std = model.predict(grid[:, None], return_std=True)
    fig, ax = plt.subplots(figsize=(9.6, 3.35), layout="constrained")
    ax.fill_between(
        grid,
        mean - 2 * std,
        mean + 2 * std,
        color="tab:blue",
        alpha=0.15,
        label="Mean ± 2 predictive SD",
    )
    ax.plot(
        grid, np.sinc(grid / 1.8), "--", lw=1.5, color="0.25", label="True function"
    )
    ax.plot(grid, mean, color="tab:blue", lw=2, label="RVM mean")
    ax.scatter(X[:, 0], y, s=13, color="0.3", alpha=0.65, label="Observations")
    j = model.relevance_indices_
    ax.scatter(
        X[j, 0],
        y[j],
        s=90,
        facecolors="none",
        edgecolors="tab:orange",
        lw=1.7,
        label=f"Relevance vectors ({len(j)} of {len(X)})",
    )
    ax.set(
        xlabel="Input",
        ylabel="Response",
        xlim=(grid.min(), grid.max()),
        title="Sparse kernel regression",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=9)
    print("Relevance vector indices", j)
    return fig


if __name__ == "__main__":
    plot_regression()
    plt.show()
