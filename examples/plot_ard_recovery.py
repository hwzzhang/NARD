"""Compare EM and MacKay updates on a single sparse linear response."""

import matplotlib.pyplot as plt
import numpy as np

from nard.linear_model import ARDRegressor


def plot_recovery():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(150, 48))
    truth = np.zeros(X.shape[1])
    truth[[3, 9, 16, 25, 32, 40, 44]] = [1, -1.65, 2.2, -0.75, 1.45, -1.2, 0.6]
    y = X @ truth + rng.normal(scale=0.5, size=len(X))

    fig, (coef, trace) = plt.subplots(1, 2, figsize=(9.6, 3.4), layout="constrained")
    index = np.arange(len(truth))
    coef.axhline(0, lw=0.8, color="0.5")
    coef.vlines(index, 0, truth, color="0.33", lw=1.4)
    coef.scatter(index[truth != 0], truth[truth != 0], color="0.22", s=20, label="True")
    for solver, name, offset, color, marker in (
        ("em", "EM", -0.4, "tab:blue", "o"),
        ("mackay", "MacKay", 0.4, "tab:orange", "x"),
    ):
        model = ARDRegressor(solver, fit_intercept=False, record_history=True).fit(X, y)
        if not model.converged_:
            raise RuntimeError(model.stop_reason_)
        coef.scatter(
            index + offset,
            model.coef_,
            s=20,
            color=color,
            marker=marker,
            label=name,
            linewidths=1.2,
        )
        # For EM and MacKay the objective omits the Gaussian constant.
        cost = np.array([row["objective"] for row in model.history_])
        llh = -0.5 * (cost / len(X) + np.log(2 * np.pi))
        np.testing.assert_allclose(llh[-1], model.evidence_ / len(X))
        trace.semilogx(
            np.arange(1, len(llh) + 1),
            llh,
            color=color,
            marker=marker,
            markevery=0.1,
            ms=5,
            lw=1.8,
            label=f"{name} ({model.n_iter_} steps)",
        )
        print(
            f"{name}: {model.n_iter_} steps, log marginal likelihood {model.evidence_:.3f}"
        )

    coef.set(title="Coefficient recovery", xlabel="Feature index", ylabel="Weight")
    trace.set(
        title="Log marginal likelihood", xlabel="Iteration", ylabel="Nats per sample"
    )
    for ax in (coef, trace):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)
    coef.legend(loc="upper right", fontsize=9)
    trace.legend(loc="lower right", fontsize=9)
    return fig


if __name__ == "__main__":
    plot_recovery()
    plt.show()
