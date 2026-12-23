"""Predict the missing centre of each handwritten digit from its border."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import Ridge

from nard.linear_model import ARDRegressor, NARDRegressor


def complete_digits():
    pixels = load_digits().data / 16.0
    mask = np.zeros((8, 8), dtype=bool)
    mask[2:6, 2:6] = True
    hidden = mask.ravel()
    X, Y = pixels[:, ~hidden], pixels[:, hidden]
    train, test = slice(0, 1350), slice(1350, None)
    predictions = {
        "Training mean": Y[train].mean(axis=0),
        "Ridge": Ridge(alpha=1).fit(X[train], Y[train]).predict(X[test]),
    }
    for solver, label in (("em", "EM"), ("mackay", "MacKay"), ("minmin", "Min-Min")):
        columns = []
        for target in Y[train].T:
            fit = ARDRegressor(solver, standardize=True).fit(X[train], target)
            if not fit.converged_:
                raise RuntimeError((solver, fit.stop_reason_))
            columns.append(fit.predict(X[test]))
        predictions[label] = np.column_stack(columns)

    joint = NARDRegressor(network_penalty=0.005, standardize=True).fit(
        X[train], Y[train]
    )
    if not (joint.converged_ and joint.network_converged_):
        raise RuntimeError(joint.stop_reason_)
    predictions["NARD"] = joint.predict(X[test])

    # Score the raw predictions. Only the image display clips the intensity.
    errors = {}
    for name, pred in predictions.items():
        errors[name] = np.sqrt(np.mean((pred - Y[test]) ** 2))
        print(f"{name:14s}  {errors[name]:.5f}")
    original = pixels[test].copy()
    observed = original.copy()
    observed[:, hidden] = np.nan
    filled = observed.copy()
    filled[:, hidden] = predictions["NARD"]
    return (observed, filled, original), errors


def plot_completion():
    images, errors = complete_digits()
    fig = plt.figure(figsize=(10, 3.65), layout="constrained")
    grid = fig.add_gridspec(1, 2, width_ratios=(1.35, 1))
    tiles = grid[0].subgridspec(3, 5, wspace=0.03, hspace=0.03)
    cmap = plt.colormaps["gray_r"].with_extremes(bad="#b9dff5")
    for i, (row, label) in enumerate(zip(images, ("Observed", "NARD", "Original"))):
        for j, pixels in enumerate(row[:5]):
            ax = fig.add_subplot(tiles[i, j])
            ax.imshow(
                pixels.reshape(8, 8), cmap=cmap, vmin=0, vmax=1, interpolation="nearest"
            )
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_color("0.85")
            if j == 0:
                ax.set_ylabel(label, rotation=0, ha="right", va="center", labelpad=7)

    ax = fig.add_subplot(grid[1])
    colors = ["0.7", "0.7"] + ["tab:blue"] * 3 + ["tab:orange"]
    bars = ax.barh(list(errors), list(errors.values()), height=0.6, color=colors)
    ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=9)
    ax.invert_yaxis()
    ax.set(
        title="Held-out pixel error",
        xlabel="RMSE on the missing region",
        xlim=(0, 1.3 * max(errors.values())),
    )
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    return fig


if __name__ == "__main__":
    plot_completion()
    plt.show()
