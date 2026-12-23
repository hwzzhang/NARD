"""Compare sparse Bayesian regressors on held-out observations."""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from nard.linear_model import ARDRegressor, NARDRegressor, RVMRegressor


def main():
    rng = np.random.default_rng(42)
    X = rng.standard_normal((360, 12))
    weights = np.array([[1.4, -0.8, 1.0], [0.9, 0.6, -1.2]])
    noise = rng.multivariate_normal(
        np.zeros(3), [[0.3, 0.15, 0], [0.15, 0.3, 0], [0, 0, 0.25]], len(X)
    )
    Y = X[:, [1, 5]] @ weights + noise
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.25, random_state=10
    )
    scale = StandardScaler().fit(Y_train)
    targets = scale.transform(Y_train)
    print("True active inputs", [1, 5])
    print("Training mean RMSE", np.sqrt(np.mean((Y_test - Y_train.mean(axis=0)) ** 2)))
    for solver in ("basic", "sequential", "surrogate", "hybrid"):
        # A finite threshold makes Surrogate pruning irreversible.
        model = NARDRegressor(solver, network_penalty=0.04, alpha_max=1000)
        model.fit(X_train, targets)
        if not (model.converged_ and model.network_converged_):
            raise RuntimeError((solver, model.stop_reason_))
        pred = scale.inverse_transform(model.predict(X_test))
        print(
            solver,
            "RMSE",
            np.sqrt(np.mean((Y_test - pred) ** 2)),
            "active",
            model.active_set_,
        )

    print("Single output RMSE for column 0")
    for model in (ARDRegressor(solver="sequential"), RVMRegressor(kernel="linear")):
        model.fit(X_train, Y_train[:, 0])
        if not model.converged_:
            raise RuntimeError(model.stop_reason_)
        print(
            type(model).__name__,
            np.sqrt(np.mean((Y_test[:, 0] - model.predict(X_test)) ** 2)),
        )


if __name__ == "__main__":
    main()
