"""Batch updates using common posterior statistics."""

from dataclasses import dataclass, field

import numpy as np

from .._core.gaussian import Design, squares
from .em import em_step
from .mackay import boundary_step, mackay_step
from .minmin import empty_noise_variance, minmin_step, noise_prior_cost, prior_cost
from .reweighted_l1 import weighted_step

_UPDATES = {"em": em_step, "mackay": mackay_step, "minmin": minmin_step}


@dataclass
class Solution:
    g: np.ndarray
    mean: np.ndarray
    v: float
    cost: float
    objective: float
    n_iter: int
    reason: str
    history: list
    info: dict = field(default_factory=dict)


def zero_response(n, p, floor, model):
    """Solve the intercept-only subproblem for zero response energy."""
    g = np.zeros(p)
    v = model.noise_variance
    if v is None:
        # On this fixed empty support, Min-Min retains the noise prior.
        v = max(floor, empty_noise_variance(n)) if model.solver == "minmin" else floor
    v = float(v)
    cost = n * np.log(v)
    objective = cost + (prior_cost(g, v) if model.solver == "minmin" else 0.0)
    return Solution(
        g,
        np.zeros(p),
        v,
        cost,
        objective,
        0,
        "tolerance",
        [],
        {"constant_target_": True},
    )


def solve(X, y, v, floor, model):
    n, p = X.shape
    mode = model.solver
    design = Design(X, y)
    norm2 = squares(X)
    alive = norm2 > 0
    g = np.zeros(p)
    if model.initial_variance is None:
        g[alive] = (design.energy / max(1, alive.sum())) / norm2[alive]
    else:
        g[alive] = model.initial_variance
    update = _UPDATES.get(mode)
    info = {}
    history = []
    reason = "max_iter"
    pending = None
    s = design.evaluate(g, v)
    # A fixed noise prior can swamp all changes in the feature objective.
    fixed_prior = mode == "minmin" and model.noise_variance is not None
    offset = noise_prior_cost(v) if fixed_prior else 0.0
    objective = s.cost
    if mode == "minmin":
        objective += prior_cost(g, None if fixed_prior else v)
    for iteration in range(1, model.iteration_budget_ + 1):
        restart = pending is not None
        if restart:
            candidate, noise = pending, v
            pending = None
        elif mode == "reweighted_l1":
            candidate, sweeps, gap, kkt, ok = weighted_step(design, s, v, alive, model)
            info.update(inner_n_iter_=sweeps, inner_dual_gap_=gap, inner_kkt_=kkt)
            if not ok:
                reason = "inner_not_converged"
                break
            noise = v
        else:
            candidate, noise = update(s, g, v, n)
        candidate[~alive] = 0
        if model.prune_threshold is not None:
            candidate[candidate < model.prune_threshold] = 0
        if np.any((candidate > 0) & (candidate < np.finfo(float).tiny)):
            candidate[candidate < np.finfo(float).tiny] = 0
        new_v = v if model.noise_variance is not None else max(noise, floor)
        new = design.evaluate(candidate, new_v)
        if restart and new.cost >= s.cost:
            reason = "proposal_rejected"
            break
        new_cost = new.cost
        if mode == "minmin":
            new_cost += prior_cost(candidate, None if fixed_prior else new_v)
        if mode == "reweighted_l1" and new_cost > objective + 1e-10 * (
            1 + abs(objective)
        ):
            reason = "inner_not_converged"
            break
        changed = np.any((candidate > 0) != (g > 0))
        delta = abs(new_cost - objective) / n
        step = np.linalg.norm(new.fitted - s.fitted) / np.sqrt(design.energy)
        dv = abs(np.log(new_v) - np.log(v))
        g, v, s, objective = candidate, new_v, new, new_cost
        if model.record_history:
            history.append(
                dict(
                    iteration=iteration,
                    objective=objective + offset,
                    n_active=int(np.count_nonzero(g)),
                    noise_variance=v,
                    objective_step=delta,
                    prediction_step=step,
                    noise_step=dv,
                    **info,
                )
            )
            if restart:
                history[-1]["action"] = "boundary_restart"
        if not restart and not changed and max(delta, step, dv) <= model.tol:
            if mode == "mackay" and model.prune_threshold is None:
                pending = boundary_step(design, s, g, v, model.tol)
                if pending is not None:
                    continue
            reason = "tolerance"
            break
    if mode == "reweighted_l1" and not np.isfinite(objective):
        raise FloatingPointError("Invalid reweighted objective")
    return Solution(
        g, s.mean, v, s.cost, objective + offset, iteration, reason, history, info
    )
