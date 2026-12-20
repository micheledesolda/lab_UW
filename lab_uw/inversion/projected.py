"""Projected limited-memory BFGS directions and receiver-only step
searches.

Numerical convergence is independent of the observed noise energy.
Trials
share the exact objective, bounds and forward operator of the local
solver.
This is a safeguarded projected optimizer, not the L-BFGS-B algorithm.
"""

from __future__ import annotations

import json
from copy import deepcopy
from functools import partial

import numpy as np

from .parameters import policy_changes


def _gain_threshold(policy, kind, current):
    absolute = policy[kind + "_gain_absolute"]
    if absolute is None:
        return None
    return max(absolute, policy[kind + "_gain_relative"] * float(current))


def _trial(
    x, g, current_misfit, project, evaluate, policy, info, cache, p, alpha, kind
):
    """Cache one projected Armijo evaluation including rejected proposals."""
    xx = project(x + alpha * p)
    delta = xx - x
    key = xx.tobytes()
    if key in cache:
        return cache[key]
    if not np.any(delta):
        return None
    try:
        candidate, objective = evaluate(xx)
        j = float(objective["total"])
    except ValueError as error:
        if "unstable explicit time step" not in str(error):
            raise
        j = np.inf
    info["receiver_calls"] += 1
    info["trials"].append(
        dict(
            direction=kind,
            alpha=float(alpha),
            misfit=j if np.isfinite(j) else None,
        )
    )
    # g differentiates J/2. Keep the historical Armijo coefficient
    # against J and the actual feasible displacement after projection.
    valid = (
        np.isfinite(j)
        and j < current_misfit
        and j <= current_misfit + policy["armijo"] * float(g @ delta)
    )
    cache[key] = (
        dict(candidate, misfit=j, selected=kind, alpha=float(alpha)) if valid else None
    )
    return cache[key]


def _line(
    x,
    g,
    directional_projection,
    policy,
    trial,
    norm_floor,
    backtrack,
    expand,
    p,
    kind,
    start=None,
):
    """Backtrack to an admissible step, then expand while improving."""
    p = directional_projection(x, p)
    if not np.any(p) or float(g @ p) >= 0:
        return None
    alpha = float(
        start
        if start is not None
        else policy["initial_fraction"] / max(np.max(np.abs(p)), norm_floor)
    )
    for _ in range(policy["backtracks"]):
        best = trial(p, alpha, kind)
        if best is not None:
            break
        alpha *= backtrack
    else:
        return None
    for _ in range(policy["expansions"]):
        larger = trial(p, alpha * expand, kind)
        if larger is None or larger["misfit"] >= best["misfit"]:
            break
        best = larger
        alpha *= expand
    return best


def _recovery(g, blocks, base, line):
    """Compare joint and block gradients in their original order."""
    directions = [(-g, "gradient_joint")]
    for name, sl in blocks:
        p = np.zeros_like(g)
        p[sl] = -g[sl]
        directions.append((p, "gradient_" + name))
    for p, kind in directions:
        candidate = line(p, kind)
        if candidate is not None and candidate["misfit"] < base["misfit"]:
            base = candidate
    return base


def _search_projected(
    optimizer,
    x,
    g,
    current_misfit,
    fields,
    *,
    project,
    evaluate,
    blocks,
    backtrack,
    expand,
    lbfgs_alpha,
    norm_floor,
    diagnostics=None,
):
    """Search the same objective on an admissible projected trial."""
    policy = optimizer.policy
    directional_projection = optimizer._project_direction
    pg = -directional_projection(x, -g)
    if (
        not np.isfinite(current_misfit)
        or not np.isfinite(pg).all()
        or not np.isfinite(g).all()
    ):
        optimizer.reason = "numerical_failure"
        raise FloatingPointError("Nonfinite material objective or gradient")
    useful = _gain_threshold(policy, "recovery", current_misfit)
    info = dict(
        receiver_calls=0,
        trials=[],
        useful_gain=useful,
        stopping_gain=_gain_threshold(policy, "stopping", current_misfit),
        rescue_checked=False,
        projected_gradient_inf=float(np.max(np.abs(pg))),
        method="projected_lbfgs",
    )
    if diagnostics:
        info.update(diagnostics)
    optimizer.last_info = info
    base = dict(fields, misfit=float(current_misfit), selected="current", alpha=None)
    if info["projected_gradient_inf"] <= policy["projected_gradient_tolerance"]:
        info.update(gain=0.0, stationary=True, rescue_checked=True)
        return base

    trial = partial(_trial, x, g, current_misfit, project, evaluate, policy, info, {})
    line = partial(
        _line,
        x,
        g,
        directional_projection,
        policy,
        trial,
        norm_floor,
        backtrack,
        expand,
    )
    direction = optimizer._direction(x, g)
    chosen = line(direction, "lbfgs", lbfgs_alpha if optimizer.pairs else None)
    if chosen is not None:
        base = chosen
    if float(current_misfit) - base["misfit"] < useful:
        info["rescue_checked"] = True
        base = _recovery(g, blocks, base, line)
        if base["selected"] != "lbfgs":
            optimizer.pairs = []
    optimizer.total_receiver_calls += info["receiver_calls"]
    if info["trials"] and all(t["misfit"] is None for t in info["trials"]):
        optimizer.reason = "numerical_failure"
        raise FloatingPointError("No numerically valid projected objective")
    info.update(
        gain=float(current_misfit) - base["misfit"],
        selected=base["selected"],
        alpha=base["alpha"],
    )
    optimizer.last_alpha = base["alpha"]
    return base


def _check_resume(reason, changes):
    if reason in (None, "budget_exhausted"):
        return
    if (
        reason
        in (
            "insufficient_improvement",
            "minimum_useful_gain_reached",
            "search_failed",
            "line_search_stalled_nonstationary",
        )
        and changes
    ):
        return
    raise ValueError(f"Cannot resume material optimizer with reason {reason!r}")


class MaterialOptimizer:
    def __init__(
        self,
        policy,
        velocity,
        damping,
        regions,
        v_lower,
        v_upper,
        active_velocity,
        active_damping,
        resume=None,
    ):
        self.policy = deepcopy(policy)
        self.ii = np.asarray(regions, dtype=int)
        self.active = (bool(active_velocity), bool(active_damping))
        n = len(self.ii)
        self.scales = np.r_[
            np.full(
                n,
                max(
                    float(np.mean(velocity[self.ii])),
                    self.policy["material_scale_floor"],
                ),
            ),
            np.full(
                n,
                max(
                    float(np.mean(damping[self.ii])),
                    self.policy["material_scale_floor"],
                ),
            ),
        ]
        self.lower = np.r_[v_lower[self.ii], np.zeros(n)] / self.scales
        self.upper = np.r_[v_upper[self.ii], np.full(n, np.inf)] / self.scales
        self.pairs = []
        self.previous_x = None
        self.previous_g = None
        self.weak = 0
        self.accepted = 0
        self.last_iteration = 0
        self.reason = None
        self.searches = []
        self.total_receiver_calls = 0
        self.last_alpha = None
        self.last_info = {}
        self.geometry_size = n
        self.migration = None
        if resume:
            self._restore(resume)
        self.iteration_offset = self.last_iteration

    def _restore(self, resume):
        """Restore compatible curvature and bounds for the same observation."""
        if resume.get("optimizer_revision") != 3:
            raise ValueError("Unsupported material optimizer checkpoint")
        changes = policy_changes(resume["policy"], self.policy)
        _check_resume(resume.get("reason"), changes)
        if (
            resume.get("geometry_size") != self.geometry_size
            or tuple(resume["active"]) != self.active
        ):
            raise ValueError("Pending optimizer geometry or active parameters changed")
        self.last_iteration = int(resume.get("last_iteration", 0))
        self.accepted = int(resume.get("accepted", 0))
        for k in (
            "scales",
            "pairs",
            "previous_x",
            "previous_g",
            "weak",
            "searches",
            "total_receiver_calls",
            "last_alpha",
            "lower",
            "upper",
        ):
            setattr(self, k, deepcopy(resume[k]))
        self.active = tuple(resume["active"])
        if changes:
            # The objective, accepted model, scales and bounds
            # are unchanged.
            # Curvature remains valid; old weak-cycle counts do
            # not certify
            # convergence under the new tolerances/search
            # controls.
            self.pairs = self.pairs[-int(self.policy["memory"]) :]
            self.weak = 0
            self.migration = {
                "type": "numerical_policy_change",
                "changes": changes,
                "accepted_model_retained": True,
                "curvature_retained": True,
                "weak_cycles_reset": True,
            }
            print(
                "Optimizer numerical policy updated: accepted model,"
                " bounds and curvature retained; weak cycles reset. "
                + json.dumps(changes, sort_keys=True),
                flush=True,
            )

    def _vector(self, v, a):
        return np.r_[v[self.ii], a[self.ii]] / self.scales

    def _project_direction(self, x, p):
        p = p.copy()
        n = len(self.ii)
        if not self.active[0]:
            p[:n] = 0
        if not self.active[1]:
            p[n:] = 0
        p[(x <= self.lower + self.policy["bound_projection_tolerance"]) & (p < 0)] = 0
        p[(x >= self.upper - self.policy["bound_projection_tolerance"]) & (p > 0)] = 0
        return p

    def _direction(self, x, g):
        if self.previous_x is not None:
            s = x - self.previous_x
            y = g - self.previous_g
            sy = float(s @ y)
            threshold = max(
                self.policy["curvature_absolute_tolerance"],
                self.policy["curvature_relative_tolerance"]
                * np.linalg.norm(s)
                * np.linalg.norm(y),
            )
            accepted_pair = bool(sy > threshold)
            self.last_info.update(
                curvature_sTy=sy,
                curvature_threshold=float(threshold),
                curvature_pair_accepted=accepted_pair,
            )
            if accepted_pair:
                self.pairs.append((s.copy(), y.copy(), 1 / sy))
                self.pairs = self.pairs[-self.policy["memory"] :]
        self.previous_x = x.copy()
        self.previous_g = g.copy()
        q = g.copy()
        alphas = []
        for s, y, rho in reversed(self.pairs):
            alpha = rho * float(s @ q)
            alphas.append(alpha)
            q -= alpha * y
        if self.pairs:
            s, y, rho = self.pairs[-1]
            q *= float(s @ y) / float(y @ y)
        for (s, y, rho), alpha in zip(self.pairs, reversed(alphas)):
            q += s * (alpha - rho * float(y @ q))
        # A positive definite inverse Hessian does not ensure descent
        # after Euclidean projection. Test the actual feasible direction.
        p = self._project_direction(x, -q)
        if (
            not np.all(np.isfinite(p))
            or float(g @ p) >= -self.policy["descent_direction_tolerance"]
        ):
            p = self._project_direction(x, -g)
            self.pairs = []
        return p

    def _evaluate(self, v, a, evaluate, xx):
        vv, aa = v.copy(), a.copy()
        n = len(self.ii)
        if self.active[0]:
            vv[self.ii] = xx[:n] * self.scales[:n]
        if self.active[1]:
            aa[self.ii] = xx[n:] * self.scales[n:]
        _, _, objective = evaluate(vv, aa)
        return {"velocity": vv, "damping": aa}, objective

    def _project(self, xx):
        return np.clip(xx, self.lower, self.upper)

    def search(self, v, a, gradient_v, gradient_a, current_misfit, evaluate):
        x = self._vector(v, a)
        g = np.r_[gradient_v[self.ii], gradient_a[self.ii]] * self.scales
        n = len(self.ii)
        if not self.active[0]:
            g[:n] = 0
        if not self.active[1]:
            g[n:] = 0
        return _search_projected(
            self,
            x,
            g,
            current_misfit,
            dict(velocity=v, damping=a),
            project=self._project,
            evaluate=partial(self._evaluate, v, a, evaluate),
            blocks=(
                (("velocity", slice(None, n)), ("damping", slice(n, None)))
                if all(self.active)
                else ()
            ),
            backtrack=self.policy["backtrack_factor"],
            expand=self.policy["expansion_factor"],
            lbfgs_alpha=self.policy["lbfgs_initial_alpha"],
            norm_floor=self.policy["direction_norm_floor"],
        )

    def observe(self, *, accepted, best_misfit, iteration):
        if not np.isfinite(best_misfit):
            self.reason = "numerical_failure"
            raise FloatingPointError("Nonfinite accepted material objective")
        self.last_iteration = int(iteration)
        if accepted:
            self.accepted += 1
        info = deepcopy(self.last_info)
        info.update(
            iteration=int(iteration),
            best_misfit=float(best_misfit),
            accepted=bool(accepted),
        )
        self.searches.append(info)
        # Keep only recent searches in compact checkpoints.
        self.searches = self.searches[-self.policy["checkpoint_search_history"] :]

        threshold = info["stopping_gain"]
        stalled = not accepted and not info.get("stationary")
        weak = threshold is not None and info["gain"] < threshold
        self.weak = self.weak + 1 if weak or stalled else 0
        if info.get("stationary"):
            self.reason = "projected_gradient_converged"
        elif self.weak >= self.policy["weak_cycles"]:
            self.reason = "search_failed" if stalled else "insufficient_improvement"
        return self.reason is not None

    def finish(self, fallback, dc, da, ct, at, noise_level=None):
        reason = self.reason or fallback
        if self.last_iteration == self.iteration_offset and self.reason is None:
            reason = "evaluation_only"
        elif not any(self.active):
            reason = "no_active_parameters"
        continuation = {
            k: deepcopy(getattr(self, k))
            for k in (
                "policy",
                "scales",
                "pairs",
                "previous_x",
                "previous_g",
                "weak",
                "accepted",
                "last_iteration",
                "reason",
                "searches",
                "total_receiver_calls",
                "last_alpha",
                "geometry_size",
                "active",
                "lower",
                "upper",
            )
        }
        continuation["optimizer_revision"] = 3
        return {
            "reason": reason,
            "mathematically_converged": reason == "projected_gradient_converged",
            # Existing adaptive runners consume this field as readiness to advance.
            "converged": reason
            in (
                "projected_gradient_converged",
                "insufficient_improvement",
                "no_active_parameters",
            ),
            "optimizer_revision": 3,
            "initial_noise_level_single": noise_level,
            "noise_level_single": noise_level,
            "noise_target": None,
            "minimum_block_gain": None,
            "block_accepted_updates": None,
            "patience_blocks": None,
            "accepted_updates": self.accepted,
            "receiver_trial_calls": self.total_receiver_calls,
            "last_search": deepcopy(self.last_info),
            "migration": self.migration,
            "interpretation": (
                "Only projected gradient convergence indicates stationarity."
            ),
            "continuation": continuation,
            "step_limits": None,
        }
