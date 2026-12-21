"""Projected L-BFGS for local material inversion."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from copy import deepcopy
from functools import partial
from typing import Any, Callable

import numpy as np

from .material_coordinates import MaterialCoordinates
from .parameters import (
    active_axes,
    normalize_gains,
    parameterization,
    policy_changes,
    validate_controls,
)


def _merge_disjoint(common: dict, coordinates: dict) -> dict:
    """Fail closed on conflicting ownership of flat persisted records."""
    overlap = common.keys() & coordinates.keys()
    if overlap:
        raise ValueError(
            f"Conflicting optimizer and coordinate fields: {sorted(overlap)}"
        )
    return common | coordinates


def _gain_threshold(policy, kind, current):
    absolute = policy[kind + "_gain_absolute"]
    if absolute is None:
        return None
    return max(absolute, policy[kind + "_gain_relative"] * float(current))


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
    """Own accepted search history and curvature in scaled coordinates."""

    def __init__(
        self, coordinates: MaterialCoordinates, policy: dict, resume: dict | None = None
    ):
        self.coordinates = coordinates
        self.policy = deepcopy(policy)
        self._pending_step = None
        self.backtrack = policy["backtrack_factor"]
        self.expand = policy["expansion_factor"]
        self.initial_alpha = policy["lbfgs_initial_alpha"]
        self.norm_floor = policy["direction_norm_floor"]
        if coordinates.variable_density:
            self.backtrack, self.expand, self.initial_alpha, self.norm_floor = (
                0.5,
                2,
                1.0,
                1e-30,
            )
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

        self.migration = None
        if resume:
            self._restore(resume)
        self.iteration_offset = self.last_iteration

    def _restore(self, resume):
        changes = policy_changes(resume["policy"], self.policy)
        _check_resume(resume.get("reason"), changes)
        previous = self.coordinates.restore(resume)
        self.last_iteration = int(resume.get("last_iteration", 0))
        self.accepted = int(resume.get("accepted", 0))
        self.total_receiver_calls = int(resume.get("total_receiver_calls", 0))
        if previous is not None:
            self.migration = {
                "type": "material_parameterization_change",
                "from": previous,
                "to": self.coordinates.mode,
                "accepted_model_retained": True,
                "curvature_retained": False,
                "scales_rebuilt": True,
                "physical_bounds_retained": True,
                "weak_cycles_reset": True,
            }
            return
        for key in (
            "pairs",
            "previous_x",
            "previous_g",
            "weak",
            "searches",
            "last_alpha",
        ):
            setattr(self, key, deepcopy(resume[key]))
        if changes:
            self.pairs = self.pairs[-self.policy["memory"] :]
            self.weak = 0
            self.migration = dict(
                type="numerical_policy_change", changes=changes, curvature_retained=True
            )
            if not self.coordinates.variable_density:
                self.migration.update(
                    accepted_model_retained=True, weak_cycles_reset=True
                )

    @contextmanager
    def iteration(self) -> Generator[None, None, None]:
        """Keep references to the last completed L-BFGS step until publication.

        Search replaces curvature lists and iterates. No vector or history
        entry shared with the accepted step is mutated in place.
        """
        c = self.coordinates
        previous = (
            self.pairs,
            self.previous_x,
            self.previous_g,
            self.last_alpha,
            self.weak,
            self.last_iteration,
            self.accepted,
            self.reason,
            self.searches,
            self.total_receiver_calls,
            self.last_info,
            c.last_x,
            c.density,
        )
        try:
            yield
        except BaseException:
            (
                self.pairs,
                self.previous_x,
                self.previous_g,
                self.last_alpha,
                self.weak,
                self.last_iteration,
                self.accepted,
                self.reason,
                self.searches,
                self.total_receiver_calls,
                self.last_info,
                c.last_x,
                c.density,
            ) = previous
            self._pending_step = None
            raise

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
                self.pairs = [*self.pairs, (s, y, 1 / sy)]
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
        p = self.coordinates.project_direction(x, -q)
        if (
            not np.all(np.isfinite(p))
            or float(g @ p) >= -self.policy["descent_direction_tolerance"]
        ):
            p = self.coordinates.project_direction(x, -g)
            self.pairs = []
        return p

    def _evaluate(self, v, a, evaluate, xx):
        coords = self.coordinates
        fields = coords.decode(xx, v, a, coords.density)
        objective = evaluate(*fields)
        return dict(zip(("velocity", "damping", "density"), fields), x=xx), objective

    def _trial(self, x, g, current_misfit, evaluate, cache, p, alpha, kind):
        """Cache one projected Armijo evaluation including rejected proposals."""
        info = self.last_info
        xx = self.coordinates.project(x + alpha * p)
        delta = xx - x
        key = xx.tobytes()
        if key in cache:
            return cache[key]
        if not np.any(delta):
            return None
        try:
            candidate, objective = evaluate(xx)
            j = float(objective)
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
            and j <= current_misfit + self.policy["armijo"] * float(g @ delta)
        )
        cache[key] = (
            dict(candidate, misfit=j, selected=kind, alpha=float(alpha))
            if valid
            else None
        )
        return cache[key]

    def _line(self, x, g, trial, p, kind, start=None):
        """Backtrack to an admissible step, then expand while improving."""
        p = self.coordinates.project_direction(x, p)
        if not np.any(p) or float(g @ p) >= 0:
            return None
        alpha = float(
            start
            if start is not None
            else self.policy["initial_fraction"]
            / max(np.max(np.abs(p)), self.norm_floor)
        )
        for _ in range(self.policy["backtracks"]):
            best = trial(p, alpha, kind)
            if best is not None:
                break
            alpha *= self.backtrack
        else:
            return None
        for _ in range(self.policy["expansions"]):
            larger = trial(p, alpha * self.expand, kind)
            if larger is None or larger["misfit"] >= best["misfit"]:
                break
            best = larger
            alpha *= self.expand
        return best

    def _recovery(self, g, base, line):
        """Compare joint and block gradients in their original order."""
        directions = [(-g, "gradient_joint")]
        for name, sl in self.coordinates.recovery_blocks():
            p = np.zeros_like(g)
            p[sl] = -g[sl]
            directions.append((p, "gradient_" + name))
        for p, kind in directions:
            candidate = line(p, kind)
            if candidate is not None and candidate["misfit"] < base["misfit"]:
                base = candidate
        return base

    def _begin_search(self, current_misfit, g, pg):
        policy = self.policy
        if (
            not np.isfinite(current_misfit)
            or not np.isfinite(pg).all()
            or not np.isfinite(g).all()
        ):
            self.reason = "numerical_failure"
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

        info.update(
            parameterization=self.coordinates.mode,
            optimization_variables=list(self.coordinates.names),
        )
        self.last_info = info

    def search(
        self,
        model: Any,
        gradient: tuple[np.ndarray, np.ndarray, np.ndarray | None],
        current_misfit: float,
        evaluate: Callable,
    ) -> dict:
        """Propose a receiver-only step. A new search abandons any pending trial."""
        self._pending_step = None
        c = self.coordinates
        v, a = model.velocity_array, model.damping_array
        if not np.array_equal(model.density_array, c.density):
            raise ValueError("Gradient must refer to the accepted density")
        x = c.encode(v, a, c.density)
        g = c.gradient(v, a, c.density, *gradient)
        self._begin_search(current_misfit, g, -c.project_direction(x, -g))
        info = self.last_info
        best = dict(
            **c.current_fields(v, a),
            misfit=float(current_misfit),
            selected="current",
            alpha=None,
        )
        if (
            info["projected_gradient_inf"]
            <= self.policy["projected_gradient_tolerance"]
        ):
            info.update(gain=0.0, stationary=True, rescue_checked=True)
        else:
            evaluate_point = partial(self._evaluate, v, a, evaluate)
            trial = partial(self._trial, x, g, current_misfit, evaluate_point, {})
            line = partial(self._line, x, g, trial)
            direction = self._direction(x, g)
            best = (
                line(direction, "lbfgs", self.initial_alpha if self.pairs else None)
                or best
            )
            if current_misfit - best["misfit"] < info["useful_gain"]:
                info["rescue_checked"] = True
                best = self._recovery(g, best, line)
                if best["selected"] != "lbfgs":
                    self.pairs = []
            self._record_search(current_misfit, best)
        point = best.pop("x", None)
        increments = c.increments(x, x if point is None else point)
        self.last_info = _merge_disjoint(info, increments)
        # Keep the private scaled point and isolate the caller's mutable trial.
        density = best.get("density")
        self._pending_step = (point, None if density is None else density.copy())
        return best

    def _record_search(self, current_misfit, base):
        info = self.last_info
        self.total_receiver_calls += info["receiver_calls"]
        if info["trials"] and all(t["misfit"] is None for t in info["trials"]):
            self.reason = "numerical_failure"
            raise FloatingPointError("No numerically valid projected objective")
        info.update(
            gain=float(current_misfit) - base["misfit"],
            selected=base["selected"],
            alpha=base["alpha"],
        )
        self.last_alpha = base["alpha"]

    def observe(self, *, accepted: bool, best_misfit: float, iteration: int) -> bool:
        """Consume one full-forward decision before testing the stopping criteria."""
        pending, self._pending_step = self._pending_step, None
        if pending is None:
            raise ValueError("No outstanding material search")
        if not np.isfinite(best_misfit):
            self.reason = "numerical_failure"
            raise FloatingPointError("Nonfinite accepted material objective")
        iteration = int(iteration)
        if accepted:
            point, density = pending
            if point is None:
                raise ValueError("Cannot accept a search without a proposal")
            self.coordinates.accept(point, density)
            self.accepted += 1
        self.last_iteration = iteration
        info = deepcopy(self.last_info)
        info.update(
            iteration=int(iteration),
            best_misfit=float(best_misfit),
            accepted=bool(accepted),
        )
        self.searches = [*self.searches, info]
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

    def finish(
        self,
        fallback: str,
        noise_level: float | None = None,
    ) -> dict:
        """Publish diagnostics and a self-contained continuation snapshot."""
        reason = self.reason or fallback
        if (
            reason == "budget_exhausted"
            and self.last_iteration == self.iteration_offset
        ):
            reason = "evaluation_only"
        elif reason == "budget_exhausted" and not any(self.coordinates.active):
            reason = "no_active_parameters"
        continuation = {
            k: deepcopy(getattr(self, k))
            for k in (
                "policy",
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
            )
        }
        continuation = _merge_disjoint(continuation, self.coordinates.checkpoint())
        result = {
            "reason": reason,
            "mathematically_converged": reason == "projected_gradient_converged",
            # Existing adaptive runners consume this field as readiness to advance.
            "converged": reason
            in (
                "projected_gradient_converged",
                "insufficient_improvement",
                "no_active_parameters",
            ),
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

        return _merge_disjoint(result, self.coordinates.diagnostics())


def make_optimizer(
    policy: dict | None,
    velocity: np.ndarray,
    damping: np.ndarray,
    regions: np.ndarray,
    v_lower: np.ndarray,
    v_upper: np.ndarray,
    active_velocity: bool,
    active_damping: bool,
    *,
    resume: dict | None = None,
    density_model: np.ndarray | None = None,
    density_regions: np.ndarray | None = None,
) -> MaterialOptimizer | None:
    """Bind the normalized policy to this grid and its active coordinate blocks."""
    if not policy or not policy.get("enabled"):
        return None
    policy = normalize_gains(policy)
    validate_controls(policy)
    if policy.get("active_parameters") is not None:
        first, second, _ = active_axes(policy)
        active_velocity = first in policy["active_parameters"]
        active_damping = second in policy["active_parameters"]
    if policy.get("material_mode") == "elastic":
        active_damping = False

    axes = active_axes(policy)
    variable = policy.get("invert_density", False)
    flags = (active_velocity, active_damping, variable)
    coordinates = MaterialCoordinates(
        parameterization=parameterization(policy),
        active_parameters=tuple(name for name, active in zip(axes, flags) if active),
        velocity=velocity,
        damping=damping,
        density=density_model,
        regions=regions,
        density_regions=density_regions,
        velocity_bounds=(v_lower, v_upper),
        density_bounds=policy.get("density_bounds_g_cm3"),
        scale_floor=1e-8 if variable else policy["material_scale_floor"],
        projection_tolerance=policy["bound_projection_tolerance"],
    )
    return MaterialOptimizer(coordinates, policy, resume)
