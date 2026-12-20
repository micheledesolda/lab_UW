"""Projected search in fixed-density material coordinates."""

from __future__ import annotations

import json
from copy import deepcopy
from functools import partial

import numpy as np

from .density_optimizer import VARIABLE_DENSITY_REVISION, DensityOptimizer
from .optimizer_controls import active_axes, normalize_gains, validate_controls
from .parameters import MODES, MaterialCoordinates, parameterization, policy_changes
from .projected import MaterialOptimizer

FIXED_DENSITY_REVISION = 4


class ParameterizedOptimizer:
    """Adapter around the unchanged projected L-BFGS/search
    implementation.
    """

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
        *,
        density_model=None,
        resume=None,
    ):
        self.mode = parameterization(policy)
        self.coordinates = MaterialCoordinates(
            self.mode, density_model, regions, len(velocity)
        )
        first, second = self.coordinates.encode(velocity, damping)
        lower, upper = self.coordinates.bounds(v_lower, v_upper)
        saved = deepcopy(resume)
        migration = None
        if saved and saved.get("optimizer_revision") in (3, 4):
            old_mode = self._saved_coordinates(saved)
            if old_mode != self.mode:
                lower, upper = self._migrate_bounds(
                    saved,
                    policy,
                    old_mode,
                    v_lower,
                    v_upper,
                    active_velocity,
                    active_damping,
                )
                migration = {
                    "type": "material_parameterization_change",
                    "from": old_mode,
                    "to": self.mode,
                    "accepted_model_retained": True,
                    "curvature_retained": False,
                    "scales_rebuilt": True,
                    "physical_bounds_retained": True,
                    "weak_cycles_reset": True,
                }
                saved = None
            else:
                # The inner optimizer owns revision-3 curvature storage.
                saved["optimizer_revision"] = 3
        self.inner = MaterialOptimizer(
            policy,
            first,
            second,
            regions,
            lower,
            upper,
            active_velocity,
            active_damping,
            resume=saved,
        )
        if migration is not None:
            self.inner.last_iteration = int(resume.get("last_iteration", 0))
            self.inner.iteration_offset = self.inner.last_iteration
            self.inner.accepted = int(resume.get("accepted", 0))
            self.inner.total_receiver_calls = int(resume.get("total_receiver_calls", 0))
            self.inner.migration = migration
            print(
                "Material coordinates changed: accepted"
                " velocity/damping/density retained; L-BFGS memory and scales"
                " initialized. " + json.dumps(migration, sort_keys=True),
                flush=True,
            )
        self.names = (
            ("M", "eta")
            if self.mode == "modulus_viscosity"
            else ("velocity", "damping")
        )

    def _saved_coordinates(self, saved):
        """Check model and update-region identity before using saved coordinates."""
        old_mode = saved.get(
            "parameterization",
            saved.get("policy", {}).get("parameterization", "velocity_damping"),
        )
        if old_mode not in MODES:
            raise ValueError("Unknown saved material parameterization.")
        if saved.get("parameterization") is not None and old_mode != saved.get(
            "policy", {}
        ).get("parameterization", "velocity_damping"):
            raise ValueError(
                "Saved material coordinates and optimizer policy disagree."
            )
        if (
            saved.get("density_digest") is not None
            and saved["density_digest"] != self.coordinates.density_digest
        ):
            raise ValueError(
                "Pending optimizer density changed; accepted coordinates"
                " cannot be reused."
            )
        if (
            saved.get("region_digest") is not None
            and saved["region_digest"] != self.coordinates.region_digest
        ):
            raise ValueError("Pending optimizer update regions changed.")
        return old_mode

    def _migrate_bounds(
        self, saved, policy, old_mode, v_lower, v_upper, active_velocity, active_damping
    ):
        """Recover physical limits before a controlled coordinate change."""
        policy_changes(saved["policy"], policy)
        if saved.get("reason") is not None:
            raise ValueError(
                "Cannot change coordinates of an already converged optimizer."
            )
        if saved.get("geometry_size") != len(self.coordinates.regions) or tuple(
            saved.get("active", ())
        ) != (bool(active_velocity), bool(active_damping)):
            raise ValueError("Pending optimizer geometry or active parameters changed.")

        n = len(self.coordinates.regions)
        old_scales = np.asarray(saved["scales"], dtype=float)
        old_lower = np.asarray(saved["lower"], dtype=float) * old_scales
        old_upper = np.asarray(saved["upper"], dtype=float) * old_scales
        if (
            old_scales.shape != (2 * n,)
            or np.any(~np.isfinite(old_scales))
            or np.any(old_scales <= 0)
        ):
            raise ValueError("Invalid saved material coordinate scales.")
        if old_lower.shape != (2 * n,) or old_upper.shape != (2 * n,):
            raise ValueError("Invalid saved material coordinate bounds.")
        ii = self.coordinates.regions
        physical_lower, physical_upper = v_lower.copy(), v_upper.copy()
        if old_mode == "modulus_viscosity":
            physical_lower[ii] = np.sqrt(old_lower[:n] / self.coordinates.density[ii])
            physical_upper[ii] = np.sqrt(old_upper[:n] / self.coordinates.density[ii])
        else:
            physical_lower[ii], physical_upper[ii] = (
                old_lower[:n],
                old_upper[:n],
            )
        if np.any(old_lower[n:] != 0) or not np.all(np.isposinf(old_upper[n:])):
            raise ValueError(
                "Unrecognized saved viscosity bounds; coordinate migration refused."
            )
        lower, upper = self.coordinates.bounds(physical_lower, physical_upper)
        return lower, upper

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def _evaluate(self, velocity, damping, evaluate, a, b):
        v, nu = self.coordinates.decode(a, b, velocity, damping, self.inner.active)
        return evaluate(v, nu)

    def search(
        self,
        velocity,
        damping,
        gradient_velocity,
        gradient_damping,
        current_misfit,
        evaluate,
    ):
        first, second = self.coordinates.encode(velocity, damping)
        g_first, g_second = self.coordinates.gradients(
            velocity, gradient_velocity, gradient_damping
        )

        result = self.inner.search(
            first,
            second,
            g_first,
            g_second,
            current_misfit,
            partial(self._evaluate, velocity, damping, evaluate),
        )
        if result["selected"] != "current":
            result["velocity"], result["damping"] = self.coordinates.decode(
                result["velocity"],
                result["damping"],
                velocity,
                damping,
                self.inner.active,
            )
        else:
            result["velocity"], result["damping"] = velocity, damping
        info = self.inner.last_info
        info["parameterization"] = self.mode
        info["optimization_variables"] = list(self.names)
        if self.mode == "modulus_viscosity":
            labels = {
                "gradient_velocity": "gradient_modulus",
                "gradient_damping": "gradient_viscosity",
            }
            result["selected"] = labels.get(result["selected"], result["selected"])
            if "selected" in info:
                info["selected"] = labels.get(info["selected"], info["selected"])
            for trial in info.get("trials", []):
                trial["direction"] = labels.get(trial["direction"], trial["direction"])
        return result

    def observe(self, **kwargs):
        return self.inner.observe(**kwargs)

    def finish(self, *args, **kwargs):
        result = self.inner.finish(*args, **kwargs)
        result["optimizer_revision"] = FIXED_DENSITY_REVISION
        result["parameterization"] = self.mode
        result["optimization_variables"] = list(self.names)
        state = result["continuation"]
        state.update(
            optimizer_revision=FIXED_DENSITY_REVISION,
            parameterization=self.mode,
            density_digest=self.coordinates.density_digest,
            region_digest=self.coordinates.region_digest,
        )
        return result


def make_optimizer(
    policy,
    velocity,
    damping,
    regions,
    v_lower,
    v_upper,
    active_velocity,
    active_damping,
    *,
    resume=None,
    density_model=None,
    density_regions=None,
):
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
    args = velocity, damping, regions, v_lower, v_upper, active_velocity, active_damping
    if policy.get("invert_density", False):
        return DensityOptimizer(
            policy,
            *args,
            resume=resume,
            density_model=density_model,
            density_regions=density_regions,
        )
    if resume and resume.get("optimizer_revision") == VARIABLE_DENSITY_REVISION:
        raise ValueError(
            "Cannot resume a density optimizer with invert_density=False; "
            "use a new output folder."
        )
    return ParameterizedOptimizer(
        policy,
        *args,
        resume=resume,
        density_model=density_model,
    )
