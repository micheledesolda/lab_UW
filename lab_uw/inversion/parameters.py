"""Material coordinates for the existing fixed-density local optimizer.

The forward/receiver API keeps velocity and kinematic damping. Only the
optimizer coordinates, gradient chain rule and physical bounds are
changed.
"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy

import numpy as np

from .optimizer_controls import (
    DENSITY_DEFAULTS,
    POLICY_KEYS,
    active_axes,
    density_bounds,
    normalize_gains,
    select_parameters,
    validate_controls,
)

MODES = ("velocity_damping", "modulus_viscosity")
ACTIVE_MATERIAL_PARAMETERS = {
    "kelvin_voigt_fixed_density": ("velocity", "damping"),
    "kelvin_voigt_variable_density": ("velocity", "damping", "density"),
    "elastic": ("velocity", "density"),
}


def parameterization(policy):
    mode = policy.get("parameterization", "velocity_damping")
    if mode not in MODES:
        raise ValueError(
            "local_optimizer.parameterization must be velocity_damping or"
            " modulus_viscosity"
        )
    if mode == "modulus_viscosity" and not policy.get("enabled", True):
        raise ValueError("modulus_viscosity requires local_optimizer.enabled=True")
    return mode


def settings(params: dict) -> dict:
    """Resolve the independently selected coordinates and numerical controls."""
    if "local_optimizer" not in params:
        raise ValueError('Missing explicit params["local_optimizer"]')
    p = normalize_gains(params["local_optimizer"])
    validate_controls(p)
    parameterization(p)
    mode = params.get("local_material_mode")
    if mode is not None and mode not in ACTIVE_MATERIAL_PARAMETERS:
        raise ValueError(f"Invalid local_material_mode: {mode!r}")
    select_parameters(p, mode)
    density_bounds(p, params)
    return p


def material_selection(policy):
    mode = policy.get("material_mode")
    if mode is None and "active_parameters" not in policy:
        return None
    fixed = {}
    if mode == "elastic":
        fixed["damping_cm2_us"] = 0.0
    if not policy["invert_density"]:
        fixed["density"] = "seed_profile"
    if policy.get("active_parameters"):
        first, second, _ = active_axes(policy)
        for key in (first, second):
            if key not in policy["active_parameters"]:
                fixed[key] = "seed_profile"
    return {
        "mode": mode,
        "active_parameters": list(
            policy.get("active_parameters") or ACTIVE_MATERIAL_PARAMETERS[mode]
        ),
        "fixed_parameters": fixed,
        "coordinates": parameterization(policy),
        "velocity_lower_bound_fraction": policy["velocity_lower_bound_fraction"],
        "density_bounds_g_cm3": (
            deepcopy(policy["density_bounds_g_cm3"])
            if policy["invert_density"]
            else None
        ),
    }


def require_checkpoint_policy(state, params):
    """Verify the saved scientific selection and return its policy."""
    attrs = state.get("simulation_attributes", {})
    saved = attrs.get("optimization_policy") or {}
    current = settings(params)
    if material_selection(saved) != material_selection(current):
        raise ValueError(
            "Local material contract differs or is missing; "
            "use the original settings or regenerate the checkpoint."
        )
    if saved.get("material_mode") == "elastic" and np.any(
        np.asarray(state["damping_array"]) != 0.0
    ):
        raise ValueError("Elastic checkpoint requires exactly zero damping")
    return normalize_gains(saved)


def canonical_policy(policy):
    """Retain historical digests when the default coordinates are
    selected.
    """
    result = normalize_gains(policy)
    if "recovery_gain_absolute" in result and all(
        result[f"recovery_gain_{k}"] == result[f"stopping_gain_{k}"]
        for k in ("absolute", "relative")
    ):
        for k in ("absolute", "relative"):
            result[f"minimum_gain_{k}"] = result.pop(f"recovery_gain_{k}")
            del result[f"stopping_gain_{k}"]
    if parameterization(result) == "velocity_damping":
        result.pop("parameterization", None)
    if not result.get("invert_density", False):
        result.pop("invert_density", None)
        result.pop("density_bounds_g_cm3", None)
    return result


def policy_changes(previous, current):
    if not isinstance(previous, dict) or not isinstance(current, dict):
        raise ValueError("Cannot migrate an unknown material optimizer policy.")
    old = {**DENSITY_DEFAULTS, "active_parameters": None, **normalize_gains(previous)}
    new = {**DENSITY_DEFAULTS, "active_parameters": None, **normalize_gains(current)}
    if old["active_parameters"] != new["active_parameters"]:
        raise ValueError("Active parameters changed; cannot resume optimizer.")
    old.setdefault("material_mode", None)
    new.setdefault("material_mode", None)
    if old["material_mode"] != new["material_mode"]:
        raise ValueError("Local material mode changed; regenerate the checkpoint.")
    old.setdefault("parameterization", "velocity_damping")
    new.setdefault("parameterization", "velocity_damping")
    if set(old) != set(POLICY_KEYS) or set(new) != set(POLICY_KEYS):
        raise ValueError("Cannot migrate an unknown material optimizer policy.")
    if not old["enabled"] or not new["enabled"]:
        raise ValueError(
            "Changing local_optimizer.enabled requires a separate result sequence."
        )
    if old["invert_density"] != new["invert_density"]:
        raise ValueError("Density inversion mode changed; use a new output folder.")
    if old["invert_density"] and (
        old["density_bounds_g_cm3"] != new["density_bounds_g_cm3"]
        or old["parameterization"] != new["parameterization"]
    ):
        raise ValueError("Density bounds/coordinates changed; use a new output folder.")
    return {k: {"old": old[k], "new": new[k]} for k in POLICY_KEYS if old[k] != new[k]}


class MaterialCoordinates:
    """Invertible coordinates at fixed density; arrays use native model
    units.
    """

    def __init__(self, mode, density, regions, size):
        self.mode = parameterization({"parameterization": mode, "enabled": True})
        self.regions = np.asarray(regions, dtype=int).copy()
        if self.regions.ndim != 1 or not self.regions.size:
            raise ValueError("Material update regions must be a nonempty index vector.")
        if np.any(self.regions < 0) or np.any(self.regions >= size):
            raise ValueError("Material update region is outside the model.")
        if density is None:
            if mode == "modulus_viscosity":
                raise ValueError(
                    "modulus_viscosity requires the current density profile."
                )
            density = np.ones(size)
        self.density = np.asarray(density, dtype=float).copy()
        if (
            self.density.shape != (size,)
            or np.any(~np.isfinite(self.density))
            or np.any(self.density <= 0)
        ):
            raise ValueError(
                "Material density must be a positive finite vector matching the model."
            )
        self.density.setflags(write=False)

    @property
    def density_digest(self):
        return hashlib.sha256(
            np.asarray(self.density, dtype="<f8").tobytes()
        ).hexdigest()

    @property
    def region_digest(self):
        return hashlib.sha256(
            np.asarray(self.regions, dtype="<i8").tobytes()
        ).hexdigest()

    def encode(self, velocity, damping):
        if self.mode == "velocity_damping":
            return velocity, damping
        return self.density * velocity**2, self.density * damping

    def bounds(self, lower_velocity, upper_velocity):
        if self.mode == "velocity_damping":
            return lower_velocity, upper_velocity
        ii = self.regions
        if np.any(lower_velocity[ii] <= 0) or np.any(
            upper_velocity[ii] < lower_velocity[ii]
        ):
            raise ValueError(
                "Modulus coordinates require positive ordered velocity bounds."
            )
        return (
            self.density * lower_velocity**2,
            self.density * upper_velocity**2,
        )

    def gradients(self, velocity, gradient_velocity, gradient_damping):
        if self.mode == "velocity_damping":
            return gradient_velocity, gradient_damping
        return (
            gradient_velocity / (2 * self.density * velocity),
            gradient_damping / self.density,
        )

    def decode(self, first, second, velocity, damping, active=(True, True)):
        if self.mode == "velocity_damping":
            return first, second
        # Preserve every fixed node/block exactly, avoiding round-trip
        # drift.
        v, a = velocity.copy(), damping.copy()
        ii = self.regions
        if active[0]:
            if np.any(~np.isfinite(first[ii])) or np.any(first[ii] <= 0):
                raise ValueError("Trial modulus must be positive and finite.")
            v[ii] = np.sqrt(first[ii] / self.density[ii])
        if active[1]:
            if np.any(~np.isfinite(second[ii])) or np.any(second[ii] < 0):
                raise ValueError("Trial viscosity must be non-negative and finite.")
            a[ii] = second[ii] / self.density[ii]
        return v, a


def pure_gouge_indices(idx):
    wanted = np.unique(
        np.concatenate([np.asarray(idx[k], dtype=int) for k in ("gouge_1", "gouge_2")])
    )
    others = [
        np.asarray(v, dtype=int)
        for k, v in idx.items()
        if k not in ("gouge_1", "gouge_2")
    ]
    # Closed region conventions can share interface nodes. Those belong
    # to
    # fixed mixed/metal regions as well and must not become free gouge
    # rho.
    return np.setdiff1d(
        wanted, np.concatenate(others) if others else [], assume_unique=False
    )


def prepare(sim, policy):
    """Persist mode for zero-iteration reused records and compact
    restarts.
    """
    sim.local_density_inverted = bool(policy.get("invert_density", False))
    sim.local_density_bounds_g_cm3 = deepcopy(policy.get("density_bounds_g_cm3"))
    if sim.local_density_inverted:
        sim.optimization_policy = deepcopy(policy)


def annotate_result(row, sim):
    policy = getattr(sim, "optimization_policy", None) or {}
    mode = getattr(sim, "local_material_parameterization", parameterization(policy))
    selection = material_selection(policy)
    if selection is not None:
        row["local_material_selection"] = selection
        row["local_material_velocity_bounds_cm_us"] = deepcopy(
            getattr(sim, "material_velocity_bounds_cm_us", None)
        )
    row["local_material_parameterization"] = mode
    row["local_material_parameterization_revision"] = 1
    active = bool(getattr(sim, "local_density_inverted", False))
    row["local_material_density_fixed"] = not active
    row["local_density_inverted"] = active
    if active:
        m = sim.velocity_model_handler
        row["density_profile"] = m.density_array.copy()
        row["local_density_bounds_g_cm3"] = deepcopy(sim.local_density_bounds_g_cm3)
        for k in ("gouge_1", "gouge_2"):
            row[k + "_density_g_cm3"] = m.density_array[m.idx_dict[k]].copy()
        row["density_inversion_interpretation"] = (
            "Admissible fitted profile; uniqueness is not implied."
        )
    return row


def policy_digest(policy):
    encoded = json.dumps(canonical_policy(policy), sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()
