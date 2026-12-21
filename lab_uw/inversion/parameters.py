"""Numerical controls, material selection and checkpoint policy identity."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from multiprocessing import cpu_count

import numpy as np

CORE_REQUIRED = (
    "enabled",
    "memory",
    "initial_fraction",
    "armijo",
    "backtracks",
    "expansions",
    "backtrack_factor",
    "expansion_factor",
    "lbfgs_initial_alpha",
    "recovery_gain_absolute",
    "recovery_gain_relative",
    "stopping_gain_absolute",
    "stopping_gain_relative",
    "weak_cycles",
    "projected_gradient_tolerance",
    "material_scale_floor",
    "bound_projection_tolerance",
    "curvature_absolute_tolerance",
    "curvature_relative_tolerance",
    "descent_direction_tolerance",
    "direction_norm_floor",
    "checkpoint_search_history",
    "velocity_lower_bound_fraction",
    "forward_consistency_rtol",
    "forward_consistency_atol",
)
DENSITY_DEFAULTS = {"invert_density": False, "density_bounds_g_cm3": None}
POLICY_KEYS = (
    *CORE_REQUIRED,
    "active_parameters",
    "parameterization",
    *DENSITY_DEFAULTS,
    "material_mode",
)


def validate_controls(p: dict) -> None:
    missing = set(CORE_REQUIRED) - set(p)
    if missing:
        raise ValueError(f"local_optimizer: missing {sorted(missing)}")
    if not 0 < p["backtrack_factor"] < 1:
        raise ValueError("local_optimizer.backtrack_factor must lie in (0,1)")
    if p["expansion_factor"] <= 1:
        raise ValueError("local_optimizer.expansion_factor must exceed 1")
    for key in (
        "initial_fraction",
        "projected_gradient_tolerance",
        "lbfgs_initial_alpha",
        "material_scale_floor",
        "bound_projection_tolerance",
        "curvature_absolute_tolerance",
        "curvature_relative_tolerance",
        "descent_direction_tolerance",
        "direction_norm_floor",
        "velocity_lower_bound_fraction",
        "forward_consistency_rtol",
        "forward_consistency_atol",
    ):
        if not np.isfinite(p[key]) or p[key] <= 0:
            raise ValueError(f"local_optimizer.{key} must be positive finite")
    for key in (
        "memory",
        "backtracks",
        "expansions",
        "weak_cycles",
        "checkpoint_search_history",
    ):
        if type(p[key]) is not int or p[key] < 1:
            raise ValueError(f"local_optimizer.{key} must be a positive integer")
    if not 0 < p["armijo"] < 0.5:
        raise ValueError("Invalid Armijo coefficient")
    _validate_gains(p)


def _validate_gains(p: dict) -> None:
    """Only stopping can be disabled, and only by clearing both components."""
    for kind in ("recovery", "stopping"):
        gains = [p[f"{kind}_gain_{suffix}"] for suffix in ("absolute", "relative")]
        if kind == "stopping" and gains == [None, None]:
            continue
        if not all(type(v) in (float, int) and np.isfinite(v) and v > 0 for v in gains):
            raise ValueError(f"Invalid {kind} gain pair")


def normalize_gains(policy: dict) -> dict:
    """Expand a complete historical gain pair without changing its meaning."""
    p = deepcopy(policy)
    old = {"minimum_gain_absolute", "minimum_gain_relative"}
    if old.intersection(p):
        if not old.issubset(p) or any(
            k.startswith(("recovery_gain_", "stopping_gain_")) for k in p
        ):
            raise ValueError("Ambiguous gain controls")
        for suffix in ("absolute", "relative"):
            value = p.pop(f"minimum_gain_{suffix}")
            p[f"recovery_gain_{suffix}"] = p[f"stopping_gain_{suffix}"] = value
    return p


def active_axes(policy: dict) -> tuple[str, str, str]:
    """Name the independently selectable optimization coordinates."""
    if policy.get("parameterization") == "modulus_viscosity":
        return ("M", "eta", "rho")
    return ("c", "nu", "rho")


def select_parameters(p: dict, mode: str | None) -> None:
    """Restrict the material mode to a nonempty selection in coordinate order."""
    names = active_axes(p)
    density = (
        mode in ("elastic", "kelvin_voigt_variable_density")
        if mode
        else p.get("invert_density", False)
    )
    allowed = [names[0]]
    if mode != "elastic":
        allowed.append(names[1])
    if density:
        allowed.append("rho")
    requested = p.pop("active_parameters", None)
    if requested is not None:
        if not isinstance(requested, list) or not requested or not p["enabled"]:
            raise ValueError(
                "active_parameters requires an enabled optimizer and nonempty list"
            )
        selected = [name for name in allowed if name in requested]
        if len(selected) != len(requested):
            raise ValueError(
                f"Invalid or duplicate active_parameters for {mode}: {requested}"
            )
        density = "rho" in selected
        if selected != allowed:
            p["active_parameters"] = selected
    if mode is not None:
        if "invert_density" in p and p["invert_density"] != density:
            raise ValueError("invert_density conflicts with local_material_mode")
        p.update(material_mode=mode, invert_density=density)
    elif requested is not None:
        p["invert_density"] = density


def density_bounds(p: dict, params: dict) -> None:
    """Resolve density bounds only when density varies."""
    if not isinstance(p.get("invert_density", False), (bool, np.bool_)):
        raise ValueError("local_optimizer.invert_density must be boolean")
    p["invert_density"] = bool(p.get("invert_density", False))
    if p["invert_density"] and not p["enabled"]:
        raise ValueError("Density inversion requires local_optimizer.enabled=True")
    bounds = p.get("density_bounds_g_cm3")
    if p["invert_density"] and bounds is None:
        values = np.asarray(
            params.get(
                "impedance_density_values_g_cm3",
                params.get("gouge_density_values_g_cm3", [1.4, 3.0]),
            ),
            dtype=float,
        )
        bounds = [float(np.min(values)), float(np.max(values))]
    if bounds is not None:
        a = np.asarray(bounds, dtype=float)
        if a.shape != (2,) or not np.all(np.isfinite(a)) or not 0 < a[0] < a[1]:
            raise ValueError(
                "density_bounds_g_cm3 must be [positive lower, larger upper]"
            )
        p["density_bounds_g_cm3"] = a.tolist()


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


GAIN_FIELDS = ("gain", "gain_provenance", "instrument_configuration", "excitation")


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
    if (
        attrs.get("observation_gain") != tuple(params[k] for k in GAIN_FIELDS)
        or attrs.get("amplitude_scale_mode") != "fixed"
        or attrs.get("local_update_strategy") != "material_search"
        or attrs.get("trace_scale") != params["gain"]
    ):
        raise ValueError(
            "Incompatible checkpoint gain, instrument configuration or optimizer"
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


def resolve_worker_count(
    params: dict,
    parameter_name: str,
    number_of_tasks: int,
) -> int:
    """Bound the number of processes by available workers and tasks."""

    if number_of_tasks <= 0:
        return 0

    cpu_reserve = max(0, int(params.get("parallel_cpu_reserve", 1)))
    available_workers = max(1, cpu_count() - cpu_reserve)
    requested_workers = params.get(parameter_name)
    if requested_workers is not None:
        available_workers = min(
            available_workers,
            max(1, int(requested_workers)),
        )
    return min(available_workers, number_of_tasks)
