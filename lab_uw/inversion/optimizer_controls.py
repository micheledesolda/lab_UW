"""Configuration and historical policy semantics for projected L-BFGS."""

from copy import deepcopy

import numpy as np

# Schema only: no implicit numerical defaults. Values live in main
# params.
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
