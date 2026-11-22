"""Material grids and constrained DDS geometry candidates."""

from itertools import product
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from lab_uw.modeling.geometry import (
    dds_gouge_groove_travel_time,
    positive_geometry_value,
)


def constant_total_thickness_pair(
    reference_thickness_1_cm: float,
    reference_thickness_2_cm: float,
    offset_mm: float,
) -> tuple[float, float]:
    """Return ``h1, h2`` after an opposite perturbation in millimetres.
    """

    h1_reference = positive_geometry_value(
        reference_thickness_1_cm,
        "reference_thickness_1_cm",
    )
    h2_reference = positive_geometry_value(
        reference_thickness_2_cm,
        "reference_thickness_2_cm",
    )
    offset = float(offset_mm)
    if not np.isfinite(offset):
        raise ValueError("offset_mm must be finite")

    offset_cm = offset / 10.0
    h1 = h1_reference + offset_cm
    h2 = h2_reference - offset_cm
    if h1 <= 0.0 or h2 <= 0.0:
        raise ValueError(
            "the requested thickness offset makes one gouge layer non-positive"
        )
    return h1, h2


def build_constant_total_thickness_candidates(
    assembly_dict: Mapping[str, Any],
    offsets_mm: Sequence[float],
    *,
    common_velocity_cm_us: float,
) -> list[dict[str, float]]:
    """Build serialisable thickness candidates for the orchestration
    layer.

    ``common_velocity_cm_us`` is recorded to make the fixed direct-
    arrival
    travel time explicit and to reject accidental use with an invalid
    velocity.  The two gouges must use this same velocity during this
    search.
    """

    reference_h1 = positive_geometry_value(
        assembly_dict["gouge_thickness_1"],
        "gouge_thickness_1",
    )
    reference_h2 = positive_geometry_value(
        assembly_dict["gouge_thickness_2"],
        "gouge_thickness_2",
    )
    velocity = positive_geometry_value(
        common_velocity_cm_us, "common_velocity_cm_us"
    )
    total = reference_h1 + reference_h2
    target_time = total / velocity

    candidates: list[dict[str, float]] = []
    for value in offsets_mm:
        offset = float(value)
        h1, h2 = constant_total_thickness_pair(
            reference_h1,
            reference_h2,
            offset,
        )
        candidates.append(
            {
                "thickness_offset_mm": offset,
                "gouge_thickness_1_cm": h1,
                "gouge_thickness_2_cm": h2,
                "total_gouge_thickness_cm": h1 + h2,
                "gouge_travel_time_us": (h1 + h2) / velocity,
                "target_gouge_travel_time_us": target_time,
            }
        )
    return candidates


def select_thickness_minimum(
    results: Sequence[Mapping[str, float]],
    *,
    metric_key: str = "misfit",
    relative_tolerance: float = 1.0e-6,
) -> tuple[dict[str, float], np.ndarray]:
    """Select reproducibly while retaining reciprocal equivalent minima.

    Opposite thickness transfers are indistinguishable in a reciprocal
    1D
    stack when the remaining source/receiver geometry is mirror
    symmetric.
    Every candidate within the numerical tolerance of the minimum is
    returned
    as an equivalent offset. The representative is the one closest to
    zero;
    a positive offset wins only an otherwise exact +/- tie.
    """

    if not results:
        raise ValueError("results must be non-empty")
    tolerance = float(relative_tolerance)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("relative_tolerance must be finite and non-negative")
    metrics = np.asarray([float(item[metric_key]) for item in results])
    if np.any(~np.isfinite(metrics)):
        raise ValueError(f"{metric_key} values must be finite")
    minimum = float(np.min(metrics))
    absolute_tolerance = tolerance * max(1.0, abs(minimum))
    equivalent = [
        dict(item)
        for item, metric in zip(results, metrics)
        if metric <= minimum + absolute_tolerance
    ]
    representative = min(
        equivalent,
        key=lambda item: (
            abs(float(item["thickness_offset_mm"])),
            float(item["thickness_offset_mm"]) < 0.0,
        ),
    )
    offsets = np.sort(
        np.asarray(
            [item["thickness_offset_mm"] for item in equivalent], dtype=float
        )
    )
    return representative, offsets


def constant_time_velocity_pair(
    assembly_dict: Mapping[str, Any],
    homogeneous_velocity: float,
    log_contrast: float,
    *,
    wave_type: str | None = None,
    target_time_us: float | None = None,
    relative_tolerance: float = 1.0e-12,
    max_iterations: int = 100,
) -> tuple[float, float, float, float]:
    r"""Generate ``c1`` and ``c2`` at fixed gouge-plus-groove travel
    time.

    The pair is parameterised as

    ``c1 = scale * exp(log_contrast)`` and
    ``c2 = scale * exp(-log_contrast)``.

    The common scale is solved by bisection so that the complete travel
    time
    through the gouges and the groove ramps equals ``target_time_us``.
    When
    that argument is omitted, the target is the travel time of the
    homogeneous
    reference model on the supplied geometry.  The explicit target is
    used by
    the joint velocity/thickness search, whose candidate geometry
    differs from
    the homogeneous reference geometry.  The return values are ``c1, c2,
    target_time, achieved_time``.
    """

    c0 = positive_geometry_value(homogeneous_velocity, "homogeneous_velocity")
    delta = float(log_contrast)
    if not np.isfinite(delta):
        raise ValueError("log_contrast must be finite")
    if relative_tolerance <= 0.0 or not np.isfinite(relative_tolerance):
        raise ValueError("relative_tolerance must be positive and finite")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")

    exp_delta = float(np.exp(delta))
    exp_minus_delta = float(np.exp(-delta))
    if target_time_us is None:
        target_time = dds_gouge_groove_travel_time(
            assembly_dict,
            c0,
            c0,
            wave_type=wave_type,
        )
    else:
        target_time = positive_geometry_value(target_time_us, "target_time_us")

    def time_for_scale(scale: float) -> float:
        return dds_gouge_groove_travel_time(
            assembly_dict,
            scale * exp_delta,
            scale * exp_minus_delta,
            wave_type=wave_type,
        )

    homogeneous_time = time_for_scale(c0)
    if delta == 0.0 and abs(homogeneous_time - target_time) <= (
        relative_tolerance * target_time
    ):
        return c0, c0, target_time, homogeneous_time

    lower = c0 * 0.25
    upper = c0 * 4.0
    while time_for_scale(lower) < target_time:
        lower *= 0.5
    while time_for_scale(upper) > target_time:
        upper *= 2.0

    scale = c0
    for _ in range(max_iterations):
        scale = 0.5 * (lower + upper)
        current_time = time_for_scale(scale)
        if abs(current_time - target_time) <= relative_tolerance * target_time:
            break
        if current_time > target_time:
            lower = scale
        else:
            upper = scale

    c1 = scale * exp_delta
    c2 = scale * exp_minus_delta
    achieved_time = dds_gouge_groove_travel_time(
        assembly_dict,
        c1,
        c2,
        wave_type=wave_type,
    )
    return c1, c2, target_time, achieved_time


def build_constant_time_contrast_candidates(
    assembly_dict: Mapping[str, Any],
    homogeneous_velocity: float,
    log_contrasts: Sequence[float],
    *,
    wave_type: str | None = None,
) -> list[dict[str, float]]:
    """Build serialisable contrast candidates for the orchestration
    layer.
    """

    candidates: list[dict[str, float]] = []
    for value in log_contrasts:
        delta = float(value)
        c1, c2, target, achieved = constant_time_velocity_pair(
            assembly_dict,
            homogeneous_velocity,
            delta,
            wave_type=wave_type,
        )
        candidates.append(
            {
                "log_contrast": delta,
                "velocity_ratio": c1 / c2,
                "gouge_velocity_1": c1,
                "gouge_velocity_2": c2,
                "target_stack_travel_time_us": target,
                "stack_travel_time_us": achieved,
            }
        )
    return candidates


def build_joint_constant_time_candidates(
    assembly_dict: Mapping[str, Any],
    homogeneous_velocity: float,
    log_contrasts: Sequence[float],
    thickness_offsets_mm: Sequence[float],
    *,
    wave_type: str | None = None,
) -> list[dict[str, float]]:
    """Return the Cartesian ``(velocity contrast, thickness offset)``
    grid.

    The total gouge thickness is held fixed.  Unlike two independent
    one-dimensional perturbations, the common velocity scale is
    recomputed for
    each two-dimensional candidate against the *same* homogeneous target
    time.
    """

    c0 = float(homogeneous_velocity)
    if not np.isfinite(c0) or c0 <= 0.0:
        raise ValueError("homogeneous_velocity must be positive and finite")

    reference_h1 = float(assembly_dict["gouge_thickness_1"])
    reference_h2 = float(assembly_dict["gouge_thickness_2"])
    target_time = dds_gouge_groove_travel_time(
        assembly_dict,
        c0,
        c0,
        wave_type=wave_type,
    )

    candidates: list[dict[str, float]] = []
    for offset_value in thickness_offsets_mm:
        offset_mm = float(offset_value)
        h1, h2 = constant_total_thickness_pair(
            reference_h1,
            reference_h2,
            offset_mm,
        )
        candidate_assembly = dict(assembly_dict)
        candidate_assembly["gouge_thickness_1"] = h1
        candidate_assembly["gouge_thickness_2"] = h2

        for contrast_value in log_contrasts:
            log_contrast = float(contrast_value)
            c1, c2, _, achieved_time = constant_time_velocity_pair(
                candidate_assembly,
                c0,
                log_contrast,
                wave_type=wave_type,
                target_time_us=target_time,
            )
            candidates.append(
                {
                    "log_contrast": log_contrast,
                    "thickness_offset_mm": offset_mm,
                    "velocity_ratio": c1 / c2,
                    "gouge_velocity_1": c1,
                    "gouge_velocity_2": c2,
                    "gouge_thickness_1_cm": h1,
                    "gouge_thickness_2_cm": h2,
                    "total_gouge_thickness_cm": h1 + h2,
                    "target_stack_travel_time_us": target_time,
                    "stack_travel_time_us": achieved_time,
                }
            )

    return candidates


def material_candidates(
    velocities_cm_us: Iterable[float],
    dampings: Iterable[float],
    densities_g_cm3: Iterable[float],
) -> list[tuple[float, float, float]]:
    """Return the Cartesian ``(velocity, damping, density)`` candidate
    list.
    """

    velocity = validate_material_axis(
        velocities_cm_us, "velocity", strictly_positive=True
    )
    damping = validate_material_axis(
        dampings, "damping", strictly_positive=False
    )
    density = validate_material_axis(
        densities_g_cm3, "density", strictly_positive=True
    )
    return [
        tuple(map(float, item)) for item in product(velocity, damping, density)
    ]


def validate_material_axis(
    values: Iterable[float],
    name: str,
    *,
    strictly_positive: bool,
) -> np.ndarray:
    """Validate and order one axis of the physical candidate grid."""
    axis = np.asarray(list(values), dtype=float).reshape(-1)
    if axis.size == 0 or np.any(~np.isfinite(axis)):
        raise ValueError(f"{name} axis must be finite and non-empty")
    if strictly_positive and np.any(axis <= 0.0):
        raise ValueError(f"{name} axis must be strictly positive")
    if not strictly_positive and np.any(axis < 0.0):
        raise ValueError(f"{name} axis must be non-negative")
    return np.unique(axis)
