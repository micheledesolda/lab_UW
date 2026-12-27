"""Construct the spatial and temporal operators used by the FD forward.
"""

from copy import copy, deepcopy
from math import ceil
from typing import Any, Literal, Mapping

import numpy as np

SpatialNormalization = Literal["legacy_peak", "sum", "l1", "l2", "integral"]
SpatialBoundaryMode = Literal["legacy_odd", "truncate"]


def spatial_weights(operator, spatial_axis: np.ndarray, dx: float):
    """Return the transducer weights on the supplied grid."""
    return arbitrary_source_and_receiver_positioning(
        spatial_axis=spatial_axis,
        dx=dx,
        position=operator.position,
        pzt_layer_width=operator.pzt_layer_width,
        extension=operator.extension,
        radius=operator.radius,
        normalization=operator.normalization,
        boundary_mode=operator.boundary_mode,
    )


def _transfer_operator(operator, grid, receiving):
    """Keep transducer weights fixed relative to their rigid outer block."""
    previous = getattr(operator, "grid", None)
    grid._require_origin(previous)
    weights = np.asarray(operator.spatial_function)
    if weights.shape != previous.spatial_axis.shape or not np.isfinite(weights).all():
        raise ValueError("Invalid spatial operator")
    gap = previous.idx_dict["gouge_2" if receiving else "gouge_1"]
    if not gap.size:
        raise ValueError("Cannot locate the contact on this grid")
    outside = weights[: gap[-1] + 1] if receiving else weights[gap[0] :]
    if np.any(outside):
        raise ValueError("Operator support extends outside the rigid end block")
    result = copy(operator)
    result.transducer = deepcopy(operator.transducer)
    result.grid = grid
    result.spatial_function = np.zeros(grid.total_grid_points, dtype=weights.dtype)
    size = min(weights.size, grid.total_grid_points)
    if receiving:
        result.position = grid.length_cm - (previous.length_cm - operator.position)
        result.spatial_function[-size:] = weights[-size:]
    else:
        result.spatial_function[:size] = weights[:size]
    if not 0 <= result.position <= grid.length_cm:
        raise ValueError("Transducer position outside the grid")
    return result


def arbitrary_source_and_receiver_positioning(
    spatial_axis: np.ndarray,
    dx: float,
    position: float,
    pzt_layer_width: float,
    extension: float = None,
    beta: float = 6.31,
    radius: int = None,
    free_surface_left: float = None,
    free_surface_right: float = None,
    normalization: SpatialNormalization = "legacy_peak",
    boundary_mode: SpatialBoundaryMode = "legacy_odd",
) -> np.ndarray:
    """
    Implementation in python of the method reported in Hicks 2002:
    Arbitrary source and receiver positioning in finite-difference
    schemes using Kaiser windowed sinc functions
    """
    from numpy import kaiser, sinc

    if free_surface_left is None:
        free_surface_left = spatial_axis[0]
    if free_surface_right is None:
        free_surface_right = spatial_axis[-1]

    free_surface_left_idx = np.searchsorted(spatial_axis, free_surface_left)
    free_surface_right_idx = np.searchsorted(spatial_axis, free_surface_right)

    if radius is None:
        radius = int(round(pzt_layer_width / (2 * dx)))
    radius = max(1, int(radius))
    if extension is None:
        extension = pzt_layer_width / 2
    extension = max(0.0, float(extension))

    window_len = 2 * radius + 1
    filter_window = kaiser(window_len, beta)
    filter_window = filter_window - filter_window[0]
    filter = np.zeros(spatial_axis.shape)

    if position >= spatial_axis[0] and position <= spatial_axis[-1]:
        pzt_start = max(position - extension / 2, spatial_axis[0])
        pzt_end = min(position + extension / 2, spatial_axis[-1])
    else:
        raise ValueError("Position ouside the spatial axis simulated")

    if extension <= dx or pzt_end <= pzt_start:
        pzt_positions = np.array([position], dtype=float)
    else:
        pzt_positions = np.arange(pzt_start, pzt_end + 0.5 * dx, dx)
    if boundary_mode not in {"legacy_odd", "truncate"}:
        raise ValueError(f"Unknown boundary_mode: {boundary_mode!r}")

    finite_spatial_function = np.zeros(spatial_axis.shape)
    for delta_position in pzt_positions:
        if boundary_mode == "truncate":
            # A clipped Hicks kernel is appropriate for an effective
            # operator
            # located on a free boundary.  The historical odd folding
            # below
            # enforces a zero at that boundary and therefore annihilates
            # an
            # exactly nodal source/receiver at x=0 or x=L.
            center_idx = int(np.rint((delta_position - spatial_axis[0]) / dx))
            full_start = center_idx - radius
            full_end = center_idx + radius + 1
            clipped_start = max(free_surface_left_idx, full_start)
            clipped_end = min(free_surface_right_idx + 1, full_end)
            if clipped_end <= clipped_start:
                continue
            local_start = clipped_start - full_start
            local_end = local_start + (clipped_end - clipped_start)
            local_x = spatial_axis[clipped_start:clipped_end]
            finite_spatial_function[clipped_start:clipped_end] += (
                np.sinc((local_x - delta_position) / dx)
                * filter_window[local_start:local_end]
            )
            continue

        filter.fill(0.0)  # start with a clean window each time
        # np.sinc expects a dimensionless argument.  Hicks' interpolator
        # is
        # expressed in grid-coordinate offsets, not in centimetres.
        raw_delta_approx = sinc((spatial_axis - delta_position) / dx)
        delta_position_idx = np.searchsorted(spatial_axis, delta_position)
        start_idx = delta_position_idx - radius
        end_idx = delta_position_idx - radius + window_len

        if (
            start_idx >= free_surface_left_idx
            and end_idx <= free_surface_right_idx
        ):
            filter[start_idx:end_idx] = filter_window

        elif start_idx < free_surface_left_idx:

            folding_len = free_surface_left_idx - start_idx
            folding_window = np.zeros(window_len - folding_len)
            folding_window[: folding_len + 1] = filter_window[
                folding_len: 2 * folding_len + 1
            ] - np.flip(filter_window[: folding_len + 1])
            folding_window[folding_len:] = filter_window[2 * folding_len:]
            filter[free_surface_left_idx:end_idx] = folding_window

        elif end_idx > free_surface_right_idx:

            folding_len = end_idx - free_surface_right_idx
            folding_window = np.zeros(window_len - folding_len)

            try:
                folding_window[: folding_len + 1] = filter_window[
                    folding_len: 2 * folding_len + 1
                ] - np.flip(filter_window[: folding_len + 1])
            except ValueError:
                continue
            folding_window[folding_len:] = filter_window[2 * folding_len:]
            filter[start_idx:free_surface_right_idx] = np.flip(folding_window)

        optimal_delta_approx = raw_delta_approx * filter
        finite_spatial_function += optimal_delta_approx
    max_abs = np.max(np.abs(finite_spatial_function))
    if max_abs == 0:  # nothing was written – probably a set‑up error
        print(f"radius= {radius}, extension= {extension}")
        raise ValueError(
            "Spatial function is identically zero; check radius/extension."
        )

    if normalization == "legacy_peak":
        finite_spatial_function /= max_abs
    elif normalization == "sum":
        denom = np.sum(finite_spatial_function)
        if abs(denom) < 1e-15:
            raise ValueError(
                "Cannot sum-normalize a zero-sum spatial function"
            )
        finite_spatial_function /= denom
    elif normalization == "l1":
        finite_spatial_function /= np.sum(np.abs(finite_spatial_function))
    elif normalization == "l2":
        finite_spatial_function /= np.linalg.norm(finite_spatial_function)
    elif normalization == "integral":
        denom = np.sum(finite_spatial_function) * dx
        if abs(denom) < 1e-15:
            raise ValueError(
                "Cannot integral-normalize a zero-integral spatial function"
            )
        finite_spatial_function /= denom
    else:
        raise ValueError(f"Unknown spatial normalization: {normalization!r}")

    return finite_spatial_function


def _spatial_support(
    *,
    role: str,
    config: Mapping[str, Any],
    embedding_mode: str,
    pzt_layer_width: float,
    dx: float,
    radius_factor: float,
    spreading_factor: float,
) -> tuple[int, float]:
    """Evaluate default support before applying overrides."""
    default_radius = (
        4 if embedding_mode == "effective_surface"
        else ceil(radius_factor * (pzt_layer_width / 2) / dx)
    )
    radius = int(config.get(
        f"{role}_radius_cells",
        config.get("interpolation_radius_cells", default_radius),
    ))
    extension = float(config.get(
        f"{role}_extension_cm",
        0.0 if embedding_mode == "effective_surface"
        else spreading_factor * pzt_layer_width,
    ))
    return radius, extension


def validate_calibrated_chain(
    meta,
    *,
    embedding_mode,
    polarization,
    frequency_cutoff,
    boundary_condition,
    source_injection,
    receiver_quantity,
    absorbing,
    boundary_impedance,
    source_receiver_config,
):
    """Check the forward operator against the calibrated STF."""
    if embedding_mode != "effective_surface":
        raise ValueError(
            "La sorgente calibrata richiede embedding_mode=effective_surface."
        )
    if str(polarization).lower().lstrip("_") != meta["wave_type"]:
        raise ValueError("Polarizzazione del DDS diversa dalla sorgente calibrata.")
    if not np.isclose(float(frequency_cutoff), meta["frequency_max_mhz"]):
        raise ValueError(
            "Cutoff del forward diverso dalla calibrazione della sorgente."
        )
    for key, value in (
        ("boundary_condition", boundary_condition),
        ("source_injection", source_injection),
        ("receiver_quantity", receiver_quantity),
    ):
        if value not in (None, meta["operator"][key]):
            raise ValueError(
                f"Operatore {key} incompatibile con la sorgente calibrata."
            )
    if absorbing or boundary_impedance is not None:
        raise ValueError(
            "Condizioni al contorno incompatibili con la sorgente calibrata."
        )
    _validate_spatial_calibration(meta, source_receiver_config or {})


def _validate_spatial_calibration(meta, cfg):
    """Require the same contact support as the calibrated face operators."""
    if float(cfg.get("source_amplitude", 1.0)) != 1.0:
        raise ValueError("source_amplitude deve essere 1.")
    expected = {
        "source_normalization": cfg.get("spatial_normalization", "integral"),
        "receiver_normalization": "sum",
        "spatial_boundary_mode": "truncate",
        "interpolation_radius_cells": meta["operator"]["interpolation_radius_cells"],
    }
    for key, default in expected.items():
        if cfg.get(key, default) != meta["operator"][key]:
            raise ValueError(f"{key} diverso da quello della calibrazione.")
    radius = int(meta["operator"]["interpolation_radius_cells"])
    for key in ("source_radius_cells", "receiver_radius_cells"):
        if int(cfg.get(key, cfg.get("interpolation_radius_cells", 4))) != radius:
            raise ValueError(f"{key} diverso da quello della calibrazione.")
    for key in ("source_extension_cm", "receiver_extension_cm"):
        if float(cfg.get(key, 0.0)) != 0.0:
            raise ValueError(f"{key} deve essere zero per la calibrazione sulle facce.")
    if (
        float(cfg.get("source_position_cm", 0.0)) != 0.0
        or "receiver_position_cm" in cfg
    ):
        raise ValueError(
            "La calibrazione usa le facce esterne: rimuovere gli override di posizione."
        )
