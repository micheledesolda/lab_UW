"""Geometry updates for the one-dimensional model grid."""

from typing import Any, Dict, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from lab_uw.simulation_setup import (
    VelocityModel1D_DDS,
    VelocityModel1D_SingleBlock,
)


class _MaterialModel(NamedTuple):
    """Pair a mutable material handler with its gouge metadata."""

    handler: VelocityModel1D_DDS | VelocityModel1D_SingleBlock
    gouge_velocity: tuple[float, float]
    gouge_damping: tuple[float, float]


def build_material_model(
    *,
    geometry_type: str,
    embedding_mode: str,
    assembly_dict: Dict[str, Any],
    wave_type: str,
    spatial_axis: np.ndarray,
    sample_dimensions: Sequence[float],
    transmitter_position: float,
    receiver_position: float,
    pzt_layer_width: float,
    pla_layer_width: float,
    side2_params: Optional[Dict[str, Any]],
) -> _MaterialModel:
    """Build a material handler and return its gouge metadata.

    For DDS, use the side-2 parameters acquired during grid preparation.
    Read side 1 and the central block from the assembly at material
    construction.
    A single block reports zero gouge velocity and damping metadata.
    """
    if geometry_type.lower() == "dds":
        try:
            gouge_velocity_1 = assembly_dict["gouge_velocity_1"]
            gouge_velocity_2 = assembly_dict["gouge_velocity_2"]
            gouge_damping_1 = assembly_dict["gouge_damping_1"]
            gouge_damping_2 = assembly_dict["gouge_damping_2"]
        except KeyError:
            raise ValueError(
                "`gouge_velocity_1` and `gouge_velocity_2` are required "
                "for DDS geometry."
            )

        central_params = assembly_dict["central_params"]
        side1_params = assembly_dict["side1_params"]
        h_groove_central = central_params["h_grooves"]
        h_groove_side = side1_params["h_grooves"]

        block_velocity = {
            "side1": side1_params["velocity" + wave_type],
            "central": central_params["velocity" + wave_type],
            "side2": side2_params["velocity" + wave_type],
        }
        density_enabled = bool(assembly_dict.get(
            "density_model_enabled", False))
        if density_enabled:
            block_density = {
                "side1": float(assembly_dict["side1_density"]),
                "central": float(assembly_dict["central_density"]),
                "side2": float(assembly_dict["side2_density"]),
            }
            gouge_density = (
                float(assembly_dict["gouge_density_1"]),
                float(assembly_dict["gouge_density_2"]),
            )
        else:
            # rho=1 reproduces the former density-normalised operator.
            block_density = {"side1": 1.0, "central": 1.0, "side2": 1.0}
            gouge_density = (1.0, 1.0)

        if embedding_mode == "effective_surface":
            # These values are constructor placeholders only; the
            # corresponding regions do not exist in the effective
            # domain.
            pzt_velocity = block_velocity["side1"]
            pla_velocity = block_velocity["side1"]
        else:
            pzt_velocity = side1_params["pzt_velocity" + wave_type]
            pla_velocity = side1_params["pla_velocity" + wave_type]

        velocity_model_handler = VelocityModel1D_DDS(
            x=spatial_axis,
            sample_dimensions=sample_dimensions,
            x_transmitter=transmitter_position,
            x_receiver=receiver_position,
            pzt_layer_width=pzt_layer_width,
            pla_layer_width=pla_layer_width,
            h_groove_side=h_groove_side,
            h_groove_central=h_groove_central,
            block_velocity=block_velocity,
            gouge_velocity=(gouge_velocity_1, gouge_velocity_2),
            gouge_damping=(gouge_damping_1, gouge_damping_2),
            pzt_velocity=pzt_velocity,
            pla_velocity=pla_velocity,
            include_transducer_layers=(embedding_mode == "legacy_stack"),
            block_density=block_density,
            gouge_density=gouge_density,
            pzt_density=float(assembly_dict.get("pzt_density", 1.0)),
            pla_density=float(assembly_dict.get("pla_density", 1.0)),
        )

    elif geometry_type.lower() == "block":
        steel_velocity = assembly_dict["velocity" + wave_type]
        pzt_velocity = assembly_dict["pzt_velocity" + wave_type]
        pla_velocity = assembly_dict["pla_velocity" + wave_type]
        gouge_velocity_1 = 0.
        gouge_velocity_2 = 0.
        gouge_damping_1 = 0.
        gouge_damping_2 = 0.

        velocity_model_handler = VelocityModel1D_SingleBlock(
            x=spatial_axis,
            sample_dimensions=sample_dimensions,
            x_transmitter=transmitter_position,
            x_receiver=receiver_position,
            pzt_layer_width=pzt_layer_width,
            pla_layer_width=pla_layer_width,
            block_velocity=steel_velocity,
            pzt_velocity=pzt_velocity,
            pla_velocity=pla_velocity,
            block_density=float(assembly_dict.get("density", 1.0)),
            pzt_density=float(assembly_dict.get("pzt_density", 1.0)),
            pla_density=float(assembly_dict.get("pla_density", 1.0)),
        )
    else:
        raise ValueError(f"Unknown geometry_type: {geometry_type}.")

    return _MaterialModel(
        velocity_model_handler,
        (gouge_velocity_1, gouge_velocity_2),
        (gouge_damping_1, gouge_damping_2),
    )


def shrink_grid_if_gouge_shrinks(
    *,
    assembly_dict: Dict[str, Any],
    idx_dict: Dict[str, np.ndarray],
    spatial_axis: np.ndarray,
    dx: float,
    velocity_model: np.ndarray,
    damping_model: Optional[np.ndarray],
    source_spatial_function: np.ndarray,
    receiver_spatial_function: np.ndarray,
    snap_thickness_to_grid: bool = True,
) -> Tuple[
    # updated assembly_dict (sample_dimensions may be snapped)
    Dict[str, Any],
    Dict[str, np.ndarray],       # updated idx_dict
    np.ndarray,                  # new spatial_axis
    np.ndarray,                  # new velocity_model
    Optional[np.ndarray],        # new damping_model
    np.ndarray,                  # new source_spatial_function
    np.ndarray,                  # new receiver_spatial_function
    np.ndarray,                  # removed_indices (old-grid indices removed)
]:
    """
    Shrink the 1D grid ONLY if gouge thickness decreased, keeping dx
    constant.

    Mechanism:
      - new N_gouge_i = round(thickness_i / dx)
      - if new < old:
          * remove (old-new) points from gouge_1 at its RIGHT end
            (adjacent to central block)
          * remove (old-new) points from gouge_2 at its LEFT end
            (adjacent to central block)

    Then delete those indices from all arrays and update idx_dict
    accordingly.

    IMPORTANT:
      - This preserves dx and dt assumptions; you must ensure your time
        axis uses fixed dt elsewhere.
      - After shrinking, you should run ONE forward solve to refresh
        wavefield/synthetic before the inversion loop.
    """

    # --------------------------- guards ---------------------------
    if "gouge_1" not in idx_dict or "gouge_2" not in idx_dict:
        raise ValueError("idx_dict must contain 'gouge_1' and 'gouge_2' keys.")

    n_old = spatial_axis.size
    if velocity_model.size != n_old:
        raise ValueError(
            "velocity_model length must match spatial_axis length.")
    if damping_model is not None and damping_model.size != n_old:
        raise ValueError(
            "damping_model length must match spatial_axis length.")
    if source_spatial_function.size != n_old:
        raise ValueError(
            "source_spatial_function length must match spatial_axis length.")
    if receiver_spatial_function.size != n_old:
        raise ValueError(
            "receiver_spatial_function length must match spatial_axis length.")

    # [side1, gouge1, central, gouge2, side2]
    sd = list(assembly_dict["sample_dimensions"])
    h1 = float(sd[1])
    h2 = float(sd[3])

    requested_length = float(np.sum(sd))
    if assembly_dict.get("embedding_mode", "legacy_stack") == "legacy_stack":
        side = assembly_dict["side1_params"]
        requested_length += 2.0 * float(side["pzt_layer_width"])
        requested_length += 2.0 * float(side["pla_layer_width"])
    current_length = float(spatial_axis[-1] - spatial_axis[0])
    if np.isclose(requested_length, current_length, rtol=0.0, atol=0.51 * dx):
        return (
            assembly_dict, idx_dict, spatial_axis,
            velocity_model, damping_model,
            source_spatial_function, receiver_spatial_function,
            np.array([], dtype=int)
        )

    g1 = np.asarray(idx_dict["gouge_1"], dtype=int)
    g2 = np.asarray(idx_dict["gouge_2"], dtype=int)

    n1_old = g1.size
    n2_old = g2.size

    n1_new = max(1, int(np.rint(h1 / dx)))
    n2_new = max(1, int(np.rint(h2 / dx)))

    # Only act on shrink (your requirement)
    if n1_new >= n1_old and n2_new >= n2_old:
        return (
            assembly_dict, idx_dict, spatial_axis,
            velocity_model, damping_model,
            source_spatial_function, receiver_spatial_function,
            np.array([], dtype=int)
        )

    # Optionally snap thickness to exact grid multiple (recommended for
    # consistency)
    if snap_thickness_to_grid:
        sd[1] = n1_new * dx
        sd[3] = n2_new * dx
        assembly_dict["sample_dimensions"] = sd

    # Choose the indices to remove.
    remove_idx = []

    # gouge_1: remove at RIGHT end (near central block boundary)
    r1 = max(0, n1_old - n1_new)
    if r1 > 0:
        remove_idx.append(g1[-r1:])

    # gouge_2: remove at LEFT end (near central block boundary)
    r2 = max(0, n2_old - n2_new)
    if r2 > 0:
        remove_idx.append(g2[:r2])

    removed = np.unique(np.concatenate(remove_idx)).astype(int)
    removed.sort()

    if removed.size == 0:
        return (
            assembly_dict, idx_dict, spatial_axis,
            velocity_model, damping_model,
            source_spatial_function, receiver_spatial_function,
            removed
        )

    # Delete those indices from the arrays.
    n_new = n_old - removed.size
    x0 = spatial_axis[0]
    spatial_axis_new = x0 + np.arange(n_new) * dx

    velocity_new = np.delete(velocity_model, removed)
    damping_new = None if damping_model is None else np.delete(
        damping_model, removed)
    src_sp_new = np.delete(source_spatial_function, removed)
    rcv_sp_new = np.delete(receiver_spatial_function, removed)

    # Map the remaining indices to the shortened grid.
    # Create a mapping old_index -> new_index using a mask
    keep_mask = np.ones(n_old, dtype=bool)
    keep_mask[removed] = False
    old_to_new = -np.ones(n_old, dtype=int)
    old_to_new[keep_mask] = np.arange(keep_mask.sum(), dtype=int)

    idx_new: Dict[str, np.ndarray] = {}
    for k, arr in idx_dict.items():
        a = np.asarray(arr, dtype=int)
        # keep only indices not removed
        a = a[keep_mask[a]]
        # remap
        a = old_to_new[a]
        # clean
        a = a[a >= 0]
        idx_new[k] = a

    print("shrinking")
    return (
        assembly_dict,
        idx_new,
        spatial_axis_new,
        velocity_new,
        damping_new,
        src_sp_new,
        rcv_sp_new,
        removed
    )


def positive_geometry_value(value: float, name: str) -> float:
    result = float(value)
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return result


def stiffness_ramp_travel_time(
    thickness_cm: float,
    block_velocity_cm_us: float,
    gouge_velocity_cm_us: float,
) -> float:
    """Return one-way time through a groove with a linear ``c**2`` ramp.
    """

    thickness = float(thickness_cm)
    if not np.isfinite(thickness) or thickness < 0.0:
        raise ValueError("groove thickness must be finite and non-negative")
    block_velocity = positive_geometry_value(
        block_velocity_cm_us, "block_velocity_cm_us"
    )
    gouge_velocity = positive_geometry_value(
        gouge_velocity_cm_us, "gouge_velocity_cm_us"
    )
    return 2.0 * thickness / (block_velocity + gouge_velocity)


def dds_gouge_groove_travel_time(
    assembly_dict: Mapping[str, Any],
    gouge_velocity_1: float,
    gouge_velocity_2: float,
    *,
    wave_type: str | None = None,
) -> float:
    """One-way time through both gouges and all four groove ramps.

    Steel-only propagation is deliberately excluded: it is unchanged
    during
    the contrast search and therefore cancels from the constant-time
    constraint.
    """

    c1 = positive_geometry_value(gouge_velocity_1, "gouge_velocity_1")
    c2 = positive_geometry_value(gouge_velocity_2, "gouge_velocity_2")
    h1 = positive_geometry_value(
        assembly_dict["gouge_thickness_1"], "gouge_thickness_1"
    )
    h2 = positive_geometry_value(
        assembly_dict["gouge_thickness_2"], "gouge_thickness_2"
    )

    wt = wave_type or assembly_dict["wave_type"]
    side1 = assembly_dict["side1_params"]
    side2 = assembly_dict["side2_params"]
    central = assembly_dict["central_params"]

    vs1 = positive_geometry_value(side1["velocity" + wt], "side1 velocity")
    vs2 = positive_geometry_value(side2["velocity" + wt], "side2 velocity")
    vc = positive_geometry_value(central["velocity" + wt], "central velocity")

    return (
        h1 / c1
        + h2 / c2
        + stiffness_ramp_travel_time(side1["h_grooves"], vs1, c1)
        + stiffness_ramp_travel_time(central["h_grooves"], vc, c1)
        + stiffness_ramp_travel_time(central["h_grooves"], vc, c2)
        + stiffness_ramp_travel_time(side2["h_grooves"], vs2, c2)
    )
