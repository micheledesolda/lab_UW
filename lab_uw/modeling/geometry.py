"""Geometry updates for the one-dimensional model grid."""

from copy import deepcopy
from typing import (
    Any,
    Dict,
    Mapping,
    Optional,
    Tuple,
)

import numpy as np

from .dds import DDS, REGIONS, region_lengths
from .grid import Grid1D
from .materials import MaterialModel1D, require_elastic_solid
from .medium import GougeLayer, HomogeneousMedium


def _numerical_block(block, sensor, wave, embedding):
    """Project physical inputs onto the current FD and checkpoint fields."""
    require_elastic_solid(block.nu)
    values = dict(
        nu=block.nu,
        z=block.z_cm,
        h_grooves=block.tooth_height_cm,
        density_g_cm3=block.rho,
        velocity_p=block.c_p,
        velocity_s=block.c_s,
    )
    if sensor is not None:
        values["z_pzt2grove"] = block.bonding_to_tips_cm
        if embedding == "legacy_stack":
            constants = sensor["physical_constants"]
            if constants.get("nu") not in (None, 0):
                raise ValueError("Explicit PZT layers must be elastic")
            speed = constants.get("c" + wave)
            if speed is None or sensor["thickness_cm"] is None:
                raise ValueError(
                    f"Missing explicit PZT properties for {sensor['identifier']}"
                )
            values["pzt_layer_width"] = sensor["thickness_cm"]
            values["pzt_velocity" + wave] = speed
    return values


def solid_assembly(
    entries: list, sensors: list, wave_type: str, embedding: str
) -> dict:
    """Resolve the three solids before the experimental gaps are known."""
    velocity_key = "velocity" + wave_type
    solids = [HomogeneousMedium.from_metadata(entry) for entry in entries]
    if len({s.name for s in solids}) != 3:
        raise ValueError("DDS requires distinct physical blocks")
    if embedding == "legacy_stack" and any(
        sensors[0][key] != sensors[1][key]
        for key in ("thickness_cm", "physical_constants")
    ):
        raise ValueError("The explicit legacy stack requires matching PZT properties")
    side1, central, side2 = [
        _numerical_block(solid, sensor, wave_type, embedding)
        for solid, sensor in zip(solids, (sensors[0], None, sensors[1]), strict=True)
    ]
    assembly = {
        "side1_params": side1,
        "side2_params": side2,
        "central_params": central,
        "block_names": dict(
            zip(
                ("side_block_1", "central_block", "side_block_2"),
                (solid.name for solid in solids),
                strict=True,
            )
        ),
        "physical_blocks": [
            dict(
                name=e["name"],
                geometry=deepcopy(e["geometry"]),
                material=e["material"].copy(),
            )
            for e in entries
        ],
        "mounted_sensors": deepcopy(dict(zip(("tx", "rx"), sensors, strict=True))),
        "wave_type": wave_type,
        "transmitter_position": side1["z_pzt2grove"],
        "receiver_position": side2["z_pzt2grove"],
        "embedding_mode": embedding,
        velocity_key: side1[velocity_key],
    }
    assembly["steel_only_time_wave"] = sum(
        solids[i].core_travel_time_us(wave_type[-1].upper()) for i in (0, 2, 1)
    )
    return assembly


def _physical_layer(assembly, index):
    # Nodal arrays are numerical state. No implicit transport onto a physical axis.
    values = {}
    speed = "c" + assembly["wave_type"]
    for field, name in (("density", "rho"), ("velocity", speed), ("damping", "nu")):
        value = assembly.get(f"gouge_{field}_{index}")
        if np.isscalar(value):
            values[name] = value
    return GougeLayer(assembly[f"gouge_thickness_{index}"], **values)


def physical_dds(assembly: dict) -> DDS:
    """Recover measured geometry independently of snapped numerical lengths."""
    left, central, right = (
        HomogeneousMedium.from_metadata(entry) for entry in assembly["physical_blocks"]
    )
    return DDS(
        left,
        _physical_layer(assembly, 1),
        central,
        _physical_layer(assembly, 2),
        right,
    )


def block_density_from_metadata(metadata, region):
    """Read the required physical density of a DDS block in g/cm³."""
    density = metadata.get("density_g_cm3")
    if (
        isinstance(density, (bool, np.bool_))
        or not isinstance(density, (int, float, np.integer, np.floating))
        or not np.isfinite(density)
        or density <= 0.0
    ):
        raise ValueError(f"{region}: block metadata requires positive density_g_cm3")
    return float(density)


def _dds_densities(assembly_dict, side1_params, central_params, side2_params):
    density_enabled = bool(assembly_dict.get("density_model_enabled", False))
    if density_enabled:
        block_density = {
            "side1": block_density_from_metadata(side1_params, "side1"),
            "central": block_density_from_metadata(central_params, "central"),
            "side2": block_density_from_metadata(side2_params, "side2"),
        }
        gouge_density = (
            float(assembly_dict["gouge_density_1"]),
            float(assembly_dict["gouge_density_2"]),
        )
    else:
        # rho=1 reproduces the former density-normalised operator.
        block_density = {"side1": 1.0, "central": 1.0, "side2": 1.0}
        gouge_density = (1.0, 1.0)

    return block_density, gouge_density


def _pzt_density(assembly, embedding):
    """Use matched sensor densities only in an explicit variable-density stack."""
    if "mounted_sensors" not in assembly:
        return float(assembly.get("pzt_density", 1.0))
    if embedding == "effective_surface" or not assembly.get("density_model_enabled"):
        return 1.0
    rho = assembly["mounted_sensors"]["tx"]["physical_constants"].get("rho")
    if rho is None:
        raise ValueError("Explicit variable-density stack requires PZT rho in g/cm³")
    return float(rho)


def build_material_model(
    grid: Grid1D,
    assembly_dict: dict,
    *,
    geometry_type: str,
    embedding_mode: str,
    wave_type: str,
    pzt_layer_width: float,
) -> MaterialModel1D:
    """Decode existing numerical assemblies, including saved nodal profiles.

    Retire this input format with the grid evolution consumers in 4B.2.
    Partitioning and field assignment use the same kernels as physical media.
    """
    dims = assembly_dict["sample_dimensions"]
    width = pzt_layer_width if embedding_mode == "legacy_stack" else 0.0
    key = "velocity" + wave_type
    if geometry_type.lower() == "block":
        require_elastic_solid(assembly_dict.get("nu"))
        grid._partition(("block",), dims, embedding_mode, width)
        solid = (assembly_dict[key], float(assembly_dict.get("density", 1.0)))
        pzt = (
            (assembly_dict["pzt_" + key], float(assembly_dict.get("pzt_density", 1.0)))
            if width
            else None
        )
        return MaterialModel1D._block(grid, solid, pzt)
    if geometry_type.lower() != "dds":
        raise ValueError(f"Unknown geometry_type: {geometry_type}.")
    names = ("side1", "central", "side2")
    blocks = [assembly_dict[name + "_params"] for name in names]
    for block in blocks:
        require_elastic_solid(block.get("nu"))
    heights = [block["h_grooves"] for block in blocks]
    grid._partition(REGIONS, region_lengths(dims, *heights), embedding_mode, width)
    densities, rho = _dds_densities(assembly_dict, *blocks)
    solids = tuple(
        (block[key], densities[name]) for name, block in zip(names, blocks, strict=True)
    )
    gaps = tuple(
        (
            assembly_dict[f"gouge_velocity_{i}"],
            rho[i - 1],
            assembly_dict[f"gouge_damping_{i}"],
        )
        for i in (1, 2)
    )
    pzt = None
    if width:
        pzt = (blocks[0]["pzt_" + key], _pzt_density(assembly_dict, embedding_mode))
    return MaterialModel1D._dds(grid, solids, gaps, pzt)


def _contraction_indices(
    assembly_dict, idx_dict, spatial_axis, dx, snap_thickness_to_grid
):
    # [side1, gouge1, central, gouge2, side2]
    sd = list(assembly_dict["sample_dimensions"])
    h1 = float(sd[1])
    h2 = float(sd[3])

    requested_length = float(np.sum(sd))
    if assembly_dict.get("embedding_mode", "legacy_stack") == "legacy_stack":
        side = assembly_dict["side1_params"]
        requested_length += 2.0 * float(side["pzt_layer_width"])
    current_length = float(spatial_axis[-1] - spatial_axis[0])
    if np.isclose(requested_length, current_length, rtol=0.0, atol=0.51 * dx):
        return np.array([], dtype=int)

    g1 = np.asarray(idx_dict["gouge_1"], dtype=int)
    g2 = np.asarray(idx_dict["gouge_2"], dtype=int)

    n1_old = g1.size
    n2_old = g2.size

    n1_new = max(1, int(np.rint(h1 / dx)))
    n2_new = max(1, int(np.rint(h2 / dx)))

    # Only act on shrink (your requirement)
    if n1_new >= n1_old and n2_new >= n2_old:
        return np.array([], dtype=int)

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

    return removed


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
    Dict[str, np.ndarray],  # updated idx_dict
    np.ndarray,  # new spatial_axis
    np.ndarray,  # new velocity_model
    Optional[np.ndarray],  # new damping_model
    np.ndarray,  # new source_spatial_function
    np.ndarray,  # new receiver_spatial_function
    np.ndarray,  # removed_indices (old-grid indices removed)
]:
    """Delete nodes at the central faces while preserving dx and the clock.

    Return the removed indices for density updates. Refresh the forward
    state before proceeding with the next inversion step.
    """
    if "gouge_1" not in idx_dict or "gouge_2" not in idx_dict:
        raise ValueError("idx_dict must contain 'gouge_1' and 'gouge_2' keys.")

    n_old = spatial_axis.size
    if velocity_model.size != n_old:
        raise ValueError("velocity_model length must match spatial_axis length.")
    if damping_model is not None and damping_model.size != n_old:
        raise ValueError("damping_model length must match spatial_axis length.")
    if source_spatial_function.size != n_old:
        raise ValueError(
            "source_spatial_function length must match spatial_axis length."
        )
    if receiver_spatial_function.size != n_old:
        raise ValueError(
            "receiver_spatial_function length must match spatial_axis length."
        )

    removed = _contraction_indices(
        assembly_dict, idx_dict, spatial_axis, dx, snap_thickness_to_grid
    )
    if removed.size == 0:
        return (
            assembly_dict,
            idx_dict,
            spatial_axis,
            velocity_model,
            damping_model,
            source_spatial_function,
            receiver_spatial_function,
            removed,
        )

    # Delete those indices from the arrays.
    n_new = n_old - removed.size
    x0 = spatial_axis[0]
    spatial_axis_new = x0 + np.arange(n_new) * dx

    velocity_new = np.delete(velocity_model, removed)
    damping_new = None if damping_model is None else np.delete(damping_model, removed)
    src_sp_new = np.delete(source_spatial_function, removed)
    rcv_sp_new = np.delete(receiver_spatial_function, removed)

    idx_new = _retained_indices(idx_dict, n_old, removed)
    return (
        assembly_dict,
        idx_new,
        spatial_axis_new,
        velocity_new,
        damping_new,
        src_sp_new,
        rcv_sp_new,
        removed,
    )


def positive_geometry_value(value: float, name: str) -> float:
    result = float(value)
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return result


def _stiffness_ramp_time(thickness, block_velocity, gouge_velocity):
    return 2.0 * thickness / (block_velocity + gouge_velocity)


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
    return _stiffness_ramp_time(thickness, block_velocity, gouge_velocity)


def _dds_groove_times(side1, central, side2, steel, gouge, ramp_time):
    """Return the four interface contributions in traversal order."""
    vs1, vc, vs2 = steel
    c1, c2 = gouge
    return (
        ramp_time(side1["h_grooves"], vs1, c1),
        ramp_time(central["h_grooves"], vc, c1),
        ramp_time(central["h_grooves"], vc, c2),
        ramp_time(side2["h_grooves"], vs2, c2),
    )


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

    left, inner_left, inner_right, right = _dds_groove_times(
        side1, central, side2, (vs1, vc, vs2), (c1, c2),
        stiffness_ramp_travel_time,
    )
    return h1 / c1 + h2 / c2 + left + inner_left + inner_right + right


def compute_dds_travel_time(
    assembly_dict,
    v_gouge_1=None,
    v_gouge_2=None,
    wave_type=None,
):
    side1 = assembly_dict["side1_params"]
    side2 = assembly_dict["side2_params"]
    cent = assembly_dict["central_params"]
    wave_type = wave_type or assembly_dict["wave_type"]

    v_s1 = side1["velocity" + wave_type]
    v_s2 = side2["velocity" + wave_type]
    v_sc = cent["velocity" + wave_type]

    if "physical_blocks" in assembly_dict and wave_type == assembly_dict["wave_type"]:
        t_steel = assembly_dict["steel_only_time_wave"]
    else:
        t_steel = (
            (side1["z_pzt2grove"] - side1["h_grooves"]) / v_s1
            + (side2["z_pzt2grove"] - side2["h_grooves"]) / v_s2
            + (cent["z"] - 2 * cent["h_grooves"]) / v_sc
        )

    if v_gouge_1 is None or v_gouge_2 is None:
        return t_steel

    h1 = assembly_dict["gouge_thickness_1"]
    h2 = assembly_dict["gouge_thickness_2"]

    t_gouge = h1 / v_gouge_1 + h2 / v_gouge_2
    left, inner_left, inner_right, right = _dds_groove_times(
        side1,
        cent,
        side2,
        (v_s1, v_sc, v_s2),
        (v_gouge_1, v_gouge_2),
        _stiffness_ramp_time,
    )
    t_grooves = left + inner_left + inner_right + right
    return t_steel + t_gouge + t_grooves + 0


def _dds_assembly_velocities(assembly_dict):
    wt = assembly_dict["wave_type"]
    velocities = [
        assembly_dict["gouge_velocity_1"],
        assembly_dict["gouge_velocity_2"],
        assembly_dict["side1_params"]["velocity" + wt],
        assembly_dict["side2_params"]["velocity" + wt],
        assembly_dict["central_params"]["velocity" + wt],
    ]
    if assembly_dict.get("embedding_mode", "legacy_stack") == "legacy_stack":
        velocities.extend([
            assembly_dict["side1_params"]["pzt_velocity" + wt],
        ])
    return velocities


def extended_dds_velocity_limits(
    params: Dict[str, Any],
    assembly_dict: Dict[str, Any],
) -> tuple[float, float]:
    """Return grid-design limits that contain the actual model."""

    velocities = _dds_assembly_velocities(assembly_dict)
    model_minimum, model_maximum = min(velocities), max(velocities)
    configured_minimum = params.get("min_velocity2simulate")
    configured_maximum = params.get("max_velocity2simulate")

    minimum = model_minimum
    if configured_minimum is not None and float(configured_minimum) > 0.0:
        minimum = min(float(configured_minimum), model_minimum)

    maximum = model_maximum
    if configured_maximum is not None and float(configured_maximum) > 0.0:
        maximum = max(float(configured_maximum), model_maximum)
    return minimum, maximum


def legacy_dds_velocity_limits(
    assembly, configured_minimum, configured_maximum, *, cast_configured=True,
):
    """Prefer configured limits, using model extrema for falsey values.

    The homogeneous worker passes configured values through.
    Its winning rerun converts the configured limits to float.
    """
    velocities = (
        _dds_assembly_velocities(assembly)
        if not configured_minimum or not configured_maximum else ()
    )
    minimum = configured_minimum or min(velocities)
    maximum = configured_maximum or max(velocities)
    if cast_configured and configured_minimum:
        minimum = float(minimum)
    if cast_configured and configured_maximum:
        maximum = float(maximum)
    return minimum, maximum


def predict_event_windows(assembly_dict, v_gouge_list, wave_type="_p"):
    """Predict DDS arrivals (µs) for the supplied velocities (cm/µs)."""
    vg = np.asarray(v_gouge_list, dtype=float)
    vg = vg[np.isfinite(vg) & (vg > 0)]
    if vg.size == 0:
        raise ValueError(
            "v_gouge_list must contain positive finite velocities (cm/us)."
        )

    vg_min, vg_max = float(vg.min()), float(vg.max())

    h1 = float(assembly_dict["gouge_thickness_1"])
    h2 = float(assembly_dict["gouge_thickness_2"])

    # direct arrival bounds (using corrected travel time)
    t_direct_min = compute_dds_travel_time(
        assembly_dict, vg_max, vg_max, wave_type,
    )
    t_direct_max = compute_dds_travel_time(
        assembly_dict, vg_min, vg_min, wave_type,
    )

    # First gouge internal multiple: direct + (h1 + h2) / vg.
    # earliest multiple occurs with fastest vg; latest with slowest vg
    t_rt_min = t_direct_min + (h1 + h2) / vg_max
    t_rt_max = t_direct_max + (h1 + h2) / vg_min

    # side-block round trip scale (additive relative to direct):
    # Round trip to the first groove interface on one side.
    side1 = assembly_dict["side1_params"]
    z = float(side1["z_pzt2grove"])
    v_side = float(side1["velocity" + wave_type])
    t_side_rt = t_direct_min + 2.0 * z / v_side

    windows = {
        "direct": (t_direct_min, t_direct_max),
        "gouge_RT1": (t_rt_min, t_rt_max),
        "side_block_RT": (t_side_rt, t_side_rt),
    }
    return windows


def with_dds_gouge_thicknesses(
    assembly_dict: Dict[str, Any],
    gouge_thickness_1_cm: float,
    gouge_thickness_2_cm: float,
) -> Dict[str, Any]:
    """Copy an assembly and keep its DDS geometry fields consistent."""

    h1 = float(gouge_thickness_1_cm)
    h2 = float(gouge_thickness_2_cm)
    if not np.isfinite(h1) or not np.isfinite(h2) or h1 <= 0.0 or h2 <= 0.0:
        raise ValueError("gouge thicknesses must be positive and finite")

    assembly_dict_guessed = assembly_dict.copy()
    sample_dimensions = list(assembly_dict["sample_dimensions"])
    if len(sample_dimensions) != 5:
        raise ValueError("DDS sample_dimensions must contain five entries")

    assembly_dict_guessed["gouge_thickness_1"] = h1
    assembly_dict_guessed["gouge_thickness_2"] = h2
    if "physical_blocks" in assembly_dict:
        updated = physical_dds(assembly_dict).with_gouge_thicknesses(h1, h2)
        sample_dimensions = list(updated.layer_thicknesses_cm)
    else:
        sample_dimensions[1] = h1
        sample_dimensions[3] = h2
    assembly_dict_guessed["sample_dimensions"] = sample_dimensions
    return assembly_dict_guessed


def with_common_gouge_density(
    assembly_dict: Dict[str, Any],
    params: Dict[str, Any],
    gouge_density: float,
) -> Dict[str, Any]:
    """Return a copy with a physical density profile enabled.

    The supplied configuration uses g/cm³. The displacement equation
    depends on impedance ratios, so a common density unit is sufficient.
    """
    rho_g = float(gouge_density)
    if not np.isfinite(rho_g) or rho_g <= 0.0:
        raise ValueError("gouge density must be finite and positive")
    for region in ("side1", "central", "side2"):
        block_density_from_metadata(assembly_dict.get(f"{region}_params", {}), region)
    candidate = deepcopy(assembly_dict)
    candidate.update(
        {
            # Grid design resolves this convention before the forward.
            "embedding_mode": params.get(
                "embedding_mode",
                candidate.get("embedding_mode", "legacy_stack"),
            ),
            "density_model_enabled": True,
            "gouge_density_1": rho_g,
            "gouge_density_2": rho_g,
        }
    )
    return candidate


def _retained_indices(idx_dict, n_old, removed):
    """Map each surviving node onto its index in the contracted axis."""
    keep = np.ones(n_old, dtype=bool)
    keep[removed] = False
    indices = np.cumsum(keep) - 1
    retained = {}
    for key, values in idx_dict.items():
        array = np.asarray(values, dtype=int)
        retained[key] = indices[array[keep[array]]]
    return retained
