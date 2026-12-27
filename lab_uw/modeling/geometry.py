"""Geometry updates for the one-dimensional model grid."""

from copy import deepcopy
from typing import (
    Any,
    Dict,
    Mapping,
)

import numpy as np

from .dds import DDS, REGIONS, region_lengths, solid_core_time_us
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
    assembly["steel_only_time_wave"] = solid_core_time_us(
        tuple(b.core_length_cm for b in solids),
        tuple(b.velocity(wave_type[-1].upper()) for b in solids),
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


def layer_dimensions(assembly, h1: float, h2: float) -> list[float]:
    """Project physical gap measurements onto the five saved lengths in cm."""
    if "physical_blocks" in assembly:
        left, middle, right = _solids(assembly)
        specimen = DDS(left, GougeLayer(h1), middle, GougeLayer(h2), right)
        return list(specimen.layer_thicknesses_cm)
    if "sample_dimensions" in assembly:
        a, _, b, _, c = assembly["sample_dimensions"]
    else:
        a = assembly["side1_params"]["z_pzt2grove"]
        b = assembly["central_params"]["z"]
        c = assembly["side2_params"]["z_pzt2grove"]
    return [a, h1, b, h2, c]


def _solids(assembly):
    return tuple(
        HomogeneousMedium.from_metadata(entry) for entry in assembly["physical_blocks"]
    )


def physical_dds(assembly: dict) -> DDS:
    """Recover measured geometry independently of snapped numerical lengths."""
    left, central, right = _solids(assembly)
    for role, solid in (("tx", left), ("rx", right)):
        sensor = (assembly.get("mounted_sensors") or {}).get(role)
        if sensor and "identifier" in sensor:
            solid.transducers[sensor["identifier"]] = deepcopy(sensor)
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


def sample_dds_fields(
    grid: Grid1D,
    assembly_dict: dict,
    *,
    embedding_mode: str,
    wave_type: str,
    pzt_layer_width: float,
) -> MaterialModel1D:
    """Sample nodal or diagnostic inputs on their prescribed numerical domain."""
    width = pzt_layer_width if embedding_mode == "legacy_stack" else 0.0
    key = "velocity" + wave_type
    names = ("side1", "central", "side2")
    blocks = [assembly_dict[name + "_params"] for name in names]
    for block in blocks:
        require_elastic_solid(block.get("nu"))
    dims = assembly_dict["sample_dimensions"]
    if "physical_blocks" in assembly_dict:
        left, middle, right = _solids(assembly_dict)
        specimen = DDS(left, GougeLayer(dims[1]), middle, GougeLayer(dims[3]), right)
        lengths = specimen.region_thicknesses_cm
    else:
        lengths = region_lengths(dims, *(b["h_grooves"] for b in blocks))
    grid._partition(REGIONS, lengths, embedding_mode, width)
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


def _ramp_inputs(assembly, wave, solids):
    if solids:
        return tuple(b.tooth_height_cm for b in solids), tuple(
            b.velocity(wave[-1].upper()) for b in solids
        )
    blocks = tuple(assembly[k + "_params"] for k in ("side1", "central", "side2"))
    return tuple(b["h_grooves"] for b in blocks), tuple(
        b["velocity" + wave] for b in blocks
    )


def _dds_groove_times(heights, steel, gouge, ramp_time):
    """Return the four interface contributions in traversal order."""
    left, central, right = heights
    vs1, vc, vs2 = steel
    c1, c2 = gouge
    return (
        ramp_time(left, vs1, c1),
        ramp_time(central, vc, c1),
        ramp_time(central, vc, c2),
        ramp_time(right, vs2, c2),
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
    solids = _solids(assembly_dict) if "physical_blocks" in assembly_dict else ()
    heights, speeds = _ramp_inputs(assembly_dict, wt, solids)
    left, inner_left, inner_right, right = _dds_groove_times(
        heights,
        speeds,
        (c1, c2),
        stiffness_ramp_travel_time,
    )
    return h1 / c1 + h2 / c2 + left + inner_left + inner_right + right


def compute_dds_travel_time(
    assembly_dict,
    v_gouge_1=None,
    v_gouge_2=None,
    wave_type=None,
):
    wave_type = wave_type or assembly_dict["wave_type"]
    solids = _solids(assembly_dict) if "physical_blocks" in assembly_dict else ()
    heights, speeds = _ramp_inputs(assembly_dict, wave_type, solids)
    if solids:
        lengths = tuple(b.core_length_cm for b in solids)
    else:
        # Historical timing inputs can omit the two gap measurements.
        dims = layer_dimensions(assembly_dict, 0.0, 0.0)
        lengths = region_lengths(dims, *heights)[::4]
    t_steel = solid_core_time_us(lengths, speeds)

    if v_gouge_1 is None or v_gouge_2 is None:
        return t_steel

    h1 = assembly_dict["gouge_thickness_1"]
    h2 = assembly_dict["gouge_thickness_2"]

    t_gouge = h1 / v_gouge_1 + h2 / v_gouge_2
    left, inner_left, inner_right, right = _dds_groove_times(
        heights,
        speeds,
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
    if "physical_blocks" in assembly_dict:
        side = _solids(assembly_dict)[0]
        z, v_side = side.length_cm, side.velocity(wave_type[-1].upper())
    else:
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
    assembly_dict_guessed["sample_dimensions"] = layer_dimensions(assembly_dict, h1, h2)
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
