"""Assembly and surface-operator contracts for multimodal DDS."""

from copy import deepcopy

import numpy as np

from ..geometry import block_density_from_metadata, physical_dds
from .scattering import METALS


def candidate_assembly(assembly, row, mode, options):
    a = deepcopy(assembly)
    a["density_model_enabled"] = True
    for name, kind in [("side1", "steel"), ("central", "titanium"), ("side2", "steel")]:
        m = METALS[kind]
        block = a[name + "_params"]
        if not options.get("use_bank_metal_properties", False):
            for key, v in [("velocity_p", m["cp"] / 10), ("velocity_s", m["cs"] / 10)]:
                if key in block and not np.isclose(
                    float(block[key]), v, rtol=1e-9, atol=1e-12
                ):
                    raise ValueError(
                        f"{name}.{key} differs from the fixed bank metal; explicit use_bank_metal_properties is required"
                    )
        density = block_density_from_metadata(block, name)
        if not np.isclose(density, m["rho"], rtol=1e-12, atol=1e-12):
            raise ValueError(f"{name} density differs from the bank metal")
        block["velocity_p"] = m["cp"] / 10
        block["velocity_s"] = m["cs"] / 10
        if not np.isclose(float(block["h_grooves"]) * 10, 0.5, rtol=0, atol=1e-10):
            raise ValueError(
                "This bank contains 0.5 mm teeth only; acquisition groove heights must match"
            )
    key = "cp" if mode == 0 else "cs"
    for j in (1, 2):
        a[f"gouge_velocity_{j}"] = row[key] / 10
        a[f"gouge_damping_{j}"] = float(row.get("damping_cm2_us", 0.0))
        a[f"gouge_density_{j}"] = row["rho"]
    a["gouge_cp_cm_us"] = row["cp"] / 10
    a["gouge_cs_cm_us"] = row["cs"] / 10
    a["gouge_poisson"] = row["nu"]
    a["teeth_bank_material_index"] = row["index"]
    return a


def mechanical_geometry(assembly):
    dims = np.asarray(assembly["sample_dimensions"], float) * 10
    if dims.shape != (5,) or not np.all(np.isfinite(dims)) or np.any(dims <= 0):
        raise ValueError(
            "DDS sample_dimensions must be five positive mechanical lengths in cm"
        )
    for j, i in [(1, 1), (2, 3)]:
        if not np.isclose(
            dims[i],
            float(assembly[f"gouge_thickness_{j}"]) * 10,
            rtol=1e-10,
            atol=1e-10,
        ):
            raise ValueError("sample_dimensions and gouge thicknesses disagree")
    if "physical_blocks" in assembly:
        specimen = physical_dds(assembly)
        if not np.array_equal(dims, np.asarray(specimen.layer_thicknesses_cm) * 10):
            raise ValueError("Bank dimensions differ from physical DDS")
        lengths = np.asarray(specimen.region_thicknesses_cm[::2]) * 10
    else:
        lengths = dims - np.array([0.5, 0.0, 1.0, 0.0, 0.5])
    if np.any(lengths < 0):
        raise ValueError("Block thickness is smaller than its tooth zones")
    return lengths


def validate_operators(config, total_length_cm):
    c = {} if config is None else dict(config)
    requirements = {
        "source_position_cm": 0.0,
        "receiver_position_cm": total_length_cm,
        "source_extension_cm": 0.0,
        "receiver_extension_cm": 0.0,
    }
    for k, v in requirements.items():
        if not np.isclose(float(c.get(k, v)), v, rtol=0, atol=1e-12):
            raise ValueError(f"P2 bank surface operator requires {k}={v}")
    if (
        c.get("source_normalization", c.get("spatial_normalization", "integral"))
        != "integral"
    ):
        raise ValueError("Bank source convention requires integral normalization")
    if c.get("receiver_normalization", "sum") != "sum":
        raise ValueError("Bank receiver convention requires sum normalization")
    if c.get("spatial_boundary_mode", "truncate") != "truncate":
        raise ValueError(
            "Bank surface operators require spatial_boundary_mode=truncate"
        )
