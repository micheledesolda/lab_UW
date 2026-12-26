"""Contracts for unmeshed physical media and permanently mounted PZT sensors."""

import hashlib
import json
import pickle
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from lab_uw.data_io.block_metadata import BlockMetadataHandler
from lab_uw.modeling.dds import DDS
from lab_uw.modeling.geometry import (
    _numerical_block,
    sample_dds_fields,
    solid_assembly,
)
from lab_uw.modeling.grid import Grid1D
from lab_uw.modeling.materials import MaterialModel1D
from lab_uw.modeling.medium import GougeLayer, HomogeneousMedium, Medium
from lab_uw.validation.reference.forward import (
    ReferenceForwardConfig,
    ReferenceGeometry,
    _domain_and_positions,
    _reference_material,
    load_reference_geometry,
)

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "configs/modeling/blocks.json"


@pytest.fixture
def blocks():
    return BlockMetadataHandler.open(CATALOG)


def test_reference_block_without_grid_or_transverse_dimensions(blocks):
    with patch.object(Grid1D, "__init__", side_effect=AssertionError):
        steel = HomogeneousMedium.from_metadata(blocks["steel_reference_Q80"])
        assert isinstance(steel, Medium)
        assert steel.x_cm is None and steel.y_cm is None
        assert steel.length_cm == steel.core_length_cm == 5
        assert steel.regions_cm == (("core", 0.0, 5.0),)
        assert steel.core_travel_time_us("S") == pytest.approx(5 / 0.3143)
        assert steel.modulus("S") * 1e11 == pytest.approx(7850 * 3143**2)
        assert steel.impedance("P") * 1e7 == pytest.approx(7850 * 5900)
        with pytest.raises(ValueError, match="nu"):
            _ = steel.dynamic_viscosity
    reference = load_reference_geometry(CATALOG, block_id=steel.name, wave_type="s")
    assert reference.steel_velocity_cm_per_us == steel.c_s


def test_catalog_provenance_and_independent_mounts(blocks):
    ids = set()
    for name in ("MDS_side1", "MDS_side2"):
        p = blocks.mounted_sensor(name, "P")
        s = blocks.mounted_sensor(name, "S")
        assert p["width_cm"] == s["width_cm"] == 0.5
        assert (p["length_cm"], p["thickness_cm"]) == (0.7, 0.05)
        assert (s["length_cm"], s["thickness_cm"]) == (0.5, 0.025)
        assert s["material"] == "PIC255"
        assert p["physical_constants"] == {"c_s": 0.208, "c_p": 0.425}
        assert s["physical_constants"] == {"c_s": None, "c_p": None}
        for sensor in (p, s):
            assert sensor["orientation"] is sensor["position_cm"] is None
            assert sensor["bonding"]["measured_thickness_cm"] is None
            ids.add(sensor["identifier"])
        p["physical_constants"]["c_s"] = 1.0
        assert blocks.mounted_sensor(name, "P")["physical_constants"]["c_s"] == 0.208
    assert len(ids) == 4
    assert blocks["central_block_titanium"]["transducers"] == {}
    for block in json.loads(CATALOG.read_text())["blocks"].values():
        origin = block["provenance"]
        assert origin["entry"] in json.loads((ROOT / origin["source"]).read_text())
        assert (
            hashlib.sha256((ROOT / origin["source"]).read_bytes()).hexdigest()
            == origin["sha256"]
        )


def test_asymmetric_assembly_and_four_transitions(blocks):
    left, center, right = [
        HomogeneousMedium.from_metadata(blocks[name])
        for name in ("MDS_side1", "central_block_titanium", "MDS_side2")
    ]
    right = replace(right, bonding_to_tips_cm=1.35, tooth_height_cm=0.03)
    with patch.object(Grid1D, "__init__", side_effect=AssertionError):
        medium = DDS(left, GougeLayer(0.07), center, GougeLayer(0.08), right)
        regions = medium.regions_cm
    assert len(regions) == 9
    assert [r[0] for r in regions[1::2]] == [
        "groove_sb1",
        "groove_cb1",
        "groove_cb2",
        "groove_sb2",
    ]
    np.testing.assert_allclose(
        np.diff(medium.region_boundaries_cm),
        [1.565, 0.05, 0.07, 0.05, 2.9, 0.05, 0.08, 0.03, 1.32],
    )
    assert medium.core_travel_time_us("P") == pytest.approx(
        (1.565 + 1.32) / 0.5751 + 2.9 / 0.61
    )
    assert not hasattr(medium, "modulus")
    with pytest.raises(ValueError):
        replace(medium, central=left)
    changed = medium.with_gouge_thicknesses(0.05, 0.1)
    assert changed.length_cm == pytest.approx(medium.length_cm)
    assert medium.gouge1.length_cm == 0.07
    assert changed.gouge1.length_cm == 0.05


def test_material_profiles_cannot_mutate_an_accepted_layer():
    empty = GougeLayer(0.1)
    speed = np.array([0.12, 0.15])
    layer = empty.with_properties(
        normalized_position=[0, 1], rho=2, c_s=speed, nu=0.0002
    )
    speed[0] = 10.0
    assert empty.c_s is None
    assert layer.dynamic_viscosity * 1e5 == 40.0
    np.testing.assert_allclose(layer.modulus("S"), [0.0288, 0.045])
    for saved in (layer, pickle.loads(pickle.dumps(layer))):
        assert saved.c_s[0] == 0.12
        with pytest.raises(ValueError):
            saved.c_s.setflags(write=True)
        with pytest.raises(FrozenInstanceError):
            saved.rho = 1.0
    with pytest.raises(ValueError, match="coordinates"):
        layer.with_properties(normalized_position=[0.1, 0.9])
    with pytest.raises(ValueError, match="positions"):
        empty.with_properties(c_p=speed)
    with pytest.raises(ValueError):
        empty.velocity("S")


@pytest.mark.parametrize("boundary", ["free", "legacy_fixed"])
def test_synthetic_binary_exact_endpoint_without_backing(boundary):
    """1/16 cm is a synthetic numerical probe, never a mounted thickness."""
    geometry = ReferenceGeometry("test", "p", 0.5, 0.5, 0.0625, 0.425)
    config = ReferenceForwardConfig(
        embedding_mode="full_area_pzt_stack", boundary_condition=boundary
    )
    span, tx, rx = _domain_and_positions(geometry, config)
    assert (span, tx, rx) == (0.625, 0.0625, 0.5625)
    grid = Grid1D(grid_len=span, intervals=4)
    grid.spatial_axis = np.array([0.0, tx, 0.25, rx, span])
    speeds = _reference_material(grid, geometry, config).velocity_array
    np.testing.assert_array_equal(speeds, [0.425, 0.5, 0.5, 0.425, 0.425])


def test_catalog_rejects_repeated_mounts_and_ambiguous_units(tmp_path):
    doc = json.loads(CATALOG.read_text())
    sensors = doc["blocks"]["MDS_side1"]["transducers"]
    p, s = sensors.values()
    for filename in ("materials.json", "instruments.json"):
        (tmp_path / filename).write_bytes(CATALOG.with_name(filename).read_bytes())
    path = tmp_path / "blocks.json"
    s["bonding"]["mounting_id"] = p["bonding"]["mounting_id"]
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="Duplicate"):
        BlockMetadataHandler.open(path)
    doc["units"]["length"] = "mm"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="units"):
        BlockMetadataHandler.open(path)


def test_elastic_projection_preserves_unknown_and_rejects_nonzero_nu(blocks):
    solid = HomogeneousMedium.from_metadata(blocks["central_block_titanium"])
    for nu in (None, 0.0):
        params = _numerical_block(
            replace(solid, nu=nu), None, "_s", "effective_surface"
        )
        assert params["nu"] == nu
    with pytest.raises(ValueError, match="elastic blocks"):
        _numerical_block(replace(solid, nu=0.0002), None, "_p", "legacy_stack")


def test_reference_rejects_nonzero_solid_viscosity(tmp_path):
    doc = json.loads(CATALOG.read_text())

    for filename in ("materials.json", "instruments.json"):
        (tmp_path / filename).write_bytes(CATALOG.with_name(filename).read_bytes())
    path = tmp_path / "blocks.json"
    path.write_text(json.dumps(doc))
    materials = tmp_path / "materials.json"
    values = json.loads(materials.read_text())
    values["materials"]["steel_reference"]["properties"]["nu"] = 0.0002
    materials.write_text(json.dumps(values))
    with pytest.raises(ValueError, match="solid nu"):
        load_reference_geometry(path, block_id="steel_reference_Q80", wave_type="s")


def _boundary_nodes(edges):
    """Sample each interface and the closest representable point on either side."""
    return np.unique(
        np.r_[edges, np.nextafter(edges[1:], -np.inf), np.nextafter(edges[:-1], np.inf)]
    )


@pytest.mark.parametrize("wave,width,speed", [("p", 0.05, 0.425), ("s", 0.025, 0.19)])
def test_reference_and_single_block_interfaces(wave, width, speed):
    """Actual thicknesses, synthetic S speed and synthetic block and densities."""
    geometry = ReferenceGeometry("synthetic", wave, 0.5, 0.5, width, speed)
    edges = np.cumsum([0.0, width, 0.5, width])
    x = _boundary_nodes(edges)
    model = _single(x, width, speed)
    block = (x >= edges[1]) & (x < edges[2])
    expected = np.where(block, 0.5, speed)
    cfg = ReferenceForwardConfig(embedding_mode="full_area_pzt_stack")
    ref = _reference_material(model.grid, geometry, cfg)
    np.testing.assert_array_equal(ref.velocity_array, expected)
    np.testing.assert_array_equal(model.velocity_array, expected)
    np.testing.assert_array_equal(model.density_array, np.where(block, 7.85, 7.1))


def _stack_inputs(blocks, wave, density):
    """Synthetic PZT density and S speed independent of P constants."""
    entries = [
        blocks[name] for name in ("MDS_side1", "central_block_titanium", "MDS_side2")
    ]
    sensors = [blocks.mounted_sensor(entries[i]["name"], wave) for i in (0, 2)]
    for sensor in sensors:
        sensor["physical_constants"]["rho"] = density
        if wave == "S":
            sensor["physical_constants"]["c_s"] = 0.19
    return entries, sensors


def _single(x, width, speed):
    grid = Grid1D(grid_len=x[-1], intervals=len(x) - 1)
    grid.spatial_axis = x
    grid._partition(("block",), (0.5,), "legacy_stack", width)
    return MaterialModel1D._block(grid, (0.5, 7.85), (speed, 7.1) if width else None)


def _dds_fields(assembly, x, width):
    grid = Grid1D(grid_len=x[-1], intervals=len(x) - 1)
    grid.spatial_axis = x
    return sample_dds_fields(
        grid,
        embedding_mode=assembly["embedding_mode"],
        assembly_dict=dict(assembly, sample_dimensions=[1.615, 0.08, 3.0, 0.08, 1.615]),
        wave_type=assembly["wave_type"],
        pzt_layer_width=width,
    )


@pytest.mark.parametrize("wave,width,speed", [("P", 0.05, 0.425), ("S", 0.025, 0.19)])
@pytest.mark.parametrize("embedding", ["effective_surface", "legacy_stack"])
def test_dds_catalog_to_nodal_fields(blocks, wave, width, speed, embedding):
    entries, sensors = _stack_inputs(blocks, wave, 7.1)
    assembly = solid_assembly(entries, sensors, "_" + wave.lower(), embedding)
    assembly.update(
        density_model_enabled=True,
        gouge_density_1=1.9,
        gouge_density_2=2.0,
        gouge_velocity_1=0.12,
        gouge_velocity_2=0.14,
        gouge_damping_1=0.0002,
        gouge_damping_2=0.0003,
    )
    stack = embedding == "legacy_stack"
    projected = assembly["side1_params"].get("pzt_layer_width", 0.0)
    assert projected == (width if stack else 0.0)
    layers = [1.565, 0.05, 0.08, 0.05, 2.9, 0.05, 0.08, 0.05, 1.565]
    edges = np.cumsum([0.0, *([width, *layers, width] if stack else layers)])
    x = _boundary_nodes(edges)
    model = _dds_fields(assembly, x, projected)
    np.testing.assert_array_equal(model.grid.layer_starts, edges)
    for i, name in enumerate(model.grid.region_names):
        end = edges[i + 1]
        inside = (x >= edges[i]) & (
            (x <= end) if stack or end == edges[-1] else (x < end)
        )
        np.testing.assert_array_equal(model.idx_dict[name], np.flatnonzero(inside))
    if stack:
        pzt = (x < edges[1]) | (x >= edges[-2])
        np.testing.assert_array_equal(model.velocity_array[pzt], speed)
        np.testing.assert_array_equal(model.density_array[pzt], 7.1)
    else:
        np.testing.assert_array_equal(model.density_array[[0, -1]], 7.85)
    _check_dds_transitions(model, entries, wave)
    for name, i in (("side_block_1", 0), ("central_block", 1), ("side_block_2", 2)):
        material = entries[i]["material"]
        idx = model.idx_dict[name]
        assert model.velocity_array[idx[1]] == material["c_" + wave.lower()]
        assert model.density_array[idx[1]] == material["rho"]


def test_explicit_stack_requires_density_only_for_variable_density(blocks):
    entries, sensors = _stack_inputs(blocks, "P", None)
    assembly = solid_assembly(entries, sensors, "_p", "legacy_stack")
    assembly.update(
        gouge_velocity_1=0.14,
        gouge_velocity_2=0.14,
        gouge_damping_1=0.0,
        gouge_damping_2=0.0,
        gouge_density_1=2.0,
        gouge_density_2=2.0,
    )
    x = np.linspace(0, 6.49, 650)
    np.testing.assert_array_equal(_dds_fields(assembly, x, 0.05).density_array, 1.0)
    assembly["density_model_enabled"] = True
    with pytest.raises(ValueError, match="PZT rho"):
        _dds_fields(assembly, x, 0.05)


@pytest.mark.parametrize("wave,width,speed", [("P", 0.05, 0.425), ("S", 0.025, 0.19)])
def test_one_node_receiver_keeps_its_material(blocks, wave, width, speed):
    """Probe under-resolution with synthetic density and S velocity."""
    x = np.linspace(0, 0.5 + 2 * width, 6)
    single = _single(x, width, speed)
    entries, sensors = _stack_inputs(blocks, wave, 7.1)
    assembly = solid_assembly(entries, sensors, "_" + wave.lower(), "legacy_stack")
    assembly.update(
        density_model_enabled=True,
        gouge_density_1=1.9,
        gouge_density_2=2.0,
        gouge_velocity_1=0.12,
        gouge_velocity_2=0.14,
        gouge_damping_1=0.0002,
        gouge_damping_2=0.0003,
    )
    dds = _dds_fields(assembly, np.linspace(0, 6.39 + 2 * width, 90), width)
    for model in (single, dds):
        np.testing.assert_array_equal(model.idx_dict["pzt_2"], [len(model.x) - 1])
        np.testing.assert_array_equal(model.velocity_array[[0, -1]], speed)
        np.testing.assert_array_equal(model.density_array[[0, -1]], 7.1)


def _check_dds_transitions(model, entries, wave):
    # The outermost ramp samples agree with the adjoining solid and gap.
    for name, solid, gap, reverse in (
        ("groove_sb1", 0, 0, False),
        ("groove_cb1", 1, 0, True),
        ("groove_cb2", 1, 1, False),
        ("groove_sb2", 2, 1, True),
    ):
        idx = model.idx_dict[name]
        if reverse:
            idx = idx[::-1]
        material = entries[solid]["material"]
        c = material["c_" + wave.lower()]
        g = (0.12, 0.14)[gap]
        f = np.linspace(0, 1, idx.size)
        np.testing.assert_allclose(
            model.velocity_array[idx] ** 2, (1 - f) * c**2 + f * g**2
        )
        np.testing.assert_allclose(
            model.density_array[idx], (1 - f) * material["rho"] + f * (1.9, 2.0)[gap]
        )
        np.testing.assert_allclose(model.damping_array[idx], f * (0.0002, 0.0003)[gap])


def test_absent_pzt_does_not_claim_a_single_block_endpoint():
    model = _single(np.linspace(0, 0.5, 6), 0.0, 0.19)
    assert model.idx_dict["pzt_1"].size == model.idx_dict["pzt_2"].size == 0
    np.testing.assert_array_equal(model.velocity_array, 0.5)
    np.testing.assert_array_equal(model.density_array, 7.85)


def test_sensor_orientation_is_metadata_in_the_scalar_stack(blocks):
    entries, sensors = _stack_inputs(blocks, "P", 7.1)
    original = solid_assembly(entries, sensors, "_p", "legacy_stack")
    sensors[1]["orientation"] = [0, 0, -1]  # synthetic local direction
    changed = solid_assembly(entries, sensors, "_p", "legacy_stack")
    assert original["mounted_sensors"]["rx"]["orientation"] is None
    assert changed["mounted_sensors"]["rx"]["orientation"] == [0, 0, -1]
    assert changed["side2_params"] == original["side2_params"]
    sensors[1]["physical_constants"]["rho"] = 7.2
    with pytest.raises(ValueError, match="matching PZT"):
        solid_assembly(entries, sensors, "_p", "legacy_stack")


def test_rebuilt_numerical_fields_reject_nonelastic_solid(blocks):
    entries, sensors = _stack_inputs(blocks, "P", 7.1)
    assembly = solid_assembly(entries, sensors, "_p", "legacy_stack")
    assembly.update(
        gouge_velocity_1=0.14,
        gouge_velocity_2=0.14,
        gouge_damping_1=0.0,
        gouge_damping_2=0.0,
    )
    assembly["side2_params"]["nu"] = 0.0002
    with pytest.raises(ValueError, match="elastic blocks"):
        _dds_fields(assembly, np.linspace(0, 6.49, 650), 0.05)
