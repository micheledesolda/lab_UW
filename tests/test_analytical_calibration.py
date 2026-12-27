"""Reproduce the archived loaded S pair and check individual SI port invariants."""

import json
from pathlib import Path

import numpy as np
import pytest

from lab_uw.data_io.block_metadata import BlockMetadataHandler
from lab_uw.data_io.ultrasonic import UltrasonicDataHandler
from lab_uw.instrumentation import (
    Pulse,
    equations,
    internal_response_per_volt,
    profile_parameters,
)
from lab_uw.instrumentation.mobility import slab_mobility
from lab_uw.modeling.calibration import Calibration
from lab_uw.modeling.medium import HomogeneousMedium
from lab_uw.modeling.modeler import UltrasonicModeler
from lab_uw.modeling.receiver import Receiver
from lab_uw.modeling.source import Source

ROOT = Path(__file__).parents[1]
FIXTURES = ROOT / "tests/fixtures/instrumentation"


@pytest.fixture
def pair():
    catalog = BlockMetadataHandler.open(ROOT / "configs/modeling/blocks.json")
    steel = HomogeneousMedium.from_metadata(catalog["steel_reference_Q80"])
    source = Source(steel.transducers["reference_S_z-"], devices=catalog.devices)
    receiver = Receiver(steel.transducers["reference_S_z+"], devices=catalog.devices)
    profile = json.loads(
        (ROOT / "lab_uw/instrumentation/profiles/reference_Q80.json").read_text()
    )
    source.excitation = Pulse(**profile["source"])
    source.connect("Mistras")
    receiver.connect("Mistras")
    settings = json.loads(
        (ROOT / "configs/reference_validation/pzt_block_s.json").read_text()
    )
    settings.update(
        profile=profile,
        uniform_full_area=True,
        command_is_thevenin=True,
        common_tangent=True,
        analysis_filter=True,
    )
    return UltrasonicModeler(Calibration(steel, source, receiver), analytical=settings)


def test_loaded_voltage_and_external_gain(pair):
    profile = pair.analytical["profile"]
    with np.load(FIXTURES / "steel_mobility.npz") as data:
        cache = dict(data)
    bins = np.arange(0, len(cache["frequency_hz"]), 59)
    s = cache["laplace_sigma"] + 2j * np.pi * cache["frequency_hz"][bins]
    mobility = equations.mobility_matrix(
        cache["mobility_even"][bins], cache["mobility_odd"][bins]
    )
    state = internal_response_per_volt(s, mobility, profile_parameters(profile))
    actual, h = pair.analytical_spectrum(cache["frequency_hz"][bins], "finite_aperture")
    np.testing.assert_array_equal(actual[:, 0, 1], actual[:, 1, 0])
    assert np.linalg.norm(actual - mobility) < 2e-12 * np.linalg.norm(mobility)
    np.testing.assert_allclose(h, state["voltage_transfer"], rtol=3e-10, atol=1e-14)
    with np.load(FIXTURES / "waveforms.npz") as data:
        clock = data["trapezoid_time_s"] * 1e6
        expected = data["reference_Q80"][1]
    result = pair.forward_simulation(
        propagation="finite_aperture", method="analytical", simulation_time=clock
    )
    assert isinstance(result, UltrasonicDataHandler)
    np.testing.assert_array_equal(result.metadata["time_ax_waveform"], clock)
    assert result.metadata["observation_gain"] == 1
    assert profile["metadata"]["observation_gain_100ns"] > 1
    assert np.linalg.norm(
        result.waveform_data.ravel() - expected
    ) < 3e-11 * np.linalg.norm(expected)


def test_port_scale_invariance_and_mount_rejection(pair):
    experiment = pair.experiment
    config = experiment.shear_parameters(pair.analytical["profile"])
    props = config["properties"]
    s = 60000 + 2j * np.pi * np.array([3.5e6, 4.3e6, 5.2e6])
    ref = equations.Reference.natural(
        props,
        length_ratio=1.3,
        modulus_ratio=0.7,
        density_ratio=1.5,
        permittivity_ratio=2.1,
        voltage=17,
    )
    for port, role in (
        (experiment.source, "transmitter"),
        (experiment.receiver, "receiver"),
    ):
        original = port.compute_response(s, props, config[role])
        independent = port.compute_response(
            s, dict(props, steel_density=9000), config[role]
        )
        np.testing.assert_array_equal(original, independent)
        scaled = port.compute_response(s, props, config[role], reference=ref)
        for actual, expected in zip(scaled, original, strict=True):
            assert np.linalg.norm(actual - expected) < 3e-11 * np.linalg.norm(expected)
    experiment.receiver.transducer["face"] = "z-"
    with pytest.raises(ValueError, match="installation"):
        pair.analytical_spectrum(s.imag / (2 * np.pi), "plane_wave")


def test_dds_pair_selection_is_independent_of_geometry():
    from test_grid_adaptation import specimen

    bare = specimen()
    assert bare.source is None and bare.receiver is None
    selected = bare.select_transducers("MDS_side1_S", "MDS_side2_S")
    assert selected.layer_thicknesses_cm == bare.layer_thicknesses_cm
    assert selected.source.transducer["face"] == "z-"
    assert selected.receiver.transducer["face"] == "z-"
    with pytest.raises(ValueError, match="polarizations"):
        bare.select_transducers("MDS_side1_P", "MDS_side2_S")


def test_plane_slab_boundary_tractions_and_catalog_sensitivity(pair):
    from dataclasses import replace

    exp = pair.experiment
    props = exp.shear_parameters(pair.analytical["profile"])["properties"]
    s = 60000 + 2j * np.pi * np.array([0, 3.5e6, 4.3e6, 5.2e6])
    y = slab_mobility(s, props, "plane_wave")
    np.testing.assert_array_equal(y[:, 1, 0], y[:, 0, 1])
    # u = a exp(s z/c) + b exp(-s z/c), external forces (-stress,+stress)*A.
    z = 7850 * 3143 * 25e-6
    for value, matrix in zip(s, y, strict=True):
        e = np.exp(value * 0.05 / 3143)
        velocities = np.array([[1, 1], [e, 1 / e]])
        forces = z * np.array([[-1, 1], [e, -1 / e]])
        np.testing.assert_allclose(matrix @ forces, velocities, atol=2e-12)
    with pytest.raises(ValueError, match="Laplace"):
        slab_mobility(np.array([0j]), props, "plane_wave")
    exp.medium = replace(exp.medium, rho=exp.medium.rho * 1.1)
    changed, _ = pair.analytical_spectrum(s.imag / (2 * np.pi), "plane_wave")
    np.testing.assert_allclose(changed, y / 1.1, rtol=1e-12)


def test_catalog_ceramic_controls_both_ports(pair):
    exp = pair.experiment
    profile = pair.analytical["profile"]
    before = exp.shear_parameters(profile)["properties"]
    for port in (exp.source, exp.receiver):
        sensor = exp.medium.transducers[port.transducer["identifier"]]
        for record in (sensor, port.transducer):
            record["ceramic"]["properties"]["relative_permittivity"] *= 1.1
    after = exp.shear_parameters(profile)["properties"]
    assert after["pzt_ce"] == pytest.approx(1.1 * before["pzt_ce"])
