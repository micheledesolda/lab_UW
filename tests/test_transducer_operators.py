"""Experimental connections, independent mount state and source semantics."""

import json
from pathlib import Path

import numpy as np
import pytest

from lab_uw.data_io.block_metadata import BlockMetadataHandler
from lab_uw.data_io.ultrasonic import UltrasonicDataHandler
from lab_uw.instrumentation import Pulse
from lab_uw.modeling.medium import HomogeneousMedium
from lab_uw.modeling.receiver import Receiver
from lab_uw.modeling.source import Source


def test_installed_pair_and_rejected_connection():
    path = Path(__file__).parents[1] / "configs/modeling/blocks.json"
    catalog = BlockMetadataHandler.open(path)
    block = HomogeneousMedium.from_metadata(catalog["steel_reference_Q80"])
    source = Source(block.transducers["reference_S_z-"], devices=catalog.devices)
    receiver = Receiver(block.transducers["reference_S_z+"], devices=catalog.devices)
    assert block.length_cm == 5
    assert "_devices" not in block.transducers["reference_S_z-"]
    assert source._devices is receiver._devices
    with pytest.raises(ValueError, match="instrument"):
        source.connect("acquisition_electronics")
    assert source.transducer["face"] == "z-"
    assert receiver.transducer["face"] == "z+"
    source.transducer["bonding"]["measured_thickness_cm"] = 0.001
    assert receiver.transducer["bonding"]["measured_thickness_cm"] is None
    original = block.transducers["reference_S_z-"]
    assert original["bonding"]["measured_thickness_cm"] is None
    source.connect("Mistras")
    with pytest.raises(ValueError, match="cable"):
        source.connect("Mistras", cable="cable_01")
    assert (source.device, source.cable) == ("Mistras", None)
    with pytest.raises(ValueError, match="instrument"):
        receiver.connect("pcb")


def test_catalog_cable_identity(tmp_path):
    root = Path(__file__).parents[1] / "configs/modeling"
    for name in ("blocks.json", "materials.json"):
        (tmp_path / name).write_bytes((root / name).read_bytes())
    doc = json.loads((root / "instruments.json").read_text())
    doc["devices"]["tx"] = {"kind": "generator"}
    doc["devices"]["fixture"] = {"kind": "cable"}
    (tmp_path / "instruments.json").write_text(json.dumps(doc))
    catalog = BlockMetadataHandler.open(tmp_path / "blocks.json")
    block = HomogeneousMedium.from_metadata(catalog["MDS_side1"])
    receiver = Receiver(block.transducers["MDS_side1_P"], devices=catalog.devices)
    with pytest.raises(ValueError, match="instrument"):
        receiver.connect("tx")
    receiver.connect("Mistras", cable="fixture")
    assert receiver.cable == "fixture"


def test_excitation_is_distinct_from_effective_samples():
    source = Source()
    source.excitation = Pulse(voltage_V=-70, plateau_s=100e-9)
    trace = UltrasonicDataHandler(
        np.array([0.0, 1.0, 0.0]), {"time_ax_waveform": np.arange(3.0)}
    )
    with pytest.raises(ValueError, match="reference"):
        source.excitation = trace
    assert source.excitation.voltage_V == -70
    trace.metadata["voltage_reference"] = "terminals"
    source.excitation = trace
    source.set_effective_stf(trace, amplitude=2.0)
    source.interpolate_time_function(1.0, np.arange(3.0))
    np.testing.assert_array_equal(source.time_function, [0.0, 2.0, 0.0])
    assert source.excitation.metadata["voltage_reference"] == "terminals"
