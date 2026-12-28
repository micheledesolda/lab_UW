"""Shared preparation of the 100 ns S calibration B-scan."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from lab_uw.data_io.block_metadata import BlockMetadata
from lab_uw.data_io.ultrasonic import UltrasonicData
from lab_uw.instrumentation import Pulse
from lab_uw.modeling.calibration import Calibration
from lab_uw.modeling.medium import HomogeneousMedium
from lab_uw.modeling.receiver import Receiver
from lab_uw.modeling.source import Source
from lab_uw.processing.parameters import FilterConfig
from lab_uw.processing.windows import half_open_sample_slice

STEM = "s_70V_100nm"
BLOCK = "on_bench_STF2"


def prepare_s_repetitions(tsv, start_us, stop_us, *, upper_mhz):
    """Filter full repetitions before averaging or selecting the packet."""
    handler = UltrasonicData.read_tsv(tsv)
    handler = handler.filtered(FilterConfig(0.1, upper_mhz, 4))
    repetitions = handler.waveform_data
    metadata = handler.metadata
    time_us = metadata["time_ax_waveform"]
    selection = half_open_sample_slice(time_us, start_us, stop_us)
    return time_us, repetitions, selection, metadata


def direct_counts(
    tsv: Path, clock: np.ndarray, profile: dict
) -> tuple[np.ndarray, np.ndarray]:
    """Read the exact 100 ns B-scan and filter before inclusive time selection."""
    digest = "c4ac995dffef741e1298df73e63191c7347717b6f10ef2461912ec266b27136b"
    if sha256(tsv.read_bytes()).hexdigest() != digest:
        raise ValueError("Expected the archived s_70V_100nm ch1 B-scan")
    data = UltrasonicData.read_tsv(tsv)
    if data.metadata["channel_name"] != "ch1" or not data.metadata["is_complete"]:
        raise ValueError("Expected complete ch1 repetitions")
    time = data.metadata["time_ax_waveform"]
    dt = data.sampling_interval_us
    props = profile["properties"]
    if not np.isclose(1e6 / dt, props["filter_sampling_hz"]):
        raise ValueError("ADC sampling differs from the analysis filter")
    indices = np.rint((clock - time[0]) / dt).astype(int)
    if not np.all(np.diff(indices) == 1) or not np.allclose(
        time[indices], clock, rtol=0, atol=1e-12
    ):
        raise ValueError("The simulation clock must match consecutive ADC samples")
    raw = data.waveform_data[:, indices].copy()
    low, high = np.asarray(props["band_hz"]) / 1e6
    data = data.filtered(FilterConfig(low, high, props["band_order"]))
    return raw, data.waveform_data[:, indices]


def steel_experiment(profile: dict) -> Calibration:
    """Resolve the installed Q80 S pair and assign its prescribed Mistras pulse."""
    root = Path(__file__).resolve().parents[3]
    catalog = BlockMetadata.open(root / "configs/modeling/blocks.json")
    steel = HomogeneousMedium.from_metadata(catalog["steel_reference_Q80"])
    source = Source(steel.transducers["reference_S_z-"], devices=catalog.devices)
    receiver = Receiver(steel.transducers["reference_S_z+"], devices=catalog.devices)
    source.connect("Mistras")
    receiver.connect("Mistras")
    source.excitation = Pulse(**profile["source"])
    return Calibration(steel, source, receiver)
