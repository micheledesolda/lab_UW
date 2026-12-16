"""Shared preparation of the historical S calibration B-scan."""

from lab_uw.data_io.ultrasonic import UltrasonicDataHandler
from lab_uw.processing.windows import half_open_sample_slice

STEM = "s_70V_100nm"
BLOCK = "on_bench_STF2"


def prepare_s_repetitions(tsv, start_us, stop_us, *, upper_mhz):
    """Filter full repetitions before averaging or selecting the packet."""
    handler = UltrasonicDataHandler.read_tsv(tsv)
    repetitions = handler.bandpass(.1, upper_mhz, order=4).waveform_data
    metadata = handler.metadata
    time_us = metadata["time_ax_waveform"]
    selection = half_open_sample_slice(time_us, start_us, stop_us)
    return time_us, repetitions, selection, metadata
