# lab_uw/data_io/schema.py
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, Mapping

import numpy as np


@dataclass
class UWFrame:
    """
    Normalized ultrasonic frame used across the codebase.

    waveform_data: (n_waveforms, n_samples) float64
    metadata:
      number_of_samples        : int
      number_of_waveforms      : int
      sampling_rate            : float   # µs per sample
      time_ax_waveform         : np.ndarray[float]  # µs
      # Optional (present for TSV):
      acquisition_frequency    : float   # µs between waveforms
      time_ax_acquisition      : np.ndarray[float]  # µs
      channel_name             : str
      # Optional (present for HDF5):
      h5_group                 : str
    """

    waveform_data: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)

    def ensure_2d(self) -> "UWFrame":
        x = self.waveform_data
        if x.ndim == 1:
            self.waveform_data = x[None, :]
            self.metadata["number_of_waveforms"] = 1
        return self

    def record_filter(
        self, kind: str, lower: float | None, upper: float | None, order: int
    ) -> None:
        """Replace filter provenance including absent cutoff frequencies in MHz."""
        self.metadata["filter_type"] = kind
        for key, value in (
            ("filter_freqmin_mhz", lower),
            ("filter_freqmax_mhz", upper),
        ):
            if value is None:
                self.metadata.pop(key, None)
            else:
                self.metadata[key] = value
        self.metadata["filter_order"] = int(order)
        self.metadata["filter_zero_phase"] = True


@dataclass
class MultiChannelUWFrame:
    """Frames recorded in the same multichannel acquisition.

    Individual channel frames can contain different numbers of waveforms.
    """

    channels: Mapping[str, UWFrame]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.channels = dict(self.channels)
        if not self.channels:
            raise ValueError("A multichannel frame must contain at least one channel.")

    def __getitem__(self, channel_name: str) -> UWFrame:
        return self.channels[channel_name]

    def __iter__(self) -> Iterator[str]:
        return iter(self.channels)

    def __len__(self) -> int:
        return len(self.channels)


def inspection_metadata(
    data: np.ndarray, metadata: dict, acquisition_time_unit: str
) -> dict:
    """
    Check axes and copy metadata, converting acquisitions to seconds.
    """
    metadata = dict(metadata)
    time = np.asarray(metadata["time_ax_waveform"], dtype=float)
    if data.ndim != 2 or not data.size or time.shape != (data.shape[1],):
        raise ValueError(
            "Expected non-empty (waveforms, samples) data with matching trace times."
        )
    if not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError("Data must be finite and trace times strictly increasing.")
    dt_us = float(metadata["sampling_rate"])
    if (
        not np.isfinite(dt_us)
        or dt_us <= 0
        or not np.allclose(np.diff(time), dt_us, rtol=1e-5, atol=1e-10)
    ):
        raise ValueError(
            "Trace times must be uniformly sampled at metadata['sampling_rate'] us."
        )
    times = np.asarray(metadata["time_ax_acquisition"], dtype=float)
    if (
        times.shape != (data.shape[0],)
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError(
            "Acquisition times must match waveform rows and strictly increase."
        )
    unit = metadata.get("time_ax_acquisition_unit", acquisition_time_unit)
    scales = {"s": 1.0, "ms": 1e-3, "us": 1e-6}
    if unit not in scales:
        raise ValueError("Specify acquisition_time_unit as 's', 'ms', or 'us'.")
    metadata.update(
        number_of_samples=data.shape[1],
        number_of_waveforms=data.shape[0],
        time_ax_waveform=time,
        time_ax_acquisition=times * scales[unit],
        time_ax_acquisition_unit="s",
    )
    return metadata
