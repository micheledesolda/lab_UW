"""Ultrasonic acquisitions, channel samples and their complex spectra."""

from __future__ import annotations

import logging
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from functools import partial
from hashlib import sha256
from pathlib import Path
from typing import Optional, Union

import numpy as np

from lab_uw.data_io import schema
from lab_uw.data_io.channels import MultiChannelUltrasonicData
from lab_uw.data_io.readers.hdf5_reader import read_hdf5, read_stf_hdf5
from lab_uw.data_io.readers.tsv_reader import (
    index_tsv,
    read_tsv,
    read_tsv_rows,
    tsv_metadata,
)
from lab_uw.data_io.schema import MultiChannelUWFrame, UWFrame, inspection_metadata
from lab_uw.data_io.writers.hdf5_writer import write_hdf5, write_stf_hdf5
from lab_uw.processing import _memmap, filters, spectra
from lab_uw.processing.filters import apply_zero_phase_butterworth, zero_phase_gain
from lab_uw.processing.parameters import (
    FilterConfig,
    RecordSelection,
    SpectrumConfig,
)
from lab_uw.processing.spectra import _validate_time_axis, real_spectrum
from lab_uw.processing.windows import trace_window_slice

logger = logging.getLogger(__name__)


class UltrasonicData:
    """Ultrasonic samples, acquisition axes and scoped complex Fourier bins."""

    _limits: RecordSelection
    _resources: ExitStack
    _record_ids: np.ndarray

    def __init__(
        self, waveform_data: np.ndarray | None = None, metadata: dict | None = None
    ):
        samples = np.array([]) if waveform_data is None else waveform_data
        self.frame = UWFrame(samples, {} if metadata is None else metadata).ensure_2d()
        self._read_rows = None

    @property
    def name(self) -> str:
        """Return the recorded channel label."""
        return self.metadata.get("channel_name", "channel")

    def select_channels(self, requested: set[str] | None) -> list[UltrasonicData]:
        """Check the requested label for a single-channel acquisition."""
        if requested is not None and self.name.strip().lower() not in requested:
            raise ValueError(f"No requested channel among {[self.name]}")
        return [self]

    @contextmanager
    def select_waveforms(
        self,
        records: RecordSelection,
    ) -> Generator[UltrasonicData, None, None]:
        """Borrow samples and scope derived storage to one inspection."""
        records.cache.mkdir(parents=True, exist_ok=True)
        with ExitStack() as resources:
            metadata = dict(self.metadata)
            count = self.record_count
            indices = np.arange(count)
            if records.indices is not None:
                indices = np.asarray(records.indices)
                _validate_record_rows(indices, count)
            data = self._samples(indices, records, resources)
            if "time_ax_acquisition" in metadata:
                metadata["time_ax_acquisition"] = np.asarray(
                    metadata["time_ax_acquisition"]
                )[indices]
            raw = type(self)(data, inspection_metadata(data, metadata, records.unit))
            raw._limits = records
            raw._resources = resources
            raw._record_ids = self.record_ids[indices]
            yield raw

    @property
    def record_count(self) -> int:
        """Return the number of records without reading amplitudes."""
        if self._read_rows is not None:
            return self.metadata["number_of_waveforms"]
        return len(self.waveform_data)

    @property
    def record_ids(self) -> np.ndarray:
        """Return original row identifiers independently of view position."""
        if hasattr(self, "_record_ids"):
            return self._record_ids.copy()
        return np.arange(self.record_count)

    def _samples(self, indices, records, resources):
        if self._read_rows is not None:
            data = _memmap.allocate(
                resources,
                records.cache,
                (len(indices), self.metadata["number_of_samples"]),
            )
            for start in range(0, len(indices), records.block_rows):
                block = indices[start : start + records.block_rows]
                data[start : start + len(block)] = self._read_rows(block)
                _memmap.release_mapped_pages(data)
            return data
        if records.indices is None:
            return self.waveform_data
        return _memmap.copy_rows(self.waveform_data, indices, records, resources)

    def example_records(self, examples: int | tuple[int, ...] | None) -> np.ndarray:
        """Return stable indices relative to the selected rows."""
        count = len(self.waveform_data)
        if examples is None:
            return np.empty(0, dtype=int)
        if isinstance(examples, int):
            if examples < 1:
                raise ValueError("Example count must be positive")
            return self.record_ids[
                np.linspace(0, count - 1, min(examples, count), dtype=int)
            ]
        indices = np.asarray(list(dict.fromkeys(examples)))
        if not indices.size or not np.issubdtype(indices.dtype, np.integer):
            raise ValueError("Expected non-empty integer example indices")
        if np.any(indices < 0) or np.any(indices >= count):
            raise ValueError(f"example_indices must lie between 0 and {count - 1}.")
        return self.record_ids[indices]

    def _derived(self, data: np.ndarray, rows: np.ndarray) -> UltrasonicData:
        axes = dict(
            self.metadata,
            number_of_waveforms=len(rows),
        )
        if "time_ax_acquisition" in axes:
            axes["time_ax_acquisition"] = np.asarray(axes["time_ax_acquisition"])[rows]
        channel = type(self)(data, axes)
        if hasattr(self, "_limits"):
            channel._limits = self._limits
            channel._resources = self._resources
        channel._record_ids = self.record_ids[rows]
        return channel

    def filtered(
        self, settings: FilterConfig, *, records: np.ndarray | None = None
    ) -> UltrasonicData:
        """Return full filtered traces, retaining their original selection indices."""
        rows = self._rows(records)
        if not hasattr(self, "_limits"):
            return self._filtered_in_memory(rows, settings)
        data = _memmap.allocate(
            self._resources,
            self._limits.cache,
            (len(rows), self.waveform_data.shape[1]),
        )
        filtered = self._derived(data, rows)
        kind = filters.filter_records(
            self.waveform_data,
            rows,
            self.sampling_interval_us,
            settings,
            data,
            self._limits,
        )
        if kind is not None:
            filtered.frame.record_filter(
                kind, settings.lower, settings.upper, settings.order
            )
        return filtered

    def _filtered_in_memory(self, rows, settings):
        data = self.waveform_data[rows]
        if settings.lower is None and settings.upper is None:
            return self._derived(data, rows)
        values, kind = apply_zero_phase_butterworth(
            data,
            self.sampling_interval_us,
            settings.lower,
            settings.upper,
            settings.order,
        )
        filtered = self._derived(values, rows)
        filtered.frame.record_filter(
            kind, settings.lower, settings.upper, settings.order
        )
        return filtered

    def window(self, arrival: tuple[float, float]) -> UltrasonicData:
        """Return an inclusive view with independent metadata and no spectrum."""
        direct = self._derived(self.waveform_data, np.arange(len(self.waveform_data)))
        return direct.select_waveform_window(*arrival)

    def _rows(self, records, *, spectral=False):
        ids = self.record_ids
        if spectral:
            ids = ids[self._spectrum_rows]
        if records is None:
            return np.arange(len(ids))
        positions = {record: i for i, record in enumerate(ids)}
        if not len(records) or any(i not in positions for i in records):
            raise ValueError("Empty or unavailable records")
        return np.array([positions[i] for i in records])

    def traces(self, records: np.ndarray) -> np.ndarray:
        """Read full or windowed examples in requested order."""
        return self.waveform_data[self._rows(records)]

    _bins: np.memmap | None = None
    _spectrum_cache: ExitStack | None = None

    def _sample_digest(self, indices, rows) -> bytes:
        """Detect changes also through writable aliases of borrowed traces."""
        data, metadata = self.waveform_data, self.metadata
        if data.ndim != 2 or np.any(indices >= len(data)):
            raise ValueError("Spectrum invalidated by changed input")
        digest = sha256(
            str((data.shape, data.dtype, float(metadata["sampling_rate"]))).encode()
        )
        for key in ("time_ax_waveform", "time_ax_acquisition"):
            digest.update(np.asarray(metadata.get(key, [])).tobytes())
        digest.update(indices.tobytes())
        for start in range(0, len(indices), rows):
            digest.update(data[indices[start : start + rows]].tobytes())
            _memmap.release_mapped_pages(data)
        return digest.digest()

    def compute_spectrum(
        self, settings: SpectrumConfig, *, records: np.ndarray | None = None
    ) -> None:
        """Replace the complex spectrum for these samples, rows and FFT settings."""
        self._bins = None
        if self._spectrum_cache is not None:
            self._spectrum_cache.close()
        cache = self._resources.enter_context(ExitStack())
        self._spectrum_cache = cache
        _validate_time_axis(
            self.metadata["time_ax_waveform"],
            self.waveform_data.shape[1],
            self.sampling_interval_us,
        )
        rows = self._rows(records)
        frequency, limit, bins, peak, block = spectra.transform_records(
            self.waveform_data,
            rows,
            self.sampling_interval_us,
            settings,
            self._limits,
            cache,
        )
        self._digest = self._sample_digest(rows, block)
        self._spectrum_rows = rows
        self._block = block
        self._spectrum_settings = settings
        self.frequency_mhz = frequency
        self.frequency_limit = limit
        self.spectral_peak = peak
        self._bins = bins

    @property
    def spectrum_settings(self) -> SpectrumConfig:
        """Return the immutable FFT parameters of the last computation."""
        return self._spectrum_settings

    @property
    def complex_spectrum(self) -> np.ndarray:
        """Reject absent spectra or changed axes and samples before use."""
        if self._bins is None or getattr(self._bins, "_mmap").closed:
            raise ValueError("Compute a spectrum in an active selection first")
        if self._digest != self._sample_digest(self._spectrum_rows, self._block):
            self._bins = None
            raise ValueError("Spectrum invalidated by changed input")
        return self._bins

    def complex_examples(self, records: np.ndarray) -> np.ndarray:
        """Return bins in requested source order, including repeated records."""
        return self.complex_spectrum[self._rows(records, spectral=True)]

    def spectral_examples(
        self, records: np.ndarray, *, phase: bool
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Return magnitudes and optional wrapped phase in radians."""
        bins = self.complex_examples(records)
        return np.abs(bins), np.angle(bins) if phase else None

    def filter_gain(self, settings: FilterConfig) -> np.ndarray:
        """Return the forward-backward Butterworth gain on the computed grid."""
        return zero_phase_gain(
            self.frequency_mhz,
            self.sampling_interval_us,
            settings.order,
            settings.lower,
            settings.upper,
        )

    @contextmanager
    def amplitude_map(self) -> Generator[np.ndarray, None, None]:
        """Yield unnormalized magnitudes for all records."""
        with spectra.mapped_values(
            self.complex_spectrum, self._limits, "amplitude"
        ) as values:
            yield values

    @contextmanager
    def difference_map(
        self, operation: str
    ) -> Generator[tuple[np.ndarray, dict], None, None]:
        """Yield adjacent changes with pair-midpoint acquisition times in seconds."""
        data = self.waveform_data if operation == "changes" else self.complex_spectrum
        if operation != "changes" and not np.array_equal(
            self._spectrum_rows, np.arange(len(self.waveform_data))
        ):
            raise ValueError(
                "Spectral differences require all rows in acquisition order"
            )
        if len(data) < 2:
            raise ValueError("Differences require all records")
        with spectra.mapped_values(data, self._limits, operation) as values:
            yield values, self._difference_axes()

    @classmethod
    def from_receiver_voltage(
        cls, voltage: np.ndarray, time_us: np.ndarray
    ) -> UltrasonicData:
        """Create a single instrument trace in volts before observation gain."""
        return cls(voltage, schema.receiver_voltage_metadata(voltage, time_us))

    @classmethod
    def read_tsv(
        cls, path: Path
    ) -> Union["UltrasonicData", MultiChannelUltrasonicData]:
        f = read_tsv(path)
        if isinstance(f, MultiChannelUWFrame):
            channels = {
                name: cls(frame.waveform_data, frame.metadata)
                for name, frame in f.channels.items()
            }
            return MultiChannelUltrasonicData(channels, f.metadata)
        return cls(f.waveform_data, f.metadata)

    @classmethod
    def read_hdf5(cls, path: Path, **kwargs) -> "UltrasonicData":
        f = read_hdf5(path, **kwargs)
        return cls(f.waveform_data, f.metadata)

    @classmethod
    def open(
        cls, path: Path, **h5_options
    ) -> Union["UltrasonicData", MultiChannelUltrasonicData]:
        ext = path.suffix.lower()
        if ext in {".tsv", ".txt"}:
            return cls._open_tsv(path)
        if ext in {".h5", ".hdf5"}:
            return cls.read_hdf5(path, **h5_options)
        raise ValueError(f"Unsupported file type: {path}")

    @classmethod
    def _open_tsv(cls, path: Path) -> UltrasonicData | MultiChannelUltrasonicData:
        channels = {}
        for name, block in index_tsv(path).items():
            metadata = tsv_metadata(path, name, block)
            channel = cls(np.empty((0, 0)), metadata)
            channel._read_rows = partial(
                read_tsv_rows,
                path,
                block["offsets"],
                metadata["number_of_samples"],
                name,
            )
            channels[name] = channel
        if len(channels) == 1:
            return next(iter(channels.values()))
        return MultiChannelUltrasonicData(channels, {"source_path": str(path)})

    @classmethod
    def read_stf_hdf5(
        cls, h5_path: Path, *, name: str, cycle_index: int = 0
    ) -> "UltrasonicData":
        """Read /stf/<name>/cycle_xxxxxx/source_waveform -> handler with (1, L)."""
        f = read_stf_hdf5(h5_path, name=name, cycle_index=cycle_index)
        return cls(f.waveform_data, f.metadata)

    def write_hdf5(
        self,
        out_path: Path,
        run_name: str,
        *,
        channel_count: int = 1,
        dataset: str = "active",
        add_timestamps: bool = False,
    ) -> None:
        """Thin wrapper around writers.write_hdf5 for acquisitions."""
        write_hdf5(
            frame=self.frame,
            out_path=out_path,
            run_name=run_name,
            channel_count=channel_count,
            dataset=dataset,
            add_timestamps=add_timestamps,
        )

    def write_stf_hdf5(
        self,
        out_path: Path,
        stf_name: str,
        *,
        cycle_index: int = 0,
        include_active_stub: bool = False,
        include_passive_stub: bool = False,
        t0_unix_s: Optional[float] = None,
    ) -> None:
        """Persist row 0 as /stf/<stf_name>/cycle_xxxxxx/source_waveform."""
        y = self.frame.waveform_data
        if y.ndim == 2:
            if y.shape[0] == 0:
                raise ValueError("No STF data to write.")
            if y.shape[0] > 1:
                logger.warning(
                    "STF writer: multiple rows detected; writing only row 0."
                )
            y = y[0]
        stf_frame = UWFrame(y[None, :], self.frame.metadata)
        write_stf_hdf5(
            stf=stf_frame,
            out_path=out_path,
            stf_name=stf_name,
            cycle_index=cycle_index,
            include_active_stub=include_active_stub,
            include_passive_stub=include_passive_stub,
            t0_unix_s=t0_unix_s,
        )

    @property
    def waveform_data(self) -> np.ndarray:
        if self._read_rows is not None:
            self.frame.waveform_data = self._read_rows(np.arange(self.record_count))
            self._read_rows = None
        return self.frame.waveform_data

    @waveform_data.setter
    def waveform_data(self, v: np.ndarray) -> None:
        self._read_rows = None
        self.frame.waveform_data = v

    @property
    def metadata(self) -> dict:
        return self.frame.metadata

    @metadata.setter
    def metadata(self, v: dict) -> None:
        self.frame.metadata = v

    def remove_mean(self, *, per_waveform: bool = False) -> "UltrasonicData":
        """Remove the global mean, or each trace's mean when requested."""
        axis = -1 if per_waveform else None
        self.frame.waveform_data = self.frame.waveform_data - np.mean(
            self.frame.waveform_data, axis=axis, keepdims=per_waveform
        )
        return self

    def select_waveform_window(
        self, t_min_us: float, t_max_us: float
    ) -> "UltrasonicData":
        """After full-record filtering keep inclusive samples at absolute times."""
        t = np.asarray(self.metadata["time_ax_waveform"], dtype=float)
        lo, hi = float(t_min_us), float(t_max_us)
        window = trace_window_slice(t, self.waveform_data.shape[-1], lo, hi)
        start, stop = window.start, window.stop
        self.frame.waveform_data = self.waveform_data[:, start:stop]
        self.metadata["time_ax_waveform"] = t[start:stop]
        self.metadata["number_of_samples"] = stop - start
        self.metadata["waveform_window_min_us"] = lo
        self.metadata["waveform_window_max_us"] = hi
        return self

    def consecutive_differences(self) -> "UltrasonicData":
        """Return u[i+1] - u[i] at pair midpoints in original acquisition units."""
        data = np.asarray(self.waveform_data, dtype=float)
        if data.ndim != 2 or data.shape[0] < 2:
            raise ValueError("Consecutive differences require at least two traces.")
        return type(self)(np.diff(data, axis=0), self._difference_axes())

    def _difference_axes(self) -> dict:
        count = self.record_count
        metadata = dict(
            self.metadata,
            number_of_waveforms=count - 1,
            difference_definition="next_minus_current",
        )
        if "time_ax_acquisition" not in metadata:
            return metadata
        times = np.asarray(metadata["time_ax_acquisition"], dtype=float)
        if times.shape != (count,) or not np.isfinite(times).all():
            raise ValueError(
                "Acquisition times must match waveform rows and be finite."
            )
        spacing = np.diff(times)
        if np.any(spacing <= 0):
            raise ValueError("Acquisition times must be strictly increasing.")
        metadata["time_ax_acquisition"] = times[:-1] + 0.5 * spacing
        metadata["difference_time_reference"] = "pair_midpoint"
        return metadata

    def downsample_waveforms(
        self, number_of_waveforms2process: Optional[int]
    ) -> "UltrasonicData":
        if not number_of_waveforms2process:
            return self
        n = self.metadata.get("number_of_waveforms", self.waveform_data.shape[0])
        step = max(1, round(n / number_of_waveforms2process))
        self.frame.waveform_data = self.frame.waveform_data[::step, :]
        if "time_ax_acquisition" in self.metadata:
            self.metadata["time_ax_acquisition"] = self.metadata["time_ax_acquisition"][
                ::step
            ]
        self.metadata["number_of_waveforms"] = int(self.frame.waveform_data.shape[0])
        return self

    def truncate_time(self, maxtime_us: float) -> "UltrasonicData":
        if maxtime_us and maxtime_us > 0:
            t = self.metadata["time_ax_waveform"]
            idx = int(np.searchsorted(t, maxtime_us))
            self.frame.waveform_data = self.frame.waveform_data[:, :idx]
            self.metadata["time_ax_waveform"] = t[:idx]
            self.metadata["number_of_samples"] = int(idx)
        return self

    def zero_before(self, t_us: float) -> "UltrasonicData":
        if t_us and t_us > 0:
            t = self.metadata["time_ax_waveform"]
            idx = int(np.searchsorted(t, t_us))
            self.frame.waveform_data[:, :idx] = 0.0
        return self

    @property
    def sampling_interval_us(self) -> float:
        """Return the waveform interval in µs/sample from legacy metadata."""
        if "sampling_rate" not in self.metadata:
            raise KeyError("metadata does not contain 'sampling_rate' key.")
        return float(self.metadata["sampling_rate"])

    def copy_trace(self, index: int) -> "UltrasonicData":
        """Copy a trace and acquisition time, sharing unchanged metadata."""
        waveform = self.waveform_data[index].copy()
        metadata = {**self.metadata, "number_of_waveforms": 1}
        if "time_ax_acquisition" in metadata:
            metadata["time_ax_acquisition"] = np.asarray(
                metadata["time_ax_acquisition"]
            )[[index]]
        trace = UltrasonicData(waveform, metadata)
        trace._record_ids = self.record_ids[[index]]
        return trace

    def select_by_time_ax_acquisition(
        self,
        *,
        t_min_us: Optional[float] = None,
        t_max_us: Optional[float] = None,
        indices: Optional[np.ndarray] = None,
        reset_t0: bool = False,
    ) -> "UltrasonicData":
        """Keep rows in the inclusive time range (µs) and optional original indices."""
        t = np.asarray(self.metadata["time_ax_acquisition"])
        y = np.atleast_2d(self.waveform_data)
        if y.ndim != 2 or t.shape != (len(y),):
            raise ValueError("Acquisition times must match waveform rows.")
        mask = np.ones(len(t), dtype=bool)
        if t_min_us is not None:
            mask &= t >= float(t_min_us)
        if t_max_us is not None:
            mask &= t <= float(t_max_us)
        sel = np.flatnonzero(mask)
        if indices is not None:
            requested = np.asarray(indices, dtype=int).ravel()
            sel = requested[np.isin(requested, sel)]
        if not sel.size:
            raise ValueError("Selection is empty: no matching waveforms.")
        self.waveform_data = y[sel]
        times = t[sel]
        self.metadata.update(
            time_ax_acquisition=times - times[0] if reset_t0 else times,
            number_of_waveforms=len(sel),
        )
        return self

    def compute_amplitude_phase_spectrum(
        self,
        *,
        remove_mean: bool = False,
        taper_fraction: float = 0.0,
        nfft: Optional[int] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Store and return frequency (MHz), unnormalized magnitude and phase (rad).

        Optional processing checks the waveform axis when available. The
        default transform uses the interval alone, including for cropped
        traces whose metadata still carries the original axis.
        """
        if self.waveform_data.size == 0:
            raise ValueError("No waveform data is present to compute spectra.")
        use_axis = remove_mean or taper_fraction != 0.0 or nfft is not None
        time_us = (
            np.asarray(self.metadata["time_ax_waveform"])
            if use_axis and "time_ax_waveform" in self.metadata
            else None
        )
        self.frequencies, bins = real_spectrum(
            self.waveform_data,
            self.sampling_interval_us,
            time_us=time_us,
            remove_mean=remove_mean,
            taper_fraction=taper_fraction,
            nfft=nfft,
        )
        self.amplitude_spectrum = np.abs(bins)
        self.phase_spectrum = np.angle(bins)
        return self.frequencies, self.amplitude_spectrum, self.phase_spectrum


def _validate_record_rows(indices: np.ndarray, count: int) -> None:
    if (
        indices.ndim != 1
        or not indices.size
        or not np.issubdtype(indices.dtype, np.integer)
        or np.any(indices < 0)
        or np.any(indices >= count)
        or np.any(indices[1:] <= indices[:-1])
    ):
        raise ValueError("Expected increasing non-empty record indices")
