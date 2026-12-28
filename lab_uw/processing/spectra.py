"""Shape-only spectral diagnostics for direct ultrasonic arrivals."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import numpy as np
from scipy.fft import rfftfreq
from scipy.integrate import trapezoid

from ._memmap import allocate, block_rows, release_mapped_pages
from .parameters import RecordSelection, SpectrumConfig
from .windows import taper_weights

_MIN_FFT_LENGTH = 256
_COMPARISON_FREQUENCIES = 1200
_COMPARISON_EPS = 1e-15


@dataclass(frozen=True)
class SpectralComparison:
    frequency_mhz: np.ndarray
    first_amplitude: np.ndarray
    second_amplitude: np.ndarray
    normalized_first_amplitude: np.ndarray
    normalized_second_amplitude: np.ndarray
    shape_distance: float


def _validate_trace(
    time_us: np.ndarray, waveform: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    time = np.asarray(time_us, dtype=float).reshape(-1)
    signal = np.asarray(waveform, dtype=float).reshape(-1)
    if time.size != signal.size or time.size < 4:
        raise ValueError("time and waveform must have the same length >= 4")
    differences = np.diff(time)
    if np.any(~np.isfinite(time)) or np.any(~np.isfinite(signal)):
        raise ValueError("time and waveform must be finite")
    if np.any(differences <= 0.0):
        raise ValueError("time must be strictly increasing")
    dt = float(np.median(differences))
    if not np.allclose(differences, dt, rtol=1e-5, atol=1e-12):
        raise ValueError("spectral diagnostics require a uniformly sampled trace")
    return time, signal


def padded_fft_length(samples, factor, minimum):
    """FFT length without changing the acquired sample interval."""
    return max(minimum, factor * 2 ** int(np.ceil(np.log2(samples))))


def _validate_time_axis(time_us: np.ndarray, sample_count: int, dt_us: float) -> None:
    time = np.asarray(time_us, dtype=float)
    if time.shape != (sample_count,) or not np.isfinite(time).all():
        raise ValueError("time_ax_waveform must match the samples and be finite.")
    if not np.allclose(np.diff(time), dt_us, rtol=1e-5, atol=1e-10):
        raise ValueError(
            "FFT requires uniform trace times consistent with sampling_rate."
        )


def _prepare_fft_samples(data, taper, remove_mean, *, owned=False):
    if remove_mean:
        data = np.subtract(
            data, data.mean(axis=-1, keepdims=True), out=data if owned else None
        )
    if taper is not None:
        data = np.multiply(data, taper, out=data if owned else None)
    return data


def real_spectrum(
    samples: np.ndarray,
    dt_us: float,
    *,
    time_us: np.ndarray | None = None,
    remove_mean: bool = False,
    taper_fraction: float = 0.0,
    nfft: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return frequencies in MHz and unnormalized rFFT bins along the last axis.

    The interval is in µs/sample. An explicit time axis, when provided, must
    match that interval. Tukey alpha is the total tapered fraction.
    """
    if not np.isfinite(dt_us) or dt_us <= 0:
        raise ValueError("sampling_rate must be a finite positive interval in us.")
    data = np.asarray(samples)
    if data.size == 0:
        raise ValueError("No waveform data is present to compute spectra.")
    sample_count = data.shape[-1]
    if remove_mean or taper_fraction != 0.0 or nfft is not None or time_us is not None:
        data = np.asarray(data, dtype=float)
        if not 0.0 <= taper_fraction <= 1.0:
            raise ValueError("taper_fraction must lie in [0, 1].")
        if nfft is not None and (
            not isinstance(nfft, (int, np.integer)) or nfft < sample_count
        ):
            raise ValueError("nfft must be an integer >= the number of samples.")
        if time_us is not None:
            _validate_time_axis(time_us, sample_count, dt_us)
    taper = taper_weights(sample_count, taper_fraction) if taper_fraction else None
    data = _prepare_fft_samples(data, taper, remove_mean)
    size = sample_count if nfft is None else nfft
    return np.fft.rfftfreq(size, d=dt_us), np.fft.rfft(data, n=nfft, axis=-1)


def _amplitude_spectrum(
    time_us: np.ndarray,
    waveform: np.ndarray,
    frequency_mhz: np.ndarray,
    *,
    taper_fraction: float = 0.10,
) -> np.ndarray:
    time, signal = _validate_trace(time_us, waveform)
    native_frequency, bins = real_spectrum(
        signal,
        float(time[1] - time[0]),
        remove_mean=True,
        taper_fraction=float(taper_fraction),
        nfft=padded_fft_length(signal.size, 4, _MIN_FFT_LENGTH),
    )
    return np.interp(
        frequency_mhz,
        native_frequency,
        np.abs(bins),
        left=0.0,
        right=0.0,
    )


def compare_spectral_shapes(
    first_time_us: np.ndarray,
    first_waveform: np.ndarray,
    second_time_us: np.ndarray,
    second_waveform: np.ndarray,
    *,
    frequency_min_mhz: float,
    frequency_max_mhz: float,
    number_of_frequencies: int = _COMPARISON_FREQUENCIES,
    eps: float = _COMPARISON_EPS,
) -> SpectralComparison:
    r"""Compare amplitude-spectrum shape independently of trace
    amplitude.

    The reported distance is

    .. math::

        D_f = \frac{1}{\sqrt{2}}
              \left\|\frac{A_1}{\|A_1\|_2}
              -\frac{A_2}{\|A_2\|_2}\right\|_2,

    evaluated by frequency integration.  For non-negative spectra it
    lies in
    ``[0, 1]``.  It is zero for spectra with identical shape even when
    their
    absolute amplitudes differ.
    """
    frequency = _comparison_grid(
        frequency_min_mhz, frequency_max_mhz, number_of_frequencies
    )
    first = _amplitude_spectrum(first_time_us, first_waveform, frequency)
    second = _amplitude_spectrum(second_time_us, second_waveform, frequency)

    return _compare_amplitudes(frequency, first, second, eps)


def compare_arrival_spectra(
    stf_time,
    stf,
    direct_time,
    recorded,
    simulated,
    *,
    frequency_min_mhz,
    frequency_max_mhz,
):
    """Compare STF/recorded and recorded/simulated on one frequency
    grid.
    """
    frequency = _comparison_grid(
        frequency_min_mhz, frequency_max_mhz, _COMPARISON_FREQUENCIES
    )
    source = _amplitude_spectrum(stf_time, stf, frequency)
    observed = _amplitude_spectrum(direct_time, recorded, frequency)
    synthetic = _amplitude_spectrum(direct_time, simulated, frequency)
    return (
        _compare_amplitudes(frequency, source, observed, _COMPARISON_EPS),
        _compare_amplitudes(frequency, observed, synthetic, _COMPARISON_EPS),
    )


def _comparison_grid(frequency_min_mhz, frequency_max_mhz, number_of_frequencies):
    fmin = float(frequency_min_mhz)
    fmax = float(frequency_max_mhz)
    if not 0.0 <= fmin < fmax:
        raise ValueError("require 0 <= frequency_min_mhz < frequency_max_mhz")
    if int(number_of_frequencies) < 16:
        raise ValueError("number_of_frequencies must be at least 16")
    return np.linspace(fmin, fmax, int(number_of_frequencies))


def _compare_amplitudes(frequency, first, second, eps):
    first_norm = float(np.sqrt(trapezoid(first * first, frequency)))
    second_norm = float(np.sqrt(trapezoid(second * second, frequency)))
    if first_norm <= eps or second_norm <= eps:
        distance = 1.0 if max(first_norm, second_norm) > eps else 0.0
        normalized_first = first / max(first_norm, eps)
        normalized_second = second / max(second_norm, eps)
    else:
        normalized_first = first / first_norm
        normalized_second = second / second_norm
        squared_difference = trapezoid(
            (normalized_first - normalized_second) ** 2,
            frequency,
        )
        distance = float(np.sqrt(max(0.0, squared_difference) / 2.0))
    distance = float(np.clip(distance, 0.0, 1.0))
    return SpectralComparison(
        frequency_mhz=frequency,
        first_amplitude=first,
        second_amplitude=second,
        normalized_first_amplitude=normalized_first,
        normalized_second_amplitude=normalized_second,
        shape_distance=distance,
    )


def block_spectrum(
    samples: np.ndarray,
    nfft: int,
    frequency_count: int,
    taper: np.ndarray | None,
    *,
    remove_mean: bool,
) -> np.ndarray:
    """Transform a bounded block, keeping only the requested frequency bins."""
    from scipy.fft import rfft

    work = np.array(samples, dtype=np.float64, copy=True, order="C")
    work = _prepare_fft_samples(work, taper, remove_mean, owned=True)
    return rfft(work, n=nfft, axis=-1, workers=1)[:, :frequency_count]


def _fft_grid(samples, dt_us, options):
    padding = options.padding
    taper_fraction = options.taper
    limit = options.limit_mhz
    if not isinstance(padding, int) or padding < 1:
        raise ValueError("spectral_zero_padding_factor must be a positive integer.")
    if not 0 <= taper_fraction <= 1:
        raise ValueError("spectral_taper_fraction must lie in [0, 1].")
    nfft = padded_fft_length(samples, padding, _MIN_FFT_LENGTH)
    all_frequency = rfftfreq(nfft, d=dt_us)
    frequency_limit = (
        all_frequency[-1] if limit is None else min(float(limit), all_frequency[-1])
    )
    if not frequency_limit > 0:
        raise ValueError("spectrum_max_mhz must be positive.")
    nfreq = int(np.searchsorted(all_frequency, frequency_limit, side="right"))
    frequency = all_frequency[:nfreq]
    taper = taper_weights(samples, taper_fraction) if taper_fraction else None

    return nfft, frequency, frequency_limit, taper


def transform_records(
    data: np.ndarray,
    indices: np.ndarray,
    dt_us: float,
    settings: SpectrumConfig,
    limits: RecordSelection,
    resources: ExitStack,
) -> tuple[np.ndarray, float, np.memmap, float, int]:
    """Store complex FFT coefficients and track the common display peak."""
    nfft, frequency, limit, taper = _fft_grid(data.shape[1], dt_us, settings)
    rows = block_rows(data.shape[1], nfft, limits)
    bins = allocate(resources, limits.cache, (len(indices), len(frequency)), complex)
    peak = 0.0
    for start in range(0, len(indices), rows):
        block = data[indices[start : start + rows]]
        if not np.isfinite(block).all():
            raise ValueError("Non-finite waveform samples")
        values = block_spectrum(
            block,
            nfft=nfft,
            frequency_count=len(frequency),
            taper=taper,
            remove_mean=settings.remove_mean,
        )
        bins[start : start + rows] = values
        peak = max(peak, float(np.abs(values).max()))
        release_mapped_pages(bins, flush=True)
        release_mapped_pages(data)
    bins.flags.writeable = False
    frequency.flags.writeable = False
    return frequency, limit, bins, peak, rows


def pair_values(block: np.ndarray, operation: str) -> np.ndarray:
    """Compare successive rows in supplied order (second minus first)."""
    if operation == "amplitude_changes":
        return np.diff(np.abs(block), axis=0)
    if operation == "change_spectra":
        return np.abs(np.diff(block, axis=0))
    if operation == "changes":
        return np.diff(block, axis=0)
    raise ValueError(f"Unknown operation {operation}")


@contextmanager
def mapped_values(
    data: np.ndarray, limits: RecordSelection, operation: str
) -> Generator[np.ndarray, None, None]:
    """Yield one bounded display array, retaining adjacent pairs across blocks."""
    difference = operation != "amplitude"
    size, width = data.shape
    rows = block_rows(width, width, limits)
    with ExitStack() as stack:
        values = allocate(stack, limits.cache, (size - int(difference), width))
        for start in range(0, len(values), rows):
            block = data[start : start + rows + int(difference)]
            if operation == "amplitude":
                result = np.abs(block)
            else:
                result = pair_values(block, operation)
            values[start : start + rows] = result
            release_mapped_pages(data)
            release_mapped_pages(values, flush=True)
        yield values
