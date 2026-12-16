"""Shared Butterworth design for filtering and its visual response."""

import numpy as np
from scipy.signal import butter, sosfiltfilt, sosfreqz

from ._memmap import block_rows, release_mapped_pages
from .parameters import FilterConfig, RecordSelection


def validate_filter_cutoffs(
    lower,
    upper,
    *,
    nyquist=None,
    lower_name="freqmin",
    upper_name="freqmax",
):
    """Validate cutoffs against each other and, when known, Nyquist."""
    for value, name in ((lower, lower_name), (upper, upper_name)):
        if value is None:
            continue
        if value <= 0:
            raise ValueError(f"{name} must be > 0.")
        if nyquist is not None and value >= nyquist:
            raise ValueError(f"{name} must be < Nyquist ({nyquist:.6g} MHz).")
    if lower is not None and upper is not None and lower >= upper:
        raise ValueError(f"{lower_name} must be smaller than {upper_name}.")


def butterworth_sos(order, lower, upper, fs_mhz):
    """Design the requested Butterworth filter in second-order sections."""
    if lower is not None and upper is not None:
        cutoff, kind = [lower, upper], "bandpass"
    elif lower is not None:
        cutoff, kind = lower, "highpass"
    else:
        cutoff, kind = upper, "lowpass"
    return butter(order, cutoff, btype=kind, fs=fs_mhz, output="sos"), kind


def zero_phase_gain(frequency_mhz, dt_us, order, lower, upper):
    """Return forward/backward gain without filtering any samples."""
    if lower is None and upper is None:
        return np.ones_like(frequency_mhz)
    fs_mhz = 1.0 / dt_us
    sos, _ = butterworth_sos(order, lower, upper, fs_mhz)
    _, response = sosfreqz(sos, worN=frequency_mhz, fs=fs_mhz)
    return np.abs(response) ** 2


def apply_zero_phase_butterworth(
    samples: np.ndarray,
    dt_us: float,
    lower_mhz: float | None,
    upper_mhz: float | None,
    order: int,
) -> tuple[np.ndarray, str]:
    """Filter along the sample axis at interval dt_us (µs/sample)."""
    if not np.isfinite(dt_us) or dt_us <= 0:
        raise ValueError("sampling_rate must be a finite positive interval in us.")
    fs_mhz = 1.0 / dt_us
    if order <= 0 or not isinstance(order, int):
        raise ValueError("order must be a positive integer.")
    validate_filter_cutoffs(lower_mhz, upper_mhz, nyquist=0.5 * fs_mhz)
    data = np.asarray(samples)
    if data.ndim not in (1, 2):
        raise ValueError(f"waveform_data must be 1D or 2D; got shape {data.shape}.")
    sos, kind = butterworth_sos(order, lower_mhz, upper_mhz, fs_mhz)
    return sosfiltfilt(sos, data, axis=-1), kind


def filter_records(
    data: np.ndarray,
    indices: np.ndarray,
    dt_us: float,
    settings: FilterConfig,
    destination: np.ndarray,
    limits: RecordSelection,
) -> str | None:
    """Filter each requested complete record once at the original sample rate."""
    rows = block_rows(data.shape[1], 0, limits)
    kind = None
    for start in range(0, len(indices), rows):
        block = indices[start : start + rows]
        values = data[block]
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite waveform samples in acquisitions {block}.")
        if settings.lower is not None or settings.upper is not None:
            values, kind = apply_zero_phase_butterworth(
                values,
                dt_us,
                settings.lower,
                settings.upper,
                settings.order,
            )
        destination[start : start + rows] = values
        release_mapped_pages(data)
        release_mapped_pages(destination, flush=True)
    return kind
