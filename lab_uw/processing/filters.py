"""Shared Butterworth design for filtering and its visual response."""

import numpy as np
from scipy.signal import butter, sosfiltfilt, sosfreqz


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
