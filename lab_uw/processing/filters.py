"""Shared Butterworth design for filtering and its visual response."""

import numpy as np
from scipy.signal import butter, sosfreqz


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
    """Design the requested Butterworth filter in second-order sections.
    """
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
