"""Deterministic data windows used by the DDS inversion workflow."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
from scipy.signal.windows import tukey


def half_open_sample_slice(time, start, stop):
    """Select samples of a sorted time axis in [start, stop)."""
    return slice(
        np.searchsorted(time, start, side="left"),
        np.searchsorted(time, stop, side="left"),
    )


def contiguous_segments(indices):
    """Return nonempty contiguous blocks of sorted, unique indices."""
    unique = np.unique(indices)
    if unique.size == 0:
        return []
    return np.split(unique, np.flatnonzero(np.diff(unique) > 1) + 1)


def sample_interval_mask(interval: np.ndarray, num_samples: int) -> np.ndarray:
    """Return a record-length mask from either indices or a boolean
    mask.
    """
    size = int(num_samples)
    if size < 1:
        raise ValueError("num_samples must be positive")
    raw = np.asarray(interval)
    if raw.dtype == np.bool_:
        mask = raw.reshape(-1)
        if mask.size != size:
            raise ValueError(
                "a boolean interval must have exactly num_samples elements"
            )
        return mask.copy()

    indices = raw.reshape(-1)
    if np.any(~np.isfinite(indices)) or np.any(indices != indices.astype(int)):
        raise ValueError("interval indices must be finite integers")
    indices = indices.astype(int)
    if np.any(indices < 0) or np.any(indices >= size):
        raise IndexError("interval contains indices outside the record")
    mask = np.zeros(size, dtype=bool)
    mask[indices] = True
    return mask


def direct_misfit_interval(
    observed_time: np.ndarray,
    *,
    arrival_min_us: float,
    arrival_max_us: float,
    stf_duration_us: float,
    padding_us: float = 0.25,
) -> np.ndarray:
    """Return one fixed window containing all plausible direct packets.

    The bounds may span a homogeneous velocity search, but the returned
    data
    samples are fixed for every candidate.  This avoids changing the
    objective
    function merely because a trial model predicts a different travel
    time.
    """
    time = np.asarray(observed_time, dtype=float).reshape(-1)
    if time.size < 2 or np.any(np.diff(time) <= 0):
        raise ValueError("observed_time must be strictly increasing")
    if stf_duration_us <= 0:
        raise ValueError("stf_duration_us must be positive")
    if padding_us < 0:
        raise ValueError("padding_us cannot be negative")

    start = float(min(arrival_min_us, arrival_max_us) - padding_us)
    stop = float(
        max(arrival_min_us, arrival_max_us) + stf_duration_us + padding_us
    )
    indices = np.flatnonzero((time >= start) & (time <= stop))
    if indices.size == 0:
        raise ValueError(
            f"empty direct-arrival window [{start:.6g}, {stop:.6g}] us"
        )
    return indices


def noise_window(time, signal_mask, settings):
    if not settings.get("noise_enabled", True):
        return None, "disabled"
    explicit = settings.get("noise_window_us")
    if explicit is None:
        end = float(settings.get("noise_end_us", 10.0))
        if not np.isfinite(end) or end < time[0] or end > time[-1]:
            raise ValueError("noise_end_us esterno all'asse temporale.")
        # Equal sample counts imply equal duration on a uniform grid.
        if not np.allclose(
            np.diff(time), np.diff(time)[0], rtol=1e-7, atol=1e-12
        ):
            raise ValueError(
                "Per un asse non uniforme specifica noise_window_us."
            )
        last = int(np.searchsorted(time, end, side="right") - 1)
        first = last - int(np.count_nonzero(signal_mask)) + 1
        if first < 0:
            raise ValueError(
                "Non c'è spazio prima di noise_end_us per una finestra"
                " della stessa durata del segnale."
            )
        mask = np.zeros(len(time), dtype=bool)
        stop = last + 1
        mask[first:stop] = True
        origin = (
            "same number of samples as signal window, ending at"
            " noise_end_us"
        )
    else:
        start, stop = map(float, explicit)
        if (
            not np.isfinite(start + stop)
            or start >= stop
            or start < time[0]
            or stop > time[-1]
        ):
            raise ValueError(
                "noise_window_us: estremi non validi o esterni al segnale."
            )
        mask = (time >= start) & (time <= stop)
        origin = "explicit noise_window_us"
    if np.count_nonzero(mask) < 3 or time[mask][-1] >= time[signal_mask][0]:
        raise ValueError(
            "La finestra di rumore deve avere almeno 3 campioni e"
            " precedere interamente l'arrivo diretto."
        )
    return mask, origin


def global_direct_window(time, assembly, params, predict_windows):
    """Predict a global interval using the configured packet duration.
    """
    windows = predict_windows(
        assembly,
        params["velocity_initial_list"],
        wave_type=assembly["wave_type"],
    )
    return direct_misfit_interval(
        time,
        arrival_min_us=windows["direct"][0],
        arrival_max_us=windows["direct"][1],
        stf_duration_us=float(params["misfit_duration_us"]),
        padding_us=params["direct_window_padding_us"],
    )


def initial_gate_window(
    rows, time, params, assembly, settings, *, update_assembly, predict_windows
):
    explicit = settings.get("window_us")
    if explicit is not None:
        start, stop = map(float, explicit)
        if (
            not np.isfinite(start + stop)
            or start >= stop
            or start < time[0]
            or stop > time[-1]
        ):
            raise ValueError(
                "wave_difference_diagnostic['window_us']: estremi non"
                " validi o esterni al segnale."
            )
        mask = (time >= start) & (time <= stop)
        origin = "explicit window_us"
    else:
        # Use the global window and the first acquisition geometry.
        reference_assembly = deepcopy(assembly)
        update_assembly(reference_assembly, rows[0])
        indices = global_direct_window(
            time, reference_assembly, params, predict_windows
        )
        mask = sample_interval_mask(indices, len(time))
        origin = (
            "initial global-search direct-arrival window of first selected"
            " acquisition"
        )
    if mask.shape != time.shape or np.count_nonzero(mask) < 3:
        raise ValueError(
            "Finestra delle differenze troppo corta o incompatibile con il"
            " dato."
        )
    return mask, origin


def local_window_settings(stf_handler, params):
    """Resolve the source and effective duration of the local window."""
    configured = params["local_misfit_duration_us"]
    if configured == "stf":
        stf_time = np.asarray(
            stf_handler.metadata["time_ax_waveform"], dtype=float
        ).reshape(-1)
        if stf_time.size < 2 or np.any(np.diff(stf_time) <= 0):
            raise ValueError("STF time axis must be strictly increasing")
        stf_samples = np.asarray(stf_handler.waveform_data).squeeze()
        if stf_samples.ndim != 1 or stf_samples.size != stf_time.size:
            raise ValueError(
                "STF waveform/time axis mismatch (check truncation)"
            )
        duration = float(stf_time[-1] - stf_time[0])
    else:
        duration = float(configured)
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError(
            'local_misfit_duration_us must be "stf" or positive µs'
        )
    return {
        "definition": "predicted_direct_arrival",
        "duration_source": "stf" if configured == "stf" else "configured",
        "duration_us": duration,
        "padding_us": float(params["direct_window_padding_us"]),
    }


def local_objective_settings(stf_handler, params):
    """Settings shared by the local solver and ordinary resume."""
    return {
        "spectral_gamma": float(params["local_spectral_gamma"]),
        "taper_fraction": float(params["local_objective_taper_fraction"]),
        "window": local_window_settings(stf_handler, params),
    }


def local_direct_window(
    observed_time, assembly, stf_handler, params, compute_travel_time,
    *, window=None,
):
    """Compute the direct-arrival window for inversion and gate."""
    if window is None:
        window = local_window_settings(stf_handler, params)
    duration = window["duration_us"]
    arrival = compute_travel_time(
        assembly_dict=assembly,
        v_gouge_1=assembly["gouge_velocity_1"],
        v_gouge_2=assembly["gouge_velocity_2"],
    )
    indices = direct_misfit_interval(
        observed_time,
        arrival_min_us=arrival,
        arrival_max_us=arrival,
        stf_duration_us=duration,
        padding_us=window["padding_us"],
    )
    return indices, duration


def taper_weights(samples, fraction):
    """Return Tukey weights with the requested total tapered fraction.
    """
    return tukey(samples, alpha=fraction) if fraction else np.ones(samples)


def evaluate_snr(waveform_time, observed_waveform, signal_minimum_time):
    """Return the ratio of peak magnitudes after and before the cutoff.

    Time and cutoff share units. The sample at the cutoff is excluded,
    and an empty side contributes a peak of one.
    """
    noise = np.where(waveform_time < signal_minimum_time)
    signal = np.where(waveform_time > signal_minimum_time)
    max_signal = (
        np.abs(observed_waveform[signal]).max() if signal[0].size else 1
    )
    max_noise = np.abs(observed_waveform[noise]).max() if noise[0].size else 1
    return max_signal / max_noise


def trace_window_slice(
    t: np.ndarray, sample_count: int, lower_us: float, upper_us: float
) -> slice:
    """Select an inclusive waveform window on its absolute microsecond axis."""
    lo, hi = float(lower_us), float(upper_us)
    if not np.isfinite([lo, hi]).all() or not lo < hi:
        raise ValueError("Require finite t_min_us < t_max_us.")
    if t.ndim != 1 or t.size != sample_count or t.size < 2:
        raise ValueError("time_ax_waveform must match the trace sample axis.")
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("time_ax_waveform must be finite and strictly increasing.")
    tolerance = 0.5 * float(np.median(np.diff(t)))
    if lo < t[0] - tolerance or hi > t[-1] + tolerance:
        raise ValueError(
            f"Requested window [{lo:g}, {hi:g}] us is outside the record "
            f"[{t[0]:g}, {t[-1]:g}] us. Check the direct-arrival limits."
        )
    start = int(np.searchsorted(t, lo, side="left"))
    stop = int(np.searchsorted(t, hi, side="right"))
    if stop - start < 4:
        raise ValueError("The selected trace window must contain at least 4 samples.")
    return slice(start, stop)


def _weights(mask, taper):
    n = int(np.count_nonzero(mask))
    return taper_weights(n, taper)


def window_energies(
    data: np.ndarray,
    signal_mask: np.ndarray,
    noise_mask: np.ndarray,
    taper: float,
    energy_floor: float,
) -> tuple[float, float, float]:
    """Measure weighted signal and noise energies and window power ratio."""
    ws, wn = _weights(signal_mask, taper), _weights(noise_mask, taper)
    d = ws * np.asarray(data)[signal_mask]
    n = wn * np.asarray(data)[noise_mask]
    if (
        not np.all(np.isfinite(d))
        or not np.all(np.isfinite(n))
        or float(d @ d) <= energy_floor
        or float(n @ n) <= energy_floor
    ):
        raise ValueError(
            "Adaptive thresholds require finite nonzero signal and noise;"
            " check preprocessing and windows."
        )
    return float(d @ d), float(n @ n), float(ws @ ws) / float(wn @ wn)
