"""Waveform objectives and amplitude fitting."""

from typing import Any, Dict, NamedTuple

import numpy as np
from lab_uw.processing.windows import taper_weights


def _waveform_interval_indices(interval, size: int) -> np.ndarray:
    """Return validated integer indices for a waveform interval."""

    if isinstance(interval, slice):
        indices = np.arange(size, dtype=int)[interval]
    else:
        values = np.asarray(interval)
        if values.dtype == np.bool_:
            mask = values.reshape(-1)
            if mask.size != size:
                raise ValueError(
                    "a boolean interval must match the waveform length")
            indices = np.flatnonzero(mask)
        else:
            indices = values.astype(int, copy=False).reshape(-1)
    if indices.size == 0:
        raise ValueError("waveform interval is empty")
    if np.any(indices < 0) or np.any(indices >= size):
        raise IndexError("waveform interval contains out-of-range indices")
    return indices


def relative_waveform_objective(
    observed_waveform: np.ndarray,
    predicted_waveform: np.ndarray,
    interval,
    *,
    spectral_gamma: float = 1.0,
    taper_fraction: float = 0.0,
    return_gradient: bool = False,
    eps: float = 1.0e-15,
) -> Dict[str, Any]:
    r"""Combine relative squared L2 and a spectral-shape penalty.

    For the windowed and optionally tapered signals ``d`` and ``p``:

    .. math::

        J_\gamma = \frac{\|d-p\|_2^2}{\|d\|_2^2}
        + \gamma D_f^2,

    where ``D_f^2 = 1 - sum(|FFT(d)| |FFT(p)|) / (||d|| ||p||)``
    is the squared Hellinger distance between normalised spectral
    energies.

    gamma=0: relative squared L2 objective.
    gamma=1: relative squared L2 plus spectral-shape distance.

    The returned gradient is that of 0.5 * J_gamma with respect to
    the full predicted trace, as required by the adjoint inversion.
    """

    observed = np.asarray(observed_waveform, dtype=float).reshape(-1)
    predicted = np.asarray(predicted_waveform, dtype=float).reshape(-1)

    if observed.size != predicted.size:
        raise ValueError(
            "observed and predicted waveforms must have equal size")

    gamma = float(spectral_gamma)
    taper = float(taper_fraction)

    if not np.isfinite(gamma) or gamma < 0.0:
        raise ValueError("spectral_gamma must be finite and non-negative")

    if not np.isfinite(taper) or not 0.0 <= taper <= 1.0:
        raise ValueError("taper_fraction must lie in [0, 1]")

    indices = _waveform_interval_indices(interval, observed.size)

    weights = taper_weights(indices.size, taper)

    data = weights * observed[indices]
    prediction = weights * predicted[indices]

    data_norm = float(np.linalg.norm(data))
    prediction_norm = float(np.linalg.norm(prediction))

    if data_norm <= eps:
        total = float(np.dot(prediction, prediction))

        result = {
            "total": total,
            "relative_l2": total,
            "amplitude_misfit": total,
            "spectral_shape_misfit": 0.0 if prediction_norm <= eps else 1.0,
            "phase_misfit": 0.0,
            "amplitude_ratio": 0.0 if prediction_norm <= eps else np.inf,
            "correlation": 0.0,
            "spectral_gamma": gamma,
        }

        if return_gradient:
            gradient = np.zeros_like(predicted)
            gradient[indices] = weights * prediction
            result["gradient_predicted"] = gradient

        return result

    residual = prediction - data

    relative_l2 = float(
        np.dot(residual, residual) / (data_norm * data_norm)
    )

    amplitude_ratio = prediction_norm / data_norm

    if prediction_norm <= eps:
        spectral_distance_squared = 1.0
        correlation = 0.0
        phase_misfit = 0.0
        spectral_gradient_window = np.zeros_like(prediction)

    else:
        data_fft = np.fft.fft(data, norm="ortho")
        prediction_fft = np.fft.fft(prediction, norm="ortho")

        data_spectral_shape = np.abs(data_fft) / data_norm
        prediction_spectral_shape = np.abs(prediction_fft) / prediction_norm

        spectral_affinity = float(
            np.dot(data_spectral_shape, prediction_spectral_shape)
        )

        spectral_affinity = float(
            np.clip(spectral_affinity, 0.0, 1.0)
        )

        spectral_distance_squared = 1.0 - spectral_affinity

        correlation = float(
            np.dot(data, prediction) / (data_norm * prediction_norm)
        )

        correlation = float(np.clip(correlation, -1.0, 1.0))

        phase_misfit = max(
            0.0,
            1.0 - correlation - spectral_distance_squared,
        )

        if return_gradient and gamma > 0.0:
            unit_phase = np.zeros_like(prediction_fft, dtype=complex)

            nonzero = np.abs(prediction_fft) > eps

            unit_phase[nonzero] = (
                prediction_fft[nonzero]
                / np.abs(prediction_fft[nonzero])
            )

            affinity_gradient = np.fft.ifft(
                data_spectral_shape * unit_phase,
                norm="ortho",
            ).real

            spectral_gradient_window = (
                spectral_affinity * prediction / prediction_norm
                - affinity_gradient
            ) / prediction_norm

        else:
            spectral_gradient_window = np.zeros_like(prediction)

    amplitude_misfit = (1.0 - amplitude_ratio) ** 2

    # NEW OBJECTIVE: relative L2 + independent spectral penalty
    total = relative_l2 + gamma * spectral_distance_squared

    result: Dict[str, Any] = {
        "total": float(total),
        "relative_l2": relative_l2,
        "amplitude_misfit": float(amplitude_misfit),
        "spectral_shape_misfit": float(spectral_distance_squared),
        "phase_misfit": float(phase_misfit),
        "amplitude_ratio": float(amplitude_ratio),
        "correlation": float(correlation),
        "spectral_gamma": gamma,
    }

    if return_gradient:
        # Gradient of 0.5 * J_gamma
        gradient_window = residual / (data_norm * data_norm)

        gradient_window += (
            0.5 * gamma * spectral_gradient_window
        )

        gradient = np.zeros_like(predicted)
        gradient[indices] = weights * gradient_window

        result["gradient_predicted"] = gradient

    return result


class _ForwardTraceComparison(NamedTuple):
    """Hold the trace comparison and its publication inputs.

    The raw trace is copied before the fit. Scaling may modify the
    synthetic trace in place. The objective dictionary is shared with
    the evaluator. The comparison converts its total to float. The scale
    retains the fit value until the modeler converts it to float during
    publication.
    """

    synthetic_waveform: np.ndarray
    raw_synthetic_waveform: np.ndarray
    scale: float
    objective: Dict[str, Any]
    misfit: float


def _compare_forward_trace(
    synthetic_waveform,
    observed_waveform,
    misfit_interval,
    *,
    normalize_waveform,
    normalization_interval,
    spectral_gamma,
    objective_taper_fraction,
    get_fit_trace_scale,
    get_waveform_objective,
) -> _ForwardTraceComparison:
    """Compare traces on the misfit window after optional amplitude fit.

    Use the normalization window for the fit when supplied and the
    misfit
    window otherwise. The returned record keeps the pre-fit copy
    alongside
    the possibly mutated synthetic trace.
    """
    raw_synthetic_waveform = synthetic_waveform.copy()

    scale = 1.0
    if normalize_waveform:
        scale_interval = (
            misfit_interval
            if normalization_interval is None
            else normalization_interval
        )
        scale = get_fit_trace_scale()(
            observed_waveform=observed_waveform,
            synthetic_waveform=synthetic_waveform,
            misfit_interval=scale_interval,
        )
        synthetic_waveform *= scale

    objective = get_waveform_objective()(
        observed_waveform,
        synthetic_waveform,
        misfit_interval,
        spectral_gamma=spectral_gamma,
        taper_fraction=objective_taper_fraction,
        eps=1.0e-12,
    )
    misfit = float(objective["total"])
    return _ForwardTraceComparison(
        synthetic_waveform, raw_synthetic_waveform, scale, objective, misfit,
    )


def _compute_waveform_misfit(
    observed_waveform: np.ndarray,
    synthetic_waveform: np.ndarray,
    misfit_interval: slice | np.ndarray,
    *,
    equal_segment_weight: bool,
    eps: float,
    get_interval_indices,
    get_waveform_objective,
) -> float:
    """Evaluate relative squared L2 plus the spectral-shape penalty.

    Equal segment weighting averages the full objective of each
    contiguous
    block. Resolve the evaluator for each objective call.
    """

    def _split_into_segments(idxs: np.ndarray) -> list[np.ndarray]:
        """Split an index array into a list of contiguous blocks."""
        idxs = np.sort(np.unique(idxs))
        gaps = np.where(np.diff(idxs) > 1)[0]
        return np.split(idxs, gaps + 1)

    if synthetic_waveform.ndim != 1 or observed_waveform.ndim != 1:
        raise ValueError("Waveforms must be 1‑D arrays")
    if synthetic_waveform.size != observed_waveform.size:
        raise ValueError(
            "Synthetic and observed waveforms must have same length")
    idx = get_interval_indices()(
        misfit_interval,
        observed_waveform.size,
    )

    if equal_segment_weight:
        values = []
        for segment in _split_into_segments(idx):
            values.append(
                get_waveform_objective()(
                    observed_waveform,
                    synthetic_waveform,
                    segment,
                    spectral_gamma=1.0,
                    eps=eps,
                )["total"]
            )
        return float(np.mean(values))

    return float(
        get_waveform_objective()(
            observed_waveform,
            synthetic_waveform,
            idx,
            spectral_gamma=1.0,
            eps=eps,
        )["total"]
    )


def fit_trace_scale(
    observed_waveform: np.ndarray,
    synthetic_waveform: np.ndarray,
    misfit_interval,
    eps: float = 1e-12,
    nonnegative: bool = True,
) -> float:
    if isinstance(misfit_interval, slice):
        d = observed_waveform[misfit_interval]
        s = synthetic_waveform[misfit_interval]
    else:
        interval = np.asarray(misfit_interval)
        if interval.dtype == np.bool_:
            mask = interval.reshape(-1)
            if mask.size != np.asarray(observed_waveform).size:
                raise ValueError(
                    "a boolean misfit_interval must match the waveform length"
                )
            d = observed_waveform[mask]
            s = synthetic_waveform[mask]
        else:
            idx = interval.astype(int, copy=False).reshape(-1)
            d = observed_waveform[idx]
            s = synthetic_waveform[idx]

    scale = float(np.dot(d, s) / (np.dot(s, s) + eps))
    return max(0.0, scale) if nonnegative else scale


def fit_spectral_amplitude_scale(
    observed_waveform: np.ndarray,
    synthetic_waveform: np.ndarray,
    observed_time: np.ndarray,
    misfit_interval,
    *,
    fmin: float | None = None,
    fmax: float | None = None,
    eps: float = 1e-12,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Least-squares optimal scalar a for the amplitude spectrum:
        min_a || |D(f)| - a |S(f)| ||_2^2

    Returns
    -------
    scale : float
        Optimal spectral amplitude scale.
    freqs : ndarray
        Frequencies kept in the selected band.
    amp_obs : ndarray
        Observed amplitude spectrum on that band.
    amp_syn : ndarray
        Synthetic amplitude spectrum on that band.
    """
    if isinstance(misfit_interval, slice):
        d = observed_waveform[misfit_interval]
        s = synthetic_waveform[misfit_interval]
        t = observed_time[misfit_interval]
    else:
        idx = np.asarray(misfit_interval, dtype=int)
        d = observed_waveform[idx]
        s = synthetic_waveform[idx]
        t = observed_time[idx]

    if d.size < 2:
        raise ValueError("Misfit interval too short for spectral analysis.")

    dt = float(np.mean(np.diff(t)))
    freqs = np.fft.rfftfreq(d.size, d=dt)

    D = np.fft.rfft(d)
    S = np.fft.rfft(s)

    amp_obs = np.abs(D)
    amp_syn = np.abs(S)

    band = np.ones_like(freqs, dtype=bool)
    if fmin is not None:
        band &= freqs >= fmin
    if fmax is not None:
        band &= freqs <= fmax

    freqs = freqs[band]
    amp_obs = amp_obs[band]
    amp_syn = amp_syn[band]

    scale = np.dot(amp_obs, amp_syn) / (np.dot(amp_syn, amp_syn) + eps)

    return scale, freqs, amp_obs, amp_syn


def compute_log_spectral_amplitude_misfit(
    observed_waveform: np.ndarray,
    synthetic_waveform: np.ndarray,
    observed_time: np.ndarray,
    misfit_interval,
    *,
    fmin: float | None = None,
    fmax: float | None = None,
    fit_scale: bool = False,
    eps: float = 1e-12,
) -> float:
    """
    Band-limited log-spectral-amplitude misfit.

    If fit_scale=True, first computes the optimal scalar a such that
        |D(f)| ≈ a |S(f)|
    in least-squares sense, then compares log-amplitudes.

    Misfit:
        sum_f [ log(|D(f)|+eps) - log(a|S(f)|+eps) ]^2
    """
    if fit_scale:
        scale, freqs, amp_obs, amp_syn = fit_spectral_amplitude_scale(
            observed_waveform=observed_waveform,
            synthetic_waveform=synthetic_waveform,
            observed_time=observed_time,
            misfit_interval=misfit_interval,
            fmin=fmin,
            fmax=fmax,
            eps=eps,
        )
    else:
        if isinstance(misfit_interval, slice):
            d = observed_waveform[misfit_interval]
            s = synthetic_waveform[misfit_interval]
            t = observed_time[misfit_interval]
        else:
            idx = np.asarray(misfit_interval, dtype=int)
            d = observed_waveform[idx]
            s = synthetic_waveform[idx]
            t = observed_time[idx]

        if d.size < 2:
            raise ValueError(
                "Misfit interval too short for spectral analysis.")

        dt = float(np.mean(np.diff(t)))
        freqs = np.fft.rfftfreq(d.size, d=dt)

        D = np.fft.rfft(d)
        S = np.fft.rfft(s)

        amp_obs = np.abs(D)
        amp_syn = np.abs(S)

        band = np.ones_like(freqs, dtype=bool)
        if fmin is not None:
            band &= freqs >= fmin
        if fmax is not None:
            band &= freqs <= fmax

        amp_obs = amp_obs[band]
        amp_syn = amp_syn[band]
        scale = 1.0

    log_obs = np.log(amp_obs + eps)
    log_syn = np.log(scale * amp_syn + eps)

    return float(np.sum((log_obs - log_syn) ** 2))


def compute_combined_initial_model_misfit(
    observed_waveform: np.ndarray,
    synthetic_waveform: np.ndarray,
    observed_time: np.ndarray,
    misfit_interval,
    *,
    alpha_time: float = 1.0,
    beta_spec: float = 0.1,
    time_fit_scale: bool = True,
    spec_fit_scale: bool = False,
    fmin: float | None = None,
    fmax: float | None = None,
    eps: float = 1e-12,
) -> tuple[float, float, float, float]:
    """
    Combined misfit for global / initial homogeneous-model search.

    Returns
    -------
    total_misfit : float
    time_misfit  : float
    spec_misfit  : float
    time_scale   : float
    """
    syn_for_time = synthetic_waveform.copy()

    if time_fit_scale:
        time_scale = fit_trace_scale(
            observed_waveform=observed_waveform,
            synthetic_waveform=syn_for_time,
            misfit_interval=misfit_interval,
            eps=eps,
        )
        syn_for_time *= time_scale
    else:
        time_scale = 1.0

    if isinstance(misfit_interval, slice):
        time_misfit = float(np.linalg.norm(
            observed_waveform[misfit_interval] - syn_for_time[misfit_interval]
        ))
    else:
        idx = np.asarray(misfit_interval, dtype=int)
        time_misfit = float(np.linalg.norm(
            observed_waveform[idx] - syn_for_time[idx]
        ))

    spec_misfit = compute_log_spectral_amplitude_misfit(
        observed_waveform=observed_waveform,
        synthetic_waveform=synthetic_waveform,
        observed_time=observed_time,
        misfit_interval=misfit_interval,
        fmin=fmin,
        fmax=fmax,
        fit_scale=spec_fit_scale,
        eps=eps,
    )

    total_misfit = alpha_time * time_misfit + beta_spec * spec_misfit

    return total_misfit, time_misfit, spec_misfit, time_scale


def fit_density_trace_scale(
    observed_waveform,
    synthetic_waveform,
    misfit_interval,
    *,
    taper_fraction=0.0,
):
    """Fit the scalar against the same weighted L2 as the adjoint."""
    if not taper_fraction:
        return fit_trace_scale(
            observed_waveform, synthetic_waveform, misfit_interval
        )
    ii = _waveform_interval_indices(misfit_interval, len(observed_waveform))
    weights = taper_weights(len(ii), float(taper_fraction))
    return fit_trace_scale(
        weights * np.asarray(observed_waveform)[ii],
        weights * np.asarray(synthetic_waveform)[ii],
        slice(None),
    )


def noise_metrics(
    a, b, signal_mask, noise_mask, signal_weights, noise_weights, gamma, taper
):
    names = (
        "J_noise_relative",
        "noise_relative_l2",
        "signal_delta_energy",
        "signal_energy_previous",
        "noise_delta_energy",
        "noise_energy_previous",
        "noise_energy_current",
        "J_noise_equivalent_signal_L2",
        "signal_minus_noise_L2",
        "difference_power_ratio",
    )
    result = dict.fromkeys(names)
    result["noise_status"] = "disabled"
    if noise_mask is None:
        return result
    if not all(
        np.all(np.isfinite(x[m]))
        for x in (a, b)
        for m in (signal_mask, noise_mask)
    ):
        result["noise_status"] = "nonfinite_signal_or_noise"
        return result
    s0, s1 = signal_weights * a[signal_mask], signal_weights * b[signal_mask]
    n0, n1 = noise_weights * a[noise_mask], noise_weights * b[noise_mask]
    es, en0, en1 = float(s0 @ s0), float(n0 @ n0), float(n1 @ n1)
    ds, dn = s1 - s0, n1 - n0
    es_delta, en_delta = float(ds @ ds), float(dn @ dn)
    result.update(
        signal_delta_energy=es_delta,
        signal_energy_previous=es,
        noise_delta_energy=en_delta,
        noise_energy_previous=en0,
        noise_energy_current=en1,
    )
    if es <= 1e-30 or en0 <= 1e-30 or en1 <= 1e-30:
        result["noise_status"] = "zero_signal_or_noise_energy"
        return result
    raw = relative_waveform_objective(
        a, b, noise_mask, spectral_gamma=gamma, taper_fraction=taper
    )
    factor = float(signal_weights @ signal_weights) / float(
        noise_weights @ noise_weights
    )
    equivalent = factor * en_delta / es
    result.update(
        J_noise_relative=float(raw["total"]),
        noise_relative_l2=float(raw["relative_l2"]),
        J_noise_equivalent_signal_L2=equivalent,
        signal_minus_noise_L2=es_delta / es - equivalent,
        difference_power_ratio=(
            None if en_delta <= 1e-30 else es_delta / (factor * en_delta)
        ),
        noise_status="ok",
    )
    return result
