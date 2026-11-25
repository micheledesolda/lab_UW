"""Quantitative metrics for known-model synthetic inversion experiments."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from scipy.integrate import trapezoid

from lab_uw.inversion.objective import relative_waveform_objective
from lab_uw.processing.spectra import compare_spectral_shapes


def normalized_arrival_time(
    time_us: np.ndarray,
    waveform: np.ndarray,
    *,
    relative_threshold: float = 0.05,
) -> float:
    """Return the first amplitude crossing relative to that trace's own peak.

    The threshold is dimensionless and is evaluated separately for each
    waveform, so it never assumes a calibrated acquisition amplitude.  Direct
    absolute amplitude is used rather than a Hilbert envelope because the
    latter is non-local and can leak late reverberation energy back to the
    beginning of a finite record.
    """

    time = np.asarray(time_us, dtype=float).reshape(-1)
    trace = np.asarray(waveform, dtype=float).reshape(-1)
    if time.size != trace.size or time.size < 3:
        raise ValueError("time and waveform must be matched 1D arrays")
    threshold = float(relative_threshold)
    if not 0.0 < threshold < 1.0:
        raise ValueError("relative_threshold must lie in (0, 1)")
    amplitude = np.abs(trace)
    peak = float(np.max(amplitude))
    if peak <= 0.0:
        return float("nan")
    indices = np.flatnonzero(amplitude >= threshold * peak)
    return float(time[indices[0]]) if indices.size else float("nan")


def integrated_travel_time_us(
    spatial_axis_cm: np.ndarray,
    velocity_cm_us: np.ndarray,
) -> float:
    x = np.asarray(spatial_axis_cm, dtype=float).reshape(-1)
    velocity = np.asarray(velocity_cm_us, dtype=float).reshape(-1)
    if x.size != velocity.size or x.size < 2 or np.any(velocity <= 0.0):
        raise ValueError("invalid spatial axis or velocity profile")
    return float(trapezoid(1.0 / velocity, x))


def _profile_errors(truth_x, truth_values, recovered_x, recovered_values):
    """Interpolate onto truth nodes in the physical overlap."""
    tx, tv, rx, rv = (
        np.asarray(values, dtype=float).reshape(-1)
        for values in (truth_x, truth_values, recovered_x, recovered_values)
    )
    if tx.size != tv.size or rx.size != rv.size:
        raise ValueError("profile coordinates and values must match")
    if np.any(np.diff(tx) <= 0) or np.any(np.diff(rx) <= 0):
        raise ValueError("profile coordinates must increase")
    overlap = (tx >= rx[0]) & (tx <= rx[-1]) if rx.size else np.zeros(
        tx.size, dtype=bool,
    )
    if not np.any(overlap):
        return {"samples": 0, "interval_cm": None, "absolute_rms": None,
                "relative_l2_norm": None}
    x = tx[overlap]
    tv = tv[overlap]
    residual = np.interp(x, rx, rv) - tv
    residual_norm = float(np.linalg.norm(residual))
    norm = float(np.linalg.norm(tv))
    return {
        "samples": int(x.size),
        "interval_cm": [float(x[0]), float(x[-1])],
        "absolute_rms": float(np.sqrt(np.mean(residual ** 2))),
        "relative_l2_norm": residual_norm / norm if norm else None,
    }


def profile_relative_l2_norm(
    truth_x, truth_values, recovered_x, recovered_values,
):
    """Return relative L2 on the overlap, or None for zero truth."""
    return _profile_errors(
        truth_x, truth_values, recovered_x, recovered_values,
    )["relative_l2_norm"]


def model_validation_metrics(
    *,
    truth_simulation: Any,
    recovered_simulation: Any,
    observed_time_us: np.ndarray,
    observed_waveform: np.ndarray,
    misfit_interval: np.ndarray,
    frequency_min_mhz: float,
    frequency_max_mhz: float,
) -> dict[str, Any]:
    """Evaluate waveform, spectrum, arrival, profile and effective-property errors."""

    time = np.asarray(observed_time_us, dtype=float)
    observed = np.asarray(observed_waveform, dtype=float)
    recovered_trace = np.asarray(recovered_simulation.synthetic_waveform, dtype=float)
    objective = relative_waveform_objective(
        observed, recovered_trace, misfit_interval, spectral_gamma=0.0,
    )
    indices = np.asarray(misfit_interval, dtype=int).reshape(-1)
    spectral = compare_spectral_shapes(
        time[indices],
        observed[indices],
        time[indices],
        recovered_trace[indices],
        frequency_min_mhz=float(frequency_min_mhz),
        frequency_max_mhz=float(frequency_max_mhz),
    )

    truth_model = truth_simulation.velocity_model_handler
    recovered_model = recovered_simulation.velocity_model_handler
    truth_x = truth_simulation.grid_handler.spatial_axis
    recovered_x = recovered_simulation.grid_handler.spatial_axis
    truth_travel = integrated_travel_time_us(truth_x, truth_model.velocity_array)
    recovered_travel = integrated_travel_time_us(
        recovered_x, recovered_model.velocity_array
    )
    truth_impedance = truth_model.density_array * truth_model.velocity_array
    recovered_impedance = (
        recovered_model.density_array * recovered_model.velocity_array
    )
    observed_arrival = normalized_arrival_time(time[indices], observed[indices])
    recovered_arrival = normalized_arrival_time(
        time[indices], recovered_trace[indices]
    )

    profiles = {
        "velocity": (
            truth_model.velocity_array, recovered_model.velocity_array,
        ),
        "damping": (truth_model.damping_array, recovered_model.damping_array),
        "density": (truth_model.density_array, recovered_model.density_array),
        "impedance": (truth_impedance, recovered_impedance),
    }
    per_gouge = {}
    for name in ("gouge_1", "gouge_2"):
        ti = truth_model.idx_dict[name]
        ri = recovered_model.idx_dict[name]
        per_gouge[name] = {
            prop: _profile_errors(truth_x[ti], tv[ti], recovered_x[ri], rv[ri])
            for prop, (tv, rv) in profiles.items()
        }

    return {
        "waveform_relative_squared_l2": float(objective["relative_l2"]),
        "waveform_correlation": float(objective["correlation"]),
        "spectral_shape_distance": float(spectral.shape_distance),
        "arrival_time_observed_us": observed_arrival,
        "arrival_time_recovered_us": recovered_arrival,
        "arrival_time_error_us": float(recovered_arrival - observed_arrival),
        "truth_integrated_travel_time_us": truth_travel,
        "recovered_integrated_travel_time_us": recovered_travel,
        "integrated_travel_time_error_us": float(recovered_travel - truth_travel),
        "profile_errors_by_gouge": per_gouge,
        **{
            f"{name}_profile_relative_l2_norm": profile_relative_l2_norm(
                truth_x, tv, recovered_x, rv,
            ) for name, (tv, rv) in profiles.items()
        },
        "damping_profile_absolute_rms_cm2_us": _profile_errors(
            truth_x, truth_model.damping_array,
            recovered_x, recovered_model.damping_array,
        )["absolute_rms"],
    }



def parameter_errors(
    truth_assembly: Mapping[str, Any],
    recovered_assembly: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    units = {
        "velocity": "cm/us",
        "damping": "cm^2/us",
        "density": "g/cm^3",
        "thickness": "cm",
    }
    output = {}
    for name, unit in (
        (f"gouge_{property_name}_{layer}", unit)
        for property_name, unit in units.items()
        for layer in (1, 2)
    ):
        truth = float(truth_assembly[name])
        recovered = float(recovered_assembly[name])
        error = abs(recovered - truth)
        output[name] = {
            "unit": unit,
            "truth": truth,
            "recovered": recovered,
            "absolute_error": error,
            "relative_error": error / abs(truth) if truth else None,
        }
    return output
