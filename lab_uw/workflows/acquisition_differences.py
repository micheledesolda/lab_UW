"""Compare selected successive recorded waves before any parameter
search.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from lab_uw.execution.selection import trace_index
from lab_uw.inversion.objective import (
    noise_metrics,
    relative_waveform_objective,
)
from lab_uw.processing.windows import (
    initial_gate_window,
    noise_window,
    taper_weights,
)
from lab_uw.visualization.inspection import plot_acquisition_differences


def _record(row):
    for name in ("records_na", "Index"):
        value = getattr(row, name, np.nan)
        if np.isfinite(value):
            return int(value)
    return None


def compare_selected(
    *,
    paired,
    observed_waveform_data,
    waveform_metadata,
    params,
    assembly_dict,
    infile_path,
    update_assembly,
    predict_windows,
):
    """Return True only when diagnostic-only mode requests skipping
    inversion.
    """
    settings = params.get("wave_difference_diagnostic", {})
    if not settings.get("enabled", False):
        return False
    time = np.asarray(waveform_metadata["time_ax_waveform"], dtype=float)
    data = np.asarray(observed_waveform_data)
    if (
        time.ndim != 1
        or not np.all(np.isfinite(time))
        or np.any(np.diff(time) <= 0)
    ):
        raise ValueError("Asse temporale delle onde non valido.")
    if data.ndim != 2 or data.shape[1] != len(time):
        raise ValueError(
            "Le onde devono avere forma (numero_onde, numero_campioni)."
        )
    if not {"uw_idx", "uw_time_s"}.issubset(paired.columns):
        raise ValueError(
            "Manca l'associazione temporale fra onde e dato meccanico."
        )
    ordered = paired.sort_values(["uw_time_s", "uw_idx"], kind="stable")
    rows = list(ordered.itertuples(index=False))
    if not rows:
        print("Differenze fra onde: nessuna onda selezionata.", flush=True)
        return bool(settings.get("only", False))
    indices = [trace_index(row) for row in rows]
    if (
        len(indices) != len(set(indices))
        or min(indices) < 0
        or max(indices) >= len(data)
    ):
        raise ValueError("Indici delle onde duplicati o esterni ai dati.")
    acquisition_times = np.asarray(
        [row.uw_time_s for row in rows], dtype=float
    )
    if not np.all(np.isfinite(acquisition_times)) or np.any(
        np.diff(acquisition_times) <= 0
    ):
        raise ValueError("Tempi di acquisizione duplicati o non crescenti.")
    mask, origin = initial_gate_window(
        rows,
        time,
        params,
        assembly_dict,
        settings,
        update_assembly=update_assembly,
        predict_windows=predict_windows,
    )
    noise_mask, noise_origin = noise_window(time, mask, settings)
    gamma = settings.get("spectral_gamma")
    gamma = float(
        params.get("local_spectral_gamma", 1.0) if gamma is None else gamma
    )
    taper = settings.get("taper_fraction")
    taper = float(
        params.get("local_objective_taper_fraction", 0.0)
        if taper is None
        else taper
    )
    if (
        not np.isfinite(gamma)
        or gamma < 0
        or not np.isfinite(taper)
        or not 0 <= taper <= 1
    ):
        raise ValueError("Gamma o taper non validi per il confronto fra onde.")
    fields = [
        "previous_rec_n",
        "current_rec_n",
        "previous_uw_idx",
        "current_uw_idx",
        "previous_time_s",
        "current_time_s",
        "delta_time_s",
        "J_between_successive",
        "relative_l2",
        "amplitude_misfit",
        "spectral_shape_misfit",
        "phase_misfit",
        "status",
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
        "noise_status",
    ]
    results = []
    weights = taper_weights(np.count_nonzero(mask), taper)
    noise_weights = (
        None
        if noise_mask is None
        else taper_weights(np.count_nonzero(noise_mask), taper)
    )
    for position in range(1, len(rows)):
        previous, current = rows[position - 1], rows[position]
        a = np.asarray(data[trace_index(previous)], dtype=float)
        b = np.asarray(data[trace_index(current)], dtype=float)
        status = "ok"
        if not np.all(np.isfinite(a[mask])) or not np.all(
            np.isfinite(b[mask])
        ):
            values = {}
            status = "nonfinite_data_in_window"
        else:
            # Zero reference energy has no relative distance.
            if np.linalg.norm(weights * a[mask]) <= 1e-15:
                values = {}
                status = "zero_previous_wave_energy"
            else:
                values = relative_waveform_objective(
                    a, b, mask, spectral_gamma=gamma, taper_fraction=taper
                )
        noise = noise_metrics(
            a, b, mask, noise_mask, weights, noise_weights, gamma, taper
        )
        results.append(
            {
                "previous_rec_n": _record(previous),
                "current_rec_n": _record(current),
                "previous_uw_idx": int(previous.uw_idx),
                "current_uw_idx": int(current.uw_idx),
                "previous_time_s": float(previous.uw_time_s),
                "current_time_s": float(current.uw_time_s),
                "delta_time_s": float(current.uw_time_s - previous.uw_time_s),
                "J_between_successive": values.get("total"),
                "relative_l2": values.get("relative_l2"),
                "amplitude_misfit": values.get("amplitude_misfit"),
                "spectral_shape_misfit": values.get("spectral_shape_misfit"),
                "phase_misfit": values.get("phase_misfit"),
                "status": status,
                **noise,
            }
        )
        if position % 2000 == 0:
            print(
                f"Differenze fra onde: {position}/{len(rows)-1} coppie.",
                flush=True,
            )
    output = Path(params["outdir_path_l2norm"]) / "wave_differences"
    output.mkdir(parents=True, exist_ok=True)
    stem = Path(infile_path).name.split(".")[0]
    # Keep earlier exports across parameter and selection changes.
    prefix = output / stem
    counter = 1
    while (
        prefix.with_name(prefix.name + "_successive.png").exists()
        or prefix.with_suffix(".csv").exists()
        or prefix.with_suffix(".json").exists()
    ):
        prefix = output / f"{stem}_{counter:03d}"
        counter += 1
    with prefix.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    summary = {
        "schema": 2,
        "input_name": Path(infile_path).name,
        "wave_type": assembly_dict.get("wave_type"),
        "selected_waveforms": len(rows),
        "compared_pairs": len(results),
        "valid_pairs": sum(r["status"] == "ok" for r in results),
        "time_interval_s": [
            float(acquisition_times[0]),
            float(acquisition_times[-1]),
        ],
        "window_us": [float(time[mask][0]), float(time[mask][-1])],
        "window_origin": origin,
        "window_indices": np.flatnonzero(mask).tolist(),
        "spectral_gamma": gamma,
        "taper_fraction": taper,
        "formula": (
            "J_gamma(d_previous, d_current), using the original"
            " relative_waveform_objective"
        ),
        "normalization": (
            "previous waveform energy; original gamma-dependent objective; no"
            " amplitude refit"
        ),
        "time_coordinate": (
            "uw_time_s synchronized with mechanical experiment; value assigned"
            " to the later waveform"
        ),
        "selection": (
            "records retained by the initial adaptive preselection"
            if params.get("_adaptive_preselection") is not None else
            "all mechanically selected records, before SNR filtering and"
            " before worker chains"
        ),
        "diagnostic_only": bool(settings.get("only", False)),
        "adaptive_inversion_implemented": bool(
            params.get("adaptive_inversion", {}).get("enabled", False)
        ),
    }
    summary["noise"] = {
        "window_us": (
            None
            if noise_mask is None
            else [float(time[noise_mask][0]), float(time[noise_mask][-1])]
        ),
        "window_origin": noise_origin,
        "window_indices": (
            [] if noise_mask is None else np.flatnonzero(noise_mask).tolist()
        ),
        "signal_samples": int(np.count_nonzero(mask)),
        "noise_samples": (
            0 if noise_mask is None else int(np.count_nonzero(noise_mask))
        ),
        "squared_weight_ratio": (
            None
            if noise_mask is None
            else float(weights @ weights)
            / float(noise_weights @ noise_weights)
        ),
        "valid_pairs": sum(r["noise_status"] == "ok" for r in results),
        "equivalent_noise_formula": (
            "(||wS||²/||wN||²) * ||wN*(n_current-n_previous)||² /"
            " ||wS*d_previous||²"
        ),
        "interpretation": (
            "Estimated L2 contribution if noise difference power is comparable"
            " before and during the direct arrival. This is not a significance"
            " threshold or an exact noise subtraction. Filtering may correlate"
            " samples and waveforms."
        ),
        "gamma_note": (
            "Equivalent noise is an L2 energy diagnostic; it is directly"
            " comparable to J_gamma only for gamma=1."
        ),
    }
    prefix.with_suffix(".json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    if settings.get("plot_comparisons", True):
        plot_acquisition_differences(
            results,
            time,
            data[indices[0]],
            data[indices[-1]],
            mask,
            gamma,
            assembly_dict.get("wave_type"),
            prefix,
            noise_mask,
        )
    print(
        f"Differenze fra onde: {len(rows)} onde, {len(results)} coppie;"
        f" gamma={gamma:g}; finestra [{time[mask][0]:g}, {time[mask][-1]:g}]"
        f" µs.\nCartella: {output}",
        flush=True,
    )
    return bool(settings.get("only", False))
