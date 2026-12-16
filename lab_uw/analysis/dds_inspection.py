"""Inspect the exact prepared records selected for DDS inversion."""

import csv
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np

from lab_uw.configuration.inspection import InspectionConfig, Picking
from lab_uw.data_io.ultrasonic import UltrasonicDataHandler
from lab_uw.processing.windows import (
    global_direct_window,
    sample_interval_mask,
)
from lab_uw.visualization.inspection import plot_inspection_overview
from lab_uw.visualization.ultrasonic import inspection_plotter

DDS_IMAGE_TYPES = (
    "full_record_examples",
    "direct_waveforms",
    "direct_amplitude_maps",
    "direct_spectrum_maps",
    "direct_spectrum_examples",
)


_EXPLICIT_WINDOW_MARGIN_IN_SAMPLES = 1 + 1e-6
_DDS_SPECTRAL_TAPER_FRACTION = 0.10
_DDS_SPECTRAL_ZERO_PADDING_FACTOR = 4


def _window(
    paired,
    metadata,
    params,
    assembly,
    options,
    *,
    update_assembly,
    predict_windows,
):
    explicit = options.get("window_us")
    if explicit is None:
        explicit = params.get("adaptive_inversion", {}).get("signal_window_us")
    if explicit is None:
        explicit = params.get("wave_difference_diagnostic", {}).get("window_us")
    time = np.asarray(metadata["time_ax_waveform"], dtype=float)
    if explicit is not None:
        lo, hi = map(float, explicit)
        if not np.isfinite([lo, hi]).all() or lo >= hi:
            raise ValueError("Invalid mechanical inspection window_us.")
        dt_us = float(np.median(np.diff(time)))
        tolerance = dt_us * _EXPLICIT_WINDOW_MARGIN_IN_SAMPLES
        if lo < time[0] - tolerance or hi > time[-1] + tolerance:
            raise ValueError(
                "Mechanical inspection window lies outside the samples "
                "available to the inversion."
            )
        # Match the inclusive sample mask used by the diagnostic and
        # solver.
        mask = (time >= lo) & (time <= hi)
    else:
        first = deepcopy(assembly)
        update_assembly(
            assembly_dict=first, mech_data=next(paired.itertuples(index=False))
        )
        indices = global_direct_window(time, first, params, predict_windows)
        mask = sample_interval_mask(indices, time.size)
    selected = time[mask]
    if selected.size < 4:
        raise ValueError(
            "Mechanical inspection direct window has fewer than four samples."
        )
    return float(selected[0]), float(selected[-1])


def _write_selection(
    base, infile_path, paired, raw_times, channel, window, params, channel_options
):
    indices = paired["uw_idx"].to_numpy()
    times = paired["uw_time_s"].to_numpy(dtype=float)
    record_column = "records_na" if "records_na" in paired else "Index"
    endpoints = {}
    for name, i in (("first", 0), ("last", -1)):
        endpoint = {
            "uw_idx": int(indices[i]),
            "uw_time_s": float(times[i]),
            "mechanical_time_s": float(paired["time_s"].iloc[i]),
        }
        if record_column in paired:
            value = paired[record_column].iloc[i]
            endpoint["record"] = float(value) if np.isfinite(value) else None
        endpoints[name] = endpoint
    with (base / "selected_records.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["selection_position", "input_acquisition_time_s", *paired.columns]
        )
        for i, row in enumerate(paired.itertuples(index=False, name=None)):
            writer.writerow([i, float(raw_times[indices[i]]), *row])
    summary = {
        "schema": 1,
        "input_file": str(Path(infile_path).resolve()),
        "inspection_api": "lab_uw.analysis.dds_inspection",
        "channel": channel,
        "number_of_waveforms": len(indices),
        "direct_window_us": list(window),
        **endpoints,
        "maximum_selected_index_gap": (
            int(np.diff(indices).max()) if len(indices) > 1 else 0
        ),
        "maximum_selected_time_gap_s": (
            float(np.diff(times).max()) if len(times) > 1 else 0.0
        ),
        "frequency_min_mhz": params.get("frequency_min"),
        "frequency_cutoff_mhz": params.get("frequency_cutoff"),
        "minimum_SNR_configured": params.get("minimum_SNR"),
        "stage": "after_mechanical_selection_before_SNR",
        "input_already_preprocessed": True,
        "additional_signal_filter": False,
        "SNR_selection_applied": False,
        "amplitude_normalization": False,
        "time_alignment": False,
        "spectrum_remove_mean": bool(channel_options["spectral_remove_mean"]),
        "spectrum_taper_fraction": channel_options["spectral_taper_fraction"],
        "processing_memory_mb": channel_options["processing_memory_mb"],
        "record_column": record_column,
    }
    (base / "selected_records.json").write_text(json.dumps(summary, indent=2) + "\n")


def _inspection_settings(options, params):
    budget = float(options.get("processing_memory_mb", 32))
    if not np.isfinite(budget) or budget <= 0:
        raise ValueError("processing_memory_mb must be positive.")
    block_rows = int(options.get("processing_block_rows", 128))
    if block_rows < 1:
        raise ValueError("processing_block_rows must be positive.")
    plot_settings = {
        "processing_memory_mb": budget,
        "additional_formats": (".pdf",) if options.get("save_pdf") else (),
        "dpi": int(options.get("dpi", 200)),
        "pdf_raster_dpi": 150,
        "map_max_columns": int(options.get("map_max_columns", 1600)),
        "map_max_rows": int(options.get("map_max_rows", 1024)),
    }
    channel_options = {
        "processing_memory_mb": budget,
        "processing_block_rows": block_rows,
        "number_of_example_waveforms": int(
            options.get("number_of_example_waveforms", 30)
        ),
        "example_indices": None,
        "number_of_overlay_waveforms": int(
            options.get("number_of_overlay_waveforms", 12)
        ),
        "acquisition_time_unit": "s",
        "cache_directory": None,
        "filter_order": 4,
        "freq_min": None,
        "freq_max": None,
        "spectrum_max_mhz": options.get(
            "spectrum_max_mhz", params.get("frequency_cutoff")
        ),
        "spectral_remove_mean": options.get("spectral_remove_mean", True),
        "spectral_taper_fraction": options.get(
            "spectral_taper_fraction", _DDS_SPECTRAL_TAPER_FRACTION
        ),
        "spectral_zero_padding_factor": options.get(
            "spectral_zero_padding_factor", _DDS_SPECTRAL_ZERO_PADDING_FACTOR
        ),
        "show_filter_response": False,
        "show_phase_spectrum": False,
    }
    return plot_settings, channel_options


def _output_directories(params, options, infile_path):
    subdirectory = options.get("output_subdirectory", "mechanical_selection_inspection")
    if (
        not subdirectory
        or Path(subdirectory).is_absolute()
        or len(Path(subdirectory).parts) != 1
        or subdirectory in (".", "..")
    ):
        raise ValueError(
            "Inspection output_subdirectory must be one relative folder name."
        )
    base = (
        Path(params["outdir_path_image"])
        / subdirectory
        / Path(infile_path).name.split(".")[0]
    )
    base.mkdir(parents=True, exist_ok=True)
    output_dirs = {key: base / key for key in DDS_IMAGE_TYPES}
    for directory in output_dirs.values():
        directory.mkdir(exist_ok=True)
    return base, output_dirs


def _selected_axes(observed_waveform_data, paired):
    data = np.asarray(observed_waveform_data)
    indices = np.asarray(paired["uw_idx"])
    if (
        data.ndim != 2
        or indices.ndim != 1
        or not np.issubdtype(indices.dtype, np.integer)
        or np.any(indices < 0)
        or np.any(indices >= len(data))
        or np.any(np.diff(indices) <= 0)
    ):
        raise ValueError(
            "Mechanical inspection needs increasing, unique, valid uw_idx rows."
        )
    times = np.asarray(paired["uw_time_s"], dtype=float)
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError(
            "Mechanical inspection synchronized UW times must strictly increase."
        )
    return data, indices, times


def inspect_selected(
    *,
    paired,
    observed_waveform_data,
    waveform_metadata,
    params,
    assembly_dict,
    infile_path,
    update_assembly,
    predict_windows,
) -> bool:
    """Inspect preprocessed DDS records and return the plots-only flag."""
    options = params.get("mechanical_selection_inspection", {})
    if not options.get("enabled", False):
        return False
    only = bool(options.get("only", False))
    if paired.empty:
        return only
    data, indices, times = _selected_axes(observed_waveform_data, paired)
    window = _window(
        paired,
        waveform_metadata,
        params,
        assembly_dict,
        options,
        update_assembly=update_assembly,
        predict_windows=predict_windows,
    )
    graphics, processing = _inspection_settings(options, params)
    base, output_dirs = _output_directories(params, options, infile_path)
    fallback = waveform_metadata.get("channel", "not_recorded")
    channel = str(waveform_metadata.get("channel_name", fallback))
    _write_selection(
        base,
        infile_path,
        paired,
        waveform_metadata["time_ax_acquisition"],
        channel,
        window,
        params,
        processing,
    )
    processing["windows_us"] = {channel.strip().lower(): list(window)}
    config = InspectionConfig(
        [], None, base, list(output_dirs), processing, graphics, Picking(False)
    )
    handler = UltrasonicDataHandler(data, waveform_metadata)
    records = replace(config.selection.records, indices=tuple(indices))
    with (
        handler.select_waveforms(records, synchronized_s=times) as prepared,
        inspection_plotter(
            base,
            config.output,
            config.plot_settings(Path(infile_path), channel),
            window,
            preprocessed=True,
        ) as plotter,
    ):
        plotter.products = config.products
        examples = prepared.example_records(config.selection.examples)
        plotter.plot_waveforms(prepared, prepared, examples)
        direct = prepared.window(window)
        direct.compute_spectrum(config.spectrum)
        plotter.plot_direct_arrival(direct, direct, examples)
        plotter.plot_spectra(direct, direct, examples)
        plotter.plot_amplitude_maps(direct)
        plotter.plot_spectral_maps(direct)
        plot_inspection_overview(
            direct, plotter, paired, base / "stress_and_direct_arrivals"
        )
    return only
