"""Prepare and execute one local inversion from an accepted model."""

from collections import Counter
from collections.abc import Callable, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

import numpy as np

from lab_uw.data_io.ultrasonic import UltrasonicDataHandler
from lab_uw.modeling.geometry import compute_dds_travel_time
from lab_uw.modeling.modeler import UltrasonicModeler


def build_local_inversion_lanes(
    paired_rows: Sequence,
    remaining_positions: list[int],
    anchor_stride: int,
) -> list[list[int]]:
    """Split valid records into interlaced chains separated by a fixed stride."""

    if anchor_stride < 1:
        raise ValueError("local_anchor_stride must be at least 1")

    valid_positions = [
        position
        for position in remaining_positions
        if np.isfinite(getattr(paired_rows[position], "Index", np.nan))
    ]
    return [
        valid_positions[offset::anchor_stride]
        for offset in range(min(anchor_stride, len(valid_positions)))
    ]


def _record_candidate(accepted, assembly, current_grid, resume):
    """Keep exact restarts on their saved mesh and adapt fresh DDS problems once."""
    if resume is not None or accepted.medium is None:
        if list(accepted.sample_dimensions) != list(assembly["sample_dimensions"]):
            raise ValueError("Geometry change requires a prepared physical DDS")
        candidate = deepcopy(accepted)
    else:
        medium = accepted.medium.with_gouge_thicknesses(
            assembly["gouge_thickness_1"], assembly["gouge_thickness_2"]
        )
        candidate = accepted.with_medium(medium, hysteresis_grid=current_grid)
    candidate.assembly_dict = deepcopy(assembly)
    candidate.observed_waveform = accepted.observed_waveform.copy()
    candidate.model_reuse_diagnostics = None
    if resume is None:
        vars(candidate).pop("_restart_material_velocity_bounds", None)
        candidate.optimization_resume_state = None
        candidate.local_inversion_history = []
        candidate.local_stop_diagnostics = None
    else:
        candidate._restart_material_velocity_bounds = (
            candidate.material_velocity_bounds_cm_us
        )
    return candidate


def _record_observation(simulation, assembly_dict, params):
    """Select the observed trace and retain the acquisition clock and identity."""
    return UltrasonicDataHandler(
        simulation.observed_waveform,
        dict(
            time_ax_waveform=simulation.observed_time,
            time_ax_waveform_unit="us",
            rec_n=assembly_dict.get("rec_n"),
            idx_wave=assembly_dict["idx_wave"],
            channel_name=assembly_dict.get("wave_type"),
            acquisition_time_s=assembly_dict.get("uw_acquisition_time_s"),
            frequency_min_mhz=params.get("frequency_min"),
            frequency_cutoff_mhz=params["frequency_cutoff"],
        ),
    )


def local_refine_waveform(
    outfile_name: str,
    params: Dict[str, Any],
    assembly_dict: Dict[str, Any],
    simulation: UltrasonicModeler,
    stf_handler: UltrasonicDataHandler,
    *,
    current_grid=None,
) -> dict[str, Any]:
    """Prepare an independent record before either reuse or local inversion."""
    from lab_uw.inversion.local_setup import (
        MaterialInversionConfig,
        configure_local_optimizer,
    )
    from lab_uw.inversion.medium_properties import (
        MaterialInversion,
        material_constraints,
    )

    accepted = simulation
    if (
        params.get("_adaptive_reuse")
        and params.get("_adaptive_resume_monitor") is not None
    ):
        raise ValueError("A skipped record cannot resume an optimizer")
    simulation = _record_candidate(
        accepted, assembly_dict, current_grid, params.get("_adaptive_resume_monitor")
    )
    if params.get("_adaptive_reuse", False):
        from lab_uw.execution.reuse import reuse_without_forward

        settings = MaterialInversionConfig.from_experiment(params, iterations=0)
        _, _, bounds = material_constraints(simulation, settings)
        simulation.material_velocity_bounds_cm_us = bounds
        reuse_without_forward(simulation, assembly_dict, params, accepted, settings)
        local_spectral_result = None
    else:
        objective, misfit_interval = _local_window(
            simulation, stf_handler, assembly_dict, params
        )
        settings = MaterialInversionConfig.from_experiment(params, objective=objective)
        observation = _record_observation(simulation, assembly_dict, params)
        inversion = MaterialInversion(
            simulation, observation, misfit_interval, settings
        )
        simulation.misfit_interval = misfit_interval
        configure_local_optimizer(simulation, params)
        inversion.run_local()
        if inversion.diagnostics["reason"] == "numerical_failure":
            raise FloatingPointError("Local material optimizer failed")
        local_spectral_result = _local_products(
            simulation, params, assembly_dict, outfile_name
        )

    # Only arrival-time prediction uses means. The donor retains all nodes.
    model = simulation.velocity_model_handler
    idx_dict = model.idx_dict
    for layer_number in (1, 2):
        layer_indices = idx_dict[f"gouge_{layer_number}"]
        assembly_dict[f"gouge_velocity_{layer_number}"] = float(
            np.mean(model.velocity_array[layer_indices])
        )
        assembly_dict[f"gouge_damping_{layer_number}"] = float(
            np.mean(model.damping_array[layer_indices])
        )

    simulation.assembly_dict = deepcopy(assembly_dict)
    return {
        "best_gouge_velocity": assembly_dict["gouge_velocity_1"],
        "best_gouge_damping": assembly_dict["gouge_damping_1"],
        "local_spectral_diagnostics": local_spectral_result,
        "simulation_handler": simulation,
    }


def _local_products(simulation, params, assembly_dict, outfile_name):
    """Render requested comparison and profile diagnostics for the accepted record."""
    plot_save_interval = params["plot_save_interval"]
    outdir_path_image = params["outdir_path_image"]
    plot_sequence_index = int(
        assembly_dict.get(
            "_local_plot_counter",
            assembly_dict["idx_wave"],
        )
    )

    comparisons = params.get("plot_waveform_comparisons", True)
    profiles = params.get("plot_material_profiles", True)
    convergence = params.get("plot_local_convergence", True)
    save_plot = (
        comparisons or profiles or convergence
    ) and plot_sequence_index % plot_save_interval == 0
    local_output_path = (
        Path(outdir_path_image) / outfile_name / "local_inversion"
        if save_plot
        else None
    )
    # Retain the scalar even when figures are disabled for this record.
    local_spectral_result = None
    if params["local_spectral_diagnostics_enabled"]:
        diagnostic = simulation.write_direct_arrival_spectral_diagnostics
        local_spectral_result = diagnostic(
            output_directory=None,
            frequency_min_mhz=float(params.get("frequency_min", 0.0)),
            frequency_max_mhz=float(params["frequency_cutoff"]),
        )
        distance = local_spectral_result["recorded_vs_simulated_distance"]
        print(
            "post-local direct-arrival spectral shape distance: "
            f"Df={distance:.4f} "
            f"over {local_spectral_result['frequency_min_mhz']:.2f}-"
            f"{local_spectral_result['frequency_max_mhz']:.2f} MHz"
        )

    if save_plot:
        from lab_uw.visualization.inversion import plot_live_local_result

        plot_live_local_result(
            simulation,
            assembly_dict,
            local_spectral_result,
            local_output_path,
            comparisons=comparisons,
            profiles=profiles,
            convergence=convergence,
        )

    return local_spectral_result


def adaptive_dispatch(run_workers: Callable, params: dict) -> tuple[Callable, Callable]:
    """Bind the existing scheduler only for independent adaptive jobs."""
    from functools import partial

    from . import independent, sequential
    from .selection import is_independent

    if is_independent(params):
        return (
            partial(independent.run_sequence, run_workers=run_workers),
            partial(independent.resume_file, run_workers=run_workers),
        )
    return sequential.run_sequence, sequential.resume_file


def _paired_position_lookup(paired_rows) -> dict[int, int]:
    """Map the persisted waveform index to its current paired-row position."""

    lookup = {}
    for position, row in enumerate(paired_rows):
        if not np.isfinite(getattr(row, "Index", np.nan)):
            continue
        waveform_index = int(row.uw_idx)
        if waveform_index in lookup:
            raise RuntimeError(
                f"paired table contains duplicate uw_idx={waveform_index}"
            )
        lookup[waveform_index] = position
    return lookup


def _infer_resume_anchor_stride(
    checkpoints: dict[int, dict],
    configured_stride: int,
) -> int:
    """Recover the scientific lane stride used by a legacy pickle."""

    stored_values = {
        int(row["local_anchor_stride"])
        for row in checkpoints.values()
        if row.get("local_anchor_stride") is not None
    }
    if len(stored_values) > 1:
        raise RuntimeError(
            "pickle contains incompatible local_anchor_stride values: "
            f"{sorted(stored_values)}"
        )
    if stored_values:
        return stored_values.pop()

    positions = list(checkpoints)
    positive_steps = [b - a for a, b in zip(positions, positions[1:]) if b > a]
    if not positive_steps:
        return configured_stride

    counts = Counter(positive_steps)
    inferred_stride, occurrences = counts.most_common(1)[0]
    # A single positive jump may merely be the boundary between asynchronously
    # returned lanes.  Require repeated evidence before overriding the config.
    if occurrences < 2:
        return configured_stride
    return int(inferred_stride)


def _positioned_checkpoints(global_row, local_rows, lookup):
    global_index = int(global_row["idx_wave"])
    if global_index not in lookup:
        raise RuntimeError(
            "global pickle row does not belong to the current input data: "
            f"idx_wave={global_index}"
        )

    by_position = {}
    for row in local_rows:
        index = int(row["idx_wave"])
        if index not in lookup:
            raise RuntimeError(
                "local pickle row does not belong to the current input data: "
                f"idx_wave={index}"
            )
        position = lookup[index]
        if position in by_position:
            raise RuntimeError(
                "pickle contains duplicate local inversion for paired "
                f"position {position}, idx_wave={index}"
            )
        by_position[position] = row
    return lookup[global_index], by_position


def _plan_resume_lanes(lanes, completed, anchor_position):
    """Validate lane prefixes and identify the checkpoints required to continue."""
    specs = []
    expected = {anchor_position}
    for lane_id, lane in enumerate(lanes):
        expected.update(lane)
        prefix = next(
            (index for index, position in enumerate(lane) if position not in completed),
            len(lane),
        )
        after_gap = [position for position in lane[prefix:] if position in completed]
        if after_gap:
            raise RuntimeError(
                "pickle has a gap inside continuation lane "
                f"{lane_id + 1}: completed positions after the gap are "
                f"{after_gap[:10]}"
            )
        if prefix == len(lane):
            continue
        predecessor = lane[prefix - 1] if prefix else anchor_position
        specs.append(
            {
                "lane_id": lane_id,
                "positions": lane[prefix:],
                "predecessor": predecessor,
            }
        )

    unexpected = set(completed) - expected
    if unexpected:
        raise RuntimeError(
            "pickle contains local rows outside the reconstructed lanes: "
            f"{sorted(unexpected)[:10]}"
        )
    return specs, len(expected)


def plan_saved_lanes(
    global_row: dict, local_rows: list[dict], paired_rows: Sequence, params: dict
) -> tuple[int, dict[int, dict], list[dict], int, dict]:
    """Resolve saved positions, missing lane suffixes and their seed positions."""
    lookup = _paired_position_lookup(paired_rows)
    anchor, completed = _positioned_checkpoints(global_row, local_rows, lookup)
    stride = int(params.get("local_anchor_stride", 10))
    resume_stride = _infer_resume_anchor_stride(completed, stride)
    if resume_stride != stride:
        print(
            "resume: existing pickle was generated with "
            f"local_anchor_stride={resume_stride}; overriding the current "
            f"value {stride} only for this file",
            flush=True,
        )
    resume_params = dict(params, local_anchor_stride=resume_stride)

    lanes = build_local_inversion_lanes(
        paired_rows, list(range(anchor + 1, len(paired_rows))), resume_stride
    )
    lane_specs, total = _plan_resume_lanes(lanes, completed, anchor)
    return anchor, completed, lane_specs, total, resume_params


def _local_window(simulation, stf_handler, assembly_dict, params):
    """Apply the direct window or the selected adaptive gate interval."""
    from lab_uw.processing.windows import (
        local_direct_window,
        local_objective_settings,
    )

    objective = local_objective_settings(stf_handler, params)
    misfit_interval, _ = local_direct_window(
        simulation.observed_time,
        assembly_dict,
        stf_handler,
        params,
        compute_dds_travel_time,
        window=objective["window"],
    )
    # Adaptive data gate is calibrated on one fixed signal window.
    # Use EXACTLY that window for each local objective as well.
    adaptive = params["adaptive_inversion"]
    if (
        adaptive["enabled"]
        and (
            adaptive["signal_window_source"] == "local"
            or adaptive["signal_window_us"] is not None
        )
        and hasattr(simulation, "adaptive_signal_mask")
    ):
        misfit_interval = np.flatnonzero(simulation.adaptive_signal_mask)
        if misfit_interval.size == 0:
            raise ValueError("Adaptive signal window is empty")
    return objective, misfit_interval
