# lab_uw/local_optimization_velocity_homogeneus.py

import os

if __name__ == "__main__":
    # Configure the CLI before importing plotting and numerical modules.
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["NUMBA_THREADING_LAYER"] = "workqueue"

import pickle
import queue
import time as tm
import traceback
from collections import deque
from copy import deepcopy
from functools import partial
from itertools import product
from multiprocessing import Pool, get_context
from operator import itemgetter
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np

from lab_uw.data_io.adaptive_results import (  # noqa: E402
    apply_checkpoint_runtime,
    build_global_result_row,
    build_local_result_row,
    capture_local_continuation_state,
    restore_local_continuation_state,
)
from lab_uw.data_io.ultrasonic import UltrasonicDataHandler  # noqa: E402
from lab_uw.execution.local import (  # noqa: E402
    build_local_inversion_lanes,
    local_refine_waveform,
)
from lab_uw.execution.selection import (  # noqa: E402
    select_mechanical_records,
    update_assembly_dict_with_mech_data,
)
from lab_uw.inversion.candidates import (  # noqa: E402
    build_constant_time_contrast_candidates,
    build_constant_total_thickness_candidates,
    build_joint_constant_time_candidates,
    material_candidates,
    select_thickness_minimum,
)
from lab_uw.inversion.parameters import resolve_worker_count
from lab_uw.inversion.search_profiles import joint_misfit_grid  # noqa: E402
from lab_uw.modeling.geometry import (  # noqa: E402
    block_density_from_metadata,
    compute_dds_travel_time,
    extended_dds_velocity_limits,
    legacy_dds_velocity_limits,
    predict_event_windows,
    with_common_gouge_density,
    with_dds_gouge_thicknesses,
)
from lab_uw.modeling.modeler import UltrasonicModeler  # noqa: E402
from lab_uw.processing.windows import (  # noqa: E402
    evaluate_snr,
    global_direct_window,
    sample_interval_mask,
)
from lab_uw.visualization.material_maps import (  # noqa: E402
    plot_density_search,
    plot_gouge_thickness_search,
    plot_joint_kinematic_search,
    plot_velocity_contrast_search,
)
from lab_uw.workflows.dds import (  # noqa: E402
    optional_search_inputs,
    optional_search_ppw,
    run_dds_forward,
)


def _plot_objective_maps_enabled(params):
    if "plot_objective_maps" in params:
        return params["plot_objective_maps"]
    return params.get("l2norm_plot", True)


def _global_objective_options(params: Dict[str, Any]) -> Dict[str, float]:
    """Use the existing complete waveform objective in all three global grids."""
    return {
        "spectral_gamma": float(params.get(
            "global_spectral_gamma", params["local_spectral_gamma"]
        )),
        "objective_taper_fraction": float(params.get(
            "global_objective_taper_fraction", params["local_objective_taper_fraction"]
        )),
    }


def _write_global_best_spectra(simulation, params, output_path, save_plot):
    return simulation.write_direct_arrival_spectral_diagnostics(
        output_directory=(output_path if save_plot and params.get("spectral_diagnostics_enabled", True) else None),
        frequency_min_mhz=float(params.get("frequency_min", 0.0)),
        frequency_max_mhz=float(params["frequency_cutoff"]),
    )


def set_assembly_dict_guessed_with_gouge_velocity_and_damping(
    assembly_dict: Dict[str, Any],
    gouge_velocity_tuple: Union[Tuple[float],Tuple[np.ndarray]],
    gouge_damping_tuple: Union[Tuple[float],Tuple[np.ndarray]],

) -> Dict[str, Any]:
    assembly_dict_guessed = assembly_dict.copy()
    assembly_dict_guessed["gouge_velocity_1"], assembly_dict_guessed["gouge_velocity_2"] = gouge_velocity_tuple
    assembly_dict_guessed["gouge_damping_1"], assembly_dict_guessed["gouge_damping_2"] = gouge_damping_tuple
    return assembly_dict_guessed


def plot_with_windows(time_us, waveform, windows, title="Waveform with predicted event windows"):
    time_us = np.asarray(time_us, dtype=float)
    waveform = np.asarray(waveform, dtype=float)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(time_us, waveform, lw=1)

    for name, (tmin, tmax) in windows.items():
        tmin, tmax = float(tmin), float(tmax)
        if np.isclose(tmin, tmax):
            ax.axvline(tmin, linestyle="--", linewidth=1, label=f"{name}: {tmin:.3f} µs")
        else:
            lo, hi = (min(tmin, tmax), max(tmin, tmax))
            ax.axvspan(lo, hi, alpha=0.18, label=f"{name}: [{lo:.3f}, {hi:.3f}] µs")
            ax.axvline(lo, linestyle="--", linewidth=1)
            ax.axvline(hi, linestyle="--", linewidth=1)

    ax.set_xlabel("Time [µs]")
    ax.set_ylabel("Amplitude [a.u.]")
    ax.set_title(title)
    ax.grid(True, alpha=0.2)
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.show()

# Read-only state inherited by the local-inversion worker processes.  Only the
# initializer writes this dictionary; every lane deep-copies its own model and
# assembly before starting the inversions.
_LOCAL_INVERSION_WORKER_CONTEXT: Dict[str, Any] = {}


def _initialize_local_inversion_worker(
    paired_rows,
    observed_waveform_data: np.ndarray,
    outfile_name: str,
    params: Dict[str, Any],
    assembly_seed: Dict[str, Any],
    simulation_seed: UltrasonicModeler,
    stf_handler: UltrasonicDataHandler,
) -> None:
    """Install the read-only context inherited by every local worker."""

    global _LOCAL_INVERSION_WORKER_CONTEXT
    _LOCAL_INVERSION_WORKER_CONTEXT = {
        "paired_rows": paired_rows,
        "observed_waveform_data": observed_waveform_data,
        "outfile_name": outfile_name,
        "params": params,
        "assembly_seed": assembly_seed,
        "simulation_seed": simulation_seed,
        "stf_handler": stf_handler,
    }


def _run_local_inversion_chunk(
    row_positions: list[int],
    continuation_state: Dict[str, Any] | None = None,
):
    """Invert a short consecutive part of one interlaced lane."""

    # ADAPTIVE_INDEPENDENT_WORKERS_V1
    from lab_uw.execution import independent, selection

    if selection.is_independent(_LOCAL_INVERSION_WORKER_CONTEXT["params"]):
        return independent.run_chunk(
            _LOCAL_INVERSION_WORKER_CONTEXT,
            row_positions, continuation_state,
        )

    worker_pid = os.getpid()
    chunk_label = list(row_positions)

    print(
        f"[worker {worker_pid}] starting chunk {chunk_label}",
        flush=True,
    )

    context = _LOCAL_INVERSION_WORKER_CONTEXT
    simulation = deepcopy(context["simulation_seed"])
    if continuation_state is None:
        assembly_lane = deepcopy(context["assembly_seed"])
    else:
        assembly_lane = restore_local_continuation_state(
            simulation,
            continuation_state,
        )
        if context["params"].get("global_material_mode"):
            apply_checkpoint_runtime(
                simulation, continuation_state["restart_runtime"]
            )
    chunk_results = []

    for lane_index, row_position in enumerate(row_positions, start=1):
        row = context["paired_rows"][row_position]

        update_assembly_dict_with_mech_data(
            assembly_dict=assembly_lane,
            mech_data=row,
        )

        rec_n = int(assembly_lane["rec_n"])

        print(
            f"[worker {worker_pid}] chunk {chunk_label}: "
            f"starting record {lane_index}/{len(row_positions)}, "
            f"rec_n={rec_n}",
            flush=True,
        )

        outfile_name_wave = (
            context["outfile_name"] + f"_rec_n_{rec_n}"
        )

        simulation.observed_waveform = context[
            "observed_waveform_data"
        ][int(row.uw_idx)]

        # Counter persistent within this continuation lane.
        # It is saved inside local_continuation_state and therefore survives
        # worker recycling and later resume from the pickle.
        local_plot_counter = int(
            assembly_lane.get("_local_plot_counter", 0)
        )
        assembly_lane["_local_plot_counter"] = local_plot_counter

        result_local = local_refine_waveform(
            outfile_name=outfile_name_wave,
            params=context["params"],
            assembly_dict=assembly_lane,
            simulation=simulation,
            stf_handler=context["stf_handler"],
        )

        # Prepare the counter for the next record in the same lane.
        assembly_lane["_local_plot_counter"] = local_plot_counter + 1

        accepted_simulation = result_local.get("simulation_handler")

        if accepted_simulation is None:
            print(
                f"[worker {worker_pid}] chunk {chunk_label}: "
                f"record rec_n={rec_n} skipped",
                flush=True,
            )
            continue

        simulation = accepted_simulation

        local_row = build_local_result_row(
            rec_n=rec_n,
            assembly_dict=assembly_lane,
            simulation=simulation,
            result_local=result_local,
        )
        local_row["local_anchor_stride"] = int(
            context["params"].get("local_anchor_stride", 10)
        )
        local_row["local_records_per_worker"] = int(
            context["params"].get("local_records_per_worker", 3)
        )
        chunk_results.append((row_position, local_row))

        print(
            f"[worker {worker_pid}] chunk {chunk_label}: "
            f"completed rec_n={rec_n}, "
            f"misfit={float(simulation.misfit):.6f}",
            flush=True,
        )

    print(
        f"[worker {worker_pid}] completed chunk {chunk_label}",
        flush=True,
    )

    continuation_state = capture_local_continuation_state(
        assembly_lane,
        simulation,
    )
    return chunk_label, chunk_results, continuation_state


def _run_local_inversion_chunk_process(
    result_queue,
    task_id: int,
    lane_id: int,
    chunk_index: int,
    row_positions: list[int],
    continuation_state: Dict[str, Any] | None,
) -> None:
    """Child-process wrapper that always reports Python failures to parent."""

    try:
        chunk_label, chunk_results, next_state = _run_local_inversion_chunk(
            row_positions,
            continuation_state,
        )
        message = {
            "status": "ok",
            "task_id": task_id,
            "lane_id": lane_id,
            "chunk_index": chunk_index,
            "chunk_label": chunk_label,
            "chunk_results": chunk_results,
            "continuation_state": next_state,
        }
    except BaseException:
        message = {
            "status": "error",
            "task_id": task_id,
            "lane_id": lane_id,
            "chunk_index": chunk_index,
            "chunk_label": list(row_positions),
            "traceback": traceback.format_exc(),
        }

    result_queue.put(message)
    # Ensure the feeder has written the complete message before this short-
    # lived process exits.  This avoids a successful exit with a late queue
    # payload being mistaken for a lost task by the parent.
    result_queue.close()
    result_queue.join_thread()

def _chunk_local_inversion_lane(
    row_positions: list[int],
    records_per_worker: int,
) -> list[list[int]]:
    """Split a logical continuation lane into bounded process-lifetime jobs."""

    if records_per_worker < 1:
        raise ValueError("local_records_per_worker must be at least 1")
    return [
        row_positions[start:start + records_per_worker]
        for start in range(0, len(row_positions), records_per_worker)
    ]


def _run_parallel_local_inversions(
    paired_rows,
    remaining_positions: list[int],
    observed_waveform_data: np.ndarray,
    outfile_name: str,
    params: Dict[str, Any],
    assembly_seed: Dict[str, Any],
    simulation_seed: UltrasonicModeler,
    stf_handler: UltrasonicDataHandler,
    lane_specs: list[Dict[str, Any]] | None = None,
):
    """Yield completed rows while recycling workers after short chunks.

    ``local_anchor_stride`` defines the scientific continuation chains.
    ``local_records_per_worker`` independently limits how many records one
    operating-system process may invert before its memory is released.
    """

    anchor_stride = int(params.get("local_anchor_stride", 10))
    records_per_worker = int(params.get("local_records_per_worker", 3))

    if lane_specs is None:
        lanes = build_local_inversion_lanes(
            paired_rows,
            remaining_positions,
            anchor_stride,
        )
        lane_specs = [
            {
                "lane_id": lane_id,
                "positions": lane,
                "continuation_state": None,
            }
            for lane_id, lane in enumerate(lanes)
        ]
    else:
        lane_specs = [
            {
                "lane_id": int(spec["lane_id"]),
                "positions": list(spec["positions"]),
                "continuation_state": deepcopy(
                    spec.get("continuation_state")
                ),
            }
            for spec in lane_specs
            if spec.get("positions")
        ]

    if not lane_specs:
        return

    lane_chunks = [
        _chunk_local_inversion_lane(
            spec["positions"],
            records_per_worker,
        )
        for spec in lane_specs
    ]
    total_chunks = sum(len(chunks) for chunks in lane_chunks)

    num_processes = resolve_worker_count(
        params,
        "local_inversion_workers",
        len(lane_specs),
    )

    initializer_arguments = (
        paired_rows,
        observed_waveform_data,
        outfile_name,
        params,
        deepcopy(assembly_seed),
        simulation_seed,
        stf_handler,
    )

    # if num_processes <= 1:
    #     _initialize_local_inversion_worker(*initializer_arguments)

    #     completed_chunks = 0
    #     for state_index, chunks in enumerate(lane_chunks):
    #         spec = lane_specs[state_index]
    #         lane_id = int(spec["lane_id"])
    #         continuation_state = spec["continuation_state"]
    #         for chunk_index, chunk in enumerate(chunks):
    #             (
    #                 chunk_label,
    #                 chunk_output,
    #                 continuation_state,
    #             ) = _run_local_inversion_chunk(
    #                 chunk,
    #                 continuation_state,
    #             )
    #             completed_chunks += 1
    #             print(
    #                 f"[parent] received chunk "
    #                 f"{completed_chunks}/{total_chunks}, "
    #                 f"lane={lane_id + 1}, part={chunk_index + 1}: "
    #                 f"{chunk_label}",
    #                 flush=True,
    #             )
    #             for item in chunk_output:
    #                 yield item

    #     return

    print(
        "Parallel local inversion: "
        f"{len(lane_specs)} active interlaced lanes, "
        f"stride={anchor_stride}, "
        f"workers={num_processes}, "
        f"max {records_per_worker} records/process, "
        f"chunks={total_chunks}",
        flush=True,
    )

    multiprocessing_context = get_context("fork")
    _initialize_local_inversion_worker(*initializer_arguments)
    result_queue = multiprocessing_context.Queue()

    lane_states = [
        {
            "lane_id": int(spec["lane_id"]),
            "chunks": chunks,
            "next_chunk": 0,
            "continuation_state": spec["continuation_state"],
        }
        for spec, chunks in zip(lane_specs, lane_chunks)
    ]
    ready_lanes = deque(range(len(lane_states)))
    active_tasks: Dict[int, Dict[str, Any]] = {}
    next_task_id = 0
    completed_chunks = 0

    def _start_ready_chunks() -> None:
        nonlocal next_task_id
        while ready_lanes and len(active_tasks) < num_processes:
            state_index = ready_lanes.popleft()
            lane_state = lane_states[state_index]
            lane_id = int(lane_state["lane_id"])
            chunk_index = int(lane_state["next_chunk"])
            chunk = lane_state["chunks"][chunk_index]
            task_id = next_task_id
            next_task_id += 1

            process = multiprocessing_context.Process(
                target=_run_local_inversion_chunk_process,
                args=(
                    result_queue,
                    task_id,
                    lane_id,
                    chunk_index,
                    chunk,
                    lane_state["continuation_state"],
                ),
                name=f"local-lane-{lane_id + 1}-part-{chunk_index + 1}",
            )
            process.start()
            active_tasks[task_id] = {
                "process": process,
                "state_index": state_index,
                "lane_id": lane_id,
                "chunk_index": chunk_index,
                "chunk": chunk,
            }

    try:
        _start_ready_chunks()
        while active_tasks:
            try:
                message = result_queue.get(timeout=1.0)
            except queue.Empty:
                failed_tasks = []
                for task_id, task in active_tasks.items():
                    process = task["process"]
                    if process.exitcode not in (None, 0):
                        failed_tasks.append((task_id, task, process.exitcode))
                if failed_tasks:
                    task_id, task, exitcode = failed_tasks[0]
                    raise RuntimeError(
                        "local inversion worker exited before returning its "
                        f"chunk: lane={task['lane_id'] + 1}, "
                        f"part={task['chunk_index'] + 1}, "
                        f"positions={task['chunk']}, exitcode={exitcode}. "
                        "A negative exit code usually identifies the signal "
                        "used by the OOM killer. Completed earlier chunks "
                        "have already been flushed to the result pickle."
                    )
                continue

            task_id = int(message["task_id"])
            task = active_tasks.pop(task_id, None)
            if task is None:
                raise RuntimeError(
                    f"received an unknown local-inversion task id {task_id}"
                )

            process = task["process"]
            process.join()
            if message["status"] != "ok":
                raise RuntimeError(
                    "local inversion worker failed in "
                    f"lane={message['lane_id'] + 1}, "
                    f"part={message['chunk_index'] + 1}, "
                    f"positions={message['chunk_label']}:\n"
                    f"{message['traceback']}"
                )
            if process.exitcode != 0:
                raise RuntimeError(
                    "local inversion worker returned data but exited with "
                    f"exitcode={process.exitcode}"
                )

            lane_id = int(message["lane_id"])
            state_index = int(task["state_index"])
            lane_state = lane_states[state_index]
            lane_state["continuation_state"] = message[
                "continuation_state"
            ]
            lane_state["next_chunk"] += 1
            completed_chunks += 1

            print(
                f"[parent] received chunk "
                f"{completed_chunks}/{total_chunks}, "
                f"lane={lane_id + 1}, "
                f"part={message['chunk_index'] + 1}: "
                f"{message['chunk_label']}",
                flush=True,
            )

            # The caller appends and flushes each of these rows immediately.
            for item in message["chunk_results"]:
                yield item

            if lane_state["next_chunk"] < len(lane_state["chunks"]):
                # Round-robin scheduling prevents one long logical lane from
                # monopolising all newly created processes.
                ready_lanes.append(state_index)
            _start_ready_chunks()
    finally:
        for task in active_tasks.values():
            process = task["process"]
            if process.is_alive():
                process.terminate()
            process.join()
        result_queue.close()
        result_queue.join_thread()


def process_uw_file(
    infile_path: Path,
    uw_data_handler: UltrasonicDataHandler,
    mechanical_dataframe,
    stf_handler: UltrasonicDataHandler,
    params: Dict[str, Any],
    assembly_dict: Dict[str, Any],
    *,
    configuration: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Process a single UW data file (ultrasonic waveforms).
    Saves:
      - global-search arrays + best misfit (only when global search is run)
      - local inversion averages + full inverted profiles (velocity & damping)
      - mechanical metadata for later analysis/plotting
    """

    from lab_uw.configuration.experiment import (
        validate_global_search,
        validate_preselection_entry,
    )
    from lab_uw.execution.local import adaptive_dispatch
    from lab_uw.execution.selection import (
        annotate_global,
        enabled,
        is_independent,
        prepare_params,
        trace_index,
        write_json,
    )
    from lab_uw.workflows.adaptive_preselection import select_and_export
    from lab_uw.workflows.dds import load_dds_preselection, pair_dds_waveforms
    from lab_uw.workflows.local_report import write_local_summary
    from lab_uw.workflows.ordinary_resume import (
        plan_ordinary_resume,
        read_ordinary_checkpoint,
        resume_ordinary_local_inversions,
    )

    validate_global_search(params)
    validate_preselection_entry(params)
    saved = load_dds_preselection(params, assembly_dict, configuration)
    if saved is not None:
        infile_path = saved["input_file"]
        stf_handler = saved["stf"]
        assembly_dict = saved["assembly"]
    configuration = (
        None if configuration is None else {**configuration, "input_file": infile_path}
    )

    run_sequence, resume_file = adaptive_dispatch(
        _run_parallel_local_inversions, params
    )
    params = prepare_params(params)
    params = dict(
        params, plot_objective_maps=_plot_objective_maps_enabled(params),
    )
    outdir_path_l2norm = params["outdir_path_l2norm"]
    start_time = tm.time()
    outfile_name = infile_path.name.split(".")[0]
    outfile_path = outdir_path_l2norm / outfile_name

    last_good_result = {"simulation_handler": None}

    if saved is None:
        observed_waveform_data, waveform_metadata, paired = pair_dds_waveforms(
            uw_data_handler, mechanical_dataframe
        )
    else:
        observed_waveform_data = saved["waveforms"]
        waveform_metadata = saved["waveform_metadata"]
        paired = saved["paired"]
        params["_adaptive_preselection"] = saved["frozen"]
    if params.get("local_restart", {}).get("enabled", False):
        from lab_uw.workflows.continuation import continue_saved_waveform

        continue_saved_waveform(
            paired=paired,
            observed_waveform_data=observed_waveform_data,
            waveform_metadata=waveform_metadata,
            stf_handler=stf_handler,
            params=params,
            base_assembly=assembly_dict,
            infile_path=infile_path,
            configuration=configuration,
        )
        return
    results_pkl = outfile_path.with_suffix(".pkl")
    ordinary_checkpoint = read_ordinary_checkpoint(results_pkl, params, stf_handler)
    pending_selection = []

    def queue_selection(path, payload):
        pending_selection.append((path, payload))

    if saved is None:
        paired = select_mechanical_records(
            paired,
            mechanical_dataframe,
            params,
            infile_path,
            write=write_json if ordinary_checkpoint is None else queue_selection,
        )
    ordinary_plan = None
    if ordinary_checkpoint is not None and not paired.empty:
        paired_rows = list(paired.itertuples(index=False))
        ordinary_plan = plan_ordinary_resume(
            ordinary_checkpoint,
            paired_rows,
            params,
            observed_waveform_data,
            waveform_metadata["time_ax_waveform"],
            stf_handler,
            assembly_dict,
        )
        if not ordinary_plan.seed_assemblies:
            return
    for path, payload in pending_selection:
        write_json(path, payload)
    if saved is not None:
        outdir_path_l2norm.mkdir(parents=True, exist_ok=True)
    if configuration is not None:
        from lab_uw.configuration.experiment import (
            save_effective_configuration,
        )

        outdir_path_l2norm.mkdir(parents=True, exist_ok=True)
        params["outdir_path_image"].mkdir(parents=True, exist_ok=True)
        save_effective_configuration(
            outdir_path_l2norm, configuration, params
        )
    if paired.empty:
        return

    export_only = False
    if saved is None:
        prepared = select_and_export(
            update_assembly=update_assembly_dict_with_mech_data,
            evaluate_snr=evaluate_snr, predict_windows=predict_event_windows,
            compute_travel_time=compute_dds_travel_time,
            paired=paired, observed_waveform_data=observed_waveform_data,
            waveform_metadata=waveform_metadata, stf_handler=stf_handler,
            params=params, assembly_dict=assembly_dict,
            infile_path=infile_path, configuration=configuration,
        )
        if prepared is not None:
            export_only = params["adaptive_noise_preselection"].get(
                "export_only", True
            )
            if not export_only:
                paired = prepared["paired"]

    # SOURCE_GAIN_SCAN_V2_STAGE
    if not export_only and params.get("source_gain_scan", {}).get(
        "enabled", False,
    ):
        from lab_uw.workflows.source_gain_scan import run_source_gain_scan

        run_source_gain_scan(
            paired=paired, observed_waveform_data=observed_waveform_data,
            waveform_metadata=waveform_metadata, stf_handler=stf_handler,
            params=params, assembly_dict=assembly_dict,
            infile_path=infile_path,
            update_assembly=update_assembly_dict_with_mech_data,
            predict_windows=predict_event_windows,
            build_material=_assembly_with_common_gouge_material,
            velocity_limits=extended_dds_velocity_limits,
            resolve_worker_count=resolve_worker_count,
        )
        return

    from lab_uw.analysis.dds_inspection import inspect_selected

    inspection_only = saved is None and inspect_selected(
        paired=paired,
        observed_waveform_data=observed_waveform_data,
        waveform_metadata=waveform_metadata,
        params=params,
        assembly_dict=assembly_dict,
        infile_path=infile_path,
        update_assembly=update_assembly_dict_with_mech_data,
        predict_windows=predict_event_windows,
    )
    if export_only:
        print(
            "Configurazione: solo visualizzazione e salvataggio di una "
            "preselezione.",
            flush=True,
        )
        if configuration and configuration.get("format_version") == 2:
            print(
                "Nel blocco record_selection imposta preselection.mode a "
                "'run' per avviare il calcolo e mechanical.mode a 'reuse' "
                "per riusare l'intervallo salvato.\n"
                "Per proseguire dopo le figure usa inspection.mode "
                "'save' o 'off' e consecutive_comparison.mode "
                "'report' o 'off'.",
                flush=True,
            )
        else:
            print(
                "Per avviare il calcolo, imposta "
                "diagnostics.adaptive_noise_preselection.export_only a "
                "false. Per riusare l'intervallo, imposta "
                "mechanical_selection.reselect a false, lascia "
                "time_interval_s a null e mantieni lo stesso selection_file. "
                "Verifica che mechanical_selection_inspection.only e "
                "wave_difference_diagnostic.only siano false in diagnostics.",
                flush=True,
            )
        return
    if inspection_only:
        return
    # SUCCESSIVE_WAVES_PREINVERSION_V1
    from lab_uw.workflows.acquisition_differences import compare_selected
    if compare_selected(
        paired=paired, observed_waveform_data=observed_waveform_data,
        waveform_metadata=waveform_metadata, params=params,
        assembly_dict=assembly_dict, infile_path=infile_path,
        update_assembly=update_assembly_dict_with_mech_data,
        predict_windows=predict_event_windows,
    ):
        return

    paired_rows = (
        list(paired.itertuples(index=False)) if ordinary_plan is None else paired_rows
    )


    # plt.plot(paired["uw_time_s"], paired['normal_stress_MPa'])
    # plt.show()
    # sys.exit()

    if enabled(params) and results_pkl.exists() and results_pkl.stat().st_size:
        if not params.get("resume_from_pickle", True):
            raise ValueError("Adaptive results already exist: enable resume_from_pickle or use a new output folder.")
        resume_file(
            results_pkl=results_pkl,
            paired_rows=paired_rows,
            observed_waveform_data=observed_waveform_data,
            waveform_metadata=waveform_metadata,
            outfile_name=outfile_name,
            params=params, assembly_dict=assembly_dict,
            stf_handler=stf_handler,
        )
        write_local_summary(results_pkl, params)
        return
    if ordinary_plan is not None:
        print(
            f"resume: found {1 + len(ordinary_checkpoint[1])} complete rows in "
            f"{results_pkl}",
            flush=True,
        )
        resume_ordinary_local_inversions(
            plan=ordinary_plan,
            results_pkl=results_pkl,
            paired_rows=paired_rows,
            observed_waveform_data=observed_waveform_data,
            waveform_metadata=waveform_metadata,
            outfile_name=outfile_name,
            stf_handler=stf_handler,
            run_workers=_run_parallel_local_inversions,
        )
        del ordinary_checkpoint
        write_local_summary(results_pkl, params)
        print(
            f"--- {tm.time() - start_time:.2f} seconds for resuming "
            f"{infile_path.name} ---"
        )
        return

    with open(results_pkl, "ab") as f_results:

        for row_position, row in enumerate(paired_rows):
            
            if not np.isfinite(getattr(row, "Index", np.nan)):
                print(
                    f"WARNING: No mechanical match within tolerance for UW idx={row.uw_idx} "
                    f"at t_us={row.uw_time_s}. Skipping."
                )
                continue

            observed_waveform = observed_waveform_data[trace_index(row)]
            mech_data = row

            update_assembly_dict_with_mech_data(assembly_dict=assembly_dict, mech_data=mech_data)
            rec_n = int(assembly_dict["rec_n"])
            outfile_name_wave = outfile_name + f"_rec_n_{rec_n}"

            # -----------------------------
            # 1) If no prior model: GLOBAL SEARCH (once) + store global outputs
            # -----------------------------
            if last_good_result.get("simulation_handler", None) is None:

                result_global = global_search_homogeneus(
                    observed_waveform=observed_waveform,
                    waveform_metadata=waveform_metadata,
                    outfile_name=outfile_name_wave,
                    stf_handler=stf_handler,
                    params=params,
                    assembly_dict=assembly_dict,
                )

                if not result_global.get("simulation_handler", None):
                    if (
                        params.get("_adaptive_preselection") is not None
                        and not is_independent(params)
                    ):
                        raise ValueError(
                            "The first preselected wave did not yield a "
                            "global seed."
                        )
                    continue

                global_row = build_global_result_row(
                    result_global, assembly_dict, stf_handler, params,
                )
                last_good_result = result_global
                adaptive_fingerprint = annotate_global(
                    global_row, paired_rows, waveform_metadata, stf_handler,
                    params, observed_waveform_data,
                )
                pickle.dump(global_row, f_results, protocol=pickle.HIGHEST_PROTOCOL)
                f_results.flush()
                if (
                    global_row.get("global_material_search")
                    and row.uw_idx % params["plot_save_interval"] == 0
                ):
                    from lab_uw.visualization.inversion import plot_dds_record
                    from lab_uw.visualization.material_maps import (
                        OBJECTIVE_LEVELS, plot_saved_objective,
                    )

                    out = params["outdir_path_image"] / outfile_name_wave
                    if _plot_objective_maps_enabled(params):
                        maps = _material_search_plot_directory(
                            out, global_row["global_material_search"]["mode"],
                        )
                        plot_saved_objective(
                            global_row, maps / "global_objective.png",
                            levels=params.get(
                                "objective_map_levels", OBJECTIVE_LEVELS,
                            ),
                        )
                    plot_dds_record(
                        global_row, out / "global",
                        comparisons=params.get(
                            "plot_waveform_comparisons", True,
                        ),
                        profiles=params.get("plot_material_profiles", True),
                        convergence=False,
                    )

            # -----------------------------
            # 2) LOCAL refine on subsequent waveforms
            # -----------------------------
            if enabled(params):
                run_sequence(
                    paired_rows=paired_rows,
                    start_position=row_position,
                    observed_waveform_data=observed_waveform_data,
                    waveform_metadata=waveform_metadata,
                    outfile_name=outfile_name, params=params,
                    assembly=assembly_dict, stf_handler=stf_handler,
                    simulation=last_good_result["simulation_handler"],
                    stream=f_results, fingerprint=adaptive_fingerprint,
                )
                break
            
            if not params.get("run_local_inversion", True):
                continue

            last_good_result["simulation_handler"].observed_waveform = observed_waveform

            # IMPORTANT FIX: pass the prior simulation handler, not "result[...]"
            result_local = local_refine_waveform(
                outfile_name=outfile_name_wave,
                params=params,
                assembly_dict=assembly_dict,
                simulation=last_good_result["simulation_handler"],
                stf_handler=stf_handler,
            )

            if not result_local.get("simulation_handler", None):
                continue

            last_good_result = result_local
            sim = last_good_result["simulation_handler"]
            local_row = build_local_result_row(
                rec_n=rec_n,
                assembly_dict=assembly_dict,
                simulation=sim,
                result_local=result_local,
            )
            local_row["local_anchor_stride"] = int(
                params.get("local_anchor_stride", 10)
            )
            local_row["local_records_per_worker"] = int(
                params.get("local_records_per_worker", 3)
            )

            pickle.dump(local_row, f_results, protocol=pickle.HIGHEST_PROTOCOL)
            f_results.flush()

            # With one worker the loop above remains bit-for-bit the original
            # chronological continuation.  With more workers, the first
            # accepted local model seeds interlaced chronological chains.
            remaining_positions = list(
                range(row_position + 1, len(paired_rows))
            )
            if "local_inversion_workers" in params:
                local_worker_count = resolve_worker_count(
                    params,
                    "local_inversion_workers",
                    max(1, len(remaining_positions)),
                )
            else:
                # Backward-compatible default: the former code was serial.
                local_worker_count = 1
            if local_worker_count > 1 and remaining_positions:
                parallel_rows = _run_parallel_local_inversions(
                    paired_rows=paired_rows,
                    remaining_positions=remaining_positions,
                    observed_waveform_data=observed_waveform_data,
                    outfile_name=outfile_name,
                    params=params,
                    assembly_seed=assembly_dict,
                    simulation_seed=sim,
                    stf_handler=stf_handler,
                )
                for _, parallel_row in parallel_rows:
                    pickle.dump(
                        parallel_row,
                        f_results,
                        protocol=pickle.HIGHEST_PROTOCOL,
                    )
                    f_results.flush()
                break

    write_local_summary(results_pkl, params)
    print(f"--- {tm.time() - start_time:.2f} seconds for processing {infile_path.name} ---")


def _evaluate_candidate_grid(
    worker, candidates, params, *, stage_name=None, points_per_wavelength=None,
):
    workers = resolve_worker_count(
        params, "global_search_workers", len(candidates)
    )
    if stage_name is not None:
        print(
            f"{stage_name}: {len(candidates)} receiver-only forward runs at "
            f"{points_per_wavelength} PPW using {workers} process(es)"
        )
    if workers != 1:
        with Pool(processes=workers) as pool:
            return pool.map(worker, candidates)

    results = []
    progress_stride = max(1, len(candidates) // 10)
    for index, candidate in enumerate(candidates, start=1):
        results.append(worker(candidate))
        if stage_name is not None and (
            index == len(candidates) or index % progress_stride == 0
        ):
            print(f"  {stage_name}: {index}/{len(candidates)} candidates")
    return results


def _score_geometry(
    candidate, *, stage, measurement, assembly, velocity, damping, output, plot
):
    """Predict optional DDS geometry and density trials at the prescribed gain."""
    params = measurement[-1]
    if stage == "density_search":
        trial = with_common_gouge_density(assembly, params, candidate)
    elif stage == "velocity_contrast":
        speeds = (candidate["gouge_velocity_1"], candidate["gouge_velocity_2"])
        trial = set_assembly_dict_guessed_with_gouge_velocity_and_damping(
            assembly, speeds, (damping, damping)
        )
    else:
        speeds = (
            (velocity, velocity)
            if velocity is not None
            else (candidate["gouge_velocity_1"], candidate["gouge_velocity_2"])
        )
        trial = _kinematic_trial_assembly(assembly, candidate, speeds, damping)
    simulation = run_dds_forward(
        trial,
        *measurement,
        velocity_limits=extended_dds_velocity_limits(params, trial),
        maximum_damping=damping,
        points_per_wavelength=optional_search_ppw(params, stage),
        plot_output_path=output,
        enable_plotting=plot,
    )
    if stage == "density_search":
        return _density_echo_result(trial, candidate, simulation)
    result = dict(candidate, misfit=float(simulation.misfit))
    if stage != "velocity_contrast":
        result.update(_gouge_grid_fields(simulation))
    if stage == "gouge_thickness":
        spectral = _write_global_best_spectra(simulation, params, None, False)
        result["spectral_shape_distance"] = float(
            spectral["recorded_vs_simulated_distance"]
        )
    return result


def _best_geometry(assembly, measurement, inputs, damping, output, save_plot, store):
    """Recompute the winning geometry on the same measurement and grid policy."""
    params = measurement[-1]
    best_path = output / "best"
    if save_plot:
        best_path.mkdir(parents=True, exist_ok=True)
    return run_dds_forward(
        assembly,
        *measurement,
        velocity_limits=extended_dds_velocity_limits(params, assembly),
        maximum_damping=damping,
        points_per_wavelength=inputs["points_per_wavelength"],
        store_wavefield=store and params.get("run_local_inversion", True),
        enable_plotting=save_plot and params.get("plot_waveform_comparisons", True),
        plot_output_path=best_path,
    )


def _search_columns(results, names):
    """Collect sample axes, using integer counts for discretized layer sizes."""
    return {
        name + "_list": np.asarray(
            [row[name] for row in results],
            dtype=int if name.endswith("_num_cells") else float,
        )
        for name in names.split()
    }


def search_constant_time_velocity_contrast(
    *,
    observed_waveform: np.ndarray,
    observed_time: np.ndarray,
    stf_handler: UltrasonicDataHandler,
    misfit_interval: np.ndarray,
    params: Dict[str, Any],
    assembly_dict: Dict[str, Any],
    homogeneous_velocity: float,
    fixed_damping: float,
    plot_output_path: Path,
    save_plot: bool,
) -> Dict[str, Any]:
    """Search ``c1/c2`` after the homogeneous velocity/damping search.

    Only the velocity contrast changes.  A common scale is solved for every
    candidate so that the one-way travel time through the two gouges and the
    four groove ramps remains equal to the homogeneous reference value.
    """

    inputs = optional_search_inputs(params, "velocity_contrast")
    log_contrasts = inputs["log_contrasts"]
    candidates = build_constant_time_contrast_candidates(
        assembly_dict,
        homogeneous_velocity,
        log_contrasts,
        wave_type=assembly_dict["wave_type"],
    )

    measurement = (
        observed_waveform,
        observed_time,
        stf_handler,
        misfit_interval,
        params,
    )
    results, best, contrast_output_path = _contrast_grid(
        measurement,
        plot_output_path,
        save_plot,
        assembly_dict,
        fixed_damping,
        candidates,
    )

    assembly_dict["gouge_velocity_1"] = best["gouge_velocity_1"]
    assembly_dict["gouge_velocity_2"] = best["gouge_velocity_2"]
    assembly_dict["gouge_damping_1"] = fixed_damping
    assembly_dict["gouge_damping_2"] = fixed_damping
    best_simulation = _best_geometry(
        assembly_dict,
        measurement,
        inputs,
        fixed_damping,
        contrast_output_path,
        save_plot,
        True,
    )

    return _contrast_result(best, best_simulation, results)


def _contrast_grid(
    measurement,
    plot_output_path,
    save_plot,
    assembly_dict,
    fixed_damping,
    candidates,
):
    params = measurement[-1]
    contrast_output_path = plot_output_path / "velocity_contrast_search"
    if save_plot:
        contrast_output_path.mkdir(parents=True, exist_ok=True)
    plot_all = (
        save_plot
        and params.get("plot_candidate_waveforms", False)
        and bool(params.get("velocity_contrast_plot_all", True))
    )

    worker = partial(
        _score_geometry,
        stage="velocity_contrast",
        measurement=measurement,
        assembly=assembly_dict,
        velocity=None,
        damping=fixed_damping,
        output=contrast_output_path,
        plot=plot_all,
    )
    results = _evaluate_candidate_grid(worker, candidates, params)
    results = sorted(results, key=itemgetter("log_contrast"))
    best = min(results, key=itemgetter("misfit"))

    if save_plot and _plot_objective_maps_enabled(params):
        plot_velocity_contrast_search(
            results,
            contrast_output_path / "velocity_contrast_misfit.png",
        )

    return results, best, contrast_output_path


def _contrast_result(best, best_simulation, results):
    print(
        "constant-time contrast search: "
        f"delta={best['log_contrast']:+.4f}, "
        f"c1={1.0e4 * best['gouge_velocity_1']:.0f} m/s, "
        f"c2={1.0e4 * best['gouge_velocity_2']:.0f} m/s, "
        f"misfit={best_simulation.misfit:.3f}"
    )

    return {
        **_search_columns(
            results, "log_contrast velocity_ratio gouge_velocity_1 gouge_velocity_2"
        ),
        "stack_travel_time_list_us": np.asarray(
            [item["stack_travel_time_us"] for item in results], dtype=float
        ),
        **_search_columns(results, "misfit"),
        "target_stack_travel_time_us": float(best["target_stack_travel_time_us"]),
        "best_log_contrast": float(best["log_contrast"]),
        "best_gouge_velocity_1": float(best["gouge_velocity_1"]),
        "best_gouge_velocity_2": float(best["gouge_velocity_2"]),
        "best_misfit": float(best_simulation.misfit),
        "simulation_handler": best_simulation,
    }


def _gouge_grid_fields(simulation):
    indices = simulation.velocity_model_handler.idx_dict
    return {
        "grid_dx_mm": 10.0 * float(simulation.grid_handler.dx),
        "gouge_1_num_cells": int(indices["gouge_1"].size),
        "gouge_2_num_cells": int(indices["gouge_2"].size),
    }


def _kinematic_trial_assembly(assembly, candidate, velocities, damping):
    material = set_assembly_dict_guessed_with_gouge_velocity_and_damping(
        assembly,
        velocities,
        (damping, damping),
    )
    return with_dds_gouge_thicknesses(
        material,
        candidate["gouge_thickness_1_cm"],
        candidate["gouge_thickness_2_cm"],
    )


def search_constant_total_gouge_thickness(
    *,
    observed_waveform: np.ndarray,
    observed_time: np.ndarray,
    stf_handler: UltrasonicDataHandler,
    misfit_interval: np.ndarray,
    params: Dict[str, Any],
    assembly_dict: Dict[str, Any],
    fixed_velocity: float,
    fixed_damping: float,
    plot_output_path: Path,
    save_plot: bool,
    output_subdirectory: str = "gouge_thickness_search",
) -> Dict[str, Any]:
    """Redistribute the two gouge widths while keeping their sum fixed."""

    inputs = optional_search_inputs(params, "gouge_thickness")
    offsets_mm = inputs["offsets_mm"]
    candidates = build_constant_total_thickness_candidates(
        assembly_dict,
        offsets_mm,
        common_velocity_cm_us=fixed_velocity,
    )

    measurement = (
        observed_waveform,
        observed_time,
        stf_handler,
        misfit_interval,
        params,
    )
    results, best, equivalent_offsets, thickness_output_path = _thickness_grid(
        measurement,
        plot_output_path,
        output_subdirectory,
        save_plot,
        assembly_dict,
        fixed_velocity,
        fixed_damping,
        candidates,
        inputs,
    )

    assembly_best = _kinematic_trial_assembly(
        assembly_dict,
        best,
        (fixed_velocity, fixed_velocity),
        fixed_damping,
    )
    assembly_dict.update(assembly_best)
    best_simulation = _best_geometry(
        assembly_dict,
        measurement,
        inputs,
        fixed_damping,
        thickness_output_path,
        save_plot,
        False,
    )
    best_spectral = _write_global_best_spectra(
        best_simulation,
        None,
        False,
    )

    return _thickness_result(
        best, best_simulation, best_spectral, equivalent_offsets, results
    )


def _thickness_grid(
    measurement,
    plot_output_path,
    output_subdirectory,
    save_plot,
    assembly_dict,
    fixed_velocity,
    fixed_damping,
    candidates,
    inputs,
):
    params = measurement[-1]
    thickness_output_path = plot_output_path / output_subdirectory
    if save_plot:
        thickness_output_path.mkdir(parents=True, exist_ok=True)
    plot_all = (
        save_plot
        and params.get("plot_candidate_waveforms", False)
        and bool(params.get("gouge_thickness_plot_all", True))
    )

    worker = partial(
        _score_geometry,
        stage="gouge_thickness",
        measurement=measurement,
        assembly=assembly_dict,
        velocity=fixed_velocity,
        damping=fixed_damping,
        output=thickness_output_path,
        plot=plot_all,
    )
    results = _evaluate_candidate_grid(worker, candidates, params)
    results = sorted(results, key=itemgetter("thickness_offset_mm"))
    best, equivalent_offsets = select_thickness_minimum(
        results,
        relative_tolerance=inputs["tie_relative_tolerance"],
    )

    if save_plot and _plot_objective_maps_enabled(params):
        plot_gouge_thickness_search(
            results,
            thickness_output_path / "gouge_thickness_misfit.png",
        )

    return results, best, equivalent_offsets, thickness_output_path


def _thickness_result(
    best, best_simulation, best_spectral, equivalent_offsets, results
):
    print(
        "constant-total-thickness search: "
        f"delta_h={best['thickness_offset_mm']:+.3f} mm, "
        f"h1={10.0 * best['gouge_thickness_1_cm']:.3f} mm, "
        f"h2={10.0 * best['gouge_thickness_2_cm']:.3f} mm, "
        f"dx={best['grid_dx_mm']:.4f} mm, "
        f"cells={best['gouge_1_num_cells']}+{best['gouge_2_num_cells']}, "
        f"misfit={best_simulation.misfit:.3f}, "
        f"Df={best_spectral['recorded_vs_simulated_distance']:.4f}"
    )
    if equivalent_offsets.size > 1:
        print(
            "reciprocal thickness minima within tolerance: "
            + ", ".join(f"{value:+.3f} mm" for value in equivalent_offsets)
        )

    return {
        **_search_columns(
            results,
            "thickness_offset_mm gouge_thickness_1_cm gouge_thickness_2_cm "
            "total_gouge_thickness_cm gouge_travel_time_us grid_dx_mm "
            "gouge_1_num_cells gouge_2_num_cells misfit spectral_shape_distance",
        ),
        "target_gouge_travel_time_us": float(best["target_gouge_travel_time_us"]),
        "best_thickness_offset_mm": float(best["thickness_offset_mm"]),
        "equivalent_best_thickness_offsets_mm": equivalent_offsets,
        "best_gouge_thickness_1_cm": float(best["gouge_thickness_1_cm"]),
        "best_gouge_thickness_2_cm": float(best["gouge_thickness_2_cm"]),
        "best_misfit": float(best_simulation.misfit),
        "best_spectral_shape_distance": float(
            best_spectral["recorded_vs_simulated_distance"]
        ),
        "simulation_handler": best_simulation,
    }


def search_joint_constant_time_kinematics(
    *,
    observed_waveform: np.ndarray,
    observed_time: np.ndarray,
    stf_handler: UltrasonicDataHandler,
    misfit_interval: np.ndarray,
    params: Dict[str, Any],
    assembly_dict: Dict[str, Any],
    homogeneous_velocity: float,
    fixed_damping: float,
    plot_output_path: Path,
    save_plot: bool,
) -> Dict[str, Any]:
    """Search velocity contrast and thickness redistribution jointly.

    Every candidate preserves the complete gouge-plus-groove travel time of
    the homogeneous best model.  The two one-dimensional searches are the
    zero-offset row and zero-contrast column of this surface.
    """

    inputs = optional_search_inputs(params, "joint_kinematic")
    candidates = build_joint_constant_time_candidates(
        assembly_dict,
        homogeneous_velocity,
        inputs["log_contrasts"],
        inputs["offsets_mm"],
        wave_type=assembly_dict["wave_type"],
    )

    measurement = (
        observed_waveform,
        observed_time,
        stf_handler,
        misfit_interval,
        params,
    )
    results, best, contrast_axis, offset_axis, misfit_grid, output_dir = (
        _kinematic_grid(
            measurement,
            plot_output_path,
            save_plot,
            assembly_dict,
            fixed_damping,
            candidates,
        )
    )

    assembly_best = _kinematic_trial_assembly(
        assembly_dict,
        best,
        (best["gouge_velocity_1"], best["gouge_velocity_2"]),
        fixed_damping,
    )
    assembly_dict.update(assembly_best)
    best_simulation = _best_geometry(
        assembly_dict, measurement, inputs, fixed_damping, output_dir, save_plot, True
    )

    return _kinematic_result(
        best, best_simulation, contrast_axis, offset_axis, misfit_grid, results
    )


def _kinematic_grid(
    measurement,
    plot_output_path,
    save_plot,
    assembly_dict,
    fixed_damping,
    candidates,
):
    params = measurement[-1]
    output_dir = plot_output_path / "joint_kinematic_search"
    if save_plot:
        output_dir.mkdir(parents=True, exist_ok=True)
    plot_all = (
        save_plot
        and params.get("plot_candidate_waveforms", False)
        and bool(params.get("joint_kinematic_plot_all", False))
    )
    worker = partial(
        _score_geometry,
        stage="joint_kinematic",
        measurement=measurement,
        assembly=assembly_dict,
        velocity=None,
        damping=fixed_damping,
        output=output_dir,
        plot=plot_all,
    )
    results = _evaluate_candidate_grid(worker, candidates, params)
    results = sorted(
        results,
        key=itemgetter("thickness_offset_mm", "log_contrast"),
    )
    best = min(results, key=itemgetter("misfit"))
    contrast_axis, offset_axis, misfit_grid = joint_misfit_grid(results)
    if save_plot and _plot_objective_maps_enabled(params):
        plot_joint_kinematic_search(
            contrast_axis,
            offset_axis,
            misfit_grid,
            best,
            output_dir / "joint_kinematic_misfit.png",
        )

    return results, best, contrast_axis, offset_axis, misfit_grid, output_dir


def _kinematic_result(
    best, best_simulation, contrast_axis, offset_axis, misfit_grid, results
):
    print(
        "joint constant-time kinematic search: "
        f"delta_c={best['log_contrast']:+.4f}, "
        f"delta_h={best['thickness_offset_mm']:+.3f} mm, "
        f"c1={1.0e4 * best['gouge_velocity_1']:.0f} m/s, "
        f"c2={1.0e4 * best['gouge_velocity_2']:.0f} m/s, "
        f"h1={10.0 * best['gouge_thickness_1_cm']:.3f} mm, "
        f"h2={10.0 * best['gouge_thickness_2_cm']:.3f} mm, "
        f"misfit={best_simulation.misfit:.3f}"
    )

    return {
        "log_contrast_axis": contrast_axis,
        "thickness_offset_mm_axis": offset_axis,
        "misfit_grid": misfit_grid,
        **_search_columns(
            results,
            "log_contrast thickness_offset_mm gouge_velocity_1 gouge_velocity_2 "
            "gouge_thickness_1_cm gouge_thickness_2_cm",
        ),
        "stack_travel_time_list_us": np.asarray(
            [item["stack_travel_time_us"] for item in results], dtype=float
        ),
        **_search_columns(results, "grid_dx_mm gouge_1_num_cells gouge_2_num_cells"),
        "target_stack_travel_time_us": float(best["target_stack_travel_time_us"]),
        "best_log_contrast": float(best["log_contrast"]),
        "best_thickness_offset_mm": float(best["thickness_offset_mm"]),
        "best_gouge_velocity_1": float(best["gouge_velocity_1"]),
        "best_gouge_velocity_2": float(best["gouge_velocity_2"]),
        "best_gouge_thickness_1_cm": float(best["gouge_thickness_1_cm"]),
        "best_gouge_thickness_2_cm": float(best["gouge_thickness_2_cm"]),
        "best_misfit": float(best_simulation.misfit),
        "simulation_handler": best_simulation,
    }


def _density_echo_result(assembly_candidate, gouge_density, simulation):
    c1 = float(assembly_candidate["gouge_velocity_1"])
    c2 = float(assembly_candidate["gouge_velocity_2"])
    wave_type = assembly_candidate["wave_type"]
    blocks = [
        assembly_candidate[f"{region}_params"]
        for region in ("side1", "central", "side2")
    ]
    z_side1, z_central, z_side2 = (
        block_density_from_metadata(block, region)
        * float(block["velocity" + wave_type])
        for region, block in zip(("side1", "central", "side2"), blocks, strict=True)
    )
    z_gouge_1 = float(gouge_density) * c1
    z_gouge_2 = float(gouge_density) * c2
    echo_factor_1 = abs(
        (z_side1 - z_gouge_1)
        / (z_side1 + z_gouge_1)
        * (z_central - z_gouge_1)
        / (z_central + z_gouge_1)
    )
    echo_factor_2 = abs(
        (z_central - z_gouge_2)
        / (z_central + z_gouge_2)
        * (z_side2 - z_gouge_2)
        / (z_side2 + z_gouge_2)
    )
    return {
        "gouge_density": float(gouge_density),
        "misfit": float(simulation.misfit),
        "nominal_echo_factor": float(0.5 * (echo_factor_1 + echo_factor_2)),
    }


def search_common_gouge_density(
    *,
    observed_waveform: np.ndarray,
    observed_time: np.ndarray,
    stf_handler: UltrasonicDataHandler,
    misfit_interval: np.ndarray,
    params: Dict[str, Any],
    assembly_dict: Dict[str, Any],
    fixed_damping: float,
    plot_output_path: Path,
    save_plot: bool,
) -> Dict[str, Any]:
    """Sweep one common gouge density after the kinematic stages."""
    inputs = optional_search_inputs(params, "density_search")
    candidates = inputs["density_g_cm3"]
    measurement = (
        observed_waveform,
        observed_time,
        stf_handler,
        misfit_interval,
        params,
    )
    results, best, output_dir = _density_grid(
        measurement,
        plot_output_path,
        save_plot,
        assembly_dict,
        fixed_damping,
        candidates,
    )

    assembly_best = with_common_gouge_density(
        assembly_dict, params, best["gouge_density"]
    )
    assembly_dict.update(assembly_best)
    best_simulation = _best_geometry(
        assembly_dict, measurement, inputs, fixed_damping, output_dir, save_plot, False
    )
    print(
        "common gouge density search: "
        f"rho_g={best['gouge_density']:.3f} g/cm^3, "
        f"nominal echo factor={best['nominal_echo_factor']:.3f}, "
        f"misfit={best_simulation.misfit:.3f}"
    )
    return {
        "gouge_density_list_g_cm3": np.asarray(
            [item["gouge_density"] for item in results], dtype=float
        ),
        **_search_columns(results, "misfit nominal_echo_factor"),
        "best_gouge_density_g_cm3": float(best["gouge_density"]),
        "best_misfit": float(best_simulation.misfit),
        "simulation_handler": best_simulation,
    }


def _density_grid(
    measurement,
    plot_output_path,
    save_plot,
    assembly_dict,
    fixed_damping,
    candidates,
):
    params = measurement[-1]
    output_dir = plot_output_path / "density_search"
    if save_plot:
        output_dir.mkdir(parents=True, exist_ok=True)
    plot_all = (
        save_plot
        and params.get("plot_candidate_waveforms", False)
        and bool(params.get("density_search_plot_all", False))
    )
    worker = partial(
        _score_geometry,
        stage="density_search",
        measurement=measurement,
        assembly=assembly_dict,
        velocity=None,
        damping=fixed_damping,
        output=output_dir,
        plot=plot_all,
    )
    results = _evaluate_candidate_grid(worker, candidates, params)
    results = sorted(results, key=itemgetter("gouge_density"))
    best = min(results, key=itemgetter("misfit"))
    if save_plot and _plot_objective_maps_enabled(params):
        plot_density_search(results, output_dir / "gouge_density_misfit.png")

    return results, best, output_dir


def _assembly_with_common_gouge_material(
    assembly_dict: Dict[str, Any],
    params: Dict[str, Any],
    *,
    gouge_velocity: float,
    gouge_damping: float,
    gouge_density: float,
) -> Dict[str, Any]:
    """Keep both measured layers but assign one common material to them."""

    candidate = set_assembly_dict_guessed_with_gouge_velocity_and_damping(
        assembly_dict,
        (float(gouge_velocity), float(gouge_velocity)),
        (float(gouge_damping), float(gouge_damping)),
    )
    return with_common_gouge_density(candidate, params, gouge_density)


def impedance_material_search_run(args) -> Dict[str, float]:
    """Evaluate one ``(c_g, damping_g, rho_g)`` impedance-forward candidate."""

    (
        gouge_velocity,
        gouge_damping,
        gouge_density,
        observed_waveform,
        observed_time,
        stf_handler,
        misfit_interval,
        params,
        assembly_dict,
        points_per_wavelength,
        plot_output_path,
        plot_name_prefix,
    ) = args
    candidate = _assembly_with_common_gouge_material(
        assembly_dict,
        params,
        gouge_velocity=gouge_velocity,
        gouge_damping=gouge_damping,
        gouge_density=gouge_density,
    )
    minimum_velocity, maximum_velocity = extended_dds_velocity_limits(
        params,
        candidate,
    )
    simulation = run_dds_forward(
        candidate,
        observed_waveform,
        observed_time,
        stf_handler,
        misfit_interval,
        params,
        velocity_limits=(minimum_velocity, maximum_velocity),
        maximum_damping=float(gouge_damping),
        points_per_wavelength=int(points_per_wavelength),
        enable_plotting=plot_output_path is not None,
        plot_output_path=plot_output_path,
        plot_name_prefix=plot_name_prefix,
        **_global_objective_options(params),
    )
    spectral = _write_global_best_spectra(
        simulation,
        params,
        None,
        False,
    )
    return {
        "gouge_velocity": float(gouge_velocity),
        "gouge_damping": float(gouge_damping),
        "gouge_density_g_cm3": float(gouge_density),
        "waveform_shape_misfit": float(simulation.misfit),
        "spectral_shape_distance": float(spectral["recorded_vs_simulated_distance"]),
        "trace_scale": float(simulation.trace_scale),
        "amplitude_ratio": float(simulation.objective_components["amplitude_ratio"]),
        "amplitude_misfit": float(simulation.objective_components["amplitude_misfit"]),
        "amplitude_scale_mode": (
            "fixed_steel_reference"
            if getattr(simulation, "source_calibration", None)
            else "fixed"
        ),
    }


def _evaluate_impedance_material_grid(
    *,
    candidates: list[tuple[float, float, float]],
    observed_waveform: np.ndarray,
    observed_time: np.ndarray,
    stf_handler: UltrasonicDataHandler,
    misfit_interval: np.ndarray,
    params: Dict[str, Any],
    assembly_dict: Dict[str, Any],
    points_per_wavelength: int,
    stage_name: str,
    plot_output_path: Optional[Path] = None,
) -> list[Dict[str, float]]:
    if plot_output_path is not None:
        plot_output_path.mkdir(parents=True, exist_ok=True)
    args_list = [
        (
            velocity,
            damping,
            density,
            observed_waveform,
            observed_time,
            stf_handler,
            misfit_interval,
            params,
            assembly_dict,
            points_per_wavelength,
            plot_output_path,
            f"candidate_{index:06d}_rho_{float(density):.8g}_".replace(".", ","),
        )
        for index, (velocity, damping, density) in enumerate(candidates)
    ]
    return _evaluate_candidate_grid(
        impedance_material_search_run,
        args_list,
        params,
        stage_name=stage_name,
        points_per_wavelength=points_per_wavelength,
    )


def _material_result_arrays(results: list[Dict[str, float]]) -> Dict[str, np.ndarray]:
    return {
        **_search_columns(results, "gouge_velocity gouge_damping"),
        "gouge_density_list_g_cm3": np.asarray(
            [item["gouge_density_g_cm3"] for item in results], dtype=float
        ),
        **_search_columns(results, "waveform_shape_misfit spectral_shape_distance"),
    }


def _plot_material_results(
    results,
    *,
    metric_key,
    metric_label,
    output_path,
    elastic_only=False,
):
    from lab_uw.visualization.material_maps import plot_material_maps

    modes = sorted(
        {str(r.get("amplitude_scale_mode", "not_recorded")) for r in results}
    )
    return plot_material_maps(
        results,
        metric_key=metric_key,
        metric_label=metric_label,
        output_path=output_path,
        elastic_only=elastic_only,
        scale_policy="; ".join(modes),
    )


def _material_search_plot_directory(record_dir, mode):
    name = (
        "elastic_material_search"
        if mode == "elastic"
        else "joint_impedance_material_search"
    )
    return record_dir / name


def search_joint_impedance_material(
    *,
    observed_waveform: np.ndarray,
    observed_time: np.ndarray,
    stf_handler: UltrasonicDataHandler,
    misfit_interval: np.ndarray,
    params: Dict[str, Any],
    assembly_dict: Dict[str, Any],
    plot_output_path: Path,
    save_plot: bool,
    mode: str,
) -> Dict[str, Any]:
    """Compare homogeneous candidates at one prescribed observation gain."""
    from lab_uw.workflows.dds import material_search_contract

    contract = material_search_contract(params, mode=mode)
    elastic_only = mode == "elastic"
    axes = contract["axes"]
    impedance_candidates = material_candidates(
        axes["velocity_cm_us"], axes["damping_cm2_us"], axes["density_g_cm3"]
    )
    impedance_ppw = contract["points_per_wavelength"]

    output_dir, impedance_best, impedance_results = _impedance_grid(
        plot_output_path,
        mode,
        impedance_candidates,
        observed_waveform,
        observed_time,
        stf_handler,
        misfit_interval,
        params,
        assembly_dict,
        impedance_ppw,
        elastic_only,
        save_plot,
    )

    best_assembly = _assembly_with_common_gouge_material(
        assembly_dict,
        params,
        gouge_velocity=impedance_best["gouge_velocity"],
        gouge_damping=impedance_best["gouge_damping"],
        gouge_density=impedance_best["gouge_density_g_cm3"],
    )
    assembly_dict.update(best_assembly)
    minimum_velocity, maximum_velocity = extended_dds_velocity_limits(
        params,
        assembly_dict,
    )
    best_simulation = run_dds_forward(
        assembly_dict,
        observed_waveform,
        observed_time,
        stf_handler,
        misfit_interval,
        params,
        velocity_limits=(minimum_velocity, maximum_velocity),
        maximum_damping=float(impedance_best["gouge_damping"]),
        points_per_wavelength=impedance_ppw,
        enable_plotting=False,
        plot_output_path=output_dir,
        plot_name_prefix="best_elastic_fit_" if elastic_only else "best_impedance_fit_",
        **_global_objective_options(params),
    )
    best_spectral = _write_global_best_spectra(
        best_simulation,
        params,
        None,
        False,
    )
    return _impedance_result(
        mode,
        impedance_best,
        best_simulation,
        best_spectral,
        params,
        elastic_only,
        impedance_results,
    )


def _impedance_grid(
    plot_output_path,
    mode,
    impedance_candidates,
    observed_waveform,
    observed_time,
    stf_handler,
    misfit_interval,
    params,
    assembly_dict,
    impedance_ppw,
    elastic_only,
    save_plot,
):
    output_dir = _material_search_plot_directory(plot_output_path, mode)
    impedance_results = _evaluate_impedance_material_grid(
        candidates=impedance_candidates,
        observed_waveform=observed_waveform,
        observed_time=observed_time,
        stf_handler=stf_handler,
        misfit_interval=misfit_interval,
        params=params,
        assembly_dict=assembly_dict,
        points_per_wavelength=impedance_ppw,
        stage_name="elastic material search (nu=0)"
        if elastic_only
        else "coarse impedance search",
        plot_output_path=(
            output_dir / "all_forward"
            if save_plot and params.get("plot_candidate_waveforms", False)
            else None
        ),
    )
    impedance_best = min(impedance_results, key=itemgetter("waveform_shape_misfit"))

    if save_plot and params.get("plot_constitutive_maps", True):
        gamma = _global_objective_options(params)["spectral_gamma"]
        _plot_material_results(
            impedance_results,
            metric_key="waveform_shape_misfit",
            metric_label=rf"$J_\gamma$ ($\gamma={gamma:g}$)",
            output_path=output_dir / "complete_misfit.png",
            elastic_only=elastic_only,
        )
        _plot_material_results(
            impedance_results,
            metric_key="spectral_shape_distance",
            metric_label=r"$D_f$",
            output_path=output_dir / "spectral_shape_distance.png",
            elastic_only=elastic_only,
        )

    return output_dir, impedance_best, impedance_results


def _impedance_result(
    mode,
    impedance_best,
    best_simulation,
    best_spectral,
    params,
    elastic_only,
    impedance_results,
):
    print(
        f"{mode} material minimum (selected only by J_gamma): "
        f"c_g={1.0e4 * impedance_best['gouge_velocity']:.0f} m/s, "
        f"damping={impedance_best['gouge_damping']:.6f}, "
        f"rho_g={impedance_best['gouge_density_g_cm3']:.3f} g/cm^3, "
        f"J_gamma={best_simulation.misfit:.3f}, "
        f"D_f={best_spectral['recorded_vs_simulated_distance']:.4f}; "
        "source_amplitude="
        f"{params['source_receiver_config'].get('source_amplitude', 1.0):g}, "
        f"trace_scale={best_simulation.trace_scale:g}, "
    )
    prefix = "elastic" if elastic_only else "impedance"
    return {
        "material_model": mode,
        "spectral_gamma": best_simulation.spectral_gamma,
        "best_spectral_diagnostics": best_spectral,
        "coarse": _material_result_arrays(impedance_results),
        **{
            f"{prefix}_best_{key}": float(impedance_best[key])
            for key in (
                "gouge_velocity",
                "gouge_damping",
                "gouge_density_g_cm3",
                "waveform_shape_misfit",
                "spectral_shape_distance",
            )
        },
        "best_waveform_shape_misfit": float(best_simulation.misfit),
        "best_spectral_shape_distance": float(
            best_spectral["recorded_vs_simulated_distance"]
        ),
        "selection_metric": "waveform_shape_misfit",
        "simulation_handler": best_simulation,
    }


def _compare_elastic_kelvin_voigt(
    elastic_result: Dict[str, Any],
    kv_result: Dict[str, Any],
    *,
    output_path: Path,
    save_plot: bool,
) -> Dict[str, float]:
    """Report grid minima and optionally overlay the two fitted direct traces."""
    elastic_sim = elastic_result["simulation_handler"]
    kv_sim = kv_result["simulation_handler"]
    comparison = {
        "elastic_best_shape_misfit": float(elastic_sim.misfit),
        "kelvin_voigt_best_shape_misfit": float(kv_sim.misfit),
        "shape_misfit_reduction": float(elastic_sim.misfit - kv_sim.misfit),
        "elastic_best_spectral_distance": float(
            elastic_result["best_spectral_shape_distance"]
        ),
        "kelvin_voigt_best_spectral_distance": float(
            kv_result["best_spectral_shape_distance"]
        ),
    }
    print(
        "elastic / Kelvin-Voigt grid comparison: "
        f"J_elastic={elastic_sim.misfit:.6g}, J_KV={kv_sim.misfit:.6g}, "
        f"reduction={comparison['shape_misfit_reduction']:.6g}"
    )
    if save_plot:
        mask = sample_interval_mask(
            elastic_sim.misfit_interval, elastic_sim.observed_time.size
        )
        time = elastic_sim.observed_time[mask]
        fig, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
        axis.plot(
            time, elastic_sim.observed_waveform[mask], color="black", label="Recorded"
        )
        axis.plot(
            time,
            elastic_sim.synthetic_waveform[mask],
            label=f"Elastic, nu=0: J={elastic_sim.misfit:.4g}",
        )
        axis.plot(
            time,
            kv_sim.synthetic_waveform[mask],
            label=f"Kelvin-Voigt: J={kv_sim.misfit:.4g}",
        )
        axis.set_xlabel("Time [us]")
        axis.set_ylabel("Amplitude")
        axis.set_title("Best homogeneous physical-density models: direct arrival")
        axis.grid(alpha=0.2)
        axis.legend()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=200)
        plt.close(fig)
    return comparison


def _homogeneous_seed_grid(
    inputs, params, assembly, output, plot_candidates, plot_maps
):
    """Score the optional normalized-density seed at prescribed gain."""
    from lab_uw.visualization.material_maps import plot_homogeneous_maps

    assembly["density_model_enabled"] = False
    tasks = []
    for v, d in product(
        params["velocity_initial_list"], params["damping_initial_list"]
    ):
        seed = set_assembly_dict_guessed_with_gouge_velocity_and_damping(
            assembly, (v, v), (d, d)
        )
        tasks.append(
            (
                inputs["observed_waveform"],
                inputs["observed_time"],
                inputs["stf_handler"],
                inputs["misfit_interval"],
                params,
                seed,
                output if plot_candidates else None,
            )
        )
    results = sorted(
        _evaluate_candidate_grid(global_search_run, tasks, params), key=itemgetter(0)
    )
    if plot_maps:
        plot_homogeneous_maps(
            results,
            output,
            spectral_gamma=_global_objective_options(params)["spectral_gamma"],
            levels=params.get("objective_map_levels"),
        )
    names = (
        "velocity_cm_us",
        "objective",
        "interval",
        "damping_cm2_us",
        "spectral_shape_distance",
    )
    arrays = {
        name: np.asarray([row[i] for row in results]) for i, name in enumerate(names)
    }
    i = np.argmin(arrays["objective"])
    inputs["misfit_interval"] = arrays.pop("interval")[i]
    return arrays, i


def _homogeneous_seed(inputs, params, assembly, outfile, scheduled, maps, comparisons):
    """Recompute the winning geometry seed with its original diagnostic sampling."""
    output = inputs["plot_output_path"] / "global_search_homogeneus"
    if inputs["save_plot"]:
        output.mkdir(parents=True, exist_ok=True)
    candidates = scheduled and params.get("plot_candidate_waveforms", False)
    grid, i = _homogeneous_seed_grid(
        inputs, params, assembly, output, candidates, scheduled and maps
    )
    v, d = grid["velocity_cm_us"], grid["damping_cm2_us"]
    assembly["gouge_velocity_1"] = assembly["gouge_velocity_2"] = v[i]
    assembly["gouge_damping_1"] = assembly["gouge_damping_2"] = d[i]
    if v[i] in (min(v), max(v)) or d[i] in (min(d), max(d)):
        print(f"Minimum on search boundary at c={v[i]}, nu={d[i]}")
    movie = comparisons and assembly["idx_wave"] % params["movie_save_interval"] == 0
    sim = run_dds_forward(
        assembly,
        inputs["observed_waveform"],
        inputs["observed_time"],
        inputs["stf_handler"],
        inputs["misfit_interval"],
        params,
        velocity_limits=legacy_dds_velocity_limits(
            assembly,
            params.get("min_velocity2simulate"),
            params.get("max_velocity2simulate"),
        ),
        maximum_damping=d[i],
        points_per_wavelength=params["points_per_wavelength"],
        store_wavefield=False,
        enable_plotting=scheduled and comparisons,
        plot_output_path=output,
        plot_name_prefix="best_homogeneus_fit_",
        movie_output_path=params["outdir_path_image"] / f"{outfile}.mp4"
        if movie
        else None,
        **_global_objective_options(params),
    )
    spectra = _write_global_best_spectra(sim, params, output, scheduled and comparisons)
    return dict(
        homogeneous_search=grid,
        homogeneous_best_misfit=float(sim.misfit),
        homogeneous_spectral_diagnostics=spectra,
        best_homogeneous_gouge_velocity=v[i],
    )


def _geometry_searches(inputs, params, assembly):
    """Compare separate perturbations before the joint geometry."""
    v, d = map(float, (assembly["gouge_velocity_1"], assembly["gouge_damping_1"]))
    joint = params.get("joint_kinematic_search_enabled", False)
    diagnostic = dict(params, run_local_inversion=False) if joint else params
    contrast = thickness = combined = density = None
    choices = []
    if params.get("velocity_contrast_search_enabled"):
        candidate = deepcopy(assembly)
        contrast = search_constant_time_velocity_contrast(
            **inputs,
            params=diagnostic,
            assembly_dict=candidate,
            homogeneous_velocity=v,
            fixed_damping=d,
        )
        choices.append((contrast["best_misfit"], candidate))
    if params.get("gouge_thickness_search_enabled"):
        candidate = deepcopy(assembly)
        thickness = search_constant_total_gouge_thickness(
            **inputs,
            params=diagnostic,
            assembly_dict=candidate,
            fixed_velocity=v,
            fixed_damping=d,
        )
        choices.append((thickness["best_misfit"], candidate))
    if joint:
        candidate = deepcopy(assembly)
        combined = search_joint_constant_time_kinematics(
            **inputs,
            params=params,
            assembly_dict=candidate,
            homogeneous_velocity=v,
            fixed_damping=d,
        )
        assembly.update(candidate)
    elif choices:
        assembly.update(min(choices, key=itemgetter(0))[1])
    if params.get("density_search_enabled"):
        density = search_common_gouge_density(
            **inputs, params=params, assembly_dict=assembly, fixed_damping=d
        )
    return dict(
        velocity_contrast_result=contrast,
        gouge_thickness_result=thickness,
        joint_kinematic_result=combined,
        density_result=density,
    )


def _global_material_fit(
    stage_inputs, params, assembly_dict, contract, plot_comparison
):
    mode = contract["mode"]
    plot_output_path = stage_inputs["plot_output_path"]
    elastic_material_result = impedance_material_result = absorption_comparison = None
    post_impedance_thickness_result = None
    if params.get("compare_elastic_material"):
        elastic_material_result = search_joint_impedance_material(
            **stage_inputs,
            params=params,
            assembly_dict=deepcopy(assembly_dict),
            mode="elastic",
        )

    if mode == "elastic":
        elastic_material_result = search_joint_impedance_material(
            **stage_inputs,
            params=params,
            assembly_dict=assembly_dict,
            mode="elastic",
        )
        primary = elastic_material_result
        prefix = "elastic"
    else:
        impedance_material_result = search_joint_impedance_material(
            **stage_inputs,
            params=params,
            assembly_dict=assembly_dict,
            mode=mode,
        )
        primary = impedance_material_result
        prefix = "impedance"
        if elastic_material_result is not None:
            absorption_comparison = _compare_elastic_kelvin_voigt(
                elastic_material_result,
                impedance_material_result,
                output_path=plot_output_path / "elastic_vs_kelvin_voigt.png",
                save_plot=plot_comparison,
            )
    simulation = primary["simulation_handler"]

    if params.get("post_impedance_thickness_search_enabled"):
        post_impedance_thickness_result = search_constant_total_gouge_thickness(
            **stage_inputs,
            params=params,
            assembly_dict=assembly_dict,
            fixed_velocity=float(
                impedance_material_result["impedance_best_gouge_velocity"]
            ),
            fixed_damping=float(
                impedance_material_result["impedance_best_gouge_damping"]
            ),
            output_subdirectory="post_impedance_thickness_search",
        )
        simulation = post_impedance_thickness_result["simulation_handler"]

    simulation.global_material_search = contract
    return (
        primary,
        prefix,
        simulation,
        dict(
            impedance_material_result=impedance_material_result,
            elastic_material_result=elastic_material_result,
            absorption_comparison=absorption_comparison,
            post_impedance_thickness_result=post_impedance_thickness_result,
        ),
    )


def _global_products(primary, prefix, simulation, assembly_dict, params, contract):
    spectral_result = None
    if params.get("spectral_diagnostics_enabled", True):
        spectral_result = _write_global_best_spectra(
            simulation,
            params,
            None,
            False,
        )
        print(
            "direct-arrival spectral shape distance: "
            f"Df={spectral_result['recorded_vs_simulated_distance']:.4f} "
            f"over {spectral_result['frequency_min_mhz']:.2f}-"
            f"{spectral_result['frequency_max_mhz']:.2f} MHz"
        )

    best_velocity_1 = float(assembly_dict["gouge_velocity_1"])
    best_velocity_2 = float(assembly_dict["gouge_velocity_2"])
    best_thickness_1 = float(assembly_dict["gouge_thickness_1"])
    best_thickness_2 = float(assembly_dict["gouge_thickness_2"])
    output = {
        "gouge_velocity_list": primary["coarse"]["gouge_velocity_list"],
        "best_gouge_velocity": primary[f"{prefix}_best_gouge_velocity"],
        "best_gouge_velocity_1": best_velocity_1,
        "best_gouge_velocity_2": best_velocity_2,
        "best_gouge_thickness_1_cm": best_thickness_1,
        "best_gouge_thickness_2_cm": best_thickness_2,
        "gouge_damping_list": primary["coarse"]["gouge_damping_list"],
        "best_gouge_damping": primary[f"{prefix}_best_gouge_damping"],
        "global_objective_list": primary["coarse"]["waveform_shape_misfit_list"],
        "global_spectral_gamma": _global_objective_options(params)["spectral_gamma"],
        "selected_material_model": contract["mode"],
        "global_material_search": contract,
        "spectral_diagnostics": spectral_result,
        "spectral_shape_distance": (
            None
            if spectral_result is None
            else spectral_result["recorded_vs_simulated_distance"]
        ),
        "best_gouge_density_g_cm3": primary[f"{prefix}_best_gouge_density_g_cm3"],
        "simulation_handler": simulation,
    }
    return output


def _global_measurement(
    assembly_dict,
    params,
    outfile_name,
    observed_waveform,
    observed_time,
    stf_handler,
    misfit_interval,
):
    scheduled = assembly_dict["idx_wave"] % params["plot_save_interval"] == 0
    comparisons = params.get("plot_waveform_comparisons", True)
    maps = _plot_objective_maps_enabled(params)
    if "plot_objective_maps" not in params:
        params = dict(params, plot_objective_maps=maps)
    save_plot = scheduled and (
        maps
        or comparisons
        or params.get("plot_candidate_waveforms", False)
        or params.get("plot_constitutive_maps", True)
    )
    plot_output_path = Path(params["outdir_path_image"] / outfile_name)
    stage_inputs = dict(
        observed_waveform=observed_waveform,
        observed_time=observed_time,
        stf_handler=stf_handler,
        misfit_interval=misfit_interval,
        plot_output_path=plot_output_path,
        save_plot=save_plot,
    )
    return stage_inputs, scheduled, maps, comparisons


def _global_observation(observed_time, observed_waveform, assembly_dict, params):
    minimum_SNR = params["minimum_SNR"]
    rec_n = assembly_dict["rec_n"]
    waveform_snr = evaluate_snr(
        observed_time,
        observed_waveform,
        assembly_dict["steel_only_time_wave"],
    )
    if waveform_snr < minimum_SNR:
        normal_stress = assembly_dict["normal_stress"]
        shear_stress = assembly_dict["shear_stress"]
        print(
            f"Skipping {rec_n}, SNR {waveform_snr:.2f} < {minimum_SNR}, "
            f"stress {normal_stress:.2f}, shear {shear_stress:.2f}"
        )
        return None

    return global_direct_window(
        observed_time, assembly_dict, params, predict_event_windows
    )


def global_search_homogeneus(
    observed_waveform: np.ndarray,
    waveform_metadata: Dict[str, Any],
    outfile_name: str,
    stf_handler: UltrasonicDataHandler,
    params: Dict[str, Any],
    assembly_dict: Dict[str, Any],
) -> Dict[str, Union[float, np.ndarray, None]]:

    from lab_uw.configuration.experiment import validate_global_search

    validate_global_search(params)
    if params.get("teeth_continuous_enabled") or params.get("teeth_bank_enabled"):
        from lab_uw.inversion import teeth_search

        search = teeth_search.search_bank_global
        if params.get("teeth_continuous_enabled"):
            search = teeth_search.search_continuous_global
        args = observed_waveform, waveform_metadata, outfile_name, stf_handler
        return search(*args, params, assembly_dict)
    from lab_uw.workflows.dds import material_search_contract

    contract = material_search_contract(params)
    observed_time = waveform_metadata["time_ax_waveform"]
    misfit_interval = _global_observation(
        observed_time, observed_waveform, assembly_dict, params
    )
    if misfit_interval is None:
        return {"simulation_handler": None}
    inputs, scheduled, maps, comparisons = _global_measurement(
        assembly_dict,
        params,
        outfile_name,
        observed_waveform,
        observed_time,
        stf_handler,
        misfit_interval,
    )
    seed = dict.fromkeys(
        (
            "homogeneous_search homogeneous_best_misfit "
            "homogeneous_spectral_diagnostics best_homogeneous_gouge_velocity"
        ).split()
    )
    geometry = dict(
        velocity_contrast_result=None,
        gouge_thickness_result=None,
        joint_kinematic_result=None,
        density_result=None,
    )
    reference = dict(
        reference_gouge_thickness_1_cm=float(assembly_dict["gouge_thickness_1"]),
        reference_gouge_thickness_2_cm=float(assembly_dict["gouge_thickness_2"]),
    )
    if "homogeneous_seed" in contract["optional_stages"]:
        seed = _homogeneous_seed(
            inputs, params, assembly_dict, outfile_name, scheduled, maps, comparisons
        )
        geometry = _geometry_searches(inputs, params, assembly_dict)
    primary, prefix, simulation, materials = _global_material_fit(
        inputs, params, assembly_dict, contract, scheduled and comparisons
    )
    result = _global_products(
        primary, prefix, simulation, assembly_dict, params, contract
    )
    return result | reference | seed | geometry | materials


def global_search_run(args):
    """
    Function to process a single velocity value in multiprocessing.
    """
    (
        observed_waveform,
        observed_time,
        stf_handler,
        misfit_interval,
        params,
        assembly_dict_guessed,
        plot_output_global,
    ) = args

    minimum_velocity, maximum_velocity = legacy_dds_velocity_limits(
        assembly_dict_guessed,
        params["min_velocity2simulate"],
        params["max_velocity2simulate"],
        cast_configured=False,
    )
    maximum_damping = max(
        assembly_dict_guessed["gouge_damping_1"],
        assembly_dict_guessed["gouge_damping_2"],
    )

    # Call DDS_UW_simulation with gouge_velocity_tuple
    all_forward_path = (
        Path(plot_output_global) / "all_forward" if plot_output_global else None
    )
    simulation = run_dds_forward(
        assembly_dict_guessed,
        observed_waveform,
        observed_time,
        stf_handler,
        misfit_interval,
        params,
        velocity_limits=(minimum_velocity, maximum_velocity),
        maximum_damping=maximum_damping,
        points_per_wavelength=params["points_per_wavelength"],
        enable_plotting=all_forward_path is not None,
        plot_output_path=all_forward_path,
        **_global_objective_options(params),
    )

    candidate_objective = simulation.misfit
    gouge_velocity = assembly_dict_guessed["gouge_velocity_1"]
    gouge_damping = assembly_dict_guessed["gouge_damping_1"]

    spectral = _write_global_best_spectra(simulation, params, None, False)
    return (
        gouge_velocity,
        candidate_objective,
        misfit_interval,
        gouge_damping,
        float(spectral["recorded_vs_simulated_distance"]),
    )


def _load_experiment_cli():
    """Resolve CLI inputs before any experiment data is accessed."""
    import argparse

    from lab_uw.configuration.experiment import (
        DEFAULT_CONTROL_FILE,
        load_experiment,
    )

    parser = argparse.ArgumentParser(description="Run a DDS experiment.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONTROL_FILE)
    parser.add_argument("--validate-config", action="store_true")
    args = parser.parse_args()
    try:
        configuration = load_experiment(args.config)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.validate_config:
        print(f"Valid control file: {configuration['control_file']}")
        raise SystemExit(0)
    return configuration


def main():
    from lab_uw.workflows.dds import (
        iter_dds_files,
        load_dds_source,
        prepare_dds_assembly,
        read_dds_mechanics,
    )

    configuration = _load_experiment_cli()
    params = configuration["params"]
    npz = params.get("adaptive_noise_preselection", {}).get("input_npz")
    if npz:
        process_uw_file(
            infile_path=npz,
            uw_data_handler=None,
            mechanical_dataframe=None,
            stf_handler=None,
            assembly_dict=None,
            params={
                **params,
                "outdir_path_l2norm": configuration["outdir_path_l2norm"],
                "outdir_path_image": configuration["outdir_path_image"],
            },
            configuration=configuration,
        )
        return
    stf_handler = load_dds_source(configuration)
    mechanical, sync_peaks = read_dds_mechanics(configuration)
    assembly = prepare_dds_assembly(configuration)

    for sync_index, path, traces, mechanical_slice in iter_dds_files(
        configuration,
        mechanical,
        sync_peaks,
        steel_only_time=assembly["steel_only_time_wave"],
        source_calibration=stf_handler.metadata.get("source_calibration"),
    ):
        results = configuration["outdir_path_l2norm"]
        images = configuration["outdir_path_image"]
        params["outdir_path_l2norm"] = results
        params["outdir_path_image"] = images

        if not params["diagnostic_plot_only"]:
            process_uw_file(
                infile_path=path,
                uw_data_handler=traces,
                mechanical_dataframe=mechanical_slice,
                stf_handler=stf_handler,
                params=params,
                assembly_dict=assembly,
                configuration={
                    **configuration,
                    "input_file": path,
                    "sync_index": sync_index,
                },
            )
        else:
            results.mkdir(parents=True, exist_ok=True)
            images.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    main()
