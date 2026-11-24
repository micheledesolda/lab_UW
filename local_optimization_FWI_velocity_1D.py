# lab_uw/local_optimization_velocity_homogeneus.py

import os

if __name__ == "__main__":
    # Configure the CLI before importing plotting and numerical modules.
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["NUMBA_THREADING_LAYER"] = "workqueue"

from pathlib import Path
from copy import deepcopy
from collections import Counter, deque
import pickle
import queue
import time as tm
import traceback
import numpy as np
from multiprocessing import Pool, get_context
from typing import Any, Dict, Optional, Tuple, Union
from itertools import product
import matplotlib.pyplot as plt

from lab_uw.data_io.data_io import UltrasonicDataHandler  # noqa: E402
from lab_uw.modeling.geometry import (  # noqa: E402
    compute_dds_travel_time, extended_dds_velocity_limits,
    legacy_dds_velocity_limits, predict_event_windows,
    with_common_gouge_density, with_dds_gouge_thicknesses,
)
from lab_uw.workflows.continuation import (  # noqa: E402
    rebuild_saved_model, require_global_material,
    require_ordinary_local_objective,
)
from lab_uw.workflows.dds import (  # noqa: E402
    optional_search_inputs, optional_search_ppw, run_dds_forward,
)
from lab_uw.modeling.modeler import UltrasonicModeler  # noqa: E402
from lab_uw.inversion.objective import relative_waveform_objective
from lab_uw.processing.windows import (  # noqa: E402
    evaluate_snr,
    global_direct_window,
    sample_interval_mask,
)
from lab_uw.inversion.candidates import (  # noqa: E402
    build_constant_time_contrast_candidates,
    build_constant_total_thickness_candidates,
    build_joint_constant_time_candidates,
    material_candidates,
    select_thickness_minimum,
)
from lab_uw.inversion.search_profiles import joint_misfit_grid  # noqa: E402
from lab_uw.visualization.material_maps import (  # noqa: E402
    plot_density_search,
    plot_gouge_thickness_search,
    plot_joint_kinematic_search,
    plot_velocity_contrast_search,
)

from lab_uw.data_io.adaptive_results import (  # noqa: E402
    build_global_result_row, build_local_result_row,
    capture_local_continuation_state, is_global_result_row,
    load_pickle_stream,
    apply_checkpoint_runtime, restore_checkpoint_runtime,
    restore_local_continuation_state,
)
from lab_uw.execution.selection import (  # noqa: E402
    build_time_paired_waveform_mech_table,
    select_mechanical_records, update_assembly_dict_with_mech_data,
)
from lab_uw.execution.local import (  # noqa: E402
    local_refine_waveform, resolve_worker_count,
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

def _build_local_inversion_lanes(
    paired_rows,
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
        if valid_positions[offset::anchor_stride]
    ]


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
        lanes = _build_local_inversion_lanes(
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


def _paired_position_lookup(paired_rows) -> Dict[int, int]:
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
    local_rows_in_stream: list[Dict[str, Any]],
    position_by_waveform_index: Dict[int, int],
    configured_stride: int,
) -> int:
    """Recover the scientific lane stride used by a legacy pickle."""

    stored_values = {
        int(row["local_anchor_stride"])
        for row in local_rows_in_stream
        if row.get("local_anchor_stride") is not None
    }
    if len(stored_values) > 1:
        raise RuntimeError(
            "pickle contains incompatible local_anchor_stride values: "
            f"{sorted(stored_values)}"
        )
    if stored_values:
        return stored_values.pop()

    positions = []
    for row in local_rows_in_stream:
        waveform_index = int(row["idx_wave"])
        if waveform_index not in position_by_waveform_index:
            raise RuntimeError(
                "saved waveform is absent from the current paired table: "
                f"idx_wave={waveform_index}"
            )
        positions.append(position_by_waveform_index[waveform_index])

    positive_steps = [
        following - previous
        for previous, following in zip(positions, positions[1:])
        if following > previous
    ]
    if not positive_steps:
        return configured_stride

    counts = Counter(positive_steps)
    inferred_stride, occurrences = counts.most_common(1)[0]
    # A single positive jump may merely be the boundary between asynchronously
    # returned lanes.  Require repeated evidence before overriding the config.
    if occurrences < 2:
        return configured_stride
    return int(inferred_stride)


def _resume_checkpoint_state(
    *,
    saved_row: Dict[str, Any],
    global_row: Dict[str, Any],
    paired_row,
    observed_waveform_data: np.ndarray,
    waveform_metadata: Dict[str, Any],
    stf_handler: UltrasonicDataHandler,
    params: Dict[str, Any],
    base_assembly: Dict[str, Any],
) -> tuple[Dict[str, Any], UltrasonicModeler, Dict[str, Any]]:
    assembly, simulation = rebuild_saved_model(
        saved_row=saved_row,
        global_row=global_row,
        paired_row=paired_row,
        observed_waveform_data=observed_waveform_data,
        waveform_metadata=waveform_metadata,
        stf_handler=stf_handler,
        params=params,
        base_assembly=base_assembly,
    )
    stored_state = saved_row.get("local_continuation_state")
    if stored_state is None:
        stored_state = saved_row.get("global_continuation_state")
    if params.get("global_material_mode"):
        if stored_state is None or "restart_runtime" not in stored_state:
            raise ValueError(
                "DDS material resume requires a complete runtime checkpoint"
            )
        if not is_global_result_row(saved_row):
            from lab_uw.inversion.parameters import require_checkpoint_policy

            require_checkpoint_policy(stored_state, params)
        assembly = restore_local_continuation_state(simulation, stored_state)
        restore_checkpoint_runtime(
            simulation, stored_state,
            observed_waveform_data[int(paired_row.uw_idx)],
            waveform_metadata["time_ax_waveform"],
        )
    continuation_state = (
        deepcopy(stored_state)
        if stored_state is not None
        else capture_local_continuation_state(assembly, simulation)
    )
    return assembly, simulation, continuation_state


def _resume_local_inversions_from_pickle(
    *,
    existing_rows: list[Dict[str, Any]],
    results_pkl: Path,
    paired_rows,
    observed_waveform_data: np.ndarray,
    waveform_metadata: Dict[str, Any],
    outfile_name: str,
    params: Dict[str, Any],
    assembly_dict: Dict[str, Any],
    stf_handler: UltrasonicDataHandler,
) -> None:
    """Append only the local inversions missing from an existing stream."""

    global_rows = [row for row in existing_rows if is_global_result_row(row)]
    if len(global_rows) != 1:
        raise RuntimeError(
            "resume requires exactly one global-search row; found "
            f"{len(global_rows)}"
        )
    global_row = global_rows[0]
    require_ordinary_local_objective(global_row, stf_handler, params)
    local_rows_in_stream = [
        row for row in existing_rows if not is_global_result_row(row)
    ]
    position_by_waveform_index = _paired_position_lookup(paired_rows)

    global_waveform_index = int(global_row["idx_wave"])
    if global_waveform_index not in position_by_waveform_index:
        raise RuntimeError(
            "global pickle row does not belong to the current input data: "
            f"idx_wave={global_waveform_index}"
        )
    anchor_position = position_by_waveform_index[global_waveform_index]

    local_row_by_position = {}
    for row in local_rows_in_stream:
        waveform_index = int(row["idx_wave"])
        if waveform_index not in position_by_waveform_index:
            raise RuntimeError(
                "local pickle row does not belong to the current input data: "
                f"idx_wave={waveform_index}"
            )
        position = position_by_waveform_index[waveform_index]
        if position in local_row_by_position:
            raise RuntimeError(
                "pickle contains duplicate local inversion for paired "
                f"position {position}, idx_wave={waveform_index}"
            )
        local_row_by_position[position] = row

    configured_stride = int(params.get("local_anchor_stride", 10))
    resume_stride = _infer_resume_anchor_stride(
        local_rows_in_stream,
        position_by_waveform_index,
        configured_stride,
    )
    if resume_stride != configured_stride:
        print(
            "resume: existing pickle was generated with "
            f"local_anchor_stride={resume_stride}; overriding the current "
            f"value {configured_stride} only for this file",
            flush=True,
        )
    resume_params = dict(params)
    resume_params["local_anchor_stride"] = resume_stride

    anchor_saved_row = local_row_by_position.get(
        anchor_position,
        global_row,
    )
    (
        anchor_assembly,
        anchor_simulation,
        anchor_state,
    ) = _resume_checkpoint_state(
        saved_row=anchor_saved_row,
        global_row=global_row,
        paired_row=paired_rows[anchor_position],
        observed_waveform_data=observed_waveform_data,
        waveform_metadata=waveform_metadata,
        stf_handler=stf_handler,
        params=resume_params,
        base_assembly=assembly_dict,
    )

    # If the interruption happened after the global search but before the
    # anchor's local refinement, finish and checkpoint that record first.
    if anchor_position not in local_row_by_position:
        anchor_rec_n = int(anchor_assembly["rec_n"])
        result_local = local_refine_waveform(
            outfile_name=outfile_name + f"_rec_n_{anchor_rec_n}",
            params=resume_params,
            assembly_dict=anchor_assembly,
            simulation=anchor_simulation,
            stf_handler=stf_handler,
        )
        anchor_simulation = result_local.get("simulation_handler")
        if anchor_simulation is None:
            raise RuntimeError("resume could not refine the anchor waveform")
        anchor_local_row = build_local_result_row(
            rec_n=anchor_rec_n,
            assembly_dict=anchor_assembly,
            simulation=anchor_simulation,
            result_local=result_local,
        )
        anchor_local_row["local_anchor_stride"] = resume_stride
        anchor_local_row["local_records_per_worker"] = int(
            resume_params.get("local_records_per_worker", 3)
        )
        with open(results_pkl, "ab") as stream:
            pickle.dump(
                anchor_local_row,
                stream,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
            stream.flush()
        local_row_by_position[anchor_position] = anchor_local_row
        anchor_state = deepcopy(
            anchor_local_row["local_continuation_state"]
        )

    all_lanes = _build_local_inversion_lanes(
        paired_rows,
        list(range(anchor_position + 1, len(paired_rows))),
        resume_stride,
    )
    lane_specs = []
    state_cache = {anchor_position: anchor_state}
    completed_positions = set(local_row_by_position)
    expected_positions = {anchor_position}

    for lane_id, lane in enumerate(all_lanes):
        expected_positions.update(lane)
        prefix_length = 0
        while (
            prefix_length < len(lane)
            and lane[prefix_length] in completed_positions
        ):
            prefix_length += 1
        completed_after_gap = [
            position
            for position in lane[prefix_length:]
            if position in completed_positions
        ]
        if completed_after_gap:
            raise RuntimeError(
                "pickle has a gap inside continuation lane "
                f"{lane_id + 1}: completed positions after the gap are "
                f"{completed_after_gap[:10]}"
            )
        if prefix_length == len(lane):
            continue

        checkpoint_position = (
            lane[prefix_length - 1]
            if prefix_length > 0
            else anchor_position
        )
        if checkpoint_position not in state_cache:
            checkpoint_row = local_row_by_position[checkpoint_position]
            _, _, checkpoint_state = _resume_checkpoint_state(
                saved_row=checkpoint_row,
                global_row=global_row,
                paired_row=paired_rows[checkpoint_position],
                observed_waveform_data=observed_waveform_data,
                waveform_metadata=waveform_metadata,
                stf_handler=stf_handler,
                params=resume_params,
                base_assembly=assembly_dict,
            )
            state_cache[checkpoint_position] = checkpoint_state

        lane_specs.append(
            {
                "lane_id": lane_id,
                "positions": lane[prefix_length:],
                "continuation_state": state_cache[checkpoint_position],
            }
        )

    unexpected = completed_positions - expected_positions
    if unexpected:
        raise RuntimeError(
            "pickle contains local rows outside the reconstructed lanes: "
            f"{sorted(unexpected)[:10]}"
        )

    completed_local = len(local_row_by_position)
    total_local = len(expected_positions)
    missing_local = total_local - completed_local
    print(
        "resume: "
        f"{completed_local}/{total_local} local inversions already saved; "
        f"continuing {missing_local} missing records in "
        f"{len(lane_specs)} active lanes",
        flush=True,
    )
    if not lane_specs:
        return

    parallel_rows = _run_parallel_local_inversions(
        paired_rows=paired_rows,
        remaining_positions=[],
        observed_waveform_data=observed_waveform_data,
        outfile_name=outfile_name,
        params=resume_params,
        assembly_seed=anchor_assembly,
        simulation_seed=anchor_simulation,
        stf_handler=stf_handler,
        lane_specs=lane_specs,
    )
    with open(results_pkl, "ab") as stream:
        for _, resumed_row in parallel_rows:
            pickle.dump(
                resumed_row,
                stream,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
            stream.flush()


# Function Definitions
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
        validate_global_search, validate_preselection_entry,
    )
    from lab_uw.workflows.adaptive_preselection import (
        load_preselection, select_and_export,
    )
    from lab_uw.workflows.local_report import write_local_summary
    from lab_uw.execution import independent, sequential
    from lab_uw.execution.selection import (
        annotate_global, enabled, is_independent, prepare_params, trace_index,
    )

    validate_global_search(params)
    validate_preselection_entry(params)
    saved = None
    npz = params.get("adaptive_noise_preselection", {}).get("input_npz")
    if npz:
        wave = configuration["wave_type"] if configuration else assembly_dict[
            "wave_type"
        ]
        saved = load_preselection(
            npz, params, wave, update_assembly_dict_with_mech_data,
            configuration=configuration,
        )
        print(
            f"Loaded saved adaptive preselection: {npz} "
            f"({len(saved['paired'])} selected waves). Starting sequential "
            "inversion or resuming saved results.",
            flush=True,
        )
        infile_path = saved["input_file"]
        stf_handler = saved["stf"]
        assembly_dict = saved["assembly"]
    if configuration is not None:
        configuration = {**configuration, "input_file": infile_path}

    if is_independent(params):
        from functools import partial

        run_sequence = partial(
            independent.run_sequence,
            run_workers=_run_parallel_local_inversions,
        )
        resume_file = partial(
            independent.resume_file,
            run_workers=_run_parallel_local_inversions,
        )
    else:
        run_sequence = sequential.run_sequence
        resume_file = sequential.resume_file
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
        observed_waveform_data = uw_data_handler.waveform_data
        waveform_metadata = uw_data_handler.metadata
        paired = build_time_paired_waveform_mech_table(
            observed_waveform_data=observed_waveform_data,
            waveform_metadata=waveform_metadata,
            mechanical_dataframe=mechanical_dataframe,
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
    existing_rows = []
    if (
        not enabled(params)
        and not params.get("source_gain_scan", {}).get("enabled")
        and not any(
            params.get(key, {}).get("enabled")
            and params[key].get("only")
            for key in (
                "mechanical_selection_inspection",
                "wave_difference_diagnostic",
            )
        )
        and params.get("resume_from_pickle", True)
        and params.get("run_local_inversion", True)
        and results_pkl.exists()
        and results_pkl.stat().st_size > 0
    ):
        existing_rows = load_pickle_stream(results_pkl)
        global_rows = [r for r in existing_rows if is_global_result_row(r)]
        if len(global_rows) != 1:
            raise ValueError("Ordinary resume requires one global checkpoint")
        require_global_material(global_rows[0], params)
        require_ordinary_local_objective(global_rows[0], stf_handler, params)
    if saved is None:
        paired = select_mechanical_records(
            paired, mechanical_dataframe, params, infile_path,
        )
    if saved is not None:
        outdir_path_l2norm.mkdir(parents=True, exist_ok=True)
    if configuration is not None:
        from lab_uw.configuration.experiment import (
            save_effective_configuration,
        )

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
        from lab_uw.workflows.calibration import run_source_gain_scan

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

    from lab_uw.workflows.inspection import inspect_selected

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

    paired_rows = list(paired.itertuples(index=False))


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
    if existing_rows:
        print(
            f"resume: found {len(existing_rows)} complete rows in "
            f"{results_pkl}",
            flush=True,
        )
        _resume_local_inversions_from_pickle(
            existing_rows=existing_rows,
            results_pkl=results_pkl,
            paired_rows=paired_rows,
            observed_waveform_data=observed_waveform_data,
            waveform_metadata=waveform_metadata,
            outfile_name=outfile_name,
            params=params,
            assembly_dict=assembly_dict,
            stf_handler=stf_handler,
        )
        del existing_rows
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


def velocity_contrast_search_run(args):
    """Evaluate one fixed-travel-time ``c1/c2`` candidate."""

    (
        candidate,
        observed_waveform,
        observed_time,
        stf_handler,
        misfit_interval,
        params,
        assembly_dict,
        fixed_damping,
        plot_output_path,
        enable_plotting,
    ) = args

    set_material = set_assembly_dict_guessed_with_gouge_velocity_and_damping
    assembly_candidate = set_material(
        assembly_dict,
        (
            candidate["gouge_velocity_1"],
            candidate["gouge_velocity_2"],
        ),
        (fixed_damping, fixed_damping),
    )
    points_per_wavelength = optional_search_ppw(params, "velocity_contrast")
    simulation = run_dds_forward(
        assembly_candidate, observed_waveform, observed_time, stf_handler,
        misfit_interval, params,
        velocity_limits=extended_dds_velocity_limits(
            params, assembly_candidate,
        ),
        maximum_damping=fixed_damping,
        points_per_wavelength=points_per_wavelength,
        normalize_waveform=True,
        plot_output_path=plot_output_path,
        enable_plotting=enable_plotting,
        normalization_interval=misfit_interval,
    )

    result = dict(candidate)
    result["misfit"] = float(simulation.misfit)
    return result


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

    contrast_output_path = plot_output_path / "velocity_contrast_search"
    if save_plot:
        contrast_output_path.mkdir(parents=True, exist_ok=True)
    plot_all = (
        save_plot and params.get("plot_candidate_waveforms", False)
        and bool(params.get("velocity_contrast_plot_all", True))
    )

    args_list = [
        (
            candidate,
            observed_waveform,
            observed_time,
            stf_handler,
            misfit_interval,
            params,
            assembly_dict,
            fixed_damping,
            contrast_output_path,
            plot_all,
        )
        for candidate in candidates
    ]
    results = _evaluate_candidate_grid(
        velocity_contrast_search_run, args_list, params
    )
    results = sorted(results, key=lambda item: item["log_contrast"])
    best = min(results, key=lambda item: item["misfit"])

    if save_plot and _plot_objective_maps_enabled(params):
        plot_velocity_contrast_search(
            results,
            contrast_output_path / "velocity_contrast_misfit.png",
        )

    assembly_dict["gouge_velocity_1"] = best["gouge_velocity_1"]
    assembly_dict["gouge_velocity_2"] = best["gouge_velocity_2"]
    assembly_dict["gouge_damping_1"] = fixed_damping
    assembly_dict["gouge_damping_2"] = fixed_damping
    minimum_velocity, maximum_velocity = extended_dds_velocity_limits(
        params,
        assembly_dict,
    )

    best_output_path = contrast_output_path / "best"
    if save_plot:
        best_output_path.mkdir(parents=True, exist_ok=True)
    best_simulation = run_dds_forward(
        assembly_dict, observed_waveform, observed_time,
        stf_handler, misfit_interval, params,
        velocity_limits=(minimum_velocity, maximum_velocity),
        maximum_damping=fixed_damping,
        points_per_wavelength=inputs["points_per_wavelength"],
        store_wavefield=bool(params.get('run_local_inversion', True)),
        normalize_waveform=True,
        enable_plotting=(
            save_plot and params.get("plot_waveform_comparisons", True)
        ),
        plot_output_path=best_output_path,
    )

    print(
        "constant-time contrast search: "
        f"delta={best['log_contrast']:+.4f}, "
        f"c1={1.0e4 * best['gouge_velocity_1']:.0f} m/s, "
        f"c2={1.0e4 * best['gouge_velocity_2']:.0f} m/s, "
        f"misfit={best_simulation.misfit:.3f}"
    )

    return {
        "log_contrast_list": np.asarray(
            [item["log_contrast"] for item in results], dtype=float
        ),
        "velocity_ratio_list": np.asarray(
            [item["velocity_ratio"] for item in results], dtype=float
        ),
        "gouge_velocity_1_list": np.asarray(
            [item["gouge_velocity_1"] for item in results], dtype=float
        ),
        "gouge_velocity_2_list": np.asarray(
            [item["gouge_velocity_2"] for item in results], dtype=float
        ),
        "stack_travel_time_list_us": np.asarray(
            [item["stack_travel_time_us"] for item in results], dtype=float
        ),
        "misfit_list": np.asarray([item["misfit"] for item in results], dtype=float),
        "target_stack_travel_time_us": float(
            best["target_stack_travel_time_us"]
        ),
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
        assembly, velocities, (damping, damping),
    )
    return with_dds_gouge_thicknesses(
        material, candidate["gouge_thickness_1_cm"],
        candidate["gouge_thickness_2_cm"],
    )


def gouge_thickness_search_run(args):
    """Evaluate one fixed-total-thickness ``h1/h2`` candidate."""

    (
        candidate,
        observed_waveform,
        observed_time,
        stf_handler,
        misfit_interval,
        params,
        assembly_dict,
        fixed_velocity,
        fixed_damping,
        plot_output_path,
        enable_plotting,
    ) = args

    assembly_candidate = _kinematic_trial_assembly(
        assembly_dict, candidate,
        (fixed_velocity, fixed_velocity), fixed_damping,
    )
    points_per_wavelength = optional_search_ppw(params, "gouge_thickness")
    simulation = run_dds_forward(
        assembly_candidate, observed_waveform, observed_time, stf_handler,
        misfit_interval, params,
        velocity_limits=extended_dds_velocity_limits(
            params, assembly_candidate,
        ),
        maximum_damping=fixed_damping,
        points_per_wavelength=points_per_wavelength,
        normalize_waveform=True,
        plot_output_path=plot_output_path,
        enable_plotting=enable_plotting,
        normalization_interval=misfit_interval,
    )

    result = dict(candidate)
    result["misfit"] = float(simulation.misfit)
    spectral = _write_global_best_spectra(
        simulation, params, None, False,
    )
    result["spectral_shape_distance"] = float(
        spectral["recorded_vs_simulated_distance"]
    )
    result.update(_gouge_grid_fields(simulation))
    return result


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

    thickness_output_path = plot_output_path / output_subdirectory
    if save_plot:
        thickness_output_path.mkdir(parents=True, exist_ok=True)
    plot_all = (
        save_plot and params.get("plot_candidate_waveforms", False)
        and bool(params.get("gouge_thickness_plot_all", True))
    )

    args_list = [
        (
            candidate,
            observed_waveform,
            observed_time,
            stf_handler,
            misfit_interval,
            params,
            assembly_dict,
            fixed_velocity,
            fixed_damping,
            thickness_output_path,
            plot_all,
        )
        for candidate in candidates
    ]
    results = _evaluate_candidate_grid(
        gouge_thickness_search_run, args_list, params
    )
    results = sorted(results, key=lambda item: item["thickness_offset_mm"])
    best, equivalent_offsets = select_thickness_minimum(
        results,
        relative_tolerance=inputs["tie_relative_tolerance"],
    )

    if save_plot and _plot_objective_maps_enabled(params):
        plot_gouge_thickness_search(
            results,
            thickness_output_path / "gouge_thickness_misfit.png",
        )

    assembly_best = _kinematic_trial_assembly(
        assembly_dict, best,
        (fixed_velocity, fixed_velocity), fixed_damping,
    )
    assembly_dict.update(assembly_best)
    minimum_velocity, maximum_velocity = extended_dds_velocity_limits(
        params,
        assembly_dict,
    )

    best_output_path = thickness_output_path / "best"
    if save_plot:
        best_output_path.mkdir(parents=True, exist_ok=True)
    best_simulation = run_dds_forward(
        assembly_dict, observed_waveform, observed_time,
        stf_handler, misfit_interval, params,
        velocity_limits=(minimum_velocity, maximum_velocity),
        normalization_interval=misfit_interval,
        maximum_damping=fixed_damping,
        points_per_wavelength=inputs["points_per_wavelength"],
        normalize_waveform=True,
        enable_plotting=(
            save_plot and params.get("plot_waveform_comparisons", True)
        ),
        plot_output_path=best_output_path,
    )
    best_spectral = _write_global_best_spectra(
        best_simulation, params, None, False,
    )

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
        "thickness_offset_mm_list": np.asarray(
            [item["thickness_offset_mm"] for item in results], dtype=float
        ),
        "gouge_thickness_1_cm_list": np.asarray(
            [item["gouge_thickness_1_cm"] for item in results], dtype=float
        ),
        "gouge_thickness_2_cm_list": np.asarray(
            [item["gouge_thickness_2_cm"] for item in results], dtype=float
        ),
        "total_gouge_thickness_cm_list": np.asarray(
            [item["total_gouge_thickness_cm"] for item in results], dtype=float
        ),
        "gouge_travel_time_us_list": np.asarray(
            [item["gouge_travel_time_us"] for item in results], dtype=float
        ),
        "grid_dx_mm_list": np.asarray(
            [item["grid_dx_mm"] for item in results], dtype=float
        ),
        "gouge_1_num_cells_list": np.asarray(
            [item["gouge_1_num_cells"] for item in results], dtype=int
        ),
        "gouge_2_num_cells_list": np.asarray(
            [item["gouge_2_num_cells"] for item in results], dtype=int
        ),
        "misfit_list": np.asarray([item["misfit"] for item in results], dtype=float),
        "spectral_shape_distance_list": np.asarray(
            [item["spectral_shape_distance"] for item in results], dtype=float
        ),
        "target_gouge_travel_time_us": float(
            best["target_gouge_travel_time_us"]
        ),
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


def joint_kinematic_search_run(args):
    """Evaluate one joint ``(velocity contrast, thickness offset)`` candidate."""

    (
        candidate,
        observed_waveform,
        observed_time,
        stf_handler,
        misfit_interval,
        params,
        assembly_dict,
        fixed_damping,
        plot_output_path,
        enable_plotting,
    ) = args

    assembly_candidate = _kinematic_trial_assembly(
        assembly_dict, candidate,
        (candidate["gouge_velocity_1"], candidate["gouge_velocity_2"]),
        fixed_damping,
    )
    points_per_wavelength = optional_search_ppw(params, "joint_kinematic")
    simulation = run_dds_forward(
        assembly_candidate, observed_waveform, observed_time, stf_handler,
        misfit_interval, params,
        velocity_limits=extended_dds_velocity_limits(
            params, assembly_candidate,
        ),
        maximum_damping=fixed_damping,
        points_per_wavelength=points_per_wavelength,
        normalize_waveform=True,
        plot_output_path=plot_output_path,
        enable_plotting=enable_plotting,
    )

    result = dict(candidate)
    result["misfit"] = float(simulation.misfit)
    result.update(_gouge_grid_fields(simulation))
    return result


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

    output_dir = plot_output_path / "joint_kinematic_search"
    if save_plot:
        output_dir.mkdir(parents=True, exist_ok=True)
    plot_all = (
        save_plot and params.get("plot_candidate_waveforms", False)
        and bool(params.get("joint_kinematic_plot_all", False))
    )
    args_list = [
        (
            candidate,
            observed_waveform,
            observed_time,
            stf_handler,
            misfit_interval,
            params,
            assembly_dict,
            fixed_damping,
            output_dir,
            plot_all,
        )
        for candidate in candidates
    ]
    results = _evaluate_candidate_grid(
        joint_kinematic_search_run, args_list, params
    )
    results = sorted(
        results,
        key=lambda item: (item["thickness_offset_mm"], item["log_contrast"]),
    )
    best = min(results, key=lambda item: item["misfit"])
    contrast_axis, offset_axis, misfit_grid = joint_misfit_grid(results)
    if save_plot and _plot_objective_maps_enabled(params):
        plot_joint_kinematic_search(
            contrast_axis, offset_axis, misfit_grid, best,
            output_dir / "joint_kinematic_misfit.png",
        )

    assembly_best = _kinematic_trial_assembly(
        assembly_dict, best,
        (best["gouge_velocity_1"], best["gouge_velocity_2"]), fixed_damping,
    )
    assembly_dict.update(assembly_best)
    minimum_velocity, maximum_velocity = extended_dds_velocity_limits(
        params,
        assembly_dict,
    )

    best_output_path = output_dir / "best"
    if save_plot:
        best_output_path.mkdir(parents=True, exist_ok=True)
    best_simulation = run_dds_forward(
        assembly_dict, observed_waveform, observed_time,
        stf_handler, misfit_interval, params,
        velocity_limits=(minimum_velocity, maximum_velocity),
        maximum_damping=fixed_damping,
        points_per_wavelength=inputs["points_per_wavelength"],
        store_wavefield=bool(params.get('run_local_inversion', True)),
        normalize_waveform=True,
        enable_plotting=(
            save_plot and params.get("plot_waveform_comparisons", True)
        ),
        plot_output_path=best_output_path,
    )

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
        "log_contrast_list": np.asarray(
            [item["log_contrast"] for item in results], dtype=float
        ),
        "thickness_offset_mm_list": np.asarray(
            [item["thickness_offset_mm"] for item in results], dtype=float
        ),
        "gouge_velocity_1_list": np.asarray(
            [item["gouge_velocity_1"] for item in results], dtype=float
        ),
        "gouge_velocity_2_list": np.asarray(
            [item["gouge_velocity_2"] for item in results], dtype=float
        ),
        "gouge_thickness_1_cm_list": np.asarray(
            [item["gouge_thickness_1_cm"] for item in results], dtype=float
        ),
        "gouge_thickness_2_cm_list": np.asarray(
            [item["gouge_thickness_2_cm"] for item in results], dtype=float
        ),
        "stack_travel_time_list_us": np.asarray(
            [item["stack_travel_time_us"] for item in results], dtype=float
        ),
        "grid_dx_mm_list": np.asarray(
            [item["grid_dx_mm"] for item in results], dtype=float
        ),
        "gouge_1_num_cells_list": np.asarray(
            [item["gouge_1_num_cells"] for item in results], dtype=int
        ),
        "gouge_2_num_cells_list": np.asarray(
            [item["gouge_2_num_cells"] for item in results], dtype=int
        ),
        "target_stack_travel_time_us": float(
            best["target_stack_travel_time_us"]
        ),
        "best_log_contrast": float(best["log_contrast"]),
        "best_thickness_offset_mm": float(best["thickness_offset_mm"]),
        "best_gouge_velocity_1": float(best["gouge_velocity_1"]),
        "best_gouge_velocity_2": float(best["gouge_velocity_2"]),
        "best_gouge_thickness_1_cm": float(best["gouge_thickness_1_cm"]),
        "best_gouge_thickness_2_cm": float(best["gouge_thickness_2_cm"]),
        "best_misfit": float(best_simulation.misfit),
        "simulation_handler": best_simulation,
    }


def density_search_run(args):
    """Evaluate one common-density gouge candidate."""
    (
        gouge_density,
        observed_waveform,
        observed_time,
        stf_handler,
        misfit_interval,
        normalization_interval,
        params,
        assembly_dict,
        fixed_damping,
        plot_output_path,
        enable_plotting,
    ) = args
    assembly_candidate = with_common_gouge_density(
        assembly_dict, params, gouge_density
    )
    minimum_velocity, maximum_velocity = extended_dds_velocity_limits(
        params, assembly_candidate
    )
    simulation = run_dds_forward(
        assembly_candidate, observed_waveform, observed_time,
        stf_handler, misfit_interval, params,
        velocity_limits=(minimum_velocity, maximum_velocity),
        normalization_interval=normalization_interval,
        maximum_damping=fixed_damping,
        points_per_wavelength=optional_search_ppw(params, "density_search"),
        normalize_waveform=params['normalize_waveform'],
        enable_plotting=enable_plotting,
        plot_output_path=plot_output_path,
    )
    c1 = float(assembly_candidate["gouge_velocity_1"])
    c2 = float(assembly_candidate["gouge_velocity_2"])
    wave_type = assembly_candidate["wave_type"]
    z_side1 = float(assembly_candidate["side1_density"]) * float(
        assembly_candidate["side1_params"]["velocity" + wave_type]
    )
    z_central = float(assembly_candidate["central_density"]) * float(
        assembly_candidate["central_params"]["velocity" + wave_type]
    )
    z_side2 = float(assembly_candidate["side2_density"]) * float(
        assembly_candidate["side2_params"]["velocity" + wave_type]
    )
    z_gouge_1 = float(gouge_density) * c1
    z_gouge_2 = float(gouge_density) * c2
    echo_factor_1 = abs(
        (z_side1 - z_gouge_1) / (z_side1 + z_gouge_1)
        * (z_central - z_gouge_1) / (z_central + z_gouge_1)
    )
    echo_factor_2 = abs(
        (z_central - z_gouge_2) / (z_central + z_gouge_2)
        * (z_side2 - z_gouge_2) / (z_side2 + z_gouge_2)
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
    output_dir = plot_output_path / "density_search"
    if save_plot:
        output_dir.mkdir(parents=True, exist_ok=True)
    # Keep the same complete direct-arrival interval as the homogeneous grid.
    # Fit one scalar on this full window, consistently with the other grids.
    normalization_interval = misfit_interval
    plot_all = (
        save_plot and params.get("plot_candidate_waveforms", False)
        and bool(params.get("density_search_plot_all", False))
    )
    args_list = [
        (
            density,
            observed_waveform,
            observed_time,
            stf_handler,
            misfit_interval,
            normalization_interval,
            params,
            assembly_dict,
            fixed_damping,
            output_dir,
            plot_all,
        )
        for density in candidates
    ]
    results = _evaluate_candidate_grid(
        density_search_run, args_list, params
    )
    results = sorted(results, key=lambda item: item["gouge_density"])
    best = min(results, key=lambda item: item["misfit"])
    if save_plot and _plot_objective_maps_enabled(params):
        plot_density_search(results, output_dir / "gouge_density_misfit.png")

    assembly_best = with_common_gouge_density(
        assembly_dict, params, best["gouge_density"]
    )
    assembly_dict.update(assembly_best)
    minimum_velocity, maximum_velocity = extended_dds_velocity_limits(
        params, assembly_dict
    )
    best_output_path = output_dir / "best"
    if save_plot:
        best_output_path.mkdir(parents=True, exist_ok=True)
    best_simulation = run_dds_forward(
        assembly_dict, observed_waveform, observed_time,
        stf_handler, misfit_interval, params,
        velocity_limits=(minimum_velocity, maximum_velocity),
        normalization_interval=normalization_interval,
        maximum_damping=fixed_damping,
        points_per_wavelength=inputs["points_per_wavelength"],
        normalize_waveform=params['normalize_waveform'],
        enable_plotting=(
            save_plot and params.get("plot_waveform_comparisons", True)
        ),
        plot_output_path=best_output_path,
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
        "misfit_list": np.asarray([item["misfit"] for item in results], dtype=float),
        "nominal_echo_factor_list": np.asarray(
            [item["nominal_echo_factor"] for item in results], dtype=float
        ),
        "best_gouge_density_g_cm3": float(best["gouge_density"]),
        "best_misfit": float(best_simulation.misfit),
        "normalization_interval": normalization_interval,
        "simulation_handler": best_simulation,
    }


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
        params, candidate,
    )
    simulation = run_dds_forward(
        candidate, observed_waveform, observed_time,
        stf_handler, misfit_interval, params,
        velocity_limits=(minimum_velocity, maximum_velocity),
        normalization_interval=misfit_interval,
        maximum_damping=float(gouge_damping),
        points_per_wavelength=int(points_per_wavelength),
        normalize_waveform=params['normalize_waveform'],
        enable_plotting=plot_output_path is not None,
        plot_output_path=plot_output_path,
        plot_name_prefix=plot_name_prefix,
        **_global_objective_options(params),
    )
    spectral = _write_global_best_spectra(
        simulation, params, None, False,
    )
    return {
        "gouge_velocity": float(gouge_velocity),
        "gouge_damping": float(gouge_damping),
        "gouge_density_g_cm3": float(gouge_density),
        "waveform_shape_misfit": float(simulation.misfit),
        "spectral_shape_distance": float(
            spectral["recorded_vs_simulated_distance"]
        ),
        "trace_scale": float(simulation.trace_scale),
        "amplitude_ratio": float(simulation.objective_components["amplitude_ratio"]),
        "amplitude_misfit": float(simulation.objective_components["amplitude_misfit"]),
        "amplitude_scale_mode": ("fixed_steel_reference" if getattr(simulation, "source_calibration", None) else ("profiled_per_candidate" if simulation.normalize_waveform else "none")),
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
        impedance_material_search_run, args_list, params,
        stage_name=stage_name, points_per_wavelength=points_per_wavelength,
    )


def _material_result_arrays(results: list[Dict[str, float]]) -> Dict[str, np.ndarray]:
    return {
        "gouge_velocity_list": np.asarray(
            [item["gouge_velocity"] for item in results], dtype=float
        ),
        "gouge_damping_list": np.asarray(
            [item["gouge_damping"] for item in results], dtype=float
        ),
        "gouge_density_list_g_cm3": np.asarray(
            [item["gouge_density_g_cm3"] for item in results], dtype=float
        ),
        "waveform_shape_misfit_list": np.asarray(
            [item["waveform_shape_misfit"] for item in results], dtype=float
        ),
        "spectral_shape_distance_list": np.asarray(
            [item["spectral_shape_distance"] for item in results], dtype=float
        ),
    }


def _plot_profiled_material_results(
    results, *, metric_key, metric_label, output_path, elastic_only=False,
):
    # PROFILED_CONSTITUTIVE_MAPS_V1
    from lab_uw.visualization.material_maps import plot_material_maps
    modes = sorted({str(r.get("amplitude_scale_mode", "not_recorded")) for r in results})
    return plot_material_maps(results, metric_key=metric_key, metric_label=metric_label,
        output_path=output_path, elastic_only=elastic_only, scale_policy="; ".join(modes))


def _material_search_plot_directory(record_dir, mode):
    name = (
        "elastic_material_search" if mode == "elastic"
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
    """Common-material grid with physical density and optional KV damping.

    ``elastic`` fixes nu=0 everywhere. The same propagation kernel then
    solves rho*u_tt = d_x(rho*c**2*u_x) + rho*f*s, with the same boundary,
    source, receiver, direct window and per-candidate trace-scale conventions.
    This file currently implements one grid stage, labelled ``coarse``.
    """

    from lab_uw.workflows.dds import material_search_contract

    contract = material_search_contract(params, mode=mode)
    elastic_only = mode == "elastic"
    axes = contract["axes"]
    impedance_candidates = material_candidates(
        axes["velocity_cm_us"], axes["damping_cm2_us"], axes["density_g_cm3"]
    )
    impedance_ppw = contract["points_per_wavelength"]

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
        stage_name="elastic material search (nu=0)" if elastic_only else "coarse impedance search",
        plot_output_path=(
            output_dir / "all_forward"
            if save_plot and params.get("plot_candidate_waveforms", False)
            else None
        ),
    )
    impedance_best = min(impedance_results, key=lambda item: item["waveform_shape_misfit"])

    if save_plot and params.get("plot_constitutive_maps", True):
        gamma = _global_objective_options(params)["spectral_gamma"]
        _plot_profiled_material_results(
            impedance_results,
            metric_key="waveform_shape_misfit",
            metric_label=rf"$J_\gamma$ ($\gamma={gamma:g}$)",
            output_path=output_dir / "complete_misfit.png",
            elastic_only=elastic_only,
        )
        _plot_profiled_material_results(
            impedance_results,
            metric_key="spectral_shape_distance",
            metric_label=r"$D_f$",
            output_path=output_dir / "spectral_shape_distance.png",
            elastic_only=elastic_only,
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
        params, assembly_dict,
    )
    best_simulation = run_dds_forward(
        assembly_dict, observed_waveform, observed_time,
        stf_handler, misfit_interval, params,
        velocity_limits=(minimum_velocity, maximum_velocity),
        normalization_interval=misfit_interval,
        maximum_damping=float(impedance_best['gouge_damping']),
        points_per_wavelength=impedance_ppw,
        normalize_waveform=params['normalize_waveform'],
        enable_plotting=False,
        plot_output_path=output_dir,
        plot_name_prefix="best_elastic_fit_" if elastic_only else "best_impedance_fit_",
        **_global_objective_options(params),
    )
    best_spectral = _write_global_best_spectra(
        best_simulation, params, None, False,
    )
    print(
        f"{mode} material minimum (selected only by J_gamma): "
        f"c_g={1.0e4 * impedance_best['gouge_velocity']:.0f} m/s, "
        f"damping={impedance_best['gouge_damping']:.6f}, "
        f"rho_g={impedance_best['gouge_density_g_cm3']:.3f} g/cm^3, "
        f"J_gamma={best_simulation.misfit:.3f}, "
        f"D_f={best_spectral['recorded_vs_simulated_distance']:.4f}; "
        f"source_amplitude={params['source_receiver_config'].get('source_amplitude', 1.0):g}, "
        f"trace_scale={best_simulation.trace_scale:g}, "
        f"normalize_waveform={best_simulation.normalize_waveform}"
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
                "gouge_velocity", "gouge_damping", "gouge_density_g_cm3",
                "waveform_shape_misfit", "spectral_shape_distance",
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
        "elastic_best_spectral_distance": float(elastic_result["best_spectral_shape_distance"]),
        "kelvin_voigt_best_spectral_distance": float(kv_result["best_spectral_shape_distance"]),
    }
    print(
        "elastic / Kelvin-Voigt grid comparison: "
        f"J_elastic={elastic_sim.misfit:.6g}, J_KV={kv_sim.misfit:.6g}, "
        f"reduction={comparison['shape_misfit_reduction']:.6g}"
    )
    if save_plot:
        mask = sample_interval_mask(elastic_sim.misfit_interval, elastic_sim.observed_time.size)
        time = elastic_sim.observed_time[mask]
        fig, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
        axis.plot(time, elastic_sim.observed_waveform[mask], color="black", label="Recorded")
        axis.plot(time, elastic_sim.synthetic_waveform[mask], label=f"Elastic, nu=0: J={elastic_sim.misfit:.4g}")
        axis.plot(time, kv_sim.synthetic_waveform[mask], label=f"Kelvin-Voigt: J={kv_sim.misfit:.4g}")
        axis.set_xlabel("Time [us]")
        axis.set_ylabel("Amplitude")
        axis.set_title("Best homogeneous physical-density models: direct arrival")
        axis.grid(alpha=0.2)
        axis.legend()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=200)
        plt.close(fig)
    return comparison


def global_search_homogeneus(
    observed_waveform: np.ndarray,
    waveform_metadata: Dict[str,Any],
    outfile_name: str,
    stf_handler : UltrasonicDataHandler,
    params: Dict[str, Any],
    assembly_dict: Dict[str,Any],
) -> Dict[str, Union[float, np.ndarray, None]]:

    from lab_uw.configuration.experiment import validate_global_search

    validate_global_search(params)
    if params.get("teeth_continuous_enabled", False):
        from lab_uw.teeth_continuous_search import search_continuous_global
        return search_continuous_global(
            observed_waveform, waveform_metadata, outfile_name,
            stf_handler, params, assembly_dict,
        )
    if params.get("teeth_bank_enabled", False):
        from lab_uw.teeth_bank_search import search_bank_global
        return search_bank_global(observed_waveform, waveform_metadata, outfile_name,
                                  stf_handler, params, assembly_dict)
    # Unpack needed dictionaries entries
    observed_time          = waveform_metadata['time_ax_waveform']         # time axes for the samples of a single waveform acquisition
    minimum_SNR            = params['minimum_SNR']
    plot_save_interval     = params['plot_save_interval']
    movie_save_interval    = params['movie_save_interval']
    maps = _plot_objective_maps_enabled(params)
    if "plot_objective_maps" not in params:
        params = dict(params, plot_objective_maps=maps)
    outdir_path_image      = params['outdir_path_image']

    velocity_contrast_enabled = bool(
        params.get("velocity_contrast_search_enabled", False)
    )
    thickness_search_enabled = bool(
        params.get("gouge_thickness_search_enabled", False)
    )
    joint_kinematic_enabled = bool(
        params.get("joint_kinematic_search_enabled", False)
    )
    density_search_enabled = bool(
        params.get("density_search_enabled", False)
    )
    from lab_uw.workflows.dds import material_search_contract

    contract = material_search_contract(params)
    mode = contract["mode"]
    compare_elastic = params.get("compare_elastic_material", False)
    post_impedance_thickness_enabled = params.get(
        "post_impedance_thickness_search_enabled", False
    )
    needs_geometry_seed = (
        velocity_contrast_enabled or thickness_search_enabled
        or joint_kinematic_enabled or density_search_enabled
    )

    reference_gouge_thickness_1 = float(assembly_dict["gouge_thickness_1"])
    reference_gouge_thickness_2 = float(assembly_dict["gouge_thickness_2"])

    rec_n = assembly_dict["rec_n"]
              
    # Evaluate SNR    
    waveform_snr = evaluate_snr(
        observed_time,
        observed_waveform,
        assembly_dict["steel_only_time_wave"],
    )
    if  waveform_snr < minimum_SNR:
        normal_stress = assembly_dict["normal_stress"]
        shear_stress = assembly_dict["shear_stress"]
        print(f"SNR {waveform_snr:.2f} < {minimum_SNR}. Skipping rec n: {rec_n}, Normal Stress: {normal_stress:.2f}, Shear Stress: {shear_stress:.2f}.")
        return {"simulation_handler": None}

    misfit_interval = global_direct_window(
        observed_time, assembly_dict, params, predict_event_windows
    )

    scheduled = assembly_dict["idx_wave"] % plot_save_interval == 0
    comparisons = params.get("plot_waveform_comparisons", True)
    candidate_plots = scheduled and params.get(
        "plot_candidate_waveforms", False
    )
    save_plot = scheduled and (
        maps or comparisons or candidate_plots
        or params.get("plot_constitutive_maps", True)
    )
    save_movie = (
        comparisons and assembly_dict["idx_wave"] % movie_save_interval == 0
    )

    plot_output_name = outfile_name
    plot_output_path = Path(outdir_path_image / plot_output_name)
    homogeneous_best_misfit = None
    homogeneous_spectral_result = None
    homogeneous_search = None
    best_gouge_velocity = None
    if needs_geometry_seed:
        # Historical normalized-density seed for explicitly requested
        # geometric stages and the common-density diagnostic.
        assembly_dict["density_model_enabled"] = False
        gouge_velocity_list = params["velocity_initial_list"]
        gouge_damping_list = params["damping_initial_list"]
        plot_output_global = plot_output_path / "global_search_homogeneus"
        if save_plot:
            plot_output_global.mkdir(parents=True, exist_ok=True)
        movie_output_path = (
            outdir_path_image / f"{outfile_name}.mp4" if save_movie else None
        )
        # The serial dispatch avoids duplicating large numerical arrays.

        def _build_args(gouge_velocity: float, gouge_damping: float):
            seed = set_assembly_dict_guessed_with_gouge_velocity_and_damping(
                assembly_dict,
                (gouge_velocity, gouge_velocity),
                (gouge_damping, gouge_damping),
            )
        
            # Return all arguments in a single tuple
            return (
                observed_waveform,
                observed_time,
                stf_handler,
                misfit_interval,
                params,
                seed,
                plot_output_global if candidate_plots else None,
            )

        args_list = [
            _build_args(v, d)
            for v, d in product(gouge_velocity_list, gouge_damping_list)
        ]
        results = _evaluate_candidate_grid(
            global_search_run, args_list, params,
        )

        # Sort results by velocity
        results_sorted = sorted(results, key=lambda x: x[0])
        gouge_velocity_list = np.array([res[0] for res in results_sorted])
        objective_list = np.array([res[1] for res in results_sorted])
        misfit_interval_list = np.array([res[2] for res in results_sorted])
        gouge_damping_list = np.array([res[3] for res in results_sorted])

        # The objective selects the winner. Df is diagnostic.
        homogeneous_spectral_distance_list = np.array(
            [res[4] for res in results_sorted]
        )
        if scheduled and maps:
            from lab_uw.visualization.material_maps import (
                plot_homogeneous_maps,
            )

            plot_homogeneous_maps(
                results_sorted, plot_output_global,
                spectral_gamma=_global_objective_options(params)[
                    "spectral_gamma"
                ], levels=params.get("objective_map_levels"),
            )
        #####################################################
        # RE RUN WITH THE BEST MISFIT PARAMETERS
        ###################################################
        min_idx = np.argmin(objective_list)
        best_gouge_velocity = gouge_velocity_list[min_idx]
        best_gouge_damping = gouge_damping_list[min_idx]

        misfit_interval = misfit_interval_list[min_idx]
        assembly_dict["gouge_velocity_1"] = best_gouge_velocity
        assembly_dict["gouge_velocity_2"] = best_gouge_velocity
        assembly_dict["gouge_damping_1"] = best_gouge_damping
        assembly_dict["gouge_damping_2"] = best_gouge_damping
        gouge_thickness = assembly_dict["gouge_thickness_1"]
        print(
            f"rec n: {rec_n}: min misfit at velocity = "
            f"{best_gouge_velocity:.4f} cm/μs, damping: "
            f"{best_gouge_damping:.5f} arrival time: "
            f"{observed_time[misfit_interval][0]:.2f}, "
            f"thickness: {gouge_thickness:.2f}"
        )

        # Check boundary
        velocity_boundary = best_gouge_velocity in (
            np.min(gouge_velocity_list), np.max(gouge_velocity_list)
        )
        damping_boundary = best_gouge_damping in (
            np.min(gouge_damping_list), np.max(gouge_damping_list)
        )
        if velocity_boundary or damping_boundary:
            print(
                "Minimum misfit is on the search boundary: "
                f"velocity={velocity_boundary}, damping={damping_boundary}"
            )
            # params["velocity_range"] = 2*params["velocity_range"]

        minimum_velocity, maximum_velocity = legacy_dds_velocity_limits(
            assembly_dict, params.get("min_velocity2simulate"),
            params.get("max_velocity2simulate"),
        )
        maximum_damping = max(
            assembly_dict["gouge_damping_1"], assembly_dict["gouge_damping_2"]
        )

        simulation = run_dds_forward(
            assembly_dict, observed_waveform, observed_time,
            stf_handler, misfit_interval, params,
            velocity_limits=(minimum_velocity, maximum_velocity),
            maximum_damping=maximum_damping,
            points_per_wavelength=params['points_per_wavelength'],
            store_wavefield=False,
            normalize_waveform=params['normalize_waveform'],
            enable_plotting=scheduled and comparisons,
            plot_output_path=plot_output_global,
            plot_name_prefix='best_homogeneus_fit_',
            movie_output_path=movie_output_path,
            **_global_objective_options(params),
        )

        homogeneous_best_misfit = float(simulation.misfit)
        homogeneous_spectral_result = _write_global_best_spectra(
            simulation, params, plot_output_global, scheduled and comparisons
        )
        homogeneous_assembly = deepcopy(assembly_dict)
        homogeneous_search = {
            "velocity_cm_us": gouge_velocity_list,
            "damping_cm2_us": gouge_damping_list,
            "objective": objective_list,
            "spectral_shape_distance": homogeneous_spectral_distance_list,
        }
    contrast_result = None
    thickness_result = None
    joint_result = None
    density_result = None
    impedance_material_result = None
    elastic_material_result = None
    absorption_comparison = None
    post_impedance_thickness_result = None

    # The one-dimensional stages are independent diagnostics around exactly
    # the same homogeneous optimum.  If a joint stage follows, they remain in
    # receiver-only mode; only the final joint model may retain a wavefield for
    # a later local inversion.
    stage_inputs = dict(
        observed_waveform=observed_waveform,
        observed_time=observed_time,
        stf_handler=stf_handler,
        misfit_interval=misfit_interval,
        plot_output_path=plot_output_path,
        save_plot=save_plot,
    )
    diagnostic_params = dict(params)
    if joint_kinematic_enabled:
        diagnostic_params["run_local_inversion"] = False

    if velocity_contrast_enabled:
        contrast_assembly = deepcopy(homogeneous_assembly)
        contrast_result = search_constant_time_velocity_contrast(
            **stage_inputs,
            params=diagnostic_params,
            assembly_dict=contrast_assembly,
            homogeneous_velocity=float(best_gouge_velocity),
            fixed_damping=float(best_gouge_damping),
        )
    if thickness_search_enabled:
        thickness_assembly = deepcopy(homogeneous_assembly)
        thickness_result = search_constant_total_gouge_thickness(
            **stage_inputs,
            params=diagnostic_params,
            assembly_dict=thickness_assembly,
            fixed_velocity=float(best_gouge_velocity),
            fixed_damping=float(best_gouge_damping),
        )
    if joint_kinematic_enabled:
        joint_assembly = deepcopy(homogeneous_assembly)
        joint_result = search_joint_constant_time_kinematics(
            **stage_inputs,
            params=params,
            assembly_dict=joint_assembly,
            homogeneous_velocity=float(best_gouge_velocity),
            fixed_damping=float(best_gouge_damping),
        )
        assembly_dict.update(joint_assembly)
        simulation = joint_result["simulation_handler"]
    elif velocity_contrast_enabled and thickness_search_enabled:
        # This combination is retained for backward-compatible exploratory
        # runs.  The requested four-stage workflow should enable the joint
        # search, which supersedes this tie-breaking branch.
        if contrast_result["best_misfit"] <= thickness_result["best_misfit"]:
            assembly_dict.update(contrast_assembly)
            simulation = contrast_result["simulation_handler"]
        else:
            assembly_dict.update(thickness_assembly)
            simulation = thickness_result["simulation_handler"]
    elif velocity_contrast_enabled:
        assembly_dict.update(contrast_assembly)
        simulation = contrast_result["simulation_handler"]
    elif thickness_search_enabled:
        assembly_dict.update(thickness_assembly)
        simulation = thickness_result["simulation_handler"]

    if density_search_enabled:
        density_result = search_common_gouge_density(
            **stage_inputs,
            params=params,
            assembly_dict=assembly_dict,
            fixed_damping=float(best_gouge_damping),
        )
        simulation = density_result["simulation_handler"]

    if compare_elastic:
        elastic_material_result = search_joint_impedance_material(
            **stage_inputs, params=params,
            assembly_dict=deepcopy(assembly_dict), mode="elastic",
        )

    if mode == "elastic":
        elastic_material_result = search_joint_impedance_material(
            **stage_inputs, params=params, assembly_dict=assembly_dict,
            mode="elastic",
        )
        primary = elastic_material_result
        prefix = "elastic"
    else:
        impedance_material_result = search_joint_impedance_material(
            **stage_inputs, params=params, assembly_dict=assembly_dict,
            mode=mode,
        )
        primary = impedance_material_result
        prefix = "impedance"
        if elastic_material_result is not None:
            absorption_comparison = _compare_elastic_kelvin_voigt(
                elastic_material_result,
                impedance_material_result,
                output_path=plot_output_path / "elastic_vs_kelvin_voigt.png",
                save_plot=scheduled and comparisons,
            )
    simulation = primary["simulation_handler"]

    if post_impedance_thickness_enabled:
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
    spectral_result = None
    if params.get("spectral_diagnostics_enabled", True):
        spectral_result = _write_global_best_spectra(
            simulation, params, None, False,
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
        'best_homogeneous_gouge_velocity': best_gouge_velocity,
        'best_gouge_velocity_1': best_velocity_1,
        'best_gouge_velocity_2': best_velocity_2,
        'reference_gouge_thickness_1_cm': reference_gouge_thickness_1,
        'reference_gouge_thickness_2_cm': reference_gouge_thickness_2,
        'best_gouge_thickness_1_cm': best_thickness_1,
        'best_gouge_thickness_2_cm': best_thickness_2,
        "gouge_damping_list": primary["coarse"]["gouge_damping_list"],
        "best_gouge_damping": primary[f"{prefix}_best_gouge_damping"],
        "global_objective_list": primary["coarse"][
            "waveform_shape_misfit_list"
        ],
        "homogeneous_search": homogeneous_search,
        'homogeneous_spectral_diagnostics': homogeneous_spectral_result,
        'global_spectral_gamma': _global_objective_options(params)["spectral_gamma"],
        'homogeneous_best_misfit': homogeneous_best_misfit,
        'velocity_contrast_result': contrast_result,
        'gouge_thickness_result': thickness_result,
        'joint_kinematic_result': joint_result,
        'density_result': density_result,
        'impedance_material_result': impedance_material_result,
        'elastic_material_result': elastic_material_result,
        'absorption_comparison': absorption_comparison,
        "selected_material_model": mode,
        "global_material_search": contract,
        'post_impedance_thickness_result': post_impedance_thickness_result,
        'spectral_diagnostics': spectral_result,
        'spectral_shape_distance': (
            None
            if spectral_result is None
            else spectral_result['recorded_vs_simulated_distance']
        ),
        "best_gouge_density_g_cm3": primary[
            f"{prefix}_best_gouge_density_g_cm3"
        ],
        "simulation_handler": simulation
    }
    return output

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
        plot_output_global
    ) = args

    minimum_velocity, maximum_velocity = legacy_dds_velocity_limits(
        assembly_dict_guessed, params["min_velocity2simulate"],
        params["max_velocity2simulate"], cast_configured=False,
    )
    maximum_damping  = max(assembly_dict_guessed["gouge_damping_1"],assembly_dict_guessed["gouge_damping_2"])

    # Call DDS_UW_simulation with gouge_velocity_tuple
    all_forward_path = (
        Path(plot_output_global) / "all_forward" if plot_output_global
        else None
    )
    simulation = run_dds_forward(
        assembly_dict_guessed, observed_waveform, observed_time,
        stf_handler, misfit_interval, params,
        velocity_limits=(minimum_velocity, maximum_velocity),
        maximum_damping=maximum_damping,
        points_per_wavelength=params['points_per_wavelength'],
        normalize_waveform=params['normalize_waveform'],
        enable_plotting=all_forward_path is not None,
        plot_output_path=all_forward_path,
        **_global_objective_options(params),
    )
    
    candidate_objective = simulation.misfit
    gouge_velocity = assembly_dict_guessed["gouge_velocity_1"]
    gouge_damping  = assembly_dict_guessed["gouge_damping_1"]

    spectral = _write_global_best_spectra(simulation, params, None, False)
    return (
        gouge_velocity, candidate_objective, misfit_interval, gouge_damping,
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
        iter_dds_files, load_dds_source, prepare_dds_assembly,
        read_dds_mechanics,
    )

    configuration = _load_experiment_cli()
    params = configuration["params"]
    npz = params.get("adaptive_noise_preselection", {}).get("input_npz")
    if npz:
        process_uw_file(
            infile_path=npz, uw_data_handler=None, mechanical_dataframe=None,
            stf_handler=None, assembly_dict=None,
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
        configuration, mechanical, sync_peaks,
        steel_only_time=assembly["steel_only_time_wave"],
        source_calibration=stf_handler.metadata.get("source_calibration"),
    ):
        results = configuration["outdir_path_l2norm"]
        images = configuration["outdir_path_image"]
        results.mkdir(parents=True, exist_ok=True)
        images.mkdir(parents=True, exist_ok=True)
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


if __name__ == "__main__":
    main()
