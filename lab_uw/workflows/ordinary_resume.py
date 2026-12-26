"""Resume an ordinary DDS result stream from its accepted checkpoints."""

import pickle
from collections.abc import Callable, Iterable, Sequence
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from lab_uw.data_io.adaptive_checkpoint import (
    require_checkpoint_observations,
    require_profile_domain,
)
from lab_uw.data_io.adaptive_results import (
    apply_checkpoint_runtime,
    build_local_result_row,
    capture_local_continuation_state,
    is_global_result_row,
    load_pickle_stream,
    restore_local_continuation_state,
)
from lab_uw.data_io.calibrated_source import (
    require_checkpoint_source,
    require_saved_source_identity,
    validate_handler,
)
from lab_uw.data_io.ultrasonic import UltrasonicDataHandler
from lab_uw.execution.local import local_refine_waveform, plan_saved_lanes
from lab_uw.execution.selection import enabled
from lab_uw.inversion.parameters import require_checkpoint_policy
from lab_uw.modeling.geometry import physical_dds
from lab_uw.modeling.modeler import UltrasonicModeler

from .continuation import (
    assemble_saved_dds,
    rebuild_saved_model,
    require_global_material,
    require_rebuildable_reference,
)


def _saved_state(row):
    state = row.get("local_continuation_state")
    return row.get("global_continuation_state") if state is None else state


def require_ordinary_local_objective(row, stf_handler, params):
    if "global_material_mode" not in params:
        return
    from lab_uw.processing.windows import local_objective_settings

    saved = row.get("ordinary_local_objective")
    if saved != local_objective_settings(stf_handler, params):
        raise ValueError(
            "Ordinary local objective contract differs or is missing; "
            "use the original settings or regenerate the checkpoint."
        )


def read_ordinary_checkpoint(
    results_pkl: Path,
    params: dict,
    stf_handler: UltrasonicDataHandler,
) -> tuple[dict, list[dict]] | None:
    """Check the ordinary resume contract before any selection or output."""
    if (
        enabled(params)
        or params.get("source_gain_scan", {}).get("enabled")
        or any(
            params.get(key, {}).get("enabled") and params[key].get("only")
            for key in ("mechanical_selection_inspection", "wave_difference_diagnostic")
        )
        or not params.get("resume_from_pickle", True)
        or not params.get("run_local_inversion", True)
        or not results_pkl.exists()
        or not results_pkl.stat().st_size
    ):
        return None

    existing_rows = load_pickle_stream(results_pkl)
    global_rows = [row for row in existing_rows if is_global_result_row(row)]
    if len(global_rows) != 1:
        raise ValueError("Ordinary resume requires one global checkpoint")
    global_row = global_rows[0]
    require_global_material(global_row, params)
    require_ordinary_local_objective(global_row, stf_handler, params)
    return global_row, [row for row in existing_rows if not is_global_result_row(row)]


def _resume_checkpoint_state(
    *,
    saved_row: dict[str, Any],
    global_row: dict[str, Any],
    paired_row,
    observed_waveform_data: np.ndarray,
    waveform_metadata: dict[str, Any],
    stf_handler: UltrasonicDataHandler,
    params: dict[str, Any],
    prepared_assembly: dict[str, Any],
    seed_grid=None,
) -> tuple[dict[str, Any], UltrasonicModeler, dict[str, Any]]:
    assembly, simulation = rebuild_saved_model(
        saved_row=saved_row,
        global_row=global_row,
        paired_row=paired_row,
        observed_waveform_data=observed_waveform_data,
        waveform_metadata=waveform_metadata,
        stf_handler=stf_handler,
        params=params,
        base_assembly=prepared_assembly,
        prepared_assembly=prepared_assembly,
    )
    stored_state = _saved_state(saved_row)
    if params.get("global_material_mode"):
        assembly = restore_local_continuation_state(
            simulation, stored_state, source_checked=True
        )
        apply_checkpoint_runtime(
            simulation, stored_state["restart_runtime"], seed_grid=seed_grid
        )
    continuation_state = (
        deepcopy(stored_state)
        if stored_state is not None
        else capture_local_continuation_state(assembly, simulation)
    )
    return assembly, simulation, continuation_state


def _append_rows(path: Path, rows: Iterable[dict]) -> None:
    with path.open("ab") as stream:
        for row in rows:
            pickle.dump(row, stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()


def _complete_anchor(
    results_pkl, outfile_name, params, assembly, simulation, stf_handler
):
    """Refine the saved global anchor when its local checkpoint is missing."""
    rec_n = int(assembly["rec_n"])
    result = local_refine_waveform(
        outfile_name=f"{outfile_name}_rec_n_{rec_n}",
        params=params,
        assembly_dict=assembly,
        simulation=simulation,
        stf_handler=stf_handler,
    )
    simulation = result.get("simulation_handler")
    if simulation is None:
        raise RuntimeError("resume could not refine the anchor waveform")
    row = build_local_result_row(
        rec_n=rec_n, assembly_dict=assembly, simulation=simulation, result_local=result
    )
    row["local_anchor_stride"] = params["local_anchor_stride"]
    row["local_records_per_worker"] = int(params.get("local_records_per_worker", 3))
    _append_rows(results_pkl, (row,))
    return row, simulation


def _restore_lane_seeds(
    restore,
    paired_rows,
    completed,
    global_row,
    anchor,
    specs,
    seed_assemblies,
    results_pkl,
    outfile_name,
    params,
    stf_handler,
):
    def restore_at(position, seed_grid=None):
        return restore(
            saved_row=completed.get(position, global_row),
            paired_row=paired_rows[position],
            prepared_assembly=seed_assemblies[position],
            seed_grid=seed_grid,
        )

    assembly, simulation, anchor_state = restore_at(anchor)
    if anchor not in completed:
        completed[anchor], simulation = _complete_anchor(
            results_pkl, outfile_name, params, assembly, simulation, stf_handler
        )
        anchor_state = deepcopy(completed[anchor]["local_continuation_state"])

    states = {anchor: anchor_state}
    for spec in specs:
        predecessor = spec.pop("predecessor")
        if predecessor not in states:
            _, _, states[predecessor] = restore_at(predecessor, simulation.grid_handler)
        spec["continuation_state"] = states[predecessor]
    return assembly, simulation


class OrdinaryResumePlan(NamedTuple):
    """Validated missing lanes and their saved seeds in the paired table."""

    global_row: dict
    anchor: int
    completed: dict[int, dict]
    lanes: list[dict]
    total: int
    params: dict
    seed_assemblies: dict[int, dict]


def _validate_saved_profiles(assembly, row, embedding_mode):
    side = assembly["side1_params"]
    width = 0.0 if embedding_mode == "effective_surface" else side["pzt_layer_width"]
    length = (
        physical_dds(assembly).length_cm
        if "physical_blocks" in assembly
        else float(np.sum(assembly["sample_dimensions"]))
    ) + 2 * width
    profiles = {
        "velocity": row["velocity_profile"],
        "damping": row["damping_profile"],
    }
    if row.get("density_profile") is not None:
        profiles["density"] = row["density_profile"]
    for quantity, profile in profiles.items():
        require_profile_domain(row["x_axis_cm"], profile, (0.0, length), quantity)


def _require_seed_runtime(row, is_local, params, calibration, waveform, time):
    state = _saved_state(row)
    runtime = state.get("restart_runtime") if state else None
    if runtime is None:
        raise ValueError("DDS material resume requires a complete runtime checkpoint")
    if is_local:
        require_checkpoint_policy(state, params)
    require_checkpoint_source(state, calibration)
    require_checkpoint_observations(runtime, waveform, time)


def _require_same_mount(row, base):
    """Reject changes of physical inputs before reconstructing a saved operator."""
    state = _saved_state(row) or {}
    original = state.get("assembly_dict", {})
    for key in ("catalog_sha256", "block_names", "mounted_sensors"):
        if key == "block_names" and "catalog_sha256" not in base:
            continue
        if original.get(key) != base.get(key):
            raise ValueError("Block catalog or mounting differs from saved model")


def _validate_resume_seeds(
    global_row,
    anchor,
    completed,
    lane_specs,
    paired_rows,
    params,
    waveforms,
    time,
    stf_handler,
    base_assembly,
):
    calibration = validate_handler(stf_handler)
    require_saved_source_identity(global_row, calibration)
    require_rebuildable_reference(global_row)
    _require_same_mount(global_row, base_assembly)
    seeds = dict.fromkeys([anchor, *(spec["predecessor"] for spec in lane_specs)])
    assemblies = {}
    for position in seeds:
        is_local = position in completed
        row = completed.get(position, global_row)
        if is_local:
            require_saved_source_identity(row, calibration)
            _require_same_mount(row, base_assembly)
        paired_row = paired_rows[position]
        if params.get("global_material_mode"):
            _require_seed_runtime(
                row,
                is_local,
                params,
                calibration,
                waveforms[int(paired_row.uw_idx)],
                time,
            )
        assembly = assemble_saved_dds(
            row, global_row, paired_row, params, base_assembly
        )
        _validate_saved_profiles(assembly, row, params["embedding_mode"])
        assemblies[position] = assembly
    return assemblies


def plan_ordinary_resume(
    checkpoint: tuple[dict, list[dict]],
    paired_rows: Sequence,
    params: dict,
    observed_waveform_data: np.ndarray,
    observed_time: np.ndarray,
    stf_handler: UltrasonicDataHandler,
    base_assembly: dict,
) -> OrdinaryResumePlan:
    """Resolve lanes and check the seeds before output or reconstruction."""
    global_row, local_rows = checkpoint
    anchor, completed, lane_specs, total, resume_params = plan_saved_lanes(
        global_row, local_rows, paired_rows, params
    )
    seed_assemblies = {}
    if lane_specs or anchor not in completed:
        seed_assemblies = _validate_resume_seeds(
            global_row,
            anchor,
            completed,
            lane_specs,
            paired_rows,
            resume_params,
            observed_waveform_data,
            observed_time,
            stf_handler,
            base_assembly,
        )
    return OrdinaryResumePlan(
        global_row, anchor, completed, lane_specs, total, resume_params, seed_assemblies
    )


def resume_ordinary_local_inversions(
    *,
    plan: OrdinaryResumePlan,
    results_pkl: Path,
    paired_rows: Sequence,
    observed_waveform_data: np.ndarray,
    waveform_metadata: dict,
    outfile_name: str,
    stf_handler: UltrasonicDataHandler,
    run_workers: Callable,
) -> None:
    """Continue missing lanes after preflight, using the accepted state and data."""
    global_row, anchor, completed, lane_specs, total, resume_params, seed_assemblies = (
        plan
    )
    restore = partial(
        _resume_checkpoint_state,
        global_row=global_row,
        observed_waveform_data=observed_waveform_data,
        waveform_metadata=waveform_metadata,
        stf_handler=stf_handler,
        params=resume_params,
    )
    anchor_assembly, anchor_simulation = _restore_lane_seeds(
        restore,
        paired_rows,
        completed,
        global_row,
        anchor,
        lane_specs,
        seed_assemblies,
        results_pkl,
        outfile_name,
        resume_params,
        stf_handler,
    )
    print(
        f"resume: {len(completed)}/{total} local inversions already saved; "
        f"continuing {total - len(completed)} missing records in "
        f"{len(lane_specs)} active lanes",
        flush=True,
    )
    if not lane_specs:
        return

    parallel_rows = run_workers(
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
    _append_rows(results_pkl, (row for _, row in parallel_rows))
