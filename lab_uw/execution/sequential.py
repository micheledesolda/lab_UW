"""One chronological reference, noise-based model reuse, and explicit
stop reasons.
"""

from __future__ import annotations

import hashlib
import io
import pickle
from copy import copy, deepcopy
from pathlib import Path

import numpy as np

from lab_uw.data_io import adaptive_checkpoint
from lab_uw.data_io.adaptive_results import (
    build_checkpoint_row,
    iter_result_rows,
    load_pickle_stream,
    merge_iteration_history,
    record_gate,
    restore_checkpoint_runtime,
    restore_local_continuation_state,
    write_checkpoint,
)
from lab_uw.inversion.kinematics import (
    ensure_reference,
    reference_from_state,
)
from lab_uw.inversion.objective import relative_waveform_objective
from lab_uw.inversion.parameters import (
    policy_changes as optimizer_policy_changes,
)
from lab_uw.inversion.parameters import (
    policy_digest as optimizer_policy_digest,
)
from lab_uw.inversion.parameters import (
    settings as optimizer_settings,
)
from lab_uw.modeling.geometry import compute_dds_travel_time
from lab_uw.workflows.continuation import rebuild_saved_model

from .local import local_refine_waveform
from .selection import (
    _masks,
    _reference_threshold,
    check_resume_identity,
    confirm_gate,
    gate_decision,
    resume_identity,
    settings,
    trace_index,
    update_assembly_dict_with_mech_data,
    validate,
)


def _adopt_optimizer_policy(state, params, *, position=None, simulation=None):
    policy = optimizer_settings(params)
    expected = optimizer_policy_digest(policy)
    previous = state.get("optimization_policy_fingerprint")
    if state.get("pending_position") is not None and previous is None:
        raise ValueError("Missing pending optimizer fingerprint")
    if previous is not None and previous != expected:
        stopping = state.get("pending_stopping") or {}
        continuation = stopping.get("continuation") or {}
        old = continuation.get("policy")
        if (
            position is None
            or state.get("pending_position") != position
            or state.get("reference_position") != position
            or stopping.get("converged", False)
            or continuation.get("optimizer_revision") not in (3, 4, 5)
            or not isinstance(old, dict)
            or not continuation.get("problem_identity")
        ):
            raise ValueError(
                "Material optimizer policy changed after a completed"
                " reference. Use a separate result sequence to verify that"
                " reference with new settings."
            )
        if optimizer_policy_digest(old) != previous:
            raise ValueError(
                "Pending optimizer policy and saved fingerprint disagree;"
                " resume refused."
            )
        changes = optimizer_policy_changes(old, policy)
        change = {
            "position": int(state["pending_position"]),
            "rec_n": int(state["reference_rec_n"]),
            "iteration": int(continuation.get("last_iteration", 0)),
            "old_fingerprint": previous,
            "new_fingerprint": expected,
            "changes": changes,
        }
        state.setdefault("optimization_policy_changes", []).append(change)
        simulation._adaptive_policy_change = (
            continuation["problem_identity"],
            previous,
            expected,
        )
    state["optimization_policy_fingerprint"] = expected
    state["optimization_policy"] = deepcopy(policy)
    state["optimization_revision"] = 3


def _write_row(
    stream,
    simulation,
    assembly,
    result,
    state,
    action,
    decision,
    grid_before,
):
    row = build_checkpoint_row(assembly, simulation, result)
    stopping = getattr(simulation, "local_stop_diagnostics", None) or {}
    if stopping and stopping.get("initial_misfit") is not None:
        gain = float(stopping["initial_misfit"]) - float(simulation.misfit)
        level = stopping.get("noise_level_single")
        row["adaptive_update_gain"] = {
            "absolute_gain": gain,
            "noise_level_single": level,
            "gain_over_noise": None if not level else gain / float(level),
            "context": getattr(simulation, "adaptive_stop_context", None),
            "interpretation": (
                "Operational gain scale, not a statistical significance test."
            ),
        }
    row["adaptive_state"] = deepcopy(state)
    row["adaptive_inversion"] = {
        "schema": 1,
        "action": action,
        **adaptive_checkpoint.reference_fields(
            int(state["reference_rec_n"]),
            int(state["reference_idx_wave"]),
            int(state["reference_position"]),
        ),
        "reference_stop_reason": state.get("reference_stop_reason"),
        "reference_ready": state.get("reference_ready", True),
        "stop_reason": (
            adaptive_checkpoint.reuse_stop_reason(decision.get("gate_status"))
            if action == "reused"
            else (simulation.local_stop_diagnostics or {}).get(
                "reason", "budget_exhausted"
            )
        ),
        "optimized": action != "reused",
        "selection_source": state.get("selection_source", "sequential_gate"),
        **adaptive_checkpoint.decision_fields(
            grid_before.layer_starts,
            simulation.grid_handler.layer_starts,
            decision,
            getattr(simulation, "local_stop_diagnostics", None),
            copy_decision=False,
        ),
    }
    pickle.dump(row, stream, protocol=pickle.HIGHEST_PROTOCOL)
    stream.flush()
    return row


def _pending_path(results_pkl):
    return Path(results_pkl).with_name(Path(results_pkl).name + ".adaptive_pending.pkl")


def _sequence_state(simulation, params, stf_handler, fingerprint, state):
    """Bind the gate to its original signal and noise windows."""
    validate(params)
    s = settings(params)
    preselected = params.get("_adaptive_preselection") is not None
    if state is None:
        signal, noise = _masks(
            simulation,
            s,
            stf_handler=stf_handler,
            params=params,
            compute_travel_time=compute_dds_travel_time,
        )
        state = {
            "schema": 1,
            "fingerprint": fingerprint,
            "signal_mask": signal,
            "noise_mask": noise,
            "reference_observed": None,
            "reference_position": None,
        }
    elif state["fingerprint"] != fingerprint:
        raise ValueError(
            "Adaptive resume settings/data selection/STF changed. Restore"
            " settings or use a new output folder."
        )
    _adopt_optimizer_policy(state, params)
    if preselected:
        state["selection_source"] = "adaptive_preselection"
    state["effective_configuration"] = {
        "adaptive_inversion": settings(params),
        "local_optimizer": optimizer_settings(params),
        "local_misfit_duration_us": params["local_misfit_duration_us"],
        "local_update_strategy": "material_search",
    }
    simulation.adaptive_signal_mask = state["signal_mask"].copy()
    simulation.adaptive_noise_mask = state["noise_mask"].copy()
    simulation.require_local_model_adjoint_configuration()
    ensure_reference(simulation)
    return state


def _record_gate(
    state, params, simulation, row, assembly, outfile_name, first, continuing
):
    """Apply the existing confirmation rule and report the data comparison."""
    observed = simulation.observed_waveform
    s = settings(params)
    preselected = params.get("_adaptive_preselection") is not None
    decision = (
        deepcopy(state.get("pending_decision", {}))
        if continuing and not preselected
        else {}
    )
    reuse = False
    gate_reference = (
        state.get("pending_gate_reference_observed")
        if continuing
        else state.get("reference_observed")
    )
    if not preselected and not first and not continuing:
        reuse, decision = gate_decision(
            state["reference_observed"],
            observed,
            state["signal_mask"],
            state["noise_mask"],
            float(params["local_objective_taper_fraction"]),
            state["reference_threshold"],
            relative_waveform_objective,
            s,
        )
        reuse = confirm_gate(state, decision, reuse, s)
        decision.update(
            reference_rec_n=int(state["reference_rec_n"]),
            current_rec_n=int(assembly["rec_n"]),
            reference_time_s=float(state["reference_time_s"]),
            current_time_s=float(row.time_s),
            window_source="sequential_reference",
        )
    if decision and gate_reference is not None:
        diagnostics = record_gate(
            time=simulation.observed_time,
            reference=gate_reference,
            current=observed,
            signal_mask=state["signal_mask"],
            noise_mask=state["noise_mask"],
            decision=decision,
            output_directory=Path(params["outdir_path_image"])
            / "reference_comparisons",
            prefix=outfile_name,
            write_plot=(s["plot_gate_updates"] and not reuse)
            or (s["plot_gate_reused_records"] and reuse),
            append_csv=not continuing,
        )
        for key in ("signal_window_us", "noise_window_us"):
            decision[key] = diagnostics[key]
        print(
            f"Adaptive gate: reference={decision['reference_rec_n']},"
            f" current={assembly['rec_n']},"
            f" D={diagnostics['relative_L2_norm']:.5g},"
            f" J_data={decision['data_reference_misfit']:.6g},"
            f" J_noise={decision['noise_pair_misfit']:.6g},"
            f" threshold={decision['effective_threshold']:.6g},"
            f" {decision.get('gate_status', 'pending')}",
            flush=True,
        )
    return reuse, decision


def _update_reference(
    state, simulation, position, paired_rows, observed_waveform_data, params
):
    """Retain the evaluated observation and calibrate the next gate."""
    observed = simulation.observed_waveform
    assembly = simulation.assembly_dict
    row = paired_rows[position]
    preselected = params.get("_adaptive_preselection") is not None
    s = settings(params)
    state["gate_confirmation_count"] = 0
    threshold = calibration = None
    if not preselected:
        threshold, calibration = _reference_threshold(
            observed,
            position,
            paired_rows,
            observed_waveform_data,
            state["signal_mask"],
            state["noise_mask"],
            float(params["local_objective_taper_fraction"]),
            s,
        )
    state.update(
        reference_observed=observed.copy(),
        reference_position=position,
        reference_rec_n=int(assembly["rec_n"]),
        reference_idx_wave=int(row.uw_idx),
        reference_time_s=float(row.time_s),
        reference_threshold=threshold,
        reference_calibration=calibration,
        reference_model_misfit=float(simulation.misfit),
        reference_stop_reason=(simulation.local_stop_diagnostics or {}).get(
            "reason", "budget_exhausted"
        ),
    )
    stopping = simulation.local_stop_diagnostics or {}
    state["reference_ready"] = bool(
        stopping.get(
            "converged",
            state["reference_stop_reason"] != "budget_exhausted",
        )
    )


def _publish_record(
    stream, result, state, action, decision, grid_before, pending, gate
):
    """Write either a recoverable pending batch or the completed acquisition."""
    simulation = result["simulation_handler"]
    assembly = simulation.assembly_dict
    position = state["reference_position"]
    first = action == "first_reference"
    gate_reference, gate_reference_rec, gate_reference_time = gate
    if pending:
        state.update(
            pending_position=position,
            pending_is_first=first,
            pending_stopping=deepcopy(simulation.local_stop_diagnostics),
            pending_decision=deepcopy(decision),
            pending_gate_reference_observed=deepcopy(gate_reference),
            pending_gate_reference_rec_n=gate_reference_rec,
            pending_gate_reference_time_s=gate_reference_time,
        )
        buffer = io.BytesIO()
        payload = _write_row(
            buffer,
            simulation,
            assembly,
            result,
            state,
            action + "_pending",
            decision,
            grid_before,
        )
        path = _pending_path(stream.name)
        write_checkpoint(path, payload)
        print(f"Adaptive paused. Pending checkpoint {path}", flush=True)
        return
    for key in (
        "pending_position",
        "pending_is_first",
        "pending_stopping",
        "pending_decision",
        "pending_gate_reference_observed",
        "pending_gate_reference_rec_n",
        "pending_gate_reference_time_s",
    ):
        state.pop(key, None)
    _write_row(
        stream, simulation, assembly, result, state, action, decision, grid_before
    )
    if hasattr(stream, "name"):
        pending_file = _pending_path(stream.name)
        if pending_file.exists():
            pending_file.unlink()


def _record_observation(accepted, assembly, row, observed_waveform_data, state):
    """Attach the new observation to a shallow view without changing the donor."""
    simulation = copy(accepted)
    update_assembly_dict_with_mech_data(assembly_dict=assembly, mech_data=row)
    observed = np.asarray(observed_waveform_data[trace_index(row)])
    if not np.all(np.isfinite(observed[state["signal_mask"]])):
        raise ValueError(f"Nonfinite selected data at rec_n={assembly['rec_n']}")
    simulation.adaptive_previous_accepted_misfit = state.get(
        "reference_model_misfit", accepted.misfit
    )
    simulation.adaptive_reference_observed = state.get("reference_observed")
    simulation.observed_waveform = observed
    return simulation


def _record_settings(params, state, first, continuing, reuse):
    """Select the configured iteration budget or the exact pending state."""
    s = settings(params)
    local_params = dict(params, _adaptive_reuse=reuse, _adaptive_first_reference=first)
    local_params["n_iterations"] = int(
        s["first_max_iterations" if first else "update_max_iterations"]
    )
    if reuse:
        local_params["_adaptive_model_origin_rec_n"] = int(state["reference_rec_n"])
        local_params["n_iterations"] = 0
    if continuing:
        local_params["_adaptive_resume_monitor"] = state["pending_stopping"][
            "continuation"
        ]
    return local_params


def run_sequence(
    *,
    paired_rows,
    start_position,
    observed_waveform_data,
    waveform_metadata,
    outfile_name,
    params,
    assembly,
    simulation,
    stf_handler,
    stream,
    fingerprint,
    state=None,
    current_grid=None,
):
    """Advance the published partition independently of the last inverted model."""
    accepted = copy(simulation)
    current_grid = accepted.grid_handler if current_grid is None else current_grid
    state = _sequence_state(accepted, params, stf_handler, fingerprint, state)
    s = settings(params)
    for position in range(start_position, len(paired_rows)):
        row = paired_rows[position]
        assembly = deepcopy(assembly)
        simulation = _record_observation(
            accepted, assembly, row, observed_waveform_data, state
        )
        continuing = state.get("pending_position") == position
        first = state["reference_observed"] is None or (
            continuing and state.get("pending_is_first", False)
        )
        prefix = "pending_gate_reference_" if continuing else "reference_"
        gate = tuple(state.get(prefix + k) for k in ("observed", "rec_n", "time_s"))
        reuse, decision = _record_gate(
            state, params, simulation, row, assembly, outfile_name, first, continuing
        )
        local_params = _record_settings(params, state, first, continuing, reuse)
        assembly["_local_plot_counter"] = (
            int(assembly.get("_local_plot_counter", 0)) + 1
        )
        result = local_refine_waveform(
            f"{outfile_name}_rec_n_{int(assembly['rec_n'])}",
            local_params,
            assembly,
            simulation,
            stf_handler,
            current_grid=current_grid,
        )
        candidate = result["simulation_handler"]
        if continuing:
            candidate.local_inversion_history, _ = merge_iteration_history(
                accepted.local_inversion_history, candidate.local_inversion_history
            )
        if not reuse:
            _update_reference(
                state, candidate, position, paired_rows, observed_waveform_data, params
            )
        action = "first_reference" if first else ("reused" if reuse else "updated")
        pending = (
            not reuse
            and not state["reference_ready"]
            and s["require_verified_reference"]
        )
        _publish_record(
            stream, result, state, action, decision, current_grid, pending, gate
        )
        if pending:
            return
        current_grid = candidate.grid_handler
        if not reuse:
            accepted = candidate


def _resume_gate(
    simulation,
    donor,
    saved,
    saved_position,
    positions,
    paired_rows,
    observed_waveform_data,
    params,
    assembly,
):
    """Replay skipped thicknesses only, never the interpolated profiles."""
    current_grid = simulation.grid_handler
    if donor is not saved:
        for record in paired_rows[
            positions[donor["idx_wave"]] + 1 : saved_position + 1
        ]:
            update_assembly_dict_with_mech_data(assembly, record)
            h = assembly["measured_thickness_cm"]
            medium = simulation.medium.with_gouge_thicknesses(h, h)
            current_grid = simulation.grid_handler.adapt(
                medium, hysteresis_grid=current_grid
            )
    state = deepcopy(saved.get("adaptive_state"))
    if state is not None:
        pair = paired_rows[positions[state["reference_idx_wave"]]]
        reference = np.asarray(observed_waveform_data[trace_index(pair)])
        if not np.array_equal(reference, state["reference_observed"], equal_nan=True):
            raise ValueError("Saved reference observation changed; resume refused.")
    return current_grid, state


def _restore_reference(simulation, stored, paired_row, data, metadata, global_row):
    """Restore the evaluated donor, including the original kinematic reference."""
    assembly = restore_local_continuation_state(simulation, stored)
    restore_checkpoint_runtime(
        simulation,
        stored,
        np.asarray(data[trace_index(paired_row)]),
        np.asarray(metadata["time_ax_waveform"]),
    )
    if not hasattr(simulation, "_kinematic_reference"):
        # Legacy local profiles are NOT a homogeneous reference: use the
        # global checkpoint.
        try:
            reference = reference_from_state(global_row["global_continuation_state"])
        except ValueError as error:
            reference = {"schema": 1, "unavailable_reason": str(error)}
        ensure_reference(simulation, reference)
    return assembly


def _load_donor(
    donor,
    global_row,
    anchor_row,
    donor_row,
    data,
    metadata,
    stf_handler,
    params,
    assembly_dict,
):
    """Apply the saved material to the verified global instrument chain."""
    stored = donor.get(
        "local_continuation_state", donor.get("global_continuation_state")
    )
    if stored is None or "restart_runtime" not in stored:
        raise ValueError("Adaptive resume requires a complete runtime checkpoint.")
    if donor is not global_row and params.get("local_material_mode"):
        from lab_uw.inversion.parameters import require_checkpoint_policy

        require_checkpoint_policy(stored, params)
    _, simulation = rebuild_saved_model(
        saved_row=global_row,
        global_row=global_row,
        paired_row=anchor_row,
        observed_waveform_data=data,
        waveform_metadata=metadata,
        stf_handler=stf_handler,
        params=params,
        base_assembly=assembly_dict,
    )
    assembly = _restore_reference(
        simulation, stored, donor_row, data, metadata, global_row
    )
    return simulation, assembly


def _resume_policy(state, params, simulation, results_pkl, start, saved_position):
    """Preserve the pending acquisition before changing its search controls."""
    previous = state.get("optimization_policy_fingerprint")
    _adopt_optimizer_policy(
        state,
        params,
        position=start if saved_position == start else None,
        simulation=simulation,
    )
    if previous is not None and previous != state["optimization_policy_fingerprint"]:
        pending_file = _pending_path(results_pkl)
        contents = pending_file.read_bytes()
        backup = pending_file.with_name(
            pending_file.name
            + ".before_policy_"
            + hashlib.sha256(contents).hexdigest()[:12]
            + ".bak"
        )
        if not backup.exists():
            backup.write_bytes(contents)
        elif backup.read_bytes() != contents:
            raise ValueError("Conflicting pending checkpoint backup.")


def resume_sequence(
    *,
    existing_rows,
    results_pkl,
    paired_rows,
    observed_waveform_data,
    waveform_metadata,
    outfile_name,
    params,
    assembly_dict,
    stf_handler,
):
    validate(params)
    globals_ = [r for r in existing_rows if "global_best_misfit" in r]
    if len(globals_) != 1:
        raise ValueError("Adaptive resume needs one global-search checkpoint.")
    global_row = globals_[0]
    identity = resume_identity(
        paired_rows,
        waveform_metadata,
        stf_handler,
        params,
        observed_waveform_data,
    )
    fingerprint = check_resume_identity(global_row, identity)
    positions = {int(r.uw_idx): i for i, r in enumerate(paired_rows)}
    preselected = params.get("_adaptive_preselection") is not None
    anchor, start, saved = adaptive_checkpoint.validate_history_prefix(
        existing_rows, global_row, positions, preselected=preselected
    )
    pending = _pending_path(results_pkl)
    pending_rows = load_pickle_stream(pending) if pending.exists() else None
    saved, saved_position = adaptive_checkpoint.select_resume_checkpoint(
        pending_rows, saved, positions, anchor, start, fingerprint
    )
    del pending_rows
    donor = adaptive_checkpoint.find_profile_donor(existing_rows, saved)
    simulation, assembly = _load_donor(
        donor,
        global_row,
        paired_rows[anchor],
        paired_rows[positions[donor["idx_wave"]]],
        observed_waveform_data,
        waveform_metadata,
        stf_handler,
        params,
        assembly_dict,
    )
    current_grid, state = _resume_gate(
        simulation,
        donor,
        saved,
        saved_position,
        positions,
        paired_rows,
        observed_waveform_data,
        params,
        assembly,
    )
    if state is not None:
        _resume_policy(state, params, simulation, results_pkl, start, saved_position)
    if start >= len(paired_rows):
        print("Adaptive resume: all selected records already saved.", flush=True)
        return
    with Path(results_pkl).open("ab") as stream:
        run_sequence(
            paired_rows=paired_rows,
            start_position=start,
            observed_waveform_data=observed_waveform_data,
            waveform_metadata=waveform_metadata,
            outfile_name=outfile_name,
            params=params,
            assembly=assembly,
            simulation=simulation,
            stf_handler=stf_handler,
            stream=stream,
            fingerprint=fingerprint,
            state=state,
            current_grid=current_grid,
        )


def resume_file(**kwargs):
    """Retain the global seed, last inversion and latest geometry."""
    rows = []
    donor = last = None
    for row in iter_result_rows(Path(kwargs["results_pkl"])):
        if "global_best_misfit" in row:
            if last is not None:
                raise ValueError("A global row appears after local rows")
            rows.append(row)
            continue
        if row.get("adaptive_state") is None:
            raise ValueError(
                "Legacy local records found. Start a new adaptive sequence."
            )
        if last is not None and last != donor:
            rows[last] = adaptive_checkpoint.progress_fields(rows[last])
        if row.get("forward_evaluated") is True:
            if donor is not None:
                rows[donor] = adaptive_checkpoint.progress_fields(rows[donor])
            donor = len(rows)
        last = len(rows)
        rows.append(row)
    resume_sequence(existing_rows=rows, **kwargs)
