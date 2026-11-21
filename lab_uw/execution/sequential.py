"""One chronological reference, noise-based model reuse, and explicit
stop reasons.
"""

from __future__ import annotations
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import pickle
import io

import numpy as np

from lab_uw.orchestration_restart import (
    _restore_runtime,
    merge_iteration_history,
)
from lab_uw.data_io.adaptive_results import (
    build_checkpoint_row, record_gate, write_checkpoint,
)
from lab_uw.inversion.objective import relative_waveform_objective
from .selection import (
    check_resume_identity,
    resume_fingerprint,
    resume_identity,
    _masks,
    _reference_threshold,
    confirm_gate,
    enabled,
    gate_decision,
    settings,
    validate,
)
from lab_uw.inversion.kinematics import (
    ensure_reference,
    reference_from_state,
)
from lab_uw.inversion.parameters import (
    settings as optimizer_settings,
    policy_digest as optimizer_policy_digest,
    policy_changes as optimizer_policy_changes,
)


def _adopt_optimizer_policy(state, params):
    policy = optimizer_settings(params)
    expected = optimizer_policy_digest(policy)
    previous = state.get("optimization_policy_fingerprint")
    if previous is not None and previous != expected:
        stopping = state.get("pending_stopping") or {}
        continuation = stopping.get("continuation") or {}
        old = continuation.get("policy")
        if (
            state.get("pending_position") is None
            or stopping.get("converged", False)
            or continuation.get("optimizer_revision") not in (3, 4, 5)
            or old is None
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
        print(
            "Adaptive optimizer policy change: continue SAME pending"
            " waveform and accepted model. "
            + json.dumps(changes, sort_keys=True),
            flush=True,
        )
    state["optimization_policy_fingerprint"] = expected
    state["optimization_policy"] = deepcopy(policy)
    state["optimization_revision"] = 3


def _write_row(
    functions,
    stream,
    simulation,
    assembly,
    result,
    state,
    action,
    decision,
    grid_before,
):
    row = build_checkpoint_row(
        functions["_build_local_result_row"], assembly, simulation, result
    )
    for name in (
        "_kinematic_reference",
        "_kinematic_cache",
        "kinematic_velocity_m_s",
        "kinematic_arrival_us",
        "kinematic_diagnostics",
    ):
        if hasattr(simulation, name):
            row["local_continuation_state"]["simulation_attributes"][
                name
            ] = deepcopy(getattr(simulation, name))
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
                "Operational gain scale, not a statistical significance"
                " test."
            ),
        }
    row["adaptive_state"] = deepcopy(state)
    row["adaptive_inversion"] = {
        "schema": 1,
        "action": action,
        "model_origin_rec_n": int(state["reference_rec_n"]),
        "reference_idx_wave": int(state["reference_idx_wave"]),
        "reference_position": int(state["reference_position"]),
        "reference_stop_reason": state.get("reference_stop_reason"),
        "reference_ready": state.get("reference_ready", True),
        "stop_reason": (
            (
                "model_reused_pending_change_confirmation"
                if decision.get("gate_status") == "awaiting_confirmation"
                else "model_reused_noise_compatible"
            )
            if action == "reused"
            else (simulation.local_stop_diagnostics or {}).get(
                "reason", "budget_exhausted"
            )
        ),
        "optimized": action != "reused",
        "geometry_grid_changed": not np.array_equal(
            grid_before, simulation.grid_handler.spatial_axis
        ),
        "decision": decision,
        "local_stopping": deepcopy(
            getattr(simulation, "local_stop_diagnostics", None)
        ),
    }
    pickle.dump(row, stream, protocol=pickle.HIGHEST_PROTOCOL)
    stream.flush()
    return row


def _pending_path(results_pkl):
    return Path(results_pkl).with_name(
        Path(results_pkl).name + ".adaptive_pending.pkl"
    )


def run_sequence(
    functions,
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
):
    validate(params)
    s = settings(params)
    if state is None:
        signal, noise = _masks(
            simulation,
            s,
            stf_handler=stf_handler,
            params=params,
            compute_travel_time=functions["compute_dds_travel_time"],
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
    state["effective_configuration"] = {
        "adaptive_inversion": settings(params),
        "local_optimizer": optimizer_settings(params),
        "local_misfit_duration_us": params["local_misfit_duration_us"],
        "local_update_strategy": "material_search",
    }
    simulation.adaptive_signal_mask = state["signal_mask"].copy()
    simulation.adaptive_noise_mask = state["noise_mask"].copy()
    simulation._require_local_model_adjoint_configuration()
    ensure_reference(simulation)
    optimized = reused = 0
    for position in range(start_position, len(paired_rows)):
        row = paired_rows[position]
        functions["update_assembly_dict_with_mech_data"](
            assembly_dict=assembly, mech_data=row
        )
        observed = np.asarray(observed_waveform_data[int(row.uw_idx)])
        if not np.all(np.isfinite(observed[state["signal_mask"]])):
            raise ValueError(
                f'rec_n={assembly["rec_n"]}: nonfinite selected data; no'
                " checkpoint written."
            )
        simulation.adaptive_previous_accepted_misfit = state.get(
            "reference_model_misfit",
            (
                None
                if getattr(simulation, "misfit", None) is None
                else float(simulation.misfit)
            ),
        )
        simulation.adaptive_reference_observed = (
            None
            if state.get("reference_observed") is None
            else np.asarray(state["reference_observed"]).copy()
        )
        simulation.observed_waveform = observed
        continuing = state.get("pending_position") == position
        first = state["reference_observed"] is None or (
            continuing and state.get("pending_is_first", False)
        )
        decision = (
            deepcopy(state.get("pending_decision", {}))
            if continuing
            else {}
        )
        reuse = False
        gate_reference = (
            state.get("pending_gate_reference_observed")
            if continuing
            else state.get("reference_observed")
        )
        gate_reference_rec = (
            state.get("pending_gate_reference_rec_n")
            if continuing
            else state.get("reference_rec_n")
        )
        gate_reference_time = (
            state.get("pending_gate_reference_time_s")
            if continuing
            else state.get("reference_time_s")
        )
        if not first and not continuing:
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
                or s["plot_gate_reused_records"]
                or decision.get("gate_status") == "awaiting_confirmation",
                append_csv=not continuing,
            )
            print(
                f'Adaptive gate: reference={decision["reference_rec_n"]},'
                f' current={assembly["rec_n"]},'
                f' D={diagnostics["relative_L2_norm"]:.5g},'
                f' J_data={decision["data_reference_misfit"]:.6g},'
                f' J_noise={decision["noise_pair_misfit"]:.6g},'
                f' threshold={decision["effective_threshold"]:.6g},'
                f' {decision.get("gate_status", "pending")}',
                flush=True,
            )
        local_params = dict(params)
        # ADAPTIVE_REUSE_WITHOUT_FORWARD_V1
        local_params["_adaptive_reuse"] = reuse
        if reuse:
            local_params["_adaptive_model_origin_rec_n"] = int(
                state["reference_rec_n"]
            )
        local_params["_adaptive_first_reference"] = first
        local_params["n_iterations"] = (
            0
            if reuse
            else int(
                s["first_max_iterations"]
                if first
                else s["update_max_iterations"]
            )
        )
        previous_history = []
        if continuing:
            previous_history = deepcopy(simulation.local_inversion_history)
            local_params["_adaptive_resume_monitor"] = state[
                "pending_stopping"
            ]["continuation"]
        assembly["_local_plot_counter"] = (
            int(assembly.get("_local_plot_counter", 0)) + 1
        )
        grid_before = simulation.grid_handler.spatial_axis.copy()
        result = functions["local_refine_waveform"](
            outfile_name=f'{outfile_name}_rec_n_{int(assembly["rec_n"])}',
            params=local_params,
            assembly_dict=assembly,
            simulation=simulation,
            stf_handler=stf_handler,
        )
        simulation = result.get("simulation_handler")
        if simulation is None:
            raise RuntimeError(
                "Adaptive local pass did not return a simulation."
            )
        if continuing:
            simulation.local_inversion_history, _ = (
                merge_iteration_history(
                    previous_history, simulation.local_inversion_history
                )
            )
        if not reuse:
            optimized += 1
            state["gate_confirmation_count"] = 0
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
                reference_stop_reason=(
                    simulation.local_stop_diagnostics or {}
                ).get("reason", "budget_exhausted"),
            )
            stopping = simulation.local_stop_diagnostics or {}
            state["reference_ready"] = bool(
                stopping.get(
                    "converged",
                    state["reference_stop_reason"] != "budget_exhausted",
                )
            )
        else:
            reused += 1
        action = (
            "first_reference"
            if first
            else ("reused" if reuse else "updated")
        )
        pending = (
            not reuse
            and not state["reference_ready"]
            and s["require_verified_reference"]
        )
        if pending:
            state.update(
                pending_position=position,
                pending_is_first=first,
                pending_stopping=deepcopy(
                    simulation.local_stop_diagnostics
                ),
                pending_decision=deepcopy(decision),
                pending_gate_reference_observed=deepcopy(gate_reference),
                pending_gate_reference_rec_n=gate_reference_rec,
                pending_gate_reference_time_s=gate_reference_time,
            )
            buffer = io.BytesIO()
            payload = _write_row(
                functions,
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
            print(
                f'Adaptive paused: rec_n={assembly["rec_n"]} exhausted its'
                " iteration budget while still unconverged. Pending"
                f" checkpoint: {path}. Relaunch to continue the same"
                " waveform.",
                flush=True,
            )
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
            functions,
            stream,
            simulation,
            assembly,
            result,
            state,
            action,
            decision,
            grid_before,
        )
        if hasattr(stream, "name"):
            pending_file = _pending_path(stream.name)
            if pending_file.exists():
                pending_file.unlink()
        reason = (
            (
                "waiting for a second moderate change"
                if decision.get("gate_status") == "awaiting_confirmation"
                else "noise-compatible model reuse"
            )
            if reuse
            else (simulation.local_stop_diagnostics or {}).get(
                "reason", "budget_exhausted"
            )
        )
        model_status = (
            "not_evaluated, forward=skipped"
            if reuse
            else format(simulation.misfit, ".6g")
        )
        print(
            f"Adaptive {position+1}/{len(paired_rows)}:"
            f' rec_n={assembly["rec_n"]},'
            f' reference={state["reference_rec_n"]},'
            f' J_model={model_status},'
            f" {reason}",
            flush=True,
        )
    print(
        f"Adaptive completed: {optimized} optimized records, {reused}"
        " reused records in this pass.",
        flush=True,
    )


def resume_sequence(
    functions,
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
    truncate_to=None,
):
    validate(params)
    globals_ = [r for r in existing_rows if "global_best_misfit" in r]
    if len(globals_) != 1:
        raise ValueError(
            "Adaptive resume needs one global-search checkpoint."
        )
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
    anchor = positions[int(global_row["idx_wave"])]
    local = [r for r in existing_rows if "global_best_misfit" not in r]
    completed = []
    for r in local:
        if "adaptive_state" not in r:
            raise ValueError(
                "Legacy and adaptive local records cannot be mixed."
            )
        completed.append(positions[int(r["idx_wave"])])
    if completed != list(range(anchor, anchor + len(completed))):
        raise ValueError(
            "Adaptive pickle must contain one chronological prefix without"
            " duplicates or gaps."
        )
    saved = local[-1] if local else global_row
    saved_position = completed[-1] if completed else anchor
    start = anchor + len(completed)
    pending_file = _pending_path(results_pkl)
    if pending_file.exists():
        with pending_file.open("rb") as f:
            pending = pickle.load(f)
        pending_position = positions[int(pending["idx_wave"])]
        if pending["adaptive_state"]["fingerprint"] != fingerprint:
            raise ValueError(
                "Pending adaptive criteria changed; resume refused."
            )
        if pending_position == start:
            saved = pending
            saved_position = pending_position
        elif pending_position > start:
            raise ValueError(
                "Pending adaptive checkpoint is not the next selected"
                " waveform."
            )
    saved_state = saved.get("adaptive_state") or {}
    if saved_state and saved_state["fingerprint"] != fingerprint:
        raise ValueError("Saved adaptive state fingerprint differs.")
    if local and saved_state.get("optimization_revision") != 3:
        raise ValueError(
            "Saved reference predates the material optimizer."
        )
    _, simulation = functions["_rebuild_simulation_from_saved_row"](
        saved_row=global_row,
        global_row=global_row,
        paired_row=paired_rows[anchor],
        observed_waveform_data=observed_waveform_data,
        waveform_metadata=waveform_metadata,
        stf_handler=stf_handler,
        params=params,
        base_assembly=assembly_dict,
    )
    stored = saved.get(
        "local_continuation_state", saved.get("global_continuation_state")
    )
    if stored is None or "restart_runtime" not in stored:
        raise ValueError(
            "Adaptive resume requires a complete runtime checkpoint."
        )
    assembly = functions["_restore_local_continuation_state"](
        simulation, stored
    )
    observed = np.asarray(
        observed_waveform_data[int(paired_rows[saved_position].uw_idx)]
    )
    _restore_runtime(
        simulation,
        stored,
        observed,
        np.asarray(waveform_metadata["time_ax_waveform"]),
    )
    if not hasattr(simulation, "_kinematic_reference"):
        # Legacy local profiles are NOT a homogeneous reference: use the
        # global checkpoint.
        try:
            reference = reference_from_state(
                global_row["global_continuation_state"]
            )
        except ValueError as error:
            reference = {"schema": 1, "unavailable_reason": str(error)}
        ensure_reference(simulation, reference)
    state = deepcopy(saved.get("adaptive_state"))
    if state is not None:
        previous_optimizer = state.get("optimization_policy_fingerprint")
        _adopt_optimizer_policy(state, params)
        reference = np.asarray(
            observed_waveform_data[state["reference_idx_wave"]]
        )
        if not np.array_equal(reference, state["reference_observed"]):
            raise ValueError(
                "Saved reference observation changed; resume refused."
            )
        if (
            previous_optimizer is not None
            and previous_optimizer != state[
                "optimization_policy_fingerprint"
            ]
        ):
            # Keep the unmodified continuation before the next pass
            # overwrites it.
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
            print(
                "Adaptive previous pending checkpoint retained at"
                f" {backup}.",
                flush=True,
            )
    if truncate_to is not None:
        path = Path(results_pkl)
        with path.open("rb") as f:
            f.seek(truncate_to)
            tail = f.read()
        backup = path.with_name(
            path.name
            + ".incomplete_tail_"
            + hashlib.sha256(tail).hexdigest()[:12]
            + ".bak"
        )
        if not backup.exists():
            backup.write_bytes(tail)
        with path.open("r+b") as f:
            f.truncate(truncate_to)
        print(
            "Adaptive resume: incomplete tail backed up to"
            f" {backup.name}.",
            flush=True,
        )
    if start >= len(paired_rows):
        print(
            "Adaptive resume: all selected records already saved.",
            flush=True,
        )
        return
    with Path(results_pkl).open("ab") as stream:
        run_sequence(
            functions,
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
        )


def resume_file(functions, **kwargs):
    """Keep only small progress metadata and the last full checkpoint in
    memory.
    """
    path = Path(kwargs["results_pkl"])
    rows = []
    last = None
    end = 0
    truncate = None
    with path.open("rb") as stream:
        size = path.stat().st_size
        while stream.tell() < size:
            try:
                row = pickle.load(stream)
            except EOFError:
                truncate = end
                break
            except pickle.UnpicklingError as error:
                if "truncated" in str(error).lower():
                    truncate = end
                    break
                raise
            end = stream.tell()
            if "global_best_misfit" in row:
                if last is not None:
                    raise ValueError(
                        "A global row appears after local rows; adaptive"
                        " stream is invalid."
                    )
                rows.append(row)
            else:
                if last is not None:
                    rows[-1] = {
                        "idx_wave": last["idx_wave"],
                        "adaptive_state": (
                            {} if "adaptive_state" in last else None
                        ),
                    }
                rows.append(row)
                last = row
    # A None marker denotes a legacy local checkpoint and must not be
    # upgraded silently.
    if any(r.get("adaptive_state", 1) is None for r in rows):
        raise ValueError(
            "Legacy local records found. Use a new output folder for"
            " adaptive inversion."
        )
    resume_sequence(
        functions, existing_rows=rows, truncate_to=truncate, **kwargs
    )


def write_summary(write_local_summary, results_pkl, params):
    """Do not request gouge-summary plots before the first reference is
    complete.
    """
    if not enabled(params):
        return write_local_summary(results_pkl, params)
    found = False
    with Path(results_pkl).open("rb") as f:
        while True:
            try:
                row = pickle.load(f)
            except EOFError:
                break
            if (
                "global_best_misfit" not in row
                and "gouge_1_velocity" in row
            ):
                found = True
                break
    if found:
        write_local_summary(results_pkl, params)
    else:
        print(
            "Adaptive summary deferred: no completed local records yet.",
            flush=True,
        )
