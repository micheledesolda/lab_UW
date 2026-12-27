"""Validate adaptive history and build checkpoint fields."""

from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

import numpy as np

OPERATOR_FIELDS = {
    "source_injection": ("source", "injection"),
    "receiver_quantity": ("receiver", "quantity"),
    "source_receiver_config": ("source", "config"),
    "source_amplitude": ("source", "amplitude"),
}


def reference_fields(
    model_origin_rec_n: int, reference_idx_wave: int, reference_position: int
) -> dict[str, int]:
    """Serialize the reference identity already resolved by the runner."""
    return {
        "model_origin_rec_n": model_origin_rec_n,
        "reference_idx_wave": reference_idx_wave,
        "reference_position": reference_position,
    }


def decision_fields(
    grid_before: np.ndarray,
    grid_after: np.ndarray,
    decision: Mapping[str, Any],
    stopping: Mapping[str, Any] | None,
    *,
    copy_decision: bool,
) -> dict[str, Any]:
    """Capture grid change and the runner's decision and stopping payload."""
    return {
        "geometry_grid_changed": not np.array_equal(grid_before, grid_after),
        "decision": deepcopy(decision) if copy_decision else decision,
        "local_stopping": deepcopy(stopping),
    }


def reuse_stop_reason(gate_status: str | None) -> str:
    """Record why the gate retained the reference model."""
    if gate_status == "awaiting_confirmation":
        return "model_reused_pending_change_confirmation"
    return "model_reused_noise_compatible"


def require_checkpoint_observations(
    runtime: Mapping[str, Any], observed: np.ndarray, observed_time: np.ndarray
) -> None:
    """Check that the checkpoint used the same prepared trace and clock."""
    saved = runtime["simulation"]
    if not np.array_equal(observed_time, saved["observed_time"]) or not np.array_equal(
        observed,
        saved["observed_waveform"],
        equal_nan=True,
    ):
        raise ValueError(
            "Dato o preprocessing diversi da quelli del checkpoint: non "
            "è la stessa inversione."
        )


def require_profile_domain(saved_axis, saved_profile, endpoints, quantity: str) -> None:
    """Check a saved nodal profile against the rebuilt spatial domain."""
    saved_axis = np.asarray(saved_axis, dtype=float).reshape(-1)
    saved_profile = np.asarray(saved_profile, dtype=float).reshape(-1)
    if saved_axis.size != saved_profile.size or saved_axis.size < 2:
        raise RuntimeError(
            f"saved {quantity} profile is inconsistent with its spatial axis"
        )
    if not np.all(np.diff(saved_axis) > 0.0):
        raise RuntimeError("saved spatial axis is not strictly increasing")

    span = max(float(saved_axis[-1] - saved_axis[0]), 1.0e-15)
    endpoint_error = max(
        abs(float(endpoints[0] - saved_axis[0])),
        abs(float(endpoints[1] - saved_axis[-1])),
    )
    if endpoint_error > 0.02 * span:
        raise RuntimeError(
            f"cannot resume {quantity}: rebuilt and saved domains differ by "
            f"{endpoint_error:.6g} cm"
        )


def validate_history_prefix(
    existing_rows: Sequence[dict[str, Any]],
    global_row: dict[str, Any],
    positions: Mapping[int, int],
    *,
    preselected: bool,
) -> tuple[int, int, dict[str, Any]]:
    """Return seed position, next position and last completed record."""
    anchor = positions[int(global_row["idx_wave"])]
    if preselected and anchor != 0:
        raise ValueError("The global seed must use the first preselected wave.")
    local = [r for r in existing_rows if "global_best_misfit" not in r]
    completed = []
    for r in local:
        if preselected and r.get("forward_evaluated") is False:
            raise ValueError(
                "This stream contains preselected waves previously reused "
                "without inversion. Use a new output directory to invert "
                "the complete preselection."
            )
        if "adaptive_state" not in r:
            raise ValueError("Legacy and adaptive local records cannot be mixed.")
        completed.append(positions[int(r["idx_wave"])])
    if completed != list(range(anchor, anchor + len(completed))):
        raise ValueError(
            "Adaptive pickle must contain one chronological prefix without"
            " duplicates or gaps."
        )
    saved = local[-1] if local else global_row
    return anchor, anchor + len(completed), saved


def select_resume_checkpoint(
    pending_rows: Sequence[dict[str, Any]] | None,
    saved: dict[str, Any],
    positions: Mapping[int, int],
    anchor: int,
    start: int,
    fingerprint: str,
) -> tuple[dict[str, Any], int]:
    """Validate the selected checkpoint, preferring a batch at the next position."""
    saved_position = positions[int(saved["idx_wave"])]
    if pending_rows is not None:
        if len(pending_rows) != 1:
            raise ValueError("Expected one pending adaptive checkpoint.")
        (pending,) = pending_rows
        pending_position = positions[int(pending["idx_wave"])]
        if pending["adaptive_state"]["fingerprint"] != fingerprint:
            raise ValueError("Pending adaptive criteria changed; resume refused.")
        if pending_position == start:
            saved = pending
            saved_position = pending_position
        elif pending_position > start:
            raise ValueError(
                "Pending adaptive checkpoint is not the next selected waveform."
            )
    saved_state = saved.get("adaptive_state") or {}
    if saved_state and saved_state["fingerprint"] != fingerprint:
        raise ValueError("Saved adaptive state fingerprint differs.")
    if start > anchor and saved_state.get("optimization_revision") != 3:
        raise ValueError("Saved reference predates the material optimizer.")
    return saved, saved_position


def find_profile_donor(
    rows: Sequence[dict[str, Any]], saved: dict[str, Any]
) -> dict[str, Any]:
    """Find the last actually inverted acquisition across a run of skips."""
    if saved.get("forward_evaluated") is not False:
        return saved
    origin = saved["adaptive_state"]["reference_idx_wave"]
    for row in reversed(rows):
        if row["idx_wave"] == origin and row.get("forward_evaluated") is True:
            return row
    raise ValueError("Missing inverted profile donor for skipped record")


def progress_fields(row: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only the fields needed to verify the chronological prefix."""
    return dict(
        idx_wave=row["idx_wave"],
        forward_evaluated=row.get("forward_evaluated"),
        adaptive_state={},
    )
