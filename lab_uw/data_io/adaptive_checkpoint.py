"""Build the checkpoint fields shared by the adaptive runners."""

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

import numpy as np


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
