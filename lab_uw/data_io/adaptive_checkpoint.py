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
