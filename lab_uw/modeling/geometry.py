"""Geometry updates for the one-dimensional model grid."""

from typing import Any, Dict, Optional, Tuple

import numpy as np


def shrink_grid_if_gouge_shrinks(
    *,
    assembly_dict: Dict[str, Any],
    idx_dict: Dict[str, np.ndarray],
    spatial_axis: np.ndarray,
    dx: float,
    velocity_model: np.ndarray,
    damping_model: Optional[np.ndarray],
    source_spatial_function: np.ndarray,
    receiver_spatial_function: np.ndarray,
    snap_thickness_to_grid: bool = True,
) -> Tuple[
    Dict[str, Any],              # updated assembly_dict (sample_dimensions may be snapped)
    Dict[str, np.ndarray],       # updated idx_dict
    np.ndarray,                  # new spatial_axis
    np.ndarray,                  # new velocity_model
    Optional[np.ndarray],        # new damping_model
    np.ndarray,                  # new source_spatial_function
    np.ndarray,                  # new receiver_spatial_function
    np.ndarray,                  # removed_indices (old-grid indices removed)
]:
    """
    Shrink the 1D grid ONLY if gouge thickness decreased, keeping dx constant.

    Mechanism:
      - new N_gouge_i = round(thickness_i / dx)
      - if new < old:
          * remove (old-new) points from gouge_1 at its RIGHT end (adjacent to central block)
          * remove (old-new) points from gouge_2 at its LEFT end (adjacent to central block)

    Then delete those indices from all arrays and update idx_dict accordingly.

    IMPORTANT:
      - This preserves dx and dt assumptions; you must ensure your time axis uses fixed dt elsewhere.
      - After shrinking, you should run ONE forward solve to refresh wavefield/synthetic before the inversion loop.
    """

    # --------------------------- guards ---------------------------
    if "gouge_1" not in idx_dict or "gouge_2" not in idx_dict:
        raise ValueError("idx_dict must contain 'gouge_1' and 'gouge_2' keys.")

    n_old = spatial_axis.size
    if velocity_model.size != n_old:
        raise ValueError("velocity_model length must match spatial_axis length.")
    if damping_model is not None and damping_model.size != n_old:
        raise ValueError("damping_model length must match spatial_axis length.")
    if source_spatial_function.size != n_old:
        raise ValueError("source_spatial_function length must match spatial_axis length.")
    if receiver_spatial_function.size != n_old:
        raise ValueError("receiver_spatial_function length must match spatial_axis length.")

    sd = list(assembly_dict["sample_dimensions"])  # [side1, gouge1, central, gouge2, side2]
    h1 = float(sd[1])
    h2 = float(sd[3])

    requested_length = float(np.sum(sd))
    if assembly_dict.get("embedding_mode", "legacy_stack") == "legacy_stack":
        side = assembly_dict["side1_params"]
        requested_length += 2.0 * float(side["pzt_layer_width"])
        requested_length += 2.0 * float(side["pla_layer_width"])
    current_length = float(spatial_axis[-1] - spatial_axis[0])
    if np.isclose(requested_length, current_length, rtol=0.0, atol=0.51 * dx):
        return (
            assembly_dict, idx_dict, spatial_axis,
            velocity_model, damping_model,
            source_spatial_function, receiver_spatial_function,
            np.array([], dtype=int)
        )

    g1 = np.asarray(idx_dict["gouge_1"], dtype=int)
    g2 = np.asarray(idx_dict["gouge_2"], dtype=int)

    n1_old = g1.size
    n2_old = g2.size

    n1_new = max(1, int(np.rint(h1 / dx)))
    n2_new = max(1, int(np.rint(h2 / dx)))

    # Only act on shrink (your requirement)
    if n1_new >= n1_old and n2_new >= n2_old:
        return (
            assembly_dict, idx_dict, spatial_axis,
            velocity_model, damping_model,
            source_spatial_function, receiver_spatial_function,
            np.array([], dtype=int)
        )

    # Optionally snap thickness to exact grid multiple (recommended for consistency)
    if snap_thickness_to_grid:
        sd[1] = n1_new * dx
        sd[3] = n2_new * dx
        assembly_dict["sample_dimensions"] = sd

    # ---------------------- choose indices to remove ----------------------
    remove_idx = []

    # gouge_1: remove at RIGHT end (near central block boundary)
    r1 = max(0, n1_old - n1_new)
    if r1 > 0:
        remove_idx.append(g1[-r1:])

    # gouge_2: remove at LEFT end (near central block boundary)
    r2 = max(0, n2_old - n2_new)
    if r2 > 0:
        remove_idx.append(g2[:r2])

    removed = np.unique(np.concatenate(remove_idx)).astype(int)
    removed.sort()

    if removed.size == 0:
        return (
            assembly_dict, idx_dict, spatial_axis,
            velocity_model, damping_model,
            source_spatial_function, receiver_spatial_function,
            removed
        )

    # ---------------------- delete indices from arrays ----------------------
    n_new = n_old - removed.size
    x0 = spatial_axis[0]
    spatial_axis_new = x0 + np.arange(n_new) * dx

    velocity_new     = np.delete(velocity_model, removed)
    damping_new      = None if damping_model is None else np.delete(damping_model, removed)
    src_sp_new       = np.delete(source_spatial_function, removed)
    rcv_sp_new       = np.delete(receiver_spatial_function, removed)

    # ---------------------- rebuild idx_dict via mapping ----------------------
    # Create a mapping old_index -> new_index using a mask
    keep_mask = np.ones(n_old, dtype=bool)
    keep_mask[removed] = False
    old_to_new = -np.ones(n_old, dtype=int)
    old_to_new[keep_mask] = np.arange(keep_mask.sum(), dtype=int)

    idx_new: Dict[str, np.ndarray] = {}
    for k, arr in idx_dict.items():
        a = np.asarray(arr, dtype=int)
        # keep only indices not removed
        a = a[keep_mask[a]]
        # remap
        a = old_to_new[a]
        # clean
        a = a[a >= 0]
        idx_new[k] = a

    print("shrinking")
    return (
        assembly_dict,
        idx_new,
        spatial_axis_new,
        velocity_new,
        damping_new,
        src_sp_new,
        rcv_sp_new,
        removed
    )
