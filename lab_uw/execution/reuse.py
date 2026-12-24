"""Carry accepted DDS profiles through gated records.

Annotate a prepared model without propagation, waveform fitting or calibration.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np


def reuse_without_forward(
    simulation, assembly_dict: dict, params: dict, accepted, settings
) -> None:
    """Mark a prepared model as inherited without propagation or optimization."""
    from lab_uw.inversion.parameters import parameterization

    if not params.get("_adaptive_reuse", False):
        raise ValueError(
            "No-forward reuse requires an explicit adaptive gate decision."
        )
    if simulation.geometry_type != "dds":
        raise ValueError("No-forward adaptive reuse is currently defined for DDS.")
    origin = params.get("_adaptive_model_origin_rec_n")
    if origin is None:
        raise ValueError(
            "No-forward reuse needs the originating accepted model record."
        )
    if getattr(simulation, "observation_gain", None) != settings.gain_identity:
        raise ValueError("Incompatible gain or instrument configuration for reuse")
    model = simulation.velocity_model_handler
    if (
        getattr(simulation, "source_calibration", None) is not None
        and settings.gain != 1
    ):
        raise ValueError("A calibrated source requires unit gain")
    simulation.trace_scale = simulation.reference_trace_scale = settings.gain
    simulation.amplitude_scale_mode = "fixed"
    simulation.local_update_strategy = "material_search"
    policy = settings.numerical_policy()
    simulation.local_material_parameterization = parameterization(policy)
    simulation.optimization_policy = policy
    delta = tuple(
        len(model.idx_dict[k]) - len(accepted.grid_handler.idx_dict[k])
        for k in ("gouge_1", "gouge_2")
    )
    if "invert_density" in policy:
        simulation.local_density_inverted = bool(policy["invert_density"])
        simulation.local_density_bounds_g_cm3 = deepcopy(
            policy.get("density_bounds_g_cm3")
        )
    gouge = np.concatenate([model.idx_dict[k] for k in ("gouge_1", "gouge_2")])
    simulation.average_gouge_velocity = float(np.mean(model.velocity_array[gouge]))
    simulation.average_gouge_damping = float(np.mean(model.damping_array[gouge]))
    _mark_skipped(simulation, origin, assembly_dict, delta)
    _inherit_kinematics(simulation, origin, delta, accepted)


def _mark_skipped(simulation, origin, assembly_dict, delta):
    """Mark inherited material without a current prediction."""
    simulation.synthetic_waveform = simulation.raw_synthetic_waveform = None
    simulation.wavefield_forward = None
    simulation.misfit = float("nan")
    simulation.objective_components = {}
    simulation.local_inversion_history = []
    simulation.local_stop_diagnostics = {
        "reason": "model_reused_without_forward",
        "converged": False,
        "iterations": 0,
        "accepted_updates": 0,
        "forward_evaluations": 0,
    }
    simulation.optimization_resume_state = None
    simulation.model_reuse_diagnostics = {
        "schema": 1,
        "forward_evaluated": False,
        "model_misfit_evaluated": False,
        "source_scale_evaluated": False,
        "kinematics_evaluated": False,
        "model_origin_rec_n": int(origin),
        "current_rec_n": int(assembly_dict["rec_n"]),
        "geometry_grid_changed": any(delta),
        "layer_node_changes_from_origin": delta,
        "removed_grid_nodes": sum(max(-n, 0) for n in delta),
        "synthetic_waveform_status": "unavailable",
        "source_scale_status": "inherited_not_refitted",
    }


def _inherit_kinematics(simulation, origin, delta, accepted):
    """Invalidate inherited travel times if the numerical domain changed."""
    if any(delta):
        simulation.kinematic_velocity_m_s = None
        simulation.kinematic_arrival_us = None
        simulation.kinematic_diagnostics = {
            "schema": 1,
            "status": "unavailable",
            "velocity_m_s": None,
            "arrival_us": None,
            "reason": (
                "Geometry changed on a skipped record; no kinematic replay"
                " was performed."
            ),
            "evaluation": "skipped_without_forward",
            "model_origin_rec_n": int(origin),
        }
    else:
        old_kinematics = deepcopy(
            getattr(accepted, "kinematic_diagnostics", None) or {}
        )
        simulation.kinematic_velocity_m_s = getattr(
            accepted, "kinematic_velocity_m_s", None
        )
        simulation.kinematic_arrival_us = getattr(
            accepted, "kinematic_arrival_us", None
        )
        old_kinematics.update(
            evaluation="inherited_without_forward",
            model_origin_rec_n=int(origin),
            calibration_forward_calls=0,
            profile_forward_calls=0,
        )
        simulation.kinematic_diagnostics = old_kinematics
