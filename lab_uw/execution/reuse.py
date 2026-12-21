"""Carry accepted DDS profiles through gated records.

This updates geometry and serializes the inherited model. It performs
no propagation, waveform fitting, or kinematic calibration.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np


def reuse_without_forward(simulation, assembly_dict, params):
    from lab_uw.inversion.local_setup import observation_gain
    from lab_uw.inversion.medium_properties import prepare_record_geometry
    from lab_uw.inversion.parameters import parameterization, settings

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
    if getattr(simulation, "observation_gain", None) != observation_gain(params):
        raise ValueError("Incompatible gain or instrument configuration for reuse")
    model = simulation.velocity_model_handler
    old_kinematics = deepcopy(getattr(simulation, "kinematic_diagnostics", None) or {})
    removed = prepare_record_geometry(simulation, assembly_dict)

    policy = settings(params)
    if policy.get("material_mode") == "elastic" and np.any(model.damping_array != 0.0):
        raise ValueError("Elastic reuse requires exactly zero damping")
    simulation.local_material_parameterization = parameterization(policy)
    simulation.optimization_policy = deepcopy(policy)
    bounds = getattr(simulation, "material_velocity_bounds_cm_us", None)
    if bounds is not None and len(removed):
        simulation.material_velocity_bounds_cm_us = tuple(
            np.delete(bound, removed) for bound in bounds
        )
    if "invert_density" in policy:
        simulation.local_density_inverted = bool(policy["invert_density"])
        simulation.local_density_bounds_g_cm3 = deepcopy(
            policy.get("density_bounds_g_cm3")
        )
    gouge = np.concatenate([model.idx_dict[k] for k in ("gouge_1", "gouge_2")])
    simulation.average_gouge_velocity = float(np.mean(model.velocity_array[gouge]))
    simulation.average_gouge_damping = float(np.mean(model.damping_array[gouge]))
    for i in (1, 2):
        ii = model.idx_dict[f"gouge_{i}"]
        assembly_dict[f"gouge_velocity_{i}"] = float(np.mean(model.velocity_array[ii]))
        assembly_dict[f"gouge_damping_{i}"] = float(np.mean(model.damping_array[ii]))
    _mark_skipped(simulation, origin, assembly_dict, removed)
    _inherit_kinematics(simulation, origin, removed, old_kinematics)
    return {
        "best_gouge_velocity": assembly_dict["gouge_velocity_1"],
        "best_gouge_damping": assembly_dict["gouge_damping_1"],
        "local_spectral_diagnostics": None,
        "simulation_handler": simulation,
    }


def _mark_skipped(simulation, origin, assembly_dict, removed):
    """Invalidate predictions while preserving the previous restart placeholder."""
    simulation.wavefield_forward = None
    simulation.misfit = float("nan")
    simulation.objective_components = {}
    simulation.local_inversion_history = []
    simulation.local_stop_diagnostics = {
        "reason": "model_reused_without_forward",
        "converged": True,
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
        "geometry_grid_changed": bool(len(removed)),
        "removed_grid_nodes": int(len(removed)),
        "synthetic_waveform_status": (
            "retained_restart_placeholder_not_current_prediction"
        ),
        "source_scale_status": "inherited_not_refitted",
    }


def _inherit_kinematics(simulation, origin, removed, old_kinematics):
    """Invalidate inherited travel times if the numerical domain changed."""
    if len(removed):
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
        old_kinematics.update(
            evaluation="inherited_without_forward",
            model_origin_rec_n=int(origin),
            calibration_forward_calls=0,
            profile_forward_calls=0,
        )
        simulation.kinematic_diagnostics = old_kinematics
