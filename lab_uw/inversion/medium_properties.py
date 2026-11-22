"""Local waveform inversion of medium properties."""

import pathlib
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np

from lab_uw.inversion.objective import (
    fit_trace_scale,
    relative_waveform_objective,
)
from lab_uw.modeling import geometry
from lab_uw.modeling.fd1d import (
    discrete_model_gradient_1d_kelvin_voigt,
    finite_difference_1d_kelvin_voigt,
    finite_difference_1d_receiver_trace,
    interpolation_adjoint,
    receiver_adjoint,
    sample_receiver,
)
from lab_uw.modeling.legacy_adjoint import (
    build_adjoint_data_gradient,
    compute_discrete_gradients_velocity_damping,
    discrete_adjoint_1D_kelvin_voigt,
    residual_to_simulation_time,
)
from lab_uw.visualization import inversion as inversion_plots


def _require_unit_scale(model, scale):
    if (
        getattr(model, 'source_calibration', None) is not None
        and scale is not None
        and float(scale) != 1.
    ):
        raise ValueError(
            'Sorgente già calibrata: un secondo trace_scale altererebbe '
            'la calibrazione.'
        )


def select_cross_talk_candidate(
    current_misfit: float,
    velocity_only_misfit: Optional[float],
    damping_only_misfit: Optional[float],
    joint_misfit: Optional[float],
) -> Dict[str, Any]:
    """Select the best trial and quantify its mixed interaction.

    The interaction term is the finite-difference mixed contribution

    ``J(c+dc,a+da) - J(c+dc,a) - J(c,a+da) + J(c,a)``.

    A positive value means that the joint perturbation performs worse
    than the sum of the two separate perturbations; a negative value
    means that the two perturbations cooperate.  Missing candidates are
    represented by ``None`` and are excluded from selection.
    """

    candidates = {"current": float(current_misfit)}
    optional_candidates = {
        "velocity": velocity_only_misfit,
        "damping": damping_only_misfit,
        "joint": joint_misfit,
    }
    for label, value in optional_candidates.items():
        if value is None:
            continue
        value = float(value)
        if not np.isfinite(value):
            raise ValueError(f"{label} candidate misfit must be finite")
        candidates[label] = value

    selected_label = min(candidates, key=candidates.get)
    selected_misfit = candidates[selected_label]
    if selected_misfit >= float(current_misfit):
        selected_label = "current"
        selected_misfit = float(current_misfit)

    interaction = None
    if all(
        value is not None
        for value in (
            velocity_only_misfit,
            damping_only_misfit,
            joint_misfit,
        )
    ):
        interaction = float(
            joint_misfit
            - velocity_only_misfit
            - damping_only_misfit
            + current_misfit
        )

    return {
        "selected": selected_label,
        "selected_misfit": selected_misfit,
        "current_misfit": float(current_misfit),
        "velocity_only_misfit": (
            None
            if velocity_only_misfit is None
            else float(velocity_only_misfit)
        ),
        "damping_only_misfit": (
            None
            if damping_only_misfit is None
            else float(damping_only_misfit)
        ),
        "joint_misfit": (
            None if joint_misfit is None else float(joint_misfit)
        ),
        "interaction": interaction,
    }


def run_medium_properties_inversion(
    self,
    n_iterations: int,
    dc_max_start: float = 0,
    dc_threshold: float = 0,
    da_max_start: float = 0,
    da_threshold: float = 0,
    reduce_factor: float = 2,
    misfit_threshold: float = 1.0e-8,
    normalize_waveform: bool = True,
    amplitude_scale_mode: Optional[str] = None,
    fixed_trace_scale: Optional[float] = None,
    spectral_gamma: float = 1.0,
    objective_taper_fraction: float = 0.0,
    update_strategy: str = "joint",
    enable_plotting: bool = True,
    make_movie: bool = False,
    plot_output_path: Optional[str] = None,
    movie_output_path: Optional[str] = "simulation_movie.mp4",
    retain_wavefield: bool = True,
    plot_name_prefix: Optional[str] = None,
) -> None:
    """Update the modeler with the accepted material model.

    Read the existing forward result, acquisition data and windows,
    grid, assembly, source and receiver operators, material handlers and
    policies. Grid contraction updates the assembly and handlers in
    place. Publish the accepted trace, scale, objective components,
    history, misfit, field and material profiles in the original order,
    including partial writes on error.

    The context still supplies the adjoint configuration check and
    plotter. The material optimizer, adaptive reuse and kinematic
    helpers also use it. Named accessors resolve the adapter's bindings
    where the original method read them, before evaluating call
    arguments or resolving module members.
    """

    # STEEL_REFERENCE_AMPLITUDE_V1
    if getattr(self, "source_calibration", None) is not None:
        _require_unit_scale(self, fixed_trace_scale)
        amplitude_scale_mode = "fixed"
        fixed_trace_scale = 1.0
        normalize_waveform = False

    # LOCAL_MATERIAL_COORDINATES_V1
    from lab_uw.inversion.parameters import parameterization
    coordinate_policy = getattr(self, "optimization_policy", None)
    if coordinate_policy is None and int(n_iterations) == 0:
        coordinate_policy = {"parameterization": getattr(
            self, "local_material_parameterization", "velocity_damping")}
    self.local_material_parameterization = parameterization(
        coordinate_policy or {})

    if self.synthetic_waveform is None:
        raise RuntimeError(
            "No forward-simulation results. Call `forward_simulation()` first."
        )
    self.require_local_model_adjoint_configuration()
    # KINEMATIC_VELOCITY_LABEL_V1
    from lab_uw.inversion.kinematics import (
        ensure_reference,
        filename_label,
        update_model_kinematics,
    )
    ensure_reference(self)
    use_effective_adjoint = self.embedding_mode == "effective_surface"
    if (
        self.local_material_parameterization == "modulus_viscosity"
        and not use_effective_adjoint
    ):
        raise ValueError(
            "modulus_viscosity requires the matched effective_surface "
            "FD/adjoint."
        )
    # LOCAL_DENSITY_INVERSION_V1
    from lab_uw.inversion.parameters import pure_gouge_indices
    from lab_uw.visualization.inversion import density_plot
    invert_density = bool(
        (getattr(self, "optimization_policy", None) or {}).get(
            "invert_density", False
        )
    )
    self.local_density_inverted = invert_density
    if invert_density and (
        not use_effective_adjoint or self.geometry_type != "dds"
    ):
        raise ValueError(
            "Density inversion requires the matched effective_surface DDS "
            "forward/adjoint."
        )
    if invert_density:
        self.local_density_bounds_g_cm3 = self.optimization_policy[
            "density_bounds_g_cm3"
        ]
    fit_local_scale = fit_trace_scale
    if invert_density:
        from functools import partial
        from lab_uw.inversion.objective import fit_density_trace_scale
        fit_local_scale = partial(
            fit_density_trace_scale, taper_fraction=objective_taper_fraction)
    elastic = (coordinate_policy or {}).get("material_mode") == "elastic"
    if elastic and (
        not invert_density or np.any(self.velocity_model_handler.damping_array)
    ):
        raise ValueError(
            "Elastic local inversion requires exactly zero damping"
        )
    density_before_shrink = self.velocity_model_handler.density_array.copy()

    # Release the preceding record's field before recomputing it from
    # the carried model. This avoids retaining an extra (nt, nx) array.
    self.wavefield_forward = None

    # ------------------------------------------------------------------
    # 0) OPTIONAL: SHRINK GRID IF GOUGE SHRUNK
    # ------------------------------------------------------------------
    (
        self.assembly_dict,
        new_idx_dict,
        new_x,
        new_v,
        new_a,
        new_src_sp,
        new_rcv_sp,
        removed_idx,
    ) = geometry.shrink_grid_if_gouge_shrinks(
        assembly_dict=self.assembly_dict,
        idx_dict=self.velocity_model_handler.idx_dict,
        spatial_axis=self.grid_handler.spatial_axis,
        dx=self.grid_handler.dx,
        velocity_model=self.velocity_model_handler.velocity_array,
        damping_model=self.velocity_model_handler.damping_array,
        source_spatial_function=self.source_handler.spatial_function,
        receiver_spatial_function=self.receiver_handler.spatial_function,
    )

    if removed_idx.size > 0:
        self.grid_handler.spatial_axis = new_x
        self.grid_handler.total_grid_points = new_x.size

        self.velocity_model_handler.velocity_array = new_v
        self.velocity_model_handler.damping_array = new_a
        self.velocity_model_handler.density_array = np.delete(
            density_before_shrink, removed_idx
        )
        self.velocity_model_handler.idx_dict = new_idx_dict
        self.velocity_model_handler.x = new_x
        self.source_handler.spatial_function = new_src_sp
        self.receiver_handler.spatial_function = new_rcv_sp

    # ------------------------------------------------------------------
    # 1) RE-BIND ALL locals AFTER SHRINK
    # ------------------------------------------------------------------

    observed_time = self.observed_time
    observed_waveform = self.observed_waveform
    misfit_interval = self.misfit_interval
    num_x = self.grid_handler.total_grid_points
    delta_x = self.grid_handler.dx
    delta_t = self.sim_time_handler.dt
    num_t = self.sim_time_handler.num_t
    simulation_time = self.sim_time_handler.simulation_time
    spatial_axis = self.grid_handler.spatial_axis

    initial_source_time_function = self.source_handler.time_function.copy()
    initial_source_spatial_function = (
        self.source_handler.spatial_function.copy()
    )
    initial_receiver_spatial_function = (
        self.receiver_handler.spatial_function.copy()
    )
    initial_velocity_model = self.velocity_model_handler.velocity_array.copy()
    initial_damping_model = self.velocity_model_handler.damping_array.copy()
    # Density starts from the carried/global model. It is updated only
    # when local_optimizer.invert_density is enabled.
    initial_density_model = self.velocity_model_handler.density_array.copy()
    best_density_model = initial_density_model.copy()
    idx_dict = self.velocity_model_handler.idx_dict

    if amplitude_scale_mode is None:
        amplitude_scale_mode = "profiled" if normalize_waveform else "none"
    if amplitude_scale_mode not in {"profiled", "fixed", "none"}:
        raise ValueError(
            "amplitude_scale_mode must be 'profiled', 'fixed', or 'none'"
        )
    # if (
    #     amplitude_scale_mode == "profiled"
    #     and float(spectral_gamma) != 1.0
    # ):
    #     raise ValueError(
    #         "profiled amplitude is compatible only "
    #         "with spectral_gamma=1; "
    #         "use a fixed experiment-wide trace scale for "
    #         "spectral reweighting"
    #     )
    update_strategy = str(update_strategy).strip().lower()
    if update_strategy not in {
        "joint", "alternating", "cross_talk", "material_search"
    }:
        raise ValueError(
            "update_strategy must be joint, alternating, cross_talk or "
            "material_search"
        )

    # ------------------------------------------------------------------
    # 2) REGIONS TO UPDATE
    # ------------------------------------------------------------------
    if self.geometry_type == "dds":
        regions_to_update = np.concatenate([
            idx_dict["groove_sb1"],
            idx_dict["gouge_1"],
            idx_dict["groove_cb1"],
            idx_dict["groove_cb2"],
            idx_dict["gouge_2"],
            idx_dict["groove_sb2"],
        ])
    elif self.geometry_type == "block":
        regions_to_update = np.concatenate([
            idx_dict["pzt_1"],
            idx_dict["steel_block"][:len(idx_dict["pzt_1"])],
            idx_dict["steel_block"][-len(idx_dict["pzt_1"]):],
            idx_dict["pzt_2"]
        ])
    else:
        raise ValueError(f"Unknown geometry_type: {self.geometry_type}")

    # ------------------------------------------------------------------
    # 3) INITIAL FORWARD + MISFIT
    # ------------------------------------------------------------------
    if (
        int(n_iterations) == 0
        and self.geometry_type == "dds"
        and amplitude_scale_mode == "fixed"
        and not enable_plotting
        and not make_movie
        and not retain_wavefield
    ):
        reuse_material_model(
            self,
            scale=fixed_trace_scale,
            gamma=spectral_gamma,
            taper=objective_taper_fraction,
            strategy=update_strategy,
            dc=dc_max_start,
            da=da_max_start,
            objective=relative_waveform_objective,
        )
        return
    initial_wavefield_forward = finite_difference_1d_kelvin_voigt(
        num_x=num_x,
        delta_x=delta_x,
        num_t=num_t,
        delta_t=delta_t,
        source_spatial_function=initial_source_spatial_function,
        source_time_function=initial_source_time_function,
        velocity_model=initial_velocity_model,
        damping_model=initial_damping_model,
        density_model=best_density_model,
        boundary_condition=self.boundary_condition,
        boundary_impedance=self.boundary_impedance,
        source_injection=self.source_injection,
    )

    initial_simulated_waveform = sample_receiver(
        initial_wavefield_forward,
        initial_receiver_spatial_function,
        quantity=self.receiver_quantity,
        delta_t=delta_t,
        delta_x=delta_x,
        velocity_model=initial_velocity_model,
        damping_model=initial_damping_model,
        density_model=best_density_model,
    )
    initial_synthetic_waveform = np.interp(
        observed_time,
        simulation_time,
        initial_simulated_waveform
    )

    if amplitude_scale_mode == "profiled":
        best_trace_scale = fit_local_scale(
            observed_waveform=observed_waveform,
            synthetic_waveform=initial_synthetic_waveform,
            misfit_interval=misfit_interval,
        )
    elif amplitude_scale_mode == "fixed":
        if fixed_trace_scale is None:
            fixed_trace_scale = getattr(
                self,
                "reference_trace_scale",
                getattr(self, "trace_scale", None),
            )
        if fixed_trace_scale is None:
            raise ValueError(
                "fixed amplitude scaling requires fixed_trace_scale or "
                "self.reference_trace_scale"
            )
        best_trace_scale = float(fixed_trace_scale)
        if not np.isfinite(best_trace_scale) or best_trace_scale <= 0.0:
            raise ValueError("fixed_trace_scale must be positive and finite")
    else:
        best_trace_scale = 1.0
    # Compare last reference waveform and current waveform against the
    # EXACT SAME newly recomputed forward. Distinguishes data variation
    # from changes in geometry, source, scale, or objective window.
    self.adaptive_initial_consistency = None
    reference_obs = getattr(self, 'adaptive_reference_observed', None)
    if reference_obs is not None:
        reference_obs = np.asarray(reference_obs, dtype=float)
        if reference_obs.shape == observed_waveform.shape:
            if amplitude_scale_mode == 'profiled':
                reference_scale = fit_local_scale(
                    observed_waveform=reference_obs,
                    synthetic_waveform=initial_synthetic_waveform,
                    misfit_interval=misfit_interval,
                )
            else:
                reference_scale = best_trace_scale
            reference_misfit = relative_waveform_objective(
                reference_obs, initial_synthetic_waveform * reference_scale,
                misfit_interval, spectral_gamma=spectral_gamma,
                taper_fraction=objective_taper_fraction)['total']
            reference_samples = reference_obs[misfit_interval]
            current_samples = observed_waveform[misfit_interval]
            relative_data_change = float(
                np.dot(
                    current_samples - reference_samples,
                    current_samples - reference_samples,
                )
                / max(
                    np.dot(reference_samples, reference_samples),
                    np.finfo(float).tiny,
                )
            )
            self.adaptive_initial_consistency = {
                'previous_accepted_misfit': getattr(
                    self, 'adaptive_previous_accepted_misfit', None
                ),
                'previous_wave_on_new_forward': float(reference_misfit),
                'data_relative_l2_squared': relative_data_change,
                'reference_scale_on_new_forward': float(reference_scale),
                'current_scale_on_new_forward': float(best_trace_scale),
                'window_start_us': float(observed_time[misfit_interval[0]]),
                'window_stop_us': float(observed_time[misfit_interval[-1]]),
            }
    initial_synthetic_waveform *= best_trace_scale

    best_objective = relative_waveform_objective(
        observed_waveform,
        initial_synthetic_waveform,
        misfit_interval,
        spectral_gamma=spectral_gamma,
        taper_fraction=objective_taper_fraction,
    )
    initial_misfit = float(best_objective["total"])
    if self.adaptive_initial_consistency is not None:
        self.adaptive_initial_consistency[
            'current_wave_on_new_forward'
        ] = initial_misfit
        diagnostic = self.adaptive_initial_consistency
        print('Adaptive start: previous_J={} previous_on_new_forward={:.8g} '
              'current_on_new_forward={:.8g} data_change_L2²={:.8g}'.format(
                  diagnostic['previous_accepted_misfit'],
                  diagnostic['previous_wave_on_new_forward'],
                  diagnostic['current_wave_on_new_forward'],
                  diagnostic['data_relative_l2_squared']), flush=True)

    # ------------------------------------------------------------------
    # STORE "BEST" STATE
    # ------------------------------------------------------------------
    best_velocity_model = initial_velocity_model.copy()
    best_damping_model = initial_damping_model.copy()

    # Fixed source/receiver in this version
    best_source_time_function = initial_source_time_function.copy()
    best_source_spatial_function = initial_source_spatial_function.copy()
    best_receiver_spatial_function = initial_receiver_spatial_function.copy()

    # Keep the newly propagated field by reference. The inversion
    # leaves stored fields untouched.
    best_wavefield_forward = initial_wavefield_forward
    best_synthetic_waveform = initial_synthetic_waveform.copy()
    best_misfit = initial_misfit
    local_iteration_history = [{
        "iteration": 0,
        "trial_misfit": initial_misfit,
        "best_misfit": initial_misfit,
        "accepted": True,
        "update_strategy": update_strategy,
        "parameter_block": "initial",
        "velocity_only_misfit": None,
        "damping_only_misfit": None,
        "joint_misfit": None,
        "cross_talk_interaction": None,
        "velocity_step_limit": float(dc_max_start),
        "damping_step_limit": float(da_max_start),
    }]
    del initial_wavefield_forward

    dc_max = dc_max_start
    da_max = da_max_start

    # ------------------------------------------------------------------
    # PRECOMPUTE MASK
    # ------------------------------------------------------------------
    mask = np.zeros_like(observed_waveform, dtype=bool)
    mask[misfit_interval] = True

    updating = True
    # A material-search inversion needs no external dc_max/da_max.
    material_policy = getattr(self, 'optimization_policy', None)
    active_material = bool(material_policy and material_policy['enabled'])
    activate_velocity = active_material or dc_max > 0
    activate_damping = not elastic and (active_material or da_max > 0)

    # ----------------------------------------------------------
    # NODEWISE VELOCITY BOUNDS
    # Groove regions are capped by the adjacent host-block velocity
    # ----------------------------------------------------------
    v_lower = np.full(num_x, -np.inf, dtype=float)
    v_upper = np.full(num_x, np.inf, dtype=float)

    if self.geometry_type == "dds":
        side1_params = self.assembly_dict["side1_params"]
        side2_params = self.assembly_dict["side2_params"]
        central_params = self.assembly_dict["central_params"]

        v_side1 = side1_params["velocity" + self.wave_type]
        v_side2 = side2_params["velocity" + self.wave_type]
        v_central = central_params["velocity" + self.wave_type]

        # Set the lower bound for the updated nodes.
        vmin_update = (
            max(
                1e-12,
                float(material_policy['velocity_lower_bound_fraction'])
                * np.min(initial_velocity_model[regions_to_update]),
            )
            if active_material
            else max(
                1e-12,
                0.25 * np.min(initial_velocity_model[regions_to_update]),
            )
        )
        # ADAPTIVE_INDEPENDENT_FIXED_BOUNDS_V1
        fixed_lower = getattr(
            self, "independent_velocity_lower_bound_cm_us", None)
        if fixed_lower is not None:
            vmin_update = float(fixed_lower)
            if not np.isfinite(vmin_update) or vmin_update <= 0:
                raise ValueError(
                    "Independent velocity lower bound must be "
                    "positive and finite."
                )

        # lower bound on all updated regions
        v_lower[regions_to_update] = vmin_update

        # Cap each gouge at the velocity of its neighboring side block.
        v_upper[idx_dict["gouge_1"]] = v_side1
        v_upper[idx_dict["gouge_2"]] = v_side2

        # grooves capped by the relative host block
        v_upper[idx_dict["groove_sb1"]] = v_side1
        v_upper[idx_dict["groove_cb1"]] = v_central
        v_upper[idx_dict["groove_cb2"]] = v_central
        v_upper[idx_dict["groove_sb2"]] = v_side2

    elif self.geometry_type == "block":
        vmin_update = (
            max(
                1e-12,
                float(material_policy['velocity_lower_bound_fraction'])
                * np.min(initial_velocity_model[regions_to_update]),
            )
            if active_material
            else max(
                1e-12,
                0.25 * np.min(initial_velocity_model[regions_to_update]),
            )
        )
        # ADAPTIVE_INDEPENDENT_FIXED_BOUNDS_V1
        fixed_lower = getattr(
            self, "independent_velocity_lower_bound_cm_us", None)
        if fixed_lower is not None:
            vmin_update = float(fixed_lower)
            if not np.isfinite(vmin_update) or vmin_update <= 0:
                raise ValueError(
                    "Independent velocity lower bound must be "
                    "positive and finite."
                )
        vmax_update = np.max(initial_velocity_model[regions_to_update])

        v_lower[regions_to_update] = vmin_update
        v_upper[regions_to_update] = vmax_update

    if active_material:
        saved_bounds = getattr(self, "_restart_material_velocity_bounds", None)
        if saved_bounds is not None:
            v_lower, v_upper = (np.asarray(v).copy() for v in saved_bounds)
            if v_lower.shape != (num_x,) or v_upper.shape != (num_x,):
                raise ValueError("Saved material limits do not match the grid")
        self.material_velocity_bounds_cm_us = (v_lower.copy(), v_upper.copy())

    def _scaled_candidate_objective(simulated_waveform):
        synthetic_waveform = np.interp(
            observed_time,
            simulation_time,
            simulated_waveform,
        )
        if amplitude_scale_mode == "profiled":
            trace_scale = fit_local_scale(
                observed_waveform=observed_waveform,
                synthetic_waveform=synthetic_waveform,
                misfit_interval=misfit_interval,
            )
        elif amplitude_scale_mode == "fixed":
            trace_scale = best_trace_scale
        else:
            trace_scale = 1.0
        synthetic_waveform *= trace_scale
        objective = relative_waveform_objective(
            observed_waveform,
            synthetic_waveform,
            misfit_interval,
            spectral_gamma=spectral_gamma,
            taper_fraction=objective_taper_fraction,
        )
        return synthetic_waveform, float(trace_scale), objective

    def _evaluate_receiver_only_candidate(
        velocity_model, damping_model, candidate_density=None
    ):
        simulated_waveform = finite_difference_1d_receiver_trace(
            num_x=num_x,
            delta_x=delta_x,
            num_t=num_t,
            delta_t=delta_t,
            source_spatial_function=best_source_spatial_function,
            source_time_function=best_source_time_function,
            receiver_spatial_function=best_receiver_spatial_function,
            receiver_quantity=self.receiver_quantity,
            velocity_model=velocity_model,
            damping_model=damping_model,
            density_model=(
                best_density_model
                if candidate_density is None
                else candidate_density
            ),
            boundary_condition=self.boundary_condition,
            boundary_impedance=self.boundary_impedance,
            source_injection=self.source_injection,
        )
        return _scaled_candidate_objective(simulated_waveform)

    def _evaluate_full_candidate(
        velocity_model, damping_model, candidate_density=None
    ):
        wavefield = finite_difference_1d_kelvin_voigt(
            num_x=num_x,
            delta_x=delta_x,
            num_t=num_t,
            delta_t=delta_t,
            source_spatial_function=best_source_spatial_function,
            source_time_function=best_source_time_function,
            velocity_model=velocity_model,
            damping_model=damping_model,
            density_model=(
                best_density_model
                if candidate_density is None
                else candidate_density
            ),
            boundary_condition=self.boundary_condition,
            boundary_impedance=self.boundary_impedance,
            source_injection=self.source_injection,
        )
        simulated_waveform = sample_receiver(
            wavefield,
            best_receiver_spatial_function,
            quantity=self.receiver_quantity,
            delta_t=delta_t,
            delta_x=delta_x,
            velocity_model=velocity_model,
            damping_model=damping_model,
            density_model=(
                best_density_model
                if candidate_density is None
                else candidate_density
            ),
        )
        synthetic_waveform, trace_scale, objective = (
            _scaled_candidate_objective(simulated_waveform)
        )
        return wavefield, synthetic_waveform, trace_scale, objective

    # The full-field and receiver-only leapfrog solvers must produce the
    # same initial trace. A mismatch indicates an inconsistent model or
    # implementation. Changing the BFGS step cannot resolve it.
    material_policy = getattr(self, 'optimization_policy', None)
    if material_policy is not None and material_policy['enabled']:
        check_waveform, _, check_obj = (
            _evaluate_receiver_only_candidate(
                best_velocity_model, best_damping_model, best_density_model
            )
        )
        np.testing.assert_allclose(
            check_waveform, best_synthetic_waveform,
            rtol=material_policy['forward_consistency_rtol'],
            atol=material_policy['forward_consistency_atol'],
            err_msg='Full-field/receiver-only forward mismatch '
                    'at initial model',
        )
        np.testing.assert_allclose(
            check_obj['total'], best_misfit,
            rtol=material_policy['forward_consistency_rtol'],
            atol=material_policy['forward_consistency_atol'],
            err_msg='Full-field/receiver-only misfit mismatch '
                    'at initial model',
        )

    # SEARCHED_MATERIAL_OPTIMIZER_V3
    from copy import deepcopy
    from lab_uw.inversion.optimizer import make_optimizer
    material_optimizer = make_optimizer(
        getattr(self, "optimization_policy",
                None) if use_effective_adjoint else None,
        best_velocity_model,
        best_damping_model,
        regions_to_update,
        v_lower,
        v_upper,
        activate_velocity, activate_damping, resume=getattr(
            self, "optimization_resume_state", None),
        density_model=self.velocity_model_handler.density_array,
        density_regions=(pure_gouge_indices(idx_dict)
                         if invert_density else None),
    )
    if material_optimizer is not None and update_strategy != "material_search":
        raise ValueError(
            'Active material optimizer requires '
            'update_strategy=material_search'
        )
    if material_optimizer is None and update_strategy == "material_search":
        raise ValueError(
            'material_search requested but material_optimizer is disabled')
    fallback_reason = "budget_exhausted"

    for iteration in range(n_iterations):
        velocity_available = bool(
            activate_velocity and (
                material_optimizer is not None or dc_max >= dc_threshold)
        )
        damping_available = bool(
            activate_damping and (
                material_optimizer is not None or da_max >= da_threshold)
        )
        if (
            not velocity_available
            and not damping_available
            and not invert_density
        ):
            fallback_reason = "step_limits_below_threshold"
            print("Stopping: active step sizes below thresholds.")
            break

        if update_strategy == "alternating":
            parameter_block = (
                "velocity"
                if iteration % 2 == 0
                else "damping"
            )
            if parameter_block == "velocity" and not velocity_available:
                parameter_block = "damping"
            elif parameter_block == "damping" and not damping_available:
                parameter_block = "velocity"
        else:
            parameter_block = "joint"

        if updating:
            # ----------------------------------------------------------
            # DATA RESIDUAL ON OBSERVED GRID
            # ----------------------------------------------------------
            objective_with_gradient = relative_waveform_objective(
                observed_waveform,
                best_synthetic_waveform,
                misfit_interval,
                spectral_gamma=spectral_gamma,
                taper_fraction=objective_taper_fraction,
                return_gradient=True,
            )
            trace_gradient_obs = (
                best_trace_scale
                * objective_with_gradient["gradient_predicted"]
            )

            # ----------------------------------------------------------
            # MAP RESIDUAL TO SIMULATION-TIME GRID
            # ----------------------------------------------------------
            if use_effective_adjoint:
                # Exact transpose of both interpolation and velocity
                # receiver sampling, followed by reverse differentiation
                # of the free-boundary leapfrog recurrence.
                trace_gradient_sim = interpolation_adjoint(
                    simulation_time,
                    observed_time,
                    trace_gradient_obs,
                )
                dJdu = receiver_adjoint(
                    trace_gradient_sim,
                    best_receiver_spatial_function,
                    quantity=self.receiver_quantity,
                    delta_t=delta_t,
                )
                material_gradient_result = (
                    discrete_model_gradient_1d_kelvin_voigt(
                        wavefield=best_wavefield_forward,
                        wavefield_gradient=dJdu,
                        velocity_model=best_velocity_model,
                        damping_model=best_damping_model,
                        density_model=best_density_model,
                        delta_x=delta_x,
                        delta_t=delta_t,
                        boundary_condition=self.boundary_condition,
                        consume_wavefield_gradient=True,
                        return_density_gradient=invert_density,
                    )
                )
                if invert_density:
                    (
                        gradient_vel,
                        gradient_damp,
                        gradient_density,
                        adjoint_wavefield,
                    ) = material_gradient_result
                else:
                    (
                        gradient_vel, gradient_damp, adjoint_wavefield
                    ) = material_gradient_result
                del material_gradient_result
            else:
                residual_sim = residual_to_simulation_time(
                    observed_time=observed_time,
                    simulation_time=simulation_time,
                    observed_residual=trace_gradient_obs,
                )
                dJdu = build_adjoint_data_gradient(
                    residual_sim=residual_sim,
                    receiver_spatial_function=best_receiver_spatial_function,
                )
                adjoint_wavefield = discrete_adjoint_1D_kelvin_voigt(
                    dJdu=dJdu,
                    velocity_model=best_velocity_model,
                    damping_model=best_damping_model,
                    delta_x=delta_x,
                    delta_t=delta_t,
                )
                gradient_vel, gradient_damp = (
                    compute_discrete_gradients_velocity_damping(
                        wavefield_forward=best_wavefield_forward,
                        adjoint_wavefield=adjoint_wavefield,
                        velocity_model=best_velocity_model,
                        delta_x=delta_x,
                        delta_t=delta_t,
                    )
                )

            if activate_velocity:
                max_vel_grad = np.abs(
                    gradient_vel[regions_to_update]).max()

            if activate_damping:
                max_damp_grad = np.abs(
                    gradient_damp[regions_to_update]).max()

            # The adjoint field is not used by the line-search update.
            # Release it before allocating the trial forward wavefield.
            del adjoint_wavefield
            if use_effective_adjoint:
                del dJdu, trace_gradient_sim

        # ------------------------------------------------------------------
        # FORM THE TWO PARAMETER-BLOCK PROPOSALS INDEPENDENTLY
        # ------------------------------------------------------------------
        if material_optimizer is not None:
            if invert_density:
                material_optimizer.set_density_gradient(
                    best_density_model, gradient_density)
            searched = material_optimizer.search(
                best_velocity_model,
                best_damping_model,
                gradient_vel,
                gradient_damp,
                best_misfit, _evaluate_receiver_only_candidate,
            )
            selected_candidate = searched["selected"]
            updated_velocity_model = searched["velocity"]
            updated_damping_model = searched["damping"]
            updated_density_model = searched.get("density", best_density_model)
            updated_misfit = searched["misfit"]
            velocity_only_misfit = damping_only_misfit = (
                cross_talk_interaction
            ) = None
            joint_misfit = updated_misfit
            wavefield_forward_updated = None
            if selected_candidate != "current":
                (
                    wavefield_forward_updated,
                    updated_synthetic_waveform,
                    updated_trace_scale,
                    updated_objective,
                ) = _evaluate_full_candidate(
                    updated_velocity_model,
                    updated_damping_model,
                    updated_density_model,
                )
                full_misfit = float(updated_objective["total"])
                if not np.isclose(
                    full_misfit, updated_misfit, rtol=1e-9, atol=1e-12
                ):
                    raise RuntimeError(
                        "Searched receiver-only and full-field "
                        "objectives disagree."
                    )
                updated_misfit = full_misfit
        else:
            velocity_proposal = best_velocity_model.copy()
            damping_proposal = best_damping_model.copy()

            if velocity_available:
                step_size_vel = dc_max / (max_vel_grad + 1e-15)
                direction = -1.0 if use_effective_adjoint else 1.0
                velocity_proposal[regions_to_update] += (
                    direction * step_size_vel * gradient_vel[regions_to_update]
                )

                velocity_proposal[regions_to_update] = np.clip(
                    velocity_proposal[regions_to_update],
                    v_lower[regions_to_update],
                    v_upper[regions_to_update],
                )

            if damping_available:
                step_size_damp = da_max / (max_damp_grad + 1e-15)
                direction = -1.0 if use_effective_adjoint else 1.0
                damping_proposal[regions_to_update] += (
                    direction * step_size_damp *
                    gradient_damp[regions_to_update]
                )

                damping_proposal[regions_to_update] = np.clip(
                    damping_proposal[regions_to_update],
                    0.0,
                    None,
                )

            velocity_only_misfit = None
            damping_only_misfit = None
            joint_misfit = None
            cross_talk_interaction = None
            selected_candidate = parameter_block
            wavefield_forward_updated = None

            if update_strategy == "joint":
                updated_velocity_model = (
                    velocity_proposal if velocity_available
                    else best_velocity_model
                )
                updated_damping_model = (
                    damping_proposal if damping_available
                    else best_damping_model
                )
                (
                    wavefield_forward_updated,
                    updated_synthetic_waveform,
                    updated_trace_scale,
                    updated_objective,
                ) = _evaluate_full_candidate(
                    updated_velocity_model,
                    updated_damping_model,
                )
                updated_misfit = float(updated_objective["total"])
                joint_misfit = updated_misfit

            elif update_strategy == "alternating":
                if parameter_block == "velocity":
                    updated_velocity_model = velocity_proposal
                    updated_damping_model = best_damping_model
                else:
                    updated_velocity_model = best_velocity_model
                    updated_damping_model = damping_proposal
                (
                    wavefield_forward_updated,
                    updated_synthetic_waveform,
                    updated_trace_scale,
                    updated_objective,
                ) = _evaluate_full_candidate(
                    updated_velocity_model,
                    updated_damping_model,
                )
                updated_misfit = float(updated_objective["total"])
                if parameter_block == "velocity":
                    velocity_only_misfit = updated_misfit
                else:
                    damping_only_misfit = updated_misfit

            else:
                candidate_results = {}
                if velocity_available:
                    candidate_results["velocity"] = (
                        velocity_proposal,
                        best_damping_model,
                        _evaluate_receiver_only_candidate(
                            velocity_proposal,
                            best_damping_model,
                        ),
                    )
                    velocity_only_misfit = float(
                        candidate_results["velocity"][2][2]["total"]
                    )
                if damping_available:
                    candidate_results["damping"] = (
                        best_velocity_model,
                        damping_proposal,
                        _evaluate_receiver_only_candidate(
                            best_velocity_model,
                            damping_proposal,
                        ),
                    )
                    damping_only_misfit = float(
                        candidate_results["damping"][2][2]["total"]
                    )
                if velocity_available and damping_available:
                    candidate_results["joint"] = (
                        velocity_proposal,
                        damping_proposal,
                        _evaluate_receiver_only_candidate(
                            velocity_proposal,
                            damping_proposal,
                        ),
                    )
                    joint_misfit = float(
                        candidate_results["joint"][2][2]["total"]
                    )

                selection = select_cross_talk_candidate(
                    current_misfit=best_misfit,
                    velocity_only_misfit=velocity_only_misfit,
                    damping_only_misfit=damping_only_misfit,
                    joint_misfit=joint_misfit,
                )
                selected_candidate = selection["selected"]
                cross_talk_interaction = selection["interaction"]
                finite_trial_misfits = [
                    value for value in (
                        velocity_only_misfit,
                        damping_only_misfit,
                        joint_misfit,
                    )
                    if value is not None and np.isfinite(value)
                ]
                updated_misfit = (
                    min(finite_trial_misfits)
                    if finite_trial_misfits else best_misfit
                )

                if selected_candidate != "current":
                    (
                        updated_velocity_model,
                        updated_damping_model,
                        receiver_only_result,
                    ) = candidate_results[selected_candidate]
                    (
                        wavefield_forward_updated,
                        updated_synthetic_waveform,
                        updated_trace_scale,
                        updated_objective,
                    ) = _evaluate_full_candidate(
                        updated_velocity_model,
                        updated_damping_model,
                    )
                    updated_misfit = float(updated_objective["total"])
                    receiver_only_misfit = float(
                        receiver_only_result[2]["total"]
                    )
                    if not np.isclose(
                        updated_misfit,
                        receiver_only_misfit,
                        rtol=1e-9,
                        atol=1e-12,
                    ):
                        raise RuntimeError(
                            "receiver-only and full-wavefield forwards gave "
                            "different candidate objectives"
                        )

        trial_was_accepted = bool(
            selected_candidate != "current"
            and updated_misfit < best_misfit
        )
        old_best_misfit = best_misfit

        # ------------------------------------------------------------------
        # ACCEPT / REJECT AND ADAPT EACH BLOCK STEP INDEPENDENTLY
        # ------------------------------------------------------------------
        if trial_was_accepted:
            if material_optimizer is not None:
                dc_max = float(np.max(np.abs(
                    updated_velocity_model[regions_to_update]
                    - best_velocity_model[regions_to_update]
                )))
                da_max = float(np.max(np.abs(
                    updated_damping_model[regions_to_update]
                    - best_damping_model[regions_to_update]
                )))
            updating = True
            print(
                f"    Iteration {iteration}/{n_iterations}:   "
                f"Accepted [{selected_candidate}]"
            )

            best_velocity_model = updated_velocity_model
            best_damping_model = updated_damping_model
            if invert_density:
                best_density_model = updated_density_model
            best_wavefield_forward = wavefield_forward_updated
            best_synthetic_waveform = updated_synthetic_waveform
            best_trace_scale = updated_trace_scale
            best_misfit = updated_misfit
            best_objective = updated_objective
        else:
            updating = False

        # Separate optimizers: the material optimizer owns its own alpha
        # line search and neither dc_max nor da_max controls it.
        if material_optimizer is None:
            if update_strategy == "joint":
                if not trial_was_accepted:
                    if velocity_available:
                        dc_max /= reduce_factor
                    if damping_available:
                        da_max /= reduce_factor
            elif update_strategy == "alternating":
                if not trial_was_accepted:
                    if parameter_block == "velocity":
                        dc_max /= reduce_factor
                    else:
                        da_max /= reduce_factor
            else:
                if velocity_available and (
                    velocity_only_misfit is None
                    or velocity_only_misfit >= old_best_misfit
                ):
                    dc_max /= reduce_factor
                if damping_available and (
                    damping_only_misfit is None
                    or damping_only_misfit >= old_best_misfit
                ):
                    da_max /= reduce_factor

        misfit_gap = updated_misfit - old_best_misfit
        # print(f"misfit gap: {misfit_gap}")
        local_iteration_history.append({
            "iteration": int(iteration + 1),
            "trial_misfit": float(updated_misfit),
            "best_misfit": float(best_misfit),
            "accepted": bool(trial_was_accepted),
            "update_strategy": update_strategy,
            "parameter_block": selected_candidate,
            "velocity_only_misfit": velocity_only_misfit,
            "damping_only_misfit": damping_only_misfit,
            "joint_misfit": joint_misfit,
            "cross_talk_interaction": cross_talk_interaction,
            "velocity_step_limit": float(dc_max),
            "damping_step_limit": float(da_max),
        })
        if material_optimizer is not None:
            local_iteration_history[-1]["optimizer_search"] = deepcopy(
                material_optimizer.last_info)
            if material_optimizer.observe(
                accepted=trial_was_accepted,
                best_misfit=best_misfit,
                iteration=iteration + 1 + material_optimizer.iteration_offset,
            ):
                break

        # Drop the trial binding before the next allocation.  When the
        # trial was accepted, best_wavefield_forward retains the array.
        if wavefield_forward_updated is not None:
            del wavefield_forward_updated
        if (
            (update_strategy == "joint"
             and not trial_was_accepted
             and 0.0 <= misfit_gap < misfit_threshold)
            and material_optimizer is None
        ):
            print(
                "Stopping: rejected step is too close to "
                "current best misfit."
            )
            break

    # ------------------------------------------------------------------
    # WRITE BACK BEST RESULT
    # ------------------------------------------------------------------
    if material_optimizer is not None:
        self.local_stop_diagnostics = material_optimizer.finish(
            fallback_reason,
            dc_max,
            da_max,
            dc_threshold,
            da_threshold,
            getattr(self, "optimization_noise_level", None))
    else:
        self.local_stop_diagnostics = None
    if self.local_stop_diagnostics is not None:
        print("    Local stop:", self.local_stop_diagnostics["reason"])
    if invert_density:
        self.velocity_model_handler.density_array = best_density_model.copy()
    self.synthetic_waveform = best_synthetic_waveform
    self.trace_scale = float(best_trace_scale)
    if amplitude_scale_mode == "fixed":
        self.reference_trace_scale = float(best_trace_scale)
    self.amplitude_scale_mode = amplitude_scale_mode
    self.spectral_gamma = float(spectral_gamma)
    self.objective_taper_fraction = float(objective_taper_fraction)
    self.local_update_strategy = update_strategy
    self.objective_components = dict(best_objective)
    self.local_inversion_history = local_iteration_history
    self.source_handler.time_function = best_source_time_function
    self.source_handler.spatial_function = best_source_spatial_function
    self.receiver_handler.spatial_function = best_receiver_spatial_function
    self.misfit = best_misfit
    self.wavefield_forward = (
        best_wavefield_forward if retain_wavefield else None
    )

    if self.geometry_type == "dds":
        self.velocity_model_handler.velocity_array = best_velocity_model
        self.velocity_model_handler.damping_array = best_damping_model

        gouge_indices = np.concatenate([
            idx_dict["gouge_1"],
            idx_dict["gouge_2"],
        ])

        self.average_gouge_damping = np.mean(
            self.velocity_model_handler.damping_array[gouge_indices]
        )
        self.average_gouge_velocity = np.mean(
            self.velocity_model_handler.velocity_array[gouge_indices]
        )

        damping_label = str(
            round(self.average_gouge_damping, 5)).replace(".", ",")
        native_best_trace = sample_receiver(
            best_wavefield_forward, best_receiver_spatial_function,
            quantity=self.receiver_quantity, delta_t=delta_t, delta_x=delta_x,
            velocity_model=best_velocity_model,
            damping_model=best_damping_model,
            density_model=best_density_model,
        )
        update_model_kinematics(self, native_trace=native_best_trace)
        velocity_label = filename_label(self)
        misfit_label = inversion_plots._filename_decimal(best_misfit, 4)
        label = (
            f"_{velocity_label}_damping_{damping_label}"
            f"_FWI_misfit_{misfit_label}"
        )
    else:
        self.velocity_model_handler.velocity_array = best_velocity_model
        self.velocity_model_handler.damping_array = best_damping_model
        label = f"FWI_{best_misfit:.4f}_waveform"

    if enable_plotting and plot_output_path:
        record_output_directory = pathlib.Path(plot_output_path)
        record_output_directory.mkdir(parents=True, exist_ok=True)
        (
            waveform_output_path,
            velocity_model_output_path,
            damping_model_output_path,
        ) = inversion_plots._local_inversion_plot_paths(
            record_output_directory,
            label,
            name_prefix=plot_name_prefix,
        )

        self.plotter.plot_simulation_waveform(
            t=observed_time,
            sp_simulated=best_synthetic_waveform,
            sp_recorded=observed_waveform,
            misfit_interval=misfit_interval,
            outfile_path=waveform_output_path,
        )

        self.velocity_model_handler.plot(
            model=self.velocity_model_handler.velocity_array,
            outfile_path=velocity_model_output_path,
            quantity="velocity",
        )

        self.velocity_model_handler.plot(
            model=self.velocity_model_handler.damping_array,
            outfile_path=damping_model_output_path,
            quantity="damping",
        )

        inversion_plots._plot_local_misfit_history(
            self.local_inversion_history,
            record_output_directory /
            f"{waveform_output_path.name}_misfit_vs_iterations.png",
            spectral_gamma=self.spectral_gamma,
        )

        if invert_density:
            density_plot(self, record_output_directory /
                         f"{waveform_output_path.name}_density_model.png")
        plt.close('all')

    if not retain_wavefield:
        # The modeler already has the trace, objective and accepted
        # material profiles needed for continuation.
        del best_wavefield_forward

    # if (make_movie) and (initial_misfit != best_misfit):
    #     movie_output_name = (
    #         movie_output_path.name + "_local_inversion.mp4"
    #     )
    #     movie_output_path = (
    #         movie_output_path.parent / movie_output_name
    #     )

    #     self.plotter.make_movie_from_simulation(
    #         outfile_path=movie_output_path,
    #         x=spatial_axis,
    #         t=simulation_time,
    #         sp_field=best_wavefield_forward,
    #         sp_recorded = best_simulated_waveform,
    #         sample_dimensions=self.sample_dimensions,
    #         idx_dict=idx_dict,
    #     )


def reuse_material_model(
    sim, *, scale, gamma, taper, strategy, dc, da, objective
):
    """One receiver-only evaluation, no optimization and no stored
    wavefield.
    """

    # STEEL_REFERENCE_AMPLITUDE_V1

    _require_unit_scale(sim, scale)
    _require_unit_scale(sim, getattr(sim, "reference_trace_scale", None))

    from .kinematics import update_model_kinematics

    if scale is None:
        scale = getattr(
            sim, "reference_trace_scale", getattr(sim, "trace_scale", None)
        )
    if scale is None or not np.isfinite(scale) or scale <= 0:
        raise ValueError("fixed_trace_scale must be positive and finite")
    m = sim.velocity_model_handler
    c = sim.sim_time_handler
    raw = finite_difference_1d_receiver_trace(
        num_x=len(m.velocity_array),
        delta_x=sim.grid_handler.dx,
        num_t=c.num_t,
        delta_t=c.dt,
        source_spatial_function=sim.source_handler.spatial_function,
        source_time_function=sim.source_handler.time_function,
        receiver_spatial_function=sim.receiver_handler.spatial_function,
        receiver_quantity=sim.receiver_quantity,
        velocity_model=m.velocity_array,
        damping_model=m.damping_array,
        density_model=m.density_array,
        boundary_condition=sim.boundary_condition,
        boundary_impedance=sim.boundary_impedance,
        source_injection=sim.source_injection,
    )
    sim.synthetic_waveform = np.interp(
        sim.observed_time, c.simulation_time, raw
    ) * float(scale)
    sim.objective_components = objective(
        sim.observed_waveform,
        sim.synthetic_waveform,
        sim.misfit_interval,
        spectral_gamma=gamma,
        taper_fraction=taper,
    )
    sim.misfit = float(sim.objective_components["total"])
    sim.trace_scale = sim.reference_trace_scale = float(scale)
    sim.amplitude_scale_mode = "fixed"
    sim.spectral_gamma = float(gamma)
    sim.objective_taper_fraction = float(taper)
    sim.local_update_strategy = strategy
    sim.local_stop_diagnostics = None
    sim.wavefield_forward = None
    sim.local_inversion_history = [
        {
            "iteration": 0,
            "trial_misfit": sim.misfit,
            "best_misfit": sim.misfit,
            "accepted": True,
            "update_strategy": strategy,
            "parameter_block": "initial",
            "velocity_only_misfit": None,
            "damping_only_misfit": None,
            "joint_misfit": None,
            "cross_talk_interaction": None,
            "velocity_step_limit": float(dc),
            "damping_step_limit": float(da),
        }
    ]
    gouge = np.concatenate([m.idx_dict["gouge_1"], m.idx_dict["gouge_2"]])
    sim.average_gouge_velocity = float(np.mean(m.velocity_array[gouge]))
    sim.average_gouge_damping = float(np.mean(m.damping_array[gouge]))
    update_model_kinematics(sim, native_trace=raw)
    print(
        "Model reused: receiver-only evaluation, zero gradient updates.",
        flush=True,
    )
