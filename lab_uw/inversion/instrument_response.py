"""Calibrate a model with prepared instrument operators.

The caller validates the forward configuration and supplies late lookups
for the propagator and misfit evaluator. The model remains the mutable
context for handler updates, plotting and publication of the best
result.
"""

from collections.abc import Callable
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from lab_uw.inversion.objective import fit_trace_scale
from lab_uw.modeling import geometry
from lab_uw.modeling.legacy_adjoint import (
    build_adjoint_data_gradient,
    discrete_adjoint_1D_kelvin_voigt,
    residual_to_simulation_time,
)


def _shrink_calibration_grid(model):
    """Update handlers in order, retaining partial writes on failure."""
    # The two calibration workflows historically suppress all shrink
    # errors.
    try:
        (
            model.assembly_dict,
            new_idx_dict,
            new_x,
            new_v,
            new_a,
            new_src_sp,
            new_rcv_sp,
            removed_idx,
        ) = geometry.shrink_grid_if_gouge_shrinks(
            assembly_dict=model.assembly_dict,
            idx_dict=model.velocity_model_handler.idx_dict,
            spatial_axis=model.grid_handler.spatial_axis,
            dx=model.grid_handler.dx,
            velocity_model=model.velocity_model_handler.velocity_array,
            damping_model=model.velocity_model_handler.damping_array,
            source_spatial_function=model.source_handler.spatial_function,
            receiver_spatial_function=model.receiver_handler.spatial_function,
        )

        if removed_idx.size > 0:
            model.grid_handler.spatial_axis = new_x
            model.grid_handler.total_grid_points = new_x.size

            model.velocity_model_handler.velocity_array = new_v
            model.velocity_model_handler.damping_array = new_a
            model.velocity_model_handler.idx_dict = new_idx_dict
            model.velocity_model_handler.x = new_x
            model.source_handler.spatial_function = new_src_sp
            model.receiver_handler.spatial_function = new_rcv_sp

    except BaseException:
        pass


def run_local_source_receiver_inversion(
    model,
    *,
    get_propagator: Callable[[], Callable[..., np.ndarray]],
    get_compute_misfit: Callable[[], Callable[..., float]],
    n_iterations: int,
    dw_max_start: float = 0,
    dw_threshold: float = 0,
    ds_max_start: float = 0,
    ds_threshold: float = 0,
    stf_duration: float = 4.0,          # [µs]
    reduce_factor: float = 2.0,
    misfit_threshold: float = 1.0,
    normalize_waveform: bool = False,
    enable_plotting: bool = True,
    make_movie: bool = False,
    plot_output_path: Optional[str] = None,
    movie_output_path: Optional[str] = "simulation_movie.mp4",
) -> None:
    """Fit the STF and spatial transducer weights in the legacy model.

    The STF duration is in microseconds. Update the modeler's handlers,
    synthetic trace and misfit with the selected calibration.
    """
    _shrink_calibration_grid(model)

    # ------------------------------------------------------------------
    # 1) RE-BIND ALL locals AFTER SHRINK
    # ------------------------------------------------------------------
    absorbing = model.absorbing

    observed_time = model.observed_time
    observed_waveform = model.observed_waveform
    misfit_interval = model.misfit_interval
    num_x = model.grid_handler.total_grid_points
    delta_x = model.grid_handler.dx
    delta_t = model.sim_time_handler.dt
    num_t = model.sim_time_handler.num_t
    simulation_time = model.sim_time_handler.simulation_time
    spatial_axis = model.grid_handler.spatial_axis

    initial_source_time_function = model.source_handler.time_function.copy()
    initial_source_spatial_function = (
        model.source_handler.spatial_function.copy()
    )
    initial_receiver_spatial_function = (
        model.receiver_handler.spatial_function.copy()
    )
    fixed_velocity_model = model.velocity_model_handler.velocity_array.copy()
    fixed_damping_model = model.velocity_model_handler.damping_array.copy()

    # ------------------------------------------------------------------
    # 2) SUPPORTS / UPDATE REGIONS FOR SOURCE AND RECEIVER
    # ------------------------------------------------------------------
    # STF active support
    stf_duration_idx = int(np.searchsorted(
        simulation_time - simulation_time[0], stf_duration, side="right"))
    stf_duration_idx = max(1, min(stf_duration_idx, num_t))

    # source support = where source is currently non-zero
    src_support_idx = np.flatnonzero(
        np.abs(initial_source_spatial_function) > 0)
    if src_support_idx.size == 0:
        raise ValueError("Initial source spatial function has empty support.")

    # receiver support = where receiver is currently non-zero
    rcv_support_idx = np.flatnonzero(
        np.abs(initial_receiver_spatial_function) > 0)
    if rcv_support_idx.size == 0:
        raise ValueError(
            "Initial receiver spatial function has empty support.")

    # masks for updates
    stf_update_mask = np.zeros(num_t, dtype=bool)
    stf_update_mask[:stf_duration_idx] = True

    src_update_mask = np.zeros(num_x, dtype=bool)
    src_update_mask[src_support_idx] = True

    rcv_update_mask = np.zeros(num_x, dtype=bool)
    rcv_update_mask[rcv_support_idx] = True

    # ------------------------------------------------------------------
    # 3) INITIAL FORWARD + MISFIT
    # ------------------------------------------------------------------
    initial_wavefield_forward = get_propagator()(
        num_x=num_x,
        delta_x=delta_x,
        num_t=num_t,
        delta_t=delta_t,
        source_spatial_function=initial_source_spatial_function,
        source_time_function=initial_source_time_function,
        velocity_model=fixed_velocity_model,
        damping_model=fixed_damping_model,
        absorbing=absorbing,
    )

    initial_simulated_waveform = np.sum(
        initial_wavefield_forward * initial_receiver_spatial_function,
        axis=1
    )
    initial_synthetic_waveform = np.interp(
        observed_time,
        simulation_time,
        initial_simulated_waveform
    )

    # Important:
    # Normalization can interfere with fitting transducer amplitudes.
    # Keep the option, but default should be False.
    if normalize_waveform:
        fixed_trace_scale = fit_trace_scale(
            observed_waveform=observed_waveform,
            synthetic_waveform=initial_synthetic_waveform,
            misfit_interval=misfit_interval,
        )
        initial_synthetic_waveform *= fixed_trace_scale
    else:
        fixed_trace_scale = 1.0

    initial_misfit = get_compute_misfit()(
        observed_waveform=observed_waveform,
        synthetic_waveform=initial_synthetic_waveform,
        misfit_interval=misfit_interval
    )

    # ------------------------------------------------------------------
    # STORE "BEST" STATE
    # ------------------------------------------------------------------
    best_source_time_function = initial_source_time_function.copy()
    best_source_spatial_function = initial_source_spatial_function.copy()
    best_receiver_spatial_function = initial_receiver_spatial_function.copy()

    best_wavefield_forward = initial_wavefield_forward.copy()
    best_synthetic_waveform = initial_synthetic_waveform.copy()
    best_misfit = initial_misfit

    previous_misfit = initial_misfit

    dw_max = dw_max_start
    ds_max = ds_max_start

    # ------------------------------------------------------------------
    # PRECOMPUTE MASK
    # ------------------------------------------------------------------
    mask = np.zeros_like(observed_waveform, dtype=bool)
    mask[misfit_interval] = True

    updating = True
    activate_stf = dw_max > 0
    activate_source_spatial = ds_max > 0
    activate_receiver_spatial = ds_max > 0

    # ------------------------------------------------------------------
    # OPTIONAL BOUNDS / CONSTRAINTS
    # ------------------------------------------------------------------
    # keep support fixed and prevent wild sign flips if desired
    # Here only simple clipping / renormalization.
    src_norm0 = np.linalg.norm(
        initial_source_spatial_function[src_support_idx])
    rcv_norm0 = np.linalg.norm(
        initial_receiver_spatial_function[rcv_support_idx])

    for iteration in range(n_iterations):
        updated_source_time_function = best_source_time_function.copy()
        updated_source_spatial_function = best_source_spatial_function.copy()
        updated_receiver_spatial_function = (
            best_receiver_spatial_function.copy()
        )

        if updating:
            # ----------------------------------------------------------
            # DATA RESIDUAL ON OBSERVED GRID
            # ----------------------------------------------------------
            residual_obs = (best_synthetic_waveform - observed_waveform) * mask

            # ----------------------------------------------------------
            # MAP RESIDUAL TO SIMULATION-TIME GRID
            # ----------------------------------------------------------
            residual_sim = residual_to_simulation_time(
                observed_time=observed_time,
                simulation_time=simulation_time,
                observed_residual=residual_obs,
            )

            # ----------------------------------------------------------
            # BUILD dJ/du USING CURRENT RECEIVER WEIGHTING
            # ----------------------------------------------------------
            dJdu = build_adjoint_data_gradient(
                residual_sim=residual_sim,
                receiver_spatial_function=best_receiver_spatial_function,
            )

            # ----------------------------------------------------------
            # DISCRETE ADJOINT
            # ----------------------------------------------------------
            adjoint_wavefield = discrete_adjoint_1D_kelvin_voigt(
                dJdu=dJdu,
                velocity_model=fixed_velocity_model,
                damping_model=fixed_damping_model,
                delta_x=delta_x,
                delta_t=delta_t,
            )

            # ----------------------------------------------------------
            # SOURCE-TIME GRADIENT
            # J wrt w_n ~ <lambda_{n+1}, f>
            # ----------------------------------------------------------
            if activate_stf:
                gradient_w = np.sum(
                    adjoint_wavefield * best_source_spatial_function[None, :],
                    axis=1
                )
                gradient_w[~stf_update_mask] = 0.0
                max_w_grad = np.max(np.abs(gradient_w[stf_update_mask]))

            # ----------------------------------------------------------
            # SOURCE-SPATIAL GRADIENT
            # J wrt f_i ~ sum_n lambda_{n+1,i} * w_n
            # ----------------------------------------------------------
            if activate_source_spatial:
                gradient_s = np.sum(
                    adjoint_wavefield * best_source_time_function[:, None],
                    axis=0
                )
                gradient_s[~src_update_mask] = 0.0
                max_s_grad = np.max(np.abs(gradient_s[src_update_mask]))

            # ----------------------------------------------------------
            # RECEIVER-SPATIAL GRADIENT
            # y_n = <u_n, r> => dJ/dr_i = sum_n residual_n * u_n,i
            # Use simulation-time residual for consistency with u_n.
            # ----------------------------------------------------------
            if activate_receiver_spatial:
                gradient_r = np.sum(
                    best_wavefield_forward * residual_sim[:, None],
                    axis=0
                )
                gradient_r[~rcv_update_mask] = 0.0
                max_r_grad = np.max(np.abs(gradient_r[rcv_update_mask]))

        # ------------------------------------------------------------------
        # STEP: STF
        # ------------------------------------------------------------------
        if activate_stf and max_w_grad > 0:
            step_size_w = dw_max / (max_w_grad + 1e-15)

            # keep same sign convention that improved your other loop
            updated_source_time_function[stf_update_mask] -= (
                step_size_w * gradient_w[stf_update_mask]
            )

            # optional: keep STF zero after support
            updated_source_time_function[~stf_update_mask] = 0.0

        # ------------------------------------------------------------------
        # STEP: SOURCE SPATIAL FUNCTION
        # ------------------------------------------------------------------
        if activate_source_spatial and max_s_grad > 0:
            step_size_s = ds_max / (max_s_grad + 1e-15)

            updated_source_spatial_function[src_update_mask] += (
                step_size_s * gradient_s[src_update_mask]
            )

            # keep support fixed
            updated_source_spatial_function[~src_update_mask] = 0.0

            # optional L2 renormalization to avoid amplitude blow-up
            src_norm = np.linalg.norm(
                updated_source_spatial_function[src_support_idx])
            if src_norm > 1e-15:
                updated_source_spatial_function[src_support_idx] *= (
                    src_norm0 / src_norm)

        # ------------------------------------------------------------------
        # STEP: RECEIVER SPATIAL FUNCTION
        # ------------------------------------------------------------------
        if activate_receiver_spatial and max_r_grad > 0:
            step_size_r = ds_max / (max_r_grad + 1e-15)

            updated_receiver_spatial_function[rcv_update_mask] += (
                step_size_r * gradient_r[rcv_update_mask]
            )

            # keep support fixed
            updated_receiver_spatial_function[~rcv_update_mask] = 0.0

            # optional L2 renormalization
            rcv_norm = np.linalg.norm(
                updated_receiver_spatial_function[rcv_support_idx])
            if rcv_norm > 1e-15:
                updated_receiver_spatial_function[rcv_support_idx] *= (
                    rcv_norm0 / rcv_norm)

        # ------------------------------------------------------------------
        # FORWARD MODEL WITH UPDATED SOURCE / RECEIVER
        # ------------------------------------------------------------------
        wavefield_forward_updated = get_propagator()(
            num_x=num_x,
            delta_x=delta_x,
            num_t=num_t,
            delta_t=delta_t,
            source_spatial_function=updated_source_spatial_function,
            source_time_function=updated_source_time_function,
            velocity_model=fixed_velocity_model,
            damping_model=fixed_damping_model,
            absorbing=absorbing
        )

        updated_simulated_waveform = np.sum(
            wavefield_forward_updated * updated_receiver_spatial_function,
            axis=1
        )
        updated_synthetic_waveform = np.interp(
            observed_time,
            simulation_time,
            updated_simulated_waveform
        )

        if normalize_waveform:
            updated_synthetic_waveform *= fixed_trace_scale

        updated_misfit = get_compute_misfit()(
            observed_waveform=observed_waveform,
            synthetic_waveform=updated_synthetic_waveform,
            misfit_interval=misfit_interval
        )

        # ------------------------------------------------------------------
        # ACCEPT / REJECT
        # ------------------------------------------------------------------
        if updated_misfit < best_misfit:
            updating = True
            print("    Accepted")

            best_source_time_function = updated_source_time_function
            best_source_spatial_function = updated_source_spatial_function
            best_receiver_spatial_function = updated_receiver_spatial_function

            best_wavefield_forward = wavefield_forward_updated
            best_synthetic_waveform = updated_synthetic_waveform
            best_misfit = updated_misfit

        else:
            updating = False
            misfit_gap = updated_misfit - best_misfit

            if activate_stf:
                dw_max /= reduce_factor
            if activate_source_spatial or activate_receiver_spatial:
                ds_max /= reduce_factor

            if misfit_gap < misfit_threshold:
                print(
                    "Stopping: rejected step is too close to "
                    "current best misfit."
                )
                break

        stop_stf = (not activate_stf) or (dw_max < dw_threshold)
        stop_spatial = ((not activate_source_spatial) and (
            not activate_receiver_spatial)) or (ds_max < ds_threshold)

        if stop_stf and stop_spatial:
            print("Stopping: active step sizes below thresholds.")
            break

        previous_misfit = updated_misfit

    # ------------------------------------------------------------------
    # WRITE BACK BEST RESULT
    # ------------------------------------------------------------------
    model.synthetic_waveform = best_synthetic_waveform
    model.source_handler.time_function = best_source_time_function
    model.source_handler.spatial_function = best_source_spatial_function
    model.receiver_handler.spatial_function = best_receiver_spatial_function
    model.misfit = best_misfit

    # velocity and damping remain unchanged
    model.velocity_model_handler.velocity_array = fixed_velocity_model
    model.velocity_model_handler.damping_array = fixed_damping_model

    label = f"_SRCINV_misfit_{best_misfit:.0f}"

    if enable_plotting and plot_output_path:
        plot_output_name = plot_output_path.name + label
        plot_output_path = plot_output_path.parent / plot_output_name

        model.plotter.plot_simulation_waveform(
            t=observed_time,
            sp_simulated=best_synthetic_waveform,
            sp_recorded=observed_waveform,
            misfit_interval=misfit_interval,
            outfile_path=plot_output_path
        )

        if dw_max_start:
            stf_output_name = plot_output_path.name + "_best_STF"
            stf_output_path = plot_output_path.parent / stf_output_name
            model.plotter.plot_original_vs_updated_stf(
                t=simulation_time,
                stf_updated=best_source_time_function,
                stf_original=initial_source_time_function,
                min_time=simulation_time[0],
                max_time=simulation_time[min(
                    stf_duration_idx, len(simulation_time) - 1)],
                outfile_path=stf_output_path,
            )

        plt.close("all")


def run_local_stf_inversion(
    model,
    *,
    get_propagator: Callable[[], Callable[..., np.ndarray]],
    get_compute_misfit: Callable[[], Callable[..., float]],
    n_iterations: int,
    dw_max_start: float = 0,
    dw_threshold: float = 0,
    stf_duration: float = 4.0,   # [µs]
    reduce_factor: float = 2.0,
    misfit_threshold: float = 1.0,
    normalize_waveform: bool = False,
    smooth_gradient: bool = True,
    gradient_smoothing_halfwidth: int = 2,
    enable_plotting: bool = True,
    make_movie: bool = False,
    plot_output_path: Optional[str] = None,
    movie_output_path: Optional[str] = "simulation_movie.mp4",
) -> None:
    """Fit the legacy source time function with fixed spatial operators.
    """
    _shrink_calibration_grid(model)

    # ------------------------------------------------------------------
    # 1) RE-BIND ALL locals AFTER SHRINK
    # ------------------------------------------------------------------
    absorbing = model.absorbing

    observed_time = model.observed_time
    observed_waveform = model.observed_waveform
    misfit_interval = model.misfit_interval
    num_x = model.grid_handler.total_grid_points
    delta_x = model.grid_handler.dx
    delta_t = model.sim_time_handler.dt
    num_t = model.sim_time_handler.num_t
    simulation_time = model.sim_time_handler.simulation_time

    fixed_velocity_model = model.velocity_model_handler.velocity_array.copy()
    fixed_damping_model = model.velocity_model_handler.damping_array.copy()
    fixed_source_spatial_function = (
        model.source_handler.spatial_function.copy()
    )
    fixed_receiver_spatial_function = (
        model.receiver_handler.spatial_function.copy()
    )

    initial_source_time_function = model.source_handler.time_function.copy()

    # ------------------------------------------------------------------
    # 2) STF SUPPORT
    # ------------------------------------------------------------------
    stf_duration_idx = int(np.searchsorted(
        simulation_time - simulation_time[0],
        stf_duration,
        side="right"
    ))
    stf_duration_idx = max(1, min(stf_duration_idx, num_t))

    stf_update_mask = np.zeros(num_t, dtype=bool)
    stf_update_mask[:stf_duration_idx] = True

    # ------------------------------------------------------------------
    # 3) INITIAL FORWARD + MISFIT
    # ------------------------------------------------------------------
    initial_wavefield_forward = get_propagator()(
        num_x=num_x,
        delta_x=delta_x,
        num_t=num_t,
        delta_t=delta_t,
        source_spatial_function=fixed_source_spatial_function,
        source_time_function=initial_source_time_function,
        velocity_model=fixed_velocity_model,
        damping_model=fixed_damping_model,
        absorbing=absorbing,
    )

    initial_simulated_waveform = np.sum(
        initial_wavefield_forward * fixed_receiver_spatial_function,
        axis=1
    )
    initial_synthetic_waveform = np.interp(
        observed_time,
        simulation_time,
        initial_simulated_waveform
    )

    if normalize_waveform:
        fixed_trace_scale = fit_trace_scale(
            observed_waveform=observed_waveform,
            synthetic_waveform=initial_synthetic_waveform,
            misfit_interval=misfit_interval,
        )
        initial_synthetic_waveform *= fixed_trace_scale
    else:
        fixed_trace_scale = 1.0

    initial_misfit = get_compute_misfit()(
        observed_waveform=observed_waveform,
        synthetic_waveform=initial_synthetic_waveform,
        misfit_interval=misfit_interval,
    )

    # ------------------------------------------------------------------
    # STORE "BEST" STATE
    # ------------------------------------------------------------------
    best_source_time_function = initial_source_time_function.copy()
    best_wavefield_forward = initial_wavefield_forward.copy()
    best_synthetic_waveform = initial_synthetic_waveform.copy()
    best_misfit = initial_misfit

    dw_max = dw_max_start
    updating = True
    activate_stf = dw_max > 0

    # ------------------------------------------------------------------
    # PRECOMPUTE MASK
    # ------------------------------------------------------------------
    mask = np.zeros_like(observed_waveform, dtype=bool)
    mask[misfit_interval] = True

    # ------------------------------------------------------------------
    # HELPER: smooth 1D gradient
    # ------------------------------------------------------------------
    def _smooth_1d(arr: np.ndarray, halfwidth: int) -> np.ndarray:
        if halfwidth <= 0:
            return arr.copy()
        width = 2 * halfwidth + 1
        kernel = np.ones(width, dtype=float) / width
        return np.convolve(arr, kernel, mode="same")

    for iteration in range(n_iterations):
        updated_source_time_function = best_source_time_function.copy()

        if updating:
            # ----------------------------------------------------------
            # DATA RESIDUAL ON OBSERVED GRID
            # ----------------------------------------------------------
            residual_obs = (best_synthetic_waveform - observed_waveform) * mask

            # ----------------------------------------------------------
            # MAP RESIDUAL TO SIMULATION-TIME GRID
            # ----------------------------------------------------------
            residual_sim = residual_to_simulation_time(
                observed_time=observed_time,
                simulation_time=simulation_time,
                observed_residual=residual_obs,
            )

            # ----------------------------------------------------------
            # BUILD dJ/du USING FIXED RECEIVER WEIGHTING
            # ----------------------------------------------------------
            dJdu = build_adjoint_data_gradient(
                residual_sim=residual_sim,
                receiver_spatial_function=fixed_receiver_spatial_function,
            )

            # ----------------------------------------------------------
            # DISCRETE ADJOINT
            # ----------------------------------------------------------
            adjoint_wavefield = discrete_adjoint_1D_kelvin_voigt(
                dJdu=dJdu,
                velocity_model=fixed_velocity_model,
                damping_model=fixed_damping_model,
                delta_x=delta_x,
                delta_t=delta_t,
            )

            # ----------------------------------------------------------
            # SHIFTED ADJOINT FOR SOURCE INJECTION
            #
            # source_time_function[it] is injected into u^{n+1},
            # so the source gradient couples to lambda at the next step.
            # ----------------------------------------------------------
            adjoint_for_source = np.zeros_like(adjoint_wavefield)
            adjoint_for_source[:-1, :] = adjoint_wavefield[1:, :]
            adjoint_for_source[-1, :] = 0.0

            # ----------------------------------------------------------
            # STF GRADIENT
            # dJ/dw_n = <lambda_for_source[n], f>
            # ----------------------------------------------------------
            gradient_w = np.sum(
                adjoint_for_source * fixed_source_spatial_function[None, :],
                axis=1
            )

            gradient_w[~stf_update_mask] = 0.0

            if smooth_gradient:
                gradient_w[stf_update_mask] = _smooth_1d(
                    gradient_w[stf_update_mask],
                    gradient_smoothing_halfwidth
                )

            max_w_grad = np.max(np.abs(gradient_w[stf_update_mask]))

        # ------------------------------------------------------------------
        # STEP: STF
        # ------------------------------------------------------------------
        if activate_stf and max_w_grad > 0:
            step_size_w = dw_max / (max_w_grad + 1e-15)

            updated_source_time_function[stf_update_mask] -= (
                step_size_w * gradient_w[stf_update_mask]
            )

            updated_source_time_function[~stf_update_mask] = 0.0

        # ------------------------------------------------------------------
        # FORWARD MODEL WITH UPDATED STF
        # ------------------------------------------------------------------
        wavefield_forward_updated = get_propagator()(
            num_x=num_x,
            delta_x=delta_x,
            num_t=num_t,
            delta_t=delta_t,
            source_spatial_function=fixed_source_spatial_function,
            source_time_function=updated_source_time_function,
            velocity_model=fixed_velocity_model,
            damping_model=fixed_damping_model,
            absorbing=absorbing,
        )

        updated_simulated_waveform = np.sum(
            wavefield_forward_updated * fixed_receiver_spatial_function,
            axis=1
        )
        updated_synthetic_waveform = np.interp(
            observed_time,
            simulation_time,
            updated_simulated_waveform
        )

        if normalize_waveform:
            updated_synthetic_waveform *= fixed_trace_scale

        updated_misfit = get_compute_misfit()(
            observed_waveform=observed_waveform,
            synthetic_waveform=updated_synthetic_waveform,
            misfit_interval=misfit_interval,
        )

        # ------------------------------------------------------------------
        # ACCEPT / REJECT
        # ------------------------------------------------------------------
        if updated_misfit < best_misfit:
            updating = True
            print(
                f"Iter {iteration + 1:03d} | accepted | "
                f"misfit={updated_misfit:.6e}"
            )

            best_source_time_function = updated_source_time_function
            best_wavefield_forward = wavefield_forward_updated
            best_synthetic_waveform = updated_synthetic_waveform
            best_misfit = updated_misfit

        else:
            updating = False
            misfit_gap = updated_misfit - best_misfit

            if activate_stf:
                dw_max /= reduce_factor

            print(
                f"Iter {iteration + 1:03d} | rejected | "
                f"trial={updated_misfit:.6e} | best={best_misfit:.6e} | "
                f"new dw_max={dw_max:.3e}"
            )

            if misfit_gap < misfit_threshold:
                print(
                    "Stopping: rejected step is too close to "
                    "current best misfit."
                )
                break

        stop_stf = (not activate_stf) or (dw_max < dw_threshold)
        if stop_stf:
            print("Stopping: STF step size below threshold.")
            break

    # ------------------------------------------------------------------
    # WRITE BACK BEST RESULT
    # ------------------------------------------------------------------
    model.synthetic_waveform = best_synthetic_waveform
    model.source_handler.time_function = best_source_time_function
    model.source_handler.spatial_function = fixed_source_spatial_function
    model.receiver_handler.spatial_function = fixed_receiver_spatial_function
    model.misfit = best_misfit

    model.velocity_model_handler.velocity_array = fixed_velocity_model
    model.velocity_model_handler.damping_array = fixed_damping_model

    label = f"local_misfit_{best_misfit:.0f}"
    print(label)

    if enable_plotting and plot_output_path:
        plot_output_name = plot_output_path.name.split("global")[0] + label
        plot_output_path = plot_output_path.parent / plot_output_name
        print(plot_output_path)
        model.plotter.plot_simulation_waveform(
            t=observed_time,
            sp_simulated=best_synthetic_waveform,
            sp_recorded=observed_waveform,
            misfit_interval=misfit_interval,
            outfile_path=plot_output_path
        )

        stf_output_name = plot_output_path.name + "_best_STF"
        stf_output_path = plot_output_path.parent / stf_output_name
        model.plotter.plot_original_vs_updated_stf(
            t=simulation_time,
            stf_updated=best_source_time_function,
            stf_original=initial_source_time_function,
            min_time=simulation_time[0],
            max_time=simulation_time[min(
                stf_duration_idx, len(simulation_time) - 1)],
            outfile_path=stf_output_path,
        )

        plt.close("all")
