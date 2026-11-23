"""Prepare and execute one local inversion from an accepted model."""

from multiprocessing import cpu_count
from pathlib import Path
from typing import Any, Dict, Union

import numpy as np

from lab_uw.data_io.data_io import UltrasonicDataHandler
from lab_uw.modeling.geometry import compute_dds_travel_time
from lab_uw.modeling.modeler import UltrasonicModeler


def resolve_worker_count(
    params: Dict[str, Any],
    parameter_name: str,
    number_of_tasks: int,
) -> int:
    """Bound the number of processes by available workers and tasks."""

    if number_of_tasks <= 0:
        return 0

    cpu_reserve = max(0, int(params.get("parallel_cpu_reserve", 1)))
    available_workers = max(1, cpu_count() - cpu_reserve)
    requested_workers = params.get(parameter_name)
    if requested_workers is not None:
        available_workers = min(
            available_workers,
            max(1, int(requested_workers)),
        )
    return min(available_workers, number_of_tasks)


def local_refine_waveform(
    outfile_name: str,
    params: Dict[str, Any],
    assembly_dict: Dict[str, Any],
    simulation: UltrasonicModeler,
    stf_handler: UltrasonicDataHandler,
) -> Dict[str, Union[float, np.ndarray, None]]:
    """Refine the accepted model on the current waveform."""

    # ADAPTIVE_REUSE_WITHOUT_FORWARD_V1
    if params.get("_adaptive_reuse", False):
        from lab_uw.execution.reuse import reuse_without_forward
        return reuse_without_forward(simulation, assembly_dict, params)
    simulation.model_reuse_diagnostics = None

    plot_save_interval = params["plot_save_interval"]
    movie_save_interval = params["movie_save_interval"]
    outdir_path_image = params["outdir_path_image"]
    plot_sequence_index = int(
        assembly_dict.get(
            "_local_plot_counter",
            assembly_dict["idx_wave"],
        )
    )

    comparisons = params.get("plot_waveform_comparisons", True)
    profiles = params.get("plot_material_profiles", True)
    convergence = params.get("plot_local_convergence", True)
    save_plot = (
        (comparisons or profiles or convergence)
        and plot_sequence_index % plot_save_interval == 0
    )
    save_movie = (
        comparisons and assembly_dict["idx_wave"] % movie_save_interval == 0
    )
    local_output_path = (
        Path(outdir_path_image) / outfile_name / "local_inversion"
        if save_plot else None
    )
    movie_output_path = (
        outdir_path_image / f"{outfile_name}.mp4" if save_movie else None
    )

    from lab_uw.processing.windows import (
        local_direct_window, local_objective_settings,
    )
    objective = local_objective_settings(stf_handler, params)
    misfit_interval, stf_duration = local_direct_window(
        simulation.observed_time, assembly_dict, stf_handler, params,
        compute_dds_travel_time, window=objective["window"],
    )
    # Adaptive data gate is calibrated on one fixed signal window.
    # Use EXACTLY that window for each local objective as well.
    adaptive = params["adaptive_inversion"]
    if (
        adaptive["enabled"]
        and (adaptive["signal_window_source"] == "local"
             or adaptive["signal_window_us"] is not None)
        and hasattr(simulation, "adaptive_signal_mask")
    ):
        misfit_interval = np.flatnonzero(simulation.adaptive_signal_mask)
        if misfit_interval.size == 0:
            raise ValueError('Adaptive signal window is empty')
    simulation.misfit_interval = misfit_interval
    simulation.assembly_dict = assembly_dict

    # Only projected L-BFGS drives the local inversion. Its step sizes,
    # acceptance and convergence controls live in local_optimizer.
    from lab_uw.inversion.local_setup import configure_local_optimizer
    configure_local_optimizer(simulation, params)
    simulation.run_local_inversion(
        n_iterations=params["n_iterations"],
        stf_duration=stf_duration,
        spectral_gamma=objective["spectral_gamma"],
        objective_taper_fraction=objective["taper_fraction"],
        update_strategy="material_search",
        amplitude_scale_mode="profiled",
        enable_plotting=False,
        make_movie=False,
        plot_output_path=local_output_path,
        plot_name_prefix=outfile_name,
        movie_output_path=movie_output_path,
        retain_wavefield=bool(params["local_retain_wavefield"]),
    )

    # Retain the scalar even when figures are disabled for this record.
    local_spectral_result = None
    if params["local_spectral_diagnostics_enabled"]:
        diagnostic = simulation.write_direct_arrival_spectral_diagnostics
        local_spectral_result = diagnostic(
            output_directory=None,
            frequency_min_mhz=float(params.get("frequency_min", 0.0)),
            frequency_max_mhz=float(params["frequency_cutoff"]),
        )
        distance = local_spectral_result["recorded_vs_simulated_distance"]
        print(
            "post-local direct-arrival spectral shape distance: "
            f"Df={distance:.4f} "
            f"over {local_spectral_result['frequency_min_mhz']:.2f}-"
            f"{local_spectral_result['frequency_max_mhz']:.2f} MHz"
        )

    if save_plot:
        from lab_uw.visualization.inversion import plot_live_local_result

        plot_live_local_result(
            simulation, assembly_dict, local_spectral_result,
            local_output_path, comparisons=comparisons, profiles=profiles,
            convergence=convergence,
        )

    # Layer means predict arrival times. The next solve starts from the
    # full nodal profiles.
    model = simulation.velocity_model_handler
    idx_dict = model.idx_dict
    for layer_number in (1, 2):
        layer_indices = idx_dict[f"gouge_{layer_number}"]
        assembly_dict[f"gouge_velocity_{layer_number}"] = float(
            np.mean(model.velocity_array[layer_indices])
        )
        assembly_dict[f"gouge_damping_{layer_number}"] = float(
            np.mean(model.damping_array[layer_indices])
        )

    return {
        "best_gouge_velocity": assembly_dict["gouge_velocity_1"],
        "best_gouge_damping": assembly_dict["gouge_damping_1"],
        "local_spectral_diagnostics": local_spectral_result,
        "simulation_handler": simulation
    }
