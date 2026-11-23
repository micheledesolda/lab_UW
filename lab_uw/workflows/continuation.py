"""Continue one saved DDS waveform in a separate result stream."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import pickle
from typing import Any, Dict, TYPE_CHECKING

if TYPE_CHECKING:
    from lab_uw.data_io.data_io import UltrasonicDataHandler
    from lab_uw.modeling.modeler import UltrasonicModeler

import numpy as np

from lab_uw.data_io.calibrated_source import require_saved_source
from lab_uw.execution.selection import (
    trace_index, update_assembly_dict_with_mech_data,
)
from lab_uw.modeling.geometry import (
    compute_dds_travel_time, extended_dds_velocity_limits,
    with_common_gouge_density, with_dds_gouge_thicknesses,
)
from lab_uw.workflows.dds import run_dds_forward
from lab_uw.data_io.adaptive_results import (
    DEFAULT_ADDITIONAL_ITERATIONS, is_global_result_row,
    build_local_result_row, load_pickle_stream,
    restore_local_continuation_state,
    merge_iteration_history,
    restore_checkpoint_runtime,
)
from lab_uw.inversion import objective
from lab_uw.modeling.forward import propagate_receiver_trace
from lab_uw.processing.windows import direct_misfit_interval


def _saved_layer_mean(
    row: Dict[str, Any],
    profile_key: str,
    fallback: float,
) -> float:
    values = row.get(profile_key)
    if values is None:
        return float(fallback)
    values = np.asarray(values, dtype=float).reshape(-1)
    finite = values[np.isfinite(values)]
    return float(np.mean(finite)) if finite.size else float(fallback)


def _interpolate_saved_model_profile(
    saved_axis: np.ndarray,
    saved_profile: np.ndarray,
    target_axis: np.ndarray,
    *,
    quantity: str,
) -> np.ndarray:
    """Transfer a saved nodal profile to an equivalent rebuilt grid."""

    saved_axis = np.asarray(saved_axis, dtype=float).reshape(-1)
    saved_profile = np.asarray(saved_profile, dtype=float).reshape(-1)
    target_axis = np.asarray(target_axis, dtype=float).reshape(-1)
    if saved_axis.size != saved_profile.size or saved_axis.size < 2:
        raise RuntimeError(
            f"saved {quantity} profile is inconsistent with its spatial axis"
        )
    if not np.all(np.diff(saved_axis) > 0.0):
        raise RuntimeError("saved spatial axis is not strictly increasing")

    span = max(float(saved_axis[-1] - saved_axis[0]), 1.0e-15)
    endpoint_error = max(
        abs(float(target_axis[0] - saved_axis[0])),
        abs(float(target_axis[-1] - saved_axis[-1])),
    )
    if endpoint_error > 0.02 * span:
        raise RuntimeError(
            f"cannot resume {quantity}: rebuilt and saved domains differ by "
            f"{endpoint_error:.6g} cm"
        )
    if (
        saved_axis.size == target_axis.size
        and np.allclose(saved_axis, target_axis, rtol=1.0e-9, atol=1.0e-12)
    ):
        return saved_profile.copy()
    return np.interp(target_axis, saved_axis, saved_profile)


def _resume_points_per_wavelength(
    saved_row: Dict[str, Any],
    params: Dict[str, Any],
    assembly_dict: Dict[str, Any],
) -> int:
    saved_axis = np.asarray(saved_row["x_axis_cm"], dtype=float).reshape(-1)
    if saved_axis.size < 2:
        raise RuntimeError(
            "saved spatial axis is too short to reconstruct grid"
        )
    saved_dx = float(np.median(np.diff(saved_axis)))
    minimum_velocity, _ = extended_dds_velocity_limits(params, assembly_dict)
    frequency_cutoff = float(params["frequency_cutoff"])
    inferred = int(round(minimum_velocity / (frequency_cutoff * saved_dx)))
    return max(2, inferred)


def require_global_material(row, params):
    if "global_material_mode" not in params:
        return
    from lab_uw.inversion.parameters import material_selection, settings
    from lab_uw.workflows.dds import material_search_contract

    contract = material_search_contract(params)
    if row.get("global_material_search") != contract:
        raise ValueError(
            "Global material contract differs or is missing; "
            "use the original settings or regenerate the checkpoint."
        )
    if contract["mode"] == "elastic":
        state = row.get("global_continuation_state") or {}
        profiles = (row.get("damping_profile"), state.get("damping_array"))
        if any(
            profile is None or np.any(np.asarray(profile) != 0.)
            for profile in profiles
        ):
            raise ValueError("Elastic global checkpoint requires zero damping")
    if params.get("local_material_mode") is not None and (
        row.get("local_material_selection")
        != material_selection(settings(params))
    ):
        raise ValueError(
            "Local material selection differs from the global checkpoint."
        )


def require_ordinary_local_objective(row, stf_handler, params):
    if "global_material_mode" not in params:
        return
    from lab_uw.processing.windows import local_objective_settings

    saved = row.get("ordinary_local_objective")
    if saved != local_objective_settings(stf_handler, params):
        raise ValueError(
            "Ordinary local objective contract differs or is missing; "
            "use the original settings or regenerate the checkpoint."
        )


def rebuild_saved_model(
    *,
    saved_row: Dict[str, Any],
    global_row: Dict[str, Any],
    paired_row,
    observed_waveform_data: np.ndarray,
    waveform_metadata: Dict[str, Any],
    stf_handler: UltrasonicDataHandler,
    params: Dict[str, Any],
    base_assembly: Dict[str, Any],
) -> tuple[Dict[str, Any], UltrasonicModeler]:
    """Rebuild the model and inject saved profiles and scalar metadata.

    Callers continuing a local run restore the runtime checkpoint after
    this initialization and verify the source and the observed record.
    """
    require_saved_source(global_row, stf_handler)
    require_saved_source(saved_row, stf_handler)

    if (
        global_row.get("teeth_bank_metadata") is not None
        or global_row.get("teeth_continuous_metadata") is not None
    ):
        raise NotImplementedError(
            "The saved P2-teeth result requires a multimodal local forward "
            "and adjoint; its diagnostic profiles cannot initialize the "
            "legacy FD inversion."
        )

    require_global_material(global_row, params)
    assembly = deepcopy(base_assembly)
    update_assembly_dict_with_mech_data(assembly, paired_row)

    if is_global_result_row(saved_row):
        h1 = saved_row.get(
            "best_gouge_thickness_1_cm",
            saved_row.get("gouge_thickness_1_cm"),
        )
        h2 = saved_row.get(
            "best_gouge_thickness_2_cm",
            saved_row.get("gouge_thickness_2_cm"),
        )
    else:
        h1 = saved_row.get("gouge_thickness_1_cm")
        h2 = saved_row.get("gouge_thickness_2_cm")
    if h1 is not None and h2 is not None:
        assembly.update(
            with_dds_gouge_thicknesses(
                assembly,
                float(h1),
                float(h2),
            )
        )

    fallback_c1 = float(global_row["best_gouge_velocity_1"])
    fallback_c2 = float(global_row["best_gouge_velocity_2"])
    fallback_damping = float(global_row["best_gouge_damping"])
    assembly["gouge_velocity_1"] = _saved_layer_mean(
        saved_row,
        "gouge_1_velocity",
        saved_row.get("avg_gouge_velocity", fallback_c1),
    )
    assembly["gouge_velocity_2"] = _saved_layer_mean(
        saved_row,
        "gouge_2_velocity",
        saved_row.get("avg_gouge_velocity", fallback_c2),
    )
    assembly["gouge_damping_1"] = _saved_layer_mean(
        saved_row,
        "gouge_1_damping",
        saved_row.get("avg_gouge_damping", fallback_damping),
    )
    assembly["gouge_damping_2"] = _saved_layer_mean(
        saved_row,
        "gouge_2_damping",
        saved_row.get("avg_gouge_damping", fallback_damping),
    )

    gouge_density = global_row.get("impedance_best_gouge_density_g_cm3")
    if gouge_density is None:
        gouge_density = global_row.get("best_gouge_density_g_cm3")
    if gouge_density is not None and np.isfinite(float(gouge_density)):
        assembly.update(
            with_common_gouge_density(
                assembly,
                params,
                float(gouge_density),
            )
        )

    observed_time = np.asarray(
        waveform_metadata["time_ax_waveform"],
        dtype=float,
    )
    observed_waveform = observed_waveform_data[trace_index(paired_row)]
    packet_duration_us = float(params["misfit_duration_us"])
    arrival_time = compute_dds_travel_time(
        assembly,
        assembly["gouge_velocity_1"],
        assembly["gouge_velocity_2"],
    )
    misfit_interval = direct_misfit_interval(
        observed_time,
        arrival_min_us=arrival_time,
        arrival_max_us=arrival_time,
        stf_duration_us=packet_duration_us,
        padding_us=params["direct_window_padding_us"],
    )
    minimum_velocity, maximum_velocity = extended_dds_velocity_limits(
        params,
        assembly,
    )
    points_per_wavelength = _resume_points_per_wavelength(
        saved_row,
        params,
        assembly,
    )

    simulation = run_dds_forward(
        assembly, observed_waveform, observed_time, stf_handler,
        misfit_interval, params,
        velocity_limits=(minimum_velocity, maximum_velocity),
        maximum_damping=max(
            float(assembly["gouge_damping_1"]),
            float(assembly["gouge_damping_2"]),
        ),
        points_per_wavelength=points_per_wavelength,
        normalize_waveform=False,
        enable_plotting=False,
        plot_output_path=None,
    )

    saved_axis = np.asarray(saved_row["x_axis_cm"], dtype=float)
    target_axis = simulation.grid_handler.spatial_axis
    simulation.velocity_model_handler.velocity_array = (
        _interpolate_saved_model_profile(
            saved_axis,
            saved_row["velocity_profile"],
            target_axis,
            quantity="velocity",
        )
    )
    simulation.velocity_model_handler.damping_array = (
        _interpolate_saved_model_profile(
            saved_axis,
            saved_row["damping_profile"],
            target_axis,
            quantity="damping",
        )
    )
    if saved_row.get("density_profile") is not None:
        simulation.velocity_model_handler.density_array = (
            _interpolate_saved_model_profile(
                saved_axis,
                saved_row["density_profile"],
                target_axis,
                quantity="density",
            )
        )

    reference_scale = float(
        saved_row.get(
            "reference_trace_scale",
            global_row["reference_trace_scale"],
        )
    )
    simulation.reference_trace_scale = reference_scale
    simulation.trace_scale = reference_scale
    simulation.misfit = float(
        saved_row.get("misfit", saved_row.get("global_best_misfit", np.nan))
    )
    simulation.average_gouge_velocity = float(
        saved_row.get(
            "avg_gouge_velocity",
            0.5 * (
                assembly["gouge_velocity_1"]
                + assembly["gouge_velocity_2"]
            ),
        )
    )
    simulation.average_gouge_damping = float(
        saved_row.get(
            "avg_gouge_damping",
            0.5 * (
                assembly["gouge_damping_1"]
                + assembly["gouge_damping_2"]
            ),
        )
    )
    simulation.objective_components = {
        "relative_l2": saved_row.get("relative_l2_misfit"),
        "amplitude_misfit": saved_row.get("amplitude_misfit"),
        "spectral_shape_misfit": saved_row.get("spectral_shape_misfit"),
        "phase_misfit": saved_row.get("phase_misfit"),
        "amplitude_ratio": saved_row.get(
            "synthetic_to_recorded_amplitude_ratio"
        ),
        "correlation": saved_row.get("waveform_correlation"),
        "spectral_gamma": saved_row.get("spectral_gamma"),
    }
    simulation.local_update_strategy = saved_row.get(
        "local_update_strategy"
    )
    simulation.local_inversion_history = deepcopy(
        list(saved_row.get("local_iteration_history", []))
    )
    if "global_material_search" in global_row:
        simulation.global_material_search = deepcopy(
            global_row["global_material_search"]
        )
    simulation.assembly_dict = assembly
    simulation.wavefield_forward = None
    return assembly, simulation


def _matching_pair(saved, paired):
    """Match physical acquisition time, not the old downsampled waveform
    index.
    """
    times = paired["time_s"].to_numpy(dtype=float)
    target = float(saved["acquisition_time_s"])
    valid = np.isfinite(times)
    if not np.any(valid):
        raise ValueError(
            "Nessun record meccanico associato al file ultrasonico."
        )
    positions = np.flatnonzero(valid)
    index = int(positions[np.argmin(np.abs(times[positions] - target))])
    error = abs(float(times[index]) - target)
    # Mechanical times in completed rows are exact samples of this same
    # data.
    if error > 1e-7:
        raise ValueError(
            "Il record salvato non è associato alla stessa onda: errore "
            f"temporale {error:g} s."
        )
    candidates = np.flatnonzero(valid & (np.abs(times - target) <= 1e-7))
    if len(candidates) != 1:
        raise ValueError(
            "Più onde sono associate al tempo salvato: selezione non univoca."
        )
    return next(paired.iloc[[index]].itertuples(index=False))


def _model_trace(simulation) -> np.ndarray:
    """Recompute a trace with the same FD operator, source and receiver.
    """
    model = simulation.velocity_model_handler
    clock = simulation.sim_time_handler
    boundary = simulation.boundary_condition
    if boundary is None:
        boundary = "absorbing" if simulation.absorbing else "legacy_fixed"
    trace, _ = propagate_receiver_trace(
        num_x=simulation.grid_handler.total_grid_points,
        dx=simulation.grid_handler.dx,
        num_t=clock.num_t,
        dt=clock.dt,
        simulation_time=clock.simulation_time,
        observed_time=simulation.observed_time,
        source_spatial_function=simulation.source_handler.spatial_function,
        source_time_function=simulation.source_handler.time_function,
        receiver_spatial_function=simulation.receiver_handler.spatial_function,
        velocity_model=model.velocity_array,
        damping_model=model.damping_array,
        density_model=model.density_array,
        boundary_condition=boundary,
        boundary_impedance=simulation.boundary_impedance,
        source_injection=simulation.source_injection,
        receiver_quantity=simulation.receiver_quantity,
        store_wavefield=True,
    )
    return trace * float(simulation.trace_scale)


def _legacy_window(
    saved,
    global_row,
    rows,
    assembly,
    simulation,
    params,
    settings,
):
    """Recover the window used before layer means were updated for the
    next record.
    """
    explicit = settings.get("misfit_interval_us")
    time = np.asarray(simulation.observed_time)
    if explicit is not None:
        start, stop = map(float, explicit)
        if not start < stop:
            raise ValueError("misfit_interval_us deve avere inizio < fine.")
        mask = (time >= start) & (time <= stop)
        if np.count_nonzero(mask) < 3:
            raise ValueError("Finestra di misfit troppo corta.")
        return mask
    target_index = int(saved["idx_wave"])
    if target_index == int(global_row["idx_wave"]):
        c1, c2 = float(global_row["best_gouge_velocity_1"]), float(
            global_row["best_gouge_velocity_2"]
        )
    else:
        stride = int(
            saved.get(
                "local_anchor_stride", params.get("local_anchor_stride", 3)
            )
        )
        candidates = [
            row
            for row in rows
            if "global_best_misfit" not in row
            and int(row["idx_wave"]) < target_index
            and (target_index - int(row["idx_wave"])) % stride == 0
        ]
        if candidates:
            previous = max(candidates, key=lambda row: int(row["idx_wave"]))
            previous_assembly = previous.get(
                "local_continuation_state", {}
            ).get("assembly_dict", {})
            c1 = previous_assembly.get(
                "gouge_velocity_1", previous.get("avg_gouge_velocity")
            )
            c2 = previous_assembly.get(
                "gouge_velocity_2", previous.get("avg_gouge_velocity")
            )
        elif target_index - int(global_row["idx_wave"]) <= stride:
            c1, c2 = float(global_row["best_gouge_velocity_1"]), float(
                global_row["best_gouge_velocity_2"]
            )
        else:
            raise ValueError(
                "Il vecchio checkpoint non contiene la finestra di "
                "misfit e manca il predecessore. "
                "Imposta local_restart['misfit_interval_us'] con gli "
                "estremi della run originale."
            )
    arrival = compute_dds_travel_time(assembly, float(c1), float(c2))
    stf = simulation.stf_handler
    stf_time = np.asarray(stf.metadata["time_ax_waveform"])
    return direct_misfit_interval(
        time,
        arrival_min_us=arrival,
        arrival_max_us=arrival,
        stf_duration_us=float(stf_time[-1] - stf_time[0]),
        padding_us=params["direct_window_padding_us"],
    )


def _limits(saved, simulation, params, settings):
    history = saved.get("local_iteration_history", [])
    known = getattr(simulation, "orchestration_optimizer_limits", None)
    initial = history[0] if history else {}
    last = history[-1] if history else {}
    assembly = simulation.assembly_dict
    initial_v = float(
        initial.get(
            "velocity_step_limit",
            params.get("local_velocity_step_fraction", 0.02)
            * assembly["gouge_velocity_1"],
        )
    )
    initial_d = float(
        initial.get(
            "damping_step_limit",
            params.get("local_damping_step_fraction", 0.05)
            * assembly["gouge_damping_1"],
        )
    )
    reuse = settings.get("reuse_last_step_limits", True)
    dc = (
        float(last.get("velocity_step_limit", initial_v))
        if reuse
        else initial_v
    )
    da = (
        float(last.get("damping_step_limit", initial_d))
        if reuse
        else initial_d
    )
    return {
        "dc_max_start": dc,
        "da_max_start": da,
        "dc_threshold": float(
            known["dc_threshold"]
            if known
            else initial_v
            * params.get("local_velocity_step_threshold_fraction", 0.01)
        ),
        "da_threshold": float(
            known["da_threshold"]
            if known
            else initial_d
            * params.get("local_damping_step_threshold_fraction", 0.01)
        ),
    }


def continue_saved_waveform(
    *,
    paired,
    observed_waveform_data,
    waveform_metadata,
    stf_handler,
    params,
    base_assembly,
    infile_path,
    configuration=None,
):
    """Run one new local batch and write a separate global+local
    checkpoint stream.
    """
    settings = params["local_restart"]
    default_pickle = Path(params["outdir_path_l2norm"]) / (
        Path(infile_path).name.split(".")[0] + ".pkl"
    )
    source_pickle = (
        Path(settings.get("pickle_path") or default_pickle)
        .expanduser()
        .resolve()
    )
    # Reading is non-mutating: never repair/truncate the source pickle
    # here.
    rows = load_pickle_stream(source_pickle)
    globals_ = [row for row in rows if "global_best_misfit" in row]
    if len(globals_) != 1:
        raise ValueError(
            "Il pickle deve contenere una sola riga globale e almeno un "
            "risultato locale."
        )
    global_row = globals_[0]
    locals_ = [row for row in rows if "global_best_misfit" not in row]
    rec_n = settings.get("rec_n")
    candidates = (
        locals_
        if rec_n is None
        else [row for row in locals_ if int(row["rec_n"]) == int(rec_n)]
    )
    if not candidates:
        raise ValueError(
            "Nessun modello locale completato per "
            f"rec_n={rec_n} in {source_pickle}."
        )
    saved = candidates[-1]
    state = deepcopy(saved.get("local_continuation_state"))
    if state is None:
        raise ValueError(
            "Questo risultato non contiene local_continuation_state; "
            "servono i profili e il checkpoint del modello."
        )
    saved_mode = state["assembly_dict"].get("wave_type")
    if saved_mode != base_assembly["wave_type"]:
        raise ValueError("Il checkpoint appartiene all'altra polarizzazione.")
    paired_row = _matching_pair(saved, paired)
    observed = np.asarray(observed_waveform_data[trace_index(paired_row)])
    observed_time = np.asarray(waveform_metadata["time_ax_waveform"])
    # The original global result rebuilds the original discretization
    # and clock.
    # This is a single forward initialization, not another global
    # parameter search.
    _, simulation = rebuild_saved_model(
        saved_row=global_row,
        global_row=global_row,
        paired_row=paired_row,
        observed_waveform_data=observed_waveform_data,
        waveform_metadata=waveform_metadata,
        stf_handler=stf_handler,
        params=params,
        base_assembly=base_assembly,
    )
    assembly = restore_local_continuation_state(simulation, state)
    strategy = str(saved.get("local_update_strategy", "joint"))
    requested = params.get("local_update_strategy", strategy)
    if requested != strategy:
        raise ValueError("Local restart requires the saved update strategy")
    scale_mode = "fixed"
    if strategy == "material_search":
        if "restart_runtime" not in state:
            raise ValueError("Material restart requires a complete runtime")
        from lab_uw.inversion.parameters import (
            canonical_policy, require_checkpoint_policy,
            settings as policy_settings,
        )

        policy = require_checkpoint_policy(state, params)
        if not policy or canonical_policy(policy) != canonical_policy(
            policy_settings(params)
        ):
            raise ValueError(
                "Material restart requires the saved optimizer policy; "
                "regenerate incomplete checkpoints."
            )
        bounds = getattr(simulation, "material_velocity_bounds_cm_us", None)
        scale_mode = getattr(simulation, "amplitude_scale_mode", None)
        if bounds is None or scale_mode not in {"profiled", "fixed", "none"}:
            raise ValueError(
                "Material restart requires saved limits and amplitude policy"
            )
        simulation.optimization_policy = policy
        simulation.optimization_resume_state = None
        simulation._restart_material_velocity_bounds = bounds
        scale = simulation.trace_scale
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Saved material scale must be positive")
    elif params.get("local_material_mode") is not None:
        raise ValueError(
            "Explicit DDS local mode requires a material_search checkpoint"
        )
    exact_runtime = restore_checkpoint_runtime(
        simulation, state, observed, observed_time
    )
    if not exact_runtime:
        # The old schema stored the nodal fields but not
        # dt/window/source time.
        # Reconstruct from the original global seed, then check the
        # stored trace.
        axis = np.asarray(state["grid_spatial_axis"])
        dx = float(axis[1] - axis[0])
        if not np.isclose(
            dx, simulation.grid_handler.dx, rtol=1e-9, atol=1e-12
        ):
            raise ValueError(
                "Passo spaziale ricostruito diverso da quello salvato. "
                "Ripristina i parametri della run originale."
            )
        simulation.grid_handler.dx = dx
        simulation.observed_time = observed_time.copy()
        simulation.observed_waveform = observed.copy()
        simulation.misfit_interval = _legacy_window(
            saved,
            global_row,
            rows,
            assembly,
            simulation,
            params,
            settings,
        )
    gamma = float(
        saved.get("spectral_gamma", params.get("local_spectral_gamma", 1.0))
    )
    if not np.isclose(
        gamma, params.get("local_spectral_gamma", gamma), rtol=0, atol=0
    ):
        raise ValueError(
            "Gamma locale diverso da quello salvato: per continuare "
            "imposta lo stesso local_spectral_gamma."
        )
    taper = float(
        state.get("simulation_attributes", {}).get(
            "objective_taper_fraction",
            params.get("local_objective_taper_fraction", 0.0),
        )
    )
    if not np.isclose(
        taper,
        params.get("local_objective_taper_fraction", taper),
        rtol=0,
        atol=0,
    ):
        raise ValueError("Taper diverso dalla run originale.")
    simulation.reference_trace_scale = float(saved["reference_trace_scale"])
    if strategy != "material_search":
        simulation.trace_scale = simulation.reference_trace_scale
    starting_trace = _model_trace(simulation)
    stored_trace = state.get("simulation_attributes", {}).get(
        "synthetic_waveform"
    )
    if stored_trace is not None and not np.allclose(
        starting_trace, stored_trace, rtol=1e-7, atol=1e-9
    ):
        raise ValueError(
            "Il forward ricostruito non riproduce il sintetico salvato. "
            "Ripristina STF, preprocessing e parametri di "
            "discretizzazione della run originale."
        )
    initial_objective = objective.relative_waveform_objective(
        simulation.observed_waveform,
        starting_trace,
        simulation.misfit_interval,
        spectral_gamma=gamma,
        taper_fraction=taper,
    )
    initial_J = float(initial_objective["total"])
    if not np.isclose(initial_J, float(saved["misfit"]), rtol=1e-6, atol=1e-9):
        raise ValueError(
            "Misfit iniziale "
            f"{initial_J:.12g} diverso da quello salvato "
            f"{float(saved['misfit']):.12g}. "
            "Controlla finestra di misfit, STF e impostazioni originali; "
            "nessuna iterazione avviata."
        )
    simulation.synthetic_waveform = starting_trace
    simulation.misfit = initial_J
    record = int(saved["rec_n"])
    additional = settings.get(
        "additional_iterations", DEFAULT_ADDITIONAL_ITERATIONS
    )
    if (
        isinstance(additional, bool)
        or int(additional) != additional
        or int(additional) < 1
    ):
        raise ValueError(
            "additional_iterations deve essere un intero positivo."
        )
    limits = _limits(saved, simulation, params, settings)
    simulation.orchestration_optimizer_limits = deepcopy(limits)
    previous = saved.get("local_iteration_history", [])
    offset = max((int(row["iteration"]) for row in previous), default=0)
    output_root = Path(
        settings.get("output_directory")
        or source_pickle.parent / "local_continuations"
    )
    output = output_root / f"{source_pickle.stem}_rec_n_{int(saved['rec_n'])}"
    batch = 1
    while (output / f"batch_{batch:03d}").exists():
        batch += 1
    output = output / f"batch_{batch:03d}"
    output.mkdir(parents=True)
    if configuration is not None:
        from lab_uw.configuration.experiment import (
            save_effective_configuration,
        )

        save_effective_configuration(output, configuration, params)
    print(
        "Continuazione "
        f"rec_n={saved['rec_n']}: J iniziale verificato={initial_J:.9g}; "
        f"{int(additional)} iterazioni aggiuntive dopo {offset}, "
        f"strategia={strategy}.",
        flush=True,
    )
    simulation.run_local_inversion(
        n_iterations=int(additional),
        **limits,
        dw_max_start=0.0,
        dw_threshold=0.0,
        ds_max_start=0.0,
        ds_threshold=0.0,
        reduce_factor=params.get("reduce_factor", 2),
        misfit_threshold=float(params.get("local_misfit_threshold", 1e-8)),
        normalize_waveform=False,
        amplitude_scale_mode=scale_mode,
        fixed_trace_scale=(
            simulation.trace_scale if scale_mode == "fixed" else None
        ),
        spectral_gamma=gamma,
        objective_taper_fraction=taper,
        update_strategy=strategy,
        enable_plotting=False,
        make_movie=False,
        plot_output_path=output,
        retain_wavefield=False,
        plot_name_prefix=f"rec_n_{record}_additional_{int(additional)}",
    )
    if not simulation.local_inversion_history or not np.isclose(
        float(simulation.local_inversion_history[0]['best_misfit']),
        initial_J,
        rtol=1e-6,
        atol=1e-9,
    ):
        raise RuntimeError(
            'Il solver locale ha ricostruito un modello iniziale diverso '
            'dal checkpoint verificato.'
        )
    history, _ = merge_iteration_history(
        previous, simulation.local_inversion_history
    )
    simulation.local_inversion_history = history
    boundary = previous[-1] if previous else history[0]
    if not np.isclose(
        float(boundary["best_misfit"]), initial_J, rtol=1e-6, atol=1e-9
    ):
        raise RuntimeError("Cronologia del modello iniziale incoerente.")
    if float(simulation.misfit) > initial_J + 1e-10:
        raise RuntimeError("La continuazione ha aumentato il miglior misfit.")
    # Point the new result at the physical full-file waveform index and
    # retain its record id.
    assembly["idx_wave"] = int(paired_row.uw_idx)
    simulation.assembly_dict = assembly
    result = {
        "simulation_handler": simulation,
        "local_spectral_diagnostics": None,
    }
    if params.get("local_spectral_diagnostics_enabled", True):
        result["local_spectral_diagnostics"] = (
            simulation.write_direct_arrival_spectral_diagnostics(
                output_directory=None,
                frequency_min_mhz=params.get("frequency_min", 0.0),
                frequency_max_mhz=params["frequency_cutoff"],
            )
        )
    result_row = build_local_result_row(
        int(saved["rec_n"]), assembly, simulation, result
    )
    result_row["density_profile"] = (
        simulation.velocity_model_handler.density_array.copy()
    )
    result_row["local_restart"] = {
        "source_pickle": str(source_pickle),
        "source_idx_wave": int(saved["idx_wave"]),
        "initial_misfit": initial_J,
        "previous_iterations": offset,
        "requested_additional_iterations": int(additional),
        "exact_runtime_checkpoint": exact_runtime,
    }
    result_row["local_anchor_stride"] = int(
        saved.get("local_anchor_stride", params.get("local_anchor_stride", 3))
    )
    result_row["local_records_per_worker"] = int(
        saved.get(
            "local_records_per_worker",
            params.get("local_records_per_worker", 3),
        )
    )
    destination = output / "continued_results.pkl"
    with destination.open("wb") as stream:
        pickle.dump(
            deepcopy(global_row), stream, protocol=pickle.HIGHEST_PROTOCOL
        )
        pickle.dump(result_row, stream, protocol=pickle.HIGHEST_PROTOCOL)
    from lab_uw.visualization.inversion import plot_dds_record

    plot_dds_record(
        result_row, output,
        comparisons=params.get("plot_waveform_comparisons", True),
        profiles=params.get("plot_material_profiles", True),
        convergence=params.get("plot_local_convergence", True),
    )
    summary = {
        **result_row["local_restart"],
        "rec_n": int(saved["rec_n"]),
        "final_misfit": float(simulation.misfit),
        "total_iterations": max(
            (int(row["iteration"]) for row in history), default=0
        ),
        "checkpoint": str(destination),
        "step_limits": limits,
        "restart_kind": "additional local batch; parameter bounds are "
        "recomputed by the unchanged optimizer",
    }
    (output / "continuation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(
        f"Continuazione salvata: {destination}; J={simulation.misfit:.9g}.",
        flush=True,
    )
    return result_row
