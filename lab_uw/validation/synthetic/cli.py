"""Known-model checks of the production 1D DDS numerical path."""

from __future__ import annotations

import argparse
import csv
from copy import deepcopy
import json
from pathlib import Path
from typing import Any, Mapping

import matplotlib.pyplot as plt
import numpy as np

from lab_uw.inversion.local_setup import prepare_local_material
from lab_uw.inversion.parameters import material_selection
from lab_uw.modeling.modeler import UltrasonicModeler
from lab_uw.processing.spectra import compare_spectral_shapes
from lab_uw.visualization.data import plot_spectral_comparison
from lab_uw.visualization.inversion import (
    _plot_local_misfit_history,
    InversionPlotter,
)
from lab_uw.workflows.dds import run_dds_forward
from lab_uw.validation.synthetic.models import (
    COMMON_PARAMETERS,
    apply_candidate,
    build_dds_assembly,
    cartesian_candidates,
    load_stf,
    refined_axes,
)
from lab_uw.validation.synthetic.metrics import (
    integrated_travel_time_us,
    model_validation_metrics,
    parameter_errors,
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return _jsonable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = deepcopy(dict(base))
    for key, value in override.items():
        # Search axes define the dimensionality of a case.  Inheriting axes
        # that are absent from a child case would silently turn, for example,
        # a two-velocity experiment into a five-parameter inversion.
        if key == "coarse_axes":
            merged[key] = deepcopy(value)
            continue
        if (
            key in merged
            and isinstance(merged[key], Mapping)
            and isinstance(value, Mapping)
        ):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_configuration(path: Path | str) -> tuple[dict[str, Any], Path]:
    path = Path(path).expanduser().resolve()

    def load_one(current: Path, stack: tuple[Path, ...]) -> dict[str, Any]:
        if current in stack:
            raise ValueError("cyclic synthetic-validation configuration inheritance")
        with current.open("r", encoding="utf-8") as stream:
            content = json.load(stream)
        if not isinstance(content, dict):
            raise ValueError("the validation configuration must contain a JSON object")
        parent = content.pop("extends", None)
        if parent is None:
            return content
        parent_path = Path(str(parent)).expanduser()
        if not parent_path.is_absolute():
            parent_path = current.parent / parent_path
        inherited = load_one(parent_path.resolve(), (*stack, current))
        return _deep_merge(inherited, content)

    return load_one(path, ()), path.parent


def _time_axis(configuration: Mapping[str, Any]) -> np.ndarray:
    time = configuration["time"]
    dt = float(time["dt_us"])
    duration = float(time["duration_us"])
    if dt <= 0.0 or duration <= dt:
        raise ValueError("time.dt_us and time.duration_us must be positive")
    return np.arange(0.0, duration + 0.5 * dt, dt, dtype=float)


def _material_velocity_limits(assembly: Mapping[str, Any]) -> tuple[float, float]:
    wave_type = str(assembly["wave_type"])
    velocity_key = "velocity" + wave_type
    values = [
        float(assembly["gouge_velocity_1"]),
        float(assembly["gouge_velocity_2"]),
        float(assembly["side1_params"][velocity_key]),
        float(assembly["central_params"][velocity_key]),
        float(assembly["side2_params"][velocity_key]),
    ]
    return min(values), max(values)


def _forward(
    *,
    configuration,
    assembly,
    stf_handler,
    observed_time,
    observed_waveform,
    misfit_interval,
    points_per_wavelength,
    objective,
):
    physics = configuration["physics"]
    limits = (
        float(physics["minimum_velocity_cm_us"]),
        float(physics["maximum_velocity_cm_us"]),
    )
    cmin, cmax = _material_velocity_limits(assembly)
    maximum_damping = float(physics["maximum_damping_cm2_us"])
    damping = [assembly[f"gouge_damping_{layer}"] for layer in (1, 2)]
    if not np.all(np.isfinite((*limits, maximum_damping))):
        raise ValueError("Forward material limits must be finite")
    if not 0 < limits[0] <= cmin <= cmax <= limits[1]:
        raise ValueError("The velocity limits must enclose the assembly")
    if not 0 <= min(damping) <= max(damping) <= maximum_damping:
        raise ValueError("The damping limit must enclose the assembly")
    params = {
        **physics,
        "frequency_cutoff": float(physics["frequency_cutoff_mhz"]),
    }
    return run_dds_forward(
        deepcopy(assembly), observed_waveform, observed_time, stf_handler,
        misfit_interval, params, velocity_limits=limits,
        maximum_damping=maximum_damping,
        points_per_wavelength=points_per_wavelength,
        normalize_waveform=False, enable_plotting=False,
        plot_output_path=None,
        boundary_impedance=physics.get("boundary_impedance"),
        fixed_trace_scale=_known_gain(configuration),
        spectral_gamma=float(objective["spectral_gamma"]),
        objective_taper_fraction=float(objective["taper_fraction"]),
    )


def _known_gain(configuration):
    amplitudes = configuration["amplitudes"]
    if amplitudes["mode"] != "fixed":
        raise ValueError("Synthetic validation requires a known fixed gain")
    gain = float(amplitudes["gain"])
    source = configuration["physics"]["source_receiver_config"]
    if float(source.get("source_amplitude", 1.0)) != 1.0:
        raise ValueError("Specify gain only in amplitudes.gain")
    return gain


def _window(configuration, name, truth, stf_handler, time):
    spec = configuration["windows"][name]
    if spec["mode"] == "explicit":
        start, end = map(float, spec["interval_us"])
        if not time[0] <= start < end <= time[-1]:
            raise ValueError(f"{name} window must lie on the acquisition axis")
    elif spec["mode"] == "truth_travel_time":
        travel = integrated_travel_time_us(
            truth.grid_handler.spatial_axis,
            truth.velocity_model_handler.velocity_array,
        )
        stf_time = stf_handler.metadata["time_ax_waveform"]
        start = travel - float(spec["pre_padding_us"])
        end = travel + float(stf_time[-1] - stf_time[0])
        end += float(spec["post_padding_us"])
    else:
        raise ValueError(f"Unknown {name} window mode: {spec['mode']}")
    indices = np.flatnonzero((time >= start) & (time <= end))
    if indices.size < 8:
        raise ValueError(f"The {name} validation window is too short")
    return indices


def _generate_observation(
    configuration: Mapping[str, Any],
    stf_handler: Any,
):
    """Generate the truth trace and add seeded noise."""

    observed_time = _time_axis(configuration)
    truth_assembly = build_dds_assembly(configuration, model_section="truth_model")
    complete_interval = np.arange(observed_time.size, dtype=int)
    truth_ppw = int(configuration["numerics"]["truth_points_per_wavelength"])
    inversion_ppw = int(configuration["numerics"]["inversion_points_per_wavelength"])
    if truth_ppw < inversion_ppw:
        raise ValueError(
            "Truth PPW must be at least inversion PPW"
        )
    truth = _forward(
        configuration=configuration,
        assembly=truth_assembly,
        stf_handler=stf_handler,
        observed_time=observed_time,
        observed_waveform=np.zeros_like(observed_time),
        misfit_interval=complete_interval,
        points_per_wavelength=truth_ppw,
        objective=configuration["objective"]["global"],
    )
    clean = np.asarray(truth.synthetic_waveform, dtype=float).copy()
    direct = _window(
        configuration, "global", truth, stf_handler, observed_time,
    )

    noise = configuration.get("noise", {})
    relative_rms = float(noise.get("relative_rms", 0.0))
    if not np.isfinite(relative_rms) or relative_rms < 0.0:
        raise ValueError("noise.relative_rms must be finite and non-negative")
    noise_waveform = np.zeros_like(clean)
    if relative_rms > 0.0:
        rng = np.random.default_rng(int(noise.get("seed", 0)))
        scale = relative_rms * float(np.sqrt(np.mean(clean[direct] ** 2)))
        noise_waveform = rng.normal(0.0, scale, clean.size)
    return observed_time, clean + noise_waveform, noise_waveform, direct, truth


def _evaluate_candidate(
    *,
    candidate: Mapping[str, float],
    base_assembly: Mapping[str, Any],
    configuration: Mapping[str, Any],
    stf_handler: Any,
    observed_time: np.ndarray,
    observed_waveform: np.ndarray,
    misfit_interval: np.ndarray,
) -> tuple[dict[str, Any], UltrasonicModeler]:
    assembly = apply_candidate(base_assembly, candidate)
    simulation = _forward(
        configuration=configuration,
        assembly=assembly,
        stf_handler=stf_handler,
        observed_time=observed_time,
        observed_waveform=observed_waveform,
        misfit_interval=misfit_interval,
        points_per_wavelength=int(
            configuration["numerics"]["inversion_points_per_wavelength"]
        ),
        objective=configuration["objective"]["global"],
    )
    row = {
        **{name: float(value) for name, value in candidate.items()},
        "misfit": float(simulation.misfit),
        **{
            key: float(value)
            for key, value in simulation.objective_components.items()
            if np.isscalar(value)
        },
        "trace_scale": float(simulation.trace_scale),
    }
    return row, simulation


def _run_search_stage(
    *,
    stage: str,
    axes: Mapping[str, Any],
    base_assembly: Mapping[str, Any],
    configuration: Mapping[str, Any],
    stf_handler: Any,
    observed_time: np.ndarray,
    observed_waveform: np.ndarray,
    misfit_interval: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, Any], UltrasonicModeler]:
    candidates = cartesian_candidates(axes)
    rows: list[dict[str, Any]] = []
    best_row: dict[str, Any] | None = None
    best_simulation: UltrasonicModeler | None = None
    print(f"{stage}: {len(candidates)} candidate(s)")
    progress_stride = max(1, len(candidates) // 10)
    for index, candidate in enumerate(candidates, start=1):
        row, simulation = _evaluate_candidate(
            candidate=candidate,
            base_assembly=base_assembly,
            configuration=configuration,
            stf_handler=stf_handler,
            observed_time=observed_time,
            observed_waveform=observed_waveform,
            misfit_interval=misfit_interval,
        )
        rows.append(row)
        if best_row is None or row["misfit"] < best_row["misfit"]:
            best_row, best_simulation = row, simulation
        if index == len(candidates) or index % progress_stride == 0:
            print(f"  {stage}: {index}/{len(candidates)}")
    assert best_row is not None and best_simulation is not None
    return rows, best_row, best_simulation


def _write_search_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _equivalent_model_ranges(
    rows: list[dict[str, Any]],
    parameter_names: list[str],
    *,
    relative_tolerance: float,
    absolute_tolerance: float,
) -> dict[str, Any]:
    best = min(float(row["misfit"]) for row in rows)
    threshold = best * (1.0 + float(relative_tolerance)) + float(absolute_tolerance)
    accepted = {
        tuple(row[name] for name in parameter_names): row for row in rows
        if float(row["misfit"]) <= threshold
    }
    ranges = {
        name: [
            float(min(row[name] for row in accepted.values())),
            float(max(row[name] for row in accepted.values())),
        ]
        for name in parameter_names
    }
    return {
        "best_misfit": best,
        "threshold": threshold,
        "number_of_equivalent_candidates": len(accepted),
        "parameter_ranges": ranges,
    }


def _run_local_inversion(configuration, simulation, misfit_interval):
    settings = configuration["inversion"]["local"]
    objective = configuration["objective"]["local"]
    simulation.misfit_interval = misfit_interval
    policy = prepare_local_material(simulation, settings)
    if not policy["enabled"]:
        raise ValueError("Synthetic local inversion requires material L-BFGS")
    simulation.optimization_policy = policy
    simulation.run_local_inversion(
        n_iterations=int(settings["iterations"]),
        normalize_waveform=False,
        amplitude_scale_mode="fixed",
        fixed_trace_scale=_known_gain(configuration),
        spectral_gamma=float(objective["spectral_gamma"]),
        objective_taper_fraction=float(objective["taper_fraction"]),
        update_strategy="material_search",
        enable_plotting=False,
        retain_wavefield=False,
    )
    recovered_assembly = simulation.assembly_dict
    idx = simulation.velocity_model_handler.idx_dict
    for layer in (1, 2):
        gouge = idx[f"gouge_{layer}"]
        recovered_assembly[f"gouge_velocity_{layer}"] = float(np.mean(
            simulation.velocity_model_handler.velocity_array[gouge]
        ))
        recovered_assembly[f"gouge_density_{layer}"] = float(np.mean(
            simulation.velocity_model_handler.density_array[gouge]
        ))
        recovered_assembly[f"gouge_damping_{layer}"] = float(np.mean(
            simulation.velocity_model_handler.damping_array[gouge]
        ))
    return simulation


def _plot_profiles(path: Path, truth: UltrasonicModeler, recovered: UltrasonicModeler) -> None:
    truth_model = truth.velocity_model_handler
    recovered_model = recovered.velocity_model_handler
    tx = truth.grid_handler.spatial_axis
    rx = recovered.grid_handler.spatial_axis
    values = (
        (truth_model.velocity_array, recovered_model.velocity_array,
         r"Velocity $c$ [cm/$\mu$s]"),
        (truth_model.density_array, recovered_model.density_array,
         r"Density $\rho$ [g/cm$^3$]"),
        (truth_model.damping_array, recovered_model.damping_array,
         r"Damping $\nu$ [cm$^2$/$\mu$s]"),
    )
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True, constrained_layout=True)
    for axis, (truth_values, recovered_values, ylabel) in zip(axes, values):
        axis.plot(tx, truth_values, label="Truth", linewidth=2.0)
        axis.plot(rx, recovered_values, "--", label="Recovered", linewidth=1.6)
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
    axes[0].legend()
    axes[-1].set_xlabel("Position [cm]")
    fig.suptitle("True and recovered DDS material profiles")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_search(path: Path, coarse: list[dict[str, Any]], fine: list[dict[str, Any]]) -> None:
    fig, axis = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    axis.semilogy(
        np.arange(len(coarse)),
        np.maximum([row["misfit"] for row in coarse], 1.0e-16),
        "o-", label="Coarse search", markersize=3,
    )
    offset = len(coarse)
    axis.semilogy(
        offset + np.arange(len(fine)),
        np.maximum([row["misfit"] for row in fine], 1.0e-16),
        "o-", label="Fine search", markersize=3,
    )
    axis.set_xlabel("Candidate evaluation")
    axis.set_ylabel("Relative waveform misfit")
    axis.set_title("Global validation search")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _model_state(simulation, label, arrays):
    grid = simulation.grid_handler
    timing = simulation.sim_time_handler
    model = simulation.velocity_model_handler
    source = simulation.source_handler
    receiver = simulation.receiver_handler
    arrays.update({
        f"{label}_x_cm": grid.spatial_axis.copy(),
        f"{label}_simulation_time_us": timing.simulation_time.copy(),
        f"{label}_velocity_cm_us": model.velocity_array.copy(),
        f"{label}_damping_cm2_us": model.damping_array.copy(),
        f"{label}_density_g_cm3": model.density_array.copy(),
        f"{label}_source_spatial": source.spatial_function.copy(),
        f"{label}_source_time": source.time_function.copy(),
        f"{label}_receiver_spatial": receiver.spatial_function.copy(),
        f"{label}_waveform": simulation.synthetic_waveform.copy(),
    })
    if hasattr(simulation, "material_velocity_bounds_cm_us"):
        lower, upper = simulation.material_velocity_bounds_cm_us
        arrays[f"{label}_velocity_lower_cm_us"] = lower
        arrays[f"{label}_velocity_upper_cm_us"] = upper
    return {
        "assembly": deepcopy(simulation.assembly_dict),
        "dx_cm": grid.dx,
        "dt_us": timing.dt,
        "requested_ppw": grid.ppt,
        "resolved_ppw_at_minimum_velocity": grid.cmin / (grid.fmax * grid.dx),
        "num_x": grid.total_grid_points,
        "num_t": timing.num_t,
        "velocity_limits_cm_us": [grid.cmin, timing.max_velocity],
        "maximum_damping_for_time_grid_cm2_us": timing.max_alpha,
        "regions": model.idx_dict,
        "operators": {
            "embedding_mode": simulation.embedding_mode,
            "boundary_condition": simulation.boundary_condition,
            "boundary_impedance": simulation.boundary_impedance,
            "source_injection": simulation.source_injection,
            "receiver_quantity": simulation.receiver_quantity,
            "source_receiver_config": simulation.source_receiver_config,
        },
        "trace_scale": simulation.trace_scale,
        "objective_components": simulation.objective_components,
        "objective_taper_fraction": simulation.objective_taper_fraction,
    }


def _global_material(configuration, inversion_assembly):
    inversion = configuration["inversion"]
    mode = inversion["material_mode"]
    axes = inversion["coarse_axes"]
    active = {
        target for name in axes
        for target in COMMON_PARAMETERS.get(name, (name,))
    }
    if len(active) != sum(
        len(COMMON_PARAMETERS.get(name, (name,))) for name in axes
    ):
        raise ValueError("Global search axes overlap")
    if mode not in {
        "kelvin_voigt_fixed_density", "kelvin_voigt_variable_density",
    }:
        raise ValueError(f"Unsupported synthetic global material mode: {mode}")
    if mode == "kelvin_voigt_fixed_density" and any(
        name.startswith("gouge_density_") for name in active
    ):
        raise ValueError("Density axes conflict with prescribed density")
    return {
        "mode": mode,
        "active_parameters": list(axes),
        "fixed_parameters": {
            name: value for name, value in inversion_assembly.items()
            if name.startswith(("gouge_velocity_", "gouge_damping_",
                                "gouge_density_", "gouge_thickness_"))
            and name not in active
        },
    }


def _check_migration(configuration):
    if "max_waveform_relative_l2" in configuration.get("acceptance", {}):
        raise ValueError(
            "Rename max_waveform_relative_l2 to "
            "max_waveform_relative_squared_l2; keep the same value"
        )
    local = configuration["inversion"].get("local", {})
    legacy = set(local) & {
        "velocity_step_cm_us", "velocity_threshold_cm_us",
        "damping_step_cm2_us", "damping_threshold_cm2_us",
        "reduce_factor", "misfit_threshold", "spectral_gamma",
        "taper_fraction",
    }
    if legacy or "direct_window" in configuration:
        raise ValueError(
            "Migrate legacy synthetic settings to windows, objective, "
            "amplitudes and inversion.local.local_optimizer "
            "(see validation_development_plan.md)"
        )


def _parameter_acceptance(errors, active_parameters, tolerance):
    absolute = tolerance.get("absolute_parameter_tolerances", {})
    for name, spec in absolute.items():
        if name not in errors or spec["unit"] != errors[name]["unit"]:
            raise ValueError(
                f"Invalid absolute tolerance parameter or unit: {name}"
            )
        limit = float(spec["tolerance"])
        if not np.isfinite(limit) or limit < 0.0:
            raise ValueError(f"Invalid absolute tolerance value: {name}")
    relative_limit = float(
        tolerance.get("max_active_parameter_relative_error", np.inf)
    )
    checks = {}
    for axis in active_parameters:
        for name in COMMON_PARAMETERS.get(axis, (axis,)):
            error = errors[name]
            if error["relative_error"] is not None:
                criterion, limit = "relative", relative_limit
                value, unit = error["relative_error"], "dimensionless"
            else:
                criterion, unit = "absolute", error["unit"]
                value = error["absolute_error"]
                spec = absolute.get(name)
                limit = float(spec["tolerance"]) if spec is not None else None
            if limit is None:
                status = "not_evaluated"
            else:
                status = "pass" if value <= limit else "fail"
            checks[name] = {
                "criterion": criterion, "unit": unit, "tolerance": limit,
                "status": status,
            }
    return checks


def run_validation(
    configuration: Mapping[str, Any],
    *,
    base_directory: Path,
    output_directory: Path | None = None,
    disable_local: bool = False,
    plot: bool = True,
) -> dict[str, Any]:
    """Run one complete known-model validation and write an auditable report."""

    _check_migration(configuration)
    case_name = str(configuration["name"])
    if output_directory is None:
        raw_output = Path(str(configuration.get("output_directory", "synthetic_validation_results")))
        output_directory = raw_output if raw_output.is_absolute() else base_directory / raw_output
        output_directory = output_directory / case_name
    output_directory = Path(output_directory).expanduser().resolve()
    output_directory.mkdir(parents=True, exist_ok=True)

    stf_handler = load_stf(configuration["stf"], base_directory=base_directory)
    time, observed, noise, interval, truth = _generate_observation(
        configuration, stf_handler
    )
    truth_assembly = truth.assembly_dict
    inversion_assembly = build_dds_assembly(
        configuration, model_section="initial_model"
    )
    inversion = configuration["inversion"]
    global_material = _global_material(configuration, inversion_assembly)
    windows = {"global": interval}
    for name in ("local", "diagnostic"):
        windows[name] = _window(configuration, name, truth, stf_handler, time)
    coarse_axes = inversion["coarse_axes"]
    coarse_rows, coarse_best, coarse_simulation = _run_search_stage(
        stage="coarse search",
        axes=coarse_axes,
        base_assembly=inversion_assembly,
        configuration=configuration,
        stf_handler=stf_handler,
        observed_time=time,
        observed_waveform=observed,
        misfit_interval=interval,
    )
    coarse_parameter_best = {name: coarse_best[name] for name in coarse_axes}
    fine_axes = refined_axes(
        coarse_axes,
        coarse_parameter_best,
        points_per_axis=int(inversion.get("fine_points_per_axis", 3)),
        bounds=inversion.get("bounds"),
    )
    fine_base = apply_candidate(inversion_assembly, coarse_parameter_best)
    fine_rows, fine_best, fine_simulation = _run_search_stage(
        stage="fine search",
        axes=fine_axes,
        base_assembly=fine_base,
        configuration=configuration,
        stf_handler=stf_handler,
        observed_time=time,
        observed_waveform=observed,
        misfit_interval=interval,
    )
    seed_stage = "fine"
    seed_row, seed_simulation = fine_best, fine_simulation
    if coarse_best["misfit"] < fine_best["misfit"]:
        seed_stage = "coarse"
        seed_row, seed_simulation = coarse_best, coarse_simulation

    arrays = {
        "time_us": time,
        "observed_waveform": observed,
        "clean_truth_waveform": truth.synthetic_waveform,
        "noise_waveform": noise,
        "direct_interval": interval,
        "stf_time_us": stf_handler.metadata["time_ax_waveform"],
        "stf_waveform": stf_handler.waveform_data,
    }
    models = {
        "truth": _model_state(truth, "truth", arrays),
        "coarse": _model_state(coarse_simulation, "coarse", arrays),
        "seed": _model_state(seed_simulation, "seed", arrays),
    }
    models["truth"].pop("objective_components")
    local_enabled = bool(inversion.get("local", {}).get("enabled", True))
    if local_enabled and not disable_local:
        final_simulation = _run_local_inversion(
            configuration, seed_simulation, windows["local"],
        )
        models["local"] = _model_state(final_simulation, "local", arrays)
    else:
        final_simulation = seed_simulation
    recovered_assembly = final_simulation.assembly_dict
    diagnostic_interval = windows["diagnostic"]

    physics = configuration["physics"]
    metrics = model_validation_metrics(
        truth_simulation=truth,
        recovered_simulation=final_simulation,
        observed_time_us=time,
        observed_waveform=observed,
        misfit_interval=diagnostic_interval,
        frequency_min_mhz=float(physics.get("frequency_min_mhz", 0.0)),
        frequency_max_mhz=float(physics["frequency_cutoff_mhz"]),
    )
    errors = parameter_errors(truth_assembly, recovered_assembly)
    active_parameters = list(coarse_axes)
    equivalent = _equivalent_model_ranges(
        coarse_rows + fine_rows,
        active_parameters,
        relative_tolerance=float(inversion.get("equivalent_relative_tolerance", 0.02)),
        absolute_tolerance=float(inversion.get("equivalent_absolute_tolerance", 1.0e-8)),
    )

    tolerance = configuration.get("acceptance", {})
    parameter_checks = _parameter_acceptance(
        errors, active_parameters, tolerance,
    )
    maximum_parameter_error = max(
        (errors[name]["relative_error"] for name, check
         in parameter_checks.items() if check["criterion"] == "relative"),
        default=None,
    )
    checks = {
        "waveform": metrics["waveform_relative_squared_l2"] <= float(
            tolerance.get("max_waveform_relative_squared_l2", np.inf)
        ),
        "travel_time": abs(metrics["integrated_travel_time_error_us"]) <= float(
            tolerance.get("max_travel_time_error_us", np.inf)
        ),
        "active_parameters": all(
            check["status"] == "pass" for check in parameter_checks.values()
        ),
    }
    require_parameter_recovery = bool(
        tolerance.get("require_active_parameter_recovery", True)
    )
    required_check_names = ["waveform", "travel_time"]
    if require_parameter_recovery:
        required_check_names.append("active_parameters")

    for name, indices in windows.items():
        arrays[f"{name}_interval"] = indices
    np.savez_compressed(
        output_directory / "synthetic_observation.npz",
        **arrays, recovered_waveform=final_simulation.synthetic_waveform,
    )
    _write_search_csv(output_directory / "coarse_search.csv", coarse_rows)
    _write_search_csv(output_directory / "fine_search.csv", fine_rows)
    history = list(getattr(final_simulation, "local_inversion_history", []))
    if plot:
        _plot_search(
            output_directory / "global_search_convergence.png",
            coarse_rows, fine_rows,
        )
        InversionPlotter().plot_simulation_waveform(
            time, final_simulation.synthetic_waveform, observed,
            diagnostic_interval,
            output_directory / "observed_vs_recovered_waveform.png",
        )
        _plot_profiles(
            output_directory / "true_vs_recovered_profiles.png",
            truth, final_simulation,
        )
        spectral = compare_spectral_shapes(
            time[diagnostic_interval], observed[diagnostic_interval],
            time[diagnostic_interval],
            final_simulation.synthetic_waveform[diagnostic_interval],
            frequency_min_mhz=float(physics.get("frequency_min_mhz", 0.0)),
            frequency_max_mhz=float(physics["frequency_cutoff_mhz"]),
        )
        plot_spectral_comparison(
            spectral,
            first_label="Synthetic observation",
            second_label="Recovered model",
            title="Direct-arrival spectral validation",
            output_path=output_directory / "spectral_comparison.png",
            show_distance=True,
        )
        _plot_local_misfit_history(
            history, output_directory / "local_objective_history.png",
            spectral_gamma=final_simulation.spectral_gamma,
        )

    policy = getattr(final_simulation, "optimization_policy", None)
    stf_time = arrays["stf_time_us"]
    resolved = {
        "input": configuration,
        "amplitudes": {
            "mode": "fixed",
            "gain": _known_gain(configuration),
            "application": "receiver trace on the acquisition axis",
        },
        "stf": {
            "samples": len(stf_time),
            "duration_us": stf_time[-1] - stf_time[0],
            "sampling_interval_us": {
                "minimum": np.min(np.diff(stf_time)),
                "maximum": np.max(np.diff(stf_time)),
            },
            "metadata": stf_handler.metadata,
        },
        "windows": {
            name: {
                "mode": configuration["windows"][name]["mode"],
                "interval_us": [time[indices[0]], time[indices[-1]]],
                "indices": indices,
            }
            for name, indices in windows.items()
        },
        "global_material": {**global_material, "fine_axes": fine_axes},
        "local_material": material_selection(policy) if policy else None,
        "local_optimizer": policy,
        "local_stop": getattr(
            final_simulation, "local_stop_diagnostics", None,
        ),
        "local_damping_bounds_cm2_us": [0.0, None] if policy else None,
        "models": models,
    }
    summary = {
        "name": case_name,
        "resolved_configuration": resolved,
        "description": configuration.get("description", ""),
        "passed": bool(all(checks[key] for key in required_check_names)),
        "acceptance_checks": checks,
        "required_acceptance_checks": required_check_names,
        "active_parameter_recovery_required": require_parameter_recovery,
        "truth_points_per_wavelength": int(
            configuration["numerics"]["truth_points_per_wavelength"]
        ),
        "inversion_points_per_wavelength": int(
            configuration["numerics"]["inversion_points_per_wavelength"]
        ),
        "direct_window_us": [float(time[interval[0]]), float(time[interval[-1]])],
        "truth_assembly": truth_assembly,
        "recovered_assembly": recovered_assembly,
        "coarse_best": coarse_best,
        "fine_best": fine_best,
        "global_winner": {"stage": seed_stage, "candidate": seed_row},
        "metrics": metrics,
        "parameter_errors": errors,
        "parameter_acceptance": parameter_checks,
        "maximum_active_parameter_relative_error": maximum_parameter_error,
        "equivalent_model_analysis": equivalent,
        "local_inversion_history": history,
        "output_directory": output_directory,
    }
    with (output_directory / "validation_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(_jsonable(summary), stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(
        f"{case_name}: {'PASS' if summary['passed'] else 'FAIL'}; "
        f"J_fit={final_simulation.misfit:.6g}, "
        "L2_rel_quadratica_diag="
        f"{metrics['waveform_relative_squared_l2']:.6g}, "
        f"Df={metrics['spectral_shape_distance']:.6g}, "
        f"dt={metrics['integrated_travel_time_error_us']:.6g} us"
    )
    print(f"wrote {output_directory / 'validation_summary.json'}")
    return summary


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate the 1D DDS inversion against known synthetic models."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--config", action="append", type=Path,
        help="JSON case configuration; repeat to run several cases.",
    )
    source.add_argument(
        "--suite", type=Path,
        help="JSON file listing case configurations to run in order.",
    )
    parser.add_argument(
        "--output-root", type=Path,
        help="Optional common output root (one subdirectory per case).",
    )
    parser.add_argument(
        "--no-local", action="store_true",
        help="Run only the coarse/fine global search.",
    )
    parser.add_argument("--no-plots", action="store_true",
                        help="Write numerical products only.")
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_argument_parser().parse_args(argv)
    config_paths = arguments.config
    if arguments.suite is not None:
        suite_path = arguments.suite.expanduser().resolve()
        with suite_path.open("r", encoding="utf-8") as stream:
            suite = json.load(stream)
        listed = suite.get("configs") if isinstance(suite, Mapping) else None
        if not isinstance(listed, list) or not listed:
            raise ValueError("a validation suite must contain a non-empty configs list")
        config_paths = []
        for listed_path in listed:
            candidate = Path(str(listed_path)).expanduser()
            if not candidate.is_absolute():
                candidate = suite_path.parent / candidate
            config_paths.append(candidate)
    assert config_paths is not None
    failed = False
    completed_results = []
    for config_path in config_paths:
        configuration, base_directory = load_configuration(config_path)
        output = None
        if arguments.output_root is not None:
            output = arguments.output_root.expanduser().resolve() / str(configuration["name"])
        result = run_validation(
            configuration,
            base_directory=base_directory,
            output_directory=output,
            disable_local=arguments.no_local,
            plot=not arguments.no_plots,
        )
        completed_results.append(result)
        failed = failed or not bool(result["passed"])
    if arguments.suite is not None:
        if arguments.output_root is not None:
            suite_output = arguments.output_root.expanduser().resolve()
        else:
            suite_output = Path(completed_results[0]["output_directory"]).parent
        suite_output.mkdir(parents=True, exist_ok=True)
        suite_summary = {
            "passed": not failed,
            "number_of_cases": len(completed_results),
            "cases": [
                {
                    "name": result["name"],
                    "passed": result["passed"],
                    "required_acceptance_checks": result[
                        "required_acceptance_checks"
                    ],
                    "acceptance_checks": result["acceptance_checks"],
                    "parameter_acceptance": result["parameter_acceptance"],
                    "waveform_relative_squared_l2": result["metrics"][
                        "waveform_relative_squared_l2"
                    ],
                    "spectral_shape_distance": result["metrics"][
                        "spectral_shape_distance"
                    ],
                    "integrated_travel_time_error_us": result["metrics"][
                        "integrated_travel_time_error_us"
                    ],
                    "maximum_active_parameter_relative_error": result[
                        "maximum_active_parameter_relative_error"
                    ],
                    "output_directory": result["output_directory"],
                }
                for result in completed_results
            ],
        }
        suite_path = suite_output / "suite_summary.json"
        with suite_path.open("w", encoding="utf-8") as stream:
            json.dump(
                _jsonable(suite_summary), stream, indent=2, allow_nan=False,
            )
            stream.write("\n")
        print(f"wrote {suite_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
