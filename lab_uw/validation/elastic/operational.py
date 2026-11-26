"""Forward-only validation on the DDS acquisition of S 10938."""

from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from lab_uw.configuration.experiment import load_experiment
from lab_uw.execution.selection import (
    build_time_paired_waveform_mech_table, update_assembly_dict_with_mech_data,
)
from lab_uw.modeling.geometry import (
    compute_dds_travel_time, extended_dds_velocity_limits,
    predict_event_windows, with_common_gouge_density,
)
from lab_uw.modeling.grid import Grid1D, SimulationTime
from lab_uw.processing.windows import global_direct_window, local_direct_window
from lab_uw.validation.elastic.benchmark import _resolved_grid
from lab_uw.validation.elastic.convergence import (
    _group, _write_json, _write_table,
)
from lab_uw.validation.elastic.ramps import _ramp_reference, ramp_regions
from lab_uw.workflows.dds import (
    iter_dds_files, load_dds_source, material_search_contract,
    prepare_dds_assembly, read_dds_mechanics, run_dds_forward,
)


def _fingerprint(path):
    path = Path(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest}


def _resolve_record(control, record):
    configuration = load_experiment(control)
    if configuration["wave_type"] != "_s":
        raise ValueError("The operational benchmark expects the S acquisition")
    params = configuration["params"]
    spec = params["source_receiver_config"]
    if params["normalize_waveform"]:
        raise ValueError("Operational control must use fixed trace amplitude")
    if (
        params["embedding_mode"] != "effective_surface"
        or params["boundary_condition"] != "free" or params["absorbing"]
        or params["source_injection"] != "body_force"
        or params["receiver_quantity"] != "velocity"
    ):
        raise ValueError("Reference needs free faces, body force and velocity")
    source = load_dds_source(configuration)
    base = prepare_dds_assembly(configuration)
    mechanics, peaks = read_dds_mechanics(configuration)
    calibration = source.metadata.get("source_calibration")
    for _, path, uw, segment in iter_dds_files(
        configuration, mechanics, peaks,
        steel_only_time=base["steel_only_time_wave"],
        source_calibration=calibration,
    ):
        paired = build_time_paired_waveform_mech_table(
            uw.waveform_data, uw.metadata, segment,
        )
        rows = paired.loc[paired["records_na"] == record]
        if rows.empty:
            continue
        if len(rows) != 1:
            raise ValueError(f"Record {record} has multiple acquisitions")
        row = next(rows.itertuples(index=False))
        update_assembly_dict_with_mech_data(base, row)
        if "uw_time_s" not in paired or not np.isfinite(row.uw_time_s):
            raise ValueError(f"Record {record} lacks a paired UW time")
        source_file = (
            configuration["polarization"].get("calibrated_source_path")
            or configuration["stf_h5_path"]
        )
        provenance = {
            "control": _fingerprint(control),
            "acquisition": _fingerprint(path),
            "mechanics": _fingerprint(
                Path(configuration["mechanical_directory"])
                / configuration["mechanical_file"]
            ),
            "block_metadata": _fingerprint(configuration["blocks_metadata"]),
            "source": _fingerprint(source_file),
            "source_selection": {
                key: configuration["polarization"].get(key)
                for key in ("stf_name", "stf_cycle_index", "stf_truncate_us")
            },
            "source_calibration": calibration,
            "record": record, "uw_idx": int(row.uw_idx),
            "mechanical_time_s": float(row.time_s),
            "acquisition_time_s": float(row.uw_time_s),
            "source_amplitude": float(spec["source_amplitude"]),
            "configured_mechanical_interval_s": params.get(
                "mechanical_selection", {},
            ).get("time_interval_s"),
            "preselection_export_only": params.get(
                "adaptive_noise_preselection", {},
            ).get("export_only"),
        }
        return (
            params, source, base, provenance,
            np.asarray(uw.metadata["time_ax_waveform"], dtype=float),
            np.asarray(uw.waveform_data[row.uw_idx], dtype=float),
        )
    raise ValueError(f"No paired S record {record} in the configured UW files")


def _profile(assembly, model):
    blocks = [assembly[f"{side}_params"] for side in (
        "side1", "central", "side2",
    )]
    width = blocks[0]["h_grooves"]
    if any(block["h_grooves"] != width for block in blocks):
        raise ValueError("This reference expects four equal ramp widths")
    c = model["velocity_cm_us"]
    rho = model["density_g_cm3"]
    profile = {
        "interfaces": "ramps", "ramp_width_cm": width,
        "thicknesses_cm": assembly["sample_dimensions"],
        "densities_g_cm3": [
            blocks[0]["density_g_cm3"], rho, blocks[1]["density_g_cm3"],
            rho, blocks[2]["density_g_cm3"],
        ],
        "cases": {"s": {
            "velocities_cm_us": [
                blocks[0]["velocity_s"], c, blocks[1]["velocity_s"],
                c, blocks[2]["velocity_s"],
            ],
            "damping_cm2_us": [model["damping_cm2_us"]]*2,
        }},
    }
    return ramp_regions(profile, "s")


def _bound_for_divisor(dt_observed, dx, damping, divisor, cfl):
    # Place the stable-step bound strictly inside the ceil bin.
    raw_dt = dt_observed/(divisor-.5)
    squared = (cfl*dx/raw_dt)**2-2*damping/raw_dt
    return float(np.sqrt(squared)) if squared > 0 else 0.


def _profile_difference(regions, arrays):
    x = arrays["fd_x_cm"]
    bounds = np.r_[0., np.cumsum([r.length_cm for r in regions])]
    material = np.zeros((3, len(x)))
    ramp = np.zeros(len(x), dtype=bool)
    for i, region in enumerate(regions):
        mask = (x >= bounds[i]) & (x < bounds[i+1])
        if i == len(regions)-1:
            mask |= x == x[-1]
        fraction = (x[mask]-bounds[i])/region.length_cm
        material[:, mask] = region.sample(fraction)
        if region.left != region.right:
            ramp |= mask
    material[0] **= 2
    fd = np.array([
        arrays["fd_model_velocity_cm_us"]**2,
        arrays["fd_model_density_g_cm3"],
        arrays["fd_model_damping_cm2_us"],
    ])
    output = {}
    for name, ref, sampled in zip(("c2", "density", "nu"), material, fd):
        scale = np.linalg.norm(ref[ramp])
        output[name] = (
            float(np.linalg.norm((sampled-ref)[ramp])/scale)
            if scale > 0 else None
        )
        arrays[f"continuous_{name}_on_fd_nodes"] = ref
    arrays["continuous_ramp_mask_on_fd_nodes"] = ramp
    return output


def _window_reference(reference, saved, index):
    fine, coarse, info = reference
    scale = np.linalg.norm(fine[index])
    rows = deepcopy(info["refinement"])
    for previous, current in zip(rows, rows[1:]):
        a = saved[f"subdivision_{previous['subdivisions_per_ramp']}_velocity"]
        b = saved[f"subdivision_{current['subdivisions_per_ramp']}_velocity"]
        current["relative_l2_from_previous"] = float(
            np.linalg.norm((b-a)[index])/np.linalg.norm(b[index])
        )
    out = dict(info, refinement=rows)
    out.update({
        "relative_l2_spatial_sensitivity": rows[-1][
            "relative_l2_from_previous"
        ],
        "relative_l2_sampling_sensitivity": float(
            np.linalg.norm((fine-coarse)[index])/scale
        ),
        "relative_l2_padding_sensitivity": float(
            np.linalg.norm((fine-saved["short_period_velocity"])[index])/scale
        ),
    })
    summed = sum(out[key] for key in (
        "relative_l2_spatial_sensitivity", "relative_l2_sampling_sensitivity",
        "relative_l2_padding_sensitivity",
    ))
    decreased = rows[-1]["relative_l2_from_previous"] < rows[-2][
        "relative_l2_from_previous"
    ]
    out.update(
        sum_of_sensitivities=summed,
        last_spatial_difference_decreased=decreased,
        reference_sensitivity_target_met=(
            decreased and summed <= out["sensitivity_target"]
        ),
    )
    return fine, coarse, out


def run_operational(config_path, root):
    """Compare forwards on the resolved acquisition."""
    cfg = json.loads(config_path.read_text())
    control = (config_path.parent / cfg["control"]).resolve()
    params, source, base, provenance, time, data = _resolve_record(
        control, cfg["record"],
    )
    model = cfg["gouge"]
    contract = material_search_contract(params)
    if contract["mode"] != "kelvin_voigt_variable_density":
        raise ValueError("Expected the configured variable-density KV search")
    for axis in ("velocity_cm_us", "density_g_cm3", "damping_cm2_us"):
        values = contract["axes"][axis]
        if not min(values) <= model[axis] <= max(values):
            raise ValueError(f"Prescribed gouge {axis} outside search bounds")
    damping = model["damping_cm2_us"]
    assembly = with_common_gouge_density(base, params, model["density_g_cm3"])
    for layer in (1, 2):
        assembly[f"gouge_velocity_{layer}"] = model["velocity_cm_us"]
        assembly[f"gouge_damping_{layer}"] = damping
    regions = _profile(assembly, model)
    windows = {
        "global": global_direct_window(time, base, params,
                                       predict_event_windows),
        "local": local_direct_window(time, assembly, source, params,
                                     compute_dds_travel_time)[0],
    }
    adaptive = params["adaptive_inversion"]
    if adaptive["enabled"] and (
        adaptive["signal_window_source"] == "local"
        or adaptive["signal_window_us"] is not None
    ):
        raise ValueError("An adaptive local mask is required for this control")
    stf_time = np.asarray(source.metadata["time_ax_waveform"])
    common = {
        "time_us": time, "observed_record_waveform": data,
        "stf_time_us": stf_time-stf_time[0], "stf": source.waveform_data,
        "window_indices": windows["global"],
        "global_window_indices": windows["global"],
        "local_window_indices": windows["local"],
    }
    if time[0] != 0. or not np.allclose(np.diff(time), time[1]):
        raise ValueError("Reference requires a uniform UW axis from zero")
    provenance["stf_time_origin_us"] = float(stf_time[0])
    provenance["stf_saved_duration_us"] = float(stf_time[-1]-stf_time[0])
    gain = provenance["source_amplitude"]
    step = cfg["reference_dt_us"]
    reference, saved = _ramp_reference(
        regions, common, gain, step, cfg["reference_subdivisions_per_ramp"],
        cfg["reference_relative_l2_sensitivity_target"],
    )
    root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / "independent_reference.npz", **saved)
    lower, upper = extended_dds_velocity_limits(params, assembly)
    ppw = contract["points_per_wavelength"]
    requests = [ppw*n for n in cfg["spatial_ppw_multipliers"]]
    fmax = params["frequency_cutoff"]
    if (
        len(requests) < 3 or requests[0] != ppw
        or np.any(np.diff(requests) <= 0)
    ):
        raise ValueError("Provide the operational PPW and two finer levels")
    grids = {
        n: Grid1D(lower, fmax, sum(assembly["sample_dimensions"]), n)
        for n in requests
    }
    obs_step = float(time[1]-time[0])
    base_clock = SimulationTime(time, grids[ppw].dx, upper, damping)
    finest_clock = SimulationTime(
        time, grids[requests[-1]].dx, upper, damping,
    )
    native = round(obs_step/base_clock.dt)
    divisor = max(4*native, round(obs_step/finest_clock.dt))

    report_config = {
        "interfaces": "ramps",
        "physics": {k: params[k] for k in (
            "absorbing", "embedding_mode", "boundary_condition",
            "source_injection", "receiver_quantity", "source_receiver_config",
        )},
        "spectral_diagnostic": {
            "band_mhz": [params["frequency_min"], fmax],
            "relative_amplitude_floor": (
                cfg["spectral_relative_amplitude_floor"]
            ),
            "tukey_fraction": cfg["spectral_tukey_fraction"],
        },
    }

    def run(n, count=None):
        clock = base_clock
        velocity_bound = upper
        if count is not None:
            velocity_bound = max(upper, _bound_for_divisor(
                obs_step, grids[n].dx, damping, count, clock.cfl_factor,
            ))
        began = perf_counter()
        sim = run_dds_forward(
            deepcopy(assembly), data, time, source, windows["global"], params,
            velocity_limits=(lower, velocity_bound), maximum_damping=damping,
            points_per_wavelength=n, normalize_waveform=False,
            enable_plotting=False, plot_output_path=None, fixed_trace_scale=1.,
            spectral_gamma=params["global_spectral_gamma"],
            objective_taper_fraction=params["global_objective_taper_fraction"],
        )
        elapsed = perf_counter()-began
        grid, stored = _resolved_grid(sim)
        if count is not None and not np.isclose(grid["dt_us"], obs_step/count):
            raise RuntimeError("DDS did not realize the common time step")
        dt = grid["dt_us"]
        if count is None and dt != base_clock.dt:
            raise RuntimeError("DDS did not realize the operational time step")
        np.testing.assert_array_equal(
            sim.source_handler.stf_waveform, gain*source.waveform_data,
        )
        arrays = {
            **common, **stored, "fd_velocity": sim.synthetic_waveform,
            "fd_source_samples": sim.source_handler.time_function,
        }
        report = {
            **grid, "polarization": "s", "configuration": report_config,
            "assembly": assembly, "layers": [asdict(r) for r in regions],
            "damping_cm2_us": damping, "requested_ppw": n,
            "grid_velocity_limits_cm_us": [lower, velocity_bound],
            "gain": gain, "fd_trace_scale": sim.trace_scale,
            "fd_seconds": elapsed,
            "material_sampling_ramp_only_relative_l2": _profile_difference(
                regions, arrays,
            ),
        }
        return report, arrays

    nominal = run(ppw)
    space = [run(n, divisor) for n in requests]
    temporal = [nominal, run(ppw, 2*native), space[0]]
    groups = []
    for stage, index in windows.items():
        stage_reference = _window_reference(reference, saved, index)
        for name, axis, levels in (
            ("spatial", "dx_cm", space), ("temporal", "dt_us", temporal),
        ):
            group_levels = [
                (report, {**arrays, "window_indices": index})
                for report, arrays in levels
            ]
            groups.append(_group(
                root, f"{stage}-{name}", group_levels, axis=axis,
                reference_dt=step, physical_reference=stage_reference,
                kind="operational_ramp_reference", source_amplitude=gain,
            ))
    summary = {
        "kind": "ramps", "provenance": provenance, "benchmark": cfg,
        "material_search_contract": contract,
        "resolved_forward": report_config,
        "objective_settings": {
            "global_gamma": params["global_spectral_gamma"],
            "global_taper": params["global_objective_taper_fraction"],
            "local_gamma": params["local_spectral_gamma"],
            "local_taper": params["local_objective_taper_fraction"],
            "local_default_amplitude_policy": "profiled",
            "benchmark_amplitude_policy": "fixed",
        },
        "amplitude": "Configured source multiplier; unit FD trace scale",
        "observation": "Instantaneous reference; FD tags post-update at t[n]",
        "physical_regions": [asdict(region) for region in regions],
        "windows": {key: time[idx[[0, -1]]].tolist()
                    for key, idx in windows.items()},
        "nominal_operational_grid": nominal[0],
        "groups": groups,
    }
    _write_json(root / "summary.json", summary)
    _write_table(root / "metrics.csv", groups)
    return summary
