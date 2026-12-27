"""Persist DDS continuation state and adaptive gate products."""

from __future__ import annotations

import csv
import gzip
import json
import os
import pickle
import tempfile
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict

import numpy as np

from .adaptive_checkpoint import OPERATOR_FIELDS

if TYPE_CHECKING:
    from lab_uw.modeling.modeler import UltrasonicModeler

DEFAULT_ADDITIONAL_ITERATIONS = 200

GATE_CSV_COLUMNS = [
    "reference_rec_n",
    "current_rec_n",
    "reference_time_s",
    "current_time_s",
    "data_reference_misfit",
    "relative_L2_norm",
    "noise_pair_misfit",
    "effective_threshold",
    "gate_status",
    "gate_confirmation_count",
]


def _gate_stem(prefix, decision):
    reference = int(decision["reference_rec_n"])
    current = int(decision["current_rec_n"])
    return f"{prefix}_ref_{reference}_rec_n_{current}_data_change"


def record_gate(
    *,
    time,
    reference,
    current,
    signal_mask,
    noise_mask,
    decision,
    output_directory,
    prefix,
    write_plot=True,
    append_csv=True,
):
    """Persist the actual fixed-reference pair; no shifting or amplitude
    refit.
    """
    time = np.asarray(time, dtype=float)
    a = np.asarray(reference, dtype=float)
    b = np.asarray(current, dtype=float)
    signal_mask = np.asarray(signal_mask, dtype=bool)
    noise_mask = np.asarray(noise_mask, dtype=bool)
    if not (
        a.shape
        == b.shape
        == time.shape
        == signal_mask.shape
        == noise_mask.shape
    ):
        raise ValueError("Adaptive comparison array shapes do not match")
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    d = dict(decision)
    j = float(d["data_reference_misfit"])
    jn = float(d["noise_pair_misfit"])
    threshold = float(d["effective_threshold"])
    d.update(
        relative_L2_norm=float(np.sqrt(max(j, 0))),
        relative_L2_squared=j,
        noise_relative_L2_norm=float(np.sqrt(max(jn, 0))),
        threshold_relative_L2_norm=float(np.sqrt(max(threshold, 0))),
        formula=(
            "J = ||w*(d_current-d_reference)||^2 / ||w*d_reference||^2;"
            " D=sqrt(J)"
        ),
        amplitude_refit=False,
        time_shift=False,
        signal_window_us=[
            float(time[signal_mask][0]),
            float(time[signal_mask][-1]),
        ],
        noise_window_us=[
            float(time[noise_mask][0]),
            float(time[noise_mask][-1]),
        ],
    )
    if append_csv:
        path = output / f"{prefix}_gate_decisions.csv"
        exists = path.exists() and path.stat().st_size > 0
        with path.open("a", newline="") as f:
            w = csv.DictWriter(
                f, fieldnames=GATE_CSV_COLUMNS, extrasaction="ignore"
            )
            if not exists:
                w.writeheader()
            w.writerow(d)
    if not write_plot:
        return d
    stem = _gate_stem(prefix, d)
    (output / f"{stem}.json").write_text(json.dumps(d, indent=2) + "\n")
    from lab_uw.visualization.inspection import plot_adaptive_gate

    plot_adaptive_gate(
        time, a, b, signal_mask, noise_mask, d, output / f"{stem}.png"
    )
    return d


def write_plan_diagnostics(
    manifest, paired_rows, data, time, params, prefix
):
    """Parent-only, repeatable diagnostics: one CSV row for each planned
    pair.
    """
    directory = Path(params["outdir_path_image"]) / "reference_comparisons"
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    s = params["adaptive_inversion"]
    for position, entry in manifest["plan"].items():
        decision = entry["decision"]
        if not decision:
            continue
        ref = entry["reference_position"]
        stem = _gate_stem(prefix, decision)
        plot = (
            (s["plot_gate_updates"] and entry["selected"])
            or s["plot_gate_reused_records"]
            or decision["gate_status"] == "awaiting_confirmation"
        )
        output = record_gate(
            time=time,
            reference=data[int(paired_rows[ref].uw_idx)],
            current=data[int(paired_rows[position].uw_idx)],
            signal_mask=manifest["signal_mask"],
            noise_mask=manifest["noise_mask"],
            decision=decision,
            output_directory=directory,
            prefix=prefix,
            write_plot=bool(
                plot and not (directory / (stem + ".png")).exists()
            ),
            append_csv=False,
        )
        rows.append(output)
    target = directory / f"{prefix}_gate_decisions.csv"
    fd, temporary = tempfile.mkstemp(
        prefix="." + target.name + ".", dir=directory
    )
    try:
        with os.fdopen(fd, "w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=GATE_CSV_COLUMNS, extrasaction="ignore"
            )
            writer.writeheader()
            writer.writerows(rows)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, target)
    finally:
        if Path(temporary).exists():
            Path(temporary).unlink()


def write_checkpoint(path, row):
    """Publish a pickle atomically in its destination directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            pickle.dump(row, stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _gouge_profiles(sim) -> Dict[str, Any]:
    """
    Extract profiles, layer coordinates eta and thickness in cm.
    """
    model = sim.velocity_model_handler
    idx = model.idx_dict

    profiles = {}
    for number in (1, 2):
        layer = f"gouge_{number}"
        nodes = np.asarray(idx[layer], dtype=int)
        damping = getattr(model, "damping_array", None)
        profiles[layer] = {
            "eta": np.linspace(0.0, 1.0, nodes.size),
            "velocity": model.velocity_array[nodes].copy(),
            "damping": None if damping is None else damping[nodes].copy(),
            "npts": int(nodes.size),
            "thickness_cm": float(
                sim.assembly_dict.get(f"gouge_thickness_{number}", np.nan)
            ),
        }
    return profiles


def is_global_result_row(row: Dict[str, Any]) -> bool:
    return "global_best_misfit" in row


def _record_fields(rec_n, assembly):
    return {
        "rec_n": rec_n,
        "idx_wave": int(assembly["idx_wave"]),
        "thickness_column": assembly.get("thickness_column"),
        "measured_thickness_cm": assembly.get("measured_thickness_cm"),
        # Continuation and reports use the historical mechanical time.
        "acquisition_time_s": float(assembly["acquisition_time"]),
        "mechanical_sample_time_s": float(assembly["acquisition_time"]),
        "uw_acquisition_time_s": assembly.get("uw_acquisition_time_s"),
        "normal_stress_MPa": float(assembly["normal_stress"]),
        "shear_stress_MPa": float(assembly["shear_stress"]),
    }


def _material_profiles(model, *, include_density=False):
    profiles = {
        "velocity_profile": model.velocity_array,
        "damping_profile": getattr(model, "damping_array", None),
    }
    if include_density:
        profiles["density_profile"] = getattr(model, "density_array", None)
    return profiles


def build_global_result_row(result_global, assembly_dict, stf_handler, params):
    """Snapshot the winning global result before local execution."""
    sim_g = result_global["simulation_handler"]
    reference_trace_scale = float(sim_g.trace_scale)
    if not np.isfinite(reference_trace_scale) or reference_trace_scale <= 0.0:
        raise RuntimeError(
            "global amplitude calibration did not produce a positive "
            "finite trace scale"
        )
    # Local runs profile their own scale.
    sim_g.reference_trace_scale = reference_trace_scale
    rec_n = int(assembly_dict["rec_n"])
    contrast = result_global.get("velocity_contrast_result")
    thickness = result_global.get("gouge_thickness_result")
    joint = result_global.get("joint_kinematic_result")
    density = result_global.get("density_result")
    impedance = result_global.get("impedance_material_result")
    elastic = result_global.get("elastic_material_result")
    elastic_coarse = None if elastic is None else elastic["coarse"]
    post_impedance_thickness = result_global.get(
        "post_impedance_thickness_result"
    )
    spectral = result_global.get("spectral_diagnostics")
    global_row = {
        **_record_fields(rec_n, assembly_dict),
        "gouge_thickness_1_cm": float(
            result_global["reference_gouge_thickness_1_cm"]
        ),
        "gouge_thickness_2_cm": float(
            result_global["reference_gouge_thickness_2_cm"]
        ),
        "best_gouge_thickness_1_cm": float(
            result_global["best_gouge_thickness_1_cm"]
        ),
        "best_gouge_thickness_2_cm": float(
            result_global["best_gouge_thickness_2_cm"]
        ),

        # GLOBAL SEARCH arrays (as requested)
        "x_axis_cm": sim_g.grid_handler.spatial_axis,
        "gouge_velocity_list": result_global["gouge_velocity_list"],
        "best_gouge_velocity": float(result_global["best_gouge_velocity"]),
        "best_homogeneous_gouge_velocity": (
            None if result_global["best_homogeneous_gouge_velocity"] is None
            else float(result_global["best_homogeneous_gouge_velocity"])
        ),
        "best_gouge_velocity_1": float(
            result_global["best_gouge_velocity_1"]
        ),
        "best_gouge_velocity_2": float(
            result_global["best_gouge_velocity_2"]
        ),
        "gouge_damping_list": result_global["gouge_damping_list"],
        "best_gouge_damping": float(result_global["best_gouge_damping"]),
        "global_objective_list": (
            result_global["global_objective_list"]
            if "global_objective_list" in result_global
            else result_global["complete_misfit_list"]
        ),
        "homogeneous_search": result_global.get("homogeneous_search"),
        "homogeneous_spectral_distance_list": (
            result_global.get("homogeneous_spectral_distance_list")
        ),
        "homogeneous_spectral_diagnostics": (
            result_global["homogeneous_spectral_diagnostics"]
        ),
        "global_spectral_gamma": result_global["global_spectral_gamma"],

        # CONSTANT-TIME c1/c2 CONTRAST SEARCH (None when disabled)
        "velocity_contrast_log_list": (
            None if contrast is None else contrast["log_contrast_list"]
        ),
        "velocity_contrast_ratio_list": (
            None if contrast is None else contrast["velocity_ratio_list"]
        ),
        "velocity_contrast_c1_list": (
            None if contrast is None else contrast["gouge_velocity_1_list"]
        ),
        "velocity_contrast_c2_list": (
            None if contrast is None else contrast["gouge_velocity_2_list"]
        ),
        "velocity_contrast_misfit_list": (
            None if contrast is None else contrast["misfit_list"]
        ),
        "velocity_contrast_stack_time_list_us": (
            None
            if contrast is None
            else contrast["stack_travel_time_list_us"]
        ),
        "velocity_contrast_target_stack_time_us": (
            None
            if contrast is None
            else contrast["target_stack_travel_time_us"]
        ),
        "best_velocity_log_contrast": (
            None if contrast is None else contrast["best_log_contrast"]
        ),

        # CONSTANT-TOTAL-THICKNESS h1/h2 SEARCH (None when disabled)
        "gouge_thickness_offset_mm_list": (
            None
            if thickness is None
            else thickness["thickness_offset_mm_list"]
        ),
        "gouge_thickness_1_cm_list": (
            None
            if thickness is None
            else thickness["gouge_thickness_1_cm_list"]
        ),
        "gouge_thickness_2_cm_list": (
            None
            if thickness is None
            else thickness["gouge_thickness_2_cm_list"]
        ),
        "gouge_thickness_misfit_list": (
            None if thickness is None else thickness["misfit_list"]
        ),
        "gouge_thickness_travel_time_us_list": (
            None
            if thickness is None
            else thickness["gouge_travel_time_us_list"]
        ),
        "gouge_thickness_grid_dx_mm_list": (
            None if thickness is None else thickness["grid_dx_mm_list"]
        ),
        "gouge_1_num_cells_list": (
            None
            if thickness is None
            else thickness["gouge_1_num_cells_list"]
        ),
        "gouge_2_num_cells_list": (
            None
            if thickness is None
            else thickness["gouge_2_num_cells_list"]
        ),
        "best_gouge_thickness_offset_mm": (
            None
            if thickness is None
            else thickness["best_thickness_offset_mm"]
        ),

        # JOINT (c1/c2, h1/h2) SEARCH AT HOMOGENEOUS TRAVEL TIME
        "joint_velocity_log_contrast_axis": (
            None if joint is None else joint["log_contrast_axis"]
        ),
        "joint_thickness_offset_mm_axis": (
            None
            if joint is None
            else joint["thickness_offset_mm_axis"]
        ),
        "joint_kinematic_misfit_grid": (
            None if joint is None else joint["misfit_grid"]
        ),
        "joint_kinematic_c1_list": (
            None if joint is None else joint["gouge_velocity_1_list"]
        ),
        "joint_kinematic_c2_list": (
            None if joint is None else joint["gouge_velocity_2_list"]
        ),
        "joint_kinematic_h1_cm_list": (
            None
            if joint is None
            else joint["gouge_thickness_1_cm_list"]
        ),
        "joint_kinematic_h2_cm_list": (
            None
            if joint is None
            else joint["gouge_thickness_2_cm_list"]
        ),
        "joint_kinematic_stack_time_us_list": (
            None
            if joint is None
            else joint["stack_travel_time_list_us"]
        ),
        "joint_kinematic_target_stack_time_us": (
            None
            if joint is None
            else joint["target_stack_travel_time_us"]
        ),
        "joint_kinematic_best_log_contrast": (
            None if joint is None else joint["best_log_contrast"]
        ),
        "joint_kinematic_best_thickness_offset_mm": (
            None
            if joint is None
            else joint["best_thickness_offset_mm"]
        ),
        "joint_kinematic_best_misfit": (
            None if joint is None else joint["best_misfit"]
        ),

        # COMMON GOUGE DENSITY SEARCH (None when disabled)
        "gouge_density_list_g_cm3": (
            None
            if density is None
            else density["gouge_density_list_g_cm3"]
        ),
        "density_misfit_list": (
            None if density is None else density["misfit_list"]
        ),
        "density_nominal_echo_factor_list": (
            None
            if density is None
            else density["nominal_echo_factor_list"]
        ),
        "best_gouge_density_g_cm3": (
            result_global["best_gouge_density_g_cm3"]
            if "global_material_search" in result_global
            else elastic["elastic_best_gouge_density_g_cm3"]
            if elastic is not None and impedance is None
            else (
                None if density is None
                else density["best_gouge_density_g_cm3"]
            )
        ),
        "density_best_misfit": (
            None if density is None else density["best_misfit"]
        ),

        # ELASTIC c/density SEARCH: damping is exactly zero.
        "elastic_velocity_list": (
            None if elastic is None else elastic_coarse["gouge_velocity_list"]
        ),
        "elastic_damping_list": (
            None if elastic is None else elastic_coarse["gouge_damping_list"]
        ),
        "elastic_density_list_g_cm3": (
            None if elastic is None
            else elastic_coarse["gouge_density_list_g_cm3"]
        ),
        "elastic_shape_misfit_list": (
            None if elastic is None
            else elastic_coarse["waveform_shape_misfit_list"]
        ),
        "elastic_spectral_distance_list": (
            None if elastic is None
            else elastic_coarse["spectral_shape_distance_list"]
        ),
        "elastic_best_gouge_velocity": (
            None if elastic is None else elastic["elastic_best_gouge_velocity"]
        ),
        "elastic_best_gouge_damping": (
            None if elastic is None else elastic["elastic_best_gouge_damping"]
        ),
        "elastic_best_gouge_density_g_cm3": (
            None if elastic is None
            else elastic["elastic_best_gouge_density_g_cm3"]
        ),
        "elastic_best_shape_misfit": (
            None if elastic is None else elastic["best_waveform_shape_misfit"]
        ),
        "elastic_best_spectral_distance": (
            None if elastic is None
            else elastic["best_spectral_shape_distance"]
        ),
        "selected_material_model": result_global["selected_material_model"],
        "absorption_comparison": result_global["absorption_comparison"],

        # JOINT c/damping/density IMPEDANCE SEARCH
        "impedance_velocity_list": (
            None if impedance is None
            else impedance["coarse"]["gouge_velocity_list"]
        ),
        "impedance_damping_list": (
            None if impedance is None
            else impedance["coarse"]["gouge_damping_list"]
        ),
        "impedance_density_list_g_cm3": (
            None if impedance is None
            else impedance["coarse"]["gouge_density_list_g_cm3"]
        ),
        "impedance_shape_misfit_list": (
            None if impedance is None
            else impedance["coarse"]["waveform_shape_misfit_list"]
        ),
        "impedance_spectral_distance_list": (
            None if impedance is None
            else impedance["coarse"]["spectral_shape_distance_list"]
        ),
        "impedance_best_gouge_velocity": (
            None if impedance is None
            else impedance["impedance_best_gouge_velocity"]
        ),
        "impedance_best_gouge_damping": (
            None if impedance is None
            else impedance["impedance_best_gouge_damping"]
        ),
        "impedance_best_gouge_density_g_cm3": (
            None if impedance is None
            else impedance["impedance_best_gouge_density_g_cm3"]
        ),
        "impedance_best_shape_misfit": (
            None if impedance is None
            else impedance["best_waveform_shape_misfit"]
        ),
        "impedance_best_spectral_distance": (
            None if impedance is None
            else impedance["best_spectral_shape_distance"]
        ),

        # FIXED-TOTAL-THICKNESS SEARCH AFTER IMPEDANCE MATERIAL FIT
        "post_impedance_thickness_offset_mm_list": (
            None if post_impedance_thickness is None
            else post_impedance_thickness["thickness_offset_mm_list"]
        ),
        "post_impedance_thickness_h1_cm_list": (
            None if post_impedance_thickness is None
            else post_impedance_thickness["gouge_thickness_1_cm_list"]
        ),
        "post_impedance_thickness_h2_cm_list": (
            None if post_impedance_thickness is None
            else post_impedance_thickness["gouge_thickness_2_cm_list"]
        ),
        "post_impedance_thickness_shape_misfit_list": (
            None if post_impedance_thickness is None
            else post_impedance_thickness["misfit_list"]
        ),
        "post_impedance_thickness_spectral_distance_list": (
            None if post_impedance_thickness is None
            else post_impedance_thickness[
                "spectral_shape_distance_list"
            ]
        ),
        "post_impedance_thickness_equivalent_best_offsets_mm": (
            None if post_impedance_thickness is None
            else post_impedance_thickness[
                "equivalent_best_thickness_offsets_mm"
            ]
        ),
        "post_impedance_best_thickness_offset_mm": (
            None if post_impedance_thickness is None
            else post_impedance_thickness["best_thickness_offset_mm"]
        ),
        "post_impedance_thickness_best_shape_misfit": (
            None if post_impedance_thickness is None
            else post_impedance_thickness["best_misfit"]
        ),
        "post_impedance_thickness_best_spectral_distance": (
            None if post_impedance_thickness is None
            else post_impedance_thickness[
                "best_spectral_shape_distance"
            ]
        ),
        "spectral_shape_distance": (
            None
            if spectral is None
            else spectral["recorded_vs_simulated_distance"]
        ),
        "stf_recorded_spectral_shape_distance": (
            None
            if spectral is None
            else spectral["stf_vs_recorded_distance"]
        ),
        "spectral_frequency_min_mhz": (
            None if spectral is None else spectral["frequency_min_mhz"]
        ),
        "spectral_frequency_max_mhz": (
            None if spectral is None else spectral["frequency_max_mhz"]
        ),

        # Best misfit from the FINAL forward run of global search
        "global_best_misfit": float(sim_g.misfit),
        "homogeneous_best_misfit": (
            None if result_global["homogeneous_best_misfit"] is None
            else float(result_global["homogeneous_best_misfit"])
        ),
        "reference_trace_scale": reference_trace_scale,

        # Profiles at the global-search best model (useful baseline)
        **_material_profiles(
            sim_g.velocity_model_handler, include_density=True,
        ),
    }
    bank_metadata = result_global.get("teeth_bank_metadata")
    if bank_metadata is not None:
        global_row["teeth_bank_metadata"] = bank_metadata
        global_row["teeth_bank_material_index_list"] = (
            elastic_coarse["material_index_list"]
        )
        global_row["teeth_bank_poisson_list"] = elastic_coarse["poisson_list"]
        global_row["teeth_bank_cp_m_s_list"] = elastic_coarse["cp_m_s_list"]
        global_row["teeth_bank_cs_m_s_list"] = elastic_coarse["cs_m_s_list"]
        global_row["diagnostic_profiles_only"] = True
    continuous_metadata = result_global.get("teeth_continuous_metadata")
    if continuous_metadata is not None:
        global_row["teeth_continuous_metadata"] = continuous_metadata
        global_row["teeth_candidate_index_list"] = (
            elastic_coarse["material_index_list"]
        )
        global_row["teeth_continuous_poisson_list"] = (
            elastic_coarse["poisson_list"]
        )
    if "global_material_search" in result_global:
        global_row["global_material_search"] = result_global[
            "global_material_search"
        ]
        if params.get("local_material_mode") is not None:
            from lab_uw.inversion.parameters import (
                material_selection, settings,
            )

            global_row["local_material_selection"] = material_selection(
                settings(params)
            )
        if (
            params.get("run_local_inversion", True)
            and not params.get("adaptive_inversion", {}).get("enabled")
        ):
            from lab_uw.processing.windows import local_objective_settings

            global_row["ordinary_local_objective"] = local_objective_settings(
                stf_handler, params
            )
    global_row = deepcopy(global_row)
    global_row["global_continuation_state"] = (
        None if result_global.get("teeth_bank_metadata") is not None
        else capture_local_continuation_state(assembly_dict, sim_g)
    )
    global_row["local_anchor_stride"] = int(
        params.get("local_anchor_stride", 10)
    )
    global_row["local_records_per_worker"] = int(
        params.get("local_records_per_worker", 3)
    )

    from lab_uw.data_io.calibrated_source import annotate_source
    annotate_source(global_row, stf_handler)
    return global_row


def _annotate_reuse(row, simulation):
    """Keep missing model scores separate from evaluated gate diagnostics."""
    diagnostics = getattr(simulation, "model_reuse_diagnostics", None)
    row["forward_evaluated"] = diagnostics is None
    row["model_misfit_evaluated"] = diagnostics is None
    if diagnostics is not None:
        row["model_reuse_diagnostics"] = deepcopy(diagnostics)
    return row


def _local_spectra(local_spectral):
    values = local_spectral or {}
    return {
        "local_spectral_shape_distance": values.get("recorded_vs_simulated_distance"),
        "local_stf_recorded_spectral_shape_distance": values.get(
            "stf_vs_recorded_distance"
        ),
        "local_spectral_frequency_min_mhz": values.get("frequency_min_mhz"),
        "local_spectral_frequency_max_mhz": values.get("frequency_max_mhz"),
    }


def build_local_result_row(
    rec_n: int,
    assembly_dict: Dict[str, Any],
    simulation: UltrasonicModeler,
    result_local: Dict[str, Any],
) -> Dict[str, Any]:
    """Build the serialisable payload saved for one local inversion."""

    gouge_payload = _gouge_profiles(simulation)
    objective = getattr(simulation, "objective_components", {})
    local_spectral = result_local.get("local_spectral_diagnostics")

    result_row = {
        **_record_fields(rec_n, assembly_dict),
        "ec_disp_mm": float(assembly_dict["ec_disp_mm"]),
        "gouge_thickness_1_cm": float(assembly_dict["gouge_thickness_1"]),
        "gouge_thickness_2_cm": float(assembly_dict["gouge_thickness_2"]),
        "x_axis_cm": simulation.grid_handler.spatial_axis.copy(),
        "misfit": float(simulation.misfit),
        "relative_l2_misfit": objective.get("relative_l2"),
        "amplitude_misfit": objective.get("amplitude_misfit"),
        "spectral_shape_misfit": objective.get("spectral_shape_misfit"),
        "phase_misfit": objective.get("phase_misfit"),
        "synthetic_to_recorded_amplitude_ratio": objective.get("amplitude_ratio"),
        "waveform_correlation": objective.get("correlation"),
        "spectral_gamma": objective.get("spectral_gamma"),
        "local_update_strategy": getattr(
            simulation,
            "local_update_strategy",
            "material_search",
        ),
        "local_iteration_history": deepcopy(
            list(getattr(simulation, "local_inversion_history", []))
        ),
        "reference_trace_scale": float(simulation.reference_trace_scale),
        **_local_spectra(local_spectral),
        "observation_gain": getattr(simulation, "observation_gain", None),
        "avg_gouge_velocity": float(
            getattr(simulation, "average_gouge_velocity", np.nan)
        ),
        "avg_gouge_damping": float(
            getattr(simulation, "average_gouge_damping", np.nan)
        ),
        **deepcopy(
            _material_profiles(
                simulation.velocity_model_handler,
                include_density=True,
            )
        ),
        "gouge_1_eta": gouge_payload["gouge_1"]["eta"],
        "gouge_1_velocity": gouge_payload["gouge_1"]["velocity"],
        "gouge_1_damping": gouge_payload["gouge_1"]["damping"],
        "gouge_1_thickness_cm": gouge_payload["gouge_1"]["thickness_cm"],
        "gouge_2_eta": gouge_payload["gouge_2"]["eta"],
        "gouge_2_velocity": gouge_payload["gouge_2"]["velocity"],
        "gouge_2_damping": gouge_payload["gouge_2"]["damping"],
        "gouge_2_thickness_cm": gouge_payload["gouge_2"]["thickness_cm"],
    }
    # From this version onward every completed record is also a restart
    # checkpoint.  The state deliberately excludes the full space-time
    # wavefield, so its size is O(nx + nt), not O(nx * nt).
    result_row["local_continuation_state"] = capture_local_continuation_state(
        assembly_dict, simulation
    )
    result_row["local_stopping"] = deepcopy(
        getattr(simulation, "local_stop_diagnostics", None)
    )
    # KINEMATIC_VELOCITY_LABEL_V1
    from lab_uw.inversion.kinematics import result_fields
    result_row.update(result_fields(simulation))
    # LOCAL_MATERIAL_COORDINATES_V1_RESULT
    from lab_uw.inversion.parameters import annotate_result
    annotate_result(result_row, simulation)
    from lab_uw.data_io.calibrated_source import annotate_identity
    annotate_identity(result_row, getattr(simulation, "source_calibration", None))
    _annotate_reuse(result_row, simulation)
    return result_row


def build_checkpoint_row(assembly, simulation, result):
    row = build_local_result_row(
        int(assembly["rec_n"]), assembly, simulation, result,
    )
    row["adaptive_initial_consistency"] = deepcopy(
        getattr(simulation, "adaptive_initial_consistency", None)
    )
    row["local_anchor_stride"] = row["local_records_per_worker"] = 1
    return row


@contextmanager
def open_pickle_stream(path):
    """Open a plain or gzip result stream by file signature."""
    with Path(path).open("rb") as stream:
        if stream.peek(2).startswith(b"\x1f\x8b"):
            with gzip.GzipFile(fileobj=stream) as compressed:
                yield compressed
        else:
            yield stream


def iter_pickle_objects(stream, *, stop_offset=None):
    """Read objects up to a raw stream boundary or to regular EOF."""
    while (
        stream.tell() < stop_offset
        if stop_offset is not None else stream.peek(1)
    ):
        item = pickle.load(stream)
        if stop_offset is not None and stream.tell() > stop_offset:
            raise pickle.UnpicklingError("object crosses the read boundary")
        yield item


def iter_result_rows(path):
    """Read a raw DDS stream without treating a decode error as EOF."""
    path = Path(path)
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        offset = 0
        try:
            for row in iter_pickle_objects(stream, stop_offset=size):
                if not isinstance(row, dict):
                    raise TypeError(
                        f"pickle row at byte {offset} is not a dictionary"
                    )
                offset = stream.tell()
                yield row
        except (EOFError, pickle.UnpicklingError) as error:
            raise RuntimeError(
                f"Cannot decode pickle object at byte {offset} in {path}: "
                f"{error}. Restart stopped. The stream has no trusted "
                "boundary for automatic repair. Use a verified checkpoint."
            ) from error


def load_pickle_stream(pkl_path: Path, *, fields=None) -> list[dict]:
    """Read result rows with an optional field projection."""
    path = Path(pkl_path)
    if not path.exists():
        return []
    rows = iter_result_rows(path)
    if fields is None:
        return list(rows)
    return [{key: row[key] for key in fields if key in row} for row in rows]


def enrich_local_checkpoint(state, simulation):
    """Save schema 1 runtime fields without transient adaptation state."""
    grid = vars(simulation.grid_handler)
    runtime = {
        "schema": 1,
        "grid": {k: deepcopy(grid[k]) for k in grid if not k.startswith("_")},
        "simulation_time": deepcopy(vars(simulation.sim_time_handler)),
        "source_time_function": simulation.source.time_function.copy(),
        "simulation": {},
    }
    for name in (
        "observed_time",
        "observed_waveform",
        "misfit_interval",
        "normalization_interval",
        "embedding_mode",
        "boundary_condition",
        "boundary_impedance",
        "frequency_cutoff",
        "absorbing",
        "maximum_damping",
        "geometry_type",
        "wave_type",
        "sample_dimensions",
        "orchestration_optimizer_limits",
    ):
        if hasattr(simulation, name):
            runtime["simulation"][name] = deepcopy(getattr(simulation, name))
    for key, (role, field) in OPERATOR_FIELDS.items():
        operator = getattr(simulation, role, None)
        if hasattr(operator, field):
            runtime["simulation"][key] = deepcopy(getattr(operator, field))
    state["restart_runtime"] = runtime
    return state


def merge_iteration_history(previous, current):
    old = deepcopy(previous)
    new = deepcopy(current)
    offset = max((int(row["iteration"]) for row in old), default=0)
    if not old:
        return new, offset
    for row in new:
        if int(row["iteration"]) == 0:
            continue
        row["iteration"] = offset + int(row["iteration"])
        old.append(row)
    return old, offset


def restore_checkpoint_runtime(simulation, state, observed, observed_time):
    from lab_uw.data_io.adaptive_checkpoint import require_checkpoint_observations

    runtime = state.get("restart_runtime")
    if runtime is None:
        return False
    require_checkpoint_observations(runtime, observed, observed_time)
    apply_checkpoint_runtime(simulation, runtime)
    return True


def apply_checkpoint_runtime(
    simulation, runtime, *, observed_waveform=None, seed_grid=None
):
    """Copy the saved grid, clock and source into the active model."""
    grid = simulation.grid_handler if runtime["grid"] else None
    old_length = getattr(grid, "grid_len", None)
    for name, value in runtime["grid"].items():
        setattr(simulation.grid_handler, name, deepcopy(value))
    for name, value in runtime["simulation_time"].items():
        key = "maximum_nu" if name == "max_alpha" else name
        setattr(simulation.sim_time_handler, key, deepcopy(value))
    for name, value in runtime["simulation"].items():
        if name in OPERATOR_FIELDS:
            role, field = OPERATOR_FIELDS[name]
            setattr(getattr(simulation, role), field, deepcopy(value))
        elif name != "observed_waveform" or observed_waveform is None:
            setattr(simulation, name, deepcopy(value))
    if grid is not None and getattr(simulation, "medium", None) is not None:
        simulation.medium = simulation.medium.with_gouge_thicknesses(
            *simulation.sample_dimensions[1::2]
        )
        grid._bind_runtime_partition(simulation.medium, seed_grid)
        rx = simulation.receiver
        rx.position = grid.length_cm - (old_length - rx.position)
    if observed_waveform is not None:
        simulation.observed_waveform = np.asarray(observed_waveform).copy()
    simulation.source.time_function = runtime["source_time_function"].copy()


def capture_local_continuation_state(
    assembly_dict: Dict[str, Any],
    simulation: UltrasonicModeler,
) -> Dict[str, Any]:
    """Capture accepted profiles and instrument metadata without transient fields."""
    simulation_attributes = {}
    for attribute_name in (
        "synthetic_waveform",
        "model_reuse_diagnostics",
        "trace_scale",
        "observation_gain",
        "reference_trace_scale",
        "source_calibration",
        "misfit",
        "average_gouge_velocity",
        "average_gouge_damping",
        "objective_components",
        "local_update_strategy",
        "local_inversion_history",
        "amplitude_scale_mode",
        "local_material_parameterization",
        "global_material_search",
        "optimization_policy",
        "optimization_noise_level",
        "material_velocity_bounds_cm_us",
        "local_density_inverted",
        "local_density_bounds_g_cm3",
        "spectral_gamma",
        "objective_taper_fraction",
        'kinematic_velocity_m_s',
        'kinematic_arrival_us',
        'kinematic_diagnostics',
        '_kinematic_reference',
        '_kinematic_cache',
    ):
        if hasattr(simulation, attribute_name):
            simulation_attributes[attribute_name] = deepcopy(
                getattr(simulation, attribute_name)
            )

    velocity_handler = simulation.velocity_model_handler
    return enrich_local_checkpoint(
        {
            "assembly_dict": deepcopy(assembly_dict),
            "grid_spatial_axis": simulation.grid_handler.spatial_axis.copy(),
            "grid_total_grid_points": int(simulation.grid_handler.total_grid_points),
            "velocity_array": velocity_handler.velocity_array.copy(),
            "damping_array": velocity_handler.damping_array.copy(),
            "density_array": velocity_handler.density_array.copy(),
            "velocity_x": velocity_handler.x.copy(),
            "idx_dict": deepcopy(velocity_handler.idx_dict),
            "source_spatial_function": (simulation.source.spatial_function.copy()),
            "receiver_spatial_function": (simulation.receiver.spatial_function.copy()),
            "simulation_attributes": simulation_attributes,
        },
        simulation,
    )


def restore_local_continuation_state(
    simulation: UltrasonicModeler,
    continuation_state: Dict[str, Any],
    *,
    source_checked: bool = False,
) -> Dict[str, Any]:
    """Restore a lane state, checking its source unless preflight did so."""
    if not source_checked:
        from lab_uw.data_io.calibrated_source import require_checkpoint_source

        require_checkpoint_source(
            continuation_state, getattr(simulation, "source_calibration", None)
        )

    simulation.grid_handler.spatial_axis = continuation_state[
        "grid_spatial_axis"
    ].copy()
    grid = simulation.grid_handler
    grid.total_grid_points = int(continuation_state["grid_total_grid_points"])

    velocity_handler = simulation.velocity_model_handler
    velocity_handler.velocity_array = continuation_state[
        "velocity_array"
    ].copy()
    velocity_handler.damping_array = continuation_state["damping_array"].copy()
    velocity_handler.density_array = continuation_state["density_array"].copy()
    if not np.array_equal(velocity_handler.x, continuation_state["velocity_x"]):
        raise ValueError("Saved material and grid coordinates differ")
    simulation.grid_handler.idx_dict = deepcopy(continuation_state["idx_dict"])

    simulation.source.spatial_function = continuation_state[
        "source_spatial_function"
    ].copy()
    simulation.receiver.spatial_function = continuation_state[
        "receiver_spatial_function"
    ].copy()
    simulation.wavefield_forward = None

    attributes = continuation_state["simulation_attributes"]
    for attribute_name, value in attributes.items():
        if attribute_name != "source_calibration":
            setattr(simulation, attribute_name, deepcopy(value))

    assembly_dict = deepcopy(continuation_state["assembly_dict"])
    simulation.assembly_dict = assembly_dict
    return assembly_dict
