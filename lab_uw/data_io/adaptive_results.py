"""Persist DDS continuation state and adaptive gate products."""

from __future__ import annotations
import csv
from contextlib import contextmanager
import gzip
import json
import os
import pickle
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, TYPE_CHECKING
import numpy as np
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
    from lab_uw.visualization.data import plot_adaptive_gate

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

    def _layer_payload(layer_key, thickness_cm_key):
        gidx = np.asarray(idx[layer_key], dtype=int)

        v = model.velocity_array[gidx].copy()

        d = None
        if getattr(model, "damping_array", None) is not None:
            d = model.damping_array[gidx].copy()

        # normalized coordinate along the layer (0..1)
        eta = np.linspace(0.0, 1.0, gidx.size, dtype=float)

        thickness_cm = float(sim.assembly_dict.get(thickness_cm_key, np.nan))

        return {
            "eta": eta,
            "velocity": v,
            "damping": d,
            "npts": int(gidx.size),
            "thickness_cm": thickness_cm,
        }

    return {
        "gouge_1": _layer_payload("gouge_1", "gouge_thickness_1"),
        "gouge_2": _layer_payload("gouge_2", "gouge_thickness_2"),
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
        "rec_n": rec_n,
        "idx_wave": int(assembly_dict["idx_wave"]),
        "acquisition_time_s": float(assembly_dict["acquisition_time"]),
        "normal_stress_MPa": float(assembly_dict["normal_stress"]),
        "shear_stress_MPa": float(assembly_dict["shear_stress"]),
        "ec_disp_mm": float(assembly_dict["ec_disp_mm"]),
        "gouge_thickness_1_cm": float(assembly_dict["gouge_thickness_1"]),
        "gouge_thickness_2_cm": float(assembly_dict["gouge_thickness_2"]),
        "x_axis_cm": simulation.grid_handler.spatial_axis.copy(),
        "misfit": float(simulation.misfit),
        "relative_l2_misfit": objective.get("relative_l2"),
        "amplitude_misfit": objective.get("amplitude_misfit"),
        "spectral_shape_misfit": objective.get("spectral_shape_misfit"),
        "phase_misfit": objective.get("phase_misfit"),
        "synthetic_to_recorded_amplitude_ratio": objective.get(
            "amplitude_ratio"
        ),
        "waveform_correlation": objective.get("correlation"),
        "spectral_gamma": objective.get("spectral_gamma"),
        "local_update_strategy": getattr(
            simulation, "local_update_strategy", "material_search",
        ),
        "local_iteration_history": deepcopy(
            list(getattr(simulation, "local_inversion_history", []))
        ),
        "reference_trace_scale": float(simulation.reference_trace_scale),
        "local_spectral_shape_distance": (
            None
            if local_spectral is None
            else local_spectral["recorded_vs_simulated_distance"]
        ),
        "local_stf_recorded_spectral_shape_distance": (
            None
            if local_spectral is None
            else local_spectral["stf_vs_recorded_distance"]
        ),
        "local_spectral_frequency_min_mhz": (
            None
            if local_spectral is None
            else local_spectral["frequency_min_mhz"]
        ),
        "local_spectral_frequency_max_mhz": (
            None
            if local_spectral is None
            else local_spectral["frequency_max_mhz"]
        ),
        "avg_gouge_velocity": float(
            getattr(simulation, "average_gouge_velocity", np.nan)
        ),
        "avg_gouge_damping": float(
            getattr(simulation, "average_gouge_damping", np.nan)
        ),
        "velocity_profile": (
            simulation.velocity_model_handler.velocity_array.copy()
        ),
        "damping_profile": (
            simulation.velocity_model_handler.damping_array.copy()
            if hasattr(simulation.velocity_model_handler, "damping_array")
            else None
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
    result_row["local_continuation_state"] = (
        capture_local_continuation_state(assembly_dict, simulation)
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
    from lab_uw.data_io.calibrated_source import annotate_source
    annotate_source(result_row, getattr(simulation, "stf_handler", None))
    from lab_uw.execution.reuse import annotate_result as annotate_reuse
    annotate_reuse(result_row, simulation)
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
    """Add O(nx+nt) runtime data; the existing continuation fields are
    unchanged.
    """
    runtime = {
        "schema": 1,
        "grid": deepcopy(vars(simulation.grid_handler)),
        "simulation_time": deepcopy(vars(simulation.sim_time_handler)),
        "source_time_function": simulation.source_handler.time_function.copy(),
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
        "source_injection",
        "receiver_quantity",
        "frequency_cutoff",
        "absorbing",
        "maximum_damping",
        "source_amplitude",
        "source_receiver_config",
        "geometry_type",
        "wave_type",
        "sample_dimensions",
        "orchestration_optimizer_limits",
    ):
        if hasattr(simulation, name):
            runtime["simulation"][name] = deepcopy(getattr(simulation, name))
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
    runtime = state.get("restart_runtime")
    if runtime is None:
        return False
    saved = runtime["simulation"]
    if not np.array_equal(
        observed_time, saved["observed_time"]
    ) or not np.array_equal(observed, saved["observed_waveform"]):
        raise ValueError(
            "Dato o preprocessing diversi da quelli del checkpoint: non "
            "è la stessa inversione."
        )
    apply_checkpoint_runtime(simulation, runtime)
    return True


def apply_checkpoint_runtime(simulation, runtime, *, observed_waveform=None):
    """Copy the saved grid, clock and source into the active model."""
    for name, value in runtime["grid"].items():
        setattr(simulation.grid_handler, name, deepcopy(value))
    for name, value in runtime["simulation_time"].items():
        setattr(simulation.sim_time_handler, name, deepcopy(value))
    for name, value in runtime["simulation"].items():
        if name != "observed_waveform" or observed_waveform is None:
            setattr(simulation, name, deepcopy(value))
    if observed_waveform is not None:
        simulation.observed_waveform = np.asarray(observed_waveform).copy()
    simulation.source_handler.time_function = runtime[
        "source_time_function"
    ].copy()


def capture_local_continuation_state(
    assembly_dict: Dict[str, Any],
    simulation: UltrasonicModeler,
) -> Dict[str, Any]:
    """Return the compact state required to continue a local inversion
    lane.

    The complete ``UltrasonicModeler`` is intentionally not sent through
    a
    multiprocessing queue: it may retain large transient allocations.
    The
    next process starts from the common seed and receives only the
    accepted
    material/grid state and the scalar inversion metadata.
    """

    simulation_attributes = {}
    for attribute_name in (
        "synthetic_waveform",
        "model_reuse_diagnostics",
        "trace_scale",
        "reference_trace_scale",
        "source_calibration",
        "misfit",
        "average_gouge_velocity",
        "average_gouge_damping",
        "objective_components",
        "local_update_strategy",
        "local_inversion_history",
        "amplitude_scale_mode",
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
            "grid_total_grid_points": int(
                simulation.grid_handler.total_grid_points
            ),
            "velocity_array": velocity_handler.velocity_array.copy(),
            "damping_array": velocity_handler.damping_array.copy(),
            "density_array": velocity_handler.density_array.copy(),
            "velocity_x": velocity_handler.x.copy(),
            "idx_dict": deepcopy(velocity_handler.idx_dict),
            "source_spatial_function": (
                simulation.source_handler.spatial_function.copy()
            ),
            "receiver_spatial_function": (
                simulation.receiver_handler.spatial_function.copy()
            ),
            "simulation_attributes": simulation_attributes,
        },
        simulation,
    )


def restore_local_continuation_state(
    simulation: UltrasonicModeler,
    continuation_state: Dict[str, Any],
) -> Dict[str, Any]:
    """Restore a compact lane checkpoint into a fresh worker-local
    model.
    """

    from lab_uw.data_io.calibrated_source import require_checkpoint_source

    require_checkpoint_source(simulation, continuation_state)

    simulation.grid_handler.spatial_axis = continuation_state[
        "grid_spatial_axis"
    ].copy()
    simulation.grid_handler.total_grid_points = int(
        continuation_state["grid_total_grid_points"]
    )

    velocity_handler = simulation.velocity_model_handler
    velocity_handler.velocity_array = continuation_state[
        "velocity_array"
    ].copy()
    velocity_handler.damping_array = continuation_state["damping_array"].copy()
    velocity_handler.density_array = continuation_state["density_array"].copy()
    velocity_handler.x = continuation_state["velocity_x"].copy()
    velocity_handler.idx_dict = deepcopy(continuation_state["idx_dict"])

    simulation.source_handler.spatial_function = continuation_state[
        "source_spatial_function"
    ].copy()
    simulation.receiver_handler.spatial_function = continuation_state[
        "receiver_spatial_function"
    ].copy()
    simulation.wavefield_forward = None

    for attribute_name, value in continuation_state[
        "simulation_attributes"
    ].items():
        setattr(simulation, attribute_name, deepcopy(value))

    assembly_dict = deepcopy(continuation_state["assembly_dict"])
    simulation.assembly_dict = assembly_dict
    return assembly_dict
