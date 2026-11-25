"""Versioned input for the DDS experiment script and map exporter."""

from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
from typing import get_args
from uuid import uuid4

import numpy as np

from lab_uw.data_io.paths import ProjectPaths

from ._schema import (
    EXPERIMENT, MECHANICAL, PROFILE, PROFILE_PARAMS, RECORD_SELECTION,
    SECTIONS, _fields,
)

DEFAULT_CONTROL_RELATIVE_PATH = Path("configs/experiments/dds.json")
DEFAULT_CONTROL_FILE = (
    Path(__file__).resolve().parents[2] / DEFAULT_CONTROL_RELATIVE_PATH
)


def _json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"Invalid JSON numeric constant: {value}")


def read_control_file(path: str | Path):
    """Read JSON with optional whole-line // comments."""
    with Path(path).expanduser().open(encoding="utf-8") as stream:
        # Preserve line numbers for JSON syntax errors.
        content = "".join(
            "\n" if line.lstrip().startswith("//") else line
            for line in stream
        )
    return json.loads(
        content, object_pairs_hook=_json_object,
        parse_constant=_invalid_constant,
    )


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _validate_profile_grids(wave_type, result):
    if wave_type not in ("_s", "_p"):
        raise ValueError("wave_type deve essere '_s' oppure '_p'.")
    for key in ("velocity_values_cm_us", "impedance_velocity_values_cm_us"):
        values = np.asarray(result[key], dtype=float)
        if (
            values.ndim != 1
            or not len(values)
            or not np.all(np.isfinite(values))
            or np.any(values <= 0)
        ):
            raise ValueError(f"Griglia {key} non valida per {wave_type}.")
    for key in ("damping_values_cm2_us", "impedance_damping_values_cm2_us"):
        values = np.asarray(result[key], dtype=float)
        if (
            values.ndim != 1
            or not len(values)
            or not np.all(np.isfinite(values))
            or np.any(values < 0)
        ):
            raise ValueError(f"Griglia {key} non valida per {wave_type}.")
    return result


def _grid(value, field):
    if isinstance(value, dict):
        if (set(value) == {"start", "stop", "count"}
                and _number(value["start"]) and _number(value["stop"])
                and type(value["count"]) is int and value["count"] > 0):
            grid = np.linspace(value["start"], value["stop"], value["count"])
            if np.isfinite(grid).all():
                return grid
    elif isinstance(value, list) and value and all(map(_number, value)):
        return np.asarray(value, dtype=float)
    raise ValueError(f"{field}: expected finite values or start/stop/count")


def _read_section(value, schema, directory, field):
    """Copy validated fields into runtime form."""
    if not isinstance(value, dict):
        raise ValueError(f"{field}: expected an object")
    unknown = value.keys() - schema.keys()
    if unknown:
        raise ValueError(f"{field}: unknown keys {sorted(unknown)}")
    return {
        name: _read_field(item, schema[name], directory, f"{field}.{name}")
        for name, item in value.items()
    }


def _read_field(value, kind, directory, field):
    if isinstance(kind, dict):
        return _read_section(value, kind, directory, field)
    if kind == "grid":
        return _grid(value, field)
    if value is None and (
        kind.startswith("optional_") or kind in (
            "path", "interval", "selection")
    ):
        return None
    if kind == "path" and _text(value):
        return (directory / Path(value).expanduser()).resolve()
    if kind == "materials" and isinstance(value, list):
        schema = _fields(number="rho cs cp nu damping_cm2_us")
        rows = [_read_section(v, schema, directory, field) for v in value]
        for row in rows:
            _require(row, ("rho", "cs", "nu"), field)
        return rows
    valid = (
        (kind == "boolean" and type(value) is bool)
        or (kind in ("integer", "optional_integer") and type(value) is int)
        or (kind in ("number", "optional_number", "duration")
            and _number(value))
        or (kind in ("text", "optional_text") and _text(value))
        or (kind == "duration" and value == "stf")
    )
    if isinstance(value, list):
        valid = (
            (kind in ("names", "selection") and value
             and all(map(_text, value)))
            or (kind == "numbers" and value and all(map(_number, value)))
            or (kind == "integers" and value
                and all(type(v) is int for v in value))
            or (kind == "interval" and len(value) == 2
                and all(map(_number, value)) and value[0] < value[1])
            or (kind == "records" and value
                and all(v is None or type(v) is int for v in value))
        )
    if not valid:
        raise ValueError(f"{field}: invalid {kind} value")
    return deepcopy(value)


def _require(mapping, keys, field):
    missing = set(keys) - mapping.keys()
    if missing:
        raise ValueError(f"{field}: missing keys {sorted(missing)}")


def validate_global_search(params):
    """Check the DDS material choice and backend restrictions."""
    if (params.get("teeth_bank_enabled")
            or params.get("teeth_continuous_enabled")):
        from lab_uw.inversion.teeth_search import validate_configuration

        validate_configuration(params)
        return

    from lab_uw.workflows.dds import material_search_contract

    contract = material_search_contract(params)
    mode = contract["mode"]
    if params.get("compare_elastic_material") and mode == "elastic":
        raise ValueError("Elastic comparison requires a KV primary search")
    if mode == "elastic" and params.get(
        "post_impedance_thickness_search_enabled"
    ):
        raise ValueError("Post-impedance thickness search requires a KV seed")
    if params.get("run_local_inversion", True):
        from lab_uw.inversion.parameters import ACTIVE_MATERIAL_PARAMETERS

        local = params.get("local_material_mode")
        if local not in ACTIVE_MATERIAL_PARAMETERS:
            raise ValueError("Select an explicit local_material_mode")
        if local == "elastic" and mode != "elastic":
            raise ValueError(
                "Elastic local inversion requires a zero-damping elastic seed"
            )
        from lab_uw.inversion.parameters import settings

        policy = settings(params)
        if policy["invert_density"]:
            lower, upper = policy["density_bounds_g_cm3"]
            densities = contract["axes"]["density_g_cm3"]
            if min(densities) < lower or max(densities) > upper:
                raise ValueError(
                    "Global seed densities fall outside local density bounds"
                )


def _validate_runtime(params, wave_type):
    from lab_uw.execution.selection import validate as validate_adaptive
    from lab_uw.processing.filters import validate_filter_cutoffs
    from lab_uw.modeling.fd1d import (
        BoundaryCondition, ReceiverQuantity, SourceInjection,
    )
    from lab_uw.inversion.parameters import settings as validate_material
    from lab_uw.data_io.adaptive_results import DEFAULT_ADDITIONAL_ITERATIONS
    from lab_uw.modeling.operators import (
        SpatialBoundaryMode, SpatialNormalization,
    )

    for key, allowed in (
        ("embedding_mode", ("legacy_stack", "effective_surface")),
        ("boundary_condition", (*get_args(BoundaryCondition), None)),
        ("source_injection", (*get_args(SourceInjection), None)),
        ("receiver_quantity", (*get_args(ReceiverQuantity), None)),
    ):
        if params[key] not in allowed:
            raise ValueError(
                f"forward.{key}: unsupported option {params[key]!r}")
    for key, value in params["source_receiver_config"].items():
        if key.endswith("normalization") and value not in get_args(
            SpatialNormalization
        ):
            raise ValueError(
                f"source_receiver_config.{key}: unsupported option"
            )
        if key == "spatial_boundary_mode" and value not in get_args(
            SpatialBoundaryMode
        ):
            raise ValueError(
                f"source_receiver_config.{key}: unsupported option"
            )
    for key in ("plot_save_interval", "movie_save_interval",
                "local_anchor_stride", "local_records_per_worker"):
        if params[key] < 1:
            raise ValueError(f"{key}: expected a positive integer")
    for key, value in params.items():
        if key.endswith("points_per_wavelength") and value < 2:
            raise ValueError(f"{key}: expected at least two points")
    if "objective_map_levels" in params:
        levels = np.asarray(params["objective_map_levels"], dtype=float)
        if len(levels) < 2 or levels[0] < 0 or np.any(np.diff(levels) <= 0):
            raise ValueError("objective_map_levels must be increasing and ≥ 0")
    if params["n_iterations"] < 0:
        raise ValueError("n_iterations must be nonnegative")
    if params["num_waveform2process"] is not None and (
        params["num_waveform2process"] < 1
    ):
        raise ValueError("num_waveform2process must be positive or null")
    validate_filter_cutoffs(
        params["frequency_min"], params["frequency_cutoff"],
        lower_name="frequency_min_mhz", upper_name="frequency_cutoff_mhz",
    )
    if params["local_misfit_duration_us"] != "stf" and (
        params["local_misfit_duration_us"] <= 0
    ):
        raise ValueError("local_misfit_duration_us must be positive or 'stf'")
    if np.any(params["impedance_density_values_g_cm3"] <= 0):
        raise ValueError("impedance_density_values_g_cm3 must be positive")
    for key in ("local_spectral_gamma", "global_spectral_gamma"):
        if params.get(key, 0) < 0:
            raise ValueError(f"{key} must be nonnegative")
    for key in ("local_objective_taper_fraction",
                "global_objective_taper_fraction"):
        if not 0 <= params.get(key, 0) <= 1:
            raise ValueError(f"{key} must be in [0, 1]")
    inspection = params.get("mechanical_selection_inspection", {})
    if "spectral_taper_fraction" in inspection and not (
        0 <= inspection["spectral_taper_fraction"] <= 1
    ):
        raise ValueError(
            "mechanical_selection_inspection.spectral_taper_fraction "
            "must be in [0, 1]"
        )
    if ("spectral_zero_padding_factor" in inspection
            and inspection["spectral_zero_padding_factor"] < 1):
        raise ValueError(
            "mechanical_selection_inspection.spectral_zero_padding_factor "
            "must be positive"
        )
    material_policy = validate_material(params)
    validate_adaptive(params)
    validate_global_search(params)
    if params.get("teeth_continuous_enabled"):
        from lab_uw.modeling.interfaces.continuous import candidate_materials

        candidate_materials(params.get(
            "teeth_continuous", {}), int(wave_type == "_s"))
    restart = params.get("local_restart", {})
    if restart.get("enabled"):
        if (
            params.get("teeth_bank_enabled")
            or params.get("teeth_continuous_enabled")
        ):
            raise ValueError("Same-wave restart requires the FD backend")
        if restart.get(
            "additional_iterations", DEFAULT_ADDITIONAL_ITERATIONS
        ) < 1:
            raise ValueError(
                "local_restart.additional_iterations must be positive")
    if params["run_local_inversion"] or restart.get("enabled"):
        surface = params["embedding_mode"] == "effective_surface"
        boundary = "free" if surface else "legacy_fixed"
        injection = "body_force" if surface else "legacy_increment"
        receiver = "velocity" if surface else "displacement"
        if (
            params["absorbing"]
            or params["boundary_condition"] not in (None, boundary)
            or params["source_injection"] not in (None, injection)
            or params["receiver_quantity"] not in (None, receiver)
        ):
            raise ValueError(
                "Forward operator incompatible with the local adjoint")
    local_runs = (
        params["run_local_inversion"]
        and not params["diagnostic_plot_only"]
        and not params.get("source_gain_scan", {}).get("enabled")
        and not any(
            params.get(key, {}).get("enabled")
            and params[key].get(stop_flag, default)
            for key, stop_flag, default in (
                ("adaptive_noise_preselection", "export_only", True),
                ("mechanical_selection_inspection", "only", False),
                ("wave_difference_diagnostic", "only", False),
            )
        )
    )
    if local_runs or restart.get("enabled"):
        if not material_policy["enabled"] or not params.get(
            "local_material_mode"
        ):
            raise ValueError("DDS local inversion requires an enabled mode")
        if params["embedding_mode"] != "effective_surface":
            raise ValueError(
                "DDS material inversion requires effective_surface"
            )
        strategy = params.get("local_update_strategy", "material_search")
        if strategy != "material_search":
            raise ValueError("DDS local mode requires material_search")
    scan = params.get("source_gain_scan", {})
    if scan.get("enabled") and (
        params["source_receiver_config"]["source_amplitude"] != 1
        or params.get("teeth_bank_enabled")
        or params.get("teeth_continuous_enabled")
    ):
        raise ValueError(
            "Source gain scan requires unit gain and the FD backend")
    validate_preselection_entry(params)


def validate_preselection_entry(params):
    preselection = params.get("adaptive_noise_preselection", {})
    adaptive = params.get("adaptive_inversion", {})
    path = preselection.get("input_npz")
    if path and (
        not preselection.get("enabled")
        or preselection.get("export_only", True)
        or not adaptive.get("enabled")
        or adaptive.get("mode") != "sequential"
        or not params.get("run_local_inversion", True)
        or any(params.get(key, {}).get("enabled") for key in (
            "local_restart", "source_gain_scan",
            "mechanical_selection_inspection",
        ))
        or params.get("diagnostic_plot_only")
    ):
        raise ValueError(
            "Preselection input_npz requires enabled sequential continuation."
        )
    if preselection.get("enabled") and not adaptive.get("enabled"):
        raise ValueError("Preselection requires adaptive inversion settings.")


def _unpack_record_selection(document):
    """Map the grouped controls to the existing workflow settings."""
    options = document.pop("record_selection")
    _require(options, RECORD_SELECTION, "record_selection")

    def take_mode(group, modes):
        control = options[group]
        mode = control.pop("mode", None)
        if mode not in modes:
            raise ValueError(
                f"record_selection.{group}.mode: expected "
                + ", ".join(modes)
            )
        return mode, control

    mechanical_mode, mechanical = take_mode(
        "mechanical", ("choose", "reuse", "fixed", "all"),
    )
    interval = mechanical.get("interval_s")
    if (interval is not None) != (mechanical_mode == "fixed"):
        raise ValueError(
            "record_selection.mechanical.interval_s is required in fixed "
            "mode and must be null or omitted in other modes"
        )
    document["mechanical_selection"] = {
        "enabled": mechanical_mode != "all",
        "reselect": mechanical_mode == "choose",
        "require_saved_interval": mechanical_mode == "reuse",
        "time_interval_s": interval,
        "selection_file": mechanical.get("saved_interval_file"),
    }
    inspection_mode, inspection = take_mode(
        "inspection", ("off", "save", "save_only"),
    )
    preselection_mode, preselection = take_mode(
        "preselection", ("off", "save_only", "run", "from_npz"),
    )
    if bool(preselection.get("input_npz")) != (preselection_mode == "from_npz"):
        raise ValueError(
            "record_selection.preselection.input_npz is required in "
            "from_npz mode and must be null or omitted in other modes"
        )
    comparison_mode, comparison = take_mode(
        "consecutive_comparison", ("off", "report", "report_only"),
    )
    save_comparisons = comparison.pop("save_figures", True)
    document["diagnostics"].update(
        mechanical_selection_inspection=dict(
            inspection, enabled=inspection_mode != "off",
            only=inspection_mode == "save_only",
        ),
        adaptive_noise_preselection={
            "enabled": preselection_mode != "off",
            "export_only": preselection_mode == "save_only",
            "plot_comparisons": preselection.get("save_figures", False),
            "input_npz": preselection.get("input_npz"),
        },
        wave_difference_diagnostic=dict(
            comparison, enabled=comparison_mode != "off",
            only=comparison_mode == "report_only",
            plot_comparisons=save_comparisons,
        ),
    )
    document["local_inversion"]["adaptive_inversion"] = options[
        "adaptive_runner"
    ]


def resolve_experiment(document: dict, *, control_path: str | Path) -> dict:
    """Resolve and validate a document without experimental I/O.

    Overlay profile fields onto common values. Resolve paths relative
    to the control file and return independent runtime values. The
    input document is left intact.
    """
    control_path = Path(control_path).expanduser().resolve()
    directory = control_path.parent
    schema = {
        **SECTIONS, "experiment": EXPERIMENT, "format_version": "integer",
        "profiles": {name: PROFILE for name in ("common", "_s", "_p")},
        "mechanical_selection": MECHANICAL,
    }
    if isinstance(document, dict) and "format_version" in document:
        version = document["format_version"]
        if type(version) is not int or version not in (1, 2):
            raise ValueError("Unsupported control format_version (1 or 2)")
    else:
        version = 1
    if version == 2:
        schema.pop("mechanical_selection")
        schema["record_selection"] = RECORD_SELECTION
        schema["local_inversion"] = {
            key: kind for key, kind in SECTIONS["local_inversion"].items()
            if key != "adaptive_inversion"
        }
        schema["diagnostics"] = {
            key: kind for key, kind in SECTIONS["diagnostics"].items()
            if key not in {
                "mechanical_selection_inspection",
                "adaptive_noise_preselection", "wave_difference_diagnostic",
            }
        }
    resolved = _read_section(document, schema, directory, "control")
    _require(resolved, schema, "control")
    if version == 2:
        _unpack_record_selection(resolved)
    experiment = resolved["experiment"]
    _require(
        experiment, ("machine_name", "experiment_name", "wave_type", "blocks"),
        "experiment",
    )
    machine = experiment["machine_name"]
    name = experiment["experiment_name"]
    wave_type = experiment["wave_type"]
    if wave_type not in ("_p", "_s"):
        raise ValueError("experiment.wave_type must be '_p' or '_s'")
    if len(experiment["blocks"]) != 3:
        raise ValueError(
            "experiment.blocks must name side1, side2 and central")
    profiles = resolved["profiles"]
    _require(profiles, ("_s", "_p"), "profiles")
    settings = {}
    common = profiles.get("common", {})
    for key in ("_s", "_p"):
        specific = profiles[key]
        profile = {
            **deepcopy(common), **specific,
            **common.get("source", {}), **specific.get("source", {}),
        }
        profile.pop("source", None)
        _require(profile, (*PROFILE_PARAMS, "source_amplitude"),
                 f"profiles.{key}")
        if profile["source_amplitude"] <= 0:
            raise ValueError(
                f"profiles.{key}.source_amplitude must be positive")
        if not profile.get("calibrated_source_path"):
            _require(
                profile, ("stf_name", "stf_cycle_index", "stf_truncate_us"),
                f"profiles.{key}",
            )
            if not profile.get("stf_h5_path"):
                _require(profile, ("stf_machine", "stf_experiment"),
                         f"profiles.{key}")
        if (
            profile["waveform_duration_us"] <= 0
            or profile["misfit_duration_us"] <= 0
            or profile.get("stf_truncate_us", 1) <= 0
        ):
            raise ValueError(
                f"profiles.{key}: time durations must be positive")
        for bound in ("minimum_velocity_cm_us", "maximum_velocity_cm_us"):
            if profile[bound] is not None and profile[bound] <= 0:
                raise ValueError(f"profiles.{key}.{bound} must be positive")
        settings[key] = _validate_profile_grids(key, profile)
    polarization = settings[wave_type]

    paths = ProjectPaths.from_base(experiment.get("base_directory"))
    analysis = paths.analysis_root(machine, name)
    output = resolved["output"]
    _require(output, ("outfolder_name",), "output")
    outfolder = output.pop("outfolder_name")
    results = output.pop("results_directory", None) or analysis / outfolder
    images = output.pop("images_directory", None) or analysis / (
        outfolder + "_images_and_movie"
    )
    params = {key: value for group in SECTIONS
              for key, value in resolved[group].items()}
    params.update({key: polarization[source]
                   for source, key in PROFILE_PARAMS.items()})
    for key in ("teeth_bank", "teeth_continuous"):
        options = params.get(key)
        if options is not None and options.get("misfit_interval_us") is None:
            options.pop("misfit_interval_us", None)
    _require(params, (
        "embedding_mode", "absorbing", "boundary_condition",
        "source_injection",
        "receiver_quantity", "points_per_wavelength", "source_receiver_config",
        "normalize_waveform", "num_waveform2process", "minimum_SNR",
        "direct_window_padding_us", "local_spectral_gamma",
        "local_objective_taper_fraction", "run_local_inversion",
        "n_iterations",
        "local_optimizer", "adaptive_inversion", "diagnostic_plot_only",
        "local_retain_wavefield", "local_spectral_diagnostics_enabled",
        "plot_save_interval", "movie_save_interval", "l2norm_plot",
        "local_anchor_stride", "local_records_per_worker",
    ), "runtime parameters")
    params["source_receiver_config"]["source_amplitude"] = (
        polarization["source_amplitude"]
    )
    mechanical = resolved["mechanical_selection"]
    _require(mechanical, ("enabled", "reselect"), "mechanical_selection")
    mechanical.setdefault("time_interval_s", None)
    mechanical["selection_file"] = mechanical.get("selection_file") or (
        analysis / "inversion_mechanical_interval.json"
    )
    mechanical["experiment_key"] = f"{machine}:{name}"
    params["mechanical_selection"] = mechanical
    if params.get("teeth_bank_enabled"):
        bank = params.setdefault("teeth_bank", {})
        if bank.get("directory") is None:
            bank["directory"] = Path(
                os.getenv("LAB_UW_TEETH_BANK")
                or DEFAULT_CONTROL_FILE.parents[3]
                / "teeth_parameter_sweep/matrices"
            ).expanduser().resolve()
    if params.get("teeth_continuous_enabled"):
        options = params.setdefault("teeth_continuous", {})
        model_directory = os.getenv("LAB_UW_TEETH_CONTINUOUS")
        if options.get("model_directory") is None and model_directory:
            options["model_directory"] = Path(
                model_directory).expanduser().resolve()
    calibrated = polarization.get("calibrated_source_path") is not None
    if calibrated and (
        polarization["source_amplitude"] != 1
        or params["embedding_mode"] != "effective_surface"
        or params["absorbing"]
    ):
        raise ValueError(
            "Calibrated source requires unit gain and effective surface")
    if params.get("source_gain_scan", {}).get("enabled") and not calibrated:
        raise ValueError("Source gain scan requires a calibrated source path")
    _validate_runtime(params, wave_type)
    stf = polarization.get("stf_h5_path")
    if (
        stf is None
        and {"stf_machine", "stf_experiment"} <= polarization.keys()
    ):
        stf = paths.analysis_root(
            polarization["stf_machine"], polarization["stf_experiment"]
        ) / f"source_time_functions{wave_type}" / "stf.h5"

    files = experiment.get("uw_files", polarization.get("uw_basename"))
    # Retain the historical basename convention and the original index.
    if isinstance(files, str):
        files = [files]
    return {
        "format_version": version,
        "control_file": control_path,
        "control_document_sha256": hashlib.sha256(
            json.dumps(document, sort_keys=True, allow_nan=False).encode()
        ).hexdigest(),
        "source_mode": "calibrated" if calibrated else "ordinary",
        "machine_name": machine,
        "experiment_name": name,
        "wave_type": wave_type,
        "base_directory": paths.base_dir,
        "polarization": polarization,
        "uw_files": files,
        "uw_directory": experiment.get("uw_directory") or paths.data_dir(
            machine, name, "uw_data/data_tsv_files" + wave_type
        ),
        "mechanical_directory": experiment.get("mechanical_directory")
        or paths.data_dir(machine, name, "mechanical_data"),
        "mechanical_file": experiment.get("mechanical_file")
        or f"{name}_data_rp",
        "blocks_metadata": experiment.get("blocks_metadata")
        or paths.base_dir / "metadata/blocks_metadata.json",
        "blocks": tuple(experiment["blocks"]),
        "stf_h5_path": stf,
        "outdir_path_l2norm": results,
        "outdir_path_image": images,
        "params": params,
    }


def load_experiment(path: str | Path = DEFAULT_CONTROL_FILE) -> dict:
    """Read, resolve and validate a control file from disk."""
    return resolve_experiment(read_control_file(path), control_path=path)


def select_uw_files(paths, selection):
    """Pair selected paths with their index in the full sorted list."""
    indexed = list(enumerate(sorted(paths)))
    if selection is None:
        return indexed
    names = set(selection)
    matching = [(i, p) for i, p in indexed if p.name.split(".")[0] in names]
    missing = names - {p.name.split(".")[0] for _, p in matching}
    if missing:
        raise ValueError(
            f"UW basenames not found in the full list: {sorted(missing)}"
        )
    return matching


def save_effective_configuration(directory, configuration, params):
    """Save resolved inputs next to results in a fresh file."""
    def encode(value):
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(
            f"Cannot encode {type(value).__name__} in configuration"
        )

    record = {
        **configuration, "kind": "effective_experiment",
        "result_directory": Path(directory), "params": params,
    }
    payload = json.dumps(record, default=encode, indent=2, allow_nan=False)
    stem = Path(record["input_file"]).name.split(".")[0]
    path = Path(directory) / f"{stem}.effective-config.{uuid4().hex}.json"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    return path
