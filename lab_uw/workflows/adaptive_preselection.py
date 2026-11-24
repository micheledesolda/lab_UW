"""Run the existing chronological data/noise gate before any forward
solve.
"""

from __future__ import annotations
from copy import deepcopy
import csv
import hashlib
import json
import os
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile
from types import SimpleNamespace
from zipfile import BadZipFile

import numpy as np
from lab_uw.execution import selection
from lab_uw.processing.windows import initial_gate_window


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_plain(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"Cannot export value of type {type(value).__name__}")


def _json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(_plain(value), indent=2, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def _payload_digest(arrays):
    digest = hashlib.sha256()
    for name, array in sorted(arrays.items()):
        digest.update(name.encode())
        array = np.ascontiguousarray(array)
        digest.update(repr((array.dtype.str, array.shape)).encode())
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _read_npz(path):
    try:
        with np.load(path, allow_pickle=False) as archive:
            arrays = dict(archive)
        metadata = json.loads(arrays.pop("metadata_json").item())
        expected = metadata.pop("payload_sha256")
        arrays["metadata_json"] = np.array(
            json.dumps(metadata, sort_keys=True, allow_nan=False)
        )
        if expected != _payload_digest(arrays):
            raise ValueError("Preselection NPZ payload digest mismatch.")
        arrays.pop("metadata_json")
        if metadata["schema"] != 2 or metadata["product_type"] != (
            "adaptive_noise_preselection"
        ):
            raise ValueError("Unsupported preselection NPZ schema.")
        return metadata, arrays
    except (KeyError, TypeError, AttributeError, OSError, BadZipFile) as error:
        raise ValueError(f"Invalid preselection NPZ: {path}") from error


def _scientific_contract(params, source):
    from lab_uw.inversion.parameters import material_selection, settings
    from lab_uw.processing.windows import local_objective_settings
    from lab_uw.workflows.dds import material_search_contract

    return _plain({
        "global": material_search_contract(params),
        "local_material": material_selection(settings(params)),
        "local_objective": local_objective_settings(source, params),
        "adaptive": selection.restart_settings(selection.settings(params)),
        "minimum_SNR": params.get("minimum_SNR", 0.0),
        "waveform_duration_us": params.get("maxtime2simulate"),
    })


def _experiment_identity(configuration):
    return _plain({
        key: configuration[key] for key in (
            "machine_name", "experiment_name", "blocks", "source_mode",
        ) if key in configuration
    }) if configuration else {}


def _validate_selected_samples(data, time, source, source_time, signal, noise):
    """Check the samples required by the frozen gate and source."""
    for axis in (time, source_time):
        if (
            axis.ndim != 1 or axis.size < 2 or axis.dtype.kind not in "fiu"
            or not np.isfinite(axis).all()
            or np.any(np.diff(axis.astype(float)) <= 0)
        ):
            raise ValueError("Invalid preselection time axis.")
    if (
        data.ndim != 2 or len(data) == 0 or data.shape[1] != time.size
        or data.dtype.kind not in "fiu" or source.dtype.kind not in "fiu"
        or source.shape != source_time.shape or not np.isfinite(source).all()
        or not np.any(source)
    ):
        raise ValueError("Invalid preselection traces or source.")
    if any(
        mask.dtype != bool or mask.shape != time.shape or not mask.any()
        for mask in (signal, noise)
    ) or np.any(signal & noise):
        raise ValueError("Invalid frozen preselection windows.")
    samples = signal | noise
    for waveform in data:
        if not np.isfinite(waveform[samples]).all():
            raise ValueError(
                "Nonfinite samples in frozen preselection windows."
            )


def _validate_prepared_source(stf, params, wave_type):
    from lab_uw.data_io.calibrated_source import validate_handler
    from lab_uw.modeling.operators import validate_calibrated_operator

    calibration = validate_handler(stf)
    if calibration is not None:
        validate_calibrated_operator(
            calibration, embedding_mode=params["embedding_mode"],
            polarization=wave_type,
            frequency_cutoff=params["frequency_cutoff"],
            boundary_condition=params["boundary_condition"],
            source_injection=params["source_injection"],
            receiver_quantity=params["receiver_quantity"],
            absorbing=params["absorbing"], boundary_impedance=None,
            source_receiver_config=params["source_receiver_config"],
            montecarlo=False,
        )
        if not np.isclose(
            params["frequency_min"], calibration["frequency_min_mhz"]
        ):
            raise ValueError("Preselection calibrated source band differs.")
    return calibration


def load_preselection(
    path, params, wave_type, update_assembly, *, configuration=None,
):
    """Read prepared inputs and retain original record identities."""
    return _restore_preselection(
        *_read_npz(path), params, wave_type, update_assembly, configuration,
    )


def _restore_preselection(m, fields, params, wave_type, update_assembly,
                          configuration):
    import pandas as pd

    required = {
        "selected_waveforms", "time_us", "source_waveform", "source_time_us",
        "signal_mask", "noise_mask", "original_uw_indices",
        "original_paired_positions", "record_numbers",
        "selected_paired_columns",
        "selected_paired_rows_json", "assembly_by_record_json",
    }
    if fields.keys() != required:
        raise ValueError("Invalid preselection NPZ fields.")
    if not all(
        fields[key].ndim == 1 and fields[key].dtype.kind == "U"
        for key in required if key.endswith(("_json", "_columns"))
    ):
        raise ValueError("Invalid preselection NPZ metadata vectors.")
    expected = _experiment_identity(configuration)
    if any(
        m["experiment"].get(key) != value for key, value in expected.items()
    ):
        raise ValueError("Incompatible preselection experiment metadata.")
    data = fields["selected_waveforms"]
    time = fields["time_us"]
    source = fields["source_waveform"]
    source_time = fields["source_time_us"]
    if m["wave_type"] != wave_type.lstrip("_").upper() or m["units"] != {
        "waveform_time": "us", "source_time": "us", "acquisition_time": "s",
    }:
        raise ValueError("Preselection polarization or units differ.")
    signal, noise = fields["signal_mask"], fields["noise_mask"]
    _validate_selected_samples(data, time, source, source_time, signal, noise)
    count = m["selected_waveforms"]
    if (
        count != len(data)
        or m["waveform_metadata"]["time_ax_waveform"] != time.tolist()
    ):
        raise ValueError("Inconsistent preselection trace metadata.")
    stf = SimpleNamespace(
        waveform_data=source,
        metadata={**m["source_metadata"], "time_ax_waveform": source_time},
    )
    calibration = _validate_prepared_source(stf, params, wave_type)
    if (
        m["source_metadata"]["time_ax_waveform"] != source_time.tolist()
        or calibration != m["source_calibration"]
        or m["scientific_contract"] != _scientific_contract(params, stf)
    ):
        raise ValueError("Incompatible preselection source or science.")
    frozen = m["frozen_plan"]
    provenance = m["preselection_inputs_digest"]
    if len(provenance) != 64 or any(c not in "0123456789abcdef"
                                    for c in provenance):
        raise ValueError("Missing or invalid preselection provenance digest.")
    for key in ("original_uw_indices", "original_paired_positions",
                "record_numbers"):
        array = fields[key]
        if (
            array.dtype.kind not in "iu" or array.shape != (count,)
            or np.any(array < 0) or len(np.unique(array)) != count
            or (key != "record_numbers" and np.any(array[1:] <= array[:-1]))
        ):
            raise ValueError(f"Invalid preselection mapping: {key}.")
    columns = fields["selected_paired_columns"].tolist()
    records = [json.loads(row) for row in fields["selected_paired_rows_json"]]
    if (
        len(records) != count or len(set(columns)) != len(columns)
        or "npz_trace_position" in columns
        or any(list(row) != columns for row in records)
    ):
        raise ValueError("Invalid preselection mechanical metadata.")
    if not {"uw_idx", "uw_time_s", "time_s", "Index"} <= set(columns):
        raise ValueError("Incomplete preselection mechanical metadata.")
    paired = pd.DataFrame(records, columns=columns, dtype=object)
    geometries = [
        json.loads(row) for row in fields["assembly_by_record_json"]
    ]
    entries = selection.preselection_entries(frozen)
    indices = fields["original_uw_indices"].tolist()
    records = fields["record_numbers"].tolist()
    base = m["base_assembly"]
    if (
        len(geometries) != count
        or paired["uw_idx"].tolist() != indices
        or [entry["rec_n"] for entry in entries] != records
        or selection.resume_fingerprint(geometries)
        != frozen["exported_assembly_digest"]
        or fields["original_paired_positions"][-1]
        >= m["original_mechanical_selection_rows"]
        or not np.isfinite(
            paired[["uw_time_s", "time_s"]].to_numpy(dtype=float)
        ).all()
        or np.any(np.diff(paired["uw_time_s"]) <= 0)
    ):
        raise ValueError("Inconsistent preselection metadata and mapping.")
    for i, row in enumerate(paired.itertuples(index=False)):
        geometry = deepcopy(base)
        update_assembly(assembly_dict=geometry, mech_data=row)
        if (
            _plain(geometry) != geometries[i]
            or geometry["rec_n"] != records[i]
        ):
            raise ValueError("Inconsistent preselection geometry.")
    original_positions = fields["original_paired_positions"].tolist()
    frozen.update(
        inputs_digest=provenance, signal_mask=signal, noise_mask=noise,
        selected_uw_indices=indices, selected_records=records,
        selected_original_positions=original_positions,
        minimum_SNR=m["scientific_contract"]["minimum_SNR"],
        signal_window_origin=m["signal_window_origin"],
    )
    paired["npz_trace_position"] = np.arange(count)
    return dict(
        paired=paired, waveforms=data, stf=stf, assembly=base,
        waveform_metadata={**m["waveform_metadata"], "time_ax_waveform": time},
        frozen=frozen, input_file=Path(m["input_file"]),
    )


def _publish_npz(path, identity, **arrays):
    """Publish once and verify an existing product before reusing it."""
    if not path.exists():
        with NamedTemporaryFile(dir=path.parent, suffix=".npz") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            try:
                os.link(stream.name, path)
                return
            except FileExistsError:
                pass
    try:
        saved, _ = _read_npz(path)
        if saved["export_identity"] == identity:
            return
    except (ValueError, KeyError):
        pass
    raise ValueError(f"Incompatible adaptive export already at {path}")


def _record_geometry(base, row, update_assembly):
    geometry = deepcopy(base)
    update_assembly(assembly_dict=geometry, mech_data=row)
    return _plain(geometry)


def _remove_old_comparisons(directory):
    for path in directory.glob("preselection_ref_*_data_change.*"):
        if path.suffix in {".png", ".json"}:
            path.unlink()


def _plot_selected_comparisons(out, plan, rows, time, data, signal, noise):
    from lab_uw.data_io.adaptive_results import _gate_stem, record_gate

    directory = out / "initial_comparisons"
    for i, entry in plan.items():
        if not entry["selected"] or not entry["decision"]:
            continue
        decision = entry["decision"]
        stem = _gate_stem("preselection", decision)
        png, report = (directory / f"{stem}.{ext}" for ext in ("png", "json"))
        if png.is_file() and report.is_file():
            continue
        reference = rows[entry["reference_position"]]
        record_gate(
            time=time, reference=data[int(reference.uw_idx)],
            current=data[int(rows[int(i)].uw_idx)],
            signal_mask=signal, noise_mask=noise, decision=decision,
            output_directory=directory, prefix="preselection", append_csv=False,
        )


def select_and_export(
    *,
    update_assembly,
    evaluate_snr,
    predict_windows,
    compute_travel_time,
    paired,
    observed_waveform_data,
    waveform_metadata,
    stf_handler,
    params,
    assembly_dict,
    infile_path,
    configuration=None,
):
    """Export selected P/S records using data-only gate decisions."""
    o = params.get("adaptive_noise_preselection", {})
    if not o.get("enabled", False):
        return None
    if paired.empty:
        raise ValueError(
            "Adaptive preselection: mechanical selection is empty."
        )
    if not selection.enabled(params):
        raise ValueError(
            "Adaptive preselection requires"
            " adaptive_inversion.enabled=True."
        )
    s = selection.settings(params)
    # if float(params.get('local_spectral_gamma',1.))!=1.:
    for key in ("gate_calibration_records", "gate_confirm_records"):
        if isinstance(s[key], bool) or int(s[key]) != s[key] or s[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    if (
        not 0 < s["gate_noise_quantile"] < 1
        or s["gate_noise_factor"] <= 0
        or s["gate_strong_factor"] < 1
    ):
        raise ValueError(
            "Invalid adaptive gate calibration/confirmation settings."
        )
    taper = float(params.get("local_objective_taper_fraction", 0.0))
    if not np.isfinite(taper) or not 0 <= taper <= 1:
        raise ValueError("Invalid objective taper.")
    data = np.asarray(observed_waveform_data)
    time = np.asarray(waveform_metadata["time_ax_waveform"])
    if data.ndim != 2 or time.ndim != 1 or data.shape[1] != len(time):
        raise ValueError(
            "Adaptive preselection waveform/time shapes differ."
        )
    if not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError(
            "Waveform time must be finite and strictly increasing."
        )
    rows = list(paired.itertuples(index=False))
    valid_positions = []
    for position, row in enumerate(rows):
        # Match the mechanical-match condition in the original
        # processing loop.
        if not np.isfinite(getattr(row, "Index", np.nan)):
            continue
        idx = float(row.uw_idx)
        if (
            not np.isfinite(idx)
            or int(idx) != idx
            or not 0 <= idx < len(data)
        ):
            raise ValueError(
                f"Invalid uw_idx at selected position {position}."
            )
        valid_positions.append(position)
    if not valid_positions:
        raise ValueError("No waveform has a valid mechanical match.")
    valid = paired.iloc[valid_positions].copy()
    valid_rows = list(valid.itertuples(index=False))
    ids = np.asarray([int(r.uw_idx) for r in valid_rows], dtype=np.int64)
    times = np.asarray([float(r.uw_time_s) for r in valid_rows])
    if (
        np.any(np.diff(ids) <= 0)
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError(
            "Adaptive preselection requires unique chronological waveform"
            " rows."
        )
    # Include every mechanical association, even if it did not match.
    # Hash the trace bytes only for records used by the preselection.
    source = np.asarray(stf_handler.waveform_data)
    source_time = np.asarray(stf_handler.metadata["time_ax_waveform"])
    inputs = dict(
        infile=str(infile_path),
        rows=[row._asdict() for row in rows],
        assembly=assembly_dict,
        waveform_metadata=waveform_metadata,
        source_metadata=stf_handler.metadata,
        settings=selection.restart_settings(s),
        minimum_SNR=params.get("minimum_SNR", 0.0),
        taper=taper,
        direct_window_padding_us=params.get("direct_window_padding_us"),
        velocity_initial_list=params.get("velocity_initial_list"),
    )
    scientific_contract = _scientific_contract(params, stf_handler)
    experiment = _experiment_identity(configuration)
    automatic = s["signal_window_us"] is None
    local = automatic and s["signal_window_source"] == "local"
    if local:
        inputs["local_misfit_duration_us"] = params["local_misfit_duration_us"]
    elif automatic:
        inputs["misfit_duration_us"] = params["misfit_duration_us"]

    def fingerprint(signal=None):
        values = dict(inputs, local_signal_mask=signal) if local else inputs
        digest = hashlib.sha256(
            json.dumps(_plain(values), sort_keys=True, allow_nan=False).encode()
        )
        for array in (time, source, source_time):
            selection.update_array_digest(digest, array)
        for index in ids:
            selection.update_array_digest(digest, data[index])
        return digest.hexdigest()

    root = Path(params["outdir_path_l2norm"]) / "adaptive_noise_preselection"
    stem = Path(infile_path).stem
    out = root / stem
    prefix = str(assembly_dict["wave_type"]).lstrip("_").upper()
    dest = out / f"{prefix}_adaptive_selected.npz"
    # Recognize previous exports as well as the stable output location.
    mask_digests = {}
    for candidate in (dest, *sorted(root.glob(f"{stem}_*/{dest.name}"))):
        if not candidate.is_file():
            continue
        try:
            previous, arrays = _read_npz(candidate)
        except ValueError as error:
            if candidate == dest:
                raise ValueError(
                    f"Incompatible adaptive export already at {dest}"
                ) from error
            continue
        if (
            previous["scientific_contract"] != scientific_contract
            or previous["experiment"] != experiment
        ):
            continue
        signal = arrays["signal_mask"]
        key = signal.tobytes() if local else None
        if key not in mask_digests:
            mask_digests[key] = fingerprint(signal)
        if previous["preselection_inputs_digest"] != mask_digests[key]:
            continue
        # Legacy input digests did not include the geometry callback result.
        if any(
            _record_geometry(assembly_dict, row, update_assembly) != geometry
            for row, geometry in zip(
                paired.iloc[arrays["original_paired_positions"]].itertuples(index=False),
                map(json.loads, arrays["assembly_by_record_json"]),
                strict=True,
            )
        ):
            continue
        saved = _restore_preselection(
            previous, arrays, params, prefix, update_assembly, configuration,
        )
        frozen = saved["frozen"]
        plan = {int(i): entry for i, entry in frozen["plan"].items()}
        selected_positions = [i for i, entry in plan.items() if entry["selected"]]
        selected_original = arrays["original_paired_positions"]
        params["_adaptive_preselection"] = frozen
        if candidate != dest:
            out.mkdir(parents=True, exist_ok=True)
            try:
                os.link(candidate, dest)
            except FileExistsError:
                dest, out = candidate, candidate.parent
            else:
                for name in ("selected_mechanical_data.csv",
                             "all_gate_decisions.csv", "selection_summary.json"):
                    product = candidate.with_name(name)
                    if product.is_file():
                        copyfile(product, out / name)
        if o.get("plot_comparisons", False):
            _plot_selected_comparisons(
                out, plan, valid_rows, time, data, signal, arrays["noise_mask"],
            )
        print(
            f"Adaptive noise preselection already computed. Reusing {dest}",
            flush=True,
        )
        return dict(
            paired=paired.iloc[selected_original].copy(),
            waveforms=arrays["selected_waveforms"], path=dest, plan=plan,
            manifest=dict(
                anchor=selected_positions[0], signal_mask=signal,
                noise_mask=arrays["noise_mask"],
                global_seed={"assembly_dict": deepcopy(assembly_dict)},
            ),
            selected_positions=selected_positions,
            selected_original_positions=selected_original,
        )

    # Original global search starts at the first acquisition passing its
    # SNR gate.
    snrs = []
    anchor = None
    for i, row in enumerate(valid_rows):
        geometry = deepcopy(assembly_dict)
        update_assembly(assembly_dict=geometry, mech_data=row)
        snr = float(evaluate_snr(
            time, data[int(row.uw_idx)], geometry["steel_only_time_wave"]
        ))
        snrs.append(snr)
        if anchor is None and snr >= float(params.get("minimum_SNR", 0.0)):
            anchor, first = i, geometry
    if anchor is None:
        raise ValueError(
            "No acquisition passes minimum_SNR for the adaptive reference."
        )
    if local:
        # There is no fitted model at this stage. Use the anchor
        # geometry and any supplied velocities, otherwise the median
        # of the configured homogeneous velocity grid.
        seed_velocity = float(np.median(params["velocity_initial_list"]))
        for key in ("gouge_velocity_1", "gouge_velocity_2"):
            if first.get(key) is None:
                first[key] = seed_velocity
        initial = None
        origin = "local direct-arrival window at the first SNR anchor"
    elif automatic:
        initial, origin = initial_gate_window(
            valid_rows[anchor:],
            time,
            params,
            assembly_dict,
            {},
            update_assembly=update_assembly,
            predict_windows=predict_windows,
        )
    else:
        initial = np.ones(len(time), dtype=bool)
        origin = "adaptive_inversion.signal_window_us"
    signal, noise = selection._masks(
        SimpleNamespace(
            observed_time=time, misfit_interval=initial, assembly_dict=first
        ),
        s,
        stf_handler=stf_handler,
        params=params,
        compute_travel_time=compute_travel_time,
    )
    manifest = dict(
        anchor=anchor,
        signal_mask=signal,
        noise_mask=noise,
        global_seed={"assembly_dict": deepcopy(assembly_dict)},
    )
    planning_params = dict(params)
    planning_params.pop("_adaptive_preselection", None)
    plan = selection.plan_records(
        update_assembly, manifest, valid_rows, data, planning_params
    )
    key = signal.tobytes() if local else None
    inputs_digest = mask_digests.get(key) or fingerprint(signal)
    selected_positions = [i for i, e in plan.items() if e["selected"]]
    selected = valid.iloc[selected_positions].copy()
    selected_uw = np.asarray(selected["uw_idx"], dtype=np.int64)
    selected_original = np.asarray(
        [valid_positions[i] for i in selected_positions], dtype=np.int64
    )
    selected_records = np.asarray(
        [plan[i]["rec_n"] for i in selected_positions], dtype=np.int64
    )
    if len(np.unique(selected_records)) != len(selected_records):
        raise ValueError(
            "Selected mechanical record identifiers are not unique."
        )
    assembly_by_record = []
    for row in selected.itertuples(index=False):
        a = deepcopy(assembly_dict)
        update_assembly(assembly_dict=a, mech_data=row)
        assembly_by_record.append(a)
    calibration = _validate_prepared_source(
        stf_handler, params, assembly_dict["wave_type"],
    )
    metadata = dict(
        schema=2,
        product_type="adaptive_noise_preselection",
        input_file=str(infile_path),
        experiment=experiment,
        wave_type=str(assembly_dict["wave_type"]).lstrip("_").upper(),
        original_mechanical_selection_rows=len(paired),
        valid_mechanical_rows=len(valid),
        selected_waveforms=len(selected),
        skipped_before_reference=anchor,
        first_reference_rec_n=int(plan[anchor]["rec_n"]),
        adaptive_settings=s,
        objective_taper_fraction=taper,
        signal_window_origin=origin,
        signal_window_us=[float(time[signal][0]), float(time[signal][-1])],
        noise_window_us=[float(time[noise][0]), float(time[noise][-1])],
        source_calibrated=calibration is not None,
        source_calibration=calibration,
        source_metadata=stf_handler.metadata,
        waveform_metadata=waveform_metadata,
        base_assembly=assembly_dict,
        units=dict(waveform_time="us", source_time="us", acquisition_time="s"),
        scientific_contract=scientific_contract,
        preselection_inputs_digest=inputs_digest,
        processing=dict(
            additional_filter=False,
            amplitude_refit=False,
            time_shift=False,
            forward_evaluations=0,
            inversions=0,
        ),
        planner=(
            "execution.selection.plan_records with the current adaptive"
            " settings"
        ),
        mapping=(
            "selected_waveforms[i] and selected_paired_rows_json[i]"
            " describe the same acquisition"
        ),
        params=params,
    )
    # Avoid exporting transient references or recursively embedding an
    # old plan.
    metadata["params"] = {
        k: v for k, v in params.items() if not str(k).startswith("_")
    }
    metadata = _plain(metadata)
    exported_assembly = _plain(assembly_by_record)
    frozen = dict(
        exported_assembly_digest=selection.resume_fingerprint(
            exported_assembly
        ),
        plan=_plain(plan),
        snr_by_uw_idx=_plain(dict(zip(ids.tolist(), snrs, strict=True))),
    )
    metadata["frozen_plan"] = frozen
    export_identity = selection.resume_fingerprint(metadata)
    metadata["export_identity"] = export_identity
    mechanical_json = np.asarray(
        [
            json.dumps(_plain(row._asdict()), allow_nan=False)
            for row in selected.itertuples(index=False)
        ]
    )
    first_uw, last_uw = int(selected_uw[0]), int(selected_uw[-1])
    selected_waveforms = (
        data[first_uw:last_uw + 1]
        if last_uw - first_uw + 1 == len(selected_uw)
        else data[selected_uw]
    )
    _validate_selected_samples(
        selected_waveforms, time, source, source_time, signal, noise,
    )
    if dest.exists():
        out = root / f"{stem}_{export_identity[:12]}"
        dest = out / dest.name
    out.mkdir(parents=True, exist_ok=True)
    arrays = dict(
        selected_waveforms=selected_waveforms,
        time_us=time,
        original_uw_indices=selected_uw,
        original_paired_positions=selected_original,
        record_numbers=selected_records,
        selected_paired_columns=np.asarray(
            selected.columns, dtype=str
        ),
        selected_paired_rows_json=mechanical_json,
        signal_mask=signal,
        noise_mask=noise,
        source_waveform=source,
        source_time_us=source_time,
        assembly_by_record_json=np.asarray(
            [
                json.dumps(a, allow_nan=False)
                for a in exported_assembly
            ]
        ),
        metadata_json=np.array(
            json.dumps(metadata, sort_keys=True, allow_nan=False)
        ),
    )
    metadata["payload_sha256"] = _payload_digest(arrays)
    arrays["metadata_json"] = np.array(
        json.dumps(metadata, allow_nan=False)
    )
    _publish_npz(dest, export_identity, **arrays)
    _remove_old_comparisons(out / "initial_comparisons")
    selected.to_csv(
        out / "selected_mechanical_data.csv",
        index=False,
        float_format="%.17g",
    )
    # Include every decision, with an explicit reason for unmatched/SNR
    # rows.
    columns = [
        "original_paired_position",
        "original_uw_idx",
        "rec_n",
        "selected",
        "reference_rec_n",
        "gate_status",
        "data_reference_misfit",
        "noise_pair_misfit",
        "calibrated_threshold",
        "effective_threshold",
        "gate_confirmation_count",
        "signal_window_us", "noise_window_us", "signal_window_origin",
        "snr", "snr_passed", "minimum_SNR",
    ]
    reverse_valid = {v: i for i, v in enumerate(valid_positions)}
    minimum_snr = float(params.get("minimum_SNR", 0.0))
    with (out / "all_gate_decisions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for pos, row in enumerate(rows):
            i = reverse_valid.get(pos)
            e = plan.get(i, {}) if i is not None else {}
            decision = e.get("decision", {})
            status = (
                "unmatched_mechanical_row"
                if i is None
                else (
                    "below_SNR_before_reference"
                    if i < anchor
                    else (
                        "first_reference"
                        if i == anchor
                        else decision.get("gate_status", "unknown")
                    )
                )
            )
            record = e.get("rec_n")
            if record is None and i is not None:
                record = selection.record_id(
                    update_assembly, assembly_dict, valid_rows[i]
                )
            item = dict(
                original_paired_position=pos,
                original_uw_idx=row.uw_idx,
                rec_n=record,
                selected=bool(e.get("selected", False)),
                gate_status=status,
                signal_window_us=metadata["signal_window_us"],
                noise_window_us=metadata["noise_window_us"],
                signal_window_origin=origin,
                snr=None if i is None else snrs[i],
                snr_passed=None if i is None else snrs[i] >= minimum_snr,
                minimum_SNR=minimum_snr,
            )
            item.update(
                {k: decision.get(k) for k in columns if k not in item}
            )
            if i == anchor:
                item["reference_rec_n"] = record
            w.writerow(item)
    if o.get("plot_comparisons", False):
        _plot_selected_comparisons(out, plan, valid_rows, time, data, signal, noise)
    _json(out / "selection_summary.json", metadata)
    params["_adaptive_preselection"] = dict(
        frozen, inputs_digest=inputs_digest, signal_mask=signal,
        noise_mask=noise, selected_uw_indices=selected_uw.tolist(),
        selected_records=selected_records.tolist(),
        selected_original_positions=selected_original.tolist(),
        minimum_SNR=minimum_snr, signal_window_origin=origin,
    )
    print(
        f"Adaptive noise preselection: {len(selected)}/{len(valid)}"
        " mechanically matched waves; no forward calculation. Saved"
        f" {dest}",
        flush=True,
    )
    return dict(
        paired=selected,
        waveforms=selected_waveforms,
        path=dest,
        plan=plan,
        manifest=manifest,
        selected_positions=selected_positions,
        selected_original_positions=selected_original,
    )
