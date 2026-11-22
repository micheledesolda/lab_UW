"""Run the existing chronological data/noise gate before any forward
solve.
"""

from __future__ import annotations
from copy import deepcopy
import csv
import hashlib
import json
import os
from tempfile import NamedTemporaryFile
from pathlib import Path
from types import SimpleNamespace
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


def _publish_npz(path, identity, **arrays):
    """Publish once and verify an existing product before reusing it."""
    if not path.exists():
        with NamedTemporaryFile(dir=path.parent, suffix=".npz") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            try:
                os.link(stream.name, path)
            except FileExistsError:
                pass
    with np.load(path, allow_pickle=False) as archive:
        saved = json.loads(archive["metadata_json"].item())
    if saved.get("export_identity") != identity:
        raise ValueError(f"Incompatible adaptive export already at {path}")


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
    # Original global search starts at the first acquisition passing its
    # SNR gate.
    anchor = None
    for i, row in enumerate(valid_rows):
        first = deepcopy(assembly_dict)
        update_assembly(assembly_dict=first, mech_data=row)
        snr = float(
            evaluate_snr(
                time, data[int(row.uw_idx)], first["steel_only_time_wave"]
            )
        )
        if not np.isnan(snr) and snr >= float(
            params.get("minimum_SNR", 0.0)
        ):
            anchor = i
            break
    if anchor is None:
        raise ValueError(
            "No acquisition passes minimum_SNR for the adaptive reference."
        )
    automatic = s["signal_window_us"] is None
    local = automatic and s["signal_window_source"] == "local"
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
    if local:
        inputs["local_misfit_duration_us"] = params["local_misfit_duration_us"]
        inputs["local_signal_mask"] = signal
    elif automatic:
        inputs["misfit_duration_us"] = params["misfit_duration_us"]
    digest = hashlib.sha256(
        json.dumps(_plain(inputs), sort_keys=True, allow_nan=False).encode()
    )
    for array in (time, source, source_time):
        selection.update_array_digest(digest, array)
    for index in ids:
        selection.update_array_digest(digest, data[index])
    inputs_digest = digest.hexdigest()
    selected_positions = [i for i, e in plan.items() if e["selected"]]
    selected = valid.iloc[selected_positions].copy()
    selected_uw = np.asarray(selected["uw_idx"], dtype=np.int64)
    selected_original = np.asarray(
        [valid_positions[i] for i in selected_positions], dtype=np.int64
    )
    selected_entries = [deepcopy(plan[i]) for i in selected_positions]
    selected_records = np.asarray(
        [e["rec_n"] for e in selected_entries], dtype=np.int64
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
    from lab_uw.data_io.calibrated_source import validate_handler

    calibration = validate_handler(stf_handler)
    metadata = dict(
        schema=1,
        product_type="adaptive_noise_preselection",
        input_file=str(infile_path),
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
    export_identity = selection.resume_fingerprint(dict(
        metadata=metadata, assembly=exported_assembly,
        plan=_plain(plan), signal_mask=signal.tolist(),
        noise_mask=noise.tolist(), columns=list(selected.columns),
    ))
    metadata["export_identity"] = export_identity
    root = (
        Path(params["outdir_path_l2norm"]) / "adaptive_noise_preselection"
    )
    out = root / f"{Path(infile_path).stem}_{export_identity[:12]}"
    out.mkdir(parents=True, exist_ok=True)
    prefix = str(assembly_dict["wave_type"]).lstrip("_").upper()
    dest = out / f"{prefix}_adaptive_selected.npz"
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
    _publish_npz(
        dest, export_identity,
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
        selected_gate_entries_json=np.asarray(
            [
                json.dumps(_plain(e), allow_nan=False)
                for e in selected_entries
            ]
        ),
        metadata_json=np.array(json.dumps(metadata, allow_nan=False)),
    )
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
    ]
    reverse_valid = {v: i for i, v in enumerate(valid_positions)}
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
            )
            item.update(
                {k: decision.get(k) for k in columns if k not in item}
            )
            w.writerow(item)
    _json(out / "selection_summary.json", metadata)
    frozen = dict(
        inputs_digest=inputs_digest,
        exported_assembly_digest=selection.resume_fingerprint(
            exported_assembly
        ),
        selected_records=selected_records.tolist(),
        selected_uw_indices=selected_uw.tolist(),
        signal_mask=signal.copy(),
        noise_mask=noise.copy(),
        entries=selected_entries,
    )
    params["_adaptive_preselection"] = frozen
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
