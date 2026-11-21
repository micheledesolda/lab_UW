"""Recorded reference/current-wave comparison used by the adaptive gate.
"""

from __future__ import annotations
import csv
import json
import os
import pickle
import tempfile
from copy import deepcopy
from pathlib import Path
import numpy as np
from lab_uw.inversion.kinematics import result_fields
from lab_uw.orchestration_restart import enrich_local_checkpoint
from lab_uw.visualization.data import plot_adaptive_gate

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


def build_checkpoint_row(build_row, assembly, simulation, result):
    row = build_row(int(assembly["rec_n"]), assembly, simulation, result)
    row["local_continuation_state"] = enrich_local_checkpoint(
        row["local_continuation_state"], simulation
    )
    row.update(result_fields(simulation))
    row["adaptive_initial_consistency"] = deepcopy(
        getattr(simulation, "adaptive_initial_consistency", None)
    )
    row["local_anchor_stride"] = row["local_records_per_worker"] = 1
    return row
