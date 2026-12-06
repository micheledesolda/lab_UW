"""Select a propagation grid for the prescribed S10938 benchmark."""

import csv
from copy import deepcopy
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from lab_uw.modeling.fd1d import _material_face_coefficients
from lab_uw.modeling.modeler import UltrasonicModeler
from lab_uw.validation.elastic.benchmark import _diagnostics, _resolved_grid
from lab_uw.validation.elastic.convergence import _operator_contract, _write_json
from lab_uw.validation.elastic.operational import _fingerprint
from lab_uw.validation.elastic.ramp_sampling import (
    FIELDS, _propagate, _receiver_inputs, _verified,
)
from lab_uw.validation.synthetic.models import ArraySTF

LIMITS = {"error": .01, "temporal": .001, "reference": .001}
LEVELS = (32, 64)


def _passes(value, limit):
    return value is not None and np.isfinite(value) and 0. <= value <= limit


def _qualifies(error, temporal, reference, finer_error):
    return bool(all(_passes(x, LIMITS[key]) for key, x in (
        ("error", error), ("temporal", temporal), ("reference", reference),
        ("error", finer_error),
    )))


def _difference(a, b, index):
    return float(np.linalg.norm((a-b)[index])/np.linalg.norm(b[index]))


def _prepare(anchor, saved, ppw):
    physics = anchor["configuration"]["physics"]
    model = UltrasonicModeler()
    model.geometry_type = "dds"
    model.embedding_mode = physics["embedding_mode"]
    model.points_per_wavelength = ppw
    prepared = model._prepare_fd_problem(
        observed_time=saved["synthetic_time_us"][:2],
        stf_handler=ArraySTF(saved["stf"], {"time_ax_waveform": saved["stf_time_us"]}),
        frequency_cutoff=anchor["configuration"]["spectral_diagnostic"]["band_mhz"][1],
        minimum_velocity=anchor["grid_velocity_limits_cm_us"][0],
        maximum_velocity=anchor["grid_velocity_limits_cm_us"][1],
        assembly_dict=deepcopy(anchor["assembly"]),
        maximum_damping=anchor["damping_cm2_us"], montecarlo=None,
        source_receiver_config=physics["source_receiver_config"],
        embedding_mode=physics["embedding_mode"],
        source_injection=physics["source_injection"],
    )
    report, arrays = _resolved_grid(prepared)
    report.update({k: anchor[k] for k in ("configuration", "layers", "gain")})
    _operator_contract(report, source_amplitude=report["gain"])
    material = tuple(arrays[f"fd_model_{key}"] for key in FIELDS)
    c, rho, nu = material
    _, _, modulus, viscosity = _material_face_coefficients(c, nu, rho)
    rho_min = np.minimum(rho[:-1], rho[1:])
    bounds = (max(np.max(c**2), np.max(modulus/rho_min)),
              max(np.max(nu), np.max(viscosity/rho_min)))
    return report, arrays, material, bounds


def _estimate(report, bounds, time, divisor):
    dt = float(time[1]/divisor)
    dx = report["dx_cm"]
    steps = round(time[-1]/dt)+1
    return {
        "dt_us": dt, "time_steps": steps,
        "kernel_stability_number": float(
            (bounds[0]*dt**2+2*bounds[1]*dt)/dx**2
        ),
        "node_updates": report["nodes"]*steps,
        "full_field_bytes_avoided": 8*report["nodes"]*steps,
    }


def _verify_inputs(manifest_inputs, input_map):
    overrides = {}
    if input_map is not None:
        overrides = json.loads(input_map.read_text())
        if not isinstance(overrides, dict) or any(
            not isinstance(value, str) or not value
            for value in overrides.values()
        ):
            raise ValueError("Grid input map must map input names to paths")
        unknown = overrides.keys() - manifest_inputs.keys()
        if unknown:
            raise ValueError(f"Unknown grid inputs: {', '.join(sorted(unknown))}")

    resolved = {}
    for key, item in manifest_inputs.items():
        path = (input_map.parent / overrides[key] if key in overrides
                else Path(item["path"]))
        verified = _verified(path.resolve(), item["sha256"])
        resolved[key] = {"path": str(verified), "sha256": item["sha256"]}
    return resolved


def _load_inputs(archive, manifest_path, input_map=None):
    manifest = json.loads(manifest_path.read_text())

    def load(relative):
        parts = Path(relative).parts
        matches = [h for p, h in manifest["artifacts"].items()
                   if Path(p).parts[-len(parts):] == parts]
        if len(matches) != 1:
            raise ValueError(f"Need one manifest digest for {relative}")
        return _verified(archive/relative, matches[0])

    summary = json.loads(load("summary.json").read_text())
    if summary["kind"] != "ramp_sampling" or summary["provenance"]["record"] != 10938:
        raise ValueError("Expected the S10938 sampling archive")
    resolved = _verify_inputs(manifest["inputs"], input_map)
    anchors = []
    for i in (3, 4, 5):
        report = json.loads(load(f"level-{i}/report.json").read_text())
        if report != summary["levels"][i-1]:
            raise ValueError(f"Summary and archive differ at level {i}")
        with np.load(load(f"level-{i}/traces.npz")) as data:
            anchors.append((report, dict(data)))
    with np.load(load("extended_reference.npz")) as reference:
        for _, data in anchors:
            np.testing.assert_array_equal(data["synthetic_C"],
                                          reference["subdivision_256_velocity"])
            np.testing.assert_array_equal(
                data["synthetic_time_us"], reference["time_us"],
            )
            np.testing.assert_array_equal(data["synthetic_indices"],
                                          reference["window_indices"])
    return summary, anchors, resolved


def run_reference_grid(archive, manifest, root, *, plan_only=False,
                       replay=False, input_map=None):
    """Run the bounded study or replay its least expensive new level."""
    if root.resolve().is_relative_to(archive.resolve()):
        raise ValueError("Use a separate destination")
    summary, anchors, resolved_inputs = _load_inputs(
        archive, manifest, input_map
    )
    anchor, saved = anchors[-1]
    time, c, idx = (saved[key] for key in (
        "synthetic_time_us", "synthetic_C", "synthetic_indices",
    ))
    spectral = anchor["configuration"]["spectral_diagnostic"]
    divisor = 270
    prepared = {ppw: _prepare(anchor, saved, ppw) for ppw in (16, *LEVELS)}
    prior_report, prior_arrays, _, _ = prepared[16]
    for key, values in prior_arrays.items():
        if key != "fd_simulation_time_us":
            np.testing.assert_array_equal(values, saved[key])
    assert prior_report["fd_profile_regions"] == anchor["fd_profile_regions"]

    specs = {str(ppw): _estimate(p[0], p[3], time, divisor)
             for ppw, p in prepared.items()}
    historical_steps = round(time[-1]/anchor["dt_us"])+1
    # Prior time comprises two extended and one short forward.
    baseline_rate = (
        anchor["nodes"]*(2*historical_steps+anchor["time_steps"])
        / anchor["paired_forward_seconds"]
    )
    for ppw, spec in specs.items():
        spec["estimated_seconds_from_16_ppw"] = spec["node_updates"]/baseline_rate
        spec["nodes"] = prepared[int(ppw)][0]["nodes"]
        if spec["kernel_stability_number"] > 1.:
            raise ValueError(f"Unstable planned common dt at {ppw} PPW")
    specs["64_at_previous_dt"] = _estimate(
        prepared[64][0], prepared[64][3], time, round(time[1]/anchor["dt_us"]),
    )
    next_report, _, _, next_bounds = _prepare(anchor, saved, 128)
    next_divisor = 4*divisor
    for label, rr, bounds in (
        ("128_optional", next_report, next_bounds),
        ("64_at_optional_clock", prepared[64][0], prepared[64][3]),
    ):
        spec = _estimate(rr, bounds, time, next_divisor)
        spec["nodes"] = rr["nodes"]
        spec["estimated_seconds_from_16_ppw"] = spec["node_updates"]/baseline_rate
        specs[label] = spec
    root.mkdir(parents=True, exist_ok=True)
    _write_json(root/"plan.json", {
        "limits": LIMITS, "divisor": divisor, "estimates": specs,
        "resolved_inputs": resolved_inputs,
    })
    if plan_only:
        return []
    results = []
    traces = {}

    def record(tag, report, fd, origin, extra):
        metrics, spectra = _diagnostics(time, fd, c, idx, spectral)
        row = {"tag": tag, "requested_ppw": report["requested_ppw"],
               "dx_cm": report["dx_cm"], "dt_us": report["dt_us"],
               "nodes": report["nodes"], "origin": origin,
               "fd_profile_regions": report["fd_profile_regions"],
               **metrics, **extra}
        results.append(row)
        traces[tag] = fd
        return row, spectra

    def run(ppw, count, tag):
        report, spatial, material, bound = prepared[ppw]
        estimate = _estimate(report, bound, time, count)
        resolved = {**report, **estimate, "requested_ppw": ppw}
        inputs = _receiver_inputs(
            resolved, {**spatial, "stf": saved["stf"],
                       "stf_time_us": saved["stf_time_us"],
                       "fd_source_samples": np.array([saved["fd_source_samples"][0]])},
            time, extended=True,
        )
        start = perf_counter()
        fd = _propagate(inputs, material)
        elapsed = perf_counter()-start
        row, spectra = record(tag, resolved, fd, "computed", {
            **estimate, "elapsed_seconds": elapsed,
            "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "operator_weights": resolved["operator_weights"],
        })
        np.savez_compressed(
            root/f"{tag}.npz", time_us=time, window_indices=idx, fd_velocity=fd,
            reference_velocity=c, residual=fd-c, **spectra,
            **{k: v for k, v in spatial.items() if k != "fd_simulation_time_us"},
            fd_simulation_time_us=inputs["simulation_time"],
            fd_source_samples=inputs["source_time_function"], stf=saved["stf"],
            stf_time_us=saved["stf_time_us"],
        )
        _write_json(root/f"{tag}.json", row)
        return row

    if replay:
        return [run(32, divisor, "32-common")]
    for old, data in anchors:
        np.testing.assert_array_equal(data["stf"], saved["stf"])
        np.testing.assert_array_equal(data["stf_time_us"], saved["stf_time_us"])
        for k in ("assembly", "layers", "configuration", "gain", "dt_us"):
            if old[k] != anchor[k]:
                raise ValueError(f"Inconsistent approved archive field: {k}")
        record(f"{old['requested_ppw']}-previous", old, data["synthetic_A"],
               "previous_clock", {
                   "time_steps": old["extended_time_steps"],
                   "relative_l2_to_finest_same_clock": _difference(
                       data["synthetic_A"], saved["synthetic_A"], idx,
                   ),
               })
    # The new controlled sequence begins at 32 PPW.
    spatial = [run(ppw, divisor, f"{ppw}-common") for ppw in LEVELS]
    for row in spatial:
        row["relative_l2_to_finest_same_clock"] = _difference(
            traces[row["tag"]], traces[spatial[-1]["tag"]], idx,
        )
    sensitivity = summary["reference_sensitivity"]["sum_of_sensitivities"]
    selected = None
    key = "waveform_relative_l2_norm"
    for i, row in enumerate(spatial):
        if not _passes(row[key], LIMITS["error"]):
            continue
        finer = spatial[i+1][key] if i+1 < len(spatial) else None
        ppw = row["requested_ppw"]
        half = run(ppw, 2*divisor, f"{ppw}-half-dt")
        change = _difference(traces[row["tag"]], traces[half["tag"]], idx)
        row["dt_halving_relative_l2"] = change
        row["finer_error"] = finer
        if _qualifies(row[key], change, sensitivity, finer):
            selected = row["tag"]
            break
    np.savez_compressed(root/"comparison.npz", time_us=time, window_indices=idx,
                        reference_velocity=c, **traces)
    _write_json(root/"summary.json", {
        "kind": "reference_grid", "limits": LIMITS, "selected": selected,
        "levels": results, "reference_sensitivity": summary["reference_sensitivity"],
        "archive_manifest": _fingerprint(manifest), "assembly": anchor["assembly"],
        "configuration": anchor["configuration"], "provenance": summary["provenance"],
        "resolved_inputs": resolved_inputs,
        "gain": anchor["gain"], "physical_regions": anchor["layers"],
    })
    fields = sorted(set().union(*(r.keys() for r in results))
                    - {"fd_profile_regions", "operator_weights"})
    with (root/"metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    return results
