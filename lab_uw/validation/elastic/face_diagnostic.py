"""Compare S10938 with layers preserving DDS face coefficients."""

import csv
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from lab_uw.modeling.fd1d import _material_face_coefficients
from lab_uw.validation.elastic.benchmark import _face_bridge
from lab_uw.validation.elastic.convergence import (
    _fixed_reference, _operator_contract, _write_json,
)
from lab_uw.validation.elastic.operational import _fingerprint
from lab_uw.validation.elastic.ramp_sampling import (
    FIELDS, _propagate, _receiver_inputs, _save_window, _verified,
)

PAIRS = {"FD-C": ("FD", "C"), "FD-D": ("FD", "D"), "D-C": ("D", "C")}


def _face_profile(dx, velocity, density, damping):
    """Merge identical bridges across consecutive node intervals."""
    _, _, modulus, viscosity = _material_face_coefficients(
        velocity, damping, density,
    )
    face_rho = (density[:-1]+density[1:])/2
    coefficients = np.stack((face_rho, modulus, viscosity), axis=1)
    start = np.r_[0, 1+np.flatnonzero(
        np.any(coefficients[1:] != coefficients[:-1], axis=1)
    )]
    counts = np.diff(np.r_[start, len(coefficients)])
    layers = [
        _face_bridge(n*dx, *coefficients[i]) for i, n in zip(start, counts)
    ]
    volumes = np.full(density.size, dx)
    volumes[[0, -1]] *= .5
    return layers, {
        "node_control_volume_cm": volumes,
        "node_mass_per_area_g_cm2": density*volumes,
        "face_density_g_cm3": face_rho,
        "face_modulus_g_cm_us2": modulus,
        "face_viscosity_g_cm_us": viscosity,
    }


def _comparison(output, tag, time, idx, traces, spectral):
    metrics = _save_window(
        output, tag, time, idx, traces, spectral, pairs=PAIRS,
        residual_terms=("FD-D", "D-C"),
    )
    fd_c, fd_d, d_c = (output[f"{tag}_{k}_residual"] for k in PAIRS)
    c_squared = float(traces["C"][idx] @ traces["C"][idx])
    cross = 2*float(fd_d @ d_c)/c_squared
    relation = metrics["residual_relation"]
    for label, r in zip(PAIRS, (fd_c, fd_d, d_c)):
        relation[f"{label}_squared_norm_over_C_squared"] = float(r @ r)/c_squared
    relation["twice_dot_product_over_C_squared"] = cross
    return metrics


def _check_forward(report, saved, material, variant):
    """Replay both clocks through the DDS kernel."""
    for label, extended in (("operational", False), ("synthetic", True)):
        inputs = _receiver_inputs(
            report, saved, saved[f"{label}_time_us"], extended=extended,
        )
        np.testing.assert_array_equal(
            _propagate(inputs, material), saved[f"{label}_{variant}"],
        )


def run_face_diagnostic(archive, manifest_path, root):
    """Use the approved S10938 ramp-sampling artifacts for FD and C."""
    if root.resolve().is_relative_to(archive.resolve()):
        raise ValueError("Output must be separate from the approved archive")
    manifest = json.loads(manifest_path.read_text())
    artifacts = manifest["artifacts"]

    def verified(relative):
        matches = [digest for path, digest in artifacts.items()
                   if Path(path).parts[-len(relative.parts):] == relative.parts]
        if len(matches) != 1:
            raise ValueError(f"Need one approved digest for {relative}")
        return _verified(archive/relative, matches[0])

    resolved = json.loads(verified(Path("summary.json")).read_text())
    if resolved["kind"] != "ramp_sampling" or resolved["provenance"]["record"] != 10938:
        raise ValueError("Expected the S10938 ramp sampling archive")
    for entry in manifest["inputs"].values():
        _verified(Path(entry["path"]), entry["sha256"])
    predecessor = manifest["archive_manifest"]
    _verified(Path(predecessor["path"]), predecessor["sha256"])
    with np.load(verified(Path("extended_reference.npz"))) as data:
        reference = data["subdivision_256_velocity"]
    spectral = resolved["levels"][0]["configuration"]["spectral_diagnostic"]
    root.mkdir(parents=True, exist_ok=True)
    results = []
    rows = []
    for i in (1, 3, 4, 5):
        folder = Path(f"level-{i}")
        report = json.loads(verified(folder/"report.json").read_text())
        if report != resolved["levels"][i-1]:
            raise ValueError(f"Summary and level report differ at {folder}")
        with np.load(verified(folder/"traces.npz")) as data:
            saved = dict(data)
        np.testing.assert_array_equal(saved["synthetic_C"], reference)
        dx = report["dx_cm"]
        time = saved["synthetic_time_us"]
        if (time[-1] != 40. or saved["extended_fd_simulation_time_us"][-1] != 40.
                or report["fd_trace_scale"] != 1.):
            raise ValueError("Expected 40 µs and fixed unit trace scaling")
        _operator_contract(report, source_amplitude=report["gain"])
        level = {"archive_level": i, **{k: report[k] for k in (
            "requested_ppw", "dx_cm", "dt_us", "nodes", "gain", "configuration",
            "extended_time_steps", "fd_profile_regions",
        )}, "variants": {}}
        for variant in ("A", "B"):
            output = {k: v for k, v in saved.items() if k.startswith(
                ("stf", "fd_x", "fd_source", "fd_receiver", "fd_simulation",
                 "extended_fd", "continuous_")
            )}
            material = tuple(saved[f"{variant}_{k}"] for k in FIELDS)
            layers, coefficients = _face_profile(dx, *material)
            for k in ("face_modulus_g_cm_us2", "face_viscosity_g_cm_us"):
                np.testing.assert_array_equal(coefficients[k], saved[f"{variant}_{k}"])
            np.testing.assert_allclose(
                sum(layer.thickness_cm for layer in layers),
                saved["fd_x_cm"][-1], atol=1e-13, rtol=0.,
            )
            np.testing.assert_allclose(
                sum(layer.thickness_cm*layer.density_g_cm3 for layer in layers),
                coefficients["node_mass_per_area_g_cm2"].sum(),
                atol=1e-12, rtol=0.,
            )
            if i == 1:
                _check_forward(report, saved, material, variant)
            output.update(coefficients)
            output.update(dict(zip(FIELDS, material)))
            output["source_force_weights"] = (output["node_mass_per_area_g_cm2"]
                                              * saved["fd_source_spatial_weights"])
            layers = [asdict(layer) for layer in layers]
            d, coarse, sensitivity = _fixed_reference(
                {"layers": layers, "gain": report["gain"]},
                {**saved, "time_us": time,
                 "window_indices": saved["synthetic_indices"]}, .002,
            )
            output["coarse_diagnostic_velocity"] = coarse
            detail = {"layers": layers, "sensitivity": sensitivity, "windows": {}}
            for tag in ("synthetic", "global", "local"):
                label = "synthetic" if tag == "synthetic" else "operational"
                observed = saved[f"{label}_time_us"]
                diagnostic = d[:len(observed)]
                np.testing.assert_array_equal(observed, time[:len(observed)])
                traces = {"FD": saved[f"{label}_{variant}"],
                          "C": saved[f"{label}_C"], "D": diagnostic}
                output[f"{label}_time_us"] = observed
                for name, trace in traces.items():
                    output[f"{label}_{name}"] = trace
                metrics = _comparison(
                    output, tag, observed, saved[f"{tag}_indices"], traces, spectral,
                )
                detail["windows"][tag] = metrics
                for pair in PAIRS:
                    rows.append(dict(
                        level=i, variant=variant, window=tag, pair=pair,
                        **{k: level[k] for k in ("requested_ppw", "dx_cm", "dt_us")},
                        **metrics[pair],
                    ))
            target = root/f"level-{i}-{variant}"
            target.mkdir(exist_ok=True)
            np.savez_compressed(target/"traces.npz", **output)
            level["variants"][variant] = detail
        results.append(level)
    summary = {
        "kind": "face_diagnostic", "levels": results,
        "provenance": resolved["provenance"],
        "archive_manifest": _fingerprint(manifest_path),
        "physical_regions": resolved["physical_regions"],
        "window_us": resolved["window_us"],
        "reference_sensitivity": resolved["reference_sensitivity"],
        "diagnostic": "Continuum face bridges with instantaneous velocity",
    }
    _write_json(root/"summary.json", summary)
    with (root/"metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return summary
