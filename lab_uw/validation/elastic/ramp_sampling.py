"""Change only ramp samples in a paired DDS forward experiment."""

import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from lab_uw.modeling.fd1d import _material_face_coefficients
from lab_uw.modeling.forward import propagate_receiver_trace
from lab_uw.validation.elastic.benchmark import _diagnostics
from lab_uw.validation.elastic.convergence import _operator_contract, _write_json
from lab_uw.validation.elastic.operational import _fingerprint
from lab_uw.validation.elastic.ramps import Material, Region, _ramp_reference

FIELDS = ("velocity_cm_us", "density_g_cm3", "damping_cm2_us")
PAIRS = {"A-C": ("A", "C"), "B-C": ("B", "C"), "A-B": ("A", "B")}
LEVELS = (
    ("global-temporal/level-1", 4),
    ("global-temporal/level-2", 4),
    ("global-temporal/level-3", 4),
    ("global-spatial/level-2", 8),
    ("global-spatial/level-3", 16),
)


def _verified(path, expected):
    if _fingerprint(path)["sha256"] != expected:
        raise ValueError(f"Digest mismatch: {path}")
    return path


def _archive_files(archive, manifest):
    artifacts = [(Path(name).parts, digest)
                 for name, digest in manifest["artifacts"].items()]
    for relative in ("summary.json", "independent_reference.npz", *(
        f"{level}/{name}"
        for level, _ in LEVELS for name in ("report.json", "traces.npz")
    )):
        path = archive/relative
        matches = [
            digest for parts, digest in artifacts
            if parts[-len(Path(relative).parts):] == Path(relative).parts
        ]
        if len(matches) != 1:
            raise ValueError(f"Manifest needs a unique digest for {relative}")
        _verified(path, matches[0])


def _sample_ramps(regions, x, ordinal, partition):
    """Copy material arrays and replace the DDS ramp samples."""
    physical = tuple(values.copy() for values in ordinal)
    mask = np.zeros(x.size, dtype=bool)
    start = 0
    bounds = np.r_[0., np.cumsum([region.length_cm for region in regions])]
    for i, region in enumerate(regions):
        entry = partition[region.name]
        count = entry["nodes"]
        indices = slice(start, start+count)
        nodes = x[indices]
        if count and (nodes[0] != entry["first_cm"] or
                      nodes[-1] != entry["last_cm"]):
            raise ValueError(f"Wrong archived DDS membership for {region.name}")
        start += count
        if region.left == region.right:
            continue
        fraction = (nodes-bounds[i])/region.length_cm
        roundoff = 16*np.finfo(float).eps*bounds[-1]/region.length_cm
        if np.any((fraction < -roundoff) | (fraction > 1+roundoff)):
            raise ValueError(f"DDS ramp nodes outside {region.name}")
        mask[indices] = True
        for values, samples in zip(physical, region.sample(
            np.clip(fraction, 0., 1.)
        ), strict=True):
            values[indices] = samples
    # The rightmost surface can be one ulp beyond the nominal partition.
    endpoint_roundoff = (start == x.size-1
                         and abs(x[-1]-bounds[-1])
                         <= 16*np.finfo(float).eps*bounds[-1])
    if (start != x.size and not endpoint_roundoff) or any(
        entry["nodes"] for name, entry in partition.items()
        if name not in {region.name for region in regions}
    ):
        raise ValueError("DDS partition differs from the reference geometry")
    return physical, mask


def _receiver_inputs(report, archived, time, *, extended):
    clock = archived["fd_simulation_time_us"]
    source = archived["fd_source_samples"]
    if extended:
        dt = report["dt_us"]
        steps = round(time[-1]/dt)
        if not np.isclose(time[-1], steps*dt, rtol=0., atol=1e-12):
            raise ValueError("Extended acquisition must end on the FD clock")
        clock = np.arange(steps+1)*dt
        source = np.interp(
            clock, archived["stf_time_us"], report["gain"]*archived["stf"],
            left=0., right=0.,
        )
        np.testing.assert_array_equal(source[:len(archived["fd_source_samples"])],
                                      archived["fd_source_samples"])
    physics = report["configuration"]["physics"]
    if physics["absorbing"] or physics["boundary_condition"] != "free":
        raise ValueError("Expected free nonabsorbing S10938 boundaries")
    return {
        "num_x": report["nodes"], "dx": report["dx_cm"],
        "num_t": len(clock), "dt": report["dt_us"],
        "simulation_time": clock, "observed_time": time,
        "source_spatial_function": archived["fd_source_spatial_weights"],
        "source_time_function": source,
        "receiver_spatial_function": archived["fd_receiver_spatial_weights"],
        "boundary_condition": physics["boundary_condition"],
        "boundary_impedance": None,
        "source_injection": physics["source_injection"],
        "receiver_quantity": physics["receiver_quantity"],
        "store_wavefield": False,
    }


def _propagate(inputs, material):
    return propagate_receiver_trace(
        **inputs, velocity_model=material[0],
        density_model=material[1], damping_model=material[2],
    )[0]


def _save_window(arrays, tag, time, indices, traces, spectral, *, pairs=PAIRS,
                 residual_terms=("B-C", "A-B")):
    metrics = {}
    for pair, (lhs, rhs) in pairs.items():
        a, b = traces[lhs], traces[rhs]
        values, spectra = _diagnostics(time, a, b, indices, spectral)
        values["lhs_to_rhs_rms_ratio"] = values.pop("fd_to_reference_rms_ratio")
        values["lhs_minus_rhs_phase_slope_delay_us"] = values.pop(
            "fd_minus_reference_phase_slope_delay_us"
        )
        metrics[pair] = values
        arrays[f"{tag}_{pair}_residual"] = (a-b)[indices]
        for name, data in spectra.items():
            arrays[f"{tag}_{pair}_{name}"] = data
    bc, ab = (arrays[f"{tag}_{k}_residual"] for k in residual_terms)
    denominator = np.linalg.norm(bc)*np.linalg.norm(ab)
    metrics["residual_relation"] = {
        "dot_product": float(bc@ab),
        "cosine": float((bc@ab)/denominator) if denominator else None,
    }
    arrays[f"{tag}_indices"] = indices
    return metrics


def run_sampling(archive, manifest_path, root):
    """Reuse the verified acquisitions and extend their clocks."""
    if root.resolve().is_relative_to(archive.resolve()):
        raise ValueError("Output must be separate from the source archive")
    manifest = json.loads(manifest_path.read_text())
    _archive_files(archive, manifest)
    summary = json.loads((archive/"summary.json").read_text())
    provenance = summary["provenance"]
    if provenance["record"] != 10938:
        raise ValueError("This experiment requires the S10938 benchmark")
    for label in ("control", "acquisition", "mechanics", "block_metadata",
                  "source"):
        entry = manifest["inputs"][label]
        if entry["sha256"] != provenance[label]["sha256"]:
            raise ValueError(f"Manifest and benchmark differ for {label}")
        _verified(Path(provenance[label]["path"]), entry["sha256"])
    config = summary["benchmark"]
    regions = [
        Region(r["name"], r["length_cm"], Material(**r["left"]),
               Material(**r["right"]))
        for r in summary["physical_regions"]
    ]
    with np.load(archive/"independent_reference.npz") as saved:
        original = dict(saved)
    short_time = original["time_us"]
    time = np.arange(round(40./short_time[1])+1)*short_time[1]
    np.testing.assert_array_equal(time[:len(short_time)], short_time)
    index = np.flatnonzero((time >= 20.) & (time <= 28.))
    spectral = summary["resolved_forward"]["spectral_diagnostic"]
    counts = config["reference_subdivisions_per_ramp"]
    gain = provenance["source_amplitude"]
    reference, reference_arrays = _ramp_reference(
        regions, {**original, "time_us": time, "window_indices": index},
        gain, config["reference_dt_us"], counts[-3:],
        config["reference_relative_l2_sensitivity_target"],
    )
    c_long, _, sensitivity = reference
    c_short = original[f"subdivision_{counts[-1]}_velocity"]
    np.testing.assert_allclose(c_long[:len(short_time)], c_short,
                               rtol=2e-7, atol=2e-10)
    root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root/"extended_reference.npz", **{
        name: data for name, data in reference_arrays.items()
        if np.shape(data) == time.shape or name in ("time_us", "window_indices")
    })
    controls = {"synthetic": time, "global": short_time, "local": short_time}
    rows = []
    audit_window = np.flatnonzero((time >= 20.) & (time <= 30.))
    for number, (level, ppw) in enumerate(LEVELS, 1):
        directory = archive/level
        report = json.loads((directory/"report.json").read_text())
        with np.load(directory/"traces.npz") as loaded:
            arrays = dict(loaded)
        if (report["requested_ppw"] != ppw or report["gain"] != gain
                or report["fd_trace_scale"] != 1.
                or report["layers"] != summary["physical_regions"]
                or report["configuration"] != summary["resolved_forward"]):
            raise ValueError(f"Inconsistent benchmark inputs at {level}")
        _operator_contract(report, source_amplitude=gain)
        for name in ("stf", "stf_time_us", "time_us", "global_window_indices",
                     "local_window_indices"):
            np.testing.assert_array_equal(arrays[name], original[name])
        ordinal = tuple(arrays[f"fd_model_{field}"] for field in FIELDS)
        if number == 1:
            nominal_x = arrays["fd_x_cm"]
            nominal_material = ordinal
            nominal_dt = report["dt_us"]
        if number <= 3:
            np.testing.assert_array_equal(arrays["fd_x_cm"], nominal_x)
            np.testing.assert_array_equal(ordinal, nominal_material)
            if number > 1 and report["dt_us"] >= rows[-1]["dt_us"]:
                raise ValueError("Temporal control requires a decreasing dt")
        if number == 2:
            np.testing.assert_allclose(report["dt_us"], nominal_dt/2)
        if number >= 4 and (report["dt_us"] != rows[2]["dt_us"]
                            or report["dx_cm"] >= rows[-1]["dx_cm"]):
            raise ValueError("Spatial control requires fixed dt and decreasing dx")
        physical, mask = _sample_ramps(
            regions, arrays["fd_x_cm"], ordinal, report["fd_profile_regions"],
        )
        np.testing.assert_array_equal(mask,
                                      arrays["continuous_ramp_mask_on_fd_nodes"])
        started = perf_counter()
        common = _receiver_inputs(report, arrays, time, extended=True)
        a_long = _propagate(common, ordinal)
        b_long = _propagate(common, physical)
        short = _receiver_inputs(report, arrays, short_time, extended=False)
        a_short = arrays["fd_velocity"]
        b_short = _propagate(short, physical)
        for long, short_trace in ((a_long, a_short), (b_long, b_short)):
            np.testing.assert_allclose(
                long[:len(short_time)-1], short_trace[:-1],
                rtol=2e-7, atol=2e-10,
            )
        report["paired_forward_seconds"] = perf_counter()-started
        traces = {
            "synthetic": dict(A=a_long, B=b_long, C=c_long),
            "global": dict(A=a_short, B=b_short, C=c_short),
            "local": dict(A=a_short, B=b_short, C=c_short),
        }
        windows = {"synthetic": index, **{
            tag: arrays[f"{tag}_window_indices"] for tag in ("global", "local")
        }}
        result = {key: value for key, value in arrays.items() if key.startswith(
            ("fd_", "stf", "continuous_")
        )}
        result.update(
            operational_time_us=short_time, synthetic_time_us=time,
            extended_fd_simulation_time_us=common["simulation_time"],
            extended_fd_source_samples=common["source_time_function"],
        )
        for tag, material in (("A", ordinal), ("B", physical)):
            for field, data, baseline in zip(FIELDS, material, ordinal):
                result[f"{tag}_{field}"] = data
                if tag == "B":
                    result[f"B_minus_A_{field}"] = data-baseline
            _, _, modulus, viscosity = _material_face_coefficients(
                material[0], material[2], material[1],
            )
            result[f"{tag}_face_modulus_g_cm_us2"] = modulus
            result[f"{tag}_face_viscosity_g_cm_us"] = viscosity
        result["B_minus_A_c2_cm2_us2"] = physical[0]**2-ordinal[0]**2
        report["ramp_only_profile_relative_l2_norm"] = {
            "A": report["material_sampling_ramp_only_relative_l2"],
            "B": {name: float(np.linalg.norm(sample[mask]-truth[mask]) /
                              np.linalg.norm(truth[mask]))
                  for name, sample, truth in zip(
                      ("c2", "density", "nu"),
                      (physical[0]**2, *physical[1:]),
                      (arrays[f"continuous_{prop}_on_fd_nodes"]
                       for prop in ("c2", "density", "nu")),
                  )},
        }
        report["windows"] = {}
        for tag, acquisition in controls.items():
            report["windows"][tag] = _save_window(
                result, tag, acquisition, windows[tag], traces[tag], spectral,
            )
        for tag, waveforms in (("operational", traces["global"]),
                               ("synthetic", traces["synthetic"])):
            for name, trace in waveforms.items():
                result[f"{tag}_{name}"] = trace
        report["synthetic_packet_containment"] = {
            name: {
                "peak_time_us_in_20_to_30": float(time[audit_window[
                    np.argmax(np.abs(trace[audit_window]))
                ]]),
                "energy_fraction_20_to_28_of_20_to_30": float(
                    np.sum(trace[index]**2)/np.sum(trace[audit_window]**2)
                ),
            }
            for name, trace in traces["synthetic"].items()
        }
        report["extended_time_steps"] = common["num_t"]
        report["source_archive_level"] = level
        folder = root/f"level-{number}"
        folder.mkdir(exist_ok=True)
        np.savez_compressed(folder/"traces.npz", **result)
        _write_json(folder/"report.json", report)
        rows.append(report)
    output = {
        "kind": "ramp_sampling", "provenance": provenance,
        "archive_manifest": _fingerprint(manifest_path),
        "physical_regions": summary["physical_regions"],
        "window_us": {tag: controls[tag][idx[[0, -1]]].tolist()
                      for tag, idx in windows.items()},
        "extended_duration_us": float(time[-1]),
        "reference_sensitivity": sensitivity, "levels": rows,
    }
    _write_json(root/"summary.json", output)
    with (root/"metrics.csv").open("w", newline="") as stream:
        writer = None
        for report in rows:
            for window, comparisons in report["windows"].items():
                for pair in PAIRS:
                    row = {"level": report["source_archive_level"],
                           **{key: report[key] for key in (
                               "requested_ppw", "dx_cm", "dt_us")},
                           "window": window, "pair": pair, **comparisons[pair]}
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
    return output
