"""Run refinement studies with the audited layered benchmark."""

import csv
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from lab_uw.validation.elastic.benchmark import _diagnostics, run_case
from lab_uw.validation.elastic.reference import Layer, free_response


def _point_reference(layers, arrays, step, gain, *, padding_factor=8,
                     laplace_shift_per_us=None):
    observed = arrays["time_us"]
    t = np.arange(int(np.ceil(observed[-1]/step)) + 1)*step
    source = np.interp(t, arrays["stf_time_us"], arrays["stf"],
                       left=0., right=0.)
    args = (
        layers, step, source, [0.], [layers[0].density_g_cm3/2],
        [sum(layer.thickness_cm for layer in layers)], [1.],
    )
    _, velocity, fft = free_response(
        *args, padding_factor=padding_factor,
        laplace_shift_per_us=laplace_shift_per_us,
    )
    return gain * np.interp(observed, t, velocity), fft


def _fixed_reference(report, arrays, step):
    """Resolve the same continuous point-force trace for all levels."""
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Reference time step must be positive and finite")
    start = perf_counter()
    layers = [Layer(**layer) for layer in report["layers"]]
    interval = arrays["window_indices"]

    def solve(dt):
        short, fft = _point_reference(
            layers, arrays, dt, report["gain"], padding_factor=4,
        )
        long, long_fft = _point_reference(
            layers, arrays, dt, report["gain"],
            laplace_shift_per_us=fft["laplace_shift_per_us"],
        )
        return long, short, [fft, long_fft]

    coarse, coarse_short, coarse_fft = solve(step)
    fine, fine_short, fine_fft = solve(step/2)
    norm = np.linalg.norm(fine[interval])
    sampling = np.linalg.norm((coarse-fine)[interval])/norm
    padding = max(np.linalg.norm((a-b)[interval])/norm for a, b in (
        (coarse, coarse_short), (fine, fine_short),
    ))
    return fine, coarse, {
        "dt_us": step/2,
        "comparison_dt_us": step,
        "point_force_coefficient": layers[0].density_g_cm3/2,
        "relative_l2_sampling_sensitivity": float(sampling),
        "relative_l2_padding_sensitivity": float(padding),
        "coarse_fft": coarse_fft,
        "fine_fft": fine_fft,
        "seconds": perf_counter() - start,
    }


def _operator_contract(report, *, source_amplitude=1.):
    """Check the nodal representation of both point operators."""
    operator = report["configuration"]["physics"]["source_receiver_config"]
    expected = {
        "source_normalization": "integral", "receiver_normalization": "sum",
        "spatial_boundary_mode": "truncate", "source_extension_cm": 0.,
        "receiver_extension_cm": 0., "source_amplitude": source_amplitude,
    }
    actual = report["operator_weights"]
    if any(operator.get(key) != value for key, value in expected.items()):
        raise ValueError("Campaign requires the declared endpoint operators")
    # Exact sinc zeros at integer offsets admit only roundoff here.
    tol = 1e-11
    first = report["layers"][0]
    density = first["left"]["density_g_cm3"] if "left" in first else (
        first["density_g_cm3"]
    )
    if not np.allclose(
        [actual["source_integral"], actual["receiver_sum"],
         actual["source_endpoint_force_coefficient"]],
        [1., 1., density/2],
        atol=tol, rtol=0,
    ):
        raise ValueError("The endpoint operator normalization changed")
    if max(actual["source_off_endpoint_l1_fraction"],
           actual["receiver_off_endpoint_l1_fraction"]) > tol:
        raise ValueError("The sampled operators are not endpoint points")


def _same_acquisition(level, anchor):
    a, b = level[1], anchor[1]
    for key in ("time_us", "window_indices", "stf", "stf_time_us"):
        np.testing.assert_array_equal(a[key], b[key])
    if level[0]["gain"] != anchor[0]["gain"]:
        raise ValueError("The gain changed within a comparison family")


def _trend(scales, errors, sensitivity, *, estimate_order=True):
    """Classify finite-grid trends and estimate slopes when resolved."""
    differences = np.diff(errors)
    down = differences < -sensitivity
    up = differences > sensitivity
    if np.all(down):
        classification = "decreasing_in_sample"
    elif np.any(up) and np.any(down):
        classification = "nonmonotonic"
    elif np.any(up):
        classification = "increases_present"
    elif np.any(down):
        classification = "decrease_with_unresolved_steps"
    else:
        classification = "changes_unresolved"
    orders = None
    if (
        estimate_order and len(errors) >= 3 and np.all(down)
        and min(errors) > sensitivity
    ):
        orders = [
            float(np.log(left/right)/np.log(coarse/fine))
            for coarse, fine, left, right in zip(
                scales, scales[1:], errors, errors[1:]
            )
        ]
    return {
        "classification": classification,
        "adjacent_observed_orders": orders,
        "asymptotic_regime_established": False,
    }


def _write_json(path, contents):
    path.write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n")


def _compare(report, arrays, name, reference):
    residual = arrays["fd_velocity"] - reference
    metrics, spectra = _diagnostics(
        arrays["time_us"], arrays["fd_velocity"], reference,
        arrays["window_indices"],
        report["configuration"]["spectral_diagnostic"],
    )
    report["comparisons"][name] = metrics
    arrays[f"{name}_velocity"] = reference
    arrays[f"{name}_residual_velocity"] = residual
    arrays.update({f"{name}_{key}": value for key, value in spectra.items()})


def _group(root, name, levels, *, axis, reference_dt, offsets=None,
           physical_reference=None, kind=None, source_amplitude=1.):
    if len(levels) < 3:
        raise ValueError(f"{name} requires at least three levels")
    # Each output family owns the products it adds to the cached cases.
    levels = [(dict(report), dict(arrays)) for report, arrays in levels]
    anchor = levels[-1]
    elastic = all(r["damping_cm2_us"] == 0. for r, _ in levels)
    fixed = offsets is None
    benchmark_sharp = "reference_velocity" in anchor[1]
    for report, arrays in levels:
        _operator_contract(report, source_amplitude=source_amplitude)
        _same_acquisition((report, arrays), anchor)
        if not fixed and any(
            report[key] != anchor[0][key] for key in ("dx_cm", "dt_us")
        ):
            raise ValueError("The interface translation changed the FD grid")
        if fixed and (
            report["layers"] != anchor[0]["layers"]
            or report["assembly"] != anchor[0]["assembly"]
        ):
            raise ValueError("The physical model changed across resolutions")
        if report["damping_cm2_us"] != anchor[0]["damping_cm2_us"]:
            raise ValueError("The damping changed across resolutions")
        if axis == "dt_us":
            for key in ("fd_x_cm", "fd_model_velocity_cm_us",
                        "fd_model_density_g_cm3", "fd_model_damping_cm2_us",
                        "fd_source_spatial_weights",
                        "fd_receiver_spatial_weights"):
                np.testing.assert_array_equal(arrays[key], anchor[1][key])
    scales = [r[axis] for r, _ in levels] if axis else None
    if scales and np.any(np.diff(scales) >= 0.):
        raise ValueError(f"{name} must have distinct decreasing {axis}")
    reference = physical_reference
    if reference is None and elastic and fixed:
        reference = _fixed_reference(*anchor, reference_dt)
    for index, (report, arrays) in enumerate(levels):
        report["comparisons"] = {}
        if elastic or reference is not None:
            physical, coarse, uncertainty = reference or _fixed_reference(
                report, arrays, reference_dt,
            )
            report["fixed_physical_reference"] = uncertainty
            arrays["physical_reference_coarse_velocity"] = coarse
            _compare(report, arrays, "physical_reference", physical)
        if benchmark_sharp:
            _compare(report, arrays, "operator_matched_sharp",
                     arrays["reference_velocity"])
            _compare(report, arrays, "face_diagnostic",
                     arrays["reference_face_modulus_diagnostic_velocity"])
        if fixed:
            _compare(report, arrays, "finest_fd", anchor[1]["fd_velocity"])
        else:
            report["interface_translation_cm"] = offsets[index]
        directory = root / name / f"level-{index + 1}"
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory / "traces.npz", **arrays)
        _write_json(directory / "report.json", report)

    trend = None
    if reference is not None and fixed:
        uncertainty = reference[2]
        errors = [
            r["comparisons"]["physical_reference"]["waveform_relative_l2_norm"]
            for r, _ in levels
        ]
        trend = _trend(
            scales, errors, uncertainty["relative_l2_sampling_sensitivity"]
            + uncertainty["relative_l2_padding_sensitivity"]
            + uncertainty.get("relative_l2_spatial_sensitivity", 0.),
            estimate_order=(
                axis == "dx_cm"
                and uncertainty.get("reference_sensitivity_target_met", True)
            ),
        )
    if kind is None:
        if not fixed:
            kind = "interface_sensitivity"
        elif elastic:
            kind = "elastic_reference_comparison"
        else:
            kind = "kv_grid_self_consistency"
    return {
        "name": name,
        "kind": kind,
        "axis": axis,
        "trend_against_physical_reference": trend,
        "levels": [r for r, _ in levels],
    }


def _spatial(benchmark, wave, ppw):
    return run_case({**benchmark, "points_per_wavelength": ppw}, wave)


def _homogeneous(benchmark, wave):
    cfg = deepcopy(benchmark)
    case = cfg["cases"][wave]
    speeds = case["velocities_cm_us"]
    case["grid_velocity_limits_cm_us"] = [min(speeds), max(speeds)]
    case["velocities_cm_us"] = [speeds[0]]*5
    cfg["densities_g_cm3"] = [cfg["densities_g_cm3"][0]]*5
    return cfg


def _translate(benchmark, offset):
    lengths = benchmark["thicknesses_cm"].copy()
    lengths[0] += offset
    lengths[-1] -= offset
    return {**benchmark, "thicknesses_cm": lengths}


def run_campaign(path, root):
    """Run elastic checks first, then KV self-consistency separately."""
    cfg = json.loads(path.read_text())
    benchmark = json.loads((path.parent / cfg["benchmark"]).read_text())
    reference_dt = cfg["reference_dt_us"]
    groups = []
    for wave in ("p", "s"):
        levels = {
            ppw: _spatial(benchmark, wave, ppw)
            for ppw in cfg["spatial_ppw"]
        }
        groups.append(_group(root, f"{wave}-layered", list(levels.values()),
                             axis="dx_cm", reference_dt=reference_dt))
        uniform = _homogeneous(benchmark, wave)
        groups.append(_group(
            root, f"{wave}-homogeneous",
            [_spatial(uniform, wave, ppw) for ppw in levels],
            axis="dx_cm", reference_dt=reference_dt,
        ))
        fixed_ppw = cfg["temporal_ppw"]
        at_dx = {**benchmark, "points_per_wavelength": fixed_ppw}
        temporal = [
            levels[fixed_ppw] if factor == 1 else
            run_case(at_dx, wave, time_bound_factor=factor)
            for factor in cfg["temporal_upper_bound_factors"]
        ]
        groups.append(_group(root, f"{wave}-temporal", temporal,
                             axis="dt_us", reference_dt=reference_dt))
        ppw = cfg["interface_ppw"]
        anchor = levels[ppw]
        offsets = [
            anchor[0]["dx_cm"]*x for x in cfg["interface_translations_cells"]
        ]
        sensitivity = [
            _spatial(_translate(benchmark, offset), wave, ppw)
            if offset else anchor for offset in offsets
        ]
        groups.append(_group(
            root, f"{wave}-interfaces", sensitivity, axis=None,
            offsets=offsets, reference_dt=reference_dt,
        ))

    kv = cfg["kv"]
    wave = kv["polarization"]
    dissipative = deepcopy(benchmark)
    dissipative["cases"][wave]["damping_cm2_us"] = kv["damping_cm2_us"]
    if not any(kv["damping_cm2_us"]):
        raise ValueError("The KV case requires nonzero damping")
    groups.append(_group(
        root, f"{wave}-kv",
        [_spatial(dissipative, wave, ppw) for ppw in kv["spatial_ppw"]],
        axis="dx_cm", reference_dt=reference_dt,
    ))
    summary = {"campaign": cfg, "groups": groups}
    _write_json(root / "summary.json", summary)
    _write_table(root / "metrics.csv", groups)
    return summary


def _write_table(path, groups):
    rows = []
    for group in groups:
        for index, level in enumerate(group["levels"], 1):
            for label, metrics in level["comparisons"].items():
                rows.append({
                    "group": group["name"], "level": index,
                    "comparison": label,
                    **{key: level.get(key) for key in (
                        "requested_ppw", "dx_cm", "dt_us", "nodes",
                        "time_steps", "scheduler_cfl_squared_indicator",
                        "material_cfl_squared_indicator", "fd_seconds",
                        "reference_seconds_including_padding_checks",
                        "interface_translation_cm",
                    )},
                    **{
                        key: level.get("fixed_physical_reference", {}).get(key)
                        for key in ("relative_l2_sampling_sensitivity",
                                    "relative_l2_padding_sensitivity",
                                    "relative_l2_spatial_sensitivity")
                    },
                    **metrics,
                })
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
