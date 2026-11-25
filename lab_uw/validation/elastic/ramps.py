"""Independent reference refinement for the continuous DDS ramps."""

from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from time import perf_counter

import numpy as np

from lab_uw.validation.elastic.benchmark import _acquisition
from lab_uw.validation.elastic.convergence import (
    _group, _point_reference, _spatial, _write_json, _write_table,
)
from lab_uw.validation.elastic.reference import Layer


@dataclass(frozen=True)
class Material:
    speed_cm_us: float
    density_g_cm3: float
    damping_cm2_us: float = 0.


@dataclass(frozen=True)
class Region:
    name: str
    length_cm: float
    left: Material
    right: Material

    def sample(self, fractions):
        """Evaluate the ramp with affine c², density and nu."""
        left, right = self.left, self.right

        def mix(a, b):
            return (1-fractions)*a + fractions*b

        return (
            np.sqrt(mix(left.speed_cm_us**2, right.speed_cm_us**2)),
            mix(left.density_g_cm3, right.density_g_cm3),
            mix(left.damping_cm2_us, right.damping_cm2_us),
        )

    def layers(self, subdivisions):
        count = 1 if self.left == self.right else subdivisions
        fractions = (np.arange(count) + .5)/count
        yield from (
            Layer(self.length_cm/count, c, rho, nu)
            for c, rho, nu in zip(*self.sample(fractions))
        )


def ramp_regions(config, wave):
    """Build nine regions from nominal thicknesses and materials."""
    s1, g1, centre, g2, s2 = config["thicknesses_cm"]
    w = config["ramp_width_cm"]
    if not 0 < w < min(s1, centre/2, s2) or min(g1, g2) <= 0.:
        raise ValueError("Four positive ramps must fit in the three blocks")
    case = config["cases"][wave]
    damping = case.get("damping_cm2_us", [0., 0.])
    materials = [
        Material(*values) for values in zip(
            case["velocities_cm_us"], config["densities_g_cm3"],
            [0., damping[0], 0., damping[1], 0.], strict=True,
        )
    ]
    a, b, c, d, e = materials
    return [
        Region("side_block_1", s1-w, a, a),
        Region("groove_sb1", w, a, b),
        Region("gouge_1", g1, b, b),
        Region("groove_cb1", w, b, c),
        Region("central_block", centre-2*w, c, c),
        Region("groove_cb2", w, c, d),
        Region("gouge_2", g2, d, d),
        Region("groove_sb2", w, d, e),
        Region("side_block_2", s2-w, e, e),
    ]


def _ramp_reference(regions, arrays, gain, step, counts, target):
    """Refine the independent reference before propagating DDS."""
    if not 0. < step < np.inf or not 0. < target < np.inf:
        raise ValueError("Invalid reference step or sensitivity target")
    if len(counts) < 3 or any(
        not isinstance(n, int) or isinstance(n, bool) or n < 1 for n in counts
    ) or any(b != 2*a for a, b in zip(counts, counts[1:])):
        raise ValueError("Use at least three reference subdivision doublings")
    began = perf_counter()
    index = arrays["window_indices"]
    # Keep the causal shift fixed across layer, time and padding sweeps.
    shift = 6. / arrays["time_us"][-1]

    def solve(layers, dt, padding=8):
        return _point_reference(
            layers, arrays, dt, gain, padding_factor=padding,
            laplace_shift_per_us=shift,
        )

    saved = dict(arrays)
    rows = []
    previous = None
    for divisions in counts:
        layers = [layer for region in regions
                  for layer in region.layers(divisions)]
        velocity, fft = solve(layers, step/2)
        if previous is not None:
            change = np.linalg.norm((velocity-previous)[index])
            relative = float(change/np.linalg.norm(velocity[index]))
        else:
            relative = None
        rows.append({
            "subdivisions_per_ramp": divisions,
            "homogeneous_layers": len(layers),
            "relative_l2_from_previous": relative, "fft": fft,
        })
        saved[f"subdivision_{divisions}_velocity"] = velocity
        previous = velocity

    coarse_time, coarse_fft = solve(layers, step)
    short, short_fft = solve(layers, step/2, padding=4)
    saved["coarse_time_velocity"] = coarse_time
    saved["short_period_velocity"] = short
    norm = np.linalg.norm(velocity[index])
    spatial = rows[-1]["relative_l2_from_previous"]
    temporal = float(np.linalg.norm((velocity-coarse_time)[index])/norm)
    padding = float(np.linalg.norm((velocity-short)[index])/norm)
    decreasing = spatial < rows[-2]["relative_l2_from_previous"]
    combined = spatial + temporal + padding
    uncertainty = {
        "dt_us": step/2,
        "comparison_dt_us": step,
        "relative_l2_spatial_sensitivity": spatial,
        "relative_l2_sampling_sensitivity": temporal,
        "relative_l2_padding_sensitivity": padding,
        "sum_of_sensitivities": combined,
        "sensitivity_target": target,
        "last_spatial_difference_decreased": decreasing,
        "reference_sensitivity_target_met": decreasing and combined <= target,
        "refinement": rows,
        "coarse_time_fft": coarse_fft,
        "short_period_fft": short_fft,
        "seconds": perf_counter() - began,
    }
    return (velocity, coarse_time, uncertainty), saved


def run_ramps(path, root):
    """Run the controlled P/S elastic and S Kelvin–Voigt ramp series."""
    cfg = json.loads(path.read_text())
    benchmark = json.loads((path.parent / cfg["benchmark"]).read_text())
    benchmark["interfaces"] = "ramps"
    benchmark["ramp_width_cm"] = cfg["ramp_width_cm"]
    # Uniform identical gouges, kept fixed throughout and across grids.
    density = benchmark["densities_g_cm3"]
    density[3] = density[1]
    groups = []
    for name, spec in cfg["cases"].items():
        wave = spec["polarization"]
        case = deepcopy(benchmark)
        speeds = case["cases"][wave]["velocities_cm_us"]
        speeds[3] = speeds[1]
        damping = spec.get("damping_cm2_us", 0.)
        case["cases"][wave]["damping_cm2_us"] = [damping, damping]
        regions = ramp_regions(case, wave)
        time, interval, stf = _acquisition(case, wave)
        reference, saved = _ramp_reference(regions, {
            "time_us": time, "window_indices": interval,
            "stf_time_us": stf.metadata["time_ax_waveform"],
            "stf": stf.waveform_data,
        }, case["gain"], cfg["reference_dt_us"],
            cfg["reference_subdivisions_per_ramp"],
            cfg["reference_relative_l2_sensitivity_target"])
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "independent_reference.npz", **saved)
        _write_json(folder / "independent_reference.json", {
            "physical_regions": [asdict(region) for region in regions],
            "sensitivity": reference[2],
        })
        levels = [_spatial(case, wave, ppw) for ppw in spec["spatial_ppw"]]
        for report, arrays in levels:
            for key in ("time_us", "window_indices", "stf", "stf_time_us"):
                np.testing.assert_array_equal(arrays[key], saved[key])
        group = _group(
            root, name, levels, axis="dx_cm",
            reference_dt=cfg["reference_dt_us"], physical_reference=reference,
            kind="kv_ramp_reference" if damping else "elastic_ramp_reference",
        )
        groups.append(group)

    summary = {"campaign": cfg, "kind": "ramps", "groups": groups}
    _write_json(root / "summary.json", summary)
    _write_table(root / "metrics.csv", groups)
    return summary
