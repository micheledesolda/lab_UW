"""Regenerate the S-block Green and check the coupled PZT chain."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import scipy

from lab_uw import instrumentation as pzt
from lab_uw.instrumentation import equations, reference_si


def _fingerprint(path):
    return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}


def _checked_input(config_path, entry):
    path = (config_path.parent / entry["path"]).resolve()
    identity = _fingerprint(path)
    if identity["sha256"] != entry["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return path, identity


def _relative_check(actual, reference, limit):
    error = float(
        np.linalg.norm(actual - reference) / np.linalg.norm(reference)
    )
    return {
        "relative_l2": error if np.isfinite(error) else None,
        "tolerance": limit,
        "passed": bool(np.isfinite(error) and error <= limit),
    }


def _mobility(cache):
    return equations.mobility_matrix(cache["mobility_even"],
                                     cache["mobility_odd"])


def _traces(cache, time_s, config, pulses, padding_s, filtered):
    return np.stack([
        pzt.response_from_cache(
            cache, time_s, config, pulse, numerical_padding_s=padding_s,
            apply_analysis_filter=filtered,
        )
        for pulse in pulses
    ])


def _compare(config_path, settings, cache, bins, s, config, pulses,
             time_s, padding_s, transfer, filtered, quick):
    references = settings["references"]
    tolerances = settings["tolerances"]
    mobility_path, mobility_identity = _checked_input(
        config_path, references["mobility"]
    )
    wave_path, wave_identity = _checked_input(
        config_path, references["waveforms"]
    )
    with np.load(mobility_path) as saved:
        frozen = dict(saved)
    for field in ("frequency_hz", "dt_ns", "nfft", "laplace_sigma"):
        if not np.array_equal(frozen[field], cache[field]):
            raise ValueError(f"Fixture mismatch for FFT metadata {field}")

    checks = {}
    for key in ("mobility_even", "mobility_odd"):
        checks[key] = _relative_check(
            cache[key][bins], frozen[key][bins],
            tolerances["mobility_relative_l2"],
        )
    checks["mobility_matrix"] = _relative_check(
        _mobility(cache)[bins], _mobility(frozen)[bins],
        tolerances["mobility_relative_l2"],
    )
    frozen_transfer = pzt.voltage_transfer(s[bins], _mobility(frozen)[bins],
                                           config)
    checks["voltage_transfer"] = _relative_check(
        transfer[bins], frozen_transfer, tolerances["transfer_relative_l2"]
    )
    with np.load(wave_path) as saved:
        if not np.allclose(time_s, saved["trapezoid_time_s"], rtol=0,
                           atol=tolerances["clock_absolute_s"]):
            raise ValueError("Fixture mismatch for reconstruction clock")
        expected = saved["reference_Q80"]

    if quick:
        for key in ("mobility_even", "mobility_odd"):
            sparse = np.zeros_like(frozen[key])
            sparse[bins] = frozen[key][bins]
            frozen[key] = sparse
        expected = _traces(frozen, time_s, config, pulses, padding_s, True)
    if filtered.shape != expected.shape:
        raise ValueError("Fixture mismatch for waveform shape")
    for width, actual, reference in zip(settings["plateau_ns"], filtered,
                                        expected, strict=True):
        checks[f"voltage_{width}_ns"] = _relative_check(
            actual, reference, tolerances["voltage_relative_l2"]
        )
    return checks, {"mobility": mobility_identity, "waveforms": wave_identity}


def _render(output, arrays, widths):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 4), layout="constrained")
    FigureCanvasAgg(figure)
    h, trace = figure.subplots(1, 2)
    bins = arrays["computed_bins"]
    h.plot(arrays["frequency_hz"][bins] / 1e6,
           np.abs(arrays["voltage_transfer"][bins]))
    h.set(xlabel="Frequency (MHz)", ylabel="|Vrx / Vth|")
    for width, voltage in zip(widths, arrays["filtered_voltage_V"],
                              strict=True):
        trace.plot(arrays["time_s"] * 1e6, voltage, label=f"{width} ns")
    trace.set(xlabel="Time (µs)", ylabel="Filtered receiver voltage (V)")
    trace.legend()
    figure.savefig(output / "pzt_block_s.png", dpi=150)


def run(config_path, output, *, quick=False, compare=True, plot=False):
    """Write the coupled response from a fresh Green quadrature."""
    config_path = config_path.resolve()
    settings = json.loads(config_path.read_text(encoding="utf-8"))
    path, profile_identity = _checked_input(config_path, settings["profile"])
    profile = json.loads(path.read_text(encoding="utf-8"))
    config = pzt.Configuration.from_dict(profile)
    pulse = pzt.Pulse(**profile["source"])
    widths = settings["plateau_ns"]
    pulses = [replace(pulse, plateau_s=width * 1e-9) for width in widths]

    fft = settings["fft"]
    dt = fft["dt_ns"] * 1e-9
    frequency = np.fft.rfftfreq(fft["nfft"], dt)
    frequency = frequency[frequency <= fft["cutoff_Hz"]]
    s = fft["laplace_sigma"] + 2j * np.pi * frequency
    stride = settings["quick_bin_stride"] if quick else 1
    bins = np.unique(np.r_[np.arange(0, len(s), stride), len(s) - 1])
    q = settings["quadrature"]
    even, odd = reference_si.slab_mobility(
        s[bins], config.properties, q["dk_per_m"], q["kmax_per_m"],
        q["angles"],
    )

    cache = {key: fft[key] for key in ("nfft", "dt_ns", "laplace_sigma")}
    cache["frequency_hz"] = frequency
    for name, parity in (("mobility_even", even), ("mobility_odd", odd)):
        cache[name] = np.zeros_like(s)
        cache[name][bins] = parity
    mobility = _mobility(cache)
    transfer = pzt.voltage_transfer(s, mobility, config)
    clock = settings["clock"]
    time_s = np.arange(clock["first_index"], clock["stop_index"],
                       clock["stride"]) * dt
    padding = clock["padding_s"]
    unfiltered = _traces(cache, time_s, config, pulses, padding, False)
    filtered = _traces(cache, time_s, config, pulses, padding, True)

    checks, references = {}, {}
    if compare:
        checks, references = _compare(
            config_path, settings, cache, bins, s, config, pulses,
            time_s, padding, transfer, filtered, quick,
        )
    min_real = float(min(even.real.min(), odd.real.min()))
    lower = settings["tolerances"]["min_parity_real_m_s_per_N"]
    checks["passivity_sampled"] = {
        "min_real_m_s_per_N": min_real if np.isfinite(min_real) else None,
        "lower_limit_m_s_per_N": lower,
        "passed": bool(np.isfinite(min_real) and min_real >= lower),
    }
    checks["reciprocity"] = {
        "passed": bool(np.array_equal(mobility[:, 0, 1], mobility[:, 1, 0])),
    }

    arrays = dict(
        cache, computed_bins=bins, laplace_s_inv=s, time_s=time_s,
        padding_s=padding, mobility_matrix_m_s_per_N=mobility,
        voltage_transfer=transfer, plateau_ns=widths,
        unfiltered_voltage_V=unfiltered, filtered_voltage_V=filtered,
    )
    report = {
        "scope": "numerical reproduction of the homogeneous S block",
        "mode": "sparse_bins" if quick else "full",
        "computed_bin_count": len(bins),
        "reconstruction_bin_count": len(s),
        "uncomputed_bins_are_zero": quick,
        "comparison_enabled": compare,
        "waveform_reference": (
            "fixture mobility projected onto the same bins" if quick
            else "frozen reference_Q80 waveforms"
        ) if compare else None,
        "conventions": {
            "domain": "laterally infinite elastic slab, opposed aligned "
                      "square contacts, uniform tangential mode",
            "orientation": "same common notch axis, outer minus bonded "
                           "electrode voltage on both contacts",
            "area_m2": config.properties["area"],
            "force": "total tangential force in N, ordered Tx/Rx",
            "mobility": "mean contact velocity per total force, m/s/N",
            "voltage": "receiver voltage, no observation gain",
            "time_origin": "Thevenin leading edge, numerical padding removed",
        },
        "analysis_filter": {
            key: config.properties[key] for key in
            ("band_hz", "band_order", "filter_sampling_hz")
        },
        "observation_gain_applied": False,
        "profile": profile,
        "settings": settings,
        "checks": checks,
        "passed": all(check["passed"] for check in checks.values()),
        "provenance": {
            "config": _fingerprint(config_path),
            "profile": profile_identity,
            "comparison_inputs": references,
            "numerical_modules": {
                name: _fingerprint(Path(module.__file__).resolve())
                for name, module in sorted(sys.modules.items())
                if name == __name__ or name == "lab_uw.instrumentation"
                or name.startswith("lab_uw.instrumentation.")
            },
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "response.npz", **arrays)
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    if plot:
        _render(output, arrays, widths)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m lab_uw.validation.reference pzt-block",
        description=__doc__,
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--no-compare", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = run(args.config, args.output, quick=args.quick,
                     compare=not args.no_compare, plot=args.plot)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(f"Wrote {args.output / 'report.json'}")
    return 0 if report["passed"] else 1
