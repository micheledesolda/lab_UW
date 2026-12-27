"""S slab reference diagnostics on identical time and frequency samples."""

from pathlib import Path

import numpy as np

from lab_uw.processing.spectra import real_spectrum
from lab_uw.visualization import pzt as pzt_plots

from .s_calibration_data import direct_counts


def relative_phase(plane: np.ndarray, finite: np.ndarray) -> np.ndarray:
    """Wrapped degrees, excluding nonfinite bins and values below -160 dB."""
    valid = np.isfinite(plane) & np.isfinite(finite)
    for data in (plane, finite):
        scale = np.max(abs(data[np.isfinite(data)]), initial=0)
        valid &= abs(data) > 1e-8 * scale
    phase = np.full(plane.shape, np.nan)
    phase[valid] = np.angle(finite[valid] / plane[valid], deg=True)
    return phase


def _unit_peak(data):
    peak = np.max(abs(data), axis=-1, keepdims=True)
    if not np.all(np.isfinite(peak) & (peak > 0)):
        raise ValueError("Expected finite nonzero traces")
    return data / peak


def _errors(data, reference):
    return np.linalg.norm(data - reference, axis=-1) / np.linalg.norm(reference)


def _phase_errors(bins):
    """Wrapped simulated minus measured phase on joint 10% support."""
    amp = abs(bins)
    significant = _unit_peak(amp) >= 0.1
    phase = np.angle(bins[1:] * np.conj(bins[0]), deg=True)
    return np.where(significant[1:] & significant[0], phase, np.nan)


def propagation(
    probe: np.ndarray, probes: list, clock: np.ndarray, waves: list
) -> dict:
    """Full slab ratios and rectangular-window differences relative to plane waves."""
    result = {"probe_MHz": (probe / 1e6).tolist()}
    for name, (plane, finite) in zip(
        ("Y_RT", "H"), zip(*probes, strict=True), strict=True
    ):
        phase = relative_phase(plane, finite)
        if not np.isfinite(phase).all():
            raise ValueError("Insignificant slab response at comparison probe")
        result[name] = {
            "finite_over_plane": (abs(finite) / abs(plane)).tolist(),
            "phase_deg": phase.tolist(),
        }
    a, b = waves
    dt = clock[1] - clock[0]
    f, bins = real_spectrum(np.asarray(waves), dt, time_us=clock)
    x, y = bins * (dt * 1e-6)
    band = (f >= 3.5) & (f <= 5.2)
    result.update(
        peak_V=np.max(abs(np.asarray(waves)), axis=1).tolist(),
        time_relative_l2=_errors(b, a),
        complex_relative_l2=_errors(y[band], x[band]),
        magnitude_relative_l2=_errors(abs(y[band]), abs(x[band])),
        peak_MHz=f[np.argmax(abs(bins), axis=1)].tolist(),
        peak_V_s=np.max(abs(bins) * dt * 1e-6, axis=1).tolist(),
    )
    return result


def _repeat_statistics(samples, mag, f, record):
    band = f <= 12
    plateau = (f >= 1) & (f <= 3.5)
    direct = _unit_peak(samples)
    times = _errors(direct, direct[record])
    spectra = _errors(mag[:, band], mag[record, band])
    peaks = f[np.argmax(mag, axis=1)]
    ratios = mag[:, plateau].mean(axis=1)
    summary = {}
    for name, values in (
        ("peak_counts", np.max(abs(samples), axis=1)),
        ("peak_MHz", peaks),
        ("plateau_fraction", ratios),
    ):
        summary[name] = dict(mean=values[:-2].mean(), sample_sd=values[:-2].std(ddof=1))
    for name, values in (("time_l2", times), ("magnitude_l2", spectra)):
        summary[name] = dict(median=np.median(values[:-2]), maximum=max(values[:-2]))
    cases = {}
    for i in [record, 49, -2, -1]:
        name = {-2: "plane_wave", -1: "finite_aperture"}.get(i, str(i))
        cases[name] = dict(
            time_l2=times[i],
            magnitude_l2=spectra[i],
            peak_MHz=peaks[i],
            plateau_fraction=ratios[i],
        )
    return {"record": record, "cases": cases, "repetitions": summary}


def observation(
    tsv: Path,
    record: int,
    clock: np.ndarray,
    waves: list,
    profile: dict,
    output: Path,
    plot: bool,
) -> dict:
    """Compare one acquisition on its original clock and quantify repeat scatter."""
    raw, obs = direct_counts(tsv, clock, profile)
    if not 0 <= record < len(obs):
        raise ValueError("Record outside B-scan")
    samples = np.vstack((obs, waves))
    f, bins = real_spectrum(
        samples, 0.01, time_us=clock, nfft=2048, remove_mean=True, taper_fraction=0.1
    )
    report = _repeat_statistics(samples, _unit_peak(abs(bins)), f, record)
    rows = [record, -2, -1]
    traces = samples[rows]
    moduli = abs(bins[rows])
    phase = _phase_errors(bins[rows])
    for name, amp, angle in zip(
        ("plane_wave", "finite_aperture"), moduli[1:], phase, strict=True
    ):
        keep = (f >= 3.5) & (f <= 5.2) & np.isfinite(angle)
        weights = moduli[0, keep] * amp[keep]
        report["cases"][name]["phase_rms_deg"] = np.sqrt(
            np.average(angle[keep] ** 2, weights=weights)
        )
    gain = profile["metadata"]["observation_gain_100ns"]
    assumption = 70 / 2048
    scale = gain / assumption
    report.update(
        prescribed_gain=gain,
        assumed_adc_conversion_V_per_count=assumption,
        filtered_peak_counts=max(abs(traces[0])),
        peak_fft_counts=max(moduli[0]),
    )
    np.savez(
        output / "s-calibration.npz",
        time_us=clock,
        record=record,
        raw_counts=raw[record],
        filtered_counts=obs[record],
        plane_V=waves[0],
        finite_V=waves[1],
        assumed_V_per_count=assumption,
        external_gain=gain,
    )
    if plot:
        pzt_plots.observation(
            output / "s-calibration.png",
            record,
            clock,
            f,
            _unit_peak(traces),
            _unit_peak(moduli),
            phase,
            None,
        )
        factors = np.array([1.0, scale, scale])[:, None]
        pzt_plots.observation(
            output / "s-calibration-assumed_adc_conversion.png",
            record,
            clock,
            f,
            traces * factors,
            moduli * factors,
            phase,
            scale,
        )
    return report
