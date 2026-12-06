"""Test aperture and passive reflections in the S calibration."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.optimize import minimize_scalar
from scipy.signal.windows import tukey

from lab_uw.validation.reference.forward import (
    ReferenceForwardConfig, load_reference_geometry, run_reference_forward,
)
from lab_uw.validation.reference.case import ReferenceCase
from lab_uw.validation.reference.objective import (
    fit_amplitude_scale, packet_indices,
)
from lab_uw.validation.reference.replay_s import (
    _face_force, _fingerprint, _free_bar, _packet_metrics,
)
from lab_uw.validation.reference.s_calibration_data import (
    BLOCK, STEM, prepare_s_repetitions,
)

MODELS = {
    "ideal": (False, False), "aperture": (True, False),
    "boundary": (False, True), "combined": (True, True),
}


def _aperture(frequency, distance, speed, radius, order=32):
    """Integrate the far-field shear Green function over two disks."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    x = (nodes+1)/2
    separation = 2*radius*x
    # Separation of two uniform points on equal disks.
    mass = (8/np.pi)*weights*x*(np.arccos(x)-x*np.sqrt(1-x*x))
    mass /= mass.sum()
    length = np.hypot(distance, separation)
    projection = 1-.5*(separation/length)**2
    phase = -2j*np.pi*frequency[:, None]*(length-distance)/speed
    return np.exp(phase) @ (mass*projection/length)


def _paths(time, pulse, start_index, length, transit, radius, aperture, order=32,
           *, padding=4):
    """Construct echo templates by removing the direct transfer."""
    nfft = next_fast_len(padding*time.size, real=True)
    f = rfftfreq(nfft, time[1]-time[0])
    # Use the same band projection for both spectral metrics.
    direct = np.zeros_like(time)
    direct[start_index:start_index+pulse.size] = pulse
    spectrum = rfft(direct, nfft)
    speed = length/transit
    transfer = _aperture(f, length, speed, radius, order) if aperture else 1.
    if aperture and np.min(np.abs(transfer)) < 1e-12/length:
        raise ValueError("Direct path transfer is numerically singular")
    effective = spectrum/transfer
    echoes = [direct]
    for m in (1, 2, 3):
        axial = np.exp(-2j*np.pi*f*(2*m*transit))
        shape = (
            _aperture(f, (2*m+1)*length, speed, radius, order)
            if aperture else 1.
        )
        echoes.append(irfft(effective*shape*axial, nfft)[:time.size])
    return np.asarray(echoes), f, effective


def _fit(time, pulse, start, length, radius, aperture, boundary,
         observed, first_indices, speed_nominal):
    """Estimate transit and a passive round-trip product on echo one."""
    nominal = length/speed_nominal

    def templates(tau, order=32):
        return _paths(time, pulse, start, length, tau, radius, aperture, order)

    # Echo spacing constrains 2*tau independently of direct origin.
    # Profile amplitude during timing for all models. With unit scale,
    # a wrong arrival can win by pushing an oversized echo off-window.
    def score(tau):
        echoes, _, _ = templates(tau)
        first = echoes[1]
        scale = fit_amplitude_scale(observed, first, first_indices)
        return np.linalg.norm((observed-scale*first)[first_indices])

    coarse = np.linspace(nominal-.45, nominal+.45, 37)
    best = int(np.argmin([score(tau) for tau in coarse]))
    lo, hi = coarse[max(0, best-1)], coarse[min(best+1, coarse.size-1)]
    optimum = minimize_scalar(score, bounds=(lo, hi), method="bounded",
                              options={"xatol": 1e-7})
    tau = float(optimum.x)
    echoes, frequency, effective = templates(tau, order=64)
    product = _reflection(observed, echoes[1], first_indices) if boundary else 1.
    weights = product**np.arange(4)
    return tau, product, weights@echoes, frequency, effective


def _reflection(observed, echo, indices):
    """One shared nonnegative round-trip reflection coefficient."""
    return float(min(1., fit_amplitude_scale(observed, echo, indices)))


def _complex_ratios(time, repetitions, predictions, arrivals, span):
    # Equal counts give every packet the same DFT bins and taper.
    windows = [packet_indices(time, start_us=v, span_us=span) for v in arrivals]
    n = min(map(len, windows))
    taper = tukey(n, .1)
    freq = rfftfreq(n, time[1]-time[0])
    index = np.stack([j[:n] for j in windows])
    measured = rfft(repetitions[:, index]*taper)
    mean = measured.mean(axis=0)
    se = measured.std(axis=0, ddof=1)/np.sqrt(len(repetitions))
    calc = {k: rfft(trace[index]*taper) for k, trace in predictions.items()}
    band = (freq >= .1) & (freq <= 6.)
    supported = ((abs(mean) > 5*se)
                 & (abs(mean) > .05*np.max(abs(mean[:, band]), axis=1)[:, None])
                 & band)
    ratios = {"frequency_mhz": freq, "packet_supported": supported,
              "measured_spectra": mean, "measured_spectral_sem": se,
              "measured_packet_ratio": _relative_spectra(mean, supported)}
    for name, value in calc.items():
        ratios[f"{name}_packet_ratio"] = _relative_spectra(value, supported)
    return ratios


def _relative_spectra(values, supported):
    result = np.full(values.shape, complex(np.nan, np.nan))
    usable = supported & supported[0] & (abs(values[0]) > 0.)
    np.divide(values, values[0], out=result, where=usable)
    return result


def run(experiment, blocks, output, radius):
    data = experiment/"uw_data"
    tsv = data/"data_tsv_files/only_s"/f"{STEM}.bscan.tsv"
    cal = (experiment/"data_analysis/stf_reference_calibration_s"
           / f"{STEM}_reference_calibration.json")
    ini = data/"ini_files"/f"{STEM}.ini"
    history = json.loads(cal.read_text())
    window = history["refined_direct_arrival"]
    start, stop = window["best_t_start_us"], window["best_t_end_us"]
    time, repetitions, selection, acquisition = prepare_s_repetitions(
        tsv, start, stop, upper_mhz=6.,
    )
    observed = repetitions.mean(axis=0)
    pulse = observed[selection]
    arrivals = history["zero_angle_packets"]["arrival_times_us"]
    span = window["direct_arrival_span_us"]
    geometry = load_reference_geometry(blocks, block_id=BLOCK, wave_type="s")
    metadata = json.loads(blocks.read_text())[BLOCK]
    length = geometry.steel_thickness_cm
    nominal = geometry.steel_velocity_cm_per_us
    first = packet_indices(
        time, start_us=arrivals[1]-.75, span_us=span+1.5,
    )
    curves, derived, results = {}, {}, {}
    for name, (aperture, boundary) in MODELS.items():
        tau, reflection, trace, f, effective = _fit(
            time, pulse, selection.start, length, radius, aperture, boundary,
            observed, first, nominal,
        )
        curves[name] = trace
        metrics, spectra = _packet_metrics(time, observed, trace, arrivals, span)
        derived.update({f"{name}_{k}": value for k, value in spectra.items()})
        derived[f"{name}_effective_spectrum"] = effective
        results[name] = {
            "transit_us": tau, "speed_cm_us": length/tau,
            "trigger_plus_instrument_origin_us": float(time[selection.start]-tau),
            "round_trip_reflection_product": reflection,
            "fitted_scalar_parameters": 1+int(boundary),
            "packet_metrics_unaligned": metrics,
        }
        for row in metrics:
            j = packet_indices(time, start_us=arrivals[row["order"]], span_us=span)
            taper = tukey(len(j), .1)
            fd = rfft(trace[j]*taper)
            ref = rfft(observed[j]*taper)
            freq = rfftfreq(len(j), time[1]-time[0])
            band = (freq >= .1) & (freq <= 6.)
            row["band_relative_l2"] = float(
                np.linalg.norm((fd-ref)[band])/np.linalg.norm(ref[band])
            )
            row["signed_peak_observed"] = float(observed[j][np.argmax(abs(observed[j]))])
            row["signed_peak_predicted"] = float(trace[j][np.argmax(abs(trace[j]))])
            row["repeat_rms_relative"] = float(
                np.sqrt(np.mean(np.sum((repetitions[:, j]-observed[j])**2, axis=1)))
                / np.linalg.norm(observed[j])
            )
            row["mean_repeat_sem_relative"] = (
                row["repeat_rms_relative"]/np.sqrt(len(repetitions)-1)
            )

    # Check FD only for the nominal homogeneous free bar.
    case = ReferenceCase(
        STEM, time, observed, time[selection], pulse, history, .1, 6., "from_tsv",
    )
    cfg = ReferenceForwardConfig(points_per_wavelength=48, frequency_cutoff_mhz=6.)
    fd = run_reference_forward(case, geometry, cfg)
    dx = fd.spatial_axis_cm[1]
    rho = metadata["density_g_cm3"]
    force = _face_force(pulse, rho, dx, fd.source_spatial_function[0], 1.)
    closed = _free_bar(time-time[0], case.wavelet_time_relative_us,
                       force, length, nominal, rho)
    fd_errors = []
    for arrival in arrivals:
        j = packet_indices(time, start_us=arrival, span_us=span)
        fd_errors.append(float(np.linalg.norm((fd.synthetic_waveform-closed)[j])
                               / np.linalg.norm(closed[j])))
    ratios = _complex_ratios(time, repetitions, curves, arrivals, span)
    # Compare quadrature orders with fit frozen.
    combined = results["combined"]
    args = (time, pulse, selection.start, length, combined["transit_us"], radius, True)
    q32, _, _ = _paths(*args, order=32)
    q64, _, _ = _paths(*args, order=64)
    quad = float(np.linalg.norm(q32-q64)/np.linalg.norm(q64))
    longer, _, _ = _paths(*args, order=64, padding=8)
    check = np.concatenate([
        packet_indices(time, start_us=t, span_us=span) for t in arrivals
    ])
    padding = float(np.linalg.norm((longer-q64)[:, check])
                    / np.linalg.norm(q64[:, check]))
    report = {
        "inputs": {k: {"path": str(p.resolve()), "sha256": _fingerprint(p)}
                   for k, p in {"tsv": tsv, "report": cal, "blocks": blocks,
                                "acquisition_ini": ini}.items()},
        "channel": acquisition["channel_name"], "repetitions": len(repetitions),
        "filter": {"band_mhz": [.1, 6.], "order": 4, "zero_phase": True},
        "wavelet_indices": [int(selection.start), int(selection.stop)],
        "block_metadata": metadata, "assumed_equal_disk_radius_cm": radius,
        "instrument": "combined effective spectrum from direct packet and direct transfer",
        "instrument_response_is_shared": True, "fit_orders": [0, 1],
        "holdout_orders": [2, 3], "models": results,
        "first_echo_fit_window_us": [float(time[first[0]]), float(time[first[-1]])],
        "fd_numerical_check": {"configuration": fd.metadata(), "relative_l2": fd_errors},
        "aperture_32_to_64_relative_l2": quad,
        "fft_padding_4_to_8_relative_l2_in_packets": padding,
    }
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output/"traces.npz", time_us=time, repetitions=repetitions, measured=observed,
        packet=pulse, packet_original_us=time[selection],
        packet_relative_us=time[selection]-time[selection.start],
        effective_frequency_mhz=f, nominal_fd=fd.synthetic_waveform,
        nominal_closed=closed, **curves, **derived, **ratios,
    )
    (output/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    return report


def render(output):
    from matplotlib import pyplot as plt

    report = json.loads((output/"report.json").read_text())
    with np.load(output/"traces.npz") as data:
        time = data["time_us"]
        fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
        rows = report["models"]["combined"]["packet_metrics_unaligned"]
        for axis, row in zip(axes.flat, rows):
            lo, hi = row["window_us"]
            j = (time >= lo-.25) & (time <= hi+.25)
            axis.plot(time[j], data["measured"][j], "k", label="Measured")
            for name in MODELS:
                axis.plot(time[j], data[name][j], label=name, alpha=.8)
            axis.set(title=f"Packet {row['order']}", xlabel="Time (µs)",
                     ylabel="Instrument units")
            axis.legend(fontsize=7)
        fig.savefig(output/"packets.png", dpi=150)
        plt.close(fig)
        fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
        for col, m in enumerate((2, 3)):
            for name in ("measured", *MODELS):
                ratio = data[f"{name}_packet_ratio"][m]
                frequency = data["frequency_mhz"]
                axes[0, col].plot(frequency, abs(ratio), "o-", label=name)
                axes[1, col].plot(frequency, np.angle(ratio), "o-", label=name)
            axes[0, col].set(title=f"Echo {m} / direct", ylabel="Amplitude ratio")
            axes[1, col].set(xlabel="Frequency (MHz)", ylabel="Wrapped phase (rad)")
            axes[0, col].legend(fontsize=8)
        fig.savefig(output/"ratios.png", dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--blocks", type=Path)
    parser.add_argument("--radius-cm", type=float, default=.35)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    if args.render:
        render(args.output)
    else:
        if not args.experiment or not args.blocks or not 0 < args.radius_cm < 1.:
            parser.error("Specify experiment, blocks and a radius in (0, 1) cm")
        run(args.experiment, args.blocks, args.output, args.radius_cm)


if __name__ == "__main__":
    main()
