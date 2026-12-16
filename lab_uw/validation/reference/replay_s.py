"""Replay the S calibration using its historical received wavelet."""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from lab_uw.data_io.ultrasonic import UltrasonicDataHandler
from lab_uw.validation.elastic.benchmark import _diagnostics
from lab_uw.validation.reference.case import load_reference_case
from lab_uw.validation.reference.forward import (
    ReferenceForwardConfig,
    load_reference_geometry,
    run_reference_forward,
)
from lab_uw.validation.reference.objective import (
    fit_amplitude_scale,
    packet_indices,
)
from lab_uw.validation.reference.s_calibration_data import (
    BLOCK,
    STEM,
    prepare_s_repetitions,
)
from lab_uw.workflows.wavelet import iterate_direct_arrival_times

SPECTRAL = {"band_mhz": [.1, 6.], "relative_amplitude_floor": .05,
            "tukey_fraction": .1}


def _fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _prepare(tsv, packet, start, stop, upper):
    time, prepared, index, metadata = prepare_s_repetitions(
        tsv, start, stop, upper_mhz=upper,
    )
    observed = prepared.mean(axis=0)
    extracted = observed[index]
    return observed, extracted, time[index], {
        "channel": metadata["channel_name"],
        "acquisitions": len(prepared),
        "sample_interval_us": metadata["sampling_rate"],
        "indices_half_open": [int(index.start), int(index.stop)],
        "relative_l2_to_hdf5": float(
            np.linalg.norm(extracted-packet)/np.linalg.norm(packet)
        ),
        "identical_after_float32": bool(
            np.array_equal(extracted.astype(np.float32), packet)
        ),
    }


def _face_force(wavelet, density, dx, source_weight, gain):
    """Equivalent force per area in the assumed mechanical units."""
    return density*(dx/2)*source_weight*gain*np.asarray(wavelet)


def _free_bar(time, stf_time, force, length, speed, density):
    """Direct and odd traversals of an elastic bar with free ends."""
    transit = length/speed
    output = np.zeros_like(time)
    for multiple in range(1, int(time[-1]/transit)+1, 2):
        output += 2/(density*speed)*np.interp(
            time-multiple*transit, stf_time, force, left=0., right=0.,
        )
    return output


def _fit_direct(observed, modeled, direct):
    scale = fit_amplitude_scale(observed, modeled, direct)
    return scale, scale*modeled


def _packet_metrics(time, observed, modeled, arrivals, span):
    output = []
    spectra = {}
    direct_rms = None
    source_rms = None
    for order, start in enumerate(arrivals):
        idx = packet_indices(time, start_us=start, span_us=span)
        values, spectrum = _diagnostics(time, modeled, observed, idx, SPECTRAL)
        spectra.update({f"p{order}_{key}": data for key, data in spectrum.items()})
        obs = observed[idx]
        pred = modeled[idx]
        rms = np.linalg.norm(obs)/np.sqrt(idx.size)
        simulated = np.linalg.norm(pred)/np.sqrt(idx.size)
        if order == 0:
            direct_rms, source_rms = rms, simulated
        output.append({
            "order": order, "window_us": [float(start), float(start+span)],
            "observed_peak_us": float(time[idx[np.argmax(abs(obs))]]),
            "synthetic_peak_us": (
                float(time[idx[np.argmax(abs(pred))]]) if simulated else None
            ),
            "observed_rms_to_own_direct": float(rms/direct_rms),
            "synthetic_rms_to_own_direct": (
                float(simulated/source_rms) if source_rms else None
            ),
            **values,
        })
    return output, spectra


def replay(experiment, metadata, bundled, output):
    paths = {
        "tsv": experiment/"uw_data/data_tsv_files/only_s"/f"{STEM}.bscan.tsv",
        "hdf5": experiment/"data_analysis/source_time_functions_s/stf.h5",
        "calibration": (experiment/"data_analysis/stf_reference_calibration_s"
                        / f"{STEM}_reference_calibration.json"),
        "blocks": metadata, "bundled_hdf5": bundled,
    }
    case = load_reference_case(
        tsv_path=paths["tsv"], stf_h5_path=paths["hdf5"],
        calibration_path=paths["calibration"], stf_name=STEM,
        cycle_index=0, freqmin_mhz=.1, freqmax_mhz=12.,
    )
    wavelet = case.wavelet_waveform
    bundled_data = UltrasonicDataHandler.read_stf_hdf5(bundled, name=STEM)
    np.testing.assert_array_equal(bundled_data.waveform_data.ravel(), wavelet)
    refined = case.calibration["refined_direct_arrival"]
    args = (paths["tsv"], wavelet, refined["best_t_start_us"],
            refined["best_t_end_us"])
    observed, extracted, axis, historical = _prepare(*args, 12.)
    observed_6, extracted_6, _, current = _prepare(*args, 6.)
    np.testing.assert_array_equal(observed, case.observed_waveform)
    geometry = load_reference_geometry(metadata, block_id=BLOCK, wave_type="s")
    density = json.loads(metadata.read_text())[BLOCK]["density_g_cm3"]
    time = case.observed_time_us
    relative = time-time[0]
    stf_time = case.wavelet_time_relative_us
    config = ReferenceForwardConfig(frequency_cutoff_mhz=12.,
                                    points_per_wavelength=48)
    fd = run_reference_forward(case, geometry, config)
    force = _face_force(wavelet, density, fd.spatial_axis_cm[1],
                        fd.source_spatial_function[0], config.source_amplitude)
    analytic = _free_bar(relative, stf_time, force, geometry.steel_thickness_cm,
                         geometry.steel_velocity_cm_per_us, density)
    picked_geometry = replace(
        geometry, steel_velocity_cm_per_us=case.estimated_velocity_cm_per_us,
    )
    # Historical speed uses L divided by the recorded direct time.
    # Its time origin is the trigger, not the first acquired sample.
    picked = _free_bar(time, stf_time, force, geometry.steel_thickness_cm,
                       picked_geometry.steel_velocity_cm_per_us, density)
    arrivals, span = case.packet_arrivals_us, case.packet_span_us
    direct = packet_indices(time, start_us=arrivals[0], span_us=span)
    scale, fitted = _fit_direct(observed, picked, direct)
    traces = {"fd_nominal": fd.synthetic_waveform, "analytic_nominal": analytic,
              "analytic_picked_speed": picked, "fitted_direct_only": fitted}
    metrics, spectra = {}, {}
    for name, trace in traces.items():
        metrics[name], values = _packet_metrics(time, observed, trace, arrivals, span)
        spectra.update({f"{name}_{key}": data for key, data in values.items()})
    picks = case.calibration["picked_direct_arrival"]
    for trace, preparation in ((observed, historical), (observed_6, current)):
        selection = iterate_direct_arrival_times(
            time, trace, picks["t_start_direct_picked_us"],
            picks["t_end_direct_picked_us"], 1., .01, time[-1],
        )
        preparation["repicked_window_us"] = [
            float(selection[key]) for key in ("best_t_start", "best_t_end")
        ]
        preparation["repicked_correlation"] = float(selection["best_corr_score"])
    for row in metrics["fd_nominal"]:
        idx = packet_indices(time, start_us=row["window_us"][0], span_us=span)
        row["fd_relative_l2_to_analytic"] = float(
            np.linalg.norm((fd.synthetic_waveform-analytic)[idx])
            / np.linalg.norm(analytic[idx])
        )
    report = {
        "inputs": {k: {"path": str(p.resolve()), "sha256": _fingerprint(p)}
                   for k, p in paths.items()},
        "source": {"name": STEM, "cycle": 0, "sample_units": "instrument units",
                   "source_multiplier": 1., "dds_multiplier_not_used": 2.6,
                   "assumed_rho_g_cm3": density, "origin_us": float(time[0]),
                   "face_weight_per_cm": float(fd.source_spatial_function[0]),
                   "reconstruction_12_mhz": historical,
                   "reconstruction_6_mhz": current},
        "selection": {k: case.calibration[k] for k in (
            "picked_direct_arrival", "refined_direct_arrival", "correlation",
        )},
        "geometry_and_fd": fd.metadata(),
        "roles": {"wavelet_selection": [0, 1], "speed_from_direct": [0],
                  "amplitude_fit": [0], "new_holdout": [2, 3],
                  "decay_fit_in_replay": []},
        "calibrated_speed_cm_us": picked_geometry.steel_velocity_cm_per_us,
        "picked_speed_scenario_origin_us": 0.,
        "recorded_sample_units": "unknown instrument units",
        "observation_identity_baseline": "numeric scale 1, no calibrated conversion",
        "output_scale_direct_only": scale,
        "metrics": metrics,
    }
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output/"traces.npz", time_us=time, observation_relative_us=relative,
        historical_wavelet=wavelet, historical_relative_us=stf_time,
        reconstructed_absolute_us=axis, reconstructed_12=extracted,
        reconstructed_6=extracted_6, observed_12=observed, observed_6=observed_6,
        equivalent_force=force, **traces, **spectra,
        fd_time_relative_us=fd.simulation_time_us,
        fd_source_samples=np.interp(
            fd.simulation_time_us, stf_time, wavelet, left=0., right=0.,
        ),
        spatial_axis_cm=fd.spatial_axis_cm, source_weights=fd.source_spatial_function,
        receiver_weights=fd.receiver_spatial_function,
    )
    (output/"report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)+"\n"
    )
    return report


def render(output):
    from matplotlib import pyplot as plt

    report = json.loads((output/"report.json").read_text())
    with np.load(output/"traces.npz") as data:
        t = data["time_us"]
        fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
        for axis, packet in zip(axes.flat, report["metrics"]["fd_nominal"]):
            lo, hi = packet["window_us"]
            j = (t >= lo-.5) & (t <= hi+.5)
            for key, label in (("observed_12", "Measured"),
                               ("fd_nominal", "FD, unit conversion"),
                               ("fitted_direct_only", "Analytic, direct-only scale")):
                axis.plot(t[j], data[key][j], label=label)
            axis.set(title=f"Packet {packet['order']}", xlabel="Time (µs)",
                     ylabel="Recorded units / mapped model units")
            axis.legend(fontsize=8)
        fig.savefig(output/"packets.png", dpi=150)
        plt.close(fig)
        fig, axis = plt.subplots(figsize=(9, 4), layout="constrained")
        for key in ("historical_wavelet", "reconstructed_12", "reconstructed_6"):
            axis.plot(data["historical_relative_us"], data[key], label=key)
        axis.set(xlabel="Time since packet start (µs)", ylabel="Instrument units")
        axis.legend()
        fig.savefig(output/"wavelet.png", dpi=150)
        plt.close(fig)
        fig, axes = plt.subplots(2, 1, figsize=(9, 6), layout="constrained")
        for packet in report["metrics"]["fitted_direct_only"]:
            order = packet["order"]
            key = f"fitted_direct_only_p{order}"
            for axis, field, ylabel in (
                (axes[0], "amplitude_error_db", "Predicted / observed (dB)"),
                (axes[1], "wrapped_phase_error_rad", "Phase difference (rad)"),
            ):
                axis.plot(data[f"{key}_frequency_mhz"], data[f"{key}_{field}"],
                          "o-", label=f"Packet {order}")
                axis.set(xlim=SPECTRAL["band_mhz"], ylabel=ylabel)
                axis.legend()
        axes[1].set_xlabel("Frequency (MHz)")
        fig.savefig(output/"spectra.png", dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--blocks", type=Path)
    parser.add_argument("--bundled", type=Path,
                        default=Path("lab_uw/examples/dds_s/source/stf.h5"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    if args.render:
        render(args.output)
    else:
        if not args.experiment or not args.blocks:
            parser.error("--experiment and --blocks are required for replay")
        replay(args.experiment, args.blocks, args.bundled, args.output)


if __name__ == "__main__":
    main()
