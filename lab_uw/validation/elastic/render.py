"""Render an elastic benchmark from the saved numerical products."""

import json

import matplotlib.pyplot as plt
import numpy as np


def render_case(directory):
    """Render traces, residual and spectra from saved arrays."""
    report = json.loads((directory / "report.json").read_text())
    with np.load(directory / "traces.npz") as data:
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
        trace, residual, amplitude, phase = axes.ravel()
        try:
            time = data["time_us"]
            indices = data["window_indices"]
            trace.plot(time, data["reference_velocity"], label="Independent")
            trace.plot(time, data["fd_velocity"], "--", label="DDS FD")
            trace.set_ylabel("Particle velocity [cm/µs]")
            trace.legend()
            residual.plot(time, data["residual_velocity"], label="Sharp")
            residual.plot(
                time, data["fd_velocity"]
                - data["reference_face_modulus_diagnostic_velocity"],
                "--", label="Face-modulus diagnostic",
            )
            residual.set_ylabel("FD minus reference [cm/µs]")
            residual.legend()
            frequency = data["frequency_mhz"]
            amplitude.plot(frequency, data["amplitude_error_db"], ".-")
            amplitude.set_ylabel("FD/reference amplitude [dB]")
            phase.plot(frequency, data["wrapped_phase_error_rad"], ".-")
            phase.set_ylabel("FD minus reference phase [rad]")
            for axis in (trace, residual):
                axis.axvspan(time[indices[0]], time[indices[-1]], alpha=.09)
                axis.set_xlabel("Time [µs]")
            band = report["configuration"]["spectral_diagnostic"]["band_mhz"]
            for axis in (amplitude, phase):
                axis.set_xlim(band)
                axis.set_xlabel("Frequency [MHz]")
                axis.axhline(0, color=".55", linewidth=.8)
            fig.suptitle(f"{report['polarization'].upper()} · Elastic DDS")
            fig.savefig(directory / "comparison.png", dpi=180)
        finally:
            plt.close(fig)
