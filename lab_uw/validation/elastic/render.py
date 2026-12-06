"""Render an elastic benchmark from the saved numerical products."""

import json

import matplotlib.pyplot as plt
import numpy as np


def render_case(directory, comparison=None):
    """Render traces, residual and spectra from saved arrays."""
    report = json.loads((directory / "report.json").read_text())
    prefix = f"{comparison}_" if comparison else ""
    reference = prefix + "velocity" if comparison else "reference_velocity"
    label = {
        "physical_reference": "Independent physical reference",
        "finest_fd": "Finest DDS FD",
        None: "Independent",
    }[comparison]
    with np.load(directory / "traces.npz") as data:
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
        trace, residual, amplitude, phase = axes.ravel()
        try:
            time = data["time_us"]
            indices = data["window_indices"]
            trace.plot(time, data[reference], label=label)
            trace.plot(time, data["fd_velocity"], "--", label="DDS FD")
            trace.set_ylabel("Particle velocity [cm/µs]")
            trace.legend()
            residual.plot(time, data["fd_velocity"] - data[reference],
                          label=label)
            if "reference_face_modulus_diagnostic_velocity" in data:
                residual.plot(
                    time, data["fd_velocity"]
                    - data["reference_face_modulus_diagnostic_velocity"],
                    "--", label="Face-modulus diagnostic",
                )
            residual.set_ylabel("FD minus reference [cm/µs]")
            residual.legend()
            frequency = data[prefix + "frequency_mhz"]
            amplitude.plot(
                frequency, data[prefix + "amplitude_error_db"], ".-",
            )
            amplitude.set_ylabel("FD/reference amplitude [dB]")
            phase.plot(
                frequency, data[prefix + "wrapped_phase_error_rad"], ".-",
            )
            phase.set_ylabel("FD minus reference phase [rad]")
            for axis in (trace, residual):
                axis.axvspan(time[indices[0]], time[indices[-1]], alpha=.09)
                axis.set_xlabel("Time [µs]")
            band = report["configuration"]["spectral_diagnostic"]["band_mhz"]
            for axis in (amplitude, phase):
                axis.set_xlim(band)
                axis.set_xlabel("Frequency [MHz]")
                axis.axhline(0, color=".55", linewidth=.8)
            material = (
                "KV self-consistency" if comparison == "finest_fd"
                else "Elastic DDS"
            )
            if report["configuration"]["interfaces"] == "ramps":
                material = (
                    "KV ramps" if report["damping_cm2_us"] else "Elastic ramps"
                )
            fig.suptitle(f"{report['polarization'].upper()} · {material}")
            fig.savefig(directory / "comparison.png", dpi=180)
        finally:
            plt.close(fig)


def _plot_errors(axis, group, labels):
    levels = group["levels"]
    x = [row[group["axis"]] for row in levels]
    for key, label in labels:
        y = np.asarray([
            row["comparisons"][key]["waveform_relative_l2_norm"]
            for row in levels
        ])
        axis.loglog(x, np.where(y > 0., y, np.nan), "o-", label=label)
    axis.set_ylabel("Relative L2 norm")
    axis.set_xlabel({"dx_cm": "dx [cm]", "dt_us": "dt [µs]"}[group["axis"]])
    axis.invert_xaxis()
    axis.grid(alpha=.25, which="both")
    axis.legend(fontsize=8)


def render_campaign(root):
    """Regenerate the refinement, interface and trace diagnostics."""
    summary = json.loads((root / "summary.json").read_text())
    if summary.get("kind") == "reference_grid":
        _render_reference_grid(root, summary)
        return
    if summary.get("kind") == "face_diagnostic":
        for level in summary["levels"]:
            number = level["archive_level"]
            for variant in level["variants"]:
                _render_pairwise(
                    root/f"level-{number}-{variant}", ("FD", "C", "D"),
                    ("FD-C", "FD-D", "D-C"),
                )
        return
    if summary.get("kind") == "ramp_sampling":
        _render_sampling(root, summary)
        return
    if summary.get("kind") == "ramps":
        _render_ramps(root, summary["groups"])
        return
    groups = {group["name"]: group for group in summary["groups"]}
    labels = (
        ("physical_reference", "Layered vs fixed physical reference"),
        ("operator_matched_sharp", "Layered vs operator-matched reference"),
        ("face_diagnostic", "Layered vs face diagnostic"),
        ("finest_fd", "Layered vs finest FD"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for column, wave in enumerate(("p", "s")):
        axis = axes[0, column]
        _plot_errors(axis, groups[f"{wave}-layered"], labels)
        uniform = groups[f"{wave}-homogeneous"]
        axis.loglog(
            [r["dx_cm"] for r in uniform["levels"]],
            [r["comparisons"]["physical_reference"][
                "waveform_relative_l2_norm"
            ] for r in uniform["levels"]],
            "s--", label="Homogeneous vs physical reference",
        )
        axis.legend(fontsize=8)
        axis.set_title(f"{wave.upper()} · Spatial refinement")
        _plot_errors(axes[1, column], groups[f"{wave}-temporal"], labels)
        axes[1, column].set_title(f"{wave.upper()} · Temporal control")
        finest = len(groups[f"{wave}-layered"]["levels"])
        render_case(root / f"{wave}-layered" / f"level-{finest}",
                    "physical_reference")
    fig.savefig(root / "elastic_refinement.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for axis, wave in zip(axes, ("p", "s")):
        levels = groups[f"{wave}-interfaces"]["levels"]
        for key, label in labels[:3]:
            axis.plot(
                [r["interface_translation_cm"] for r in levels],
                [r["comparisons"][key]["waveform_relative_l2_norm"]
                 for r in levels],
                "o-", label=label,
            )
        axis.set_title(wave.upper())
        axis.set_xlabel("Physical translation [cm]")
        axis.set_ylabel("Relative L2 norm")
        axis.legend(fontsize=8)
    fig.savefig(root / "interface_sensitivity.png", dpi=160)
    plt.close(fig)

    kv = next(g for g in groups.values()
              if g["kind"] == "kv_grid_self_consistency")
    fig, axis = plt.subplots(figsize=(6, 4), layout="constrained")
    _plot_errors(axis, kv, [("finest_fd", "KV vs finest FD")])
    axis.set_title("KV grid self-consistency")
    fig.savefig(root / "kv_refinement.png", dpi=160)
    plt.close(fig)
    render_case(root / kv["name"] / "level-1", "finest_fd")


def _render_ramps(root, groups):
    fig, axes = plt.subplots(
        1, len(groups), figsize=(4*len(groups), 4),
        layout="constrained", squeeze=False,
    )
    try:
        for axis, group in zip(axes[0], groups):
            _plot_errors(axis, group, [
                ("physical_reference", "Independent ramp reference"),
                ("finest_fd", "Finest FD"),
            ])
            axis.set_title(group["name"])
            count = len(group["levels"])
            render_case(root / group["name"] / f"level-{count}",
                        "physical_reference")
            if (
                group["kind"] == "operational_ramp_reference"
                and group["axis"] == "dt_us"
            ):
                render_case(root / group["name"] / "level-1",
                            "physical_reference")
        fig.savefig(root / "ramp_refinement.png", dpi=160)
    finally:
        plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    try:
        for group in groups:
            study = group["levels"][0]["fixed_physical_reference"]
            rows = study["refinement"][1:]
            axis.loglog(
                [row["subdivisions_per_ramp"] for row in rows],
                [row["relative_l2_from_previous"] for row in rows],
                "o-", label=group["name"],
            )
        axis.set_xlabel("Subdivisions per ramp")
        axis.set_ylabel("Relative L2 change from previous reference")
        axis.legend()
        fig.savefig(root / "ramp_reference_refinement.png", dpi=160)
    finally:
        plt.close(fig)


def _render_pairwise(folder, traces, pairs):
    """Render traces, residuals and spectra in the synthetic window."""
    with np.load(folder/"traces.npz") as data:
        idx = data["synthetic_indices"]
        time = data["synthetic_time_us"][idx]
        fig, axes = plt.subplots(2, 2, figsize=(10, 6),
                                 layout="constrained")
        for name in traces:
            axes[0, 0].plot(time, data[f"synthetic_{name}"][idx], label=name)
        for pair in pairs:
            key = f"synthetic_{pair}"
            axes[0, 1].plot(time, data[f"{key}_residual"], label=pair)
            frequency = data[f"{key}_frequency_mhz"]
            axes[1, 0].plot(frequency, data[f"{key}_amplitude_error_db"],
                            label=pair)
            axes[1, 1].plot(frequency, data[f"{key}_wrapped_phase_error_rad"],
                            label=pair)
        for axis, ylabel, xlabel in zip(
            axes.flat,
            ("Velocity (cm/µs)", "Residual (cm/µs)", "Amplitude (dB)",
             "Wrapped phase (rad)"),
            ("Time (µs)", "Time (µs)", "Frequency (MHz)", "Frequency (MHz)"),
        ):
            axis.set(xlabel=xlabel, ylabel=ylabel)
            axis.legend()
        fig.savefig(folder/"comparison.png", dpi=150)
        plt.close(fig)


def _render_sampling(root, summary):
    """Render pairwise diagnostics and refinement from archives."""
    pairs = ("A-C", "B-C", "A-B")
    for number, _ in enumerate(summary["levels"], 1):
        _render_pairwise(root/f"level-{number}", ("A", "B", "C"), pairs)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for axis, levels, key, xlabel in (
        (axes[0], summary["levels"][:3], "dt_us", "dt (ns)"),
        (axes[1], summary["levels"][2:], "dx_cm", "dx (µm)"),
    ):
        factor = 1e3 if key == "dt_us" else 1e4
        for pair in pairs:
            axis.loglog(
                [factor*r[key] for r in levels],
                [r["windows"]["synthetic"][pair]["waveform_relative_l2_norm"]
                 for r in levels],
                "o-", label=pair,
            )
        axis.set(xlabel=xlabel, ylabel="Relative L2 norm")
        axis.legend()
    fig.savefig(root/"ramp_sampling.png", dpi=150)
    plt.close(fig)


def _render_reference_grid(root, summary):
    """Render grid errors and diagnostic spectra from archives."""
    with np.load(root/"comparison.npz") as data:
        idx = data["window_indices"]
        time = data["time_us"][idx]
        reference = data["reference_velocity"][idx]
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
        error, trace, residual, phase = axes.ravel()
        for row in summary["levels"]:
            tag = row["tag"]
            norm = row["waveform_relative_l2_norm"]
            marker = "x" if row["origin"] == "previous_clock" else "o"
            error.loglog(row["requested_ppw"], norm, marker, label=tag)
            if row["origin"] == "previous_clock":
                continue
            trace.plot(time, data[tag][idx], label=tag)
            residual.plot(time, data[tag][idx]-reference, label=tag)
            with np.load(root/f"{tag}.npz") as level:
                phase.plot(level["frequency_mhz"],
                           level["wrapped_phase_error_rad"], label=tag)
        trace.plot(time, reference, "k--", label="C")
        error.axhline(summary["limits"]["error"], color=".5", linestyle=":")
        error.set(xlabel="Points per wavelength", ylabel="Relative L2 vs C")
        trace.set(xlabel="Time (µs)", ylabel="Velocity (cm/µs)")
        residual.set(xlabel="Time (µs)", ylabel="FD−C (cm/µs)")
        phase.set(xlabel="Frequency (MHz)", ylabel="Wrapped phase (rad)")
        for axis in axes.flat:
            axis.legend(fontsize=8)
        fig.savefig(root/"reference_grid.png", dpi=150)
        plt.close(fig)
