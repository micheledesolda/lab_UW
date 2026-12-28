"""Combined figures for synchronized traces, differences and noise."""

import matplotlib.pyplot as plt
import numpy as np

from .mechanical import plot_shear_stress


def plot_inspection_overview(product, plotter, paired, output):
    """
    Draw synchronized mechanical stress and the exact input traces.
    """
    time = np.asarray(paired["uw_time_s"], dtype=float)
    trace_time = product.metadata["time_ax_waveform"]
    values, xedges, yedges = plotter._bounded_map(
        product.waveform_data, time, trace_time, signed=True
    )
    fig, (stress, map_ax) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(13, 9),
        gridspec_kw={"height_ratios": [1, 2]},
        layout="constrained",
    )
    plot_shear_stress(stress, time, paired)
    peak = float(np.max(np.abs(values))) or 1.0
    image = map_ax.pcolormesh(
        xedges,
        yedges,
        values.T,
        cmap="RdBu_r",
        vmin=-peak,
        vmax=peak,
        shading="flat",
        rasterized=True,
    )
    map_ax.set_ylabel(r"Time after trigger [$\mu$s]", fontsize=18)
    map_ax.set_xlabel("Synchronized experiment time [s]", fontsize=18)
    map_ax.tick_params(labelsize=14)
    map_ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    map_ax.set_ylim(trace_time[0], trace_time[-1])
    if len(time) > 1:
        map_ax.set_xlim(time[0], time[-1])
    color = fig.colorbar(image, ax=map_ax, pad=0.02)
    color.set_label(
        f"Amplitude [{product.metadata.get('amplitude_unit', 'a.u.')}]",
        fontsize=16,
    )
    color.ax.tick_params(labelsize=14)
    plotter.output_path_choice(fig=fig, outfile_path=str(output))


def plot_adaptive_gate(time, a, b, signal_mask, noise_mask, d, path):
    """Render the gate comparison with the original amplitudes."""
    j = d["data_reference_misfit"]
    jn = d["noise_pair_misfit"]
    threshold = d["effective_threshold"]
    ts = time[signal_mask]
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(10, 8.5),
        gridspec_kw={"height_ratios": [2, 1.5, 1]},
        constrained_layout=True,
    )
    try:
        reference = d["reference_rec_n"]
        current = d["current_rec_n"]
        axes[0].plot(ts, a[signal_mask], label=f"Reference: record {reference}", lw=1.6)
        axes[0].plot(
            ts, b[signal_mask], label=f"Current trace: record {current}", lw=1.4
        )
        axes[0].set_ylabel("Observed amplitude")
        axes[0].legend(fontsize=9)
        axes[0].grid(alpha=0.2)
        description = d.get("data_description", "Adaptive gate comparison")
        axes[0].set_title(
            f"{description} — {d.get('gate_status', '')}\n"
            f"D = {d['relative_L2_norm']:.5f}; J = {j:.6g}; "
            f"threshold J = {threshold:.6g}",
            fontsize=12,
        )
        delta = b[signal_mask] - a[signal_mask]
        noise_delta = b[noise_mask] - a[noise_mask]
        rms = float(np.sqrt(np.mean(noise_delta**2)))
        axes[1].plot(ts, delta, label="Direct-arrival difference", lw=1.3)
        axes[1].axhspan(
            -rms, rms, color="gray", alpha=0.2, label="± RMS of the noise difference"
        )
        axes[1].axhline(0, color="black", lw=0.6)
        axes[1].set_ylabel("Current − reference")
        axes[1].set_xlabel("Waveform time [µs]")
        axes[1].grid(alpha=0.2)
        axes[1].legend(fontsize=9)
        # The RMS shading is descriptive.
        labels = ["Direct-arrival difference", "Equivalent noise", "Decision threshold"]
        axes[2].bar(labels, [j, jn, threshold], color=["#2476a2", "#dd8732", "#677b68"])
        axes[2].set_ylabel("Squared relative L2 norm")
        axes[2].grid(axis="y", alpha=0.2)
        axes[2].set_ylim(0, 1.25 * max(j, jn, threshold, 1e-15))
        for i, value in enumerate([j, jn, threshold]):
            axes[2].text(i, value, f"{value:.5g}", ha="center", va="bottom", fontsize=9)
        fig.savefig(path, dpi=160)
    finally:
        plt.close(fig)


def plot_acquisition_differences(
    results, time, first, last, mask, gamma, wave_type, prefix, noise_mask=None
):
    fig, ax = plt.subplots(figsize=(12, 4.8), constrained_layout=True)
    ax.plot(
        [r["current_time_s"] for r in results],
        _series(results, "J_between_successive"),
        lw=0.9,
    )
    if not results:
        ax.text(
            0.5,
            0.5,
            "At least one pair of selected traces is required",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    ax.set_xlabel("Experiment time [s]")
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    ax.set_ylabel(r"Misfit between consecutive traces, $J_\gamma$")
    label = str(wave_type or "").replace("_", "").upper()
    ax.set_title(f"{label} waves: consecutive acquisition differences — γ={gamma:g}")
    ax.grid(alpha=0.25)
    fig.savefig(prefix.with_name(prefix.name + "_successive.png"), dpi=180)
    plt.close(fig)
    if noise_mask is not None:
        _plot_noise_comparison(results, gamma, prefix)
    fig, ax = plt.subplots(figsize=(10, 4.2), constrained_layout=True)
    ax.plot(time, first, label="First selected trace", lw=1.0)
    ax.plot(time, last, label="Last selected trace", lw=1.0, alpha=0.8)
    ax.axvspan(
        time[mask][0],
        time[mask][-1],
        color="tab:green",
        alpha=0.15,
        label="Shared comparison window",
    )
    if noise_mask is not None:
        ax.axvspan(
            time[noise_mask][0],
            time[noise_mask][-1],
            color="tab:orange",
            alpha=0.15,
            label="Noise window",
        )
    ax.set_xlabel("Waveform time [µs]")
    ax.set_ylabel("Preprocessed amplitude")
    ax.set_title("Direct-arrival window")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(prefix.with_name(prefix.name + "_window.png"), dpi=160)
    plt.close(fig)


def _series(results, key):
    return [np.nan if row[key] is None else row[key] for row in results]


def _plot_noise_comparison(results, gamma, prefix):
    fig, axes = plt.subplots(
        2, 1, figsize=(12, 7.5), sharex=True, constrained_layout=True
    )
    acquisition = [r["current_time_s"] for r in results]

    axes[0].plot(
        acquisition,
        _series(results, "relative_l2"),
        lw=0.8,
        label="Direct-arrival difference, L2",
    )
    axes[0].plot(
        acquisition,
        _series(results, "J_noise_equivalent_signal_L2"),
        lw=0.8,
        alpha=0.85,
        label="Noise scaled to signal energy, L2",
    )
    axes[0].set_ylabel("Difference / signal energy")
    axes[0].set_title("Signal and noise differences")
    axes[1].plot(
        acquisition,
        _series(results, "J_noise_relative"),
        lw=0.8,
        color="tab:orange",
        label=f"Relative norm in the noise window, γ={gamma:g}",
    )
    axes[1].set_ylabel("Difference / noise energy")
    axes[1].set_xlabel("Experiment time [s]")
    for ax in axes:
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9)
    fig.savefig(prefix.with_name(prefix.name + "_noise_comparison.png"), dpi=180)
    plt.close(fig)
