"""Static figures for the S slab verification, with no simulation or file reads."""

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def _panels():
    fig = Figure(figsize=(14, 10), layout="constrained")
    FigureCanvasAgg(fig)
    return fig, fig.subplots(3, 2)


def reference(output: Path, arrays: dict, widths: list) -> None:
    """Save transfer and pulse responses for the SI reference."""

    figure = Figure(figsize=(10, 4), layout="constrained")
    FigureCanvasAgg(figure)
    h, trace = figure.subplots(1, 2)
    bins = arrays["computed_bins"]
    h.plot(arrays["frequency_hz"][bins] / 1e6, np.abs(arrays["voltage_transfer"][bins]))
    h.set(xlabel="Frequency (MHz)", ylabel="|Vrx / Vth|")
    for width, voltage in zip(widths, arrays["filtered_voltage_V"], strict=True):
        trace.plot(arrays["time_s"] * 1e6, voltage, label=f"{width} ns")
    trace.set(xlabel="Time (µs)", ylabel="Filtered receiver voltage (V)")
    trace.legend()
    figure.savefig(output / "pzt_block_s.png", dpi=150)


def propagation(
    frequency: np.ndarray,
    phases: list,
    mobilities: list,
    transfers: list,
    clock: np.ndarray,
    waves: list,
    output: Path,
) -> None:
    """Plot full-slab complex responses and the direct instrument voltage."""
    fig, axes = _panels()
    fig.suptitle(
        "Shear transmission   /   50 mm steel   •   5 × 5 mm plates   •   Q80 fit",
        fontsize=17,
    )
    f = frequency / 1e6
    band = (f >= 3) & (f <= 6)
    labels = ("Plane wave", "Finite aperture")
    colors = ("#15537c", "#c54b19")
    for row, (data, title, unit) in enumerate(
        (
            (mobilities, "Slab transmission including echoes", "|Yᵣₜ|  [(m/s)/N]"),
            (transfers, "Loaded voltage response including echoes", "|H|  [V/V]"),
        )
    ):
        left, right = axes[row]
        for values, label, color in zip(data, labels, colors, strict=True):
            left.plot(f[band], abs(values[band]), color=color, lw=1, label=label)
        left.set_ylim(bottom=0)
        left.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
        left.set(title=title, xlabel="Frequency [MHz]", ylabel=unit)
        right.plot(f[band], phases[row][band], ".", color="#126959", ms=2.7)
        right.set(
            title="Phase of finite / plane",
            xlabel="Frequency [MHz]",
            ylabel="Phase [°]",
        )
        for ax in (left, right):
            ax.set_xlim(3, 6)
            for x in (3.5, 4.3, 5.2):
                ax.axvline(x, color="0.5", ls=":", lw=1)
    left, right = axes[2]
    for wave, label, color in zip(waves, labels, colors, strict=True):
        left.plot(clock, wave, color=color, label=label)
    left.legend(frameon=False)
    left.set_title("Direct window  ·  before observation gain")
    right.plot(clock, waves[1] - waves[0], color="#126959")
    right.set_title("Direct residual  ·  finite − plane")
    for ax in (left, right):
        ax.set(xlabel="Time [µs]", ylabel="Voltage [V]", xlim=(clock[0], clock[-1]))
    for ax in axes.flat:
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=180)


def observation(
    path: Path,
    record: int,
    clock: np.ndarray,
    f: np.ndarray,
    traces: np.ndarray,
    moduli: np.ndarray,
    phase: np.ndarray,
    scale: float | None,
) -> None:
    """Compare direct records at the supplied scale and phase support."""
    fig, axes = _panels()
    fig.suptitle(
        f"S calibration  /  50 mm steel  •  100 ns  •  ch1  •  record {record:06d}",
        fontsize=17,
    )
    time, full, peak, angles, residual, start = axes.flat
    colors = ("#16263d", "#ce5818", "#00837a")
    labels = ("Measured", "Plane wave", "Finite aperture")
    for i, (signal, amp, color, label) in enumerate(
        zip(traces, moduli, colors, labels, strict=True)
    ):
        for ax in (time, start):
            ax.plot(clock, signal, color=color, lw=1.6, label=label)
        for ax in (full, peak):
            ax.plot(f, amp, color=color, lw=1.8)
        if i:
            residual.plot(clock, signal - traces[0], color=color, lw=1.5)
            angles.plot(f, phase[i - 1], ".", color=color, ms=5)
    time.legend(loc="lower right", frameon=False)
    time.set(title="Direct window", xlim=(15, 18.7))
    residual.set(title="Residual   /   model − measurement", xlim=(15, 18.7))
    start.set(title="Leading edge", xlim=(15.85, 16.55))
    full.set(title="Direct spectrum", xlim=(0, 12))
    peak.set(title="Main peak", xlim=(3, 5.5))
    angles.set(
        title="Phase   /   model − measurement   •   joint support ≥ 10%",
        ylabel="Wrapped phase [°]",
        xlim=(3, 5.5),
        ylim=(-185, 185),
        yticks=[-180, -90, 0, 90, 180],
    )
    for ax in (time, residual, start):
        ax.set(
            xlabel="Time after trigger [µs]",
            ylabel="Equivalent counts" if scale else "Amplitude / absolute peak",
        )
    for ax in (full, peak):
        ax.set(
            ylabel="|FFT| [equivalent counts]" if scale else "|FFT| / maximum",
            ylim=(0, 1.08 * moduli.max()),
        )
    for ax in (full, peak, angles):
        ax.set_xlabel("Frequency [MHz]")
    for ax in axes.flat:
        ax.grid(alpha=0.21)
        ax.spines[["top", "right"]].set_visible(False)
    caption = (
        f"Assumed ADC conversion  •  {scale:.3f} counts per V  •  ADC unverified"
        if scale
        else "Own peak per trace and spectrum  •  no shifts or polarity changes"
    )
    fig.supxlabel(caption, fontsize=11)
    fig.savefig(path, dpi=180)
