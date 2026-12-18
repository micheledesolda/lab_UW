"""Render publication figures from the frozen stopping experiment tables."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from lab_uw.visualization._style import PlotStyle

P = PlotStyle.PALETTE
STEPS = (15, 16, 17)
COLORS = (P["blu2"], P["red2"], P["green1"])


def export(fig, destination, name):
    """Use vector lines, embedded fonts and a 300 dpi print companion."""
    for axis in fig.axes:
        axis.grid(axis="y", alpha=0.25, linewidth=0.6)
        axis.set_axisbelow(True)
    for extension in ("pdf", "png"):
        fig.savefig(
            destination / f"{name}.{extension}",
            dpi=300,
            metadata={"CreationDate": None} if extension == "pdf" else {},
        )
    plt.close(fig)


def convergence(history):
    """Compare progress up to complete iterations at recorded process times."""
    fig, grid = plt.subplots(3, 4, figsize=(12, 7), sharex="col", sharey="row")
    curves = (
        ("alt", "Alternating", "ink", "--"),
        ("x1000", "÷1,000", "gray2", ":"),
        ("x100", "÷100", "green2", "-."),
        ("x10", "÷10", "brown1", "-"),
        ("off", "Gain stop off", "blu2", "-"),
        ("base", "Default", "red2", "-"),
    )
    cases = ("F0 · Uniform", "F1 · Calibrated", "H0 · Variable", "HC0 · Calibrated")
    for col, title in enumerate(cases):
        case = title.split()[0]
        grid[0, col].set_title(title + ("  γ = 1" if case == "F1" else "  γ = 0"))
        for mode, _, color, style in curves:
            data = history[(history["case"] == case) & (history["mode"] == mode)]
            end = data.iloc[-1]
            stopped = end.stop == "minimum_useful_gain_reached"
            for ax, key in zip(grid[:, col], ("J", "c", "nu"), strict=True):
                ax.plot(data.cpu, data[key], style, color=P[color])
                ax.plot(
                    end.cpu,
                    end[key],
                    "o" if stopped else "s",
                    ms=5,
                    color=P[color],
                    mfc=P[color] if stopped else "white",
                )
        grid[-1, col].set(xscale="log", xlabel="CPU time (s)")
    for ax, label in zip(
        grid[:, 0], ("Objective J", "Error in c (%)", "Error in ν (%)"), strict=True
    ):
        ax.set_ylabel(label)
    grid[0, 0].set_yscale("log")
    grid[1, 0].set_yscale("log")
    handles = [
        Line2D([], [], color=P[c], ls=s, label=label) for _, label, c, s in curves
    ]
    handles.extend(
        [
            Line2D([], [], color=P["ink"], ls="", marker=marker, mfc=fill, label=text)
            for marker, fill, text in (
                ("o", P["ink"], "Gain stop"),
                ("s", "white", "Cap"),
            )
        ]
    )
    fig.legend(handles=handles, loc="upper center", ncol=8, columnspacing=1.3)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def mark_regions(ax, layer, labels, dx, key):
    """Identify each physical gap and its two sampled transition zones."""
    for region, label in zip(layer.region.unique(), labels, strict=True):
        nodes = layer.x_cm[layer.region == region]
        if region.startswith("groove"):
            ax.axvspan(
                nodes.min() - dx / 2,
                nodes.max() + dx / 2,
                color=P["blu6"],
                alpha=0.5,
            )
        if key == "c":
            ax.text(
                nodes.mean(),
                1.05,
                label,
                transform=ax.get_xaxis_transform(),
                ha="center",
                weight="bold",
            )


def profiles(data):
    """Separate the two toothed contacts and retain global propagation coordinates."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex="col", sharey="row")
    for col, labels in enumerate(
        (("SB1", "Gouge 1", "CB1"), ("CB2", "Gouge 2", "SB2"))
    ):
        layer = data.iloc[col * 19 : (col + 1) * 19]
        x = layer.x_cm.to_numpy()
        dx = x[1] - x[0]
        for ax, key, factor in zip(axes[:, col], ("c", "nu"), (1, 1e4), strict=True):
            ax.set_xlim(x[0] - dx / 2, x[-1] + dx / 2)
            mark_regions(ax, layer, labels, dx, key)
            ax.plot(
                x,
                layer[key + "_true"] * factor,
                "--",
                color=P["ink"],
                label="True",
                zorder=5,
            )
            for i, color, marker, size in zip(
                STEPS, COLORS, ("o", "s", "^"), (6, 4, 2.5), strict=True
            ):
                ax.plot(
                    x,
                    layer[f"{key}{i}"] * factor,
                    color=color,
                    marker=marker,
                    markersize=size,
                    markerfacecolor="none",
                    label=f"Iteration {i}",
                )
        axes[1, col].set_xlabel("Propagation coordinate (cm)")
    axes[0, 0].set_ylabel("Velocity c (cm/µs)")
    axes[1, 0].set_ylabel("Kinematic viscosity ν (10⁻⁴ cm²/µs)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


def waveforms(data):
    """Show the fitted trace and unnormalized residuals on a shared time axis."""
    fig, axes = plt.subplots(3, 1, figsize=(10, 7))
    time = data.time_us
    for ax in axes[:2]:
        ax.set_xlim(0, 7)
        for start, end in ((0, 2), (6, 7)):
            ax.axvspan(start, end, color=P["gray6"], alpha=0.75)
    for i, color, style in zip(STEPS, COLORS, ("-", "--", "-."), strict=True):
        predicted = data[f"p{i}"]
        axes[0].plot(time, predicted, style, color=color, label=f"Iteration {i}")
        for ax in axes[1:]:
            ax.plot(time, (data.observed - predicted) * 1e3, style, color=color)
    axes[2].set(
        xlim=(3.9, 6),
        ylim=(-3.5, 3.5),
        xlabel="Time (µs)",
        ylabel="Residual detail\n(10⁻³ a.u.)",
    )
    axes[0].plot(
        time, data.observed, "o", ms=3, mfc="none", color=P["ink"], label="Observed"
    )
    axes[0].set_ylabel("Amplitude (a.u.)")
    axes[1].set(ylabel="Observed − predicted\n(10⁻³ a.u.)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def main():
    """Render the three panels into a caller-selected directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    destination = args.destination
    destination.mkdir(parents=True, exist_ok=True)
    PlotStyle()
    plt.rcParams.update(
        {
            "font.family": PlotStyle.FONT_TYPE,
            "font.size": 10,
            "axes.titlesize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "lines.linewidth": 1.45,
            "pdf.fonttype": 42,
        }
    )
    export(
        convergence(pd.read_csv(args.reference / "original/gain-history.csv")),
        destination,
        "convergence",
    )
    export(
        profiles(pd.read_csv(args.reference / "h0/profiles.csv")),
        destination,
        "h0-profiles",
    )
    export(
        waveforms(pd.read_csv(args.reference / "h0/waveforms.csv")),
        destination,
        "h0-waveforms",
    )


if __name__ == "__main__":
    main()
