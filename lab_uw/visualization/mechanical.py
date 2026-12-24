"""Mechanical measurements on physical time axes."""

import numpy as np
from matplotlib.axes import Axes
from pandas import DataFrame


def plot_shear_stress(stress: Axes, time: np.ndarray, paired: DataFrame) -> None:
    """Draw synchronized shear stress, reporting unavailable observations."""
    stress_column = next(
        (c for c in ("shear_stress_MPa", "shear_stress", "shear") if c in paired),
        None,
    )
    if stress_column is None:
        stress.text(
            0.5,
            0.5,
            "Shear stress column unavailable",
            transform=stress.transAxes,
            ha="center",
        )
    else:
        stress.plot(
            time,
            np.asarray(paired[stress_column], dtype=float),
            color="black",
            linewidth=1.5,
        )
    stress.set_ylabel("Shear stress [MPa]", fontsize=18)
    stress.tick_params(labelsize=14)
    stress.grid(alpha=0.2)
    stress.set_title(
        "Intervallo selezionato: stress e dati in ingresso all'inversione",
        fontsize=20,
    )


def plot_mechanical_series(
    axis: Axes,
    times: np.ndarray,
    mechanical: DataFrame,
    thickness_column: str = "lt_ec_mm",
) -> None:
    """Overlay the measurements with independent, padded physical scales."""
    thickness = thickness_column
    series = [
        ("shear_stress_MPa", "Shear stress [MPa]", "tab:blue", "right", True),
        ("normal_stress_MPa", "Normal stress [MPa]", "tab:orange", "right", False),
        ("ob_disp", "Relative shear displacement [mm]", "tab:green", "left", True),
        (thickness, "Layer thickness [mm]", "tab:purple", "left", False),
    ]

    axes_per_side = {"left": 0, "right": 0}
    lines = []
    scales = []
    for name, label, color, side, primary in series:
        if name not in mechanical:
            continue
        values = mechanical[name].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            continue
        if name == "ob_disp":
            reference = finite[0]
            values = values - reference
            finite = finite - reference
        scale = axis.twinx() if lines else axis
        opposite = "left" if side == "right" else "right"
        scale.spines[opposite].set_visible(False)
        scale.spines[side].set_visible(True)
        scale.spines[side].set_position(("outward", 65 * axes_per_side[side]))
        scales.append((scale, side))
        scale.set_zorder(2 if primary else 1)
        scale.patch.set_visible(False)
        axes_per_side[side] += 1
        scale.spines[side].set_color(color)
        scale.tick_params(axis="y", colors=color)
        scale.set_ylabel(label, color=color)
        lower, upper = finite.min(), finite.max()
        span = upper - lower or max(abs(lower), 1.0)
        margin = 0.05 * span
        scale.set_ylim(lower - margin, upper + margin)
        (line,) = scale.plot(
            times,
            values,
            label=label,
            color=color,
            linewidth=1.5 if primary else 0.8,
            alpha=1.0 if primary else 0.25,
        )
        lines.append(line)

    # twinx() resets the host's tick side. Place ticks after all twins exist.
    for scale, side in scales:
        scale.yaxis.set_ticks_position(side)
        scale.yaxis.set_label_position(side)

    axis.set(
        xlabel="Experiment time [s]",
        title="Click start and end, or enter the times and click Confirm.",
    )
    axis.grid(axis="x", alpha=0.25)
    if lines:
        axis.figure.legend(
            handles=lines,
            loc="outside lower center",
            ncols=len(lines),
        )
