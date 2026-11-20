"""Figure paths and plots for ultrasonic inversion results."""

import pathlib
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np


def _local_inversion_plot_paths(
    output_directory: pathlib.Path,
    label: str,
    name_prefix: Optional[str] = None,
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """Return local-result stems inside the record-specific directory.
    """
    output_directory = pathlib.Path(output_directory)
    prefix = output_directory.name if name_prefix is None else str(name_prefix)
    result_stem = output_directory / f"{prefix}{label}"
    return (
        result_stem,
        output_directory / f"{result_stem.name}_velocity_model",
        output_directory / f"{result_stem.name}_damping_model",
    )


def _filename_decimal(value: float, places: int = 4) -> str:
    """Format a decimal with a comma for use in a filename."""
    return f"{float(value):.{int(places)}f}".replace(".", ",")


def _plot_local_misfit_history(
    history,
    output_path,
    *,
    spectral_gamma: float,
) -> None:
    """Plot evaluated trials and the actually accepted best objective.
    """
    if not history:
        return
    iterations = np.asarray([row["iteration"] for row in history], dtype=int)
    best = np.asarray([row["best_misfit"] for row in history], dtype=float)
    trials = np.asarray([row["trial_misfit"] for row in history], dtype=float)
    accepted = np.asarray([row["accepted"] for row in history], dtype=bool)
    evaluated = iterations > 0
    fig, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    axis.plot(iterations, trials, color="0.65",
              linewidth=1, label="Trial objective")
    axis.step(iterations, best, where="post", linewidth=2,
              label="Best accepted objective")
    for mask, color, marker, label in (
        (evaluated & accepted, "tab:green", "o", "Accepted trial"),
        (evaluated & ~accepted, "tab:red", "x", "Rejected trial"),
    ):
        if np.any(mask):
            axis.scatter(iterations[mask], trials[mask],
                         color=color, marker=marker, label=label, zorder=3)
    axis.scatter(iterations[0], best[0], color="black",
                 marker="s", label="Initial model", zorder=4)
    axis.set_xlabel("Iteration")
    axis.set_ylabel(r"Complete misfit $J_\gamma$")
    axis.set_title(
        f"Local inversion: gamma={spectral_gamma:g}, "
        f"J: {best[0]:.5g} -> {best[-1]:.5g}"
    )
    axis.grid(alpha=0.25)
    axis.legend()
    if iterations.size == 1:
        axis.set_xlim(-0.5, 0.5)
    output_path = pathlib.Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _forward_plot_output_path(
    *,
    geometry_type,
    assembly_dict,
    gouge_velocity_1,
    gouge_velocity_2,
    gouge_damping_1,
    misfit,
    plot_output_path,
    plot_name_prefix,
):
    """Append a DDS stem to the supplied output directory.

    Convert gouge thickness from cm to mm for the label. For block
    geometry, return the supplied path object unchanged.
    """
    if geometry_type == "dds":
        damping_label = str(round(gouge_damping_1, 5)).replace(".", ",")
        velocity_label_1 = str(round(1e4 * gouge_velocity_1)).replace(".", ",")
        velocity_label_2 = str(round(1e4 * gouge_velocity_2)).replace(".", ",")
        misfit_label = _filename_decimal(misfit, 4)
        thickness_1_mm = 10.0 * float(assembly_dict["gouge_thickness_1"])
        thickness_2_mm = 10.0 * float(assembly_dict["gouge_thickness_2"])
        if np.isclose(gouge_velocity_1, gouge_velocity_2):
            velocity_part = f"vel_{velocity_label_1}"
        else:
            velocity_part = (
                f"vel1_{velocity_label_1}_vel2_{velocity_label_2}"
            )
        if np.isclose(thickness_1_mm, thickness_2_mm):
            thickness_part = ""
        else:
            h1_label = f"{thickness_1_mm:.3f}".replace(".", ",")
            h2_label = f"{thickness_2_mm:.3f}".replace(".", ",")
            thickness_part = f"_h1_{h1_label}mm_h2_{h2_label}mm"
        label = (
            f"{velocity_part}{thickness_part}_damping_{damping_label}"
            f"_misfit_{misfit_label}"
        )
        plot_output_name = f"{plot_name_prefix}{label}"
        plot_output_path = plot_output_path / plot_output_name

    return plot_output_path
