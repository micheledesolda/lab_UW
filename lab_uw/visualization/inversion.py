"""Figure paths and plots for ultrasonic inversion results."""

import pathlib
from pathlib import Path
from typing import List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np

from ._style import PlotStyle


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


class InversionPlotter(PlotStyle):
    """Render waveform fits, STF updates and search diagnostics."""

    def plot_simulation_waveform(
        self,
        t: np.ndarray,
        sp_simulated: np.ndarray,
        sp_recorded: np.ndarray,
        misfit_interval: np.ndarray,
        outfile_path: Optional[str] = None,
    ) -> None:
        """
        Plot the simulated waveform against the recorded waveform,
        with alternating misfit shading and simulation drawn last.
        """
        if not all(arr.ndim == 1 for arr in [t, sp_simulated, sp_recorded]):
            raise ValueError(
                "t, sp_simulated, and sp_recorded must be 1D numpy arrays."
            )
        if not (len(t) == len(sp_simulated) == len(sp_recorded)):
            raise ValueError(
                "t, sp_simulated, and sp_recorded must have the same length."
            )

        # bump up title/fonts for emphasis
        # PLOT_MISFIT_MASK_COMPAT_V1
        # The optimizer may supply sample indices or a boolean mask.
        # Convert for plotting and preserve the objective interval.
        misfit_interval = np.asarray(misfit_interval)
        if misfit_interval.ndim != 1:
            raise ValueError(
                "misfit_interval must be a 1D mask or index array."
            )
        if misfit_interval.dtype.kind == 'b':
            if misfit_interval.size != t.size:
                raise ValueError(
                    "A boolean misfit mask must match the time axis."
                )
            misfit_interval = np.flatnonzero(misfit_interval)
        elif misfit_interval.size:
            if misfit_interval.dtype.kind not in 'iu':
                raise ValueError("Misfit sample indices must be integers.")
            if np.any(misfit_interval < 0) or np.any(
                misfit_interval >= t.size
            ):
                raise ValueError(
                    "Misfit sample indices are outside the time axis."
                )

        title_fs = int(1.2 * self.settings['fontsize_title'])
        label_fs = int(1.1 * self.settings['fontsize_labels'])

        fig, ax = plt.subplots(figsize=self.settings['figure_size'])

        # colors for shading
        light = self.get_color('misfit_light')
        dark = self.get_color('misfit_dark')

        # --- alternating misfit shading ---
        if misfit_interval.size:
            idx = np.sort(np.unique(misfit_interval))
            gaps = np.where(np.diff(idx) > 1)[0]
            blocks = np.split(idx, gaps + 1)

            # region before first block
            ax.axvspan(t[0], t[blocks[0][0]], color=light, alpha=0.3, zorder=1)

            # shade each misfit block (dark) and gap (light)
            for i, blk in enumerate(blocks):
                ax.axvspan(
                    t[blk[0]], t[blk[-1]], color=dark, alpha=0.5, zorder=2
                )
                if i + 1 < len(blocks):
                    nxt = blocks[i + 1]
                    ax.axvspan(
                        t[blk[-1]], t[nxt[0]], color=light, alpha=0.3, zorder=1
                    )

            # region after last block
            ax.axvspan(
                t[blocks[-1][-1]], t[-1], color=light, alpha=0.3, zorder=1
            )

            # label the first misfit block
            y0 = np.min(sp_recorded)
            ax.text(
                t[blocks[0][0]],
                y0,
                'Misfit Evaluation Interval',
                ha='left',
                fontsize=label_fs,
                color=self.get_color('shadow'),
                zorder=3,
            )
        else:
            print("Misfit interval is empty; cannot shade region.")

        # --- plot the data, simulation on top ---
        ax.plot(
            t,
            sp_recorded,
            label="Recorded Waveform",
            color=self.get_color('observed'),
            linewidth=self.settings['line_width'],
            zorder=2,
        )
        ax.plot(
            t,
            sp_simulated,
            label="Simulated Waveform",
            color=self.get_color('synthetic'),
            linewidth=2 * self.settings['line_width'],
            alpha=0.8,
            zorder=4,
        )

        # --- formatting ---
        ax.set_title(
            "Ultrasonic Wave Simulation",
            fontsize=title_fs,
            color=self.get_color('primary'),
        )
        ax.set_xlabel(
            "Time [$\\mu s$]",
            fontsize=label_fs,
            color=self.get_color('primary'),
        )
        ax.set_ylabel(
            "Amplitude [a.u.]",
            fontsize=label_fs,
            color=self.get_color('primary'),
        )
        ax.tick_params(
            axis='both',
            which='major',
            labelsize=self.settings['fontsize_ticks'],
            colors=self.get_color('shadow'),
        )
        ax.grid(alpha=0.2, color=self.get_color('shadow'))

        ax.set_xlim(left=t[100], right=t[-1])

        ax.legend(
            fontsize=self.settings['fontsize_ticks'],
            facecolor=self.get_color('background'),
            edgecolor=self.get_color('shadow'),
            framealpha=0.8,
        )

        fig.tight_layout()
        self.output_path_choice(fig=fig, outfile_path=outfile_path)

    def plot_l2_norm_vs_velocity(
        self,
        velocity: np.ndarray,
        L2norm: np.ndarray,
        outfile_path: Optional[str] = None,
    ) -> None:
        """
        Plot the L2 norm vs velocity.
        """
        if velocity.ndim != 1 or L2norm.ndim != 1:
            raise ValueError("velocity and L2norm must be 1D numpy arrays.")
        if len(velocity) != len(L2norm):
            raise ValueError("velocity and L2norm must have the same length.")

        fig, ax = plt.subplots(figsize=self.settings['figure_size'])

        # Plot using semantic colors
        ax.plot(
            velocity,
            L2norm,
            color=self.get_color('synthetic'),
            linewidth=self.settings['line_width'],
        )

        ax.set_xlabel(
            'Velocity (cm/$\\mu$s)',
            fontsize=self.settings['fontsize_labels'],
            color=self.get_color('primary'),
        )
        ax.set_ylabel(
            'L2 Norm of Residuals',
            fontsize=self.settings['fontsize_labels'],
            color=self.get_color('primary'),
        )
        ax.set_title(
            'L2 Norm vs Velocity',
            fontsize=self.settings['fontsize_title'],
            color=self.get_color('primary'),
        )
        ax.tick_params(
            axis='both',
            which='major',
            labelsize=self.settings['fontsize_ticks'],
            colors=self.get_color('shadow'),
        )
        ax.grid(alpha=0.3, color=self.get_color('shadow'))

        fig.tight_layout()
        self.output_path_choice(fig=fig, outfile_path=outfile_path)

    def plot_original_vs_updated_stf(
        self,
        t: np.ndarray,
        stf_updated: np.ndarray,
        stf_original: np.ndarray,
        min_time: float,
        max_time: float,
        outfile_path: Optional[str] = None,
    ) -> None:
        """
        Plot the simulated waveform against the recorded waveform.
        """
        if not all(arr.ndim == 1 for arr in [t, stf_updated, stf_original]):
            raise ValueError(
                "t, stf_updated, and stf_original must be 1D numpy arrays."
            )
        if not (len(t) == len(stf_updated) == len(stf_original)):
            raise ValueError(
                "t, stf_updated, and stf_original must have the same length."
            )

        fig, ax = plt.subplots(figsize=self.settings['figure_size'])

        # Plot original and updated STF using semantic colors
        ax.plot(
            t,
            stf_original,
            label="Original STF",
            color=self.get_color('observed'),
            linewidth=self.settings['line_width'],
            zorder=2,
        )
        ax.plot(
            t,
            stf_updated,
            label="Updated STF",
            color=self.get_color('synthetic'),
            linewidth=2 * self.settings['line_width'],
            alpha=1.0,
            zorder=4,
        )

        # Title and labels
        ax.set_title(
            "Updating Source Time Function with FWI",
            fontsize=self.settings['fontsize_title'],
            color=self.get_color('primary'),
        )
        ax.set_xlabel(
            "Time [$\\mu s$]",
            fontsize=self.settings['fontsize_labels'],
            color=self.get_color('primary'),
        )
        ax.set_ylabel(
            "Amplitude [a.u.]",
            fontsize=self.settings['fontsize_labels'],
            color=self.get_color('primary'),
        )

        # Axis limits, grid, ticks, legend
        ax.set_xlim(left=min_time, right=max_time)
        ax.grid(alpha=0.3, color=self.get_color('shadow'))
        ax.tick_params(
            axis='both',
            which='major',
            labelsize=self.settings['fontsize_ticks'],
            colors=self.get_color('shadow'),
        )
        ax.legend(
            fontsize=self.settings['fontsize_ticks'],
            facecolor=self.get_color('background'),
            edgecolor=self.get_color('shadow'),
        )

        fig.tight_layout()
        self.output_path_choice(fig=fig, outfile_path=outfile_path)

    def plot_boxplot_parameters(
        self,
        param_matrix: np.ndarray,
        param_labels: List[str],
        title: str,
        ylabel: str,
        outfile_path: Optional[Union[str, Path]] = None,
    ) -> None:
        """
        Creates a box plot for the given parameter matrix.
        """
        fig, ax = plt.subplots(figsize=self.settings['figure_size'])

        box = ax.boxplot(param_matrix, patch_artist=True, showmeans=True)

        # Customize box colors
        for patch in box['boxes']:
            patch.set(facecolor=self.get_color('highlight'), alpha=0.5)
        for median in box['medians']:
            median.set(color=self.get_color('accent'), linewidth=2)
        for mean_line in box['means']:
            mean_line.set(
                marker='o',
                markerfacecolor=self.get_color('synthetic'),
                markeredgecolor=self.get_color('synthetic'),
                markersize=6,
            )

        # X‑axis labels
        ax.set_xticks(np.arange(1, len(param_labels) + 1))
        ax.set_xticklabels(
            param_labels,
            rotation=0,
            fontsize=self.settings['fontsize_ticks'],
            color=self.get_color('shadow'),
        )

        # Title and y‑label
        ax.set_title(
            title,
            fontsize=self.settings['fontsize_title'],
            fontname=self.FONT_TYPE,
            color=self.get_color('primary'),
        )
        ax.set_ylabel(
            ylabel,
            fontsize=self.settings['fontsize_labels'],
            color=self.get_color('primary'),
        )

        ax.tick_params(
            axis='y',
            which='major',
            labelsize=self.settings['fontsize_ticks'],
            colors=self.get_color('shadow'),
        )
        ax.grid(alpha=0.1, color=self.get_color('shadow'))

        fig.tight_layout()
        self.output_path_choice(fig=fig, outfile_path=outfile_path)

    def plot_histogram_l2_distribution(
        self,
        data: np.ndarray,
        bins: int,
        title: str,
        xlabel: str,
        ylabel: str,
        outfile_path: Optional[Union[str, Path]] = None,
    ) -> None:
        """
        Creates a histogram for the given data.
        """
        fig, ax = plt.subplots(figsize=self.settings['figure_size'])

        # Histogram bars with semantic colors
        ax.hist(
            data,
            bins=bins,
            color=self.get_color('highlight'),
            edgecolor=self.get_color('shadow'),
            alpha=0.7,
        )

        # Title and axis labels
        ax.set_title(
            title,
            fontsize=self.settings['fontsize_title'],
            fontname=self.FONT_TYPE,
            color=self.get_color('primary'),
        )
        ax.set_xlabel(
            xlabel,
            fontsize=self.settings['fontsize_labels'],
            color=self.get_color('primary'),
        )
        ax.set_ylabel(
            ylabel,
            fontsize=self.settings['fontsize_labels'],
            color=self.get_color('primary'),
        )

        # Tick styling and grid
        ax.tick_params(
            axis='both',
            which='major',
            labelsize=self.settings['fontsize_ticks'],
            colors=self.get_color('shadow'),
        )
        ax.grid(alpha=0.1, color=self.get_color('shadow'))

        fig.tight_layout()
        self.output_path_choice(fig=fig, outfile_path=outfile_path)

    def plot_scatter_l2_vs_parameters(
        self,
        param_list: List[Tuple[str, np.ndarray]],
        l2_values: np.ndarray,
        title: str,
        best_index: int = 0,
        outfile_path: Optional[Union[str, Path]] = None,
    ) -> None:
        """
        Creates scatter plots of L2 misfit vs. each parameter in
        subplots.
        """
        n_params = len(param_list)
        n_cols = 4
        n_rows = int(np.ceil(n_params / n_cols))

        fig, axs = plt.subplots(
            n_rows,
            n_cols,
            figsize=self.settings['figure_size'],
            tight_layout=True,
        )
        axs = axs.flatten()

        for i, (label, param_data) in enumerate(param_list):
            ax = axs[i]
            # scatter all points
            ax.scatter(
                param_data,
                l2_values,
                s=30,
                c=self.get_color('observed'),
                alpha=0.7,
                edgecolors=self.get_color('shadow'),
            )
            ax.set_xlabel(
                label,
                fontsize=self.settings['fontsize_labels'],
                color=self.get_color('primary'),
            )
            ax.set_ylabel(
                "L2 Misfit",
                fontsize=self.settings['fontsize_labels'],
                color=self.get_color('primary'),
            )

            # highlight best point
            best_val = param_data[best_index]
            best_l2 = l2_values[best_index]
            ax.scatter(
                best_val,
                best_l2,
                s=100,
                c=self.get_color('highlight'),
                marker="*",
                zorder=5,
            )

            ax.tick_params(
                axis='both',
                which='major',
                labelsize=self.settings['fontsize_ticks'],
                colors=self.get_color('shadow'),
            )
            ax.grid(alpha=0.1, color=self.get_color('shadow'))

            min_l2 = np.nanmin(l2_values)
            max_l2 = np.nanmax(l2_values)
            max_ylim = max_l2 if max_l2 < 1.5 * min_l2 else 1.5 * min_l2
            ax.set_ylim([min_l2, max_ylim])

        # hide unused subplots
        for j in range(n_params, n_rows * n_cols):
            axs[j].axis('off')

        fig.suptitle(
            title,
            fontsize=self.settings['fontsize_title'],
            fontname=self.FONT_TYPE,
            color=self.get_color('primary'),
        )
        fig.tight_layout()
        self.output_path_choice(fig=fig, outfile_path=outfile_path)

    def misfit_map(
        self,
        misfit_grid: np.ndarray,
        unique_damps: np.ndarray,
        unique_vels: np.ndarray,
        outfile_path: Optional[Union[str, Path]] = None,
    ) -> None:
        """
        Plots a 2D misfit surface given a misfit grid.
        """
        fig, ax = plt.subplots(figsize=self.settings['figure_size'])

        # Display misfit surface
        im = ax.imshow(
            misfit_grid,
            origin='lower',
            extent=[
                min(unique_damps),
                max(unique_damps),
                min(unique_vels),
                max(unique_vels),
            ],
            aspect='auto',
            cmap=self.settings.get('cmap_misfit', 'viridis'),
        )

        # Colorbar with semantic styling
        cbar = fig.colorbar(im, ax=ax, pad=0.04)
        cbar.set_label(
            "Misfit (L2 norm)",
            fontsize=self.settings['fontsize_labels'],
            color=self.get_color('primary'),
        )
        cbar.ax.yaxis.set_tick_params(
            labelsize=self.settings['fontsize_ticks'],
            colors=self.get_color('shadow'),
        )
        plt.setp(cbar.ax.get_yticklabels(), color=self.get_color('shadow'))

        # Axes labels and title
        ax.set_xlabel(
            "Damping",
            fontsize=self.settings['fontsize_labels'],
            color=self.get_color('primary'),
        )
        ax.set_ylabel(
            "Velocity",
            fontsize=self.settings['fontsize_labels'],
            color=self.get_color('primary'),
        )
        ax.set_title(
            "2D Misfit Surface",
            fontsize=self.settings['fontsize_title'],
            fontname=self.FONT_TYPE,
            color=self.get_color('primary'),
        )

        # Tick and grid styling
        ax.tick_params(
            axis='both',
            which='major',
            labelsize=self.settings['fontsize_ticks'],
            colors=self.get_color('shadow'),
        )
        ax.grid(alpha=0.2, color=self.get_color('shadow'))

        fig.tight_layout()
        self.output_path_choice(fig=fig, outfile_path=outfile_path)


def density_plot(sim, output_path):
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    x = np.asarray(sim.grid_handler.spatial_axis) * 10.0
    ax.plot(
        x, sim.velocity_model_handler.density_array, color="tab:purple", lw=1.5
    )
    for key in ("gouge_1", "gouge_2"):
        ii = sim.velocity_model_handler.idx_dict[key]
        if len(ii):
            ax.axvspan(x[ii[0]], x[ii[-1]], color="tab:orange", alpha=0.13)
    ax.set(
        xlabel="Position [mm]",
        ylabel=r"Density [g/cm$^3$]",
        title="Density profile: orange regions are the gouge layers",
    )
    ax.grid(alpha=0.2)
    fig.savefig(str(output_path), dpi=180)
    plt.close(fig)
