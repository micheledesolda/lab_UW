"""Figure paths and plots for ultrasonic inversion results."""

import pathlib
from pathlib import Path
from typing import List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np

from ._style import DDS_MODE_LABELS, PlotStyle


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
    context="Local inversion",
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
    axis.step(iterations, best, where="post", linewidth=2, color=SIMULATED,
              label="Best accepted objective")
    for mask, color, marker, label in (
        (evaluated & accepted, SIMULATED, "o", "Accepted trial"),
        (evaluated & ~accepted, "#596982", "x", "Rejected trial"),
    ):
        if np.any(mask):
            axis.scatter(iterations[mask], trials[mask],
                         color=color, marker=marker, label=label, zorder=3)
    axis.scatter(iterations[0], best[0], color="black",
                 marker="s", label="Initial model", zorder=4)
    axis.set_xlabel("Iteration")
    axis.set_ylabel(r"Complete misfit $J_\gamma$")
    axis.set_title(
        f"{context} · gamma={spectral_gamma:g}, "
        f"J: {best[0]:.5g} -> {best[-1]:.5g}"
    )
    style_dds_axes(axis)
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


OBSERVED = "#2d58a2"
SIMULATED = "#dc755e"
INK = "#203a7a"
WINDOW = "#fae8a7"


def style_dds_axes(axis):
    axis.set_facecolor("#fbfcfe")
    axis.grid(alpha=.2, color="#8192a9")
    axis.title.set_color(INK)


def _draw_trace_axes(
    axis, time, observed, synthetic, interval, *, legend=True,
):
    from lab_uw.processing.windows import contiguous_segments

    for i, segment in enumerate(contiguous_segments(interval)):
        first, last = segment[0], segment[-1]
        lower = (time[first - 1] + time[first]) / 2 if first else time[0]
        upper = (time[last] + time[last + 1]) / 2 if (
            last + 1 < len(time)
        ) else time[-1]
        axis.axvspan(
            lower, upper, color=WINDOW, alpha=.8,
            label="Finestra di misfit" if i == 0 else None,
        )
    axis.plot(time, observed, color=OBSERVED, label="Osservato", lw=1.4)
    axis.plot(time, synthetic, color=SIMULATED, label="Simulato", lw=1.4)
    axis.set(xlabel="Tempo [µs]", ylabel="Ampiezza [u.a.]")
    if legend:
        axis.legend(fontsize=8, loc="best")
    style_dds_axes(axis)


def dds_result_state(row):
    if row.get("diagnostic_profiles_only"):
        raise ValueError("Risultato diagnostico dentini, stato DDS assente.")
    try:
        state = row.get("global_continuation_state") or row[
            "local_continuation_state"
        ]
        if not state or not state["restart_runtime"]["simulation"]:
            raise KeyError("restart_runtime")
    except KeyError as error:
        raise ValueError("Checkpoint DDS incompleto.") from error
    return state


def saved_result_title(row):
    global_row = "global_best_misfit" in row
    state_key = (
        "global_continuation_state" if global_row
        else "local_continuation_state"
    )
    state = row.get(state_key) or {}
    assembly = state.get("assembly_dict", {})
    attrs = state.get("simulation_attributes", {})
    if global_row:
        mode = row.get("selected_material_model")
    else:
        mode = row.get("local_material_selection", {}).get("mode")
        if mode is None:
            policy = attrs.get("optimization_policy") or {}
            mode = policy.get("material_mode")
    phase = "Globale" if global_row else "Locale"
    if row.get("forward_evaluated") is False:
        phase += " · modello riusato"
    polarization = str(assembly.get("wave_type", "?")).lstrip("_").upper()
    return (
        f"{phase} {polarization} · record {row['rec_n']}\n"
        f"{DDS_MODE_LABELS.get(mode, mode or 'modalità non registrata')}"
    )


def verify_saved_pair(rows, *, time_tolerance_s):
    """Validate an explicit pair by phase, polarization and time."""
    if len(rows) != 2:
        raise ValueError("Specificare esattamente due risultati P/S.")
    waves = {
        str(dds_result_state(r)["assembly_dict"].get("wave_type", "")).lower()
        for r in rows
    }
    if waves != {"_p", "_s"} or (
        ("global_best_misfit" in rows[0]) != ("global_best_misfit" in rows[1])
    ):
        raise ValueError("La coppia richiede P e S nella stessa fase.")
    times = [r.get("uw_acquisition_time_s") for r in rows]
    if any(time is None or not np.isfinite(time) for time in times):
        raise ValueError(
            "Abbinamento P/S non verificabile: manca il tempo UW in secondi."
        )
    if (
        not np.isfinite(time_tolerance_s)
        or time_tolerance_s < 0 or abs(times[0] - times[1]) > time_tolerance_s
    ):
        raise ValueError("Tempi di acquisizione P/S incompatibili.")


def _draw_dds_comparison(axes, row, state):
    from lab_uw.processing.spectra import compare_spectral_shapes
    from lab_uw.processing.windows import sample_interval_mask

    if row.get("forward_evaluated") is False:
        raise ValueError("Nessuna traccia valutata sul record riusato.")
    runtime = state["restart_runtime"]["simulation"]
    attrs = state["simulation_attributes"]
    time = np.asarray(runtime["observed_time"])
    observed = np.asarray(runtime["observed_waveform"])
    synthetic = np.asarray(attrs["synthetic_waveform"])
    if (
        time.ndim != 1 or time.shape != observed.shape
        or time.shape != synthetic.shape
    ):
        raise ValueError("Asse e tracce salvate incompatibili.")
    mask = sample_interval_mask(runtime["misfit_interval"], len(time))
    _draw_trace_axes(
        axes[0], time, observed, synthetic, np.flatnonzero(mask), legend=False,
    )
    gamma = attrs.get("spectral_gamma", row.get("global_spectral_gamma"))
    score = row.get("global_best_misfit", row.get("misfit"))
    title = saved_result_title(row)
    uw_time = row.get("uw_acquisition_time_s")
    if uw_time is not None and np.isfinite(uw_time):
        title += f" · t UW {uw_time:g} s"
    if score is not None and gamma is not None:
        title += rf" · $J_\gamma$={score:.4g}, $\gamma$={gamma:g}"
    axes[0].set_title(title, color=INK, fontsize=10)

    local = "global_best_misfit" not in row
    prefix = "local_" if local else ""
    minimum = row.get(f"{prefix}spectral_frequency_min_mhz")
    maximum = row.get(f"{prefix}spectral_frequency_max_mhz")
    distance = row.get(f"{prefix}spectral_shape_distance")
    if minimum is None:
        minimum = 0.
    if maximum is None:
        nyquist = .5 / np.median(np.diff(time))
        maximum = min(nyquist, runtime.get("frequency_cutoff") or nyquist)
    axis = axes[1]
    try:
        spectra = compare_spectral_shapes(
            time[mask], observed[mask], time[mask], synthetic[mask],
            frequency_min_mhz=minimum, frequency_max_mhz=maximum,
        )
    except ValueError as error:
        axis.text(.5, .5, f"Spettro indisponibile\n{error}", ha="center",
                  va="center", transform=axis.transAxes, wrap=True)
        axis.set_axis_off()
        return
    for amplitude, color, label in (
        (spectra.first_amplitude, OBSERVED, "Osservato"),
        (spectra.second_amplitude, SIMULATED, "Simulato"),
    ):
        peak = float(np.max(amplitude))
        axis.plot(
            spectra.frequency_mhz, amplitude / peak if peak else amplitude,
            color=color, label=label, lw=1.4,
        )
    title = "Spettri nella finestra di misfit"
    if distance is not None:
        title += rf" · $D_f$={distance:.4g}"
    axis.set(title=title, xlabel="Frequenza [MHz]",
             ylabel="Ampiezza normalizzata al picco")
    style_dds_axes(axis)


def plot_dds_comparisons(rows, output, *, time_tolerance_s=0.):
    """Render one record or an explicit P/S pair from saved traces."""
    if len(rows) != 1:
        verify_saved_pair(rows, time_tolerance_s=time_tolerance_s)
    states = [dds_result_state(row) for row in rows]
    fig, axes = plt.subplots(
        len(rows), 2, squeeze=False, figsize=(11, 3.5 * len(rows) + .45),
        width_ratios=(1.15, 1), layout="constrained",
    )
    try:
        for panel, row, state in zip(axes, rows, states):
            try:
                _draw_dds_comparison(panel, row, state)
            except (KeyError, TypeError) as error:
                raise ValueError(
                    "Tracce o finestra salvate mancanti."
                ) from error
        handles, labels = axes[0, 0].get_legend_handles_labels()
        order = sorted(range(len(labels)), key=lambda i: (
            labels[i] == "Finestra di misfit"
        ))
        fig.legend([handles[i] for i in order], [labels[i] for i in order],
                   loc="outside upper center", ncols=3, frameon=False)
        fig.supxlabel("Spettri: media rimossa, Tukey 10%, padding FFT "
                      "4 × prossima potenza di 2 (minimo 256).\n"
                      "Df: distanza L²/√2 fra spettri di ampiezza "
                      "a norma L² unitaria.",
                      fontsize=8, color=INK)
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=180)
    finally:
        plt.close(fig)


def plot_dds_record(row, output_directory, *, comparisons=True, profiles=True,
                    convergence=True):
    """Render products and report whether convergence was drawn."""
    from lab_uw.visualization.profiles import plot_dds_profiles

    out = Path(output_directory)
    if comparisons:
        plot_dds_comparisons([row], out / "waveforms_and_spectra.png")
    if profiles:
        plot_dds_profiles([row], out / "profiles.png")
    if convergence and "global_best_misfit" not in row:
        state = dds_result_state(row)
        history = row.get("local_iteration_history", [])
        gamma = state["simulation_attributes"].get("spectral_gamma")
        if history and gamma is not None:
            _plot_local_misfit_history(
                history, out / "convergence.png", spectral_gamma=gamma,
                context=saved_result_title(row),
            )
            return True
    return False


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

        from lab_uw.processing.windows import sample_interval_mask

        mask = sample_interval_mask(misfit_interval, len(t))
        fig, axis = plt.subplots(figsize=self.settings['figure_size'],
                                 layout="constrained")
        _draw_trace_axes(axis, t, sp_recorded, sp_simulated,
                         np.flatnonzero(mask))
        axis.set_title("Confronto d’onda", color=INK)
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
            r"Misfit ($J_\gamma$)",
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


def plot_live_local_result(simulation, assembly, spectral, output, **products):
    """Borrow live arrays for the saved-result renderer."""
    from lab_uw.inversion.parameters import material_selection

    model = simulation.velocity_model_handler
    row = {
        "rec_n": assembly["rec_n"],
        "uw_acquisition_time_s": assembly.get("uw_acquisition_time_s"),
        "misfit": simulation.misfit,
        "local_material_selection": material_selection(
            getattr(simulation, "optimization_policy", None) or {}
        ) or {},
        "local_iteration_history": simulation.local_inversion_history,
        "local_continuation_state": {
            "assembly_dict": assembly,
            "grid_spatial_axis": simulation.grid_handler.spatial_axis,
            "idx_dict": model.idx_dict,
            "velocity_array": model.velocity_array,
            "damping_array": model.damping_array,
            "density_array": model.density_array,
            "simulation_attributes": vars(simulation),
            "restart_runtime": {"simulation": vars(simulation)},
        },
    }
    if spectral is not None:
        row.update(
            local_spectral_frequency_min_mhz=spectral["frequency_min_mhz"],
            local_spectral_frequency_max_mhz=spectral["frequency_max_mhz"],
            local_spectral_shape_distance=(
                spectral["recorded_vs_simulated_distance"]
            ),
        )
    plot_dds_record(row, output, **products)
