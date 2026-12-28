"""Plots of experimental waveforms, spectra and reflection windows."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import List, Optional, Protocol

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from lab_uw.processing._memmap import release_mapped_pages
from lab_uw.processing.parameters import FilterConfig
from lab_uw.processing.spectra import SpectralComparison

from ._style import INSPECTION_PLOT_STYLE, PlotStyle, _render
from .interactive import ArrivalPicks, InteractivePlotter


class _ChannelData(Protocol):
    """Structural type for the existing handler methods consumed by figures."""

    @property
    def metadata(self) -> dict: ...
    @property
    def waveform_data(self) -> np.ndarray: ...

    frequency_mhz: np.ndarray
    frequency_limit: float
    spectral_peak: float

    def traces(self, records: np.ndarray) -> np.ndarray: ...
    def spectral_examples(
        self, records: np.ndarray, *, phase: bool
    ) -> tuple[np.ndarray, np.ndarray | None]: ...
    def filter_gain(self, settings: FilterConfig) -> np.ndarray: ...
    def amplitude_map(self) -> AbstractContextManager[np.ndarray]: ...
    def difference_map(
        self, operation: str
    ) -> AbstractContextManager[tuple[np.ndarray, dict]]: ...


@contextmanager
def inspection_plotter(
    root: Path,
    output: Path,
    settings: dict,
    arrival: tuple[float, float],
    *,
    preprocessed: bool = False,
) -> Generator["UltrasonicPlotter", None, None]:
    """Scope style, paths and figures to one acquisition channel."""
    before = set(plt.get_fignums())
    with plt.rc_context():
        try:
            plotter = UltrasonicPlotter(
                settings={**INSPECTION_PLOT_STYLE, **settings, "exclusive_output": True}
            )
            plotter._output_root = output
            plotter.preprocessed = preprocessed
            plotter.arrival = arrival
            plotter.root = root
            plotter.pick_path = root / "picks" / settings["pick_filename"]
            yield plotter
        finally:
            for number in set(plt.get_fignums()) - before:
                plt.close(number)


class UltrasonicPlotter(PlotStyle):
    """Render experimental data and waveform diagnostics."""

    products: list[str]
    filter_settings: FilterConfig | None = None
    _output_root: Path
    preprocessed: bool
    arrival: tuple[float, float]
    root: Path
    pick_path: Path

    def _output(self, category: str, suffix: str = "") -> str | None:
        if self.figure_sink is not None:
            return None
        start, stop = self.arrival
        tag = (
            "full"
            if category == "full_record_examples"
            else f"direct_{start:g}-{stop:g}us"
        )
        return str(self.root / category / f"{self.settings['prefix']}_{tag}{suffix}")

    def plot_waveforms(
        self,
        raw: _ChannelData,
        filtered: _ChannelData,
        examples: np.ndarray,
    ) -> None:
        """Plot requested full traces with the configured arrival highlighted."""
        if "full_record_examples" in self.products:
            self._trace_examples(
                raw,
                filtered,
                examples,
                "full_record_examples",
                "Full waveform record",
                highlight_window=self.arrival,
            )

    def plot_direct_arrival(
        self,
        raw: _ChannelData,
        filtered: _ChannelData,
        examples: np.ndarray,
    ) -> None:
        """Plot requested windowed traces and overlay."""
        if "direct_waveforms" in self.products:
            self._trace_examples(
                raw, filtered, examples, "direct_waveforms", "Direct arrival"
            )
            _render(
                self.uw_all_plot,
                data=filtered.waveform_data,
                metadata=filtered.metadata,
                step_wf_to_plot=1,
                highlight_start=0,
                highlight_end=0,
                max_waveforms=self.settings["number_of_overlay_waveforms"],
                xlim_plot=self.arrival[1],
                ticks_steps_waveforms=None,
                outfile_path=self._output("direct_waveforms", "_overlay"),
            )

    def plot_spectra(
        self,
        raw: _ChannelData,
        filtered: _ChannelData,
        examples: np.ndarray,
    ) -> None:
        """Display magnitudes and optionally phase with gaps at wrapping points."""
        if "direct_spectrum_examples" not in self.products:
            return
        acquisition = _record_time_labels(raw, examples)
        spectrum_plot = (
            self._plot_inversion_spectrum
            if self.preprocessed
            else self.filtered_amp_and_phase_spectrum_plot
        )
        show_phase = self.settings["show_phase_spectrum"]
        show_filter = self.settings["show_filter_response"]
        gain = None
        if show_filter:
            if self.filter_settings is None:
                raise ValueError("Filter response requires the applied filter settings")
            gain = raw.filter_gain(self.filter_settings)
        amplitudes, phase = raw.spectral_examples(examples, phase=show_phase)
        processed = (
            amplitudes
            if raw is filtered
            else filtered.spectral_examples(examples, phase=False)[0]
        )
        peak = max(raw.spectral_peak, filtered.spectral_peak) or 1.0
        unit = raw.metadata.get("amplitude_unit", "a.u.")
        if self.settings.get("normalize"):
            scale = _peak_scale(filtered.traces(examples))
            amplitudes, processed = amplitudes / scale, processed / scale
            peak = max(amplitudes.max(), processed.max()) or 1.0
            unit = "relative"
        if phase is not None:
            phase[:, 1:][np.abs(np.diff(phase, axis=-1)) > np.pi] = np.nan
        for row, index, panel in self._panels(examples, "axes", show_phase):
            _render(
                spectrum_plot,
                **panel,
                signal_freqs=raw.frequency_mhz,
                amp_spectrum=amplitudes[row],
                phase_spectrum=phase[row] if phase is not None else None,
                filtered_amp_spectrum=processed[row],
                lowpass_filter=gain,
                freq_max=raw.frequency_limit,
                show_phase=show_phase,
                show_filter=show_filter,
                amplitude_ylim=(0, 1.05 * peak),
                amplitude_unit=unit,
                title=(
                    f"Direct-arrival spectrum: acquisition {index}\n{acquisition[row]}"
                ),
                outfile_path=self._output(
                    "direct_spectrum_examples", f"_wave_{index:06d}"
                ),
            )

    def plot_amplitude_maps(self, direct: _ChannelData) -> None:
        """Display the filtered time-domain map."""
        if "direct_amplitude_maps" in self.products:
            _render(
                self.amplitude_map,
                direct.waveform_data,
                direct.metadata,
                outfile_path=self._output("direct_amplitude_maps"),
            )

    def plot_spectral_maps(self, direct: _ChannelData) -> None:
        """Share a bounded magnitude array across enabled spectral views."""
        maps = "direct_spectrum_maps" in self.products
        distribution = "direct_spectrum_distributions" in self.products
        if maps or distribution:
            with direct.amplitude_map() as values:
                args = (
                    direct.frequency_mhz,
                    values,
                    direct.metadata,
                    direct.frequency_limit,
                )
                if maps:
                    _render(
                        self.amplitude_spectrum_map,
                        *args,
                        outfile_path=self._output("direct_spectrum_maps"),
                    )
                if distribution:
                    _render(
                        self.amplitude_spectrum_distribution,
                        *args,
                        outfile_path=self._output("direct_spectrum_distributions"),
                    )

    def plot_differences(self, direct: _ChannelData) -> None:
        """Request one pairwise product at a time from the channel."""
        for category, operation in (
            ("direct_waveform_differences", "changes"),
            ("direct_spectral_differences", "amplitude_changes"),
            ("direct_difference_spectra", "change_spectra"),
        ):
            if category not in self.products:
                continue
            with direct.difference_map(operation) as (values, axes):
                if operation == "changes":
                    _render(
                        self.amplitude_map,
                        values,
                        axes,
                        difference=True,
                        outfile_path=self._output(category),
                    )
                else:
                    style = (
                        {"difference": True}
                        if operation == "amplitude_changes"
                        else {"title": "Spectrum of consecutive waveform differences"}
                    )
                    _render(
                        self.amplitude_spectrum_map,
                        direct.frequency_mhz,
                        values,
                        axes,
                        direct.frequency_limit,
                        outfile_path=self._output(category),
                        **style,
                    )

    def pick_arrivals(self, filtered: _ChannelData, record: int) -> ArrivalPicks | None:
        """Return no result if the picker closes without a selection."""

        if self.pick_path.exists():
            raise FileExistsError(self.pick_path)
        times = InteractivePlotter().manual_pick_arrival_times(
            filtered.metadata["time_ax_waveform"],
            filtered.traces(np.array([record]))[0],
        )
        if not times:
            print("Picking cancelled.")
            return None
        return ArrivalPicks(self.pick_path.relative_to(self._output_root), tuple(times))

    @staticmethod
    def plot_direct_spectra(
        wavelet: SpectralComparison, simulation: SpectralComparison, directory: Path
    ) -> None:
        """Export the two direct-arrival comparisons with their distinct legends."""
        plot_spectral_comparison(
            wavelet,
            first_label="Effective wavelet",
            second_label="Recorded direct arrival",
            title="Effective wavelet vs recorded direct-arrival spectrum",
            output_path=directory / "spectrum_effective_wavelet_vs_recorded_direct.png",
            show_distance=False,
        )
        plot_spectral_comparison(
            simulation,
            first_label="Recorded direct arrival",
            second_label="Simulated direct arrival",
            title="Recorded vs simulated direct-arrival spectrum",
            output_path=directory / "spectrum_recorded_vs_simulated_direct.png",
            show_distance=True,
        )

    def _bounded_map(self, values, x, y, *, signed):
        """Pool input cells into a bounded display grid in small blocks.

        Signed cells retain the value with largest absolute magnitude;
        non-negative cells retain their maximum. This affects display only:
        the processing pipeline computes every original adjacent difference.
        Group boundaries retain the original, possibly nonuniform edges.
        """
        values = np.asanyarray(values)
        if values.shape != (len(x), len(y)):
            raise ValueError("Map data must have shape (acquisitions, samples).")
        nx = min(len(x), int(self.settings.get("map_max_columns", 1600)))
        ny = min(len(y), int(self.settings.get("map_max_rows", 1024)))
        if min(nx, ny) < 1:
            raise ValueError("Map dimensions and display limits must be positive.")
        row_edges = np.linspace(0, len(x), nx + 1, dtype=int)
        col_edges = np.linspace(0, len(y), ny + 1, dtype=int)
        display = np.empty((nx, ny), dtype=np.float32)
        budget = float(self.settings.get("processing_memory_mb", 32)) * 1024**2
        block_rows = max(1, min(128, int(budget // max(1, len(y) * 32))))
        for column in range(nx):
            maximum = np.full(len(y), -np.inf)
            minimum = np.full(len(y), np.inf) if signed else None
            for start in range(row_edges[column], row_edges[column + 1], block_rows):
                block = values[start : min(start + block_rows, row_edges[column + 1])]
                if not np.isfinite(block).all():
                    raise ValueError("Map data must be finite.")
                np.maximum(maximum, np.max(block, axis=0), out=maximum)
                if signed:
                    np.minimum(minimum, np.min(block, axis=0), out=minimum)
                elif np.any(block < 0):
                    raise ValueError("Amplitude spectra must be non-negative.")
            maximum = np.maximum.reduceat(maximum, col_edges[:-1])
            if signed:
                minimum = np.minimum.reduceat(minimum, col_edges[:-1])
                display[column] = np.where(
                    np.abs(minimum) > np.abs(maximum), minimum, maximum
                )
            else:
                display[column] = maximum
            if column % 32 == 0:
                release_mapped_pages(values)
        release_mapped_pages(values)
        xedges = self._coordinate_edges(x)[row_edges]
        yedges = self._coordinate_edges(y)[col_edges]
        return display, xedges, yedges

    @staticmethod
    def _coordinate_edges(values):
        values = np.asarray(values, dtype=float)
        if values.ndim != 1 or not values.size or not np.isfinite(values).all():
            raise ValueError("Map coordinates must be finite non-empty 1D arrays.")
        if values.size == 1:
            return np.array([values[0] - 0.5, values[0] + 0.5])
        spacing = np.diff(values)
        if np.any(spacing <= 0):
            raise ValueError("Map coordinates must be strictly increasing.")
        return np.r_[
            values[0] - spacing[0] / 2,
            values[:-1] + spacing / 2,
            values[-1] + spacing[-1] / 2,
        ]

    def _experimental_heatmap(
        self,
        values,
        x,
        y,
        *,
        title,
        xlabel,
        ylabel,
        colorbar_label,
        outfile_path,
        signed=False,
        log_scale=False,
        cmap=None,
        color_limit=None,
    ):
        values, xedges, yedges = self._bounded_map(values, x, y, signed=signed)
        fig, ax = plt.subplots(
            figsize=self.settings["figure_size"], layout="constrained"
        )
        cmap, norm = self._map_scale(values, signed, log_scale, cmap, color_limit)
        # Preserve nonuniform coordinates on the bounded display grid.
        uniform = np.allclose(np.diff(xedges), np.diff(xedges)[0]) and np.allclose(
            np.diff(yedges), np.diff(yedges)[0]
        )
        if uniform:
            image = ax.imshow(
                values.T,
                aspect="auto",
                origin="lower",
                interpolation="nearest",
                extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
                cmap=cmap,
                norm=norm,
            )
        else:
            image = ax.pcolormesh(
                xedges,
                yedges,
                values.T,
                shading="flat",
                cmap=cmap,
                norm=norm,
                rasterized=True,
            )
        self._style_data_axes(ax, title, xlabel, ylabel)
        ax.grid(False)
        if len(y) > 1:
            ax.set_ylim(float(y[0]), float(y[-1]))
        self._style_data_colorbar(fig, image, ax, colorbar_label)
        self.output_path_choice(fig=fig, outfile_path=outfile_path)

    @staticmethod
    def _overlay_indices(count, step_wf_to_plot, max_waveforms):
        """Keep the original sampling stride and include the last trace if possible."""
        indices = np.arange(0, count, int(step_wf_to_plot))
        if indices.size > max_waveforms:
            indices = indices[
                np.linspace(0, indices.size - 1, max_waveforms, dtype=int)
            ]
        if indices[-1] != count - 1 and indices.size < max_waveforms:
            indices = np.r_[indices, count - 1]
        return indices

    def uw_all_plot(
        self,
        data,
        metadata,
        step_wf_to_plot,
        highlight_start,
        highlight_end,
        xlim_plot,
        ticks_steps_waveforms,
        outfile_path=None,
        *,
        max_waveforms=20,
        title="Direct arrivals",
    ):
        """Overlay unnormalized traces colored by acquisition coordinate."""
        data = np.asarray(data)
        if data.ndim != 2 or not data.size:
            raise ValueError("data must be a non-empty 2D array.")
        if step_wf_to_plot < 1 or max_waveforms < 1:
            raise ValueError("Trace step and max_waveforms must be positive.")
        time = np.asarray(metadata["time_ax_waveform"])
        indices = self._overlay_indices(len(data), step_wf_to_plot, max_waveforms)
        acquisition = np.asarray(
            metadata.get("time_ax_acquisition", np.arange(data.shape[0]))
        )
        if acquisition.shape != (data.shape[0],):
            raise ValueError("Acquisition times must match the waveform rows.")
        low, high = float(acquisition.min()), float(acquisition.max())
        norm = mcolors.Normalize(low, high if high > low else low + 1)
        cmap = plt.get_cmap(self.settings.get("cmap_time", "viridis"))
        fig, ax = plt.subplots(
            figsize=self.settings["figure_size"], layout="constrained"
        )
        for index in indices:
            ax.plot(
                time,
                data[index],
                color=cmap(norm(acquisition[index])),
                linewidth=self.settings["line_width"],
                alpha=0.85,
            )
        if not 0 <= highlight_start <= highlight_end <= data.shape[0]:
            raise ValueError("Highlight indices are outside the waveform rows.")
        for index in range(highlight_start, highlight_end):
            ax.plot(
                time,
                data[index],
                color=self.get_color("synthetic"),
                linewidth=2.0,
            )
        units = metadata.get("amplitude_unit", "a.u.")
        self._style_data_axes(
            ax, title, r"Time after trigger [$\mu$s]", f"Amplitude [{units}]"
        )
        ax.set_xlim(time[0], min(xlim_plot, time[-1]) if xlim_plot else time[-1])
        if ticks_steps_waveforms and ticks_steps_waveforms > 0:
            ticks = np.arange(time[0], time[-1] + 1e-10, ticks_steps_waveforms)
            if 2 <= ticks.size <= 8:
                ax.set_xticks(ticks)
        self._style_data_colorbar(
            fig,
            plt.cm.ScalarMappable(norm=norm, cmap=cmap),
            ax,
            _acquisition_axis_label(metadata),
        )
        self.output_path_choice(fig=fig, outfile_path=outfile_path)

    def amplitude_map(
        self,
        data,
        metadata,
        outfile_path=None,
        *,
        difference=False,
        title=None,
        color_limit=None,
    ):
        """
        Map direct-arrival samples, or signed next-minus-current
        differences.
        """
        units = metadata.get("amplitude_unit", "a.u.")
        label = (
            f"Amplitude difference [{units}]" if difference else f"Amplitude [{units}]"
        )
        self._experimental_heatmap(
            data,
            metadata["time_ax_acquisition"],
            metadata["time_ax_waveform"],
            title=title
            or (
                "Consecutive waveform differences"
                if difference
                else "Direct-arrival amplitude"
            ),
            xlabel=_acquisition_axis_label(metadata),
            ylabel=r"Time after trigger [$\mu$s]",
            colorbar_label=label,
            outfile_path=outfile_path,
            signed=True,
            color_limit=color_limit,
            cmap=self.settings.get("cmap", "RdBu_r"),
        )

    def amplitude_spectrum_map(
        self,
        signal_freqs,
        amp_spectrum,
        metadata,
        freq_max,
        outfile_path=None,
        *,
        difference=False,
        title=None,
        log_scale=True,
        color_limit=None,
    ):
        """Map one-sided spectra and center differences at zero.

        The caller computes spectra from the selected direct-arrival
        window. Frequencies are already one-sided and must not be halved
        a second time.
        """
        frequency, amplitudes = self._display_spectra(
            signal_freqs, amp_spectrum, freq_max
        )
        if not frequency.size:
            raise ValueError("No frequencies in the requested plotting range.")
        units = metadata.get("amplitude_unit", "a.u.")
        label = (
            f"Spectral difference [{units}]"
            if difference
            else f"Spectral amplitude [{units}]"
        )
        self._experimental_heatmap(
            amplitudes,
            metadata["time_ax_acquisition"],
            frequency,
            title=title
            or (
                "Consecutive spectral amplitude differences"
                if difference
                else "Direct-arrival spectrum"
            ),
            xlabel=_acquisition_axis_label(metadata),
            ylabel="Frequency [MHz]",
            colorbar_label=label,
            outfile_path=outfile_path,
            signed=difference,
            log_scale=log_scale,
            color_limit=color_limit,
            cmap=(
                self.settings.get("cmap_difference", "RdBu_r")
                if difference
                else self.settings.get("cmap_spectrum", "magma")
            ),
        )

    def amplitude_spectrum_distribution(
        self, signal_freqs, amp_spectrum, metadata, freq_max, outfile_path=None
    ):
        """
        Accumulate an exact spectral histogram in bounded row blocks.
        """
        frequency, amplitudes = self._display_spectra(
            signal_freqs, amp_spectrum, freq_max
        )
        if frequency.size < 2 or not amplitudes.shape[0]:
            raise ValueError("Require at least two frequencies and one spectrum.")
        histogram, f_edges, a_edges = self._spectral_histogram(frequency, amplitudes)
        width, height = self.settings["figure_size"]
        fig, axes = plt.subplots(
            3, 1, figsize=(width, max(14, 1.6 * height)), layout="constrained"
        )
        indices = np.unique(
            np.linspace(
                0,
                amplitudes.shape[0] - 1,
                min(12, amplitudes.shape[0]),
                dtype=int,
            )
        )
        for index, color in zip(
            indices, plt.get_cmap("viridis")(np.linspace(0, 1, len(indices)))
        ):
            axes[0].plot(
                frequency,
                np.array(amplitudes[index], copy=True),
                color=color,
                linewidth=self.settings["line_width"],
            )
        release_mapped_pages(amplitudes)
        axes[0].set_ylim(bottom=0)
        units = metadata.get("amplitude_unit", "a.u.")
        ylabel = f"Spectral amplitude [{units}]"
        self._style_data_axes(
            axes[0],
            "Selected direct-arrival spectra",
            "Frequency [MHz]",
            ylabel,
        )
        for ax, logarithmic in zip(axes[1:], (True, False)):
            norm = mcolors.LogNorm(1, max(2, histogram.max())) if logarithmic else None
            image = ax.pcolormesh(
                f_edges,
                a_edges,
                (np.ma.masked_equal(histogram.T, 0) if logarithmic else histogram.T),
                shading="flat",
                cmap="magma",
                norm=norm,
                rasterized=True,
            )
            self._style_data_axes(
                ax,
                "Spectral amplitude distribution",
                "Frequency [MHz]",
                ylabel,
            )
            self._style_data_colorbar(
                fig, image, ax, "Count [log scale]" if logarithmic else "Count"
            )
        for ax in axes:
            ax.set_xlim(frequency[0], frequency[-1])
        self.output_path_choice(fig=fig, outfile_path=outfile_path)

    def filtered_amp_and_phase_spectrum_plot(
        self,
        signal_freqs,
        amp_spectrum,
        phase_spectrum=None,
        filtered_amp_spectrum=None,
        lowpass_filter=None,
        freq_max=None,
        outfile_path=None,
        *,
        show_phase=False,
        show_filter=False,
        amplitude_ylim=None,
        amplitude_unit="a.u.",
        title="Direct-arrival amplitude spectrum",
        axes=None,
    ):
        """Plot unnormalized spectral amplitudes on a linear y axis.

        Phase is opt-in. Plot the forward/backward filter gain |H|² on
        its own dimensionless axis without rescaling the data spectra.
        """
        frequency, amplitude = np.asarray(signal_freqs), np.asarray(amp_spectrum)
        if frequency.ndim != 1 or amplitude.shape != frequency.shape:
            raise ValueError("Frequencies and amplitudes must be matching 1D arrays.")
        if not np.isfinite(amplitude).all() or np.any(amplitude < 0):
            raise ValueError("Spectral amplitudes must be finite and non-negative.")
        show_phase = bool(show_phase and phase_spectrum is not None)
        standalone = axes is None
        if standalone:
            fig, axes = plt.subplots(
                2 if show_phase else 1,
                1,
                figsize=self.settings["figure_size"],
                squeeze=False,
                layout="constrained",
            )
        ax = axes[0, 0]
        ax.plot(
            frequency,
            amplitude,
            color=self.get_color("observed"),
            label="Unfiltered",
            linewidth=self.settings["line_width"],
        )
        if filtered_amp_spectrum is not None:
            filtered = np.asarray(filtered_amp_spectrum)
            if filtered.shape != frequency.shape:
                raise ValueError("Filtered spectrum must match the frequency axis.")
            ax.plot(
                frequency,
                filtered,
                color=self.get_color("synthetic"),
                label="Filtered",
                linewidth=self.settings["line_width"],
            )
        self._style_data_axes(
            ax,
            title,
            "Frequency [MHz]",
            f"Spectral amplitude [{amplitude_unit}]",
        )
        ax.set_xlim(
            0,
            (min(freq_max, frequency[-1]) if freq_max is not None else frequency[-1]),
        )
        ax.set_ylim(amplitude_ylim if amplitude_ylim is not None else (0, None))
        self._spectrum_legend(ax, frequency, lowpass_filter if show_filter else None)
        if show_phase:
            phase_ax = axes[1, 0]
            phase_ax.plot(frequency, phase_spectrum, color=self.get_color("accent"))
            phase_ax.set_xlim(ax.get_xlim())
            phase_ax.set_ylim(-np.pi, np.pi)
            phase_ax.set_yticks([-np.pi, 0, np.pi], [r"$-\pi$", "0", r"$\pi$"])
            self._style_data_axes(
                phase_ax, "Phase spectrum", "Frequency [MHz]", "Phase [rad]"
            )
        if standalone:
            self.output_path_choice(fig=fig, outfile_path=outfile_path)

    def signal_vs_filtered_signal_plot(
        self,
        single_waveform,
        single_waveform_filtered,
        metadata,
        freq_max=None,
        outfile_path=None,
        *,
        title="Direct-arrival waveform",
        highlight_window=None,
        amplitude_ylim=None,
        ax=None,
    ):
        """
        Compare traces with absolute sample times and optional direct
        window.
        """
        time = np.asarray(metadata["time_ax_waveform"])
        original, filtered = (
            np.asarray(single_waveform),
            np.asarray(single_waveform_filtered),
        )
        if (
            original.ndim != 1
            or original.shape != filtered.shape
            or original.shape != time.shape
        ):
            raise ValueError("Both traces must be 1D and match time_ax_waveform.")
        standalone = ax is None
        if standalone:
            fig, ax = plt.subplots(
                figsize=self.settings["figure_size"], layout="constrained"
            )
        ax.plot(
            time,
            original,
            color=self.get_color("observed"),
            label="Unfiltered",
            linewidth=self.settings["line_width"],
            alpha=0.8,
        )
        ax.plot(
            time,
            filtered,
            color=self.get_color("synthetic"),
            label="Filtered",
            linewidth=self.settings["line_width"],
        )
        if highlight_window is not None:
            ax.axvspan(
                *highlight_window,
                color=self.get_color("highlight"),
                alpha=0.22,
                label="Direct-arrival window",
            )
        self._style_data_axes(
            ax,
            title,
            r"Time after trigger [$\mu$s]",
            f"Amplitude [{metadata.get('amplitude_unit', 'a.u.')}]",
        )
        ax.set_xlim(time[0], time[-1])
        if amplitude_ylim is not None:
            ax.set_ylim(amplitude_ylim)
        ax.legend(
            fontsize=self.settings.get("fontsize_legend", 20),
            loc="upper right",
        )
        if standalone:
            self.output_path_choice(fig=fig, outfile_path=outfile_path)

    def wavelet_selection_plot(
        self,
        time: np.ndarray,
        waveform: np.ndarray,
        ratio: np.ndarray,
        index_max_list: List[int],
        index_min_before_list: List[int],
        index_min_after_list: List[int],
        outfile_path: Optional[str] = None,
    ) -> None:
        """
        Plot waveform data along with STA/LTA analysis results.
        """
        if not all(arr.ndim == 1 for arr in [time, waveform, ratio]):
            raise ValueError("time, waveform, and ratio must be 1D numpy arrays.")
        if not (len(time) == len(waveform) == len(ratio)):
            raise ValueError("time, waveform, and ratio must have the same length.")

        fig, ax = plt.subplots(figsize=self.settings["figure_size"])

        # Recorded waveform
        ax.plot(
            time,
            waveform,
            label="Recorded Waveform",
            color=self.get_color("observed"),
            alpha=0.5,
            linewidth=self.settings["line_width"],
        )

        # STA/LTA ratio scaled to waveform amplitude
        norm = np.amax(waveform) / np.amax(ratio)
        ax.plot(
            time,
            norm * ratio,
            label="STA/LTA Ratio",
            color=self.get_color("accent"),
            linewidth=self.settings["line_width"],
        )

        # Mark maxima and minima
        for indices, label, role in (
            (index_max_list, "Maxima", "synthetic"),
            (index_min_before_list, "Minima Before", "highlight"),
            (index_min_after_list, "Minima After", "shadow"),
        ):
            ax.plot(
                time[indices],
                norm * ratio[indices],
                marker="o",
                linestyle="",
                label=label,
                color=self.get_color(role),
            )
        self._wavelet_axes(
            ax, "Wavelet Selection Using STA/LTA", r"Time [$\mu s$]", "Amplitude [a.u.]"
        )
        ax.legend(
            loc="lower left",
            fontsize=self.settings["fontsize_ticks"],
            facecolor=self.get_color("background"),
            edgecolor=self.get_color("shadow"),
        )

        fig.tight_layout()
        self.output_path_choice(fig=fig, outfile_path=outfile_path)

    def plot_direct_and_reflections(
        self,
        direct_wave_time: np.ndarray,
        direct_wave_data: np.ndarray,
        reflection_info_list: list[dict],
        outfile_path: Optional[str] = None,
    ) -> None:
        """
        Plots the direct wave snippet and each reflection wave snippet,
        showing correlation in the title.
        """
        n_reflections = len(reflection_info_list)
        fig, axs = plt.subplots(
            nrows=n_reflections, figsize=self.settings["figure_size"]
        )
        if n_reflections == 1:
            axs = [axs]

        for ax, info in zip(axs, reflection_info_list):
            reflection_time = info["reflection_time"]
            reflection_data = info["reflection_data"]
            arr_time = info["arrival_time"]
            corr_coeff = info["corr_coeff"]

            overlay_time = reflection_time - reflection_time[0]
            max_ref = np.max(reflection_data) if reflection_data.size else 1.0
            scale = np.max(direct_wave_data) / max_ref if max_ref != 0 else 1.0

            ax.plot(
                overlay_time,
                direct_wave_data,
                label="Direct",
                color=self.get_color("observed"),
                linewidth=self.settings["line_width"],
            )
            ax.plot(
                overlay_time,
                scale * reflection_data,
                label="Reflection (scaled)",
                color=self.get_color("synthetic"),
                alpha=0.7,
                linewidth=self.settings["line_width"],
            )

            self._wavelet_axes(
                ax,
                f"Direct vs Reflection at {arr_time:.2f} μs, corr={corr_coeff:.3f}",
                r"Time [$\mu s$]",
                "Amplitude [a.u.]",
                subplot=True,
            )
        self._reflection_legend(fig, axs, 0.95)
        self.output_path_choice(fig=fig, outfile_path=outfile_path)

    def plot_reflection_windows(
        self,
        observed_time: np.ndarray,
        waveform: np.ndarray,
        t_start_direct: float,
        t_end_direct: float,
        reflection_info_list: list[dict],
        idx_Dstart: int,
        idx_Dend: int,
        title: str = "Reflections highlighted",
        x_label: str = "Time (μs)",
        y_label: str = "Amplitude",
        outfile_path: Optional[str] = None,
    ) -> None:
        """
        Plots the main waveform and highlights the direct wave arrival
        window,
        plus each reflection window.
        """
        fig, ax = plt.subplots(figsize=self.settings["figure_size"])

        # -- plot main waveform --
        ax.plot(
            observed_time,
            waveform,
            label="Waveform",
            color=self.get_color("observed"),
            linewidth=self.settings["line_width"],
        )

        # -- highlight direct arrival --
        ax.axvspan(
            t_start_direct,
            t_end_direct,
            color=self.get_color("highlight"),
            alpha=0.2,
            label="Direct Arrival",
        )

        self._wavelet_axes(ax, title, x_label, y_label, window=True)
        # -- highlight each reflection window --
        direct_span = idx_Dend - idx_Dstart
        for i, info in enumerate(reflection_info_list, start=1):
            arr = info["arrival_time"]
            start_idx = np.searchsorted(observed_time, arr)
            end_idx = start_idx + direct_span
            if end_idx > len(observed_time):
                break
            ax.axvspan(
                observed_time[start_idx],
                observed_time[end_idx - 1],
                color=self.get_color("misfit_light"),
                alpha=0.2,
                label="Reflection windows" if i == 1 else None,
            )

        self._reflection_legend(fig, [ax], 0.92)
        self.output_path_choice(fig=fig, outfile_path=outfile_path)

    @staticmethod
    def _display_spectra(signal_freqs, amp_spectrum, freq_max):
        frequency = np.asarray(signal_freqs)
        amplitudes = np.asanyarray(amp_spectrum)
        if amplitudes.ndim != 2 or amplitudes.shape[1] != frequency.size:
            raise ValueError("Spectra must have shape (acquisitions, frequencies).")
        stop = int(
            np.searchsorted(
                frequency,
                frequency[-1] if freq_max is None else freq_max,
                side="right",
            )
        )
        return frequency[:stop], amplitudes[:, :stop]

    def _spectral_histogram(self, frequency, amplitudes):
        budget = float(self.settings.get("processing_memory_mb", 32)) * 1024**2
        rows = max(1, min(128, int(budget // max(1, frequency.size * 128))))
        maximum = 0.0
        for start in range(0, amplitudes.shape[0], rows):
            block = amplitudes[start : start + rows]
            if not np.isfinite(block).all() or np.any(block < 0):
                raise ValueError("Require finite non-negative spectra.")
            maximum = max(maximum, float(block.max()))
            release_mapped_pages(amplitudes)
        maximum = maximum or 1.0
        f_edges = np.linspace(frequency[0], frequency[-1], min(200, frequency.size) + 1)
        a_edges = np.linspace(0, maximum * 1.001, 161)
        histogram = np.zeros((len(f_edges) - 1, len(a_edges) - 1))
        for start in range(0, amplitudes.shape[0], rows):
            block = amplitudes[start : start + rows]
            # Only this small block has an expanded frequency vector.
            counts, _, _ = np.histogram2d(
                np.broadcast_to(frequency, block.shape).ravel(),
                block.ravel(),
                bins=[f_edges, a_edges],
            )
            histogram += counts
            release_mapped_pages(amplitudes)

        return histogram, f_edges, a_edges

    def _trace_examples(self, raw, filtered, examples, category, title, **extra):
        original = raw.traces(examples)
        processed = filtered.traces(examples)
        metadata = raw.metadata
        if self.settings.get("normalize"):
            scale = _peak_scale(processed)
            original, processed = original / scale, processed / scale
            metadata = dict(metadata, amplitude_unit="relative")
        peak = max(float(np.abs(original).max()), float(np.abs(processed).max())) or 1.0
        waveform_plot = (
            self._plot_inversion_waveform
            if self.preprocessed
            else self.signal_vs_filtered_signal_plot
        )
        acquisition = _record_time_labels(raw, examples)
        for row, index, panel in self._panels(examples, "ax"):
            _render(
                waveform_plot,
                **panel,
                single_waveform=original[row],
                single_waveform_filtered=processed[row],
                metadata=metadata,
                outfile_path=self._output(category, f"_wave_{index:06d}"),
                title=(f"{title}: acquisition {index}\n{acquisition[row]}"),
                amplitude_ylim=(-1.08 * peak, 1.08 * peak),
                **extra,
            )

    def _plot_inversion_waveform(
        self,
        single_waveform,
        single_waveform_filtered,
        metadata,
        freq_max=None,
        outfile_path=None,
        *,
        title="",
        highlight_window=None,
        amplitude_ylim=None,
    ):

        fig, ax = plt.subplots(
            figsize=self.settings["figure_size"], layout="constrained"
        )
        time = metadata["time_ax_waveform"]
        ax.plot(
            time,
            single_waveform,
            label="Input dell'inversione",
            linewidth=self.settings["line_width"],
        )
        if highlight_window is not None:
            ax.axvspan(*highlight_window, alpha=0.2, color=self.get_color("highlight"))
        self._style_data_axes(
            ax,
            title,
            r"Time after trigger [$\mu$s]",
            f"Amplitude [{metadata.get('amplitude_unit', 'a.u.')}]",
        )
        ax.set_xlim(time[0], time[-1])
        if amplitude_ylim is not None:
            ax.set_ylim(amplitude_ylim)
        ax.legend(fontsize=self.settings["fontsize_legend"])
        self.output_path_choice(fig=fig, outfile_path=outfile_path)

    def _plot_inversion_spectrum(
        self,
        signal_freqs,
        amp_spectrum,
        phase_spectrum,
        filtered_amp_spectrum,
        lowpass_filter,
        freq_max,
        outfile_path=None,
        *,
        title="",
        amplitude_ylim=None,
        amplitude_unit="a.u.",
        **kwargs,
    ):

        fig, ax = plt.subplots(
            figsize=self.settings["figure_size"], layout="constrained"
        )
        ax.plot(
            signal_freqs,
            filtered_amp_spectrum,
            label="Input dell'inversione",
            linewidth=self.settings["line_width"],
        )
        self._style_data_axes(
            ax, title, "Frequency [MHz]", f"Amplitude [{amplitude_unit}]"
        )
        ax.set_xlim(0, freq_max)
        if amplitude_ylim is not None:
            ax.set_ylim(amplitude_ylim)
        ax.legend(fontsize=self.settings["fontsize_legend"])
        self.output_path_choice(fig=fig, outfile_path=outfile_path)


def plot_spectral_comparison(
    comparison: SpectralComparison,
    *,
    first_label: str,
    second_label: str,
    title: str,
    output_path: Path,
    show_distance: bool,
) -> None:
    """Plot peak-normalized amplitude spectra on the common frequency
    grid.
    """
    first_peak = max(float(np.max(comparison.first_amplitude)), 1e-15)
    second_peak = max(float(np.max(comparison.second_amplitude)), 1e-15)
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    ax.plot(
        comparison.frequency_mhz,
        comparison.first_amplitude / first_peak,
        label=first_label,
        linewidth=1.7,
    )
    ax.plot(
        comparison.frequency_mhz,
        comparison.second_amplitude / second_peak,
        label=second_label,
        linewidth=1.7,
    )
    ax.set_xlabel("Frequency [MHz]")
    ax.set_ylabel("Peak-normalized amplitude")
    ax.set_ylim(0.0, 1.05)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend()
    if show_distance:
        ax.text(
            0.98,
            0.94,
            rf"$D_f={comparison.shape_distance:.4f}$",
            transform=ax.transAxes,
            ha="right",
            va="top",
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "0.7"},
        )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _record_time_labels(raw, examples):
    time = raw.metadata.get("time_ax_acquisition")
    if time is None:
        return ["Emission time unavailable"] * len(examples)
    coordinates = dict(zip(raw.record_ids, time))
    label = (
        "Emission time"
        if raw.metadata.get("synchronized")
        else "Nominal acquisition time"
    )
    return [f"{label}: {coordinates[index]:.3f} s" for index in examples]


def _acquisition_axis_label(metadata: dict) -> str:
    if metadata.get("synchronized"):
        return "Emission time [s]"
    if "time_ax_acquisition" in metadata:
        return "Nominal acquisition time [s]"
    return "Record index"


def _peak_scale(traces):
    peaks = np.max(np.abs(traces), axis=1, keepdims=True)
    return np.where(peaks > 0, peaks, 1.0)
