"""Plots of experimental waveforms, spectra and reflection windows."""

import gc
from functools import partial
from pathlib import Path
from typing import List, Optional

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from lab_uw.processing._memmap import release_mapped_pages
from lab_uw.processing.spectra import SpectralComparison

from ._style import PlotStyle


INSPECTION_PLOT_STYLE = {
    "figure_size": (12, 7),
    "fontsize_title": 32,
    "fontsize_labels": 28,
    "fontsize_ticks": 22,
    "fontsize_legend": 20,
    "line_width": 1.8,
    "spectrum_dynamic_range_decades": 4.0,
}


def _bounded_map(self, values, x, y, *, signed):
    """Pool input cells into a bounded display grid in small blocks.

    Signed cells retain the value with largest absolute magnitude;
    non-negative cells retain their maximum. This affects display only:
    the processing pipeline computes every original adjacent difference.
    Group boundaries retain the original, possibly nonuniform edges.
    """
    values = np.asanyarray(values)
    if values.shape != (len(x), len(y)):
        raise ValueError('Map data must have shape (acquisitions, samples).')
    nx = min(len(x), int(self.settings.get('map_max_columns', 1600)))
    ny = min(len(y), int(self.settings.get('map_max_rows', 1024)))
    if min(nx, ny) < 1:
        raise ValueError('Map dimensions and display limits must be positive.')
    row_edges = np.linspace(0, len(x), nx + 1, dtype=int)
    col_edges = np.linspace(0, len(y), ny + 1, dtype=int)
    display = np.empty((nx, ny), dtype=np.float32)
    budget = float(self.settings.get('processing_memory_mb', 32)) * 1024**2
    block_rows = max(1, min(128, int(budget // max(1, len(y) * 32))))
    for column in range(nx):
        maximum = np.full(len(y), -np.inf)
        minimum = np.full(len(y), np.inf) if signed else None
        for start in range(
            row_edges[column], row_edges[column + 1], block_rows
        ):
            block = values[
                start:min(start + block_rows, row_edges[column + 1])
            ]
            if not np.isfinite(block).all():
                raise ValueError('Map data must be finite.')
            np.maximum(maximum, np.max(block, axis=0), out=maximum)
            if signed:
                np.minimum(minimum, np.min(block, axis=0), out=minimum)
            elif np.any(block < 0):
                raise ValueError('Amplitude spectra must be non-negative.')
        maximum = np.maximum.reduceat(maximum, col_edges[:-1])
        if signed:
            minimum = np.minimum.reduceat(minimum, col_edges[:-1])
            display[column] = np.where(
                np.abs(minimum) > np.abs(maximum), minimum, maximum
            )
        else:
            display[column] = maximum
        if column % 32 == 0:
            self._release_mapped_pages(values)
    self._release_mapped_pages(values)
    xedges = self._coordinate_edges(x)[row_edges]
    yedges = self._coordinate_edges(y)[col_edges]
    return display, xedges, yedges


class DataPlotter(PlotStyle):
    """Render experimental data and waveform diagnostics."""

    _release_mapped_pages = staticmethod(release_mapped_pages)
    _bounded_map = _bounded_map

    def _style_data_axes(self, ax, title, xlabel, ylabel):
        """Common readable style for experimental data figures."""
        color = self.get_color('primary')
        ax.set_title(
            title,
            fontsize=self.settings['fontsize_title'],
            pad=18,
            color=color,
        )
        ax.set_xlabel(
            xlabel,
            fontsize=self.settings['fontsize_labels'],
            labelpad=12,
            color=color,
        )
        ax.set_ylabel(
            ylabel,
            fontsize=self.settings['fontsize_labels'],
            labelpad=12,
            color=color,
        )
        ax.tick_params(
            axis='both',
            labelsize=self.settings['fontsize_ticks'],
            colors=color,
        )
        ax.locator_params(axis='x', nbins=5)
        ax.xaxis.get_offset_text().set_fontsize(
            self.settings['fontsize_ticks']
        )
        ax.yaxis.get_offset_text().set_fontsize(
            self.settings['fontsize_ticks']
        )
        ax.grid(alpha=0.18)

    def _style_data_colorbar(self, fig, image, ax, label):
        colorbar = fig.colorbar(image, ax=ax, pad=0.025)
        colorbar.set_label(
            label, fontsize=self.settings['fontsize_labels'], labelpad=14
        )
        colorbar.ax.tick_params(labelsize=self.settings['fontsize_ticks'])
        colorbar.ax.yaxis.get_offset_text().set_fontsize(
            self.settings['fontsize_ticks']
        )
        return colorbar

    @staticmethod
    def _coordinate_edges(values):
        values = np.asarray(values, dtype=float)
        if (
            values.ndim != 1
            or not values.size
            or not np.isfinite(values).all()
        ):
            raise ValueError(
                'Map coordinates must be finite non-empty 1D arrays.'
            )
        if values.size == 1:
            return np.array([values[0] - 0.5, values[0] + 0.5])
        spacing = np.diff(values)
        if np.any(spacing <= 0):
            raise ValueError('Map coordinates must be strictly increasing.')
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
        ylabel,
        colorbar_label,
        outfile_path,
        signed=False,
        log_scale=False,
        cmap=None,
        color_limit=None,
    ):
        gc.collect()
        values, xedges, yedges = self._bounded_map(values, x, y, signed=signed)
        fig, ax = plt.subplots(
            figsize=self.settings['figure_size'], layout='constrained'
        )
        peak = float(np.max(np.abs(values)))
        if signed:
            limit = peak if color_limit is None else float(color_limit)
            if not np.isfinite(limit) or limit < 0:
                raise ValueError(
                    'color_limit must be finite and non-negative.'
                )
            limit = limit or 1.0
            norm = mcolors.Normalize(vmin=-limit, vmax=limit)
            cmap = cmap or 'RdBu_r'
        elif log_scale and peak > 0:
            if np.any(values < 0):
                raise ValueError(
                    'Logarithmic amplitude maps require non-negative data.'
                )
            # Global color scaling in original units: no normalization
            # per trace.
            decades = float(
                self.settings.get('spectrum_dynamic_range_decades', 4.0)
            )
            if not 0 < decades <= 300:
                raise ValueError(
                    'spectrum_dynamic_range_decades must lie in (0, 300].'
                )
            floor = max(peak * 10.0 ** (-decades), np.finfo(float).tiny)
            norm = mcolors.LogNorm(vmin=floor, vmax=max(peak, floor * 10))
            np.maximum(values, floor, out=values)
            cmap = cmap or 'magma'
        else:
            norm = mcolors.Normalize(vmin=0.0, vmax=peak or 1.0)
            cmap = cmap or 'magma'
        # imshow avoids the dense per-cell vertices and RGBA arrays of
        # QuadMesh.
        # Nonuniform coordinates use QuadMesh only AFTER the bounded
        # pooling.
        uniform = np.allclose(
            np.diff(xedges), np.diff(xedges)[0]
        ) and np.allclose(np.diff(yedges), np.diff(yedges)[0])
        if uniform:
            image = ax.imshow(
                values.T,
                aspect='auto',
                origin='lower',
                interpolation='nearest',
                extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
                cmap=cmap,
                norm=norm,
            )
        else:
            image = ax.pcolormesh(
                xedges,
                yedges,
                values.T,
                shading='flat',
                cmap=cmap,
                norm=norm,
                rasterized=True,
            )
        self._style_data_axes(ax, title, 'Experiment time [s]', ylabel)
        ax.grid(False)
        if len(y) > 1:
            ax.set_ylim(float(y[0]), float(y[-1]))
        self._style_data_colorbar(fig, image, ax, colorbar_label)
        self.output_path_choice(fig=fig, outfile_path=outfile_path)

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
        title='Direct arrivals',
    ):
        """
        Overlay a limited number of unnormalized traces, colored by shot
        time.
        """
        data = np.asarray(data)
        if data.ndim != 2 or not data.size:
            raise ValueError('data must be a non-empty 2D array.')
        if step_wf_to_plot < 1 or max_waveforms < 1:
            raise ValueError('Trace step and max_waveforms must be positive.')
        time = np.asarray(metadata['time_ax_waveform'])
        indices = np.arange(0, data.shape[0], int(step_wf_to_plot))
        if indices.size > max_waveforms:
            indices = indices[
                np.linspace(0, indices.size - 1, max_waveforms, dtype=int)
            ]
        if indices[-1] != data.shape[0] - 1 and indices.size < max_waveforms:
            indices = np.r_[indices, data.shape[0] - 1]
        acquisition = np.asarray(
            metadata.get('time_ax_acquisition', np.arange(data.shape[0]))
        )
        if acquisition.shape != (data.shape[0],):
            raise ValueError('Acquisition times must match the waveform rows.')
        low, high = float(acquisition.min()), float(acquisition.max())
        norm = mcolors.Normalize(low, high if high > low else low + 1)
        cmap = plt.get_cmap(self.settings.get('cmap_time', 'viridis'))
        fig, ax = plt.subplots(
            figsize=self.settings['figure_size'], layout='constrained'
        )
        for index in indices:
            ax.plot(
                time,
                data[index],
                color=cmap(norm(acquisition[index])),
                linewidth=self.settings['line_width'],
                alpha=0.85,
            )
        if not 0 <= highlight_start <= highlight_end <= data.shape[0]:
            raise ValueError(
                'Highlight indices are outside the waveform rows.'
            )
        for index in range(highlight_start, highlight_end):
            ax.plot(
                time,
                data[index],
                color=self.get_color('synthetic'),
                linewidth=2.0,
            )
        units = metadata.get('amplitude_unit', 'a.u.')
        self._style_data_axes(
            ax, title, r'Time after trigger [$\mu$s]', f'Amplitude [{units}]'
        )
        ax.set_xlim(
            time[0], min(xlim_plot, time[-1]) if xlim_plot else time[-1]
        )
        if ticks_steps_waveforms and ticks_steps_waveforms > 0:
            ticks = np.arange(time[0], time[-1] + 1e-10, ticks_steps_waveforms)
            if 2 <= ticks.size <= 8:
                ax.set_xticks(ticks)
        self._style_data_colorbar(
            fig,
            plt.cm.ScalarMappable(norm=norm, cmap=cmap),
            ax,
            'Experiment time [s]',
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
        units = metadata.get('amplitude_unit', 'a.u.')
        label = (
            f'Amplitude difference [{units}]'
            if difference
            else f'Amplitude [{units}]'
        )
        self._experimental_heatmap(
            data,
            metadata['time_ax_acquisition'],
            metadata['time_ax_waveform'],
            title=title
            or (
                'Consecutive waveform differences'
                if difference
                else 'Direct-arrival amplitude'
            ),
            ylabel=r'Time after trigger [$\mu$s]',
            colorbar_label=label,
            outfile_path=outfile_path,
            signed=True,
            color_limit=color_limit,
            cmap=self.settings.get('cmap', 'RdBu_r'),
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
        frequency = np.asarray(signal_freqs)
        amplitudes = np.asanyarray(amp_spectrum)
        if amplitudes.ndim != 2 or amplitudes.shape[1] != frequency.size:
            raise ValueError(
                'Spectra must have shape (acquisitions, frequencies).'
            )
        stop = int(
            np.searchsorted(
                frequency,
                frequency[-1] if freq_max is None else freq_max,
                side='right',
            )
        )
        if stop == 0:
            raise ValueError('No frequencies in the requested plotting range.')
        units = metadata.get('amplitude_unit', 'a.u.')
        label = (
            f'Spectral difference [{units}]'
            if difference
            else f'Spectral amplitude [{units}]'
        )
        self._experimental_heatmap(
            amplitudes[:, :stop],
            metadata['time_ax_acquisition'],
            frequency[:stop],
            title=title
            or (
                'Consecutive spectral amplitude differences'
                if difference
                else 'Direct-arrival spectrum'
            ),
            ylabel='Frequency [MHz]',
            colorbar_label=label,
            outfile_path=outfile_path,
            signed=difference,
            log_scale=log_scale,
            color_limit=color_limit,
            cmap=(
                self.settings.get('cmap_difference', 'RdBu_r')
                if difference
                else self.settings.get('cmap_spectrum', 'magma')
            ),
        )

    def amplitude_spectrum_distribution(
        self, signal_freqs, amp_spectrum, metadata, freq_max, outfile_path=None
    ):
        """
        Accumulate an exact spectral histogram in bounded row blocks.
        """
        gc.collect()
        frequency = np.asarray(signal_freqs)
        amplitudes = np.asanyarray(amp_spectrum)
        if amplitudes.ndim != 2 or amplitudes.shape[1] != frequency.size:
            raise ValueError(
                'Spectra must have shape (acquisitions, frequencies).'
            )
        stop = int(
            np.searchsorted(
                frequency,
                frequency[-1] if freq_max is None else freq_max,
                side='right',
            )
        )
        frequency, amplitudes = frequency[:stop], amplitudes[:, :stop]
        if frequency.size < 2 or not amplitudes.shape[0]:
            raise ValueError(
                'Require at least two frequencies and one spectrum.'
            )
        budget = float(self.settings.get('processing_memory_mb', 32)) * 1024**2
        rows = max(1, min(128, int(budget // max(1, frequency.size * 128))))
        maximum = 0.0
        for start in range(0, amplitudes.shape[0], rows):
            block = amplitudes[start:start + rows]
            if not np.isfinite(block).all() or np.any(block < 0):
                raise ValueError('Require finite non-negative spectra.')
            maximum = max(maximum, float(block.max()))
            self._release_mapped_pages(amplitudes)
        maximum = maximum or 1.0
        f_edges = np.linspace(
            frequency[0], frequency[-1], min(200, frequency.size) + 1
        )
        a_edges = np.linspace(0, maximum * 1.001, 161)
        histogram = np.zeros((len(f_edges) - 1, len(a_edges) - 1))
        for start in range(0, amplitudes.shape[0], rows):
            block = amplitudes[start:start + rows]
            # Only this small block has an expanded frequency vector.
            counts, _, _ = np.histogram2d(
                np.broadcast_to(frequency, block.shape).ravel(),
                block.ravel(),
                bins=[f_edges, a_edges],
            )
            histogram += counts
            self._release_mapped_pages(amplitudes)

        width, height = self.settings['figure_size']
        fig, axes = plt.subplots(
            3, 1, figsize=(width, max(14, 1.6 * height)), layout='constrained'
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
            indices, plt.get_cmap('viridis')(np.linspace(0, 1, len(indices)))
        ):
            axes[0].plot(
                frequency,
                np.array(amplitudes[index], copy=True),
                color=color,
                linewidth=self.settings['line_width'],
            )
        self._release_mapped_pages(amplitudes)
        axes[0].set_ylim(bottom=0)
        units = metadata.get('amplitude_unit', 'a.u.')
        ylabel = f'Spectral amplitude [{units}]'
        self._style_data_axes(
            axes[0],
            'Selected direct-arrival spectra',
            'Frequency [MHz]',
            ylabel,
        )
        for ax, logarithmic in zip(axes[1:], (True, False)):
            norm = (
                mcolors.LogNorm(1, max(2, histogram.max()))
                if logarithmic
                else None
            )
            image = ax.pcolormesh(
                f_edges,
                a_edges,
                (
                    np.ma.masked_equal(histogram.T, 0)
                    if logarithmic
                    else histogram.T
                ),
                shading='flat',
                cmap='magma',
                norm=norm,
                rasterized=True,
            )
            self._style_data_axes(
                ax,
                'Spectral amplitude distribution',
                'Frequency [MHz]',
                ylabel,
            )
            self._style_data_colorbar(
                fig, image, ax, 'Count [log scale]' if logarithmic else 'Count'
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
        amplitude_unit='a.u.',
        title='Direct-arrival amplitude spectrum',
    ):
        """Plot unnormalized spectral amplitudes on a linear y axis.

        Phase is opt-in. An optional filter gain is drawn on its own
        dimensionless axis, without rescaling the data spectra. Supply
        |H|^2
        for the forward/backward Butterworth filter used by bandpass().
        """
        frequency, amplitude = np.asarray(signal_freqs), np.asarray(
            amp_spectrum
        )
        if frequency.ndim != 1 or amplitude.shape != frequency.shape:
            raise ValueError(
                'Frequencies and amplitudes must be matching 1D arrays.'
            )
        if not np.isfinite(amplitude).all() or np.any(amplitude < 0):
            raise ValueError(
                'Spectral amplitudes must be finite and non-negative.'
            )
        show_phase = bool(show_phase and phase_spectrum is not None)
        fig, axes = plt.subplots(
            2 if show_phase else 1,
            1,
            figsize=self.settings['figure_size'],
            squeeze=False,
            layout='constrained',
        )
        ax = axes[0, 0]
        ax.plot(
            frequency,
            amplitude,
            color=self.get_color('observed'),
            label='Unfiltered',
            linewidth=self.settings['line_width'],
        )
        if filtered_amp_spectrum is not None:
            filtered = np.asarray(filtered_amp_spectrum)
            if filtered.shape != frequency.shape:
                raise ValueError(
                    'Filtered spectrum must match the frequency axis.'
                )
            ax.plot(
                frequency,
                filtered,
                color=self.get_color('synthetic'),
                label='Filtered',
                linewidth=self.settings['line_width'],
            )
        self._style_data_axes(
            ax,
            title,
            'Frequency [MHz]',
            f'Spectral amplitude [{amplitude_unit}]',
        )
        ax.set_xlim(
            0,
            (
                min(freq_max, frequency[-1])
                if freq_max is not None
                else frequency[-1]
            ),
        )
        ax.set_ylim(
            amplitude_ylim if amplitude_ylim is not None else (0, None)
        )
        lines, labels = ax.get_legend_handles_labels()
        if show_filter and lowpass_filter is not None:
            gain = np.asarray(lowpass_filter)
            if gain.shape != frequency.shape:
                raise ValueError(
                    'Filter response must match the frequency axis.'
                )
            gain_ax = ax.twinx()
            gain_ax.plot(
                frequency,
                gain,
                color=self.get_color('accent'),
                linestyle='--',
                linewidth=2,
                label='Filter response',
            )
            gain_ax.set_ylim(0, 1.05)
            gain_ax.set_ylabel(
                'Filter gain [1]',
                fontsize=self.settings['fontsize_labels'],
                labelpad=12,
            )
            gain_ax.tick_params(labelsize=self.settings['fontsize_ticks'])
            extra_lines, extra_labels = gain_ax.get_legend_handles_labels()
            lines += extra_lines
            labels += extra_labels
        ax.legend(
            lines,
            labels,
            fontsize=self.settings.get('fontsize_legend', 20),
            loc='upper right',
        )
        if show_phase:
            phase_ax = axes[1, 0]
            phase_ax.plot(
                frequency, phase_spectrum, color=self.get_color('accent')
            )
            phase_ax.set_xlim(ax.get_xlim())
            phase_ax.set_ylim(-np.pi, np.pi)
            phase_ax.set_yticks([-np.pi, 0, np.pi], [r'$-\pi$', '0', r'$\pi$'])
            self._style_data_axes(
                phase_ax, 'Phase spectrum', 'Frequency [MHz]', 'Phase [rad]'
            )
        self.output_path_choice(fig=fig, outfile_path=outfile_path)

    def signal_vs_filtered_signal_plot(
        self,
        single_waveform,
        single_waveform_filtered,
        metadata,
        freq_max=None,
        outfile_path=None,
        *,
        title='Direct-arrival waveform',
        highlight_window=None,
        amplitude_ylim=None,
    ):
        """
        Compare traces with absolute sample times and optional direct
        window.
        """
        time = np.asarray(metadata['time_ax_waveform'])
        original, filtered = np.asarray(single_waveform), np.asarray(
            single_waveform_filtered
        )
        if (
            original.ndim != 1
            or original.shape != filtered.shape
            or original.shape != time.shape
        ):
            raise ValueError(
                'Both traces must be 1D and match time_ax_waveform.'
            )
        fig, ax = plt.subplots(
            figsize=self.settings['figure_size'], layout='constrained'
        )
        ax.plot(
            time,
            original,
            color=self.get_color('observed'),
            label='Unfiltered',
            linewidth=self.settings['line_width'],
            alpha=0.8,
        )
        ax.plot(
            time,
            filtered,
            color=self.get_color('synthetic'),
            label='Filtered',
            linewidth=self.settings['line_width'],
        )
        if highlight_window is not None:
            ax.axvspan(
                *highlight_window,
                color=self.get_color('highlight'),
                alpha=0.22,
                label='Direct-arrival window',
            )
        self._style_data_axes(
            ax,
            title,
            r'Time after trigger [$\mu$s]',
            f"Amplitude [{metadata.get('amplitude_unit', 'a.u.')}]",
        )
        ax.set_xlim(time[0], time[-1])
        if amplitude_ylim is not None:
            ax.set_ylim(amplitude_ylim)
        ax.legend(
            fontsize=self.settings.get('fontsize_legend', 20),
            loc='upper right',
        )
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
            raise ValueError(
                "time, waveform, and ratio must be 1D numpy arrays."
            )
        if not (len(time) == len(waveform) == len(ratio)):
            raise ValueError(
                "time, waveform, and ratio must have the same length."
            )

        fig, ax = plt.subplots(figsize=self.settings['figure_size'])

        # Recorded waveform
        ax.plot(
            time,
            waveform,
            label='Recorded Waveform',
            color=self.get_color('observed'),
            alpha=0.5,
            linewidth=self.settings['line_width'],
        )

        # STA/LTA ratio scaled to waveform amplitude
        norm = np.amax(waveform) / np.amax(ratio)
        ax.plot(
            time,
            norm * ratio,
            label='STA/LTA Ratio',
            color=self.get_color('accent'),
            linewidth=self.settings['line_width'],
        )

        # Mark maxima and minima
        ax.plot(
            time[index_max_list],
            norm * ratio[index_max_list],
            marker='o',
            linestyle='',
            label='Maxima',
            color=self.get_color('synthetic'),
        )
        ax.plot(
            time[index_min_before_list],
            norm * ratio[index_min_before_list],
            marker='o',
            linestyle='',
            label='Minima Before',
            color=self.get_color('highlight'),
        )
        ax.plot(
            time[index_min_after_list],
            norm * ratio[index_min_after_list],
            marker='o',
            linestyle='',
            label='Minima After',
            color=self.get_color('shadow'),
        )

        ax.set_title(
            "Wavelet Selection Using STA/LTA",
            fontsize=self.settings['fontsize_title'],
            color=self.get_color('primary'),
        )
        ax.set_xlabel(
            'Time [$\\mu s$]',
            fontsize=self.settings['fontsize_labels'],
            color=self.get_color('primary'),
        )
        ax.set_ylabel(
            'Amplitude [a.u.]',
            fontsize=self.settings['fontsize_labels'],
            color=self.get_color('primary'),
        )

        ax.tick_params(
            axis='both',
            which='major',
            labelsize=self.settings['fontsize_ticks'],
            colors=self.get_color('shadow'),
        )
        ax.grid(alpha=0.3, color=self.get_color('shadow'))

        ax.legend(
            loc="lower left",
            fontsize=self.settings['fontsize_ticks'],
            facecolor=self.get_color('background'),
            edgecolor=self.get_color('shadow'),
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
            nrows=n_reflections, figsize=self.settings['figure_size']
        )
        if n_reflections == 1:
            axs = [axs]

        for ax, info in zip(axs, reflection_info_list):
            reflection_time = info['reflection_time']
            reflection_data = info['reflection_data']
            arr_time = info['arrival_time']
            corr_coeff = info['corr_coeff']

            overlay_time = reflection_time - reflection_time[0]
            max_ref = np.max(reflection_data) if reflection_data.size else 1.0
            scale = np.max(direct_wave_data) / max_ref if max_ref != 0 else 1.0

            ax.plot(
                overlay_time,
                direct_wave_data,
                label="Direct",
                color=self.get_color('observed'),
                linewidth=self.settings['line_width'],
            )
            ax.plot(
                overlay_time,
                scale * reflection_data,
                label="Reflection (scaled)",
                color=self.get_color('synthetic'),
                alpha=0.7,
                linewidth=self.settings['line_width'],
            )

            ax.set_title(
                f"Direct vs Reflection at {arr_time:.2f} μs, "
                f"corr={corr_coeff:.3f}",
                fontsize=self.settings['fontsize_subplot_title'],
                fontname=self.FONT_TYPE,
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

            ax.tick_params(
                axis='both',
                which='major',
                labelsize=self.settings['fontsize_ticks'],
                colors=self.get_color('shadow'),
            )
            ax.grid(alpha=0.3, color=self.get_color('shadow'))

        handles, labels = [], []
        for ax in axs:
            axis_handles, axis_labels = ax.get_legend_handles_labels()
            handles.extend(axis_handles)
            labels.extend(axis_labels)

        by_label = dict(zip(labels, handles))

        fig.legend(
            by_label.values(),
            by_label.keys(),
            loc="upper center",
            ncol=len(by_label),
            fontsize=self.settings['fontsize_ticks'],
            facecolor=self.get_color('background'),
            edgecolor=self.get_color('shadow'),
        )

        fig.tight_layout(rect=[0, 0, 1, 0.95])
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
        fig, ax = plt.subplots(figsize=self.settings['figure_size'])

        # -- plot main waveform --
        ax.plot(
            observed_time,
            waveform,
            label="Waveform",
            color=self.get_color('observed'),
            linewidth=self.settings['line_width'],
        )

        # -- highlight direct arrival --
        ax.axvspan(
            t_start_direct,
            t_end_direct,
            color=self.get_color('highlight'),
            alpha=0.2,
            label="Direct Arrival",
        )

        # -- labels, title, grid, ticks --
        ax.set_xlabel(
            x_label,
            fontsize=self.settings['fontsize_labels'],
            color=self.get_color('primary'),
        )
        ax.set_ylabel(
            y_label,
            fontsize=self.settings['fontsize_labels'],
            color=self.get_color('primary'),
        )
        ax.set_title(
            title,
            fontsize=self.settings['fontsize_title'],
            fontname=self.FONT_TYPE,
            color=self.get_color('primary'),
        )
        ax.grid(color=self.get_color('shadow'), alpha=0.2)
        ax.tick_params(
            axis='both',
            which='major',
            labelsize=self.settings['fontsize_ticks'],
            colors=self.get_color('shadow'),
        )

        # -- highlight each reflection window --
        direct_span = idx_Dend - idx_Dstart
        for i, info in enumerate(reflection_info_list, start=1):
            arr = info['arrival_time']
            start_idx = np.searchsorted(observed_time, arr)
            end_idx = start_idx + direct_span
            if end_idx > len(observed_time):
                break
            ax.axvspan(
                observed_time[start_idx],
                observed_time[end_idx - 1],
                color=self.get_color('misfit_light'),
                alpha=0.2,
                label="Reflection windows" if i == 1 else None,
            )

        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))

        fig.legend(
            by_label.values(),
            by_label.keys(),
            loc="upper center",
            ncol=len(by_label),
            fontsize=self.settings['fontsize_ticks'],
            facecolor=self.get_color('background'),
            edgecolor=self.get_color('shadow'),
        )

        fig.tight_layout(rect=[0, 0, 1, 0.92])
        self.output_path_choice(fig=fig, outfile_path=outfile_path)


def _plot_inversion_waveform(
    plotter,
    single_waveform,
    single_waveform_filtered,
    metadata,
    freq_max=None,
    outfile_path=None,
    *,
    title='',
    highlight_window=None,
    amplitude_ylim=None,
):
    fig, ax = plt.subplots(
        figsize=plotter.settings['figure_size'], layout='constrained'
    )
    time = metadata['time_ax_waveform']
    ax.plot(
        time,
        single_waveform,
        label="Input dell'inversione",
        linewidth=plotter.settings['line_width'],
    )
    if highlight_window is not None:
        ax.axvspan(
            *highlight_window, alpha=0.2, color=plotter.get_color('highlight')
        )
    plotter._style_data_axes(
        ax,
        title,
        r'Time after trigger [$\mu$s]',
        f"Amplitude [{metadata.get('amplitude_unit', 'a.u.')}]",
    )
    ax.set_xlim(time[0], time[-1])
    if amplitude_ylim is not None:
        ax.set_ylim(amplitude_ylim)
    ax.legend(fontsize=plotter.settings['fontsize_legend'])
    plotter.output_path_choice(fig=fig, outfile_path=outfile_path)


def _plot_inversion_spectrum(
    plotter,
    signal_freqs,
    amp_spectrum,
    phase_spectrum,
    filtered_amp_spectrum,
    lowpass_filter,
    freq_max,
    outfile_path=None,
    *,
    title='',
    amplitude_ylim=None,
    amplitude_unit='a.u.',
    **kwargs,
):
    fig, ax = plt.subplots(
        figsize=plotter.settings['figure_size'], layout='constrained'
    )
    ax.plot(
        signal_freqs,
        filtered_amp_spectrum,
        label="Input dell'inversione",
        linewidth=plotter.settings['line_width'],
    )
    plotter._style_data_axes(
        ax, title, 'Frequency [MHz]', f'Amplitude [{amplitude_unit}]'
    )
    ax.set_xlim(0, freq_max)
    if amplitude_ylim is not None:
        ax.set_ylim(amplitude_ylim)
    ax.legend(fontsize=plotter.settings['fontsize_legend'])
    plotter.output_path_choice(fig=fig, outfile_path=outfile_path)


def plot_inspection_overview(product, plotter, paired, output):
    """
    Draw synchronized mechanical stress and the exact input traces.
    """
    time = product['metadata']['time_ax_acquisition']
    trace_time = product['metadata']['time_ax_waveform']
    pool_map = getattr(plotter, '_bounded_map', partial(_bounded_map, plotter))
    values, xedges, yedges = pool_map(
        product['filtered'], time, trace_time, signed=True
    )
    fig, (stress, map_ax) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(13, 9),
        gridspec_kw={'height_ratios': [1, 2]},
        layout='constrained',
    )
    stress_column = next(
        (
            c
            for c in ('shear_stress_MPa', 'shear_stress', 'shear')
            if c in paired
        ),
        None,
    )
    if stress_column is None:
        stress.text(
            0.5,
            0.5,
            'Shear stress column unavailable',
            transform=stress.transAxes,
            ha='center',
        )
    else:
        stress.plot(
            time,
            np.asarray(paired[stress_column], dtype=float),
            color='black',
            linewidth=1.5,
        )
    stress.set_ylabel('Shear stress [MPa]', fontsize=18)
    stress.tick_params(labelsize=14)
    stress.grid(alpha=0.2)
    stress.set_title(
        'Intervallo selezionato: stress e dati in ingresso all\'inversione',
        fontsize=20,
    )
    peak = float(np.max(np.abs(values))) or 1.0
    image = map_ax.pcolormesh(
        xedges,
        yedges,
        values.T,
        cmap='RdBu_r',
        vmin=-peak,
        vmax=peak,
        shading='flat',
        rasterized=True,
    )
    map_ax.set_ylabel(r'Time after trigger [$\mu$s]', fontsize=18)
    map_ax.set_xlabel('Synchronized experiment time [s]', fontsize=18)
    map_ax.tick_params(labelsize=14)
    map_ax.ticklabel_format(axis='x', style='plain', useOffset=False)
    map_ax.set_ylim(trace_time[0], trace_time[-1])
    if len(time) > 1:
        map_ax.set_xlim(time[0], time[-1])
    color = fig.colorbar(image, ax=map_ax, pad=0.02)
    color.set_label(
        f"Amplitude [{product['metadata'].get('amplitude_unit', 'a.u.')}]",
        fontsize=16,
    )
    color.ax.tick_params(labelsize=14)
    plotter.output_path_choice(fig=fig, outfile_path=str(output))


def plot_adaptive_gate(time, a, b, signal_mask, noise_mask, d, path):
    """Render the gate comparison with the original amplitudes."""
    j = d['data_reference_misfit']
    jn = d['noise_pair_misfit']
    threshold = d['effective_threshold']
    ts, tn = time[signal_mask], time[noise_mask]
    fig, axes = plt.subplots(
        3, 1, figsize=(10, 8.5), gridspec_kw={'height_ratios': [2, 1.5, 1]},
        constrained_layout=True,
    )
    try:
        reference = d["reference_rec_n"]
        current = d["current_rec_n"]
        axes[0].plot(ts, a[signal_mask], label=f'Riferimento: rec {reference}',
                     lw=1.6)
        axes[0].plot(ts, b[signal_mask], label=f'Nuova onda: rec {current}',
                     lw=1.4)
        axes[0].set_ylabel('Ampiezza del dato')
        axes[0].legend(fontsize=9)
        axes[0].grid(alpha=.2)
        description = d.get('data_description',
                            'Confronto che decide l’aggiornamento')
        axes[0].set_title(
            f'{description} — {d.get("gate_status", "")}\n'
            f'D = {d["relative_L2_norm"]:.5f}; J = {j:.6g}; '
            f'soglia J = {threshold:.6g}', fontsize=12,
        )
        delta = b[signal_mask] - a[signal_mask]
        noise_delta = b[noise_mask] - a[noise_mask]
        rms = float(np.sqrt(np.mean(noise_delta**2)))
        axes[1].plot(ts, delta, label='Differenza nel diretto', lw=1.3)
        axes[1].axhspan(-rms, rms, color='gray', alpha=.2,
                        label='± RMS della differenza di rumore')
        axes[1].axhline(0, color='black', lw=.6)
        axes[1].set_ylabel('Nuova − riferimento')
        axes[1].set_xlabel('Tempo nella forma d’onda (µs)')
        axes[1].grid(alpha=.2)
        axes[1].legend(fontsize=9)
        # The RMS shading is descriptive.
        labels = ['Differenza nel diretto', 'Rumore equivalente',
                  'Soglia operativa']
        axes[2].bar(labels, [j, jn, threshold],
                    color=['#2476a2', '#dd8732', '#677b68'])
        axes[2].set_ylabel('Norma L2 relativa²')
        axes[2].grid(axis='y', alpha=.2)
        axes[2].set_ylim(0, 1.25 * max(j, jn, threshold, 1e-15))
        for i, value in enumerate([j, jn, threshold]):
            axes[2].text(i, value, f'{value:.5g}', ha='center', va='bottom',
                         fontsize=9)
        fig.savefig(path, dpi=160)
    finally:
        plt.close(fig)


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


def plot_acquisition_differences(
    results, time, first, last, mask, gamma, wave_type, prefix, noise_mask=None
):
    fig, ax = plt.subplots(figsize=(12, 4.8), constrained_layout=True)
    ax.plot(
        [r["current_time_s"] for r in results],
        [
            (
                np.nan
                if r["J_between_successive"] is None
                else r["J_between_successive"]
            )
            for r in results
        ],
        lw=0.9,
    )
    if not results:
        ax.text(
            0.5,
            0.5,
            "Serve almeno una coppia di onde selezionate",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    ax.set_xlabel("Tempo dell'esperimento [s]")
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    ax.set_ylabel(r"Misfit fra onde consecutive, $J_\gamma$")
    label = str(wave_type or "").replace("_", "").upper()
    ax.set_title(
        f"Onde {label}: differenze fra acquisizioni consecutive — γ={gamma:g}"
    )
    ax.grid(alpha=0.25)
    fig.savefig(prefix.with_name(prefix.name + "_successive.png"), dpi=180)
    plt.close(fig)
    if noise_mask is not None:
        fig, axes = plt.subplots(
            2, 1, figsize=(12, 7.5), sharex=True, constrained_layout=True
        )
        acquisition = [r["current_time_s"] for r in results]

        def series(key):
            return [np.nan if r[key] is None else r[key] for r in results]

        axes[0].plot(
            acquisition,
            series("relative_l2"),
            lw=0.8,
            label="Differenza nell'arrivo diretto, L2",
        )
        axes[0].plot(
            acquisition,
            series("J_noise_equivalent_signal_L2"),
            lw=0.8,
            alpha=0.85,
            label="Rumore riportato all'energia del segnale, L2",
        )
        axes[0].set_ylabel("Differenza / energia del segnale")
        axes[0].set_title("Confronto fra variazioni del segnale e del rumore")
        axes[1].plot(
            acquisition,
            series("J_noise_relative"),
            lw=0.8,
            color="tab:orange",
            label=f"Norma relativa nella sola finestra di rumore, γ={gamma:g}",
        )
        axes[1].set_ylabel("Differenza / energia del rumore")
        axes[1].set_xlabel("Tempo dell'esperimento [s]")
        for ax in axes:
            ax.ticklabel_format(axis="x", style="plain", useOffset=False)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=9)
        fig.savefig(
            prefix.with_name(prefix.name + "_noise_comparison.png"), dpi=180
        )
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4.2), constrained_layout=True)
    ax.plot(time, first, label="Prima onda selezionata", lw=1.0)
    ax.plot(time, last, label="Ultima onda selezionata", lw=1.0, alpha=0.8)
    ax.axvspan(
        time[mask][0],
        time[mask][-1],
        color="tab:green",
        alpha=0.15,
        label="Finestra comune del confronto",
    )
    if noise_mask is not None:
        ax.axvspan(
            time[noise_mask][0],
            time[noise_mask][-1],
            color="tab:orange",
            alpha=0.15,
            label="Finestra di rumore",
        )
    ax.set_xlabel("Tempo nella forma d'onda [µs]")
    ax.set_ylabel("Ampiezza del dato preprocessato")
    ax.set_title("Controllo della finestra dell'arrivo diretto")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(prefix.with_name(prefix.name + "_window.png"), dpi=160)
    plt.close(fig)
