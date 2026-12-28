"""Settings, colors and export shared by the plotters."""

import gc
from collections.abc import Callable
from pathlib import Path
from typing import Dict, Optional, Union

import cycler
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

DDS_MODE_LABELS = {
    "kelvin_voigt_fixed_density": "Kelvin–Voigt, fixed density",
    "elastic": "Elastic, zero damping",
    "kelvin_voigt_variable_density": "Kelvin–Voigt, variable density",
}


INSPECTION_PLOT_STYLE = {
    "figure_size": (12, 7),
    "fontsize_title": 32,
    "fontsize_labels": 28,
    "fontsize_ticks": 22,
    "fontsize_legend": 20,
    "line_width": 1.8,
    "spectrum_dynamic_range_decades": 4.0,
    "format": ".png",
    "dpi": 300,
    "pdf_raster_dpi": 150,
    "map_max_columns": 1600,
    "map_max_rows": 1024,
}


class PlotStyle:
    """Apply the common settings and manage figure output."""

    # Define default settings for plots
    FONT_TYPE = "DejaVu Sans"
    FONT_SIZE = 32
    FIGURE_SIZE = (16, 9)
    FORMAT = ".png"

    PALETTE = {
        "ink": "#202124",
        "white": "#ffffff",
        # BLU shades
        "blu1": "#203a7a",
        "blu2": "#2d4e9e",
        "blu3": "#617fbe",
        "blu4": "#89a5d6",
        "blu5": "#b3c4e5",
        "blu6": "#cad4ec",
        # GRIGIO shades
        "gray1": "#58595b",
        "gray2": "#76777a",
        "gray3": "#9ea0a2",
        "gray4": "#b5b6b8",
        "gray5": "#d5d6d7",
        "gray6": "#ebebec",
        # VERDE shades
        "green1": "#134239",
        "green2": "#479482",
        "green3": "#6fa599",
        # GIALLO shades
        "yellow1": "#f2cb59",
        "yellow2": "#f5d781",
        "yellow3": "#f8e2a7",
        # ROSSO shades
        "red1": "#d9795c",
        "red2": "#d04837",
        "red3": "#d9795c",
        # MARRONE shades
        "brown1": "#bf9d8f",
        "brown2": "#d5dbd2",
        "brown3": "#f2cf9f",
    }

    SEMANTIC = {
        "primary": "ink",  #
        "background": "white",  # very light grey
        "axes_face": "white",
        "observed": "blu2",  # darkest blue for data
        "synthetic": "red2",  # bright red
        "highlight": "yellow1",  # for emphasis
        "misfit_light": "blu1",  # pale blue span
        "misfit_dark": "blu6",  # contrasting span
        "accent": "green2",  # for PZT blocks, etc.
        "shadow": "gray3",  # grid & minor elements
    }

    DEFAULT_SETTINGS = {
        "fontsize_title": FONT_SIZE,
        "fontsize_subplot_title": 28,
        "fontsize_labels": 28,
        "fontsize_ticks": 22,
        "fontsize_legend": 20,
        "line_width": 1.8,
        "figure_size": FIGURE_SIZE,
        "format": FORMAT,
    }

    figure_sink: Callable[[Figure], None] | None = None

    def __init__(self, settings: Optional[Dict] = None):
        if settings is None:
            self.settings = self.DEFAULT_SETTINGS.copy()
        else:
            self.settings = {**self.DEFAULT_SETTINGS, **settings}

        cycle = [
            self.get_color("observed"),
            self.get_color("synthetic"),
            self.get_color("highlight"),
            self.get_color("accent"),
        ]
        plt.rcParams["axes.prop_cycle"] = cycler.cycler("color", cycle)

        # 2) set background & grid colors
        plt.rcParams["figure.facecolor"] = self.get_color("background")
        plt.rcParams["axes.facecolor"] = self.get_color("axes_face")
        plt.rcParams["grid.color"] = self.get_color("shadow")

    def get_color(self, role: str) -> str:
        """
        Return the hex code for a semantic color role.
        """
        key = self.SEMANTIC.get(role)
        if key is None:
            raise KeyError(f"Unknown semantic role '{role}'")
        return self.PALETTE[key]

    def _save_figure(self, path: Path, fig: Figure, dpi: float) -> None:
        if not self.settings.get("exclusive_output", False):
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
            return
        with path.open("xb") as stream:
            try:
                fig.savefig(
                    stream, format=path.suffix[1:], dpi=dpi, bbox_inches="tight"
                )
            except Exception:
                stream.close()
                path.unlink()
                raise

    def output_path_choice(
        self,
        fig: plt.Figure,
        outfile_path: Optional[Union[str, Path]] = None,
        format: Optional[str] = None,
    ) -> None:
        """
        Save or display the figure based on the provided outfile_path.
        """
        if self.figure_sink is not None:
            self.figure_sink(fig)
            return
        if format is None:
            format = self.settings["format"]

        if not outfile_path:
            plt.show()
            return

        outfile_path = Path(outfile_path)
        format = "." + str(format).lstrip(".")
        if outfile_path.suffix != format:
            known_formats = {
                ".png",
                ".pdf",
                ".svg",
                ".jpg",
                ".jpeg",
                ".tif",
                ".tiff",
                ".eps",
                ".webp",
            }
            outfile_path = (
                outfile_path.with_suffix(format)
                if outfile_path.suffix.lower() in known_formats
                else Path(str(outfile_path) + format)
            )
        outfile_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._save_figure(outfile_path, fig, self.settings.get("dpi", 300))
            for extra_format in self.settings.get("additional_formats", ()):
                extra_suffix = "." + str(extra_format).lstrip(".")
                if extra_suffix != outfile_path.suffix:
                    extra_dpi = (
                        self.settings.get(
                            "pdf_raster_dpi", self.settings.get("dpi", 300)
                        )
                        if extra_suffix == ".pdf"
                        else self.settings.get("dpi", 300)
                    )
                    self._save_figure(
                        outfile_path.with_suffix(extra_suffix), fig, extra_dpi
                    )
        finally:
            fig.clear()
            plt.close(fig)
            gc.collect()

    def _style_data_axes(self, ax, title, xlabel, ylabel):
        """Common readable style for experimental data figures."""
        color = self.get_color("primary")
        ax.set_title(
            title,
            fontsize=self.settings["fontsize_title"],
            pad=18,
            color=color,
        )
        ax.set_xlabel(
            xlabel,
            fontsize=self.settings["fontsize_labels"],
            labelpad=12,
            color=color,
        )
        ax.set_ylabel(
            ylabel,
            fontsize=self.settings["fontsize_labels"],
            labelpad=12,
            color=color,
        )
        ax.tick_params(
            axis="both",
            labelsize=self.settings["fontsize_ticks"],
            colors=color,
        )
        ax.locator_params(axis="x", nbins=5)
        ax.xaxis.get_offset_text().set_fontsize(self.settings["fontsize_ticks"])
        ax.yaxis.get_offset_text().set_fontsize(self.settings["fontsize_ticks"])
        ax.grid(alpha=0.18)

    def _style_data_colorbar(self, fig, image, ax, label):
        colorbar = fig.colorbar(image, ax=ax, pad=0.025)
        colorbar.set_label(
            label, fontsize=self.settings["fontsize_labels"], labelpad=14
        )
        colorbar.ax.tick_params(labelsize=self.settings["fontsize_ticks"])
        colorbar.ax.yaxis.get_offset_text().set_fontsize(
            self.settings["fontsize_ticks"]
        )
        return colorbar

    def _map_scale(self, values, signed, log_scale, cmap, color_limit):
        """Apply one physical color scale to the entire pooled display."""
        peak = float(np.max(np.abs(values)))
        if signed:
            limit = peak if color_limit is None else float(color_limit)
            if not np.isfinite(limit) or limit < 0:
                raise ValueError("color_limit must be finite and non-negative.")
            limit = limit or 1.0
            norm = mcolors.Normalize(vmin=-limit, vmax=limit)
            cmap = cmap or "RdBu_r"
        elif log_scale and peak > 0:
            if np.any(values < 0):
                raise ValueError(
                    "Logarithmic amplitude maps require non-negative data."
                )
            # Global color scaling in original units: no normalization
            # per trace.
            decades = float(self.settings.get("spectrum_dynamic_range_decades", 4.0))
            if not 0 < decades <= 300:
                raise ValueError("spectrum_dynamic_range_decades must lie in (0, 300].")
            floor = max(peak * 10.0 ** (-decades), np.finfo(float).tiny)
            norm = mcolors.LogNorm(vmin=floor, vmax=max(peak, floor * 10))
            np.maximum(values, floor, out=values)
            cmap = cmap or "magma"
        else:
            norm = mcolors.Normalize(vmin=0.0, vmax=peak or 1.0)
            cmap = cmap or "magma"
        return cmap, norm

    def _wavelet_axes(self, ax, title, xlabel, ylabel, *, subplot=False, window=False):
        primary = self.get_color("primary")
        shadow = self.get_color("shadow")
        size = self.settings["fontsize_labels"]
        ax.set_xlabel(xlabel, fontsize=size, color=primary)
        ax.set_ylabel(ylabel, fontsize=size, color=primary)
        title_size = self.settings[
            "fontsize_subplot_title" if subplot else "fontsize_title"
        ]
        font = {"fontname": self.FONT_TYPE} if subplot or window else {}
        ax.set_title(title, fontsize=title_size, color=primary, **font)
        ax.grid(alpha=0.2 if window else 0.3, color=shadow)
        ax.tick_params(
            axis="both",
            which="major",
            labelsize=self.settings["fontsize_ticks"],
            colors=shadow,
        )

    def _panels(self, examples, key, phase=False):
        """Stack interactive examples and link axes for like quantities only."""
        if self.figure_sink is None or len(examples) == 1:
            for row, index in enumerate(examples):
                yield row, index, {}
            return
        width, height = self.settings["figure_size"]
        rows = 2 if phase else 1
        fig, axes = plt.subplots(
            rows * len(examples),
            1,
            sharex=True,
            squeeze=False,
            figsize=(width, height * len(examples)),
            layout="constrained",
        )
        try:
            for index in range(rows, len(axes)):
                axes[index, 0].sharey(axes[index % rows, 0])
            for row, index in enumerate(examples):
                group = axes[row * rows : (row + 1) * rows]
                yield row, index, {key: group if key == "axes" else group[0, 0]}
            self.output_path_choice(fig)
        finally:
            plt.close(fig)

    def _spectrum_legend(self, ax, frequency, lowpass_filter):
        lines, labels = ax.get_legend_handles_labels()
        if lowpass_filter is not None:
            gain = np.asarray(lowpass_filter)
            if gain.shape != frequency.shape:
                raise ValueError("Filter response must match the frequency axis.")
            gain_ax = ax.twinx()
            gain_ax.plot(
                frequency,
                gain,
                color=self.get_color("accent"),
                linestyle="--",
                linewidth=2,
                label="Filter response",
            )
            gain_ax.set_ylim(0, 1.05)
            gain_ax.set_ylabel(
                "Filter gain [1]",
                fontsize=self.settings["fontsize_labels"],
                labelpad=12,
            )
            gain_ax.tick_params(labelsize=self.settings["fontsize_ticks"])
            extra_lines, extra_labels = gain_ax.get_legend_handles_labels()
            lines += extra_lines
            labels += extra_labels
        ax.legend(
            lines,
            labels,
            fontsize=self.settings.get("fontsize_legend", 20),
            loc="upper right",
        )

    def _reflection_legend(self, fig, axes, top):
        by_label = {}
        for ax in axes:
            handles, labels = ax.get_legend_handles_labels()
            by_label.update(zip(labels, handles))
        fig.legend(
            by_label.values(),
            by_label.keys(),
            loc="upper center",
            ncol=len(by_label),
            fontsize=self.settings["fontsize_ticks"],
            facecolor=self.get_color("background"),
            edgecolor=self.get_color("shadow"),
        )
        fig.tight_layout(rect=[0, 0, 1, top])


def _render(method, *args, **kwargs):

    existing = set(plt.get_fignums())
    try:
        return method(*args, **kwargs)
    finally:
        for number in set(plt.get_fignums()) - existing:
            plt.close(number)
