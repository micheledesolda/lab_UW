"""Prepare bounded grids for local experimental plots."""

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Text

from lab_uw.processing.spectra import pair_values

from ._style import INSPECTION_PLOT_STYLE, _render
from .ultrasonic import UltrasonicPlotter, _peak_scale


def display_indices(
    count: int, size: int, width: int, height: int
) -> tuple[np.ndarray, np.ndarray]:
    """Sample both axes up to the visible dimensions, including endpoints."""
    rows = np.linspace(0, count - 1, min(count, max(2, width), 1200), dtype=int)
    samples = np.linspace(0, size - 1, min(size, max(2, height), 400), dtype=int)
    return rows, samples


def stress_series(mechanical: pd.DataFrame, bounds: list[float], width: int) -> list:
    """Return a display subset of native stress observations."""
    if "shear_stress_MPa" not in mechanical:
        return []
    stress = mechanical.loc[
        mechanical.time_s.between(*bounds), ["time_s", "shear_stress_MPa"]
    ]
    if len(stress) > 2 * width and bounds[1] > bounds[0]:
        bins = np.floor((stress.time_s - bounds[0]) * width / (bounds[1] - bounds[0]))
        grouped = (
            stress.reset_index(drop=True).groupby(bins.to_numpy()).shear_stress_MPa
        )
        indices = np.r_[0, grouped.idxmin(), grouped.idxmax(), len(stress) - 1]
        stress = stress.iloc[np.unique(indices[np.isfinite(indices)]).astype(int)]
    return json.loads(stress.to_json(orient="values", double_precision=15))


PRODUCTS = {
    "full": "full_record_examples",
    "direct": "direct_waveforms",
    "spectra": "direct_spectrum_examples",
    "ampmap": "direct_amplitude_maps",
    "specmap": "direct_spectrum_maps",
    "dist": "direct_spectrum_distributions",
    "changes": "direct_waveform_differences",
    "amplitude_changes": "direct_spectral_differences",
    "change_spectra": "direct_difference_spectra",
}


def inspection_figure(
    raw, filtered, records: np.ndarray, config, query: dict
) -> Figure:
    """Build one original inspection figure before choosing output resolution."""
    settings = config.plot_settings(Path(query["source"]), raw.name)
    plotter = UltrasonicPlotter({**INSPECTION_PLOT_STYLE, **settings})
    plotter.filter_settings = config.filter
    plotter.preprocessed = False
    plotter.arrival = config.options["windows_us"].get(raw.name.lower())
    view = query["view"]
    plotter.products = [PRODUCTS.get(view, view)]
    plotter.settings["normalize"] = json.loads(query["controls"]).get("norm", False)
    figures = []
    plotter.figure_sink = figures.append
    _render(_draw, plotter, raw, filtered, records, view)
    (figure,) = figures
    return figure


def _draw(plotter, raw, filtered, records, view):
    if view == "full":
        plotter.plot_waveforms(raw, filtered, records)
    elif view == "direct":
        plotter._trace_examples(
            raw, filtered, records, "direct_waveforms", "Direct arrival"
        )
    elif view == "overlay":
        plotter.uw_all_plot(
            filtered.waveform_data,
            filtered.metadata,
            1,
            0,
            0,
            plotter.arrival[1],
            None,
            max_waveforms=plotter.settings["number_of_overlay_waveforms"],
        )
    elif view == "spectra":
        plotter.plot_spectra(raw, filtered, records)
    elif view == "ampmap":
        plotter.plot_amplitude_maps(filtered)
    elif view in {"specmap", "dist"}:
        plotter.plot_spectral_maps(filtered)
    elif view in {"changes", "change_spectra", "amplitude_changes"}:
        plotter.plot_differences(filtered)
    else:
        _comparison(plotter, filtered, records, view)


def _comparison(plotter, channel, records, view):
    if len(records) != 2 or view not in {"compare", "diff", "sdiff", "dspec"}:
        raise ValueError("Select two records for comparison")
    time = channel.metadata["time_ax_waveform"]
    traces = channel.traces(records)
    normalize = plotter.settings["normalize"]
    scale = _peak_scale(traces) if normalize else 1
    traces = traces / scale
    unit = "relative" if normalize else channel.metadata.get("amplitude_unit", "a.u.")
    width, height = plotter.settings["figure_size"]
    count = 2 if view == "compare" else 1
    fig, axes = plt.subplots(
        count, 1, squeeze=False, figsize=(width, height * count), layout="constrained"
    )
    time_label = r"Time after trigger [$\mu$s]"
    if view == "compare":
        amplitude = np.abs(channel.complex_examples(records) / scale)
        _overlay(
            plotter,
            axes[0, 0],
            time,
            traces,
            records,
            time_label,
            f"Amplitude [{unit}]",
        )
        _overlay(
            plotter,
            axes[1, 0],
            channel.frequency_mhz,
            amplitude,
            records,
            "Frequency [MHz]",
            f"Spectral amplitude [{unit}]",
        )
        axes[1, 0].set_ylim(bottom=0)
        if plotter.settings["show_filter_response"]:
            plotter._spectrum_legend(
                axes[1, 0],
                channel.frequency_mhz,
                channel.filter_gain(plotter.filter_settings),
            )
    else:
        op, title = {
            "diff": ("changes", "B − A"),
            "dspec": ("change_spectra", "|FFT(B − A)|"),
            "sdiff": ("amplitude_changes", "|FFT(B)| − |FFT(A)|"),
        }[view]
        values = traces if view == "diff" else channel.complex_examples(records) / scale
        x, label = (
            (time, time_label)
            if view == "diff"
            else (channel.frequency_mhz, "Frequency [MHz]")
        )
        ax = axes[0, 0]
        ax.plot(
            x,
            pair_values(values, op)[0],
            color=plotter.get_color("observed"),
            lw=plotter.settings["line_width"],
        )
        ax.set_xlim(x[0], x[-1])
        plotter._style_data_axes(
            ax,
            f"{title} · A {records[0]}, B {records[1]}",
            label,
            f"Amplitude [{unit}]",
        )
    plotter.output_path_choice(fig)


def _overlay(plotter, axis, x, values, records, xlabel, ylabel):
    for i, role in enumerate(("observed", "synthetic")):
        axis.plot(
            x,
            values[i],
            label=f"{'AB'[i]} · {records[i]}",
            color=plotter.get_color(role),
            lw=plotter.settings["line_width"],
            alpha=0.8 if i == 0 else 1,
        )
    plotter._style_data_axes(axis, "Direct arrival · A/B", xlabel, ylabel)
    axis.set_xlim(x[0], x[-1])
    axis.legend(fontsize=plotter.settings["fontsize_legend"])


def _editorial_size(fig, style):
    width = fig.get_figwidth()
    factor = float(style["mm"]) / (25.4 * width)
    if not 50 <= float(style["mm"]) <= 300:
        raise ValueError("Invalid figure width")
    for ax in fig.axes:
        if not style.get("title", True):
            ax.set_title("")
        if not style.get("labels", True):
            ax.set(xlabel="", ylabel="")
        if not style.get("legend", True) and ax.get_legend():
            ax.get_legend().remove()
        ax.xaxis.labelpad *= factor
        ax.yaxis.labelpad *= factor
    for text in fig.findobj(Text):
        text.set_fontsize(text.get_fontsize() * factor)
    for ax in fig.axes:
        ax.tick_params(labelsize=INSPECTION_PLOT_STYLE["fontsize_ticks"] * factor)
    for line in fig.findobj(Line2D):
        line.set_linewidth(line.get_linewidth() * factor)
    fig.set_size_inches(fig.get_size_inches() * factor)


def figure_output(fig: Figure, query: dict, cache: Path) -> dict:
    """Encode the preview or export the same figure at editorial dimensions."""
    style = json.loads(query.get("export", "{}"))
    fmt = style.get("format", "png")
    dpi = int(style.get("raster" if fmt == "pdf" else "dpi", 100))
    if fmt not in ("pdf", "svg", "png") or dpi not in (100, 150, 300, 600, 1200):
        raise ValueError("Invalid publication format or resolution")
    path = cache / f"inspection.{fmt}"
    try:
        if style:
            _editorial_size(fig, style)
            fig.savefig(path, dpi=dpi)
            box = None
        else:
            width = min(1800, max(320, int(query["width"])))
            fig.set_dpi(width / fig.get_figwidth())
            fig.savefig(path, dpi=fig.dpi)
            axis = fig.axes[0]
            box = [*axis.get_position().bounds, *axis.get_xlim()]
        return dict(
            data=base64.b64encode(path.read_bytes()).decode(), format=fmt, box=box
        )
    finally:
        fig.clear()
        plt.close(fig)
        fig.set_canvas(None)
