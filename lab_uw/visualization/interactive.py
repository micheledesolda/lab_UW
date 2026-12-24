"""Interactive arrival-time picking."""

import json
import os
import pickle
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import List, Optional

import matplotlib
import numpy as np

from ._style import PlotStyle
from .mechanical import plot_mechanical_series


@dataclass(frozen=True)
class ArrivalPicks:
    """Arrival times in microseconds on the first displayed record."""

    relative_path: Path
    times_us: tuple[float, ...]

    def save(self, output: Path) -> None:
        """Create the JSON exclusively and remove partial output on failure."""
        target = output / self.relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8") as stream:
            try:
                stream.write(
                    json.dumps(
                        {"arrival_times_us": self.times_us}, indent=2, allow_nan=False
                    )
                    + "\n"
                )
            except Exception:
                stream.close()
                target.unlink()
                raise


def configure_backend(pick: bool) -> None:
    """Select Agg for files and require a desktop backend for CLI picking."""
    backend = os.environ.get("MPLBACKEND", "TkAgg") if pick else "Agg"
    matplotlib.use(backend)
    if pick:
        from matplotlib.backends.registry import backend_registry

        _, framework = backend_registry.resolve_backend(backend)
        if framework in (None, "headless"):
            raise ValueError("--pick requires an interactive desktop backend")
        import matplotlib.pyplot as plt

        plt.switch_backend(backend)


def _get_pyplot():
    """
    Ensure an interactive backend if possible, then import and return
    pyplot.
    Respect MPLBACKEND if the user set it in the environment.
    """
    if "MPLBACKEND" not in os.environ:
        # Try TkAgg first (requires tkinter), then Qt-based backends if
        # available
        for be in ("TkAgg", "Qt5Agg", "QtAgg"):
            try:
                matplotlib.use(be, force=True)
                break
            except Exception:
                continue
    # Now import pyplot under the chosen backend
    import matplotlib.pyplot as plt

    return plt


def _get_button_widget():
    # Import the widget only after backend is set and pyplot is
    # importable
    from matplotlib.widgets import Button as MplButton

    return MplButton


class InteractivePlotter(PlotStyle):
    """Mark arrival times on a displayed trace."""

    def _enable_pick(self, event):
        self._picking = True
        print("Picking mode enabled. Left-click to pick arrival times.")

    def _pick_trace(self, axis, times, event):
        if self._picking and event.button == 1 and event.inaxes is axis:
            self._picking = False
            times.append(float(event.xdata))
            axis.axvline(x=times[-1], color="r", linestyle="--")
            axis.figure.canvas.draw_idle()

    def manual_pick_arrival_times(
        self,
        observed_time: np.ndarray,
        observed_waveform: np.ndarray,
        start_time: float = 0.0,
        outfile_path: Optional[Path] = None,
    ) -> List[float]:
        # --- import after backend selection ---
        plt = _get_pyplot()
        MplButton = _get_button_widget()

        # --- input checks ---
        if observed_time.ndim != 1 or observed_waveform.ndim != 1:
            raise ValueError(
                "observed_time and observed_waveform must be 1D numpy arrays."
            )
        if len(observed_time) != len(observed_waveform):
            raise ValueError(
                "observed_time and observed_waveform must have the same length."
            )

        picked_times: List[float] = []
        self._picking = False
        # 1) figure
        fig, ax = plt.subplots(figsize=self.settings["figure_size"])
        plt.subplots_adjust(bottom=0.2)

        # 2) plot
        ax.plot(observed_time, observed_waveform, label="Waveform")
        ax.set_xlabel("Time [$\\mu s$]", fontsize=self.settings["fontsize_labels"])
        ax.set_ylabel("Amplitude", fontsize=self.settings["fontsize_labels"])
        ax.set_title("Pick Arrival Times", fontsize=self.settings["fontsize_title"])
        ax.set_xlim(observed_time[0], observed_time[-1])
        ax.set_ylim(np.min(observed_waveform), np.max(observed_waveform))
        ax.legend()
        ax.grid(True)

        ax.axvspan(0, start_time, facecolor="0.2", alpha=0.3)
        ax.vlines(
            x=start_time,
            ymin=np.min(observed_waveform),
            ymax=np.max(observed_waveform),
            colors="k",
        )

        # 3) button
        ax_button = plt.axes([0.70, 0.05, 0.25, 0.08])
        pick_button = MplButton(ax_button, "Click to Allow Picking")
        pick_button.on_clicked(self._enable_pick)

        # 4) connect + show
        cid = fig.canvas.mpl_connect(
            "button_press_event", partial(self._pick_trace, ax, picked_times)
        )
        try:
            plt.show()
        finally:
            fig.canvas.mpl_disconnect(cid)

        # 5) optional save
        if outfile_path:
            outfile_path.parent.mkdir(parents=True, exist_ok=True)
            with open(outfile_path, "wb") as f:
                pickle.dump(picked_times, f)

        return picked_times


def _highlight(axis, start, end, patch):
    try:
        a, b = sorted((float(start.get()), float(end.get())))
    except ValueError:
        return
    if patch:
        patch.pop().remove()
    patch.append(axis.axvspan(a, b, color="orange", alpha=0.2))
    axis.figure.canvas.draw_idle()


def _interval_click(toolbar, start, end, status, clicks, highlight, event):
    if event.xdata is None or event.inaxes is None or event.button != 1 or toolbar.mode:
        return
    if len(clicks) == 2:
        clicks.clear()
    clicks.append(float(event.xdata))
    if len(clicks) == 1:
        start.set(f"{clicks[0]:.9g}")
        status.set("Now select the end of the interval.")
    else:
        a, b = sorted(clicks)
        start.set(f"{a:.9g}")
        end.set(f"{b:.9g}")
        status.set("Click Confirm to save the interval and continue.")
        highlight()


def _confirm_interval(
    root, start_var, end_var, times, paired, parse_interval, paired_mask, result
):
    from tkinter import messagebox

    try:
        value = parse_interval((start_var.get(), end_var.get()))
    except (TypeError, ValueError):
        messagebox.showerror(
            "Invalid interval",
            "Enter finite start and end times, with start before end.",
            parent=root,
        )
        return
    try:
        if value[0] < times[0] or value[1] > times[-1]:
            raise ValueError("Choose times within the displayed mechanical interval.")
        if not np.any(paired_mask(paired, *value)):
            raise ValueError("There are no matched waveforms in this interval.")
    except (TypeError, ValueError) as exc:
        messagebox.showerror("Invalid interval", str(exc), parent=root)
        return
    result.append(value)
    root.destroy()


def _reset_interval(clicks, start_var, end_var, times, highlight):
    clicks.clear()
    start_var.set(f"{times[0]:.9g}")
    end_var.set(f"{times[-1]:.9g}")
    highlight()


def choose_interval_graphically(
    mechanical, paired, *, parse_interval, paired_mask, thickness_column="lt_ec_mm"
):
    """Select an interval on a Tk canvas independently of the Agg backend."""
    try:
        import tkinter as tk

        from matplotlib.backends.backend_tkagg import (
            FigureCanvasTkAgg,
            NavigationToolbar2Tk,
        )
        from matplotlib.figure import Figure

        root = tk.Tk()
    except Exception as exc:
        raise RuntimeError(
            "The graphical selector is unavailable. Install python3-tk "
            "and use a desktop session, or set record_selection.mechanical "
            "to mode 'fixed' with interval_s [start_s, end_s]. "
            "In format 1, set mechanical_selection.time_interval_s."
        ) from exc
    root.title("Select a mechanical time interval")
    figure = Figure(figsize=(12.5, 6), constrained_layout=True)
    axis = figure.add_subplot(111)
    mechanical = mechanical.sort_values("time_s")
    times = mechanical["time_s"].to_numpy(dtype=float)
    if not len(times) or not np.all(np.isfinite(times)):
        root.destroy()
        raise ValueError("The mechanical data has no valid time_s axis.")
    plot_mechanical_series(axis, times, mechanical, thickness_column)
    matched_times = paired["uw_time_s"].to_numpy(dtype=float)
    axis.plot(
        matched_times,
        np.full(len(matched_times), 0.02),
        "|",
        color="black",
        transform=axis.get_xaxis_transform(),
        markersize=5,
    )
    canvas = FigureCanvasTkAgg(figure, master=root)
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    toolbar = NavigationToolbar2Tk(canvas, root)
    toolbar.update()
    controls = tk.Frame(root)
    controls.pack(fill=tk.X)
    tk.Label(controls, text="Start [s]").pack(side=tk.LEFT)
    start_var = tk.StringVar(value=f"{times[0]:.9g}")
    tk.Entry(controls, textvariable=start_var, width=18).pack(side=tk.LEFT)
    tk.Label(controls, text="End [s]").pack(side=tk.LEFT)
    end_var = tk.StringVar(value=f"{times[-1]:.9g}")
    tk.Entry(controls, textvariable=end_var, width=18).pack(side=tk.LEFT)
    status = tk.StringVar(value="Both endpoints are included.")
    tk.Label(root, textvariable=status).pack()

    clicks, result = [], []
    highlight = partial(_highlight, axis, start_var, end_var, [])
    reset = partial(_reset_interval, clicks, start_var, end_var, times, highlight)
    on_click = partial(
        _interval_click, toolbar, start_var, end_var, status, clicks, highlight
    )
    confirm = partial(
        _confirm_interval,
        root,
        start_var,
        end_var,
        times,
        paired,
        parse_interval,
        paired_mask,
        result,
    )
    tk.Button(controls, text="Show interval", command=highlight).pack(side=tk.LEFT)
    tk.Button(controls, text="Full range", command=reset).pack(side=tk.LEFT)
    tk.Button(controls, text="Confirm", command=confirm).pack(side=tk.RIGHT)
    canvas.mpl_connect("button_press_event", on_click)
    highlight()
    root.mainloop()
    if not result:
        raise RuntimeError("Selection cancelled before processing started.")
    return result[0]
