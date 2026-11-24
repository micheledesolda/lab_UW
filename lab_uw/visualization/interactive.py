"""Interactive arrival-time picking."""

import os
from pathlib import Path
import pickle
from typing import List, Optional

import matplotlib
import numpy as np

from ._plotter import Plotter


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


class InteractivePlotter(Plotter):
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
                "observed_time and observed_waveform must have "
                "the same length."
            )

        picked_times: List[float] = []
        picking_mode = [False]  # mutable closure

        def onclick(event):
            if picking_mode[0] and (event.button == 1) and event.inaxes is ax:
                picking_mode[0] = False
                t = float(event.xdata)
                picked_times.append(t)
                event.inaxes.axvline(x=t, color="r", linestyle="--")
                plt.draw()

        def start_picking_callback(_event):
            picking_mode[0] = True
            print("Picking mode enabled. Left-click to pick arrival times.")

        # 1) figure
        fig, ax = plt.subplots(figsize=self.settings["figure_size"])
        plt.subplots_adjust(bottom=0.2)

        # 2) plot
        ax.plot(observed_time, observed_waveform, label="Waveform")
        ax.set_xlabel(
            'Time [$\\mu s$]', fontsize=self.settings["fontsize_labels"]
        )
        ax.set_ylabel("Amplitude", fontsize=self.settings["fontsize_labels"])
        ax.set_title(
            "Pick Arrival Times", fontsize=self.settings["fontsize_title"]
        )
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
        pick_button.on_clicked(start_picking_callback)

        # 4) connect + show
        cid = fig.canvas.mpl_connect("button_press_event", onclick)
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


def _plot_mechanical_series(axis, times, mechanical):
    """Overlay the measurements with independent, padded physical scales."""
    thickness = "rgt_lt_mm" if "rgt_lt_mm" in mechanical else "lt_ec_mm"
    series = [
        ("shear_stress_MPa", "Shear stress [MPa]", "tab:blue", "right", True),
        ("normal_stress_MPa", "Normal stress [MPa]",
         "tab:orange", "right", False),
        ("ob_disp", "Relative shear displacement [mm]",
         "tab:green", "left", True),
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
        line, = scale.plot(
            times, values, label=label, color=color,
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
            handles=lines, loc="outside lower center", ncols=len(lines),
        )


def choose_interval_graphically(
    mechanical, paired, *, parse_interval, paired_mask
):
    """Use an embedded Tk canvas, independently of the orchestration's
    Agg backend.
    """
    try:
        import tkinter as tk
        from tkinter import messagebox
        from matplotlib.backends.backend_tkagg import (
            FigureCanvasTkAgg,
            NavigationToolbar2Tk,
        )
        from matplotlib.figure import Figure

        root = tk.Tk()
    except Exception as exc:
        # Tk raises TclError when DISPLAY is absent. Do not silently
        # select all data.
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
        raise ValueError(
            "The mechanical data has no valid time_s axis."
        )
    _plot_mechanical_series(axis, times, mechanical)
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
    status = tk.StringVar(
        value="Both endpoints are included."
    )
    tk.Label(root, textvariable=status).pack()
    state = {"result": None, "clicks": [], "patch": None}

    def highlight():
        try:
            a, b = sorted((float(start_var.get()), float(end_var.get())))
        except ValueError:
            return
        if state["patch"] is not None:
            state["patch"].remove()
        state["patch"] = axis.axvspan(a, b, color="orange", alpha=0.2)
        canvas.draw_idle()

    def on_click(event):
        if (
            event.xdata is None
            or event.inaxes is None
            or event.button != 1
            or toolbar.mode
        ):
            return
        if len(state["clicks"]) == 2:
            state["clicks"] = []
        state["clicks"].append(float(event.xdata))
        if len(state["clicks"]) == 1:
            start_var.set(f"{state['clicks'][0]:.9g}")
            status.set("Now select the end of the interval.")
        else:
            a, b = sorted(state["clicks"])
            start_var.set(f"{a:.9g}")
            end_var.set(f"{b:.9g}")
            status.set("Click Confirm to save the interval and continue.")
            highlight()

    def confirm():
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
                raise ValueError(
                    "Choose times within the displayed mechanical interval."
                )
            if not np.any(paired_mask(paired, *value)):
                raise ValueError(
                    "There are no matched waveforms in this interval."
                )
        except (TypeError, ValueError) as exc:
            messagebox.showerror(
                "Invalid interval", str(exc), parent=root
            )
            return
        state["result"] = value
        root.destroy()

    def reset():
        state["clicks"] = []
        start_var.set(f"{times[0]:.9g}")
        end_var.set(f"{times[-1]:.9g}")
        highlight()

    tk.Button(controls, text="Show interval", command=highlight).pack(
        side=tk.LEFT
    )
    tk.Button(controls, text="Full range", command=reset).pack(side=tk.LEFT)
    tk.Button(controls, text="Confirm", command=confirm).pack(side=tk.RIGHT)
    canvas.mpl_connect("button_press_event", on_click)
    highlight()
    root.mainloop()
    if state["result"] is None:
        raise RuntimeError("Selection cancelled before processing started.")
    return state["result"]
