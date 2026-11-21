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
