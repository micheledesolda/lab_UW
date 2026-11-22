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
            "Selezione grafica non disponibile. Installa python3-tk/usa "
            "un desktop, "
            "oppure imposta "
            "mechanical_selection['time_interval_s']=(inizio_s, fine_s)."
        ) from exc
    root.title("Intervallo meccanico da invertire")
    figure = Figure(figsize=(11, 6), constrained_layout=True)
    axis = figure.add_subplot(111)
    mechanical = mechanical.sort_values("time_s")
    times = mechanical["time_s"].to_numpy(dtype=float)
    if not len(times) or not np.all(np.isfinite(times)):
        root.destroy()
        raise ValueError(
            "Il dato meccanico non contiene un asse time_s valido."
        )
    stresses = [
        name
        for name in ("shear_stress_MPa", "normal_stress_MPa")
        if name in mechanical
    ]
    for name in stresses:
        axis.plot(times, mechanical[name], label=name, linewidth=1)
    axis.set(
        xlabel="Tempo dell'esperimento [s]",
        ylabel="Stress [MPa]",
        title=("Due click: inizio e fine. "
               "Oppure scrivi i tempi e premi Conferma."),
    )
    axis.grid(alpha=0.25)
    if stresses:
        axis.legend(loc="upper left")
    displacement = next(
        (
            name
            for name in ("lp_disp_mm", "ec_disp_mm", "disp_mm", "slip_mm")
            if name in mechanical
        ),
        None,
    )
    if displacement:
        other = axis.twinx()
        other.plot(
            times, mechanical[displacement], color="tab:green", alpha=0.6
        )
        other.set_ylabel(displacement + " [mm]")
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
    tk.Label(controls, text="Inizio [s]").pack(side=tk.LEFT)
    start_var = tk.StringVar(value=f"{times[0]:.9g}")
    tk.Entry(controls, textvariable=start_var, width=18).pack(side=tk.LEFT)
    tk.Label(controls, text="Fine [s]").pack(side=tk.LEFT)
    end_var = tk.StringVar(value=f"{times[-1]:.9g}")
    tk.Entry(controls, textvariable=end_var, width=18).pack(side=tk.LEFT)
    status = tk.StringVar(
        value="La fascia selezionata comprende entrambi gli estremi."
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
            status.set("Ora scegli la fine dell'intervallo.")
        else:
            a, b = sorted(state["clicks"])
            start_var.set(f"{a:.9g}")
            end_var.set(f"{b:.9g}")
            status.set("Premi Conferma per salvare e avviare la selezione.")
            highlight()

    def confirm():
        try:
            value = parse_interval((start_var.get(), end_var.get()))
            if value[0] < times[0] or value[1] > times[-1]:
                raise ValueError(
                    "Scegli tempi compresi nel tratto meccanico visualizzato."
                )
            if not np.any(paired_mask(paired, *value)):
                raise ValueError(
                    "Nell'intervallo non ci sono onde associate al dato "
                    "meccanico."
                )
        except (TypeError, ValueError) as exc:
            messagebox.showerror(
                "Intervallo non valido", str(exc), parent=root
            )
            return
        state["result"] = value
        root.destroy()

    def reset():
        state["clicks"] = []
        start_var.set(f"{times[0]:.9g}")
        end_var.set(f"{times[-1]:.9g}")
        highlight()

    tk.Button(controls, text="Mostra intervallo", command=highlight).pack(
        side=tk.LEFT
    )
    tk.Button(controls, text="Intero tratto", command=reset).pack(side=tk.LEFT)
    tk.Button(controls, text="Conferma", command=confirm).pack(side=tk.RIGHT)
    canvas.mpl_connect("button_press_event", on_click)
    highlight()
    root.mainloop()
    if state["result"] is None:
        raise RuntimeError("Selezione annullata: nessuna inversione avviata.")
    return state["result"]
