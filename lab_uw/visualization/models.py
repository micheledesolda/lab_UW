"""Plots of material models, spatial operators and propagated fields."""

from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.patches import Rectangle

from ._style import PlotStyle


class ModelPlotter(PlotStyle):
    """Render model geometry, fields and animations."""

    def make_movie_from_simulation(
        self,
        outfile_path: str,
        x: np.ndarray,
        t: np.ndarray,
        sp_field: np.ndarray,
        sp_recorded: np.ndarray,
        sample_dimensions: Tuple[float, float],
        idx_dict: Dict[str, np.ndarray],
    ) -> None:
        """
        Create an animation of the wavefield simulation.
        """
        # Input validation unchanged...

        movie_sampling = 10  # Downsampling of the snapshot to speed up movie

        fig, (ax, ax2) = plt.subplots(
            1,
            2,
            figsize=self.settings['figure_size'],
            gridspec_kw={'width_ratios': [10, 1]},
        )
        ylim = 1.3 * np.amax(np.abs(sp_field))

        # Axis limits and labels
        ax.set_xlim([x[0], x[-1]])
        ax.set_ylim([-ylim, ylim])
        ax.set_title(
            "Ultrasonic Wavefield in DDS Experiment",
            fontsize=self.settings['fontsize_title'],
            color=self.get_color('primary'),
        )
        ax.set_xlabel(
            "Sample Length [cm]",
            fontsize=self.settings['fontsize_labels'],
            color=self.get_color('primary'),
        )
        ax.set_ylabel(
            "Relative Shear Wave Amplitude",
            fontsize=self.settings['fontsize_labels'],
            color=self.get_color('primary'),
        )
        ax.tick_params(
            axis='both',
            which='major',
            labelsize=self.settings['fontsize_ticks'],
            colors=self.get_color('shadow'),
        )
        ax.grid(alpha=0.2, color=self.get_color('shadow'))

        # Shading layers
        is_simple = len(sample_dimensions) == 1
        layers = []
        if is_simple:
            layers = [
                ('PZT Layer 1', 'pzt_1', 'accent'),
                ('PZT Layer 2', 'pzt_2', 'accent'),
                ('Steel Blocks', 'steel_block', 'misfit_light'),
            ]
        else:
            layers = [
                ('PZT Layer 1', 'pzt_1', 'accent'),
                ('PZT Layer 2', 'pzt_2', 'accent'),
                (
                    'Steel Blocks',
                    ['side_block_1', 'central_block', 'side_block_2'],
                    'misfit_light',
                ),
                (
                    'Grooves',
                    ['groove_sb1', 'groove_cb1', 'groove_cb2', 'groove_sb2'],
                    'shadow',
                ),
                ('Gouge Layer 1', 'gouge_1', 'highlight'),
                ('Gouge Layer 2', 'gouge_2', 'highlight'),
            ]

        for name, key, role in layers:
            idxs = (
                idx_dict.get(key)
                if isinstance(key, str)
                else np.concatenate(
                    [idx_dict[k] for k in key if idx_dict.get(k) is not None]
                )
            )
            if idxs is not None and len(idxs):
                ax.axvspan(
                    x[idxs[0]],
                    x[idxs[-1]],
                    color=self.get_color(role),
                    alpha=0.3,
                    label=name,
                )

        # Transmitter & Receiver patches
        p1, p2 = idx_dict['pzt_1'], idx_dict['pzt_2']
        pzt_w = x[p1[-1]] - x[p1[0]]
        pzt_h = 4 * pzt_w

        # transmitter
        x_tr = x[p1[-1]]
        ax.add_patch(
            Rectangle(
                (x_tr - pzt_w, -pzt_h / 2),
                pzt_w,
                pzt_h,
                color=self.get_color('accent'),
            )
        )
        ax.text(
            x_tr - pzt_w / 2,
            -pzt_h,
            'Transmitter',
            ha='center',
            fontsize=self.settings['fontsize_labels'],
            color=self.get_color('shadow'),
        )

        # receiver
        x_rc = x[p2[0]]
        ax.add_patch(
            Rectangle(
                (x_rc, -pzt_h / 2),
                pzt_w,
                pzt_h,
                color=self.get_color('accent'),
            )
        )
        ax.text(
            x_rc + pzt_w / 2,
            -pzt_h,
            'Receiver',
            ha='center',
            fontsize=self.settings['fontsize_labels'],
            color=self.get_color('shadow'),
        )

        # side panel for recorded signal
        ax2.set_ylim([t[0], t[-1]])
        ax2.set_xlim([-1, 1])
        ax2.set_ylabel(
            "Recorded Signal",
            fontsize=self.settings['fontsize_labels'],
            color=self.get_color('primary'),
        )
        ax2.axis('off')
        ax2.invert_yaxis()

        fig.tight_layout()

        # animation setup
        (line_wf,) = ax.plot(
            [],
            [],
            color=self.get_color('shadow'),
            lw=self.settings['line_width'],
        )
        (line_rc,) = ax2.plot(
            [],
            [],
            color=self.get_color('shadow'),
            lw=self.settings['line_width'],
        )

        sp_movie = sp_field[::movie_sampling]
        sp_rec = sp_recorded[::movie_sampling] / np.amax(np.abs(sp_recorded))
        t_rec = t[::movie_sampling]
        n_frames = len(sp_movie)

        def update(frame):
            line_wf.set_data(x, sp_movie[frame])
            line_rc.set_data(sp_rec[:frame], t_rec[:frame])
            return line_wf, line_rc

        ani = animation.FuncAnimation(
            fig, update, frames=n_frames, blit=True, interval=20
        )
        ani.save(outfile_path, fps=30, extra_args=['-vcodec', 'libx264'])
        plt.close(fig)

    def plot_velocity_model(
        self,
        x: np.ndarray,
        c: np.ndarray,
        idx_dict: Dict[str, np.ndarray],
        dx: float,
        pzt_layer_width: float,
        outfile_path: Optional[str] = None,
        quantity: str = "velocity",
    ) -> None:
        """
        Plot a velocity or Kelvin--Voigt damping profile and annotate
        the DDS
        geometry using the actual grid indices.
        """
        if x.ndim != 1 or c.ndim != 1:
            raise ValueError("x and c must be 1D numpy arrays.")
        if len(x) != len(c):
            raise ValueError("x and c must have the same length.")
        plot_labels = {
            "velocity": {
                "title": "Velocity model",
                "ylabel": r"Velocity $c(x)$ [cm/$\mu$s]",
                "curve": r"$c(x)$",
            },
            "damping": {
                "title": "Kelvin–Voigt damping model",
                "ylabel": r"Damping $\nu(x)$ [cm$^2$/$\mu$s]",
                "curve": r"$\nu(x)$",
            },
        }
        if quantity not in plot_labels:
            raise ValueError("quantity must be either 'velocity' or 'damping'")
        labels = plot_labels[quantity]

        fig, ax = plt.subplots(figsize=self.settings["figure_size"])

        ax.plot(
            x,
            c,
            label=labels["curve"],
            color=self.get_color("synthetic"),
            linewidth=2 * self.settings["line_width"],
            zorder=5,
        )

        extents = self._shade_layers(ax, x, dx, idx_dict)
        width = float(x[-1] - x[0])
        self._label_contacts(ax, extents, width)
        self._mark_sensors(ax, x, dx, pzt_layer_width, width)
        self._label_model_axes(ax, labels)
        fig.tight_layout()
        self.output_path_choice(fig=fig, outfile_path=outfile_path)

    def _label_model_axes(self, ax, labels):
        ax.set_title(
            labels["title"],
            fontsize=self.settings["fontsize_title"],
            color=self.get_color("primary"),
            pad=34,
        )
        ax.set_xlabel(
            "Position (cm)",
            fontsize=self.settings["fontsize_labels"],
            color=self.get_color("primary"),
        )
        ax.set_ylabel(
            labels["ylabel"],
            fontsize=self.settings["fontsize_labels"],
            color=self.get_color("primary"),
        )
        ax.grid(alpha=0.2, color=self.get_color("shadow"))
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.005),
            fontsize=self.settings["fontsize_ticks"],
            facecolor=self.get_color("background"),
            edgecolor=self.get_color("shadow"),
            framealpha=0.85,
        )
        ax.tick_params(
            axis="both",
            which="major",
            labelsize=self.settings["fontsize_ticks"],
            colors=self.get_color("shadow"),
        )

    def _shade_layers(self, ax, x, dx, idx_dict):
        layer_defs = [
            ("pzt_1", "synthetic"),
            ("side_block_1", "misfit_light"),
            ("groove_sb1", "shadow"),
            ("gouge_1", "highlight"),
            ("groove_cb1", "shadow"),
            ("central_block", "misfit_light"),
            ("groove_cb2", "shadow"),
            ("gouge_2", "highlight"),
            ("groove_sb2", "shadow"),
            ("side_block_2", "misfit_light"),
            ("pzt_2", "synthetic"),
        ]

        region_extents = {}
        for key, role in layer_defs:
            if key not in idx_dict or len(idx_dict[key]) == 0:
                continue

            idx = np.asarray(idx_dict[key], dtype=int)
            start = x[idx[0]] - 0.5 * dx
            end = x[idx[-1]] + 0.5 * dx
            region_extents[key] = (start, end)

            ax.axvspan(
                start,
                end,
                color=self.get_color(role),
                alpha=0.3,
                zorder=0,
            )

        axis_transform = ax.get_xaxis_transform()

        # Wide regions can carry their own labels without occupying a
        # legend.
        block_labels = {
            "side_block_1": "Side block 1",
            "central_block": "Central block",
            "side_block_2": "Side block 2",
        }
        for key, text in block_labels.items():
            if key not in region_extents:
                continue
            start, end = region_extents[key]
            ax.text(
                0.5 * (start + end),
                0.91,
                text,
                transform=axis_transform,
                ha="center",
                va="top",
                fontsize=self.settings["fontsize_ticks"],
                color=self.get_color("primary"),
                bbox={
                    "boxstyle": "round,pad=0.18",
                    "facecolor": self.get_color("background"),
                    "edgecolor": "none",
                    "alpha": 0.72,
                },
                zorder=7,
            )

        return region_extents

    @staticmethod
    def _region_center(region_extents, key: str) -> Optional[float]:
        if key not in region_extents:
            return None
        start, end = region_extents[key]
        return 0.5 * (start + end)

    def _annotate_region(
        self,
        ax,
        region_extents,
        text: str,
        key: str,
        *,
        text_x: float,
        text_y: float,
    ) -> None:
        axis_transform = ax.get_xaxis_transform()
        center = self._region_center(region_extents, key)
        if center is None:
            return
        ax.annotate(
            text,
            xy=(center, 0.13),
            xycoords=axis_transform,
            xytext=(text_x, text_y),
            textcoords=axis_transform,
            ha="center",
            va="bottom",
            fontsize=self.settings["fontsize_ticks"],
            color=self.get_color("primary"),
            arrowprops={
                "arrowstyle": "->",
                "color": self.get_color("primary"),
                "linewidth": 0.9,
                "shrinkA": 2,
                "shrinkB": 2,
            },
            zorder=8,
        )

    def _label_contacts(self, ax, region_extents, domain_width):
        axis_transform = ax.get_xaxis_transform()
        # Gouge layers and grooves are too thin for internal text.  Each
        # gouge
        # is identified separately.  The label shared by each groove
        # pair is
        # placed inside the central block, away from the gouge
        # annotation, and
        # points back to the two corresponding thin groove regions.
        central_extent = region_extents.get("central_block")
        for layer_number, gouge_key, groove_keys, direction in (
            (1, "gouge_1", ("groove_sb1", "groove_cb1"), -1.0),
            (2, "gouge_2", ("groove_cb2", "groove_sb2"), 1.0),
        ):
            gouge_center = self._region_center(region_extents, gouge_key)
            available_grooves = [
                self._region_center(region_extents, key)
                for key in groove_keys
                if self._region_center(region_extents, key) is not None
            ]
            if gouge_center is not None:
                self._annotate_region(
                    ax,
                    region_extents,
                    f"Gouge layer {layer_number}",
                    gouge_key,
                    text_x=gouge_center + direction * 0.055 * domain_width,
                    text_y=0.68,
                )
            if available_grooves:
                if central_extent is not None:
                    central_start, central_end = central_extent
                    central_width = central_end - central_start
                    groove_text_x = (
                        central_start + 0.18 * central_width
                        if layer_number == 1
                        else central_end - 0.18 * central_width
                    )
                else:
                    groove_text_x = float(np.mean(available_grooves))
                self._annotate_region(
                    ax,
                    region_extents,
                    "Grooves",
                    groove_keys[0],
                    text_x=groove_text_x,
                    text_y=0.48,
                )
                second_center = self._region_center(region_extents, groove_keys[1])
                if second_center is not None:
                    ax.annotate(
                        "",
                        xy=(second_center, 0.13),
                        xycoords=axis_transform,
                        xytext=(groove_text_x, 0.48),
                        textcoords=axis_transform,
                        arrowprops={
                            "arrowstyle": "->",
                            "color": self.get_color("primary"),
                            "linewidth": 0.9,
                            "shrinkA": 2,
                            "shrinkB": 2,
                        },
                        zorder=8,
                    )

    def _mark_sensors(self, ax, x, dx, pzt_layer_width, domain_width):
        axis_transform = ax.get_xaxis_transform()
        transmitter_pos = pzt_layer_width
        receiver_pos = x[-1] - pzt_layer_width

        # Compact transducer markers replace the former full-height
        # lines.
        marker_width = max(4.0 * float(dx), 0.012 * domain_width)
        transducer_markers = (
            (transmitter_pos, "Source", self.get_color("highlight")),
            (receiver_pos, "Receiver", self.get_color("accent")),
        )
        for position, text, color in transducer_markers:
            center = float(
                np.clip(
                    position,
                    x[0] + 0.5 * marker_width,
                    x[-1] - 0.5 * marker_width,
                )
            )
            ax.add_patch(
                Rectangle(
                    (center - 0.5 * marker_width, 0.02),
                    marker_width,
                    0.075,
                    transform=axis_transform,
                    facecolor=color,
                    edgecolor=self.get_color("primary"),
                    linewidth=0.8,
                    clip_on=False,
                    zorder=9,
                )
            )
            ax.text(
                center,
                0.11,
                text,
                transform=axis_transform,
                ha="center",
                va="bottom",
                fontsize=self.settings["fontsize_ticks"],
                color=self.get_color("primary"),
                zorder=9,
            )

    def plot_synthetic_spatial_function(
        self,
        x: np.ndarray,
        spatial_function: np.ndarray,
        outfile_path: Optional[str] = None,
    ) -> None:
        """
        Plot the synthetic spatial function.

        Args:
            x (np.ndarray): Spatial axis.
            spatial_function (np.ndarray): The synthetic spatial
            function values.
            outfile_path (str, optional): Path to save the plot.

        Raises:
            ValueError: If x and spatial_function are not 1D arrays of
            the same length.
        """
        if x.ndim != 1 or spatial_function.ndim != 1:
            raise ValueError("x and spatial_function must be 1D numpy arrays.")
        if len(x) != len(spatial_function):
            raise ValueError(
                "x and spatial_function must have the same length."
            )

        fig, ax = plt.subplots(figsize=self.settings['figure_size'])

        # Plot using the 'synthetic' role color
        ax.plot(
            x,
            spatial_function,
            color=self.get_color('synthetic'),
            linewidth=self.settings['line_width'],
        )

        ax.set_title(
            "Synthetic Spatial Function",
            fontsize=self.settings['fontsize_title'],
            color=self.get_color('primary'),
        )
        ax.set_xlabel(
            "Position (cm)",
            fontsize=self.settings['fontsize_labels'],
            color=self.get_color('primary'),
        )
        ax.set_ylabel(
            "Amplitude",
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

        fig.tight_layout()
        self.output_path_choice(fig=fig, outfile_path=outfile_path)

    def plot_velocity_and_stresses(
        self,
        x_values: np.ndarray,
        velocities: np.ndarray,
        normal_stress: np.ndarray,
        shear_stress: np.ndarray,
        x_label: str,
        velocity_label: str,
        stress_labels: Tuple[str, str],
        title: str,
        outfile_path: Optional[str] = None,
    ) -> None:
        """
        Plot estimated velocities and two stresses vs a common x-axis
        variable.
        """
        fig, ax = plt.subplots(figsize=self.settings['figure_size'])

        # -- Velocities on left y-axis --
        ax.set_xlabel(
            x_label,
            fontsize=self.settings['fontsize_labels'],
            color=self.get_color('primary'),
        )
        ax.set_ylabel(
            velocity_label,
            fontsize=self.settings['fontsize_labels'],
            color=self.get_color('observed'),
        )
        ax.plot(
            x_values,
            velocities,
            color=self.get_color('observed'),
            label=velocity_label,
            linewidth=self.settings['line_width'],
        )
        ax.tick_params(
            axis='x',
            labelsize=self.settings['fontsize_ticks'],
            colors=self.get_color('shadow'),
        )
        ax.tick_params(
            axis='y',
            labelsize=self.settings['fontsize_ticks'],
            colors=self.get_color('observed'),
        )

        # -- Normal stress on second y-axis --
        ax2 = ax.twinx()
        ax2.set_ylabel(
            stress_labels[0],
            fontsize=self.settings['fontsize_labels'],
            color=self.get_color('accent'),
        )
        ax2.plot(
            x_values,
            normal_stress,
            color=self.get_color('accent'),
            linestyle='--',
            label=stress_labels[0],
            linewidth=self.settings['line_width'],
        )
        ax2.tick_params(
            axis='y',
            labelsize=self.settings['fontsize_ticks'],
            colors=self.get_color('accent'),
        )

        # -- Shear stress on third y-axis --
        ax2.spines['right'].set_position(('axes', 1.0))
        ax3 = ax.twinx()
        ax3.spines['right'].set_position(('axes', 1.15))
        ax3.set_ylabel(
            stress_labels[1],
            fontsize=self.settings['fontsize_labels'],
            color=self.get_color('synthetic'),
        )
        ax3.plot(
            x_values,
            shear_stress,
            color=self.get_color('synthetic'),
            label=stress_labels[1],
            linewidth=self.settings['line_width'],
        )
        ax3.tick_params(
            axis='y',
            labelsize=self.settings['fontsize_ticks'],
            colors=self.get_color('synthetic'),
        )

        # -- Legend combining all --
        lines, labels = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        lines3, labels3 = ax3.get_legend_handles_labels()
        ax.legend(
            lines + lines2 + lines3,
            labels + labels2 + labels3,
            loc='upper left',
            fontsize=self.settings['fontsize_ticks'],
            facecolor=self.get_color('background'),
            edgecolor=self.get_color('shadow'),
        )

        # -- Title, grid, and layout --
        ax.set_title(
            title,
            fontsize=self.settings['fontsize_title'],
            color=self.get_color('primary'),
        )
        ax.grid(alpha=0.3, color=self.get_color('shadow'))

        fig.tight_layout()
        self.output_path_choice(fig=fig, outfile_path=outfile_path)

    def plot_density(
        self,
        x_cm: np.ndarray,
        density: np.ndarray,
        indices: Dict[str, np.ndarray],
        output_path: str,
    ) -> None:
        """Render density with both gouge interiors highlighted."""
        fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
        x = np.asarray(x_cm) * 10.0
        ax.plot(x, density, color="tab:purple", lw=1.5)
        for key in ("gouge_1", "gouge_2"):
            ii = indices[key]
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
