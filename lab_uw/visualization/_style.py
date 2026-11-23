"""Settings, colors and export shared by the plotters."""

import gc
from pathlib import Path
from typing import Dict, Optional, Union

import cycler
import matplotlib.pyplot as plt


DDS_MODE_LABELS = {
    "kelvin_voigt_fixed_density": "Kelvin–Voigt, densità fissata",
    "elastic": "Elastico, damping nullo",
    "kelvin_voigt_variable_density": "Kelvin–Voigt, densità variabile",
}



class PlotStyle:
    """Apply the common settings and manage figure output."""

    # Define default settings for plots
    FONT_TYPE = "DejaVu Sans"
    FONT_SIZE = 32
    FIGURE_SIZE = (16, 9)
    FORMAT = ".png"

    PALETTE = {
        'ink': '#202124',
        'white': '#ffffff',
        # BLU shades
        'blu1': '#203a7a',
        'blu2': '#2d4e9e',
        'blu3': '#617fbe',
        'blu4': '#89a5d6',
        'blu5': '#b3c4e5',
        'blu6': '#cad4ec',
        # GRIGIO shades
        'gray1': '#58595b',
        'gray2': '#76777a',
        'gray3': '#9ea0a2',
        'gray4': '#b5b6b8',
        'gray5': '#d5d6d7',
        'gray6': '#ebebec',
        # VERDE shades
        'green1': '#134239',
        'green2': '#479482',
        'green3': '#6fa599',
        # GIALLO shades
        'yellow1': '#f2cb59',
        'yellow2': '#f5d781',
        'yellow3': '#f8e2a7',
        # ROSSO shades
        'red1': '#d9795c',
        'red2': '#d04837',
        'red3': '#d9795c',
        # MARRONE shades
        'brown1': '#bf9d8f',
        'brown2': '#d5dbd2',
        'brown3': '#f2cf9f',
    }

    SEMANTIC = {
        'primary': 'ink',  #
        'background': 'white',  # very light grey
        'axes_face': 'white',
        'observed': 'blu2',  # darkest blue for data
        'synthetic': 'red2',  # bright red
        'highlight': 'yellow1',  # for emphasis
        'misfit_light': 'blu1',  # pale blue span
        'misfit_dark': 'blu6',  # contrasting span
        'accent': 'green2',  # for PZT blocks, etc.
        'shadow': 'gray3',  # grid & minor elements
    }

    DEFAULT_SETTINGS = {
        'fontsize_title': FONT_SIZE,
        'fontsize_subplot_title': 28,
        'fontsize_labels': 28,
        'fontsize_ticks': 22,
        'fontsize_legend': 20,
        'line_width': 1.8,
        'figure_size': FIGURE_SIZE,
        'format': FORMAT,
    }

    def __init__(self, settings: Optional[Dict] = None):
        if settings is None:
            self.settings = self.DEFAULT_SETTINGS.copy()
        else:
            self.settings = {**self.DEFAULT_SETTINGS, **settings}

        cycle = [
            self.get_color('observed'),
            self.get_color('synthetic'),
            self.get_color('highlight'),
            self.get_color('accent'),
        ]
        plt.rcParams['axes.prop_cycle'] = cycler.cycler('color', cycle)

        # 2) set background & grid colors
        plt.rcParams['figure.facecolor'] = self.get_color('background')
        plt.rcParams['axes.facecolor'] = self.get_color('axes_face')
        plt.rcParams['grid.color'] = self.get_color('shadow')

    def get_color(self, role: str) -> str:
        """
        Return the hex code for a semantic color role.
        """
        key = self.SEMANTIC.get(role)
        if key is None:
            raise KeyError(f"Unknown semantic role '{role}'")
        return self.PALETTE[key]

    def output_path_choice(
        self,
        fig: plt.Figure,
        outfile_path: Optional[Union[str, Path]] = None,
        format: Optional[str] = None,
    ) -> None:
        """
        Save or display the figure based on the provided outfile_path.
        """
        if format is None:
            format = self.settings['format']

        if outfile_path:
            outfile_path = Path(outfile_path)
            format = '.' + str(format).lstrip('.')
            if outfile_path.suffix != format:
                known_formats = {
                    '.png',
                    '.pdf',
                    '.svg',
                    '.jpg',
                    '.jpeg',
                    '.tif',
                    '.tiff',
                    '.eps',
                    '.webp',
                }
                outfile_path = (
                    outfile_path.with_suffix(format)
                    if outfile_path.suffix.lower() in known_formats
                    else Path(str(outfile_path) + format)
                )
            outfile_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                fig.savefig(
                    outfile_path,
                    dpi=self.settings.get('dpi', 300),
                    bbox_inches='tight',
                )
                for extra_format in self.settings.get(
                    'additional_formats', ()
                ):
                    extra_suffix = '.' + str(extra_format).lstrip('.')
                    if extra_suffix != outfile_path.suffix:
                        extra_dpi = (
                            self.settings.get(
                                'pdf_raster_dpi', self.settings.get('dpi', 300)
                            )
                            if extra_suffix == '.pdf'
                            else self.settings.get('dpi', 300)
                        )
                        fig.savefig(
                            outfile_path.with_suffix(extra_suffix),
                            dpi=extra_dpi,
                            bbox_inches='tight',
                        )
            finally:
                fig.clear()
                plt.close(fig)
                gc.collect()
        else:
            plt.show()
