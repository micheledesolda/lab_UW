"""Compose the plotter used by models and legacy callers."""

from .data import DataPlotter
from .inversion import InversionPlotter
from .models import ModelPlotter


class Plotter(DataPlotter, ModelPlotter, InversionPlotter):
    """Plot experimental data, material models and inversion results."""
