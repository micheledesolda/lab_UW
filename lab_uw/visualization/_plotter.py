"""Compose the plotter used by models and legacy callers."""

from .inversion import InversionPlotter
from .models import ModelPlotter
from .ultrasonic import UltrasonicPlotter


class Plotter(UltrasonicPlotter, ModelPlotter, InversionPlotter):
    """Plot experimental data, material models and inversion results."""
