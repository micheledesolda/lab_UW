"""Receiver for experimental mounts and effective one-dimensional simulations."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

import numpy as np

from lab_uw.instrumentation.response import connection, port_response

from . import operators

if TYPE_CHECKING:
    from .grid import Grid1D


class Receiver:
    """Bind an optional installed transducer to its experimental role."""

    def __init__(
        self,
        transducer: dict | None = None,
        *,
        devices: tuple = (),
        position: float = 0.0,
        pzt_layer_width: float = 0.0,
        radius: int = 4,
        extension: float | None = None,
        normalization: operators.SpatialNormalization = "legacy_peak",
        boundary_mode: operators.SpatialBoundaryMode = "legacy_odd",
    ):
        self.transducer = deepcopy(transducer)
        self._devices = devices
        self.device = self.cable = None
        self.position = position
        self.radius = radius
        self.extension = extension
        self.pzt_layer_width = pzt_layer_width
        self.normalization = normalization
        self.boundary_mode = boundary_mode
        self.spatial_function = None
        self.quantity = "displacement"

    @staticmethod
    def observable(embedding: str, quantity: str | None) -> str:
        """Resolve the recorded mechanical quantity for this embedding."""
        if quantity is not None:
            return quantity
        return "velocity" if embedding == "effective_surface" else "displacement"

    def connect(self, device: str, *, cable: str | None = None) -> None:
        """Assign a catalog connection without assuming electrical parameters."""
        self.device, self.cable = connection(
            self._devices, device, cable, "acquisition_electronics"
        )

    def create_spatial_function(self, spatial_axis: np.ndarray, dx: float) -> None:
        """Sample the spatial weights on an axis in cm."""
        self.spatial_function = operators.spatial_weights(self, spatial_axis, dx)

    def transfer_to(self, next_grid: Grid1D) -> "Receiver":
        """Transfer support relative to the rigid outer block."""
        result = operators._transfer_operator(self, next_grid, True)
        return result

    def prepare(
        self,
        grid: Grid1D,
        width: float,
        embedding: str,
        config: dict,
        perturbation: dict,
    ) -> None:
        """Bind numerical support in cm without changing physical mounting data."""
        effective = embedding == "effective_surface"
        self.grid = grid
        self.pzt_layer_width = width
        self.boundary_mode = config.get(
            "spatial_boundary_mode", "truncate" if effective else "legacy_odd"
        )
        self.normalization = config.get(
            "receiver_normalization", "sum" if effective else "legacy_peak"
        )
        offset = perturbation.get("position2edge_receiver", 0.0)
        position = (
            grid.length_cm if effective else grid.length_cm - width - offset * width
        )
        self.position = float(config.get("receiver_position_cm", position))
        self.radius, self.extension = operators._spatial_support(
            role="receiver",
            config=config,
            embedding_mode=embedding,
            pzt_layer_width=width,
            dx=grid.dx,
            radius_factor=perturbation.get("radius_factor_receiver", 1.0),
            spreading_factor=perturbation.get("spreading_factor_receiver", 0.1),
        )
        self.create_spatial_function(grid.spatial_axis, grid.dx)

    def compute_response(
        self, s: np.ndarray, properties: dict, mount: dict, *, reference=None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return sensitivity (V per m/s) and impedance (N s/m) at s in 1/s."""
        return port_response(
            s, properties, mount, transmitting=False, reference=reference
        )
