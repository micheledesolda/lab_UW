"""Construct the spatial and temporal operators used by the FD forward."""

from math import ceil
from typing import Any, Mapping

import numpy as np

from lab_uw.simulation_setup import (
    Receiver1D,
    Source1D,
    SpatialBoundaryMode,
    SpatialNormalization,
)


def _spatial_support(
    *,
    role: str,
    config: Mapping[str, Any],
    embedding_mode: str,
    pzt_layer_width: float,
    dx: float,
    radius_factor: float,
    spreading_factor: float,
) -> tuple[int, float]:
    """Resolve radius and extension, evaluating defaults before overrides."""
    default_radius = (
        4 if embedding_mode == "effective_surface"
        else ceil(radius_factor * (pzt_layer_width / 2) / dx)
    )
    radius = int(config.get(
        f"{role}_radius_cells",
        config.get("interpolation_radius_cells", default_radius),
    ))
    extension = float(config.get(
        f"{role}_extension_cm",
        0.0 if embedding_mode == "effective_surface"
        else spreading_factor * pzt_layer_width,
    ))
    return radius, extension


def build_source(
    *,
    stf_handler,
    source_amplitude: float,
    simulation_time: np.ndarray,
    dt: float,
    spatial_axis: np.ndarray,
    dx: float,
    position: float,
    pzt_layer_width: float,
    embedding_mode: str,
    config: Mapping[str, Any],
    radius_factor: float,
    spreading_factor: float,
    normalization: SpatialNormalization,
    boundary_mode: SpatialBoundaryMode,
) -> Source1D:
    """Initialize the source on the simulation clock and spatial grid."""
    radius, extension = _spatial_support(
        role="source",
        config=config,
        embedding_mode=embedding_mode,
        pzt_layer_width=pzt_layer_width,
        dx=dx,
        radius_factor=radius_factor,
        spreading_factor=spreading_factor,
    )
    source = Source1D(
        stf_time=stf_handler.metadata["time_ax_waveform"],
        stf_waveform=stf_handler.waveform_data * source_amplitude,
        position=position,
        radius=radius,
        extension=extension,
        pzt_layer_width=pzt_layer_width,
        normalization=normalization,
        boundary_mode=boundary_mode,
    )
    source.interpolate_time_function(dt=dt, simulation_time=simulation_time)
    source.create_spatial_function(spatial_axis=spatial_axis, dx=dx)
    return source


def build_receiver(
    *,
    spatial_axis: np.ndarray,
    dx: float,
    position: float,
    pzt_layer_width: float,
    embedding_mode: str,
    config: Mapping[str, Any],
    radius_factor: float,
    spreading_factor: float,
    normalization: SpatialNormalization,
    boundary_mode: SpatialBoundaryMode,
) -> Receiver1D:
    """Initialize the receiver on the spatial grid."""
    radius, extension = _spatial_support(
        role="receiver",
        config=config,
        embedding_mode=embedding_mode,
        pzt_layer_width=pzt_layer_width,
        dx=dx,
        radius_factor=radius_factor,
        spreading_factor=spreading_factor,
    )
    receiver = Receiver1D(
        position=position,
        radius=radius,
        extension=extension,
        pzt_layer_width=pzt_layer_width,
        normalization=normalization,
        boundary_mode=boundary_mode,
    )
    receiver.create_spatial_function(spatial_axis=spatial_axis, dx=dx)
    return receiver
