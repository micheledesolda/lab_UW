"""Propagate a prepared FD model and sample its receiver."""

from collections.abc import Sequence

import numpy as np

from lab_uw.modeling.fd1d import (
    BoundaryCondition,
    ReceiverQuantity,
    SourceInjection,
    finite_difference_1d_kelvin_voigt,
    finite_difference_1d_receiver_trace,
    sample_receiver,
)


def propagate_receiver_trace(
    *,
    num_x: int,
    dx: float,
    num_t: int,
    dt: float,
    simulation_time: np.ndarray,
    observed_time: np.ndarray,
    source_spatial_function: np.ndarray,
    source_time_function: np.ndarray,
    receiver_spatial_function: np.ndarray,
    velocity_model: np.ndarray,
    damping_model: np.ndarray,
    density_model: np.ndarray,
    boundary_condition: BoundaryCondition,
    boundary_impedance: float | Sequence[float] | None,
    source_injection: SourceInjection,
    receiver_quantity: ReceiverQuantity,
    store_wavefield: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Propagate and interpolate the unscaled receiver trace.

    Use a grid step in cm and a time step in microseconds. The optional
    wavefield has shape ``(num_t, num_x)`` and is omitted in
    receiver-only
    mode. Both modes return a trace sampled on ``observed_time``.
    """
    if store_wavefield:
        wavefield_forward = finite_difference_1d_kelvin_voigt(
            num_x=num_x,
            delta_x=dx,
            num_t=num_t,
            delta_t=dt,
            source_spatial_function=source_spatial_function,
            source_time_function=source_time_function,
            velocity_model=velocity_model,
            damping_model=damping_model,
            density_model=density_model,
            boundary_condition=boundary_condition,
            boundary_impedance=boundary_impedance,
            source_injection=source_injection,
        )

        # Sample the requested observable from the full field.
        simulated_waveform = sample_receiver(
            wavefield_forward,
            receiver_spatial_function,
            quantity=receiver_quantity,
            delta_t=dt,
            delta_x=dx,
            velocity_model=velocity_model,
            damping_model=damping_model,
            density_model=density_model,
        )
    else:
        wavefield_forward = None
        simulated_waveform = finite_difference_1d_receiver_trace(
            num_x=num_x,
            delta_x=dx,
            num_t=num_t,
            delta_t=dt,
            source_spatial_function=source_spatial_function,
            source_time_function=source_time_function,
            receiver_spatial_function=receiver_spatial_function,
            receiver_quantity=receiver_quantity,
            velocity_model=velocity_model,
            damping_model=damping_model,
            density_model=density_model,
            boundary_condition=boundary_condition,
            boundary_impedance=boundary_impedance,
            source_injection=source_injection,
        )
    synthetic_waveform = np.interp(
        observed_time, simulation_time, simulated_waveform)
    return synthetic_waveform, wavefield_forward
