"""Construct the spatial and temporal operators used by the FD forward.
"""

from copy import copy, deepcopy
from math import ceil
from typing import Any, Literal, Mapping, Optional

import numpy as np

from lab_uw.data_io.calibrated_source import wave_type
from lab_uw.modeling.grid import Grid1D

SpatialNormalization = Literal["legacy_peak", "sum", "l1", "l2", "integral"]
SpatialBoundaryMode = Literal["legacy_odd", "truncate"]


def _create_spatial_function(self, spatial_axis: np.ndarray, dx: float):
    """Populate the transducer weights on the supplied grid."""
    self.spatial_function = arbitrary_source_and_receiver_positioning(
        spatial_axis=spatial_axis,
        dx=dx,
        position=self.position,
        pzt_layer_width=self.pzt_layer_width,
        extension=self.extension,
        radius=self.radius,
        normalization=self.normalization,
        boundary_mode=self.boundary_mode,
    )


def _transfer_operator(operator, grid, receiving):
    """Keep transducer weights fixed relative to their rigid outer block."""
    previous = getattr(operator, "grid", None)
    grid._require_origin(previous)
    weights = np.asarray(operator.spatial_function)
    if weights.shape != previous.spatial_axis.shape or not np.isfinite(weights).all():
        raise ValueError("Invalid spatial operator")
    gap = previous.idx_dict["gouge_2" if receiving else "gouge_1"]
    if not gap.size:
        raise ValueError("Cannot locate the contact on this grid")
    outside = weights[: gap[-1] + 1] if receiving else weights[gap[0] :]
    if np.any(outside):
        raise ValueError("Operator support extends outside the rigid end block")
    result = copy(operator)
    result.grid = grid
    result.spatial_function = np.zeros(grid.total_grid_points, dtype=weights.dtype)
    size = min(weights.size, grid.total_grid_points)
    if receiving:
        result.position = grid.length_cm - (previous.length_cm - operator.position)
        result.spatial_function[-size:] = weights[-size:]
    else:
        result.spatial_function[:size] = weights[:size]
    if not 0 <= result.position <= grid.length_cm:
        raise ValueError("Transducer position outside the grid")
    return result


class Source1D:
    def __init__(
        self,
        stf_time: np.ndarray,
        stf_waveform: np.ndarray,
        position: float,
        pzt_layer_width: float,
        radius: int,
        extension: float = None,
        normalization: SpatialNormalization = "legacy_peak",
        boundary_mode: SpatialBoundaryMode = "legacy_odd",
    ):
        '''
        Initialize the 1D source.

        Args:
            stf_time (np.ndarray): Time array of the source time
            function.
            stf_waveform (np.ndarray): Source time function waveform.
            position (float): Position of the source on the spatial
            grid.
            radius (int): Radius for the spatial function (number of
            grid points).
        '''
        self.stf_time = stf_time
        self.stf_waveform = stf_waveform
        self.position = position
        self.radius = radius
        self.extension = extension
        self.pzt_layer_width = pzt_layer_width
        self.normalization = normalization
        self.boundary_mode = boundary_mode
        self.time_function = None  # Will be set after interpolation
        self.spatial_function = (
            None  # Will be set after being created on the grid
        )

    def transfer_to(self, next_grid: Grid1D) -> "Source1D":
        """Carry the prepared Tx weights and independent time samples."""
        result = _transfer_operator(self, next_grid, False)
        result.stf_time = deepcopy(self.stf_time)
        result.stf_waveform = deepcopy(self.stf_waveform)
        result.time_function = deepcopy(self.time_function)
        return result

    def interpolate_time_function(
        self, dt: float, simulation_time: np.ndarray
    ):
        '''
        Interpolate the source time function to match the simulation
        time discretization.

        Args:
            dt (float): Time step size of the simulation.
            simulation_time (np.ndarray): Simulation time array.
        '''
        stf_time = np.asarray(self.stf_time, dtype=float).reshape(-1)
        stf_waveform = np.asarray(self.stf_waveform, dtype=float).reshape(-1)
        simulation_time = np.asarray(simulation_time, dtype=float).reshape(-1)

        if stf_time.size != stf_waveform.size:
            raise ValueError("STF time and waveform must have the same length")
        if stf_time.size < 2 or np.any(np.diff(stf_time) <= 0):
            raise ValueError("STF time axis must be strictly increasing")

        # The HDF5 wavelet keeps the absolute experimental arrival time
        # for
        # provenance.  Numerically it is an effective source and must
        # start at
        # simulation time zero.
        relative_stf_time = stf_time - stf_time[0]
        self.time_function = np.interp(
            simulation_time,
            relative_stf_time,
            stf_waveform,
            left=0.0,
            right=0.0,
        )

    create_spatial_function = _create_spatial_function

    def plot_spatial_function(
        self,
        x: np.ndarray,
        spatial_function: np.ndarray,
        outfile_path: Optional[str] = None,
    ):
        '''
        Plot the synthetic spatial function.

        Args:
            x (np.ndarray): Spatial axis.
            spatial_function (np.ndarray): Spatial function values.
            outfile_path (str, optional): Path to save the plot.
        '''
        from lab_uw.visualization.models import ModelPlotter

        ModelPlotter().plot_synthetic_spatial_function(
            x=x, spatial_function=spatial_function, outfile_path=outfile_path
        )


class Receiver1D:
    def transfer_to(self, next_grid: Grid1D) -> "Receiver1D":
        """Translate the prepared Rx weights with the receiving block."""
        return _transfer_operator(self, next_grid, True)

    def __init__(
        self,
        position: float,
        pzt_layer_width: float,
        radius: int,
        extension: float = None,
        normalization: SpatialNormalization = "legacy_peak",
        boundary_mode: SpatialBoundaryMode = "legacy_odd",
    ):
        '''
        Initialize the 1D receiver.

        Args:
            position (float): Position of the receiver on the spatial
            grid.
            radius (int): Radius for the spatial function (number of
            grid points).
        '''
        self.position = position
        self.radius = radius
        self.extension = extension
        self.pzt_layer_width = pzt_layer_width
        self.normalization = normalization
        self.boundary_mode = boundary_mode
        self.spatial_function = (
            None  # Will be set after being created on the grid
        )

    create_spatial_function = _create_spatial_function


def arbitrary_source_and_receiver_positioning(
    spatial_axis: np.ndarray,
    dx: float,
    position: float,
    pzt_layer_width: float,
    extension: float = None,
    beta: float = 6.31,
    radius: int = None,
    free_surface_left: float = None,
    free_surface_right: float = None,
    normalization: SpatialNormalization = "legacy_peak",
    boundary_mode: SpatialBoundaryMode = "legacy_odd",
) -> np.ndarray:
    """
    Implementation in python of the method reported in Hicks 2002:
    Arbitrary source and receiver positioning in finite-difference
    schemes using Kaiser windowed sinc functions
    """
    from numpy import sinc, kaiser

    if free_surface_left is None:
        free_surface_left = spatial_axis[0]
    if free_surface_right is None:
        free_surface_right = spatial_axis[-1]

    free_surface_left_idx = np.searchsorted(spatial_axis, free_surface_left)
    free_surface_right_idx = np.searchsorted(spatial_axis, free_surface_right)

    if radius is None:
        radius = int(round(pzt_layer_width / (2 * dx)))
    radius = max(1, int(radius))
    if extension is None:
        extension = pzt_layer_width / 2
    extension = max(0.0, float(extension))

    window_len = 2 * radius + 1
    filter_window = kaiser(window_len, beta)
    filter_window = filter_window - filter_window[0]
    filter = np.zeros(spatial_axis.shape)

    if position >= spatial_axis[0] and position <= spatial_axis[-1]:
        pzt_start = max(position - extension / 2, spatial_axis[0])
        pzt_end = min(position + extension / 2, spatial_axis[-1])
    else:
        raise ValueError("Position ouside the spatial axis simulated")

    if extension <= dx or pzt_end <= pzt_start:
        pzt_positions = np.array([position], dtype=float)
    else:
        pzt_positions = np.arange(pzt_start, pzt_end + 0.5 * dx, dx)
    if boundary_mode not in {"legacy_odd", "truncate"}:
        raise ValueError(f"Unknown boundary_mode: {boundary_mode!r}")

    finite_spatial_function = np.zeros(spatial_axis.shape)
    for delta_position in pzt_positions:
        if boundary_mode == "truncate":
            # A clipped Hicks kernel is appropriate for an effective
            # operator
            # located on a free boundary.  The historical odd folding
            # below
            # enforces a zero at that boundary and therefore annihilates
            # an
            # exactly nodal source/receiver at x=0 or x=L.
            center_idx = int(np.rint((delta_position - spatial_axis[0]) / dx))
            full_start = center_idx - radius
            full_end = center_idx + radius + 1
            clipped_start = max(free_surface_left_idx, full_start)
            clipped_end = min(free_surface_right_idx + 1, full_end)
            if clipped_end <= clipped_start:
                continue
            local_start = clipped_start - full_start
            local_end = local_start + (clipped_end - clipped_start)
            local_x = spatial_axis[clipped_start:clipped_end]
            finite_spatial_function[clipped_start:clipped_end] += (
                np.sinc((local_x - delta_position) / dx)
                * filter_window[local_start:local_end]
            )
            continue

        filter.fill(0.0)  # start with a clean window each time
        # np.sinc expects a dimensionless argument.  Hicks' interpolator
        # is
        # expressed in grid-coordinate offsets, not in centimetres.
        raw_delta_approx = sinc((spatial_axis - delta_position) / dx)
        delta_position_idx = np.searchsorted(spatial_axis, delta_position)
        start_idx = delta_position_idx - radius
        end_idx = delta_position_idx - radius + window_len

        if (
            start_idx >= free_surface_left_idx
            and end_idx <= free_surface_right_idx
        ):
            filter[start_idx:end_idx] = filter_window

        elif start_idx < free_surface_left_idx:

            folding_len = free_surface_left_idx - start_idx
            folding_window = np.zeros(window_len - folding_len)
            folding_window[: folding_len + 1] = filter_window[
                folding_len: 2 * folding_len + 1
            ] - np.flip(filter_window[: folding_len + 1])
            folding_window[folding_len:] = filter_window[2 * folding_len:]
            filter[free_surface_left_idx:end_idx] = folding_window

        elif end_idx > free_surface_right_idx:

            folding_len = end_idx - free_surface_right_idx
            folding_window = np.zeros(window_len - folding_len)

            try:
                folding_window[: folding_len + 1] = filter_window[
                    folding_len: 2 * folding_len + 1
                ] - np.flip(filter_window[: folding_len + 1])
            except ValueError:
                continue
            folding_window[folding_len:] = filter_window[2 * folding_len:]
            filter[start_idx:free_surface_right_idx] = np.flip(folding_window)

        optimal_delta_approx = raw_delta_approx * filter
        finite_spatial_function += optimal_delta_approx
    max_abs = np.max(np.abs(finite_spatial_function))
    if max_abs == 0:  # nothing was written – probably a set‑up error
        print(f"radius= {radius}, extension= {extension}")
        raise ValueError(
            "Spatial function is identically zero; check radius/extension."
        )

    if normalization == "legacy_peak":
        finite_spatial_function /= max_abs
    elif normalization == "sum":
        denom = np.sum(finite_spatial_function)
        if abs(denom) < 1e-15:
            raise ValueError(
                "Cannot sum-normalize a zero-sum spatial function"
            )
        finite_spatial_function /= denom
    elif normalization == "l1":
        finite_spatial_function /= np.sum(np.abs(finite_spatial_function))
    elif normalization == "l2":
        finite_spatial_function /= np.linalg.norm(finite_spatial_function)
    elif normalization == "integral":
        denom = np.sum(finite_spatial_function) * dx
        if abs(denom) < 1e-15:
            raise ValueError(
                "Cannot integral-normalize a zero-integral spatial function"
            )
        finite_spatial_function /= denom
    else:
        raise ValueError(f"Unknown spatial normalization: {normalization!r}")

    return finite_spatial_function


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
    """Evaluate default support before applying overrides."""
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
    """Build source weights and interpolate the scaled STF.

    Read STF samples and their microsecond time axis from the handler.
    Position, spacing and layer width are in cm. Return the initialized
    source without writing back to the input handler.
    """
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
    """Build the receiver weights on the simulation grid.

    Position, grid spacing and PZT layer width are in cm. The returned
    handler stores the weights for sampling the propagated field.
    """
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


def validate_calibrated_operator(
    meta,
    *,
    embedding_mode,
    polarization,
    frequency_cutoff,
    boundary_condition,
    source_injection,
    receiver_quantity,
    absorbing,
    boundary_impedance,
    source_receiver_config,
    montecarlo,
):
    """Check the forward operator against the calibrated STF."""
    if embedding_mode != 'effective_surface':
        raise ValueError(
            'La sorgente calibrata richiede embedding_mode=effective_surface.'
        )
    if wave_type(polarization) != meta['wave_type']:
        raise ValueError(
            'Polarizzazione del DDS diversa dalla sorgente calibrata.'
        )
    if not np.isclose(float(frequency_cutoff), meta['frequency_max_mhz']):
        raise ValueError(
            'Cutoff del forward diverso dalla calibrazione della sorgente.'
        )
    for key, value in (
        ('boundary_condition', boundary_condition),
        ('source_injection', source_injection),
        ('receiver_quantity', receiver_quantity),
    ):
        if value not in (None, meta['operator'][key]):
            raise ValueError(
                f'Operatore {key} incompatibile con la sorgente calibrata.'
            )
    if absorbing or boundary_impedance is not None:
        raise ValueError(
            'Condizioni al contorno incompatibili con la sorgente calibrata.'
        )
    cfg = source_receiver_config or {}
    mc = montecarlo or {}
    if (
        float(cfg.get('source_amplitude', mc.get('multiplier_STF', 1.0)))
        != 1.0
    ):
        raise ValueError(
            'Il guadagno è già nella sorgente calibrata: '
            'source_amplitude deve essere 1.'
        )
    expected = {
        'source_normalization': cfg.get('spatial_normalization', 'integral'),
        'receiver_normalization': 'sum',
        'spatial_boundary_mode': 'truncate',
        'interpolation_radius_cells': meta['operator'][
            'interpolation_radius_cells'
        ],
    }
    for key, default in expected.items():
        if cfg.get(key, default) != meta['operator'][key]:
            raise ValueError(f'{key} diverso da quello della calibrazione.')
    radius = int(meta['operator']['interpolation_radius_cells'])
    for key in ('source_radius_cells', 'receiver_radius_cells'):
        if (
            int(cfg.get(key, cfg.get('interpolation_radius_cells', 4)))
            != radius
        ):
            raise ValueError(f'{key} diverso da quello della calibrazione.')
    for key in ('source_extension_cm', 'receiver_extension_cm'):
        if float(cfg.get(key, 0.0)) != 0.0:
            raise ValueError(
                f'{key} deve essere zero per la calibrazione sulle facce.'
            )
    if (
        float(cfg.get('source_position_cm', 0.0)) != 0.0
        or 'receiver_position_cm' in cfg
    ):
        raise ValueError(
            'La calibrazione usa le facce esterne: rimuovere '
            'gli override di posizione.'
        )
