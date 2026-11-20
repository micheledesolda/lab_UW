# lab_uw/forward_modeling.py
import pathlib
import sys
from math import floor
from typing import Any, Dict, NamedTuple, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from numpy import linalg as LA
from scipy.sparse import csr_matrix
from scipy.signal.windows import tukey

from lab_uw.inversion import instrument_response, medium_properties
from lab_uw.inversion.objective import (
    _compare_forward_trace,
    _compute_waveform_misfit,
    _waveform_interval_indices,
    relative_waveform_objective,
    fit_trace_scale,
    fit_spectral_amplitude_scale,
    compute_log_spectral_amplitude_misfit,
    compute_combined_initial_model_misfit,
)

from lab_uw.simulation_setup import (
    Grid1D,
    VelocityModel1D_DDS,
    VelocityModel1D_SingleBlock,
    Source1D,
    Receiver1D,
    SimulationTime,
)
from lab_uw.plotting import Plotter
try:
    from lab_uw.data_io.data_io import UltrasonicDataHandler
except ModuleNotFoundError as exc:
    # The update archive can be exercised by the self-contained analytic
    # synthetic validator before it is overlaid on the complete project.  The
    # production project always supplies this class; forward modeling itself
    # only requires an object exposing ``waveform_data`` and ``metadata``.
    if exc.name not in {"lab_uw.data_io", "lab_uw.data_io.data_io"}:
        raise

    class UltrasonicDataHandler:  # pragma: no cover - overlay-only fallback
        pass
from lab_uw.fd1d import (
    discrete_model_gradient_1d_kelvin_voigt,
    finite_difference_1d_kelvin_voigt,
    finite_difference_1d_receiver_trace,
    interpolation_adjoint,
    receiver_adjoint,
    sample_receiver,
)
from lab_uw.inversion_windows import sample_interval_mask
from lab_uw.modeling import geometry, operators
from lab_uw.modeling.forward import propagate_receiver_trace
from lab_uw.modeling.legacy_adjoint import (
    compute_halfgrid_coefficients as compute_halfgrid_coefficients,
    apply_halfgrid_operator as apply_halfgrid_operator,
    residual_to_simulation_time as residual_to_simulation_time,
    build_adjoint_data_gradient as build_adjoint_data_gradient,
    discrete_adjoint_1D_kelvin_voigt as discrete_adjoint_1D_kelvin_voigt,
    compute_forward_halfgrid_terms as compute_forward_halfgrid_terms,
    compute_adjoint_halfgrid_terms as compute_adjoint_halfgrid_terms,
    halfgrid_to_nodal_gradient as halfgrid_to_nodal_gradient,
    compute_discrete_gradients_velocity_damping
    as compute_discrete_gradients_velocity_damping,
)
from lab_uw.spectral_diagnostics import (
    compare_spectral_shapes,
    plot_spectral_comparison,
)

from lab_uw.visualization import inversion as inversion_plots

# Preserve imports from the original module.
_filename_decimal = inversion_plots._filename_decimal
_local_inversion_plot_paths = inversion_plots._local_inversion_plot_paths
_plot_local_misfit_history = inversion_plots._plot_local_misfit_history
shrink_grid_if_gouge_shrinks = geometry.shrink_grid_if_gouge_shrinks
select_cross_talk_candidate = medium_properties.select_cross_talk_candidate


class _FDPreparation(NamedTuple):
    """Hold the references and values acquired during FD preparation.

    Handlers and arrays are shared. Grid dimensions and spacing are read
    before building the time axis. Time dimensions, spacing, and the
    time array reference are read before building the material. Gouge
    values and material array references are read before building the
    source and receiver. Keep those reads if a later builder replaces an
    attribute. The tuple is immutable, and its handlers and arrays
    remain mutable.
    """

    grid_handler: Grid1D
    sim_time_handler: SimulationTime
    velocity_model_handler: VelocityModel1D_DDS | VelocityModel1D_SingleBlock
    source_handler: Source1D
    receiver_handler: Receiver1D
    num_x: int
    num_t: int
    dx: float
    dt: float
    simulation_time: np.ndarray
    velocity_model: np.ndarray
    damping_model: np.ndarray
    density_model: np.ndarray
    gouge_velocity_1: float
    gouge_velocity_2: float
    gouge_damping_1: float


class UltrasonicModeler:
    """
    Class for simulating ultrasonic wave propagation under different 1D geometries:
     - "dds": double-direct-shear geometry (two gouge layers)
     - "block": single-block geometry
    """

    def __init__(self, plotter: Optional["Plotter"] = None):
        """
        Initialize the UltrasonicModeler.

        Args:
            plotter (Plotter, optional): For plotting results.
        """
        self.plotter = plotter or Plotter()

    def forward_simulation(
        self,
        geometry_type: str,
        observed_time: np.ndarray,
        observed_waveform: np.ndarray,
        stf_handler: UltrasonicDataHandler,
        frequency_cutoff: float,
        minimum_velocity: float,
        maximum_velocity: float,
        assembly_dict: Dict[str, Any],
        misfit_interval: np.ndarray,
        absorbing: bool = False,
        maximum_damping: float = None,
        montecarlo: Optional[Dict[str, Any]] = None,
        source_receiver_config: Optional[Dict[str, Any]] = None,
        embedding_mode: str = "legacy_stack",
        boundary_condition: Optional[str] = None,
        boundary_impedance: Optional[float | Sequence[float]] = None,
        source_injection: Optional[str] = None,
        receiver_quantity: Optional[str] = None,
        points_per_wavelength: Optional[int] = None,
        store_wavefield: bool = True,
        normalize_waveform: bool = True,
        normalization_interval: Optional[np.ndarray] = None,
        enable_plotting: bool = False,
        make_movie: bool = False,
        plot_output_path: Optional[str] = None,
        movie_output_path: Optional[str] = "simulation_movie.mp4",
        plot_name_prefix: str = "",
        spectral_gamma: float = 1.0,
        objective_taper_fraction: float = 0.0,
        teeth_bank_options: Optional[Dict[str, Any]] = None,
        teeth_continuous_options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[
        np.ndarray,  # synthetic_waveform
        Optional[np.ndarray],  # wavefield_forward; None in receiver-only mode
        # velocity_model_handler
        Union[VelocityModel1D_DDS, VelocityModel1D_SingleBlock],
        SimulationTime,
        Grid1D,
        Source1D,
        Receiver1D
    ]:
        """Simulate the receiver trace and publish the forward results.

        The geometry is double-direct shear (DDS) or single block.
        Times are in microseconds, velocity bounds in cm/µs and the
        cutoff in MHz. The return tuple includes the trace on the
        observed axis, the optional field and the five model handlers.

        Legacy stack includes explicit PLA and PZT layers. Effective
        surface uses only the DDS mechanical assembly, with source and
        receiver operators on the external steel faces. Legacy defaults
        use fixed external nodes, displacement sampling and discrete
        displacement increments. Reference-block validation passes
        those conventions explicitly.

        Receiver-only mode samples during propagation and omits the
        full ``(num_t, num_x)`` field. Movies and local operations that
        require the field must use ``store_wavefield=True``.
        """

        # STEEL_REFERENCE_AMPLITUDE_V1
        from lab_uw.source_amplitude import bind_forward
        if bind_forward(self, locals()):
            normalize_waveform = False

        if (
            teeth_bank_options is not None
            and teeth_continuous_options is not None
        ):
            raise ValueError(
                "Choose bank or continuous teeth options, not both"
            )
        if teeth_continuous_options is not None:
            from lab_uw.teeth_continuous import forward_with_continuous
            return forward_with_continuous(self, locals())
        self.teeth_continuous_options = None
        self.teeth_continuous_metadata = None
        if teeth_bank_options is not None:
            from lab_uw.teeth_bank_search import forward_with_bank
            return forward_with_bank(self, locals())
        self.teeth_bank_options = None

        # Explicitly assign each argument to `self`
        self.geometry_type = geometry_type
        self.observed_time = observed_time
        self.observed_waveform = observed_waveform
        self.stf_handler = stf_handler
        self.frequency_cutoff = frequency_cutoff
        self.minimum_velocity = minimum_velocity
        self.maximum_velocity = maximum_velocity
        self.assembly_dict = assembly_dict
        self.misfit_interval = misfit_interval
        self.absorbing = absorbing
        self.maximum_damping = maximum_damping
        self.montecarlo = montecarlo
        self.source_receiver_config = source_receiver_config
        if embedding_mode not in {"legacy_stack", "effective_surface"}:
            raise ValueError(
                "embedding_mode must be 'legacy_stack' or 'effective_surface'"
            )
        if (
            embedding_mode == "effective_surface"
            and geometry_type.lower() != "dds"
        ):
            raise ValueError(
                "effective_surface is currently defined only for DDS geometry"
            )
        self.embedding_mode = embedding_mode
        if boundary_condition is None:
            if embedding_mode == "effective_surface":
                boundary_condition = "free"
            else:
                boundary_condition = (
                    "absorbing" if absorbing else "legacy_fixed"
                )
        if source_injection is None:
            source_injection = (
                "body_force" if embedding_mode == "effective_surface"
                else "legacy_increment"
            )
        if receiver_quantity is None:
            receiver_quantity = (
                "velocity" if embedding_mode == "effective_surface"
                else "displacement"
            )
        if points_per_wavelength is None:
            points_per_wavelength = (
                40 if embedding_mode == "effective_surface" else 5
            )
        self.boundary_condition = boundary_condition
        self.boundary_impedance = boundary_impedance
        self.source_injection = source_injection
        self.receiver_quantity = receiver_quantity
        self.points_per_wavelength = int(points_per_wavelength)
        self.store_wavefield = bool(store_wavefield)
        self.normalize_waveform = normalize_waveform
        self.normalization_interval = normalization_interval
        self.enable_plotting = enable_plotting
        self.make_movie = make_movie
        self.plot_output_path = plot_output_path
        self.movie_output_path = movie_output_path
        if make_movie and not self.store_wavefield:
            raise ValueError("make_movie requires store_wavefield=True")

        prepared = self._prepare_fd_problem(
            observed_time=observed_time,
            stf_handler=stf_handler,
            frequency_cutoff=frequency_cutoff,
            minimum_velocity=minimum_velocity,
            maximum_velocity=maximum_velocity,
            assembly_dict=assembly_dict,
            maximum_damping=maximum_damping,
            montecarlo=montecarlo,
            source_receiver_config=source_receiver_config,
            embedding_mode=embedding_mode,
            source_injection=source_injection,
        )
        synthetic_waveform, wavefield_forward = propagate_receiver_trace(
            num_x=prepared.num_x,
            dx=prepared.dx,
            num_t=prepared.num_t,
            dt=prepared.dt,
            simulation_time=prepared.simulation_time,
            observed_time=observed_time,
            source_spatial_function=prepared.source_handler.spatial_function,
            source_time_function=prepared.source_handler.time_function,
            receiver_spatial_function=prepared.receiver_handler.spatial_function,
            velocity_model=prepared.velocity_model,
            damping_model=prepared.damping_model,
            density_model=prepared.density_model,
            boundary_condition=self.boundary_condition,
            boundary_impedance=self.boundary_impedance,
            source_injection=self.source_injection,
            receiver_quantity=self.receiver_quantity,
            store_wavefield=self.store_wavefield,
        )

        compared = _compare_forward_trace(
            synthetic_waveform,
            observed_waveform,
            misfit_interval,
            normalize_waveform=normalize_waveform,
            normalization_interval=normalization_interval,
            spectral_gamma=spectral_gamma,
            objective_taper_fraction=objective_taper_fraction,
            get_fit_trace_scale=lambda: fit_trace_scale,
            get_waveform_objective=lambda: relative_waveform_objective,
        )
        self.synthetic_waveform = compared.synthetic_waveform
        self.raw_synthetic_waveform = compared.raw_synthetic_waveform
        self.trace_scale = float(compared.scale)
        self.objective_components = compared.objective
        self.spectral_gamma = float(spectral_gamma)
        self.objective_taper_fraction = float(objective_taper_fraction)
        self.wavefield_forward = wavefield_forward
        self.velocity_model_handler = prepared.velocity_model_handler
        self.sim_time_handler = prepared.sim_time_handler
        self.grid_handler = prepared.grid_handler
        self.source_handler = prepared.source_handler
        self.receiver_handler = prepared.receiver_handler
        self.misfit = compared.misfit

        if enable_plotting:
            plot_output_path = inversion_plots._forward_plot_output_path(
                geometry_type=self.geometry_type,
                assembly_dict=assembly_dict,
                gouge_velocity_1=prepared.gouge_velocity_1,
                gouge_velocity_2=prepared.gouge_velocity_2,
                gouge_damping_1=prepared.gouge_damping_1,
                misfit=compared.misfit,
                plot_output_path=plot_output_path,
                plot_name_prefix=plot_name_prefix,
            )
            self.plotter.plot_simulation_waveform(
                t=observed_time,
                sp_simulated=compared.synthetic_waveform,
                sp_recorded=observed_waveform,
                misfit_interval=misfit_interval,
                outfile_path=plot_output_path,
            )

            model_output_name = plot_output_path.name + "_velocity_model"
            model_output_path = plot_output_path.parent / model_output_name
            # self.velocity_model_handler.plot(model=self.velocity_model_handler.velocity_array, outfile_path=model_output_path)

            # model_output_name = plot_output_path.name + "_damping_model"
            # model_output_path = plot_output_path.parent / model_output_name
            # self.velocity_model_handler.plot(model=self.velocity_model_handler.damping_array, outfile_path=model_output_path)

        # if make_movie:
        #     self.plotter.make_movie_from_simulation(
        #         outfile_path=movie_output_path,
        #         x=prepared.grid_handler.spatial_axis,
        #         t=prepared.simulation_time,
        #         sp_field=wavefield_forward,
        #         sp_recorded=simulated_waveform,
        #         sample_dimensions=self.sample_dimensions,
        #         idx_dict=idx_dict,
        #     )

        return (
            compared.synthetic_waveform,
            wavefield_forward,
            prepared.velocity_model_handler,
            prepared.sim_time_handler,
            prepared.grid_handler,
            prepared.source_handler,
            prepared.receiver_handler,
        )

    def _prepare_fd_problem(
        self,
        *,
        observed_time,
        stf_handler,
        frequency_cutoff,
        minimum_velocity,
        maximum_velocity,
        assembly_dict,
        maximum_damping,
        montecarlo,
        source_receiver_config,
        embedding_mode,
        source_injection,
    ) -> _FDPreparation:
        """Build the grid, time axis, material and transducer operators.

        Lengths are in cm and times in microseconds. Assembly fields and
        transducer positions are written to the modeler as preparation
        progresses. The returned handlers and arrays are shared.
        """
        # Resolve the transducer perturbations and source multiplier.
        if montecarlo:
            spreading_factor_transmitter = montecarlo.get(
                "spreading_factor_transmitter", 0.1)
            spreading_factor_receiver = montecarlo.get(
                "spreading_factor_receiver", 0.1)
            position2edge_transmitter = montecarlo.get(
                "position2edge_transmitter", 0.0)
            position2edge_receiver = montecarlo.get(
                "position2edge_receiver", 0.0
            )
            radius_factor_transmitter = montecarlo.get(
                "radius_factor_transmitter", 1.0)
            radius_factor_receiver = montecarlo.get(
                "radius_factor_receiver", 1.0
            )
            multiplier_STF = montecarlo.get("multiplier_STF", 1.0)

        else:
            spreading_factor_transmitter = 0.1
            spreading_factor_receiver = 0.1
            position2edge_transmitter = 0.  # -0.5
            position2edge_receiver = 0.  # -0.5
            radius_factor_transmitter = 1
            radius_factor_receiver = 1
            multiplier_STF = 1

        source_receiver_config = (
            {} if source_receiver_config is None
            else dict(source_receiver_config)
        )
        if embedding_mode == "effective_surface":
            default_source_normalization = (
                "integral" if source_injection == "body_force" else "sum"
            )
            default_receiver_normalization = "sum"
            default_boundary_mode = "truncate"
        else:
            default_source_normalization = "legacy_peak"
            default_receiver_normalization = "legacy_peak"
            default_boundary_mode = "legacy_odd"
        legacy_spatial_normalization = source_receiver_config.get(
            "spatial_normalization", default_source_normalization
        )
        source_normalization = source_receiver_config.get(
            "source_normalization", legacy_spatial_normalization
        )
        receiver_normalization = source_receiver_config.get(
            "receiver_normalization", default_receiver_normalization
        )
        spatial_boundary_mode = source_receiver_config.get(
            "spatial_boundary_mode", default_boundary_mode
        )
        source_amplitude = float(source_receiver_config.get(
            "source_amplitude", multiplier_STF))

        # Bind the assembly fields needed by the builders.
        self.wave_type = assembly_dict["wave_type"]
        self.sample_dimensions = assembly_dict["sample_dimensions"]
        self.transmitter_position = assembly_dict.get("transmitter_position", 0.0)
        self.receiver_position = assembly_dict.get("receiver_position", 0.0)

        # For either "dds" or "block", we retrieve pzt and pla widths:
        if self.geometry_type.lower() == "dds":
            # Double-Direct-Shear geometry
            side1_params = assembly_dict["side1_params"]
            side2_params = assembly_dict["side2_params"]
            central_params = assembly_dict["central_params"]
            if self.embedding_mode == "effective_surface":
                pzt_layer_width = 0.0
                pla_layer_width = 0.0
            else:
                pzt_layer_width = side1_params["pzt_layer_width"]
                pla_layer_width = side1_params["pla_layer_width"]

        elif self.geometry_type.lower() == "block":
            # Single-block geometry
            side2_params = None
            pzt_layer_width = assembly_dict["pzt_layer_width"]
            pla_layer_width = assembly_dict["pla_layer_width"]
            maximum_damping = 0.

        else:
            raise ValueError(f"Unknown geometry_type: {self.geometry_type}.")

        # Include explicit transducer layers in the legacy grid.
        total_length = float(np.sum(self.sample_dimensions))
        if self.embedding_mode == "legacy_stack":
            total_length += 2 * pla_layer_width + 2 * pzt_layer_width
        grid_handler = Grid1D(
            cmin=minimum_velocity,
            fmax=frequency_cutoff,
            grid_len=total_length,
            ppt=self.points_per_wavelength
        )
        spatial_axis = grid_handler.spatial_axis
        dx = grid_handler.dx
        num_x = grid_handler.total_grid_points

        # Select the time step from the grid and material bounds.
        sim_time_handler = SimulationTime(
            observed_time=observed_time,
            dx=dx,
            max_velocity=maximum_velocity,
            max_alpha=maximum_damping
        )
        simulation_time = sim_time_handler.simulation_time
        dt = sim_time_handler.dt
        num_t = sim_time_handler.num_t

        material = geometry.build_material_model(
            geometry_type=self.geometry_type,
            embedding_mode=self.embedding_mode,
            assembly_dict=assembly_dict,
            wave_type=self.wave_type,
            spatial_axis=spatial_axis,
            sample_dimensions=self.sample_dimensions,
            transmitter_position=self.transmitter_position,
            receiver_position=self.receiver_position,
            pzt_layer_width=pzt_layer_width,
            pla_layer_width=pla_layer_width,
            side2_params=side2_params,
        )
        velocity_model_handler = material.handler
        gouge_velocity_1, gouge_velocity_2 = material.gouge_velocity
        gouge_damping_1, _ = material.gouge_damping

        velocity_model = velocity_model_handler.velocity_array
        damping_model = velocity_model_handler.damping_array
        density_model = velocity_model_handler.density_array

        # Resolve the source position before constructing its operator.
        if self.embedding_mode == "effective_surface":
            default_source_position = 0.0
        else:
            default_source_position = (
                pzt_layer_width
                + position2edge_transmitter * pzt_layer_width
                + pla_layer_width
            )
        self.transmitter_position_relative = float(
            source_receiver_config.get(
                "source_position_cm", default_source_position)
        )
        source_handler = operators.build_source(
            stf_handler=stf_handler,
            source_amplitude=source_amplitude,
            simulation_time=simulation_time,
            dt=dt,
            spatial_axis=spatial_axis,
            dx=dx,
            position=self.transmitter_position_relative,
            pzt_layer_width=pzt_layer_width,
            embedding_mode=self.embedding_mode,
            config=source_receiver_config,
            radius_factor=radius_factor_transmitter,
            spreading_factor=spreading_factor_transmitter,
            normalization=source_normalization,
            boundary_mode=spatial_boundary_mode,
        )

        # Resolve the receiver position before building its weights.
        if self.embedding_mode == "effective_surface":
            default_receiver_position = total_length
        else:
            default_receiver_position = (
                total_length
                - pzt_layer_width
                - position2edge_receiver * pzt_layer_width
                - pla_layer_width
            )
        self.receiver_position_relative = float(
            source_receiver_config.get(
                "receiver_position_cm", default_receiver_position)
        )
        receiver_handler = operators.build_receiver(
            spatial_axis=spatial_axis,
            dx=dx,
            position=self.receiver_position_relative,
            pzt_layer_width=pzt_layer_width,
            embedding_mode=self.embedding_mode,
            config=source_receiver_config,
            radius_factor=radius_factor_receiver,
            spreading_factor=spreading_factor_receiver,
            normalization=receiver_normalization,
            boundary_mode=spatial_boundary_mode,
        )

        # plt.plot(receiver_handler.spatial_function)
        # plt.plot(source_handler.spatial_function)
        # plt.show()

        return _FDPreparation(
            grid_handler=grid_handler,
            sim_time_handler=sim_time_handler,
            velocity_model_handler=velocity_model_handler,
            source_handler=source_handler,
            receiver_handler=receiver_handler,
            num_x=num_x,
            num_t=num_t,
            dx=dx,
            dt=dt,
            simulation_time=simulation_time,
            velocity_model=velocity_model,
            damping_model=damping_model,
            density_model=density_model,
            gouge_velocity_1=gouge_velocity_1,
            gouge_velocity_2=gouge_velocity_2,
            gouge_damping_1=gouge_damping_1,
        )

    def write_direct_arrival_spectral_diagnostics(
        self,
        *,
        output_directory: Optional[pathlib.Path] = None,
        frequency_min_mhz: float = 0.5,
        frequency_max_mhz: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Write the two spectral comparisons for the final direct arrival.

        The first compares the effective STF with the recorded direct packet.
        The second compares recorded and simulated direct packets on exactly
        the same time samples used by the waveform misfit.
        """
        observed_time = np.asarray(self.observed_time, dtype=float).reshape(-1)
        observed = np.asarray(self.observed_waveform, dtype=float).reshape(-1)
        synthetic = np.asarray(self.synthetic_waveform, dtype=float).reshape(-1)
        direct_mask = sample_interval_mask(self.misfit_interval, observed_time.size)
        if np.count_nonzero(direct_mask) < 4:
            raise ValueError("the direct-arrival interval needs at least four samples")

        direct_time = observed_time[direct_mask]
        recorded_direct = observed[direct_mask]
        simulated_direct = synthetic[direct_mask]
        stf_time = np.asarray(
            self.stf_handler.metadata["time_ax_waveform"], dtype=float
        ).reshape(-1)
        stf_waveform = np.asarray(self.stf_handler.waveform_data, dtype=float).reshape(-1)

        observed_nyquist = 0.5 / float(np.median(np.diff(direct_time)))
        stf_nyquist = 0.5 / float(np.median(np.diff(stf_time)))
        maximum = min(observed_nyquist, stf_nyquist)
        if frequency_max_mhz is not None:
            maximum = min(maximum, float(frequency_max_mhz))
        minimum = float(frequency_min_mhz)
        if not minimum < maximum:
            raise ValueError(
                "the requested spectral band is empty after the Nyquist limit"
            )

        stf_vs_recorded = compare_spectral_shapes(
            stf_time,
            stf_waveform,
            direct_time,
            recorded_direct,
            frequency_min_mhz=minimum,
            frequency_max_mhz=maximum,
        )
        recorded_vs_simulated = compare_spectral_shapes(
            direct_time,
            recorded_direct,
            direct_time,
            simulated_direct,
            frequency_min_mhz=minimum,
            frequency_max_mhz=maximum,
        )

        if output_directory is not None:
            output_directory = pathlib.Path(output_directory)
            plot_spectral_comparison(
                stf_vs_recorded,
                first_label="Effective wavelet",
                second_label="Recorded direct arrival",
                title="Effective wavelet vs recorded direct-arrival spectrum",
                output_path=(
                    output_directory
                    / "spectrum_effective_wavelet_vs_recorded_direct.png"
                ),
                show_distance=False,
            )
            plot_spectral_comparison(
                recorded_vs_simulated,
                first_label="Recorded direct arrival",
                second_label="Simulated direct arrival",
                title="Recorded vs simulated direct-arrival spectrum",
                output_path=(
                    output_directory
                    / "spectrum_recorded_vs_simulated_direct.png"
                ),
                show_distance=True,
            )

        self.spectral_shape_distance = recorded_vs_simulated.shape_distance
        self.stf_recorded_spectral_shape_distance = stf_vs_recorded.shape_distance
        self.spectral_diagnostics = {
            "frequency_min_mhz": minimum,
            "frequency_max_mhz": maximum,
            "recorded_vs_simulated_distance": recorded_vs_simulated.shape_distance,
            "stf_vs_recorded_distance": stf_vs_recorded.shape_distance,
        }
        return dict(self.spectral_diagnostics)

    def compute_misfit(
        self,
        observed_waveform: np.ndarray,
        synthetic_waveform: np.ndarray,
        misfit_interval: slice | np.ndarray,
        *,
        equal_segment_weight: bool = False,
        eps: float = 1e-12,
    ) -> float:
        """Return the relative squared L2 and spectral-shape objective total.

        The input traces must be one-dimensional and the same length.
        The window may be a slice, a boolean mask or an array of
        indices. By default, evaluate all selected samples in one call,
        preserving the order and repetitions of the selected indices.
        With ``equal_segment_weight=True``, sort and deduplicate the
        indices, split them into contiguous segments and average their
        totals.

        The objective uses ``spectral_gamma=1.0`` and forwards ``eps``
        to the waveform evaluator. Supply traces on the desired
        amplitude scale.
        """
        return _compute_waveform_misfit(
            observed_waveform,
            synthetic_waveform,
            misfit_interval,
            equal_segment_weight=equal_segment_weight,
            eps=eps,
            get_interval_indices=lambda: _waveform_interval_indices,
            get_waveform_objective=lambda: relative_waveform_objective,
        )

    def compute_amplitude_and_phase_spectrum(self, 
                                    observed_time     : np.ndarray,
                                    synthetic_waveform: np.ndarray,
                                    ) -> tuple:
            
            n_samples = len(observed_time)
            dt = observed_time[1]-observed_time[0]
            self.frequencies = np.fft.rfftfreq(n_samples, d=dt)

            # Compute the FFT along the sample axis
            fft_data = np.fft.rfft(synthetic_waveform)

            # Compute amplitude and phase
            self.amplitude_spectrum = np.abs(fft_data)
            self.phase_spectrum = np.angle(fft_data)

            return self.frequencies, self.amplitude_spectrum, self.phase_spectrum

    def _require_legacy_adjoint_configuration(self) -> None:
        """Prevent use of the old adjoint with a different forward operator."""
        if getattr(self, "teeth_bank_options", None) is not None:
            raise NotImplementedError("The P2 bank forward has no verified multimodal adjoint")
        incompatible = []
        if self.boundary_condition != "legacy_fixed":
            incompatible.append(f"boundary_condition={self.boundary_condition!r}")
        if self.source_injection != "legacy_increment":
            incompatible.append(f"source_injection={self.source_injection!r}")
        if self.receiver_quantity != "displacement":
            incompatible.append(f"receiver_quantity={self.receiver_quantity!r}")
        if incompatible:
            details = ", ".join(incompatible)
            raise NotImplementedError(
                "The current local adjoint is defined only for the historical "
                "fixed-end, displacement-increment/displacement-sampling operator. "
                f"The forward run used {details}. Validate or calibrate this "
                "configuration with the deterministic reference-block workflow "
                "instead of invoking the legacy adjoint."
            )

    def _require_local_model_adjoint_configuration(self) -> None:
        """Accept only model inversions whose discrete adjoint is verified."""
        if getattr(self, "teeth_bank_options", None) is not None:
            raise NotImplementedError("The P2 bank forward is currently limited to global search")
        if self.embedding_mode == "legacy_stack":
            self._require_legacy_adjoint_configuration()
            return

        incompatible = []
        if self.boundary_condition != "free":
            incompatible.append(f"boundary_condition={self.boundary_condition!r}")
        if self.source_injection != "body_force":
            incompatible.append(f"source_injection={self.source_injection!r}")
        if self.receiver_quantity != "velocity":
            incompatible.append(f"receiver_quantity={self.receiver_quantity!r}")
        if self.absorbing:
            incompatible.append("absorbing=True")
        if incompatible:
            raise NotImplementedError(
                "effective_surface model inversion is verified only for the "
                "calibrated free/body_force/velocity operator; got "
                + ", ".join(incompatible)
            )
        
    def run_local_inversion(
        self,
        n_iterations: int,
        dc_max_start: float = 0,
        dc_threshold: float = 0,
        da_max_start: float = 0,
        da_threshold: float = 0,
        dw_max_start: float = 0,   # ignored in this fixed-source version
        dw_threshold: float = 0,   # ignored in this fixed-source version
        stf_duration: float = 4,   # unused here, kept for signature compatibility
        ds_max_start: float = 0,   # ignored in this fixed-source version
        ds_threshold: float = 0,   # ignored in this fixed-source version
        reduce_factor: float = 2,
        misfit_threshold: float = 1.0e-8,
        normalize_waveform: bool = True,
        amplitude_scale_mode: Optional[str] = None,
        fixed_trace_scale: Optional[float] = None,
        spectral_gamma: float = 1.0,
        objective_taper_fraction: float = 0.0,
        update_strategy: str = "joint",
        enable_plotting: bool = True,
        make_movie: bool = False,
        plot_output_path: Optional[str] = None,
        movie_output_path: Optional[str] = "simulation_movie.mp4",
        retain_wavefield: bool = True,
        plot_name_prefix: Optional[str] = None,
    ) -> None:
        """
        Local waveform inversion for nodal velocity and damping in the
        selected update region, using a discrete adjoint matched to the
        Kelvin–Voigt finite-difference stencil.

        In the current workflow source and receiver functions are fixed.
        ``amplitude_scale_mode='fixed'`` preserves one reference
        calibration across the waveform sequence; ``'profiled'`` retains
        the former per-model shape-only behaviour.  Set
        ``retain_wavefield=False`` when only the accepted model and
        synthetic trace are needed: the complete final wavefield is then
        released before returning.  This does not change the inversion
        result and is appropriate for sequential or parallel waveform
        processing without movie generation.

        ``update_strategy='joint'`` preserves the historical
        simultaneous velocity/damping update.  ``'alternating'`` changes
        one parameter block per iteration and accepts it independently.
        ``'cross_talk'`` evaluates velocity-only, damping-only and joint
        trials, stores their mixed interaction, and accepts only the
        best improving candidate.
        """

        return medium_properties.run_medium_properties_inversion(
            self,
            n_iterations=n_iterations,
            dc_max_start=dc_max_start,
            dc_threshold=dc_threshold,
            da_max_start=da_max_start,
            da_threshold=da_threshold,
            reduce_factor=reduce_factor,
            misfit_threshold=misfit_threshold,
            normalize_waveform=normalize_waveform,
            amplitude_scale_mode=amplitude_scale_mode,
            fixed_trace_scale=fixed_trace_scale,
            spectral_gamma=spectral_gamma,
            objective_taper_fraction=objective_taper_fraction,
            update_strategy=update_strategy,
            enable_plotting=enable_plotting,
            make_movie=make_movie,
            plot_output_path=plot_output_path,
            movie_output_path=movie_output_path,
            retain_wavefield=retain_wavefield,
            plot_name_prefix=plot_name_prefix,
            get_propagator=lambda: pseudospectral_1D_damped,
            get_build_adjoint_data_gradient=lambda: build_adjoint_data_gradient,
            get_compute_discrete_gradients_velocity_damping=lambda: compute_discrete_gradients_velocity_damping,
            get_discrete_adjoint_1D_kelvin_voigt=lambda: discrete_adjoint_1D_kelvin_voigt,
            get_discrete_model_gradient_1d_kelvin_voigt=lambda: discrete_model_gradient_1d_kelvin_voigt,
            get_finite_difference_1d_receiver_trace=lambda: finite_difference_1d_receiver_trace,
            get_fit_trace_scale=lambda: fit_trace_scale,
            get_geometry=lambda: geometry,
            get_interpolation_adjoint=lambda: interpolation_adjoint,
            get_inversion_plots=lambda: inversion_plots,
            get_np=lambda: np,
            get_pathlib=lambda: pathlib,
            get_plt=lambda: plt,
            get_receiver_adjoint=lambda: receiver_adjoint,
            get_relative_waveform_objective=lambda: relative_waveform_objective,
            get_residual_to_simulation_time=lambda: residual_to_simulation_time,
            get_sample_receiver=lambda: sample_receiver,
            get_select_cross_talk_candidate=lambda: select_cross_talk_candidate,
        )

    # ------------------------------------------------------------------
    def run_local_source_receiver_inversion(
        self,
        n_iterations: int,
        dw_max_start: float = 0,
        dw_threshold: float = 0,
        ds_max_start: float = 0,
        ds_threshold: float = 0,
        stf_duration: float = 4.0,          # [µs]
        reduce_factor: float = 2.0,
        misfit_threshold: float = 1.0,
        normalize_waveform: bool = False,
        enable_plotting: bool = True,
        make_movie: bool = False,
        plot_output_path: Optional[str] = None,
        movie_output_path: Optional[str] = "simulation_movie.mp4",
    ) -> None:
        """
        Local waveform inversion for:
        1) source time function
        2) source spatial function
        3) receiver spatial function

        Velocity and damping are kept fixed.
        """

        if self.synthetic_waveform is None:
            raise RuntimeError(
                "No forward-simulation results. "
                "Call `forward_simulation()` first."
            )
        self._require_legacy_adjoint_configuration()

        return instrument_response.run_local_source_receiver_inversion(
            self,
            get_propagator=lambda: pseudospectral_1D_damped,
            get_compute_misfit=lambda: self.compute_misfit,
            n_iterations=n_iterations,
            dw_max_start=dw_max_start,
            dw_threshold=dw_threshold,
            ds_max_start=ds_max_start,
            ds_threshold=ds_threshold,
            stf_duration=stf_duration,
            reduce_factor=reduce_factor,
            misfit_threshold=misfit_threshold,
            normalize_waveform=normalize_waveform,
            enable_plotting=enable_plotting,
            make_movie=make_movie,
            plot_output_path=plot_output_path,
            movie_output_path=movie_output_path,
        )

    def run_local_stf_inversion(
        self,
        n_iterations: int,
        dw_max_start: float = 0,
        dw_threshold: float = 0,
        stf_duration: float = 4.0,   # [µs]
        reduce_factor: float = 2.0,
        misfit_threshold: float = 1.0,
        normalize_waveform: bool = False,
        smooth_gradient: bool = True,
        gradient_smoothing_halfwidth: int = 2,
        enable_plotting: bool = True,
        make_movie: bool = False,
        plot_output_path: Optional[str] = None,
        movie_output_path: Optional[str] = "simulation_movie.mp4",
    ) -> None:
        """
        Local waveform inversion for the source time function only.

        Velocity, damping, source spatial function and receiver spatial
        function are kept fixed.
        """

        if self.synthetic_waveform is None:
            raise RuntimeError(
                "No forward-simulation results. "
                "Call `forward_simulation()` first."
            )
        self._require_legacy_adjoint_configuration()

        return instrument_response.run_local_stf_inversion(
            self,
            get_propagator=lambda: pseudospectral_1D_damped,
            get_compute_misfit=lambda: self.compute_misfit,
            n_iterations=n_iterations,
            dw_max_start=dw_max_start,
            dw_threshold=dw_threshold,
            stf_duration=stf_duration,
            reduce_factor=reduce_factor,
            misfit_threshold=misfit_threshold,
            normalize_waveform=normalize_waveform,
            smooth_gradient=smooth_gradient,
            gradient_smoothing_halfwidth=gradient_smoothing_halfwidth,
            enable_plotting=enable_plotting,
            make_movie=make_movie,
            plot_output_path=plot_output_path,
            movie_output_path=movie_output_path,
        )

def pseudospectral_1D_damped(
    num_x: int,
    delta_x: float,
    num_t: int,
    delta_t: float,
    source_spatial_function: np.ndarray,
    source_time_function: np.ndarray,
    velocity_model: np.ndarray,
    damping_model: np.ndarray = None,
    density_model: np.ndarray = None,
    absorbing: bool = False,
    N_pad: int = 200,
    boundary_condition: Optional[str] = None,
    boundary_impedance: Optional[float | Sequence[float]] = None,
    source_injection: str = "legacy_increment",
):
    """
    Backward-compatible alias for the finite-difference propagator.

    The historical public name is retained because the local DDS inversion
    methods still call it.  It was never a pseudospectral implementation.
    Unless new options are supplied, this wrapper reproduces the old source
    increment and endpoint treatment exactly.
    """
    if boundary_condition is None:
        boundary_condition = "absorbing" if absorbing else "legacy_fixed"

    return finite_difference_1d_kelvin_voigt(
        num_x=num_x,
        delta_x=delta_x,
        num_t=num_t,
        delta_t=delta_t,
        source_spatial_function=source_spatial_function,
        source_time_function=source_time_function,
        velocity_model=velocity_model,
        damping_model=damping_model,
        density_model=density_model,
        boundary_condition=boundary_condition,
        boundary_impedance=boundary_impedance,
        source_injection=source_injection,
        n_pad=N_pad,
    )

#########################################################################
# ------------------------------------------------------------------
# Helper: 2‑nd derivative via *pre‑tabulated* spectral multiplier
# ------------------------------------------------------------------
def compute_time_derivatives(wavefield_out, delta_t):
    """
    Returns wavefield_tt of shape (num_t, num_x), 
    where wavefield_tt[i, j] ~ second derivative in time of the wavefield.
    """
    num_t, num_x = wavefield_out.shape
    wavefield_tt = np.zeros_like(wavefield_out)
    
    for ix in range(num_x):
        # 1) Take a first derivative in time
        # 2) Then a second derivative in time
        first_derivative = np.gradient(wavefield_out[:, ix], delta_t)
        second_derivative = np.gradient(first_derivative, delta_t)
        
        wavefield_tt[:, ix] = second_derivative
    
    return wavefield_tt

########################################
# JIT KERNEL FOR FASTER COMPUTATION
#######################################
try:
    from numba import njit, prange
except ImportError:  # Numba is an optional accelerator, not a runtime requirement.
    def njit(*decorator_args, **decorator_kwargs):
        if decorator_args and callable(decorator_args[0]) and len(decorator_args) == 1:
            return decorator_args[0]

        def decorate(function):
            return function

        return decorate

    prange = range
# ------------------------------------------------------------
# Spatial Laplacian  ∂²u/∂x²   (shape = (num_t, num_x))
# ------------------------------------------------------------
@njit(parallel=True, fastmath=True)
def compute_laplacian(u: np.ndarray, dx: float) -> np.ndarray:
    """
    Second spatial derivative for each time slice.
    """
    nt, nx = u.shape
    coeff  = 1.0 / (dx * dx)
    out    = np.empty_like(u)

    for it in prange(nt):                     # ← parallel over time
        # Dirichlet copy boundaries (cheap and OK for FWI)
        out[it, 0]      = 0.0
        out[it, nx - 1] = 0.0
        for ix in range(1, nx - 1):
            out[it, ix] = (u[it, ix + 1] - 2.0 * u[it, ix] + u[it, ix - 1]) * coeff
    return out


# ------------------------------------------------------------
# Time derivative of Laplacian  ∂/∂t (∂²u/∂x²)
# ------------------------------------------------------------
@njit(parallel=True, fastmath=True)
def compute_dt_laplacian(lap: np.ndarray, dt: float) -> np.ndarray:
    """
    First‑order time derivative (central differences) of a (num_t, num_x) array.
    """
    nt, nx = lap.shape
    coeff  = 1.0 / (2.0 * dt)
    out    = np.empty_like(lap)

    for ix in prange(nx):                     # ← parallel over space
        out[0, ix]       = 0.0
        out[nt - 1, ix]  = 0.0
        for it in range(1, nt - 1):
            out[it, ix] = (lap[it + 1, ix] - lap[it - 1, ix]) * coeff
    return out

@njit(parallel=True, fastmath=True)
def compute_dx(u: np.ndarray, dx: float) -> np.ndarray:
    nt, nx = u.shape
    coeff = 1.0 / (2.0 * dx)
    out = np.empty_like(u)
    for it in prange(nt):
        out[it, 0] = 0.0
        out[it, nx-1] = 0.0
        for ix in range(1, nx-1):
            out[it, ix] = (u[it, ix+1] - u[it, ix-1]) * coeff
    return out

@njit(parallel=True, fastmath=True)
def compute_dt(u: np.ndarray, dt: float) -> np.ndarray:
    nt, nx = u.shape
    coeff = 1.0 / (2.0 * dt)
    out = np.empty_like(u)
    for ix in prange(nx):
        out[0, ix] = 0.0
        out[nt-1, ix] = 0.0
        for it in range(1, nt-1):
            out[it, ix] = (u[it+1, ix] - u[it-1, ix]) * coeff
    return out

##############################################
# BOUNDARY CONDITION
##############################################
def extend_model(original_model, N_pad):
    """
    Extend a 1D array 'original_model' by N_pad on each side
    by simply copying boundary values. 
    """
    N = len(original_model)
    N_ext = N + 2*N_pad
    extended = np.zeros(N_ext)
    
    # Fill interior
    extended[N_pad:N_pad+N] = original_model[:]
    
    # Left padding
    for i in range(N_pad):
        extended[N_pad - 1 - i] = original_model[0]  # copy left boundary value
    
    # Right padding
    for i in range(N_pad):
        extended[N_pad+N + i] = original_model[-1]   # copy right boundary value
    
    return extended

def sigmoid(z):
    return 1/(1 + np.exp(-z))
