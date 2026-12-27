"""Stateful 1D simulation and inversion entry points."""

import pathlib
from copy import deepcopy
from typing import Any, Dict, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from lab_uw.data_io.ultrasonic import UltrasonicDataHandler
from lab_uw.instrumentation import Pulse, coupled, response
from lab_uw.instrumentation.mobility import frequency_axis, laplace_axis, slab_mobility
from lab_uw.inversion.objective import (
    _compare_forward_trace,
    _compute_waveform_misfit,
)
from lab_uw.modeling import geometry
from lab_uw.modeling.calibration import Calibration
from lab_uw.modeling.dds import DDS
from lab_uw.modeling.fd1d import (
    _stable_material_coefficients,
    discrete_model_gradient_1d_kelvin_voigt,
    interpolation_adjoint,
    receiver_adjoint,
)
from lab_uw.modeling.forward import propagate_receiver_trace
from lab_uw.modeling.grid import Grid1D, SimulationTime
from lab_uw.modeling.legacy_adjoint import (
    build_adjoint_data_gradient,
    compute_discrete_gradients_velocity_damping,
    discrete_adjoint_1D_kelvin_voigt,
    residual_to_simulation_time,
)
from lab_uw.modeling.materials import MaterialModel1D, require_elastic_solid
from lab_uw.modeling.operators import validate_calibrated_chain
from lab_uw.modeling.receiver import Receiver
from lab_uw.modeling.source import Source
from lab_uw.processing.spectra import compare_arrival_spectra
from lab_uw.processing.windows import sample_interval_mask
from lab_uw.visualization import inversion as inversion_plots
from lab_uw.visualization._plotter import Plotter

ForwardResult = Tuple[
    np.ndarray,  # synthetic_waveform
    Optional[np.ndarray],  # wavefield_forward; None in receiver-only mode
    MaterialModel1D,
    SimulationTime,
    Grid1D,
    Source,
    Receiver,
]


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
    velocity_model_handler: MaterialModel1D
    source: Source
    receiver: Receiver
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
    """Simulate ultrasonic propagation in one-dimensional geometries.

    The DDS geometry has two gouge layers. The single-block geometry
    represents one specimen between the transducers.
    """

    def __init__(
        self,
        experiment: Calibration | DDS | None = None,
        *,
        analytical: dict | None = None,
        plotter: Optional["Plotter"] = None,
    ):
        """Compose an experiment, or bind an existing numerical case at forward time."""
        self.experiment = experiment
        self.analytical = analytical
        if plotter is not None:
            self.plotter = plotter

    @property
    def plotter(self) -> "Plotter":
        # Keep the historical attribute key for pickled modelers.
        if "plotter" not in self.__dict__:
            self.plotter = Plotter()
        return self.__dict__["plotter"]

    @plotter.setter
    def plotter(self, value: "Plotter") -> None:
        self.__dict__["plotter"] = value

    def analytical_spectrum(
        self, frequency_hz: np.ndarray, propagation: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return full slab Y (m/s/N) and loaded receiver/Thevenin voltage ratio."""
        if not isinstance(self.experiment, Calibration) or self.analytical is None:
            raise ValueError("Specify a calibration experiment and analytical settings")
        s = laplace_axis(frequency_hz, self.analytical["fft"])
        model = self.experiment.shear_parameters(self.analytical["profile"])
        return self._loaded_spectrum(s, propagation, model)

    def _loaded_spectrum(self, s, propagation, model):
        cfg = self.analytical
        if not (cfg["uniform_full_area"] and cfg["common_tangent"]):
            raise ValueError("Require aligned full-area contacts")
        props = model["properties"]
        y = slab_mobility(s, props, propagation, cfg.get("quadrature"))
        tx = self.experiment.source.compute_response(s, props, model["transmitter"])
        rx = self.experiment.receiver.compute_response(s, props, model["receiver"])
        return y, coupled.loaded_voltage_ratio(y, tx, rx)

    def forward_simulation(
        self,
        *args,
        method: str = "numerical",
        simulation_time: np.ndarray | SimulationTime | None = None,
        propagation: str | None = None,
        return_spectrum: bool = False,
        **kwargs,
    ) -> ForwardResult | UltrasonicDataHandler | tuple:
        """Run FD or sample a shear calibration at times in microseconds.

        With return_spectrum also return frequency (Hz), slab Y and loaded H.
        """
        if method == "numerical" and simulation_time is None:
            if (
                isinstance(self.experiment, Calibration)
                or propagation
                or return_spectrum
            ):
                raise ValueError("Use analytical for a Calibration experiment")
            return self._numerical_forward(*args, **kwargs)
        if method != "analytical" or not isinstance(self.experiment, Calibration):
            raise ValueError("Analytical simulation requires a Calibration experiment")
        cfg = self.analytical
        if args or kwargs or simulation_time is None or cfg is None:
            raise ValueError("Provide settings and simulation_time in microseconds")
        pulse = self.experiment.source.excitation
        if not cfg["command_is_thevenin"] or not isinstance(pulse, Pulse):
            raise ValueError("Specify a Pulse and explicit Thevenin assumption")
        axis = getattr(simulation_time, "simulation_time", simulation_time)
        time_us = np.array(axis, dtype=float, copy=True)
        fft = cfg["fft"]
        frequency = frequency_axis(fft)
        s = laplace_axis(frequency, fft)
        model = self.experiment.shear_parameters(cfg["profile"])
        y, h = self._loaded_spectrum(s, propagation, model)
        voltage = response.reconstruct(
            fft,
            time_us * 1e-6,
            model["properties"],
            pulse,
            s,
            h,
            cfg["clock"]["padding_s"],
            cfg["analysis_filter"],
        )
        result = UltrasonicDataHandler.from_receiver_voltage(voltage, time_us)
        if return_spectrum:
            return result, frequency, y, h
        return result

    def _numerical_forward(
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
        normalize_waveform: bool = False,
        enable_plotting: bool = False,
        make_movie: bool = False,
        plot_output_path: Optional[str] = None,
        movie_output_path: Optional[str] = "simulation_movie.mp4",
        plot_name_prefix: str = "",
        spectral_gamma: float = 1.0,
        objective_taper_fraction: float = 0.0,
        teeth_bank_options: Optional[Dict[str, Any]] = None,
        teeth_continuous_options: Optional[Dict[str, Any]] = None,
        fixed_trace_scale: Optional[float] = None,
    ) -> ForwardResult:
        """Predict and publish the trace and optional field in cm and µs."""
        self.geometry_type = geometry_type
        self.observed_time = observed_time
        self.observed_waveform = observed_waveform
        self.frequency_cutoff = frequency_cutoff
        self.minimum_velocity = minimum_velocity
        self.maximum_velocity = maximum_velocity
        self.assembly_dict = assembly_dict
        self.misfit_interval = misfit_interval
        self.absorbing = absorbing
        self.maximum_damping = maximum_damping
        self.montecarlo = montecarlo
        self.store_wavefield = bool(store_wavefield)
        self.normalize_waveform = normalize_waveform
        self.enable_plotting, self.make_movie = enable_plotting, make_movie
        self.plot_output_path = plot_output_path
        self.movie_output_path = movie_output_path
        self.embedding_mode = embedding_mode
        self.boundary_condition = boundary_condition
        self.boundary_impedance = boundary_impedance
        self.points_per_wavelength = points_per_wavelength
        mounts = assembly_dict.get("mounted_sensors") or {}
        if self.experiment is None:
            self.source = Source(mounts.get("tx"))
            self.receiver = Receiver(mounts.get("rx"))
        else:
            self.source, self.receiver = self.experiment.operators(assembly_dict)
        self.source.configure(
            stf_handler,
            source_receiver_config,
            montecarlo,
            embedding_mode,
            source_injection,
        )
        self.receiver.quantity = Receiver.observable(embedding_mode, receiver_quantity)
        if self.source.calibration is not None:
            self._validate_chain(fixed_trace_scale)
            self.normalize_waveform = normalize_waveform = False
        if teeth_continuous_options is not None or teeth_bank_options is not None:
            return self._predict_interfaces(locals())
        self._set_boundary_conditions()
        self.spectral_gamma = float(spectral_gamma)
        self.objective_taper_fraction = float(objective_taper_fraction)
        return self._predict_trace(fixed_trace_scale, plot_name_prefix)

    def _predict_interfaces(self, args):
        """Use the multimodal solver with the original call's operator options."""
        self._check_teeth_options(
            args["teeth_bank_options"],
            args["teeth_continuous_options"],
            args["fixed_trace_scale"],
        )
        if args["teeth_continuous_options"] is not None:
            from .interfaces.forward import forward_with_continuous

            return forward_with_continuous(self, args)
        from .interfaces.forward import forward_with_bank

        self.teeth_continuous_options = None
        self.teeth_continuous_metadata = None
        return forward_with_bank(self, args)

    @property
    def source_calibration(self) -> dict | None:
        """Expose the effective source identity to checkpoint consumers."""
        return self.source.verified_calibration()

    def _validate_chain(self, fixed_trace_scale):
        if fixed_trace_scale not in (None, 1.0):
            raise ValueError("A calibrated source requires unit gain")
        validate_calibrated_chain(
            self.source.calibration,
            embedding_mode=self.embedding_mode,
            polarization=self.assembly_dict["wave_type"],
            frequency_cutoff=self.frequency_cutoff,
            boundary_condition=self.boundary_condition,
            source_injection=self.source.injection,
            receiver_quantity=self.receiver.quantity,
            absorbing=self.absorbing,
            boundary_impedance=self.boundary_impedance,
            source_receiver_config=self.source.config,
        )
        self.reference_trace_scale = 1.0
        self.amplitude_scale_mode = "fixed"

    @staticmethod
    def _check_teeth_options(
        teeth_bank_options, teeth_continuous_options, fixed_trace_scale
    ):
        if teeth_bank_options is not None and teeth_continuous_options is not None:
            raise ValueError("Choose bank or continuous teeth options, not both")
        if fixed_trace_scale is not None and (
            not np.isfinite(fixed_trace_scale) or fixed_trace_scale <= 0
        ):
            raise ValueError("Expected positive finite trace gain")

    def _set_boundary_conditions(self):
        self.teeth_bank_options = None
        self.teeth_continuous_options = None
        self.teeth_continuous_metadata = None
        geometry_type = self.geometry_type
        absorbing = self.absorbing
        embedding_mode = self.embedding_mode
        boundary_condition = self.boundary_condition
        points_per_wavelength = self.points_per_wavelength
        if self.make_movie and not self.store_wavefield:
            raise ValueError("make_movie requires store_wavefield=True")
        if embedding_mode not in {"legacy_stack", "effective_surface"}:
            raise ValueError(
                "embedding_mode must be 'legacy_stack' or 'effective_surface'"
            )
        if embedding_mode == "effective_surface" and geometry_type.lower() != "dds":
            raise ValueError(
                "effective_surface is currently defined only for DDS geometry"
            )
        self.embedding_mode = embedding_mode
        if boundary_condition is None:
            if embedding_mode == "effective_surface":
                boundary_condition = "free"
            else:
                boundary_condition = "absorbing" if absorbing else "legacy_fixed"
        if points_per_wavelength is None:
            points_per_wavelength = 40 if embedding_mode == "effective_surface" else 5
        self.boundary_condition = boundary_condition
        self.points_per_wavelength = int(points_per_wavelength)

    def _validate_material(self, material: MaterialModel1D) -> None:
        """Require one prepared nodal FD domain for all three operators."""
        if (
            getattr(self, "teeth_bank_options", None) is not None
            or getattr(self, "teeth_continuous_options", None) is not None
            or material.diagnostic_partition_only
        ):
            raise NotImplementedError("Interface diagnostics are not an FD model")
        grid = getattr(self, "grid_handler", None)
        if grid is None:
            raise RuntimeError("Prepare the finite-difference experiment first")
        if material.grid is not grid:
            raise ValueError("Material and modeler must share the propagation grid")
        for operator in (self.source, self.receiver):
            if operator.grid is not grid or operator.spatial_function.shape != (
                grid.total_grid_points,
            ):
                raise ValueError("Spatial operator does not match the propagation grid")

    def forward(
        self,
        material: MaterialModel1D,
        *,
        store_wavefield: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Evaluate the prepared FD chain without changing the accepted model.

        Return the unscaled receiver trace on observed_time and optionally
        displacement (num_t, num_x). Row k holds the result of update k,
        labelled simulation_time[k]. The body_force input prescribes
        acceleration independently of density. Lengths use cm and time uses µs.
        """
        self._validate_material(material)
        grid = self.grid_handler
        clock = self.sim_time_handler
        boundary = self.boundary_condition
        if boundary is None:
            boundary = "absorbing" if self.absorbing else "legacy_fixed"
        return propagate_receiver_trace(
            num_x=grid.total_grid_points,
            dx=grid.dx,
            num_t=clock.num_t,
            dt=clock.dt,
            simulation_time=clock.simulation_time,
            observed_time=self.observed_time,
            source_spatial_function=self.source.spatial_function,
            source_time_function=self.source.time_function,
            receiver_spatial_function=self.receiver.spatial_function,
            velocity_model=material.velocity_array,
            damping_model=material.damping_array,
            density_model=material.density_array,
            boundary_condition=boundary,
            boundary_impedance=self.boundary_impedance,
            source_injection=self.source.injection,
            receiver_quantity=self.receiver.quantity,
            store_wavefield=store_wavefield,
        )

    def material_gradient(
        self,
        material: MaterialModel1D,
        wavefield: np.ndarray,
        trace_gradient: np.ndarray,
        *,
        include_density: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Pull an unscaled trace derivative back to nodal c, nu and optionally rho.

        The caller must pair the displacement field with the exact material,
        clock and operators used by forward. Shape checks cannot prove this.
        Only the private adjoint workspace is consumed. The legacy branch
        retains historical reverse interpolation and its fixed-density stencil.
        """
        self._validate_material(material)
        self.require_local_model_adjoint_configuration()
        clock = self.sim_time_handler
        if np.shape(wavefield) != (clock.num_t, self.grid_handler.total_grid_points):
            raise ValueError("Expected a complete displacement field on this grid")
        if np.shape(trace_gradient) != np.shape(self.observed_time):
            raise ValueError("Trace derivative must match observed_time")
        if self.embedding_mode == "legacy_stack":
            if include_density:
                raise NotImplementedError("Legacy density derivatives are unavailable")
            return self._legacy_material_gradient(material, wavefield, trace_gradient)

        trace_gradient_sim = interpolation_adjoint(
            clock.simulation_time, self.observed_time, trace_gradient
        )
        field_gradient = receiver_adjoint(
            trace_gradient_sim,
            self.receiver.spatial_function,
            quantity=self.receiver.quantity,
            delta_t=clock.dt,
        )
        gradients = discrete_model_gradient_1d_kelvin_voigt(
            wavefield=wavefield,
            wavefield_gradient=field_gradient,
            velocity_model=material.velocity_array,
            damping_model=material.damping_array,
            density_model=material.density_array,
            delta_x=self.grid_handler.dx,
            delta_t=clock.dt,
            boundary_condition=self.boundary_condition,
            consume_wavefield_gradient=True,
            return_density_gradient=include_density,
        )
        return gradients[0], gradients[1], gradients[2] if include_density else None

    def _legacy_material_gradient(self, material, wavefield, trace_gradient):
        """Preserve historical displacement sampling and reverse interpolation."""
        clock = self.sim_time_handler
        delta_t = clock.dt
        delta_x = self.grid_handler.dx
        velocity = material.velocity_array
        residual = residual_to_simulation_time(
            observed_time=self.observed_time,
            simulation_time=clock.simulation_time,
            observed_residual=trace_gradient,
        )
        wavefield_gradient = build_adjoint_data_gradient(
            residual_sim=residual,
            receiver_spatial_function=self.receiver.spatial_function,
        )
        adjoint_wavefield = discrete_adjoint_1D_kelvin_voigt(
            dJdu=wavefield_gradient,
            velocity_model=velocity,
            damping_model=material.damping_array,
            delta_x=delta_x,
            delta_t=delta_t,
        )
        gradient_velocity, gradient_damping = (
            compute_discrete_gradients_velocity_damping(
                wavefield_forward=wavefield,
                adjoint_wavefield=adjoint_wavefield,
                velocity_model=velocity,
                delta_x=delta_x,
                delta_t=delta_t,
            )
        )
        return gradient_velocity, gradient_damping, None

    def _predict_trace(self, fixed_trace_scale, plot_name_prefix):
        prepared = self._prepare_fd_problem()
        spectral_gamma = self.spectral_gamma
        objective_taper_fraction = self.objective_taper_fraction
        observed_time = self.observed_time
        observed_waveform = self.observed_waveform
        misfit_interval = self.misfit_interval
        synthetic_waveform, wavefield_forward = propagate_receiver_trace(
            num_x=prepared.num_x,
            dx=prepared.dx,
            num_t=prepared.num_t,
            dt=prepared.dt,
            simulation_time=prepared.simulation_time,
            observed_time=observed_time,
            source_spatial_function=prepared.source.spatial_function,
            source_time_function=prepared.source.time_function,
            receiver_spatial_function=(prepared.receiver.spatial_function),
            velocity_model=prepared.velocity_model,
            damping_model=prepared.damping_model,
            density_model=prepared.density_model,
            boundary_condition=self.boundary_condition,
            boundary_impedance=self.boundary_impedance,
            source_injection=self.source.injection,
            receiver_quantity=self.receiver.quantity,
            store_wavefield=self.store_wavefield,
        )

        compared = _compare_forward_trace(
            synthetic_waveform,
            observed_waveform,
            misfit_interval,
            normalize_waveform=self.normalize_waveform,
            spectral_gamma=spectral_gamma,
            objective_taper_fraction=objective_taper_fraction,
            fixed_trace_scale=fixed_trace_scale,
        )
        self.synthetic_waveform = compared.synthetic_waveform
        self.raw_synthetic_waveform = compared.raw_synthetic_waveform
        self.trace_scale = float(compared.scale)
        self.objective_components = compared.objective
        self.wavefield_forward = wavefield_forward
        self.velocity_model_handler = prepared.velocity_model_handler
        self.sim_time_handler = prepared.sim_time_handler
        self.grid_handler = prepared.grid_handler
        self.source = prepared.source
        self.receiver = prepared.receiver
        self.misfit = compared.misfit

        if self.enable_plotting:
            self._plot_prediction(prepared, plot_name_prefix)
        return (
            compared.synthetic_waveform,
            wavefield_forward,
            prepared.velocity_model_handler,
            prepared.sim_time_handler,
            prepared.grid_handler,
            prepared.source,
            prepared.receiver,
        )

    def _plot_prediction(self, prepared, plot_name_prefix):
        plot_output_path = inversion_plots._forward_plot_output_path(
            geometry_type=self.geometry_type,
            assembly_dict=self.assembly_dict,
            gouge_velocity_1=prepared.gouge_velocity_1,
            gouge_velocity_2=prepared.gouge_velocity_2,
            gouge_damping_1=prepared.gouge_damping_1,
            misfit=self.misfit,
            plot_output_path=self.plot_output_path,
            plot_name_prefix=plot_name_prefix,
        )
        self.plotter.plot_simulation_waveform(
            t=self.observed_time,
            sp_simulated=self.synthetic_waveform,
            sp_recorded=self.observed_waveform,
            misfit_interval=self.misfit_interval,
            outfile_path=plot_output_path,
        )

    def _prepare_fd_problem(self) -> _FDPreparation:
        """Bind geometry, sample the medium and place Tx and Rx on the FD domain."""
        assembly_dict = self.assembly_dict
        maximum_damping = self.maximum_damping
        pzt_layer_width, medium, maximum_damping = self._bind_geometry(
            assembly_dict, maximum_damping
        )
        grid_handler = self._spatial_grid(medium, pzt_layer_width)
        dx = grid_handler.dx
        num_x = grid_handler.total_grid_points

        sim_time_handler = SimulationTime(
            observed_time=self.observed_time,
            dx=dx,
            max_velocity=self.maximum_velocity,
            maximum_nu=maximum_damping,
        )
        simulation_time = sim_time_handler.simulation_time
        dt = sim_time_handler.dt
        num_t = sim_time_handler.num_t

        if medium is not None:
            velocity_model_handler = MaterialModel1D.from_medium(
                medium,
                grid_handler,
                wave_type=self.wave_type[-1].upper(),
                density_model_enabled=assembly_dict.get("density_model_enabled", False),
                transducers=assembly_dict["mounted_sensors"],
            )
        elif self.geometry_type.lower() == "block":
            velocity_model_handler = self._block_fields(grid_handler, pzt_layer_width)
        else:
            velocity_model_handler = geometry.sample_dds_fields(
                grid_handler,
                assembly_dict,
                embedding_mode=self.embedding_mode,
                wave_type=self.wave_type,
                pzt_layer_width=pzt_layer_width,
            )
        gouge_velocity_1 = assembly_dict.get("gouge_velocity_1", 0.0)
        gouge_velocity_2 = assembly_dict.get("gouge_velocity_2", 0.0)
        gouge_damping_1 = assembly_dict.get("gouge_damping_1", 0.0)

        velocity_model = velocity_model_handler.velocity_array
        damping_model = velocity_model_handler.damping_array
        density_model = velocity_model_handler.density_array

        for operator in (self.source, self.receiver):
            operator.prepare(
                grid_handler,
                pzt_layer_width,
                self.embedding_mode,
                self.source.config or {},
                self.montecarlo or {},
            )
        self.source.interpolate_time_function(dt, simulation_time)
        self.medium = medium
        return _FDPreparation(
            grid_handler=grid_handler,
            sim_time_handler=sim_time_handler,
            velocity_model_handler=velocity_model_handler,
            source=self.source,
            receiver=self.receiver,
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

    def with_medium(
        self,
        next_medium: DDS,
        transfer: str = "affine",
        *,
        hysteresis_grid: Grid1D | None = None,
    ) -> "UltrasonicModeler":
        """Prepare an independent DDS chain before fitting the next observation."""
        grid = self.grid_handler.adapt(next_medium, hysteresis_grid=hysteresis_grid)
        fields = self.velocity_model_handler.transfer_to(grid, method=transfer)
        source = self.source.transfer_to(grid)
        receiver = self.receiver.transfer_to(grid)
        clock = self.sim_time_handler
        if clock.dx != grid.dx or self.embedding_mode != grid.embedding:
            raise ValueError("Inconsistent FD sampling or embedding")
        if grid.cmin is not None and fields.velocity_array.min() < grid.cmin:
            raise ValueError("Spatial resolution requires a finer grid")
        if not 0 < clock.dt <= clock.maximum_dt:
            raise ValueError("Transferred fields exceed the stability bounds")
        _stable_material_coefficients(
            np.asarray(fields.velocity_array, dtype=float),
            np.asarray(fields.damping_array, dtype=float),
            np.asarray(fields.density_array, dtype=float),
            float(grid.dx),
            float(clock.dt),
        )
        stf = source.time_function
        if stf.shape != clock.simulation_time.shape or not np.isfinite(stf).all():
            raise ValueError("Source samples do not match simulation time")
        result = UltrasonicModeler(next_medium if self.experiment is not None else None)
        result.medium = next_medium
        result.grid_handler = grid
        result.velocity_model_handler = fields
        result.source, result.receiver = source, receiver
        result.sim_time_handler = deepcopy(clock)
        result.observed_time = result.sim_time_handler.observed_time
        for key in (
            "geometry_type",
            "wave_type",
            "embedding_mode",
            "boundary_condition",
            "boundary_impedance",
            "absorbing",
            "frequency_cutoff",
            "points_per_wavelength",
            "minimum_velocity",
            "maximum_velocity",
            "maximum_damping",
            "store_wavefield",
        ):
            setattr(result, key, deepcopy(getattr(self, key)))
        for key in (
            "observation_gain",
            "trace_scale",
            "reference_trace_scale",
            "amplitude_scale_mode",
            "normalize_waveform",
            "_kinematic_reference",
            "global_material_search",
            "independent_velocity_lower_bound_cm_us",
            "adaptive_signal_mask",
            "adaptive_noise_mask",
            "adaptive_previous_accepted_misfit",
            "adaptive_reference_observed",
        ):
            if hasattr(self, key):
                setattr(result, key, deepcopy(getattr(self, key)))
        result.sample_dimensions = list(next_medium.layer_thicknesses_cm)
        result.wavefield_forward = None
        result.synthetic_waveform = result.raw_synthetic_waveform = None
        result.misfit = None
        result.objective_components = {}
        return result

    def _block_fields(self, grid, width):
        """Sample the single homogeneous block and any explicit PZT layers."""
        width = width if self.embedding_mode == "legacy_stack" else 0.0
        data = self.assembly_dict
        require_elastic_solid(data.get("nu"))
        key = "velocity" + self.wave_type
        grid._partition(("block",), self.sample_dimensions, self.embedding_mode, width)
        solid = (data[key], float(data.get("density", 1.0)))
        pzt = (
            (data["pzt_" + key], float(data.get("pzt_density", 1.0))) if width else None
        )
        return MaterialModel1D._block(grid, solid, pzt)

    def _spatial_grid(self, medium, width):
        if medium is not None:
            return Grid1D.from_medium(
                medium,
                minimum_velocity=self.minimum_velocity,
                maximum_frequency=self.frequency_cutoff,
                points_per_wavelength=self.points_per_wavelength,
                embedding=self.embedding_mode,
                pzt_thickness_cm=width,
            )
        length = float(np.sum(self.sample_dimensions))
        if self.embedding_mode == "legacy_stack":
            length += 2 * width
        return Grid1D(
            self.minimum_velocity,
            self.frequency_cutoff,
            length,
            self.points_per_wavelength,
        )

    def _bind_geometry(self, assembly_dict, maximum_damping):
        self.wave_type = assembly_dict["wave_type"]
        self.sample_dimensions = assembly_dict["sample_dimensions"]
        if self.geometry_type.lower() == "block":
            return assembly_dict["pzt_layer_width"], None, 0.0
        if self.geometry_type.lower() != "dds":
            raise ValueError(f"Unknown geometry_type: {self.geometry_type}.")
        width = (
            0.0
            if self.embedding_mode == "effective_surface"
            else assembly_dict["side1_params"]["pzt_layer_width"]
        )
        medium = None
        if "physical_blocks" in assembly_dict:
            for name in ("side1", "central", "side2"):
                require_elastic_solid(assembly_dict[name + "_params"].get("nu"))
            medium = geometry.physical_dds(assembly_dict)
            if self.experiment is not None:
                self.experiment.require_compatible_medium(medium)
                medium = self.experiment
            lengths = tuple(self.sample_dimensions)
            if lengths[::2] != medium.layer_thicknesses_cm[::2]:
                raise ValueError("Numerical and physical block lengths differ")
            # Already snapped or nodal continuation inputs are numerical state.
            if lengths != medium.layer_thicknesses_cm or any(
                np.ndim(assembly_dict[f"gouge_{field}_{i}"])
                for field in ("velocity", "damping")
                for i in (1, 2)
            ):
                medium = None
        return width, medium, maximum_damping

    def write_direct_arrival_spectral_diagnostics(
        self,
        *,
        output_directory: Optional[pathlib.Path] = None,
        frequency_min_mhz: float = 0.5,
        frequency_max_mhz: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Compare STF, observed and simulated spectra on the misfit interval.

        Return both shape distances and the common band in MHz. Export the
        comparison pair only when an output directory is provided.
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
        stf_time = np.asarray(self.source.stf_time, dtype=float).reshape(-1)
        stf_waveform = np.asarray(self.source.stf_waveform, dtype=float).reshape(-1)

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

        stf_vs_recorded, recorded_vs_simulated = compare_arrival_spectra(
            stf_time,
            stf_waveform,
            direct_time,
            recorded_direct,
            simulated_direct,
            frequency_min_mhz=minimum,
            frequency_max_mhz=maximum,
        )

        if output_directory is not None:
            Plotter.plot_direct_spectra(
                stf_vs_recorded, recorded_vs_simulated, pathlib.Path(output_directory)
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
        """Return the relative squared L2 and spectral-shape objective
        total.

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
        )

    def _require_legacy_adjoint_configuration(self) -> None:
        """Prevent use of the old adjoint with a different forward
        operator.
        """
        if getattr(self, "teeth_bank_options", None) is not None:
            raise NotImplementedError(
                "The P2 bank forward has no verified multimodal adjoint"
            )
        incompatible = []
        if self.boundary_condition != "legacy_fixed":
            incompatible.append(f"boundary_condition={self.boundary_condition!r}")
        if self.source.injection != "legacy_increment":
            incompatible.append(f"source_injection={self.source.injection!r}")
        if self.receiver.quantity != "displacement":
            incompatible.append(f"receiver_quantity={self.receiver.quantity!r}")
        if incompatible:
            details = ", ".join(incompatible)
            raise NotImplementedError(
                "The current local adjoint is defined only for the historical "
                "fixed-end, displacement-increment/displacement-sampling "
                "operator. "
                f"The forward run used {details}. Validate or calibrate this "
                "configuration with the deterministic reference-block "
                "workflow "
                "instead of invoking the legacy adjoint."
            )

    def require_local_model_adjoint_configuration(self) -> None:
        """Accept only model inversions whose discrete adjoint is
        verified.
        """
        if getattr(self, "teeth_bank_options", None) is not None:
            raise NotImplementedError(
                "The P2 bank forward is currently limited to global search"
            )
        if self.embedding_mode not in ("legacy_stack", "effective_surface"):
            raise NotImplementedError("Unknown embedding for material inversion")
        if self.embedding_mode == "legacy_stack":
            self._require_legacy_adjoint_configuration()
            return

        incompatible = []
        if self.boundary_condition != "free":
            incompatible.append(f"boundary_condition={self.boundary_condition!r}")
        if self.source.injection != "body_force":
            incompatible.append(f"source_injection={self.source.injection!r}")
        if self.receiver.quantity != "velocity":
            incompatible.append(f"receiver_quantity={self.receiver.quantity!r}")
        if self.absorbing:
            incompatible.append("absorbing=True")
        if incompatible:
            raise NotImplementedError(
                "effective_surface model inversion is verified only for the "
                "calibrated free/body_force/velocity operator; got "
                + ", ".join(incompatible)
            )
