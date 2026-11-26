"""Compare the independent elastic reference with the DDS FD forward."""

from dataclasses import asdict
from time import perf_counter

import numpy as np
from scipy.signal.windows import tukey

from lab_uw.validation.elastic.reference import Layer, free_response
from lab_uw.validation.synthetic.models import ArraySTF, build_dds_assembly
from lab_uw.workflows.dds import run_dds_forward


def _source(spec):
    dt, duration = spec["dt_us"], spec["duration_us"]
    if not 0 < dt < duration or spec["frequency_mhz"] <= 0:
        raise ValueError("Invalid source sampling, duration or frequency")
    steps = round(duration / dt)
    if not np.isclose(steps * dt, duration):
        raise ValueError("Source duration must be a multiple of its step")
    time = np.arange(steps + 1) * dt
    phase = np.pi * time / duration
    waveform = np.sin(phase)**6 * np.sin(
        2 * np.pi * spec["frequency_mhz"] * (time-duration/2)
    )
    waveform[[0, -1]] = 0.
    return ArraySTF(waveform, {"time_ax_waveform": time})


def _assembly(layers, polarization, damping, ramp_width):
    blocks = (("side1", 0), ("central", 2), ("side2", 4))
    return build_dds_assembly({
        "wave_type": "_" + polarization,
        "geometry": {
            "sample_dimensions_cm": [layer.thickness_cm for layer in layers],
            "groove_side_cm": ramp_width,
            "groove_central_cm": ramp_width,
            "block_velocity_cm_us": {
                name: layers[index].velocity_cm_us
                for name, index in blocks
            },
            "block_density_g_cm3": {
                name: layers[index].density_g_cm3
                for name, index in blocks
            },
        },
        "truth": {
            "gouge_velocity_cm_us": [
                layers[index].velocity_cm_us for index in (1, 3)
            ],
            "gouge_density_g_cm3": [
                layers[index].density_g_cm3 for index in (1, 3)
            ],
            "gouge_damping_cm2_us": damping,
        },
    }, model_section="truth")


def _sampled_interfaces(simulation):
    """Put the sharp interfaces midway between unlike sampled nodes."""
    model = simulation.velocity_model_handler
    x = simulation.grid_handler.spatial_axis
    speed, density = model.velocity_array, model.density_array
    damping = model.damping_array
    starts = np.flatnonzero(
        (np.diff(speed) != 0.) | (np.diff(density) != 0.)
        | (np.diff(damping) != 0.)
    ) + 1
    boundaries = np.r_[x[0], .5*(x[starts-1] + x[starts]), x[-1]]
    return [
        Layer(length, speed[i], density[i])
        for length, i in zip(np.diff(boundaries), np.r_[0, starts])
    ]


def _face_bridge(dx, density, modulus, viscosity):
    """Represent both face coefficients in a KV layer."""
    return Layer(dx, np.sqrt(modulus/density), density, viscosity/density)


def _face_modulus_layers(layers, dx):
    """Diagnostic continuous bridge with the FD face stiffness.

    Replace each unlike-node interval by material with the arithmetic
    face modulus and the mean density of its two half cells.
    """
    if len(layers) == 1:
        return layers
    result = []
    for i, layer in enumerate(layers):
        width = layer.thickness_cm - dx/2 * (1 + (0 < i < len(layers)-1))
        if width > 0:
            result.append(Layer(width, layer.velocity_cm_us,
                                layer.density_g_cm3, layer.damping_cm2_us))
        if i+1 < len(layers):
            right = layers[i+1]
            density = (layer.density_g_cm3 + right.density_g_cm3)/2
            modulus = (
                layer.density_g_cm3 * layer.velocity_cm_us**2
                + right.density_g_cm3 * right.velocity_cm_us**2
            )/2
            viscosity = (
                layer.density_g_cm3 * layer.damping_cm2_us
                + right.density_g_cm3 * right.damping_cm2_us
            )/2
            result.append(_face_bridge(dx, density, modulus, viscosity))
    return result


def _reference_traces(layers, simulation, gain):
    """Convert nodal acceleration to force per area and sample."""
    model = simulation.velocity_model_handler
    grid = simulation.grid_handler
    timing = simulation.sim_time_handler
    x = grid.spatial_axis
    dx, dt = grid.dx, timing.dt
    source = simulation.source_handler
    receiver = simulation.receiver_handler
    si = np.flatnonzero(source.spatial_function)
    ri = np.flatnonzero(receiver.spatial_function)
    volumes = np.full(x.size, dx)
    volumes[[0, -1]] *= .5
    force = model.density_array[si] * volumes[si] * source.spatial_function[si]
    args = (
        layers, dt, source.time_function, x[si], force, x[ri],
        receiver.spatial_function[ri],
    )
    displ, vel, params = free_response(*args)
    longer, _, longer_params = free_response(
        *args, padding_factor=8,
        laplace_shift_per_us=params["laplace_shift_per_us"],
    )
    # FD stores the post-update u[n+1] at the label t[n]. Use the
    # same association and receiver derivative before interpolation.
    t = timing.simulation_time
    obs = simulation.observed_time

    def sample(displacement):
        return gain * np.interp(obs, t, np.gradient(displacement[1:], dt))

    trace = sample(displ)
    padded = sample(longer)
    instant = gain * np.interp(obs, t, vel)
    scale = np.linalg.norm(padded)
    params.update({
        "long_fft_samples": longer_params["fft_samples"],
        "long_fft_period_us": longer_params["fft_period_us"],
        "long_replica_attenuation": longer_params["replica_attenuation"],
        "padding_relative_l2_norm": float(
            np.linalg.norm(trace-padded) / scale
        ),
        "source_x_cm": x[si].tolist(),
        "source_control_volume_widths_cm": volumes[si].tolist(),
        "source_acceleration_weights_per_cm": (
            source.spatial_function[si].tolist()
        ),
        "source_force_weights_density_times_width_times_operator": (
            force.tolist()
        ),
        "receiver_x_cm": x[ri].tolist(),
        "receiver_weights": receiver.spatial_function[ri].tolist(),
    })
    return padded, instant, params


def _diagnostics(time, predicted, truth, interval, spectral):
    ref, fd = truth[interval], predicted[interval]
    weights = tukey(len(interval), spectral["tukey_fraction"])
    a = np.fft.rfft(ref * weights)
    b = np.fft.rfft(fd * weights)
    f = np.fft.rfftfreq(len(interval), time[1]-time[0])
    low, high = spectral["band_mhz"]
    band = (f >= low) & (f <= high)
    if np.count_nonzero(band) < 2:
        raise ValueError("Spectral band must contain at least two bins")
    floor = spectral["relative_amplitude_floor"]
    if not 0. < floor < 1.:
        raise ValueError("Relative spectral floor must be between 0 and 1")
    usable = (
        band & (np.abs(a) > floor * np.max(np.abs(a[band])))
        & (np.abs(b) > floor * np.max(np.abs(b[band])))
    )
    phase = np.full(f.shape, np.nan)
    ratio = phase.copy()
    phase[usable] = np.angle(b[usable] * a[usable].conj())
    ratio[usable] = 20 * np.log10(np.abs(b[usable]) / np.abs(a[usable]))
    # A slope across gaps would require guessing a phase wrap. Use
    # the longest contiguous set of bins for the signed group delay.
    bins = np.flatnonzero(usable)
    runs = np.split(bins, np.flatnonzero(np.diff(bins) > 1)+1)
    run = max(runs, key=len)
    delay = None
    if run.size >= 2:
        slope, _ = np.polyfit(2*np.pi*f[run], np.unwrap(phase[run]), 1)
        delay = float(-slope)
    relative = np.linalg.norm(fd-ref) / np.linalg.norm(ref)
    result = {
        "waveform_relative_squared_l2": float(relative**2),
        "waveform_relative_l2_norm": float(relative),
        "fd_to_reference_rms_ratio": float(
            np.linalg.norm(fd) / np.linalg.norm(ref)
        ),
        "fd_minus_reference_phase_slope_delay_us": delay,
        "usable_phase_bins": int(bins.size),
        "phase_slope_bins": int(run.size),
        "max_absolute_amplitude_error_db": (
            float(np.max(np.abs(ratio[usable]))) if bins.size else None
        ),
        "max_absolute_wrapped_phase_error_rad": (
            float(np.max(np.abs(phase[usable]))) if bins.size else None
        ),
    }
    return result, {
        "frequency_mhz": f,
        "reference_spectrum_amplitude": np.abs(a),
        "fd_spectrum_amplitude": np.abs(b),
        "amplitude_error_db": ratio,
        "wrapped_phase_error_rad": phase,
        "usable_phase_bins": usable,
    }


def _acquisition(config, polarization):
    dt = config["time_dt_us"]
    if not 0 < dt < config["time_duration_us"]:
        raise ValueError("Acquisition sampling and duration must be valid")
    time = np.arange(0., config["time_duration_us"] + .5*dt, dt)
    start, stop = config["cases"][polarization]["window_us"]
    interval = np.flatnonzero((time >= start) & (time <= stop))
    if len(interval) < 8 or not time[0] <= start < stop <= time[-1]:
        raise ValueError("Comparison window must lie on the acquisition axis")
    return time, interval, _source(config["source"])


def _resolved_grid(sim):
    model = sim.velocity_model_handler
    grid, timing = sim.grid_handler, sim.sim_time_handler
    dx, step = grid.dx, timing.dt
    velocity = model.velocity_array
    damping = model.damping_array.max()
    source_weights = sim.source_handler.spatial_function
    receiver_weights = sim.receiver_handler.spatial_function
    report = {
        "scheduler_cfl_factor": timing.cfl_factor,
        "scheduler_cfl_squared_indicator": (
            (timing.max_velocity * step / dx)**2
            + 2 * timing.max_alpha * step / dx**2
        ),
        "material_cfl_squared_indicator": (
            (velocity.max() * step / dx)**2 + 2 * damping * step / dx**2
        ),
        "operator_weights": {
            "source_integral": float(dx * source_weights.sum()),
            "source_off_endpoint_l1_fraction": float(
                np.abs(source_weights[1:]).sum() / np.abs(source_weights).sum()
            ),
            "receiver_sum": float(receiver_weights.sum()),
            "receiver_off_endpoint_l1_fraction": float(
                np.abs(receiver_weights[:-1]).sum()
                / np.abs(receiver_weights).sum()
            ),
            "source_endpoint_force_coefficient": float(
                model.density_array[0] * dx/2 * source_weights[0]
            ),
        },
        "dx_cm": sim.grid_handler.dx,
        "dt_us": sim.sim_time_handler.dt,
        "nodes": sim.grid_handler.total_grid_points,
        "time_steps": sim.sim_time_handler.num_t,
    }
    arrays = {
        "fd_simulation_time_us": sim.sim_time_handler.simulation_time,
        "fd_x_cm": sim.grid_handler.spatial_axis,
        "fd_model_velocity_cm_us": sim.velocity_model_handler.velocity_array,
        "fd_model_density_g_cm3": sim.velocity_model_handler.density_array,
        "fd_model_damping_cm2_us": sim.velocity_model_handler.damping_array,
        "fd_source_spatial_weights": source_weights,
        "fd_receiver_spatial_weights": receiver_weights,
    }
    report["fd_profile_regions"] = {
        region: {
            "nodes": len(indices),
            "first_cm": float(grid.spatial_axis[indices[0]]),
            "last_cm": float(grid.spatial_axis[indices[-1]]),
        } if len(indices) else {"nodes": 0}
        for region, indices in model.idx_dict.items()
    }
    return report, arrays


def run_case(config, polarization, *, time_bound_factor=1.):
    """Return a resolved report and separate raw/diagnostic arrays."""
    if polarization not in {"p", "s"}:
        raise ValueError("Unsupported benchmark polarization")
    shape = config["interfaces"]
    if shape not in {"sharp", "ramps"}:
        raise ValueError("Expected sharp interfaces or ramps")
    ramp_width = config["ramp_width_cm"] if shape == "ramps" else 0.
    if shape == "ramps" and not 0 < ramp_width < np.inf:
        raise ValueError("Ramp width must be positive and finite")
    physics = config["physics"]
    if (
        physics["boundary_condition"] != "free" or physics["absorbing"]
        or physics["source_injection"] != "body_force"
        or physics["receiver_quantity"] != "velocity"
        or physics["embedding_mode"] != "effective_surface"
        or physics["source_receiver_config"]["source_amplitude"] != 1.
    ):
        raise ValueError("Reference requires free, surface body-force DDS")
    case = config["cases"][polarization]
    layers = [
        Layer(*values) for values in zip(
            config["thicknesses_cm"], case["velocities_cm_us"],
            config["densities_g_cm3"], strict=True,
        )
    ]
    if len(layers) != 5:
        raise ValueError("DDS requires five layers")
    velocities = case["velocities_cm_us"]
    lower, upper = case.get("grid_velocity_limits_cm_us",
                            (min(velocities), max(velocities)))
    damping = case.get("damping_cm2_us", [0., 0.])
    if len(damping) != 2 or not all(
        np.isfinite(value) and value >= 0 for value in damping
    ):
        raise ValueError("Expected two nonnegative finite gouge dampings")
    if not (
        0 < lower <= min(velocities) <= max(velocities) <= upper < np.inf
        and 1 <= time_bound_factor < np.inf
    ):
        raise ValueError("Grid bounds must enclose the material velocities")
    gain = config["gain"]
    time, interval, source = _acquisition(config, polarization)
    assembly = _assembly(layers, polarization, damping, ramp_width)
    began = perf_counter()
    sim = run_dds_forward(
        assembly, np.zeros_like(time), time, source, interval, physics,
        velocity_limits=(lower, upper * time_bound_factor),
        maximum_damping=max(damping),
        points_per_wavelength=config["points_per_wavelength"],
        normalize_waveform=False, enable_plotting=False, plot_output_path=None,
        fixed_trace_scale=gain, spectral_gamma=0.,
    )
    fd_seconds = perf_counter() - began
    sampled_layers = _sampled_interfaces(sim) if not ramp_width else []
    grid_report, grid_arrays = _resolved_grid(sim)
    regions = grid_report.pop("fd_profile_regions")
    dx = grid_report["dx_cm"]
    fd = sim.synthetic_waveform
    report = {
        "polarization": polarization,
        "configuration": config,
        "assembly": assembly,
        "layers": [asdict(layer) for layer in layers],
        "node_midpoint_layers": [asdict(layer) for layer in sampled_layers],
        "prescribed_layer_boundaries_cm": np.cumsum(
            [layer.thickness_cm for layer in layers][:-1]
        ).tolist(),
        "sampled_material_interfaces_cm": np.cumsum(
            [layer.thickness_cm for layer in sampled_layers][:-1]
        ).tolist(),
        "damping_cm2_us": 0. if not max(damping) else damping,
        "requested_ppw": config["points_per_wavelength"],
        "grid_velocity_limits_cm_us": [lower, upper * time_bound_factor],
        "time_bound_factor": time_bound_factor,
        **grid_report,
        "comparison_window_samples_us": time[interval[[0, -1]]].tolist(),
        "comparison_samples": int(interval.size),
        "gain": sim.trace_scale,
        "units": {
            "length": "cm", "time": "us", "density": "g/cm^3",
            "trace": "cm/us", "stf": "cm^2/us^2",
        },
        "sign": "positive particle velocity along scalar polarization",
        "time_origin": "first STF sample; FD tags u[n+1] at t[n]",
        "force_conversion": "rho * nodal volume width * acceleration weight",
        "fd_seconds": fd_seconds,
    }
    arrays = {
        "time_us": time,
        "window_indices": interval,
        "fd_velocity": fd,
        "stf_time_us": source.metadata["time_ax_waveform"],
        "stf": source.waveform_data,
        "fd_source_samples": sim.source_handler.time_function,
        **grid_arrays,
    }
    if ramp_width:
        report["fd_profile_regions"] = regions
        return report, arrays
    if max(damping):
        return report, arrays

    began = perf_counter()
    reference, instantaneous, fft = _reference_traces(layers, sim, gain)
    sampled, _, sampled_fft = _reference_traces(sampled_layers, sim, gain)
    face_layers = _face_modulus_layers(sampled_layers, dx)
    face, _, face_fft = _reference_traces(face_layers, sim, gain)
    ref_seconds = perf_counter() - began
    values, spectra = _diagnostics(
        time, fd, reference, interval, config["spectral_diagnostic"],
    )
    report.update({
        "face_modulus_diagnostic_layers": [
            asdict(layer) for layer in face_layers
        ],
        "reference_first_travel_time_us": sum(
            layer.travel_time_us for layer in layers
        ),
        "reference_fft": fft,
        "padding_relative_l2_norm_by_reference": {
            label: details["padding_relative_l2_norm"]
            for label, details in (("sharp", fft), ("midpoint", sampled_fft),
                                   ("face_modulus", face_fft))
        },
        "metrics": values,
        "node_midpoint_metrics": _diagnostics(
            time, fd, sampled, interval, config["spectral_diagnostic"],
        )[0],
        "face_modulus_diagnostic_metrics": _diagnostics(
            time, fd, face, interval, config["spectral_diagnostic"],
        )[0],
        "interface_position_effect_relative_l2_norm": float(
            np.linalg.norm((sampled-reference)[interval])
            / np.linalg.norm(reference[interval])
        ),
        "temporal_sampling_effect_relative_l2_norm": float(
            np.linalg.norm((reference-instantaneous)[interval])
            / np.linalg.norm(reference[interval])
        ),
        "reference_seconds_including_padding_checks": ref_seconds,
    })
    arrays.update({
        "reference_velocity": reference,
        "reference_node_midpoint_velocity": sampled,
        "reference_instantaneous_velocity": instantaneous,
        "reference_face_modulus_diagnostic_velocity": face,
        "residual_velocity": fd-reference,
        **spectra,
    })
    return report, arrays
