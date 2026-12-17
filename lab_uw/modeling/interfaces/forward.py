"""Reconstruct receiver traces and publish the multimodal forward state."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.fft import next_fast_len

from .bank import P2MatrixBank
from .geometry import candidate_assembly, mechanical_geometry, validate_operators
from .scattering import ETA, METALS


def temporal_trace(
    bank, index, observed_time, stf_time, stf_waveform, lengths, mode, options
):
    t = np.asarray(observed_time, float).reshape(-1)
    st = np.asarray(stf_time, float).reshape(-1)
    sw = np.asarray(stf_waveform, float).reshape(-1)
    if (
        t.size < 3
        or st.size < 2
        or sw.size != st.size
        or not all(np.all(np.isfinite(a)) for a in (t, st, sw))
    ):
        raise ValueError("Invalid observed/source time arrays")
    if (
        np.any(np.diff(t) <= 0)
        or np.any(np.diff(st) <= 0)
        or not np.allclose(np.diff(t), t[1] - t[0])
    ):
        raise ValueError("Observed time must be uniform; source time must increase")
    if not np.isclose(t[0], 0.0, atol=1e-12):
        raise ValueError(
            "Bank temporal reconstruction requires observed_time starting at zero"
        )
    cutoff = float(options["frequency_cutoff_mhz"])
    dt_obs = t[1] - t[0]
    if not 0 < cutoff <= 8:
        raise ValueError("The original bank is restricted to 0 < cutoff <= 8 MHz")
    if cutoff >= 0.5 / dt_obs:
        raise ValueError("Observed Nyquist must exceed the cutoff")
    oversampling = int(options.get("time_oversampling", 1))
    if oversampling < 1 or oversampling != options.get("time_oversampling", 1):
        raise ValueError("time_oversampling must be a positive integer")
    dt = dt_obs / oversampling
    nt = (len(t) - 1) * oversampling + 1
    tt = np.arange(nt) * dt
    source = np.interp(tt, st - st[0], sw, left=0.0, right=0.0)
    padding = int(options.get("fft_padding_factor", 8))
    tolerance = float(options.get("periodic_tail_factor", 1e-4))
    if padding < 2 or not 0 < tolerance < 1:
        raise ValueError("Invalid FFT padding or periodic-tail factor")
    nfft = next_fast_len(
        max(padding * nt, int(np.ceil(-np.log(tolerance) / (ETA * dt))))
    )
    f = np.fft.rfftfreq(nfft, dt)
    active = np.flatnonzero(f <= cutoff + 1e-12)
    response = np.zeros(len(f), complex)
    offsets = options.get("lateral_offsets_mm", [0.0, 0.0, 0.0, 0.0])
    # For the existing surface acceleration source, integral-normalized in cm,
    # F=rho*s/2 and nodal velocity reception gives H*s/(2*c_steel_cm_us).
    normalization = 1 / (2 * (METALS["steel"]["cp" if mode == 0 else "cs"] / 10))
    for j in active:
        response[j] = (
            bank.response(
                index, float(f[j]), lengths_mm=lengths, mode=mode, offsets_mm=offsets
            ).conjugate()
            * normalization
        )
    response[0] = response[0].real
    if nfft % 2 == 0:
        response[-1] = response[-1].real
    weight = np.exp(-ETA * tt)
    raw = (
        np.fft.irfft(np.fft.rfft(source * weight, nfft) * response, nfft)[:nt] / weight
    )
    metadata = dict(
        backend="p2_bank_direct",
        material_index=int(index),
        intrinsic_loss=0.0,
        lengths_mm=np.asarray(lengths).tolist(),
        tooth_heights_mm=[0.5] * 4,
        pitch_mm=1.0,
        lateral_offsets_mm=list(offsets),
        laplace_eta_per_us=ETA,
        frequency_interpolation=bank.interpolation,
        bank_step_mhz=0.025,
        parity_reduction_above_mhz=0.025,
        fft_step_mhz=1 / (nfft * dt),
        cutoff_mhz=cutoff,
        nfft=int(nfft),
        dt_us=float(dt),
        fft_period_us=float(nfft * dt),
        periodic_contour_weight=float(np.exp(-ETA * nfft * dt)),
        time_oversampling=oversampling,
        physical_source_amplitude_calibrated=False,
        receiver_quantity="velocity",
        source_convention="surface integral-normalized body force",
        numerical_limits="Frequency interpolation and cell accuracy require checks on the acquisition; periodic_contour_weight is not an error bound",
        matrix_sha256=dict(bank.fingerprints),
    )
    if hasattr(bank, "metadata_for_candidate"):
        metadata.update(bank.metadata_for_candidate(index))
        metadata.pop("matrix_sha256", None)
    return raw[::oversampling], source, tt, metadata


def forward_with_bank(model, args):
    from ...inversion.objective import fit_trace_scale, relative_waveform_objective

    args = dict(args)
    args["source_amplitude"] = float(
        (args.get("source_receiver_config") or {}).get("source_amplitude", 1.0)
    )
    if not np.isfinite(args["source_amplitude"]):
        raise ValueError("Invalid source amplitude")
    options = dict(args["teeth_bank_options"])
    bank = options.pop("_bank", None)
    if bank is None:
        bank = P2MatrixBank(
            options["directory"],
            frequency_interpolation=options.get("frequency_interpolation", "linear"),
        )
    mode = 0 if args["assembly_dict"]["wave_type"] == "_p" else 1
    if args["assembly_dict"]["wave_type"] not in ("_p", "_s"):
        raise ValueError("Only P and SV are supported")
    index = int(options["material_index"])
    row = bank.rows[index]
    assembly = candidate_assembly(args["assembly_dict"], row, mode, options)
    lengths = mechanical_geometry(assembly)
    total = float(np.sum(assembly["sample_dimensions"]))
    _validate_bank_domain(args, total)
    options["frequency_cutoff_mhz"] = args["frequency_cutoff"]
    stf = args["stf_handler"]
    t = np.asarray(args["observed_time"], float)
    raw, source, tt, meta = temporal_trace(
        bank,
        index,
        t,
        stf.metadata["time_ax_waveform"],
        np.asarray(stf.waveform_data).reshape(-1) * args["source_amplitude"],
        lengths,
        mode,
        options,
    )
    scale_interval = (
        args["misfit_interval"]
        if args["normalization_interval"] is None
        else args["normalization_interval"]
    )
    scale = (
        fit_trace_scale(args["observed_waveform"], raw, scale_interval)
        if args["normalize_waveform"]
        else 1.0
    )
    predicted = raw * scale
    objective = relative_waveform_objective(
        args["observed_waveform"],
        predicted,
        args["misfit_interval"],
        spectral_gamma=args["spectral_gamma"],
        taper_fraction=args["objective_taper_fraction"],
        eps=1e-12,
    )
    vm, timing, grid, sh, rh = _bank_partition(
        args, row, mode, total, assembly, stf, source, tt
    )
    _publish_bank_geometry(model, args, assembly, vm, timing, grid, sh, rh)
    model.synthetic_waveform = predicted
    model.raw_synthetic_waveform = raw
    model.trace_scale = float(scale)
    model.reference_trace_scale = float(scale)
    model.objective_components = objective
    model.misfit = float(objective["total"])
    model.wavefield_forward = None
    model.teeth_bank_options = {k: v for k, v in options.items() if k != "_bank"}
    model.teeth_bank_metadata = dict(
        meta, trace_scale=float(scale), material=row, diagnostic_profile_only=True
    )
    if args["enable_plotting"]:
        _plot_bank_trace(model, args, t, predicted, index)
    return predicted, None, vm, timing, grid, sh, rh


def _plot_bank_trace(model, args, t, predicted, index):
    path = Path(args["plot_output_path"])
    path.mkdir(parents=True, exist_ok=True)
    model.plotter.plot_simulation_waveform(
        t=t,
        sp_simulated=predicted,
        sp_recorded=args["observed_waveform"],
        misfit_interval=args["misfit_interval"],
        outfile_path=path / f"bank_{index:03d}",
    )


def _validate_bank_domain(args, total):
    validate_operators(args.get("source_receiver_config"), total)
    if (
        args["geometry_type"].lower() != "dds"
        or args["embedding_mode"] != "effective_surface"
        or args["absorbing"]
        or args["store_wavefield"]
        or args["make_movie"]
    ):
        raise ValueError(
            "Bank forward requires DDS effective_surface, receiver-only mode, "
            "no absorbing boundary or movie"
        )
    for k, expected in [
        ("boundary_condition", "free"),
        ("source_injection", "body_force"),
        ("receiver_quantity", "velocity"),
    ]:
        if args.get(k) not in (None, expected):
            raise ValueError(f"Bank forward requires {k}={expected}")
    if args.get("montecarlo"):
        raise ValueError(
            "Monte Carlo source/receiver changes are not supported "
            "by this bank operator"
        )


def _bank_partition(args, row, mode, total, assembly, stf, source, tt):
    from ..geometry import VelocityModel1D_DDS
    from ..grid import Grid1D
    from ..operators import Receiver1D, Source1D

    # Compatibility objects describe the nominal z partition only. Their ramp
    # arrays are NOT the operator used to produce the multimodal bank trace.
    velocity = row["cp" if mode == 0 else "cs"] / 10
    grid = Grid1D(
        velocity, args["frequency_cutoff"], total, args["points_per_wavelength"] or 8
    )
    vblocks = {
        k: METALS[m]["cp" if mode == 0 else "cs"] / 10
        for k, m in [("side1", "steel"), ("central", "titanium"), ("side2", "steel")]
    }
    vm = VelocityModel1D_DDS(
        x=grid.spatial_axis,
        sample_dimensions=assembly["sample_dimensions"],
        x_transmitter=0.0,
        x_receiver=total,
        h_groove_side=0.05,
        h_groove_central=0.05,
        pzt_layer_width=0.0,
        block_velocity=vblocks,
        gouge_velocity=(velocity, velocity),
        gouge_damping=(float(row.get("damping_cm2_us", 0.0)),) * 2,
        pzt_velocity=vblocks["side1"],
        block_density={
            region: assembly[f"{region}_params"]["density_g_cm3"]
            for region in ("side1", "central", "side2")
        },
        gouge_density=(row["rho"], row["rho"]),
        include_transducer_layers=False,
    )
    vm.diagnostic_partition_only = True
    sh = Source1D(
        stf.metadata["time_ax_waveform"],
        np.asarray(stf.waveform_data).reshape(-1) * args["source_amplitude"],
        position=0.0,
        pzt_layer_width=0.0,
        radius=4,
        extension=0.0,
        normalization="integral",
        boundary_mode="truncate",
    )
    sh.time_function = source
    sh.create_spatial_function(grid.spatial_axis, grid.dx)
    rh = Receiver1D(
        position=total,
        pzt_layer_width=0.0,
        radius=4,
        extension=0.0,
        normalization="sum",
        boundary_mode="truncate",
    )
    rh.create_spatial_function(grid.spatial_axis, grid.dx)
    timing = SimpleNamespace(simulation_time=tt, dt=tt[1] - tt[0], num_t=len(tt))
    return vm, timing, grid, sh, rh


def _publish_bank_geometry(model, args, assembly, vm, timing, grid, sh, rh):
    for k in (
        "geometry_type",
        "observed_time",
        "observed_waveform",
        "stf_handler",
        "frequency_cutoff",
        "minimum_velocity",
        "maximum_velocity",
        "misfit_interval",
        "embedding_mode",
        "normalize_waveform",
        "source_amplitude",
        "source_receiver_config",
        "objective_taper_fraction",
        "spectral_gamma",
        "normalization_interval",
        "absorbing",
        "maximum_damping",
        "montecarlo",
        "enable_plotting",
        "make_movie",
        "plot_output_path",
    ):
        setattr(model, k, args[k])
    model.assembly_dict = assembly
    model.wave_type = assembly["wave_type"]
    model.sample_dimensions = assembly["sample_dimensions"]
    model.boundary_condition = "free"
    model.source_injection = "body_force"
    model.receiver_quantity = "velocity"
    model.boundary_impedance = None
    model.store_wavefield = False
    model.points_per_wavelength = grid.ppt
    model.velocity_model_handler = vm
    model.grid_handler = grid
    model.sim_time_handler = timing
    model.source_handler = sh
    model.receiver_handler = rh


def forward_with_continuous(model, args):
    from .continuous import ContinuousMatrixProvider, candidate_materials

    args = dict(args)
    options = dict(args["teeth_continuous_options"])
    mode = 0 if args["assembly_dict"]["wave_type"] == "_p" else 1
    options["frequency_cutoff_mhz"] = args["frequency_cutoff"]
    provider = options.get("_bank")
    if provider is None:
        if "material" not in options:
            raise ValueError(
                "Provide teeth_continuous_options[material] with rho,cs,nu"
            )
        rows = candidate_materials(dict(options, materials=[options["material"]]), mode)
        provider = ContinuousMatrixProvider(options, rows, mode)
        index = 0
    else:
        index = int(options["material_index"])
    args["teeth_bank_options"] = dict(options, _bank=provider, material_index=index)
    result = forward_with_bank(model, args)
    model.teeth_continuous_options = {
        k: v for k, v in options.items() if not k.startswith("_")
    }
    model.teeth_continuous_metadata = dict(model.teeth_bank_metadata)
    # Keep the existing guard/checkpoint marker, preventing any accidental
    # use of the old FD adjoint on diagnostic ramp arrays.
    return result
