"""Prepare DDS inputs and compose the numerical forward."""

from pathlib import Path

import numpy as np

from lab_uw.configuration.experiment import select_uw_files
from lab_uw.data_io.block_metadata import BlockMetadata
from lab_uw.data_io.calibrated_source import load_source
from lab_uw.data_io.experimental import ExperimentalData
from lab_uw.data_io.mechanical import MechanicalData
from lab_uw.data_io.paths import ProjectPaths
from lab_uw.data_io.project import resolve_timing
from lab_uw.data_io.ultrasonic import UltrasonicData
from lab_uw.execution.selection import (
    preprocessing_waveform_count,
    update_assembly_dict_with_mech_data,
)
from lab_uw.modeling.geometry import solid_assembly
from lab_uw.processing.parameters import FilterConfig


def load_dds_source(configuration):
    """Read the STF with its original amplitude and time axis in µs."""
    polarization = configuration["polarization"]
    params = configuration["params"]
    path = polarization.get("calibrated_source_path")
    if path:
        source = load_source(
            path, expected_wave_type=configuration["wave_type"],
            frequency_min=params["frequency_min"],
            frequency_max=params["frequency_cutoff"],
        )
        metadata = source.metadata["source_calibration"]
        print(
            f"Steel reference: {metadata['reference_case']}, "
            f"gain={metadata['reference_gain']:.9g}; DDS trace_scale=1 fixed"
        )
        return source

    source = UltrasonicData.read_stf_hdf5(
        configuration["stf_h5_path"], name=polarization["stf_name"],
        cycle_index=polarization["stf_cycle_index"],
    )
    source.truncate_time(polarization["stf_truncate_us"])
    source.waveform_data = np.asarray(source.waveform_data).squeeze()
    source.metadata["time_ax_waveform"] = np.asarray(
        source.metadata["time_ax_waveform"], dtype=float,
    ).copy()
    return source


def read_dds_mechanics(configuration):
    mechanical = MechanicalData.open(
        Path(configuration["mechanical_directory"]) / configuration["mechanical_file"]
    )
    settings = configuration.get("synchronization", {})
    return mechanical, mechanical.rising_edges(settings.get("threshold_v", 2.5))


def prepare_dds_assembly(configuration):
    """Resolve the actual bonded sensors and preserve their mounting identities."""
    catalog = BlockMetadata.open(configuration["blocks_file"])
    wave_type = configuration["wave_type"]
    embedding = configuration["params"]["embedding_mode"]
    entries = [catalog[configuration[key]] for key in ("side1", "central", "side2")]
    sensors = [
        catalog.mounted_sensor(
            entries[i]["name"], wave_type[-1].upper(), configuration.get(role)
        )
        for i, role in ((0, "tx_sensor"), (2, "rx_sensor"))
    ]
    assembly = solid_assembly(entries, sensors, wave_type, embedding)
    assembly["catalog_sha256"] = catalog.sha256
    params = configuration["params"]
    assembly["thickness_column"] = params.get("thickness_column", "lt_ec_mm")
    configuration["params"]["block_identity"] = _block_identity(assembly)
    return assembly


def _block_identity(assembly):
    return {
        "catalog_sha256": assembly["catalog_sha256"],
        "blocks": assembly["block_names"],
        "mounts": {
            role: sensor["bonding"]["mounting_id"]
            for role, sensor in assembly["mounted_sensors"].items()
        },
    }


def iter_dds_files(
    configuration, mechanical, sync_peaks, *,
    steel_only_time, source_calibration,
):
    """Yield sync index in the sorted directory, path, UW data and mechanical slice."""
    params = configuration["params"]
    paths = ProjectPaths.from_base(configuration["base_directory"])
    files = paths.list_files(configuration["uw_directory"])
    count = preprocessing_waveform_count(params)
    for index, path in select_uw_files(files, configuration["uw_files"]):
        acquisition = UltrasonicData.read_tsv(path)
        experiment = ExperimentalData(acquisition, mechanical)
        settings = {"nominal_unit": "s", "tolerance_s": 0.05}
        settings.update(configuration.get("synchronization", {}))
        settings = resolve_timing(path, settings, index=index)
        experiment.synchronize(settings)
        channels = acquisition.select_channels(None)
        if len(channels) > 1:
            wave = configuration["wave_type"].strip("_").upper()
            channels = [
                channel
                for channel in channels
                if settings.get("wave_types", {}).get(channel.name) == wave
            ]
        if len(channels) != 1:
            raise ValueError(
                "DDS workflow needs one explicitly identified wave channel"
            )
        traces = channels[0]
        traces.remove_mean().downsample_waveforms(count)
        paired = experiment.associations[traces.name].iloc[traces.record_ids].copy()
        paired["uw_idx"] = np.arange(len(paired))
        paired = paired.dropna(subset=["Index"])
        band = FilterConfig(
            params["frequency_min"],
            params["frequency_cutoff"],
            int(source_calibration.get("filter_order") or 4)
            if source_calibration
            else 4,
        )
        if source_calibration is not None:
            traces = traces.filtered(band)
        traces.truncate_time(params["maxtime2simulate"])
        traces.zero_before(steel_only_time / 5)
        if source_calibration is None:
            traces = traces.filtered(band)
        start, stop = sync_peaks[2 * index : 2 * index + 2]
        yield index, path, traces, paired, mechanical.mech_data.iloc[start : stop + 1]


def load_dds_preselection(
    params: dict, assembly: dict, configuration: dict | None
) -> dict | None:
    """Load an explicitly selected preselection archive with its frozen inputs."""
    from lab_uw.workflows.adaptive_preselection import load_preselection

    path = params.get("adaptive_noise_preselection", {}).get("input_npz")
    if not path:
        return None

    wave = configuration["wave_type"] if configuration else assembly["wave_type"]
    saved = load_preselection(
        path,
        params,
        wave,
        update_assembly_dict_with_mech_data,
        configuration=configuration,
    )
    base = saved["assembly"]
    column = params.get("thickness_column", "lt_ec_mm")
    if base.get("thickness_column", "lt_ec_mm") != column:
        raise ValueError("Mechanical thickness column differs from preselection")
    if configuration and configuration.get("blocks_file"):
        if "catalog_sha256" not in base:
            raise ValueError("Missing catalog and mounting identity in preselection")
        identity = _block_identity(base)
        current = prepare_dds_assembly(configuration)
        if _block_identity(current) != identity:
            raise ValueError("Block catalog or mounting differs from preselection")
        params["block_identity"] = identity
    print(
        f"Loaded saved adaptive preselection: {path} "
        f"({len(saved['paired'])} selected waves). Starting sequential "
        "inversion or resuming saved results.",
        flush=True,
    )
    return saved


def optional_search_ppw(params, stage):
    """Resolve the discretization used by both trials and winner."""
    default = params.get("points_per_wavelength", 4)
    if stage == "joint_kinematic":
        default = params.get("gouge_thickness_points_per_wavelength", default)
    return params.get(f"{stage}_points_per_wavelength", default)


def optional_search_inputs(params, stage):
    """Resolve axes after inheritance, validation and implicit zero."""
    inputs = {"points_per_wavelength": optional_search_ppw(params, stage)}
    if stage == "density_search":
        from lab_uw.inversion.candidates import validate_material_axis

        requested = np.asarray(
            params.get("gouge_density_values_g_cm3", [1.9]), dtype=float,
        ).reshape(-1)
        inputs["density_g_cm3"] = validate_material_axis(
            requested, "gouge density", strictly_positive=True,
        ).tolist()
        return inputs

    axes = {
        "velocity_contrast": (
            ("log_contrasts", "velocity_contrast_log_values", None),
        ),
        "gouge_thickness": (
            ("offsets_mm", "gouge_thickness_offset_mm_values", None),
        ),
        "joint_kinematic": (
            ("log_contrasts", "joint_kinematic_log_values",
             "velocity_contrast_log_values"),
            ("offsets_mm", "joint_kinematic_offset_mm_values",
             "gouge_thickness_offset_mm_values"),
        ),
    }
    for axis, key, inherited in axes[stage]:
        requested = np.asarray(
            params.get(key, params.get(inherited, [0.])), dtype=float,
        ).reshape(-1)
        if not requested.size or not np.all(np.isfinite(requested)):
            raise ValueError(f"{key} must be finite and non-empty")
        inputs[axis] = np.unique(np.append(requested, 0.)).tolist()
    if stage == "gouge_thickness":
        inputs["tie_relative_tolerance"] = float(
            params.get("gouge_thickness_tie_relative_tolerance", 1.0e-6)
        )
    return inputs


def material_search_contract(params, *, mode=None):
    """Resolve the physical grid used for the DDS material fit."""
    from lab_uw.inversion.candidates import validate_material_axis

    mode = mode or params.get("global_material_mode")
    modes = {
        "kelvin_voigt_fixed_density",
        "elastic",
        "kelvin_voigt_variable_density",
    }
    if mode not in modes:
        raise ValueError("Select an explicit global_material_mode")
    ppw = int(params.get("impedance_points_per_wavelength", 8))
    if ppw < 2:
        raise ValueError("Material search requires at least two PPW")
    fixed_density = mode == "kelvin_voigt_fixed_density"
    elastic = mode == "elastic"
    if fixed_density and params.get("fixed_gouge_density_g_cm3") is None:
        raise ValueError("Fixed density requires fixed_gouge_density_g_cm3")
    axes = {
        "velocity_cm_us": validate_material_axis(
            params.get(
                "impedance_velocity_values_cm_us", params["velocity_initial_list"]
            ),
            "velocity",
            strictly_positive=True,
        ).tolist(),
        "damping_cm2_us": validate_material_axis(
            [0.0]
            if elastic
            else params.get(
                "impedance_damping_values",
                params["damping_initial_list"],
            ),
            "damping",
            strictly_positive=False,
        ).tolist(),
        "density_g_cm3": validate_material_axis(
            [params["fixed_gouge_density_g_cm3"]]
            if fixed_density
            else params["impedance_density_values_g_cm3"],
            "density",
            strictly_positive=True,
        ).tolist(),
    }
    fixed = (
        {"density_g_cm3": axes["density_g_cm3"][0]}
        if fixed_density
        else {"damping_cm2_us": 0.0}
        if elastic
        else {}
    )
    stages = _optional_stages(params)
    return {
        "mode": mode,
        "active_parameters": [key for key in axes if key not in fixed],
        "fixed_parameters": fixed,
        "axes": axes,
        "global_window_velocity_cm_us": np.asarray(
            params["velocity_initial_list"]
        ).tolist(),
        "numerics": {
            key: params[key]
            for key in """
                embedding_mode boundary_condition source_injection receiver_quantity
                absorbing source_receiver_config frequency_cutoff frequency_min gain
                gain_provenance instrument_configuration excitation misfit_duration_us
                direct_window_padding_us global_spectral_gamma
                global_objective_taper_fraction
            """.split()
            if key in params
        },
        "optional_stages": stages,
        "elastic_comparison_density_g_cm3": (
            np.asarray(params["impedance_density_values_g_cm3"]).tolist()
            if params.get("compare_elastic_material")
            else None
        ),
        "points_per_wavelength": ppw,
    }


def run_dds_forward(
    assembly,
    observed_waveform,
    observed_time,
    stf_handler,
    misfit_interval,
    params,
    *,
    velocity_limits,
    maximum_damping,
    points_per_wavelength,
    enable_plotting,
    plot_output_path,
    store_wavefield=False,
    **forward_options,
):
    """Run DDS with the caller's resolved limits and waveform policy.

    Times are in µs, velocities in cm/µs and damping in cm²/µs.
    Return the modeler with its grid, trace and optional field.
    """
    from lab_uw.inversion.local_setup import observation_gain
    from lab_uw.modeling.modeler import UltrasonicModeler

    if forward_options.pop("normalize_waveform", False):
        raise ValueError("DDS inversion requires prescribed gain")
    if "gain" in params:
        identity = observation_gain(params)
        if forward_options.setdefault("fixed_trace_scale", identity[0]) != identity[0]:
            raise ValueError("Incompatible DDS gain")
    else:
        identity = None
        if "fixed_trace_scale" not in forward_options:
            raise ValueError("Explicit gain required for numerical reference")
    minimum_velocity, maximum_velocity = velocity_limits
    simulation = UltrasonicModeler()
    simulation.forward_simulation(
        absorbing=params["absorbing"],
        geometry_type="dds",
        observed_time=observed_time,
        observed_waveform=observed_waveform,
        stf_handler=stf_handler,
        frequency_cutoff=params["frequency_cutoff"],
        assembly_dict=assembly,
        misfit_interval=misfit_interval,
        minimum_velocity=minimum_velocity,
        maximum_velocity=maximum_velocity,
        maximum_damping=maximum_damping,
        embedding_mode=params["embedding_mode"],
        boundary_condition=params["boundary_condition"],
        source_injection=params["source_injection"],
        receiver_quantity=params["receiver_quantity"],
        points_per_wavelength=points_per_wavelength,
        store_wavefield=store_wavefield,
        source_receiver_config=params["source_receiver_config"],
        normalize_waveform=False,
        enable_plotting=enable_plotting,
        make_movie=False,
        plot_output_path=plot_output_path,
        **forward_options,
    )
    if identity is not None:
        simulation.observation_gain = identity
    simulation.amplitude_scale_mode = "fixed"
    simulation.reference_trace_scale = simulation.trace_scale
    return simulation


def _optional_stages(params):
    stages = {
        flag: optional_search_inputs(params, stage)
        for flag, stage in (
            ("velocity_contrast_search_enabled", "velocity_contrast"),
            ("gouge_thickness_search_enabled", "gouge_thickness"),
            ("joint_kinematic_search_enabled", "joint_kinematic"),
            ("density_search_enabled", "density_search"),
            ("post_impedance_thickness_search_enabled", "gouge_thickness"),
        )
        if params.get(flag)
    }
    if stages.keys() - {"post_impedance_thickness_search_enabled"}:
        stages["homogeneous_seed"] = {
            "damping_cm2_us": np.asarray(
                params["damping_initial_list"], dtype=float
            ).tolist(),
            "points_per_wavelength": params["points_per_wavelength"],
        }
    return stages
