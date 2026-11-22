"""Prepare DDS inputs and compose the numerical forward."""

from math import ceil

import numpy as np

from lab_uw.configuration.experiment import select_uw_files
from lab_uw.data_io.calibrated_source import load_source
from lab_uw.data_io.data_io import (
    BlockMetadataHandler, MechanicalDataHandler, UltrasonicDataHandler,
)
from lab_uw.data_io.paths import ProjectPaths
from lab_uw.execution.selection import preprocessing_waveform_count
from lab_uw.modeling.geometry import compute_dds_travel_time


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

    source = UltrasonicDataHandler.read_stf_hdf5(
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
    """Read mechanics and UW synchronization indices."""
    mechanical, _, peaks = MechanicalDataHandler.find_and_load(
        configuration["mechanical_directory"], configuration["mechanical_file"]
    )
    return mechanical, peaks


def prepare_dds_assembly(configuration):
    """Read the block geometry before any record-specific update."""
    side1, side2, central = BlockMetadataHandler.load_blocks_metadata(
        configuration["blocks_metadata"], configuration["blocks"],
    )
    wave_type = configuration["wave_type"]
    velocity_key = "velocity" + wave_type
    assembly = {
        "side1_params": side1,
        "side2_params": side2,
        "central_params": central,
        "wave_type": wave_type,
        "transmitter_position": side1["z_pzt2grove"],
        "receiver_position": side2["z_pzt2grove"],
        "embedding_mode": configuration["params"]["embedding_mode"],
        velocity_key: side1[velocity_key],
    }
    assembly["steel_only_time_wave"] = compute_dds_travel_time(assembly)
    return assembly


def iter_dds_files(
    configuration, mechanical, sync_peaks, *,
    steel_only_time, source_calibration,
):
    """Yield (sync index, path, UW handler, mechanical slice) per file.

    The index comes from the complete sorted UW directory. The handler
    owns the preprocessed data and axes. No record selection or output
    publication takes place here.
    """
    params = configuration["params"]
    paths = ProjectPaths.from_base(configuration["base_directory"])
    files = paths.list_files(configuration["uw_directory"])
    count = preprocessing_waveform_count(params)
    for index, path in select_uw_files(files, configuration["uw_files"]):
        print(path.name.split(".")[0])
        start, stop = sync_peaks[2 * index], sync_peaks[2 * index + 1]
        segment = mechanical.iloc[start:stop].copy()
        if count:
            step = max(1, ceil(len(segment) / count))
            segment = segment.iloc[::step].reset_index(drop=True)

        traces = UltrasonicDataHandler.read_tsv(path)
        traces.remove_mean().downsample_waveforms(count)
        band = dict(
            freqmin=params["frequency_min"],
            freqmax=params["frequency_cutoff"],
        )
        if source_calibration is not None:
            traces.bandpass(
                **band,
                order=int(source_calibration.get("filter_order") or 4),
            )
        traces.truncate_time(params["maxtime2simulate"])
        traces.zero_before(steel_only_time / 5)
        if source_calibration is None:
            traces.bandpass(**band)
        yield index, path, traces, segment


def run_dds_forward(
    assembly, observed_waveform, observed_time, stf_handler, misfit_interval,
    params, *, velocity_limits, maximum_damping, points_per_wavelength,
    normalize_waveform, enable_plotting, plot_output_path,
    store_wavefield=False, **forward_options,
):
    """Run DDS with the caller's resolved limits and waveform policy.

    Times are in µs, velocities in cm/µs and damping in cm²/µs.
    Return the modeler with its grid, trace and optional field.
    """
    from lab_uw.modeling.modeler import UltrasonicModeler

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
        normalize_waveform=normalize_waveform,
        enable_plotting=enable_plotting,
        make_movie=False,
        plot_output_path=plot_output_path,
        **forward_options,
    )
    return simulation
