"""Versioned DDS control fields and physical block selection."""


# Field kinds describe the accepted JSON, without experiment defaults.
def _fields(**kinds):
    return {field: kind for kind, names in kinds.items()
            for field in names.split()}


PROFILE_PARAMS = {
    "velocity_values_cm_us": "velocity_initial_list",
    "impedance_velocity_values_cm_us": "impedance_velocity_values_cm_us",
    "damping_values_cm2_us": "damping_initial_list",
    "impedance_damping_values_cm2_us": "impedance_damping_values",
    "impedance_density_values_g_cm3": "impedance_density_values_g_cm3",
    "minimum_velocity_cm_us": "min_velocity2simulate",
    "maximum_velocity_cm_us": "max_velocity2simulate",
    "waveform_duration_us": "maxtime2simulate",
    "frequency_min_mhz": "frequency_min",
    "frequency_cutoff_mhz": "frequency_cutoff",
    "misfit_duration_us": "misfit_duration_us",
    "local_misfit_duration_us": "local_misfit_duration_us",
}
PROFILE = {
    **_fields(
        grid="""
            velocity_values_cm_us impedance_velocity_values_cm_us
            damping_values_cm2_us impedance_damping_values_cm2_us
            impedance_density_values_g_cm3
        """,
        number="""
            waveform_duration_us frequency_min_mhz frequency_cutoff_mhz
            misfit_duration_us
        """,
        optional_number="minimum_velocity_cm_us maximum_velocity_cm_us",
        duration="local_misfit_duration_us",
        optional_text="uw_basename",
    ),
    "source": _fields(
        number="gain source_amplitude stf_truncate_us",
        integer="stf_cycle_index",
        text=(
            "stf_machine stf_experiment stf_name gain_provenance "
            "instrument_configuration excitation"
        ),
        path="stf_h5_path calibrated_source_path",
    ),
}
EXPERIMENT = _fields(
    text="machine_name experiment_name wave_type side1 central side2",
    names="blocks",
    selection="uw_files",
    optional_text="mechanical_file tx_sensor rx_sensor",
    path="base_directory uw_directory mechanical_directory blocks_metadata blocks_file",
)
EXPERIMENT["synchronization"] = {
    **_fields(number="threshold_v tolerance_s", text="nominal_unit"),
    "offsets_s": {"Ch:1": "number", "Ch:2": "number"},
    "wave_types": {"Ch:1": "text", "Ch:2": "text"},
}
_SOURCE_RECEIVER = _fields(
    integer=(
        "interpolation_radius_cells source_radius_cells "
        "receiver_radius_cells"
    ),
    number="""
        source_extension_cm receiver_extension_cm
        source_position_cm receiver_position_cm
    """,
    text="""
        spatial_normalization source_normalization receiver_normalization
        spatial_boundary_mode
    """,
)
_TEETH = _fields(
    integer="fft_padding_factor time_oversampling",
    number="periodic_tail_factor",
    numbers="lateral_offsets_mm",
    boolean="use_bank_metal_properties",
)
SECTIONS = {
    "preprocessing": _fields(
        optional_integer="num_waveform2process", number="minimum_SNR",
    ),
    "forward": {
        **_fields(
            boolean="absorbing",
            text="embedding_mode thickness_column",
            optional_text=(
                "boundary_condition source_injection "
                "receiver_quantity"
            ),
            integer="points_per_wavelength",
        ),
        "source_receiver_config": _SOURCE_RECEIVER,
    },
    "global_search": {
        **_fields(
            text="global_material_mode",
            boolean="""
                compare_elastic_material
                post_impedance_thickness_search_enabled
                density_search_enabled
                velocity_contrast_search_enabled gouge_thickness_search_enabled
                joint_kinematic_search_enabled velocity_contrast_plot_all
                gouge_thickness_plot_all joint_kinematic_plot_all
                density_search_plot_all teeth_bank_enabled
                teeth_continuous_enabled
            """,
            number="""
                direct_window_padding_us global_spectral_gamma
                global_objective_taper_fraction
                gouge_thickness_tie_relative_tolerance
                fixed_gouge_density_g_cm3
            """,
            integer="""
                impedance_points_per_wavelength
                velocity_contrast_points_per_wavelength
                gouge_thickness_points_per_wavelength
                joint_kinematic_points_per_wavelength
                density_search_points_per_wavelength
            """,
            grid="""
                velocity_contrast_log_values gouge_thickness_offset_mm_values
                joint_kinematic_log_values joint_kinematic_offset_mm_values
                gouge_density_values_g_cm3
            """,
        ),
        "teeth_bank": {
            **_TEETH,
            **_fields(
                path="directory", text="frequency_interpolation",
                integers="material_indices", interval="misfit_interval_us",
            ),
        },
        "teeth_continuous": {
            **_TEETH,
            **_fields(
                path="model_directory",
                text="""
                    backend bulk_damping_law frequency_evaluation
                    multiprocessing_start_method
                """,
                interval="misfit_interval_us",
                number="frequency_step_mhz",
                integer=(
                    "workers blas_threads cache_materials "
                    "full_refinement_top_k"
                ),
                boolean="plot_all_candidates",
                grid="""
                    density_values_g_cm3 velocity_values_cm_us poisson_values
                    bulk_damping_values_cm2_us
                """,
                materials="materials",
            ),
        },
    },
    "local_inversion": {
        **_fields(
            boolean="run_local_inversion local_retain_wavefield",
            integer="n_iterations",
            number="""
                local_spectral_gamma local_objective_taper_fraction
                reduce_factor
                local_velocity_step_fraction local_damping_step_fraction
                local_velocity_step_threshold_fraction
                local_damping_step_threshold_fraction local_misfit_threshold
            """,
            text="local_update_strategy local_material_mode",
        ),
        "local_optimizer": _fields(
            boolean="enabled",
            integer=(
                "memory backtracks expansions weak_cycles "
                "checkpoint_search_history"
            ),
            text="parameterization",
            selection="active_parameters",
            optional_number="stopping_gain_absolute stopping_gain_relative",
            interval="density_bounds_g_cm3",
            number="""
                initial_fraction armijo backtrack_factor expansion_factor
                lbfgs_initial_alpha recovery_gain_absolute recovery_gain_relative
                projected_gradient_tolerance material_scale_floor
                bound_projection_tolerance curvature_absolute_tolerance
                curvature_relative_tolerance descent_direction_tolerance
                direction_norm_floor velocity_lower_bound_fraction
                forward_consistency_rtol forward_consistency_atol
            """,
        ),
        "adaptive_inversion": _fields(
            boolean="""
                enabled gate_enabled plot_gate_updates
                plot_gate_reused_records require_verified_reference
            """,
            text="mode initial_model gate_metric signal_window_source",
            optional_text="output_subdirectory",
            optional_number="velocity_lower_bound_m_s",
            interval="signal_window_us noise_window_us",
            integer="""
                minimum_signal_samples gate_calibration_records
                gate_confirm_records first_max_iterations update_max_iterations
            """,
            number="""
                independent_lower_bound_fraction minimum_signal_energy
                noise_end_us gate_noise_quantile gate_noise_factor
                gate_fallback_noise_multiplier gate_strong_factor
            """,
        ),
    },
    "diagnostics": {
        **_fields(
            boolean="""
                diagnostic_plot_only spectral_diagnostics_enabled
                local_spectral_diagnostics_enabled
            """,
        ),
        "wave_difference_diagnostic": _fields(
            boolean="enabled only noise_enabled plot_comparisons",
            interval="window_us noise_window_us",
            optional_number="spectral_gamma taper_fraction",
            number="noise_end_us",
        ),
        "mechanical_selection_inspection": _fields(
            boolean="enabled only save_pdf spectral_remove_mean",
            interval="window_us",
            number="processing_memory_mb spectral_taper_fraction",
            optional_number="spectrum_max_mhz",
            optional_text="output_subdirectory",
            integer="""
                processing_block_rows map_max_columns map_max_rows
                number_of_example_waveforms number_of_overlay_waveforms dpi
                spectral_zero_padding_factor
            """,
        ),
        "adaptive_noise_preselection": _fields(
            boolean="enabled export_only plot_comparisons", path="input_npz",
        ),
        "source_gain_scan": _fields(
            boolean="enabled plot_maps export_only",
            records="record_numbers",
            integer="velocity_points damping_points points_per_wavelength",
            interval="window_us",
            grid="""
                gain_values velocity_values_cm_us damping_values_cm2_us
                density_values_g_cm3
            """,
        ),
    },
    "restart": {
        "resume_from_pickle": "boolean",
        "local_restart": _fields(
            boolean="enabled reuse_last_step_limits",
            integer="additional_iterations",
            optional_integer="rec_n",
            path="pickle_path output_directory",
            interval="misfit_interval_us",
        ),
    },
    "parallelism": _fields(
        integer=(
            "parallel_cpu_reserve local_anchor_stride "
            "local_records_per_worker"
        ),
        optional_integer="global_search_workers local_inversion_workers",
    ),
    "output": _fields(
        text="outfolder_name",
        boolean="""
            l2norm_plot plot_objective_maps plot_candidate_waveforms
            plot_waveform_comparisons plot_material_profiles
            plot_local_convergence plot_local_summary plot_constitutive_maps
        """,
        numbers="objective_map_levels",
        integer="plot_save_interval movie_save_interval",
        path="results_directory images_directory",
    ),
}
MECHANICAL = _fields(
    boolean="enabled reselect", interval="time_interval_s",
    path="selection_file",
)


# Version 2 groups the controls used to decide which records to process.
# Advanced fields retain the same types and names in both layouts.
RECORD_SELECTION = {
    "mechanical": _fields(
        text="mode", interval="interval_s", path="saved_interval_file",
    ),
    "inspection": {
        "mode": "text",
        **{key: kind for key, kind in
           SECTIONS["diagnostics"]["mechanical_selection_inspection"].items()
           if key not in {"enabled", "only"}},
    },
    "preselection": _fields(
        text="mode", boolean="save_figures", path="input_npz",
    ),
    "consecutive_comparison": {
        **_fields(text="mode", boolean="save_figures"),
        **{key: kind for key, kind in
           SECTIONS["diagnostics"]["wave_difference_diagnostic"].items()
           if key not in {"enabled", "only", "plot_comparisons"}},
    },
    "adaptive_runner": SECTIONS["local_inversion"]["adaptive_inversion"],
}


def control_schema(document):
    """Select the versioned control layout before parsing paths."""
    schema = {
        **SECTIONS,
        "experiment": EXPERIMENT,
        "format_version": "integer",
        "profiles": {name: PROFILE for name in ("common", "_s", "_p")},
        "mechanical_selection": MECHANICAL,
    }
    if isinstance(document, dict) and "format_version" in document:
        version = document["format_version"]
        if type(version) is not int or version not in (1, 2):
            raise ValueError("Unsupported control format_version (1 or 2)")
    else:
        version = 1
    if version == 2:
        schema.pop("mechanical_selection")
        schema["record_selection"] = RECORD_SELECTION
        schema["local_inversion"] = {
            key: kind
            for key, kind in SECTIONS["local_inversion"].items()
            if key != "adaptive_inversion"
        }
        schema["diagnostics"] = {
            key: kind
            for key, kind in SECTIONS["diagnostics"].items()
            if key
            not in {
                "mechanical_selection_inspection",
                "adaptive_noise_preselection",
                "wave_difference_diagnostic",
            }
        }
    return schema, version


REQUIRED_RUNTIME = (
    "embedding_mode",
    "absorbing",
    "boundary_condition",
    "source_injection",
    "receiver_quantity",
    "points_per_wavelength",
    "source_receiver_config",
    "gain",
    "gain_provenance",
    "instrument_configuration",
    "excitation",
    "num_waveform2process",
    "minimum_SNR",
    "direct_window_padding_us",
    "local_spectral_gamma",
    "local_objective_taper_fraction",
    "run_local_inversion",
    "n_iterations",
    "local_optimizer",
    "adaptive_inversion",
    "diagnostic_plot_only",
    "local_retain_wavefield",
    "local_spectral_diagnostics_enabled",
    "plot_save_interval",
    "movie_save_interval",
    "l2norm_plot",
    "local_anchor_stride",
    "local_records_per_worker",
)


def block_selection(experiment, paths):
    if "blocks" in experiment:
        if len(experiment["blocks"]) != 3 or any(
            key in experiment for key in ("side1", "central", "side2", "blocks_file")
        ):
            raise ValueError("Expected three unambiguous block identifiers")
        left, right, central = experiment["blocks"]
        return dict(
            side1=left,
            side2=right,
            central=central,
            blocks_file=experiment.get("blocks_metadata")
            or paths.base_dir / "metadata/blocks_metadata.json",
        )
    keys = ("side1", "central", "side2", "blocks_file")
    if not all(experiment.get(k) for k in keys):
        raise ValueError("Missing block identifiers or blocks_file")
    if "blocks_metadata" in experiment:
        raise ValueError("Ambiguous block catalog")
    return {key: experiment[key] for key in keys}
