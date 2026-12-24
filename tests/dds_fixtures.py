"""Physical DDS geometry for synthetic acquisition sequences."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
from test_effective_surface_modeler import _assembly


def physical_assembly() -> dict:
    """Describe the three synthetic prisms with dimensions in cm."""
    base = dict(_assembly(0.36), steel_only_time_wave=2.5)
    base["mounted_sensors"] = {}
    base["physical_blocks"] = [
        dict(
            name=name,
            geometry=dict(
                geometry="rectangular_prism",
                z_cm=length,
                toothed_faces=["z-", "z+"] if name == "central" else ["z+"],
                tooth_height_cm=0.05,
                bonding_to_tips_cm=None if name == "central" else length,
            ),
            material=dict(rho=7.8, c_p=base[name + "_params"]["velocity_p"]),
        )
        for name, length in (("side1", 0.5), ("central", 0.8), ("side2", 0.5))
    ]
    return base


def sequence_records() -> pd.DataFrame:
    paired = pd.DataFrame(
        dict(
            Index=[10, 11, 12],
            records_na=[41, 47, 52],
            uw_idx=[1, 3, 6],
            time_s=[11.0, 12.0, 13.0],
            uw_time_s=[11.1, 12.1, 13.1],
            lt_ec_mm=[0.5, 0.5, 0.62],
            ec_disp_mm=[0.1, 0.1, 0.11],
            normal_stress_MPa=[4.0, 4.0, 4.0],
            shear_stress_MPa=[3.0, 3.0, 3.0],
        )
    )
    return paired


def anchor_records() -> pd.DataFrame:
    paired = pd.DataFrame(
        {
            "uw_idx": [0, 1, 2],
            "uw_time_s": [10.0, 11.0, 13.0],
            "time_s": [20.0, 21.0, 23.0],
            "Index": [40, 43, 49],
            "records_na": [40, 43, 49],
            "lt_ec_mm": [1.5, 2.5, 3.0],
            "ec_disp_mm": [0.0, 0.1, 0.2],
            "normal_stress_MPa": [4.0] * 3,
            "shear_stress_MPa": [1.0, 2.0, 3.0],
        }
    )
    return paired


def mechanical_pair(row: dict) -> pd.DataFrame:
    mechanics = pd.DataFrame(
        {
            "time_s": [11.0, 12.0],
            "records_na": [row["rec_n"], 99],
            "lt_ec_mm": [0.5, 0.5],
            "ec_disp_mm": [0.0, 0.0],
            "normal_stress_MPa": [4.0, 4.0],
            "shear_stress_MPa": [3.0, 3.0],
        }
    )
    return mechanics


def mechanical_record() -> SimpleNamespace:
    return SimpleNamespace(
        Index=0,
        records_na=42,
        uw_idx=0,
        time_s=11.0,
        lt_ec_mm=0.5,
        ec_disp_mm=0.1,
        normal_stress_MPa=4.0,
        shear_stress_MPa=3.0,
    )


def anchor_experiment(tmp_path, wave_type, explicit) -> tuple:
    from lab_uw.configuration.experiment import (
        DEFAULT_CONTROL_FILE,
        read_control_file,
        resolve_experiment,
    )

    document = read_control_file(DEFAULT_CONTROL_FILE)
    document["experiment"]["wave_type"] = wave_type
    params = resolve_experiment(
        document,
        control_path=DEFAULT_CONTROL_FILE,
    )["params"]
    params.update(
        outdir_path_l2norm=tmp_path,
        minimum_SNR=1.0,
        adaptive_noise_preselection={"enabled": True},
        misfit_duration_us=3.0,
        local_misfit_duration_us=1.5,
        direct_window_padding_us=0.0,
    )
    params["adaptive_inversion"].update(
        enabled=True,
        mode="independent",
        gate_enabled=False,
        signal_window_source="local",
        signal_window_us=explicit,
        noise_window_us=[0.0, 1.0],
    )
    side = dict(z_pzt2grove=1.0, h_grooves=0.0, velocity_p=1.0, velocity_s=1.0)
    assembly = dict(
        wave_type=wave_type,
        steel_only_time_wave=3.0,
        side1_params=side,
        side2_params=side,
        central_params=dict(z=1.0, h_grooves=0.0, velocity_p=1.0, velocity_s=1.0),
    )
    return params, assembly


def configure_sequence(params: dict) -> None:
    """Select the synthetic acquisition and optimizer settings in place."""
    params.update(
        global_material_mode="kelvin_voigt_fixed_density",
        local_material_mode="kelvin_voigt_fixed_density",
        fixed_gouge_density_g_cm3=2.2,
        minimum_SNR=1.0,
        frequency_min=0.5,
        frequency_cutoff=2.0,
        maxtime2simulate=8.0,
        min_velocity2simulate=0.18,
        max_velocity2simulate=0.65,
        absorbing=False,
        embedding_mode="effective_surface",
        boundary_condition="free",
        source_injection="body_force",
        receiver_quantity="velocity",
        source_receiver_config={"interpolation_radius_cells": 4},
        velocity_initial_list=np.array([0.32, 0.37]),
        damping_initial_list=np.array([0.0002, 0.0004]),
        impedance_velocity_values_cm_us=np.array([0.32, 0.36]),
        impedance_damping_values=np.array([0.0002, 0.0004]),
        impedance_points_per_wavelength=8,
        misfit_duration_us=2.0,
        local_misfit_duration_us=2.0,
        global_search_workers=1,
        global_spectral_gamma=0.0,
        local_spectral_gamma=0.0,
        global_objective_taper_fraction=0.0,
        local_objective_taper_fraction=0.0,
        plot_objective_maps=False,
        plot_constitutive_maps=False,
        plot_material_profiles=False,
        plot_waveform_comparisons=False,
        plot_candidate_waveforms=False,
        plot_local_convergence=False,
        plot_local_summary=False,
        local_spectral_diagnostics_enabled=False,
        spectral_diagnostics_enabled=False,
    )
    for key in (
        "mechanical_selection",
        "wave_difference_diagnostic",
        "mechanical_selection_inspection",
        "source_gain_scan",
    ):
        params[key]["enabled"] = False
    params["adaptive_noise_preselection"] = dict(
        enabled=True,
        export_only=False,
        plot_comparisons=False,
    )
    params["adaptive_inversion"].update(
        enabled=True,
        mode="sequential",
        signal_window_us=[3.0, 6.0],
        noise_window_us=[0.0, 1.0],
        first_max_iterations=1,
        update_max_iterations=1,
        require_verified_reference=False,
        plot_gate_updates=False,
        plot_gate_reused_records=False,
        output_subdirectory=None,
        gate_enabled=True,
    )
    params["local_optimizer"]["parameterization"] = "velocity_damping"
