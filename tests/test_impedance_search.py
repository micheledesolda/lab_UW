import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from test_effective_surface_modeler import _STF, _assembly

import local_optimization_FWI_velocity_1D as driver
from lab_uw.configuration.experiment import load_experiment
from lab_uw.inversion.candidates import material_candidates


class ImpedanceSearchGridTests(unittest.TestCase):
    def test_cartesian_grid_contains_every_material_combination(self):
        candidates = material_candidates(
            [0.18, 0.20], [0.0004, 0.0008], [2.0, 2.5, 3.0]
        )
        self.assertEqual(len(candidates), 12)
        self.assertIn((0.18, 0.0004, 2.0), candidates)
        self.assertIn((0.20, 0.0008, 3.0), candidates)

    def test_negative_damping_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "damping"):
            material_candidates([0.19], [-0.001], [2.5])


def test_impedance_dispatch_preserves_candidate_order_and_scores():

    params = load_experiment()["params"]
    params.update(
        parallel_cpu_reserve=0,
        min_velocity2simulate=0.25,
        max_velocity2simulate=0.65,
        frequency_cutoff=2.0,
        frequency_min=0.3,
        absorbing=False,
        embedding_mode="effective_surface",
        boundary_condition="free",
        source_injection="body_force",
        receiver_quantity="velocity",
        gain=1.75,
        source_receiver_config={"interpolation_radius_cells": 4},
        global_spectral_gamma=1.0,
        global_objective_taper_fraction=0.15,
    )
    clock = np.arange(0.0, 7.0, 0.025)
    pairs = [(0.39, 0.0002, 2.2), (0.36, 0.0, 1.9), (0.36, 0.0002, 2.2)]
    assembly = dict(_assembly(0.36), gouge_thickness_1=0.05, gouge_thickness_2=0.05)
    stf = _STF()
    window = np.flatnonzero((clock >= 3.0) & (clock <= 6.0))
    truth = driver.UltrasonicModeler()
    truth.forward_simulation(
        geometry_type="dds",
        observed_time=clock,
        observed_waveform=np.zeros_like(clock),
        stf_handler=stf,
        misfit_interval=window,
        assembly_dict=assembly,
        frequency_cutoff=2.0,
        minimum_velocity=0.25,
        maximum_velocity=0.65,
        maximum_damping=0.0002,
        points_per_wavelength=8,
        embedding_mode="effective_surface",
        boundary_condition="free",
        source_injection="body_force",
        receiver_quantity="velocity",
        store_wavefield=False,
        normalize_waveform=False,
        source_receiver_config=params["source_receiver_config"],
    )
    args = dict(
        candidates=pairs,
        observed_waveform=1.75 * truth.synthetic_waveform,
        observed_time=clock,
        stf_handler=stf,
        misfit_interval=window,
        assembly_dict=assembly,
        points_per_wavelength=8,
        stage_name="test",
    )
    serial, parallel = (
        driver._evaluate_impedance_material_grid(
            **args,
            params=dict(params, global_search_workers=workers),
        )
        for workers in (1, 2)
    )
    assert parallel == serial
    assert [
        (row["gouge_velocity"], row["gouge_damping"], row["gouge_density_g_cm3"])
        for row in parallel
    ] == pairs
    scores = [row["waveform_shape_misfit"] for row in parallel]
    assert np.isfinite(scores).all()
    assert len(set(scores)) == len(scores)


def test_homogeneous_trial_does_not_request_a_disabled_waveform(monkeypatch):

    simulate = Mock(return_value=SimpleNamespace(misfit=0.4))
    diagnostics = Mock(return_value={"recorded_vs_simulated_distance": 0.1})
    monkeypatch.setattr(driver, "run_dds_forward", simulate)
    monkeypatch.setattr(driver, "_write_global_best_spectra", diagnostics)
    params = load_experiment()["params"]

    assembly = _assembly(0.36)
    record = np.arange(6.0)
    window = np.arange(1, 5)
    result = driver.global_search_run(
        (record, record, None, window, params, assembly, None)
    )
    assert simulate.call_args.kwargs["enable_plotting"] is False
    assert simulate.call_args.kwargs["plot_output_path"] is None
    assert result[1] == 0.4 and result[4] == 0.1
    diagnostics.assert_called_once()


def _instrument_map_rendering(monkeypatch, renderer):
    draw = Mock()
    forward = Mock(
        return_value=SimpleNamespace(
            misfit=0.25,
            grid_handler=SimpleNamespace(dx=0.02),
            velocity_model_handler=SimpleNamespace(
                idx_dict={"gouge_1": np.arange(2), "gouge_2": np.arange(3)},
            ),
        )
    )
    monkeypatch.setattr(driver, renderer, draw)
    monkeypatch.setattr(driver, "run_dds_forward", forward)
    monkeypatch.setattr(
        driver,
        "_write_global_best_spectra",
        Mock(
            return_value={
                "recorded_vs_simulated_distance": 0.1,
            }
        ),
    )
    return draw, forward


@pytest.mark.parametrize(
    ("stage", "renderer", "seed"),
    [
        (
            "search_constant_time_velocity_contrast",
            "plot_velocity_contrast_search",
            {"homogeneous_velocity": 0.36},
        ),
        (
            "search_constant_total_gouge_thickness",
            "plot_gouge_thickness_search",
            {"fixed_velocity": 0.36},
        ),
        (
            "search_joint_constant_time_kinematics",
            "plot_joint_kinematic_search",
            {"homogeneous_velocity": 0.36},
        ),
        ("search_common_gouge_density", "plot_density_search", {}),
    ],
)
@pytest.mark.parametrize(
    ("preferences", "maps", "candidate"),
    [
        ({"l2norm_plot": False}, False, False),
        ({"l2norm_plot": True, "plot_objective_maps": False}, False, False),
        ({"l2norm_plot": False, "plot_objective_maps": True}, True, False),
        ({"l2norm_plot": False, "plot_candidate_waveforms": True}, False, True),
    ],
)
def test_optional_map_preference_controls_renderer_calls(
    stage,
    renderer,
    seed,
    preferences,
    maps,
    candidate,
    tmp_path,
    monkeypatch,
):

    draw, forward = _instrument_map_rendering(monkeypatch, renderer)
    params = load_experiment()["params"]
    params.pop("plot_objective_maps", None)
    params.update(
        global_search_workers=1,
        plot_waveform_comparisons=False,
        plot_candidate_waveforms=False,
        density_search_plot_all=True,
        joint_kinematic_plot_all=True,
    )
    params.update(preferences)
    result = getattr(driver, stage)(
        observed_waveform=np.ones(5),
        observed_time=np.arange(5),
        stf_handler=object(),
        misfit_interval=np.arange(1, 4),
        params=params,
        assembly_dict=dict(
            _assembly(0.36), gouge_thickness_1=0.05, gouge_thickness_2=0.05
        ),
        fixed_damping=0.0002,
        plot_output_path=tmp_path,
        save_plot=True,
        **seed,
    )
    assert result["best_misfit"] == 0.25
    assert draw.call_count == int(maps)
    assert forward.call_count > 1
    assert all(
        call.kwargs["enable_plotting"] == candidate
        for call in forward.call_args_list[:-1]
    )
    assert forward.call_args.kwargs["enable_plotting"] is False


class FakeModel:
    def forward_simulation(self, **options):
        self.trace_scale = options["fixed_trace_scale"]
        self.misfit = 0.25
        self.grid_handler = SimpleNamespace(dx=0.02)
        self.velocity_model_handler = SimpleNamespace(
            idx_dict={"gouge_1": np.arange(2), "gouge_2": np.arange(3)}
        )
        assert options["misfit_interval"].tolist() == [1, 2, 3]
        assert "normalization_interval" not in options


def test_joint_search_keeps_numeric_grid_when_figure_is_disabled(
    tmp_path,
    monkeypatch,
):
    draws = Mock()

    monkeypatch.setattr("lab_uw.modeling.modeler.UltrasonicModeler", FakeModel)
    monkeypatch.setattr(
        driver, "extended_dds_velocity_limits", Mock(return_value=(0.1, 0.6))
    )
    monkeypatch.setattr(
        driver,
        "plot_joint_kinematic_search",
        draws,
    )
    params = load_experiment()["params"]
    params.update(global_search_workers=1)
    assembly = dict(
        wave_type="_p",
        gouge_thickness_1=0.08,
        gouge_thickness_2=0.09,
        sample_dimensions=[1.0, 0.08, 1.0, 0.09, 1.0],
        side1_params={"velocity_p": 0.57, "h_grooves": 0.05},
        side2_params={"velocity_p": 0.57, "h_grooves": 0.05},
        central_params={"velocity_p": 0.60, "h_grooves": 0.05},
    )
    result = driver.search_joint_constant_time_kinematics(
        observed_waveform=np.ones(5),
        observed_time=np.arange(5),
        stf_handler=object(),
        misfit_interval=np.arange(1, 4),
        params=params,
        assembly_dict=assembly,
        homogeneous_velocity=0.18,
        fixed_damping=0.001,
        plot_output_path=tmp_path,
        save_plot=False,
    )
    np.testing.assert_array_equal(result["misfit_grid"], [[0.25]])
    assert not draws.called


def test_duplicate_homogeneous_seed_maps_preserve_forward_results(tmp_path):

    params = load_experiment()["params"]
    params.update(
        global_material_mode="kelvin_voigt_fixed_density",
        local_material_mode="kelvin_voigt_fixed_density",
        fixed_gouge_density_g_cm3=2.2,
        global_search_workers=1,
        velocity_contrast_search_enabled=True,
        velocity_initial_list=np.array([0.32, 0.32, 0.36]),
        damping_initial_list=np.array([0.0002, 0.0002, 0.0004]),
        impedance_velocity_values_cm_us=np.array([0.32, 0.36]),
        impedance_damping_values=np.array([0.0002, 0.0004]),
        points_per_wavelength=8,
        impedance_points_per_wavelength=8,
        minimum_SNR=0.0,
        min_velocity2simulate=0.18,
        max_velocity2simulate=0.65,
        frequency_cutoff=2.0,
        frequency_min=0.5,
        misfit_duration_us=2.0,
        absorbing=False,
        embedding_mode="effective_surface",
        boundary_condition="free",
        source_injection="body_force",
        receiver_quantity="velocity",
        gain=1.0,
        source_receiver_config={"interpolation_radius_cells": 4},
        plot_save_interval=1,
        plot_constitutive_maps=False,
        plot_waveform_comparisons=False,
        plot_candidate_waveforms=False,
    )
    time = np.arange(0.0, 8.0, 0.025)
    trace = np.sin(2 * np.pi * time) * np.exp(-((time - 4.0) ** 2))
    stf = _STF()
    results = []
    for maps in (False, True):
        assembly = dict(
            _assembly(0.36),
            gouge_thickness_1=0.05,
            gouge_thickness_2=0.05,
            steel_only_time_wave=2.5,
            rec_n=42,
            idx_wave=0,
        )
        out = tmp_path / str(maps)
        result = driver.global_search_homogeneus(
            trace,
            {"time_ax_waveform": time},
            "record",
            stf,
            dict(params, plot_objective_maps=maps, outdir_path_image=out),
            assembly,
        )
        assert bool(list(out.rglob("*.png"))) == maps
        results.append(result)

    off, on = results
    for key in off["homogeneous_search"]:
        np.testing.assert_array_equal(
            off["homogeneous_search"][key],
            on["homogeneous_search"][key],
        )
    assert len(on["homogeneous_search"]["objective"]) == 9
    for key in (
        "best_homogeneous_gouge_velocity",
        "homogeneous_best_misfit",
        "best_gouge_velocity",
        "best_gouge_damping",
    ):
        assert off[key] == on[key]
    np.testing.assert_array_equal(
        off["global_objective_list"],
        on["global_objective_list"],
    )
    a, b = off["simulation_handler"], on["simulation_handler"]
    np.testing.assert_array_equal(a.synthetic_waveform, b.synthetic_waveform)
    assert a.misfit == b.misfit
    assert a.trace_scale == b.trace_scale


if __name__ == "__main__":
    unittest.main()
