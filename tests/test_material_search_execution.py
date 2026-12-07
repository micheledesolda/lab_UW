"""Checks at the receiver-trial and diagnostic rendering boundaries."""

from types import SimpleNamespace

import numpy as np
import pytest
from test_calibrated_gain import gain_case as r035_gain_case  # noqa: F401

import local_optimization_FWI_velocity_1D as driver
from lab_uw.configuration.experiment import load_experiment
from lab_uw.inversion.optimizer import make_optimizer
from lab_uw.inversion.parameters import settings


@pytest.mark.parametrize("invert_density", [False, True])
def test_material_search_continues_with_same_trial_policy(invert_density):
    params = load_experiment()["params"]
    params["local_material_mode"] = (
        "kelvin_voigt_variable_density" if invert_density
        else "kelvin_voigt_fixed_density"
    )
    params["local_optimizer"].update(
        parameterization="modulus_viscosity",
        density_bounds_g_cm3=[1.0, 4.0], backtrack_factor=0.7,
        expansion_factor=1.7, lbfgs_initial_alpha=0.8,
    )
    policy = settings(params)
    region = np.array([1, 2])
    velocity = np.array([0.3, 0.27, 0.26])
    damping = np.array([0.0, 0.003, 0.002])
    density = np.array([5.0, 2.0, 2.7])

    def create(v, a, rho, resume=None):
        return make_optimizer(
            policy, v, a, region, np.full(3, 0.15), np.full(3, 0.35),
            True, True, density_model=rho, density_regions=np.array([2]),
            resume=resume,
        )

    def step(optimizer, v, a, rho):
        trials = []
        if invert_density:
            optimizer.set_density_gradient(rho, 2 * (rho - 2.1))

        def evaluate(v_trial, a_trial, rho_trial=rho):
            trials.append((v_trial.copy(), a_trial.copy(), rho_trial.copy()))
            assert rho_trial[0] == 5.0 and rho_trial[1] == 2.0
            assert v_trial[0] == 0.3 and a_trial[0] == 0.0
            score = np.sum((v_trial[region] - 0.22)**2 + a_trial[region]**2)
            if invert_density:
                score += (rho_trial[2] - 2.1)**2
            return None, None, {"total": score}

        args = (rho,) if invert_density else ()
        score = evaluate(v, a, *args)[2]["total"]
        result = optimizer.search(v, a, 2 * (v - 0.22), 2 * a,
                                  score, evaluate)
        assert result["misfit"] < score
        return result, np.asarray(trials)

    optimizer = create(velocity, damping, density)
    first, _ = step(optimizer, velocity, damping, density)
    optimizer.observe(accepted=True, best_misfit=first["misfit"], iteration=1)
    checkpoint = optimizer.finish("budget_exhausted", 0, 0, 0, 0)
    accepted = (
        first["velocity"], first["damping"], first.get("density", density)
    )
    resumed = create(*accepted, resume=checkpoint["continuation"])
    actual, actual_trials = step(resumed, *accepted)
    expected, expected_trials = step(optimizer, *accepted)
    np.testing.assert_array_equal(actual_trials, expected_trials)
    assert actual["misfit"] == expected["misfit"]
    assert actual["selected"] == expected["selected"]


def test_joint_search_keeps_numeric_grid_when_figure_is_disabled(
    tmp_path, monkeypatch,
):
    draws = []

    class FakeModel:
        def forward_simulation(self, **options):
            self.misfit = 0.25
            self.grid_handler = SimpleNamespace(dx=0.02)
            self.velocity_model_handler = SimpleNamespace(
                idx_dict={"gouge_1": np.arange(2), "gouge_2": np.arange(3)}
            )
            assert options["misfit_interval"].tolist() == [1, 2, 3]
            assert "normalization_interval" not in options

    monkeypatch.setattr("lab_uw.modeling.modeler.UltrasonicModeler", FakeModel)
    monkeypatch.setattr(
        driver, "extended_dds_velocity_limits", lambda *_: (0.1, 0.6)
    )
    monkeypatch.setattr(
        driver, "plot_joint_kinematic_search",
        lambda *args: draws.append(args),
    )
    params = load_experiment()["params"]
    params.update(global_search_workers=1)
    assembly = dict(
        wave_type="_p", gouge_thickness_1=0.08, gouge_thickness_2=0.09,
        sample_dimensions=[1.0, 0.08, 1.0, 0.09, 1.0],
        side1_params={"velocity_p": 0.57, "h_grooves": 0.05},
        side2_params={"velocity_p": 0.57, "h_grooves": 0.05},
        central_params={"velocity_p": 0.60, "h_grooves": 0.05},
    )
    result = driver.search_joint_constant_time_kinematics(
        observed_waveform=np.ones(5), observed_time=np.arange(5),
        stf_handler=object(), misfit_interval=np.arange(1, 4), params=params,
        assembly_dict=assembly, homogeneous_velocity=0.18,
        fixed_damping=0.001, plot_output_path=tmp_path, save_plot=False,
    )
    np.testing.assert_array_equal(result["misfit_grid"], [[0.25]])
    assert draws == []


def test_impedance_dispatch_preserves_candidate_order_and_scores():
    from test_effective_surface_modeler import _assembly, _STF

    params = load_experiment()["params"]
    params.update(
        parallel_cpu_reserve=0, min_velocity2simulate=.25,
        max_velocity2simulate=.65, frequency_cutoff=2., frequency_min=.3,
        absorbing=False, embedding_mode="effective_surface",
        boundary_condition="free", source_injection="body_force",
        receiver_quantity="velocity", normalize_waveform=True,
        source_receiver_config={"interpolation_radius_cells": 4},
        global_spectral_gamma=1., global_objective_taper_fraction=.15,
    )
    clock = np.arange(0., 7., .025)
    pairs = [(.39, .0002, 2.2), (.36, 0., 1.9), (.36, .0002, 2.2)]
    assembly = dict(_assembly(.36), gouge_thickness_1=.05,
                    gouge_thickness_2=.05)
    stf = _STF()
    window = np.flatnonzero((clock >= 3.) & (clock <= 6.))
    truth = driver.UltrasonicModeler()
    truth.forward_simulation(
        geometry_type="dds", observed_time=clock,
        observed_waveform=np.zeros_like(clock), stf_handler=stf,
        misfit_interval=window, assembly_dict=assembly,
        frequency_cutoff=2., minimum_velocity=.25, maximum_velocity=.65,
        maximum_damping=.0002, points_per_wavelength=8,
        embedding_mode="effective_surface", boundary_condition="free",
        source_injection="body_force", receiver_quantity="velocity",
        store_wavefield=False, normalize_waveform=False,
        source_receiver_config=params["source_receiver_config"],
    )
    args = dict(
        candidates=pairs, observed_waveform=1.75 * truth.synthetic_waveform,
        observed_time=clock, stf_handler=stf, misfit_interval=window,
        assembly_dict=assembly, points_per_wavelength=8, stage_name="test",
    )
    serial, parallel = (
        driver._evaluate_impedance_material_grid(
            **args, params=dict(params, global_search_workers=workers),
        )
        for workers in (1, 2)
    )
    assert parallel == serial
    assert [
        (row["gouge_velocity"], row["gouge_damping"],
         row["gouge_density_g_cm3"])
        for row in parallel
    ] == pairs
    scores = [row["waveform_shape_misfit"] for row in parallel]
    assert np.isfinite(scores).all()
    assert len(set(scores)) == len(scores)


@pytest.mark.parametrize(
    ("mode", "coordinates", "calibrated"),
    [
        ("kelvin_voigt_fixed_density", "velocity_damping", False),
        ("kelvin_voigt_variable_density", "modulus_viscosity", False),
        ("elastic", "modulus_viscosity", False),
        ("elastic", "velocity_damping", True),
    ],
)
def test_physical_modes_with_dds_forward_and_restart(
    mode, coordinates, calibrated, request, tmp_path, monkeypatch,
):
    import pickle
    from functools import partial
    from unittest.mock import Mock

    import pandas as pd
    from test_effective_surface_modeler import _STF, _assembly

    from lab_uw.data_io.adaptive_results import (
        build_global_result_row,
        build_local_result_row,
        load_pickle_stream,
        restore_checkpoint_runtime,
        restore_local_continuation_state,
    )
    from lab_uw.execution.local import local_refine_waveform
    from lab_uw.inversion.parameters import (
        pure_gouge_indices,
        require_checkpoint_policy,
    )
    from lab_uw.modeling.geometry import extended_dds_velocity_limits
    from lab_uw.workflows import continuation, dds

    params = load_experiment()["params"]
    params.update(
        global_material_mode=mode, local_material_mode=mode,
        frequency_cutoff=2., frequency_min=.5, minimum_SNR=0.,
        min_velocity2simulate=.18, max_velocity2simulate=.65,
        absorbing=False, embedding_mode="effective_surface",
        boundary_condition="free", source_injection="body_force",
        receiver_quantity="velocity", normalize_waveform=not calibrated,
        source_receiver_config={"interpolation_radius_cells": 4},
        velocity_initial_list=np.array([.32, .37]),
        damping_initial_list=np.array([.0002, .0004]),
        impedance_velocity_values_cm_us=np.array([.32, .36]),
        impedance_damping_values=np.array([.0002, .0004]),
        impedance_density_values_g_cm3=np.array([2., 2.6]),
        fixed_gouge_density_g_cm3=2.2, impedance_points_per_wavelength=8,
        misfit_duration_us=2., local_misfit_duration_us=2.,
        global_search_workers=1, n_iterations=1,
        global_spectral_gamma=0., local_spectral_gamma=0.,
        global_objective_taper_fraction=0., local_objective_taper_fraction=0.,
        plot_save_interval=999, movie_save_interval=999,
        outdir_path_image=tmp_path, outdir_path_l2norm=tmp_path,
        local_spectral_diagnostics_enabled=False,
        mechanical_selection={"enabled": False},
        mechanical_selection_inspection={"enabled": False},
        wave_difference_diagnostic={"enabled": False},
        plot_local_summary=False,
    )
    params["adaptive_inversion"]["enabled"] = False
    params["adaptive_noise_preselection"]["enabled"] = False
    params["local_optimizer"].update(
        parameterization=coordinates, density_bounds_g_cm3=[1.8, 3.2],
    )
    if mode.endswith("fixed_density"):
        params.update(
            compare_elastic_material=True, plot_save_interval=1,
            plot_constitutive_maps=False, plot_candidate_waveforms=False,
            plot_objective_maps=False, plot_waveform_comparisons=False,
            plot_material_profiles=False, plot_local_convergence=False,
        )
    legacy = Mock(side_effect=AssertionError("Unrequested preliminary grid"))
    monkeypatch.setattr(driver, "global_search_run", legacy)
    base = dict(_assembly(.36), steel_only_time_wave=2.5)
    paired = pd.DataFrame([dict(
        Index=0, records_na=42, uw_idx=1, time_s=11., uw_time_s=11.1,
        rgt_lt_mm=.5, ec_disp_mm=.1,
        normal_stress_MPa=4., shear_stress_MPa=3.,
    )])
    pair, = paired.itertuples(index=False)
    assembly = dict(base)
    driver.update_assembly_dict_with_mech_data(assembly, pair)
    time = np.arange(0., 8., .025)
    metadata = {"time_ax_waveform": time}
    stf = _STF()
    if calibrated:
        _, _, source, _ = request.getfixturevalue("r035_gain_case")
        stf, _ = source(.5)
    elastic = mode == "elastic"
    damping = 0. if elastic else .00033
    density = 2.2 if mode.endswith("fixed_density") else 2.36
    target = driver._assembly_with_common_gouge_material(
        assembly, params, gouge_velocity=.348,
        gouge_damping=damping, gouge_density=density,
    )
    window = driver.global_direct_window(
        time, assembly, params, driver.predict_event_windows,
    )
    truth = dds.run_dds_forward(
        target, np.zeros_like(time), time, stf, window, params,
        velocity_limits=extended_dds_velocity_limits(params, target),
        maximum_damping=damping, points_per_wavelength=8,
        normalize_waveform=False, enable_plotting=False, plot_output_path=None,
    )
    observed = truth.synthetic_waveform * (1. if calibrated else 1.4)
    data = np.stack([observed, observed])
    winner = driver.global_search_homogeneus(
        observed, metadata, "synthetic", stf, params, assembly,
    )
    legacy.assert_not_called()
    if mode.endswith("fixed_density"):
        from copy import deepcopy

        assert not list(tmp_path.rglob("*.png"))
        graphics = dict(
            params, plot_save_interval=1, plot_candidate_waveforms=False,
            plot_constitutive_maps=True, plot_waveform_comparisons=False,
            outdir_path_image=tmp_path / "graphics",
        )
        plotted = driver.global_search_homogeneus(
            observed, metadata, "synthetic", stf, graphics,
            deepcopy(assembly),
        )
        original_scores = winner["impedance_material_result"]["coarse"]
        for key, values in original_scores.items():
            np.testing.assert_array_equal(
                plotted["impedance_material_result"]["coarse"][key], values,
            )
        before = winner["simulation_handler"]
        after = plotted["simulation_handler"]
        np.testing.assert_array_equal(
            before.synthetic_waveform, after.synthetic_waveform,
        )
        assert before.misfit == after.misfit
        assert before.trace_scale == after.trace_scale
        assert list((tmp_path / "graphics").rglob("*.png"))
        assert not list((tmp_path / "graphics").rglob("all_forward"))
    if params.get("compare_elastic_material"):
        diagnostic = winner["elastic_material_result"]["coarse"]
        assert np.all(diagnostic["gouge_damping_list"] == 0.)
        assert winner["selected_material_model"] == mode
    model = winner["simulation_handler"]
    contract = winner["global_material_search"]
    assert contract["mode"] == mode
    assert contract["axes"]["damping_cm2_us"] == (
        [0.] if elastic else [.0002, .0004]
    )
    assert contract["axes"]["density_g_cm3"] == (
        [2.2] if mode.endswith("fixed_density") else [2., 2.6]
    )
    result = winner[
        "elastic_material_result" if elastic else "impedance_material_result"
    ]["coarse"]
    score = result["waveform_shape_misfit_list"]
    best = int(np.argmin(score))
    assert model.misfit == pytest.approx(score[best], abs=1e-12)
    for key in ("gouge_velocity", "gouge_damping", "gouge_density"):
        suffix = "_g_cm3" if key.endswith("density") else ""
        key_list = key + "_list" + suffix
        assert assembly[f"{key}_1"] == result[key_list][best]
    global_row = build_global_result_row(winner, assembly, stf, params)
    assert global_row["local_material_selection"]["coordinates"] == coordinates
    assert global_row["uw_acquisition_time_s"] == 11.1
    assert global_row["mechanical_sample_time_s"] == 11.
    seed_density = model.velocity_model_handler.density_array.copy()
    pure = pure_gouge_indices(model.velocity_model_handler.idx_dict)
    fixed = np.setdiff1d(np.arange(len(seed_density)), pure)

    if elastic:
        from lab_uw.inversion.optimizer import DensityOptimizer

        search = DensityOptimizer.search

        def check_trials(self, v, a, gv, ga, score, evaluate):
            assert not self.active[1]
            assert not np.any(a)

            def check(vv, aa, rho):
                assert not np.any(aa)
                return evaluate(vv, aa, rho)

            return search(self, v, a, gv, ga, score, check)

        monkeypatch.setattr(DensityOptimizer, "search", check_trials)

    result = local_refine_waveform("synthetic", params, assembly, model, stf)
    assert model.local_inversion_history[-1]["accepted"]
    assert model.local_inversion_history[-1]["iteration"] == 1
    density_after = model.velocity_model_handler.density_array
    np.testing.assert_array_equal(density_after[fixed], seed_density[fixed])
    if mode.endswith("fixed_density"):
        np.testing.assert_array_equal(density_after, seed_density)
    else:
        assert np.any(density_after[pure] != seed_density[pure])
    if elastic:
        assert not np.any(model.velocity_model_handler.damping_array)
    assert model.trace_scale == (
        1. if calibrated else pytest.approx(1.4, rel=.25)
    )
    local_row = build_local_result_row(42, assembly, model, result)
    assert local_row["uw_acquisition_time_s"] == 11.1
    assert local_row["mechanical_sample_time_s"] == 11.
    saved = local_row["local_continuation_state"]
    assert local_row["local_material_selection"]["mode"] == mode
    rebuild_inputs = dict(
        global_row=global_row, saved_row=global_row, paired_row=pair,
        observed_waveform_data=data, waveform_metadata=metadata,
        stf_handler=stf, params=params, base_assembly=base,
    )
    changed_mode = (
        "kelvin_voigt_variable_density" if mode.endswith("fixed_density")
        else "kelvin_voigt_fixed_density"
    )
    incompatible_local = dict(params, local_material_mode=changed_mode)
    with pytest.raises(ValueError, match="Local material contract differs"):
        require_checkpoint_policy(saved, incompatible_local)
    with pytest.raises(ValueError, match="Local material contract differs"):
        require_checkpoint_policy({}, params)
    if elastic:
        bad_damping = saved["damping_array"].copy()
        bad_damping[pure[0]] = 1.e-10
        with pytest.raises(ValueError, match="exactly zero damping"):
            require_checkpoint_policy(
                dict(saved, damping_array=bad_damping), params,
            )
    _, rebuilt = continuation.rebuild_saved_model(**rebuild_inputs)
    restore_local_continuation_state(rebuilt, saved)
    assert restore_checkpoint_runtime(rebuilt, saved, observed, time)
    np.testing.assert_array_equal(
        rebuilt.velocity_model_handler.density_array, density_after,
    )
    incompatible = dict(params, impedance_velocity_values_cm_us=[.31, .35])
    with pytest.raises(ValueError, match="Global material contract differs"):
        continuation.rebuild_saved_model(**dict(rebuild_inputs, params=incompatible))

    if mode.endswith("fixed_density"):
        ordinary = tmp_path / "ordinary.pkl"
        with ordinary.open("wb") as stream:
            pickle.dump(global_row, stream)

        resume = partial(
            driver.process_uw_file,
            ordinary.with_suffix(".tsv"),
            mechanical_dataframe=paired,
            stf_handler=stf,
            params=dict(params, local_inversion_workers=1),
            assembly_dict=base,
        )
        monkeypatch.setattr(dds, "pair_with_mechanics", lambda **_: paired)
        resume(SimpleNamespace(waveform_data=data, metadata=metadata))
        _, resumed_local = load_pickle_stream(ordinary)
        assert resumed_local["misfit"] == local_row["misfit"]
        np.testing.assert_array_equal(
            resumed_local["density_profile"], local_row["density_profile"],
        )

        next_pair = pair._replace(Index=1, records_na=43, uw_idx=2, time_s=12.0)
        next_data = np.vstack([data, observed])
        cases = [
            ("gamma", {"local_spectral_gamma": .75}),
            ("taper", {"local_objective_taper_fraction": .2}),
            ("duration", {"local_misfit_duration_us": 1.5}),
            ("definition", {"local_misfit_duration_us": "stf"}),
            ("missing", {}),
            ("incomplete", {}),
        ]
        with monkeypatch.context() as patch:
            solver = Mock(side_effect=AssertionError("Solver started"))
            selection = Mock(side_effect=AssertionError("Selection started"))
            patch.setattr(
                driver.UltrasonicModeler, "run_local_inversion", solver,
            )
            patch.setattr(driver, "select_mechanical_records", selection)
            patch.setattr(
                dds,
                "pair_with_mechanics",
                lambda **_: pd.DataFrame([pair._asdict(), next_pair._asdict()]),
            )
            for case, changes in cases:
                global_checkpoint = dict(global_row)
                if case == "missing":
                    del global_checkpoint["ordinary_local_objective"]
                if case == "incomplete":
                    objective = dict(global_row["ordinary_local_objective"])
                    del objective["window"]
                    global_checkpoint["ordinary_local_objective"] = objective
                rejected = tmp_path / f"{case}.pkl"
                with rejected.open("wb") as stream:
                    pickle.dump(global_checkpoint, stream)
                    pickle.dump(resumed_local, stream)
                original = rejected.read_bytes()
                with pytest.raises(
                    ValueError, match="Ordinary local objective contract",
                ):
                    driver.process_uw_file(
                        rejected.with_suffix(".tsv"),
                        SimpleNamespace(
                            waveform_data=next_data, metadata=metadata,
                        ),
                        paired, stf, dict(params, **changes), dict(base),
                    )
                assert rejected.read_bytes() == original
            solver.assert_not_called()
            selection.assert_not_called()
        original = ordinary.read_bytes()
        next_table = pd.DataFrame([pair._asdict(), next_pair._asdict()])
        monkeypatch.setattr(dds, "pair_with_mechanics", lambda **_: next_table)
        resume(SimpleNamespace(waveform_data=next_data, metadata=metadata))
        assert ordinary.read_bytes().startswith(original)
        _, first, second = load_pickle_stream(ordinary)
        assert second["rec_n"] == 43
        assert first["spectral_gamma"] == second["spectral_gamma"] == 0.

    path = tmp_path / "original.pkl"
    with path.open("wb") as stream:
        for row in (global_row, local_row):
            pickle.dump(row, stream)
    original = path.read_bytes()
    params["local_restart"] = dict(
        enabled=True, pickle_path=path, additional_iterations=1,
    )
    continued = continuation.continue_saved_waveform(
        paired=paired, observed_waveform_data=data, waveform_metadata=metadata,
        stf_handler=stf, params=params, base_assembly=base,
        infile_path=tmp_path / "synthetic.tsv",
    )
    assert continued["local_restart"]["exact_runtime_checkpoint"]
    assert continued["local_iteration_history"][-1]["iteration"] == 2
    assert continued["misfit"] <= local_row["misfit"]
    assert path.read_bytes() == original
    if elastic:
        assert not np.any(continued["damping_profile"])


def test_homogeneous_trial_does_not_request_a_disabled_waveform(monkeypatch):
    from unittest.mock import Mock

    simulate = Mock(return_value=SimpleNamespace(misfit=.4))
    diagnostics = Mock(return_value={"recorded_vs_simulated_distance": .1})
    monkeypatch.setattr(driver, "run_dds_forward", simulate)
    monkeypatch.setattr(driver, "_write_global_best_spectra", diagnostics)
    params = load_experiment()["params"]
    from test_effective_surface_modeler import _assembly

    assembly = _assembly(.36)
    record = np.arange(6.)
    window = np.arange(1, 5)
    result = driver.global_search_run(
        (record, record, None, window, params, assembly, None)
    )
    assert simulate.call_args.kwargs["enable_plotting"] is False
    assert simulate.call_args.kwargs["plot_output_path"] is None
    assert result[1] == .4 and result[4] == .1
    diagnostics.assert_called_once()


@pytest.mark.parametrize(("stage", "renderer", "seed"), [
    ("search_constant_time_velocity_contrast", "plot_velocity_contrast_search",
     {"homogeneous_velocity": .36}),
    ("search_constant_total_gouge_thickness", "plot_gouge_thickness_search",
     {"fixed_velocity": .36}),
    ("search_joint_constant_time_kinematics", "plot_joint_kinematic_search",
     {"homogeneous_velocity": .36}),
    ("search_common_gouge_density", "plot_density_search", {}),
])
@pytest.mark.parametrize(("preferences", "maps", "candidate"), [
    ({"l2norm_plot": False}, False, False),
    ({"l2norm_plot": True, "plot_objective_maps": False}, False, False),
    ({"l2norm_plot": False, "plot_objective_maps": True}, True, False),
    ({"l2norm_plot": False, "plot_candidate_waveforms": True}, False, True),
])
def test_optional_map_preference_controls_renderer_calls(
    stage, renderer, seed, preferences, maps, candidate, tmp_path, monkeypatch,
):
    from unittest.mock import Mock

    from test_effective_surface_modeler import _assembly

    draw = Mock()
    forward = Mock(return_value=SimpleNamespace(
        misfit=.25, grid_handler=SimpleNamespace(dx=.02),
        velocity_model_handler=SimpleNamespace(
            idx_dict={"gouge_1": np.arange(2), "gouge_2": np.arange(3)},
        ),
    ))
    monkeypatch.setattr(driver, renderer, draw)
    monkeypatch.setattr(driver, "run_dds_forward", forward)
    monkeypatch.setattr(driver, "_write_global_best_spectra", lambda *_: {
        "recorded_vs_simulated_distance": .1,
    })
    params = load_experiment()["params"]
    params.pop("plot_objective_maps", None)
    params.update(
        global_search_workers=1, plot_waveform_comparisons=False,
        plot_candidate_waveforms=False, density_search_plot_all=True,
        joint_kinematic_plot_all=True,
    )
    params.update(preferences)
    result = getattr(driver, stage)(
        observed_waveform=np.ones(5), observed_time=np.arange(5),
        stf_handler=object(), misfit_interval=np.arange(1, 4), params=params,
        assembly_dict=dict(_assembly(.36), gouge_thickness_1=.05,
                           gouge_thickness_2=.05),
        fixed_damping=.0002, plot_output_path=tmp_path, save_plot=True,
        **seed,
    )
    assert result["best_misfit"] == .25
    assert draw.call_count == int(maps)
    assert forward.call_count > 1
    assert all(
        call.kwargs["enable_plotting"] == candidate
        for call in forward.call_args_list[:-1]
    )
    assert forward.call_args.kwargs["enable_plotting"] is False


def test_duplicate_homogeneous_seed_maps_preserve_forward_results(tmp_path):
    from test_effective_surface_modeler import _assembly, _STF

    params = load_experiment()["params"]
    params.update(
        global_material_mode="kelvin_voigt_fixed_density",
        local_material_mode="kelvin_voigt_fixed_density",
        fixed_gouge_density_g_cm3=2.2,
        global_search_workers=1, velocity_contrast_search_enabled=True,
        velocity_initial_list=np.array([.32, .32, .36]),
        damping_initial_list=np.array([.0002, .0002, .0004]),
        impedance_velocity_values_cm_us=np.array([.32, .36]),
        impedance_damping_values=np.array([.0002, .0004]),
        points_per_wavelength=8, impedance_points_per_wavelength=8,
        minimum_SNR=0., min_velocity2simulate=.18, max_velocity2simulate=.65,
        frequency_cutoff=2., frequency_min=.5, misfit_duration_us=2.,
        absorbing=False, embedding_mode="effective_surface",
        boundary_condition="free", source_injection="body_force",
        receiver_quantity="velocity", normalize_waveform=True,
        source_receiver_config={"interpolation_radius_cells": 4},
        plot_save_interval=1, plot_constitutive_maps=False,
        plot_waveform_comparisons=False, plot_candidate_waveforms=False,
    )
    time = np.arange(0., 8., .025)
    trace = np.sin(2 * np.pi * time) * np.exp(-((time - 4.) ** 2))
    stf = _STF()
    results = []
    for maps in (False, True):
        assembly = dict(_assembly(.36), gouge_thickness_1=.05,
                        gouge_thickness_2=.05, steel_only_time_wave=2.5,
                        rec_n=42, idx_wave=0)
        out = tmp_path / str(maps)
        result = driver.global_search_homogeneus(
            trace, {"time_ax_waveform": time}, "record", stf,
            dict(params, plot_objective_maps=maps, outdir_path_image=out),
            assembly,
        )
        assert bool(list(out.rglob("*.png"))) == maps
        results.append(result)

    off, on = results
    for key in off["homogeneous_search"]:
        np.testing.assert_array_equal(
            off["homogeneous_search"][key], on["homogeneous_search"][key],
        )
    assert len(on["homogeneous_search"]["objective"]) == 9
    for key in ("best_homogeneous_gouge_velocity", "homogeneous_best_misfit",
                "best_gouge_velocity", "best_gouge_damping"):
        assert off[key] == on[key]
    np.testing.assert_array_equal(
        off["global_objective_list"], on["global_objective_list"],
    )
    a, b = off["simulation_handler"], on["simulation_handler"]
    np.testing.assert_array_equal(a.synthetic_waveform, b.synthetic_waveform)
    assert a.misfit == b.misfit
    assert a.trace_scale == b.trace_scale
