"""Checks at the receiver-trial and diagnostic rendering boundaries."""

import pickle
from copy import deepcopy
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from test_calibrated_gain import gain_case as r035_gain_case  # noqa: F401
from test_effective_surface_modeler import _STF, _assembly
from test_optimizer_controls import boundary_optimizer, modulus_loss

import local_optimization_FWI_velocity_1D as driver
from lab_uw.configuration.experiment import load_experiment
from lab_uw.data_io.adaptive_results import (
    build_global_result_row,
    build_local_result_row,
    load_pickle_stream,
    restore_checkpoint_runtime,
    restore_local_continuation_state,
)
from lab_uw.inversion import medium_properties
from lab_uw.inversion.optimizer import make_optimizer
from lab_uw.inversion.parameters import (
    pure_gouge_indices,
    require_checkpoint_policy,
    settings,
)
from lab_uw.modeling.geometry import extended_dds_velocity_limits


def _trial_score(v_trial, a_trial, rho_trial=None, *, rho, trials, invert_density):
    region = np.array([1, 2])
    if rho_trial is None:
        rho_trial = rho
    trials.append((v_trial.copy(), a_trial.copy(), rho_trial.copy()))
    assert rho_trial[0] == 5.0 and rho_trial[1] == 2.0
    assert v_trial[0] == 0.3 and a_trial[0] == 0.0
    score = np.sum((v_trial[region] - 0.22) ** 2 + a_trial[region] ** 2)
    if invert_density:
        score += (rho_trial[2] - 2.1) ** 2
    return None, None, {"total": score}


def _step(optimizer, v, a, rho):
    invert_density = optimizer.policy["invert_density"]
    trials = []
    if invert_density:
        optimizer.set_density_gradient(rho, 2 * (rho - 2.1))

    evaluate = partial(
        _trial_score, rho=rho, trials=trials, invert_density=invert_density
    )
    args = (rho,) if invert_density else ()
    score = evaluate(v, a, *args)[2]["total"]
    result = optimizer.search(v, a, 2 * (v - 0.22), 2 * a, score, evaluate)
    assert result["misfit"] < score
    return result, np.asarray(trials)


def _create(policy, v, a, rho, resume=None):
    region = np.array([1, 2])
    return make_optimizer(
        policy,
        v,
        a,
        region,
        np.full(3, 0.15),
        np.full(3, 0.35),
        True,
        True,
        density_model=rho,
        density_regions=np.array([2]),
        resume=resume,
    )


@pytest.mark.parametrize("invert_density", [False, True])
def test_material_search_continues_with_same_trial_policy(invert_density):
    params = load_experiment()["params"]
    params["local_material_mode"] = (
        "kelvin_voigt_variable_density"
        if invert_density
        else "kelvin_voigt_fixed_density"
    )
    params["local_optimizer"].update(
        parameterization="modulus_viscosity",
        density_bounds_g_cm3=[1.0, 4.0],
        backtrack_factor=0.7,
        expansion_factor=1.7,
        lbfgs_initial_alpha=0.8,
    )
    policy = settings(params)
    create = partial(_create, policy)
    velocity = np.array([0.3, 0.27, 0.26])
    damping = np.array([0.0, 0.003, 0.002])
    density = np.array([5.0, 2.0, 2.7])

    optimizer = create(velocity, damping, density)
    first, _ = _step(optimizer, velocity, damping, density)
    optimizer.observe(accepted=True, best_misfit=first["misfit"], iteration=1)
    checkpoint = optimizer.finish("budget_exhausted", 0, 0, 0, 0)
    accepted = (first["velocity"], first["damping"], first.get("density", density))
    resumed = create(*accepted, resume=checkpoint["continuation"])
    actual, actual_trials = _step(resumed, *accepted)
    expected, expected_trials = _step(optimizer, *accepted)
    np.testing.assert_array_equal(actual_trials, expected_trials)
    assert actual["misfit"] == expected["misfit"]
    assert actual["selected"] == expected["selected"]


def _experiment(mode, coordinates, calibrated, tmp_path):
    params = load_experiment()["params"]
    params.update(
        global_material_mode=mode,
        local_material_mode=mode,
        frequency_cutoff=2.0,
        frequency_min=0.5,
        minimum_SNR=0.0,
        min_velocity2simulate=0.18,
        max_velocity2simulate=0.65,
        absorbing=False,
        embedding_mode="effective_surface",
        boundary_condition="free",
        source_injection="body_force",
        receiver_quantity="velocity",
        normalize_waveform=not calibrated,
        source_receiver_config={"interpolation_radius_cells": 4},
        velocity_initial_list=np.array([0.32, 0.37]),
        damping_initial_list=np.array([0.0002, 0.0004]),
        impedance_velocity_values_cm_us=np.array([0.32, 0.36]),
        impedance_damping_values=np.array([0.0002, 0.0004]),
        impedance_density_values_g_cm3=np.array([2.0, 2.6]),
        fixed_gouge_density_g_cm3=2.2,
        impedance_points_per_wavelength=8,
        misfit_duration_us=2.0,
        local_misfit_duration_us=2.0,
        global_search_workers=1,
        n_iterations=1,
        global_spectral_gamma=0.0,
        local_spectral_gamma=0.0,
        global_objective_taper_fraction=0.0,
        local_objective_taper_fraction=0.0,
        plot_save_interval=999,
        movie_save_interval=999,
        outdir_path_image=tmp_path,
        outdir_path_l2norm=tmp_path,
        local_spectral_diagnostics_enabled=False,
        mechanical_selection={"enabled": False},
        mechanical_selection_inspection={"enabled": False},
        wave_difference_diagnostic={"enabled": False},
        plot_local_summary=False,
    )
    params["adaptive_inversion"]["enabled"] = False
    params["adaptive_noise_preselection"]["enabled"] = False
    params["local_optimizer"].update(
        parameterization=coordinates,
        density_bounds_g_cm3=[1.8, 3.2],
    )
    if mode.endswith("fixed_density"):
        params.update(
            compare_elastic_material=True,
            plot_save_interval=1,
            plot_constitutive_maps=False,
            plot_candidate_waveforms=False,
            plot_objective_maps=False,
            plot_waveform_comparisons=False,
            plot_material_profiles=False,
            plot_local_convergence=False,
        )
    return params


def _observations(mode, params, calibrated, request, dds):
    base = dict(_assembly(0.36), steel_only_time_wave=2.5)
    paired = pd.DataFrame(
        [
            dict(
                Index=0,
                records_na=42,
                uw_idx=1,
                time_s=11.0,
                uw_time_s=11.1,
                rgt_lt_mm=0.5,
                ec_disp_mm=0.1,
                normal_stress_MPa=4.0,
                shear_stress_MPa=3.0,
            )
        ]
    )
    (pair,) = paired.itertuples(index=False)
    assembly = dict(base)
    driver.update_assembly_dict_with_mech_data(assembly, pair)
    time = np.arange(0.0, 8.0, 0.025)
    metadata = {"time_ax_waveform": time}
    stf = _STF()
    if calibrated:
        _, _, source, _ = request.getfixturevalue("r035_gain_case")
        stf, _ = source(0.5)
    elastic = mode == "elastic"
    damping = 0.0 if elastic else 0.00033
    density = 2.2 if mode.endswith("fixed_density") else 2.36
    target = driver._assembly_with_common_gouge_material(
        assembly,
        params,
        gouge_velocity=0.348,
        gouge_damping=damping,
        gouge_density=density,
    )
    window = driver.global_direct_window(
        time,
        assembly,
        params,
        driver.predict_event_windows,
    )
    truth = dds.run_dds_forward(
        target,
        np.zeros_like(time),
        time,
        stf,
        window,
        params,
        velocity_limits=extended_dds_velocity_limits(params, target),
        maximum_damping=damping,
        points_per_wavelength=8,
        normalize_waveform=False,
        enable_plotting=False,
        plot_output_path=None,
    )
    observed = truth.synthetic_waveform * (1.0 if calibrated else 1.4)
    data = np.stack([observed, observed])
    return paired, pair, base, assembly, metadata, stf, observed, data


def _verify_global(winner, mode, params, tmp_path, observed, metadata, stf, assembly):
    elastic = mode == "elastic"
    if mode.endswith("fixed_density"):
        assert not list(tmp_path.rglob("*.png"))
        graphics = dict(
            params,
            plot_save_interval=1,
            plot_candidate_waveforms=False,
            plot_constitutive_maps=True,
            plot_waveform_comparisons=False,
            outdir_path_image=tmp_path / "graphics",
        )
        plotted = driver.global_search_homogeneus(
            observed,
            metadata,
            "synthetic",
            stf,
            graphics,
            deepcopy(assembly),
        )
        original_scores = winner["impedance_material_result"]["coarse"]
        for key, values in original_scores.items():
            np.testing.assert_array_equal(
                plotted["impedance_material_result"]["coarse"][key],
                values,
            )
        before = winner["simulation_handler"]
        after = plotted["simulation_handler"]
        np.testing.assert_array_equal(
            before.synthetic_waveform,
            after.synthetic_waveform,
        )
        assert before.misfit == after.misfit
        assert before.trace_scale == after.trace_scale
        assert list((tmp_path / "graphics").rglob("*.png"))
        assert not list((tmp_path / "graphics").rglob("all_forward"))
    if params.get("compare_elastic_material"):
        diagnostic = winner["elastic_material_result"]["coarse"]
        assert np.all(diagnostic["gouge_damping_list"] == 0.0)
        assert winner["selected_material_model"] == mode
    model = winner["simulation_handler"]
    contract = winner["global_material_search"]
    assert contract["mode"] == mode
    assert contract["axes"]["damping_cm2_us"] == (
        [0.0] if elastic else [0.0002, 0.0004]
    )
    assert contract["axes"]["density_g_cm3"] == (
        [2.2] if mode.endswith("fixed_density") else [2.0, 2.6]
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


def _elastic_trial(v, a, *args, evaluate, **kwargs):
    assert not np.any(a)
    return evaluate(v, a, *args, **kwargs)


def _verify_local(mode, calibrated, model, seed_density, pure, fixed):
    elastic = mode == "elastic"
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
    assert model.trace_scale == (1.0 if calibrated else pytest.approx(1.4, rel=0.25))


def _verify_reconstruction(
    continuation, rebuild_inputs, saved, mode, pure, model, observed
):
    density_after = model.velocity_model_handler.density_array
    params = rebuild_inputs["params"]
    time = rebuild_inputs["waveform_metadata"]["time_ax_waveform"]
    elastic = mode == "elastic"
    changed_mode = (
        "kelvin_voigt_variable_density"
        if mode.endswith("fixed_density")
        else "kelvin_voigt_fixed_density"
    )
    incompatible_local = dict(params, local_material_mode=changed_mode)
    with pytest.raises(ValueError, match="Local material contract differs"):
        require_checkpoint_policy(saved, incompatible_local)
    with pytest.raises(ValueError, match="Local material contract differs"):
        require_checkpoint_policy({}, params)
    if elastic:
        bad_damping = saved["damping_array"].copy()
        bad_damping[pure[0]] = 1.0e-10
        with pytest.raises(ValueError, match="exactly zero damping"):
            require_checkpoint_policy(
                dict(saved, damping_array=bad_damping),
                params,
            )
    _, rebuilt = continuation.rebuild_saved_model(**rebuild_inputs)
    restore_local_continuation_state(rebuilt, saved)
    assert restore_checkpoint_runtime(rebuilt, saved, observed, time)
    np.testing.assert_array_equal(
        rebuilt.velocity_model_handler.density_array,
        density_after,
    )
    incompatible = dict(params, impedance_velocity_values_cm_us=[0.31, 0.35])
    with pytest.raises(ValueError, match="Global material contract differs"):
        continuation.rebuild_saved_model(**dict(rebuild_inputs, params=incompatible))


def _ordinary_restart(dds, paired, inputs, local_row, monkeypatch):
    pair = inputs["paired_row"]
    observed = inputs["observed_waveform_data"][0]
    params = inputs["params"]
    tmp_path = params["outdir_path_image"]
    stf = inputs["stf_handler"]
    data = inputs["observed_waveform_data"]
    base = inputs["base_assembly"]
    metadata = inputs["waveform_metadata"]
    global_row = inputs["global_row"]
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
    monkeypatch.setattr(dds, "pair_with_mechanics", Mock(return_value=paired))
    resume(SimpleNamespace(waveform_data=data, metadata=metadata))
    _, resumed_local = load_pickle_stream(ordinary)
    assert resumed_local["misfit"] == local_row["misfit"]
    np.testing.assert_array_equal(
        resumed_local["density_profile"],
        local_row["density_profile"],
    )

    next_pair = pair._replace(Index=1, records_na=43, uw_idx=2, time_s=12.0)
    next_data = np.vstack([data, observed])

    _reject_changed_contract(
        monkeypatch, dds, inputs, next_pair, resumed_local, next_data, paired
    )
    original = ordinary.read_bytes()
    next_table = pd.DataFrame([pair._asdict(), next_pair._asdict()])
    monkeypatch.setattr(dds, "pair_with_mechanics", Mock(return_value=next_table))
    resume(SimpleNamespace(waveform_data=next_data, metadata=metadata))
    assert ordinary.read_bytes().startswith(original)
    _, first, second = load_pickle_stream(ordinary)
    assert second["rec_n"] == 43
    assert first["spectral_gamma"] == second["spectral_gamma"] == 0.0


def _reject_changed_contract(
    monkeypatch, dds, inputs, next_pair, resumed_local, next_data, paired
):
    pair = inputs["paired_row"]
    params = inputs["params"]
    tmp_path = params["outdir_path_image"]
    stf = inputs["stf_handler"]
    base = inputs["base_assembly"]
    metadata = inputs["waveform_metadata"]
    global_row = inputs["global_row"]
    cases = [
        ("gamma", {"local_spectral_gamma": 0.75}),
        ("taper", {"local_objective_taper_fraction": 0.2}),
        ("duration", {"local_misfit_duration_us": 1.5}),
        ("definition", {"local_misfit_duration_us": "stf"}),
        ("missing", {}),
        ("incomplete", {}),
    ]
    with monkeypatch.context() as patch:
        solver = Mock(side_effect=AssertionError("Solver started"))
        selection = Mock(side_effect=AssertionError("Selection started"))
        patch.setattr(
            driver.UltrasonicModeler,
            "run_local_inversion",
            solver,
        )
        patch.setattr(driver, "select_mechanical_records", selection)
        patch.setattr(
            dds,
            "pair_with_mechanics",
            Mock(return_value=pd.DataFrame([pair._asdict(), next_pair._asdict()])),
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
                ValueError,
                match="Ordinary local objective contract",
            ):
                driver.process_uw_file(
                    rejected.with_suffix(".tsv"),
                    SimpleNamespace(
                        waveform_data=next_data,
                        metadata=metadata,
                    ),
                    paired,
                    stf,
                    dict(params, **changes),
                    dict(base),
                )
            assert rejected.read_bytes() == original
        solver.assert_not_called()
        selection.assert_not_called()


def _verify_continuation(continuation, paired, inputs, local_row):
    elastic = inputs["params"]["local_material_mode"] == "elastic"
    params = inputs["params"]
    tmp_path = params["outdir_path_image"]
    stf = inputs["stf_handler"]
    data = inputs["observed_waveform_data"]
    base = inputs["base_assembly"]
    metadata = inputs["waveform_metadata"]
    global_row = inputs["global_row"]
    path = tmp_path / "original.pkl"
    with path.open("wb") as stream:
        for row in (global_row, local_row):
            pickle.dump(row, stream)
    original = path.read_bytes()
    params["local_restart"] = dict(
        enabled=True,
        pickle_path=path,
        additional_iterations=1,
    )
    continued = continuation.continue_saved_waveform(
        paired=paired,
        observed_waveform_data=data,
        waveform_metadata=metadata,
        stf_handler=stf,
        params=params,
        base_assembly=base,
        infile_path=tmp_path / "synthetic.tsv",
    )
    assert continued["local_restart"]["exact_runtime_checkpoint"]
    assert continued["local_iteration_history"][-1]["iteration"] == 2
    assert continued["misfit"] <= local_row["misfit"]
    assert path.read_bytes() == original
    if elastic:
        assert not np.any(continued["damping_profile"])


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
    mode,
    coordinates,
    calibrated,
    request,
    tmp_path,
    monkeypatch,
):
    from lab_uw.execution.local import local_refine_waveform
    from lab_uw.workflows import continuation, dds

    params = _experiment(mode, coordinates, calibrated, tmp_path)
    elastic = mode == "elastic"
    legacy = Mock(side_effect=AssertionError("Unrequested preliminary grid"))
    monkeypatch.setattr(driver, "global_search_run", legacy)

    paired, pair, base, assembly, metadata, stf, observed, data = _observations(
        mode, params, calibrated, request, dds
    )
    winner = driver.global_search_homogeneus(
        observed, metadata, "synthetic", stf, params, assembly
    )
    legacy.assert_not_called()
    _verify_global(winner, mode, params, tmp_path, observed, metadata, stf, assembly)
    model = winner["simulation_handler"]
    global_row = build_global_result_row(winner, assembly, stf, params)
    assert global_row["local_material_selection"]["coordinates"] == coordinates
    assert global_row["uw_acquisition_time_s"] == 11.1
    assert global_row["mechanical_sample_time_s"] == 11.0
    seed_density = model.velocity_model_handler.density_array.copy()
    pure = pure_gouge_indices(model.velocity_model_handler.idx_dict)
    fixed = np.setdiff1d(np.arange(len(seed_density)), pure)

    if elastic:
        evaluate = medium_properties._evaluate_receiver_only_candidate
        monkeypatch.setattr(
            medium_properties,
            "_evaluate_receiver_only_candidate",
            partial(_elastic_trial, evaluate=evaluate),
        )
    result = local_refine_waveform("synthetic", params, assembly, model, stf)

    _verify_local(mode, calibrated, model, seed_density, pure, fixed)
    local_row = build_local_result_row(42, assembly, model, result)
    assert local_row["uw_acquisition_time_s"] == 11.1
    assert local_row["mechanical_sample_time_s"] == 11.0
    saved = local_row["local_continuation_state"]
    assert local_row["local_material_selection"]["mode"] == mode
    if elastic:
        assert not model.local_stop_diagnostics["continuation"]["active"][1]
    rebuild_inputs = dict(
        global_row=global_row,
        saved_row=global_row,
        paired_row=pair,
        observed_waveform_data=data,
        waveform_metadata=metadata,
        stf_handler=stf,
        params=params,
        base_assembly=base,
    )

    _verify_reconstruction(
        continuation, rebuild_inputs, saved, mode, pure, model, observed
    )
    if mode.endswith("fixed_density"):
        _ordinary_restart(dds, paired, rebuild_inputs, local_row, monkeypatch)
    _verify_continuation(continuation, paired, rebuild_inputs, local_row)


def test_separable_stationarity_uses_tangent_not_clipped_step():
    """An inward search can span the box even when a unit trial would clip."""
    params = load_experiment()["params"]
    params["local_material_mode"] = "kelvin_voigt_fixed_density"
    params["local_optimizer"].update(
        parameterization="velocity_damping", active_parameters=["c"]
    )
    v = np.array([0.3, 0.15, 0.35])
    a = np.full(3, 0.001)
    opt = _create(settings(params), v, a, np.full(3, 2.0))
    axes = opt.coordinates
    x = axes.encode(v, a, axes.density)
    outward = np.array([-2.0, 2.0, 0.0, 0.0])
    np.testing.assert_array_equal(axes.project_direction(x, outward), np.zeros_like(x))
    np.testing.assert_array_equal(axes.project_direction(x, -outward), -outward)
    np.testing.assert_allclose(axes.project(x - outward) - x, [0.8, -0.8, 0.0, 0.0])
    evaluate = Mock()
    opt.search(v, a, np.array([0.0, 8.0, -8.0]), a, 1.0, evaluate)
    assert opt.last_info["stationary"]
    evaluate.assert_not_called()


def test_coordinate_records_cannot_replace_optimizer_state(monkeypatch):
    params = load_experiment()["params"]
    params["local_material_mode"] = "kelvin_voigt_fixed_density"
    opt = _create(settings(params), np.full(3, 0.25), np.zeros(3), np.ones(3))
    for name, key in [("checkpoint", "pairs"), ("diagnostics", "reason")]:
        with monkeypatch.context() as patch:
            patch.setattr(opt.coordinates, name, Mock(return_value={key: None}))
            with pytest.raises(ValueError, match=key):
                opt.finish("budget_exhausted", 0, 0, 0, 0)
    monkeypatch.setattr(
        opt.coordinates, "increments", Mock(return_value={"receiver_calls": -1})
    )
    with pytest.raises(ValueError, match="receiver_calls"):
        opt.search(np.full(3, 0.25), np.zeros(3), np.zeros(3), np.zeros(3), 1.0, Mock())


def test_rejected_coupled_step_preserves_accepted_checkpoint():
    """Receiver descent along the upper velocity face is only a proposal."""
    c, nu, rho = np.array([0.35]), np.array([0.001]), np.array([2.0])
    opt = boundary_optimizer(c, rho)
    accepted = opt.coordinates.last_x.copy()
    error = rho * c**2 - 0.30
    opt.set_density_gradient(rho, error * c**2)
    j = float(error[0] ** 2)
    trial = opt.search(
        c, nu, 2 * error * rho * c, np.zeros(1), j, partial(modulus_loss, target=0.30)
    )
    assert trial["density"][0] == pytest.approx(2.32)
    np.testing.assert_array_equal(opt.coordinates.density, rho)
    opt.observe(accepted=False, best_misfit=j, iteration=1)
    np.testing.assert_array_equal(opt.coordinates.density, rho)
    np.testing.assert_array_equal(opt.coordinates.last_x, accepted)
    state = opt.finish("budget_exhausted", 0, 0, 0, 0)["continuation"]
    assert state["accepted"] == 0 and state["weak"] == 1
    assert not state["searches"][-1]["accepted"]
    restored = boundary_optimizer(c, rho, pickle.loads(pickle.dumps(state)))
    np.testing.assert_array_equal(restored.coordinates.last_x, accepted)
    np.testing.assert_array_equal(restored.coordinates.density, rho)
