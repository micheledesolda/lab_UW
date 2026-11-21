"""Checks at the receiver-trial and diagnostic rendering boundaries."""

from types import SimpleNamespace

import numpy as np
import pytest

import local_optimization_FWI_velocity_1D as driver
from lab_uw.configuration.experiment import load_experiment
from lab_uw.inversion.optimizer import make_optimizer
from lab_uw.inversion.parameters import settings


@pytest.mark.parametrize("invert_density", [False, True])
def test_material_search_continues_with_same_trial_policy(invert_density):
    params = load_experiment()["params"]
    params["local_optimizer"].update(
        parameterization="modulus_viscosity", invert_density=invert_density,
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

    monkeypatch.setattr(driver, "UltrasonicModeler", FakeModel)
    monkeypatch.setattr(
        driver, "_simulation_velocity_limits", lambda *_: (0.1, 0.6)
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
