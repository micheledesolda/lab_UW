"""Projected local material selection, stopping and checkpoint contracts."""

from copy import deepcopy
from functools import partial
from unittest.mock import Mock

import numpy as np
import pytest
from test_effective_surface_modeler import _STF, _assembly

from lab_uw.configuration.experiment import load_experiment
from lab_uw.inversion.optimizer import make_optimizer
from lab_uw.inversion.parameters import policy_changes, policy_digest, settings
from lab_uw.modeling.modeler import UltrasonicModeler

V = np.array([0.3, 0.27, 0.26])
NU = np.array([0.0, 0.003, 0.002])
RHO = np.array([5.0, 2.0, 2.7])
FIXED = "kelvin_voigt_fixed_density"
VARIABLE = "kelvin_voigt_variable_density"


def policy(mode=FIXED, coordinates="velocity_damping", active=None, **controls):
    params = load_experiment()["params"]
    params["local_material_mode"] = mode
    params["local_optimizer"].update(
        parameterization=coordinates,
        active_parameters=active,
        density_bounds_g_cm3=[1.0, 4.0],
        **controls,
    )
    return settings(params)


def optimizer(p, resume=None, v=V, a=NU, rho=RHO):
    return make_optimizer(
        p,
        v,
        a,
        np.array([1, 2]),
        np.full(3, 0.15),
        np.full(3, 0.35),
        True,
        p["material_mode"] != "elastic",
        resume=resume,
        density_model=rho,
        density_regions=np.array([2]),
    )


def loss(v, a, rho=RHO):
    value = ((v[1:] - 0.22) ** 2 + a[1:] ** 2).sum() + (rho[2] - 2.1) ** 2
    return None, None, {"total": value}


def step(opt, v=V, a=NU, rho=RHO):
    if opt.policy["invert_density"]:
        opt.set_density_gradient(rho, 2 * (rho - 2.1))
    value = loss(v, a, rho)[2]["total"]
    evaluate = Mock(side_effect=loss)
    result = opt.search(v, a, 2 * (v - 0.22), 2 * a, value, evaluate)
    return result, evaluate.call_args_list


def finish(opt):
    return opt.finish("budget_exhausted", 0.0, 0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(stopping_gain_absolute=None),
        dict(stopping_gain_relative=None),
        dict(recovery_gain_relative=None),
        dict(recovery_gain_absolute=0.0),
        dict(stopping_gain_absolute=np.nan),
        dict(stopping_gain_relative=True),
        dict(active=[]),
        dict(active=["c", "c"]),
        dict(active=["eta"]),
        dict(active=["rho"]),
        dict(mode="elastic", active=["nu"]),
    ],
)
def test_invalid_selection_or_thresholds(kwargs):
    with pytest.raises(ValueError):
        policy(**kwargs)


@pytest.mark.parametrize("active", [["c"], ["nu"]])
def test_fixed_density_single_axis_is_invariant_at_every_trial(active):
    opt = optimizer(policy(active=active))
    _, calls = step(opt)
    assert calls
    for call in calls:
        frozen = 1 if active == ["c"] else 0
        np.testing.assert_array_equal(call.args[frozen], (V, NU)[frozen])


@pytest.mark.parametrize(
    "coords,active",
    [
        ("velocity_damping", ["rho"]),
        ("velocity_damping", ["nu", "rho"]),
        ("modulus_viscosity", ["rho"]),
        ("modulus_viscosity", ["M", "rho"]),
        ("modulus_viscosity", ["eta", "rho"]),
    ],
)
def test_density_frees_only_requested_coordinates(coords, active):
    p = policy(VARIABLE, coords, active)
    opt = optimizer(p)
    result, calls = step(opt)
    assert result["density"][2] != RHO[2]
    first, second = opt.coordinates._coefficients(V, NU, RHO)
    for call in calls:
        v, a, r = call.args
        assert 0.15 <= v[2] <= 0.35 and 1 <= r[2] <= 4
        np.testing.assert_array_equal(r[:2], RHO[:2])
        got = opt.coordinates._coefficients(v, a, r)
        if not {"M", "c"}.intersection(active):
            np.testing.assert_allclose(got[0], first, rtol=4e-16)
        if not {"eta", "nu"}.intersection(active):
            np.testing.assert_allclose(got[1], second, rtol=4e-16)
    opt.observe(iteration=1, best_misfit=result["misfit"], accepted=True)
    state = finish(opt)["continuation"]
    fields = (result["velocity"], result["damping"], result["density"])
    packed = opt.coordinates.encode(*fields)
    for block, active_axis in enumerate(opt.coordinates.active[:2]):
        if not active_axis:
            assert packed[2 * block + 1] == opt.coordinates.last_x[2 * block + 1]
    resumed = optimizer(p, state, *fields)
    old, calls = step(opt, *fields)
    new, replayed = step(resumed, *fields)
    assert new["misfit"] == old["misfit"]
    for first_call, next_call in zip(calls, replayed, strict=True):
        np.testing.assert_array_equal(first_call.args, next_call.args)


def test_density_chain_rule_and_feasible_set_at_fixed_modulus_and_viscosity():
    opt = optimizer(policy(VARIABLE, "modulus_viscosity", ["rho"]))
    axes = opt.coordinates
    grad = axes.gradient(V, NU, RHO, 2 * (V - 0.22), 2 * NU, 2 * (RHO - 2.1))
    x = opt.coordinates.encode(V, NU, RHO)
    delta = np.zeros_like(x)
    delta[-1] = 1.0e-6
    plus = loss(*opt.coordinates.decode(x + delta, V, NU, RHO))[2]["total"]
    minus = loss(*opt.coordinates.decode(x - delta, V, NU, RHO))[2]["total"]
    assert grad[-1] == pytest.approx((plus - minus) / 2.0e-6, rel=1.0e-8)
    x[-1] = 0.0
    v, _, rho = opt.coordinates.decode(opt.coordinates.project(x), V, NU, RHO)
    assert v[-1] == pytest.approx(0.35)
    assert rho[-1] == pytest.approx(RHO[-1] * (V[-1] / 0.35) ** 2)
    x[-1] = 10.0
    point = opt.coordinates.project(x)
    np.testing.assert_array_equal(point[:-1], opt.coordinates.last_x[:-1])
    assert point[-1] * opt.coordinates.scales[-1] == pytest.approx(4.0)


def test_gain_stopping_is_independent_of_recovery():
    p = policy(
        stopping_gain_absolute=1.0,
        weak_cycles=1,
        recovery_gain_absolute=1.0e-12,
        recovery_gain_relative=1.0e-12,
    )
    opt = optimizer(p)
    result, _ = step(opt)
    assert not opt.last_info["rescue_checked"]
    assert opt.observe(iteration=1, best_misfit=result["misfit"], accepted=True)
    assert opt.reason == "insufficient_improvement"
    assert not finish(opt)["mathematically_converged"]
    off = optimizer(
        policy(
            stopping_gain_absolute=None,
            stopping_gain_relative=None,
            recovery_gain_absolute=1.0,
            weak_cycles=1,
        )
    )
    result, _ = step(off)
    assert off.last_info["rescue_checked"]
    assert not off.observe(iteration=1, best_misfit=result["misfit"], accepted=True)
    assert finish(off)["reason"] == "budget_exhausted"


def test_repeated_rejections_and_nonfinite_search_are_distinct():
    opt = optimizer(policy(stopping_gain_absolute=None, stopping_gain_relative=None))
    reject = Mock(return_value=(None, None, {"total": 2.0}))
    for iteration in (1, 2):
        result = opt.search(V, NU, V, NU, 1.0, reject)
        assert result["selected"] == "current"
        assert opt.observe(iteration=iteration, accepted=False, best_misfit=1.0) == (
            iteration == 2
        )
    assert finish(opt)["reason"] == "search_failed"
    opt = optimizer(policy())
    reject.return_value = (None, None, {"total": np.nan})
    with pytest.raises(FloatingPointError):
        opt.search(V, NU, V, NU, 1.0, reject)
    assert finish(opt)["reason"] == "numerical_failure"


def test_stationarity_and_evaluation_only():
    opt = optimizer(policy())
    assert finish(opt)["reason"] == "evaluation_only"
    evaluate = Mock()
    opt.search(V, NU, np.zeros(3), np.zeros(3), 1.0, evaluate)
    assert opt.observe(iteration=1, best_misfit=1.0, accepted=False)
    assert finish(opt)["mathematically_converged"]
    evaluate.assert_not_called()


@pytest.mark.parametrize("mode", [FIXED, VARIABLE, "elastic"])
def test_historical_checkpoint_preserves_digest_and_weak_cycles(mode):
    p = policy(mode, "modulus_viscosity")
    a = np.zeros_like(NU) if mode == "elastic" else NU
    old = deepcopy(p)
    for suffix in ("absolute", "relative"):
        old["minimum_gain_" + suffix] = old.pop("recovery_gain_" + suffix)
        del old["stopping_gain_" + suffix]
    assert policy_changes(old, p) == {}
    assert policy_digest(old) == policy_digest(p)
    opt = optimizer(p, a=a)
    state = finish(opt)["continuation"]
    state.update(policy=old, weak=1, last_iteration=1)
    if mode != FIXED:
        legacy = state.copy()
        del legacy["projection_revision"]
        with pytest.raises(ValueError, match="projection revision"):
            optimizer(p, legacy, a=a)
    state.pop("fixed_viscosity", None)
    restored = optimizer(p, state, a=a)
    assert restored.weak == 1 and restored.migration is None
    changed = optimizer(dict(p, stopping_gain_absolute=1.0e-5), state, a=a)
    assert changed.weak == 0 and changed.migration["curvature_retained"]
    with pytest.raises(ValueError):
        optimizer(dict(p, active_parameters=["M"]), state, a=a)


def initial_model(elastic=False):
    assembly = _assembly(0.35)
    if elastic:
        assembly.update(gouge_damping_1=0.0, gouge_damping_2=0.0)
    t = np.arange(0.0, 7.0, 0.025)
    model = UltrasonicModeler()
    model.forward_simulation(
        geometry_type="dds",
        observed_time=t,
        observed_waveform=np.ones_like(t),
        stf_handler=_STF(),
        assembly_dict=assembly,
        frequency_cutoff=2.0,
        minimum_velocity=0.25,
        maximum_velocity=0.65,
        maximum_damping=0.0006,
        misfit_interval=(t >= 2) & (t <= 6),
        embedding_mode="effective_surface",
        boundary_condition="free",
        source_injection="body_force",
        receiver_quantity="velocity",
        points_per_wavelength=8,
        source_receiver_config={"interpolation_radius_cells": 4},
    )
    return model


@pytest.mark.parametrize("scale", ["fixed", "profiled"])
def test_zero_iterations_finalizes_trace_and_releases_wavefield(scale):
    model = initial_model()
    model.optimization_policy = policy()
    model.run_local_inversion(
        n_iterations=0,
        update_strategy="material_search",
        fixed_trace_scale=1.0,
        amplitude_scale_mode=scale,
        enable_plotting=False,
        retain_wavefield=False,
    )
    assert model.local_stop_diagnostics["reason"] == "evaluation_only"
    assert model.wavefield_forward is None and np.isfinite(model.misfit)
    assert model.synthetic_waveform.shape == model.observed_time.shape


@pytest.mark.parametrize("mode,active", [(FIXED, "c"), (FIXED, "nu"), ("elastic", "c")])
def test_public_material_search_honours_active_blocks(mode, active):
    model = initial_model(mode == "elastic")
    model.optimization_policy = policy(mode, active=[active])
    fields = model.velocity_model_handler
    frozen = (
        fields.damping_array.copy() if active == "c" else fields.velocity_array.copy()
    )
    model.run_local_inversion(
        n_iterations=1,
        update_strategy="material_search",
        enable_plotting=False,
        retain_wavefield=False,
    )
    np.testing.assert_array_equal(
        frozen, fields.damping_array if active == "c" else fields.velocity_array
    )
    runtime = model.local_stop_diagnostics["continuation"]
    assert runtime["active"] == (active == "c", active == "nu")


def test_failed_search_reuses_rejected_projections_and_preserves_input():
    opt = optimizer(policy(active=["c"], backtracks=4, weak_cycles=1))
    v = V.copy()
    reject = Mock(return_value=(None, None, {"total": 1.0}))
    result = opt.search(v, NU, V, NU, 1.0, reject)
    assert opt.last_info["rescue_checked"]
    assert reject.call_count == 4
    np.testing.assert_array_equal(result["velocity"], V)
    np.testing.assert_array_equal(v, V)


def test_gain_stop_is_not_an_exact_restart():
    p = policy(stopping_gain_absolute=1.0, weak_cycles=1)
    opt = optimizer(p)
    result, _ = step(opt)
    opt.observe(iteration=1, best_misfit=result["misfit"], accepted=True)
    state = finish(opt)["continuation"]
    with pytest.raises(ValueError, match="Cannot resume"):
        optimizer(p, state, result["velocity"], result["damping"])
    continued = optimizer(
        dict(p, stopping_gain_absolute=1.0e-6),
        state,
        result["velocity"],
        result["damping"],
    )
    assert continued.weak == 0 and continued.last_iteration == 1


def boundary_optimizer(c, rho, resume=None):
    return make_optimizer(
        policy(VARIABLE, "modulus_viscosity"),
        c,
        np.array([0.001]),
        np.array([0]),
        np.array([0.15]),
        np.array([0.35]),
        True,
        True,
        density_model=rho,
        density_regions=np.array([0]),
        resume=resume,
    )


def modulus_loss(c, nu, rho, *, target):
    return None, None, {"total": float((rho[0] * c[0] ** 2 - target) ** 2)}


@pytest.mark.parametrize(
    "speed,density,target",
    [(0.35, 2.0, 0.30), (0.15, 2.0, 0.02), (0.35, 4.0, 0.55), (0.15, 1.0, 0.01)],
)
def test_one_node_constrained_stationarity(speed, density, target):
    """For J=(M-target)^2 the scaled velocity face through x is m=r.

    Orthogonal projection splits the negative half-loss gradient equally
    between m and r. Sequential clipping falsely stops on either face.
    At the extreme vertices the same outward gradient is truly stationary.
    """
    c, nu, rho = np.array([speed]), np.array([0.001]), np.array([density])
    opt = boundary_optimizer(c, rho)
    modulus = density * speed**2
    error = modulus - target
    opt.set_density_gradient(rho, error * c**2)
    gc, gn = 2 * error * rho * c, np.zeros(1)
    g = opt.coordinates.gradient(c, nu, rho, gc, gn, opt.gradient_rho)
    x = opt.coordinates.encode(c, nu, rho)
    stationary = density != 2.0
    shift = 0.0 if stationary else -error * modulus / 2
    d = opt.coordinates.project(x - g) - x
    np.testing.assert_allclose(d, [shift, 0, shift], atol=1e-15)
    evaluate = Mock(side_effect=partial(modulus_loss, target=target))
    trial = opt.search(c, nu, gc, gn, error**2, evaluate)
    opt.observe(iteration=1, best_misfit=trial["misfit"], accepted=not stationary)
    assert opt.last_info["projected_gradient_inf"] == pytest.approx(abs(shift))
    if stationary:
        assert opt.reason == "projected_gradient_converged"
        evaluate.assert_not_called()
    else:
        assert g @ d < 0 and trial["misfit"] < error**2
        assert trial["velocity"][0] == pytest.approx(speed)
        assert evaluate.called and opt.reason is None
        assert opt.last_info["increment_inf"]["rho"] > 0


def test_projected_quasi_newton_ascent_discards_curvature():
    """The secant H y=s gives descent before projection and ascent afterwards."""
    opt = boundary_optimizer(np.array([0.35]), np.array([2.0]))
    x, g = np.ones(3), np.array([-2.0, 0.0, 1.0])
    s, y = np.array([0.1, 0.0, -0.2]), -g
    opt.pairs = [(s, y, 1 / (s @ y))]
    assert g @ s < 0 < g @ (opt.coordinates.project(x + s) - x)
    direction = opt._direction(x, g)
    assert not opt.pairs and g @ direction < 0
    np.testing.assert_allclose(direction, opt.coordinates.project(x - g) - x)
