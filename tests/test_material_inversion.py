"""Accepted state and scientific contracts of local material inversion."""

from dataclasses import replace
from functools import partial
from unittest.mock import Mock

import numpy as np
import pytest
from test_effective_surface_modeler import _STF, _assembly
from test_modeler_derivatives import _experiment
from test_optimizer_controls import FIXED, policy

from lab_uw.data_io.ultrasonic import UltrasonicDataHandler
from lab_uw.inversion.local_setup import MaterialInversionConfig
from lab_uw.inversion.medium_properties import (
    MaterialInversion,
    _material_update_indices,
)
from lab_uw.inversion.optimizer import MaterialOptimizer
from lab_uw.modeling.modeler import UltrasonicModeler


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


def problem(model, iterations=1, gain=1.0):
    config = MaterialInversionConfig(
        gain=gain,
        gain_provenance="test",
        instrument_configuration="synthetic",
        excitation="pulse",
        n_iterations=iterations,
        spectral_gamma=1.0,
        taper_fraction=0.0,
        optimizer=model.optimization_policy,
    )
    obs = UltrasonicDataHandler(
        model.observed_waveform, dict(time_ax_waveform=model.observed_time)
    )
    return MaterialInversion(
        model, obs, model.misfit_interval, config, first_association=True
    )


def test_zero_iterations_finalizes_trace_and_releases_wavefield():
    model = initial_model()
    model.optimization_policy = policy()
    problem(model, 0).run_local()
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
    problem(model).run_local()
    np.testing.assert_array_equal(
        frozen, fields.damping_array if active == "c" else fields.velocity_array
    )
    runtime = model.local_stop_diagnostics["continuation"]
    assert runtime["active"] == (active == "c", active == "nu")


def _linear_response(material, *, store_wavefield):
    value = material.velocity_array[0]
    return np.full(51, value), np.full((201, 9), value) if store_wavefield else None


def _linear_problem():
    """An algebraic F(c) = c[0] replaces time stepping, including the field."""
    model = _experiment()
    model.geometry_type = "block"
    model.grid_handler.idx_dict = {
        "pzt_1": np.array([0]),
        "block": np.arange(1, 8),
        "pzt_2": np.array([8]),
    }
    model.forward = Mock(side_effect=_linear_response)
    model.material_gradient = Mock(return_value=(np.eye(9)[0], np.zeros(9), None))
    observed = UltrasonicDataHandler(
        np.full(51, 0.2), dict(time_ax_waveform=model.observed_time)
    )
    settings = MaterialInversionConfig(
        gain=1.0,
        gain_provenance="test",
        instrument_configuration="test",
        excitation="pulse",
        n_iterations=1,
        spectral_gamma=0.0,
        taper_fraction=0.2,
        optimizer=policy(active=["c"]),
        retain_wavefield=True,
    )
    return MaterialInversion(
        model, observed, slice(None), settings, first_association=True
    )


def test_prescribed_amplitude_and_experimental_identity():
    inv = _linear_problem()
    assert inv._objective(inv.data)["total"] == 0
    assert inv._objective(2 * inv.data)["total"] == pytest.approx(1.0)
    for value in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="gain"):
            replace(inv.settings, gain=value)
    assert inv.modeler.observation_gain == inv.settings.gain_identity
    MaterialInversion(inv.modeler, inv.observed, inv.interval, inv.settings)
    del inv.modeler.observation_gain
    with pytest.raises(ValueError, match="instrument"):
        MaterialInversion(inv.modeler, inv.observed, inv.interval, inv.settings)
    inv.modeler.optimization_resume_state = {}
    with pytest.raises(ValueError, match="fresh"):
        MaterialInversion(
            inv.modeler,
            inv.observed,
            inv.interval,
            inv.settings,
            first_association=True,
        )
    inv.modeler.observation_gain = inv.settings.gain_identity
    with pytest.raises(ValueError, match="instrument"):
        MaterialInversion(
            inv.modeler,
            inv.observed,
            inv.interval,
            replace(inv.settings, excitation="another voltage"),
        )
    with pytest.raises(TypeError):
        inv.settings.optimizer["active_parameters"][0] = "rho"


def test_publication_matches_the_last_complete_optimizer_decision(monkeypatch):
    for outcome in ("accept", "reject", "observe", "publish", "after"):
        inv = _linear_problem()
        m = inv.modeler
        chain = (
            m.grid_handler,
            m.sim_time_handler,
            m.source_handler,
            m.receiver_handler,
            inv.material,
        )
        initial = inv.material.velocity_array.copy()
        if outcome == "reject":
            inv._confirm_proposal = Mock(return_value=None)
        if outcome == "publish":
            inv._publish = Mock(side_effect=partial(_interrupt_trial, inv))
        if outcome == "after":
            inv._complete_step = Mock(side_effect=partial(_after_step, inv))
        with monkeypatch.context() as patch:
            if outcome == "observe":
                patch.setattr(
                    MaterialOptimizer,
                    "observe",
                    partial(_interrupt_observation, inv, MaterialOptimizer.observe),
                )
            if outcome in ("observe", "publish", "after"):
                exc = pytest.raises(RuntimeError, inv.run_local)
                assert str(exc.value) == "stop"
                opt = inv.optimizer
                assert (
                    len(inv.history) == 1
                    and inv.misfit == inv.history[0]["best_misfit"]
                )
                assert not opt.searches and not opt.pairs
                assert opt.previous_x is opt.previous_g is opt.last_alpha is None
                assert (
                    opt.accepted
                    == opt.last_iteration
                    == opt.weak
                    == opt.total_receiver_calls
                    == 0
                )
            else:
                inv.run_local()
                assert inv.history[-1]["accepted"] == (outcome == "accept")
        assert inv.modeler is m
        assert chain == (
            m.grid_handler,
            m.sim_time_handler,
            m.source_handler,
            m.receiver_handler,
            inv.material,
        )
        fields = inv.material
        if outcome == "accept":
            assert fields.velocity_array[0] < initial[0]
        else:
            np.testing.assert_array_equal(fields.velocity_array, initial)
        axes = inv.optimizer.coordinates
        packed = axes.encode(
            fields.velocity_array, fields.damping_array, fields.density_array
        )
        np.testing.assert_allclose(axes.last_x, packed)
        assert np.all(m.wavefield_forward == fields.velocity_array[0])
        assert np.all(m.synthetic_waveform == fields.velocity_array[0])
        assert m.misfit == inv.misfit


def _interrupt_observation(inv, observe, **decision):
    observe(inv.optimizer, **decision)
    raise RuntimeError("stop")


def _interrupt_trial(inv, material, evaluation):
    if inv.history:
        inv.material.velocity_array = material.velocity_array
        raise RuntimeError("stop")
    MaterialInversion._publish(inv, material, evaluation)


def _after_step(inv, *args):
    MaterialInversion._complete_step(inv, *args)
    assert inv.optimizer.accepted == 1 and len(inv.history) == 2
    raise RuntimeError("stop")


def test_exact_continuation_reproduces_next_step_and_rejects_changed_problem():
    """Resume the algebraic receiver after one complete search."""
    whole = _linear_problem()
    whole.settings = replace(whole.settings, n_iterations=2)
    whole.run_local()
    split = _linear_problem()
    split.run_local()
    model = split.modeler
    model.optimization_resume_state = split.diagnostics["continuation"]
    model._restart_material_velocity_bounds = split.bounds
    before = split.material.velocity_array.copy()
    changed = MaterialInversion(
        model,
        split.observed,
        split.interval,
        replace(split.settings, taper_fraction=0.1),
    )
    with pytest.raises(ValueError, match="checkpoint"):
        changed.run_local()
    np.testing.assert_array_equal(before, split.material.velocity_array)
    resumed = MaterialInversion(model, split.observed, split.interval, split.settings)
    resumed.run_local()
    assert len(whole.history) == 3
    assert resumed.history[-1]["trial_misfit"] == whole.history[-1]["trial_misfit"]
    np.testing.assert_array_equal(
        resumed.material.velocity_array, whole.material.velocity_array
    )


def pending_memory_case():
    """Prepare a completed algebraic step and a larger L-BFGS memory."""
    from lab_uw.inversion.parameters import policy_digest

    split = _linear_problem()
    split.run_local()
    model = split.modeler
    saved = split.diagnostics["continuation"]
    old = saved["policy"]
    new = dict(old, memory=old["memory"] + 1)
    model.optimization_resume_state = saved
    model._restart_material_velocity_bounds = split.bounds
    changed = replace(split.settings, optimizer=new)
    params = dict(local_optimizer=new, local_material_mode=old["material_mode"])
    state = dict(
        pending_position=1,
        reference_position=1,
        reference_rec_n=2,
        pending_stopping=split.diagnostics,
        optimization_policy_fingerprint=policy_digest(old),
    )
    return split, changed, params, state


def test_block_update_requires_both_pzts_and_uses_each_width():
    indices = {"block": np.arange(2, 8), "pzt_1": np.arange(2), "pzt_2": np.array([8])}
    np.testing.assert_array_equal(
        _material_update_indices("block", indices), [0, 1, 2, 3, 7, 8]
    )
    for missing in (("pzt_1", "pzt_2"), ("pzt_1",), ("pzt_2",)):
        empty = dict.fromkeys(missing, np.arange(0))
        with pytest.raises(ValueError, match="two discretized PZTs"):
            _material_update_indices("block", indices | empty)
