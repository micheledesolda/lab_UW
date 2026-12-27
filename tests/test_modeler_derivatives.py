"""Contracts for the prepared measurement chain."""

from copy import deepcopy

import numpy as np
import pytest

from lab_uw.inversion.objective import relative_waveform_objective
from lab_uw.modeling.fd1d import receiver_adjoint, sample_receiver
from lab_uw.modeling.grid import Grid1D, SimulationTime
from lab_uw.modeling.materials import MaterialModel1D
from lab_uw.modeling.modeler import UltrasonicModeler
from lab_uw.modeling.receiver import Receiver
from lab_uw.modeling.source import Source


def _experiment():
    model = UltrasonicModeler()
    grid = model.grid_handler = Grid1D(grid_len=0.4, intervals=8)
    model.observed_time = np.arange(51) * 0.04
    clock = model.sim_time_handler = SimulationTime(
        model.observed_time, grid.dx, 0.6, 0.001, dt=0.01
    )
    t = clock.simulation_time
    pulse = np.sin(4 * np.pi * t) * np.exp(-3 * t)
    source = model.source = Source(stf_time=t, stf_waveform=pulse, radius=1)
    receiver = model.receiver = Receiver(position=0.4, radius=1)
    source.grid = receiver.grid = grid
    source.time_function = pulse
    source.spatial_function = np.eye(9)[0]
    receiver.spatial_function = np.r_[np.zeros(7), 0.2, 0.8]
    model.embedding_mode = "effective_surface"
    model.boundary_condition = "free"
    model.absorbing = False
    model.boundary_impedance = None
    model.source.injection = "body_force"
    model.receiver.quantity = "velocity"
    model.velocity_model_handler = MaterialModel1D(
        grid,
        velocity=np.linspace(0.3, 0.48, 9),
        density=np.repeat([2.0, 2.7, 2.2], 3),
        nu=np.linspace(0.0003, 0.0005, 9),
    )
    model.synthetic_waveform = np.array([42.0])
    return model


def test_scaled_half_objective_material_derivative():
    """Differentiate the entire heterogeneous chain including observation scale."""
    model = _experiment()
    accepted = model.velocity_model_handler
    material = accepted.with_properties(velocity=accepted.velocity_array * 1.01)
    trace, field = model.forward(material, store_wavefield=True)
    sampled, omitted = model.forward(material)
    assert omitted is None
    np.testing.assert_allclose(sampled, trace, atol=1e-14)
    field.setflags(write=False)
    data = np.roll(trace, 2)
    options = dict(spectral_gamma=0.65, taper_fraction=0.2)
    scale = 1.7
    loss = relative_waveform_objective(
        data, scale * trace, slice(None), return_gradient=True, **options
    )
    g = scale * loss["gradient_predicted"]
    derivatives = model.material_gradient(material, field, g, include_density=True)
    np.testing.assert_array_equal(
        model.material_gradient(material, field, g)[0], derivatives[0]
    )
    i = np.arange(9)
    dc, dn, dr = 0.04 * np.cos(i), 0.00015 * np.sin(i), 0.35 * np.cos(0.7 * i)
    analytic = sum(a @ b for a, b in zip(derivatives, (dc, dn, dr), strict=True))
    values = []
    h = 1e-5
    for step in (h, -h):
        trial = material.with_properties(
            velocity=material.velocity_array + step * dc,
            nu=material.damping_array + step * dn,
            density=material.density_array + step * dr,
        )
        predicted, _ = model.forward(trial)
        objective = relative_waveform_objective(
            data, scale * predicted, slice(None), **options
        )
        values.append(objective["total"])
    numerical = (values[0] - values[1]) / (4 * h)
    assert analytic == pytest.approx(numerical, rel=1e-7, abs=1e-10)
    assert model.velocity_model_handler is accepted
    np.testing.assert_array_equal(model.synthetic_waveform, [42.0])


def test_failed_evaluation_preserves_predictions():
    model = _experiment()
    accepted = model.velocity_model_handler
    foreign = deepcopy(accepted)
    foreign.grid = Grid1D(grid_len=0.6, intervals=8)
    with pytest.raises(ValueError, match="grid"):
        model.forward(foreign)
    field = np.zeros((model.sim_time_handler.num_t, 9))
    with pytest.raises(ValueError, match="grid"):
        model.material_gradient(foreign, field, model.observed_time)
    with pytest.raises(ValueError, match="unstable"):
        model.forward(accepted.with_properties(velocity=100 * accepted.velocity_array))
    model.absorbing = True
    with pytest.raises(NotImplementedError, match="absorbing"):
        model.material_gradient(accepted, field, model.observed_time)
    assert model.velocity_model_handler is accepted
    np.testing.assert_array_equal(model.synthetic_waveform, [42.0])


def test_velocity_sampling_transpose_includes_both_endpoints():
    field = np.array([[1.0, 2.0], [3.0, -1.0], [2.0, 4.0], [-1.0, 5.0]])
    weights = np.array([0.25, 0.75])
    g = np.array([2.0, 1.0, -1.0, 3.0])
    options = dict(quantity="velocity", delta_t=0.125)
    trace = sample_receiver(field, weights, delta_x=0.1, **options)
    adjoint = receiver_adjoint(g, weights, **options)
    assert trace @ g == np.sum(field * adjoint)
