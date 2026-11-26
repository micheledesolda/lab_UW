"""Check Kelvin–Voigt face bridges and archive-only diagnostics."""

import json

import numpy as np

from lab_uw.validation.elastic import face_diagnostic as diagnostic
from lab_uw.validation.elastic.benchmark import _face_modulus_layers
from lab_uw.validation.elastic.reference import Layer, _free_displacement_transfer


def test_bridge_preserves_complex_face_modulus_and_integrated_mass():
    dx = .125
    velocity = np.array([.33, .16, .20])
    density = np.array([7.8, 2.5, 4.5])
    damping = np.array([0., .0001, .0003])
    inputs = (velocity, density, damping)
    before = tuple(values.copy() for values in inputs)
    for values in inputs:
        values.flags.writeable = False
    layers, coefficients = diagnostic._face_profile(dx, *inputs)
    s = .15+2j*np.pi*3.
    nodal = density*(velocity**2+s*damping)
    expected = .5*(nodal[:-1]+nodal[1:])
    actual = [
        layer.density_g_cm3*(layer.velocity_cm_us**2+s*layer.damping_cm2_us)
        for layer in layers
    ]
    np.testing.assert_allclose(actual, expected, rtol=1e-15)
    np.testing.assert_allclose(
        coefficients["node_mass_per_area_g_cm2"],
        dx*density*[.5, 1., .5],
    )
    np.testing.assert_allclose(
        sum(layer.thickness_cm*layer.density_g_cm3 for layer in layers),
        dx*density@[.5, 1., .5],
    )
    for values, copy in zip(inputs, before):
        np.testing.assert_array_equal(values, copy)


def test_elastic_limit_reproduces_legacy_bridge():
    dx = .125
    velocity = np.repeat([.33, .16], 3)
    density = np.repeat([7.8, 2.5], 3)
    legacy_geometry = [Layer(2.5*dx, .33, 7.8), Layer(2.5*dx, .16, 2.5)]
    legacy = _face_modulus_layers(legacy_geometry, dx)
    rho = (7.8+2.5)/2
    c2 = (7.8*.33**2+2.5*.16**2)/(2*rho)
    assert legacy == [
        Layer(2*dx, .33, 7.8), Layer(dx, np.sqrt(c2), rho),
        Layer(2*dx, .16, 2.5),
    ]
    assert diagnostic._face_profile(dx, velocity, density, np.zeros(6))[0] == legacy


def test_homogeneous_kv_bridge_reproduces_closed_form_free_bar():
    dx, c, rho, nu = .125, .24, 3., .0002
    layers, _ = diagnostic._face_profile(
        dx, np.full(5, c), np.full(5, rho), np.full(5, nu),
    )
    assert len(layers) == 1
    length = 4*dx
    s = .15+2j*np.pi*np.linspace(1., 6., 8)
    complex_c = np.sqrt(c*c+s*nu)
    exact = 1/(rho*complex_c*np.sinh(s*length/complex_c))
    calculated = s*_free_displacement_transfer(
        layers, s, [0.], [1.], [length], [1.],
    )
    np.testing.assert_allclose(calculated, exact, rtol=3e-14)
    exponent, _ = layers[0].propagation_parameters(1j*s.imag)
    assert np.all(exponent.real > 0.)
    assert np.all(exponent.imag > 0.)


def test_decomposition_and_regeneration_without_solving(tmp_path, monkeypatch):
    from lab_uw.validation.elastic.render import render_campaign

    def forbidden(*args, **kwargs):
        raise AssertionError("Rendering must use saved results")

    monkeypatch.setattr(diagnostic, "_fixed_reference", forbidden)
    monkeypatch.setattr(diagnostic, "_propagate", forbidden)
    t = .04*np.arange(251)
    idx = np.arange(25, 225)
    traces = {"FD": .8*np.sin(2*np.pi*(t-.04)),
              "C": np.sin(2*np.pi*t), "D": .9*np.sin(2*np.pi*(t-.01))}
    output = {"synthetic_time_us": t,
              **{f"synthetic_{tag}": trace for tag, trace in traces.items()}}
    report = diagnostic._comparison(
        output, "synthetic", t, idx, traces,
        {"band_mhz": [.1, 6], "relative_amplitude_floor": .05,
         "tukey_fraction": .1},
    )["residual_relation"]
    np.testing.assert_allclose(
        report["FD-C_squared_norm_over_C_squared"],
        report["FD-D_squared_norm_over_C_squared"]
        + report["D-C_squared_norm_over_C_squared"]
        + report["twice_dot_product_over_C_squared"],
    )
    root = tmp_path/"level-1-A"
    root.mkdir()
    np.savez_compressed(root/"traces.npz", **output)
    (tmp_path/"summary.json").write_text(json.dumps({
        "kind": "face_diagnostic",
        "levels": [{"archive_level": 1, "variants": {"A": {}}}],
    }))
    render_campaign(tmp_path)
    assert (root/"comparison.png").read_bytes().startswith(b"\x89PNG")
