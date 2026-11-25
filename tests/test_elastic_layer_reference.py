"""Elastic identities and checks against the operational DDS kernel."""

import json
from pathlib import Path

import numpy as np
import pytest

from lab_uw.validation.elastic.benchmark import run_case
from lab_uw.validation.elastic.reference import Layer, free_response
from lab_uw.validation.elastic.reference import open_scattering


CONTROL = (
    Path(__file__).resolve().parents[1] / "configs" / "synthetic_validation"
    / "v0_elastic_layers.json"
)
FREQUENCIES = np.linspace(0., 2., 81)
OMEGA = 2 * np.pi * FREQUENCIES
# Fewer than five 2x2 products at moderate contrast. The bound leaves
# room for roundoff and cancellation in transmission and power.
ROUND_OFF = 100 * np.finfo(float).eps


def _interface(left, right):
    return (left-right)/(left+right), 2*left/(left+right)


def _power(reflected, transmitted, left, right):
    return abs(reflected)**2 + right/left*abs(transmitted)**2


def test_homogeneous_and_one_sharp_interface():
    layer = Layer(.7, .35, 7.8)
    z = layer.impedance
    r, t = open_scattering([layer], z, z, FREQUENCIES)
    np.testing.assert_allclose(r, 0., atol=ROUND_OFF)
    np.testing.assert_allclose(
        t, np.exp(-1j*OMEGA*layer.travel_time_us), rtol=ROUND_OFF,
    )

    right = .45*z
    r, t = open_scattering([], z, right, FREQUENCIES)
    expected_r, expected_t = _interface(z, right)
    np.testing.assert_allclose(r, expected_r, rtol=ROUND_OFF)
    np.testing.assert_allclose(t, expected_t, rtol=ROUND_OFF)
    # Stress reflection has opposite sign to velocity reflection.
    np.testing.assert_allclose(-r, (right-z)/(right+z), rtol=ROUND_OFF)
    np.testing.assert_allclose(t*right/z, 1-r, rtol=ROUND_OFF)
    np.testing.assert_allclose(_power(r, t, z, right), 1., atol=ROUND_OFF)


def test_finite_layer_matches_multiple_reflection_sum():
    slab = Layer(.15, .16, 2.5)
    left, right = 2.7, 3.4
    z = slab.impedance
    r01, t01 = _interface(left, z)
    r10, t10 = _interface(z, left)
    r12, t12 = _interface(z, right)
    p = np.exp(-1j*OMEGA*slab.travel_time_us)
    recirculation = 1 - r10*r12*p**2
    r, t = open_scattering([slab], left, right, FREQUENCIES)
    np.testing.assert_allclose(
        t, t01*t12*p/recirculation, atol=ROUND_OFF,
    )
    np.testing.assert_allclose(
        r, r01 + t01*t10*r12*p**2/recirculation, atol=ROUND_OFF,
    )
    np.testing.assert_allclose(
        _power(r, t, left, right), 1., atol=ROUND_OFF,
    )


def test_two_gouges_match_interface_recursion_and_conserve_power():
    cfg = json.loads(CONTROL.read_text())
    for case in cfg["cases"].values():
        layers = [
            Layer(*values) for values in zip(
                cfg["thicknesses_cm"], case["velocities_cm_us"],
                cfg["densities_g_cm3"],
            )
        ]
        z = [layers[0].impedance, *(layer.impedance for layer in layers),
             layers[-1].impedance]
        r, t = _interface(*z[-2:])
        for i in reversed(range(len(layers))):
            p = np.exp(-1j*OMEGA*layers[i].travel_time_us)
            r01, t01 = _interface(z[i], z[i+1])
            r10, t10 = _interface(z[i+1], z[i])
            denominator = 1 - r10*r*p**2
            t = t01*t*p/denominator
            r = r01 + t01*t10*r*p**2/denominator
        actual_r, actual_t = open_scattering(layers, z[0], z[-1], FREQUENCIES)
        np.testing.assert_allclose(actual_r, r, atol=ROUND_OFF)
        np.testing.assert_allclose(actual_t, t, atol=ROUND_OFF)
        np.testing.assert_allclose(
            _power(actual_r, actual_t, z[0], z[-1]), 1., atol=ROUND_OFF,
        )


def test_free_homogeneous_fft_preserves_delay_sign_and_echo_amplitude():
    layer = Layer(1., .5, 5.)
    dt = .005
    time = np.arange(2001)*dt
    pulse = np.zeros_like(time)
    keep = time <= 1.
    pulse[keep] = np.sin(np.pi*time[keep])**6
    _, velocity, _ = free_response(
        [layer], dt, pulse, [0.], [1.], [1.], [1.],
    )
    expected = np.zeros_like(time)
    # At two free faces: 1/sinh(s*tau) = 2*sum exp(-(2k+1)*s*tau).
    for delay in (2., 6., 10.):
        expected += 2/layer.impedance*np.interp(
            time-delay, time, pulse, left=0., right=0.,
        )
    # exp(-24) image damping plus FFT roundoff, after undoing the
    # causal exponential on the retained record.
    np.testing.assert_allclose(velocity, expected, atol=2e-9, rtol=0.)


@pytest.mark.parametrize("polarization", ["p", "s"])
def test_dds_layered_forward_uses_free_elastic_kernel(polarization):
    cfg = json.loads(CONTROL.read_text())
    report, arrays = run_case(cfg, polarization)
    assert report["gain"] == cfg["gain"]
    assert report["damping_cm2_us"] == 0.
    assert max(report["padding_relative_l2_norm_by_reference"].values()) < 1e-8
    np.testing.assert_array_equal(
        arrays["residual_velocity"],
        arrays["fd_velocity"] - arrays["reference_velocity"],
    )
    # In this fixed-grid high-contrast fixture the arithmetic
    # stiffness dominates the sharp-interface discrepancy. The
    # bridge must explain most of the residual, not merely improve
    # the fit by rescaling or time-shifting. This compares models,
    # not resolutions or a tolerance for the sharp-interface physics.
    sharp = report["metrics"]["waveform_relative_l2_norm"]
    midpoint = report["node_midpoint_metrics"]["waveform_relative_l2_norm"]
    bridge = report["face_modulus_diagnostic_metrics"]
    assert 0. < bridge["waveform_relative_l2_norm"] < .25*min(sharp, midpoint)
    assert bridge["usable_phase_bins"] >= 2
    assert np.all(np.isnan(
        arrays["wrapped_phase_error_rad"][~arrays["usable_phase_bins"]]
    ))


def test_dds_homogeneous_has_correct_reference_scale_and_timing():
    cfg = json.loads(CONTROL.read_text())
    cfg["densities_g_cm3"] = [7.8]*5
    cfg["cases"]["p"]["velocities_cm_us"] = [.56]*5
    # Retain the layered P fixture's 0.005 cm spacing even though
    # removing the gouge raises the minimum wave speed to 0.56 cm/us.
    cfg["points_per_wavelength"] = 56
    report, _ = run_case(cfg, "p")
    values = report["metrics"]
    # At 56 PPW at cutoff, the bulk phase-speed error is O((k*dx)^2).
    # Over the direct passage and first echo (about 20 wavelengths
    # at cutoff), a 5% norm budget detects sign, gain or lag errors
    # without asserting exact cancellation of accumulated dispersion.
    assert values["waveform_relative_l2_norm"] < .05
    assert abs(values["fd_to_reference_rms_ratio"] - 1) < .02
