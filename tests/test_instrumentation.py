"""Numerical regression against canonical pre-migration results."""

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from lab_uw.instrumentation import (
    Configuration,
    Pulse,
    voltage_transfer,
    internal_response_per_volt,
    response_from_cache,
    transfer_components,
    pulse_transform,
)
from lab_uw.instrumentation import equations

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/instrumentation"
PROFILES = ROOT / "lab_uw/instrumentation/profiles"


def profile_data(name):
    return json.loads((PROFILES / f"{name}.json").read_text())


def configuration(name="reference_Q80"):
    return Configuration.from_dict(profile_data(name))


def inputs():
    with np.load(FIXTURES / "steel_mobility.npz") as data:
        cache = dict(data)
    s = float(cache["laplace_sigma"]) + 2j * np.pi * cache["frequency_hz"]
    mob = equations.mobility_matrix(
        cache["mobility_even"], cache["mobility_odd"]
    )
    return cache, s, mob


def assert_relative_error(actual, expected, tolerance):
    error = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
    print(f"relative L2 {error:.6e} (limit {tolerance:.0e})")
    assert error < tolerance


@pytest.mark.parametrize(
    "profile", ["reference_Q80", "lateral_mechanical", "lateral_electrical"]
)
def test_four_frozen_waveforms(profile):
    data = profile_data(profile)
    cfg = Configuration.from_dict(data)
    pulse = Pulse(**data["source"])
    cache, _, _ = inputs()
    with np.load(FIXTURES / "waveforms.npz") as saved:
        time_s, expected = saved["trapezoid_time_s"], saved[profile]
    before = json.dumps(cfg.properties, sort_keys=True)
    for width, reference in zip([10, 100, 250, 500], expected, strict=True):
        y = response_from_cache(
            cache, time_s, cfg, replace(pulse, plateau_s=width * 1e-9)
        )
        assert_relative_error(y, reference, 3e-11)
    assert json.dumps(cfg.properties, sort_keys=True) == before


@pytest.mark.parametrize(
    "profile", ["reference_Q80", "lateral_mechanical", "lateral_electrical"]
)
def test_full_state_and_exact_conditional_factorization(profile):
    cfg = configuration(profile)
    _, s, mob = inputs()
    ix = np.linspace(0, len(s) - 1, 97, dtype=int)
    s, mob = s[ix], mob[ix]
    h = voltage_transfer(s, mob, cfg)
    state = internal_response_per_volt(s, mob, cfg)
    assert_relative_error(state["voltage_transfer"], h, 3e-11)
    parts = transfer_components(s, mob, cfg)
    product = (
        parts["transmit_N_per_V"]
        * parts["medium_loaded_m_s_per_N"]
        * parts["receive_V_per_m_s"]
    )
    assert_relative_error(product, h, 3e-13)
    np.testing.assert_allclose(
        parts["medium_loaded_m_s_per_N"],
        parts["medium_unloaded_m_s_per_N"] * parts["feedback"],
        rtol=3e-14,
    )
    assert np.max(np.abs(parts["feedback"] - 1)) > 1e-2
    np.testing.assert_allclose(
        state["steel_velocity_m_s_per_V"],
        np.einsum("nij,nj->ni", mob, state["total_tangential_force_N_per_V"]),
        rtol=3e-11,
    )
    assert parts["conditional_medium"]
    np.testing.assert_allclose(
        state["steel_velocity_m_s_per_V"],
        s[:, None] * state["steel_displacement_m_per_V"],
        rtol=3e-14,
    )


@pytest.mark.parametrize(
    "option",
    ["constant_Q", "KV", "Zener", "rigid_mass", "fixed_contact",
     "contact_mass", "backing_and_modes"],
)
def test_explored_options_preserve_simultaneous_solution(option):
    with_modes = option == "backing_and_modes"
    profile = "lateral_electrical" if with_modes else "reference_Q80"
    cfg = configuration(profile)
    mount = cfg.transmitter
    if option == "constant_Q":
        mount = replace(mount, ceramic_law="causal_constant_Q")
    if option == "KV":
        mount = replace(
            mount,
            adhesive_law=dict(
                law="kelvin_voigt", G_reference_Pa=1.2e9, viscosity_Pa_s=2.0
            ),
        )
    if option == "Zener":
        mount = replace(
            mount,
            adhesive_law=dict(
                law="zener",
                G_relaxed_Pa=1e9,
                G_unrelaxed_Pa=1.5e9,
                relaxation_time_s=4e-8,
            ),
        )
    if with_modes or option in ["rigid_mass", "fixed_contact", "contact_mass"]:
        mount = replace(
            mount,
            backing=dict(
                kind="contact_mass" if with_modes else option,
                mass_kg=1e-5,
                contact_stiffness_N_m=1e6,
                contact_damping_Ns_m=0.1,
            ),
        )
    cfg = replace(cfg, transmitter=mount)
    _, s, mob = inputs()
    ix = np.linspace(0, len(s) - 1, 91, dtype=int)
    s, mob = s[ix], mob[ix]
    h = voltage_transfer(s, mob, cfg)
    state = internal_response_per_volt(s, mob, cfg)
    assert np.isfinite(h).all()
    assert_relative_error(state["voltage_transfer"], h, 3e-11)


def test_zero_additional_options_and_equal_mounts():
    cfg = configuration()
    _, s, mob = inputs()
    s, mob = s[:130], mob[:130]
    base = voltage_transfer(s, mob, cfg)
    mount = replace(cfg.transmitter, backing={"kind": "free"})
    free = replace(cfg, transmitter=mount)
    np.testing.assert_allclose(
        voltage_transfer(s, mob, free), base, rtol=5e-14
    )
    symmetric = replace(cfg, receiver=cfg.transmitter)
    ref = equations.Reference.natural(cfg.properties)
    from lab_uw.instrumentation.api import _groups

    g = _groups(symmetric, s, ref, symmetric.transmitter)
    expected = equations.condensed(
        s / ref.omega, mob * ref.mechanical_impedance, g
    )
    np.testing.assert_allclose(
        voltage_transfer(s, mob, symmetric), expected, rtol=2e-13
    )


def test_pulse_linearity_and_timing_contract():
    s = 1e5 + 2j * np.pi * np.array([0, 1e6, 4.3e6, 6e6])
    a = pulse_transform(s, Pulse())
    b = pulse_transform(s, Pulse(voltage_V=-35))
    np.testing.assert_array_equal(a / 2, b)
    with pytest.raises(ValueError):
        Pulse(plateau_s=0)
    with pytest.raises(ValueError):
        Pulse(leading_edge_s=3e-9)
    cache, _, _ = inputs()
    with pytest.raises(ValueError):
        response_from_cache(
            cache, np.array([15.00013e-6]), configuration(), Pulse()
        )


def test_headless_import_requires_no_experiment_or_plotting():
    code = """
import sys
import lab_uw.instrumentation
blocked = ('matplotlib', 'tkinter', 'pandas', 'h5py', 'lab_uw.data_io',
           'lab_uw.workflows', 'fit_spectrum', 'lab_uw.validation',
           'local_optimization_FWI_velocity_1D')
assert not any(name == prefix or name.startswith(prefix + '.')
               for name in sys.modules for prefix in blocked)
"""
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


def test_nominal_control_direct_and_two_echoes():
    data = profile_data("nominal_50")
    cfg = Configuration.from_dict(data)
    pulse = Pulse(**data["source"])
    cache, _, _ = inputs()
    with np.load(FIXTURES / "waveforms.npz") as saved:
        time_s, expected = saved["nominal_time_s"], saved["nominal_50"]
    for width, reference in zip([10, 100, 250], expected, strict=True):
        y = response_from_cache(
            cache, time_s, cfg, replace(pulse, plateau_s=width * 1e-9)
        )
        assert_relative_error(y, reference, 3e-11)


def test_signed_pulse_and_external_observation_scale():
    from lab_uw.instrumentation.pulses import assigned_pulse, edge_source

    pulse = Pulse()
    np.testing.assert_allclose(
        assigned_pulse(np.array([0, 2.6, 5.2, 105.2, 107.6, 110.0]),
                       100, pulse.kind),
        [0, -35, -70, -70, -35, 0],
        rtol=1e-14, atol=1e-12,
    )
    for kind, area in (("rectangle", 100e-9), ("legacy_5ns", 100e-9),
                       ("trapezoid_plateau", 105e-9)):
        np.testing.assert_allclose(
            pulse_transform([0], replace(pulse, kind=kind)), [-70 * area],
            rtol=1e-14,
        )
    legacy = dict(width_bias_ns=0, fall_ns=5, rise_ns=5)
    np.testing.assert_allclose(edge_source([0], 100, legacy), [-70 * 100e-9])

    profile = profile_data("reference_Q80")
    cfg = Configuration.from_dict(profile)
    assert cfg.properties["pzt_e15"] < 0
    assert cfg.transmitter != cfg.receiver
    cache, _, _ = inputs()
    time_s = np.arange(1500, 1871) * 1e-8
    raw = response_from_cache(cache, time_s, cfg, pulse)
    positive = response_from_cache(
        cache, time_s, cfg, replace(pulse, voltage_V=70)
    )
    np.testing.assert_array_equal(raw, -positive)
    assert profile["metadata"]["observation_gain_100ns"] > 1
    profile["metadata"]["observation_gain_100ns"] = 1
    unscaled = response_from_cache(
        cache, time_s, Configuration.from_dict(profile), pulse
    )
    np.testing.assert_array_equal(raw, unscaled)
    unfiltered = response_from_cache(
        cache, time_s, cfg, pulse, apply_analysis_filter=False
    )
    assert np.linalg.norm(unfiltered - raw) / np.linalg.norm(raw) > 0.01


@pytest.mark.parametrize("side", [1e-4, 5e-3, 0.1])
def test_square_contact_area_uses_relative_tolerance(side):
    data = profile_data("reference_Q80")
    expected = side**2
    data["properties"].update(side=side, area=expected)
    assert Configuration.from_dict(data).properties["area"] == expected

    near = expected * (1 + 5e-13)
    data["properties"]["area"] = near
    assert Configuration.from_dict(data).properties["area"] == near

    for area in (expected * (1 + 2e-12), expected / 100):
        data["properties"]["area"] = area
        with pytest.raises(ValueError, match=r"area.*side².*1e-12"):
            Configuration.from_dict(data)


@pytest.mark.parametrize("field", ["area", "side"])
@pytest.mark.parametrize("value", [0.0, -1.0, np.inf, np.nan])
def test_square_contact_requires_finite_positive_geometry(field, value):
    data = profile_data("reference_Q80")
    data["properties"][field] = value
    message = f"{field} must be finite and positive"
    with pytest.raises(ValueError, match=message):
        Configuration.from_dict(data)


@pytest.mark.parametrize(
    "missing", [
        ("band_hz",),
        ("band_order",),
        ("filter_sampling_hz",),
        ("band_hz", "band_order", "filter_sampling_hz"),
    ],
)
def test_analysis_filter_metadata_only_required_when_enabled(missing):
    data = profile_data("reference_Q80")
    full = Configuration.from_dict(data)
    for field in missing:
        del data["properties"][field]
    physical = Configuration.from_dict(data)
    cache, s, mobility = inputs()
    s, mobility = s[:97], mobility[:97]
    pulse = Pulse(**data["source"])
    time_s = np.arange(1500, 1871) * 1e-8

    np.testing.assert_array_equal(
        voltage_transfer(s, mobility, physical),
        voltage_transfer(s, mobility, full),
    )
    for compute in (internal_response_per_volt, transfer_components):
        expected = compute(s, mobility, full)
        actual = compute(s, mobility, physical)
        assert actual.keys() == expected.keys()
        for key in expected:
            np.testing.assert_array_equal(actual[key], expected[key])
    np.testing.assert_array_equal(
        response_from_cache(
            cache, time_s, physical, pulse, apply_analysis_filter=False
        ),
        response_from_cache(
            cache, time_s, full, pulse, apply_analysis_filter=False
        ),
    )
    message = "Analysis filter requires properties: " + ", ".join(missing)
    with pytest.raises(ValueError, match=message):
        response_from_cache(
            cache, time_s, physical, pulse, apply_analysis_filter=True
        )
