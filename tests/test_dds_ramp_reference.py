"""Checks on the ramp law and the independent dissipative reference."""

import json
from pathlib import Path

import numpy as np
import pytest

from lab_uw.validation.elastic.ramps import ramp_regions, run_ramps
from lab_uw.validation.elastic.reference import (
    Layer, _free_displacement_transfer, open_scattering,
)


CONFIG = (
    Path(__file__).resolve().parents[1] / "configs" / "synthetic_validation"
)


def test_continuous_ramps_use_c_squared_density_and_kinematic_damping():
    cfg = json.loads((CONFIG / "v0_elastic_layers.json").read_text())
    cfg["ramp_width_cm"] = .05
    cfg["cases"]["s"]["damping_cm2_us"] = [.0001, .0002]
    regions = ramp_regions(cfg, "s")
    widths = [r.length_cm for r in regions]
    np.testing.assert_allclose(widths, [
        .45, .05, .125, .05, .65, .05, .125, .05, .45,
    ])
    assert sum(widths) == pytest.approx(sum(cfg["thicknesses_cm"]))
    ramp = regions[1]
    speed, rho, nu = ramp.sample(.25)
    assert speed**2 == pytest.approx(.75*.34**2 + .25*.15**2)
    assert rho == pytest.approx(.75*7.8 + .25*2.5)
    assert nu == pytest.approx(.25*.0001)
    assert rho*nu != pytest.approx(.25*2.5*.0001)
    for left, right in zip(regions, regions[1:]):
        np.testing.assert_allclose(left.sample(1.), right.sample(0.))
    assert len(list(ramp.layers(8))) == 8


def test_kv_tends_to_elastic_transfer():
    s = .5+2j*np.pi*np.linspace(.5, 2., 17)
    configs = [Layer(.41, .32, 2.6, nu) for nu in (0., 1e-12)]
    r = [
        _free_displacement_transfer(
            [layer], s, [0.], [1.], [.41], [1.],
        ) for layer in configs
    ]
    expected = 1/(s*2.6*.32*np.sinh(s*.41/.32))
    np.testing.assert_allclose(r[0], expected, rtol=3e-14)
    # Relative perturbation of complex stiffness is below 1.3e-10
    # over these frequencies; Re(s)>0 keeps away from cavity poles.
    np.testing.assert_allclose(r[1], r[0], rtol=2e-9)


def test_homogeneous_kv_attenuation_phase_and_free_ends():
    layer = Layer(.21, .21, 2.5, .0001)
    omega = 2*np.pi*np.array([.7, 1.2, 1.7])
    v2 = layer.velocity_cm_us**2
    angle = np.arctan(omega*layer.damping_cm2_us/v2)/2
    magnitude = np.hypot(v2, omega*layer.damping_cm2_us)**.5
    attenuation = omega/magnitude * np.sin(angle)
    wavenumber = omega/magnitude * np.cos(angle)
    gamma, _ = layer.propagation_parameters(1j*omega)
    transmitted_mode = np.exp(-gamma*layer.thickness_cm)
    np.testing.assert_allclose(
        abs(transmitted_mode), np.exp(-attenuation*layer.thickness_cm),
    )
    np.testing.assert_allclose(
        transmitted_mode/abs(transmitted_mode),
        np.exp(-1j*wavenumber*layer.thickness_cm),
    )
    assert np.all(np.diff(attenuation) > 0.)
    # Independent closed form: opposite free face with unit point force.
    # Use the polar square root of c²+sν for the finite bar response.
    s = .4+1j*omega
    material = v2+s*layer.damping_cm2_us
    speed = np.sqrt(abs(material))*np.exp(.5j*np.angle(material))
    length = layer.thickness_cm
    exact = 1/(layer.density_g_cm3*speed*np.sinh(s*length/speed))
    response = _free_displacement_transfer(
        [layer], s, [0.], [1.], [length], [1.],
    )*s
    np.testing.assert_allclose(abs(response), abs(exact), rtol=2e-14)
    np.testing.assert_allclose(np.angle(response/exact), 0., atol=2e-14)
    # The scaled transfer must survive strongly attenuated frequencies.
    _, t = open_scattering([layer]*10, 1., 1., [1., 10., 500.])
    assert np.all(np.isfinite(t)) and abs(t[-1]) < 1e-100


@pytest.fixture(scope="module")
def ramp_campaign(tmp_path_factory):
    root = tmp_path_factory.mktemp("dds-ramps")
    cfg = json.loads((CONFIG / "v0_ramps.json").read_text())
    cfg["benchmark"] = str(CONFIG / cfg["benchmark"])
    cfg["reference_subdivisions_per_ramp"] = [4, 8, 16]
    cfg["cases"].pop("s-elastic")
    for case in cfg["cases"].values():
        case["spatial_ppw"] = [4, 12, 24]
    path = root / "config.json"
    path.write_text(json.dumps(cfg))
    return root, run_ramps(path, root)


def test_independent_reference_refines_before_comparing_fd(ramp_campaign):
    root, summary = ramp_campaign
    for group in summary["groups"]:
        name = group["name"]
        report = group["levels"][0]["fixed_physical_reference"]
        rows = report["refinement"]
        diffs = [row["relative_l2_from_previous"] for row in rows[1:]]
        assert 0. < diffs[1] < diffs[0]/2
        assert report["relative_l2_spatial_sensitivity"] == diffs[1]
        with np.load(root / name / "independent_reference.npz") as data:
            idx = data["window_indices"]
            final = data["subdivision_16_velocity"][idx]
            coarse = data["subdivision_8_velocity"][idx]
            assert np.linalg.norm(final-coarse)/np.linalg.norm(final) == (
                pytest.approx(diffs[1])
            )
        assert set(group["levels"][0]["comparisons"]) == {
            "physical_reference", "finest_fd",
        }


def test_ramp_fd_has_fixed_physics_and_preserves_nodal_rules(ramp_campaign):
    root, summary = ramp_campaign
    for group in summary["groups"]:
        name, levels = group["name"], group["levels"]
        first = levels[0]
        with np.load(root / name / "level-1" / "traces.npz") as data:
            anchor = dict(data)
        for j, level in enumerate(levels, 1):
            assert level["layers"] == first["layers"]
            assert level["assembly"] == first["assembly"]
            assert level["gain"] == 1.7
            with np.load(root / name / f"level-{j}" / "traces.npz") as data:
                for key in ("time_us", "window_indices", "stf",
                            "physical_reference_velocity"):
                    np.testing.assert_array_equal(data[key], anchor[key])
                dx = level["dx_cm"]
                assert dx*np.sum(data["fd_source_spatial_weights"]) == (
                    pytest.approx(1.)
                )
                assert np.sum(data["fd_receiver_spatial_weights"]) == (
                    pytest.approx(1.)
                )
                r = level["fd_profile_regions"]["groove_sb1"]
                x = data["fd_x_cm"]
                index = (x >= r["first_cm"]) & (x <= r["last_cm"])
                host, gouge = level["layers"][:2]
                rho = np.linspace(host["density_g_cm3"],
                                  gouge["density_g_cm3"], r["nodes"])
                np.testing.assert_allclose(
                    data["fd_model_density_g_cm3"][index], rho,
                )
                # One ramp node adopts gouge speed/damping. With at
                # least two nodes the FD law uses ordinal fractions.
                if r["nodes"] == 1:
                    c2 = [gouge["velocity_cm_us"]**2]
                else:
                    c2 = np.linspace(host["velocity_cm_us"]**2,
                                     gouge["velocity_cm_us"]**2, r["nodes"])
                np.testing.assert_allclose(
                    data["fd_model_velocity_cm_us"][index]**2, c2,
                )
                gouge_nu = level["assembly"]["gouge_damping_1"]
                nu = ([gouge_nu] if r["nodes"] == 1 else
                      np.linspace(0., gouge_nu, r["nodes"]))
                np.testing.assert_allclose(
                    data["fd_model_damping_cm2_us"][index], nu,
                )
                residual = (
                    data["fd_velocity"] - data["physical_reference_velocity"]
                )
                np.testing.assert_array_equal(
                    residual, data["physical_reference_residual_velocity"],
                )
        assert levels[-1]["comparisons"]["physical_reference"][
            "waveform_relative_l2_norm"
        ] < first["comparisons"]["physical_reference"][
            "waveform_relative_l2_norm"
        ]


def test_ramp_plots_regenerate_from_npz(ramp_campaign):
    from lab_uw.validation.elastic.render import render_campaign

    root, _ = ramp_campaign
    assert not list(root.rglob("*.png"))
    render_campaign(root)
    for name in ("ramp_refinement.png", "s-kv/level-3/comparison.png"):
        assert (root / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
