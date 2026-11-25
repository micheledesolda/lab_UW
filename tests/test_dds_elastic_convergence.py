"""Refinement invariants for the elastic and KV DDS controls."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from lab_uw.validation.elastic.benchmark import _diagnostics
from lab_uw.validation.elastic.convergence import (
    _operator_contract, _trend, run_campaign,
)


CONTROL = (
    Path(__file__).resolve().parents[1] / "configs" / "synthetic_validation"
    / "v0_convergence_quick.json"
)


@pytest.fixture(scope="module")
def campaign(tmp_path_factory):
    root = tmp_path_factory.mktemp("dds-refinement")
    run_campaign(CONTROL, root)
    summary = json.loads((root / "summary.json").read_text())
    return root, {group["name"]: group for group in summary["groups"]}


def _product(root, name, index):
    with np.load(root / name / f"level-{index+1}" / "traces.npz") as data:
        return dict(data)


@pytest.mark.parametrize("wave", ["p", "s"])
def test_spatial_and_temporal_controls_preserve_physics(campaign, wave):
    root, groups = campaign
    spatial = groups[f"{wave}-layered"]["levels"]
    homogeneous = groups[f"{wave}-homogeneous"]["levels"]
    temporal = groups[f"{wave}-temporal"]["levels"]
    assert len({level["dx_cm"] for level in spatial}) == 3
    assert len({level["dt_us"] for level in temporal}) == 3
    assert len({level["dx_cm"] for level in temporal}) == 1
    assert groups[f"{wave}-temporal"]["trend_against_physical_reference"][
        "adjacent_observed_orders"
    ] is None
    for layered, uniform in zip(spatial, homogeneous):
        assert layered["dx_cm"] == uniform["dx_cm"]
        assert layered["dt_us"] == uniform["dt_us"]
        assert not uniform["sampled_material_interfaces_cm"]

    for name, levels in ((f"{wave}-layered", spatial),
                         (f"{wave}-temporal", temporal)):
        first = _product(root, name, 0)
        finest = _product(root, name, len(levels)-1)["fd_velocity"]
        for i, level in enumerate(levels):
            assert level["layers"] == levels[0]["layers"]
            assert level["gain"] == 1.7
            assert level["scheduler_cfl_squared_indicator"] <= .16 + 1e-14
            _operator_contract(level)
            archived = _product(root, name, i)
            for key in ("time_us", "stf_time_us", "stf", "window_indices",
                        "physical_reference_velocity"):
                np.testing.assert_array_equal(archived[key], first[key])
            if name.endswith("temporal"):
                for key in ("fd_x_cm", "fd_model_velocity_cm_us",
                            "fd_model_density_g_cm3",
                            "fd_source_spatial_weights",
                            "fd_receiver_spatial_weights"):
                    np.testing.assert_array_equal(archived[key], first[key])
            np.testing.assert_array_equal(archived["finest_fd_velocity"],
                                          finest)
            idx = archived["window_indices"]
            ref = archived["physical_reference_velocity"][idx]
            fd = archived["fd_velocity"][idx]
            expected = np.sum((fd-ref)**2) / np.sum(ref**2)
            metric = level["comparisons"]["physical_reference"]
            assert metric["waveform_relative_squared_l2"] == pytest.approx(
                expected
            )
            assert metric["waveform_relative_l2_norm"] == pytest.approx(
                np.sqrt(expected)
            )
            steps = np.diff(archived["fd_simulation_time_us"])
            np.testing.assert_allclose(steps, level["dt_us"])
            assert level["fixed_physical_reference"]["dt_us"] <= .002
        assert levels[-1]["comparisons"]["finest_fd"][
            "waveform_relative_l2_norm"] == 0.
        assert levels[-1]["comparisons"]["physical_reference"][
            "waveform_relative_l2_norm"] > 0.


def test_interface_translation_and_effective_geometry(campaign):
    root, groups = campaign
    levels = groups["p-interfaces"]["levels"]
    anchor = levels[1]
    assert anchor["interface_translation_cm"] == 0.
    for i, level in enumerate(levels):
        dx = level["dx_cm"]
        assert dx == anchor["dx_cm"]
        prescribed = np.array(level["prescribed_layer_boundaries_cm"])
        np.testing.assert_allclose(
            prescribed, np.array(anchor["prescribed_layer_boundaries_cm"])
            + level["interface_translation_cm"], atol=1e-14,
        )
        arrays = _product(root, "p-interfaces", i)
        x, speed = arrays["fd_x_cm"], arrays["fd_model_velocity_cm_us"]
        changes = np.flatnonzero(np.diff(speed))
        np.testing.assert_allclose(
            level["sampled_material_interfaces_cm"],
            (x[changes]+x[changes+1])/2, atol=1e-14,
        )
        assert np.all(abs(
            prescribed-np.asarray(level["sampled_material_interfaces_cm"])
        ) <= dx/2 + 1e-14)
        assert "finest_fd" not in level["comparisons"]


def test_kv_results_remain_grid_self_consistency(campaign):
    root, groups = campaign
    kv = groups["s-kv"]
    assert kv["kind"] == "kv_grid_self_consistency"
    assert kv["trend_against_physical_reference"] is None
    assert len(kv["levels"]) == 3
    for i, level in enumerate(kv["levels"]):
        assert set(level["comparisons"]) == {"finest_fd"}
        assert level["assembly"]["gouge_density_1"] == 2.5
        archived = _product(root, "s-kv", i)
        assert set(archived["fd_model_damping_cm2_us"]) == {0., .00008, .00010}
        assert "physical_reference_velocity" not in archived
    with (root / "metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert {r["comparison"] for r in rows if r["group"] == "s-kv"} == {
        "finest_fd"
    }


def test_operator_contract_rejects_aperture_drift(campaign):
    _, groups = campaign
    from copy import deepcopy

    level = deepcopy(groups["p-layered"]["levels"][0])
    level["configuration"]["physics"]["source_receiver_config"][
        "source_extension_cm"
    ] = level["dx_cm"]
    with pytest.raises(ValueError, match="endpoint"):
        _operator_contract(level)


def test_observed_trends_respect_reference_sensitivity():
    scales = [1., .5, .25]
    trend = _trend(scales, [.4, .1, .025], 1e-5)
    np.testing.assert_allclose(trend["adjacent_observed_orders"], [2., 2.])
    assert trend["asymptotic_regime_established"] is False
    result = _trend(scales, [.4, .2, .23], 1e-5)
    assert result["classification"] == "nonmonotonic"
    assert result["adjacent_observed_orders"] is None
    plateau = _trend(scales, [.10001, .10000, .100001], 1e-4)
    assert plateau["classification"] == "changes_unresolved"
    assert plateau["adjacent_observed_orders"] is None


def test_spectral_metrics_distinguish_amplitude_phase_and_delay():
    time = np.arange(256)*.01
    delay = .035
    frequencies = np.arange(2, 5)/2.56

    def signal(t):
        return np.cos(2*np.pi*frequencies[:, None]*t).sum(axis=0)

    metrics, arrays = _diagnostics(
        time, .8*signal(time-delay), signal(time), np.arange(time.size), {
            "tukey_fraction": 0., "band_mhz": [.7, 1.6],
            "relative_amplitude_floor": .05,
        },
    )
    assert metrics["fd_to_reference_rms_ratio"] == pytest.approx(.8)
    assert metrics["fd_minus_reference_phase_slope_delay_us"] == pytest.approx(
        delay
    )
    assert metrics["usable_phase_bins"] == 3
    assert np.all(np.isnan(
        arrays["wrapped_phase_error_rad"][~arrays["usable_phase_bins"]]
    ))


def test_figures_regenerate_from_saved_campaign(campaign):
    from lab_uw.validation.elastic.render import render_campaign

    root, _ = campaign
    assert not list(root.rglob("*.png"))
    archive = root / "s-kv" / "level-1" / "traces.npz"
    previous = archive.read_bytes()
    render_campaign(root)
    assert archive.read_bytes() == previous
    for name in ("elastic_refinement.png", "interface_sensitivity.png",
                 "kv_refinement.png", "s-kv/level-1/comparison.png"):
        assert (root / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
