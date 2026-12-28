"""Forward-only checks on the resolved record and FD series."""

import json
from pathlib import Path

import numpy as np
import pytest

from lab_uw.validation.elastic.operational import _resolve_record
from lab_uw.validation.elastic.operational import run_operational


ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "configs" / "experiments" / "dds.json"
BENCHMARK = ROOT / "configs" / "synthetic_validation" / "v0_s10938.json"


def test_resolve_record_without_executing_save_only_workflow():
    from lab_uw.configuration.experiment import load_experiment

    before = CONTROL.read_bytes()
    cfg = json.loads(BENCHMARK.read_text())
    params, stf, assembly, source, time, data = _resolve_record(
        CONTROL, cfg["record"], thickness_column=cfg["thickness_column"]
    )
    assert source["thickness_column"] == assembly["thickness_column"] == "rgt_lt_mm"
    assert load_experiment(CONTROL)["params"]["thickness_column"] == "lt_ec_mm"
    assert CONTROL.read_bytes() == before
    assert source["record"] == 10938 and source["uw_idx"] == 2
    assert source["preselection_export_only"]
    expected_emission_s = 3268.45 + 2 * (4186.15 - 3268.45) / 9232
    assert source["acquisition_time_s"] == pytest.approx(
        expected_emission_s, abs=1e-8, rel=0
    )
    assert source["source_selection"]["stf_name"] == "s_70V_100nm"
    assert source["source_amplitude"] == 2.6
    assert params["frequency_cutoff"] == 6.
    assert params["impedance_points_per_wavelength"] == 4
    assert assembly["gouge_thickness_1"] == pytest.approx(.079064670188151)
    assert assembly["gouge_thickness_1"] == assembly["gouge_thickness_2"]
    assert len(time) == len(data) == 625
    np.testing.assert_allclose(np.diff(time), .04)
    assert len(stf.waveform_data) == 288


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    root = tmp_path_factory.mktemp("record-10938")
    cfg = json.loads(BENCHMARK.read_text())
    cfg["control"] = str(CONTROL)
    cfg["spatial_ppw_multipliers"] = [1, 2, 3]
    cfg["reference_subdivisions_per_ramp"] = [4, 8, 16]
    config_path = root / "settings.json"
    config_path.write_text(json.dumps(cfg))
    return root, run_operational(config_path, root)


def test_operational_grid_refinements_and_metrics(study):
    root, summary = study
    nominal = summary["nominal_operational_grid"]
    assert nominal["nodes"] == 1918
    assert nominal["dx_cm"] == pytest.approx(.0033323575067169026)
    assert all(
        region["nodes"] == 15
        for name, region in nominal["fd_profile_regions"].items()
        if name.startswith("groove_")
    )
    assert summary["windows"]["global"] == pytest.approx([20.92, 24.96])
    assert summary["windows"]["local"] == pytest.approx([21.20, 24.96])
    for group in summary["groups"]:
        levels = group["levels"]
        for level in levels:
            assert level["assembly"] == nominal["assembly"]
            assert level["layers"] == nominal["layers"]
            assert level["fd_trace_scale"] == 1.
            assert level["gain"] == 2.6
        assert len({level[group["axis"]] for level in levels}) == 3
        if group["axis"] == "dx_cm":
            assert len({level["dt_us"] for level in levels}) == 1
        else:
            assert len({level["dx_cm"] for level in levels}) == 1
        prior = None
        for i, level in enumerate(levels, 1):
            path = root / group["name"] / f"level-{i}" / "traces.npz"
            with np.load(path) as stored:
                arrays = dict(stored)
            idx = arrays["window_indices"]
            target = group["name"].split("-")[0]
            np.testing.assert_array_equal(
                idx, arrays[f"{target}_window_indices"],
            )
            ref = arrays["physical_reference_velocity"]
            fd = arrays["fd_velocity"]
            np.testing.assert_array_equal(
                fd-ref, arrays["physical_reference_residual_velocity"],
            )
            error = np.linalg.norm((fd-ref)[idx])/np.linalg.norm(ref[idx])
            metrics = level["comparisons"]["physical_reference"]
            assert metrics["waveform_relative_l2_norm"] == pytest.approx(error)
            assert metrics["waveform_relative_squared_l2"] == pytest.approx(
                error**2
            )
            if prior is not None:
                for key in ("time_us", "window_indices", "stf",
                            "physical_reference_velocity"):
                    np.testing.assert_array_equal(arrays[key], prior[key])
            prior = arrays


def test_regenerate_plots_from_record_archives(study):
    from lab_uw.validation.elastic.render import render_campaign

    root, _ = study
    assert not list(root.rglob("*.png"))
    archive = root / "global-spatial" / "level-3" / "traces.npz"
    before = archive.read_bytes()
    render_campaign(root)
    assert archive.read_bytes() == before
    for path in ("ramp_refinement.png",
                 "local-temporal/level-3/comparison.png",
                 "global-temporal/level-1/comparison.png"):
        assert (root / path).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
