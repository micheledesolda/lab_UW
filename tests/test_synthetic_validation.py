import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest

from lab_uw.validation.synthetic.cli import load_configuration, run_validation
from lab_uw.validation.synthetic.metrics import (
    normalized_arrival_time,
    profile_relative_l2_norm,
)
from lab_uw.validation.synthetic.models import (
    apply_candidate,
    build_dds_assembly,
    cartesian_candidates,
    refined_axes,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs" / "synthetic_validation"


class SyntheticModelConfigurationTests(unittest.TestCase):
    def test_case_inherits_base_and_builds_physical_assembly(self):
        config, _ = load_configuration(
            ROOT / "configs" / "synthetic_validation" / "impedance_contrast.json"
        )
        assembly = build_dds_assembly(config, model_section="truth_model")
        self.assertTrue(assembly["density_model_enabled"])
        self.assertEqual(assembly["gouge_density_1"], 2.4)
        self.assertEqual(assembly["gouge_velocity_2"], 0.2)
        self.assertEqual(assembly["sample_dimensions"][1], 0.05)

        asymmetric, _ = load_configuration(
            ROOT / "configs" / "synthetic_validation" / "asymmetric_velocity.json"
        )
        self.assertEqual(
            set(asymmetric["inversion"]["coarse_axes"]),
            {"gouge_velocity_1", "gouge_velocity_2"},
        )

    def test_thickness_candidate_updates_both_public_representations(self):
        config, _ = load_configuration(
            ROOT / "configs" / "synthetic_validation" / "base.json"
        )
        assembly = build_dds_assembly(config, model_section="initial_model")
        candidate = apply_candidate(
            assembly,
            {"gouge_thickness_1": 0.04, "gouge_thickness_2": 0.06},
        )
        self.assertEqual(candidate["gouge_thickness_1"], 0.04)
        self.assertEqual(candidate["gouge_thickness_2"], 0.06)
        self.assertEqual(candidate["sample_dimensions"][1], 0.04)
        self.assertEqual(candidate["sample_dimensions"][3], 0.06)

    def test_cartesian_and_refined_axes_are_deterministic(self):
        coarse = {
            "gouge_velocity_common": [0.18, 0.20, 0.22],
            "gouge_density_common": [2.0, 2.4],
        }
        candidates = cartesian_candidates(coarse)
        self.assertEqual(len(candidates), 6)
        fine = refined_axes(
            coarse,
            {"gouge_velocity_common": 0.20, "gouge_density_common": 2.4},
            points_per_axis=3,
            bounds={"gouge_density_common": [1.5, 3.0]},
        )
        np.testing.assert_allclose(fine["gouge_velocity_common"], [0.18, 0.20, 0.22])
        np.testing.assert_allclose(fine["gouge_density_common"], [2.0, 2.4, 2.8])


class ValidationMetricTests(unittest.TestCase):
    def test_relative_arrival_threshold_is_amplitude_scale_invariant(self):
        time = np.arange(20, dtype=float) * 0.1
        waveform = np.zeros(20)
        waveform[7:] = np.linspace(0.1, 1.0, 13)
        self.assertEqual(
            normalized_arrival_time(time, waveform),
            normalized_arrival_time(time, 17.0 * waveform),
        )

    def test_profile_error_is_zero_across_different_grids(self):
        truth_x = np.linspace(0.0, 1.0, 101)
        recovered_x = np.linspace(0.0, 1.0, 21)
        self.assertAlmostEqual(
            profile_relative_l2_norm(
                truth_x, 2.0 * truth_x + 1.0,
                recovered_x, 2.0 * recovered_x + 1.0,
            ),
            0.0,
            places=13,
        )


class SyntheticValidationEndToEndTests(unittest.TestCase):
    def test_homogeneous_case_recovers_known_common_velocity(self):
        config, base = load_configuration(
            ROOT / "configs" / "synthetic_validation" / "homogeneous.json"
        )
        config["numerics"] = {
            "truth_points_per_wavelength": 12,
            "inversion_points_per_wavelength": 8,
        }
        config["inversion"]["coarse_axes"] = {
            "gouge_velocity_common": [0.50, 0.57, 0.64],
        }
        config["inversion"]["fine_points_per_axis"] = 1
        config["inversion"]["local"]["enabled"] = False
        with tempfile.TemporaryDirectory() as directory:
            result = run_validation(
                config,
                base_directory=base,
                output_directory=Path(directory),
                disable_local=True,
            )
            self.assertEqual(result["name"], "homogeneous")
            self.assertAlmostEqual(
                result["recovered_assembly"]["gouge_velocity_1"],
                0.57,
            )
            self.assertTrue((Path(directory) / "validation_summary.json").is_file())
            figure = Path(directory) / "observed_vs_recovered_waveform.png"
            self.assertEqual(figure.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            stored = json.loads(
                (Path(directory) / "validation_summary.json").read_text()
            )
            self.assertEqual(stored["name"], "homogeneous")


if __name__ == "__main__":
    unittest.main()


def test_calibrated_source_carries_its_gain_and_rejects_another(tmp_path):
    from lab_uw.data_io.calibrated_source import PRODUCT, write_source
    from lab_uw.validation.synthetic.models import analytic_stf

    cfg, base = load_configuration(CONFIGS / "preflight_p_l2.json")
    stf = analytic_stf(cfg["stf"])
    source_path = tmp_path / "calibrated.npz"
    calibrated_waveform = 2.5 * stf.waveform_data
    write_source(
        source_path,
        stf.metadata["time_ax_waveform"],
        calibrated_waveform,
        {
            "schema": 1,
            "product_type": PRODUCT,
            "wave_type": "p",
            "frequency_max_mhz": 2.5,
            "reference_gain": 2.5,
            "operator": {
                "boundary_condition": "free",
                "source_injection": "body_force",
                "receiver_quantity": "velocity",
                "source_normalization": "integral",
                "receiver_normalization": "sum",
                "spatial_boundary_mode": "truncate",
                "interpolation_radius_cells": 4,
            },
        },
    )
    cfg["stf"] = {"kind": "calibrated", "path": str(source_path)}
    with pytest.raises(ValueError, match="calibrated source requires unit"):
        run_validation(
            cfg,
            base_directory=base,
            output_directory=tmp_path,
            plot=False,
        )

    cfg["amplitudes"]["gain"] = 1.0
    cfg["inversion"]["coarse_axes"]["gouge_velocity_common"] = [0.21]
    report = run_validation(
        cfg,
        base_directory=base,
        output_directory=tmp_path,
        plot=False,
    )
    models = report["resolved_configuration"]["models"]
    assert all(model["trace_scale"] == 1.0 for model in models.values())
    with np.load(tmp_path / "synthetic_observation.npz") as saved:
        np.testing.assert_array_equal(saved["stf_waveform"], calibrated_waveform)


def test_profile_error_uses_overlap_and_absolute_units_for_zero_truth():
    from lab_uw.validation.synthetic.metrics import _profile_errors

    result = _profile_errors(
        [0.0, 1.0, 2.0, 3.0, 4.0],
        [0.0] * 5,
        [0.5, 3.5],
        [0.002, 0.002],
    )
    assert result == {
        "interval_cm": [1.0, 3.0],
        "samples": 3,
        "absolute_rms": pytest.approx(0.002),
        "relative_l2_norm": None,
    }
    assert _profile_errors([0.0], [1.0], [1.0], [1.0])["samples"] == 0


@pytest.mark.parametrize(
    "tolerance,status",
    [
        (0.0009, "fail"),
        (0.0011, "pass"),
        (0.001, "pass"),
        (None, "not_evaluated"),
    ],
)
def test_zero_truth_damping_acceptance(tmp_path, tolerance, status):
    cfg, base = load_configuration(CONFIGS / "preflight_p_l2.json")
    cfg["truth_model"]["gouge_damping_cm2_us"] = [0.0, 0.0]
    cfg["inversion"]["coarse_axes"] = {"gouge_damping_common": [0.001]}
    acceptance = cfg["acceptance"]
    acceptance["require_active_parameter_recovery"] = True
    acceptance["max_active_parameter_relative_error"] = 0.0
    if tolerance is not None:
        acceptance["absolute_parameter_tolerances"] = {
            f"gouge_damping_{layer}": {
                "unit": "cm^2/us",
                "tolerance": tolerance,
            }
            for layer in (1, 2)
        }

    run_validation(
        cfg,
        base_directory=base,
        output_directory=tmp_path,
        plot=False,
        disable_local=True,
    )
    report = json.loads((tmp_path / "validation_summary.json").read_text())
    assert report["passed"] == (status == "pass")
    assert report["acceptance_checks"]["active_parameters"] == (status == "pass")
    assert report["maximum_active_parameter_relative_error"] is None
    for layer in (1, 2):
        name = f"gouge_damping_{layer}"
        assert report["parameter_errors"][name]["absolute_error"] == 0.001
        assert report["parameter_errors"][name]["relative_error"] is None
        assert report["parameter_acceptance"][name] == {
            "criterion": "absolute",
            "unit": "cm^2/us",
            "tolerance": tolerance,
            "status": status,
        }


def test_nonzero_truth_keeps_relative_acceptance():
    from lab_uw.validation.synthetic.cli import _parameter_acceptance

    errors = {
        "gouge_velocity_1": {
            "unit": "cm/us",
            "relative_error": 0.2,
            "absolute_error": 0.05,
        }
    }
    for limit, status in ((0.19, "fail"), (0.2, "pass")):
        check = _parameter_acceptance(
            errors,
            ["gouge_velocity_1"],
            {
                "max_active_parameter_relative_error": limit,
                "absolute_parameter_tolerances": {
                    "gouge_velocity_1": {"unit": "cm/us", "tolerance": 0.0},
                },
            },
        )
        assert check["gouge_velocity_1"] == {
            "criterion": "relative",
            "unit": "dimensionless",
            "tolerance": limit,
            "status": status,
        }
