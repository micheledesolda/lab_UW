"""Regressions for the homogeneous PZT validation entry point."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from lab_uw.validation.reference import pzt_block


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/reference_validation/pzt_block_s.json"


def test_quick_pzt_block_command(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "lab_uw.validation.reference", "pzt-block",
         "--config", str(CONFIG), "--output", str(tmp_path), "--quick"],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["passed"]
    assert report["computed_bin_count"] == 42
    assert report["reconstruction_bin_count"] == 5243
    assert report["waveform_reference"].startswith("fixture mobility")
    assert report["observation_gain_applied"] is False
    for key in ("mobility_even", "mobility_odd", "mobility_matrix",
                "voltage_transfer", "voltage_100_ns", "passivity_sampled"):
        assert report["checks"][key]["passed"]
    with np.load(tmp_path / "response.npz") as data:
        assert data["filtered_voltage_V"].shape == (4, 371)
        assert np.any(data["filtered_voltage_V"]
                      != data["unfiltered_voltage_V"])
        assert np.count_nonzero(data["mobility_even"]) == 42
    assert not list(tmp_path.glob("*.png"))


def test_generation_without_fixture_io(tmp_path, monkeypatch):
    settings = json.loads(CONFIG.read_text())
    settings["profile"]["path"] = str(
        (CONFIG.parent / settings["profile"]["path"]).resolve()
    )
    for entry in settings["references"].values():
        entry["path"] = "missing.npz"
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(settings))

    def unexpected_load(*args, **kwargs):
        pytest.fail("The generator must not load a fixture")

    monkeypatch.setattr(pzt_block.np, "load", unexpected_load)
    report = pzt_block.run(config_path, tmp_path, quick=True, compare=False)
    assert report["passed"]
    assert report["provenance"]["comparison_inputs"] == {}
    assert report["waveform_reference"] is None
    assert (tmp_path / "response.npz").is_file()
