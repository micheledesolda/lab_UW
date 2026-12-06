"""Check selection semantics without a costly forward campaign."""

import numpy as np
import pytest

from lab_uw.validation.elastic.reference_grid import _difference, _qualifies


def test_all_working_thresholds_are_inclusive():
    assert _qualifies(.01, .001, .001, .01)


@pytest.mark.parametrize("failed", [
    (.01001, .0001, .0001, .002),
    (.009, .00101, .0001, .002),
    (.009, .0001, .00101, .002),
    (.009, .0001, .0001, .01001),
    (.009, .0001, .0001, None),
    (float("inf"), .0001, .0001, .002),
    (.009, float("nan"), .0001, .002),
    (.009, .0001, float("-inf"), .002),
    (.009, .0001, -.0001, .002),
])
def test_bad_or_missing_evidence_does_not_qualify(failed):
    assert not _qualifies(*failed)


def test_agreement_between_grids_does_not_replace_error_against_c():
    reference = np.array([1., 2., 3.])
    coarse = fine = reference*1.02
    indices = np.arange(3)
    assert _difference(coarse, fine, indices) == 0.
    assert not _qualifies(_difference(coarse, reference, indices),
                          0., .0001, _difference(fine, reference, indices))


@pytest.mark.parametrize("flag, values", [
    ("--grid-plan-only", []),
    ("--grid-replay-32", []),
    ("--grid-input-map", ["inputs.json"]),
])
@pytest.mark.parametrize("mode", [
    "--config", "--campaign", "--ramps", "--operational",
    "--ramp-sampling", "--face-diagnostic", "--render", "--render-campaign",
])
def test_grid_flags_rejected_before_other_modes(
    flag, values, mode, tmp_path, monkeypatch, capsys,
):
    import sys

    from lab_uw.validation.elastic import __main__

    output = tmp_path / "output"
    monkeypatch.setattr(sys, "argv", [
        "elastic", mode, "missing", "--output-root", str(output), flag,
        *values,
    ])
    with pytest.raises(SystemExit) as exc:
        __main__.main()
    assert exc.value.code == 2
    assert "require --reference-grid" in capsys.readouterr().err
    assert not output.exists()


def test_reference_grid_dispatch_preserves_plan_and_input_map(monkeypatch):
    from pathlib import Path
    import sys

    from lab_uw.validation.elastic import __main__, reference_grid

    calls = []

    def record(*args, **kwargs):
        calls.append((args, kwargs))

    monkeypatch.setattr(reference_grid, "run_reference_grid", record)
    monkeypatch.setattr(sys, "argv", [
        "elastic", "--reference-grid", "sampling", "--archive-manifest",
        "manifest.json", "--output-root", "plan", "--grid-plan-only",
        "--grid-input-map", "inputs.json",
    ])
    __main__.main()
    assert calls == [
        ((Path("sampling"), Path("manifest.json"), Path("plan")),
         {"plan_only": True, "replay": False, "input_map": Path("inputs.json")})
    ]


def test_relocated_input_preserves_original_digest(tmp_path):
    from hashlib import sha256
    import json

    from lab_uw.validation.elastic.reference_grid import _verify_inputs

    input_map = tmp_path / "inputs.json"
    input_map.write_text(json.dumps({"blocks": "metadata.json"}))
    payload = tmp_path / "metadata.json"
    payload.write_bytes(b"approved")
    digest = sha256(b"approved").hexdigest()
    original = {"blocks": {"path": "/previous/blocks", "sha256": digest}}
    assert _verify_inputs(original, input_map) == {
        "blocks": {"path": str(payload), "sha256": digest}
    }
    assert original["blocks"]["path"] == "/previous/blocks"
    payload.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Digest mismatch"):
        _verify_inputs(original, input_map)
