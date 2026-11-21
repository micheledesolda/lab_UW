"""Regression tests for adaptive DDS provenance and export identity."""

import json
import pickle
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from lab_uw.configuration.experiment import load_experiment
from lab_uw.execution import independent, selection, sequential
from lab_uw.inversion.parameters import settings as optimizer_settings
from lab_uw.orchestration_restart import enrich_local_checkpoint
from lab_uw.workflows.adaptive_preselection import select_and_export


def _update_assembly(assembly_dict, mech_data, *, thickness):
    assembly_dict.update(rec_n=mech_data.Index, thickness_cm=thickness)


@pytest.fixture
def acquisition():
    time = np.arange(8.0)
    waveforms = np.ones((4, time.size))
    waveforms[1:, 0] += 0.2
    waveforms[2:, 4:] += 0.14
    mechanical = pd.DataFrame({
        "uw_idx": range(4),
        "uw_time_s": np.arange(10.0, 14.0),
        "time_s": np.arange(20.0, 24.0),
        "Index": range(20, 24),
        "shear_stress_MPa": [10.0, 11.0, 12.0, 13.0],
    })
    return dict(
        observed_waveform_data=waveforms,
        waveform_metadata={"time_ax_waveform": time},
        paired=mechanical,
        stf_handler=SimpleNamespace(
            waveform_data=np.array([1.0, 0.0]),
            metadata={"time_ax_waveform": np.arange(2.0)},
        ),
    )


@pytest.fixture
def prepare(acquisition, tmp_path, monkeypatch):
    def run(mode="independent", *, controls=None, thickness=0.2, **changes):
        params = load_experiment()["params"]
        options = params["adaptive_inversion"]
        options.update(
            mode=mode, signal_window_us=[4.0, 7.0],
            noise_window_us=[0.0, 3.0], gate_calibration_records=4,
            gate_noise_factor=1.25, gate_confirm_records=2,
            gate_strong_factor=2.0, plot_gate_updates=False,
            plot_gate_reused_records=False,
        )
        options.update(controls or {})
        params.update(
            outdir_path_l2norm=tmp_path, outdir_path_image=tmp_path,
            local_objective_taper_fraction=0.0, minimum_SNR=1.0,
            adaptive_noise_preselection={"enabled": True},
        )
        inputs = dict(acquisition, **changes)
        spy = Mock(wraps=selection.update_array_digest)
        with monkeypatch.context() as patch:
            patch.setattr(selection, "update_array_digest", spy)
            product = select_and_export(
                **inputs, params=params, infile_path=tmp_path / "uw.tsv",
                assembly_dict=dict(
                    wave_type="_p", steel_only_time_wave=4.0,
                ),
                update_assembly=partial(_update_assembly, thickness=thickness),
                evaluate_snr=lambda *_: 10.0,
                predict_windows=Mock(
                    side_effect=AssertionError("Explicit window supplied")
                ),
            )
        expected = [
            inputs["waveform_metadata"]["time_ax_waveform"],
            inputs["stf_handler"].waveform_data,
            inputs["stf_handler"].metadata["time_ax_waveform"],
            *inputs["observed_waveform_data"],
        ]
        assert spy.call_count == len(expected)
        for call, array in zip(spy.call_args_list, expected, strict=True):
            assert np.shares_memory(call.args[1], array)
        return params, product

    return run


def _save_completed_run(path, runner, params, rows, acquisition):
    data = acquisition["observed_waveform_data"]
    metadata = acquisition["waveform_metadata"]
    stf = acquisition["stf_handler"]
    restore_calls = Mock()
    last = rows[-1].uw_idx
    simulation = SimpleNamespace(
        observed_time=metadata["time_ax_waveform"],
        observed_waveform=data[last],
        grid_handler=SimpleNamespace(), sim_time_handler=SimpleNamespace(),
        source_handler=SimpleNamespace(time_function=stf.waveform_data),
        _kinematic_reference={},
    )
    global_row = {"global_best_misfit": 0.5, "idx_wave": rows[0].uw_idx}
    fingerprint = selection.annotate_global(
        global_row, rows, metadata, stf, params, data
    )
    assert global_row["adaptive_resume_identity"]["schema"] == 2
    with path.open("wb") as stream:
        pickle.dump(global_row, stream)
        for position, row in enumerate(rows):
            result = {"idx_wave": row.uw_idx}
            if runner is independent:
                result["adaptive_independent"] = dict(
                    schema=independent.SCHEMA, position=position,
                    fingerprint=fingerprint,
                )
            else:
                result["adaptive_state"] = dict(
                    fingerprint=fingerprint, optimization_revision=3,
                    reference_idx_wave=last, reference_observed=data[last],
                )
                result["local_continuation_state"] = enrich_local_checkpoint(
                    {}, simulation
                )
            pickle.dump(result, stream)
    if runner is independent:
        directory = independent._directory(path)
        independent.write_checkpoint(
            directory / "manifest.pkl",
            {"optimizer_policy": optimizer_settings(params)},
        )

    def restore(*_):
        restore_calls()
        return {}

    callbacks = {
        "_rebuild_simulation_from_saved_row": lambda **_: ({}, simulation),
        "_restore_local_continuation_state": restore,
    }
    return callbacks, restore_calls


@pytest.mark.parametrize("runner", [sequential, independent],
                         ids=["sequential", "independent"])
@pytest.mark.parametrize("change", ["stress", "trace", "same", "controls"])
def test_resume_checks_completed_preselection(
    runner, change, prepare, acquisition, tmp_path, monkeypatch, capsys,
):
    mode = "independent" if runner is independent else "sequential"
    params, first = prepare(mode)
    rows = list(first["paired"].itertuples(index=False))
    assert [row.uw_idx for row in rows] == [0, 3]
    path = tmp_path / "run.pkl"
    with monkeypatch.context() as patch:
        scan = Mock(side_effect=AssertionError("Rehashed prepared traces"))
        patch.setattr(selection, "update_array_digest", scan)
        callbacks, restore_calls = _save_completed_run(
            path, runner, params, rows, acquisition
        )
        scan.assert_not_called()
    original = path.read_bytes()

    changes = {}
    if change == "stress":
        mechanical = acquisition["paired"].copy()
        mechanical.loc[1, "shear_stress_MPa"] = 99.0
        changes["paired"] = mechanical
    elif change == "trace":
        data = acquisition["observed_waveform_data"].copy()
        data[1, 5] += 0.01
        changes["observed_waveform_data"] = data
    elif change == "controls":
        changes["controls"] = dict(
            first_max_iterations=400, update_max_iterations=401,
            plot_gate_updates=True, plot_gate_reused_records=True,
        )
    active, current = prepare(mode, **changes)
    np.testing.assert_array_equal(current["waveforms"], first["waveforms"])
    pd.testing.assert_frame_equal(current["paired"], first["paired"])
    assert active["_adaptive_preselection"]["entries"] == (
        params["_adaptive_preselection"]["entries"]
    )

    rescan = Mock(side_effect=AssertionError("Rehashed prepared traces"))
    monkeypatch.setattr(selection, "update_array_digest", rescan)
    resume = dict(
        results_pkl=path, params=active, outfile_name="uw", assembly_dict={},
        paired_rows=list(current["paired"].itertuples(index=False)),
        observed_waveform_data=changes.get(
            "observed_waveform_data", acquisition["observed_waveform_data"]
        ),
        waveform_metadata=acquisition["waveform_metadata"],
        stf_handler=acquisition["stf_handler"],
    )
    if change in ("stress", "trace"):
        with pytest.raises(ValueError, match="data or active settings differ"):
            runner.resume_file(callbacks, **resume)
        restore_calls.assert_not_called()
    else:
        runner.resume_file(callbacks, **resume)
        assert "all selected records already saved" in capsys.readouterr().out
        assert restore_calls.call_count == int(runner is sequential)
    assert path.read_bytes() == original
    rescan.assert_not_called()


def test_export_reuses_equal_product_and_keeps_distinct_geometry(
    prepare, monkeypatch,
):
    _, first = prepare()
    path = first["path"]
    original = path.read_bytes()
    with monkeypatch.context() as patch:
        write = Mock(side_effect=AssertionError("Existing NPZ was rewritten"))
        patch.setattr(np, "savez_compressed", write)
        _, same = prepare()
        assert same["path"] == path
        write.assert_not_called()

    _, changed = prepare(thickness=0.25)
    assert changed["path"] != path
    assert path.read_bytes() == original
    with (
        np.load(path, allow_pickle=False) as first_archive,
        np.load(changed["path"], allow_pickle=False) as changed_archive,
    ):
        first_meta = json.loads(first_archive["metadata_json"].item())
        changed_meta = json.loads(changed_archive["metadata_json"].item())
        assert first_meta["export_identity"] != changed_meta["export_identity"]
        assembly = json.loads(changed_archive["assembly_by_record_json"][0])
        assert assembly["thickness_cm"] == 0.25


@pytest.mark.parametrize("metadata", [{}, {"export_identity": "different"}],
                         ids=["missing", "different"])
def test_export_refuses_to_replace_incompatible_existing_npz(
    prepare, metadata,
):
    _, product = prepare()
    path = product["path"]
    np.savez_compressed(path, metadata_json=np.array(json.dumps(metadata)))
    original = path.read_bytes()
    with pytest.raises(ValueError, match="Incompatible adaptive export"):
        prepare()
    assert path.read_bytes() == original
