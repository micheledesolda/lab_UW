"""Regression tests for adaptive DDS provenance and export identity."""

import io
import json
import pickle
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from dds_fixtures import anchor_experiment, anchor_records

from lab_uw.configuration.experiment import load_experiment
from lab_uw.data_io.adaptive_results import enrich_local_checkpoint
from lab_uw.execution import independent, selection, sequential
from lab_uw.inversion.parameters import (
    material_selection,
)
from lab_uw.inversion.parameters import (
    settings as optimizer_settings,
)
from lab_uw.workflows.adaptive_preselection import select_and_export
from lab_uw.workflows.dds import material_search_contract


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
    def run(mode="independent", *, controls=None, thickness=0.2,
            input_file=None, **changes):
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
                **inputs, params=params,
                infile_path=input_file or tmp_path / "uw.tsv",
                assembly_dict=dict(
                    wave_type="_p", steel_only_time_wave=4.0,
                ),
                update_assembly=partial(_update_assembly, thickness=thickness),
                evaluate_snr=lambda *_: 10.0,
                compute_travel_time=Mock(side_effect=AssertionError),
                predict_windows=Mock(
                    side_effect=AssertionError("Explicit window supplied")
                ),
            )
        matched = inputs["paired"].loc[inputs["paired"]["Index"].notna()]
        expected = [
            inputs["waveform_metadata"]["time_ax_waveform"],
            inputs["stf_handler"].waveform_data,
            inputs["stf_handler"].metadata["time_ax_waveform"],
            *(inputs["observed_waveform_data"][idx] for idx in matched.uw_idx),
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
    from lab_uw.inversion.local_setup import observation_gain

    attrs = dict(optimization_policy=optimizer_settings(params))
    attrs.update(trace_scale=params["gain"], amplitude_scale_mode="fixed")
    attrs["observation_gain"] = observation_gain(params)
    attrs["local_update_strategy"] = "material_search"
    last = rows[-1].uw_idx
    simulation = SimpleNamespace(
        observed_time=metadata["time_ax_waveform"],
        observed_waveform=data[last],
        grid_handler=SimpleNamespace(), sim_time_handler=SimpleNamespace(),
        source_handler=SimpleNamespace(time_function=stf.waveform_data),
        _kinematic_reference={},
    )
    global_row = {"global_best_misfit": 0.5, "idx_wave": rows[0].uw_idx}
    global_row["global_material_search"] = material_search_contract(params)
    policy = attrs["optimization_policy"]
    global_row["local_material_selection"] = material_selection(policy)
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
                    {"simulation_attributes": attrs}, simulation
                )
            pickle.dump(result, stream)
    if runner is independent:
        directory = independent._directory(path)
        independent.write_checkpoint(
            directory / "manifest.pkl",
            {"optimizer_policy": policy},
        )

    restore = Mock(return_value={})
    return Mock(return_value=({}, simulation)), restore, restore


@pytest.mark.parametrize("runner", [sequential, independent],
                         ids=["sequential", "independent"])
@pytest.mark.parametrize("change", [
    "stress", "trace", "same", "controls", "frame", "tail",
])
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
        rebuild, restore, restore_calls = _save_completed_run(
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
    first_entries = selection.preselection_entries(
        params["_adaptive_preselection"]
    )
    assert selection.preselection_entries(
        active["_adaptive_preselection"]
    ) == first_entries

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
    monkeypatch.setattr(runner, "rebuild_saved_model", rebuild)
    if runner is independent:
        resume["run_workers"] = Mock(side_effect=AssertionError)
    monkeypatch.setattr(
        runner, "restore_local_continuation_state",
        restore,
    )
    if change in ("frame", "tail"):
        if change == "frame":
            from test_local_report import damage_middle_frame

            stream = io.BytesIO(original)
            pickle.load(stream)
            first_end = stream.tell()
            pickle.load(stream)
            middle_end = stream.tell()
            original = damage_middle_frame(original, first_end)
            assert pickle.loads(original[middle_end:])["idx_wave"] == 3
        else:
            original = original[:-2]
        path.write_bytes(original)
        before = {p: p.read_bytes()
                  for p in tmp_path.rglob("*") if p.is_file()}
        forbidden = Mock(side_effect=AssertionError)
        monkeypatch.setattr(runner, "rebuild_saved_model", forbidden)
        with pytest.raises(RuntimeError, match="no trusted boundary"):
            runner.resume_file(**resume)
        forbidden.assert_not_called()
        restore_calls.assert_not_called()
        assert {p: p.read_bytes()
                for p in tmp_path.rglob("*") if p.is_file()} == before
    elif change in ("stress", "trace"):
        with pytest.raises(ValueError, match="data or active settings differ"):
            runner.resume_file(**resume)
        restore_calls.assert_not_called()
    else:
        runner.resume_file(**resume)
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


@pytest.mark.parametrize("wave_type", ["_p", "_s"])
@pytest.mark.parametrize(
    ("velocities", "explicit"),
    [((None, None), None), ((.4, None), None), ((None, .36), None),
     ((.4, .36), None), ((.4, None), [4.25, 6.])],
    ids=["both-missing", "second-missing", "first-missing", "both-present",
         "explicit-overrides-local"],
)
def test_preselection_uses_local_window_at_first_snr_anchor(
    tmp_path, wave_type, velocities, explicit,
):
    from lab_uw.modeling.geometry import predict_event_windows
    from local_optimization_FWI_velocity_1D import (
        compute_dds_travel_time,
        update_assembly_dict_with_mech_data,
    )

    time = np.arange(0., 9., .125)
    data = np.stack((np.ones_like(time), np.full_like(time, 2.),
                     np.full_like(time, 2.1)))
    paired = anchor_records()
    params, assembly = anchor_experiment(tmp_path, wave_type, explicit)
    anchor_geometry = dict(assembly)
    update_assembly_dict_with_mech_data(
        anchor_geometry, next(paired.iloc[1:].itertuples(index=False)),
    )
    median = float(np.median(params["velocity_initial_list"]))
    first, second = (
        median if velocity is None else velocity for velocity in velocities
    )
    arrival = compute_dds_travel_time(anchor_geometry, first, second)
    lo, hi = explicit if explicit is not None else (arrival, arrival + 1.5)
    expected_mask = (time >= lo) & (time <= hi)
    expected_time = time[expected_mask]

    for include_null, stf_duration in ((False, .5), (True, .5), (True, 1.)):
        supplied = {
            f"gouge_velocity_{index}": velocity
            for index, velocity in enumerate(velocities, start=1)
            if include_null or velocity is not None
        }
        candidate = dict(assembly, **supplied)
        result = select_and_export(
            paired=paired, observed_waveform_data=data,
            waveform_metadata={"time_ax_waveform": time},
            stf_handler=SimpleNamespace(
                waveform_data=np.array([1., 0.]),
                metadata={"time_ax_waveform": np.array([0., stf_duration])},
            ),
            params=params, assembly_dict=candidate,
            infile_path=tmp_path / "local-gate.tsv",
            update_assembly=update_assembly_dict_with_mech_data,
            evaluate_snr=lambda _, trace, __: trace[0] - 1.,
            predict_windows=predict_event_windows,
            compute_travel_time=compute_dds_travel_time,
        )
        assert result["paired"]["Index"].tolist() == [43, 49]
        assert result["paired"]["uw_idx"].tolist() == [1, 2]
        frozen = params["_adaptive_preselection"]
        np.testing.assert_array_equal(frozen["signal_mask"], expected_mask)
        assert frozen["selected_records"] == [43, 49]
        assert candidate == dict(assembly, **supplied)
        with np.load(result["path"], allow_pickle=False) as archive:
            metadata = json.loads(archive["metadata_json"].item())
            assert metadata["signal_window_us"] == [
                expected_time[0], expected_time[-1],
            ]


@pytest.mark.parametrize("change", [
    "none", "diagnostics", "selection", "reference", "window",
])
def test_independent_resume_with_r036_identity(
    change, prepare, acquisition, tmp_path, monkeypatch,
):
    fixture = (
        Path(__file__).resolve().parent
        / "fixtures/r036_preselection_identity.json"
    )
    reference = json.loads(fixture.read_text())["adaptive_resume_identity"]
    acquisition["paired"]["optional_mechanical_measurement"] = np.nan
    # Relative input name matches the deterministic R036 fixture.
    monkeypatch.chdir(tmp_path)
    params, export = prepare(input_file=Path("uw.tsv"))
    rows = list(export["paired"].itertuples(index=False))
    path = tmp_path / "r036.pkl"
    _save_completed_run(path, independent, params, rows, acquisition)
    with path.open("rb") as stream:
        row = pickle.load(stream)
        suffix = stream.read()
    row["adaptive_resume_identity"] = reference
    path.write_bytes(pickle.dumps(row) + suffix)
    frozen = path.read_bytes()

    plan = params["_adaptive_preselection"]
    last = selection.preselection_entries(plan)[-1]
    if change == "diagnostics":
        plan["signal_window_origin"] = "Updated description"
        plan["snr_by_uw_idx"]["0"] = 99
        last["decision"]["presentation_label"] = "Additional annotation"
    elif change == "selection":
        last["selected"] = False
    elif change == "reference":
        last["reference_position"] += 1
    elif change == "window":
        plan["signal_mask"] = np.roll(plan["signal_mask"], 1)

    runner = Mock(side_effect=AssertionError("New independent work started"))
    resume = dict(
        run_workers=runner, results_pkl=path, paired_rows=rows, params=params,
        waveform_metadata=acquisition["waveform_metadata"],
        stf_handler=acquisition["stf_handler"], outfile_name="uw",
        assembly_dict={},
        observed_waveform_data=acquisition["observed_waveform_data"],
    )
    if change in {"none", "diagnostics"}:
        independent.resume_file(**resume)
    else:
        with pytest.raises(ValueError, match="data or active settings differ"):
            independent.resume_file(**resume)
    assert path.read_bytes() == frozen
    runner.assert_not_called()


def test_preselection_provenance_scope(prepare, acquisition):
    table = acquisition["paired"].copy()
    table.loc[1, "Index"] = np.nan
    params, first = prepare(paired=table)
    assert first["paired"]["uw_idx"].tolist() == [0, 3]
    digest = params["_adaptive_preselection"]["inputs_digest"]

    traces = acquisition["observed_waveform_data"].copy()
    traces[1, 5] += .1
    unmatched, same = prepare(paired=table, observed_waveform_data=traces)
    assert unmatched["_adaptive_preselection"]["inputs_digest"] == digest
    assert same["path"] == first["path"]

    traces[2, 5] += .01
    discarded, changed = prepare(paired=table, observed_waveform_data=traces)
    assert changed["paired"]["uw_idx"].tolist() == [0, 3]
    assert discarded["_adaptive_preselection"]["inputs_digest"] != digest

    table.loc[1, "shear_stress_MPa"] += .1
    changed_metadata, _ = prepare(paired=table)
    assert (
        changed_metadata["_adaptive_preselection"]["inputs_digest"] != digest
    )


def test_pending_memory_change_requires_verified_adaptive_resume(tmp_path):
    """Only the same pending acquisition can migrate its intact search state."""
    from test_material_inversion import pending_memory_case

    from lab_uw.inversion.medium_properties import MaterialInversion

    split, changed, params, state = pending_memory_case()
    model = split.modeler
    saved = model.optimization_resume_state
    path = tmp_path / "results.pkl"
    sequential._pending_path(path).write_bytes(b"original")
    with pytest.raises(ValueError, match="checkpoint"):
        MaterialInversion(model, split.observed, split.interval, changed).run_local()
    sequential._resume_policy(state.copy(), params, model, path, 1, 1)
    model.optimization_resume_state = dict(saved, accepted=saved["accepted"] + 1)
    with pytest.raises(ValueError, match="checkpoint"):
        MaterialInversion(model, split.observed, split.interval, changed).run_local()
    model.optimization_resume_state = saved
    sequential._resume_policy(state, params, model, path, 1, 1)
    assert next(tmp_path.glob("*.bak")).read_bytes() == b"original"
    assert set(state["optimization_policy_changes"][0]["changes"]) == {"memory"}
    trial = MaterialInversion(model, split.observed, split.interval, changed)
    trial.run_local()
    assert trial.optimizer.migration["curvature_retained"]
    assert trial.optimizer.last_iteration == saved["last_iteration"] + 1
