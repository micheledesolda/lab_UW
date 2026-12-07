"""Contracts of ordinary DDS resume before any output or model reconstruction."""

import pickle
from copy import deepcopy
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from test_dds_preselection_continuation import _STF, _trace_fixture
from test_dds_preselection_continuation import prepared_case as prepared_case

import local_optimization_FWI_velocity_1D as driver
from lab_uw.configuration import experiment
from lab_uw.data_io.adaptive_results import is_global_result_row, load_pickle_stream
from lab_uw.execution import selection
from lab_uw.workflows import dds, ordinary_resume


@pytest.fixture
def saved_ordinary_run(prepared_case, tmp_path, monkeypatch):
    params, assembly, paired, time = prepared_case
    params.update(
        outdir_path_l2norm=tmp_path,
        outdir_path_image=tmp_path,
        n_iterations=1,
        resume_from_pickle=True,
    )
    params["adaptive_noise_preselection"]["enabled"] = False
    params["adaptive_inversion"]["enabled"] = False
    stf = _STF()
    handler = _trace_fixture(params, assembly, paired, time, stf)
    extra = pd.DataFrame(
        [
            dict(paired.iloc[-1], Index=13, records_na=57, uw_idx=7, time_s=14.0),
            dict(paired.iloc[-1], Index=14, records_na=64, uw_idx=8, time_s=15.0),
        ]
    )
    paired = pd.concat([paired, extra], ignore_index=True)
    handler.waveform_data = np.vstack(
        [handler.waveform_data, handler.waveform_data[[1, 6]]]
    )
    monkeypatch.setattr(dds, "pair_with_mechanics", lambda **_: paired)

    def run(path, workers, *, configuration=None, cli=False):
        options = dict(
            params, local_inversion_workers=workers, local_anchor_stride=workers
        )
        if cli:
            control = dict(
                params=options,
                outdir_path_l2norm=tmp_path,
                outdir_path_image=tmp_path / "cli-images",
            )
            monkeypatch.setattr(driver, "_load_experiment_cli", lambda: control)
            monkeypatch.setattr(dds, "load_dds_source", lambda _: stf)
            monkeypatch.setattr(dds, "read_dds_mechanics", lambda _: (paired, []))
            monkeypatch.setattr(
                dds, "prepare_dds_assembly", lambda _: deepcopy(assembly)
            )
            monkeypatch.setattr(
                dds,
                "iter_dds_files",
                lambda *args, **kwargs: [(0, path, handler, paired)],
            )
            return driver.main()
        driver.process_uw_file(
            path.with_suffix(".tsv"),
            handler,
            paired,
            stf,
            options,
            deepcopy(assembly),
            configuration=configuration,
        )

    source = tmp_path / "source.pkl"
    run(source, 1)
    return run, source


def _write_partial(source, path, workers, invalid_record=None, change=None):
    rows = load_pickle_stream(source)
    selected = {47} if workers == 1 else {47, 52}
    partial = []
    for row in rows:
        if is_global_result_row(row):
            partial.append(row)
        elif row["rec_n"] in selected:
            row["local_anchor_stride"] = workers
            if row["rec_n"] == invalid_record:
                change(row)
            partial.append(row)
    path.write_bytes(b"".join(pickle.dumps(row) for row in partial))
    return selected


def _bad_policy(row):
    attributes = row["local_continuation_state"]["simulation_attributes"]
    attributes["optimization_policy"]["material_mode"] = "kelvin_voigt_variable_density"


def _bad_source(row):
    row["source_calibration_id"] = "different-calibrated-source"


def _bad_runtime_source(row):
    attributes = row["local_continuation_state"]["simulation_attributes"]
    attributes["source_calibration"] = {"id": "different-calibrated-source"}


def _bad_spatial_domain(row):
    row["x_axis_cm"] = row["x_axis_cm"] + 1.0


def _missing_runtime(row):
    del row["local_continuation_state"]["restart_runtime"]


def _change_runtime_observation(row, field):
    runtime = row["local_continuation_state"]["restart_runtime"]
    runtime["simulation"][field][0] += 1.0


@pytest.mark.parametrize(
    ("workers", "record", "change", "error"),
    [
        (1, 47, _bad_policy, "Local material contract differs"),
        (2, 47, _bad_policy, "Local material contract differs"),
        (2, 52, _bad_policy, "Local material contract differs"),
        (1, 47, _bad_source, "sorgente calibrata è cambiata"),
        (2, 47, _bad_source, "sorgente calibrata è cambiata"),
        (2, 52, _bad_source, "sorgente calibrata è cambiata"),
        (2, 52, _bad_runtime_source, "Checkpoint e sorgente calibrata"),
        (1, 47, _missing_runtime, "complete runtime checkpoint"),
        (2, 52, _missing_runtime, "complete runtime checkpoint"),
        (2, 52, _bad_spatial_domain, "rebuilt and saved domains differ"),
        (
            1,
            47,
            lambda row: _change_runtime_observation(row, "observed_waveform"),
            "Dato o preprocessing diversi",
        ),
        (
            2,
            52,
            lambda row: _change_runtime_observation(row, "observed_time"),
            "Dato o preprocessing diversi",
        ),
    ],
)
def test_incompatible_seed_rejects_before_rebuilding(
    saved_ordinary_run, tmp_path, monkeypatch, workers, record, change, error
):
    run, source = saved_ordinary_run
    path = tmp_path / "partial.pkl"
    _write_partial(source, path, workers, record, change)
    original, source_bytes = path.read_bytes(), source.read_bytes()
    forbidden = Mock(side_effect=AssertionError("Resume ran before validation"))

    def select(paired, *args, write):
        write(tmp_path / "mechanical_selection.json", {"prepared": True})
        return paired

    monkeypatch.setattr(driver, "select_mechanical_records", select)
    monkeypatch.setattr(selection, "write_json", forbidden)
    monkeypatch.setattr(driver, "_run_parallel_local_inversions", forbidden)
    monkeypatch.setattr(ordinary_resume, "rebuild_saved_model", forbidden)
    monkeypatch.setattr(ordinary_resume, "local_refine_waveform", forbidden)
    monkeypatch.setattr(experiment, "save_effective_configuration", forbidden)
    expected = RuntimeError if change is _bad_spatial_domain else ValueError
    with pytest.raises(expected, match=error):
        run(
            path,
            workers,
            configuration={},
            cli=record == 52 and change is _bad_source,
        )
    forbidden.assert_not_called()
    assert not (tmp_path / "cli-images").exists()
    assert path.read_bytes() == original
    assert source.read_bytes() == source_bytes
    assert not any(
        row["rec_n"] == 41 and not is_global_result_row(row)
        for row in load_pickle_stream(path)
    )


@pytest.mark.parametrize("workers", [1, 2])
def test_valid_resume_only_appends_missing_records(
    saved_ordinary_run, tmp_path, workers
):
    run, source = saved_ordinary_run
    path = tmp_path / "partial.pkl"
    original_records = _write_partial(source, path, workers)
    original, source_bytes = path.read_bytes(), source.read_bytes()
    run(path, workers)
    completed = path.read_bytes()
    assert completed.startswith(original)
    rows = load_pickle_stream(path)
    missing = {41, 47, 52, 57, 64} - original_records
    appended = [row["rec_n"] for row in rows[1 + len(original_records) :]]
    assert sorted(appended) == sorted(missing)
    run(path, workers)
    assert path.read_bytes() == completed
    assert source.read_bytes() == source_bytes


def test_complete_stream_without_unused_runtime(
    saved_ordinary_run, tmp_path, monkeypatch
):
    run, source = saved_ordinary_run
    path = tmp_path / "complete.pkl"
    rows = load_pickle_stream(source)
    _missing_runtime(next(row for row in rows if row["rec_n"] == 47))
    path.write_bytes(b"".join(pickle.dumps(row) for row in rows))
    original, source_bytes = path.read_bytes(), source.read_bytes()
    forbidden = Mock(side_effect=AssertionError("Complete stream entered execution"))
    monkeypatch.setattr(ordinary_resume, "rebuild_saved_model", forbidden)
    monkeypatch.setattr(ordinary_resume, "local_refine_waveform", forbidden)
    monkeypatch.setattr(driver, "_run_parallel_local_inversions", forbidden)
    monkeypatch.setattr(selection, "write_json", forbidden)
    monkeypatch.setattr(experiment, "save_effective_configuration", forbidden)
    run(path, 1, cli=True)
    forbidden.assert_not_called()
    assert not (tmp_path / "cli-images").exists()
    assert path.read_bytes() == original
    assert source.read_bytes() == source_bytes
