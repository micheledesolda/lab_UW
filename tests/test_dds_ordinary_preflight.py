"""Contracts of ordinary DDS resume before any output or model reconstruction."""

import csv
import json
import pickle
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest
from test_dds_preselection_continuation import _STF, _trace_fixture
from test_dds_preselection_continuation import prepared_case as prepared_case

import local_optimization_FWI_velocity_1D as driver
from lab_uw.configuration import experiment
from lab_uw.data_io.adaptive_results import is_global_result_row, load_pickle_stream
from lab_uw.execution import selection
from lab_uw.modeling.geometry import (
    compute_dds_travel_time,
    physical_dds,
    with_dds_gouge_thicknesses,
)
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
    # Different lanes can have different estimates, but this thickness ramp
    # must preserve the seed phase and the mounted operators in both layouts.
    reference = {
        row["rec_n"]: row["local_continuation_state"]
        for row in load_pickle_stream(source)[1:]
    }
    for row in rows[1:]:
        actual = row["local_continuation_state"]
        expected = reference[row["rec_n"]]
        for key in (
            "grid_spatial_axis",
            "source_spatial_function",
            "receiver_spatial_function",
        ):
            np.testing.assert_array_equal(actual[key], expected[key])
        for key in ("dx", "layer_starts"):
            np.testing.assert_equal(
                actual["restart_runtime"]["grid"][key],
                expected["restart_runtime"]["grid"][key],
            )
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


def test_explicit_stack_requires_the_selected_sensor_constants():
    config = experiment.load_experiment()
    config["params"]["embedding_mode"] = "legacy_stack"
    with pytest.raises(ValueError, match="PZT"):
        dds.prepare_dds_assembly(config)
    config["wave_type"] = "_p"
    assembly = dds.prepare_dds_assembly(config)
    assert assembly["side1_params"]["pzt_velocity_p"] == 0.425
    assert assembly["mounted_sensors"]["rx"]["identifier"] == "MDS_side2_P"
    config["tx_sensor"] = "MDS_side1_S"
    with pytest.raises(ValueError, match="sensor"):
        dds.prepare_dds_assembly(config)


def test_record_10938_mechanical_columns_and_restart():
    config = experiment.load_experiment()
    assembly = dds.prepare_dds_assembly(config)
    with (config["mechanical_directory"] / config["mechanical_file"]).open() as stream:
        rows = csv.DictReader(stream, delimiter="\t")
        next(rows)
        row = next(row for row in rows if int(float(row["records_na"])) == 10938)
    assert float(row["rgt_lt_mm"]) == pytest.approx(0.790646702)
    assert float(row["lt_ec_mm"]) == pytest.approx(0.840428942)
    assert compute_dds_travel_time(assembly) == pytest.approx(19.227504071661237)
    assert assembly["thickness_column"] == "lt_ec_mm"
    assembly["thickness_column"] = "rgt_lt_mm"
    record = SimpleNamespace(uw_idx=0, **{k: float(v) for k, v in row.items()})
    selection.update_assembly_dict_with_mech_data(assembly, record)
    medium = physical_dds(json.loads(json.dumps(assembly)))
    assert assembly["thickness_column"] == "rgt_lt_mm"
    assert assembly["measured_thickness_cm"] == record.rgt_lt_mm / 10
    assert medium.length_cm == pytest.approx(6.388129340376302)
    assert (
        medium.gouge1.thickness_cm
        == medium.gouge2.thickness_cm
        == record.rgt_lt_mm / 10
    )
    stale = deepcopy(assembly)
    stale["side1_params"]["z_pzt2grove"] *= 2
    stale["central_params"]["h_grooves"] *= 2
    stale["steel_only_time_wave"] *= 2
    stale["sample_dimensions"][0] *= 2
    selection.update_assembly_dict_with_mech_data(stale, record)
    assert stale["sample_dimensions"] == list(medium.layer_thicknesses_cm)
    for wave in ("_p", "_s"):
        assert compute_dds_travel_time(
            stale, 0.14, 0.16, wave
        ) == compute_dds_travel_time(assembly, 0.14, 0.16, wave)
    trial = with_dds_gouge_thicknesses(assembly, 0.06, 0.09)
    assert physical_dds(trial).total_gouge_thickness_cm == pytest.approx(0.15)
    assert assembly["sample_dimensions"] == list(medium.layer_thicknesses_cm)
    del record.rgt_lt_mm
    with pytest.raises(ValueError, match="rgt_lt_mm"):
        selection.update_assembly_dict_with_mech_data(assembly, record)
    assembly["thickness_column"] = "lt_ec_mm"
    selection.update_assembly_dict_with_mech_data(assembly, record)
    assert assembly["thickness_column"] == "lt_ec_mm"
    assert physical_dds(assembly).length_cm == pytest.approx(6.39808578846)
    assert assembly["ec_disp_mm"] == record.ec_disp_mm


def test_profile_transport_requires_a_physical_decision():
    assembly = dds.prepare_dds_assembly(experiment.load_experiment())
    assembly.update(gouge_thickness_1=0.1, gouge_thickness_2=0.1)
    medium = physical_dds(assembly)
    layer = medium.gouge1.with_properties(c_p=[0.3, 0.32], normalized_position=[0, 1])
    trial = medium.with_gouges(layer, medium.gouge2)
    with pytest.raises(ValueError, match="transport"):
        trial.with_gouge_thicknesses(0.09, 0.09)


@pytest.mark.parametrize("missing_digest", [False, True])
def test_preselection_requires_known_and_unchanged_mounts(tmp_path, missing_digest):
    config = experiment.load_experiment()
    saved = dds.prepare_dds_assembly(config)
    if missing_digest:
        del saved["catalog_sha256"]
    doc = json.loads(config["blocks_file"].read_text())
    tx = doc["blocks"][config["side1"]]["transducers"]["MDS_side1_S"]
    tx["bonding"]["mounting_id"] = "replacement"
    for filename in ("materials.json", "instruments.json"):
        (tmp_path / filename).write_bytes(
            config["blocks_file"].with_name(filename).read_bytes()
        )
    path = tmp_path / "blocks.json"
    path.write_text(json.dumps(doc))
    config["blocks_file"] = path
    params = config["params"]
    params["adaptive_noise_preselection"]["input_npz"] = "saved.npz"
    with patch(
        "lab_uw.workflows.adaptive_preselection.load_preselection",
        return_value={"assembly": saved},
    ):
        with pytest.raises(ValueError, match="mounting"):
            dds.load_dds_preselection(params, None, config)
