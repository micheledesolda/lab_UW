"""Sequential DDS with prepared in-memory and archived acquisitions."""

from copy import deepcopy
import io
import json
import pickle
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

import local_optimization_FWI_velocity_1D as driver
from lab_uw.configuration.experiment import load_experiment
from lab_uw.data_io.adaptive_results import load_pickle_stream
from lab_uw.execution import selection, sequential
from lab_uw.workflows import (
    acquisition_differences, adaptive_preselection, dds,
)
from test_calibrated_gain import gain_case  # noqa: F401
from test_effective_surface_modeler import _assembly, _STF


@pytest.fixture
def prepared_case():
    params = load_experiment()["params"]
    params.update(
        global_material_mode="kelvin_voigt_fixed_density",
        local_material_mode="kelvin_voigt_fixed_density",
        fixed_gouge_density_g_cm3=2.2, minimum_SNR=1.,
        frequency_min=.5, frequency_cutoff=2., maxtime2simulate=8.,
        min_velocity2simulate=.18, max_velocity2simulate=.65,
        absorbing=False, embedding_mode="effective_surface",
        boundary_condition="free", source_injection="body_force",
        receiver_quantity="velocity", normalize_waveform=True,
        source_receiver_config={"interpolation_radius_cells": 4},
        velocity_initial_list=np.array([.32, .37]),
        damping_initial_list=np.array([.0002, .0004]),
        impedance_velocity_values_cm_us=np.array([.32, .36]),
        impedance_damping_values=np.array([.0002, .0004]),
        impedance_points_per_wavelength=8, misfit_duration_us=2.,
        local_misfit_duration_us=2., global_search_workers=1,
        global_spectral_gamma=0., local_spectral_gamma=0.,
        global_objective_taper_fraction=0., local_objective_taper_fraction=0.,
        plot_objective_maps=False, plot_constitutive_maps=False,
        plot_material_profiles=False, plot_waveform_comparisons=False,
        plot_candidate_waveforms=False, plot_local_convergence=False,
        plot_local_summary=False, local_spectral_diagnostics_enabled=False,
        spectral_diagnostics_enabled=False,
    )
    for key in ("mechanical_selection", "wave_difference_diagnostic",
                "mechanical_selection_inspection", "source_gain_scan"):
        params[key]["enabled"] = False
    params["adaptive_noise_preselection"] = dict(
        enabled=True, export_only=False, plot_comparisons=False,
    )
    params["adaptive_inversion"].update(
        enabled=True, mode="sequential", signal_window_us=[3., 6.],
        noise_window_us=[0., 1.], first_max_iterations=1,
        update_max_iterations=1, require_verified_reference=False,
        plot_gate_updates=False, plot_gate_reused_records=False,
        output_subdirectory=None, gate_enabled=True,
    )
    params["local_optimizer"]["parameterization"] = "velocity_damping"
    base = dict(_assembly(.36), steel_only_time_wave=2.5)
    paired = pd.DataFrame(dict(
        Index=[10, 11, 12], records_na=[41, 47, 52], uw_idx=[1, 3, 6],
        time_s=[11., 12., 13.], uw_time_s=[11.1, 12.1, 13.1],
        rgt_lt_mm=[.5, .5, .62], ec_disp_mm=[.1, .1, .11],
        normal_stress_MPa=[4., 4., 4.], shear_stress_MPa=[3., 3., 3.],
    ))
    time = np.arange(0., 8., .025)
    return params, base, paired, time


def _trace_fixture(params, base, paired, time, stf):
    geometry = deepcopy(base)
    driver.update_assembly_dict_with_mech_data(
        geometry, next(paired.itertuples(index=False)),
    )
    geometry = driver._assembly_with_common_gouge_material(
        geometry, params, gouge_velocity=.348,
        gouge_damping=.00033, gouge_density=2.2,
    )
    interval = driver.global_direct_window(
        time, geometry, params, driver.predict_event_windows,
    )
    truth = dds.run_dds_forward(
        geometry, np.zeros_like(time), time, stf, interval, params,
        velocity_limits=driver.extended_dds_velocity_limits(params, geometry),
        maximum_damping=.00033, points_per_wavelength=8,
        normalize_waveform=False, enable_plotting=False, plot_output_path=None,
    )
    trace = truth.synthetic_waveform.copy()
    trace[time < 1.5] = .005 * np.max(np.abs(trace))
    data = np.zeros((7, len(time)))
    data[[1, 3, 6]] = trace
    data[6, time >= 3.] *= 1.8
    return SimpleNamespace(
        waveform_data=data, metadata={"time_ax_waveform": time},
    )


@pytest.mark.parametrize(("calibrated", "unused_nan"), [
    (False, False), (True, False), (False, True),
])
def test_sequential_preselection_memory_npz_and_resume(
    calibrated, unused_nan, request, prepared_case, tmp_path, monkeypatch,
):
    params, base, paired, time = prepared_case
    stf = _STF()
    if calibrated:
        _, _, calibrated_source, _ = request.getfixturevalue("gain_case")
        stf, _ = calibrated_source(.5)
    traces = _trace_fixture(params, base, paired, time, stf)
    if unused_nan:
        traces.waveform_data[6, -1] = np.nan
    paired_reader = Mock(return_value=paired)
    monkeypatch.setattr(
        driver, "build_time_paired_waveform_mech_table", paired_reader,
    )
    digest = Mock(wraps=selection.update_array_digest)
    monkeypatch.setattr(selection, "update_array_digest", digest)
    path = tmp_path / "input.tsv"
    mem = tmp_path / "memory"
    mem.mkdir()
    no_second_gate = Mock(side_effect=AssertionError("Preselected wave gated"))
    monkeypatch.setattr(sequential, "gate_decision", no_second_gate)
    original_global = driver.global_search_homogeneus

    def check_preselection_first(**kwargs):
        archive, = mem.rglob("*.npz")
        assert archive.with_name("all_gate_decisions.csv").is_file()
        assert digest.call_count == 3 + len(paired)
        return original_global(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(driver, "global_search_homogeneus",
                      check_preselection_first)
        no_filter = Mock(side_effect=AssertionError("Filtered prepared data"))
        patch.setattr(dds.UltrasonicDataHandler, "bandpass", no_filter)
        driver.process_uw_file(
            path, traces, paired, stf,
            dict(params, outdir_path_l2norm=mem, outdir_path_image=mem),
            deepcopy(base),
        )
        no_filter.assert_not_called()
    paired_reader.assert_called_once()
    assert digest.call_count == 3 + len(paired)
    memory_rows = load_pickle_stream(mem / "input.pkl")
    assert [row["idx_wave"] for row in memory_rows] == [1, 1, 6]
    assert memory_rows[-1]["gouge_thickness_1_cm"] == .062
    plan = memory_rows[0]["adaptive_preselection"]
    assert plan["selected_records"] == [41, 52]
    for row in memory_rows[1:]:
        assert row["forward_evaluated"] is True
        assert row["adaptive_inversion"]["optimized"]
        assert row["adaptive_inversion"]["decision"] == {}
        assert row["adaptive_inversion"]["selection_source"] == (
            "adaptive_preselection"
        )
        assert row["adaptive_state"]["reference_rec_n"] == row["rec_n"]
    assert memory_rows[0]["idx_wave"] == plan["selected_uw_indices"][0]
    npz, = mem.rglob("*.npz")
    frozen_npz = npz.read_bytes()
    if unused_nan:
        with np.load(npz, allow_pickle=False) as archive:
            assert archive["selected_waveforms"].tobytes() == (
                traces.waveform_data[[1, 6]].tobytes()
            )
            assert np.isnan(archive["selected_waveforms"][-1, -1])

    out = tmp_path / "archive"
    params["adaptive_noise_preselection"]["input_npz"] = npz
    cli = dict(params=params, wave_type="_p", outdir_path_l2norm=out,
               outdir_path_image=out)
    monkeypatch.setattr(driver, "_load_experiment_cli", lambda: cli)
    forbidden = Mock(side_effect=AssertionError("Original input reread"))
    for name in ("load_dds_source", "read_dds_mechanics", "iter_dds_files"):
        monkeypatch.setattr(dds, name, forbidden)
    for name in ("build_time_paired_waveform_mech_table",
                 "select_mechanical_records"):
        monkeypatch.setattr(driver, name, forbidden)
    monkeypatch.setattr(adaptive_preselection, "select_and_export", forbidden)
    monkeypatch.setattr(selection, "update_array_digest", forbidden)
    monkeypatch.setattr(dds.UltrasonicDataHandler, "bandpass", forbidden)
    driver.main()
    result = out / "input.pkl"
    archive_rows = load_pickle_stream(result)
    assert len(archive_rows) == len(memory_rows)
    for expected, actual in zip(memory_rows, archive_rows, strict=True):
        phase = "global" if "global_best_misfit" in expected else "local"
        state = f"{phase}_continuation_state"
        score = "global_best_misfit" if phase == "global" else "misfit"
        assert np.isfinite(actual[score])
        assert actual[score] == expected[score]
        runtime = "restart_runtime"
        for key in ("observed_time", "observed_waveform", "misfit_interval"):
            np.testing.assert_array_equal(
                actual[state][runtime]["simulation"][key],
                expected[state][runtime]["simulation"][key],
            )
        attrs = "simulation_attributes"
        np.testing.assert_array_equal(
            actual[state][attrs]["synthetic_waveform"],
            expected[state][attrs]["synthetic_waveform"],
        )
        np.testing.assert_array_equal(
            actual["velocity_profile"], expected["velocity_profile"],
        )
        assert actual["reference_trace_scale"] == expected[
            "reference_trace_scale"
        ]
        if calibrated:
            assert actual["reference_trace_scale"] == 1.
    assert (archive_rows[0]["adaptive_resume_identity"]
            == memory_rows[0]["adaptive_resume_identity"])
    assert archive_rows[1]["local_iteration_history"][-1]["iteration"] == 1

    stream = io.BytesIO((mem / "input.pkl").read_bytes())
    pickle.load(stream)
    pickle.load(stream)
    prefix = stream.getvalue()[:stream.tell()]
    result.write_bytes(prefix)
    driver.main()
    assert result.read_bytes().startswith(prefix)
    resumed = load_pickle_stream(result)
    assert resumed[-1]["misfit"] == memory_rows[-1]["misfit"]
    assert resumed[-1]["adaptive_state"]["reference_idx_wave"] == 6
    assert resumed[0]["adaptive_preselection"]["inputs_digest"] == (
        plan["inputs_digest"]
    )
    assert npz.read_bytes() == frozen_npz
    if unused_nan:
        completed = result.read_bytes()
        driver.main()
        assert result.read_bytes() == completed
    if not calibrated and not unused_nan:
        legacy_rows = deepcopy(resumed)
        legacy_rows[1]["forward_evaluated"] = False
        legacy = b"".join(pickle.dumps(row) for row in legacy_rows)
        result.write_bytes(legacy)
        no_rebuild = Mock(side_effect=AssertionError("Rebuilt old stream"))
        with monkeypatch.context() as patch:
            patch.setattr(sequential, "rebuild_saved_model", no_rebuild)
            with pytest.raises(ValueError, match="previously reused"):
                driver.main()
        no_rebuild.assert_not_called()
        assert result.read_bytes() == legacy
        result.write_bytes(b"".join(pickle.dumps(row) for row in resumed))
    no_second_gate.assert_not_called()
    damaged = result.read_bytes()[:-2]
    result.write_bytes(damaged)
    no_forward = Mock(side_effect=AssertionError("Forward started"))
    monkeypatch.setattr(sequential, "rebuild_saved_model", no_forward)
    with pytest.raises(RuntimeError, match="no trusted"):
        driver.main()
    no_forward.assert_not_called()
    assert result.read_bytes() == damaged
    assert npz.read_bytes() == frozen_npz
    forbidden.assert_not_called()


@pytest.mark.parametrize("field", [
    "selected_waveforms", "time_us", "source_waveform", "original_uw_indices",
    "structure", "contract", "required_signal", "required_noise",
])
def test_loaded_preselection_rejects_altered_payload(
    field, prepared_case, tmp_path, monkeypatch,
):
    params, base, paired, time = prepared_case
    stf = _STF()
    traces = _trace_fixture(params, base, paired, time, stf)
    params.update(outdir_path_l2norm=tmp_path, outdir_path_image=tmp_path)
    product = adaptive_preselection.select_and_export(
        update_assembly=driver.update_assembly_dict_with_mech_data,
        evaluate_snr=driver.evaluate_snr,
        predict_windows=driver.predict_event_windows,
        compute_travel_time=driver.compute_dds_travel_time, paired=paired,
        observed_waveform_data=traces.waveform_data,
        waveform_metadata=traces.metadata, stf_handler=stf, params=params,
        assembly_dict=base, infile_path=tmp_path / "input.tsv",
    )
    path = product["path"]
    with np.load(path, allow_pickle=False) as npz:
        values = dict(npz)
    expected = "payload digest mismatch"
    if field == "contract":
        params["local_spectral_gamma"] = .75
        expected = "Incompatible preselection source or science"
    elif field in {"structure", "required_signal", "required_noise"}:
        if field == "structure":
            values["time_us"][1] = values["time_us"][0]
            expected = "Invalid preselection time axis"
        else:
            mask = values[field.removeprefix("required_") + "_mask"]
            values["selected_waveforms"][1, np.flatnonzero(mask)[0]] = np.nan
            expected = "Nonfinite samples in frozen preselection windows"
        metadata = json.loads(values["metadata_json"].item())
        metadata.pop("payload_sha256")
        values["metadata_json"] = np.array(
            json.dumps(metadata, sort_keys=True, allow_nan=False)
        )
        metadata["payload_sha256"] = adaptive_preselection._payload_digest(
            values
        )
        values["metadata_json"] = np.array(json.dumps(metadata))
        np.savez_compressed(path, **values)
    else:
        values[field].flat[0] += 1
        np.savez_compressed(path, **values)
    frozen = path.read_bytes()
    target = tmp_path / "input.pkl"
    target.write_bytes(b"result sentinel")
    solver = Mock(side_effect=AssertionError("Solver started"))
    monkeypatch.setattr(driver, "global_search_homogeneus", solver)
    params["adaptive_noise_preselection"]["input_npz"] = path
    with pytest.raises(ValueError, match=expected):
        driver.process_uw_file(path, None, None, None, params, base)
    assert target.read_bytes() == b"result sentinel"
    assert path.read_bytes() == frozen
    solver.assert_not_called()


def test_initial_and_successive_images_do_not_change_decisions(
    prepared_case, tmp_path, monkeypatch,
):
    from lab_uw.visualization import data as renderers

    params, base, paired, time = prepared_case
    stf = _STF()
    traces = _trace_fixture(params, base, paired, time, stf)
    initial = Mock()
    successive = Mock()
    monkeypatch.setattr(renderers, "plot_adaptive_gate", initial)
    monkeypatch.setattr(acquisition_differences,
                        "plot_acquisition_differences", successive)
    results = []
    for images in (False, True):
        out = tmp_path / str(images)
        setup = dict(params, outdir_path_l2norm=out, outdir_path_image=out)
        setup["adaptive_noise_preselection"] = dict(
            params["adaptive_noise_preselection"], plot_comparisons=images,
        )
        setup["wave_difference_diagnostic"] = dict(
            enabled=True, plot_comparisons=images, noise_enabled=True,
            window_us=[3., 6.], noise_window_us=[0., 1.],
        )
        path = out / "test.tsv"
        product = adaptive_preselection.select_and_export(
            update_assembly=driver.update_assembly_dict_with_mech_data,
            evaluate_snr=driver.evaluate_snr,
            predict_windows=driver.predict_event_windows,
            compute_travel_time=driver.compute_dds_travel_time, paired=paired,
            observed_waveform_data=traces.waveform_data,
            waveform_metadata=traces.metadata, stf_handler=stf, params=setup,
            assembly_dict=base, infile_path=path,
        )
        acquisition_differences.compare_selected(
            paired=product["paired"],
            observed_waveform_data=traces.waveform_data,
            waveform_metadata=traces.metadata, params=setup,
            assembly_dict=base, infile_path=path,
            update_assembly=driver.update_assembly_dict_with_mech_data,
            predict_windows=driver.predict_event_windows,
        )
        decisions = product["path"].with_name("all_gate_decisions.csv")
        results.append((
            product["plan"], decisions.read_bytes(),
            (out / "wave_differences/test.csv").read_bytes(),
        ))
        comparisons = [
            entry for entry in product["plan"].values()
            if entry["selected"] and entry["decision"]
        ]
        assert any(not e["selected"] for e in product["plan"].values())
        assert comparisons
        assert initial.call_count == len(comparisons) * images
        assert bool(successive.call_count) == images
    assert results[0] == results[1]


def test_preselection_reuses_legacy_and_stable_export(
    prepared_case, tmp_path, monkeypatch,
):
    params, base, paired, time = prepared_case
    params["outdir_path_l2norm"] = tmp_path
    stf = _STF()
    traces = _trace_fixture(params, base, paired, time, stf)
    kwargs = dict(
        update_assembly=driver.update_assembly_dict_with_mech_data,
        evaluate_snr=driver.evaluate_snr,
        predict_windows=driver.predict_event_windows,
        compute_travel_time=driver.compute_dds_travel_time,
        paired=paired, observed_waveform_data=traces.waveform_data,
        waveform_metadata=traces.metadata, stf_handler=stf, params=params,
        assembly_dict=base, infile_path=tmp_path / "record.bscan.tsv",
    )
    product = adaptive_preselection.select_and_export(**kwargs)
    path = product["path"]
    assert path.parent.name == "record.bscan"
    legacy = path.parent.with_name("record.bscan_0123456789ab")
    path.parent.rename(legacy)
    contents = (legacy / path.name).read_bytes()

    def unexpected(*args, **kwargs):
        pytest.fail("A matching export must bypass SNR and planning")

    monkeypatch.setattr(selection, "plan_records", unexpected)
    kwargs["evaluate_snr"] = unexpected
    for _ in range(2):
        reused = adaptive_preselection.select_and_export(**kwargs)
        assert reused["path"] == path
        assert reused["plan"] == product["plan"]
        assert path.read_bytes() == contents
        np.testing.assert_array_equal(reused["waveforms"], product["waveforms"])
        pd.testing.assert_frame_equal(reused["paired"], product["paired"])
    assert (legacy / path.name).read_bytes() == contents


def test_awaiting_confirmation_without_plot(
    prepared_case, tmp_path, monkeypatch,
):
    from lab_uw.visualization import data as renderers

    params, base, paired, time = prepared_case
    params.update(outdir_path_l2norm=tmp_path, outdir_path_image=tmp_path)
    stf = _STF()
    traces = _trace_fixture(params, base, paired, time, stf)
    paired = paired.iloc[[0, -1]]
    params["adaptive_noise_preselection"]["enabled"] = False
    monkeypatch.setattr(
        driver, "build_time_paired_waveform_mech_table", lambda **_: paired,
    )
    monkeypatch.setattr(
        sequential, "gate_decision", lambda *args: (
            False, dict(data_reference_misfit=.15, noise_pair_misfit=.01,
                        calibrated_threshold=.1, effective_threshold=.1),
        ),
    )
    params["adaptive_inversion"]["gate_confirm_records"] = 2
    plot = Mock(side_effect=AssertionError("Disabled gate renderer"))
    monkeypatch.setattr(renderers, "plot_adaptive_gate", plot)
    driver.process_uw_file(
        tmp_path / "waiting.tsv", traces, paired, stf, params, base,
    )
    last = load_pickle_stream(tmp_path / "waiting.pkl")[-1]
    assert last["adaptive_inversion"]["decision"]["gate_status"] == (
        "awaiting_confirmation"
    )
    assert last["forward_evaluated"] is False
    assert np.isnan(last["misfit"])
    assert not list(tmp_path.rglob("*.png"))
    plot.assert_not_called()


@pytest.mark.parametrize(("at_us", "reason"), [
    (4., "Nonfinite selected waveform"),
    (.5, "Current noise window is zero or nonfinite"),
])
def test_preselection_rejects_nonfinite_required_samples(
    at_us, reason, prepared_case, tmp_path, monkeypatch,
):
    params, base, paired, time = prepared_case
    stf = _STF()
    traces = _trace_fixture(params, base, paired, time, stf)
    traces.waveform_data[6, np.argmin(abs(time - at_us))] = np.nan
    params.update(outdir_path_l2norm=tmp_path, outdir_path_image=tmp_path)
    monkeypatch.setattr(
        driver, "build_time_paired_waveform_mech_table", lambda **_: paired,
    )
    solver = Mock(side_effect=AssertionError("Solver started"))
    monkeypatch.setattr(driver, "global_search_homogeneus", solver)
    with pytest.raises(ValueError, match=reason):
        driver.process_uw_file(
            tmp_path / "input.tsv", traces, paired, stf, params, base,
        )
    solver.assert_not_called()
    assert not list(tmp_path.rglob("*.npz"))
    assert not list(tmp_path.rglob("*.pkl"))
