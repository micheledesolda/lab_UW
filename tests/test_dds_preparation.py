"""Exercise the DDS CLI and map exporter on the same acquisition."""

import json
import pickle
import sys
from functools import partial, partialmethod
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

import local_optimization_FWI_velocity_1D as driver
from lab_uw.analysis import waveforms as exporter
from lab_uw.configuration.experiment import (
    DEFAULT_CONTROL_FILE,
    load_experiment,
    read_control_file,
)
from lab_uw.data_io.calibrated_source import PRODUCT, write_source
from lab_uw.data_io.mechanical import MechanicalData
from lab_uw.data_io.ultrasonic import UltrasonicData
from lab_uw.modeling.modeler import UltrasonicModeler


def read_tsv(time, reads, path):
    reads.append(path)
    values = np.stack(
        [(1 + index) * np.sin(3.0 * time + 0.1 * index) + 2.0 for index in range(3)]
    )
    return UltrasonicData(
        values,
        {
            "time_ax_waveform": time.copy(),
            "sampling_rate": 0.05,
            "time_ax_acquisition": np.arange(3, dtype=float),
            "acquisition_frequency": 1.0,
        },
    )


def read_stf(calibrated, source_wave, source_time, *args, **kwargs):
    assert not calibrated
    return UltrasonicData(
        source_wave[None, :].copy(),
        {
            "time_ax_waveform": source_time.copy(),
            "sampling_rate": 0.05,
        },
    )


def count_filter(handler, filters, filtered, settings):
    filters.append((handler.waveform_data.shape, settings.order))
    return filtered(handler, settings)


def prepare_fixture(tmp_path, monkeypatch, wave, calibrated):
    document = read_control_file(DEFAULT_CONTROL_FILE)
    basename = f"rec10_{wave.upper()}"
    folder = tmp_path / "traces"
    folder.mkdir()
    for name in ("rec02.tsv", f"{basename}.tsv", "rec2.tsv"):
        (folder / name).touch()
    document["experiment"].update(
        blocks_file=str(DEFAULT_CONTROL_FILE.parents[1] / "modeling/blocks.json"),
        base_directory=".",
        uw_directory="traces",
        wave_type=f"_{wave}",
        uw_files=[basename],
    )
    selection = document["record_selection"]
    for name in ("inspection", "consecutive_comparison", "preselection"):
        selection[name]["mode"] = "off"
    document["output"].update(
        results_directory="dds-results",
        images_directory="dds-images",
        l2norm_plot=False,
    )
    control = tmp_path / "control.json"
    time = np.arange(0.0, 120.0, 0.05)
    source_time = np.arange(0.0, 20.0, 0.05)
    source_wave = 2.5 * np.sin(3.0 * source_time)
    if calibrated:
        common = document["profiles"]["common"]
        document["profiles"][f"_{wave}"]["source"]["source_amplitude"] = 1.0
        source_path = tmp_path / "calibrated.npz"
        common["source"]["calibrated_source_path"] = source_path.name
        source_meta = write_source(
            source_path,
            source_time,
            source_wave,
            {
                "schema": 1,
                "product_type": PRODUCT,
                "wave_type": wave,
                "reference_case": "synthetic",
                "reference_gain": 2.5,
                "frequency_min_mhz": common["frequency_min_mhz"],
                "frequency_max_mhz": common["frequency_cutoff_mhz"],
                "filter_order": 3,
            },
        )
    else:
        source_meta = None
    control.write_text(json.dumps(document), encoding="utf-8")

    mechanical = pd.DataFrame(
        {
            "time_s": np.arange(12, dtype=float),
            "shear_stress_MPa": np.arange(12, dtype=float) / 2,
        }
    )
    pulse_rows = pd.DataFrame(
        {
            "time_s": [3.5, 4.5, 7.5, 8.5],
            "shear_stress_MPa": [1.75, 2.25, 3.75, 4.25],
        }
    )
    mechanical = (
        pd.concat([mechanical, pulse_rows]).sort_values("time_s").reset_index(drop=True)
    )
    mechanical["sync"] = np.where(mechanical.time_s.isin([1, 3, 4, 7, 8, 11]), 5.0, 0.0)
    reads, filters = [], []

    monkeypatch.setattr(UltrasonicData, "read_tsv", partial(read_tsv, time, reads))
    monkeypatch.setattr(
        UltrasonicData,
        "read_stf_hdf5",
        partial(read_stf, calibrated, source_wave, source_time),
    )
    monkeypatch.setattr(
        UltrasonicData,
        "filtered",
        partialmethod(count_filter, filters, UltrasonicData.filtered),
    )
    monkeypatch.setattr(
        MechanicalData,
        "open",
        lambda *_: MechanicalData(mechanical, {}),
    )
    return control, basename, folder, reads, filters, source_meta


def save_checkpoints(results, traces, times):
    with results.open("wb") as stream:
        for i, time_s in enumerate(times):
            observed = traces.waveform_data[i]
            pickle.dump({
                "rec_n": 100 + i, "idx_wave": i,
                "acquisition_time_s": time_s,
                "forward_evaluated": True,
                "synthetic_waveform": .8 * observed,
                "observed_waveform": observed,
                "observed_time": traces.metadata["time_ax_waveform"],
            }, stream)


def _assert_preflight_outputs(options, tmp_path):
    assert options["l2norm_plot"] is False
    assert options["wave_difference_diagnostic"]["enabled"] is False
    assert options["mechanical_selection_inspection"]["enabled"] is False
    # The intercepted per-file procedure creates output only after resume checks.
    assert options["outdir_path_image"] == tmp_path / "dds-images"
    assert options["outdir_path_l2norm"] == tmp_path / "dds-results"
    assert not (tmp_path / "dds-images").exists()
    assert not (tmp_path / "dds-results").exists()


def _export_without_solver(monkeypatch, control, results, tmp_path):
    rendered = Mock()
    monkeypatch.setattr(exporter, "make_maps", rendered)
    forbidden = Mock(side_effect=AssertionError("Exporter entered the solver"))
    monkeypatch.setattr(driver, "process_uw_file", forbidden)
    monkeypatch.setattr(UltrasonicModeler, "forward_simulation", forbidden)
    target = "lab_uw.inversion.medium_properties.MaterialInversion.run_local"
    monkeypatch.setattr(target, forbidden)
    assert (
        exporter.main(
            [
                "--config",
                str(control),
                "--results",
                str(results),
                "--full-window",
                "--dense",
                "--reconstruct-observed",
                "--output",
                str(tmp_path / "maps"),
            ]
        )
        == 0
    )
    rendered.assert_called_once()
    forbidden.assert_not_called()
    return rendered.call_args.kwargs


@pytest.mark.parametrize("wave", ["p", "s"])
@pytest.mark.parametrize("calibrated", [False, True])
def test_driver_and_exporter_consume_same_prepared_file(
    tmp_path,
    monkeypatch,
    wave,
    calibrated,
):
    control, basename, folder, reads, filters, source_meta = prepare_fixture(
        tmp_path,
        monkeypatch,
        wave,
        calibrated,
    )
    acquired = Mock()
    monkeypatch.setattr(driver, "process_uw_file", acquired)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            driver.__file__,
            "--config",
            str(control),
        ],
    )
    driver.main()
    acquired.assert_called_once()
    case = acquired.call_args.kwargs
    assert case["configuration"]["sync_index"] == 1
    _assert_preflight_outputs(case["params"], tmp_path)

    traces = case["uw_data_handler"]
    paired = case["paired"]
    np.testing.assert_array_equal(paired.time_s, [4.0, 5.0, 6.0])
    np.testing.assert_array_equal(paired.shear_stress_MPa, [2.0, 2.5, 3.0])
    assert case["assembly_dict"]["wave_type"] == f"_{wave}"
    source = case["stf_handler"]
    assert source.metadata.get("source_calibration") == source_meta
    assert len(source.waveform_data) == len(
        source.metadata["time_ax_waveform"],
    )
    config = load_experiment(control)
    acoustic_time = traces.metadata["time_ax_waveform"]
    assert acoustic_time[-1] < config["params"]["maxtime2simulate"]

    results = tmp_path / f"{basename}.pkl"
    save_checkpoints(results, traces, paired.uw_time_s)
    product = _export_without_solver(monkeypatch, control, results, tmp_path)
    np.testing.assert_array_equal(product["observed"], traces.waveform_data)
    np.testing.assert_array_equal(
        product["synthetic"],
        0.8 * traces.waveform_data,
    )
    np.testing.assert_array_equal(product["acoustic_time"], acoustic_time)
    np.testing.assert_array_equal(product["anchor_time"], paired.uw_time_s)
    np.testing.assert_array_equal(product["dense_time"], paired.uw_time_s)
    np.testing.assert_array_equal(product["mech_time"], [4, 4.5, 5, 6])
    np.testing.assert_array_equal(product["shear"], [2, 2.25, 2.5, 3])
    provenance = product["provenance"]
    assert provenance["input_uw_path"] == str(folder / f"{basename}.tsv")
    assert provenance["control_file"] == str(control)
    assert (
        provenance["resolved_control_sha256"]
        == (case["configuration"]["control_document_sha256"])
    )
    assert provenance["checkpoint_observed_traces_checked"] == 3
    assert provenance["checkpoint_acoustic_axes_checked"] == 3
    assert reads == [folder / f"{basename}.tsv"] * 2
    (shape, order), second = filters
    assert second == (shape, order)
    if calibrated:
        assert shape[1] > len(acoustic_time) and order == 3
    else:
        assert shape[1] == len(acoustic_time) and order == 4


def test_exporter_rejects_a_historical_main(tmp_path, capsys):
    historical = tmp_path / "old_driver.py"
    historical.write_text("raise AssertionError('executed')\n")
    (tmp_path / "x_P.pkl").touch()
    with pytest.raises(SystemExit) as error:
        exporter.main(["--results", str(tmp_path / "x_P.pkl"),
                       "--main", str(historical), "--reconstruct-observed",
                       "--output", str(tmp_path / "maps")])
    assert error.value.code == 2
    assert "principali storici" in capsys.readouterr().err


def test_diagnostic_plot_only_keeps_preparing_but_skips_workflow(
    tmp_path, monkeypatch,
):
    control, _, _, reads, filters, _ = prepare_fixture(
        tmp_path, monkeypatch, "p", False,
    )
    document = json.loads(control.read_text())
    document["diagnostics"]["diagnostic_plot_only"] = True
    control.write_text(json.dumps(document))

    def forbidden(*args, **kwargs):
        pytest.fail("The driver entered the per-file workflow")

    monkeypatch.setattr(driver, "process_uw_file", forbidden)
    monkeypatch.setattr(sys, "argv", [
        driver.__file__, "--config", str(control),
    ])
    driver.main()
    assert len(reads) == len(filters) == 1
    assert not list((tmp_path / "dds-images").iterdir())
    assert not list((tmp_path / "dds-results").iterdir())


def test_waveform_export_uses_saved_arrays_and_masks(tmp_path, monkeypatch):
    path = tmp_path / "saved_S.pkl"
    observed = np.asarray([[1., 2., 3., 4.], [2., 3., 4., 5.]])
    synthetic = 0.8 * observed
    time_us = np.arange(4.)
    mask = [False, True, True, True]
    with path.open("wb") as stream:
        for i in range(2):
            pickle.dump(dict(
                rec_n=i, idx_wave=i, acquisition_time_s=10. + i,
                forward_evaluated=True, shear_stress_MPa=5. - i,
                observed_time=time_us, observed_waveform=observed[i],
                synthetic_waveform=synthetic[i], trace_scale=0.8,
                misfit_mask=mask,
            ), stream)
    calls = []
    monkeypatch.setattr(exporter, "make_maps", lambda *_, **kw: calls.append(kw))
    assert exporter.main(["--results", str(path), "--output", str(tmp_path / "maps")]) == 0
    product, = calls
    np.testing.assert_array_equal(product["observed"], observed)
    np.testing.assert_array_equal(product["synthetic"], synthetic)
    np.testing.assert_array_equal(product["acoustic_time"], time_us)
    np.testing.assert_array_equal(product["anchor_time"], [10., 11.])
    np.testing.assert_array_equal(product["misfit_mask"], [mask, mask])
    np.testing.assert_array_equal(product["shear"], [5., 4.])
    assert product["wave_label"] == "S"
