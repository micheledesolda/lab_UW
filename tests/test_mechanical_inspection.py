import json
from functools import partial
from pathlib import Path
from unittest.mock import Mock, patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from lab_uw.analysis import dds_inspection as inspection
from lab_uw.configuration.inspection import InspectionConfig, Picking
from lab_uw.data_io.ultrasonic import UltrasonicData
from lab_uw.processing import _memmap, filters, spectra
from lab_uw.processing.parameters import FilterConfig
from lab_uw.visualization.ultrasonic import UltrasonicPlotter, inspection_plotter


def _record_release(source, released, release, array, *, flush=False):
    if np.shares_memory(array, source):
        released.append(array.shape)
    release(array, flush=flush)


def _fail_render(seen, cache, source, owned, axes, **kwargs):
    seen.append(owned._mmap)
    assert any(cache.iterdir())
    np.testing.assert_array_equal(owned, source[:, 20:61])
    plt.figure()
    raise RuntimeError("renderer error")


def _check_prepared(expected, raw, prepared, examples):
    np.testing.assert_array_equal(prepared.traces(examples), expected)


@pytest.fixture
def source_record(tmp_path):
    source = np.lib.format.open_memmap(
        tmp_path / "source.npy", mode="w+", dtype=float, shape=(6, 101)
    )
    source[:] = np.arange(source.size).reshape(source.shape)
    metadata = {
        "time_ax_waveform": np.linspace(0, 5, 101),
        "time_ax_acquisition": np.arange(len(source), dtype=float),
        "sampling_rate": 0.05,
        "channel_name": "ch:2",
    }
    try:
        yield source, metadata
    finally:
        source._mmap.close()


SPECTRAL_OPTIONS = (
    "spectrum_max_mhz",
    "spectral_remove_mean",
    "spectral_taper_fraction",
    "spectral_zero_padding_factor",
)


def _dds_options(output, only, limit):
    return {
        "outdir_path_image": output,
        "mechanical_selection_inspection": {
            "enabled": True,
            "only": only,
            "window_us": [1.0, 3.0],
            **dict(zip(SPECTRAL_OPTIONS, [limit, False, 0.25, 2], strict=True)),
            "processing_memory_mb": 0.001,
            "processing_block_rows": 1,
        },
    }


@pytest.mark.parametrize("only, limit", [(True, 1.75), (False, None)])
def test_selected_inspection_preserves_source_and_releases_pages(
    tmp_path,
    monkeypatch,
    source_record,
    only,
    limit,
):
    source, metadata = source_record
    indices = [0, 2, 5]
    paired = pd.DataFrame(
        {
            "uw_idx": indices,
            "uw_time_s": [10.0, 20.0, 30.0],
            "time_s": [10.0, 20.0, 30.0],
            "Index": [21, 23, 26],
        }
    )
    released = []
    release = _memmap.release_mapped_pages

    monkeypatch.setattr(
        _memmap,
        "release_mapped_pages",
        partial(_record_release, source, released, release),
    )
    capture = Mock(side_effect=partial(_check_prepared, source[indices]))
    monkeypatch.setattr(UltrasonicPlotter, "plot_waveforms", capture)
    for name in (
        "plot_direct_arrival",
        "plot_spectra",
        "plot_amplitude_maps",
        "plot_spectral_maps",
    ):
        monkeypatch.setattr(UltrasonicPlotter, name, Mock())
    monkeypatch.setattr(inspection, "plot_inspection_overview", Mock())
    unused = Mock(
        side_effect=AssertionError("Unexpected filter, read or window prediction")
    )
    monkeypatch.setattr(UltrasonicData, "open", unused)
    monkeypatch.setattr(UltrasonicData, "filtered", unused)
    monkeypatch.setattr(filters, "apply_zero_phase_butterworth", unused)
    observed = Mock(wraps=spectra.transform_records)
    monkeypatch.setattr(spectra, "transform_records", observed)
    config = _dds_options(tmp_path, only, limit)
    assert (
        inspection.inspect_selected(
            paired=paired,
            observed_waveform_data=source,
            waveform_metadata=metadata,
            assembly_dict={},
            infile_path=tmp_path / "uw.tsv",
            update_assembly=unused,
            predict_windows=unused,
            params=config,
        )
        is only
    )
    assert released == [(6, 101)] * len(indices)
    raw, prepared, examples = capture.call_args.args
    assert raw is prepared and raw.name == "ch:2"
    np.testing.assert_array_equal(raw.metadata["time_ax_acquisition"], indices)
    np.testing.assert_array_equal(examples, indices)
    settings = observed.call_args.args[3]
    assert (
        settings.limit_mhz,
        settings.remove_mean,
        settings.taper,
        settings.padding,
    ) == (limit, False, 0.25, 2)
    assert observed.call_count == 1
    unused.assert_not_called()
    output = tmp_path / "mechanical_selection_inspection" / "uw"
    csv = pd.read_csv(output / "selected_records.csv")
    assert csv.Index.tolist() == [21, 23, 26]
    assert csv.input_acquisition_time_s.tolist() == [0.0, 2.0, 5.0]
    assert not list(output.glob("selected_input_*"))


def test_channel_callback_failure_closes_owned_products(
    tmp_path, monkeypatch, source_record
):
    source, metadata = source_record
    cache = tmp_path / "cache"
    options = dict(
        processing_memory_mb=0.003,
        processing_block_rows=1,
        acquisition_time_unit="s",
        windows_us={"ch:2": [1.0, 3.0]},
        cache_directory=cache,
        freq_min=None,
        freq_max=None,
        filter_order=4,
    )
    config = InspectionConfig(
        [],
        None,
        tmp_path,
        ["direct_amplitude_maps"],
        options,
        {"dpi": 32},
        Picking(False),
    )
    fail_filter = Mock(side_effect=AssertionError("Unexpected filter"))
    monkeypatch.setattr(filters, "apply_zero_phase_butterworth", fail_filter)
    monkeypatch.setattr(
        spectra, "block_spectrum", Mock(side_effect=AssertionError("Unexpected FFT"))
    )
    seen = []

    monkeypatch.setattr(
        UltrasonicPlotter, "amplitude_map", partial(_fail_render, seen, cache, source)
    )
    caller = plt.figure()
    channel = UltrasonicData(source, metadata)
    try:
        with (
            pytest.raises(RuntimeError, match="renderer error"),
            inspection_plotter(
                tmp_path,
                config.output,
                config.plot_settings(Path("uw.tsv"), channel.name),
                config.direct_arrival.for_channel(channel.name),
            ) as plotter,
            channel.select_waveforms(config.selection.records) as raw,
        ):
            plotter.products = config.products
            filtered = raw.filtered(config.filter)
            direct = filtered.window((1.0, 3.0))
            with pytest.raises(ValueError, match="Compute a spectrum"):
                _ = direct.complex_spectrum
            plotter.plot_amplitude_maps(direct)
        assert plt.fignum_exists(caller.number)
        assert not plt.fignum_exists(caller.number + 1)
    finally:
        plt.close(caller)
    assert len(seen) == 1 and seen[0].closed
    assert not any(cache.iterdir())
    assert not source._mmap.closed


@pytest.mark.parametrize("limit, expected", [(1.75, 1.75), (None, 10), (12, 10)])
def test_standalone_config_reaches_filter_window_and_spectrum(
    tmp_path,
    monkeypatch,
    source_record,
    limit,
    expected,
):
    from inspect_waveforms import main

    source, metadata = source_record
    handler = UltrasonicData(source, metadata)
    bandpass = Mock(wraps=filters.apply_zero_phase_butterworth)
    spectrum = UltrasonicPlotter.filtered_amp_and_phase_spectrum_plot

    category = "direct_spectrum_examples"
    config_path = Path(__file__).parents[1] / "configs/inspection/local.json"
    document = json.loads(config_path.read_text())
    kind = document["input"]["experiment"]
    experiment = (
        tmp_path / f"experiments_{kind['machine_name']}" / kind["experiment_name"]
    )
    inputs = experiment / kind["data_type"]
    inputs.mkdir(parents=True)
    (inputs / "new_uw.tsv").touch()
    output = experiment / "standard_images" / category
    monkeypatch.setattr(UltrasonicData, "open", Mock(return_value=handler))
    monkeypatch.setattr(
        filters,
        "apply_zero_phase_butterworth",
        bandpass,
    )
    document["input"]["data_root"] = str(tmp_path)
    document["output"]["image_types"] = [category]
    document["selection"].update(windows_us={"ch:2": [1.0, 4.0]}, example_indices=[2])
    document["processing"].update(
        freq_min=None,
        freq_max=2.1,
        filter_order=3,
        spectrum_max_mhz=limit,
        cache_directory="cache",
    )
    document["plots"].update(
        show_phase_spectrum=True,
        show_filter_response=True,
        additional_formats=[],
        dpi=32,
    )
    config = tmp_path / "inspection.json"
    config.write_text(json.dumps(document))
    with (
        plt.rc_context(),
        patch.object(
            UltrasonicPlotter,
            "filtered_amp_and_phase_spectrum_plot",
            autospec=True,
            side_effect=spectrum,
        ) as rendered,
    ):
        assert main(["--config", str(config)]) == 0
    UltrasonicData.open.assert_called_once_with(inputs / "new_uw.tsv")
    bandpass.assert_called_once()
    assert bandpass.call_args.args[2:] == (None, 2.1, 3)
    rendered.assert_called_once()
    call = rendered.call_args.kwargs
    assert call["freq_max"] == expected
    assert call["signal_freqs"][-1] <= expected
    assert call["phase_spectrum"] is not None and call["show_phase"]
    assert call["lowpass_filter"] is not None and call["show_filter"]
    assert [p.name for p in output.iterdir()] == [
        "new_uw_ch_2_direct_1-4us_wave_000002.png"
    ]
    assert not any((tmp_path / "cache").iterdir())


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("window", "Invalid channel or bounds"),
        ("missing", "Missing inspection data"),
        ("category", "Unknown image categories"),
        ("pick", "interactive desktop backend"),
    ],
)
def test_inspection_configuration_rejects_invalid_input(
    tmp_path, monkeypatch, capsys, case, message
):
    from inspect_waveforms import main

    template = Path(__file__).parents[1] / "configs/inspection/s_100ns.json"
    document = json.loads(template.read_text())
    document["input"].update(data_root=str(tmp_path), files=["test.tsv"])
    document["output"]["output_directory"] = "out"
    if case != "missing":
        (tmp_path / "test.tsv").touch()
    if case == "window":
        document["selection"]["windows_us"]["ch1"] = [5.0, 3.0]
    if case == "category":
        document["output"]["image_types"] = ["unknown"]
    path = tmp_path / "inspection.json"
    path.write_text(json.dumps(document))
    reader = Mock(side_effect=AssertionError("Invalid input reached the reader"))
    monkeypatch.setattr(UltrasonicData, "open", reader)
    args = ["--config", str(path)]
    if case == "pick":
        monkeypatch.setenv("MPLBACKEND", "Agg")
        args.append("--pick")
    with pytest.raises(SystemExit) as result:
        main(args)
    assert result.value.code == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
    reader.assert_not_called()


def test_presets_share_section_and_key_order():
    folder = Path(__file__).parents[1] / "configs/inspection"
    profiles = [
        json.loads((folder / f"{name}.json").read_text())
        for name in ("default", "s_100ns", "dds_s_runin_002", "local")
    ]
    signature = {name: list(settings) for name, settings in profiles[0].items()}
    assert list(signature) == ["input", "output", "selection", "processing", "plots"]
    for document in profiles:
        assert list(document) == list(signature)
        assert {
            name: list(settings) for name, settings in document.items()
        } == signature
    assert all(profile["plots"]["additional_formats"] == [] for profile in profiles[:3])
    assert profiles[-1]["plots"]["additional_formats"] == [".pdf"]


def test_multichannel_selection_and_picking_use_the_selected_filtered_trace(
    tmp_path, monkeypatch, source_record
):
    from inspect_waveforms import inspect_waveforms
    from lab_uw.configuration.inspection import read_inspection_config
    from lab_uw.data_io.ultrasonic import MultiChannelUltrasonicData
    from lab_uw.visualization.interactive import InteractivePlotter

    source, metadata = source_record
    records = MultiChannelUltrasonicData(
        {
            "ch:2": UltrasonicData(source, metadata),
            "ch:3": UltrasonicData(source + 1, metadata),
        }
    )
    reader = Mock(return_value=records)
    monkeypatch.setattr(UltrasonicData, "open", reader)
    picker = Mock(return_value=[1.25])
    monkeypatch.setattr(InteractivePlotter, "manual_pick_arrival_times", picker)
    profile = Path(__file__).parents[1] / "configs/inspection/default.json"
    document = json.loads(profile.read_text())
    path = tmp_path / "multichannel.tsv"
    path.touch()
    document["input"].update(data_root=".", files=[path.name])
    document["output"].update(image_types=["full_record_examples"])
    document["selection"].update(
        channels=["CH:2"], windows_us={"ch:2": [1.0, 3.0]}, example_indices=[2]
    )
    document["plots"]["dpi"] = 32
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(document))
    output = tmp_path / "images"
    config = read_inspection_config(config_path, output=output, pick=True)

    assert inspect_waveforms(config) == 0
    reader.assert_called_once_with(path)
    (time_us, waveform), _ = picker.call_args
    expected = (
        records["ch:2"]
        .copy_trace(2)
        .filtered(FilterConfig(None, 5, 4))
        .waveform_data[0]
    )
    np.testing.assert_array_equal(time_us, metadata["time_ax_waveform"])
    np.testing.assert_array_equal(waveform, expected)
    assert [file.name for file in output.rglob("*.png")] == [
        "multichannel_ch_2_full_wave_000002.png"
    ]
    assert json.loads((output / "picks/multichannel.tsv_ch_2.json").read_text()) == {
        "arrival_times_us": [1.25]
    }
