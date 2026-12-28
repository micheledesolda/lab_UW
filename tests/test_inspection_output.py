"""Ordering and exclusive export through the inspection entry point."""

import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from lab_uw.data_io.ultrasonic import UltrasonicData
from lab_uw.processing.parameters import FilterConfig
from lab_uw.visualization.ultrasonic import UltrasonicPlotter


def _inspection_profile(tmp_path, paths, products):
    template = Path(__file__).parents[1] / "configs/inspection/default.json"
    document = json.loads(template.read_text())
    document["input"].update(data_root=".", files=[str(path) for path in paths])
    document["output"].update(image_types=products)
    document["selection"].update(
        windows_us={"ch:2": [1.0, 3.0]}, example_indices=[7, 2, 7]
    )
    document["processing"]["processing_block_rows"] = 2
    document["plots"]["dpi"] = 32
    config_path = tmp_path / "inspection.json"
    config_path.write_text(json.dumps(document))
    return config_path


@pytest.fixture
def ordered_inspection_channel():
    time = np.linspace(0, 5, 101)
    samples = np.stack([np.sin((3 + n) * time) for n in range(8)])
    metadata = dict(
        time_ax_waveform=time,
        time_ax_acquisition=np.arange(len(samples)),
        sampling_rate=0.05,
        channel_name="ch:2",
    )
    return UltrasonicData(samples, metadata)


@pytest.mark.parametrize("with_maps", [False, True])
def test_configured_example_order_survives_processing_and_picking(
    tmp_path, monkeypatch, ordered_inspection_channel, with_maps
):
    from inspect_waveforms import inspect_waveforms
    from lab_uw.configuration.inspection import read_inspection_config
    from lab_uw.visualization.interactive import InteractivePlotter

    channel = ordered_inspection_channel
    raw = channel.waveform_data.copy()
    path = tmp_path / "scan.bscan.tsv"
    path.touch()
    products = ["full_record_examples"]
    if with_maps:
        products.append("direct_amplitude_maps")
    path_config = _inspection_profile(tmp_path, [path], products)
    config = read_inspection_config(path_config, output=tmp_path / "output", pick=True)
    monkeypatch.setattr(UltrasonicData, "open", Mock(return_value=channel))
    picker = Mock(return_value=[1.0])
    monkeypatch.setattr(InteractivePlotter, "manual_pick_arrival_times", picker)
    renderer = Mock()
    monkeypatch.setattr(UltrasonicPlotter, "signal_vs_filtered_signal_plot", renderer)

    assert inspect_waveforms(config) == 0
    calls = renderer.call_args_list
    assert [Path(c.kwargs["outfile_path"]).name for c in calls] == [
        "scan_ch_2_full_wave_000007",
        "scan_ch_2_full_wave_000002",
    ]
    for index, call in zip((7, 2), calls, strict=True):
        expected = (
            channel.copy_trace(index)
            .filtered(FilterConfig(None, 5, 4))
            .waveform_data[0]
        )
        np.testing.assert_array_equal(call.kwargs["single_waveform"], raw[index])
        np.testing.assert_array_equal(call.kwargs["single_waveform_filtered"], expected)
    np.testing.assert_array_equal(
        picker.call_args.args[1], calls[0].kwargs["single_waveform_filtered"]
    )
    np.testing.assert_array_equal(channel.waveform_data, raw)


def test_dotted_and_homonymous_inputs_have_distinct_exclusive_products(
    tmp_path, monkeypatch, ordered_inspection_channel
):
    from inspect_waveforms import inspect_waveforms
    from lab_uw.configuration.inspection import read_inspection_config
    from lab_uw.visualization.interactive import InteractivePlotter

    files = [
        tmp_path / name
        for name in (
            "s.10.bscan.tsv",
            "s.100.bscan.tsv",
            "a/s.bscan.tsv",
            "b/s.bscan.tsv",
        )
    ]
    for path in files:
        path.parent.mkdir(exist_ok=True)
        path.touch()
    profile = _inspection_profile(tmp_path, files, ["full_record_examples"])
    output = tmp_path / "output"
    config = read_inspection_config(profile, output=output, pick=True)
    monkeypatch.setattr(
        UltrasonicData, "open", Mock(return_value=ordered_inspection_channel)
    )
    picker = Mock(return_value=[1.0])
    monkeypatch.setattr(InteractivePlotter, "manual_pick_arrival_times", picker)

    assert inspect_waveforms(config) == 0
    figures = list(output.rglob("*.png"))
    picks = list(output.rglob("*.json"))
    assert len(figures) == 8 and len(picks) == 4
    for name in ("s.10", "s.100"):
        assert (
            output / "full_record_examples" / f"{name}_ch_2_full_wave_000007.png"
        ).is_file()
    homonyms = list(output.glob("source-*/picks/s.bscan.tsv_ch_2.json"))
    assert len(homonyms) == 2
    sentinel = figures[0]
    sentinel.write_bytes(b"untouched figure")
    assert inspect_waveforms(config) == len(files)
    assert sentinel.read_bytes() == b"untouched figure"
    assert picker.call_count == len(files)

    for path in figures:
        path.unlink()
    picker.return_value = [2.0]
    assert inspect_waveforms(config) == len(files)
    assert all(
        json.loads(path.read_text()) == {"arrival_times_us": [1.0]} for path in picks
    )


def test_cancelled_picker_leaves_no_file(
    tmp_path, monkeypatch, ordered_inspection_channel
):
    from inspect_waveforms import inspect_waveforms
    from lab_uw.configuration.inspection import read_inspection_config
    from lab_uw.visualization.interactive import InteractivePlotter

    path = tmp_path / "input.tsv"
    path.touch()
    profile = _inspection_profile(tmp_path, [path], ["full_record_examples"])
    config = read_inspection_config(profile, output=tmp_path / "figures", pick=True)
    monkeypatch.setattr(
        UltrasonicData, "open", Mock(return_value=ordered_inspection_channel)
    )
    monkeypatch.setattr(
        InteractivePlotter, "manual_pick_arrival_times", Mock(return_value=[])
    )
    monkeypatch.setattr(UltrasonicPlotter, "signal_vs_filtered_signal_plot", Mock())
    assert inspect_waveforms(config) == 0
    assert not list(config.output.rglob("*.json"))


@pytest.mark.parametrize(
    "products, filtered_rows, fft_rows",
    [
        (["full_record_examples"], 2, 0),
        (["direct_waveforms"], 8, 0),
        (["direct_spectrum_examples"], 2, 4),
        (["direct_spectrum_maps"], 8, 8),
        (["direct_waveform_differences"], 8, 0),
        (["direct_spectral_differences"], 8, 8),
        (["direct_difference_spectra", "direct_spectrum_examples"], 8, 10),
    ],
)
def test_requested_products_determine_exact_filter_and_fft_work(
    tmp_path, monkeypatch, ordered_inspection_channel, products, filtered_rows, fft_rows
):
    from inspect_waveforms import inspect_channel
    from lab_uw.configuration.inspection import read_inspection_config
    from lab_uw.processing import filters, spectra

    path = tmp_path / "input.tsv"
    path.touch()
    profile = _inspection_profile(tmp_path, [path], products)
    config = read_inspection_config(profile, output=tmp_path / "figures")
    bandpass = Mock(wraps=filters.apply_zero_phase_butterworth)
    fft = Mock(wraps=spectra.block_spectrum)
    monkeypatch.setattr(filters, "apply_zero_phase_butterworth", bandpass)
    monkeypatch.setattr(spectra, "block_spectrum", fft)
    inspect_channel(ordered_inspection_channel, config, Mock(spec=UltrasonicPlotter))
    assert sum(len(call.args[0]) for call in bandpass.call_args_list) == filtered_rows
    assert sum(len(call.args[0]) for call in fft.call_args_list) == fft_rows
    assert all(call.args[0].shape[1] == 101 for call in bandpass.call_args_list)
    assert all(call.args[0].shape[1] == 41 for call in fft.call_args_list)
    assert not any(config.selection.records.cache.iterdir())


@pytest.mark.parametrize("change", ["sample", "clock", "sampling", "axis"])
def test_scoped_complex_spectrum_detects_changes_to_borrowed_inputs(
    tmp_path, ordered_inspection_channel, change
):
    from lab_uw.processing.parameters import RecordSelection, SpectrumConfig

    channel = ordered_inspection_channel
    records = RecordSelection("s", tmp_path, 0.01, 1)
    settings = SpectrumConfig(None, False, 0.0, 1)
    with channel.select_waveforms(records) as raw:
        direct = raw.window((1.0, 3.0))
        with pytest.raises(ValueError, match="Empty"):
            direct.compute_spectrum(settings, records=np.array([], dtype=int))
        direct.compute_spectrum(settings, records=np.array([7, 2]))
        assert direct.complex_spectrum.shape == (2, 129)
        assert not direct.complex_spectrum.flags.writeable
        with pytest.raises(ValueError, match="unavailable"):
            direct.spectral_examples(np.array([1]), phase=True)
        with pytest.raises(ValueError, match="Compute"):
            _ = raw.complex_spectrum
        direct.compute_spectrum(SpectrumConfig(2.0, True, 0.1, 2))
        assert direct.frequency_mhz[-1] <= 2.0
        assert direct.complex_spectrum.shape[0] == 8
        if change == "sample":
            channel.waveform_data[0, 21] += 1
        elif change == "sampling":
            direct.metadata["sampling_rate"] *= 2
        elif change == "axis":
            direct.metadata["time_ax_waveform"][0] += 0.01
        else:
            direct.metadata["time_ax_acquisition"][1] += 0.01
        with pytest.raises(ValueError, match="invalidated"):
            _ = direct.complex_spectrum
    assert not list(tmp_path.iterdir())


def test_difference_maps_preserve_complex_phase_and_pair_midpoints(
    tmp_path, ordered_inspection_channel
):
    from lab_uw.processing.parameters import RecordSelection, SpectrumConfig

    channel = ordered_inspection_channel
    channel.waveform_data[1] = -channel.waveform_data[0]
    with channel.select_waveforms(RecordSelection("s", tmp_path, 0.01, 1)) as raw:
        raw.compute_spectrum(SpectrumConfig(None, False, 0.0, 1))
        bins = raw.complex_spectrum
        with raw.difference_map("amplitude_changes") as (values, axes):
            np.testing.assert_array_equal(values, np.diff(np.abs(bins), axis=0))
            np.testing.assert_array_equal(values[0], 0.0)
            np.testing.assert_array_equal(
                axes["time_ax_acquisition"], np.arange(7) + 0.5
            )
        with raw.difference_map("change_spectra") as (values, axes):
            np.testing.assert_array_equal(values, np.abs(np.diff(bins, axis=0)))
            assert np.max(values[0]) > 0.0
        with raw.difference_map("changes") as (values, axes):
            np.testing.assert_array_equal(
                values, np.diff(channel.waveform_data, axis=0)
            )
    with pytest.raises(ValueError, match="active selection"):
        _ = raw.complex_spectrum


def test_single_record_has_no_pair_or_spectral_work(
    tmp_path, monkeypatch, ordered_inspection_channel
):
    from inspect_waveforms import inspect_channel
    from lab_uw.configuration.inspection import read_inspection_config
    from lab_uw.processing import filters, spectra

    path = tmp_path / "input.tsv"
    path.touch()
    profile = _inspection_profile(tmp_path, [path], ["direct_spectral_differences"])
    config = read_inspection_config(profile, output=tmp_path / "figures")
    channel = ordered_inspection_channel.copy_trace(0)
    unused = Mock(side_effect=AssertionError("No consecutive records"))
    monkeypatch.setattr(filters, "filter_records", unused)
    monkeypatch.setattr(spectra, "block_spectrum", unused)
    plotter = Mock(spec=UltrasonicPlotter)
    inspect_channel(channel, config, plotter)
    assert plotter.products == []
    plotter.plot_waveforms.assert_not_called()
    unused.assert_not_called()


def test_channel_filter_is_the_one_shown_in_the_spectrum(
    tmp_path, monkeypatch, ordered_inspection_channel
):
    from inspect_waveforms import inspect_waveforms
    from lab_uw.configuration.inspection import read_inspection_config
    from lab_uw.processing import filters

    path = tmp_path / "input.tsv"
    path.touch()
    profile = _inspection_profile(tmp_path, [path], ["direct_spectrum_examples"])
    config = read_inspection_config(profile, output=tmp_path / "figures")
    config.options["show_filter_response"] = True
    resolved = FilterConfig(0.3, 2.0, 3)
    assert config.filter != resolved
    select = Mock(return_value=resolved)
    apply = Mock(wraps=filters.apply_zero_phase_butterworth)
    render = Mock()
    monkeypatch.setattr(FilterConfig, "for_channel", select)
    monkeypatch.setattr(filters, "apply_zero_phase_butterworth", apply)
    monkeypatch.setattr(
        UltrasonicData, "open", Mock(return_value=ordered_inspection_channel)
    )
    monkeypatch.setattr(
        UltrasonicPlotter, "filtered_amp_and_phase_spectrum_plot", render
    )
    assert inspect_waveforms(config) == 0
    select.assert_called_once_with("ch:2")
    apply.assert_called_once()
    _, dt, low, high, order = apply.call_args.args
    assert (low, high, order) == (0.3, 2.0, 3)
    assert render.call_count == 2
    for call in render.call_args_list:
        frequency = call.kwargs["signal_freqs"]
        expected = filters.zero_phase_gain(frequency, dt, order, low, high)
        np.testing.assert_array_equal(call.kwargs["lowpass_filter"], expected)


def test_single_record_keeps_examples_and_removes_all_pair_products(
    tmp_path, monkeypatch, ordered_inspection_channel
):
    from inspect_waveforms import inspect_channel
    from lab_uw.configuration.inspection import read_inspection_config
    from lab_uw.processing import spectra

    path = tmp_path / "input.tsv"
    path.touch()
    products = [
        "direct_waveforms",
        "direct_waveform_differences",
        "direct_spectral_differences",
        "direct_difference_spectra",
    ]
    profile = _inspection_profile(tmp_path, [path], products)
    config = read_inspection_config(profile, output=tmp_path / "figures")
    config.options["example_indices"] = [0]
    channel = ordered_inspection_channel.copy_trace(0)
    unused = Mock(side_effect=AssertionError("No spectral or adjacent-pair work"))
    monkeypatch.setattr(spectra, "block_spectrum", unused)
    monkeypatch.setattr(UltrasonicData, "difference_map", unused)
    plotter = UltrasonicPlotter()
    plotter.products = config.products
    direct = Mock()
    monkeypatch.setattr(plotter, "plot_direct_arrival", direct)
    inspect_channel(channel, config, plotter)
    assert plotter.products == ["direct_waveforms"]
    assert config.products == products
    direct.assert_called_once()
    unused.assert_not_called()
