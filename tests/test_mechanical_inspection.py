from pathlib import Path
from unittest.mock import Mock

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from lab_uw.data_io.data_io import UltrasonicDataHandler
from lab_uw.visualization.data import DataPlotter
from lab_uw.workflows import inspection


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
    channels = []
    release = inspection.release_mapped_pages

    def record_release(array, *, flush=False):
        if np.shares_memory(array, source):
            released.append(array.shape)
        release(array, flush=flush)

    def capture(handler, path, channel, **kwargs):
        channels.append(channel)
        assert kwargs["already_preprocessed"]
        assert kwargs["window_us"] == (1.0, 3.0)
        assert kwargs["options"]["spectrum_max_mhz"] == limit
        assert kwargs["options"]["spectral_remove_mean"] is False
        assert kwargs["options"]["spectral_taper_fraction"] == 0.25
        assert kwargs["options"]["spectral_zero_padding_factor"] == 2
        assert path.name == "uw.tsv"
        np.testing.assert_array_equal(handler.waveform_data, source[indices])
        np.testing.assert_array_equal(
            handler.metadata["time_ax_acquisition"], [10.0, 20.0, 30.0]
        )

    monkeypatch.setattr(inspection, "release_mapped_pages", record_release)
    monkeypatch.setattr(inspection, "process_channel", capture)
    unused = Mock(side_effect=AssertionError("Explicit window bypassed"))
    assert (
        inspection.inspect_selected(
            paired=paired,
            observed_waveform_data=source,
            waveform_metadata=metadata,
            stf_handler=None,
            assembly_dict={},
            infile_path=tmp_path / "uw.tsv",
            update_assembly=unused,
            predict_windows=unused,
            params={
                "outdir_path_image": tmp_path,
                "mechanical_selection_inspection": {
                    "enabled": True,
                    "only": only,
                    "window_us": [1.0, 3.0],
                    "spectrum_max_mhz": limit,
                    "spectral_remove_mean": False,
                    "spectral_taper_fraction": 0.25,
                    "spectral_zero_padding_factor": 2,
                    "processing_memory_mb": 0.001,
                    "processing_block_rows": 1,
                },
            },
        )
        is only
    )
    assert released == [(6, 101)]
    assert channels == ["ch:2"]
    output = tmp_path / "mechanical_selection_inspection" / "uw"
    csv = pd.read_csv(output / "selected_records.csv")
    assert csv.Index.tolist() == [21, 23, 26]
    assert csv.input_acquisition_time_s.tolist() == [0.0, 2.0, 5.0]
    assert not list(output.glob("selected_input_*"))


def test_channel_callback_failure_closes_owned_products(
    tmp_path,
    monkeypatch,
    source_record,
):
    source, metadata = source_record
    handler = UltrasonicDataHandler(source, metadata)
    cache = tmp_path / "cache"
    options = {
        "windows_us": {"ch:2": (1.0, 3.0)},
        "acquisition_time_unit": "s",
        "processing_memory_mb": 0.003,
        "processing_block_rows": 1,
        "cache_directory": cache,
    }
    fail_filter = Mock(side_effect=AssertionError("Unexpected filter"))
    monkeypatch.setattr(UltrasonicDataHandler, "bandpass", fail_filter)
    monkeypatch.setattr(
        inspection, "rfft", Mock(side_effect=AssertionError("Unexpected FFT"))
    )
    seen = []

    def fail(products, plotter):
        owned = products["filtered"]
        assert products["amplitude"] is None
        assert products["changes"] is None
        assert products["difference_metadata"] is None
        seen.append(owned._mmap)
        assert Path(products["cache_path"]).is_dir()
        np.testing.assert_array_equal(owned, source[:, 20:61])
        plt.figure()
        raise RuntimeError("callback error")

    with plt.rc_context():
        caller = plt.figure()
        try:
            with pytest.raises(RuntimeError, match="callback error"):
                inspection.process_channel(
                    handler,
                    "uw.tsv",
                    "ch:2",
                    options=options,
                    output_dirs={"direct_amplitude_maps": tmp_path},
                    plotter=DataPlotter(settings={"dpi": 32}),
                    already_preprocessed=True,
                    on_products=fail,
                )
            assert plt.fignum_exists(caller.number)
            assert not plt.fignum_exists(caller.number + 1)
        finally:
            plt.close(caller)
    assert len(seen) == 1 and seen[0].closed
    assert not any(cache.iterdir())
    assert not source._mmap.closed


@pytest.mark.parametrize(
    "limit, expected", [(1.75, 1.75), (None, 10), (12, 10)]
)
def test_standalone_config_reaches_filter_window_and_spectrum(
    tmp_path,
    monkeypatch,
    source_record,
    limit,
    expected,
):
    import visual_ispection_standard as script

    source, metadata = source_record
    handler = UltrasonicDataHandler(source, metadata)
    filter_calls = []
    spectrum_calls = []
    bandpass = UltrasonicDataHandler.bandpass
    spectrum = DataPlotter.filtered_amp_and_phase_spectrum_plot

    def record_filter(self, **kwargs):
        filter_calls.append(kwargs)
        return bandpass(self, **kwargs)

    def record_spectrum(self, **kwargs):
        spectrum_calls.append(kwargs)
        return spectrum(self, **kwargs)

    category = "direct_spectrum_examples"
    output = tmp_path / category
    manager = Mock()
    manager.make_infile_path_list.return_value = [Path("new_uw.tsv")]
    manager.make_images_folders.return_value = [output]
    monkeypatch.setattr(script, "DirectoryManager", Mock(return_value=manager))
    monkeypatch.setattr(
        UltrasonicDataHandler, "open", Mock(return_value=handler)
    )
    monkeypatch.setattr(UltrasonicDataHandler, "bandpass", record_filter)
    monkeypatch.setattr(
        DataPlotter, "filtered_amp_and_phase_spectrum_plot", record_spectrum
    )
    for name, value in {
        "image_types": (category,),
        "direct_window_overrides_us": {"ch:2": (1.0, 4.0)},
        "example_indices": [2],
        "freq_min": None,
        "freq_max": 2.1,
        "filter_order": 3,
        "spectrum_max_mhz": limit,
        "show_phase_spectrum": True,
        "show_filter_response": True,
        "cache_directory": tmp_path / "cache",
        "save_pdf": False,
        "dpi": 32,
    }.items():
        monkeypatch.setattr(script, name, value)

    with plt.rc_context():
        script.main()
    manager.make_images_folders.assert_called_once_with(
        script.machine_name, script.experiment_name, (category,)
    )
    assert filter_calls == [{"freqmin": None, "freqmax": 2.1, "order": 3}]
    (call,) = spectrum_calls
    assert call["freq_max"] == expected
    assert call["signal_freqs"][-1] <= expected
    assert call["phase_spectrum"] is not None and call["show_phase"]
    assert call["lowpass_filter"] is not None and call["show_filter"]
    assert [p.name for p in output.iterdir()] == [
        "new_uw_ch_2_direct_1-4us_wave_000002.png"
    ]
    assert not any((tmp_path / "cache").iterdir())
