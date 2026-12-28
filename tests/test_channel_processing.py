"""Contracts for processing one recorded trace independently."""

import h5py
import numpy as np
import pytest

from lab_uw.data_io.ultrasonic import UltrasonicData
from lab_uw.processing.parameters import FilterConfig, RecordSelection


def test_filtering_a_trace_copy_preserves_acquisition_and_provenance():
    time = np.arange(256) * 0.02
    raw = np.stack((np.sin(time), np.cos(time)))
    channel = UltrasonicData(
        raw,
        {
            "sampling_rate": 0.02,
            "time_ax_waveform": time,
            "time_ax_acquisition": np.array([3.0, 4.0]),
            "number_of_waveforms": 2,
            "channel_name": "CH2",
        },
    )
    trace = channel.copy_trace(-1)
    assert not np.shares_memory(trace.waveform_data, raw)
    assert trace.metadata["number_of_waveforms"] == 1
    assert trace.metadata["channel_name"] == "CH2"
    np.testing.assert_array_equal(trace.metadata["time_ax_acquisition"], [4.0])

    trace = trace.filtered(FilterConfig(None, 6.0, 4))
    assert trace.metadata["filter_type"] == "lowpass"
    assert "filter_freqmin_mhz" not in trace.metadata
    assert "filter_type" not in channel.metadata
    np.testing.assert_array_equal(channel.waveform_data[-1], np.cos(time))
    np.testing.assert_array_equal(trace.metadata["time_ax_waveform"], time)


def test_hdf5_channel_fft_retains_axes_and_stored_products(tmp_path):
    path = tmp_path / "acquisition.h5"
    samples = np.arange(128, dtype=float)
    with h5py.File(path, "w") as store:
        dataset = store.create_dataset(
            "run/cycle_000000/active", data=np.stack((samples, samples**2))
        )
        dataset.attrs["fs"] = 20e6

    channel = UltrasonicData.open(path, channel=2)
    assert channel.metadata["channel_name"] == "CH2"
    assert channel.sampling_interval_us == 0.05
    np.testing.assert_array_equal(channel.metadata["time_ax_waveform"], samples * 0.05)
    np.testing.assert_array_equal(channel.waveform_data[0], samples**2)
    result = channel.compute_amplitude_phase_spectrum(nfft=256, remove_mean=True)
    assert result[0] is channel.frequencies
    assert result[1] is channel.amplitude_spectrum
    assert result[2] is channel.phase_spectrum
    assert result[0][1] == 20.0 / 256

    channel.waveform_data = channel.waveform_data[:, :64]
    assert channel.compute_amplitude_phase_spectrum()[1].shape == (1, 33)
    with pytest.raises(ValueError, match="time_ax_waveform"):
        channel.compute_amplitude_phase_spectrum(remove_mean=True)


@pytest.mark.parametrize("interval", [0.0, -0.02, np.nan, np.inf, -np.inf])
def test_channel_processing_rejects_invalid_sample_intervals(interval):
    channel = UltrasonicData(np.arange(64, dtype=float), {"sampling_rate": interval})
    with pytest.raises(ValueError, match="finite positive interval"):
        channel.compute_amplitude_phase_spectrum()
    with pytest.raises(ValueError, match="finite positive interval"):
        channel.compute_amplitude_phase_spectrum(nfft=128)
    with pytest.raises(ValueError, match="finite positive interval"):
        channel.filtered(FilterConfig(None, 5, 4))


def test_hdf5_concat_last_cycle_keeps_unaveraged_traces(tmp_path):
    path = tmp_path / "acquisition.h5"
    with h5py.File(path, "w") as store:
        for run, samples in (("run_a", 70), ("run_b", 80)):
            for index in (0, 1):
                cycle = store.create_group(f"{run}/cycle_{index:06d}")
                cycle.attrs["sample_rate_Hz"] = 20e6
                row = np.arange(samples) + index + samples
                cycle["passive"] = np.stack((np.zeros(samples), row))

    options = dict(
        dataset="passive", channel=2, cycles="last", count=1, group_mode="concat"
    )
    channel = UltrasonicData.open(path, **options)
    expected = np.arange(70) + np.array([[71], [81]])
    np.testing.assert_array_equal(channel.waveform_data, expected)
    np.testing.assert_array_equal(
        channel.metadata["time_ax_waveform"], np.arange(70) * 0.05
    )
    assert channel.metadata["groups_read"] == ["run_a", "run_b"]
    assert channel.metadata["dataset"] == "passive"
    assert channel.metadata["channel_name"] == "CH2"
    assert channel.metadata["number_of_waveforms"] == 2

    assert channel.metadata["source_cycle_ids"] == (
        "/run_a/cycle_000001",
        "/run_b/cycle_000001",
    )
    records = RecordSelection("s", tmp_path, 1, 4, (1,))
    with channel.select_waveforms(records) as view:
        assert view.metadata["number_of_waveforms"] == 1
        np.testing.assert_array_equal(view.record_ids, [1])

    differences = channel.consecutive_differences()
    np.testing.assert_array_equal(differences.waveform_data, np.full((1, 70), 10))
    assert "time_ax_acquisition" not in differences.metadata
    with h5py.File(path, "a") as store:
        store["run_b/cycle_000001/passive"].attrs["fs"] = 10e6
    with pytest.raises(RuntimeError, match="Sampling mismatch at /run_b"):
        UltrasonicData.open(path, **options)


@pytest.mark.parametrize("channel", [None, False, 0, -1, 1.0, 1.5, "1"])
def test_hdf5_rejects_invalid_channel_index(tmp_path, channel):
    with pytest.raises(ValueError, match="positive one-based integer"):
        UltrasonicData.open(tmp_path / "acquisition.h5", channel=channel)


@pytest.mark.parametrize(
    ("shape", "frequency", "error", "message"),
    [
        ((32,), 5e6, RuntimeError, "Bad dataset shape"),
        ((2, 1, 32), 5e6, RuntimeError, "Bad dataset shape"),
        ((2, 0), 5e6, RuntimeError, "no samples"),
        ((1, 32), 5e6, ValueError, "Channel 2 is unavailable"),
        ((2, 32), 0.0, ValueError, "finite positive sampling frequency"),
        ((2, 32), -5e6, ValueError, "finite positive sampling frequency"),
        ((2, 32), np.nan, ValueError, "finite positive sampling frequency"),
        ((2, 32), np.inf, ValueError, "finite positive sampling frequency"),
        ((2, 32), 10e6, RuntimeError, "Sampling mismatch"),
    ],
)
def test_hdf5_checks_every_selected_cycle(tmp_path, shape, frequency, error, message):
    path = tmp_path / "acquisition.h5"
    with h5py.File(path, "w") as store:
        store["run/cycle_000000/active"] = np.ones((2, 32))
        cycle = store.create_group("run/cycle_000001")
        cycle.attrs["sample_rate_Hz"] = 5e6
        cycle.create_dataset("active", shape=shape, dtype=float).attrs["fs"] = frequency

    first = UltrasonicData.open(path, channel=np.int64(2), cycles="first")
    np.testing.assert_array_equal(first.waveform_data, np.ones((1, 32)))
    assert first.sampling_interval_us == 0.2
    with pytest.raises(error, match=message) as rejected:
        UltrasonicData.open(path, channel=2)
    assert "/run/cycle_000001" in str(rejected.value)
