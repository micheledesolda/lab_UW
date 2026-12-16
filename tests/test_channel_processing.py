"""Contracts for processing one recorded trace independently."""

import h5py
import numpy as np
import pytest

from lab_uw.data_io.ultrasonic import UltrasonicDataHandler


def test_filtering_a_trace_copy_preserves_acquisition_and_provenance():
    time = np.arange(256) * 0.02
    raw = np.stack((np.sin(time), np.cos(time)))
    channel = UltrasonicDataHandler(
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

    assert trace.bandpass(0.1, 6.0) is trace
    trace.bandpass(freqmax=6.0)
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

    channel = UltrasonicDataHandler.open(path, channel=2, average=False)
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
    channel = UltrasonicDataHandler(
        np.arange(64, dtype=float), {"sampling_rate": interval}
    )
    with pytest.raises(ValueError, match="finite positive interval"):
        channel.compute_amplitude_phase_spectrum()
    with pytest.raises(ValueError, match="finite positive interval"):
        channel.compute_amplitude_phase_spectrum(nfft=128)
    with pytest.raises(ValueError, match="finite positive interval"):
        channel.bandpass(freqmax=5)


def test_hdf5_concat_last_cycle_preserves_channel_truncation_and_average(tmp_path):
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
    channel = UltrasonicDataHandler.open(path, average=False, **options)
    expected = np.arange(70) + np.array([[71], [81]])
    np.testing.assert_array_equal(channel.waveform_data, expected)
    np.testing.assert_array_equal(
        channel.metadata["time_ax_waveform"], np.arange(70) * 0.05
    )
    assert channel.metadata["groups_read"] == ["run_a", "run_b"]
    assert channel.metadata["dataset"] == "passive"
    assert channel.metadata["channel_name"] == "CH2"
    assert channel.metadata["number_of_waveforms"] == 2

    averaged = UltrasonicDataHandler.open(path, average=True, **options)
    np.testing.assert_array_equal(
        averaged.waveform_data, expected.mean(axis=0, keepdims=True)
    )
    with h5py.File(path, "a") as store:
        store["run_b/cycle_000001/passive"].attrs["fs"] = 10e6
    with pytest.raises(RuntimeError, match="Sampling mismatch at /run_b"):
        UltrasonicDataHandler.open(path, **options)


@pytest.mark.parametrize("channel", [None, False, 0, -1, 1.0, 1.5, "1"])
def test_hdf5_rejects_invalid_channel_index(tmp_path, channel):
    with pytest.raises(ValueError, match="positive one-based integer"):
        UltrasonicDataHandler.open(tmp_path / "acquisition.h5", channel=channel)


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

    first = UltrasonicDataHandler.open(path, channel=np.int64(2), cycles="first")
    np.testing.assert_array_equal(first.waveform_data, np.ones((1, 32)))
    assert first.sampling_interval_us == 0.2
    for average in (False, True):
        with pytest.raises(error, match=message) as rejected:
            UltrasonicDataHandler.open(path, channel=2, average=average)
        assert "/run/cycle_000001" in str(rejected.value)
