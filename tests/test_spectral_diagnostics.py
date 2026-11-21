import unittest

import numpy as np

from lab_uw.processing.spectra import compare_spectral_shapes


class SpectralDiagnosticsTests(unittest.TestCase):
    def test_distance_is_zero_for_a_pure_amplitude_change(self):
        time = np.arange(0.0, 8.0, 0.01)
        waveform = (
            np.sin(2.0 * np.pi * 2.0 * time)
            + 0.35 * np.sin(2.0 * np.pi * 4.5 * time)
        ) * np.exp(-0.2 * time)
        result = compare_spectral_shapes(
            time,
            waveform,
            time,
            7.5 * waveform,
            frequency_min_mhz=0.5,
            frequency_max_mhz=8.0,
        )
        self.assertAlmostEqual(result.shape_distance, 0.0, places=12)

    def test_distance_detects_a_frequency_change(self):
        time = np.arange(0.0, 8.0, 0.01)
        first = np.sin(2.0 * np.pi * 2.0 * time)
        second = np.sin(2.0 * np.pi * 5.0 * time)
        result = compare_spectral_shapes(
            time,
            first,
            time,
            second,
            frequency_min_mhz=0.5,
            frequency_max_mhz=8.0,
        )
        self.assertGreater(result.shape_distance, 0.9)
        self.assertLessEqual(result.shape_distance, 1.0)


if __name__ == "__main__":
    unittest.main()


def test_direct_spectral_comparisons_share_one_recorded_transform(monkeypatch):
    from lab_uw.processing import spectra

    actual_transform = np.fft.rfft
    calls = []

    def record_transform(*args, **kwargs):
        calls.append(args[0])
        return actual_transform(*args, **kwargs)

    time = np.linspace(0.0, 4.0, 81)
    stf = np.sin(2 * np.pi * time)
    observed = 0.7 * np.sin(3 * np.pi * time)
    simulated = np.cos(2 * np.pi * time)
    band = dict(frequency_min_mhz=0.5, frequency_max_mhz=4.0)
    expected = [
        compare_spectral_shapes(time, stf, time, observed, **band),
        compare_spectral_shapes(time, observed, time, simulated, **band),
    ]
    monkeypatch.setattr(np.fft, "rfft", record_transform)
    comparisons = spectra.compare_arrival_spectra(
        time, stf, time, observed, simulated, **band
    )
    assert len(calls) == 3
    for actual, original in zip(comparisons, expected, strict=True):
        assert actual.shape_distance == original.shape_distance
        np.testing.assert_array_equal(
            actual.normalized_first_amplitude,
            original.normalized_first_amplitude,
        )
        np.testing.assert_array_equal(
            actual.normalized_second_amplitude,
            original.normalized_second_amplitude,
        )
