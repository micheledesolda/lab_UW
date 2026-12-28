"""Checks for the historical packet and calibration replay."""

import numpy as np
import pytest

from lab_uw.data_io.ultrasonic import UltrasonicData
from lab_uw.validation.reference.replay_s import (
    _face_force,
    _fit_direct,
    _free_bar,
    _prepare,
)


def test_extract_filter_then_average_with_half_open_end(monkeypatch):
    waves = np.array([[0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 3.0, 4.0, 5.0, 6.0]])
    handler = UltrasonicData(
        waves,
        {
            "time_ax_waveform": np.arange(5) * 0.01,
            "channel_name": "ch1",
            "sampling_rate": 0.01,
        },
    )
    observed_filter = []

    def bandpass(settings):
        observed_filter.append(
            (
                settings.lower,
                settings.upper,
                settings.order,
                handler.waveform_data.shape,
            )
        )
        return handler

    monkeypatch.setattr(UltrasonicData, "read_tsv", lambda _: handler)
    monkeypatch.setattr(handler, "filtered", bandpass)
    observed, packet, time, report = _prepare(
        None,
        np.array([2.0, 3.0], dtype=np.float32),
        0.01,
        0.03,
        12.0,
    )
    assert observed_filter == [(0.1, 12.0, 4, (2, 5))]
    np.testing.assert_array_equal(observed, [0.0, 2.0, 3.0, 4.0, 5.0])
    np.testing.assert_array_equal(packet, [2.0, 3.0])
    np.testing.assert_array_equal(time, [0.01, 0.02])
    assert report["indices_half_open"] == [1, 3]
    assert report["identical_after_float32"]


@pytest.mark.parametrize("dx", [0.01, 0.02])
def test_face_volume_normalization_and_gain_once(dx):
    stf = np.array([0.0, 1.0, 0.5, 0.0])
    rho, c, gain = 7.85, 0.25, 2.6
    force = _face_force(stf, rho, dx, 1 / dx, gain)
    np.testing.assert_allclose(force, rho / 2 * gain * stf)
    t = np.arange(41, dtype=float)
    receiver = _free_bar(t, t[:4], force, 5.0, c, rho)
    np.testing.assert_allclose(receiver[20:24], gain / c * stf)
    np.testing.assert_array_equal(receiver[:20], 0.0)


def test_scale_is_frozen_on_excluded_packets():
    predicted = np.array([1.0, 2.0, 3.0, 4.0])
    with_holdout_a = np.array([2.0, 4.0, 30.0, 40.0])
    with_holdout_b = np.array([2.0, 4.0, -30.0, -40.0])
    for observed in (with_holdout_a, with_holdout_b):
        scale, replay = _fit_direct(observed, predicted, np.arange(2))
        assert scale == 2.0
        np.testing.assert_array_equal(replay, 2 * predicted)
