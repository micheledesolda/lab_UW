"""Physics and data contracts of the S calibration comparison."""

import numpy as np

from lab_uw.data_io.ultrasonic import UltrasonicData
from lab_uw.validation.reference.physical_s import (
    _aperture,
    _fit,
    _paths,
    _reflection,
    _relative_spectra,
)
from lab_uw.validation.reference.s_calibration_data import prepare_s_repetitions


def test_filter_full_repetitions_before_extracting(monkeypatch):
    repeats = np.arange(18.0).reshape(3, 6)
    handler = UltrasonicData(
        repeats,
        {
            "time_ax_waveform": np.arange(6, dtype=float),
            "channel_name": "ch1",
        },
    )
    calls = []

    def filter_all(settings):
        calls.append(
            (
                settings.lower,
                settings.upper,
                settings.order,
                handler.waveform_data.shape,
            )
        )
        return handler

    monkeypatch.setattr(handler, "filtered", filter_all)
    monkeypatch.setattr(UltrasonicData, "read_tsv", lambda _: handler)
    time, filtered, selected, metadata = prepare_s_repetitions(
        None,
        1.0,
        4.0,
        upper_mhz=6.0,
    )
    assert calls == [(0.1, 6.0, 4, (3, 6))]
    assert selected == slice(1, 4)
    assert metadata["channel_name"] == "ch1"
    np.testing.assert_array_equal(filtered, repeats)
    np.testing.assert_array_equal(time, np.arange(6))


def test_disk_average_limit_and_quadrature():
    f = np.array([0., 1., 6.])
    point = _aperture(f, 5., .32, 0.)
    np.testing.assert_allclose(point, np.full(3, .2))
    a = _aperture(f, 5., .32, .35, order=32)
    b = _aperture(f, 5., .32, .35, order=64)
    np.testing.assert_allclose(a, b, rtol=2e-6)
    assert abs(b[-1]) < b[0].real
    assert abs(_aperture(f, 15., .32, .35)[-1]/b[-1]) < 1.


def test_fit_parameters_ignore_excluded_packets():
    time = np.arange(4800)*.025
    pulse = np.sin(np.linspace(0, np.pi, 41))**4
    start, transit, r = 624, 15.65, .55
    echoes, _, _ = _paths(time, pulse, start, 5., transit, .35, False)
    predicted = r**np.arange(4)@echoes
    first = np.flatnonzero((time > 45) & (time < 49))
    changed = predicted.copy()
    changed[time > 70.] *= -10.
    args = (time, pulse, start, 5., .35, False, True)
    a = _fit(*args, predicted, first, .32)
    b = _fit(*args, changed, first, .32)
    np.testing.assert_allclose(a[:2], (transit, r), atol=5e-7)
    assert a[:2] == b[:2]
    np.testing.assert_array_equal(a[2], b[2])
    assert _reflection(-echoes[1], echoes[1], first) == 0.
    assert _reflection(2*echoes[1], echoes[1], first) == 1.


def test_complex_ratio_cancels_common_instrument():
    spectra = np.array([[1+1j, 2-3j], [2+0j, -1+1j]])
    mask = np.array([[True, True], [True, False]])
    a = _relative_spectra(spectra, mask)
    b = _relative_spectra(spectra*np.array([3-2j, .5+4j]), mask)
    np.testing.assert_allclose(a, b)
    assert np.isnan(a[1, 1])
