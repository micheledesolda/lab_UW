"""Contracts shared by the two standalone reference scripts and DDS."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import identify_effective_source_wavelet as wavelet
import source_receiver_simulation_parameters_patched_v3 as scan
from lab_uw.inversion.objective import (
    compute_log_spectral_amplitude_misfit, fit_spectral_amplitude_scale,
)
from lab_uw.validation.reference.objective import (
    fit_amplitude_scale, packet_indices,
)


def test_packet_boundaries_are_half_open_and_overlaps_are_merged():
    time = np.arange(8.)
    np.testing.assert_array_equal(
        packet_indices(time, start_us=1., span_us=3.), [1, 2, 3],
    )
    np.testing.assert_array_equal(
        scan.build_multiwindow_misfit_interval(time, [-1., 1., 6.], 3.),
        [0, 1, 2, 3, 6, 7],
    )
    peaks = wavelet.extract_packet_amplitudes_from_arrivals(
        time, np.arange(8.) ** 2, [1., 6.], .5, window_span=1.,
    )
    np.testing.assert_array_equal(peaks.amplitudes_signed, [1., 36.])
    assert not packet_indices(time, start_us=5., span_us=-1.).size


def test_spectrum_preserves_band_and_short_interval_policy():
    time = np.arange(8.) * .5
    observed = np.array([1., 2., 1., -2., 0., 1., 3., -1.])
    synthetic = .5 * observed
    indices = np.array([0, 1, 4, 5])
    opts = dict(fmin=.1, fmax=.5)
    scale, freq, a, b = fit_spectral_amplitude_scale(
        observed, synthetic, time, indices, **opts,
    )
    dt = np.mean(np.diff(time[indices]))
    all_freq = np.fft.rfftfreq(indices.size, dt)
    mask = (all_freq >= .1) & (all_freq <= .5)
    np.testing.assert_array_equal(freq, all_freq[mask])
    expected_amplitude = np.abs(np.fft.rfft(observed[indices]))[mask]
    np.testing.assert_array_equal(a, expected_amplitude)
    assert scale == pytest.approx(2.)
    expected = np.sum((np.log(a + 1e-12) - np.log(b + 1e-12))**2)
    assert compute_log_spectral_amplitude_misfit(
        observed, synthetic, time, indices, **opts,
    ) == expected

    with pytest.raises(ValueError, match="too short"):
        compute_log_spectral_amplitude_misfit(
            observed, synthetic, time, slice(0, 1),
        )
    result = scan.compute_reference_objective(
        observed, synthetic, time, slice(0, 1), beta_spec=1.,
    )
    assert result[2] == 0.
    with pytest.raises(IndexError):
        scan.compute_reference_objective(
            observed, synthetic, time[:3], indices, beta_spec=1.,
        )


def test_packet_weighting_and_signed_scale_are_distinct_from_direct_fit():
    observed = np.array([1., 1., 0., 10., 10.])
    synthetic = np.array([-2., -2., 0., -10., -10.])
    indices = [4, 1, 0, 3, 4]
    result = scan.compute_reference_objective(
        observed, synthetic, np.arange(5.), indices,
    )
    total, time_term, spectrum, scale, scaled = result
    assert scale == pytest.approx(-3 / 5)
    assert time_term == pytest.approx(.3)
    assert total == time_term and spectrum == 0.
    np.testing.assert_array_equal(scaled, synthetic * scale)
    assert scan.fit_trace_scale_equal_packet_weight(
        observed, synthetic, indices, skip_first_segment=True,
    ) == pytest.approx(-1.)
    assert fit_amplitude_scale(observed, synthetic, np.arange(2)) == 0.
    assert fit_amplitude_scale(
        observed, synthetic, np.arange(2), allow_polarity_flip=True,
    ) == -.5


def test_decay_exports_same_values_used_in_fit(tmp_path):
    order = np.arange(4)
    amplitudes = 2. * .5**order
    fitted, stats = wavelet.fit_geometric_decay(order, amplitudes)
    np.testing.assert_allclose(fitted, [2., .5])
    assert stats["r2"] == pytest.approx(1.)
    pair, no_stats = wavelet.fit_geometric_decay(order[:2], amplitudes[:2])
    np.testing.assert_allclose(pair, fitted)
    assert no_stats is None
    path = tmp_path / "decay.json"
    wavelet.save_reference_calibration(path, {"geometric": stats})
    payload = json.loads(path.read_text())["geometric"]
    assert payload["A0"] == fitted[0] and payload["g"] == fitted[1]


def test_import_leaves_start_method_backend_and_files_alone(tmp_path):
    root = str(Path(scan.__file__).parent)
    code = """
import multiprocessing as mp
import os
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
if 'fork' in mp.get_all_start_methods():
    mp.set_start_method('fork')
before = mp.get_start_method(allow_none=True)
os.environ['MPLBACKEND'] = 'Agg'
keys = ('MPLBACKEND', 'NUMBA_THREADING_LAYER')
env = {key: os.environ.get(key) for key in keys}
import source_receiver_simulation_parameters_patched_v3
import identify_effective_source_wavelet
import matplotlib
assert mp.get_start_method(allow_none=True) == before
assert all(os.environ.get(key) == value for key, value in env.items())
assert matplotlib.get_backend().lower() == 'agg'
assert not list(Path.cwd().iterdir())
"""
    subprocess.run([sys.executable, "-c", code, root], cwd=tmp_path,
                   check=True)
