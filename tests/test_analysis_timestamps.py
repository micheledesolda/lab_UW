"""Temporal contracts for saved results sharing a mechanical sample."""

import pickle

import numpy as np
import pytest
from scipy.signal import find_peaks
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from lab_uw.analysis.__main__ import main
from lab_uw.analysis import mechanics


@pytest.fixture
def repeated_mechanical_time(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    path = tmp_path / "saved_P.pkl"
    times = 11000. + np.arange(72, dtype=float)
    times[2] = times[1]
    stress = 5. + np.cos(np.arange(len(times)) * np.pi / 16.)
    stress[2] = stress[1]
    stress[4] = 10.
    rng = np.random.default_rng(42)
    state = rng.uniform(.01, .1, (len(times), 12))
    with path.open("wb") as stream:
        for i, (time, tau, features) in enumerate(zip(times, stress, state)):
            observed = np.arange(4.) + i
            row = dict(
                rec_n=i, idx_wave=i, acquisition_time_s=time,
                shear_stress_MPa=tau, forward_evaluated=i != 2,
                observed_time=np.arange(4.), observed_waveform=observed,
                synthetic_waveform=.8 * observed,
            )
            for g, j in ((1, 0), (2, 6)):
                row.update({
                    f"gouge_{g}_eta": [0., .5, 1.],
                    f"gouge_{g}_velocity": features[j:j+3],
                    f"gouge_{g}_damping": features[j+3:j+6],
                    f"gouge_{g}_thickness_cm": .2,
                })
            pickle.dump(row, stream)
    return path, times, stress, state


@pytest.mark.parametrize("display", ["hold", "samples"])
def test_waveform_products_with_repeated_mechanical_time(
    repeated_mechanical_time, tmp_path, display,
):
    path, times, stress, _ = repeated_mechanical_time
    output = tmp_path / display
    assert main([
        "waveforms", "--results", str(path), "--output", str(output),
        "--full-window", "--display", display, "--dpi", "30",
    ]) == 0
    selected = np.delete(np.arange(len(times)), 2)
    with np.load(output / "tracce_per_confronto.npz") as result:
        np.testing.assert_array_equal(result["rec_n"], selected)
        np.testing.assert_array_equal(result["acquisition_time_s"], times[selected])
        np.testing.assert_array_equal(result["mechanical_time_s"], times)
        np.testing.assert_array_equal(result["shear_stress_MPa"], stress)
        np.testing.assert_array_equal(
            result["observed"], selected[:, None] + np.arange(4.),
        )
        np.testing.assert_array_equal(result["synthetic"], .8 * result["observed"])
    assert (output / "scarti_finestra.csv").is_file()
    assert len(list(output.glob("*.png"))) == 4


def test_pca_keeps_distinct_profiles_at_the_same_mechanical_time(
    repeated_mechanical_time, tmp_path,
):
    path, times, stress, state = repeated_mechanical_time
    output = tmp_path / "pca"
    main(["pca", str(path), "--output", str(output), "--dpi", "30"])
    # The original script uses every row and computes cycle separation
    # from the median interval of the original sequence.
    standardized = StandardScaler().fit_transform(state)
    scores = PCA(n_components=3).fit_transform(standardized)
    peak = np.argmax(stress)
    post = np.arange(peak + 1, len(stress))
    distance = max(20, int(20. / np.median(np.diff(times))))
    minima = post[find_peaks(-stress[post], distance=distance, prominence=.05)[0]]
    maxima = post[find_peaks(stress[post], distance=distance, prominence=.05)[0]]
    with np.load(next(output.glob("pca_state_*.npz"))) as result:
        np.testing.assert_array_equal(result["time_s"], times)
        np.testing.assert_array_equal(result["standardized"], standardized)
        np.testing.assert_array_equal(result["scores"], scores)
        np.testing.assert_array_equal(result["minima"], minima)
        np.testing.assert_array_equal(result["maxima"], maxima[maxima > minima[0]])
        assert result["peak"] == peak
        assert result["onset"] == minima[0]
    assert len(list(output.glob("*.png"))) == 3


def test_mechanics_rejects_repeated_times_before_differentiation(
    repeated_mechanical_time, tmp_path, monkeypatch,
):
    path, _, _, _ = repeated_mechanical_time

    def unexpected_derivative(*args, **kwargs):
        pytest.fail("Mechanics started computing operators before validating time")

    monkeypatch.setattr(mechanics, "compute_J_for_one_gouge", unexpected_derivative)
    output = tmp_path / "mechanics"
    with pytest.raises(ValueError, match="strictly increasing"):
        mechanics.analyze(path, output)
    assert not output.exists()
