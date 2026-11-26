"""Controlled replacement of DDS ordinal ramp samples."""

import json

import numpy as np
import pytest

from lab_uw.modeling.forward import propagate_receiver_trace
from lab_uw.validation.elastic import ramp_sampling as sampling
from lab_uw.validation.elastic.ramps import Material, Region


@pytest.mark.parametrize("positions", [[1.4], [1., 1.7], [1.2, 1.5, 1.8]])
@pytest.mark.parametrize("reverse", [False, True])
def test_physical_samples_follow_dds_membership(positions, reverse):
    left = Material(.3, 7.85)
    right = Material(.13, 2.5, .0001)
    if reverse:
        left, right = right, left
    regions = [
        Region("first", 1., left, left),
        Region("ramp", 1., left, right),
        Region("last", 1., right, right),
    ]
    partition = {
        name: {"nodes": len(x), "first_cm": x[0], "last_cm": x[-1]}
        for name, x in zip(("first", "ramp", "last"),
                           ([0.], positions, [2., 3.]))
    }
    x = np.array([0., *positions, 2., 3.])
    old = tuple(np.full_like(x, i) for i in (1., 2., 3.))
    snapshot = tuple(a.copy() for a in old)
    new, mask = sampling._sample_ramps(regions, x, old, partition)
    expected_mask = (x >= 1.) & (x < 2.)
    np.testing.assert_array_equal(mask, expected_mask)
    t = x[mask]-1.
    for j, (a, b, expected) in enumerate(zip(
        (left.speed_cm_us**2, left.density_g_cm3, left.damping_cm2_us),
        (right.speed_cm_us**2, right.density_g_cm3, right.damping_cm2_us),
        snapshot,
    )):
        np.testing.assert_array_equal(old[j], expected)
        np.testing.assert_array_equal(new[j][~mask], expected[~mask])
        assert not np.shares_memory(new[j], old[j])
        np.testing.assert_allclose(
            new[j][mask]**2 if j == 0 else new[j][mask],
            (1-t)*a+t*b, rtol=1e-14,
        )


def test_both_propagations_use_same_kernel_and_nonmaterial_inputs(monkeypatch):
    calls = []

    def observe(**kwargs):
        calls.append(kwargs)
        return propagate_receiver_trace(**kwargs)

    monkeypatch.setattr(sampling, "propagate_receiver_trace", observe)
    time = np.arange(1001)*.01
    x = np.arange(31)*.02
    source = np.zeros_like(x)
    receiver = np.zeros_like(x)
    source[0], receiver[-1] = 100., 1.
    inputs = {
        "num_x": x.size, "dx": .02, "num_t": time.size, "dt": .01,
        "simulation_time": time, "observed_time": time,
        "source_spatial_function": source,
        "source_time_function": np.exp(-((time-1.)/.2)**2),
        "receiver_spatial_function": receiver,
        "boundary_condition": "free", "boundary_impedance": None,
        "source_injection": "body_force", "receiver_quantity": "velocity",
        "store_wavefield": False,
    }
    physical = (.23+0*x, 2.7+0*x, .0001+0*x)
    ordinal = tuple(row.copy() for row in physical)
    ordinal[0][15] = .24
    array_inputs = [item for item in inputs.values()
                    if isinstance(item, np.ndarray)]
    snapshots = [item.copy() for item in (*array_inputs, *ordinal, *physical)]
    a = sampling._propagate(inputs, ordinal)
    b = sampling._propagate(inputs, physical)
    assert np.linalg.norm(a-b) > 0.
    for name, value in inputs.items():
        assert calls[0][name] is value is calls[1][name]
    for actual, before in zip((*array_inputs, *ordinal, *physical), snapshots):
        np.testing.assert_array_equal(actual, before)


def test_comparisons_and_archive_only_render(tmp_path, monkeypatch):
    def unexpected(**kwargs):
        pytest.fail("Regenerating figures called the forward")

    monkeypatch.setattr(sampling, "propagate_receiver_trace", unexpected)
    from lab_uw.validation.elastic.render import render_campaign

    time = np.arange(301)*.04
    indices = np.arange(40, 240)
    c = np.sin(2*np.pi*time)
    a = .8*np.sin(2*np.pi*(time-.08))
    b = .9*np.sin(2*np.pi*(time-.02))
    data = {"synthetic_time_us": time, "synthetic_A": a,
            "synthetic_B": b, "synthetic_C": c}
    metrics = sampling._save_window(
        data, "synthetic", time, indices, dict(A=a, B=b, C=c),
        dict(band_mhz=[.1, 6], relative_amplitude_floor=.05,
             tukey_fraction=.1),
    )
    assert metrics["A-B"]["waveform_relative_l2_norm"] == pytest.approx(
        np.linalg.norm((a-b)[indices])/np.linalg.norm(b[indices]),
    )
    assert metrics["A-B"]["lhs_to_rhs_rms_ratio"] == pytest.approx(8/9)
    np.testing.assert_allclose(
        data["synthetic_A-C_residual"],
        data["synthetic_B-C_residual"]+data["synthetic_A-B_residual"],
        atol=1e-15,
    )
    folder = tmp_path/"level-1"
    folder.mkdir()
    np.savez_compressed(folder/"traces.npz", **data)
    summary = {
        "kind": "ramp_sampling",
        "levels": [{"dt_us": .01, "dx_cm": .02,
                    "windows": {"synthetic": metrics}}],
    }
    (tmp_path/"summary.json").write_text(json.dumps(summary))
    render_campaign(tmp_path)
    assert (folder/"comparison.png").read_bytes().startswith(b"\x89PNG")
    assert (tmp_path/"ramp_sampling.png").is_file()


def test_unchanged_effective_surface_node_outside_nominal_partition():
    left = Material(.3, 7.85)
    right = Material(.13, 2.5, .0001)
    regions = [Region("ramp", 1., left, right),
               Region("last", 1., right, right)]
    x = np.array([0., .5, 1., 1.5, np.nextafter(2., np.inf)])
    partition = {
        "ramp": {"nodes": 2, "first_cm": 0., "last_cm": .5},
        "last": {"nodes": 2, "first_cm": 1., "last_cm": 1.5},
    }
    ordinal = (1.+x, 2.+x, 3.+x)
    physical, mask = sampling._sample_ramps(regions, x, ordinal, partition)
    np.testing.assert_array_equal(mask, [True, True, False, False, False])
    np.testing.assert_array_equal(
        [row[-1] for row in physical], [row[-1] for row in ordinal],
    )


def test_archive_digest_rejects_changed_input(tmp_path):
    archive = tmp_path/"traces.npz"
    archive.write_bytes(b"original")
    digest = sampling._fingerprint(archive)["sha256"]
    assert sampling._verified(archive, digest) == archive
    archive.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Digest mismatch"):
        sampling._verified(archive, digest)
