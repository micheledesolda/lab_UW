"""Scientific acceptance checks for the experimental data boundary."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import LogNorm

from lab_uw.configuration.inspection_controls import inspection_defaults, live_options
from lab_uw.data_io.experimental import ExperimentalData
from lab_uw.data_io.mechanical import MechanicalData
from lab_uw.data_io.project import acquisition_timing, inventory, resolve_timing
from lab_uw.data_io.ultrasonic import MultiChannelUltrasonicData, UltrasonicData
from lab_uw.processing.parameters import FilterConfig, RecordSelection
from lab_uw.processing.spectra import pair_values
from lab_uw.visualization.experimental import (
    display_indices,
    figure_output,
    inspection_figure,
    stress_series,
)


def channel(name, nominal):
    return UltrasonicData(
        np.ones((len(nominal), 32)),
        {
            "channel_name": name,
            "time_ax_acquisition": nominal,
            "acquisition_frequency": 0.1,
        },
    )


def test_affine_clock_and_multiplexed_emissions():
    nominal = np.arange(3) * 0.1
    ultrasonic = MultiChannelUltrasonicData(
        {name: channel(name, nominal) for name in ("P", "S")}
    )
    native = pd.DataFrame(
        {
            "time_s": [9.999, 10.0, 10.1, 10.101, 10.199, 10.299, 10.3, 10.4],
            "sync": [0, 5, 0, 0, 0, 0, 5, 0],
            "lt_ec_mm": [1, 1, 1, 2, 2, 2, 2, 2],
            "rgt_lt_mm": [3, 3, 3, 4, 4, 4, 4, 4],
        }
    )
    experiment = ExperimentalData(ultrasonic, MechanicalData(native, {}))
    settings = {
        "nominal_unit": "s",
        "offsets_s": {"P": 0, "S": 0.001},
        "tolerance_s": 0.003,
    }
    experiment.synchronize(settings)
    p, s = experiment.associations.values()
    np.testing.assert_allclose(s.uw_time_s - p.uw_time_s, 0.001)
    np.testing.assert_array_equal(p.nominal_time_s, nominal)
    assert p.loc[1, ["lt_ec_mm", "rgt_lt_mm"]].tolist() == [1, 3]
    assert s.loc[1, ["lt_ec_mm", "rgt_lt_mm"]].tolist() == [2, 4]
    assert experiment.diagnostics["trigger_rows"] == [1, 6]
    assert len(experiment.between(10.1005, 10.102)["P"]) == 0
    assert len(experiment.between(10.1005, 10.102)["S"]) == 1
    with pytest.raises(ValueError, match="offset"):
        experiment.synchronize(settings | {"offsets_s": {}})
    assert experiment.associations["P"] is p


def test_clock_stretch_and_reject_outside_or_unmatched():
    ultrasonic = channel("S", np.arange(3) * 0.1)
    mechanical = MechanicalData(
        pd.DataFrame({"time_s": [1.9, 2, 2.101, 2.24, 2.303], "sync": [0, 5, 0, 0, 5]}),
        {},
    )
    experiment = ExperimentalData(ultrasonic, mechanical)
    experiment.synchronize({"nominal_unit": "s", "tolerance_s": 0.003})
    rows = experiment.associations["S"]
    np.testing.assert_allclose(rows.uw_time_s, [2, 2.101, 2.202])
    assert np.isnan(rows.loc[2, "Index"])
    assert experiment.diagnostics["clock_scale"] == pytest.approx(1.01)
    experiment.synchronize(
        {
            "nominal_unit": "s",
            "tolerance_s": 0.2,
            "offsets_s": {"S": -0.001},
        }
    )
    assert np.isnan(experiment.associations["S"].loc[0, "Index"])
    with pytest.raises(ValueError, match="trigger pair"):
        experiment.synchronize({"tolerance_s": 0.1, "trigger_pair": 1})


def test_open_indexes_channels_and_reads_only_requested_records(tmp_path):
    header = (
        "Bscan Image from channel: {}\n"
        "amplitude\n[Time Scale] offset=0 scale=32 sample=32 sampling=1\n"
        "[Axis Scale] start=0 end=0.3 step=0.1\n"
    )
    path = tmp_path / "test.tsv"
    valid = (" ".join(str(value) for value in range(32)) + "\n") * 3
    path.write_text(header.format("P") + valid + header.format("S") + "unreadable\n")
    acquisition = UltrasonicData.open(path)
    (p,) = acquisition.select_channels({"p"})
    records = RecordSelection("s", tmp_path, 1, 4)
    with p.select_waveforms(replace(records, indices=(1, 2))) as raw:
        filtered = raw.filtered(FilterConfig(None, 0.2, 2))
        np.testing.assert_array_equal(filtered.record_ids, [1, 2])
        np.testing.assert_array_equal(raw.traces(np.array([2]))[0], np.arange(32))


def test_trace_4616_inclusive_clock_boundary():
    """The nearest sample at 50 ms must survive subtraction roundoff."""
    emission = 3727.3000000116185
    observed = 3727.2500000116183
    assert emission - observed > 0.05
    for time, accepted in [(observed, True), (np.nextafter(observed, -np.inf), False)]:
        mechanical = MechanicalData(
            pd.DataFrame(
                {
                    "time_s": [emission - 1.1, emission - 1, time, emission + 1],
                    "sync": [0, 5, 0, 5],
                }
            ),
            {},
        )
        experiment = ExperimentalData(channel("S", np.arange(20) * 0.1), mechanical)
        experiment.synchronize({"nominal_unit": "s", "tolerance_s": 0.05})
        rows = experiment.associations["S"]
        assert rows.uw_time_s[10] == emission
        assert bool(pd.notna(rows.Index[10])) is accepted
        assert experiment.diagnostics["tolerance_s"] == 0.05


def test_project_inventory_is_shallow_and_mechanics_optional(tmp_path):
    """Keep distinct acquisitions, ignoring hidden resource forks and stray files."""
    with pytest.raises(ValueError, match="DDS/uw_data.*calibrazione/uw_data"):
        inventory(tmp_path)
    for folder in (
        "data_tsv_files",
        "data_tsv_files/only_s",
        "data_tsv_files/only_p",
        "data_tsv_files_p",
        "data_tsv_files_s",
        "data_tsv_files/other",
    ):
        path = tmp_path / "calibrazione/uw_data" / folder
        path.mkdir(parents=True, exist_ok=True)
        for name in ("test.bscan.tsv", "._test.bscan.tsv", "test.tsv"):
            (path / name).touch()
    files, mechanical = inventory(tmp_path)
    assert len(files) == 5 and mechanical is None
    path = tmp_path / "DDS/mechanical_data" / f"{tmp_path.name}_data_rp"
    path.parent.mkdir(parents=True)
    path.touch()
    assert inventory(tmp_path) == (files, path)


def test_prf_does_not_supply_a_multiplexer_offset():
    document = {
        "project": "p",
        "synchronization": {"nominal_unit": "s"},
        "acquisitions": {
            "a": {"prf_hz": 10000},
            "b": {"prf_hz": 1000, "offsets_s": {"S": 0.001}},
        },
    }
    assert acquisition_timing(document, "p", "a") == {
        "nominal_unit": "s",
        "prf_hz": 10000,
    }
    assert acquisition_timing(document, "p", "b")["offsets_s"] == {"S": 0.001}
    assert acquisition_timing(document, "other", "b") is None


def test_display_resolution_keeps_endpoints():
    rows, samples = display_indices(60000, 2000, 640, 130)
    assert len(rows) == 640 and len(samples) == 130
    assert tuple(rows[[0, -1]]) == (0, 59999)
    assert tuple(samples[[0, -1]]) == (0, 1999)


def test_stress_display_keeps_slip_extrema_in_native_order():
    times = np.arange(1000, dtype=float)
    values = np.zeros(1000)
    values[[401, 402, 403]] = [-12, 9, 0]
    source = pd.DataFrame({"time_s": times, "shear_stress_MPa": values})
    native = source.copy()
    reduced = np.array(stress_series(source, [0, 999], 10))
    assert len(reduced) <= 22
    assert np.all(np.diff(reduced[:, 0]) > 0)
    np.testing.assert_array_equal(reduced[reduced[:, 1] != 0], [[401, -12], [402, 9]])
    np.testing.assert_array_equal(reduced[[0, -1], 0], [0, 999])
    pd.testing.assert_frame_equal(native, source)


def test_same_profile_for_project_and_scientific_inspection(tmp_path):
    root = tmp_path / "R0102s06_min_mus_layer_35"
    path = root / "DDS/uw_data/data_tsv_files/02_runin_PRF1k_range80ns.bscan.tsv"
    interactive = resolve_timing(path, {})
    scientific = resolve_timing(path, {"tolerance_s": 0.05}, index=4)
    assert scientific == interactive
    assert scientific["trigger_pair"] == 1
    assert scientific["tolerance_s"] == 0.005
    assert scientific["offsets_s"]["Ch:2"] == 0.001
    assert (
        resolve_timing(tmp_path / "other", {"trigger_pair": 2}, index=8)["trigger_pair"]
        == 2
    )


def test_live_processing_is_local_and_validated():
    document = inspection_defaults("DDS/run")
    original = live_options(document, "Ch:1", {})
    changed = live_options(
        document,
        "Ch:1",
        {"freq_max": 3, "window": [1, 2], "spectral_remove_mean": False},
    )
    assert changed.filter.upper == 3
    assert changed.direct_arrival.for_channel("Ch:1") == (1, 2)
    assert not changed.spectrum.remove_mean
    with pytest.raises(ValueError, match="freq_min"):
        live_options(document, "Ch:1", {"freq_min": 7, "freq_max": 3})
    assert original == live_options(document, "Ch:1", {})


def test_ordered_spectral_differences_are_distinct():
    bins = np.array([[1j, 3], [-1j, 1]])
    np.testing.assert_array_equal(pair_values(bins, "amplitude_changes"), [[0, -2]])
    np.testing.assert_array_equal(pair_values(bins, "change_spectra"), [[2, 2]])
    np.testing.assert_array_equal(
        pair_values(bins[::-1], "amplitude_changes"), [[0, 2]]
    )


def _figure_input(tmp_path):
    time = np.arange(128) * 0.05
    values = np.sin(2 * np.pi * time)
    source = UltrasonicData(
        np.array([values, values * 4]),
        dict(
            channel_name="Ch:1",
            sampling_rate=0.05,
            time_ax_waveform=time,
            time_ax_acquisition=np.array([32.0, 32.1]),
            synchronized=True,
        ),
    )
    config = live_options(inspection_defaults("DDS/x"), source.name, {"window": [1, 4]})
    return source, config, RecordSelection("s", tmp_path, 2, 2)


@pytest.mark.parametrize("view", ["full", "spectra"])
def test_shared_axes_keep_physical_scale_and_source(tmp_path, view):
    source, config, selection = _figure_input(tmp_path)
    original = source.waveform_data.copy()
    query = dict(view=view, source="DDS/test.tsv", controls="{}", width="720")
    with source.select_waveforms(selection) as raw:
        filtered = raw.filtered(config.filter)
        if view == "spectra":
            raw.compute_spectrum(config.spectrum)
            filtered.compute_spectrum(config.spectrum)
        for normalized in [False, True]:
            query["controls"] = json.dumps({"norm": normalized})
            fig = inspection_figure(raw, filtered, np.array([1, 0]), config, query)
            a, b = fig.axes[::2] if view == "spectra" else fig.axes
            assert a.get_shared_x_axes().joined(a, b)
            assert a.get_shared_y_axes().joined(a, b)
            assert a.get_ylim() == b.get_ylim()
            assert len(a.lines) == len(b.lines) == 2
            assert "Emission time: 32.100" in a.get_title()
            np.testing.assert_allclose(
                a.lines[1].get_ydata(),
                b.lines[1].get_ydata() * (1 if normalized else 4),
            )
            assert figure_output(fig, query, tmp_path)["format"] == "png"
    np.testing.assert_array_equal(original, source.waveform_data)


def test_native_spectral_map_and_distribution(tmp_path):
    source, config, selection = _figure_input(tmp_path)
    query = dict(view="specmap", source="DDS/test.tsv", controls="{}", width="720")
    with source.select_waveforms(selection) as raw:
        direct = raw.filtered(config.filter).window((1, 4))
        direct.compute_spectrum(config.spectrum)
        fig = inspection_figure(raw, direct, np.array([0]), config, query)
        image = fig.axes[0].images[0]
        assert image.cmap.name == "magma" and isinstance(image.norm, LogNorm)
        assert image.norm.vmax / image.norm.vmin == pytest.approx(1e4)
        assert fig.axes[0].get_xlabel() == "Emission time [s]"
        assert figure_output(fig, query, tmp_path)["data"]
        query["view"] = "dist"
        fig = inspection_figure(raw, direct, np.array([0]), config, query)
        assert len(fig.axes) == 5
        assert isinstance(fig.axes[1].collections[0].norm, LogNorm)
        assert not isinstance(fig.axes[2].collections[0].norm, LogNorm)
        assert figure_output(fig, query, tmp_path)["data"]
