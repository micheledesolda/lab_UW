import unittest

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.patches import Rectangle

from lab_uw.visualization.models import ModelPlotter


class ModelPlottingTests(unittest.TestCase):
    @staticmethod
    def _geometry():
        x = np.linspace(0.0, 1.0, 101)
        dx = float(x[1] - x[0])
        boundaries = np.array([0, 22, 27, 32, 37, 63, 68, 73, 78, 101])
        keys = (
            "side_block_1",
            "groove_sb1",
            "gouge_1",
            "groove_cb1",
            "central_block",
            "groove_cb2",
            "gouge_2",
            "groove_sb2",
            "side_block_2",
        )
        idx_dict = {
            key: np.arange(boundaries[i], boundaries[i + 1], dtype=int)
            for i, key in enumerate(keys)
        }
        for key in ("pla_1", "pzt_1", "pzt_2", "pla_2"):
            idx_dict[key] = np.array([], dtype=int)
        return x, dx, idx_dict

    def test_damping_plot_has_physical_labels_and_compact_geometry(self):
        x, dx, idx_dict = self._geometry()
        damping = np.zeros_like(x)
        damping[idx_dict["gouge_1"]] = 0.0010
        damping[idx_dict["gouge_2"]] = 0.0015

        captured = {}
        plotter = ModelPlotter(settings={"fontsize_ticks": 8})

        def capture(*, fig, outfile_path=None, format=None):
            captured["figure"] = fig

        plotter.output_path_choice = capture
        plotter.plot_velocity_model(
            x=x,
            c=damping,
            idx_dict=idx_dict,
            dx=dx,
            pzt_layer_width=0.0,
            pla_layer_width=0.0,
            quantity="damping",
        )

        figure = captured["figure"]
        axis = figure.axes[0]
        self.assertEqual(axis.get_title(), "Kelvin–Voigt damping model")
        self.assertIn(r"\nu(x)", axis.get_ylabel())
        self.assertIn(r"cm$^2$/$\mu$s", axis.get_ylabel())
        text_labels = [text.get_text() for text in axis.texts]
        self.assertIn("Central block", text_labels)
        self.assertIn("Gouge layer 1", text_labels)
        self.assertIn("Gouge layer 2", text_labels)
        self.assertEqual(text_labels.count("Grooves"), 2)
        central_indices = idx_dict["central_block"]
        central_start = x[central_indices[0]] - 0.5 * dx
        central_end = x[central_indices[-1]] + 0.5 * dx
        groove_label_positions = [
            text.get_position()[0]
            for text in axis.texts
            if text.get_text() == "Grooves"
        ]
        self.assertTrue(all(
            central_start < position < central_end
            for position in groove_label_positions
        ))
        self.assertIn("Source", text_labels)
        self.assertIn("Receiver", text_labels)
        self.assertGreaterEqual(
            sum(isinstance(patch, Rectangle) for patch in axis.patches),
            2,
        )
        legend_labels = [text.get_text() for text in axis.get_legend().texts]
        self.assertEqual(legend_labels, [r"$\nu(x)$"])
        plt.close(figure)

    def test_velocity_plot_retains_velocity_units(self):
        x, dx, idx_dict = self._geometry()
        velocity = np.full_like(x, 0.57)
        captured = {}
        plotter = ModelPlotter(settings={"fontsize_ticks": 8})
        plotter.output_path_choice = (
            lambda *, fig, outfile_path=None, format=None:
            captured.setdefault("figure", fig)
        )
        plotter.plot_velocity_model(
            x=x,
            c=velocity,
            idx_dict=idx_dict,
            dx=dx,
            pzt_layer_width=0.0,
            pla_layer_width=0.0,
            quantity="velocity",
        )
        figure = captured["figure"]
        axis = figure.axes[0]
        self.assertEqual(axis.get_title(), "Velocity model")
        self.assertIn(r"c(x)", axis.get_ylabel())
        self.assertNotIn(r"cm$^2$", axis.get_ylabel())
        plt.close(figure)


if __name__ == "__main__":
    unittest.main()


def _saved_dds_result(mode, wave="_p"):
    x = np.array([0., .1, .3, .4])
    time = np.arange(12.) * .1
    observed = 3. * np.sin(2 * np.pi * time)
    synthetic = .65 * observed
    active = {
        "kelvin_voigt_fixed_density": ([0., .0003], [2.2]),
        "elastic": ([0.], [1.9, 2.2, 2.6]),
        "kelvin_voigt_variable_density": ([0., .0003], [1.9, 2.2]),
    }
    damping, density = active[mode]
    state = {
        "assembly_dict": {"wave_type": wave,
                          "block_names": {"side_block_1": "Legante A"}},
        "grid_spatial_axis": x,
        "idx_dict": {"side_block_1": [0, 1], "groove_sb1": [2],
                     "gouge_1": [3]},
        "velocity_array": np.array([.5, .5, .35, .25]),
        "damping_array": np.array([0., 0., 0., damping[-1]]),
        "density_array": np.array([7., 7., 4., 2.2]),
        "simulation_attributes": {"spectral_gamma": 1.,
                                  "synthetic_waveform": synthetic},
        "restart_runtime": {"simulation": {
            "observed_time": time, "observed_waveform": observed,
            "misfit_interval": np.arange(2, 10), "frequency_cutoff": 4.,
        }},
    }
    prefix = "elastic" if mode == "elastic" else "impedance"
    return {
        "rec_n": 42 if wave == "_p" else 91, "uw_acquisition_time_s": 11.,
        "selected_material_model": mode, "global_continuation_state": state,
        "global_best_misfit": 0., "global_spectral_gamma": 1.,
        "global_material_search": {
            "mode": mode,
            "axes": {"velocity_cm_us": [.2, .31, .5],
                     "damping_cm2_us": damping, "density_g_cm3": density},
        },
        "gouge_velocity_list": [.2, .31, .5, .31],
        "gouge_damping_list": [0., damping[-1], 0., damping[-1]],
        f"{prefix}_density_list_g_cm3": [
            density[0], density[0], density[-1], density[-1],
        ],
        "global_objective_list": [0., .6, 135., np.nan],
    }


@pytest.mark.parametrize("mode", [
    "kelvin_voigt_fixed_density", "elastic", "kelvin_voigt_variable_density",
])
def test_sampled_maps_keep_cells_holes_and_extremes(
    mode, tmp_path, monkeypatch,
):
    from lab_uw.visualization import material_maps as maps

    row = _saved_dds_result(mode)
    if mode == "kelvin_voigt_fixed_density":
        row["gouge_velocity_list"][-1] = .5  # distinct failed cell
    captured = []
    monkeypatch.setattr(maps, "_save_figure", lambda fig, *a, **k:
                        captured.append(fig))
    maps.plot_saved_objective(row, tmp_path / "map.png")
    panels = captured[0].axes[:-1]
    mesh = panels[0].collections[0]
    cells = mesh.get_array()
    assert cells[0, 0] == 0.
    hole = 2 if mode == "elastic" else 1
    assert np.ma.getmaskarray(cells)[0, hole]
    np.testing.assert_allclose(
        mesh.get_coordinates()[0, :, 0], [1450., 2550., 4050., 5950.],
    )
    assert any(panel.collections[0].norm(135.) ==
               len(maps.OBJECTIVE_LEVELS) - 1 for panel in panels)
    assert mesh.norm(0.) == -1
    assert captured[0].axes[-1]._colorbar.extend == "both"
    assert any(len(panel.collections) > 1 for panel in panels)
    if mode == "kelvin_voigt_variable_density":
        stars = [panel.collections[-1].get_offsets() for panel in panels]
        np.testing.assert_array_equal(stars, [[[2000., 0.]], [[5000., 0.]]])
        assert "1900" in panels[0].get_title()
        assert "2200" in panels[1].get_title()


def test_saved_pair_uses_native_values_and_graphic_only_peak_scaling(
    monkeypatch, tmp_path,
):
    import pickle

    from matplotlib.figure import Figure
    from lab_uw.visualization.inversion import plot_dds_comparisons
    from lab_uw.visualization.profiles import plot_dds_profiles

    p = _saved_dds_result("elastic")
    s = _saved_dds_result("elastic", "_s")
    frozen = pickle.dumps([p, s])
    captured = []
    monkeypatch.setattr(Figure, "savefig", lambda fig, *a, **k:
                        captured.append(fig))
    plot_dds_comparisons([p, s], tmp_path / "comparison.png")
    plot_dds_profiles([p, s], tmp_path / "profiles.png")
    temporal, spectral = captured[0].axes[:2]
    state = p["global_continuation_state"]
    runtime = state["restart_runtime"]["simulation"]
    np.testing.assert_array_equal(
        temporal.lines[0].get_ydata(), runtime["observed_waveform"],
    )
    np.testing.assert_array_equal(
        temporal.lines[1].get_ydata(),
        state["simulation_attributes"]["synthetic_waveform"],
    )
    assert temporal.patches[0].get_x() == pytest.approx(.15)
    assert temporal.patches[0].get_width() == pytest.approx(.8)
    assert all(np.max(line.get_ydata()) == 1. for line in spectral.lines)
    assert "D_f" not in spectral.get_title()
    for axis, field, factor in zip(
        captured[1].axes[:3],
        ("velocity_array", "damping_array", "density_array"),
        (1e4, 1e2, 1e3),
    ):
        np.testing.assert_array_equal(axis.lines[0].get_xdata(),
                                      state["grid_spatial_axis"] * 10)
        np.testing.assert_array_equal(axis.lines[0].get_ydata(),
                                      state[field] * factor)
    assert "zero" in captured[1].axes[1].get_title()
    assert pickle.dumps([p, s]) == frozen
    s["uw_acquisition_time_s"] += .01
    with pytest.raises(ValueError, match="Tempi di acquisizione"):
        plot_dds_comparisons([p, s], tmp_path / "bad.png")


def test_pickle_graphics_cli_never_imports_forward_or_solver(tmp_path):
    import os
    import pickle
    from pathlib import Path
    import subprocess
    import sys

    path = tmp_path / "dds.pkl"
    path.write_bytes(pickle.dumps(_saved_dds_result("elastic")))
    script = """
import importlib.abc
import sys

class Forbidden(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in {"local_optimization_FWI_velocity_1D",
                        "lab_uw.modeling.modeler", "lab_uw.modeling.forward",
                        "lab_uw.inversion.medium_properties"}:
            raise AssertionError(fullname)

sys.meta_path.insert(0, Forbidden())
from lab_uw.visualization.material_maps import main
main(sys.argv[1:])
"""
    out = tmp_path / "rendered"
    subprocess.run(
        [sys.executable, "-c", script, str(path), "--output", str(out)],
        check=True, cwd=tmp_path,
        env=dict(os.environ, MPLBACKEND="Agg",
                 PYTHONPATH=str(Path(__file__).resolve().parents[1])),
    )
    for name in ("objective", "profiles", "waveforms_and_spectra"):
        assert (out / "global" / f"{name}.png").stat().st_size > 1000


@pytest.mark.parametrize(("s_time", "tolerance", "error"), [
    (11.1, 0., "Tempi di acquisizione"),
    (11., 0., None),
    (11.1, .11, None),
    (11.1, .09, "Tempi di acquisizione"),
    (None, 1., "non verificabile"),
])
def test_pickle_cli_checks_uw_time_from_selection(
    s_time, tolerance, error, tmp_path, capsys,
):
    import pickle

    import pandas as pd

    from lab_uw.data_io.adaptive_results import _record_fields
    from lab_uw.execution.selection import (
        build_time_paired_waveform_mech_table,
        update_assembly_dict_with_mech_data,
    )
    from lab_uw.visualization.material_maps import main

    for wave, uw_time in (("_p", 11.), ("_s", s_time)):
        row = _saved_dds_result("elastic", wave)
        mechanics = pd.DataFrame({
            "time_s": [11., 12.], "records_na": [row["rec_n"], 99],
            "rgt_lt_mm": [.5, .5], "ec_disp_mm": [0., 0.],
            "normal_stress_MPa": [4., 4.], "shear_stress_MPa": [3., 3.],
        })
        metadata = {} if uw_time is None else {
            "time_ax_acquisition": [uw_time - 11.],
        }
        paired, = build_time_paired_waveform_mech_table(
            np.ones((1, 12)), metadata, mechanics,
        ).itertuples(index=False)
        assembly = dict(side1_params={"z_pzt2grove": 1.},
                        side2_params={"z_pzt2grove": 1.},
                        central_params={"z": 1.})
        update_assembly_dict_with_mech_data(assembly, paired)
        row.update(_record_fields(row["rec_n"], assembly))
        assert row["mechanical_sample_time_s"] == 11.
        assert row["uw_acquisition_time_s"] == uw_time
        (tmp_path / f"{wave}.pkl").write_bytes(pickle.dumps(row))

    args = [
        str(tmp_path / "_p.pkl"), "--record", "42",
        "--paired-input", str(tmp_path / "_s.pkl"), "--paired-record", "91",
        "--pair-time-tolerance-s", str(tolerance), "--products", "comparisons",
        "--output", str(tmp_path),
    ]
    if error:
        with pytest.raises(SystemExit) as result:
            main(args)
        assert result.value.code == 2
        assert error in capsys.readouterr().err
        assert not list(tmp_path.rglob("*.png"))
    else:
        assert main(args) is None
        assert (tmp_path / "global" / "waveforms_and_spectra.png").is_file()


@pytest.mark.parametrize(("products", "history", "expected_files"), [
    (["convergence"], None, []),
    (["convergence", "profiles"], [], ["profiles.png"]),
    (["convergence"], [
        {"iteration": 0, "best_misfit": .5, "trial_misfit": .5,
         "accepted": True},
        {"iteration": 1, "best_misfit": .4, "trial_misfit": .4,
         "accepted": True},
    ], ["convergence.png"]),
])
def test_local_convergence_cli(products, history, expected_files, tmp_path):
    import os
    import pickle
    import subprocess
    import sys

    row = _saved_dds_result("elastic")
    row["misfit"] = row.pop("global_best_misfit")
    row["local_continuation_state"] = row.pop("global_continuation_state")
    if history is not None:
        row["local_iteration_history"] = history
    source = tmp_path / "local.pkl"
    frozen = pickle.dumps(row)
    source.write_bytes(frozen)
    out = tmp_path / "figures"
    result = subprocess.run(
        [sys.executable, "-m", "lab_uw.visualization.material_maps",
         str(source), "--phase", "local", "--output", str(out),
         "--products", *products],
        env=dict(os.environ, MPLBACKEND="Agg"), capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    warned = "prodotto indisponibile (cronologia locale" in result.stdout
    assert warned == (not history)
    assert sorted(p.name for p in out.rglob("*.png")) == expected_files
    assert source.read_bytes() == frozen


@pytest.mark.parametrize(("scores", "value", "marked"), [
    ([.5, .5], .5, False),
    ([.5, .4], .4, True),
    ([np.nan, .4], .4, True),
    ([np.nan, np.inf], np.nan, False),
])
def test_sampled_maps_report_discordant_duplicates(
    scores, value, marked, tmp_path, monkeypatch,
):
    from lab_uw.visualization import material_maps as maps

    contract = {
        "mode": "elastic",
        "axes": {"velocity_cm_us": [.2, .2], "density_g_cm3": [2., 2.]},
    }
    sections = maps.sampled_sections(contract, [.2, .2], [0., 0.],
                                     [2., 2.], scores)
    section, = sections
    np.testing.assert_array_equal(section["values"], [[value]])
    assert section["evaluations"] == 2
    assert np.count_nonzero(section["present"]) == 1
    assert bool(section["discordant"][0, 0]) == marked

    figures = []
    monkeypatch.setattr(maps, "_save_figure", lambda fig, *a, **k:
                        figures.append(fig))
    maps.plot_sampled_sections(sections, "elastic", tmp_path / "map.png")
    fig, = figures
    assert "Evaluations 2 · unique coordinates 1" in fig.axes[0].get_title()
    assert ("conflicting samples" in fig._supxlabel.get_text()) == marked
