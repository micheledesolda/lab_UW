"""Compare synthetic validation with explicit production DDS inputs."""

import csv
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
import pytest

from lab_uw.inversion.local_setup import prepare_local_material
from lab_uw.inversion.objective import relative_waveform_objective
from lab_uw.modeling.forward import propagate_receiver_trace
from lab_uw.validation.synthetic.cli import load_configuration, run_validation
from lab_uw.validation.synthetic.models import ArraySTF
from lab_uw.workflows.dds import run_dds_forward


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs" / "synthetic_validation"


def _assembly(wave_type, velocities, damping):
    speed = 0.57 if wave_type == "_p" else 0.34
    block = {
        f"velocity{wave_type}": speed,
        "density_g_cm3": 7.8,
        "h_grooves": 0.025,
    }
    side = {**block, "pzt_layer_width": 0.0, "pla_layer_width": 0.0}
    return {
        "side1_params": side.copy(),
        "side2_params": side.copy(),
        "central_params": block,
        "wave_type": wave_type,
        "sample_dimensions": [0.5, 0.05, 0.8, 0.05, 0.5],
        "gouge_thickness_1": 0.05,
        "gouge_thickness_2": 0.05,
        "gouge_velocity_1": velocities[0],
        "gouge_velocity_2": velocities[1],
        "gouge_damping_1": damping[0],
        "gouge_damping_2": damping[1],
        "gouge_density_1": 2.4,
        "gouge_density_2": 2.4,
        "density_model_enabled": True,
        "embedding_mode": "effective_surface",
    }


def _receiver_only(sim):
    grid = sim.grid_handler
    timing = sim.sim_time_handler
    model = sim.velocity_model_handler
    trace, _ = propagate_receiver_trace(
        num_x=grid.total_grid_points, dx=grid.dx,
        num_t=timing.num_t, dt=timing.dt,
        simulation_time=timing.simulation_time,
        observed_time=sim.observed_time,
        source_spatial_function=sim.source_handler.spatial_function,
        source_time_function=sim.source_handler.time_function,
        receiver_spatial_function=sim.receiver_handler.spatial_function,
        velocity_model=model.velocity_array,
        damping_model=model.damping_array,
        density_model=model.density_array,
        boundary_condition="free", boundary_impedance=None,
        source_injection="body_force", receiver_quantity="velocity",
        store_wavefield=False,
    )
    return trace


def _check_state(prefix, saved, reported, sim):
    state = reported["models"][prefix]
    grid = sim.grid_handler
    timing = sim.sim_time_handler
    model = sim.velocity_model_handler
    assert state["dx_cm"] == grid.dx
    assert state["dt_us"] == timing.dt
    assert state["requested_ppw"] == 8
    assert state["trace_scale"] == sim.trace_scale == 1.7
    arrays = {
        "x_cm": grid.spatial_axis,
        "simulation_time_us": timing.simulation_time,
        "velocity_cm_us": model.velocity_array,
        "damping_cm2_us": model.damping_array,
        "density_g_cm3": model.density_array,
        "source_spatial": sim.source_handler.spatial_function,
        "source_time": sim.source_handler.time_function,
        "receiver_spatial": sim.receiver_handler.spatial_function,
        "waveform": sim.synthetic_waveform,
    }
    for name, values in arrays.items():
        np.testing.assert_array_equal(saved[f"{prefix}_{name}"], values)
    for region, indices in model.idx_dict.items():
        np.testing.assert_array_equal(state["regions"][region], indices)
    if prefix != "truth":
        assert state["objective_components"] == sim.objective_components


def test_validator_import_is_independent_of_dds_driver():
    subprocess.run(
        [sys.executable, "-c",
         "import sys; import matplotlib.pyplot as plt; "
         "rc = dict(plt.rcParams); "
         "from lab_uw.validation.synthetic.cli import run_validation; "
         "assert 'local_optimization_FWI_velocity_1D' not in sys.modules; "
         "assert dict(plt.rcParams) == rc"],
        cwd=ROOT, check=True,
    )


@pytest.mark.parametrize("case,wave_type,gamma", [
    ("preflight_p_l2", "_p", 0.0),
    ("preflight_p_hellinger", "_p", 1.0),
    ("preflight_s_l2", "_s", 0.0),
])
def test_preflight_matches_explicit_dds_pipeline(
    tmp_path, monkeypatch, case, wave_type, gamma,
):
    driver = "local_optimization_FWI_velocity_1D"
    monkeypatch.setitem(sys.modules, driver, None)
    cfg, base = load_configuration(CONFIGS / f"{case}.json")

    def unexpected_plotter(*args, **kwargs):
        pytest.fail("Plotter constructed during a numerical run")

    with monkeypatch.context() as patch:
        patch.setattr("lab_uw.modeling.modeler.Plotter", unexpected_plotter)
        patch.setattr("lab_uw.validation.synthetic.cli.InversionPlotter",
                      unexpected_plotter)
        rc = dict(plt.rcParams)
        run_validation(
            cfg, base_directory=base, output_directory=tmp_path, plot=False,
        )
        assert dict(plt.rcParams) == rc
    report = json.loads((tmp_path / "validation_summary.json").read_text())
    resolved = report["resolved_configuration"]
    assert resolved["input"] == cfg
    assert report["passed"]
    assert not list(tmp_path.glob("*.png"))

    time = np.arange(0.0, 9.0 + .0125, .025)
    source_time = np.arange(0.0, 1.5 + .0025, .005)
    source = np.sin(2 * np.pi * 1.5 * source_time)
    source *= np.exp(-2.5 * source_time)
    source /= np.max(np.abs(source))
    stf = ArraySTF(source, {
        "time_ax_waveform": source_time,
        "number_of_samples": source_time.size,
        "number_of_waveforms": 1,
    })
    intervals = (
        ((3., 5.5), (3.25, 5.25), (2.75, 5.75)) if wave_type == "_p"
        else ((5., 7.75), (5.25, 7.5), (4.75, 8.))
    )
    windows = {
        name: np.flatnonzero((time >= start) & (time <= end))
        for name, (start, end) in zip(
            ("global", "local", "diagnostic"), intervals,
        )
    }
    params = {
        "frequency_cutoff": 2.5,
        "absorbing": False,
        "embedding_mode": "effective_surface",
        "boundary_condition": "free",
        "source_injection": "body_force",
        "receiver_quantity": "velocity",
        "source_receiver_config": {
            "interpolation_radius_cells": 4,
            "source_extension_cm": 0.,
            "receiver_extension_cm": 0.,
            "source_normalization": "integral",
            "receiver_normalization": "sum",
            "spatial_boundary_mode": "truncate",
        },
    }

    def forward(assembly, data, interval):
        return run_dds_forward(
            assembly, data, time, stf, interval, params,
            velocity_limits=(.12, .72), maximum_damping=.002,
            points_per_wavelength=8, normalize_waveform=False,
            enable_plotting=False, plot_output_path=None,
            fixed_trace_scale=1.7, spectral_gamma=gamma,
            objective_taper_fraction=0.,
        )

    truth = forward(
        _assembly(wave_type, (.185, .215), (.0003, .00045)),
        np.zeros_like(time), np.arange(time.size),
    )
    clean = truth.synthetic_waveform
    np.testing.assert_array_equal(clean, 1.7 * truth.raw_synthetic_waveform)
    noise = np.zeros_like(time)
    if wave_type == "_s":
        scale = .001 * np.sqrt(np.mean(clean[windows["global"]] ** 2))
        noise = np.random.default_rng(8128).normal(0., scale, time.size)
    observed = clean + noise

    candidates = {}
    with (tmp_path / "coarse_search.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [float(row["gouge_velocity_common"]) for row in rows] == [
        .18, .21, .24,
    ]
    for row, velocity in zip(rows, (.18, .21, .24)):
        assembly = _assembly(wave_type, (velocity, velocity), (.0004, .0004))
        sim = forward(assembly, observed, windows["global"])
        candidates[velocity] = sim
        expected_objective = relative_waveform_objective(
            observed, sim.raw_synthetic_waveform * 1.7, windows["global"],
            spectral_gamma=gamma, taper_fraction=0.,
        )
        assert float(row["misfit"]) == expected_objective["total"]
        assert float(row["trace_scale"]) == 1.7
        for name, value in expected_objective.items():
            assert float(row[name]) == value

    winner = min(candidates, key=lambda velocity: candidates[velocity].misfit)
    assert report["coarse_best"]["gouge_velocity_common"] == winner
    assert report["fine_best"]["gouge_velocity_common"] == winner
    with (tmp_path / "fine_search.csv").open() as stream:
        fine = list(csv.DictReader(stream))
    assert fine == [row for row in rows
                    if float(row["gouge_velocity_common"]) == winner]

    seed = candidates[winner]
    with np.load(tmp_path / "synthetic_observation.npz") as saved:
        np.testing.assert_array_equal(saved["time_us"], time)
        np.testing.assert_array_equal(saved["stf_time_us"], source_time)
        np.testing.assert_array_equal(saved["stf_waveform"], source)
        np.testing.assert_array_equal(saved["clean_truth_waveform"], clean)
        np.testing.assert_array_equal(saved["noise_waveform"], noise)
        np.testing.assert_array_equal(saved["observed_waveform"], observed)
        for name, indices in windows.items():
            np.testing.assert_array_equal(saved[f"{name}_interval"], indices)
            assert resolved["windows"][name]["mode"] == "explicit"
            assert resolved["windows"][name]["indices"] == indices.tolist()
        _check_state("truth", saved, resolved, truth)
        _check_state("coarse", saved, resolved, seed)
        _check_state("seed", saved, resolved, seed)

        # The independent entry point binds the solver to the explicit
        # production inputs without the validator's local helper.
        local = deepcopy(seed)
        local.misfit_interval = windows["local"]
        policy = prepare_local_material(local, {
            "local_material_mode": "kelvin_voigt_fixed_density",
            "local_optimizer": cfg["inversion"]["local"]["local_optimizer"],
        })
        local.optimization_policy = policy
        local.run_local_inversion(
            n_iterations=2, normalize_waveform=False,
            amplitude_scale_mode="fixed", fixed_trace_scale=1.7,
            spectral_gamma=gamma, objective_taper_fraction=0.,
            update_strategy="material_search", enable_plotting=False,
            retain_wavefield=False,
        )
        _check_state("local", saved, resolved, local)
        lower, upper = local.material_velocity_bounds_cm_us
        np.testing.assert_array_equal(saved["local_velocity_lower_cm_us"],
                                      lower)
        np.testing.assert_array_equal(saved["local_velocity_upper_cm_us"],
                                      upper)

    assert resolved["amplitudes"] == {
        "mode": "fixed", "gain": 1.7,
        "application": "receiver trace on the acquisition axis",
    }
    assert resolved["local_optimizer"] == policy
    assert resolved["local_material"]["active_parameters"] == [
        "velocity", "damping",
    ]
    assert resolved["local_material"]["fixed_parameters"]["density"] == (
        "seed_profile"
    )
    assert local.reference_trace_scale == local.trace_scale == 1.7
    np.testing.assert_allclose(
        local.synthetic_waveform, 1.7 * _receiver_only(local),
        rtol=1e-12, atol=1e-12,
    )
    assert local.objective_components == relative_waveform_objective(
        observed, local.synthetic_waveform, windows["local"],
        spectral_gamma=gamma, taper_fraction=0.,
    )
    assert report["local_inversion_history"] == local.local_inversion_history
    history = local.local_inversion_history
    assert all(row["update_strategy"] == "material_search" for row in history)
    assert any(row["accepted"] and row["optimizer_search"]["receiver_calls"]
               for row in history[1:])
    initial_objective = relative_waveform_objective(
        observed, seed.synthetic_waveform, windows["local"],
        spectral_gamma=gamma, taper_fraction=0.,
    )["total"]
    assert history[0]["best_misfit"] == pytest.approx(
        initial_objective, rel=1e-12,
    )
    fixed = ~np.isfinite(lower)
    assert np.any(fixed) and not np.all(fixed)
    initial = seed.velocity_model_handler
    final = local.velocity_model_handler
    np.testing.assert_array_equal(final.density_array, initial.density_array)
    np.testing.assert_array_equal(final.velocity_array[fixed],
                                  initial.velocity_array[fixed])
    np.testing.assert_array_equal(final.damping_array[fixed],
                                  initial.damping_array[fixed])
    assert not np.array_equal(initial.velocity_array, final.velocity_array)
    assert set(report["metrics"]["profile_errors_by_gouge"]) == {
        "gouge_1", "gouge_2",
    }


def test_calibrated_source_carries_its_gain_and_rejects_another(tmp_path):
    from lab_uw.data_io.calibrated_source import PRODUCT, write_source
    from lab_uw.validation.synthetic.models import analytic_stf

    cfg, base = load_configuration(CONFIGS / "preflight_p_l2.json")
    stf = analytic_stf(cfg["stf"])
    source_path = tmp_path / "calibrated.npz"
    calibrated_waveform = 2.5 * stf.waveform_data
    write_source(source_path, stf.metadata["time_ax_waveform"],
                 calibrated_waveform, {
                     "schema": 1, "product_type": PRODUCT, "wave_type": "p",
                     "frequency_max_mhz": 2.5, "reference_gain": 2.5,
                     "operator": {
                         "boundary_condition": "free",
                         "source_injection": "body_force",
                         "receiver_quantity": "velocity",
                         "source_normalization": "integral",
                         "receiver_normalization": "sum",
                         "spatial_boundary_mode": "truncate",
                         "interpolation_radius_cells": 4,
                     },
                 })
    cfg["stf"] = {"kind": "calibrated", "path": str(source_path)}
    with pytest.raises(ValueError, match="calibrated source requires unit"):
        run_validation(
            cfg, base_directory=base, output_directory=tmp_path, plot=False,
        )

    cfg["amplitudes"]["gain"] = 1.0
    cfg["inversion"]["coarse_axes"]["gouge_velocity_common"] = [.21]
    report = run_validation(
        cfg, base_directory=base, output_directory=tmp_path, plot=False,
    )
    models = report["resolved_configuration"]["models"]
    assert all(model["trace_scale"] == 1.0 for model in models.values())
    with np.load(tmp_path / "synthetic_observation.npz") as saved:
        np.testing.assert_array_equal(saved["stf_waveform"],
                                      calibrated_waveform)


def test_profile_error_uses_overlap_and_absolute_units_for_zero_truth():
    from lab_uw.validation.synthetic.metrics import _profile_errors

    result = _profile_errors(
        [0., 1., 2., 3., 4.], [0.] * 5, [.5, 3.5], [.002, .002],
    )
    assert result == {
        "interval_cm": [1., 3.], "samples": 3,
        "absolute_rms": pytest.approx(.002), "relative_l2_norm": None,
    }
    assert _profile_errors([0.], [1.], [1.], [1.])["samples"] == 0


@pytest.mark.parametrize("tolerance,status", [
    (0.0009, "fail"),
    (0.0011, "pass"),
    (0.001, "pass"),
    (None, "not_evaluated"),
])
def test_zero_truth_damping_acceptance(tmp_path, tolerance, status):
    cfg, base = load_configuration(CONFIGS / "preflight_p_l2.json")
    cfg["truth_model"]["gouge_damping_cm2_us"] = [0., 0.]
    cfg["inversion"]["coarse_axes"] = {"gouge_damping_common": [.001]}
    acceptance = cfg["acceptance"]
    acceptance["require_active_parameter_recovery"] = True
    acceptance["max_active_parameter_relative_error"] = 0.
    if tolerance is not None:
        acceptance["absolute_parameter_tolerances"] = {
            f"gouge_damping_{layer}": {
                "unit": "cm^2/us", "tolerance": tolerance,
            } for layer in (1, 2)
        }

    run_validation(
        cfg, base_directory=base, output_directory=tmp_path, plot=False,
        disable_local=True,
    )
    report = json.loads((tmp_path / "validation_summary.json").read_text())
    assert report["passed"] == (status == "pass")
    assert report["acceptance_checks"]["active_parameters"] == (
        status == "pass"
    )
    assert report["maximum_active_parameter_relative_error"] is None
    for layer in (1, 2):
        name = f"gouge_damping_{layer}"
        assert report["parameter_errors"][name]["absolute_error"] == .001
        assert report["parameter_errors"][name]["relative_error"] is None
        assert report["parameter_acceptance"][name] == {
            "criterion": "absolute", "unit": "cm^2/us",
            "tolerance": tolerance, "status": status,
        }


def test_nonzero_truth_keeps_relative_acceptance():
    from lab_uw.validation.synthetic.cli import _parameter_acceptance

    errors = {"gouge_velocity_1": {
        "unit": "cm/us", "relative_error": 0.2, "absolute_error": 0.05,
    }}
    for limit, status in ((0.19, "fail"), (0.2, "pass")):
        check = _parameter_acceptance(
            errors, ["gouge_velocity_1"], {
                "max_active_parameter_relative_error": limit,
                "absolute_parameter_tolerances": {
                    "gouge_velocity_1": {"unit": "cm/us", "tolerance": 0.0},
                },
            },
        )
        assert check["gouge_velocity_1"] == {
            "criterion": "relative", "unit": "dimensionless",
            "tolerance": limit, "status": status,
        }
