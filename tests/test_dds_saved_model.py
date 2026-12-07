"""A DDS checkpoint round trip without importing the driver."""

from copy import deepcopy
import os
from pathlib import Path
import pickle
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from lab_uw.data_io.adaptive_results import (
    build_global_result_row, load_pickle_stream, restore_checkpoint_runtime,
    restore_local_continuation_state,
)
from lab_uw.execution.selection import update_assembly_dict_with_mech_data
from lab_uw.modeling.geometry import (
    compute_dds_travel_time, extended_dds_velocity_limits,
    with_common_gouge_density,
)
from lab_uw.processing.windows import direct_misfit_interval
from lab_uw.workflows.continuation import _model_trace, rebuild_saved_model
from lab_uw.workflows.dds import run_dds_forward
from test_effective_surface_modeler import _assembly, _STF


def _global_result(model, velocity):
    return {
        "simulation_handler": model,
        "reference_gouge_thickness_1_cm": .05,
        "reference_gouge_thickness_2_cm": .05,
        "best_gouge_thickness_1_cm": .05,
        "best_gouge_thickness_2_cm": .05,
        "gouge_velocity_list": np.array([velocity]),
        "best_gouge_velocity": velocity,
        "best_homogeneous_gouge_velocity": velocity,
        "best_gouge_velocity_1": velocity,
        "best_gouge_velocity_2": velocity,
        "gouge_damping_list": np.array([.0002]),
        "best_gouge_damping": .0002,
        "global_objective_list": np.array([model.misfit]),
        "homogeneous_spectral_distance_list": np.array([0.]),
        "homogeneous_spectral_diagnostics": {"interval": [1., 2.]},
        "global_spectral_gamma": 0.,
        "selected_material_model": "legacy",
        "absorption_comparison": None,
        "homogeneous_best_misfit": model.misfit,
        "density_result": {
            "best_gouge_density_g_cm3": 2.2, "best_misfit": model.misfit,
            "gouge_density_list_g_cm3": np.array([2.2]),
            "misfit_list": np.array([model.misfit]),
            "effective_impedance_list": np.array([.528]),
            "spectral_shape_distance_list": np.array([0.]),
            "nominal_echo_factor_list": np.array([1.]),
        },
    }


_ELASTIC_ARRAY_FIELDS = {
    "elastic_velocity_list": "gouge_velocity_list",
    "elastic_damping_list": "gouge_damping_list",
    "elastic_density_list_g_cm3": "gouge_density_list_g_cm3",
    "elastic_shape_misfit_list": "waveform_shape_misfit_list",
    "elastic_spectral_distance_list": "spectral_shape_distance_list",
}
_ELASTIC_SCALAR_FIELDS = {
    "elastic_best_gouge_velocity": "elastic_best_gouge_velocity",
    "elastic_best_gouge_damping": "elastic_best_gouge_damping",
    "elastic_best_gouge_density_g_cm3": "elastic_best_gouge_density_g_cm3",
    "elastic_best_shape_misfit": "best_waveform_shape_misfit",
    "elastic_best_spectral_distance": "best_spectral_shape_distance",
}


@pytest.fixture
def global_winner():
    velocity = .24
    axis = np.array([0., .05])
    stf = _STF()
    model = SimpleNamespace(
        misfit=.3, trace_scale=1.4,
        grid_handler=SimpleNamespace(spatial_axis=axis, total_grid_points=2),
        sim_time_handler=SimpleNamespace(),
        velocity_model_handler=SimpleNamespace(
            velocity_array=np.full(2, velocity), damping_array=np.zeros(2),
            density_array=np.full(2, 2.4), x=axis, idx_dict={},
        ),
        source_handler=SimpleNamespace(
            spatial_function=np.array([1., 0.]),
            time_function=stf.waveform_data,
        ),
        receiver_handler=SimpleNamespace(spatial_function=np.array([0., 1.])),
    )
    assembly = _assembly(velocity)
    update_assembly_dict_with_mech_data(assembly, SimpleNamespace(
        records_na=42, uw_idx=0, time_s=11., rgt_lt_mm=.5, ec_disp_mm=.1,
        normal_stress_MPa=4., shear_stress_MPa=3.,
    ))
    result = _global_result(model, velocity)
    result.update(
        selected_material_model="elastic",
        absorption_comparison={"differences": np.array([.05, .02])},
        elastic_material_result=dict(
            coarse=dict(
                gouge_velocity_list=np.array([.22, .24]),
                gouge_damping_list=np.zeros(2),
                gouge_density_list_g_cm3=np.array([2., 2.4]),
                waveform_shape_misfit_list=np.array([.4, .3]),
                spectral_shape_distance_list=np.array([.2, .1]),
            ),
            elastic_best_gouge_velocity=.24,
            elastic_best_gouge_damping=0.,
            elastic_best_gouge_density_g_cm3=2.4,
            best_waveform_shape_misfit=.3,
            best_spectral_shape_distance=.1,
        ),
    )
    return result, assembly, stf


@pytest.mark.parametrize("material", ["elastic", "legacy", "dentini"])
def test_global_row_elastic_fields(global_winner, material):
    result, assembly, stf = global_winner
    elastic = result["elastic_material_result"]
    teeth_fields = {}
    if material == "legacy":
        del result["elastic_material_result"]
        result.update(
            selected_material_model="legacy", absorption_comparison=None,
        )
    elif material == "dentini":
        result.update(
            selected_material_model="elastic_teeth_continuous",
            teeth_bank_metadata={"material": {"index": 4}},
            teeth_continuous_metadata={"refinement": {"count": 2}},
        )
        elastic["coarse"].update(
            material_index_list=np.array([3, 4]),
            poisson_list=np.array([.2, .25]),
            cp_m_s_list=np.array([2200., 2400.]),
            cs_m_s_list=np.array([1300., 1400.]),
        )
        teeth_fields = {
            "teeth_bank_material_index_list": "material_index_list",
            "teeth_bank_poisson_list": "poisson_list",
            "teeth_bank_cp_m_s_list": "cp_m_s_list",
            "teeth_bank_cs_m_s_list": "cs_m_s_list",
            "teeth_candidate_index_list": "material_index_list",
            "teeth_continuous_poisson_list": "poisson_list",
        }

    row = build_global_result_row(result, assembly, stf, {})
    if material == "legacy":
        for field in (*_ELASTIC_ARRAY_FIELDS, *_ELASTIC_SCALAR_FIELDS):
            assert row[field] is None
        assert row["best_gouge_density_g_cm3"] == 2.2
        assert row["absorption_comparison"] is None
    else:
        coarse = elastic["coarse"]
        for target, source in (_ELASTIC_ARRAY_FIELDS | teeth_fields).items():
            np.testing.assert_array_equal(row[target], coarse[source])
            assert row[target].dtype == coarse[source].dtype
        for target, source in _ELASTIC_SCALAR_FIELDS.items():
            assert row[target] == elastic[source]
            assert type(row[target]) is type(elastic[source])
        assert row["best_gouge_density_g_cm3"] == 2.4
        np.testing.assert_array_equal(
            row["absorption_comparison"]["differences"], [.05, .02],
        )

    assert row["selected_material_model"] == result["selected_material_model"]
    assert row["global_best_misfit"] == .3
    assert row["reference_trace_scale"] == 1.4
    assert "misfit" not in row
    frozen = pickle.dumps(row)
    if material == "dentini":
        assert row["diagnostic_profiles_only"] is True
        assert row["global_continuation_state"] is None
        assert row["teeth_bank_metadata"] == result["teeth_bank_metadata"]
        assert row["teeth_continuous_metadata"] == (
            result["teeth_continuous_metadata"]
        )
        result["teeth_bank_metadata"]["material"]["index"] = 9
        result["teeth_continuous_metadata"]["refinement"]["count"] = 0
    else:
        assert "diagnostic_profiles_only" not in row
        state = row["global_continuation_state"]["simulation_attributes"]
        assert state["misfit"] == .3
        assert state["reference_trace_scale"] == 1.4
        assert "optimization_resume_state" not in state
    if material != "legacy":
        for values in elastic["coarse"].values():
            values[:] = 0
        result["absorption_comparison"]["differences"][:] = 0
    assert pickle.dumps(row) == frozen


@pytest.mark.parametrize(("preferences", "draw_map"), [
    ({"l2norm_plot": False}, False),
    ({"l2norm_plot": True, "plot_objective_maps": False}, False),
    ({"l2norm_plot": False, "plot_objective_maps": True}, True),
    ({"l2norm_plot": False, "plot_candidate_waveforms": True}, False),
])
def test_elastic_global_row_published_before_local(
    global_winner, tmp_path, monkeypatch, preferences, draw_map,
):
    import local_optimization_FWI_velocity_1D as driver
    from lab_uw.configuration.experiment import load_experiment
    from lab_uw.visualization import material_maps
    from lab_uw.workflows import dds

    result, assembly, stf = global_winner
    result.update(
        global_material_search={"mode": "elastic"},
        best_gouge_density_g_cm3=2.4,
    )
    drawings = []

    def draw(row, path, **options):
        assert path.name == "global_objective.png"
        assert path.parent.name == "elastic_material_search"
        saved, = load_pickle_stream(tmp_path / "synthetic.pkl")
        assert row["rec_n"] == saved["rec_n"]
        drawings.append(path)

    monkeypatch.setattr(material_maps, "plot_saved_objective", draw)
    paired = pd.DataFrame([dict(
        Index=0, records_na=42, uw_idx=0, time_s=11., rgt_lt_mm=.5,
        ec_disp_mm=.1, normal_stress_MPa=4., shear_stress_MPa=3.,
    )])
    handler = SimpleNamespace(
        waveform_data=stf.waveform_data[None, :], metadata=stf.metadata,
    )
    params = load_experiment()["params"]
    params.pop("plot_objective_maps", None)
    params.update(
        outdir_path_l2norm=tmp_path, outdir_path_image=tmp_path,
        run_local_inversion=True, plot_waveform_comparisons=False,
        plot_material_profiles=False,
    )
    params.update(preferences)
    for key in (
        "adaptive_inversion", "adaptive_noise_preselection", "local_restart",
        "mechanical_selection", "mechanical_selection_inspection",
        "source_gain_scan", "wave_difference_diagnostic",
    ):
        params[key]["enabled"] = False
    monkeypatch.setattr(dds, "pair_with_mechanics", lambda **_: paired)
    monkeypatch.setattr(
        driver, "global_search_homogeneus", lambda **_: result,
    )

    class LocalStarted(Exception):
        pass

    def check_publication(**kwargs):
        row, = load_pickle_stream(tmp_path / "synthetic.pkl")
        assert kwargs["simulation"] is result["simulation_handler"]
        assert row["selected_material_model"] == "elastic"
        assert len(drawings) == int(draw_map)
        coarse = result["elastic_material_result"]["coarse"]
        for target, source in _ELASTIC_ARRAY_FIELDS.items():
            np.testing.assert_array_equal(row[target], coarse[source])
        raise LocalStarted

    monkeypatch.setattr(driver, "local_refine_waveform", check_publication)
    with pytest.raises(LocalStarted):
        driver.process_uw_file(
            tmp_path / "synthetic.tsv", handler, paired, stf, params, assembly,
        )


def _round_trip(output, wave_type):
    velocity = .24
    base = _assembly(velocity)
    base["wave_type"] = wave_type
    for key in ("side1_params", "central_params", "side2_params"):
        base[key]["velocity_s"] = base[key]["velocity_p"] * .6

    pair = SimpleNamespace(
        records_na=42, uw_idx=0, time_s=11., rgt_lt_mm=.5, ec_disp_mm=.1,
        normal_stress_MPa=4., shear_stress_MPa=3.,
    )
    params = dict(
        absorbing=False, frequency_cutoff=2.,
        embedding_mode="effective_surface", boundary_condition="free",
        source_injection="body_force", receiver_quantity="velocity",
        source_receiver_config={"interpolation_radius_cells": 4},
        misfit_duration_us=2., direct_window_padding_us=.25,
    )
    assembly = with_common_gouge_density(base, params, 2.2)
    update_assembly_dict_with_mech_data(assembly, pair)
    clock = np.arange(0., 12., .025)
    stf = _STF()
    arrival = compute_dds_travel_time(assembly, velocity, velocity)
    window = direct_misfit_interval(
        clock, arrival_min_us=arrival, arrival_max_us=arrival,
        stf_duration_us=params["misfit_duration_us"],
        padding_us=params["direct_window_padding_us"],
    )
    opts = dict(
        velocity_limits=extended_dds_velocity_limits(params, assembly),
        maximum_damping=.0002, points_per_wavelength=8, enable_plotting=False,
        plot_output_path=None, spectral_gamma=0.,
    )
    unit = run_dds_forward(
        assembly, np.zeros_like(clock), clock, stf, window, params,
        normalize_waveform=False, **opts,
    )
    observed = 1.4 * unit.synthetic_waveform
    accepted = run_dds_forward(
        assembly, observed, clock, stf, window, params,
        normalize_waveform=True, **opts,
    )
    assert accepted.trace_scale == pytest.approx(1.4)
    result = _global_result(accepted, velocity)
    row = build_global_result_row(result, assembly, stf, params)
    frozen = pickle.dumps(row)
    accepted.velocity_model_handler.velocity_array[:] = 1.
    accepted.velocity_model_handler.damping_array[:] = 0.
    accepted.velocity_model_handler.density_array[:] = 1.
    accepted.grid_handler.spatial_axis[:] = 0.
    result["gouge_velocity_list"][:] = 0.
    result["homogeneous_spectral_diagnostics"]["interval"][0] = 0.
    assert pickle.dumps(row) == frozen
    output.write_bytes(frozen)
    saved, = load_pickle_stream(output)

    args = dict(
        saved_row=saved, global_row=saved, paired_row=pair,
        observed_waveform_data=observed[None, :],
        waveform_metadata={"time_ax_waveform": clock}, stf_handler=stf,
        params=params, base_assembly=base,
    )
    _, rebuilt = rebuild_saved_model(**args)
    assert rebuilt.trace_scale == pytest.approx(1.4)
    assert rebuilt.misfit == saved["global_best_misfit"]
    np.testing.assert_array_equal(rebuilt.misfit_interval, window)
    for field in ("velocity", "damping", "density"):
        np.testing.assert_allclose(
            getattr(rebuilt.velocity_model_handler, f"{field}_array"),
            saved[f"{field}_profile"],
        )
    state = saved["global_continuation_state"]
    restore_local_continuation_state(rebuilt, state)
    assert restore_checkpoint_runtime(rebuilt, state, observed, clock)
    np.testing.assert_allclose(_model_trace(rebuilt), observed)
    assert rebuilt.objective_components == state[
        "simulation_attributes"
    ]["objective_components"]
    np.testing.assert_array_equal(
        rebuilt.grid_handler.spatial_axis, saved["x_axis_cm"],
    )

    with pytest.raises(ValueError, match="preprocessing"):
        restore_checkpoint_runtime(rebuilt, state, observed + .01, clock)
    incompatible = dict(saved, source_calibration_id="another-source")
    with pytest.raises(ValueError, match="sorgente calibrata"):
        rebuild_saved_model(**dict(args, saved_row=incompatible))
    assert output.read_bytes() == frozen


@pytest.mark.parametrize("wave_type", ["_p", "_s"])
def test_dds_checkpoint_round_trip_without_driver(tmp_path, wave_type):
    test_file = Path(__file__).resolve()
    root = test_file.parents[1]
    command = """
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[1]).parent))
fixture = runpy.run_path(sys.argv[1])
fixture["_round_trip"](Path("checkpoint.pkl"), sys.argv[2])
assert "local_optimization_FWI_velocity_1D" not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-c", command, str(test_file), wave_type],
        cwd=tmp_path, check=True, env=dict(
            os.environ, PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE="1",
        ),
    )


def test_block_densities_require_metadata():
    base = {
        "side1_params": {"density_g_cm3": 7.85},
        "central_params": {"density_g_cm3": 4.5},
        "side2_params": {},
        "side2_density": 7.8,
    }
    with pytest.raises(ValueError, match="side2.*density_g_cm3"):
        with_common_gouge_density(base, {}, 2.2)
    base["side2_params"]["density_g_cm3"] = 7.8
    model = with_common_gouge_density(base, {}, 2.2)
    assert model["side2_params"]["density_g_cm3"] == 7.8
    assert model["gouge_density_1"] == model["gouge_density_2"] == 2.2
