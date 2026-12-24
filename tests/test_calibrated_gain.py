"""Contracts of the steel-reference gain and DDS scan."""

import json
from copy import deepcopy
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from test_reference_objective import calibration

import local_optimization_FWI_velocity_1D as driver
from lab_uw.configuration.experiment import load_experiment
from lab_uw.data_io.calibrated_source import load_source
from lab_uw.inversion.objective import relative_waveform_objective
from lab_uw.modeling.geometry import (
    extended_dds_velocity_limits,
    predict_event_windows,
)
from lab_uw.modeling.modeler import UltrasonicModeler
from lab_uw.validation.reference.calibrate import export_reference_source
from lab_uw.validation.reference.case import ReferenceCase, truncate_case
from lab_uw.validation.reference.forward import (
    ReferenceForwardConfig,
    ReferenceGeometry,
    run_reference_forward,
)
from lab_uw.validation.reference.objective import evaluate_reference_trace
from lab_uw.workflows.source_gain_scan import run_source_gain_scan


def _one_worker(*args):
    return 1


def _calibrated_source(raw_case, geometry, config, clock, tmp_path, duration):
    cropped = truncate_case(raw_case, duration)
    trace = run_reference_forward(cropped, geometry, config)
    measured = replace(
        cropped,
        observed_waveform=1.6 * trace.synthetic_waveform,
    )
    score = evaluate_reference_trace(
        observed_time_us=clock,
        observed_waveform=measured.observed_waveform,
        synthetic_waveform=trace.synthetic_waveform,
        calibration=measured.calibration,
        calibration_orders=(0,),
        validation_orders=(0,),
    )
    path = tmp_path / f"steel-{duration}.source.npz"
    export_reference_source(
        path, case=measured, geometry=geometry, config=config, score=score
    )
    return load_source(path, expected_wave_type="_p"), cropped


def _scan(records, clock, params, assembly, stf, observed):
    return run_source_gain_scan(
        paired=records,
        observed_waveform_data=observed[None, :],
        waveform_metadata={"time_ax_waveform": clock},
        stf_handler=stf,
        params=params,
        assembly_dict=assembly,
        infile_path=Path("synthetic.tsv"),
        update_assembly=driver.update_assembly_dict_with_mech_data,
        predict_windows=predict_event_windows,
        build_material=driver._assembly_with_common_gouge_material,
        velocity_limits=extended_dds_velocity_limits,
        resolve_worker_count=_one_worker,
    )[0]


def _steel_reference():
    clock = np.arange(0.0, 7.0, 0.025)
    wavelet_time = np.arange(0.0, 0.7, 0.025)
    wavelet = np.sin(14 * wavelet_time) * np.exp(-4 * wavelet_time)
    raw_case = ReferenceCase(
        stem="synthetic",
        observed_time_us=clock,
        observed_waveform=np.zeros_like(clock),
        wavelet_time_absolute_us=wavelet_time + 1.0,
        wavelet_waveform=wavelet,
        calibration=calibration(),
        filter_freqmin_mhz=0.5,
        filter_freqmax_mhz=2.0,
        wavelet_filter_mode="already_filtered",
    )
    geometry = ReferenceGeometry(
        block_id="synthetic",
        wave_type="p",
        steel_thickness_cm=0.5,
        steel_velocity_cm_per_us=0.5,
    )
    config = ReferenceForwardConfig(
        frequency_cutoff_mhz=2.0,
        points_per_wavelength=8,
        source_amplitude=1.25,
    )
    return clock, raw_case, geometry, config


def _scan_assembly():
    records = pd.DataFrame(
        [
            dict(
                Index=42,
                records_na=42,
                uw_idx=0,
                time_s=11.0,
                lt_ec_mm=1.2,
                ec_disp_mm=0.1,
                normal_stress_MPa=4.0,
                shear_stress_MPa=3.0,
            )
        ]
    )
    assembly = dict(
        wave_type="_p",
        embedding_mode="effective_surface",
        side1_params=dict(
            z_pzt2grove=0.5, h_grooves=0.05, velocity_p=0.56, density_g_cm3=7.85
        ),
        side2_params=dict(
            z_pzt2grove=0.5, h_grooves=0.05, velocity_p=0.55, density_g_cm3=7.85
        ),
        central_params=dict(z=0.8, h_grooves=0.05, velocity_p=0.57, density_g_cm3=4.5),
    )
    driver.update_assembly_dict_with_mech_data(
        assembly,
        next(records.itertuples(index=False)),
    )
    return records, assembly


@pytest.fixture
def gain_case(tmp_path):
    clock, raw_case, geometry, config = _steel_reference()
    records, assembly = _scan_assembly()
    params = load_experiment()["params"]
    params.update(
        frequency_min=0.5,
        frequency_cutoff=2.0,
        misfit_duration_us=1.25,
        embedding_mode="effective_surface",
        absorbing=False,
        boundary_condition="free",
        source_injection="body_force",
        receiver_quantity="velocity",
        outdir_path_l2norm=tmp_path,
        source_receiver_config={"source_amplitude": 1.0},
        teeth_bank_enabled=False,
        teeth_continuous_enabled=False,
    )
    params["source_gain_scan"] = dict(
        record_numbers=[42],
        window_us=[2.0, 6.0],
        plot_maps=False,
        gain_values=[1.0, 1.4, 2.0],
        velocity_values_cm_us=[0.35],
        damping_values_cm2_us=[0.0002],
        density_values_g_cm3=[2.2],
        points_per_wavelength=8,
    )
    material = driver._assembly_with_common_gouge_material(
        deepcopy(assembly),
        params,
        gouge_velocity=0.35,
        gouge_damping=0.0002,
        gouge_density=2.2,
    )
    minimum, maximum = extended_dds_velocity_limits(params, material)
    options = dict(
        geometry_type="dds",
        observed_time=clock,
        assembly_dict=material,
        observed_waveform=np.ones_like(clock),
        frequency_cutoff=2.0,
        minimum_velocity=minimum,
        maximum_velocity=maximum,
        maximum_damping=0.0002,
        misfit_interval=(clock >= 2) & (clock <= 6),
        points_per_wavelength=8,
        store_wavefield=False,
        embedding_mode="effective_surface",
        boundary_condition="free",
        source_injection="body_force",
        receiver_quantity="velocity",
    )

    calibrated_source = partial(
        _calibrated_source, raw_case, geometry, config, clock, tmp_path
    )
    scan = partial(_scan, records, clock, params, assembly)
    return options, params, calibrated_source, scan


@pytest.mark.parametrize("gamma", [0., 1.])
def test_calibrated_gain_applied_once_and_scan_uses_linear_response(
    gain_case, gamma, tmp_path,
):
    options, params, calibrated_source, scan = gain_case
    params["global_spectral_gamma"] = gamma
    calibrated, case = calibrated_source(.5)
    assert calibrated.metadata["source_calibration"]["reference_gain"] == (
        pytest.approx(2.)
    )

    def forward(stf, gain=1., **changes):
        model = UltrasonicModeler()
        model.forward_simulation(
            **dict(options, **changes), stf_handler=stf,
            source_receiver_config={"source_amplitude": gain},
        )
        return model

    uncalibrated = SimpleNamespace(
        metadata={"time_ax_waveform": case.wavelet_time_relative_us},
        waveform_data=case.wavelet_waveform,
    )
    bound = forward(calibrated, normalize_waveform=True)
    direct = forward(uncalibrated, 2., normalize_waveform=False)
    assert bound.trace_scale == 1. and not bound.normalize_waveform
    np.testing.assert_allclose(
        bound.synthetic_waveform, direct.synthetic_waveform,
    )
    with pytest.raises(ValueError, match="source_amplitude deve essere 1"):
        forward(calibrated, 2.)

    observed = forward(uncalibrated, 2.8, normalize_waveform=False)
    with patch.object(
        UltrasonicModeler, "forward_simulation", autospec=True,
        side_effect=UltrasonicModeler.forward_simulation,
    ) as propagate:
        path = scan(calibrated, observed.synthetic_waveform)
    assert propagate.call_count == 1
    with np.load(path) as data:
        meta = json.loads(data["metadata_json"].item())
        assert meta["number_of_forwards"] == 1
        assert meta["best_sampled"]["source_gain"] == 1.4
        for i, gain in enumerate(data["source_gain"]):
            trial = forward(uncalibrated, 2. * gain, normalize_waveform=False)
            np.testing.assert_allclose(
                trial.synthetic_waveform, gain * data["baseline_traces"][0],
                rtol=1e-10, atol=5e-13,
            )
            expected = relative_waveform_objective(
                observed.synthetic_waveform, trial.synthetic_waveform,
                data["misfit_mask"], spectral_gamma=gamma,
            )
            assert data["misfit"][0, 0, 0, i] == pytest.approx(
                expected["total"], abs=1e-14
            )
    assert not list(tmp_path.rglob("*.png"))


def test_automatic_scan_window_does_not_follow_source_duration(gain_case):
    options, params, calibrated_source, scan = gain_case
    params["source_gain_scan"].update(window_us=None, export_only=True)
    masks = []
    for duration in (.35, .65):
        stf, _ = calibrated_source(duration)
        with np.load(scan(stf, options["observed_waveform"])) as data:
            masks.append(data["misfit_mask"].copy())
    np.testing.assert_array_equal(*masks)
    assert masks[0].sum() > 4


@pytest.mark.parametrize(
    ("option", "first_limit", "second_limit"),
    [("min_velocity2simulate", .20, .14), ("max_velocity2simulate", .65, .80)],
)
def test_scan_grid_limits_distinguish_exports_and_identical_runs_reuse(
    gain_case, monkeypatch, option, first_limit, second_limit,
):
    options, params, calibrated_source, scan = gain_case
    source, _ = calibrated_source(.5)
    observed = options["observed_waveform"]
    limits = []
    original_forward = UltrasonicModeler.forward_simulation

    def record_grid(model, **arguments):
        result = original_forward(model, **arguments)
        limits.append((model.grid_handler.dx, model.sim_time_handler.dt))
        return result

    monkeypatch.setattr(UltrasonicModeler, "forward_simulation", record_grid)
    params[option] = first_limit
    first = scan(source, observed)
    contents = first.read_bytes()
    siblings = {p.name: p.read_bytes() for p in first.parent.iterdir()}
    with np.load(first) as data:
        first_trace = data["baseline_traces"].copy()

    params[option] = second_limit
    second = scan(source, observed)
    assert second != first
    assert limits[0] != limits[1]
    with np.load(second) as data:
        assert not np.array_equal(data["baseline_traces"], first_trace)
    assert {p.name: p.read_bytes() for p in first.parent.iterdir()} == siblings

    params[option] = first_limit
    assert scan(source, observed) == first
    assert first.read_bytes() == contents
    assert len(limits) == 2


@pytest.mark.parametrize("export_only", [False, True])
@pytest.mark.parametrize("foreign_identity", ["different", None])
def test_scan_does_not_replace_an_incompatible_export(
    gain_case, export_only, foreign_identity,
):
    options, params, calibrated_source, scan = gain_case
    source, _ = calibrated_source(.5)
    params["source_gain_scan"]["export_only"] = export_only
    observed = options["observed_waveform"]
    path = scan(source, observed)
    with np.load(path) as data:
        arrays = dict(data)
    metadata = json.loads(arrays["metadata_json"].item())
    if foreign_identity is None:
        del metadata["export_identity"]
    else:
        metadata["export_identity"] = foreign_identity
    arrays["metadata_json"] = np.array(json.dumps(metadata))
    np.savez_compressed(path, **arrays)
    previous = path.read_bytes()

    with pytest.raises(ValueError, match="Incompatible source-gain export"):
        scan(source, observed)
    assert path.read_bytes() == previous


@pytest.mark.parametrize(
    ("plot_maps", "removed"),
    [(True, None), (True, "gain_density_summary.png"),
     (False, "all_candidates.csv"), (False, "portable_input"), (False, None)],
    ids=["complete-with-maps", "missing-map", "missing-table",
         "missing-portable-input", "complete-without-maps"],
)
def test_scan_reuse_requires_all_requested_products(
    gain_case, monkeypatch, tmp_path, plot_maps, removed,
):
    options, params, calibrated_source, scan = gain_case
    params["source_gain_scan"]["plot_maps"] = plot_maps
    source, _ = calibrated_source(.5)
    observed = options["observed_waveform"]
    path = scan(source, observed)
    assert bool(list(path.parent.rglob("*.png"))) is plot_maps
    if removed == "portable_input":
        missing, = (path.parent.parent / "inputs").glob("*_input.npz")
    elif removed is not None:
        missing = path.parent / removed
    if removed is not None:
        missing.unlink()

    def products():
        return {
            p.relative_to(tmp_path): p.read_bytes()
            for p in tmp_path.rglob("*") if p.is_file()
        }

    previous = products()

    def unexpected_forward(*args, **kwargs):
        pytest.fail("Reuse must not start a new propagation")

    monkeypatch.setattr(
        UltrasonicModeler, "forward_simulation", unexpected_forward,
    )
    if removed is None:
        assert scan(source, observed) == path
    else:
        with pytest.raises(ValueError, match="Missing files") as error:
            scan(source, observed)
        assert str(missing) in str(error.value)
    assert products() == previous
