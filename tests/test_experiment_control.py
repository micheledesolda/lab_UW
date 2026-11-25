"""Configuration resolution independent of the laboratory data."""
from copy import deepcopy
import io
import json
from pathlib import Path
import pickle
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from lab_uw.configuration.experiment import (
    DEFAULT_CONTROL_FILE,
    DEFAULT_CONTROL_RELATIVE_PATH,
    load_experiment,
    read_control_file,
    resolve_experiment,
    save_effective_configuration,
    select_uw_files,
)


@pytest.fixture
def document():
    control = read_control_file(DEFAULT_CONTROL_FILE)
    control["record_selection"]["mechanical"].update(mode="all", interval_s=None)
    control["record_selection"]["inspection"]["mode"] = "off"
    control["record_selection"]["preselection"]["mode"] = "off"
    return control


def test_profiles_and_relative_paths(document, tmp_path):
    control = tmp_path / "experiment.json"
    original = deepcopy(document)
    default = resolve_experiment(document, control_path=control)
    assert document == original
    assert default["wave_type"] == "_s"
    assert default["uw_files"] == ["002_runin_S"]
    assert (default["params"]["source_receiver_config"]["source_amplitude"]
            == 2.6)

    document["experiment"].update(
        wave_type="_p", base_directory="dataset", uw_files=None
    )
    document["profiles"]["_p"]["source"]["stf_h5_path"] = "input/stf.h5"
    document["profiles"]["_p"]["velocity_values_cm_us"] = [.16, .22]
    p = resolve_experiment(document, control_path=control)

    assert p["uw_files"] is None
    assert p["stf_h5_path"] == tmp_path / "input/stf.h5"
    assert p["base_directory"] == tmp_path / "dataset"
    assert p["params"]["source_receiver_config"]["source_amplitude"] == 9
    np.testing.assert_array_equal(
        p["params"]["velocity_initial_list"], [.16, .22]
    )
    np.testing.assert_array_equal(
        p["params"]["damping_initial_list"], np.linspace(.0008, .002, 10)
    )
    assert p["params"]["damping_initial_list"].dtype == np.dtype(float)
    p["params"]["local_optimizer"]["memory"] = 1
    assert document["local_inversion"]["local_optimizer"]["memory"] == 8
    p["params"]["damping_initial_list"][0] = -1
    repeated = resolve_experiment(document, control_path=control)
    assert repeated["params"]["damping_initial_list"][0] == .0008
    assert repeated["params"]["local_optimizer"]["memory"] == 8
    assert p["params"]["misfit_duration_us"] == .3
    assert p["params"]["local_misfit_duration_us"] == 4


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("format_version",), 3, "format_version"),
        (("experiment", "wave_type"), "S", "wave_type"),
        (("experiment", "uw_files"), [], "uw_files"),
        (("profiles", "_s", "velocity_values_cm_us"),
         {"start": .1, "stop": .2, "count": True}, "start/stop/count"),
        (("profiles", "_s", "damping_values_cm2_us"), [-.1], "Griglia"),
        (("forward", "steel_density_g_cm3"), 7.8, "unknown keys"),
        (("forward", "side1_density_g_cm3"), 7.85, "unknown keys"),
        (("forward", "central_density_g_cm3"), 4.5, "unknown keys"),
        (("forward", "side2_density_g_cm3"), 7.85, "unknown keys"),
        (("forward", "unknown"), 1, "unknown keys"),
        (("local_inversion", "local_optimizer", "memory"), True, "memory"),
        (("forward", "receiver_quantity"), "stress", "local adjoint"),
        (("global_search", "teeth_bank_enabled"), True, "original FD"),
        (("record_selection", "adaptive_runner", "plot_reused_records"),
         True, "plot_reused_records"),
        (("record_selection", "inspection", "script_path"),
         None, "unknown keys"),
        (("record_selection", "inspection",
          "spectral_taper_fraction"), 1.1, "spectral_taper_fraction"),
        (("record_selection", "inspection",
          "spectral_zero_padding_factor"), 0, "spectral_zero_padding_factor"),
    ],
)
def test_invalid_control(document, tmp_path, path, value, message):
    section = document
    for key in path[:-1]:
        section = section[key]
    section[path[-1]] = value
    with pytest.raises(ValueError, match=message):
        resolve_experiment(document, control_path=tmp_path / "control.json")


@pytest.mark.parametrize("text", ['{"a": 1, "a": 2}', '{"a": NaN}'])
def test_nonstandard_or_duplicate_json(tmp_path, text):
    path = tmp_path / "invalid.json"
    path.write_text(text)
    with pytest.raises(ValueError):
        read_control_file(path)


def test_subset_keeps_indices_of_sorted_full_list():
    paths = list(map(Path, ("009_P.tsv", "001_P.tsv", "005_P.tsv")))
    assert select_uw_files(paths, ["005_P"]) == [(1, Path("005_P.tsv"))]
    assert select_uw_files(paths, ["009_P", "005_P"]) == [
        (1, Path("005_P.tsv")), (2, Path("009_P.tsv")),
    ]
    with pytest.raises(ValueError, match="missing"):
        select_uw_files(paths, ["005_P", "missing"])


def test_effective_configuration_is_fresh_and_never_overwrites(tmp_path):
    runtime = load_experiment()
    params = runtime.pop("params")
    runtime.update(input_file=Path("005_P.tsv"), sync_index=1)
    one = save_effective_configuration(tmp_path, runtime, params)
    payload = json.loads(one.read_text())
    assert payload["kind"] == "effective_experiment"
    assert payload["sync_index"] == 1
    assert payload["params"]["velocity_initial_list"] == list(
        params["velocity_initial_list"]
    )
    params["n_iterations"] += 1
    two = save_effective_configuration(tmp_path, runtime, params)
    assert one != two
    assert json.loads(one.read_text()) == payload
    assert json.loads(two.read_text())["params"]["n_iterations"] == (
        params["n_iterations"]
    )


def test_alternatives_can_be_enabled_without_reading_files(document, tmp_path):
    document["record_selection"]["adaptive_runner"]["enabled"] = False
    document["local_inversion"]["run_local_inversion"] = False
    document["global_search"].update(
        teeth_bank_enabled=True,
        teeth_bank={"directory": "matrix_bank"},
    )
    control = tmp_path / "control.json"
    runtime = resolve_experiment(document, control_path=control)
    assert runtime["params"]["teeth_bank"]["directory"] == (
        tmp_path / "matrix_bank"
    )

    document["global_search"]["teeth_bank_enabled"] = False
    document["local_inversion"]["reduce_factor"] = 2
    document["restart"]["local_restart"].update(
        enabled=True, pickle_path="prior/results.pkl"
    )
    runtime = resolve_experiment(document, control_path=control)
    assert runtime["params"]["local_restart"]["pickle_path"] == (
        tmp_path / "prior/results.pkl"
    )
    assert list(tmp_path.iterdir()) == []


def _legacy_control(document):
    document["forward"].update(
        embedding_mode="legacy_stack", boundary_condition="legacy_fixed",
        source_injection="legacy_increment", receiver_quantity="displacement",
    )
    return document["local_inversion"]["local_optimizer"]


@pytest.mark.parametrize("restart", [False, True])
def test_legacy_local_requires_effective_surface(document, restart):
    policy = _legacy_control(document)
    policy["parameterization"] = "velocity_damping"
    document["local_inversion"]["local_material_mode"] = (
        "kelvin_voigt_fixed_density"
    )
    document["restart"]["local_restart"]["enabled"] = restart
    with pytest.raises(ValueError, match="requires effective_surface"):
        resolve_experiment(document, control_path=DEFAULT_CONTROL_FILE)


@pytest.mark.parametrize("workflow", ["global", "diagnostic"])
def test_legacy_can_keep_unused_local_policy(document, workflow):
    policy = _legacy_control(document)
    if workflow == "global":
        document["local_inversion"]["run_local_inversion"] = False
        document["record_selection"]["adaptive_runner"]["enabled"] = False
    else:
        document["diagnostics"]["diagnostic_plot_only"] = True
    runtime = resolve_experiment(document, control_path=DEFAULT_CONTROL_FILE)
    assert runtime["params"]["local_optimizer"] == policy


@pytest.mark.parametrize("directory", [None, "adaptive_results"])
def test_adaptive_output_folder(document, tmp_path, directory):
    from lab_uw.execution.selection import prepare_params

    document["record_selection"]["adaptive_runner"].update(
        output_subdirectory=directory,
    )
    runtime = resolve_experiment(document, control_path=tmp_path / "dds.json")
    assert list(tmp_path.iterdir()) == []
    params = runtime["params"]
    params.update(outdir_path_l2norm=tmp_path / "results",
                  outdir_path_image=tmp_path / "images")
    result = prepare_params(params)
    for key in ("outdir_path_image", "outdir_path_l2norm"):
        expected = params[key] / directory if directory else params[key]
        assert result[key] == expected
        assert expected.exists() == bool(directory)


@pytest.mark.parametrize("frequency", [0.01, 0.1])
def test_positive_dds_frequency(document, frequency):
    document["profiles"]["common"]["frequency_min_mhz"] = frequency
    runtime = resolve_experiment(document, control_path=DEFAULT_CONTROL_FILE)
    assert runtime["params"]["frequency_min"] == frequency


@pytest.mark.parametrize("lower, upper", [(None, 2), (1, None), (1, 2)])
def test_filter_preserves_cutoff_modes(lower, upper):
    from scipy.signal import butter, sosfiltfilt

    from lab_uw.data_io.data_io import UltrasonicDataHandler

    original = np.sin(np.arange(80.) / 3)[None, :]
    handler = UltrasonicDataHandler(original.copy(), {"sampling_rate": .1})
    actual = handler.bandpass(freqmin=lower, freqmax=upper).waveform_data
    if lower is None:
        cutoff, mode = upper, "lowpass"
    elif upper is None:
        cutoff, mode = lower, "highpass"
    else:
        cutoff, mode = [lower, upper], "bandpass"
    sos = butter(4, cutoff, btype=mode, fs=10, output="sos")
    np.testing.assert_array_equal(actual, sosfiltfilt(sos, original))
    with pytest.raises(ValueError, match="freqmax must be < Nyquist"):
        handler.bandpass(freqmin=1, freqmax=5)


@pytest.mark.parametrize(
    ("case", "message"),
    [("zero", "frequency_min_mhz"), ("ordering", "frequency_cutoff_mhz"),
     ("coordinates", "material inversion requires effective_surface"),
     ("density", "material inversion requires effective_surface"),
     ("folder", "adaptive_inversion.output_subdirectory")],
)
def test_cli_rejects_invalid_control_before_experiment_io(
    document, tmp_path, monkeypatch, capsys, case, message,
):
    import local_optimization_FWI_velocity_1D as driver
    from lab_uw.workflows import dds
    from lab_uw.execution import selection
    from lab_uw.configuration import experiment
    from lab_uw.data_io.paths import ProjectPaths

    control = tmp_path / "control.json"
    document["experiment"]["base_directory"] = "experiment"
    if case == "zero":
        document["profiles"]["common"]["frequency_min_mhz"] = 0
    elif case == "ordering":
        document["profiles"]["common"]["frequency_cutoff_mhz"] = 0.1
    elif case == "folder":
        document["record_selection"]["adaptive_runner"][
            "output_subdirectory"
        ] = "../escape"
    else:
        policy = _legacy_control(document)
        if case == "density":
            policy["parameterization"] = "velocity_damping"
    control.write_text(json.dumps(document), encoding="utf-8")

    def unexpected(*args, **kwargs):
        pytest.fail("Validation crossed an execution boundary")

    for owner, method in (
        (driver.UltrasonicDataHandler, "read_stf_hdf5"),
        (driver.UltrasonicDataHandler, "read_tsv"),
        (dds.MechanicalDataHandler, "find_and_load"),
        (dds.BlockMetadataHandler, "load_blocks_metadata"),
        (dds, "load_source"),
        (ProjectPaths, "list_files"),
        (selection, "prepare_params"),
        (experiment, "save_effective_configuration"),
        (Path, "mkdir"),
    ):
        monkeypatch.setattr(owner, method, unexpected)
    monkeypatch.setattr(sys, "argv", [
        str(driver.__file__), "--config", str(control), "--validate-config",
    ])
    with pytest.raises(SystemExit) as exited:
        runpy.run_path(driver.__file__, run_name="__main__")
    assert exited.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert message in captured.err
    assert list(tmp_path.iterdir()) == [control]


@pytest.mark.parametrize("workers", ["omitted", None, 2])
def test_independent_worker_policy_reaches_dispatch(
    document, tmp_path, monkeypatch, workers,
):
    from lab_uw.execution.local import resolve_worker_count
    from lab_uw.execution import independent

    document["record_selection"]["adaptive_runner"]["mode"] = "independent"
    if workers == "omitted":
        del document["parallelism"]["local_inversion_workers"]
    else:
        document["parallelism"]["local_inversion_workers"] = workers
    params = resolve_experiment(
        document, control_path=DEFAULT_CONTROL_FILE,
    )["params"]
    result = tmp_path / "results.pkl"
    directory = independent._directory(result)
    directory.mkdir()
    manifest = dict(
        schema=independent.SCHEMA, fingerprint="fixture", anchor=0,
        seed={"fixture": True}, velocity_lower_bound_cm_us=0.1,
        plan={0: {"selected": True, "rec_n": 17}},
    )
    independent.write_checkpoint(directory / "manifest.pkl", manifest)
    for name in (
        "_adopt_optimizer", "_clear_transients", "write_plan_diagnostics",
    ):
        monkeypatch.setattr(independent, name, lambda *a: None)
    monkeypatch.setattr(independent, "_commit", lambda *a: (0, None))
    dispatches = []

    monkeypatch.setattr("lab_uw.execution.local.cpu_count",
                        lambda: 8)

    def dispatch(**kwargs):
        dispatches.append(kwargs)
        assert resolve_worker_count(
            kwargs["params"], "local_inversion_workers", 8
        ) == (2 if workers == 2 else 7)
        return iter(())

    independent._execute(
        run_workers=dispatch,
        fingerprint="fixture",
        last=None, anchor=0, next_position=0,
        results_pkl=result, paired_rows=[None], observed_waveform_data=None,
        waveform_metadata={"time_ax_waveform": [0.]}, outfile_name="fixture",
        params=params, assembly={}, simulation=None, stf_handler=None,
        stream=io.BytesIO(),
    )
    assert len(dispatches) == 1
    assert dispatches[0]["remaining_positions"] == [0]
    worker_params = dispatches[0]["params"]
    assert worker_params.get("local_inversion_workers") == params.get(
        "local_inversion_workers"
    )


def test_p2_velocity_override_does_not_replace_block_density():
    from lab_uw.modeling.interfaces.geometry import candidate_assembly

    assembly = {
        "side1_params": {"h_grooves": .05, "density_g_cm3": 7.85},
        "central_params": {"h_grooves": .05, "density_g_cm3": 4.6},
        "side2_params": {"h_grooves": .05, "density_g_cm3": 7.85},
    }
    with pytest.raises(ValueError, match="central density differs"):
        candidate_assembly(assembly, {}, 1, {"use_bank_metal_properties": True})


@pytest.mark.parametrize("backend", ["teeth_bank", "teeth_continuous"])
@pytest.mark.parametrize("window", ["omitted", None, [1, 5]])
def test_p2_window_reaches_backend(document, tmp_path, monkeypatch,
                                   backend, window):
    from lab_uw.inversion import teeth_search as search
    from lab_uw.modeling.modeler import UltrasonicModeler

    document["local_inversion"]["run_local_inversion"] = False
    document["record_selection"]["adaptive_runner"]["enabled"] = False
    options = ({"material_indices": [0]} if backend == "teeth_bank"
               else {"materials": [{"rho": 2., "cs": 1.2, "nu": .25}]})
    if window != "omitted":
        options["misfit_interval_us"] = window
    document["global_search"].update({
        f"{backend}_enabled": True,
        backend: options,
    })
    original = deepcopy(document)
    params = resolve_experiment(
        document, control_path=tmp_path / "control.json",
    )["params"]
    assert document == original
    assert ("misfit_interval_us" in params[backend]) == isinstance(
        window, list
    )
    assert params["local_restart"]["misfit_interval_us"] is None
    params["outdir_path_image"] = tmp_path
    time = np.arange(7.)
    windows = []

    def automatic(*args, **kwargs):
        windows.append(kwargs)
        return time <= 3

    class ReachedCalculation(Exception):
        pass

    def capture(interval):
        np.testing.assert_array_equal(
            interval, (time >= 1) & (time <= 5)
            if isinstance(window, list) else time <= 3,
        )
        raise ReachedCalculation

    monkeypatch.setattr(search, "evaluate_snr", lambda *a: 10.)
    monkeypatch.setattr(
        search, "predict_event_windows", lambda *a, **kw: {"direct": (0., 1.)},
    )
    monkeypatch.setattr(search, "direct_misfit_interval", automatic)
    if backend != "teeth_bank":
        monkeypatch.setattr(search, "resolve_worker_count", lambda *a: 1)
    time_metadata = {"time_ax_waveform": time}
    stf = SimpleNamespace(metadata=time_metadata, waveform_data=time)
    args = (time, time_metadata, "fixture", stf, params,
            {"wave_type": "_s", "steel_only_time_wave": 1.})
    if backend == "teeth_bank":
        monkeypatch.setattr(search, "P2MatrixBank", lambda *a, **kw:
                            SimpleNamespace(rows=[{"cs": 2.}],
                                            preflight=lambda indices: None))
        monkeypatch.setattr(search, "candidate_assembly", lambda *a: {})
        monkeypatch.setattr(UltrasonicModeler, "forward_simulation",
                            lambda self, **kw: capture(kw["misfit_interval"]))
        with pytest.raises(ReachedCalculation):
            search.search_bank_global(*args)
    else:
        monkeypatch.setattr(search, "candidate_assembly",
                            lambda *a: {})
        monkeypatch.setattr(search, "_initialize",
                            lambda context: capture(context["interval"]))
        with pytest.raises(ReachedCalculation):
            search.search_continuous_global(*args)
    assert len(windows) == (0 if isinstance(window, list) else 1)


@pytest.mark.parametrize(
    "case", ["canonical", "alternate", "explicit", "different_cwd", "missing"],
)
def test_map_control_file_precedence(
    document, tmp_path, monkeypatch, capsys, case,
):
    from lab_uw.configuration import experiment

    root = DEFAULT_CONTROL_FILE.parents[2]
    exporter = root / "crea_mappa_simulazioni.py"
    canonical_main = root / "local_optimization_FWI_velocity_1D.py"
    driver = canonical_main
    control = DEFAULT_CONTROL_FILE
    experiment_name = document["experiment"]["experiment_name"]
    if case != "canonical":
        driver = tmp_path / canonical_main.name
        driver.write_text("raise AssertionError('Driver executed')\n")
        control = driver.parent / DEFAULT_CONTROL_RELATIVE_PATH
        experiment_name = "adjacent_experiment"
        document["experiment"]["experiment_name"] = experiment_name
        if case != "missing":
            control.parent.mkdir(parents=True)
            control.write_text(json.dumps(document), encoding="utf-8")

    args = [] if case == "canonical" else ["--main", str(driver)]
    if case == "explicit":
        explicit = tmp_path / "explicit" / "control.json"
        explicit.parent.mkdir()
        experiment_name = "explicit_experiment"
        document["experiment"].update(
            experiment_name=experiment_name, base_directory="dataset",
        )
        explicit.write_text(json.dumps(document), encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        args += ["--config", "explicit/control.json"]
        control = explicit
    if case == "different_cwd":
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
    results = tmp_path / "fixture_P.pkl"
    with results.open("wb") as stream:
        for index in range(2):
            pickle.dump(dict(
                rec_n=index, idx_wave=index, acquisition_time_s=float(index),
                forward_evaluated=True, synthetic_waveform=[0., 1.],
            ), stream)
    args += ["--results", str(results)]
    loaded = []
    resolved = []

    def read(path):
        loaded.append(Path(path).resolve())
        return read_control_file(path)

    class ReachedResolver(Exception):
        pass

    def resolve(document, *, control_path):
        result = resolve_experiment(document, control_path=control_path)
        resolved.append(result)
        raise ReachedResolver

    monkeypatch.setattr(experiment, "read_control_file", read)
    monkeypatch.setattr(experiment, "resolve_experiment", resolve)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", [str(exporter), *args])
    if case == "missing":
        with pytest.raises(SystemExit) as exited:
            runpy.run_path(str(exporter), run_name="__main__")
        assert exited.value.code == 2
        assert not resolved
        error = capsys.readouterr().err
        assert "ERRORE:" in error
        assert str(control) in error
    else:
        with pytest.raises(ReachedResolver):
            runpy.run_path(str(exporter), run_name="__main__")
        result, = resolved
        assert result["control_file"] == control
        assert result["experiment_name"] == experiment_name
        assert result["wave_type"] == "_p"
        assert result["uw_files"] == ["fixture_P"]
        if case == "explicit":
            assert result["base_directory"] == control.parent / "dataset"
    assert loaded == [control]


@pytest.mark.parametrize(
    ("global_mode", "local_mode", "density", "error"),
    [
        ("kelvin_voigt_fixed_density", "elastic", 2.2, "elastic seed"),
        ("kelvin_voigt_fixed_density", "kelvin_voigt_fixed_density", None,
         "fixed_gouge_density_g_cm3"),
        ("kelvin_voigt_fixed_density", "kelvin_voigt_variable_density", 5.,
         "outside local density bounds"),
        ("unknown", "kelvin_voigt_fixed_density", None,
         "global_material_mode"),
    ],
)
def test_material_mode_incompatibilities(
    document, global_mode, local_mode, density, error,
):
    document["global_search"]["global_material_mode"] = global_mode
    document["local_inversion"]["local_material_mode"] = local_mode
    if density is not None:
        document["global_search"]["fixed_gouge_density_g_cm3"] = density
    with pytest.raises(ValueError, match=error):
        resolve_experiment(document, control_path=DEFAULT_CONTROL_FILE)


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("axis", ["contrast", "thickness"])
def test_joint_contract_uses_resolved_axes(document, explicit, axis):
    from lab_uw.inversion.parameters import material_selection, settings
    from lab_uw.workflows.continuation import require_global_material
    from lab_uw.workflows.dds import (
        material_search_contract, optional_search_inputs,
    )

    options = document["global_search"]
    options.update(
        joint_kinematic_search_enabled=True,
        velocity_contrast_log_values=[.2, .1],
        gouge_thickness_offset_mm_values=[.15, -.1],
        gouge_thickness_points_per_wavelength=6,
    )
    inherited, key, resolved = (
        ("velocity_contrast_log_values", "joint_kinematic_log_values",
         "log_contrasts") if axis == "contrast" else
        ("gouge_thickness_offset_mm_values",
         "joint_kinematic_offset_mm_values", "offsets_mm")
    )
    if explicit:
        options[key] = [.3, -.2]
    params = resolve_experiment(
        document, control_path=DEFAULT_CONTROL_FILE,
    )["params"]
    inputs = optional_search_inputs(params, "joint_kinematic")
    assert inputs["points_per_wavelength"] == 6
    selected = key if explicit else inherited
    assert inputs[resolved] == sorted([0., *options[selected]])
    contract = material_search_contract(params)
    assert (
        contract["optional_stages"]["joint_kinematic_search_enabled"] == inputs
    )
    row = {
        "global_material_search": contract,
        "local_material_selection": material_selection(settings(params)),
    }
    require_global_material(row, params)
    unchanged = dict(params)
    unchanged[selected] = inputs[resolved][::-1]
    require_global_material(row, unchanged)
    changed = dict(params, **{inherited: [0., .7]})
    if explicit:
        require_global_material(row, changed)
        changed[key] = [.5]
    with pytest.raises(ValueError, match="Global material contract differs"):
        require_global_material(row, changed)
    with pytest.raises(ValueError, match="Global material contract differs"):
        require_global_material(
            row, dict(params, gouge_thickness_points_per_wavelength=8),
        )


def test_grouped_mechanical_modes_use_the_saved_interval(document, tmp_path):
    from lab_uw.execution.selection import resolve_mechanical_interval

    mechanical = document["record_selection"]["mechanical"]
    mechanical["saved_interval_file"] = "interval.json"
    mechanical["mode"] = "choose"
    path = tmp_path / "control.json"

    def resolve(settings):
        return resolve_mechanical_interval(
            None, None, settings, chooser=lambda *_: pytest.fail("Opened GUI"),
        )

    settings = resolve_experiment(document, control_path=path)["params"]
    assert resolve_mechanical_interval(
        None, None, settings["mechanical_selection"],
        chooser=lambda *_: (10., 12.),
    ) == (10., 12.)
    mechanical["mode"] = "reuse"
    settings = resolve_experiment(document, control_path=path)["params"]
    assert resolve(settings["mechanical_selection"]) == (10., 12.)
    mechanical["saved_interval_file"] = "missing.json"
    settings = resolve_experiment(document, control_path=path)["params"]
    with pytest.raises(ValueError, match="Saved mechanical interval not found"):
        resolve(settings["mechanical_selection"])
    mechanical.update(mode="fixed", interval_s=[20., 22.])
    settings = resolve_experiment(document, control_path=path)["params"]
    assert resolve(settings["mechanical_selection"]) == (20., 22.)


@pytest.mark.parametrize(("mode", "enabled", "export_only"), [
    ("off", False, False), ("save_only", True, True), ("run", True, False),
])
def test_grouped_preselection_modes(document, tmp_path, mode, enabled,
                                    export_only):
    group = document["record_selection"]
    group["preselection"]["mode"] = mode
    group["inspection"]["mode"] = "off"
    config = resolve_experiment(document, control_path=tmp_path / "control.json")
    assert config["params"]["adaptive_noise_preselection"]["enabled"] == enabled
    assert config["params"]["adaptive_noise_preselection"]["export_only"] == (
        export_only
    )
    assert not config["params"]["mechanical_selection_inspection"]["enabled"]


def test_grouped_npz_path_is_explicit_and_relative(document, tmp_path):
    group = document["record_selection"]
    group["inspection"]["mode"] = "off"
    group["preselection"].update(mode="from_npz", input_npz="prepared.npz")
    path = tmp_path / "control.json"
    result = resolve_experiment(document, control_path=path)
    assert result["params"]["adaptive_noise_preselection"]["input_npz"] == (
        tmp_path / "prepared.npz"
    )
    with pytest.raises(ValueError, match="input_npz is required"):
        group["preselection"]["input_npz"] = None
        resolve_experiment(document, control_path=path)


def test_format_one_still_loads(document, tmp_path):
    from lab_uw.configuration.experiment import _unpack_record_selection

    # Translate just the fixture to the original serialized layout.
    path = tmp_path / "control.json"
    current = resolve_experiment(document, control_path=path)
    _unpack_record_selection(document)
    document["format_version"] = 1
    document["mechanical_selection"].pop("require_saved_interval")
    old = resolve_experiment(document, control_path=path)
    for key in ("adaptive_noise_preselection", "adaptive_inversion",
                "mechanical_selection_inspection", "wave_difference_diagnostic"):
        assert old["params"][key] == current["params"][key]
