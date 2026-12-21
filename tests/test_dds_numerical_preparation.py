"""Numerical DDS entry points and their process boundary."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from test_effective_surface_modeler import _STF, _assembly

from lab_uw.modeling.geometry import (
    extended_dds_velocity_limits,
    legacy_dds_velocity_limits,
    predict_event_windows,
)
from lab_uw.workflows.dds import run_dds_forward


@pytest.mark.parametrize("fallback", [None, False, 0])
def test_velocity_policies_resolve_each_limit(fallback):
    assembly = _assembly(0.3)
    assembly["embedding_mode"] = "legacy_stack"
    assembly["side1_params"].update(pzt_velocity_p=0.6)

    assert extended_dds_velocity_limits({}, assembly) == (0.3, 0.6)
    assert extended_dds_velocity_limits(
        {"min_velocity2simulate": fallback, "max_velocity2simulate": 0.7},
        assembly,
    ) == (0.3, 0.7)
    assert legacy_dds_velocity_limits(assembly, 0.4, fallback) == (0.4, 0.6)
    assert legacy_dds_velocity_limits(assembly, fallback, 0.5) == (0.3, 0.5)
    assert legacy_dds_velocity_limits({}, ".4", ".5") == (0.4, 0.5)
    assert legacy_dds_velocity_limits(
        {},
        ".4",
        ".5",
        cast_configured=False,
    ) == (".4", ".5")
    assert extended_dds_velocity_limits(
        {"min_velocity2simulate": 0.4, "max_velocity2simulate": 0.5},
        assembly,
    ) == (0.3, 0.6)


@pytest.mark.parametrize("wave_type", ["_p", "_s"])
def test_importable_forward_preserves_field_and_scaling_contract(wave_type):
    time = np.arange(0., 12., .025)
    stf = _STF()
    assembly = _assembly(.24)
    assembly.update(
        wave_type=wave_type, gouge_thickness_1=.05, gouge_thickness_2=.05,
    )
    for key in ("side1_params", "central_params", "side2_params"):
        assembly[key]["velocity_s"] = assembly[key]["velocity_p"] * .6

    arrivals = predict_event_windows(assembly, [np.nan, .24], wave_type)
    first, last = arrivals["direct"]
    assert first == last
    window = np.flatnonzero((time >= first - .3) & (time <= last + 2.))
    params = dict(
        absorbing=False, frequency_cutoff=2.,
        embedding_mode="effective_surface", boundary_condition="free",
        source_injection="body_force", receiver_quantity="velocity",
        source_receiver_config={"interpolation_radius_cells": 4},
    )
    options = dict(
        velocity_limits=extended_dds_velocity_limits(params, assembly),
        maximum_damping=0.0002,
        points_per_wavelength=8,
        enable_plotting=False,
        plot_output_path=None,
        spectral_gamma=0.0,
    )
    incident = run_dds_forward(
        assembly,
        np.zeros_like(time),
        time,
        stf,
        window,
        params,
        fixed_trace_scale=1.0,
        **options,
    )
    assert incident.wavefield_forward is None
    assert incident.trace_scale == 1.0
    assert np.any(incident.synthetic_waveform[window])
    requested = run_dds_forward(
        assembly,
        2 * incident.synthetic_waveform,
        time,
        stf,
        window,
        params,
        fixed_trace_scale=2.0,
        store_wavefield=True,
        **options,
    )
    assert requested.wavefield_forward is not None
    assert requested.trace_scale == pytest.approx(2.)
    assert requested.misfit == pytest.approx(0., abs=1e-16)
    np.testing.assert_array_equal(
        requested.grid_handler.spatial_axis,
        incident.grid_handler.spatial_axis,
    )


def test_import_and_cli_leave_the_process_policy_at_the_right_boundary(
    tmp_path,
):
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(root))
    env.pop("MPLBACKEND", None)
    env.pop("NUMBA_THREADING_LAYER", None)
    code = """
import os
from pathlib import Path
import sys
import runpy
import matplotlib

matplotlib.use("svg")
sys.path.insert(0, str(Path(sys.argv[1]).parent))
fixture = runpy.run_path(sys.argv[1])
for wave_type in ("_p", "_s"):
    fixture["test_importable_forward_preserves_field_and_scaling_contract"](
        wave_type,
    )
assert "local_optimization_FWI_velocity_1D" not in sys.modules
import local_optimization_FWI_velocity_1D
assert matplotlib.get_backend().lower() == "svg"
assert "MPLBACKEND" not in os.environ
assert "NUMBA_THREADING_LAYER" not in os.environ
assert not list(Path.cwd().iterdir())
"""
    subprocess.run(
        [sys.executable, "-c", code, str(Path(__file__).resolve())],
        cwd=tmp_path, env=env, check=True,
    )
    # Check CLI policy before importing the numerical stack.
    command = """
import os
import runpy
import sys

def check_startup(event, args):
    if event == "import" and args[0] == "numpy":
        assert os.environ["MPLBACKEND"] == "Agg"
        assert os.environ["NUMBA_THREADING_LAYER"] == "workqueue"
        print("numerical startup configured")

sys.addaudithook(check_startup)
driver = sys.argv[1]
sys.argv = [driver, "--validate-config"]
runpy.run_path(driver, run_name="__main__")
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            command,
            str(root / "local_optimization_FWI_velocity_1D.py"),
        ],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "numerical startup configured" in result.stdout
    assert "Valid control file" in result.stdout
    assert not list(tmp_path.iterdir())


def test_block_densities_require_metadata():
    from lab_uw.modeling.geometry import with_common_gouge_density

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
