"""Prepare the local material optimizer without changing its misfit
window.
"""

from copy import deepcopy

import numpy as np

from lab_uw.execution.selection import (
    _levels,
    enabled,
    settings,
)
from lab_uw.inversion.parameters import settings as optimizer_settings
from lab_uw.processing.windows import noise_window, sample_interval_mask


def prepare_local_material(simulation, params):
    """Resolve the numerical policy without record orchestration."""
    from lab_uw.inversion.parameters import parameterization, prepare

    simulation.optimization_policy = None
    simulation.optimization_resume_state = None
    policy = optimizer_settings(params)
    simulation.local_material_parameterization = parameterization(policy)
    prepare(simulation, policy)
    return policy


def configure_local_optimizer(simulation, params):
    """Prepare a DDS record and its optional adaptive stop state."""
    coordinate_policy = prepare_local_material(simulation, params)
    if not enabled(params):
        simulation.optimization_policy = coordinate_policy
        simulation.optimization_resume_state = deepcopy(
            params.get("_adaptive_resume_monitor")
        )
        return
    s = settings(params)
    # A gate mask belongs to the reference comparison, NOT the local
    # solver.
    # Never override simulation.misfit_interval computed by
    # local_refine_waveform.
    signal = sample_interval_mask(
        simulation.misfit_interval, len(simulation.observed_time)
    )
    if hasattr(simulation, "adaptive_noise_mask"):
        noise = simulation.adaptive_noise_mask
    else:
        _, noise = noise_window(
            np.asarray(simulation.observed_time),
            signal,
            {
                "noise_enabled": True,
                "noise_window_us": s["noise_window_us"],
                "noise_end_us": s["noise_end_us"],
            },
        )
    if params.get("_adaptive_reuse", False):
        return
    taper = float(params["local_objective_taper_fraction"])
    ed, en, factor = _levels(
        simulation.observed_waveform,
        signal,
        noise,
        taper,
        s["minimum_signal_energy"],
    )
    b = factor * en / ed
    policy = coordinate_policy
    simulation.optimization_policy = policy
    simulation.optimization_resume_state = deepcopy(
        params.get("_adaptive_resume_monitor")
    )
    simulation.optimization_noise_level = b
    simulation.adaptive_stop_context = (
        "first_reference"
        if params.get("_adaptive_first_reference", False)
        else "new_acquisition"
    )
