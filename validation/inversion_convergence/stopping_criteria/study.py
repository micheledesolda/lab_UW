"""Repeat the fixed-density comparison at e3606e2 in a fresh process."""

import contextlib
import inspect
import json
import os
import subprocess
import sys
import time
from collections import Counter
from copy import deepcopy
from functools import partial
from pathlib import Path

import numpy as np
from test_calibrated_gain import gain_case
from test_effective_surface_modeler import _STF

from lab_uw.inversion import medium_properties as mp
from lab_uw.inversion import optimizer
from lab_uw.inversion.parameters import pure_gouge_indices, settings
from lab_uw.modeling.forward import propagate_receiver_trace
from lab_uw.modeling.modeler import UltrasonicModeler

SOURCE = "e3606e2d5563c9f68a71df27f75d693e351c5530"


def check_source() -> None:
    """Require the reference worktree and the corresponding imported library."""
    current = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if current != SOURCE or not Path(mp.__file__).resolve().is_relative_to(
        Path.cwd() / "lab_uw"
    ):
        raise RuntimeError(f"Run from the root of a clean checkout of {SOURCE}")
    subprocess.run(
        ["git", "diff", "--exit-code", "HEAD", "--", "lab_uw", "tests", "configs"],
        check=True,
    )
    if not __debug__:
        raise RuntimeError("Enable Python assertions for reference validation")


check_source()
B = Path(os.environ["B"])
out = sys.argv[1]
folder = B / out
folder.mkdir(exist_ok=True)
opt, p, source, _ = gain_case.__wrapped__(folder)
stf = source(0.5)[0]


def count(key, fn, *args, **kwargs):
    f = sys._getframe(1)
    while f and f.f_code.co_name != "run_medium_properties_inversion":
        f = f.f_back
    step = f.f_locals.get("iteration", -1) + 1 if f else -1
    counters[step, key] += 1
    return fn(*args, **kwargs)


for key, name in [
    ("F", "finite_difference_1d_kelvin_voigt"),
    ("R", "finite_difference_1d_receiver_trace"),
    ("A", "_differentiate_model"),
]:
    setattr(mp, name, partial(count, key, getattr(mp, name)))


def forward(assembly, cal):
    m = UltrasonicModeler()
    conf = deepcopy(opt)
    conf.update(
        stf_handler=stf if cal else _STF(),
        assembly_dict=assembly,
        minimum_velocity=0.18,
        maximum_velocity=0.65,
        maximum_damping=0.0006,
        normalize_waveform=False,
        source_receiver_config={"interpolation_radius_cells": 4},
    )
    m.forward_simulation(**conf)
    return m


def case(het, cal):
    pp = deepcopy(p)
    pp["local_material_mode"] = "kelvin_voigt_fixed_density"
    pp["local_optimizer"].update(
        parameterization="velocity_damping", density_bounds_g_cm3=[1.8, 3.2]
    )
    policy = settings(pp)
    init = deepcopy(opt["assembly_dict"])
    for i in [1, 2]:
        init.update(
            {
                f"gouge_velocity_{i}": 0.36,
                f"gouge_damping_{i}": 0.0002,
                f"gouge_density_{i}": 2.2,
            }
        )
    init["density_model_enabled"] = True
    target = deepcopy(init)
    for i in [1, 2]:
        target[f"gouge_velocity_{i}"] = 0.348
        target[f"gouge_damping_{i}"] = 0.00033
    m = forward(init, cal)
    truth = forward(target, cal)
    f = truth.velocity_model_handler
    f0 = m.velocity_model_handler
    v, a, r = f.velocity_array, f.damping_array, f.density_array
    ii = mp._material_update_indices("dds", f.idx_dict)
    rr = pure_gouge_indices(f.idx_dict)
    r[:] = f0.density_array
    if het:
        for i in (1, 2):
            jj = f.idx_dict[f"gouge_{i}"]
            z = (-1) ** i * np.linspace(-1.0, 1.0, len(jj))
            v[jj] += 0.012 * z
            a[jj] += 0.00008 * z
    clock = m.sim_time_handler
    y, _ = propagate_receiver_trace(
        num_x=len(v),
        dx=m.grid_handler.dx,
        num_t=clock.num_t,
        dt=clock.dt,
        simulation_time=clock.simulation_time,
        observed_time=m.observed_time,
        source_spatial_function=m.source_handler.spatial_function,
        source_time_function=m.source_handler.time_function,
        receiver_spatial_function=m.receiver_handler.spatial_function,
        velocity_model=v,
        damping_model=a,
        density_model=r,
        boundary_condition="free",
        boundary_impedance=None,
        source_injection="body_force",
        receiver_quantity="velocity",
        store_wavefield=True,
    )
    m.observed_waveform = y * (1.0 if cal else 1.4)
    return m, policy, (v[ii], a[ii], r[rr]), ii, rr


def normerr(x, ref):
    return (
        100 * np.linalg.norm(x - ref) / np.linalg.norm(ref)
        if np.linalg.norm(ref) > 0
        else None
    )


collector = globals().get("collect_state")
counters = Counter()


def snapshot(d, stage):
    global pgop
    if stage == "post" and collector is not None:
        collector(d, d["iteration"] + 1, truth, ii)
    v, a = d["best_velocity_model"], d["best_damping_model"]
    if stage == "init":
        pgop = optimizer.MaterialOptimizer(
            policy, v, a, ii, d["v_lower"], d["v_upper"], True, True
        )
    if stage == "pre":
        gv, ga = d["gradient_vel"], d["gradient_damp"]
    elif stage == "end":
        if not d["updating"]:
            rows[-1]["pg"] = rows[-2]["pg"]
            return
        gv, ga, _ = rawdiff(
            d["self"],
            d["best_wavefield_forward"],
            d["best_synthetic_waveform"],
            d["best_trace_scale"],
            v,
            a,
            d["best_density_model"],
            evaluate_trace=d["evaluate_observation"],
            receiver_spatial=d["best_receiver_spatial_function"],
            invert_density=False,
        )
    if stage in ("pre", "end"):
        g = np.r_[gv[ii], ga[ii]] * pgop.scales
        rows[-1]["pg"] = float(
            np.max(np.abs(pgop._project_direction(pgop._vector(v, a), -g)))
        )
        return
    info = (
        d["material_optimizer"].last_info
        if stage != "init" and d["material_optimizer"]
        else {}
    )
    if info:
        assert rows[-1]["pg"] == info["projected_gradient_inf"]
    ac = int(stage != "init" and d["trial_was_accepted"])
    calls = [sum(k for (it, w), k in counters.items() if w == key) for key in "FRA"]
    acc = ac + (rows[-1]["accepted"] if rows else 0)
    rows.append(
        dict(
            case=out,
            mode=mode,
            iteration=len(rows),
            cpu=time.process_time() - start,
            J=float(d["best_misfit"]),
            c=normerr(v[ii], truth[0]),
            nu=normerr(a[ii], truth[1]),
            accepted=acc,
            rejected_iterations=len(rows) - acc,
            discarded_trials=(calls[1] if mode != "alt" else len(rows)) - acc,
            F=calls[0],
            R=calls[1],
            A=calls[2],
            solves=sum(calls),
            gain=info.get("gain"),
            useful=info.get("useful_gain"),
            rescue=info.get("rescue_checked"),
            selected=info.get("selected"),
            invalid=sum(t["misfit"] is None for t in info.get("trials", [])),
        )
    )


rawdiff = mp._differentiate_model.args[1]
src = inspect.getsource(mp.run_medium_properties_inversion)
for key, stage in [
    ("    for iteration in range(n_iterations):", "init"),
    (
        "        if material_optimizer is not None:\n            if invert_density:",
        "pre",
    ),
    (
        "        if material_optimizer is not None:\n"
        "            local_iteration_history",
        "post",
    ),
    (
        "    if material_optimizer is not None:\n        self.local_stop_diagnostics",
        "end",
    ),
]:
    assert src.count(key) == 1
    src = src.replace(
        key,
        " " * (len(key) - len(key.lstrip()))
        + 'snapshot(locals(),"'
        + stage
        + '")\n'
        + key,
    )
mp.snapshot = snapshot
exec(src, mp.__dict__)
het, cal, gamma = {"F0": (0, 0, 0), "H0": (1, 0, 0), "F1": (1, 1, 1), "HC0": (1, 1, 0)}[
    out
]
with open(folder / "log", "w") as stream, contextlib.redirect_stdout(stream):
    pro = case(het, cal)
    for mode, n in [
        ("warm", 1),
        ("base", 40),
        ("x10", 40),
        ("x100", 40),
        ("x1000", 40),
        ("alt", 220),
        ("off", 40),
    ]:
        if collector is not None and mode != "off":
            continue
        m, policy, truth, ii, rr = deepcopy(pro)
        if mode == "off":
            policy["weak_cycles"] = n + 1
        if mode.startswith("x"):
            for k in ("minimum_gain_absolute", "minimum_gain_relative"):
                policy[k] /= int(mode[1:])
        if mode != "alt":
            m.optimization_policy = policy
        rows = []
        counters.clear()
        start = time.process_time()
        m.run_local_inversion(
            n_iterations=n,
            update_strategy="alternating" if mode == "alt" else "material_search",
            dc_max_start=0.0072,
            da_max_start=0.00001,
            dc_threshold=0.000072,
            da_threshold=0.0000001,
            reduce_factor=2.0,
            misfit_threshold=1e-8,
            amplitude_scale_mode="profiled",
            spectral_gamma=gamma,
            objective_taper_fraction=0.0,
            enable_plotting=False,
            retain_wavefield=False,
        )
        rows[-1]["stop"] = (m.local_stop_diagnostics or {}).get(
            "reason", "cap" if len(rows) == n + 1 else "step_limits"
        )
        assert rows[-1]["J"] == m.misfit
        (folder / mode).write_text(json.dumps(rows, default=float))
