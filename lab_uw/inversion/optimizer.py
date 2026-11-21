"""Projected limited-memory BFGS directions and receiver-only step
searches.

Numerical convergence is independent of the observed noise energy.
Trials
share the exact objective, bounds and forward operator of the local
solver.
This is a safeguarded projected optimizer, not the L-BFGS-B algorithm.
"""

from __future__ import annotations
from copy import deepcopy
import hashlib
import json
import numpy as np

from .parameters import MODES, MaterialCoordinates, parameterization
from .parameters import policy_changes

FIXED_DENSITY_REVISION = 4
VARIABLE_DENSITY_REVISION = 5


def _search_projected(
    optimizer,
    x,
    g,
    current_misfit,
    fields,
    *,
    project,
    evaluate,
    blocks,
    backtrack,
    expand,
    lbfgs_alpha,
    norm_floor,
    diagnostics=None,
):
    """Search the same objective on an admissible projected trial."""
    policy = optimizer.policy
    directional_projection = optimizer._project_direction
    pg = -directional_projection(x, -g)
    useful = max(
        policy["minimum_gain_absolute"],
        policy["minimum_gain_relative"] * float(current_misfit),
    )
    info = dict(
        receiver_calls=0,
        trials=[],
        useful_gain=useful,
        rescue_checked=False,
        projected_gradient_inf=float(np.max(np.abs(pg))),
        method="projected_lbfgs",
    )
    if diagnostics:
        info.update(diagnostics)
    optimizer.last_info = info
    base = dict(
        fields, misfit=float(current_misfit), selected="current", alpha=None
    )
    if (
        info["projected_gradient_inf"]
        <= policy["projected_gradient_tolerance"]
    ):
        info.update(gain=0.0, stationary=True, rescue_checked=True)
        return base

    cache = {}

    def trial(p, alpha, kind):
        xx = project(x + alpha * p)
        delta = xx - x
        key = xx.tobytes()
        if key in cache:
            return cache[key]
        if not np.any(delta):
            return None
        try:
            candidate, objective = evaluate(xx)
            j = float(objective["total"])
        except ValueError as error:
            if "unstable explicit time step" not in str(error):
                raise
            j = np.inf
        info["receiver_calls"] += 1
        info["trials"].append(
            dict(
                direction=kind,
                alpha=float(alpha),
                misfit=j if np.isfinite(j) else None,
            )
        )
        valid = (
            np.isfinite(j)
            and j < current_misfit
            and j <= current_misfit + policy["armijo"] * float(g @ delta)
        )
        cache[key] = (
            dict(candidate, misfit=j, selected=kind, alpha=float(alpha))
            if valid
            else None
        )
        return cache[key]

    def line(p, kind, start=None):
        p = directional_projection(x, p)
        if not np.any(p) or float(g @ p) >= 0:
            return None
        alpha = float(
            start
            if start is not None
            else policy["initial_fraction"]
            / max(np.max(np.abs(p)), norm_floor)
        )
        for _ in range(policy["backtracks"]):
            best = trial(p, alpha, kind)
            if best is not None:
                break
            alpha *= backtrack
        else:
            return None
        for _ in range(policy["expansions"]):
            larger = trial(p, alpha * expand, kind)
            if larger is None or larger["misfit"] >= best["misfit"]:
                break
            best = larger
            alpha *= expand
        return best

    direction = optimizer._direction(x, g)
    chosen = line(direction, "lbfgs", lbfgs_alpha if optimizer.pairs else None)
    if chosen is not None:
        base = chosen
    if float(current_misfit) - base["misfit"] < useful:
        info["rescue_checked"] = True
        directions = [(-g, "gradient_joint")]
        for name, sl in blocks:
            p = np.zeros_like(g)
            p[sl] = -g[sl]
            directions.append((p, "gradient_" + name))
        for p, kind in directions:
            candidate = line(p, kind)
            if candidate is not None and candidate["misfit"] < base["misfit"]:
                base = candidate
        if base["selected"] != "lbfgs":
            optimizer.pairs = []
    optimizer.total_receiver_calls += info["receiver_calls"]
    info.update(
        gain=float(current_misfit) - base["misfit"],
        selected=base["selected"],
        alpha=base["alpha"],
    )
    optimizer.last_alpha = base["alpha"]
    return base


class MaterialOptimizer:
    def __init__(
        self,
        policy,
        velocity,
        damping,
        regions,
        v_lower,
        v_upper,
        active_velocity,
        active_damping,
        resume=None,
    ):
        self.policy = deepcopy(policy)
        self.ii = np.asarray(regions, dtype=int)
        self.active = (bool(active_velocity), bool(active_damping))
        n = len(self.ii)
        self.scales = np.r_[
            np.full(
                n,
                max(
                    float(np.mean(velocity[self.ii])),
                    self.policy["material_scale_floor"],
                ),
            ),
            np.full(
                n,
                max(
                    float(np.mean(damping[self.ii])),
                    self.policy["material_scale_floor"],
                ),
            ),
        ]
        self.lower = np.r_[v_lower[self.ii], np.zeros(n)] / self.scales
        self.upper = np.r_[v_upper[self.ii], np.full(n, np.inf)] / self.scales
        self.pairs = []
        self.previous_x = None
        self.previous_g = None
        self.weak = 0
        self.accepted = 0
        self.last_iteration = 0
        self.reason = None
        self.searches = []
        self.total_receiver_calls = 0
        self.last_alpha = None
        self.last_info = {}
        self.geometry_size = n
        self.migration = None
        if resume:
            self.last_iteration = int(resume.get("last_iteration", 0))
            self.accepted = int(resume.get("accepted", 0))
            if resume.get("optimizer_revision") == 3:
                changes = policy_changes(resume["policy"], self.policy)
                old_reason = resume.get("reason")
                if old_reason in (
                    "projected_gradient_converged",
                    "no_active_parameters",
                    "minimum_useful_gain_reached",
                ):
                    raise ValueError(
                        "Cannot resume an already converged material"
                        " optimizer."
                    )
                if (
                    old_reason == "line_search_stalled_nonstationary"
                    and not changes
                ):
                    raise ValueError(
                        "The previous local search stalled with a nonzero"
                        " projected gradient. The SAME record is pending:"
                        " change an explicit local_optimizer line-search"
                        " parameter or projected-gradient tolerance to attempt"
                        " a scientifically controlled continuation."
                    )
                if resume.get("geometry_size") != n:
                    raise ValueError("Pending optimizer geometry changed.")
                if tuple(resume["active"]) != self.active:
                    raise ValueError(
                        "Pending optimizer active parameters changed."
                    )
                for k in (
                    "scales",
                    "pairs",
                    "previous_x",
                    "previous_g",
                    "weak",
                    "searches",
                    "total_receiver_calls",
                    "last_alpha",
                    "lower",
                    "upper",
                ):
                    setattr(self, k, deepcopy(resume[k]))
                self.active = tuple(resume["active"])
                if changes:
                    # The objective, accepted model, scales and bounds
                    # are unchanged.
                    # Curvature remains valid; old weak-cycle counts do
                    # not certify
                    # convergence under the new tolerances/search
                    # controls.
                    self.pairs = self.pairs[-int(self.policy["memory"]):]
                    self.weak = 0
                    self.migration = {
                        "type": "numerical_policy_change",
                        "changes": changes,
                        "accepted_model_retained": True,
                        "curvature_retained": True,
                        "weak_cycles_reset": True,
                    }
                    print(
                        "Optimizer numerical policy updated: accepted model,"
                        " bounds and curvature retained; weak cycles reset. "
                        + json.dumps(changes, sort_keys=True),
                        flush=True,
                    )
            else:
                raise ValueError(
                    "Unsupported material optimizer checkpoint; "
                    "regenerate the run in a new output folder."
                )
        self.iteration_offset = self.last_iteration
        print(
            "Material optimizer: projected L-BFGS + searched steps; useful"
            f" gain=max({self.policy['minimum_gain_absolute']:.3g},"
            f" {self.policy['minimum_gain_relative']:.3g}*J); noise is not a"
            " convergence test.",
            flush=True,
        )

    def _vector(self, v, a):
        return np.r_[v[self.ii], a[self.ii]] / self.scales

    def _project_direction(self, x, p):
        p = p.copy()
        n = len(self.ii)
        if not self.active[0]:
            p[:n] = 0
        if not self.active[1]:
            p[n:] = 0
        p[
            (x <= self.lower + self.policy["bound_projection_tolerance"])
            & (p < 0)
        ] = 0
        p[
            (x >= self.upper - self.policy["bound_projection_tolerance"])
            & (p > 0)
        ] = 0
        return p

    def _direction(self, x, g):
        if self.previous_x is not None:
            s = x - self.previous_x
            y = g - self.previous_g
            sy = float(s @ y)
            threshold = max(
                self.policy["curvature_absolute_tolerance"],
                self.policy["curvature_relative_tolerance"]
                * np.linalg.norm(s)
                * np.linalg.norm(y),
            )
            accepted_pair = bool(sy > threshold)
            self.last_info.update(
                curvature_sTy=sy,
                curvature_threshold=float(threshold),
                curvature_pair_accepted=accepted_pair,
            )
            if accepted_pair:
                self.pairs.append((s.copy(), y.copy(), 1 / sy))
                self.pairs = self.pairs[-self.policy["memory"]:]
        self.previous_x = x.copy()
        self.previous_g = g.copy()
        q = g.copy()
        alphas = []
        for s, y, rho in reversed(self.pairs):
            alpha = rho * float(s @ q)
            alphas.append(alpha)
            q -= alpha * y
        if self.pairs:
            s, y, rho = self.pairs[-1]
            q *= float(s @ y) / float(y @ y)
        for (s, y, rho), alpha in zip(self.pairs, reversed(alphas)):
            q += s * (alpha - rho * float(y @ q))
        p = self._project_direction(x, -q)
        if (
            not np.all(np.isfinite(p))
            or float(g @ p) >= -self.policy["descent_direction_tolerance"]
        ):
            p = self._project_direction(x, -g)
            self.pairs = []
        return p

    def search(self, v, a, gradient_v, gradient_a, current_misfit, evaluate):
        x = self._vector(v, a)
        g = np.r_[gradient_v[self.ii], gradient_a[self.ii]] * self.scales
        if not np.all(np.isfinite(g)):
            raise RuntimeError(
                "Nonfinite gradient; optimizer cannot certify convergence."
            )
        n = len(self.ii)

        def evaluate_coordinates(xx):
            vv, aa = v.copy(), a.copy()
            vv[self.ii] = xx[:n] * self.scales[:n]
            aa[self.ii] = xx[n:] * self.scales[n:]
            _, _, objective = evaluate(vv, aa)
            return {"velocity": vv, "damping": aa}, objective

        return _search_projected(
            self,
            x,
            g,
            current_misfit,
            dict(velocity=v, damping=a),
            project=lambda xx: np.clip(xx, self.lower, self.upper),
            evaluate=evaluate_coordinates,
            blocks=(
                (("velocity", slice(None, n)), ("damping", slice(n, None)))
                if all(self.active)
                else ()
            ),
            backtrack=self.policy["backtrack_factor"],
            expand=self.policy["expansion_factor"],
            lbfgs_alpha=self.policy["lbfgs_initial_alpha"],
            norm_floor=self.policy["direction_norm_floor"],
        )

    def observe(self, *, accepted, best_misfit, iteration):
        self.last_iteration = int(iteration)
        if accepted:
            self.accepted += 1
        info = deepcopy(self.last_info)
        info.update(
            iteration=int(iteration),
            best_misfit=float(best_misfit),
            accepted=bool(accepted),
        )
        self.searches.append(info)
        # Keep bounded diagnostics in compact checkpoints. The full
        # per-cycle
        # report is also written into the local iteration history.
        self.searches = self.searches[
            -self.policy["checkpoint_search_history"]:
        ]
        # A small positive gain is NOT convergence. In particular,
        # skipped/zero L-BFGS curvature never certifies stationarity.
        self.weak = (
            self.weak + 1
            if info.get("rescue_checked")
            and info["gain"] < info["useful_gain"]
            else 0
        )
        print(
            f"    Optimizer: gain={info['gain']:.6g},"
            f" useful={info['useful_gain']:.6g},"
            f" direction={info.get('selected', 'stationary')}, receiver"
            f" trials={info['receiver_calls']},"
            f" rescue={info['rescue_checked']},"
            f" weak={self.weak}/{self.policy['weak_cycles']}",
            flush=True,
        )
        if info.get("stationary"):
            self.reason = "projected_gradient_converged"
            return True
        if self.weak >= self.policy["weak_cycles"]:
            self.reason = "minimum_useful_gain_reached"
            return True
        return False

    def finish(self, fallback, dc, da, ct, at, noise_level=None):
        reason = self.reason or fallback
        if not any(self.active):
            reason = "no_active_parameters"
        continuation = {
            k: deepcopy(getattr(self, k))
            for k in (
                "policy",
                "scales",
                "pairs",
                "previous_x",
                "previous_g",
                "weak",
                "accepted",
                "last_iteration",
                "reason",
                "searches",
                "total_receiver_calls",
                "last_alpha",
                "geometry_size",
                "active",
                "lower",
                "upper",
            )
        }
        continuation["optimizer_revision"] = 3
        return {
            "reason": reason,
            "converged": (
                reason in (
                    "projected_gradient_converged",
                    "no_active_parameters",
                    "minimum_useful_gain_reached",
                )
            ),
            "optimizer_revision": 3,
            "initial_noise_level_single": noise_level,
            "noise_level_single": noise_level,
            "noise_target": None,
            "minimum_block_gain": None,
            "block_accepted_updates": None,
            "patience_blocks": None,
            "accepted_updates": self.accepted,
            "receiver_trial_calls": self.total_receiver_calls,
            "last_search": deepcopy(self.last_info),
            "migration": self.migration,
            "interpretation": (
                "Numerical convergence after searched directions; not a"
                " global-minimum or noise-significance certificate."
            ),
            "continuation": continuation,
            "step_limits": None,
        }


class ParameterizedOptimizer:
    """Adapter around the unchanged projected L-BFGS/search
    implementation.
    """

    def __init__(
        self,
        policy,
        velocity,
        damping,
        regions,
        v_lower,
        v_upper,
        active_velocity,
        active_damping,
        *,
        density_model=None,
        resume=None,
    ):
        self.mode = parameterization(policy)
        self.coordinates = MaterialCoordinates(
            self.mode, density_model, regions, len(velocity)
        )
        first, second = self.coordinates.encode(velocity, damping)
        lower, upper = self.coordinates.bounds(v_lower, v_upper)
        saved = deepcopy(resume)
        migration = None
        if saved and saved.get("optimizer_revision") in (3, 4):
            old_mode = saved.get(
                "parameterization",
                saved.get("policy", {}).get(
                    "parameterization", "velocity_damping"
                ),
            )
            if old_mode not in MODES:
                raise ValueError("Unknown saved material parameterization.")
            if saved.get(
                "parameterization"
            ) is not None and old_mode != saved.get("policy", {}).get(
                "parameterization", "velocity_damping"
            ):
                raise ValueError(
                    "Saved material coordinates and optimizer policy disagree."
                )
            if (
                saved.get("density_digest") is not None
                and saved["density_digest"] != self.coordinates.density_digest
            ):
                raise ValueError(
                    "Pending optimizer density changed; accepted coordinates"
                    " cannot be reused."
                )
            if (
                saved.get("region_digest") is not None
                and saved["region_digest"] != self.coordinates.region_digest
            ):
                raise ValueError("Pending optimizer update regions changed.")
            if old_mode != self.mode:
                policy_changes(saved["policy"], policy)
                if saved.get("reason") is not None:
                    raise ValueError(
                        "Cannot change coordinates of an already converged"
                        " optimizer."
                    )
                if saved.get("geometry_size") != len(regions) or tuple(
                    saved.get("active", ())
                ) != (bool(active_velocity), bool(active_damping)):
                    raise ValueError(
                        "Pending optimizer geometry or active parameters"
                        " changed."
                    )
                # A sequential continuation may recompute a smaller vmin
                # from
                # the accepted model. Retain the original physical
                # bounds.
                n = len(regions)
                old_scales = np.asarray(saved["scales"], dtype=float)
                old_lower = (
                    np.asarray(saved["lower"], dtype=float) * old_scales
                )
                old_upper = (
                    np.asarray(saved["upper"], dtype=float) * old_scales
                )
                if (
                    old_scales.shape != (2 * n,)
                    or np.any(~np.isfinite(old_scales))
                    or np.any(old_scales <= 0)
                ):
                    raise ValueError(
                        "Invalid saved material coordinate scales."
                    )
                if old_lower.shape != (2 * n,) or old_upper.shape != (2 * n,):
                    raise ValueError(
                        "Invalid saved material coordinate bounds."
                    )
                ii = self.coordinates.regions
                physical_lower, physical_upper = v_lower.copy(), v_upper.copy()
                if old_mode == "modulus_viscosity":
                    physical_lower[ii] = np.sqrt(
                        old_lower[:n] / self.coordinates.density[ii]
                    )
                    physical_upper[ii] = np.sqrt(
                        old_upper[:n] / self.coordinates.density[ii]
                    )
                else:
                    physical_lower[ii], physical_upper[ii] = (
                        old_lower[:n],
                        old_upper[:n],
                    )
                if np.any(old_lower[n:] != 0) or not np.all(
                    np.isposinf(old_upper[n:])
                ):
                    raise ValueError(
                        "Unrecognized saved viscosity bounds; coordinate"
                        " migration refused."
                    )
                lower, upper = self.coordinates.bounds(
                    physical_lower, physical_upper
                )
                migration = {
                    "type": "material_parameterization_change",
                    "from": old_mode,
                    "to": self.mode,
                    "accepted_model_retained": True,
                    "curvature_retained": False,
                    "scales_rebuilt": True,
                    "physical_bounds_retained": True,
                    "weak_cycles_reset": True,
                }
                saved = None
            else:
                # The underlying class implements revision-3 curvature
                # storage;
                # the wrapper owns revision-4 coordinate/density
                # provenance.
                saved["optimizer_revision"] = 3
        self.inner = MaterialOptimizer(
            policy,
            first,
            second,
            regions,
            lower,
            upper,
            active_velocity,
            active_damping,
            resume=saved,
        )
        if migration is not None:
            self.inner.last_iteration = int(resume.get("last_iteration", 0))
            self.inner.iteration_offset = self.inner.last_iteration
            self.inner.accepted = int(resume.get("accepted", 0))
            self.inner.total_receiver_calls = int(
                resume.get("total_receiver_calls", 0)
            )
            self.inner.migration = migration
            print(
                "Material coordinates changed: accepted"
                " velocity/damping/density retained; L-BFGS memory and scales"
                " initialized. "
                + json.dumps(migration, sort_keys=True),
                flush=True,
            )
        names = (
            ("M", "eta")
            if self.mode == "modulus_viscosity"
            else ("velocity", "damping")
        )
        self.names = names
        print(
            f"Local material parameterization: {self.mode}; optimization"
            f" variables={names}; density fixed.",
            flush=True,
        )

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def search(
        self,
        velocity,
        damping,
        gradient_velocity,
        gradient_damping,
        current_misfit,
        evaluate,
    ):
        first, second = self.coordinates.encode(velocity, damping)
        g_first, g_second = self.coordinates.gradients(
            velocity, gradient_velocity, gradient_damping
        )

        def material_evaluate(a, b):
            v, nu = self.coordinates.decode(
                a, b, velocity, damping, self.inner.active
            )
            return evaluate(v, nu)

        result = self.inner.search(
            first, second, g_first, g_second, current_misfit, material_evaluate
        )
        if result["selected"] != "current":
            result["velocity"], result["damping"] = self.coordinates.decode(
                result["velocity"],
                result["damping"],
                velocity,
                damping,
                self.inner.active,
            )
        else:
            result["velocity"], result["damping"] = velocity, damping
        info = self.inner.last_info
        info["parameterization"] = self.mode
        info["optimization_variables"] = list(self.names)
        if self.mode == "modulus_viscosity":
            labels = {
                "gradient_velocity": "gradient_modulus",
                "gradient_damping": "gradient_viscosity",
            }
            result["selected"] = labels.get(
                result["selected"], result["selected"]
            )
            if "selected" in info:
                info["selected"] = labels.get(
                    info["selected"], info["selected"]
                )
            for trial in info.get("trials", []):
                trial["direction"] = labels.get(
                    trial["direction"], trial["direction"]
                )
        return result

    def observe(self, **kwargs):
        return self.inner.observe(**kwargs)

    def finish(self, *args, **kwargs):
        result = self.inner.finish(*args, **kwargs)
        result["optimizer_revision"] = FIXED_DENSITY_REVISION
        result["parameterization"] = self.mode
        result["optimization_variables"] = list(self.names)
        state = result["continuation"]
        state.update(
            optimizer_revision=FIXED_DENSITY_REVISION,
            parameterization=self.mode,
            density_digest=self.coordinates.density_digest,
            region_digest=self.coordinates.region_digest,
        )
        return result


def _digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        b = np.ascontiguousarray(a)
        h.update(str((b.shape, b.dtype.str)).encode())
        h.update(b.tobytes())
    return h.hexdigest()


class DensityOptimizer:
    def __init__(
        self,
        policy,
        velocity,
        damping,
        regions,
        v_lower,
        v_upper,
        active_velocity,
        active_damping,
        *,
        density_model,
        density_regions,
        resume=None,
    ):
        self.policy = deepcopy(policy)
        self.mode = policy["parameterization"]
        self.ii = np.unique(np.asarray(regions, dtype=int))
        self.rr = np.unique(np.asarray(density_regions, dtype=int))
        if not len(self.rr) or not np.all(np.isin(self.rr, self.ii)):
            raise ValueError(
                "Density inversion requires resolved pure gouge nodes within"
                " material regions."
            )
        self.active = (bool(active_velocity), bool(active_damping), True)
        self.rho = np.asarray(density_model, dtype=float).copy()
        self.frozen_v, self.frozen_a = velocity.copy(), damping.copy()
        self.v_lower, self.v_upper = v_lower.copy(), v_upper.copy()
        self.rho_bounds = np.asarray(
            policy["density_bounds_g_cm3"], dtype=float
        )
        lo, hi = self.rho_bounds
        if np.any(self.rho[self.rr] < lo - 1.0e-12) or np.any(
            self.rho[self.rr] > hi + 1.0e-12
        ):
            raise ValueError(
                "Initial gouge density is outside density_bounds_g_cm3; widen"
                " the bounds."
            )
        n, nr = len(self.ii), len(self.rr)
        a, b = self._coefficients(velocity, damping, self.rho)
        self.scales = np.r_[
            np.full(n, max(float(np.mean(a[self.ii])), 1.0e-8)),
            np.full(n, max(float(np.mean(b[self.ii])), 1.0e-8)),
            np.full(nr, float(np.mean(self.rho[self.rr]))),
        ]
        self.pairs = []
        self.previous_x = None
        self.previous_g = None
        self.weak = 0
        self.accepted = 0
        self.last_iteration = 0
        self.reason = None
        self.searches = []
        self.total_receiver_calls = 0
        self.last_alpha = None
        self.last_info = {}
        self.geometry_size = n
        self.migration = None
        self.gradient_rho = None
        self.geometry_digest = _digest(
            self.ii,
            self.rr,
            self.rho[np.setdiff1d(np.arange(len(self.rho)), self.rr)],
        )
        self.last_x = self._vector(velocity, damping)
        if resume:
            if resume.get("optimizer_revision") != VARIABLE_DENSITY_REVISION:
                raise ValueError(
                    "Cannot reuse fixed-density optimizer memory; start"
                    " density inversion in a new folder."
                )
            changed = policy_changes(resume["policy"], policy)
            if resume.get("reason") is not None:
                raise ValueError(
                    "Cannot resume an already converged density optimizer."
                )
            if (
                resume.get("density_geometry_digest") != self.geometry_digest
                or tuple(resume["active"]) != self.active
            ):
                raise ValueError(
                    "Pending density optimizer geometry/active blocks changed."
                )
            # Same-wave restart retains the original bounds and scaling.
            for k in (
                "scales",
                "pairs",
                "previous_x",
                "previous_g",
                "weak",
                "accepted",
                "last_iteration",
                "searches",
                "total_receiver_calls",
                "last_alpha",
                "v_lower",
                "v_upper",
                "last_x",
            ):
                setattr(self, k, deepcopy(resume[k]))
            if not np.allclose(
                self._vector(velocity, damping),
                self.last_x,
                rtol=2.0e-13,
                atol=1.0e-14,
            ):
                raise ValueError(
                    "Pending density optimizer does not match the accepted"
                    " material profiles."
                )
            if changed:
                self.pairs = self.pairs[-policy["memory"]:]
                self.weak = 0
                self.migration = {
                    "type": "numerical_policy_change",
                    "changes": changed,
                    "curvature_retained": True,
                }
        self.iteration_offset = self.last_iteration
        self.names = (
            ("M", "eta", "rho")
            if self.mode == "modulus_viscosity"
            else ("velocity", "damping", "rho")
        )
        print(
            f"Local density inversion: {self.names}; gouge rho in [{lo:g},"
            f" {hi:g}] g/cm^3; metal/mixed densities fixed.",
            flush=True,
        )

    def _coefficients(self, v, a, r):
        return (
            (r * v * v, r * a) if self.mode == "modulus_viscosity" else (v, a)
        )

    def _vector(self, v, a):
        first, second = self._coefficients(v, a, self.rho)
        return (
            np.r_[first[self.ii], second[self.ii], self.rho[self.rr]]
            / self.scales
        )

    def _project(self, x):
        raw = x * self.scales
        n = len(self.ii)
        r = self.rho.copy()
        r[self.rr] = np.clip(raw[2 * n:], *self.rho_bounds)
        first = raw[:n]
        second = np.maximum(raw[n: 2 * n], 0.0)
        if self.mode == "modulus_viscosity":
            lower = r[self.ii] * self.v_lower[self.ii] ** 2
            upper = r[self.ii] * self.v_upper[self.ii] ** 2
            first = np.clip(first, lower, upper)
            if not self.active[0]:
                first = r[self.ii] * self.frozen_v[self.ii] ** 2
            if not self.active[1]:
                second = r[self.ii] * self.frozen_a[self.ii]
        else:
            first = np.clip(
                first, self.v_lower[self.ii], self.v_upper[self.ii]
            )
            if not self.active[0]:
                first = self.frozen_v[self.ii]
            if not self.active[1]:
                second = self.frozen_a[self.ii]
        return np.r_[first, second, r[self.rr]] / self.scales

    def _project_direction(self, x, p):
        return self._project(x + p) - x

    def _decode(self, x, v, a):
        n = len(self.ii)
        raw = self._project(x) * self.scales
        r = self.rho.copy()
        r[self.rr] = raw[2 * n:]
        vv, aa = v.copy(), a.copy()
        if self.mode == "modulus_viscosity":
            vv[self.ii] = np.sqrt(raw[:n] / r[self.ii])
            aa[self.ii] = raw[n: 2 * n] / r[self.ii]
        else:
            vv[self.ii], aa[self.ii] = raw[:n], raw[n: 2 * n]
        if not self.active[0]:
            vv[self.ii] = self.frozen_v[self.ii]
        if not self.active[1]:
            aa[self.ii] = self.frozen_a[self.ii]
        return vv, aa, r

    def set_density_gradient(self, density, gradient):
        self.rho = np.asarray(density, dtype=float).copy()
        self.gradient_rho = np.asarray(gradient, dtype=float).copy()

    def _gradient(self, v, a, gv, ga):
        gr = self.gradient_rho.copy()
        if self.mode == "modulus_viscosity":
            gm = gv / (2 * self.rho * v)
            ge = ga / self.rho
            if self.active[0]:
                gr -= v * gv / (2 * self.rho)
            if self.active[1]:
                gr -= a * ga / self.rho
        else:
            gm, ge = gv.copy(), ga.copy()
        if not self.active[0]:
            gm = np.zeros_like(gm)
        if not self.active[1]:
            ge = np.zeros_like(ge)
        return np.r_[gm[self.ii], ge[self.ii], gr[self.rr]] * self.scales

    def _direction(self, x, g):
        return MaterialOptimizer._direction(self, x, g)

    def search(self, v, a, gradient_v, gradient_a, current_misfit, evaluate):
        x = self._vector(v, a)
        g = self._gradient(v, a, gradient_v, gradient_a)
        if not np.all(np.isfinite(g)):
            raise RuntimeError("Nonfinite three-parameter material gradient.")

        def evaluate_coordinates(xx):
            vv, aa, rr = self._decode(xx, v, a)
            _, _, objective = evaluate(vv, aa, rr)
            return dict(velocity=vv, damping=aa, density=rr, x=xx), objective

        n = len(self.ii)
        blocks = zip(
            self.names,
            (slice(None, n), slice(n, 2 * n), slice(2 * n, None)),
            self.active,
        )
        # These constants are the existing coupled-density search
        # policy.
        base = _search_projected(
            self,
            x,
            g,
            current_misfit,
            dict(velocity=v, damping=a, density=self.rho.copy()),
            project=self._project,
            evaluate=evaluate_coordinates,
            blocks=tuple((name, sl) for name, sl, active in blocks if active),
            backtrack=0.5,
            expand=2,
            lbfgs_alpha=1.0,
            norm_floor=1.0e-30,
            diagnostics=dict(
                parameterization=self.mode,
                optimization_variables=list(self.names),
            ),
        )
        self.last_x = base.pop("x", x).copy()
        if not self.last_info.get("stationary"):
            self.rho = base["density"].copy()
        return base

    def observe(self, **kwargs):
        return MaterialOptimizer.observe(self, **kwargs)

    def finish(self, *args, **kwargs):
        result = MaterialOptimizer.finish(self, *args, **kwargs)
        result.update(
            optimizer_revision=VARIABLE_DENSITY_REVISION,
            parameterization=self.mode,
            optimization_variables=list(self.names),
            density_inverted=True,
            density_bounds_g_cm3=self.rho_bounds.tolist(),
        )
        state = result["continuation"]
        state.update(
            optimizer_revision=VARIABLE_DENSITY_REVISION,
            density_geometry_digest=self.geometry_digest,
            v_lower=self.v_lower.copy(),
            v_upper=self.v_upper.copy(),
            last_x=self.last_x.copy(),
            parameterization=self.mode,
        )
        # The base finish helper records lower/upper for its fixed
        # boxes.
        # Here projection is coupled to rho, so retain physical limits
        # above.
        return result

    @property
    def lower(self):
        return np.r_[
            self.v_lower[self.ii],
            np.zeros(len(self.ii)),
            np.full(len(self.rr), self.rho_bounds[0]),
        ]

    @property
    def upper(self):
        return np.r_[
            self.v_upper[self.ii],
            np.full(len(self.ii), np.inf),
            np.full(len(self.rr), self.rho_bounds[1]),
        ]


def make_optimizer(
    policy,
    *args,
    resume=None,
    density_model=None,
    density_regions=None,
    **kwargs,
):
    if policy and policy.get("invert_density", False):
        return DensityOptimizer(
            policy,
            *args,
            resume=resume,
            density_model=density_model,
            density_regions=density_regions,
            **kwargs,
        )
    if (
        resume
        and resume.get("optimizer_revision") == VARIABLE_DENSITY_REVISION
    ):
        raise ValueError(
            "Cannot resume a density optimizer with invert_density=False; "
            "use a new output folder."
        )
    if not policy or not policy.get("enabled"):
        return None
    return ParameterizedOptimizer(
        policy,
        *args,
        resume=resume,
        density_model=density_model,
        **kwargs,
    )
