"""Coupled material and density constraints in the projected optimizer."""

from __future__ import annotations

import hashlib
from copy import deepcopy
from functools import partial

import numpy as np

from .parameters import policy_changes
from .projected import MaterialOptimizer, _check_resume, _search_projected

VARIABLE_DENSITY_REVISION = 5
COUPLED_PROJECTION = "scaled_modulus_density_polygon_v1"


def _project_polygon(u, v, a, b, low, high):
    """Project scaled (modulus, density) pairs onto a*r <= m <= b*r.

    At the nearest admissible density, clipping the modulus already solves
    the problem if the input is feasible or the nearest face has constant
    density. Compare with both sloping segments, including their vertices.
    """
    r = np.clip(v, low, high)
    m = np.clip(u, a * r, b * r)
    distance = np.hypot(m - u, r - v)
    for slope in (a, b):
        t = np.clip((slope * u + v) / (1 + slope**2), low, high)
        candidate = np.hypot(slope * t - u, t - v)
        closer = candidate < distance
        r = np.where(closer, t, r)
        m = np.where(closer, slope * t, m)
        distance = np.minimum(distance, candidate)
    return m, r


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
        self.projection_revision = (
            COUPLED_PROJECTION
            if self.mode == "modulus_viscosity" and self.active[0]
            else None
        )
        self.rho = np.asarray(density_model, dtype=float).copy()
        self.frozen_v, self.frozen_a = velocity.copy(), damping.copy()
        self.v_lower, self.v_upper = v_lower.copy(), v_upper.copy()
        self.rho_bounds = np.asarray(policy["density_bounds_g_cm3"], dtype=float)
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
        self.fixed_first, self.fixed_second = a.copy(), b.copy()
        self.last_x = self._vector(self.frozen_v, self.frozen_a)
        if resume:
            self._restore(resume)
        self.iteration_offset = self.last_iteration
        self.names = (
            ("M", "eta", "rho")
            if self.mode == "modulus_viscosity"
            else ("velocity", "damping", "rho")
        )

    def _restore(self, resume):
        """Verify geometry and the accepted state before restoring curvature."""
        if resume.get("optimizer_revision") != VARIABLE_DENSITY_REVISION:
            raise ValueError(
                "Cannot reuse fixed-density optimizer memory; start"
                " density inversion in a new folder."
            )
        if resume.get("projection_revision") != self.projection_revision:
            raise ValueError("Incompatible modulus-density projection revision")
        changed = policy_changes(resume["policy"], self.policy)
        _check_resume(resume.get("reason"), changed)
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
        self._restore_fixed_fields(resume)
        if not np.allclose(
            self._vector(self.frozen_v, self.frozen_a),
            self.last_x,
            rtol=2.0e-13,
            atol=1.0e-14,
        ):
            raise ValueError(
                "Pending density optimizer does not match the accepted"
                " material profiles."
            )
        if changed:
            self.pairs = self.pairs[-self.policy["memory"] :]
            self.weak = 0
            self.migration = {
                "type": "numerical_policy_change",
                "changes": changed,
                "curvature_retained": True,
            }

    def _restore_fixed_fields(self, resume):
        """Keep exact frozen coordinates across repeated density restarts."""
        if self.mode != "modulus_viscosity":
            return
        for i, field in enumerate((self.fixed_first, self.fixed_second)):
            if self.active[i]:
                continue
            saved = resume.get(("fixed_modulus", "fixed_viscosity")[i])
            if (
                saved is None
                and i == 1
                and self.policy.get("material_mode") == "elastic"
            ):
                # Revision 5 elastic checkpoints implicitly fixed eta at zero.
                saved = np.zeros(len(self.rr))
            if np.shape(saved) != self.rr.shape or not np.allclose(
                saved, field[self.rr], rtol=2e-13, atol=0
            ):
                raise ValueError("Incompatible frozen constitutive field")
            field[self.rr] = saved

    def _coefficients(self, v, a, r):
        return (r * v * v, r * a) if self.mode == "modulus_viscosity" else (v, a)

    def _vector(self, v, a):
        first, second = self._coefficients(v, a, self.rho)
        # Avoid round trips through sqrt(M/rho) and eta/rho on frozen axes.
        if self.mode == "modulus_viscosity":
            if not self.active[0]:
                first[self.rr] = self.fixed_first[self.rr]
            if not self.active[1]:
                second[self.rr] = self.fixed_second[self.rr]
        return np.r_[first[self.ii], second[self.ii], self.rho[self.rr]] / self.scales

    def _project(self, x):
        raw = x * self.scales
        n = len(self.ii)
        r = self.rho.copy()
        lo, hi = self.rho_bounds
        constitutive = self.mode == "modulus_viscosity"
        if constitutive and not self.active[0]:
            # M fixed: velocity bounds also constrain admissible density.
            M = self.fixed_first[self.rr]
            lo = np.maximum(lo, M / self.v_upper[self.rr] ** 2)
            hi = np.minimum(hi, M / self.v_lower[self.rr] ** 2)
            if np.any(lo > hi):
                raise ValueError("Infeasible density bounds at fixed modulus")
        r[self.rr] = np.clip(raw[2 * n :], lo, hi)
        lower, upper = self.v_lower[self.ii], self.v_upper[self.ii]
        if constitutive:
            lower = r[self.ii] * lower**2
            upper = r[self.ii] * upper**2
        first = (
            np.clip(raw[:n], lower, upper)
            if self.active[0]
            else self.fixed_first[self.ii]
        )
        second = (
            np.maximum(raw[n : 2 * n], 0.0)
            if self.active[1]
            else self.fixed_second[self.ii]
        )
        result = np.r_[first, second, r[self.rr]] / self.scales
        if self.projection_revision:
            # Only pure gouge nodes have both coordinates free. Use the
            # original trial, never the box-clipped point, for the metric.
            i = np.searchsorted(self.ii, self.rr)
            sr = self.scales[2 * n :]
            ratio = sr / self.scales[i]
            result[i], result[2 * n :] = _project_polygon(
                x[i],
                x[2 * n :],
                ratio * self.v_lower[self.rr] ** 2,
                ratio * self.v_upper[self.rr] ** 2,
                lo / sr,
                hi / sr,
            )
        return result

    def _project_direction(self, x, p):
        return self._project(x + p) - x

    def _decode(self, x, v, a):
        n = len(self.ii)
        # Decode the exact feasible point used for the cache and Armijo test.
        raw = x * self.scales
        r = self.rho.copy()
        r[self.rr] = raw[2 * n :]
        vv, aa = v.copy(), a.copy()
        if self.mode == "modulus_viscosity":
            vv[self.ii] = np.sqrt(raw[:n] / r[self.ii])
            aa[self.ii] = raw[n : 2 * n] / r[self.ii]
        else:
            vv[self.ii], aa[self.ii] = raw[:n], raw[n : 2 * n]

        if not self.active[0]:
            vv[self.ii] = self.frozen_v[self.ii]
            if self.mode == "modulus_viscosity":
                vv[self.rr] = np.sqrt(self.fixed_first[self.rr] / r[self.rr])
        if not self.active[1]:
            aa[self.ii] = self.frozen_a[self.ii]
            if self.mode == "modulus_viscosity":
                aa[self.rr] = self.fixed_second[self.rr] / r[self.rr]
        return vv, aa, r

    def set_density_gradient(self, density, gradient):
        self.rho = np.asarray(density, dtype=float).copy()
        self.gradient_rho = np.asarray(gradient, dtype=float).copy()

    def _gradient(self, v, a, gv, ga):
        gr = self.gradient_rho.copy()
        if self.mode == "modulus_viscosity":
            gm = gv / (2 * self.rho * v)
            ge = ga / self.rho
            gr -= v * gv / (2 * self.rho)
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

    def _evaluate(self, v, a, evaluate, xx):
        vv, aa, rr = self._decode(xx, v, a)
        _, _, objective = evaluate(vv, aa, rr)
        return dict(velocity=vv, damping=aa, density=rr, x=xx), objective

    def search(self, v, a, gradient_v, gradient_a, current_misfit, evaluate):
        x = self._vector(v, a)
        g = self._gradient(v, a, gradient_v, gradient_a)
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
            evaluate=partial(self._evaluate, v, a, evaluate),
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
        if self.projection_revision:
            # selected labels the originating direction. Projection can
            # also move another active coordinate on a sloping boundary.
            increments = (self.last_x - x) * self.scales
            self.last_info["increment_inf"] = {
                name: float(np.max(np.abs(values)))
                for name, values in zip(self.names, np.split(increments, [n, 2 * n]))
            }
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
        if self.projection_revision:
            state["projection_revision"] = self.projection_revision
            result["projection_revision"] = self.projection_revision
        state.update(
            optimizer_revision=VARIABLE_DENSITY_REVISION,
            density_geometry_digest=self.geometry_digest,
            v_lower=self.v_lower.copy(),
            v_upper=self.v_upper.copy(),
            last_x=self.last_x.copy(),
            parameterization=self.mode,
        )
        if self.mode == "modulus_viscosity":
            if not self.active[0]:
                state["fixed_modulus"] = self.fixed_first[self.rr].copy()
            if not self.active[1]:
                state["fixed_viscosity"] = self.fixed_second[self.rr].copy()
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
