"""Scaled material coordinates and admissible sets on a propagation grid."""

from __future__ import annotations

import hashlib

import numpy as np

from .parameters import MODES

FIXED_DENSITY_REVISION = 4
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


class MaterialCoordinates:
    """Map physical (c, nu, rho) to scaled optimization coordinates.

    The first two blocks use the material mask. An active density block
    uses its own subset of nodes. All fields are in DDS-native units.
    """

    def __init__(
        self,
        *,
        parameterization: str,
        active_parameters: tuple[str, ...],
        velocity: np.ndarray,
        damping: np.ndarray,
        density: np.ndarray | None,
        regions: np.ndarray,
        density_regions: np.ndarray | None,
        velocity_bounds: tuple[np.ndarray, np.ndarray],
        density_bounds: tuple[float, float] | None,
        scale_floor: float,
        projection_tolerance: float,
    ):
        if parameterization not in MODES:
            raise ValueError("Invalid material parameterization")
        self.mode = parameterization
        self.active_parameters = active_parameters
        self.variable_density = "rho" in active_parameters
        self.constitutive = self.mode == "modulus_viscosity"
        axes = ("M", "eta") if self.constitutive else ("c", "nu")
        names = axes if self.constitutive else ("velocity", "damping")
        self.names = (*names, "rho") if self.variable_density else names
        if set(active_parameters) - {*axes, "rho"} or len(
            set(active_parameters)
        ) != len(active_parameters):
            raise ValueError("Invalid active material coordinates")
        self.active = tuple(k in active_parameters for k in axes)
        if self.variable_density:
            self.active += (True,)
        self.tolerance = projection_tolerance
        self.v_lower, self.v_upper = (a.copy() for a in velocity_bounds)
        self._geometry(regions, density_regions, density, len(velocity), density_bounds)
        self.projection_revision = (
            COUPLED_PROJECTION
            if self.constitutive and self.variable_density and self.active[0]
            else None
        )
        self.fixed_first, self.fixed_second = (
            value.copy()
            for value in self._coefficients(velocity, damping, self.density)
        )
        n = len(self.regions)
        self.scales = np.concatenate(
            [
                np.full(n, max(float(np.mean(field[self.regions])), scale_floor))
                for field in (self.fixed_first, self.fixed_second)
            ]
        )
        if self.variable_density:
            self.scales = np.r_[
                self.scales,
                np.full(
                    len(self.density_regions),
                    np.mean(self.density[self.density_regions]),
                ),
            ]
        self.lower, self.upper = self._bounds(self.v_lower, self.v_upper)
        self.last_x = self.encode(velocity, damping, self.density)

    def _geometry(self, regions, density_regions, density, size, density_bounds):
        if self.variable_density and (density is None or density_regions is None):
            raise ValueError(
                "Density inversion requires a profile and pure gouge nodes"
            )
        self.regions = np.asarray(regions, dtype=int).copy()
        if self.regions.ndim != 1 or not self.regions.size:
            raise ValueError("Material update regions must be a nonempty index vector.")
        if np.any(self.regions < 0) or np.any(self.regions >= size):
            raise ValueError("Material update region is outside the model.")
        if density is None:
            if self.constitutive:
                raise ValueError(
                    "modulus_viscosity requires the current density profile."
                )
            density = np.ones(size)
        self.density = np.asarray(density, dtype=float).copy()
        if (
            self.density.shape != (size,)
            or np.any(~np.isfinite(self.density))
            or np.any(self.density <= 0)
        ):
            raise ValueError(
                "Material density must be a positive finite vector matching the model."
            )

        self.density_regions = np.array([], dtype=int)
        if not self.variable_density:
            return
        self.regions = np.unique(self.regions)
        self.density_regions = np.unique(np.asarray(density_regions, dtype=int))
        if not len(self.density_regions) or not np.all(
            np.isin(self.density_regions, self.regions)
        ):
            raise ValueError(
                "Density inversion requires pure gouge nodes within material regions"
            )
        self.rho_bounds = np.asarray(density_bounds, dtype=float)
        lo, hi = self.rho_bounds
        if np.any(self.density[self.density_regions] < lo - 1e-12) or np.any(
            self.density[self.density_regions] > hi + 1e-12
        ):
            raise ValueError("Initial gouge density is outside density_bounds_g_cm3")
        self.geometry_digest = _digest(
            self.regions,
            self.density_regions,
            np.delete(self.density, self.density_regions),
        )

    def _bounds(self, lower, upper):
        ii = self.regions
        n = len(ii)
        if self.constitutive and (
            np.any(lower[ii] <= 0) or np.any(upper[ii] < lower[ii])
        ):
            raise ValueError(
                "Modulus coordinates require positive ordered velocity bounds"
            )
        if self.variable_density:
            # Revision 5 stores physical bounds. Coupled constraints are
            # evaluated at the trial density rather than cached as boxes.
            return (
                np.r_[
                    lower[ii],
                    np.zeros(n),
                    np.full(len(self.density_regions), self.rho_bounds[0]),
                ],
                np.r_[
                    upper[ii],
                    np.full(n, np.inf),
                    np.full(len(self.density_regions), self.rho_bounds[1]),
                ],
            )
        if self.constitutive:
            lower = self.density * lower**2
            upper = self.density * upper**2
        return np.r_[lower[ii], np.zeros(n)] / self.scales, np.r_[
            upper[ii], np.full(n, np.inf)
        ] / self.scales

    def _coefficients(self, v, a, r):
        if not self.constitutive:
            return v, a
        # Keep the original operation order in both checkpoint families.
        return (r * v * v if self.variable_density else r * v**2), r * a

    def encode(
        self, velocity: np.ndarray, damping: np.ndarray, density: np.ndarray
    ) -> np.ndarray:
        """Pack the selected fields preserving exact inactive coordinates."""
        first, second = self._coefficients(velocity, damping, density)
        if not self.active[0]:
            first = self.fixed_first
        if not self.active[1]:
            second = self.fixed_second
        return (
            np.r_[
                first[self.regions], second[self.regions], density[self.density_regions]
            ]
            / self.scales
        )

    def gradient(
        self,
        velocity: np.ndarray,
        damping: np.ndarray,
        density: np.ndarray,
        gradient_velocity: np.ndarray,
        gradient_damping: np.ndarray,
        gradient_density: np.ndarray | None,
    ) -> np.ndarray:
        """Pull the physical gradient back before masking inactive axes."""
        gv, ga = gradient_velocity, gradient_damping
        gr = np.empty(0)
        if self.variable_density:
            if gradient_density is None:
                raise ValueError("Missing density gradient")
            gr = gradient_density.copy()
        if self.constitutive:
            if self.variable_density:
                gr -= velocity * gv / (2 * density)
                gr -= damping * ga / density
            gv, ga = gv / (2 * density * velocity), ga / density
        if not self.active[0]:
            gv = np.zeros_like(gv)
        if not self.active[1]:
            ga = np.zeros_like(ga)
        return (
            np.r_[gv[self.regions], ga[self.regions], gr[self.density_regions]]
            * self.scales
        )

    def project(self, x: np.ndarray) -> np.ndarray:
        """Return the feasible trial point in scaled coordinates."""
        if not self.variable_density:
            point = np.clip(x, self.lower, self.upper)
            n = len(self.regions)
            if not self.active[0]:
                point[:n] = self.fixed_first[self.regions] / self.scales[:n]
            if not self.active[1]:
                point[n:] = self.fixed_second[self.regions] / self.scales[n:]
            return point
        raw = x * self.scales
        n = len(self.regions)
        r = self.density.copy()
        lo, hi = self.rho_bounds
        if self.constitutive and not self.active[0]:
            # M fixed: velocity bounds also constrain admissible density.
            M = self.fixed_first[self.density_regions]
            lo = np.maximum(lo, M / self.v_upper[self.density_regions] ** 2)
            hi = np.minimum(hi, M / self.v_lower[self.density_regions] ** 2)
            if np.any(lo > hi):
                raise ValueError("Infeasible density bounds at fixed modulus")
        r[self.density_regions] = np.clip(raw[2 * n :], lo, hi)
        lower, upper = self.v_lower[self.regions], self.v_upper[self.regions]
        if self.constitutive:
            lower = r[self.regions] * lower**2
            upper = r[self.regions] * upper**2
        first = (
            np.clip(raw[:n], lower, upper)
            if self.active[0]
            else self.fixed_first[self.regions]
        )
        second = (
            np.maximum(raw[n : 2 * n], 0.0)
            if self.active[1]
            else self.fixed_second[self.regions]
        )
        result = np.r_[first, second, r[self.density_regions]] / self.scales
        if self.projection_revision:
            # Only pure gouge nodes have both coordinates free. Use the
            # original trial, never the box-clipped point, for the metric.
            i = np.searchsorted(self.regions, self.density_regions)
            sr = self.scales[2 * n :]
            ratio = sr / self.scales[i]
            result[i], result[2 * n :] = _project_polygon(
                x[i],
                x[2 * n :],
                ratio * self.v_lower[self.density_regions] ** 2,
                ratio * self.v_upper[self.density_regions] ** 2,
                lo / sr,
                hi / sr,
            )
        return result

    def project_direction(self, x: np.ndarray, p: np.ndarray) -> np.ndarray:
        """Keep the original box tangent and density gradient-mapping conventions."""
        if self.variable_density:
            return self.project(x + p) - x
        p = p.copy()
        n = len(self.regions)
        if not self.active[0]:
            p[:n] = 0
        if not self.active[1]:
            p[n:] = 0
        p[(x <= self.lower + self.tolerance) & (p < 0)] = 0
        p[(x >= self.upper - self.tolerance) & (p > 0)] = 0
        return p

    def decode(
        self,
        x: np.ndarray,
        velocity: np.ndarray,
        damping: np.ndarray,
        density: np.ndarray,
    ) -> tuple[np.ndarray, ...]:
        """Unpack the projected point for the physical forward operator."""
        ii = self.regions
        n = len(ii)
        raw = x * self.scales
        r = density.copy()
        r[self.density_regions] = raw[2 * n :]
        v, nu = velocity.copy(), damping.copy()
        if self.active[0]:
            v[ii] = raw[:n]
        if self.active[1]:
            nu[ii] = raw[n : 2 * n]
        if self.constitutive:
            if self.active[0] and (np.any(~np.isfinite(v[ii])) or np.any(v[ii] <= 0)):
                raise ValueError("Trial modulus must be positive and finite.")
            if self.active[1] and (np.any(~np.isfinite(nu[ii])) or np.any(nu[ii] < 0)):
                raise ValueError("Trial viscosity must be non-negative and finite.")
            self._physical_fields(v, nu, r)
        return (v, nu, r) if self.variable_density else (v, nu)

    def _physical_fields(self, v, nu, r):
        if self.active[0]:
            v[self.regions] = np.sqrt(v[self.regions] / r[self.regions])
        else:
            v[self.density_regions] = np.sqrt(
                self.fixed_first[self.density_regions] / r[self.density_regions]
            )
        if self.active[1]:
            nu[self.regions] /= r[self.regions]
        else:
            nu[self.density_regions] = (
                self.fixed_second[self.density_regions] / r[self.density_regions]
            )

    def current_fields(self, v: np.ndarray, a: np.ndarray) -> dict:
        """Return the unchanged physical fields for a rejected search."""
        fields = dict(velocity=v, damping=a)
        if self.variable_density:
            fields["density"] = self.density.copy()
        return fields

    def accept(self, point: np.ndarray, density: np.ndarray | None) -> None:
        """Publish the confirmed point and its matching physical density."""
        if self.variable_density and density is None:
            raise ValueError("Missing accepted density")
        self.last_x, self.density = (
            point.copy(),
            self.density if density is None else density.copy(),
        )

    def recovery_blocks(self) -> tuple:
        """Return the historical block order and diagnostic labels."""
        if not self.variable_density and not all(self.active):
            return ()
        n = len(self.regions)
        blocks = (slice(None, n), slice(n, 2 * n), slice(2 * n, None))
        names = self.names
        if not self.variable_density and self.constitutive:
            names = ("modulus", "viscosity")
        return tuple(
            (name, sl) for name, sl, active in zip(names, blocks, self.active) if active
        )

    def increments(self, x: np.ndarray, trial_x: np.ndarray) -> dict:
        """Report actual changes after coupled projection."""
        if not self.projection_revision:
            return {}
        n = len(self.regions)
        change = (trial_x - x) * self.scales
        norms = {
            name: float(np.max(np.abs(values)))
            for name, values in zip(self.names, np.split(change, [n, 2 * n]))
        }
        return {"increment_inf": norms}

    @property
    def density_digest(self) -> str:
        return hashlib.sha256(
            np.asarray(self.density, dtype="<f8").tobytes()
        ).hexdigest()

    @property
    def region_digest(self) -> str:
        return hashlib.sha256(
            np.asarray(self.regions, dtype="<i8").tobytes()
        ).hexdigest()

    def _saved_coordinates(self, saved):
        """Check model and update-region identity before using saved coordinates."""
        old_mode = saved.get(
            "parameterization",
            saved.get("policy", {}).get("parameterization", "velocity_damping"),
        )
        if old_mode not in MODES:
            raise ValueError("Unknown saved material parameterization.")
        if saved.get("parameterization") is not None and old_mode != saved.get(
            "policy", {}
        ).get("parameterization", "velocity_damping"):
            raise ValueError(
                "Saved material coordinates and optimizer policy disagree."
            )
        if (
            saved.get("density_digest") is not None
            and saved["density_digest"] != self.density_digest
        ):
            raise ValueError(
                "Pending optimizer density changed; accepted coordinates"
                " cannot be reused."
            )
        if (
            saved.get("region_digest") is not None
            and saved["region_digest"] != self.region_digest
        ):
            raise ValueError("Pending optimizer update regions changed.")
        return old_mode

    def _migrate_bounds(self, saved, old_mode):
        """Recover physical limits before a controlled coordinate change."""
        v_lower, v_upper = self.v_lower, self.v_upper
        if saved.get("reason") is not None:
            raise ValueError(
                "Cannot change coordinates of an already converged optimizer."
            )
        if (
            saved.get("geometry_size") != len(self.regions)
            or tuple(saved.get("active", ())) != self.active
        ):
            raise ValueError("Pending optimizer geometry or active parameters changed.")

        n = len(self.regions)
        old_scales = np.asarray(saved["scales"], dtype=float)
        old_lower = np.asarray(saved["lower"], dtype=float) * old_scales
        old_upper = np.asarray(saved["upper"], dtype=float) * old_scales
        if (
            old_scales.shape != (2 * n,)
            or np.any(~np.isfinite(old_scales))
            or np.any(old_scales <= 0)
        ):
            raise ValueError("Invalid saved material coordinate scales.")
        if old_lower.shape != (2 * n,) or old_upper.shape != (2 * n,):
            raise ValueError("Invalid saved material coordinate bounds.")
        ii = self.regions
        physical_lower, physical_upper = v_lower.copy(), v_upper.copy()
        if old_mode == "modulus_viscosity":
            physical_lower[ii] = np.sqrt(old_lower[:n] / self.density[ii])
            physical_upper[ii] = np.sqrt(old_upper[:n] / self.density[ii])
        else:
            physical_lower[ii], physical_upper[ii] = (
                old_lower[:n],
                old_upper[:n],
            )
        if np.any(old_lower[n:] != 0) or not np.all(np.isposinf(old_upper[n:])):
            raise ValueError(
                "Unrecognized saved viscosity bounds; coordinate migration refused."
            )
        lower, upper = self._bounds(physical_lower, physical_upper)
        return lower, upper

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
                and resume["policy"].get("material_mode") == "elastic"
            ):
                # Revision 5 elastic checkpoints implicitly fixed eta at zero.
                saved = np.zeros(len(self.density_regions))
            if np.shape(saved) != self.density_regions.shape or not np.allclose(
                saved, field[self.density_regions], rtol=2e-13, atol=0
            ):
                raise ValueError("Incompatible frozen constitutive field")
            field[self.density_regions] = saved

    def restore(self, saved: dict) -> str | None:
        """Validate coordinate identity and restore the original scaling."""
        if tuple(saved["active"]) != self.active:
            raise ValueError("Pending optimizer geometry or active parameters changed")
        if saved.get("projection_revision") != self.projection_revision:
            raise ValueError("Incompatible modulus-density projection revision")
        revision = saved.get("optimizer_revision")
        if self.variable_density:
            self._restore_density(saved)
        else:
            if revision not in (3, FIXED_DENSITY_REVISION) or saved.get(
                "geometry_size"
            ) != len(self.regions):
                raise ValueError("Incompatible fixed-density optimizer checkpoint")
            old_mode = self._saved_coordinates(saved)
            if old_mode != self.mode:
                self.lower, self.upper = self._migrate_bounds(saved, old_mode)
                return old_mode
            self.lower = saved["lower"].copy()
            self.upper = saved["upper"].copy()
            self.scales = saved["scales"].copy()
        return None

    def _restore_density(self, saved):
        if (
            saved.get("optimizer_revision") != VARIABLE_DENSITY_REVISION
            or saved.get("density_geometry_digest") != self.geometry_digest
        ):
            raise ValueError(
                "Pending density optimizer geometry/active blocks changed."
            )
        self.v_lower = saved["v_lower"].copy()
        self.v_upper = saved["v_upper"].copy()
        self.lower, self.upper = self._bounds(self.v_lower, self.v_upper)
        self.scales = saved["scales"].copy()
        self._restore_fixed_fields(saved)
        initial = (
            np.r_[
                self.fixed_first[self.regions],
                self.fixed_second[self.regions],
                self.density[self.density_regions],
            ]
            / self.scales
        )
        self.last_x = saved["last_x"].copy()
        if not np.allclose(initial, self.last_x, rtol=2e-13, atol=1e-14):
            raise ValueError(
                "Density optimizer does not match accepted material profiles."
            )

    def checkpoint(self) -> dict:
        """Export only coordinate-owned identity, bounds and fields."""
        state = dict(
            scales=self.scales.copy(),
            active=self.active,
            lower=self.lower.copy(),
            upper=self.upper.copy(),
            geometry_size=len(self.regions),
            parameterization=self.mode,
        )
        if not self.variable_density:
            state.update(
                optimizer_revision=FIXED_DENSITY_REVISION,
                density_digest=self.density_digest,
                region_digest=self.region_digest,
            )
            return state
        if self.projection_revision:
            state["projection_revision"] = self.projection_revision
        state.update(
            optimizer_revision=VARIABLE_DENSITY_REVISION,
            density_geometry_digest=self.geometry_digest,
            v_lower=self.v_lower.copy(),
            v_upper=self.v_upper.copy(),
            last_x=self.last_x.copy(),
        )
        if self.constitutive:
            if not self.active[0]:
                state["fixed_modulus"] = self.fixed_first[self.density_regions].copy()
            if not self.active[1]:
                state["fixed_viscosity"] = self.fixed_second[
                    self.density_regions
                ].copy()
        return state

    def diagnostics(self) -> dict:
        """Describe the optimized variables and numerical projection."""
        result = dict(
            parameterization=self.mode,
            optimization_variables=list(self.names),
            optimizer_revision=FIXED_DENSITY_REVISION,
        )
        if self.variable_density:
            result.update(
                optimizer_revision=VARIABLE_DENSITY_REVISION,
                density_inverted=True,
                density_bounds_g_cm3=self.rho_bounds.tolist(),
            )
        if self.projection_revision:
            result["projection_revision"] = self.projection_revision
        return result
