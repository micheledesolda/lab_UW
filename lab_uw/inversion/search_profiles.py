"""Profile homogeneous search scores in rho, M and eta, without new
forwards.

Input units follow lab_uw: rho g/cm3, v cm/us, nu cm2/us. Output is SI.
The interpolant is linear in the ORIGINAL search coordinates (rho,v,nu).
The nuisance parameter is minimized over its original sampled nodes. No
extrapolation, confidence intervals, or new amplitude calibration is
used.
"""

from __future__ import annotations
import numpy as np
from scipy.interpolate import RegularGridInterpolator

REVISION = 1


def constitutive_rows(results):
    rows = []
    for source in results:
        row = dict(source)
        rho = float(row["gouge_density_g_cm3"])
        v = float(row["gouge_velocity"])
        nu = float(row["gouge_damping"])
        if not all(np.isfinite([rho, v, nu])) or rho <= 0 or v <= 0 or nu < 0:
            raise ValueError(
                "Material search requires finite rho>0, v>0, nu>=0."
            )
        row.update(
            rho_kg_m3=rho * 1000.0,
            velocity_m_s=v * 1.0e4,
            nu_m2_s=nu * 100.0,
            modulus_Pa=rho * v * v * 1.0e11,
            viscosity_Pa_s=rho * nu * 1.0e5,
        )
        rows.append(row)
    if not rows:
        raise ValueError("The material search table is empty.")
    return rows


class NativeGrid:
    """Strict multilinear interpolation; missing cells are not filled.
    """

    def __init__(self, rows, metric):
        self.axes = tuple(
            np.unique([r[k] for r in rows])
            for k in ["gouge_density_g_cm3", "gouge_velocity", "gouge_damping"]
        )
        if int(np.prod([len(a) for a in self.axes])) > 2_000_000:
            raise ValueError(
                "Search table is too sparse for a Cartesian profile map; use a"
                " regular native grid."
            )
        self.grid = np.full(tuple(len(a) for a in self.axes), np.nan)
        for row in rows:
            value = float(row[metric])
            if not np.isfinite(value):
                continue
            idx = tuple(
                int(np.searchsorted(a, row[k]))
                for a, k in zip(
                    self.axes,
                    ["gouge_density_g_cm3", "gouge_velocity", "gouge_damping"],
                )
            )
            old = self.grid[idx]
            self.grid[idx] = min(value, old) if np.isfinite(old) else value
        if not np.any(np.isfinite(self.grid)):
            raise ValueError(f"No finite scores for {metric}.")
        self.origin = np.array([a[0] for a in self.axes])
        self.scale = np.array(
            [
                a[-1] - a[0] if len(a) > 1 else max(abs(a[0]), 1.0)
                for a in self.axes
            ]
        )
        normalized = tuple(
            (a - o) / s for a, o, s in zip(self.axes, self.origin, self.scale)
        )
        self.interpolator = RegularGridInterpolator(
            normalized,
            self.grid,
            method="linear",
            bounds_error=False,
            fill_value=np.nan,
        )

    def __call__(self, points):
        points = np.asarray(points, float)
        shape = points.shape[:-1]
        q = points.reshape(-1, 3).copy()
        # Only roundoff-sized boundary overshoots are snapped to the
        # grid.
        nearest = []
        exact = np.ones(len(q), dtype=bool)
        for j, a in enumerate(self.axes):
            i = np.searchsorted(a, q[:, j])
            i = np.clip(i, 0, len(a) - 1)
            previous = np.maximum(i - 1, 0)
            use_previous = abs(q[:, j] - a[previous]) < abs(q[:, j] - a[i])
            i[use_previous] = previous[use_previous]
            tol = (
                64
                * np.finfo(float).eps
                * np.maximum(abs(a[i]), np.finfo(float).tiny)
            )
            on_node = abs(q[:, j] - a[i]) <= tol
            q[on_node, j] = a[i[on_node]]
            exact &= on_node
            nearest.append(i)
        values = np.asarray(self.interpolator((q - self.origin) / self.scale))
        # Exact nodes remain valid next to missing cells (0*NaN must not
        # erase them).
        if np.any(exact):
            values[exact] = self.grid[tuple(i[exact] for i in nearest)]
        return values.reshape(shape)


def _display_axis(values, best, count=64, zero_allowed=False):
    values = np.asarray(values, float)
    lo, hi = float(np.min(values)), float(np.max(values))
    if lo == hi:
        return np.array([lo])
    positive = values[values > 0]
    if lo == 0 and zero_allowed:
        sampled = np.r_[0.0, np.geomspace(float(np.min(positive)), hi, count)]
    else:
        sampled = np.geomspace(lo, hi, count)
    return np.unique(np.r_[sampled, lo, hi, best])


def _reduce(values, nuisance):
    valid = np.isfinite(values)
    safe = np.where(valid, values, np.inf)
    which = np.argmin(safe, axis=-1)
    count = valid.sum(axis=-1)
    score = np.take_along_axis(safe, which[..., None], axis=-1)[..., 0]
    selected = np.asarray(nuisance)[which]
    score[count == 0] = np.nan
    selected[count == 0] = np.nan
    return score, selected, count


def make_profiles(results, metric="waveform_shape_misfit"):
    rows = constitutive_rows(results)
    finite = [r for r in rows if np.isfinite(float(r[metric]))]
    if not finite:
        raise ValueError(f"No finite candidate scores for {metric}.")
    best = min(finite, key=lambda r: float(r[metric]))
    native = NativeGrid(rows, metric)
    rho, v, nu = native.axes
    M = _display_axis([r["modulus_Pa"] for r in rows], best["modulus_Pa"])
    eta = _display_axis(
        [r["viscosity_Pa_s"] for r in rows],
        best["viscosity_Pa_s"],
        zero_allowed=True,
    )
    # Preserve exact per-density minima, rather than losing the sampled
    # valley
    # to the arbitrary display mesh. Remaining pixels still use
    # interpolation.
    density_minima = [
        min(
            (r for r in finite if r["gouge_density_g_cm3"] == density),
            key=lambda r: float(r[metric]),
        )
        for density in rho
        if any(r["gouge_density_g_cm3"] == density for r in finite)
    ]
    M = np.unique(np.r_[M, [r["modulus_Pa"] for r in density_minima]])
    eta = np.unique(np.r_[eta, [r["viscosity_Pa_s"] for r in density_minima]])
    profiles = []
    # y=rho, x=M. For each rho, minimizing eta is equivalent to
    # minimizing native nu.
    if len(rho) > 1 and len(M) > 1:
        xx, yy = np.meshgrid(M, rho)
        points = np.stack(
            np.broadcast_arrays(
                yy[..., None],
                np.sqrt(xx[..., None] / (yy[..., None] * 1.0e11)),
                nu[None, None, :],
            ),
            axis=-1,
        )
        score, argmin, support = _reduce(native(points), nu)
        profiles.append(
            dict(
                name="rho_M",
                x=M,
                y=rho * 1000.0,
                score=score,
                nuisance_at_min=argmin * yy * 1.0e5,
                support_count=support,
                nuisance_total=len(nu),
                x_key="modulus_Pa",
                y_key="rho_kg_m3",
                nuisance_key="viscosity_Pa_s",
            )
        )
    # y=rho, x=eta; minimize over the native velocity nodes.
    if len(rho) > 1 and len(eta) > 1:
        xx, yy = np.meshgrid(eta, rho)
        points = np.stack(
            np.broadcast_arrays(
                yy[..., None],
                v[None, None, :],
                xx[..., None] / (yy[..., None] * 1.0e5),
            ),
            axis=-1,
        )
        score, argmin, support = _reduce(native(points), v)
        profiles.append(
            dict(
                name="rho_eta",
                x=eta,
                y=rho * 1000.0,
                score=score,
                nuisance_at_min=argmin**2 * yy * 1.0e11,
                support_count=support,
                nuisance_total=len(v),
                x_key="viscosity_Pa_s",
                y_key="rho_kg_m3",
                nuisance_key="modulus_Pa",
            )
        )
    # y=eta, x=M; minimize over the sampled density nodes, without
    # extrapolation.
    if len(M) > 1 and len(eta) > 1:
        xx, yy = np.meshgrid(M, eta)
        points = np.stack(
            np.broadcast_arrays(
                rho[None, None, :],
                np.sqrt(xx[..., None] / (rho[None, None, :] * 1.0e11)),
                yy[..., None] / (rho[None, None, :] * 1.0e5),
            ),
            axis=-1,
        )
        score, argmin, support = _reduce(native(points), rho)
        profiles.append(
            dict(
                name="M_eta",
                x=M,
                y=eta,
                score=score,
                nuisance_at_min=argmin * 1000.0,
                support_count=support,
                nuisance_total=len(rho),
                x_key="modulus_Pa",
                y_key="viscosity_Pa_s",
                nuisance_key="rho_kg_m3",
            )
        )
    for p in profiles:
        p["delta"] = p["score"] - float(best[metric])
        finite_delta = p["delta"][np.isfinite(p["delta"])]
        if len(finite_delta) and min(finite_delta) < -1.0e-9 * max(
            1.0, abs(float(best[metric]))
        ):
            raise AssertionError(
                "Interpolation created a score below every evaluated"
                " candidate."
            )
        p["delta"] = np.maximum(p["delta"], 0.0)
    return rows, best, profiles, native


def joint_misfit_grid(results):
    log_contrasts = np.unique(
        [item["log_contrast"] for item in results]
    ).astype(float)
    offsets_mm = np.unique(
        [item["thickness_offset_mm"] for item in results]
    ).astype(float)
    misfit_grid = np.full((offsets_mm.size, log_contrasts.size), np.nan)
    contrast_index = {
        value: index for index, value in enumerate(log_contrasts)
    }
    offset_index = {value: index for index, value in enumerate(offsets_mm)}
    for item in results:
        row = offset_index[item["thickness_offset_mm"]]
        column = contrast_index[item["log_contrast"]]
        misfit_grid[row, column] = item["misfit"]

    return log_contrasts, offsets_mm, misfit_grid
