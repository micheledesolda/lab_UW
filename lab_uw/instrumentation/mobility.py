"""Elastic slab mobility in (m/s)/N for external forces along one tangent."""

import numpy as np
from numpy.polynomial.legendre import leggauss

from . import equations


def slab_mobility(
    s: np.ndarray, properties: dict, propagation: str, quadrature: dict | None = None
) -> np.ndarray:
    """Return (frequency, face, face) on the right-hand Laplace contour in 1/s."""
    s = np.asarray(s, complex)
    if s.ndim != 1 or not np.isfinite(s).all() or np.any(s.real <= 0):
        raise ValueError("Require finite frequencies with positive Laplace shift")
    if propagation == "plane_wave":
        # F = A mu (-u'(0), u'(L)), v = s u. Parity eigenvalues of
        # [[coth(q), csch(q)], [csch(q), coth(q)]] are coth(q/2), tanh(q/2).
        t = np.tanh(s * properties["steel_thickness"] / (2 * properties["steel_cs"]))
        z = properties["steel_density"] * properties["steel_cs"] * properties["area"]
        return equations.mobility_matrix(1 / (z * t), t / z)
    if propagation != "finite_aperture" or quadrature is None:
        raise ValueError("Specify plane_wave or finite_aperture with quadrature")
    ref = equations.Reference.natural(properties)
    g = equations.slab_groups(properties, ref)
    step = quadrature["dk_per_m"]
    limit = quadrature["kmax_per_m"]
    angles = quadrature["angles"]
    if not (0 < step <= limit < np.inf and isinstance(angles, int) and angles > 0):
        raise ValueError("Invalid radial or angular quadrature")
    even, odd = projected_mobility(
        s / ref.omega, g, step * ref.length, limit * ref.length, angles
    )
    return equations.mobility_matrix(even, odd) / ref.mechanical_impedance


def laplace_axis(frequency_hz: np.ndarray, fft: dict) -> np.ndarray:
    """Positive-frequency contour in inverse seconds, including the shifted DC bin."""
    return fft["laplace_sigma"] + 2j * np.pi * np.asarray(frequency_hz)


def frequency_axis(fft: dict) -> np.ndarray:
    """Leading positive-frequency FFT bins including DC, in Hz."""
    n = fft["nfft"]
    dt = fft["dt_ns"] * 1e-9
    cutoff = fft["cutoff_Hz"]
    if (
        not isinstance(n, int)
        or n < 2
        or not (0 < dt < np.inf and 0 < cutoff <= 0.5 / dt)
    ):
        raise ValueError("Invalid FFT sampling or cutoff")
    f = np.fft.rfftfreq(n, dt)
    return f[f <= cutoff]


def steel_parities(p, kappa, g):
    rho = g["rho_steel"]
    mu = rho * g["cs_steel"] ** 2
    qp = np.sqrt(kappa * kappa + p * p / g["cp_steel"] ** 2)
    qs = np.sqrt(kappa * kappa + p * p / g["cs_steel"] ** 2)
    tp = np.tanh(qp * g["ell_steel"] / 2)
    ts = np.tanh(qs * g["ell_steel"] / 2)
    dd = 2 * mu * kappa * kappa + rho * p * p
    cc = 4 * mu * mu * kappa * kappa * qp * qs
    even = 0.5 * (rho * p * p * qs / (dd * dd * ts - cc * tp) + 1 / (mu * qs * ts))
    odd = 0.5 * (rho * p * p * qs / (dd * dd / ts - cc / tp) + ts / (mu * qs))
    return even, odd


def aperture_weight(kappa, side, angles):
    x, w = leggauss(angles)
    az = (x + 1) * np.pi / 8
    result = np.zeros_like(kappa)
    for phi, weight in zip(az, w / 2):
        result += (
            weight
            * np.sinc(kappa * side * np.cos(phi) / (2 * np.pi)) ** 2
            * np.sinc(kappa * side * np.sin(phi) / (2 * np.pi)) ** 2
        )
    return result


def projected_mobility(p, g, dkappa, kappamax, angles):
    """Same vector-slab quadrature; all arguments and outputs dimensionless."""
    kappa = np.linspace(0, kappamax, int(round(kappamax / dkappa)) + 1)
    weight = kappa * aperture_weight(kappa, g["side"], angles)
    even = np.empty_like(p)
    odd = np.empty_like(p)
    for start in range(0, len(p), 32):
        stop = min(start + 32, len(p))
        ee, oo = steel_parities(p[start:stop, None], kappa[None, :], g)
        even[start:stop] = (
            g["area"]
            * p[start:stop]
            / (2 * np.pi)
            * np.trapezoid(ee * weight, kappa, axis=1)
        )
        odd[start:stop] = (
            g["area"]
            * p[start:stop]
            / (2 * np.pi)
            * np.trapezoid(oo * weight, kappa, axis=1)
        )
    return even, odd
