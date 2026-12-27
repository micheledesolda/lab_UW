"""Previously explored causal ceramic and uniform adhesive laws, in SI."""

import numpy as np
from scipy.optimize import brentq


def ceramic_modulus(s, props, law):
    wr = 2 * np.pi * props["pzt_series_hz"]
    c0, quality = props["pzt_ce"], props["pzt_q"]
    if law == "operational":
        return c0 * (1 + s / (quality * wr))
    if law == "causal_constant_Q":
        alpha = 2 / np.pi * np.arctan(1 / quality)
        return c0 * (s / wr) ** alpha / np.cos(np.pi * alpha / 2)
    raise ValueError(law)


def modulus(s, p):
    """Analytic constitutive law at complex Laplace s, not only at i omega."""
    s = np.asarray(s, complex)
    if p["law"] == "elastic":
        return np.full(s.shape, p["G_reference_Pa"], dtype=complex)
    if p["law"] == "kelvin_voigt":
        return p["G_reference_Pa"] + s * p["viscosity_Pa_s"]
    if p["law"] == "zener":
        st = s * p["relaxation_time_s"]
        return p["G_relaxed_Pa"] + (p["G_unrelaxed_Pa"] - p["G_relaxed_Pa"]) * st / (
            1 + st
        )
    raise ValueError(f"Unknown law {p['law']}")


def shear_constants(
    relative_permittivity: float, d15: float, k15: float
) -> tuple[float, ...]:
    """Return clamped permittivity, elastic moduli and unsigned e15 in SI."""
    eps_t = relative_permittivity * 8.8541878128e-12
    if not (0 < k15 < 1 and eps_t > 0 and d15 > 0):
        raise ValueError("Invalid shear ceramic parameters")
    eps_s = eps_t * (1 - k15 * k15)
    ce = k15 * k15 * eps_t / d15**2
    cd = ce / (1 - k15 * k15)
    e15 = np.sqrt((cd - ce) * eps_s)
    return eps_s, ce, cd, e15


def _series_residual(x, coupling_squared):
    return np.tan(x) / x - 1 / coupling_squared


def shear_series_root(coupling_squared: float) -> float:
    """First nondimensional short-circuit resonance on the reference bracket."""
    return brentq(_series_residual, 0.01, 1.56, args=(coupling_squared,))
