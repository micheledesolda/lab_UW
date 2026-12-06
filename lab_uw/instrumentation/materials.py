"""Previously explored causal ceramic and uniform adhesive laws, in SI."""

import numpy as np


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
