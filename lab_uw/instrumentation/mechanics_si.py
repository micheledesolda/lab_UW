"""Previously explored free-face mount with reciprocal external mechanical loading."""

import numpy as np
from . import reference_si as simulate


def free_face_mount(s, G, p, R, *, glue_modulus_Pa=None):
    """Expose applied force on the outer face before eliminating that face.

    All forces are total forces, not stresses. The original assumed electrode
    next to the glue remains; only the outer electrode is mechanically zero.
    Return a,Z,b,dV,dF,cY,cF for the equations in PRELOAD_SENSITIVITY.md.
    Optional glue_modulus_Pa supplies a causal material law evaluated at s;
    the default retains the historical elastic G in GPa exactly.
    """
    A = p["area"]
    wr = 2 * np.pi * p["pzt_series_hz"]
    ce = p["pzt_ce"] * (1 + s / (p["pzt_q"] * wr))
    d = p["pzt_dielectric_tan_delta"]
    eps = p["pzt_eps_s"] * ((1 - d) + 2 * d / (1 + s / wr))
    cd = ce + p["pzt_e15"] ** 2 / eps
    beta = p["pzt_e15"] / eps
    q = s * np.sqrt(p["pzt_density"] / cd)
    fac = A * cd * q / np.sinh(q * p["pzt_thickness"])
    diag = fac * np.cosh(q * p["pzt_thickness"])
    j = p["pzt_thickness"] / eps + s * R * A
    coupling = A * beta * beta / j
    k00, k01 = diag - coupling, -fac + coupling
    g = A * beta / j
    ke = k00 - k01 * k01 / k00
    gold = simulate.passive_layer(
        s, p["gold_thickness"], p["gold_density"], p["gold_shear"]
    )
    glue = simulate.passive_layer(
        s,
        p["glue_thickness"],
        p["glue_density"],
        G * 1e9 if glue_modulus_Pa is None else glue_modulus_Pa,
    )
    stack = gold @ glue
    den = stack[:, 1, 1] + ke * stack[:, 0, 1] / A
    K = (A * stack[:, 1, 0] + ke * stack[:, 0, 0]) / den
    a = -g * (1 + k01 / k00) / den
    b = -k01 / k00 / den
    dV = s / k00 * (g - k01 * stack[:, 0, 1] * a / A)
    dF = s / k00 * (1 - k01 * stack[:, 0, 1] * b / A)
    r = R * A * beta / j
    cY = r * (1 + k01 / k00) / den
    cF = r * s * ((1 + k01 / k00) * stack[:, 0, 1] * b / A - 1 / k00)
    return a, K / s, b, dV, dF, cY, cF


def coupled_transfers(s, me, mo, G, p):
    t = free_face_mount(s, G, p, p["source_resistance"])
    r = free_face_mount(s, G, p, p["receiver_resistance"])
    steel = np.empty((len(s), 2, 2), complex)
    steel[:, 0, 0] = steel[:, 1, 1] = (me + mo) / 2
    steel[:, 0, 1] = steel[:, 1, 0] = (me - mo) / 2
    Z = np.zeros_like(steel)
    Z[:, 0, 0], Z[:, 1, 1] = t[1], r[1]
    Y = np.linalg.solve(np.eye(2) + steel @ Z, steel)
    b = np.column_stack([t[2], r[2]])
    back_Y = b[:, :, None] * Y * b[:, None, :]
    back_Y[:, 0, 0] += t[4]
    back_Y[:, 1, 1] += r[4]
    back_V = b * Y[:, :, 0] * t[0][:, None]
    back_V[:, 0] += t[3]
    out_V = r[5] * Y[:, 1, 0] * t[0]
    out_F = r[5][:, None] * Y[:, 1, :] * b
    out_F[:, 1] += r[6]
    return back_V, back_Y, out_V, out_F
