"""Reciprocal electrical visibility of the added passive lateral coordinates.

Same source, no independent modal voltage. The same charge D drives every
visible mode; its motion feeds back into the existing voltage equation.
Couplings are normalized by the original static (shear, charge) energy Hessian,
so the total added compliance budget preserves positive stored energy.
"""

import numpy as np

from . import equations as nd
from . import lateral as mechanical
from . import coupled as mount_pair


def coefficients(g, modes):
    frequency = np.asarray(modes["frequency_hat"], float)
    weight = np.asarray(modes["compliance_weights"], float)
    quality = np.broadcast_to(np.asarray(modes["quality"], float), frequency.shape)
    if (
        weight.shape != frequency.shape
        or np.any(weight < 0)
        or np.sum(weight) >= 1
        or np.any(frequency <= 0)
        or np.any(quality <= 0)
    ):
        raise ValueError("Invalid passive modal parameters")
    eps_dc = g["eps0"] * (1 + g["loss_delta"])
    beta = g["gamma"] / eps_dc
    k = (g["ce0"] + g["gamma"] ** 2 / eps_dc) / g["ell_p"]
    block = np.array([[k, -beta], [-beta, g["ell_p"] / eps_dc]])
    factor = np.linalg.cholesky(block)
    angle = np.broadcast_to(
        np.asarray(modes["overlap_angle_rad"], float), frequency.shape
    )
    direction = np.array([np.cos(angle), np.sin(angle)]) * np.sqrt(weight)
    mass = np.full(len(frequency), g["rho_p"] * g["ell_p"] / 2)
    stiffness = mass * frequency**2
    damping = mass * frequency / quality
    coupling = (factor @ direction) * np.sqrt(stiffness)
    return mass, damping, stiffness, coupling, block, direction


def condensed_coefficients(p, g, modes):
    mass, damping, stiffness, coupling, _, _ = coefficients(g, modes)
    denominator = p[:, None] ** 2 * mass + p[:, None] * damping + stiffness
    gq, hq = coupling
    dk = -np.sum(gq * gq / denominator, axis=1)
    dbeta = np.sum(gq * hq / denominator, axis=1)
    delectric = -np.sum(hq * hq / denominator, axis=1)
    return dk, dbeta, delectric


def mount(p, g, modes):
    off, diag, eps, beta = nd.piezo_stiffness(p, g)
    dk, dbeta, delectric = condensed_coefficients(p, g, modes)
    off, diag, beta = off + dk, diag + dk, beta + dbeta
    ze, drive, read = nd.circuit(p, g)
    jj = g["ell_p"] / eps + delectric + p * ze
    electrical = beta * beta / jj
    k00, k01, gg = diag - electrical, -off + electrical, beta / jj
    top = k00 if "backing_impedance" not in g else k00 + p * g["backing_impedance"]
    ke = k00 - k01 * k01 / top
    layers = nd.stack(p, g)
    denominator = layers[:, 1, 1] + ke * layers[:, 0, 1]
    stiffness = (layers[:, 1, 0] + ke * layers[:, 0, 0]) / denominator
    common = gg * (1 + k01 / top) / denominator
    return dict(
        force=-common,
        receive=ze * common,
        impedance=stiffness / p,
        drive=drive,
        read=read,
    )


def condensed(p, mobility, transmitter, receiver, modes_tx, modes_rx=None):
    if modes_rx is None:
        modes_rx = modes_tx
    tx, rx = mount(p, transmitter, modes_tx), mount(p, receiver, modes_rx)
    zt, zr = tx["impedance"], rx["impedance"]
    den = (1 + zt * mobility[:, 0, 0]) * (
        1 + zr * mobility[:, 1, 1]
    ) - zt * zr * mobility[:, 0, 1] * mobility[:, 1, 0]
    return (
        tx["drive"] * rx["read"] * tx["force"] * rx["receive"] * mobility[:, 1, 0] / den
    )


def matrix(p, mobility, transmitter, receiver, modes_tx, modes_rx=None):
    if modes_rx is None:
        modes_rx = modes_tx
    original, rhs0 = mount_pair.matrix(p, mobility, transmitter, receiver)
    n_tx = len(modes_tx["frequency_hat"])
    n_rx = len(modes_rx["frequency_hat"])
    size = 14 + n_tx + n_rx
    a = np.zeros((len(p), size, size), complex)
    rhs = np.zeros((len(p), size), complex)
    a[:, :14, :14] = original
    rhs[:, :14] = rhs0
    start = 14
    for j, g, modes in [(0, transmitter, modes_tx), (1, receiver, modes_rx)]:
        mass, damping, stiffness, coupling, _, _ = coefficients(g, modes)
        gq, hq = coupling
        for k in range(len(mass)):
            q = start + k
            a[:, 4 + j, q] = -gq[k]
            a[:, 6 + j, q] = gq[k]
            a[:, 8 + j, q] = -hq[k]
            a[:, q, 2 + j] = -gq[k]
            a[:, q, 4 + j] = gq[k]
            a[:, q, 8 + j] = hq[k]
            a[:, q, q] = mass[k] * p * p + damping[k] * p + stiffness[k]
        start += len(mass)
    return a, rhs


def full_state(p, mobility, transmitter, receiver, modes_tx, modes_rx=None):
    a, rhs = matrix(p, mobility, transmitter, receiver, modes_tx, modes_rx)
    return np.linalg.solve(a, rhs[..., None])[..., 0]
