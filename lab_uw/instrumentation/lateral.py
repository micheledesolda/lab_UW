"""Passive reduced lateral coordinates coupled to the existing thickness shear.

No output filter or independent voltage source is added. Each modal coordinate
couples reciprocally to x = u_top-u_bottom on its PZT. Uniform electrical drive
continues to enter through the original piezoelectric equations. Frequencies,
modal loss and overlap strengths are effective parameters, not a 2-D eigenmode
calculation. Orthogonal lateral coordinates do not change nominal density.
"""

import numpy as np

from . import equations as nd
from . import coupled as mount_pair


def modal_coefficients(g, modes):
    frequency = np.asarray(modes["frequency_hat"], float)
    weight = np.asarray(modes["compliance_weights"], float)
    quality = np.broadcast_to(np.asarray(modes["quality"], float), frequency.shape)
    if frequency.ndim != 1 or weight.shape != frequency.shape:
        raise ValueError("Incompatible lateral-mode arrays")
    if (
        np.any(frequency <= 0)
        or np.any(quality <= 0)
        or np.any(weight < 0)
        or np.sum(weight) >= 1
    ):
        raise ValueError(
            "Positive frequencies/losses and sum of coupling weights < 1 required"
        )
    # Modal coordinate normalization: cosine-like zero-mean lateral motion,
    # effective areal mass rho*h/2. Rescaling this coordinate changes g but
    # leaves the condensed observable invariant.
    mass = np.full(len(frequency), g["rho_p"] * g["ell_p"] / 2)
    stiffness = mass * frequency**2
    damping = mass * frequency / quality
    static_shear = g["ce0"] / g["ell_p"]
    coupling = np.sqrt(static_shear * stiffness * weight)
    return mass, damping, stiffness, coupling


def correction(p, g, modes):
    mass, damping, stiffness, coupling = modal_coefficients(g, modes)
    if not len(mass) or not np.any(coupling):
        return np.zeros_like(p, dtype=complex)
    denominator = p[:, None] ** 2 * mass + p[:, None] * damping + stiffness
    return -np.sum(coupling**2 / denominator, axis=1)


def mount(p, g, modes):
    off, diag, eps, beta = nd.piezo_stiffness(p, g)
    delta = correction(p, g, modes)
    off, diag = off + delta, diag + delta
    ze, drive, read = nd.circuit(p, g)
    jj = g["ell_p"] / eps + p * ze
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
    denominator = (1 + zt * mobility[:, 0, 0]) * (
        1 + zr * mobility[:, 1, 1]
    ) - zt * zr * mobility[:, 0, 1] * mobility[:, 1, 0]
    return (
        tx["drive"]
        * rx["read"]
        * tx["force"]
        * rx["receive"]
        * mobility[:, 1, 0]
        / denominator
    )


def matrix(p, mobility, transmitter, receiver, modes_tx, modes_rx=None):
    """Original 14 rows plus explicit reciprocal mechanical modal coordinates."""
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
        mass, damping, stiffness, coupling = modal_coefficients(g, modes)
        for k in range(len(mass)):
            q = start + k
            a[:, 4 + j, q] = -coupling[k]
            a[:, 6 + j, q] = coupling[k]
            a[:, q, 2 + j] = -coupling[k]
            a[:, q, 4 + j] = coupling[k]
            a[:, q, q] = mass[k] * p * p + damping[k] * p + stiffness[k]
        start += len(mass)
    return a, rhs


def full_state(p, mobility, transmitter, receiver, modes_tx, modes_rx=None):
    a, rhs = matrix(p, mobility, transmitter, receiver, modes_tx, modes_rx)
    return np.linalg.solve(a, rhs[..., None])[..., 0]
