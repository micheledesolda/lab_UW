"""Same fourteen equations with independent transmitter/receiver mounts.

Constitutive laws, layer propagators and circuits reuse exact_nondimensional.
Only equality of the two parameter sets is relaxed. Both mechanical reactions
remain in the coupled denominator; source and receiver conversion stay distinct.
"""

import numpy as np

from . import equations as nd


def mount(p, groups):
    off, diag, eps, beta = nd.piezo_stiffness(p, groups)
    ze, drive, read = nd.circuit(p, groups)
    jj = groups["ell_p"] / eps + p * ze
    coupling = beta * beta / jj
    k00, k01, gg = diag - coupling, -off + coupling, beta / jj
    top = (
        k00
        if "backing_impedance" not in groups
        else k00 + p * groups["backing_impedance"]
    )
    ke = k00 - k01 * k01 / top
    stack = nd.stack(p, groups)
    denominator = stack[:, 1, 1] + ke * stack[:, 0, 1]
    stiffness = (stack[:, 1, 0] + ke * stack[:, 0, 0]) / denominator
    common = gg * (1 + k01 / top) / denominator
    return dict(
        force=-common,
        receive=ze * common,
        impedance=stiffness / p,
        drive=drive,
        read=read,
    )


def condensed(p, mobility, transmitter, receiver):
    tx, rx = mount(p, transmitter), mount(p, receiver)
    zt, zr = tx["impedance"], rx["impedance"]
    closure = load_denominator(mobility, zt, zr)
    return (
        tx["drive"]
        * rx["read"]
        * tx["force"]
        * rx["receive"]
        * mobility[:, 1, 0]
        / closure
    )


def matrix(p, mobility, transmitter, receiver):
    """Reuse the original row assembler, taking each side's own seven rows."""
    at, rhs = nd.matrix(p, mobility, transmitter)
    ar, rr = nd.matrix(p, mobility, receiver)
    at[:, 1::2, :] = ar[:, 1::2, :]
    rhs[:, 1::2] = rr[:, 1::2]
    return at, rhs


def full_state(p, mobility, transmitter, receiver):
    a, rhs = matrix(p, mobility, transmitter, receiver)
    return np.linalg.solve(a, rhs[..., None])[..., 0]


def load_denominator(mobility, zt, zr):
    """Two-port closure using consistent SI or dimensionless impedance pairs."""
    return (1 + zt * mobility[:, 0, 0]) * (
        1 + zr * mobility[:, 1, 1]
    ) - zt * zr * mobility[:, 0, 1] * mobility[:, 1, 0]


def loaded_voltage_ratio(
    mobility: np.ndarray, transmitter: tuple, receiver: tuple
) -> np.ndarray:
    """Close the two SI ports on the slab and return instrument V per Thevenin V."""
    ht, zt = transmitter
    hr, zr = receiver
    return ht * hr * mobility[:, 1, 0] / load_denominator(mobility, zt, zr)
