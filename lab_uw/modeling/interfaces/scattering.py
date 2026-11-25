"""Modal propagation, impedance transitions and scattering composition."""

from functools import lru_cache

import numpy as np

ORDERS = np.arange(-12, 13)
ETA = 0.02
METALS = {
    "steel": dict(rho=7.85, cp=5.9, cs=3.25),
    "titanium": dict(rho=4.5, cp=6.1, cs=3.1),
}


def modal_basis(orders, parity):
    nmax = int(max(orders))
    size = 2 * len(orders)
    cols = []
    v = np.zeros(size)
    v[2 * nmax + (0 if parity == 1 else 1)] = 1.0
    cols.append(v)
    for n in range(1, nmax + 1):
        for mode in (0, 1):
            v = np.zeros(size)
            v[2 * (nmax + n) + mode] = 2**-0.5
            v[2 * (nmax - n) + mode] = parity * (1 if mode == 0 else -1) * 2**-0.5
            cols.append(v)
    return np.column_stack(cols)


def split_scattering(s):
    n = s.shape[0] // 2
    return s[:n, :n], s[n:, n:], s[n:, :n], s[:n, n:]


def reconstruct(sectors):
    result = np.zeros((100, 100), complex)
    for sector, parity in zip(sectors, (1, -1)):
        q = modal_basis(ORDERS, parity)
        both = np.zeros((100, 50))
        both[:50, :25] = q
        both[50:, 25:] = q
        result += both @ sector @ both.T
    return split_scattering(result)


def cascade(a, b):
    al, ar, at, ab = a
    bl, br, bt, bb = b
    x = np.linalg.solve(np.eye(len(al)) - bl @ ar, np.column_stack((bl @ at, bb)))
    xx, xy = np.split(x, 2, axis=1)
    return al + ab @ xx, br + bt @ ar @ xy, bt @ (at + ar @ xx), ab @ xy


def mirrored(s, signs):
    left, right, forward, backward = s

    def flip(a):
        return signs[:, None] * a * signs[None, :]

    return flip(right), flip(left), flip(backward), flip(forward)


def waves(mat, omega, q, direction):
    kp, ks = omega / mat["cp"], omega / mat["cs"]
    zp = direction * np.sqrt(complex(kp * kp - q * q))
    zs = direction * np.sqrt(complex(ks * ks - q * q))
    u = np.array([[q / kp, zs / ks], [zp / kp, -q / ks]], complex)
    g = mat["rho"] * mat["cs"] ** 2
    lam = mat["rho"] * mat["cp"] ** 2 - 2 * g
    t = np.empty((2, 2), complex)
    for j, z in enumerate((zp, zs)):
        ux, uz = u[:, j]
        t[:, j] = 1j * np.array(
            [g * (z * ux + q * uz), lam * q * ux + (lam + 2 * g) * z * uz]
        )
    return u, t


def propagation(mat, omega, length, mode=None):
    if length < 0:
        raise ValueError("Negative homogeneous-layer length")
    if mode is None:
        channels = [(int(n), j) for n in ORDERS for j in (0, 1)]
    else:
        channels = [(0, mode)] + [(n, j) for n in range(1, 13) for j in (0, 1)]
    phase = [
        np.exp(
            1j
            * np.sqrt(
                complex(
                    (omega / mat["cp" if j == 0 else "cs"]) ** 2 - (2 * np.pi * n) ** 2
                )
            )
            * length
        )
        for n, j in channels
    ]
    t = np.diag(phase)
    z = np.zeros_like(t)
    return z, z, t, t


def free_reflection(mat, omega, mode=None, left=False):
    r = np.zeros((50, 50), complex)
    for i, n in enumerate(ORDERS):
        _, up = waves(mat, omega, 2 * np.pi * n, 1)
        _, dn = waves(mat, omega, 2 * np.pi * n, -1)
        r[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = (
            -np.linalg.solve(up, dn) if left else -np.linalg.solve(dn, up)
        )
    if mode is not None:
        q = modal_basis(ORDERS, 1 if mode == 0 else -1)
        r = q.T @ r @ q
    return r


@lru_cache(maxsize=16384)
def steel_free_reflection(omega, mode, left):
    # Shared across candidates; returned matrices are read only in composition.
    r = free_reflection(METALS["steel"], omega, mode, left)
    r.setflags(write=False)
    return r


def surface_response(s, omega, mode, reduced=True):
    m = METALS["steel"]
    rl, rr, tl, tr = s
    chosen_mode = mode if reduced else None
    fl = steel_free_reflection(omega, chosen_mode, True)
    fr = steel_free_reflection(omega, chosen_mode, False)
    eye = np.eye(len(rl))
    back = np.linalg.solve(eye - fr @ rr, fr @ tl)
    drive = np.zeros(len(rl), complex)
    drive[0 if reduced else 24 + mode] = 1.0
    a = np.linalg.solve(eye - fl @ (rl + tr @ back), drive)
    b = tl @ a + rr @ back @ a
    incoming = back @ a
    if reduced:
        # n=0 displacement at the receiver, P vertical or SV horizontal.
        return b[0] - incoming[0]
    up, _ = waves(m, omega, 0.0, 1)
    dn, _ = waves(m, omega, 0.0, -1)
    return (up @ b[24:26] + dn @ incoming[24:26])[1 if mode == 0 else 0]


def modal_waves(mat, omega, orders, pitch=1.0, direction=1, normal=1):
    q = 2 * np.pi * np.asarray(orders) / pitch
    kp, ks = omega / mat["cp"], omega / mat["cs"]
    zp = direction * np.sqrt(np.asarray(kp * kp - q * q, complex))
    zs = direction * np.sqrt(np.asarray(ks * ks - q * q, complex))
    u = np.empty((len(q), 2, 2), complex)
    u[:, 0, 0] = q / kp
    u[:, 1, 0] = zp / kp
    u[:, 0, 1] = zs / ks
    u[:, 1, 1] = -q / ks
    g = mat["rho"] * mat["cs"] ** 2
    lam = mat["rho"] * mat["cp"] ** 2 - 2 * g
    z = np.column_stack([zp, zs])
    t = np.empty_like(u)
    t[:, 0, :] = normal * 1j * g * (z * u[:, 0, :] + q[:, None] * u[:, 1, :])
    t[:, 1, :] = (
        normal * 1j * (lam * q[:, None] * u[:, 0, :] + (lam + 2 * g) * z * u[:, 1, :])
    )
    return u, t


def planar_interface(left, right, omega, mode=None):
    up, tp = modal_waves(left, omega, ORDERS, direction=1, normal=1)
    um, tm = modal_waves(left, omega, ORDERS, direction=-1, normal=1)
    vp, sp = modal_waves(right, omega, ORDERS, direction=1, normal=1)
    vm, sm = modal_waves(right, omega, ORDERS, direction=-1, normal=1)
    a = np.concatenate(
        [np.concatenate([um, -vp], axis=2), np.concatenate([tm, -sp], axis=2)], axis=1
    )
    b = np.concatenate(
        [np.concatenate([-up, vm], axis=2), np.concatenate([-tp, sm], axis=2)], axis=1
    )
    sol = np.linalg.solve(a, b)
    blocks = []
    q = modal_basis(ORDERS, 1 if mode == 0 else -1) if mode is not None else None
    for rs, cs in [
        (slice(0, 2), slice(0, 2)),
        (slice(2, 4), slice(2, 4)),
        (slice(2, 4), slice(0, 2)),
        (slice(0, 2), slice(2, 4)),
    ]:
        block = np.zeros((50, 50), complex)
        for n in range(25):
            block[2 * n : 2 * n + 2, 2 * n : 2 * n + 2] = sol[n, rs, cs]
        blocks.append(q.T @ block @ q if q is not None else block)
    return tuple(blocks)


def bulk_segment(port_material, bulk_material, omega, length, mode=None):
    return cascade(
        cascade(
            planar_interface(port_material, bulk_material, omega, mode),
            propagation(bulk_material, omega, length, mode),
        ),
        planar_interface(bulk_material, port_material, omega, mode),
    )
