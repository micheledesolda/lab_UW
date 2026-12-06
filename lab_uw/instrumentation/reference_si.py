"""Historical SI reference, preserved independently of the exact dimensionless kernel."""

import time
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import signal
from scipy.optimize import brentq

EPS0 = 8.8541878128e-12


def parameters():
    eps_t = 1750 * EPS0
    d15, k15 = 550e-12, 0.66
    eps_s = eps_t * (1 - k15 * k15)
    ce = k15 * k15 * eps_t / d15**2
    cd = ce / (1 - k15 * k15)
    e15 = np.sqrt((cd - ce) * eps_s)
    root = brentq(lambda x: np.tan(x) / x - 1 / k15**2, 0.01, 1.56)
    series = np.sqrt(cd / 7800.0) * root / (np.pi * 0.00025)
    return dict(
        steel_density=7850.0,
        steel_cs=3143.0,
        steel_cp=5900.0,
        steel_thickness=0.05,
        side=0.005,
        area=25e-6,
        pzt_thickness=0.00025,
        pzt_density=7800.0,
        pzt_ce=ce,
        pzt_cd=cd,
        pzt_eps_s=eps_s,
        pzt_e15=e15,
        pzt_series_hz=series,
        pzt_q=80.0,
        pzt_dielectric_tan_delta=0.02,
        glue_thickness=15e-6,
        glue_density=2440.0,
        glue_poisson=0.35,
        glue_young_gpa=[1.0, 2.0, 4.0, 6.0, 8.0],
        gold_thickness=1e-6,
        gold_density=19300.0,
        gold_shear=27e9,
        source_voltage=70.0,
        source_width=100e-9,
        source_resistance=50.0,
        receiver_resistance=50.0,
        source_time_offset=5e-6,
        no_back_support=True,
        acquisition_gain=1.0,
        band_hz=[1e5, 6e6],
        band_order=4,
        filter_sampling_hz=100e6,
    )


def square_weight(k, side, order=192):
    """Azimuth average of squared normalized aperture Fourier transform."""
    x, w = leggauss(order)
    phi = (x + 1) * np.pi / 8
    weights = w / 2  # average on 0..pi/4, equal to full-circle square average
    out = np.zeros_like(k)
    for ph, weight in zip(phi, weights):
        out += (
            weight
            * np.sinc(k * side * np.cos(ph) / (2 * np.pi)) ** 2
            * np.sinc(k * side * np.sin(ph) / (2 * np.pi)) ** 2
        )
    return out


def slab_parity(s, k, p):
    """Tangential boundary compliance, symmetric and antisymmetric loading.

    Half the azimuthal integral is radial P-SV and half is SH for equal aligned
    square contacts. Arguments s[...,None] and k[None,...] broadcast.
    """
    rho, cs, cp = p["steel_density"], p["steel_cs"], p["steel_cp"]
    mu = rho * cs * cs
    h = p["steel_thickness"] / 2
    qp = np.sqrt(k * k + s * s / (cp * cp))
    qs = np.sqrt(k * k + s * s / (cs * cs))
    ts, tp = np.tanh(qs * h), np.tanh(qp * h)
    d = 2 * mu * k * k + rho * s * s
    coupling = 4 * mu * mu * k * k * qp * qs
    p_even = rho * s * s * qs / (d * d * ts - coupling * tp)
    p_odd = rho * s * s * qs / (d * d / ts - coupling / tp)
    sh_even = 1 / (mu * qs * ts)
    sh_odd = ts / (mu * qs)
    return 0.5 * (p_even + sh_even), 0.5 * (p_odd + sh_odd)


def slab_mobility(s, p, dk=5.0, kmax=60000.0, angle_order=192):
    k = np.linspace(0, kmax, int(round(kmax / dk)) + 1)
    wk = k * square_weight(k, p["side"], angle_order)
    even = np.empty(s.size, complex)
    odd = np.empty_like(even)
    begin = time.time()
    for start in range(0, s.size, 32):
        stop = min(start + 32, s.size)
        he, ho = slab_parity(s[start:stop, None], k[None, :], p)
        even[start:stop] = (
            s[start:stop] / (2 * np.pi) * np.trapezoid(he * wk, k, axis=1)
        )
        odd[start:stop] = s[start:stop] / (2 * np.pi) * np.trapezoid(ho * wk, k, axis=1)
        if start % 512 == 0:
            print(
                f"Elastic slab: {stop}/{s.size} frequencies; {time.time()-begin:.1f} s",
                flush=True,
            )
    return even, odd


def passive_layer(s, thickness, rho, modulus):
    q = s * np.sqrt(rho / modulus)
    c = np.cosh(q * thickness)
    sh = np.sinh(q * thickness)
    out = np.empty(s.shape + (2, 2), complex)
    out[..., 0, 0] = out[..., 1, 1] = c
    out[..., 0, 1] = sh / (modulus * q)
    out[..., 1, 0] = modulus * q * sh
    return out


def mount(s, young_gpa, resistance, p):
    """Blocked force/V, passive impedance, and receive V/mean velocity.

    Causal assumed PZT losses: Kelvin-Voigt mechanical loss and a single Debye
    dielectric relaxation matching Q and tan(delta) at the nominal free series
    frequency. The glue and gold are elastic. Free outer Au surface.
    """
    area = p["area"]
    omega_ref = 2 * np.pi * p["pzt_series_hz"]
    ce = p["pzt_ce"] * (1 + s / (p["pzt_q"] * omega_ref))
    delta = p["pzt_dielectric_tan_delta"]
    eps = p["pzt_eps_s"] * ((1 - delta) + 2 * delta / (1 + s / omega_ref))
    cd = ce + p["pzt_e15"] ** 2 / eps
    beta = p["pzt_e15"] / eps
    qp = s * np.sqrt(p["pzt_density"] / cd)
    factor = area * cd * qp / np.sinh(qp * p["pzt_thickness"])
    diag = factor * np.cosh(qp * p["pzt_thickness"])
    j = p["pzt_thickness"] / eps + s * resistance * area
    coupling = area * beta * beta / j
    k00 = diag - coupling
    k01 = -factor + coupling
    g0 = area * beta / j
    gold = passive_layer(s, p["gold_thickness"], p["gold_density"], p["gold_shear"])
    back_z = area * gold[..., 1, 0] / (s * gold[..., 1, 1])
    back = k00 + s * back_z
    ke = k00 - k01 * k01 / back
    ge = g0 + k01 * g0 / back
    br = resistance * area * beta / j * (1 + k01 / back)
    shear = young_gpa * 1e9 / (2 * (1 + p["glue_poisson"]))
    glue = passive_layer(s, p["glue_thickness"], p["glue_density"], shear)
    stack = gold @ glue
    denominator = stack[..., 1, 1] + ke * stack[..., 0, 1] / area
    total_k = (area * stack[..., 1, 0] + ke * stack[..., 0, 0]) / denominator
    total_a = -ge / denominator
    total_b = br / denominator
    return total_a, total_k / s, total_b


def bandpass(s, p):
    z, poles, gain = signal.butter(
        p["band_order"],
        p["band_hz"],
        btype="bandpass",
        fs=p["filter_sampling_hz"],
        output="zpk",
    )

    def h(x):
        zz = np.exp(x / p["filter_sampling_hz"])
        val = np.full(x.shape, gain, dtype=complex)
        for zero in z:
            val *= zz - zero
        for pole in poles:
            val /= zz - pole
        return val

    # Bilateral extension: on the imaginary axis H(s)H(-s)=|H(iw)|^2.
    return h(s) * h(-s)


def received_transfer(s, mob_e, mob_o, young, p):
    at, zt, _ = mount(s, young, p["source_resistance"], p)
    _, zr, br = mount(s, young, p["receiver_resistance"], p)
    g11 = (mob_e + mob_o) / 2
    g12 = (mob_e - mob_o) / 2
    denominator = (1 + zt * g11) * (1 + zr * g11) - zt * zr * g12 * g12
    return br * at * g12 / denominator
