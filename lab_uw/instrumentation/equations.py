"""Exact change of units of the existing PZT/layers/vector-slab/circuit model.

No modal truncation, added poles, new physical law, or fitted parameter.
Dimensionless functions evaluate the same fourteen coupled equations.
SI functions are used only by the separate equivalence verification script.
"""

from dataclasses import asdict, dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import signal
from scipy.optimize import brentq


@dataclass(frozen=True)
class Reference:
    length: float
    modulus: float
    density: float
    permittivity: float
    voltage: float
    area: float

    def __post_init__(self):
        if (
            min(
                self.length,
                self.modulus,
                self.density,
                self.permittivity,
                self.voltage,
                self.area,
            )
            <= 0
        ):
            raise ValueError("Reference units must be positive")

    @classmethod
    def natural(
        cls,
        props,
        *,
        length_ratio=1.0,
        modulus_ratio=1.0,
        density_ratio=1.0,
        permittivity_ratio=1.0,
        voltage=70.0
    ):
        return cls(
            props["pzt_thickness"] * length_ratio,
            props["pzt_cd"] * modulus_ratio,
            props["pzt_density"] * density_ratio,
            props["pzt_eps_s"] * permittivity_ratio,
            voltage,
            props["area"],
        )

    @property
    def speed(self):
        return np.sqrt(self.modulus / self.density)

    @property
    def omega(self):
        return self.speed / self.length

    @property
    def displacement(self):
        return self.voltage * np.sqrt(self.permittivity / self.modulus)

    @property
    def stress(self):
        return self.modulus * self.displacement / self.length

    @property
    def force(self):
        return self.area * self.stress

    @property
    def velocity(self):
        return self.omega * self.displacement

    @property
    def electric_displacement(self):
        return self.permittivity * self.voltage / self.length

    @property
    def capacitance(self):
        return self.permittivity * self.area / self.length

    @property
    def mechanical_impedance(self):
        return self.force / self.velocity

    def summary(self):
        return dict(
            **asdict(self),
            speed=self.speed,
            omega=self.omega,
            time=1 / self.omega,
            frequency_Hz=self.omega / (2 * np.pi),
            displacement=self.displacement,
            stress=self.stress,
            force=self.force,
            velocity=self.velocity,
            electric_displacement=self.electric_displacement,
            capacitance=self.capacitance,
            electric_impedance=1 / (self.omega * self.capacitance),
            mechanical_impedance=self.mechanical_impedance
        )


def groups(props, model, ref):
    """All dimensional parameters are retained as dimensionless ratios."""
    if props["source_resistance"] != 50.0 or props["receiver_resistance"] != 50.0:
        raise ValueError("The active topology uses the same fixed 50 ohm terminations")
    if model.get("family", "at_pzt") != "at_pzt":
        raise ValueError("This rewrite retains the active at_pzt circuit topology")
    if model.get("ceramic_law", "operational") != "operational":
        raise ValueError("This exact rewrite retains the operational constitutive law")
    return dict(
        ell_p=props["pzt_thickness"] / ref.length,
        rho_p=props["pzt_density"] / ref.density,
        ce0=props["pzt_ce"] / ref.modulus,
        eps0=props["pzt_eps_s"] / ref.permittivity,
        gamma=props["pzt_e15"] / np.sqrt(ref.modulus * ref.permittivity),
        loss_Qm=props["pzt_q"],
        loss_delta=props["pzt_dielectric_tan_delta"],
        omega_r=2 * np.pi * props["pzt_series_hz"] / ref.omega,
        ell_gold=props["gold_thickness"] / ref.length,
        rho_gold=props["gold_density"] / ref.density,
        G_gold=props["gold_shear"] / ref.modulus,
        ell_glue=model["h_um"] * 1e-6 / ref.length,
        rho_glue=props["glue_density"] / ref.density,
        G_glue=model["G_GPa"] * 1e9 / ref.modulus,
        ell_steel=props["steel_thickness"] / ref.length,
        rho_steel=props["steel_density"] / ref.density,
        cs_steel=props["steel_cs"] / ref.speed,
        cp_steel=props["steel_cp"] / ref.speed,
        side=props["side"] / ref.length,
        area=props["area"] / ref.length**2,
        R0=50 * ref.omega * ref.capacitance,
        Rc=model["added_R_ohm"] * ref.omega * ref.capacitance,
        Cparallel=model["external_C_pF"] * 1e-12 / ref.capacitance,
        Ccontact=model.get("contact_C_nF", 0.0) * 1e-9 / ref.capacitance,
    )


def inverse_parameters(g, ref):
    return dict(
        pzt_thickness=g["ell_p"] * ref.length,
        pzt_density=g["rho_p"] * ref.density,
        pzt_ce=g["ce0"] * ref.modulus,
        pzt_eps_s=g["eps0"] * ref.permittivity,
        pzt_e15=g["gamma"] * np.sqrt(ref.modulus * ref.permittivity),
        pzt_q=g["loss_Qm"],
        pzt_dielectric_tan_delta=g["loss_delta"],
        pzt_series_hz=g["omega_r"] * ref.omega / (2 * np.pi),
        gold_thickness=g["ell_gold"] * ref.length,
        gold_density=g["rho_gold"] * ref.density,
        gold_shear=g["G_gold"] * ref.modulus,
        glue_density=g["rho_glue"] * ref.density,
        glue_thickness=g["ell_glue"] * ref.length,
        glue_shear=g["G_glue"] * ref.modulus,
        steel_thickness=g["ell_steel"] * ref.length,
        steel_density=g["rho_steel"] * ref.density,
        steel_cs=g["cs_steel"] * ref.speed,
        steel_cp=g["cp_steel"] * ref.speed,
        side=g["side"] * ref.length,
        area=g["area"] * ref.length**2,
        nominal_R_ohm=g["R0"] / (ref.omega * ref.capacitance),
        added_R_ohm=g["Rc"] / (ref.omega * ref.capacitance),
        external_C_pF=g["Cparallel"] * ref.capacitance * 1e12,
        contact_C_nF=g["Ccontact"] * ref.capacitance * 1e9,
    )


def constitutive(p, g):
    ce = g["ce0"] * (1 + p / (g["loss_Qm"] * g["omega_r"]))
    eps = g["eps0"] * (
        (1 - g["loss_delta"]) + 2 * g["loss_delta"] / (1 + p / g["omega_r"])
    )
    cd = ce + g["gamma"] ** 2 / eps
    beta = g["gamma"] / eps
    return ce, eps, cd, beta


def piezo_stiffness(p, g):
    _, eps, cd, beta = constitutive(p, g)
    q = p * np.sqrt(g["rho_p"] / cd)
    off = cd * q / np.sinh(q * g["ell_p"])
    diag = off * np.cosh(q * g["ell_p"])
    return off, diag, eps, beta


def layer(p, ell, density, shear):
    q = p * np.sqrt(density / shear)
    cc = np.cosh(q * ell)
    ss = np.sinh(q * ell)
    result = np.empty(p.shape + (2, 2), complex)
    result[..., 0, 0] = result[..., 1, 1] = cc
    result[..., 0, 1] = ss / (shear * q)
    result[..., 1, 0] = shear * q * ss
    return result


def stack(p, g):
    gold = layer(p, g["ell_gold"], g["rho_gold"], g["G_gold"])
    glue = layer(p, g["ell_glue"], g["rho_glue"], g["G_glue"])
    return gold @ glue


def matrix(p, mobility, g):
    """Variables: us(T,R),ub(T,R),ut(T,R),F(T,R),D(T,R),Vp(T,R),Vm(T,R)."""
    off, diag, eps, beta = piezo_stiffness(p, g)
    layers = stack(p, g)
    A = np.zeros((len(p), 14, 14), complex)
    rhs = np.zeros((len(p), 14), complex)
    for j in [0, 1]:
        us, ub, ut, force, charge, vp, vm = [k + j for k in [0, 2, 4, 6, 8, 10, 12]]
        A[:, j, us] = 1
        A[:, j, 6:8] = -mobility[:, j, :] / p[:, None]
        A[:, 2 + j, ub] = 1
        A[:, 2 + j, us] = -layers[:, 0, 0]
        A[:, 2 + j, force] = -layers[:, 0, 1]
        A[:, 4 + j, us] = layers[:, 1, 0]
        A[:, 4 + j, force] = layers[:, 1, 1]
        A[:, 4 + j, ub] = diag
        A[:, 4 + j, ut] = -off
        A[:, 4 + j, charge] = beta
        A[:, 6 + j, ub] = -off
        A[:, 6 + j, ut] = (
            diag if "backing_impedance" not in g else diag + p * g["backing_impedance"]
        )
        A[:, 6 + j, charge] = -beta
        A[:, 8 + j, vp] = 1
        A[:, 8 + j, charge] = -g["ell_p"] / eps
        A[:, 8 + j, ut] = beta
        A[:, 8 + j, ub] = -beta
        A[:, 10 + j, vm] = 1 + p * g["Rc"] * g["Ccontact"]
        A[:, 10 + j, vp] = (
            -(1 + p * g["Rc"] * g["Ccontact"]) - p * g["Rc"] * g["Cparallel"]
        )
        A[:, 10 + j, charge] = -p * g["Rc"]
        A[:, 12 + j, vm] = 1
        A[:, 12 + j, vp] = p * g["R0"] * g["Cparallel"]
        A[:, 12 + j, charge] = p * g["R0"]
        rhs[:, 12 + j] = 1 if j == 0 else 0
    return A, rhs


def full_state(p, mobility, g):
    A, rhs = matrix(p, mobility, g)
    return np.linalg.solve(A, rhs[..., None])[..., 0]


def circuit(p, g):
    path = g["R0"] + g["Rc"] / (1 + p * g["Rc"] * g["Ccontact"])
    denominator = 1 + p * g["Cparallel"] * path
    return path / denominator, 1 / denominator, g["R0"] / path


def condensed(p, mobility, g):
    off, diag, eps, beta = piezo_stiffness(p, g)
    ze, drive, read = circuit(p, g)
    jj = g["ell_p"] / eps + p * ze
    coupling = beta * beta / jj
    k00 = diag - coupling
    k01 = -off + coupling
    gg = beta / jj
    top = k00 if "backing_impedance" not in g else k00 + p * g["backing_impedance"]
    ke = k00 - k01 * k01 / top
    ss = stack(p, g)
    denominator = ss[:, 1, 1] + ke * ss[:, 0, 1]
    stiffness = (ss[:, 1, 0] + ke * ss[:, 0, 0]) / denominator
    force_per_voltage = -gg * (1 + k01 / top) / denominator
    receive_per_velocity = ze * gg * (1 + k01 / top) / denominator
    impedance = stiffness / p
    closure = (1 + impedance * mobility[:, 0, 0]) * (
        1 + impedance * mobility[:, 1, 1]
    ) - impedance**2 * mobility[:, 0, 1] * mobility[:, 1, 0]
    return (
        drive
        * read
        * force_per_voltage
        * receive_per_velocity
        * mobility[:, 1, 0]
        / closure
    )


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


def mobility_matrix(even, odd):
    result = np.empty((len(even), 2, 2), complex)
    result[:, 0, 0] = result[:, 1, 1] = (even + odd) / 2
    result[:, 0, 1] = result[:, 1, 0] = (even - odd) / 2
    return result


def source(p, theta, offset=0.0):
    p = np.asarray(p, complex)
    result = np.empty_like(p)
    nonzero = p != 0
    result[nonzero] = np.expm1(-p[nonzero] * theta) / p[nonzero]
    result[~nonzero] = -theta
    return result * np.exp(-p * offset)


def bandpass(p, props, ref):
    """Evaluate the bilateral analysis filter from explicit SI settings."""
    required = ("band_hz", "band_order", "filter_sampling_hz")
    missing = [key for key in required if key not in props]
    if missing:
        raise ValueError(
            "Analysis filter requires properties: " + ", ".join(missing)
        )

    band = np.asarray(props["band_hz"], dtype=float)
    sampling = props["filter_sampling_hz"]
    if not np.isfinite(sampling) or sampling <= 0:
        raise ValueError("Analysis filter requires positive filter_sampling_hz")
    if band.shape != (2,) or not (0 < band[0] < band[1] < sampling / 2):
        raise ValueError(
            "Analysis filter requires two ordered band_hz edges "
            "between zero and Nyquist"
        )

    scaled_sampling = sampling / ref.omega
    zeros, poles, gain = signal.butter(
        props["band_order"],
        [f / ref.omega for f in band],
        btype="bandpass",
        fs=scaled_sampling,
        output="zpk",
    )

    def single(pp):
        zz = np.exp(pp / scaled_sampling)
        out = np.full(pp.shape, gain, complex)
        for zero in zeros:
            out *= zz - zero
        for pole in poles:
            out /= zz - pole
        return out

    return single(p) * single(-p)


def physical_frequency_scales(props, model):
    """Scales derived from the same parameters; not asserted transfer poles."""
    vp = np.sqrt(props["pzt_cd"] / props["pzt_density"])
    hp = props["pzt_thickness"]
    c0 = props["pzt_eps_s"] * props["area"] / hp
    mp = props["pzt_density"] * props["area"] * hp
    e = props["pzt_e15"]
    k2 = e * e / (props["pzt_eps_s"] * props["pzt_cd"])
    root = brentq(lambda x: np.tan(x) / x - 1 / k2, 0.01, 1.56)
    h = model["h_um"] * 1e-6
    gg = model["G_GPa"] * 1e9
    rc = model["added_R_ohm"]
    cc = model.get("contact_C_nF", 0.0) * 1e-9
    return dict(
        pzt_open_lossless_Hz=vp / (2 * hp),
        pzt_short_lossless_Hz=vp * root / (np.pi * hp),
        electrical_R0_C0_Hz=1 / (2 * np.pi * 50 * c0),
        contact_RC_Hz=None if rc * cc == 0 else 1 / (2 * np.pi * rc * cc),
        glue_mass_spring_scale_Hz=np.sqrt(gg * props["area"] / (h * mp)) / (2 * np.pi),
        glue_phase_one_scale_Hz=np.sqrt(gg / props["glue_density"]) / (2 * np.pi * h),
        steel_S_round_trip_Hz=props["steel_cs"] / (2 * props["steel_thickness"]),
        steel_P_round_trip_Hz=props["steel_cp"] / (2 * props["steel_thickness"]),
    )
