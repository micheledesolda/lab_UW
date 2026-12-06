"""Public SI interface for the archived reciprocal shear-PZT model.

This module has no experiment, plotting, driver or filesystem dependencies.
The steel mobility maps total tangential force [N] to average velocity [m/s]
on two aligned square contacts. Calibration gains are deliberately external.
"""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from . import equations, coupled, lateral, lateral_electrical
from .materials import ceramic_modulus, modulus
from .pulses import assigned_source, edge_source, rectangle
from .support import rear_impedance


def _finite_positive(value, name, zero=False):
    if not np.isfinite(value) or value < 0 or (not zero and value == 0):
        raise ValueError(
            f"{name} must be finite and " + ("nonnegative" if zero else "positive")
        )


@dataclass(frozen=True)
class Mount:
    glue_thickness_m: float
    glue_shear_Pa: float
    resistance_ohm: float = 50.0
    parallel_capacitance_F: float = 0.0
    contact_capacitance_F: float = 0.0
    mechanical_quality: float = 80.0
    ceramic_law: str = "operational"
    adhesive_law: dict | None = None
    backing: dict | None = None
    lateral_modes: dict | None = None

    def __post_init__(self):
        if self.resistance_ohm < 50.0:
            raise ValueError(
                "This topology contains the archived fixed 50 ohm termination"
            )
        for name in [
            "resistance_ohm",
            "glue_thickness_m",
            "glue_shear_Pa",
            "mechanical_quality",
        ]:
            _finite_positive(getattr(self, name), name)
        for name in ["parallel_capacitance_F", "contact_capacitance_F"]:
            _finite_positive(getattr(self, name), name, True)
        if self.ceramic_law not in ["operational", "causal_constant_Q"]:
            raise ValueError("Unknown ceramic law")
        for name in ["adhesive_law", "backing", "lateral_modes"]:
            object.__setattr__(self, name, deepcopy(getattr(self, name)))

    def legacy_parameters(self):
        return dict(
            family="at_pzt",
            ceramic_law="operational",
            added_R_ohm=self.resistance_ohm - 50.0,
            external_C_pF=self.parallel_capacitance_F * 1e12,
            contact_C_nF=self.contact_capacitance_F * 1e9,
            h_um=self.glue_thickness_m * 1e6,
            G_GPa=self.glue_shear_Pa * 1e-9,
        )


@dataclass(frozen=True)
class Configuration:
    properties: dict
    transmitter: Mount
    receiver: Mount
    modal_family: str = "none"

    def __post_init__(self):
        object.__setattr__(self, "properties", deepcopy(self.properties))
        if self.modal_family not in ["none", "mechanical", "electrical"]:
            raise ValueError("Unknown modal family")
        for name in [
            "pzt_thickness",
            "pzt_density",
            "pzt_ce",
            "pzt_cd",
            "pzt_eps_s",
            "pzt_series_hz",
            "area",
            "side",
            "steel_thickness",
            "steel_density",
            "steel_cs",
            "steel_cp",
        ]:
            _finite_positive(self.properties[name], name)
        side = float(self.properties["side"])
        area = self.properties["area"]
        expected_area = side * side
        if not np.isclose(area, expected_area, rtol=1e-12, atol=0.0):
            raise ValueError(
                f"Square contact area {area} m² must match side² "
                f"({expected_area} m² for side {side} m) within relative "
                "tolerance 1e-12"
            )
        for mount in [self.transmitter, self.receiver]:
            if self.modal_family == "none" and mount.lateral_modes is not None:
                raise ValueError("Select a modal family explicitly")

    @classmethod
    def from_dict(cls, value):
        value = deepcopy(value)
        return cls(
            value["properties"],
            Mount(**value["transmitter"]),
            Mount(**value["receiver"]),
            value.get("modal_family", "none"),
        )


@dataclass(frozen=True)
class Pulse:
    plateau_s: float = 100e-9
    voltage_V: float = -70.0
    kind: str = "trapezoid_plateau"
    leading_edge_s: float = 5.2e-9
    return_edge_s: float = 4.8e-9

    def __post_init__(self):
        _finite_positive(self.plateau_s, "plateau_s")
        if not np.isfinite(self.voltage_V):
            raise ValueError("Nonfinite voltage")
        if self.kind not in ["rectangle", "trapezoid_plateau", "legacy_5ns"]:
            raise ValueError("Unknown pulse convention")
        if self.kind == "trapezoid_plateau":
            # The current archived full-edge convention is deliberately fixed.
            if self.leading_edge_s != 5.2e-9 or self.return_edge_s != 4.8e-9:
                raise ValueError(
                    "This profile retains the assigned 5.2/4.8 ns full edges"
                )


def pulse_transform(s, pulse):
    s = np.asarray(s, complex)
    if pulse.kind == "rectangle":
        return pulse.voltage_V * rectangle(s, pulse.plateau_s)
    value = assigned_source(s, pulse.plateau_s * 1e9, pulse.kind)
    return value * (pulse.voltage_V / -70.0)


def _groups(config, s, ref, mount):
    g = equations.groups(config.properties, mount.legacy_parameters(), ref)
    g["loss_Qm"] = mount.mechanical_quality
    if mount.ceramic_law != "operational":
        props = dict(config.properties, pzt_q=mount.mechanical_quality)
        g["ce0"] = (
            ceramic_modulus(s, props, mount.ceramic_law)
            / ref.modulus
            / (1 + s / (mount.mechanical_quality * 2 * np.pi * props["pzt_series_hz"]))
        )
    if mount.adhesive_law is not None:
        spec = mount.adhesive_law
        if spec.get("law") not in ["elastic", "kelvin_voigt", "zener"]:
            raise ValueError("Unknown adhesive law")
        if spec["law"] == "kelvin_voigt" and spec["viscosity_Pa_s"] < 0:
            raise ValueError("Negative viscosity")
        if spec["law"] == "zener" and not (
            0 < spec["G_relaxed_Pa"] <= spec["G_unrelaxed_Pa"]
            and spec["relaxation_time_s"] > 0
        ):
            raise ValueError("Nonpassive Zener law")
        g["G_glue"] = modulus(s, spec) / ref.modulus
    if mount.backing is not None:
        for key, value in mount.backing.items():
            if key != "kind":
                _finite_positive(value, key, True)
        if mount.backing["kind"] not in [
            "free",
            "rigid_mass",
            "fixed_contact",
            "contact_mass",
        ]:
            raise ValueError("Unknown backing load")
        # rear_impedance is total force/velocity, exactly the reference units.
        g["backing_impedance"] = (
            rear_impedance(s, mount.backing) / ref.mechanical_impedance
        )
    return g


def _modes(mount, ref):
    if mount.lateral_modes is None:
        return dict(
            frequency_hat=[], compliance_weights=[], quality=80.0, overlap_angle_rad=0.0
        )
    result = deepcopy(mount.lateral_modes)
    frequencies = np.asarray(result.pop("frequency_Hz"), float)
    result["frequency_hat"] = (2 * np.pi * frequencies / ref.omega).tolist()
    return result


def _prepare(s, mobility, config):
    s = np.asarray(s, complex)
    mobility = np.asarray(mobility, complex)
    if s.ndim != 1 or mobility.shape != (len(s), 2, 2):
        raise ValueError("s must be (n,) and mobility (n,2,2)")
    if (
        not np.isfinite(s).all()
        or not np.isfinite(mobility).all()
        or np.any(s == 0)
        or np.any(s.real < 0)
    ):
        raise ValueError("Finite Laplace inputs with Re(s)>=0 and s!=0 required")
    ref = equations.Reference.natural(config.properties)
    p = s / ref.omega
    y = mobility * ref.mechanical_impedance
    gt = _groups(config, s, ref, config.transmitter)
    gr = _groups(config, s, ref, config.receiver)
    mt, mr = _modes(config.transmitter, ref), _modes(config.receiver, ref)
    return p, y, gt, gr, mt, mr, ref


def voltage_transfer(s, mobility, config):
    """Return H=V_receiver/V_Thevenin; both mechanical reactions are retained."""
    p, y, gt, gr, mt, mr, _ = _prepare(s, mobility, config)
    if config.modal_family == "none":
        return coupled.condensed(p, y, gt, gr)
    backend = lateral if config.modal_family == "mechanical" else lateral_electrical
    return backend.condensed(p, y, gt, gr, mt, mr)


def internal_response_per_volt(s, mobility, config):
    """Full simultaneous solution per volt of Thevenin excitation, in SI.

    Motions are averages of the uniform-contact approximation; a point laser
    observable requires the separate point Green used by the archived LDV study.
    """
    p, y, gt, gr, mt, mr, ref = _prepare(s, mobility, config)
    if config.modal_family == "none":
        state = coupled.full_state(p, y, gt, gr)
    else:
        backend = lateral if config.modal_family == "mechanical" else lateral_electrical
        state = backend.full_state(p, y, gt, gr, mt, mr)
    u = state[:, :2] * (ref.displacement / ref.voltage)
    return dict(
        voltage_transfer=state[:, 13],
        steel_displacement_m_per_V=u,
        steel_velocity_m_s_per_V=np.asarray(s)[:, None] * u,
        pzt_bottom_displacement_m_per_V=state[:, 2:4]
        * (ref.displacement / ref.voltage),
        pzt_top_displacement_m_per_V=state[:, 4:6] * (ref.displacement / ref.voltage),
        total_tangential_force_N_per_V=state[:, 6:8] * (ref.force / ref.voltage),
        charge_density_C_m2_per_V=state[:, 8:10]
        * (ref.electric_displacement / ref.voltage),
        terminal_voltage_per_V=state[:, 10:12],
        instrument_voltage_per_V=state[:, 12:14],
        lateral_coordinates_m_per_V=state[:, 14:] * (ref.displacement / ref.voltage),
    )


def transfer_components(s, mobility, config):
    """Exact conditional factors, including feedback; not independent calibration."""
    p, y, gt, gr, mt, mr, ref = _prepare(s, mobility, config)
    if config.modal_family == "none":
        tx, rx = coupled.mount(p, gt), coupled.mount(p, gr)
    else:
        backend = lateral if config.modal_family == "mechanical" else lateral_electrical
        tx, rx = backend.mount(p, gt, mt), backend.mount(p, gr, mr)
    denominator = (1 + tx["impedance"] * y[:, 0, 0]) * (
        1 + rx["impedance"] * y[:, 1, 1]
    ) - tx["impedance"] * rx["impedance"] * y[:, 0, 1] * y[:, 1, 0]
    return dict(
        transmit_N_per_V=tx["drive"] * tx["force"] * (ref.force / ref.voltage),
        receive_V_per_m_s=rx["read"] * rx["receive"] * (ref.voltage / ref.velocity),
        medium_loaded_m_s_per_N=y[:, 1, 0] / denominator / ref.mechanical_impedance,
        medium_unloaded_m_s_per_N=y[:, 1, 0] / ref.mechanical_impedance,
        transmitter_impedance_N_s_m=tx["impedance"] * ref.mechanical_impedance,
        receiver_impedance_N_s_m=rx["impedance"] * ref.mechanical_impedance,
        feedback=1 / denominator,
        conditional_medium=True,
    )


def response_from_cache(
    cache,
    time_s,
    config,
    pulse,
    *,
    numerical_padding_s=5e-6,
    apply_analysis_filter=True,
):
    """Use explicit cached steel mobility and clock; no reader or fitted gain.

    Numerical padding is applied and removed together, as in the archived
    inverse Laplace calculation. It is not a fitted physical delay.
    """
    dt = float(cache["dt_ns"]) * 1e-9
    nfft = int(cache["nfft"])
    if not np.isfinite(dt) or dt <= 0 or nfft < 2 or nfft != cache["nfft"]:
        raise ValueError("Invalid FFT sampling")
    sigma = float(cache["laplace_sigma"])
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Positive finite Laplace sigma required")
    frequency = np.asarray(cache["frequency_hz"])
    expected = np.fft.rfftfreq(nfft, dt)
    if (
        frequency.ndim != 1
        or len(frequency) > len(expected)
        or not np.allclose(frequency, expected[: len(frequency)], rtol=2e-13, atol=1e-8)
    ):
        raise ValueError("Cache frequencies must be the leading FFT bins")
    time_s = np.asarray(time_s, float)
    if (
        time_s.ndim != 1
        or not len(time_s)
        or not np.isfinite(time_s).all()
        or np.any(np.diff(time_s) <= 0)
    ):
        raise ValueError("Requested clock must be finite and increasing")
    if not np.isfinite(numerical_padding_s) or numerical_padding_s < 0:
        raise ValueError("Invalid numerical padding")
    s = float(cache["laplace_sigma"]) + 2j * np.pi * frequency
    mobility = equations.mobility_matrix(cache["mobility_even"], cache["mobility_odd"])
    h = voltage_transfer(s, mobility, config)
    source = pulse_transform(s, pulse) * np.exp(-s * numerical_padding_s)
    if apply_analysis_filter:
        ref = equations.Reference.natural(config.properties)
        source = source * equations.bandpass(
            s / ref.omega, config.properties, ref
        )
    coefficient = np.zeros(nfft // 2 + 1, complex)
    coefficient[: len(h)] = h * source
    floating = (np.asarray(time_s) + numerical_padding_s) / dt
    indices = np.rint(floating).astype(int)
    if (
        not np.allclose(floating, indices, rtol=0, atol=1e-8)
        or np.any(indices < 0)
        or np.any(indices >= nfft)
    ):
        raise ValueError(
            "Requested clock must lie on the reconstruction grid inside the FFT period"
        )
    return (
        np.fft.irfft(coefficient, nfft)[indices]
        * np.exp(float(cache["laplace_sigma"]) * indices * dt)
        / dt
    )
