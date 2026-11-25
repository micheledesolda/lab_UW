"""Exact scalar elastic and Kelvin–Voigt propagation in layers."""

from dataclasses import dataclass

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq


@dataclass(frozen=True)
class Layer:
    thickness_cm: float
    velocity_cm_us: float
    density_g_cm3: float
    damping_cm2_us: float = 0.

    def __post_init__(self):
        values = (self.thickness_cm, self.velocity_cm_us, self.density_g_cm3)
        if not all(np.isfinite(v) and v > 0 for v in values):
            raise ValueError("Layer properties must be positive and finite")
        if not 0 <= self.damping_cm2_us < np.inf:
            raise ValueError("Layer damping must be nonnegative and finite")

    @property
    def impedance(self):
        return self.density_g_cm3 * self.velocity_cm_us

    @property
    def travel_time_us(self):
        return self.thickness_cm / self.velocity_cm_us

    def propagation_parameters(self, s):
        """Return exponent per cm and impedance for the mode exp(-κ x).

        M(s)=rho*(c**2+s*nu), with nu kinetic and eta=rho*nu.
        The principal sqrt of M/rho is analytic for Re(s)>0 and
        positive on positive real s.
        """
        if not self.damping_cm2_us:
            return s / self.velocity_cm_us, self.impedance
        speed = np.sqrt(self.velocity_cm_us**2 + s*self.damping_cm2_us)
        return s / speed, self.density_g_cm3 * speed


def _scaled_hyperbolic(phase, scale):
    forward = np.exp(phase-scale)
    backward = np.exp(-phase-scale)
    return .5*(forward+backward), .5*(forward-backward)


def _transfer(layers, s):
    """Return a scaled transfer matrix and its common log scale."""
    s = np.asarray(s, dtype=complex)
    matrix = np.broadcast_to(np.eye(2), s.shape + (2, 2))
    log_scale = np.zeros(s.shape)
    normalize = any(layer.damping_cm2_us for layer in layers)
    for layer in layers:
        if layer.damping_cm2_us:
            exponent, z = layer.propagation_parameters(s)
            phase = exponent * layer.thickness_cm
        else:
            phase, z = s * layer.travel_time_us, layer.impedance
        if normalize:
            scale = abs(phase.real)
            c, h = _scaled_hyperbolic(phase, scale)
            log_scale += scale
        else:
            c, h = np.cosh(phase), np.sinh(phase)
        step = np.stack((c, h / z, h * z, c), axis=-1)
        matrix = step.reshape(s.shape + (2, 2)) @ matrix
    return matrix, log_scale


def open_scattering(layers, left_impedance, right_impedance, frequency_mhz):
    """Return reflected and transmitted velocity for unit incidence.

    The half-spaces use q=-Z*v for right-going waves and q=+Z*v
    for left-going waves, with tensile-positive stress q.
    """
    if not 0 < left_impedance < np.inf or not 0 < right_impedance < np.inf:
        raise ValueError("Half-space impedances must be positive and finite")
    s = 2j * np.pi * np.asarray(frequency_mhz)
    propagator, log_scale = _transfer(layers, s)
    a = propagator[..., 1, 0] + right_impedance * propagator[..., 0, 0]
    b = propagator[..., 1, 1] + right_impedance * propagator[..., 0, 1]
    denominator = a + left_impedance * b
    return (left_impedance * b - a) / denominator, (
        2 * left_impedance * np.exp(-log_scale) / denominator
    )


def _free_displacement_transfer(
    layers, s, source_x, force_weights, receiver_x, receiver_weights,
):
    """Green function with both ends free, including all reflections.

    The source and receiver supports lie in the first and last layers
    respectively. Integrating q_x = rho*s*v - F*delta gives a stress
    jump of -F. The Wronskian of the left and right free solutions is
    the q component at the right of the left solution with v(0)=1.
    """
    first, last = layers[0], layers[-1]
    length = sum(layer.thickness_cm for layer in layers)
    ends = np.asarray(source_x), length - np.asarray(receiver_x)
    for distances, layer in zip(ends, (first, last)):
        if np.any(distances < -1e-12) or np.any(
            distances > layer.thickness_cm + 1e-12
        ):
            raise ValueError("Supports must stay in the exterior layers")
    if np.max(source_x) >= np.min(receiver_x):
        raise ValueError("Source must precede the receiver")

    def mode(layer, distance):
        if not layer.damping_cm2_us:
            phase = s[:, None] * distance / layer.velocity_cm_us
            return np.cosh(phase), 0.
        exponent, _ = layer.propagation_parameters(s)
        phase = exponent[:, None] * distance
        scale = np.max(abs(phase.real), axis=1)
        c, _ = _scaled_hyperbolic(phase, scale[:, None])
        return c, scale

    left, left_scale = mode(first, ends[0])
    right, right_scale = mode(last, ends[1])
    propagator, scale = _transfer(layers, s)
    denominator = propagator[..., 1, 0]
    prefactor = np.exp(left_scale+right_scale-scale)
    return prefactor * (left @ force_weights) * (right @ receiver_weights) / (
        s * denominator
    )


def free_response(
    layers, dt_us, source_time_function, source_x, force_weights, receiver_x,
    receiver_weights, *, padding_factor=4, laplace_shift_per_us=None,
):
    """Return causal sampled displacement and velocity on the time grid.

    Use exp(-s*t) with Re(s)>0 to suppress FFT replicas of undamped
    echoes. Undo the exponential on the retained segment. The caller
    can double the FFT period at the same shift to measure wraparound.
    """
    source = np.asarray(source_time_function, dtype=float)
    if not layers or source.ndim != 1 or source.size < 2 or dt_us <= 0:
        raise ValueError("Free response requires layers and a sampled force")
    if padding_factor < 2:
        raise ValueError("The FFT period must exceed the retained record")
    n = source.size
    nfft = next_fast_len(padding_factor * (n + 1), real=True)
    duration = dt_us * nfft
    shift = (
        24.0 / duration if laplace_shift_per_us is None
        else laplace_shift_per_us
    )
    time = np.arange(n + 1) * dt_us
    s = shift + 2j * np.pi * rfftfreq(nfft, dt_us)
    transformed = rfft(source * np.exp(-shift * time[:-1]), n=nfft)
    displacement_transfer = _free_displacement_transfer(
        layers, s, source_x, force_weights, receiver_x, receiver_weights,
    )
    displacement = irfft(
        transformed * displacement_transfer, n=nfft,
    )[:n + 1] * np.exp(shift * time)
    velocity = irfft(
        transformed * s * displacement_transfer, n=nfft,
    )[:n] * np.exp(shift * time[:-1])
    return displacement, velocity, {
        "fft_samples": nfft,
        "fft_period_us": duration,
        "laplace_shift_per_us": shift,
        "replica_attenuation": float(np.exp(-shift * duration)),
    }
