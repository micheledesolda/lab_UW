"""Canonical archived input conventions; no inferred change to commanded widths."""

import numpy as np

LN9 = np.log(9.0)
FALL_NS, RISE_NS = 4.8, 5.2


def rectangle(s, duration):
    s = np.asarray(s, complex)
    out = np.empty_like(s)
    nonzero = s != 0
    out[nonzero] = -np.expm1(-s[nonzero] * duration) / s[nonzero]
    out[~nonzero] = duration
    return out


def edge_source(s, width_ns, case, offset=0.0):
    """SI Laplace transform of -70 V input, before the existing 50 ohm path.

    Negative leading edge uses fall time; return to zero uses rise time.
    The tabulated times are treated as 10-90% for this assigned scenario.
    """
    s = np.asarray(s, complex)
    duration = (width_ns + case["width_bias_ns"]) * 1e-9
    assert duration > 0
    if case["rise_ns"] == 0:
        value = rectangle(s, duration)
    else:
        on = case["fall_ns"] * 1e-9 / LN9
        off = case["rise_ns"] * 1e-9 / LN9
        reached = -np.expm1(-duration / on)
        value = (
            rectangle(s, duration)
            - rectangle(s + 1 / on, duration)
            + reached * np.exp(-s * duration) / (s + 1 / off)
        )
    return -70.0 * value * np.exp(-s * offset)


def edge_pulse(t_ns, width_ns, case):
    t = np.asarray(t_ns) * 1e-9
    duration = (width_ns + case["width_bias_ns"]) * 1e-9
    out = np.zeros_like(t)
    active = (t >= 0) & (t < duration)
    if case["rise_ns"] == 0:
        out[active] = -70.0
    else:
        on = case["fall_ns"] * 1e-9 / LN9
        off = case["rise_ns"] * 1e-9 / LN9
        out[active] = -70.0 * (-np.expm1(-t[active] / on))
        tail = t >= duration
        out[tail] = (
            -70.0 * (-np.expm1(-duration / on)) * np.exp(-(t[tail] - duration) / off)
        )
    return out


def trapezoid_parameters(width_ns, case):
    if case != "trapezoid_plateau":
        raise ValueError(case)
    on, off = RISE_NS * 1e-9, FALL_NS * 1e-9
    return on, off, on + width_ns * 1e-9, -70.0


def assigned_source(s, width_ns, case):
    """SI Laplace transform (V s); source offset is applied by the forward."""
    s = np.asarray(s, complex)
    duration = width_ns * 1e-9
    if case == "legacy_5ns":
        return -70 * rectangle(s, duration) / (1 + s * 5e-9 / np.log(9.0))
    on, off, delay, amplitude = trapezoid_parameters(width_ns, case)
    result = np.empty_like(s)
    nz = np.abs(s) > 1e-6
    result[nz] = (
        amplitude
        * (
            rectangle(s[nz], on) / on
            - np.exp(-s[nz] * delay) * rectangle(s[nz], off) / off
        )
        / s[nz]
    )
    result[~nz] = amplitude * (delay + (off - on) / 2)
    return result


def assigned_pulse(t_ns, width_ns, case):
    if case == "legacy_5ns":
        return edge_pulse(
            t_ns, width_ns, dict(rise_ns=5.0, fall_ns=5.0, width_bias_ns=0.0)
        )
    on, off, delay, amplitude = trapezoid_parameters(width_ns, case)
    t = np.asarray(t_ns) * 1e-9
    return amplitude * (np.clip(t / on, 0, 1) - np.clip((t - delay) / off, 0, 1))
