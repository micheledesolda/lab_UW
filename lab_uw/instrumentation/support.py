"""Previously explored passive backing loads; no assigned pin parameters."""

import numpy as np


def backing_impedance(s, mass, kc, cc=0.0, ks=0.0, cs=0.0):
    contact = kc + s * cc
    support = ks + s * cs + mass * s * s
    return contact * support / (s * (contact + support))


def rear_impedance(s, p):
    """Total tangential force/velocity load; SI units and passive topology."""
    s = np.asarray(s, complex)
    if p["kind"] == "free":
        return np.zeros_like(s)
    if p["kind"] == "rigid_mass":
        return p["mass_kg"] * s
    if p["kind"] == "fixed_contact":
        return p["contact_stiffness_N_m"] / s + p.get("contact_damping_Ns_m", 0.0)
    assert p["kind"] == "contact_mass"
    dc = p["contact_stiffness_N_m"] + s * p["contact_damping_Ns_m"]
    db = p["mass_kg"] * s * s
    return dc * db / (s * (dc + db))
