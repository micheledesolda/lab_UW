"""Normal transmission between opposing shear plates on a homogeneous slab."""

import numpy as np

from lab_uw.instrumentation import profile_parameters
from lab_uw.instrumentation.materials import shear_constants, shear_series_root

from .medium import HomogeneousMedium
from .receiver import Receiver
from .source import Source


def _contact(sensor, signed_e15):
    """Resolve common SI properties. Only the orientation sign comes from the fit."""
    if sensor["length_cm"] != sensor["width_cm"]:
        raise ValueError("Full contact requires the complete square plate")
    side = sensor["width_cm"] / 100
    thickness = sensor["thickness_cm"] / 100
    ceramic = sensor["ceramic"]["properties"]
    density = ceramic["rho"] * 1000
    k = ceramic["k15"]
    eps, ce, cd, e = shear_constants(
        ceramic["relative_permittivity"], ceramic["d15_C_per_N"], k
    )
    if not np.isfinite(signed_e15) or signed_e15 == 0:
        raise ValueError("Specify the oriented shear coefficient sign")
    root = shear_series_root(k**2)
    glue = sensor["bonding"]["physical_properties"]["properties"]
    return dict(
        side=side,
        area=side**2,
        pzt_thickness=thickness,
        pzt_density=density,
        pzt_ce=ce,
        pzt_cd=cd,
        pzt_eps_s=eps,
        pzt_e15=np.copysign(e, signed_e15),
        pzt_series_hz=np.sqrt(cd / density) * root / (np.pi * thickness),
        glue_density=glue["rho"] * 1000,
        glue_poisson=glue["poisson"],
    )


class Calibration:
    """An experimental slab and two installed ports, independent of propagation."""

    def __init__(self, medium: HomogeneousMedium, source: Source, receiver: Receiver):
        self.medium, self.source, self.receiver = medium, source, receiver

    def shear_parameters(self, profile: dict) -> dict:
        """Combine catalog data with explicit SI circuit and layer hypotheses."""
        steel = self.medium
        if steel.toothed_faces or steel.nu not in (0, None):
            raise ValueError("Expected a smooth elastic reference slab")
        contacts = []
        faces = set()
        properties = dict(profile["properties"])
        for port, role in ((self.source, "transmitter"), (self.receiver, "receiver")):
            sensor = port.transducer
            if not sensor or sensor["wave_type"] != "S":
                raise ValueError("Select installed shear transducers")
            if sensor != steel.transducers.get(sensor["identifier"]):
                raise ValueError("Transducer differs from the selected installation")
            if port.device != "Mistras" or port.cable is not None:
                raise ValueError("This profile represents Mistras with lumped wiring")
            faces.add(sensor["face"])
            contacts.append(_contact(sensor, properties["pzt_e15"]))
            _check_layers(sensor, profile[role], properties)
        if faces != {"z-", "z+"} or contacts[0] != contacts[1]:
            raise ValueError("Use matched shear plates on opposing major faces")
        properties.update(
            contacts[0],
            steel_thickness=steel.length_cm / 100,
            steel_density=steel.rho * 1000,
            steel_cs=steel.velocity("S") * 1e4,
            steel_cp=steel.velocity("P") * 1e4,
        )
        inputs = profile_parameters(dict(profile, properties=properties))
        if inputs["modal_family"] != "none":
            raise ValueError("Calibration requires uniform shear contacts")
        return inputs


def _check_layers(sensor, mount, properties):
    required = {
        "glue_thickness_m",
        "glue_shear_Pa",
        "resistance_ohm",
        "parallel_capacitance_F",
        "contact_capacitance_F",
        "mechanical_quality",
        "ceramic_law",
    }
    if not required <= mount.keys():
        raise ValueError("Incomplete analytical mount assumptions")
    measured = sensor["bonding"]["measured_thickness_cm"]
    if measured is not None and measured / 100 != mount["glue_thickness_m"]:
        raise ValueError("Glue hypothesis conflicts with measured thickness")
    electrode = sensor["electrodes"]
    if electrode["material"] not in (None, "gold"):
        raise ValueError("Model assumes gold electrodes")
    depth = electrode["thickness_cm"]
    if depth is not None and depth / 100 != properties["gold_thickness"]:
        raise ValueError("Gold hypothesis conflicts with measured thickness")
