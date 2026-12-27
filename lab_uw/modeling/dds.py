"""Physical double-direct-shear assembly along the Tx-to-Rx axis."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from itertools import accumulate

from .medium import GougeLayer, HomogeneousMedium, Medium
from .receiver import Receiver
from .source import Source

REGIONS = (
    "side_block_1",
    "groove_sb1",
    "gouge_1",
    "groove_cb1",
    "central_block",
    "groove_cb2",
    "gouge_2",
    "groove_sb2",
    "side_block_2",
)


def region_lengths(dimensions, left, central, right):
    """Split mechanical lengths into cores, toothed zones and free gaps in cm."""
    a, h1, b, h2, c = dimensions
    return (a - left, left, h1, central, b - 2 * central, central, h2, right, c - right)


def solid_core_time_us(lengths, speeds) -> float:
    """Sum direct core times before or after gap assignment."""
    return sum(lengths[i] / speeds[i] for i in (0, 2, 1))


def _resized(layer, thickness):
    if layer.thickness_cm == thickness:
        return layer
    if layer.normalized_position is not None:
        raise ValueError("Changing a profile requires explicit transport")
    return replace(layer, thickness_cm=thickness)


@dataclass(frozen=True, slots=True)
class DDS(Medium):
    """Two inward-facing contacts per layer. Reverse side2's local axis."""

    side1: HomogeneousMedium
    gouge1: GougeLayer
    central: HomogeneousMedium
    gouge2: GougeLayer
    side2: HomogeneousMedium
    source: Source | None = field(default=None, compare=False, repr=False)
    receiver: Receiver | None = field(default=None, compare=False, repr=False)

    def select_transducers(self, tx: str, rx: str) -> "DDS":
        """Return an acquisition with Tx on side1 and Rx on side2."""
        source = Source(self.side1.transducers[tx])
        receiver = Receiver(self.side2.transducers[rx])
        if source.transducer["wave_type"] != receiver.transducer["wave_type"]:
            raise ValueError("Select matching polarizations")
        return replace(self, source=source, receiver=receiver)

    def operators(self, assembly: dict) -> tuple[Source, Receiver]:
        """Bind the selected mounts to a compatible effective FD acquisition."""
        if self.source is None or self.receiver is None:
            raise ValueError("Select the DDS transducers first")
        if (
            "physical_blocks" not in assembly
            or tuple(assembly["sample_dimensions"]) != self.layer_thicknesses_cm
        ):
            raise ValueError("DDS geometry differs from the numerical acquisition")
        for key, port in (("tx", self.source), ("rx", self.receiver)):
            selected = assembly["mounted_sensors"][key]
            if (
                selected != port.transducer
                or selected["wave_type"] != assembly["wave_type"][-1].upper()
            ):
                raise ValueError("Incompatible DDS acquisition")
        return deepcopy(self.source), deepcopy(self.receiver)

    def require_compatible_medium(self, candidate: "DDS") -> None:
        """Reject contradictory scalar FD inputs for an explicitly selected pair."""
        if (self.side1, self.central, self.side2) != (
            candidate.side1,
            candidate.central,
            candidate.side2,
        ):
            raise ValueError("Different DDS solids")
        for actual, expected in (
            (self.gouge1, candidate.gouge1),
            (self.gouge2, candidate.gouge2),
        ):
            if actual.normalized_position is not None:
                raise ValueError(
                    "Explicit FD selection requires scalar gouge properties"
                )
            for key in (
                "thickness_cm",
                "rho",
                "nu",
                "c_" + self.source.transducer["wave_type"].lower(),
            ):
                if getattr(actual, key) != getattr(expected, key):
                    raise ValueError(f"Different DDS property {key}")

    def __post_init__(self):
        for side in (self.side1, self.side2):
            if (
                not isinstance(side, HomogeneousMedium)
                or side.bonding_to_tips_cm is None
            ):
                raise ValueError("Each lateral needs a bond and a local z+ contact")
        if not isinstance(
            self.central, HomogeneousMedium
        ) or self.central.toothed_faces != ("z-", "z+"):
            raise ValueError("The central block needs two toothed faces")
        if not all(
            isinstance(layer, GougeLayer) for layer in (self.gouge1, self.gouge2)
        ):
            raise ValueError("Expected two gouge layers")

    @property
    def layer_thicknesses_cm(self) -> tuple[float, ...]:
        return (
            self.side1.length_cm,
            self.gouge1.length_cm,
            self.central.length_cm,
            self.gouge2.length_cm,
            self.side2.length_cm,
        )

    @property
    def length_cm(self) -> float:
        return sum(self.layer_thicknesses_cm)

    @property
    def total_gouge_thickness_cm(self) -> float:
        return self.gouge1.length_cm + self.gouge2.length_cm

    @property
    def region_thicknesses_cm(self) -> tuple[float, ...]:
        return region_lengths(
            self.layer_thicknesses_cm,
            self.side1.tooth_height_cm,
            self.central.tooth_height_cm,
            self.side2.tooth_height_cm,
        )

    @property
    def region_boundaries_cm(self) -> tuple[float, ...]:
        lengths = self.region_thicknesses_cm
        return (*tuple(accumulate(lengths[:-1], initial=0.0)), self.length_cm)

    @property
    def regions_cm(self) -> tuple[tuple[str, float, float], ...]:
        bounds = self.region_boundaries_cm
        return tuple(zip(REGIONS, bounds[:-1], bounds[1:], strict=True))

    def core_travel_time_us(self, wave_type: str) -> float:
        """Exclude all teeth and both gaps, preserving the historical sum order."""
        blocks = (self.side1, self.central, self.side2)
        return solid_core_time_us(
            self.region_thicknesses_cm[::4],
            tuple(b.velocity(wave_type) for b in blocks),
        )

    def with_gouges(self, gouge1: GougeLayer, gouge2: GougeLayer) -> DDS:
        if (gouge1.length_cm, gouge2.length_cm) != (
            self.gouge1.length_cm,
            self.gouge2.length_cm,
        ):
            raise ValueError("Material replacement must preserve thickness")
        return replace(self, gouge1=gouge1, gouge2=gouge2)

    def with_gouge_thicknesses(self, h1_cm: float, h2_cm: float) -> DDS:
        return replace(
            self,
            gouge1=_resized(self.gouge1, h1_cm),
            gouge2=_resized(self.gouge2, h2_cm),
        )
