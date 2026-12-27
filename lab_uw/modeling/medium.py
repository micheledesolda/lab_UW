"""Immutable physical media in cm, µs and g, independent of solver grids."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Mapping

import numpy as np


def _positive(value, name, *, zero=False):
    if isinstance(value, bool) or not isinstance(
        value, (float, int, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a real number")
    if not np.isfinite(value) or value < 0 or (not zero and value == 0):
        raise ValueError(f"Invalid {name}: {value}")


def _profile(value):
    """Use immutable backing storage even when the caller supplied a view."""
    array = np.asarray(value, dtype=float)
    if array.ndim != 1 or not array.size or not np.isfinite(array).all():
        raise ValueError("Expected a finite nonempty vector")
    return np.frombuffer(array.tobytes(), dtype=float)


class Medium:
    """Shared axial geometry and constitutive calculations for constituents."""

    __slots__ = ()

    @property
    def length_cm(self) -> float:
        """Return the physical propagation length."""
        raise NotImplementedError

    @property
    def regions_cm(self) -> tuple[tuple[str, float, float], ...]:
        """Return ordered axial intervals relative to the entry surface."""
        raise NotImplementedError

    def _validate_properties(self, coordinates=None):
        for name in ("rho", "c_s", "c_p", "nu"):
            value = getattr(self, name)
            if value is None:
                continue
            if np.isscalar(value):
                _positive(value, name, zero=name == "nu")
                continue
            array = _profile(value)
            if coordinates is None or array.shape != coordinates.shape:
                raise ValueError(f"{name} requires matching normalized positions")
            _positive(array.min(), name, zero=name == "nu")
            object.__setattr__(self, name, array)

    def _required(self, name):
        value = getattr(self, name)
        if value is None:
            raise ValueError(f"Missing material property {name}")
        return value

    def _speed(self, wave_type):
        if wave_type not in ("P", "S"):
            raise ValueError("Expected P or S")
        return self._required("c_" + wave_type.lower())

    def _modulus(self, wave_type):
        return self._required("rho") * self._speed(wave_type) ** 2

    def _impedance(self, wave_type):
        return self._required("rho") * self._speed(wave_type)

    def _viscosity(self):
        return self._required("rho") * self._required("nu")


@dataclass(frozen=True, slots=True)
class HomogeneousMedium(Medium):
    """Rectangular acoustic volume with optional toothed faces in local z."""

    name: str
    geometry: str
    z_cm: float
    rho: float
    x_cm: float | None = None
    y_cm: float | None = None
    toothed_faces: tuple[str, ...] = ()
    tooth_height_cm: float | None = None
    bonding_to_tips_cm: float | None = None
    c_s: float | None = None
    c_p: float | None = None
    nu: float | None = None

    transducers: dict = field(default_factory=dict, compare=False, repr=False)
    provenance: dict = field(default_factory=dict, compare=False, repr=False)

    def __post_init__(self):
        if (
            not isinstance(self.name, str)
            or not self.name
            or self.geometry != "rectangular_prism"
        ):
            raise ValueError("Expected a named rectangular_prism")
        _positive(self.z_cm, "z_cm")
        for value in (self.x_cm, self.y_cm):
            if value is not None:
                _positive(value, "transverse dimension")
        if self.c_s is None and self.c_p is None:
            raise ValueError("At least one wave speed is required")
        self._required("rho")
        self._validate_properties()
        self._validate_faces()

    def _validate_faces(self):
        faces = tuple(self.toothed_faces)
        object.__setattr__(self, "toothed_faces", faces)
        if faces not in ((), ("z+",), ("z-",), ("z-", "z+")):
            raise ValueError("Invalid local toothed faces")
        if faces:
            _positive(self.tooth_height_cm, "tooth_height_cm")
        elif self.tooth_height_cm is not None:
            raise ValueError("Tooth height requires a toothed face")
        if self.bonding_to_tips_cm is not None:
            _positive(self.bonding_to_tips_cm, "bonding_to_tips_cm")
            if faces != ("z+",) or self.bonding_to_tips_cm > self.z_cm:
                raise ValueError("Invalid bond-to-tip geometry")
        _positive(self.core_length_cm, "core length")

    @classmethod
    def from_metadata(cls, metadata: Mapping[str, object]) -> HomogeneousMedium:
        """Construct from a decoded catalog entry without reading a file."""
        sensors = deepcopy(metadata.get("transducers", {}))
        return cls(
            transducers=sensors,
            provenance=deepcopy(metadata.get("provenance", {})),
            name=metadata["name"],
            **metadata["geometry"],
            **metadata["material"],
        )

    @property
    def length_cm(self) -> float:
        return self.bonding_to_tips_cm or self.z_cm

    @property
    def core_length_cm(self) -> float:
        return self.length_cm - len(self.toothed_faces) * (self.tooth_height_cm or 0)

    @property
    def regions_cm(self) -> tuple[tuple[str, float, float], ...]:
        depth = self.tooth_height_cm
        left = depth if "z-" in self.toothed_faces else 0.0
        right = self.length_cm - (depth if "z+" in self.toothed_faces else 0)
        regions = [("core", left, right)]
        if left:
            regions.insert(0, ("teeth_z-", 0.0, left))
        if right < self.length_cm:
            regions.append(("teeth_z+", right, self.length_cm))
        return tuple(regions)

    def velocity(self, wave_type: str) -> float:
        return self._speed(wave_type)

    def modulus(self, wave_type: str) -> float:
        return self._modulus(wave_type)

    def impedance(self, wave_type: str) -> float:
        return self._impedance(wave_type)

    @property
    def dynamic_viscosity(self) -> float:
        return self._viscosity()

    def core_travel_time_us(self, wave_type: str) -> float:
        return self.core_length_cm / self.velocity(wave_type)


@dataclass(frozen=True, slots=True, eq=False)
class GougeLayer(Medium):
    """Free gouge with optional material profiles in normalized coordinates."""

    thickness_cm: float
    rho: float | np.ndarray | None = None
    c_s: float | np.ndarray | None = None
    c_p: float | np.ndarray | None = None
    nu: float | np.ndarray | None = None
    normalized_position: np.ndarray | None = None
    transducers: dict = field(default_factory=dict, repr=False)

    def __reduce__(self):
        # Revalidate and freeze profile storage after pickle or deep copy.
        return (
            GougeLayer,
            (
                self.thickness_cm,
                self.rho,
                self.c_s,
                self.c_p,
                self.nu,
                self.normalized_position,
                self.transducers,
            ),
        )

    def __post_init__(self):
        _positive(self.thickness_cm, "thickness_cm")
        if self.normalized_position is not None:
            xi = _profile(self.normalized_position)
            if xi[0] < 0 or xi[-1] > 1 or np.any(np.diff(xi) <= 0):
                raise ValueError(
                    "Expected increasing normalized positions within [0, 1]"
                )
            object.__setattr__(self, "normalized_position", xi)
        self._validate_properties(self.normalized_position)

    @property
    def length_cm(self) -> float:
        return self.thickness_cm

    @property
    def regions_cm(self) -> tuple[tuple[str, float, float], ...]:
        return (("gouge", 0.0, self.length_cm),)

    def velocity(self, wave_type: str) -> float | np.ndarray:
        return self._speed(wave_type)

    def modulus(self, wave_type: str) -> float | np.ndarray:
        return self._modulus(wave_type)

    def impedance(self, wave_type: str) -> float | np.ndarray:
        return self._impedance(wave_type)

    @property
    def dynamic_viscosity(self) -> float | np.ndarray:
        return self._viscosity()

    def with_properties(
        self, *, rho=None, c_s=None, c_p=None, nu=None, normalized_position=None
    ) -> GougeLayer:
        """Replace specified values without reinterpreting existing samples."""
        updates = dict(rho=rho, c_s=c_s, c_p=c_p, nu=nu)
        if normalized_position is not None and not np.array_equal(
            normalized_position, self.normalized_position
        ):
            for name, value in updates.items():
                if value is None and isinstance(getattr(self, name), np.ndarray):
                    raise ValueError("Supply profiles at the new coordinates")
            updates["normalized_position"] = normalized_position
        return replace(self, **{k: v for k, v in updates.items() if v is not None})
