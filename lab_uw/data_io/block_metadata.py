"""Read physical block catalogs and retain experimental mounting provenance."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

_UNITS = dict(length="cm", rho="g/cm3", c_s="cm/us", c_p="cm/us", nu="cm2/us")
_AXES = dict(
    lateral_z="bond_to_tips",
    central_z="tip_plane_to_tip_plane",
    origin="entry_surface",
    tooth_height="root_to_tip",
    position_cm="local_xyz",
)


def _unique_pairs(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Duplicate metadata key: {name}")
        result[name] = value
    return result


def _sensor(key, record):
    required = {
        "pzt_type",
        "material",
        "wave_type",
        "polarization",
        "orientation",
        "width_cm",
        "length_cm",
        "thickness_cm",
        "position_cm",
        "physical_constants",
        "bonding",
        "identifier",
    }
    if set(record) != required:
        raise ValueError(f"Incomplete or unknown sensor fields: {key}")
    _validate_bond(record["bonding"])
    if record["position_cm"] is not None:
        position = np.asarray(record["position_cm"], dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError("Expected three local coordinates in cm")

    if record["identifier"] != key or record["wave_type"] not in ("P", "S"):
        raise ValueError(f"Invalid sensor identity or wave type: {key}")
    for field in ("width_cm", "length_cm", "thickness_cm"):
        value = record[field]
        if value is not None and not (np.isfinite(value) and value > 0):
            raise ValueError(f"Invalid dimension: {field}")

    _check_constants(record["physical_constants"])


def _check_constants(constants):
    for name, value in constants.items():
        if value is None:
            continue
        if not np.isfinite(value) or (name in ("c_s", "c_p", "rho") and value <= 0):
            raise ValueError(f"Invalid PZT constant {name}")


def _validate_bond(bond):
    required = {
        "mounting_id",
        "adhesive_material",
        "product_identifier",
        "mounting_protocol",
        "measured_thickness_cm",
        "physical_properties",
    }
    if set(bond) != required or not bond["mounting_id"]:
        raise ValueError("Expected explicit bonding fields and mounting identity")
    thickness = bond["measured_thickness_cm"]
    if thickness is not None and not (np.isfinite(thickness) and thickness > 0):
        raise ValueError("Invalid measured bond thickness")


class BlockMetadataHandler:
    """Read a versioned catalog. Return independent copies of selected records."""

    def __init__(self, blocks: dict, digest: str):
        self._blocks = blocks
        self.sha256 = digest

    @classmethod
    def open(cls, path: Path | str) -> BlockMetadataHandler:
        """Validate native units and identities before selecting a block."""
        data = Path(path).read_bytes()
        doc = json.loads(data, object_pairs_hook=_unique_pairs)
        return cls._decode(doc, data)

    @classmethod
    def _decode(cls, doc, data):
        if (
            doc.get("format_version") != 1
            or doc["units"] != _UNITS
            or doc["coordinates"] != _AXES
        ):
            raise ValueError("Unsupported block catalog version, units or coordinates")
        ids = set()
        mounts = set()
        for block in doc["blocks"].values():
            if set(block) != {"geometry", "material", "transducers", "provenance"}:
                raise ValueError("Invalid block fields")
            for key, record in block["transducers"].items():
                _sensor(key, record)
                mount = record["bonding"]["mounting_id"]
                if key in ids or mount in mounts:
                    raise ValueError("Duplicate sensor or mounting identity")
                ids.add(key)
                mounts.add(mount)
        return cls(doc["blocks"], hashlib.sha256(data).hexdigest())

    def __getitem__(self, key: str) -> dict:
        return {"name": key, **deepcopy(self._blocks[key])}

    def mounted_sensor(
        self, block_id: str, wave_type: str, identifier: str | None = None
    ) -> dict:
        """Select a unique physical sensor for one experiment role."""
        block = self[block_id]
        options = [
            s
            for key, s in block["transducers"].items()
            if (identifier is None or identifier == key) and s["wave_type"] == wave_type
        ]
        if len(options) != 1:
            raise ValueError(f"Select one {wave_type} sensor on {block['name']}")
        return options[0]

    @classmethod
    def reference_block(cls, path: Path | str, key: str, wave: str) -> dict:
        """Read a reference specimen, including original external bench records."""
        data = Path(path).read_bytes()
        doc = json.loads(data, object_pairs_hook=_unique_pairs)
        if "format_version" not in doc:
            block = doc[key]
            return dict(
                z_cm=block["z"],
                c=block.get("velocity_" + wave),
                thickness_cm=block.get("pzt_layer_width"),
                pzt_c=block.get("pzt_velocity_" + wave),
            )
        catalog = cls._decode(doc, data)
        block = catalog[key]
        props = dict(
            z_cm=block["geometry"]["z_cm"],
            metadata=block,
            thickness_cm=None,
            pzt_c=None,
        )
        if any(s["wave_type"] == wave.upper() for s in block["transducers"].values()):
            sensor = catalog.mounted_sensor(key, wave.upper())
            props.update(
                thickness_cm=sensor["thickness_cm"],
                pzt_c=sensor["physical_constants"].get("c_" + wave),
            )
        return props
