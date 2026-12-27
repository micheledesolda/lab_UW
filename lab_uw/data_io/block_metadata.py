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
    required.update(
        {
            "face",
            "model",
            "electrodes",
            "contact_system",
            "contact",
            "installation_conditions",
            "source",
        }
    )
    if record.get("material") is not None:
        required.add("ceramic")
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


def _lookup(table, key, kind):
    if key not in table or table[key].get("kind", kind) != kind:
        raise ValueError(f"Unknown or incompatible {kind}: {key}")
    return deepcopy(table[key])


def _resolve_sensor(sensor, models, materials, instruments):
    model = _lookup(models, sensor["model"], "transducer model")
    if model.keys() & sensor.keys() or sensor["face"] not in ("z-", "z+"):
        raise ValueError("Invalid mount face or model override")
    sensor.update(model)
    if sensor["material"] is not None:
        ceramic = _lookup(materials, sensor["material"], "ceramic")
        sensor["ceramic"] = ceramic
    for part, field, kind in (
        (sensor["electrodes"], "material", "electrode"),
        (sensor["bonding"], "adhesive_material", "adhesive"),
    ):
        if part[field] is not None:
            part["physical_properties"] = _lookup(materials, part[field], kind)
    contact = _lookup(
        instruments["contact_systems"], sensor["contact_system"], "contact"
    )
    contact["components"] = {
        name: _lookup(instruments["devices"], name, "device")
        for name in contact["components"]
    }
    sensor["contact"] = contact


def _resolve_catalog(path, doc):
    raw = [
        (path.parent / name).read_bytes()
        for name in ("materials.json", "instruments.json")
    ]
    materials, instruments = [
        json.loads(data, object_pairs_hook=_unique_pairs) for data in raw
    ]
    if materials["units"] != _UNITS or any(
        d["format_version"] != 1 for d in (materials, instruments)
    ):
        raise ValueError("Invalid component catalog version or units")
    entries = materials["materials"]
    for block in doc["blocks"].values():
        solid = _lookup(entries, block["material"], "solid")
        block["provenance"]["material"] = {
            "identifier": block["material"],
            "source": solid["source"],
            "nature": solid["nature"],
        }
        block["material"] = solid["properties"]
        if set(block["material"]) != {"rho", "c_s", "c_p", "nu"}:
            raise ValueError("Invalid solid properties or units")
        _check_constants(block["material"])
        for sensor in block["transducers"].values():
            _resolve_sensor(sensor, doc["transducer_models"], entries, instruments)
    return b"".join(raw), instruments["devices"]


class BlockMetadataHandler:
    """Read a versioned catalog. Return independent copies of selected records."""

    def __init__(self, blocks: dict, digest: str, devices: dict):
        self._blocks = blocks
        self.sha256 = digest
        self.devices = tuple(
            (name, spec.get("kind", name)) for name, spec in devices.items()
        )

    @classmethod
    def open(cls, path: Path | str) -> BlockMetadataHandler:
        """Validate native units and identities before selecting a block."""
        data = Path(path).read_bytes()
        doc = json.loads(data, object_pairs_hook=_unique_pairs)
        return cls._decode(doc, data, Path(path))

    @classmethod
    def _decode(cls, doc, data, path):
        if (
            doc.get("format_version") != 2
            or doc["units"] != _UNITS
            or doc["coordinates"] != _AXES
        ):
            raise ValueError("Unsupported block catalog version, units or coordinates")
        components, devices = _resolve_catalog(path, doc)
        data += components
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
        return cls(doc["blocks"], hashlib.sha256(data).hexdigest(), devices)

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
        catalog = cls._decode(doc, data, Path(path))
        block = catalog[key]
        props = dict(
            z_cm=block["geometry"]["z_cm"],
            metadata=block,
            thickness_cm=None,
            pzt_c=None,
        )
        # A symmetric pair specifies one numerical layer type, never a Tx role.
        sensors = [
            s for s in block["transducers"].values() if s["wave_type"] == wave.upper()
        ]
        if sensors:
            if len({s["model"] for s in sensors}) != 1:
                raise ValueError("Incompatible reference transducer models")
            sensor = sensors[0]
            props.update(
                thickness_cm=sensor["thickness_cm"],
                pzt_c=sensor["physical_constants"].get("c_" + wave),
            )
        return props
