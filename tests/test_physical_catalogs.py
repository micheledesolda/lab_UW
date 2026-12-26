"""Component references and installation identity in the physical catalogs."""

import json
from pathlib import Path

import pytest

from lab_uw.data_io.block_metadata import BlockMetadataHandler
from lab_uw.instrumentation.materials import shear_constants

CATALOG = Path(__file__).parents[1] / "configs/modeling/blocks.json"


def test_reference_pairs_have_independent_installations():
    blocks = BlockMetadataHandler.open(CATALOG)
    name = "steel_reference_Q80"
    sensors = blocks[name]["transducers"]
    assert len(sensors) == 4
    for wave in ("P", "S"):
        with pytest.raises(ValueError, match="Select one"):
            blocks.mounted_sensor(name, wave)
        a, b = [s for s in sensors.values() if s["wave_type"] == wave]
        assert a["model"] == b["model"] and a["face"] != b["face"]
        assert a["bonding"]["mounting_id"] != b["bonding"]["mounting_id"]
        assert a["contact"]["removable"]
        assert a["bonding"]["measured_thickness_cm"] is None
        assert a["electrodes"]["thickness_cm"] is None
    ceramic = sensors["reference_S_z-"]["ceramic"]["properties"]
    _, _, cd, _ = shear_constants(
        ceramic["relative_permittivity"], ceramic["d15_C_per_N"], ceramic["k15"]
    )
    assert cd == pytest.approx(39533226945.88237)


def test_incompatible_catalog_material(tmp_path):
    for filename in ("materials.json", "instruments.json"):
        (tmp_path / filename).write_bytes(CATALOG.with_name(filename).read_bytes())
    doc = json.loads(CATALOG.read_text())
    path = tmp_path / "blocks.json"
    for material in ("gold", "missing"):
        doc["blocks"]["MDS_side1"]["material"] = material
        path.write_text(json.dumps(doc))
        with pytest.raises(ValueError, match="incompatible solid"):
            BlockMetadataHandler.open(path)


def test_solid_provenance_and_confirmed_bonds():
    catalog = BlockMetadataHandler.open(CATALOG)
    materials = json.loads(CATALOG.with_name("materials.json").read_text())["materials"]
    for name in (
        "MDS_side1",
        "MDS_side2",
        "steel_reference_Q80",
        "central_block_titanium",
    ):
        block = catalog[name]
        origin = block["provenance"]["material"]
        solid = materials[origin["identifier"]]
        assert block["material"] == solid["properties"]
        assert (origin["source"], origin["nature"]) == (
            solid["source"],
            solid["nature"],
        )
        for sensor in block["transducers"].values():
            if name.startswith("MDS"):
                assert block["geometry"]["toothed_faces"] == ["z+"]
                assert sensor["face"] == "z-"
            bond = sensor["bonding"]
            assert bond["adhesive_material"] == "RS_9185002"
            assert bond["physical_properties"] == materials["RS_9185002"]
            assert bond["measured_thickness_cm"] is None
            assert sensor["electrodes"]["placement"] == "both major faces"
            assert sensor["electrodes"]["wrapped"] is False
            assert sensor["polarization"] is None
