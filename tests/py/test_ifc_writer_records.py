"""The full native IFC writer: stream_ngeom_to_ifc(..., model=...) against ifcopenshell as the oracle.

A synthetic model -- no downstream data -- with what a model writer states: a project with its
owner history, a site / building / storey / space structure with placements and property sets,
products of many classes (pipe segment and fitting, cable segment, duct segment, pump, tank,
fastener / weld, proxy, beam, tapered beam, plate) with the caller's GUIDs, materials, property
and quantity sets, openings and ports, a group, a distribution system serving a storey, a type and
a port connection. ifcopenshell reads the written file back and every fact is checked against the
description: class, GUID, name, container, placement (world bounding boxes through
ifcopenshell.geom), property / quantity sets, material, openings, ports, group and system members,
type, relationships, and the schema validation is clean (IFC4X3_ADD2 and IFC4).
"""

from __future__ import annotations

import math
import pathlib
import subprocess
import sys
import warnings

import pytest

from adacpp import cad

ios = pytest.importorskip("ifcopenshell")

_I = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
_PROJECT = "1ProjectGuidForTest0001"[:22]


def _g(n: int, prefix: str = "0Ad") -> str:
    """A valid, readable 22-char IFC GUID."""
    s = f"{prefix}{n:019d}"
    return s[:22]


def _at(x=0.0, y=0.0, z=0.0, rot_z_deg=0.0) -> list[float]:
    c, s = math.cos(math.radians(rot_z_deg)), math.sin(math.radians(rot_z_deg))
    return [c, s, 0.0, 0.0, -s, c, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, x, y, z, 1.0]


def _rect(w: float, h: float) -> dict:
    return {
        "kind": "polyline",
        "points": [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2), (-w / 2, -h / 2)],
    }


@pytest.fixture(scope="module")
def box_blob(tmp_path_factory) -> bytes:
    """An NGEOM blob of a 1 x 2 x 3 box with a corner at the origin (made by the native writer +
    reader, so the test needs nothing but adacpp)."""
    member = {
        "ifc_class": "IfcBuildingElementProxy",
        "guid": _g(999, "3Zz"),
        "name": "box",
        "placement": _I,
        "profile": {
            "kind": "curves",
            "outer": {"kind": "polyline", "points": [(0, 0), (1, 0), (1, 2), (0, 2), (0, 0)]},
        },
        "extrusion": {"origin": (0, 0, 0), "axis": (0, 0, 1), "ref": (1, 0, 0), "direction": (0, 0, 1), "depth": 3.0},
    }
    path = tmp_path_factory.mktemp("blob") / "box.ifc"
    cad.stream_ngeom_to_ifc([("box", b"", None, None, None, member)], str(path))
    ((blob, _meta),) = list(cad.IfcNgeomStream(str(path)))
    return bytes(blob)


def _model() -> dict:
    return {
        "project": {"guid": _PROJECT, "name": "SyntheticProject", "psets": {"ProjectInfo": {"revision": 3}}},
        "owner_history": {
            "person": {"identification": "tester", "roles": ["ENGINEER"]},
            "organization": {"identification": "ORG", "name": "Test Organisation"},
            "application": {"version": "1.0", "full_name": "test writer", "identifier": "TW"},
            "creation_date": 1_700_000_000,
        },
        "file": {"name": "synthetic.ifc", "time_stamp": "2026-01-01T00:00:00", "author": ["tester"]},
        "spatial": [
            {
                "ifc_class": "IfcSite",
                "guid": _g(1),
                "name": "Site",
                "attributes": {"CompositionType": "ELEMENT"},
                "psets": {"SiteInfo": {"area": 1000.5, "nested": {"a": 1, "b": "two"}}},
            },
            {
                "ifc_class": "IfcBuilding",
                "guid": _g(2),
                "name": "Building",
                "parent": _g(1),
                "placement": _at(10, 0, 0),
            },
            {
                "ifc_class": "IfcBuildingStorey",
                "guid": _g(3),
                "name": "Deck",
                "parent": _g(2),
                "placement": _at(10, 0, 5),
                "attributes": {"Elevation": 5.0},
                "long_name": "Main deck",
            },
            {
                "ifc_class": "IfcSpace",
                "guid": _g(4),
                "name": "Room",
                "parent": _g(3),
                "placement": _at(12, 0, 5),
                "predefined_type": "INTERNAL",
            },
            {
                "ifc_class": "IfcPump",
                "guid": _g(5),
                "name": "Pump1",
                "parent": _g(3),
                "placement": _at(20, 0, 5),
                "predefined_type": "ENDSUCTION",
                "psets": {"Pset_Equipment": {"tag": "P-1"}},
                "ports": [
                    {
                        "guid": _g(51),
                        "name": "suction",
                        "placement": _at(19, 0, 5),
                        "attributes": {"FlowDirection": "SINK", "SystemType": "WATERSUPPLY"},
                    },
                    {
                        "guid": _g(52),
                        "name": "discharge",
                        "placement": _at(21, 0, 5),
                        "attributes": {"FlowDirection": "SOURCE"},
                    },
                ],
            },
            {
                "ifc_class": "IfcTank",
                "guid": _g(6),
                "name": "Tank1",
                "parent": _g(3),
                "placement": _at(30, 0, 5),
                "ports": [
                    {
                        "guid": _g(61),
                        "name": "inlet",
                        "placement": _at(30, 0, 5),
                        "attributes": {"FlowDirection": "SINK"},
                    }
                ],
            },
        ],
        "groups": [
            {
                "ifc_class": "IfcGroup",
                "guid": _g(100),
                "name": "Steel",
                "description": "structural steel",
                "members": [_g(20), _g(21)],
            },
            {
                "ifc_class": "IfcDistributionSystem",
                "guid": _g(101),
                "name": "CoolingWater",
                "predefined_type": "WATERSUPPLY",
                "members": [_g(10), _g(11), _g(5)],
                "services": [_g(3)],
                "psets": {"SystemInfo": {"medium": "water"}},
            },
        ],
        "types": [
            {
                "ifc_class": "IfcBeamType",
                "guid": _g(200),
                "name": "IPE300",
                "predefined_type": "BEAM",
                "objects": [_g(20)],
                "psets": {"Section": {"h": 0.3}},
            },
        ],
        "relations": [
            {
                "ifc_class": "IfcRelConnectsPorts",
                "name": "flows_to",
                "attributes": {"RelatingPort": _g(52), "RelatedPort": _g(61)},
            },
        ],
    }


def _records(box: bytes) -> list[tuple]:
    def prod(n, cls, name, parent, at, **kw):
        d = {"ifc_class": cls, "guid": _g(n), "name": name, "parent": parent, "placement": at}
        d.update(kw)
        return d

    beam_profile = {"kind": "curves", "name": "IPE300", "outer": _rect(0.15, 0.3)}
    extrusion = {"origin": (0, 0, 0), "axis": (0, 0, 1), "ref": (1, 0, 0), "direction": (0, 0, 1), "depth": 4.0}
    return [
        # A pipe segment: blob body, material, nested + list + flat psets, quantities.
        (
            "pipe",
            box,
            [0.2, 0.4, 0.8, 1.0],
            None,
            None,
            prod(
                10,
                "IfcPipeSegment",
                "Pipe1",
                _g(3),
                _at(11, 1, 5),
                predefined_type="RIGIDSEGMENT",
                material={"name": "S316", "category": "Steel", "guid": _g(300)},
                psets={
                    "Properties": {
                        "FUNCTION": "cooling",
                        "dn": 100,
                        "tags": ["a", "b"],
                        "mixed": [1, 2.5],
                        "doc": {"rev": 2, "by": "x"},
                        "none": None,
                        "flag": True,
                    }
                },
                qsets={"Qto_PipeSegmentBaseQuantities": {"Length": ("length", 3.0), "GrossWeight": ("weight", 12.5)}},
            ),
        ),
        # A fitting with a revolve body (an elbow), contained in the storey.
        (
            "elbow",
            b"",
            None,
            None,
            None,
            prod(
                11,
                "IfcPipeFitting",
                "Elbow1",
                _g(3),
                _at(14, 0, 5),
                predefined_type="BEND",
                revolve={
                    "profile": {"kind": "circle_hollow", "radius": 0.05, "wall_thickness": 0.005},
                    "axis": ((0.2, 0.0, 0.0), (0.0, 1.0, 0.0)),
                    "angle": math.pi / 2,
                },
                material={"name": "S316"},
            ),
        ),
        # A cable segment swept along a directrix (fixed reference).
        (
            "cable",
            b"",
            None,
            None,
            None,
            prod(
                12,
                "IfcCableSegment",
                "Cable1",
                _g(4),
                _at(12, 0, 5),
                predefined_type="CABLESEGMENT",
                sweep={
                    "profile": {"kind": "curves", "outer": _rect(0.1, 0.05)},
                    "directrix": {"kind": "polyline", "points": [(0, 0, 0), (2, 0, 0), (2, 2, 0)]},
                    "fixed_reference": (0, 0, 1),
                },
            ),
        ),
        # A duct segment with a blob body and no material.
        ("duct", box, None, None, None, prod(13, "IfcDuctSegment", "Duct1", _g(3), _at(40, 0, 5))),
        # An equipment body: a part of the pump (aggregated into it).
        ("pumpbody", box, None, None, None, prod(14, "IfcBuildingElementProxy", "PumpBody", _g(5), _at(20, 0, 5))),
        # A beam and a tapered beam (member bodies).
        (
            "beam",
            b"",
            None,
            None,
            None,
            prod(
                20,
                "IfcBeam",
                "Beam1",
                _g(3),
                _at(10, 10, 5),
                profile=beam_profile,
                extrusion=extrusion,
                axis=((0, 0, 0), (0, 0, 4)),
                material={"name": "S355", "category": "Steel"},
                psets={"Properties": {"grade": "S355"}},
            ),
        ),
        (
            "tapered",
            b"",
            None,
            None,
            None,
            prod(
                21,
                "IfcBeam",
                "Tapered1",
                _g(3),
                _at(10, 12, 5),
                profile=beam_profile,
                extrusion={**extrusion, "end_profile": {"kind": "curves", "outer": _rect(0.15, 0.6)}},
                material={"name": "S355", "category": "Steel"},
            ),
        ),
        # A plate with an opening (a box hole) and a weld on it.
        (
            "plate",
            box,
            None,
            None,
            None,
            prod(
                22,
                "IfcPlate",
                "Plate1",
                _g(3),
                _at(50, 0, 5),
                openings=[{"guid": _g(400), "name": "hole", "blob": box, "placement": _at(50.25, 0.5, 5.5)}],
            ),
        ),
        (
            "weld",
            box,
            None,
            None,
            None,
            prod(
                23,
                "IfcFastener",
                "Weld1",
                _g(3),
                _at(50, 0, 8),
                predefined_type="WELD",
                axis=[(0, 0, 0), (1, 0, 0)],
                psets={"Pset_FastenerWeld": {"Type1": "fillet"}, "Properties": {"members": "[]"}},
            ),
        ),
        # A record with no description at all: an IfcBuildingElementProxy, never dropped.
        ("loose", box, None, [_at(60, 0, 0)], None),
    ]


@pytest.fixture(scope="module")
def written(tmp_path_factory, box_blob):
    path = tmp_path_factory.mktemp("model") / "model.ifc"
    stats = cad.stream_ngeom_to_ifc(_records(box_blob), str(path), model=_model(), strict=True)
    return path, stats


def _by_guid(f, g):
    return f.by_guid(g)


def _bbox(f, ent):
    import ifcopenshell.geom
    import numpy as np

    s = ifcopenshell.geom.settings()
    s.set("use-world-coords", True)
    body = [r for r in ent.Representation.Representations if r.RepresentationIdentifier == "Body"]
    shape = ifcopenshell.geom.create_shape(s, ent, body[0]) if body else ifcopenshell.geom.create_shape(s, ent)
    v = np.asarray(shape.geometry.verts).reshape(-1, 3)
    return v.min(axis=0), v.max(axis=0)


def test_probe():
    assert cad.ifc_writer_records_version() >= 1
    assert cad.ifc_member_records_version() >= 1


def test_audit(written):
    _path, stats = written
    assert stats["solids_in"] == len(_records(b"x"))
    assert stats["solids_skipped"] == 0
    assert stats["skipped"] == []


@pytest.mark.parametrize("schema", ["IFC4X3_ADD2", "IFC4"])
def test_schema_validation_clean(tmp_path, box_blob, schema):
    import ifcopenshell.validate

    path = tmp_path / f"model_{schema}.ifc"
    cad.stream_ngeom_to_ifc(_records(box_blob), str(path), schema=schema, model=_model(), strict=True)
    f = ios.open(str(path))
    assert f.schema_identifier.upper().startswith(schema[:6])
    logger = ifcopenshell.validate.json_logger()
    ifcopenshell.validate.validate(f, logger, express_rules=False)
    assert logger.statements == []


def test_project_owner_history_units(written):
    path, _ = written
    f = ios.open(str(path))
    (p,) = f.by_type("IfcProject")
    assert p.GlobalId == _PROJECT and p.Name == "SyntheticProject"
    (oh,) = f.by_type("IfcOwnerHistory")
    assert oh.OwningUser.ThePerson.Identification == "tester"
    assert oh.OwningUser.ThePerson.Roles[0].Role == "ENGINEER"
    assert oh.OwningApplication.ApplicationFullName == "test writer"
    assert oh.CreationDate == 1_700_000_000
    assert all(e.OwnerHistory == oh for e in f.by_type("IfcRoot"))
    units = {u.UnitType for u in f.by_type("IfcUnitAssignment")[0].Units}
    assert units == {"LENGTHUNIT", "AREAUNIT", "VOLUMEUNIT", "PLANEANGLEUNIT"}
    subs = {c.ContextIdentifier for c in f.by_type("IfcGeometricRepresentationSubContext")}
    assert subs == {"Body", "Axis", "Box"}
    import ifcopenshell.util.element as ue

    assert ue.get_psets(p)["ProjectInfo"]["revision"] == 3


def test_spatial_structure(written):
    import ifcopenshell.util.element as ue

    path, _ = written
    f = ios.open(str(path))
    site, bld, storey, space = (f.by_guid(_g(i)) for i in (1, 2, 3, 4))
    assert [e.is_a() for e in (site, bld, storey, space)] == ["IfcSite", "IfcBuilding", "IfcBuildingStorey", "IfcSpace"]
    assert ue.get_aggregate(site).is_a("IfcProject")
    assert ue.get_aggregate(bld) == site and ue.get_aggregate(storey) == bld and ue.get_aggregate(space) == storey
    assert storey.Elevation == 5.0 and storey.LongName == "Main deck"
    assert site.CompositionType == "ELEMENT" and space.PredefinedType == "INTERNAL"
    assert ue.get_psets(site)["SiteInfo"]["area"] == pytest.approx(1000.5)
    # A nested dict is an IfcComplexProperty (valid), not a property set inside a list.
    (cp,) = [p for p in f.by_type("IfcComplexProperty") if p.Name == "nested"]
    assert {p.Name for p in cp.HasProperties} == {"a", "b"}
    # Placements are relative to the parent's and land where the description puts them.
    import ifcopenshell.util.placement as up

    assert up.get_local_placement(storey.ObjectPlacement)[:3, 3].tolist() == pytest.approx([10, 0, 5])
    assert storey.ObjectPlacement.PlacementRelTo == bld.ObjectPlacement
    pump = f.by_guid(_g(5))
    assert pump.is_a("IfcPump") and pump.PredefinedType == "ENDSUCTION"
    assert ue.get_container(pump) == storey


_EXPECT = {
    10: ("IfcPipeSegment", "Pipe1", 3, (11, 1, 5)),
    11: ("IfcPipeFitting", "Elbow1", 3, None),
    12: ("IfcCableSegment", "Cable1", 4, None),
    13: ("IfcDuctSegment", "Duct1", 3, (40, 0, 5)),
    20: ("IfcBeam", "Beam1", 3, None),
    21: ("IfcBeam", "Tapered1", 3, None),
    22: ("IfcPlate", "Plate1", 3, (50, 0, 5)),
    23: ("IfcFastener", "Weld1", 3, (50, 0, 8)),
}


@pytest.mark.parametrize("n", sorted(_EXPECT))
def test_products(written, n):
    import ifcopenshell.util.element as ue

    path, _ = written
    f = ios.open(str(path))
    cls, name, parent, corner = _EXPECT[n]
    e = f.by_guid(_g(n))
    assert e.is_a() == cls and e.Name == name
    assert ue.get_container(e) == f.by_guid(_g(parent))
    if corner is not None:  # a box blob: world bbox = placement + (1, 2, 3)
        lo, hi = _bbox(f, e)
        assert lo.tolist() == pytest.approx(list(corner), abs=1e-6)
        assert (hi - lo).tolist() == pytest.approx([1, 2, 3], abs=1e-6)


def test_product_facts(written):
    import ifcopenshell.util.element as ue

    path, _ = written
    f = ios.open(str(path))
    pipe = f.by_guid(_g(10))
    assert pipe.PredefinedType == "RIGIDSEGMENT"
    ps = ue.get_psets(pipe)
    props = ps["Properties"]
    assert props["FUNCTION"] == "cooling" and props["dn"] == 100 and props["flag"] is True
    assert props["tags"] == ["a", "b"] and props["mixed"] == [1.0, 2.5]
    q = ue.get_psets(pipe, qtos_only=True)["Qto_PipeSegmentBaseQuantities"]
    assert q["Length"] == pytest.approx(3.0) and q["GrossWeight"] == pytest.approx(12.5)
    assert ue.get_material(pipe).Name == "S316"
    assert ue.get_material(f.by_guid(_g(11))).Name == "S316"  # shared by name
    rel = [r for r in f.by_type("IfcRelAssociatesMaterial") if r.RelatingMaterial.Name == "S316"]
    assert len(rel) == 1 and rel[0].GlobalId == _g(300)
    assert ue.get_material(f.by_guid(_g(20))).Name == "S355"
    # The weld: IfcFastener WELD, Axis before Body, its property sets.
    weld = f.by_guid(_g(23))
    assert weld.PredefinedType == "WELD"
    assert [r.RepresentationIdentifier for r in weld.Representation.Representations] == ["Axis", "Body"]
    assert ue.get_psets(weld)["Pset_FastenerWeld"]["Type1"] == "fillet"
    # The equipment body is a part of the pump.
    assert ue.get_aggregate(f.by_guid(_g(14))) == f.by_guid(_g(5))
    # Bodies of the profile kinds.
    assert f.by_guid(_g(11)).Representation.Representations[0].Items[0].is_a("IfcRevolvedAreaSolid")
    assert f.by_guid(_g(12)).Representation.Representations[0].Items[0].is_a("IfcFixedReferenceSweptAreaSolid")
    tapered = f.by_guid(_g(21)).Representation.Representations[-1].Items[0]
    assert tapered.is_a("IfcExtrudedAreaSolidTapered")


def test_tapered_beam_geometry(written):
    path, _ = written
    f = ios.open(str(path))
    lo, hi = _bbox(f, f.by_guid(_g(21)))
    # start 0.15 x 0.3, end 0.15 x 0.6, 4 long along z from (10, 12, 5)
    assert lo.tolist() == pytest.approx([10 - 0.075, 12 - 0.3, 5], abs=1e-6)
    assert hi.tolist() == pytest.approx([10 + 0.075, 12 + 0.3, 9], abs=1e-6)


def test_openings_ports_groups_types_relations(written):
    import ifcopenshell.util.element as ue
    import ifcopenshell.util.system as us

    path, _ = written
    f = ios.open(str(path))
    plate = f.by_guid(_g(22))
    (void,) = plate.HasOpenings
    hole = void.RelatedOpeningElement
    assert hole.GlobalId == _g(400) and hole.Name == "hole" and hole.PredefinedType == "OPENING"
    lo, _hi = _bbox(f, hole)
    assert lo.tolist() == pytest.approx([50.25, 0.5, 5.5], abs=1e-6)
    pump = f.by_guid(_g(5))
    assert {p.Name for p in us.get_ports(pump)} == {"suction", "discharge"}
    suction = f.by_guid(_g(51))
    assert suction.FlowDirection == "SINK" and suction.SystemType == "WATERSUPPLY"
    (conn,) = f.by_type("IfcRelConnectsPorts")
    assert conn.RelatingPort == f.by_guid(_g(52)) and conn.RelatedPort == f.by_guid(_g(61)) and conn.Name == "flows_to"
    grp = f.by_guid(_g(100))
    assert grp.is_a() == "IfcGroup" and grp.Description == "structural steel"
    assert {o.GlobalId for o in grp.IsGroupedBy[0].RelatedObjects} == {_g(20), _g(21)}
    sysm = f.by_guid(_g(101))
    assert sysm.is_a("IfcDistributionSystem") and sysm.PredefinedType == "WATERSUPPLY"
    assert {o.GlobalId for o in us.get_system_elements(sysm)} == {_g(10), _g(11), _g(5)}
    assert [b.GlobalId for b in sysm.ServicesBuildings[0].RelatedBuildings] == [_g(3)]
    assert ue.get_psets(sysm)["SystemInfo"]["medium"] == "water"
    bt = f.by_guid(_g(200))
    assert ue.get_type(f.by_guid(_g(20))) == bt
    assert ue.get_psets(bt)["Section"]["h"] == pytest.approx(0.3)


def test_anonymous_record_is_a_proxy(written):
    path, _ = written
    f = ios.open(str(path))
    named = {e.Name: e for e in f.by_type("IfcBuildingElementProxy")}
    assert "loose" in named
    lo, _ = _bbox(f, named["loose"])
    assert lo.tolist() == pytest.approx([60, 0, 0], abs=1e-6)


def test_guids_never_shared_between_models(tmp_path, box_blob):
    """Generated GUIDs come from the project GUID: two models never share one, and the same model
    written twice is byte-identical."""
    a, b, c = tmp_path / "a.ifc", tmp_path / "b.ifc", tmp_path / "c.ifc"
    m2 = _model()
    m2["project"]["guid"] = "2OtherProjectGuid00001"
    cad.stream_ngeom_to_ifc(_records(box_blob), str(a), model=_model())
    cad.stream_ngeom_to_ifc(_records(box_blob), str(b), model=m2)
    cad.stream_ngeom_to_ifc(_records(box_blob), str(c), model=_model())
    assert a.read_bytes() == c.read_bytes()
    fa, fb = ios.open(str(a)), ios.open(str(b))
    ga = {e.GlobalId for e in fa.by_type("IfcRoot")}
    gb = {e.GlobalId for e in fb.by_type("IfcRoot")}
    given = {_g(n) for n in (1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 20, 21, 22, 23, 51, 52, 61, 100, 101, 200, 300, 400)}
    assert len(ga) == len(fa.by_type("IfcRoot"))  # unique within the file
    assert (ga & gb) - given == set()


@pytest.mark.parametrize(
    "bad, match",
    [
        ({"ifc_class": "IfcNoSuchThing"}, "not an entity of the schema"),
        ({"ifc_class": "IfcElement"}, "abstract"),
        ({"predefined_type": "NOT_AN_ITEM", "ifc_class": "IfcPump"}, "not an item"),
        ({"guid": "short"}, "not a 22-character"),
        ({"guid": None}, "no guid"),
        ({"attributes": {"NoSuchAttr": 1}}, "has no attribute"),
    ],
)
def test_invalid_descriptions_raise(tmp_path, box_blob, bad, match):
    d = {"ifc_class": "IfcBuildingElementProxy", "guid": _g(1, "1Bd"), "name": "x"}
    d.update(bad)
    with pytest.raises(ValueError, match=match):
        cad.stream_ngeom_to_ifc([("x", box_blob, None, None, None, d)], str(tmp_path / "bad.ifc"), model={})


def test_several_placements_for_one_guid_raise(tmp_path, box_blob):
    d = {"ifc_class": "IfcBuildingElementProxy", "guid": _g(1, "1Bd"), "name": "x"}
    with pytest.raises(ValueError, match="several placements"):
        cad.stream_ngeom_to_ifc([("x", box_blob, None, [_I, _I], None, d)], str(tmp_path / "bad.ifc"), model={})


def test_unwritable_body_warns_or_raises(tmp_path):
    rec = (
        "empty",
        b"ADANGEOM" + (1).to_bytes(4, "little") + (0).to_bytes(4, "little") + (0).to_bytes(4, "little"),
        None,
        None,
        None,
        {"ifc_class": "IfcPipeSegment", "guid": _g(7, "1Bd"), "name": "empty"},
    )
    with pytest.warns(RuntimeWarning, match="not \\(fully\\) written"):
        st = cad.stream_ngeom_to_ifc([rec], str(tmp_path / "w.ifc"), model={})
    assert st["skipped"] and st["skipped"][0]["guid"] == _g(7, "1Bd")
    with pytest.raises(RuntimeError, match="not \\(fully\\) written"):
        cad.stream_ngeom_to_ifc([rec], str(tmp_path / "s.ifc"), model={}, strict=True)


def test_default_container_without_spatial(tmp_path, box_blob):
    import ifcopenshell.util.element as ue

    path = tmp_path / "flat.ifc"
    d = {"ifc_class": "IfcTank", "guid": _g(8, "1Bd"), "name": "t"}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cad.stream_ngeom_to_ifc([("t", box_blob, None, None, None, d)], str(path), model={"project": {"name": "P"}})
    f = ios.open(str(path))
    assert ue.get_container(f.by_guid(_g(8, "1Bd"))).is_a("IfcSpatialZone")
    # No project GUID given: a random one, so two such files never share generated GUIDs.
    path2 = tmp_path / "flat2.ifc"
    cad.stream_ngeom_to_ifc([("t", box_blob, None, None, None, d)], str(path2), model={"project": {"name": "P"}})
    assert f.by_type("IfcProject")[0].GlobalId != ios.open(str(path2)).by_type("IfcProject")[0].GlobalId


def test_legacy_header_declares_plane_angle_unit(tmp_path, box_blob):
    path = tmp_path / "legacy.ifc"
    cad.stream_ngeom_to_ifc([("b", box_blob, None, None, None)], str(path))
    f = ios.open(str(path))
    units = {u.UnitType for u in f.by_type("IfcUnitAssignment")[0].Units}
    assert units == {"LENGTHUNIT", "PLANEANGLEUNIT"}


def test_legacy_path_rejects_bodiless_product(tmp_path, box_blob):
    d = {"ifc_class": "IfcPipeSegment", "guid": _g(9, "1Bd"), "name": "p"}
    with pytest.raises(ValueError, match="model="):
        cad.stream_ngeom_to_ifc([("p", box_blob, None, None, None, d)], str(tmp_path / "x.ifc"))


def test_schema_table_is_current():
    """The checked-in attribute table matches the installed ifcopenshell's schemas."""
    tool = pathlib.Path(__file__).resolve().parents[2] / "tools" / "gen_ifc_schema_table.py"
    if not tool.exists():
        pytest.skip("source tree not available")
    table = tool.parents[1] / "src" / "cad" / "ifc_schema_table.h"
    made_with = next(
        ln.split()[-1] for ln in table.read_text(encoding="utf-8").splitlines() if ln.startswith("// ifcopenshell ")
    )
    if made_with != ios.version:
        pytest.skip(f"table generated with ifcopenshell {made_with}, {ios.version} installed")
    r = subprocess.run([sys.executable, str(tool), "--check"], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr


# -- two-writer parity: the same description written by ifcopenshell.api (the oracle writer) --------


def _oracle_file(model: dict, records: list[tuple]):
    """The model's semantic content (no geometry) written through ifcopenshell.api, the way an
    ifcopenshell-based model writer states it."""
    import ifcopenshell.api.aggregate as agg
    import ifcopenshell.api.group as grp
    import ifcopenshell.api.material as mat
    import ifcopenshell.api.project as proj
    import ifcopenshell.api.type as typ
    from ifcopenshell.api import nest, pset, root, spatial, system

    f = proj.create_file("IFC4X3")
    shortcuts = {"description": "Description", "object_type": "ObjectType", "tag": "Tag", "long_name": "LongName",
                 "predefined_type": "PredefinedType"}  # fmt: skip

    def make(d, default):
        e = root.create_entity(f, d.get("ifc_class") or default, name=d.get("name"))
        e.GlobalId = d["guid"]
        for k, attr in shortcuts.items():
            if d.get(k) is not None and hasattr(e, attr):
                setattr(e, attr, d[k])
        for k, v in (d.get("attributes") or {}).items():
            setattr(e, k, v)
        for name, props in (d.get("psets") or {}).items():
            # adapy's writer states a property it has no value for as an empty text, as the native one does
            flat = {k: "" if v is None else v for k, v in props.items() if not isinstance(v, (dict, list))}
            pset.edit_pset(f, pset.add_pset(f, e, name), properties=flat)
        for port in d.get("ports") or []:
            p = make(port, "IfcDistributionPort")
            nest.assign_object(f, related_objects=[p], relating_object=e)
        return e

    project = make({**model["project"], "ifc_class": "IfcProject"}, "IfcProject")
    by = {}
    for d in model["spatial"]:
        by[d["guid"]] = make(d, "IfcBuildingStorey")
    for d in model["spatial"]:
        e, parent = by[d["guid"]], by.get(d.get("parent")) or project
        if e.is_a("IfcSpatialElement"):
            agg.assign_object(f, products=[e], relating_object=parent)
        else:
            spatial.assign_container(f, products=[e], relating_structure=parent)
    mats = {}
    for _n, _b, _c, _t, _p, *rest in records:
        if not rest:
            continue
        d = rest[0]
        e = make(d, "IfcBuildingElementProxy")
        by[d["guid"]] = e
        parent = by[d["parent"]]
        if parent.is_a("IfcSpatialElement"):
            spatial.assign_container(f, products=[e], relating_structure=parent)
        else:
            agg.assign_object(f, products=[e], relating_object=parent)
        if d.get("material"):
            m = d["material"]
            if m["name"] not in mats:
                mats[m["name"]] = mat.add_material(f, name=m["name"], category=m.get("category"))
            mat.assign_material(f, products=[e], material=mats[m["name"]])
    for g in model["groups"]:
        if g.get("ifc_class", "IfcGroup") == "IfcGroup":
            ge = grp.add_group(f, name=g["name"], description=g.get("description"))
            ge.GlobalId = g["guid"]
            grp.assign_group(f, products=[by[m] for m in g["members"]], group=ge)
        else:
            ge = system.add_system(f, ifc_class=g["ifc_class"])
            ge.GlobalId, ge.Name, ge.PredefinedType = g["guid"], g["name"], g.get("predefined_type")
            system.assign_system(f, products=[by[m] for m in g["members"]], system=ge)
        for name, props in (g.get("psets") or {}).items():
            pset.edit_pset(f, pset.add_pset(f, ge, name), properties=props)
    for t in model["types"]:
        te = make(t, "IfcBeamType")
        typ.assign_type(f, related_objects=[by[o] for o in t["objects"]], relating_type=te)
    return f


def _facts(f) -> dict:
    """What a model reader takes from a file, per GlobalId of every rooted object."""
    import ifcopenshell.util.element as ue

    out = {}
    for e in f.by_type("IfcObjectDefinition"):
        if e.is_a("IfcOpeningElement"):
            continue
        container = ue.get_container(e) if e.is_a("IfcElement") else None
        parent = ue.get_aggregate(e)
        nested = ue.get_nest(e)
        psets = {k: {p: v for p, v in props.items() if p != "id" and isinstance(v, (str, int, float, bool))}
                 for k, props in ue.get_psets(e, psets_only=True).items()}  # fmt: skip
        m = ue.get_material(e) if e.is_a("IfcProduct") else None
        typ = ue.get_type(e) if e.is_a("IfcObject") else None
        out[e.GlobalId] = {
            "class": e.is_a(),
            "name": e.Name,
            "predefined": getattr(e, "PredefinedType", None),
            "container": container.GlobalId if container else None,
            "aggregate": parent.GlobalId if parent else None,
            "nest": nested.GlobalId if nested else None,
            "psets": psets,
            "material": m.Name if m is not None and m.is_a("IfcMaterial") else None,
            "type": typ.GlobalId if typ else None,
            "groups": sorted(g.GlobalId for g in ue.get_groups(e)) if e.is_a("IfcObject") else [],
        }
    return out


def test_parity_with_ifcopenshell_writer(written):
    """Read back with ifcopenshell, the native file states the same objects, classes, names,
    predefined types, containment, aggregation, nesting, property sets, materials, types and group
    memberships as the same description written through ifcopenshell.api."""
    path, _ = written
    native = _facts(ios.open(str(path)))
    oracle = _facts(_oracle_file(_model(), _records(b"")))
    named = {g for g, v in oracle.items() if not v["class"].startswith("IfcRel")}
    # The native file also has the description-less proxy (no GUID of its own): not in the oracle.
    extra = {g for g, v in native.items() if v["name"] == "loose"}
    assert set(native) - extra == named
    diffs = {g: (oracle[g], native[g]) for g in named if oracle[g] != native[g]}
    assert diffs == {}


# -- level 2: material profile sets, parametric and shared profiles, valid tapered profiles ----------


def _ipe(key="IPE300", h=0.3, b=0.15):
    return {
        "kind": "parametric",
        "ifc_class": "IfcIShapeProfileDef",
        "name": key,
        "key": key if h == 0.3 else f"{key}-{h}",
        "attributes": {"OverallWidth": b, "OverallDepth": h, "WebThickness": 0.0071, "FlangeThickness": 0.0107},
        "properties": {"ADA_Section": {"sec_type": "IG", "h": h}},
    }


def _mp(name="IPE300", cardinal=5):
    # What adapy's writer states for a beam: IfcMaterialProfile(Name=section, 'A material profile',
    # material, profile, $, 'LoadBearing') in an IfcMaterialProfileSet named after the section.
    return {"name": name, "description": "A material profile", "category": "LoadBearing", "set_name": name,
            "cardinal_point": cardinal}  # fmt: skip


def _beam_records():
    ext = {"origin": (0, 0, 0), "axis": (0, 0, 1), "ref": (1, 0, 0), "direction": (0, 0, 1), "depth": 4.0}
    s355 = {"name": "S355", "category": "Steel"}

    def beam(n, x, **kw):
        d = {"ifc_class": "IfcBeam", "guid": _g(n, "2Bm"), "name": f"B{n}", "parent": _g(3), "placement": _at(x, 20, 5),
             "profile": _ipe(), "extrusion": ext, "material": s355, "material_profile": _mp(),
             "axis": ((0, 0, 0), (0, 0, 4)), "object_type": "Beam", "description": "IPE300"}  # fmt: skip
        d.update(kw)
        return (d["name"], b"", None, None, None, d)

    arb = lambda w, h: {"kind": "curves", "name": "RECT", "outer": _rect(w, h)}
    i_poly = lambda h: {"kind": "curves", "name": "Ipoly", "outer": {"kind": "polyline", "points": [
        (-0.075, -h / 2), (0.075, -h / 2), (0.075, -h / 2 + 0.01), (0.004, -h / 2 + 0.01), (0.004, h / 2 - 0.01),
        (0.075, h / 2 - 0.01), (0.075, h / 2), (-0.075, h / 2), (-0.075, h / 2 - 0.01), (-0.004, h / 2 - 0.01),
        (-0.004, -h / 2 + 0.01), (-0.075, -h / 2 + 0.01), (-0.075, -h / 2)]}}  # fmt: skip
    return [
        beam(1, 0),
        beam(2, 2),
        beam(3, 4, material_profile=_mp(cardinal=8)),  # same set, another usage
        # tapered, parametric both ends: same class -> valid as is
        beam(4, 6, extrusion={**ext, "end_profile": _ipe(h=0.5)}),
        # tapered, arbitrary, end = start scaled -> IfcDerivedProfileDef of the start
        beam(
            5, 8, profile=arb(0.2, 0.3), extrusion={**ext, "end_profile": arb(0.2, 0.6)}, material_profile=_mp("RECT")
        ),
        # tapered, arbitrary, not a scale (constant flange thickness) -> written as given
        beam(6, 10, profile=i_poly(0.3), extrusion={**ext, "end_profile": i_poly(0.5)}, material_profile=_mp("Ipoly")),
        # a column through the same shared profile
        beam(7, 12, ifc_class="IfcColumn", object_type=None),
    ]


@pytest.fixture(scope="module")
def beams_written(tmp_path_factory):
    path = tmp_path_factory.mktemp("beams") / "beams.ifc"
    model = _model()
    model["groups"], model["types"], model["relations"] = [], [], []
    model["types"] = [{"ifc_class": "IfcBeamType", "guid": _g(900, "2Bm"), "name": "IPE300", "description": "IPE300",
                       "predefined_type": "BEAM", "objects": [_g(n, "2Bm") for n in (1, 2, 3, 4, 5, 6)]}]  # fmt: skip
    cad.stream_ngeom_to_ifc(_beam_records(), str(path), model=model, strict=True)
    return path


def test_probe_level_2():
    assert cad.ifc_writer_records_version() >= 2


@pytest.mark.parametrize("schema", ["IFC4X3_ADD2", "IFC4"])
def test_level2_schema_validation_clean(tmp_path, schema):
    import ifcopenshell.validate

    path = tmp_path / f"beams_{schema}.ifc"
    model = _model()
    model["groups"], model["types"], model["relations"] = [], [], []
    cad.stream_ngeom_to_ifc(_beam_records(), str(path), schema=schema, model=model, strict=True)
    logger = ifcopenshell.validate.json_logger()
    ifcopenshell.validate.validate(ios.open(str(path)), logger, express_rules=False)
    assert logger.statements == []


def test_material_profile_set_usage(beams_written):
    import ifcopenshell.util.element as ue

    f = ios.open(str(beams_written))
    # one shared parametric profile (and its parameter set) for every member of the section
    ishapes = [p for p in f.by_type("IfcIShapeProfileDef") if p.ProfileName == "IPE300" and p.OverallDepth == 0.3]
    assert len(ishapes) == 1
    assert len([pp for pp in f.by_type("IfcProfileProperties") if pp.ProfileDefinition == ishapes[0]]) == 1
    usages = set()
    for n in (1, 2, 3, 7):
        e = f.by_guid(_g(n, "2Bm"))
        usage = ue.get_material(e)
        assert usage.is_a("IfcMaterialProfileSetUsage")
        usages.add(usage.id())
        (mp,) = usage.ForProfileSet.MaterialProfiles
        assert usage.ForProfileSet.Name == "IPE300"
        assert (mp.Name, mp.Description, mp.Category) == ("IPE300", "A material profile", "LoadBearing")
        assert mp.Material.Name == "S355" and mp.Profile == ishapes[0]
        assert usage.CardinalPoint == (8 if n == 3 else 5)
        body = next(r for r in e.Representation.Representations if r.RepresentationIdentifier == "Body")
        assert body.Items[0].SweptArea == ishapes[0]
        # exactly one material association (IfcBuiltElement.MaxOneMaterialAssociation)
        assert len([r for r in e.HasAssociations if r.is_a("IfcRelAssociatesMaterial")]) == 1
    assert len(usages) == 2  # cardinal 5 shared, 8 its own
    assert len({u.ForProfileSet.id() for u in f.by_type("IfcMaterialProfileSetUsage")
                if u.ForProfileSet.Name == "IPE300"}) == 1  # fmt: skip
    lo, hi = _bbox(f, f.by_guid(_g(1, "2Bm")))
    assert (hi - lo).tolist() == pytest.approx([0.15, 0.3, 4.0], abs=1e-6)


def _tapered_ok(solid) -> bool:
    """IFC's IfcTaperedSweptAreaProfiles, as the schema states it."""
    start, end = solid.SweptArea, solid.EndSweptArea
    if end.is_a("IfcDerivedProfileDef"):
        return end.ParentProfile == start
    return start.is_a("IfcParameterizedProfileDef") and start.is_a() == end.is_a()


def test_tapered_profiles(beams_written):
    f = ios.open(str(beams_written))

    def body(n):
        e = f.by_guid(_g(n, "2Bm"))
        return next(r for r in e.Representation.Representations if r.RepresentationIdentifier == "Body").Items[0]

    para, scaled, other = body(4), body(5), body(6)
    assert para.is_a("IfcExtrudedAreaSolidTapered") and _tapered_ok(para)
    assert para.EndSweptArea.is_a("IfcIShapeProfileDef") and para.EndSweptArea.OverallDepth == 0.5
    assert scaled.EndSweptArea.is_a("IfcDerivedProfileDef") and _tapered_ok(scaled)
    op = scaled.EndSweptArea.Operator
    assert op.is_a("IfcCartesianTransformationOperator2DnonUniform") and (op.Scale, op.Scale2) == (1.0, 2.0)
    assert not _tapered_ok(other)  # not a scale of its start: written as given
    for n, (dy0, dy1) in ((4, (0.3, 0.5)), (5, (0.3, 0.6))):
        lo, hi = _bbox(f, f.by_guid(_g(n, "2Bm")))
        assert (hi - lo)[1] == pytest.approx(max(dy0, dy1), abs=1e-6)
        assert (hi - lo)[2] == pytest.approx(4.0, abs=1e-6)


def _oracle_beam_facts(e):
    import ifcopenshell.util.element as ue

    usage = ue.get_material(e)
    (mp,) = usage.ForProfileSet.MaterialProfiles
    return {
        "class": e.is_a(),
        "material_kind": usage.is_a(),
        "set": usage.ForProfileSet.Name,
        "mp": (mp.Name, mp.Description, mp.Category, mp.Priority),
        "material": mp.Material.Name,
        "profile": (mp.Profile.is_a(), mp.Profile.ProfileName),
        "cardinal": usage.CardinalPoint,
        "type": ue.get_type(e).Name if ue.get_type(e) else None,
        "object_type": e.ObjectType,
        "description": e.Description,
    }


def test_level2_parity_with_ifcopenshell_beam_writer(beams_written):
    """The same beams stated the way adapy's ifcopenshell writer states them (add_material_assignment:
    IfcMaterialProfile -> IfcMaterialProfileSet -> IfcMaterialProfileSetUsage, IfcBeamType) read
    back identically."""
    import ifcopenshell.api.material as mat
    import ifcopenshell.api.project as proj
    import ifcopenshell.api.type as typ
    from ifcopenshell.api import root

    f = proj.create_file("IFC4X3")
    steel = mat.add_material(f, name="S355", category="Steel")
    profiles = {}
    btype = root.create_entity(f, "IfcBeamType", name="IPE300", predefined_type="BEAM")
    oracle = {}
    for _n, _b, _c, _t, _p, d in _beam_records():
        p = d["profile"]
        key = p.get("key") or id(p)
        if key not in profiles:
            if p["kind"] == "parametric":
                profiles[key] = f.create_entity(
                    p["ifc_class"], ProfileType="AREA", ProfileName=p["name"], **p["attributes"]
                )
            else:
                profiles[key] = f.create_entity(
                    "IfcArbitraryClosedProfileDef", ProfileType="AREA", ProfileName=p["name"]
                )
        e = root.create_entity(f, d["ifc_class"], name=d["name"])
        e.GlobalId, e.ObjectType, e.Description = d["guid"], d.get("object_type"), d.get("description")
        m = d["material_profile"]
        mp = f.createIfcMaterialProfile(m["name"], m["description"], steel, profiles[key], None, m["category"])
        mps = f.createIfcMaterialProfileSet(m["set_name"], None, [mp], None)
        usage = f.create_entity("IfcMaterialProfileSetUsage", mps, m["cardinal_point"])
        f.createIfcRelAssociatesMaterial(ios.guid.new(), None, None, None, [e], usage)
        if d["guid"] != _g(7, "2Bm"):
            typ.assign_type(f, related_objects=[e], relating_type=btype)
        e.ObjectType = d.get("object_type")  # assign_type clears it; adapy states it alongside the type
        oracle[d["guid"]] = _oracle_beam_facts(e)
    native_f = ios.open(str(beams_written))
    native = {g: _oracle_beam_facts(native_f.by_guid(g)) for g in oracle}
    diffs = {(g, k): (oracle[g][k], native[g][k]) for g in oracle for k in oracle[g] if oracle[g][k] != native[g][k]}
    assert diffs == {}


# -- level 3: CSG primitives, tessellated face sets, mapped items, TRI_MESH and B-spline bodies ------

_CUBE = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
_CUBE_QUADS = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
_TET = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
_TET_TRIS = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]]
_POS = {"origin": (0.0, 0.0, 0.0), "axis": (0.0, 0.0, 1.0), "ref": (1.0, 0.0, 0.0)}

# kind -> (item, expected body bbox size)
_ITEMS = {
    "block": ({"kind": "block", "position": _POS, "x_length": 1.0, "y_length": 2.0, "z_length": 3.0}, (1, 2, 3)),
    "cylinder": ({"kind": "cylinder", "position": _POS, "height": 2.0, "radius": 0.5}, (1, 1, 2)),
    "cone": ({"kind": "cone", "position": _POS, "height": 2.0, "bottom_radius": 0.5}, (1, 1, 2)),
    "sphere": ({"kind": "sphere", "position": _POS, "radius": 0.75}, (1.5, 1.5, 1.5)),
    "pyramid": ({"kind": "pyramid", "position": _POS, "x_length": 1.0, "y_length": 2.0, "height": 1.5}, (1, 2, 1.5)),
    "triangulated": ({"kind": "triangulated", "coordinates": _TET, "faces": _TET_TRIS, "closed": True}, (1, 1, 1)),
    "polygonal": ({"kind": "polygonal", "coordinates": _CUBE, "faces": _CUBE_QUADS, "closed": True}, (1, 1, 1)),
}
# ifcopenshell (0.9) builds no shape for IfcRightCircularCylinder / IfcRightCircularCone, whoever
# writes them: their geometry is checked by attribute, not by the oracle's mesh.
_NO_ORACLE_GEOMETRY = ("cylinder", "cone")
_ITEM_CLASS = {
    "block": "IfcBlock", "cylinder": "IfcRightCircularCylinder", "cone": "IfcRightCircularCone",
    "sphere": "IfcSphere", "pyramid": "IfcRectangularPyramid", "triangulated": "IfcTriangulatedFaceSet",
    "polygonal": "IfcPolygonalFaceSet",
}  # fmt: skip


def _tri_mesh_blob() -> bytes:
    import struct

    payload = struct.pack("<i", len(_TET)) + b"".join(struct.pack("<3d", *p) for p in _TET)
    flat = [i for t in _TET_TRIS for i in t]
    payload += struct.pack("<i", len(flat)) + struct.pack(f"<{len(flat)}i", *flat)
    out = b"ADANGEOM" + struct.pack("<ii", 1, 1) + struct.pack("<ii", 68, len(payload)) + payload
    return out + struct.pack("<i", 1) + struct.pack("<ii", 0, 3) + b"tet"


def _l3_records(spline_blob: bytes):
    recs = []
    for n, (kind, (item, _size)) in enumerate(_ITEMS.items()):
        d = {"ifc_class": "IfcBuildingElementProxy", "guid": _g(n, "3It"), "name": kind, "parent": _g(3),
             "placement": _at(100 + 3 * n, 0, 0), "items": [item], "color": [0.8, 0.2, 0.2, 1.0]}  # fmt: skip
        recs.append((kind, b"", None, None, None, d))
    # a pre-triangulated body (TRI_MESH) through the blob
    recs.append(("trimesh", _tri_mesh_blob(), None, None, None,
                 {"ifc_class": "IfcBuildingElementProxy", "guid": _g(50, "3It"), "name": "trimesh", "parent": _g(3),
                  "placement": _at(130, 0, 0)}))  # fmt: skip
    # mapped copies of the block's body: two items, one scaled 2x
    scaled = [2.0, 0, 0, 0, 0, 2.0, 0, 0, 0, 0, 2.0, 0, 5.0, 0, 0, 1.0]
    recs.append(("instances", b"", None, None, None,
                 {"ifc_class": "IfcBuildingElementProxy", "guid": _g(60, "3It"), "name": "instances", "parent": _g(3),
                  "placement": _at(140, 0, 0),
                  "mapped_items": [{"source": _g(0, "3It"), "transform": _I}, {"source": _g(0, "3It"),
                                                                              "transform": scaled}]}))  # fmt: skip
    recs.append(("instance2", b"", None, None, None,
                 {"ifc_class": "IfcBuildingElementProxy", "guid": _g(61, "3It"), "name": "instance2", "parent": _g(3),
                  "placement": _at(160, 0, 0), "mapped_items": [{"source": _g(0, "3It")}]}))  # fmt: skip
    # a curved (B-spline) plate body through the blob
    recs.append(("spline", spline_blob, None, None, None,
                 {"ifc_class": "IfcPlate", "guid": _g(70, "3It"), "name": "spline", "parent": _g(3),
                  "placement": _at(170, 0, 0)}))  # fmt: skip
    return recs


@pytest.fixture(scope="module")
def spline_blob(tmp_path_factory) -> bytes:
    """An NGEOM blob of a closed shell with one B-spline face (a unit cube whose top is a degree-1x1
    B-spline surface), authored with ifcopenshell and read by the native reader."""
    import ifcopenshell.api.project as proj

    f = proj.create_file("IFC4X3")
    P = [f.createIfcCartesianPoint(tuple(map(float, p))) for p in _CUBE]
    V = [f.createIfcVertexPoint(p) for p in P]
    edges = {}

    def edge(a, b):
        key = (min(a, b), max(a, b))
        if key not in edges:
            line = f.createIfcPolyline([P[key[0]], P[key[1]]])
            edges[key] = f.createIfcEdgeCurve(V[key[0]], V[key[1]], line, True)
        return f.createIfcOrientedEdge(None, None, edges[key], key == (a, b))

    def plane(origin, normal):
        ax = f.createIfcAxis2Placement3D(f.createIfcCartesianPoint(origin), f.createIfcDirection(normal), None)
        return f.createIfcPlane(ax)

    planes = [plane((0., 0., 0.), (0., 0., -1.)), None, plane((0., 0., 0.), (0., -1., 0.)),
              plane((1., 0., 0.), (1., 0., 0.)), plane((0., 1., 0.), (0., 1., 0.)),
              plane((0., 0., 0.), (-1., 0., 0.))]  # fmt: skip
    top = f.createIfcBSplineSurfaceWithKnots(
        1, 1, [[P[4], P[7]], [P[5], P[6]]], "UNSPECIFIED", False, False, False, [2, 2], [2, 2], [0.0, 1.0],
        [0.0, 1.0], "UNSPECIFIED")  # fmt: skip
    faces = []
    for k, quad in enumerate(_CUBE_QUADS):
        loop = f.createIfcEdgeLoop([edge(quad[i], quad[(i + 1) % 4]) for i in range(4)])
        surf = top if k == 1 else planes[k]
        faces.append(f.createIfcAdvancedFace([f.createIfcFaceOuterBound(loop, True)], surf, True))
    brep = f.createIfcAdvancedBrep(f.createIfcClosedShell(faces))
    ctx = f.createIfcGeometricRepresentationContext(None, "Model", 3, 1e-5,
                                                    f.createIfcAxis2Placement3D(P[0], None, None), None)  # fmt: skip
    rep = f.createIfcShapeRepresentation(ctx, "Body", "AdvancedBrep", [brep])
    pr = f.createIfcProject(ios.guid.new(), None, "p", None, None, None, None, [ctx], None)
    pr.UnitsInContext = f.createIfcUnitAssignment([f.createIfcSIUnit(None, "LENGTHUNIT", None, "METRE")])
    site = f.createIfcSite(ios.guid.new(), None, "s")
    f.createIfcRelAggregates(ios.guid.new(), None, None, None, pr, [site])
    plate = f.createIfcPlate(ios.guid.new(), None, "spline", None, None,
                             f.createIfcLocalPlacement(None, f.createIfcAxis2Placement3D(P[0], None, None)),
                             f.createIfcProductDefinitionShape(None, None, [rep]))  # fmt: skip
    f.createIfcRelContainedInSpatialStructure(ios.guid.new(), None, None, None, [plate], site)
    path = tmp_path_factory.mktemp("spline") / "spline.ifc"
    f.write(str(path))
    ((blob, _meta),) = list(cad.IfcNgeomStream(str(path)))
    return bytes(blob)


@pytest.fixture(scope="module")
def l3_written(tmp_path_factory, spline_blob):
    path = tmp_path_factory.mktemp("l3") / "l3.ifc"
    m = _model()
    m["groups"], m["types"], m["relations"] = [], [], []
    stats = cad.stream_ngeom_to_ifc(_l3_records(spline_blob), str(path), model=m, strict=True)
    return path, stats


def test_probe_level_3():
    assert cad.ifc_writer_records_version() >= 3


@pytest.mark.parametrize("schema", ["IFC4X3_ADD2", "IFC4"])
def test_level3_schema_validation_clean(tmp_path, spline_blob, schema):
    import ifcopenshell.validate

    path = tmp_path / f"l3_{schema}.ifc"
    m = _model()
    m["groups"], m["types"], m["relations"] = [], [], []
    cad.stream_ngeom_to_ifc(_l3_records(spline_blob), str(path), schema=schema, model=m, strict=True)
    logger = ifcopenshell.validate.json_logger()
    ifcopenshell.validate.validate(ios.open(str(path)), logger, express_rules=False)
    assert logger.statements == []


@pytest.mark.parametrize("kind", sorted(_ITEMS))
def test_items_csg_and_tessellated(l3_written, kind):
    path, _ = l3_written
    f = ios.open(str(path))
    n = list(_ITEMS).index(kind)
    e = f.by_guid(_g(n, "3It"))
    (body,) = e.Representation.Representations
    assert body.RepresentationType == ("Tessellation" if kind in ("triangulated", "polygonal") else "CSG")
    assert body.Items[0].is_a(_ITEM_CLASS[kind])
    assert body.Items[0].StyledByItem  # coloured
    if kind in _NO_ORACLE_GEOMETRY:
        it = body.Items[0]
        assert (it.Height, getattr(it, "Radius", None) or it.BottomRadius) == (2.0, 0.5)
        return
    lo, hi = _bbox(f, e)
    assert (hi - lo).tolist() == pytest.approx(list(_ITEMS[kind][1]), abs=1e-3)
    want_lo = [100 + 3 * n, 0, 0]
    if kind in ("cylinder", "cone", "sphere"):
        r = (hi - lo)[0] / 2
        want_lo = [100 + 3 * n - r, -r, -r if kind == "sphere" else 0]
    if kind == "pyramid":
        want_lo = [100 + 3 * n, 0, 0]
    assert lo.tolist() == pytest.approx(want_lo, abs=1e-3)


def test_tri_mesh_blob_is_a_triangulated_face_set(l3_written):
    path, _ = l3_written
    f = ios.open(str(path))
    e = f.by_guid(_g(50, "3It"))
    item = e.Representation.Representations[0].Items[0]
    assert item.is_a("IfcTriangulatedFaceSet") and len(item.CoordIndex) == 4
    lo, hi = _bbox(f, e)
    assert lo.tolist() == pytest.approx([130, 0, 0], abs=1e-6) and (hi - lo).tolist() == pytest.approx([1, 1, 1])


def test_mapped_items_share_one_representation_map(l3_written):
    path, _ = l3_written
    f = ios.open(str(path))
    (rmap,) = f.by_type("IfcRepresentationMap")
    src = f.by_guid(_g(0, "3It"))
    assert rmap.MappedRepresentation == src.Representation.Representations[0]
    inst = f.by_guid(_g(60, "3It"))
    (rep,) = inst.Representation.Representations
    assert rep.RepresentationType == "MappedRepresentation" and len(rep.Items) == 2
    assert all(i.is_a("IfcMappedItem") and i.MappingSource == rmap for i in rep.Items)
    op = rep.Items[1].MappingTarget
    assert op.is_a("IfcCartesianTransformationOperator3DnonUniform") and (op.Scale, op.Scale2, op.Scale3) == (2, 2, 2)
    lo, hi = _bbox(f, inst)
    # the 1x2x3 block at (140,0,0) and its 2x copy at (145,0,0): 2x4x6 up to x 147
    assert lo.tolist() == pytest.approx([140, 0, 0], abs=1e-6)
    assert hi.tolist() == pytest.approx([147, 4, 6], abs=1e-6)
    lo2, hi2 = _bbox(f, f.by_guid(_g(61, "3It")))
    assert lo2.tolist() == pytest.approx([160, 0, 0], abs=1e-6) and (hi2 - lo2).tolist() == pytest.approx([1, 2, 3])


def test_spline_plate_is_an_advanced_brep(l3_written):
    path, _ = l3_written
    f = ios.open(str(path))
    e = f.by_guid(_g(70, "3It"))
    (body,) = e.Representation.Representations
    assert body.RepresentationType == "AdvancedBrep" and body.Items[0].is_a("IfcAdvancedBrep")
    surfaces = {fc.FaceSurface.is_a() for fc in body.Items[0].Outer.CfsFaces}
    assert "IfcBSplineSurfaceWithKnots" in surfaces
    lo, hi = _bbox(f, e)
    assert lo.tolist() == pytest.approx([170, 0, 0], abs=1e-6) and (hi - lo).tolist() == pytest.approx([1, 1, 1])


def test_level3_parity_with_ifcopenshell(l3_written):
    """The same CSG and tessellated items written through ifcopenshell, placed the same way, give the
    same geometry when ifcopenshell builds both."""
    import ifcopenshell.api.context as ctxapi
    import ifcopenshell.api.project as proj
    from ifcopenshell.api import root, unit

    f = proj.create_file("IFC4X3")
    pr = root.create_entity(f, "IfcProject", name="oracle")
    unit.assign_unit(f, length={"is_metric": True, "raw": "METERS"})
    model = ctxapi.add_context(f, context_type="Model")
    body = ctxapi.add_context(f, context_type="Model", context_identifier="Body", target_view="MODEL_VIEW",
                              parent=model)  # fmt: skip
    del pr
    native = ios.open(str(l3_written[0]))
    for n, (kind, (item, _s)) in enumerate(_ITEMS.items()):
        pos = f.createIfcAxis2Placement3D(f.createIfcCartesianPoint((0.0, 0.0, 0.0)), f.createIfcDirection((0.0, 0.0, 1.0)),
                                          f.createIfcDirection((1.0, 0.0, 0.0)))  # fmt: skip
        if kind == "block":
            it = f.createIfcBlock(pos, 1.0, 2.0, 3.0)
        elif kind == "cylinder":
            it = f.createIfcRightCircularCylinder(pos, 2.0, 0.5)
        elif kind == "cone":
            it = f.createIfcRightCircularCone(pos, 2.0, 0.5)
        elif kind == "sphere":
            it = f.createIfcSphere(pos, 0.75)
        elif kind == "pyramid":
            it = f.createIfcRectangularPyramid(pos, 1.0, 2.0, 1.5)
        elif kind == "triangulated":
            pl = f.createIfcCartesianPointList3D([tuple(map(float, p)) for p in _TET])
            it = f.createIfcTriangulatedFaceSet(pl, None, True, [[i + 1 for i in t] for t in _TET_TRIS], None)
        else:
            pl = f.createIfcCartesianPointList3D([tuple(map(float, p)) for p in _CUBE])
            faces = [f.createIfcIndexedPolygonalFace([i + 1 for i in q]) for q in _CUBE_QUADS]
            it = f.createIfcPolygonalFaceSet(pl, True, faces, None)
        rep = f.createIfcShapeRepresentation(body, "Body", "CSG", [it])
        lp = f.createIfcLocalPlacement(None, f.createIfcAxis2Placement3D(
            f.createIfcCartesianPoint((100.0 + 3 * n, 0.0, 0.0)), None, None))  # fmt: skip
        e = f.createIfcBuildingElementProxy(ios.guid.new(), None, kind, None, None, lp,
                                            f.createIfcProductDefinitionShape(None, None, [rep]))  # fmt: skip
        ne = native.by_guid(_g(n, "3It"))
        if kind in _NO_ORACLE_GEOMETRY:  # compared by attribute (Position aside)
            nit = ne.Representation.Representations[0].Items[0]
            assert nit.is_a() == it.is_a() and list(nit)[1:] == list(it)[1:], kind
            continue
        olo, ohi = _bbox(f, e)
        nlo, nhi = _bbox(native, ne)
        assert nlo.tolist() == pytest.approx(olo.tolist(), abs=1e-6), kind
        assert nhi.tolist() == pytest.approx(ohi.tolist(), abs=1e-6), kind


@pytest.mark.parametrize(
    "item, match",
    [
        ({"kind": "torus"}, "unknown kind"),
        ({"kind": "block", "x_length": 1.0, "y_length": 1.0}, "z_length"),
        ({"kind": "triangulated", "coordinates": _TET, "faces": [[0, 1, 9]]}, "out of range"),
    ],
)
def test_invalid_items_raise(tmp_path, item, match):
    d = {"ifc_class": "IfcBuildingElementProxy", "guid": _g(1, "1Bd"), "name": "x", "items": [item]}
    with pytest.raises(ValueError, match=match):
        cad.stream_ngeom_to_ifc([("x", b"", None, None, None, d)], str(tmp_path / "bad.ifc"), model={})


def test_mapping_an_unwritten_source_raises(tmp_path):
    d = {"ifc_class": "IfcBuildingElementProxy", "guid": _g(1, "1Bd"), "name": "x",
         "mapped_items": [{"source": _g(2, "1Bd")}]}  # fmt: skip
    with pytest.raises(ValueError, match="not a product with a body written before"):
        cad.stream_ngeom_to_ifc([("x", b"", None, None, None, d)], str(tmp_path / "bad.ifc"), model={})


# -- level 4: entity values (curves, grids, alignment directrices), cuts on any body, wire bodies,
# unused materials, schema queries ----------------------------------------------------------------


def _e(cls, **attrs):
    return {"ifc_class": cls, "attributes": attrs}


def _pt(*c):
    return _e("IfcCartesianPoint", Coordinates=[float(x) for x in c])


def _dir(*c):
    return _e("IfcDirection", DirectionRatios=[float(x) for x in c])


def _pv(x):
    return {"type": "IfcParameterValue", "value": float(x)}


def _half_ellipse_profile(a=1.0, b=0.5):
    """x >= 0 half of an ellipse (semi axes a along x, b along y) closed along the y axis: the profile
    of a revolved half-ellipsoid (adapy's PrimRevolve with an elliptical arc)."""
    ell = _e("IfcEllipse", Position=_e("IfcAxis2Placement2D", Location=_pt(0, 0)), SemiAxis1=a, SemiAxis2=b)
    arc = _e("IfcTrimmedCurve", BasisCurve=ell, Trim1=[_pv(-math.pi / 2)], Trim2=[_pv(math.pi / 2)],
             SenseAgreement=True, MasterRepresentation="PARAMETER")  # fmt: skip
    line = _e("IfcPolyline", Points=[_pt(0, b), _pt(0, -b)])
    seg = lambda c: _e("IfcCompositeCurveSegment", Transition="CONTINUOUS", SameSense=True, ParentCurve=c)
    outer = _e("IfcCompositeCurve", Segments=[seg(arc), seg(line)], SelfIntersect=False)
    return {"kind": "parametric", "ifc_class": "IfcArbitraryClosedProfileDef", "name": "half-ellipse",
            "attributes": {"OuterCurve": outer}}  # fmt: skip


def _trimmed_circle_axis(r=2.0, angle=math.pi / 2):
    circ = _e("IfcCircle", Position=_e("IfcAxis2Placement3D", Location=_pt(0, 0, 0)), Radius=r)
    return _e("IfcTrimmedCurve", BasisCurve=circ, Trim1=[_pv(0.0), _pt(r, 0, 0)],
              Trim2=[_pv(angle), _pt(r * math.cos(angle), r * math.sin(angle), 0)], SenseAgreement=True,
              MasterRepresentation="PARAMETER")  # fmt: skip


def _alignment_directrix(length=10.0):
    """An alignment-style directrix: an IfcCompositeCurve of IfcCurveSegments (IFC4X3)."""
    line = _e("IfcLine", Pnt=_pt(0, 0, 0), Dir=_e("IfcVector", Orientation=_dir(1, 0, 0), Magnitude=1.0))
    seg = _e("IfcCurveSegment", Transition="CONTINUOUS",
             Placement=_e("IfcAxis2Placement3D", Location=_pt(0, 0, 0)),
             SegmentStart={"type": "IfcLengthMeasure", "value": 0.0},
             SegmentLength={"type": "IfcLengthMeasure", "value": length}, ParentCurve=line)  # fmt: skip
    return _e("IfcCompositeCurve", Segments=[seg], SelfIntersect=False)


def _l4_model():
    m = _model()
    m["groups"], m["types"], m["relations"] = [], [], []
    m["spatial"].append({"ifc_class": "IfcGrid", "guid": _g(1, "3Gr"), "name": "Grid", "parent": _g(3),
                         "grid_axes": {"u": [{"tag": "A", "points": [(0, 0, 0), (10, 0, 0)]},
                                             {"tag": "B", "points": [(0, 5, 0), (10, 5, 0)]}],
                                       "v": [{"tag": "1", "points": [(0, 0, 0), (0, 5, 0)]}]}})  # fmt: skip
    m["materials"] = [{"name": "Unused", "category": "Steel"}, {"name": "S355", "category": "Steel"}]
    return m


def _l4_records(box: bytes, schema="IFC4X3_ADD2"):
    rect = {"kind": "curves", "outer": _rect(0.2, 0.2)}
    cone = {"kind": "curves", "outer": {"kind": "indexed", "points": [(0, 0), (0.5, 0), (0, 2)],
                                        "segments": [("line", (1, 2)), ("line", (2, 3)), ("line", (3, 1))]}}  # fmt: skip
    recs = [
        # a revolved beam: the trimmed-circle axis (as adapy's create_ifc_trimmed_curve)
        ("revbeam", b"", None, None, None,
         {"ifc_class": "IfcBeam", "guid": _g(1, "2Rv"), "name": "revbeam", "parent": _g(3),
          "placement": _at(200, 0, 0), "axis": _trimmed_circle_axis(),
          "revolve": {"profile": rect, "position": {"origin": (2, 0, 0), "axis": (0, -1, 0), "ref": (1, 0, 0)},
                      "axis": ((-2, 0, 0), (0, 1, 0)), "angle": math.pi / 2},
          "material": {"name": "S355"}}),
        # a revolved half-ellipsoid (elliptical arc in the profile)
        ("ellipsoid", b"", None, None, None,
         {"ifc_class": "IfcBuildingElementProxy", "guid": _g(2, "2Rv"), "name": "ellipsoid", "parent": _g(3),
          "placement": _at(210, 0, 0),
          "revolve": {"profile": _half_ellipse_profile(), "axis": ((0, 0, 0), (0, 1, 0)), "angle": 2 * math.pi}}),
        # a cone as a swept primitive (a right triangle revolved about its axis)
        ("swept cone", b"", None, None, None,
         {"ifc_class": "IfcBuildingElementProxy", "guid": _g(3, "2Rv"), "name": "swept cone", "parent": _g(3),
          "placement": _at(220, 0, 0),
          "revolve": {"profile": cone, "position": {"origin": (0, 0, 0), "axis": (0, -1, 0), "ref": (1, 0, 0)},
                      "axis": ((0, 0, 0), (0, 1, 0)), "angle": 2 * math.pi}}),
        # half-space cuts on a CSG body and on a blob (swept) body
        ("cut block", b"", None, None, None,
         {"ifc_class": "IfcBuildingElementProxy", "guid": _g(4, "2Rv"), "name": "cut block", "parent": _g(3),
          "placement": _at(230, 0, 0), "items": [_ITEMS["block"][0]],
          "cuts": [{"origin": (0, 0, 1.5), "normal": (0, 0, 1), "agreement": True}]}),
        ("cut blob", box, None, None, None,
         {"ifc_class": "IfcBuildingElementProxy", "guid": _g(5, "2Rv"), "name": "cut blob", "parent": _g(3),
          "placement": _at(240, 0, 0), "cuts": [{"origin": (0, 0, 1.0), "normal": (0, 0, -1), "agreement": True}]}),
        # wire-only bodies: a polyline curve item and a curve entity item
        ("wire", b"", None, None, None,
         {"ifc_class": "IfcBuildingElementProxy", "guid": _g(6, "2Rv"), "name": "wire", "parent": _g(3),
          "placement": _at(250, 0, 0),
          "items": [{"kind": "curve", "curve": {"kind": "polyline", "points": [(0, 0, 0), (1, 0, 0), (1, 1, 0)]}}]}),
        ("arc wire", b"", None, None, None,
         {"ifc_class": "IfcBuildingElementProxy", "guid": _g(7, "2Rv"), "name": "arc wire", "parent": _g(3),
          "placement": _at(260, 0, 0), "items": [{"kind": "entity", "entity": _trimmed_circle_axis()}]}),
    ]  # fmt: skip
    if schema.startswith("IFC4X3"):
        recs.append(
            ("alignment sweep", b"", None, None, None,
             {"ifc_class": "IfcBuildingElementProxy", "guid": _g(8, "2Rv"), "name": "alignment sweep",
              "parent": _g(3), "placement": _at(270, 0, 0),
              "sweep": {"profile": rect, "directrix": _alignment_directrix(), "fixed_reference": (0, 0, 1)}}))  # fmt: skip
    return recs


@pytest.fixture(scope="module")
def l4_written(tmp_path_factory, box_blob):
    path = tmp_path_factory.mktemp("l4") / "l4.ifc"
    stats = cad.stream_ngeom_to_ifc(_l4_records(box_blob), str(path), model=_l4_model(), strict=True)
    return path, stats


def test_probe_level_4():
    assert cad.ifc_writer_records_version() >= 4


@pytest.mark.parametrize("schema", ["IFC4X3_ADD2", "IFC4"])
def test_level4_schema_validation_clean(tmp_path, box_blob, schema):
    import ifcopenshell.validate

    path = tmp_path / f"l4_{schema}.ifc"
    cad.stream_ngeom_to_ifc(_l4_records(box_blob, schema), str(path), schema=schema, model=_l4_model(), strict=True)
    logger = ifcopenshell.validate.json_logger()
    ifcopenshell.validate.validate(ios.open(str(path)), logger, express_rules=False)
    assert logger.statements == []


def test_trimmed_circle_axis(l4_written):
    f = ios.open(str(l4_written[0]))
    beam = f.by_guid(_g(1, "2Rv"))
    axis, body = beam.Representation.Representations
    assert axis.RepresentationIdentifier == "Axis" and axis.RepresentationType == "Curve3D"
    (tc,) = axis.Items
    assert tc.is_a("IfcTrimmedCurve") and tc.BasisCurve.is_a("IfcCircle") and tc.BasisCurve.Radius == 2.0
    assert tc.Trim1[0].is_a("IfcParameterValue") and tc.Trim1[0].wrappedValue == 0.0
    assert tc.Trim2[1].is_a("IfcCartesianPoint") and tc.MasterRepresentation == "PARAMETER"
    assert body.Items[0].is_a("IfcRevolvedAreaSolid")


def test_elliptical_profile_revolve(l4_written):
    f = ios.open(str(l4_written[0]))
    e = f.by_guid(_g(2, "2Rv"))
    solid = e.Representation.Representations[0].Items[0]
    assert solid.is_a("IfcRevolvedAreaSolid")
    seg = solid.SweptArea.OuterCurve.Segments[0].ParentCurve
    assert seg.is_a("IfcTrimmedCurve") and seg.BasisCurve.is_a("IfcEllipse")
    lo, hi = _bbox(f, e)
    assert lo.tolist() == pytest.approx([209, -0.5, -1], abs=2e-2)
    assert hi.tolist() == pytest.approx([211, 0.5, 1], abs=2e-2)


def test_swept_cone(l4_written):
    f = ios.open(str(l4_written[0]))
    e = f.by_guid(_g(3, "2Rv"))
    assert e.Representation.Representations[0].Items[0].is_a("IfcRevolvedAreaSolid")
    lo, hi = _bbox(f, e)
    assert (hi - lo).tolist() == pytest.approx([1, 1, 2], abs=2e-2)


def test_half_space_cuts_on_shapes(l4_written):
    f = ios.open(str(l4_written[0]))
    blk = f.by_guid(_g(4, "2Rv"))
    (rep,) = blk.Representation.Representations
    assert rep.RepresentationType == "CSG" and rep.Items[0].is_a() == "IfcBooleanResult"
    assert rep.Items[0].SecondOperand.is_a("IfcHalfSpaceSolid")
    lo, hi = _bbox(f, blk)
    assert (lo[2], hi[2]) == pytest.approx((1.5, 3.0), abs=1e-6)  # the part below z=1.5 is cut away
    blob = f.by_guid(_g(5, "2Rv"))
    (rep,) = blob.Representation.Representations
    assert rep.RepresentationType == "Clipping" and rep.Items[0].is_a("IfcBooleanClippingResult")
    lo, hi = _bbox(f, blob)
    assert (lo[2], hi[2]) == pytest.approx((0.0, 1.0), abs=1e-6)  # the part above z=1 is cut away


def test_wire_bodies(l4_written):
    f = ios.open(str(l4_written[0]))
    for n, cls in ((6, "IfcPolyline"), (7, "IfcTrimmedCurve")):
        (rep,) = f.by_guid(_g(n, "2Rv")).Representation.Representations
        assert rep.RepresentationType == "Curve3D" and rep.Items[0].is_a(cls)


def test_grid_axes(l4_written):
    import ifcopenshell.util.element as ue

    f = ios.open(str(l4_written[0]))
    grid = f.by_guid(_g(1, "3Gr"))
    assert grid.is_a("IfcGrid") and [a.AxisTag for a in grid.UAxes] == ["A", "B"]
    assert [a.AxisTag for a in grid.VAxes] == ["1"] and grid.UAxes[1].AxisCurve.Points[0].Coordinates == (0.0, 5.0, 0.0)
    assert ue.get_container(grid) == f.by_guid(_g(3))


def test_alignment_sweep(l4_written):
    f = ios.open(str(l4_written[0]))
    e = f.by_guid(_g(8, "2Rv"))
    solid = e.Representation.Representations[0].Items[0]
    assert solid.is_a("IfcFixedReferenceSweptAreaSolid")
    seg = solid.Directrix.Segments[0]
    assert seg.is_a("IfcCurveSegment") and seg.SegmentLength.wrappedValue == 10.0
    assert seg.SegmentLength.is_a("IfcLengthMeasure")


def test_unused_material_is_written(l4_written):
    f = ios.open(str(l4_written[0]))
    names = sorted(m.Name for m in f.by_type("IfcMaterial"))
    assert names == ["S355", "Unused"]  # one per name, the used one shared
    used = {r.RelatingMaterial.Name for r in f.by_type("IfcRelAssociatesMaterial")}
    assert "Unused" not in used and "S355" in used


def _ios_from_tree(f, v):
    """The oracle: the same entity tree created through ifcopenshell."""
    if isinstance(v, dict) and "ifc_class" in v:
        return f.create_entity(v["ifc_class"], **{k: _ios_from_tree(f, x) for k, x in v["attributes"].items()})
    if isinstance(v, dict) and set(v) == {"type", "value"}:
        return f.create_entity(v["type"], v["value"])
    if isinstance(v, (list, tuple)):
        return [_ios_from_tree(f, x) for x in v]
    return v


def test_level4_parity_with_ifcopenshell(l4_written):
    """The same entity trees created through ifcopenshell read back with the same attributes."""
    oracle = ios.file(schema="IFC4X3_ADD2")
    native = ios.open(str(l4_written[0]))

    def same(a, b):
        if isinstance(a, ios.entity_instance):
            if a.is_a() != b.is_a():
                return False
            if not a.is_entity():
                return a.wrappedValue == pytest.approx(b.wrappedValue)
            return all(same(x, y) for x, y in zip(list(a), list(b)))
        if isinstance(a, tuple):
            return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        if isinstance(a, float):
            return a == pytest.approx(b)
        return a == b

    ax = native.by_guid(_g(1, "2Rv")).Representation.Representations[0].Items[0]
    assert same(_ios_from_tree(oracle, _trimmed_circle_axis()), ax)
    prof = native.by_guid(_g(2, "2Rv")).Representation.Representations[0].Items[0].SweptArea.OuterCurve
    assert same(_ios_from_tree(oracle, _half_ellipse_profile()["attributes"]["OuterCurve"]), prof)
    dx = native.by_guid(_g(8, "2Rv")).Representation.Representations[0].Items[0].Directrix
    assert same(_ios_from_tree(oracle, _alignment_directrix()), dx)


def test_schema_queries():
    pump = cad.ifc_schema_entity("IFC4X3_ADD2", "IfcPump")
    assert pump["is_element"] and pump["is_product"] and not pump["abstract"] and not pump["is_spatial"]
    assert "ENDSUCTION" in pump["predefined_items"] and pump["supertype"] == "IfcFlowMovingDevice"
    assert [a["name"] for a in pump["attributes"]][:3] == ["GlobalId", "OwnerHistory", "Name"]
    assert cad.ifc_schema_entity("IFC4X3_ADD2", "IfcElement")["abstract"]
    assert cad.ifc_schema_entity("IFC4", "IfcBuildingStorey")["is_spatial"]
    assert cad.ifc_schema_entity("IFC4", "IfcNoSuch") is None
    assert "WATERSUPPLY" in cad.ifc_schema_enum("IFC4X3_ADD2", "IfcDistributionSystemEnum")
    assert cad.ifc_schema_enum("IFC4", "IfcNoSuchEnum") is None
    # the query agrees with ifcopenshell's schema
    import ifcopenshell.ifcopenshell_wrapper as w

    for schema in ("IFC4", "IFC4X3_ADD2"):
        decl = w.schema_by_name(schema).declaration_by_name("IfcTank")
        got = cad.ifc_schema_entity(schema, "IfcTank")
        assert [a["name"] for a in got["attributes"]] == [a.name() for a in decl.all_attributes()]


_CIRCLE = _e("IfcCircle", Position=_e("IfcAxis2Placement3D", Location=_pt(0, 0, 0)), Radius=1.0)
_BAD_ENTITY_VALUES = [
    # a point where a curve is wanted
    (
        {"axis": _e("IfcTrimmedCurve", BasisCurve=_pt(0, 0, 0), Trim1=[_pv(0)], Trim2=[_pv(1)], SenseAgreement=True,
                    MasterRepresentation="PARAMETER")},
        "takes IfcCurve",
    ),
    # a label where a trimming select (point or parameter value) is wanted
    (
        {"axis": _e("IfcTrimmedCurve", BasisCurve=_CIRCLE, Trim1=[{"type": "IfcLabel", "value": "x"}],
                    Trim2=[_pv(1)], SenseAgreement=True, MasterRepresentation="PARAMETER")},
        "not a value of type",
    ),
    ({"items": [{"kind": "entity", "entity": _e("IfcNoSuch")}]}, "not an entity of the schema"),
    # a valid control case: a cut CSG body
    ({"items": [_ITEMS["block"][0]], "cuts": [{"origin": (0, 0, 0), "normal": (0, 0, 1), "agreement": True}]}, None),
]  # fmt: skip


@pytest.mark.parametrize("attrs, match", _BAD_ENTITY_VALUES)
def test_invalid_entity_values_raise(tmp_path, attrs, match):
    d = {"ifc_class": "IfcBuildingElementProxy", "guid": _g(1, "1Bd"), "name": "x", **attrs}
    if match is None:  # a valid control case
        cad.stream_ngeom_to_ifc([("x", b"", None, None, None, d)], str(tmp_path / "ok.ifc"), model={}, strict=True)
        return
    with pytest.raises(ValueError, match=match):
        cad.stream_ngeom_to_ifc([("x", b"", None, None, None, d)], str(tmp_path / "bad.ifc"), model={})
