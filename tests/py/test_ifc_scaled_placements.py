"""Scaled, mirrored and sheared placements in the native IFC writer.

An IfcLocalPlacement holds a right-handed rotation and a move. The rest of a product's matrix goes into the
transformation operator of an IfcMappedItem, or, where no operator holds it (a shear), the body is left out and
reported. The files are read back with ifcopenshell, and volume and position are compared with the matrix itself.
"""

from __future__ import annotations

import math
import struct
import warnings

import numpy as np
import pytest
from ngeom_blob import EXTRUDED_SOLID, Ngeom

from adacpp import cad

ios = pytest.importorskip("ifcopenshell")

BOX = (1.0, 2.0, 2.0)  # a corner at the origin: 4 m3
SCALES = {
    "uniform": (2, 2, 2),
    "non_uniform": (2, 3, 0.5),
    "mirror_x": (-1, 1, 1),
    "mirror_z": (1, 1, -1),
    "mirror_non_uniform": (2, -3, 0.5),
}
CORNERS = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)


def _guid(kind: str, n: int) -> str:
    return f"0{kind}{n:0{21 - len(kind)}d}"


def _at(x=0.0, y=0.0, z=0.0, deg=0.0) -> np.ndarray:
    """A turn about an axis that is none of x, y, z, then a move."""
    a = math.radians(deg)
    k = np.array([1, 2, 2]) / 3
    cross = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    m = np.eye(4)
    m[:3, :3] += math.sin(a) * cross + (1 - math.cos(a)) * cross @ cross
    m[:3, 3] = x, y, z
    return m


def _scale(*s) -> np.ndarray:
    return np.diag([*s, 1.0]).astype(float)


def _shear(k=0.5) -> np.ndarray:
    m = np.eye(4)
    m[0, 1] = k
    return m


def _flat(m: np.ndarray) -> list[float]:
    return [float(v) for v in m.T.reshape(-1)]


def _box_blob(lo=(0, 0, 0), size=BOX) -> bytes:
    b = Ngeom()
    (x, y, z), (w, h, d) = lo, size
    profile = b.profile([b.poly_bound([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])])
    return b.blob(
        b.add(EXTRUDED_SOLID, struct.pack("<ii4d", profile, b.placement3((0, 0, z)), 0.0, 0.0, 1.0, float(d)))
    )


def _product(n: int, matrix, **kw) -> dict:
    d = {"ifc_class": "IfcBuildingElementProxy", "guid": _guid("Pr", n), "name": f"p{n}", **kw}
    if matrix is not None:
        d["placement"] = _flat(matrix)
    return d


def _record(product: dict, blob: bytes | None = None) -> tuple:
    return (product["name"], blob or b"", None, None, None, product)


def _profile(size=BOX) -> dict:
    w, h, d = size
    return {
        "profile": {
            "kind": "curves",
            "name": "R",
            "outer": {"kind": "polyline", "points": [(0, 0), (w, 0), (w, h), (0, h), (0, 0)]},
        },
        "extrusion": {"origin": (0, 0, 0), "axis": (0, 0, 1), "ref": (1, 0, 0), "direction": (0, 0, 1), "depth": d},
    }


def _write(path, records, spatial=(), schema="IFC4X3_ADD2", issues=False):
    model = {"project": {"guid": _guid("Pj", 1), "name": "P"}, "spatial": list(spatial)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore" if issues else "error")
        stats = cad.stream_ngeom_to_ifc(records, str(path), schema=schema, model=model)
    assert bool(stats["skipped"]) == issues, stats["skipped"]
    return ios.open(str(path)), stats["skipped"]


def _measure(f, element, library="opencascade") -> tuple[float, np.ndarray]:
    """|volume| and world bounding box of the element's body, its openings cut."""
    geom = pytest.importorskip("ifcopenshell.geom")
    body = next(r for r in element.Representation.Representations if r.RepresentationIdentifier == "Body")
    settings = geom.settings()
    settings.set("use-world-coords", True)
    settings.set("context-ids", [body.ContextOfItems.id()])
    shape = geom.create_shape(settings, element, geometry_library=library)  # its geometry lives as long as it does
    v = np.array(shape.geometry.verts).reshape(-1, 3)
    faces = np.array(shape.geometry.faces).reshape(-1, 3)
    a, b, c = (v[faces[:, i]] - v.mean(0) for i in range(3))
    volume = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6
    return abs(volume), np.array([v.min(0), v.max(0)])


def _box_under(matrix, lo=(0, 0, 0), size=BOX) -> tuple[float, np.ndarray]:
    """What _measure gives for the box under `matrix`."""
    pts = (np.asarray(lo) + CORNERS * size) @ matrix[:3, :3].T + matrix[:3, 3]
    return abs(np.linalg.det(matrix[:3, :3])) * math.prod(size), np.array([pts.min(0), pts.max(0)])


def _assert_box(f, guid, matrix, lo=(0, 0, 0), size=BOX, less=0.0):
    # ifcopenshell's OpenCASCADE kernel gives a body one averaged scale when it cuts an opening from it; CGAL keeps all.
    volume, box = _measure(f, f.by_guid(guid), "cgal" if less else "opencascade")
    want, want_box = _box_under(matrix, lo, size)
    assert volume == pytest.approx(want - less, rel=1e-4)
    np.testing.assert_allclose(box, want_box, atol=1e-4)


def _frame(element) -> np.ndarray:
    placement = pytest.importorskip("ifcopenshell.util.placement")
    return placement.get_local_placement(element.ObjectPlacement)


def _operator(element):
    (rep,) = [r for r in element.Representation.Representations if r.RepresentationIdentifier == "Body"]
    assert rep.RepresentationType == "MappedRepresentation"
    return rep.Items[0].MappingTarget


BODIES = {
    "blob": ({}, _box_blob()),
    "profile": (_profile(), None),
    "item": ({"items": [{"kind": "block", "x_length": 1.0, "y_length": 2.0, "z_length": 2.0}]}, None),
}


@pytest.mark.parametrize("body", BODIES)
@pytest.mark.parametrize("scale", SCALES)
def test_a_scale_or_mirror_is_kept(tmp_path, body, scale):
    keys, blob = BODIES[body]
    m = _at(10, 20, 30, 40) @ _scale(*SCALES[scale])
    f, _ = _write(tmp_path / "a.ifc", [_record(_product(1, m, **keys), blob)])
    _assert_box(f, _guid("Pr", 1), m)
    op = _operator(f.by_guid(_guid("Pr", 1)))
    equal = len({abs(s) for s in SCALES[scale]}) == 1
    assert op.is_a() == "IfcCartesianTransformationOperator3D" + ("" if equal else "nonUniform")


def test_a_record_transform_is_a_placement_too(tmp_path):
    m = _at(1, 2, 3, 40) @ _scale(2, 3, 0.5)
    record = ("p", _box_blob(), None, [_flat(m)], None, _product(1, None))
    f, _ = _write(tmp_path / "a.ifc", [record])
    _assert_box(f, _guid("Pr", 1), m)


@pytest.mark.parametrize("scale", SCALES)
def test_an_opening_is_cut_where_its_matrix_puts_it(tmp_path, scale):
    m = _at(10, 20, 30, 40) @ _scale(*SCALES[scale])
    lo, size = (0.25, 0.5, -1.0), (0.5, 1.0, 4.0)  # through the box: 1 of its 4 m3
    hole = _box_blob(lo, size)
    own = {"guid": _guid("Op", 1), "blob": hole}  # in the host's frame
    placed = {"guid": _guid("Op", 2), "blob": hole, "placement": _flat(m)}
    hosts = [_product(1, m, openings=[own]), _product(2, m, openings=[placed])]
    f, _ = _write(tmp_path / "a.ifc", [_record(h, _box_blob()) for h in hosts])
    for n in (1, 2):
        _assert_box(f, _guid("Op", n), m, lo, size)
        _assert_box(f, _guid("Pr", n), m, less=abs(np.linalg.det(m)))


def test_what_hangs_below_a_scaled_object_lands_where_its_matrix_puts_it(tmp_path):
    site, assembly = _at(1, 2, 3, 25) @ _scale(2, 2, 2), _at(5, 5, 5, 20) @ _scale(1, 3, -1)
    parent, child, port = _at(10, 20, 30, 40) @ _scale(2, 3, -4), _at(40, 1, 2, 70), _at(11, 21, 31, 10)
    spatial = [
        {"ifc_class": "IfcSite", "guid": _guid("Sp", 1), "name": "site", "placement": _flat(site)},
        {
            "ifc_class": "IfcElementAssembly",
            "guid": _guid("Sp", 2),
            "name": "assembly",
            "parent": _guid("Sp", 1),
            "placement": _flat(assembly),
        },
    ]
    ports = [{"guid": _guid("Po", 1), "name": "port", "placement": _flat(port)}]
    records = [
        _record(_product(1, parent, parent=_guid("Sp", 2), ports=ports), _box_blob()),
        _record(_product(2, child, parent=_guid("Pr", 1)), _box_blob()),
    ]
    f, _ = _write(tmp_path / "a.ifc", records, spatial)
    _assert_box(f, _guid("Pr", 1), parent)
    _assert_box(f, _guid("Pr", 2), child)
    np.testing.assert_allclose(_frame(f.by_guid(_guid("Pr", 2))), child, atol=1e-9)
    np.testing.assert_allclose(_frame(f.by_guid(_guid("Po", 1))), port, atol=1e-9)
    for n, m in ((1, site), (2, assembly)):
        np.testing.assert_allclose(_frame(f.by_guid(_guid("Sp", n)))[:3, 3], m[:3, 3], atol=1e-9)


def test_an_axis_follows_the_scale(tmp_path):
    m = _at(1, 2, 3, 40) @ _scale(2, 3, -0.5)
    line = [(0, 0, 0), (0, 0, 2), (1, 0, 2)]
    circle = {
        "ifc_class": "IfcCircle",
        "attributes": {
            "Position": {
                "ifc_class": "IfcAxis2Placement3D",
                "attributes": {
                    "Location": {"ifc_class": "IfcCartesianPoint", "attributes": {"Coordinates": [0.0] * 3}}
                },
            },
            "Radius": 1.0,
        },
    }
    records = [
        _record(_product(1, m, axis=line), _box_blob()),
        _record(_product(2, m, axis=line[:2], **_profile())),
        _record(_product(3, m, axis=circle), _box_blob()),
    ]
    f, _ = _write(tmp_path / "a.ifc", records)
    for n, points in ((1, line), (2, line[:2])):
        element = f.by_guid(_guid("Pr", n))
        (axis,) = [r for r in element.Representation.Representations if r.RepresentationIdentifier == "Axis"]
        local = np.array([(*p.Coordinates, 1.0) for p in axis.Items[0].Points])
        want = np.c_[np.array(points, float), np.ones(len(points))] @ m.T
        np.testing.assert_allclose(local @ _frame(element).T, want, atol=1e-9)
    (axis,) = [
        r for r in f.by_guid(_guid("Pr", 3)).Representation.Representations if r.RepresentationIdentifier == "Axis"
    ]
    target = axis.Items[0].MappingTarget
    assert axis.Items[0].MappingSource.MappedRepresentation.Items[0].is_a("IfcCircle")
    assert sorted((target.Scale, target.Scale2, target.Scale3)) == pytest.approx([0.5, 2, 3])


def test_a_mapped_copy_takes_the_scale_of_its_product(tmp_path):
    source, copy, step = _at(0, 0, 0, 30) @ _scale(2, 3, 4), _at(50, 0, 0, 20) @ _scale(2, 2, -2), _at(1, 1, 1, 0)
    records = [
        _record(_product(1, source), _box_blob()),
        _record(
            _product(2, copy, mapped_items=[{"source": _guid("Pr", 1), "transform": _flat(step @ _scale(1, 1, 3))}])
        ),
    ]
    f, _ = _write(tmp_path / "a.ifc", records)
    _assert_box(f, _guid("Pr", 1), source)
    _assert_box(f, _guid("Pr", 2), copy @ step @ _scale(1, 1, 3))
    assert len(f.by_type("IfcRepresentationMap")) == 1  # the body itself is written once


def test_a_scaled_section_is_not_stated_by_a_material_profile(tmp_path):
    keys = {"material": {"name": "steel"}, "material_profile": {"name": "R"}, **_profile()}
    beams = [_product(n, m, **keys) for n, m in ((1, _at()), (2, _scale(1, -1, 1)), (3, _scale(2, 2, 2)))]
    f, issues = _write(tmp_path / "a.ifc", [_record(b) for b in beams], issues=True)
    assert [(i["guid"], "material profile" in i["reason"]) for i in issues] == [(_guid("Pr", 3), True)]
    by_guid = {o.GlobalId: r.RelatingMaterial for r in f.by_type("IfcRelAssociatesMaterial") for o in r.RelatedObjects}
    assert [by_guid[_guid("Pr", n)].is_a() for n in (1, 2, 3)] == ["IfcMaterialProfileSetUsage"] * 2 + ["IfcMaterial"]


@pytest.mark.parametrize("body", BODIES)
def test_a_shear_is_reported_and_no_wrong_body_is_written(tmp_path, body):
    keys, blob = BODIES[body]
    m = _at(10, 20, 30, 40) @ _shear()
    child = _at(40, 1, 2, 70)
    records = [
        _record(_product(1, m, axis=[(0, 0, 0), (0, 2, 2)], **keys), blob),
        _record(_product(2, child, parent=_guid("Pr", 1)), _box_blob()),
        _record(_product(3, _at(), mapped_items=[{"source": _guid("Pr", 1)}])),
    ]
    f, issues = _write(tmp_path / "a.ifc", records, issues=True)
    assert [i["guid"] for i in issues] == [_guid("Pr", 1), _guid("Pr", 3)]
    assert "sheared" in issues[0]["reason"] and issues[0]["name"] == "p1"
    sheared = f.by_guid(_guid("Pr", 1))
    (axis,) = sheared.Representation.Representations  # no body; the axis is exact, point by point
    end = _frame(sheared) @ (*axis.Items[0].Points[-1].Coordinates, 1.0)
    np.testing.assert_allclose(end, m @ (0, 2, 2, 1), atol=1e-9)
    _assert_box(f, _guid("Pr", 2), child)


def test_other_matrices_no_operator_holds_are_reported(tmp_path):
    ok, sheared = _at(1, 2, 3, 40), _at(1, 2, 3, 40) @ _shear()
    openings = [{"guid": _guid("Op", 1), "blob": _box_blob(), "placement": _flat(sheared)}]
    ports = [{"guid": _guid("Po", 1), "name": "port", "placement": _flat(sheared)}]
    source = _product(1, ok, openings=openings, ports=ports)
    records = [
        _record(source, _box_blob()),
        _record(_product(2, ok, mapped_items=[{"source": _guid("Pr", 1), "transform": _flat(_shear())}])),
        _record(_product(3, ok @ _scale(1, 1, 0)), _box_blob()),
        ("copies", _box_blob(), None, [_flat(ok), _flat(sheared)], None),
    ]
    f, issues = _write(tmp_path / "a.ifc", records, issues=True)
    assert [i["name"] for i in issues] == ["p1/opening", "port", "p2", "p3", "copies"]
    assert "flattens" in issues[3]["reason"] and "copy 2 of 2" in issues[4]["reason"]
    assert not f.by_type("IfcOpeningElement")
    assert f.by_guid(_guid("Pr", 3)).Representation is None
    _assert_box(f, _guid("Pr", 1), ok)


def test_rounding_is_no_scale(tmp_path):
    exact = _at(10, 20, 30, 40)
    single = exact.astype(np.float32)
    product_of_singles = (single @ _at(0, 0, 0, 77).astype(np.float32)) @ _at(0, 0, 0, -13).astype(np.float32)
    decimals = np.round(exact, 6)
    records = [
        _record(_product(n, m), _box_blob()) for n, m in enumerate((exact, single, product_of_singles, decimals))
    ]
    records.append(_record(_product(9, exact @ _scale(1.0001, 1.0001, 1.0001)), _box_blob()))
    f, _ = _write(tmp_path / "a.ifc", records)
    assert [f.by_guid(_guid("Pr", n)).Representation.Representations[0].RepresentationType for n in range(4)] == [
        "SweptSolid"
    ] * 4
    assert _operator(f.by_guid(_guid("Pr", 9))).Scale == pytest.approx(1.0001)


@pytest.mark.parametrize("schema", ["IFC4X3_ADD2", "IFC4"])
def test_the_files_are_valid(tmp_path, schema):
    import ifcopenshell.validate

    records, n = [], 0
    for scale in SCALES.values():
        for keys, blob in BODIES.values():
            n += 1
            m = _at(10 * n, 0, 0, 40) @ _scale(*scale)
            hole = {"guid": _guid("Op", n), "blob": _box_blob((0.25, 0.5, -1), (0.5, 1, 4))}
            records.append(_record(_product(n, m, axis=[(0, 0, 0), (0, 0, 2)], openings=[hole], **keys), blob))
    records.append(_record(_product(99, _scale(2, 2, 2), mapped_items=[{"source": _guid("Pr", 1)}])))
    f, _ = _write(tmp_path / "a.ifc", records, schema=schema)
    logger = ifcopenshell.validate.json_logger()
    ifcopenshell.validate.validate(f, logger, express_rules=True)
    assert logger.statements == []


@pytest.mark.parametrize("scale", SCALES)
def test_records_without_a_model_keep_a_scale_and_a_mirror(tmp_path, scale):
    m = _at(10, 20, 30, 40) @ _scale(*SCALES[scale])
    member = {**_product(1, m), **_profile(), "ifc_class": "IfcBeam"}
    member["openings"] = [
        {"guid": _guid("Op", 1), "blob": _box_blob((0.25, 0.5, -1), (0.5, 1, 4)), "placement": _flat(m)}
    ]
    path = tmp_path / "a.ifc"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cad.stream_ngeom_to_ifc([("copy", _box_blob(), None, [_flat(m)], None), _record(member)], str(path))
    f = ios.open(str(path))
    _assert_box(f, f.by_type("IfcBuildingElementProxy")[0].GlobalId, m)
    _assert_box(f, _guid("Op", 1), m, (0.25, 0.5, -1), (0.5, 1, 4))
    _assert_box(f, _guid("Pr", 1), m, less=abs(np.linalg.det(m)))


def test_a_member_without_one_of_its_openings_counts_as_skipped(tmp_path):
    hole = _box_blob((0.25, 0.5, -1), (0.5, 1, 4))
    member = {**_product(1, _at()), **_profile(), "ifc_class": "IfcBeam"}
    member["openings"] = [
        {"guid": _guid("Op", n), "blob": hole, "placement": _flat(m)} for n, m in ((1, _shear()), (2, _at()))
    ]
    with pytest.warns(RuntimeWarning, match="not \\(fully\\) written"):
        stats = cad.stream_ngeom_to_ifc([_record(member)], str(tmp_path / "a.ifc"))
    assert (stats["solids_out"], stats["solids_skipped"]) == (1, 1)
    f = ios.open(str(tmp_path / "a.ifc"))
    assert [o.GlobalId for o in f.by_type("IfcOpeningElement")] == [_guid("Op", 2)]
    _assert_box(f, _guid("Pr", 1), _at(), less=1.0)


def test_records_without_a_model_report_a_shear(tmp_path):
    records = [("copy", _box_blob(), None, [_flat(_at()), _flat(_shear())], None)]
    with pytest.warns(RuntimeWarning, match="not \\(fully\\) written"):
        stats = cad.stream_ngeom_to_ifc(records, str(tmp_path / "a.ifc"))
    assert stats["drop_reasons"] == {"placement:sheared-or-flattened": 1}
    assert len(ios.open(str(tmp_path / "a.ifc")).by_type("IfcBuildingElementProxy")) == 1
