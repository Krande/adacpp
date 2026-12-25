"""Every GlobalId of a written IFC file is used once, however often a solid is placed.

The ids are made from numbers: 1000 for each solid. The placements that do not fit there used to run on into
the next solid's numbers, so two products had the same GlobalId.
"""

import re
import struct

import pytest
from ngeom_blob import EXTRUDED_SOLID, FACE_BOUND, FACE_SURFACE, PLANE, POLY_LOOP, Ngeom

cad = pytest.importorskip("adacpp.cad")

CONNECTED_FACE_SET = 66
IDENTITY = [1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0]


def ifc_guid(n):
    """The GlobalId the writers make from the number `n`."""
    digits = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$"
    mask = 2**64 - 1
    x = (n * 0x9E3779B97F4A7C15 + 0xD1B54A32D192ED03) & mask
    out = ""
    for i in range(22):
        x = (x * 6364136223846793005 + 1442695040888963407) & mask
        out += digits[(x >> 58) & (63 if i else 3)]
    return out


def tetrahedron():
    g = Ngeom()
    faces = []
    for corners, normal, ref in [
        ([(0, 0, 0), (0, 1, 0), (1, 0, 0)], (0, 0, -1), (1, 0, 0)),
        ([(0, 0, 0), (1, 0, 0), (0, 0, 1)], (0, -1, 0), (1, 0, 0)),
        ([(0, 0, 0), (0, 0, 1), (0, 1, 0)], (-1, 0, 0), (0, 1, 0)),
        ([(1, 0, 0), (0, 1, 0), (0, 0, 1)], (3**-0.5,) * 3, (2**-0.5, -(2**-0.5), 0)),
    ]:
        loop = g.add(POLY_LOOP, struct.pack("<i", 3) + b"".join(struct.pack("<3d", *c) for c in corners))
        plane = g.add(PLANE, struct.pack("<i", g.placement3(corners[0], normal, ref)))
        faces.append(
            g.add(FACE_SURFACE, struct.pack("<4i", plane, 1, 1, g.add(FACE_BOUND, struct.pack("<ii", loop, 1))))
        )
    return g.blob(g.add(CONNECTED_FACE_SET, struct.pack("<5i", 4, *faces)))


def moved(count):
    """`count` placements, one unit apart."""
    return [[*IDENTITY[:12], float(k), 0.0, 0.0, 1.0] for k in range(count)]


def from_step(num_threads):
    def write(counts, out):
        source = out.with_suffix(".stp")
        cad.stream_ngeom_to_step([(f"s{i}", tetrahedron(), None, moved(n)) for i, n in enumerate(counts)], str(source))
        return cad.stream_step_to_ifc(str(source), str(out), num_threads=num_threads)

    return write


def from_blobs(counts, out):
    none = [(0.0, 0.0, 0.0, -1.0)] * len(counts)
    transforms = [moved(n) for n in counts]
    return cad.blobs_to_ifc([tetrahedron()] * len(counts), none, transforms, [[]] * len(counts), str(out))


def from_records(counts, out):
    records = [(f"s{i}", tetrahedron(), None, moved(n)) for i, n in enumerate(counts)]
    return cad.stream_ngeom_to_ifc(records, str(out))


# the writer, and the number it gives the first solid
WRITERS = {
    "step, one thread": (from_step(1), 1),
    "step, two threads": (from_step(2), 0),
    "blobs": (from_blobs, 1),
    "records": (from_records, 1),
}
writers = pytest.mark.parametrize("writer", list(WRITERS))


def global_ids(path):
    """(entity, GlobalId) of everything in the file that has one."""
    return re.findall(r"^#\d+=(\w+)\('([0-3][0-9A-Za-z_$]{21})',", path.read_text(encoding="utf-8"), re.MULTILINE)


def proxies(path):
    return [guid for entity, guid in global_ids(path) if entity.upper() == "IFCBUILDINGELEMENTPROXY"]


@writers
@pytest.mark.parametrize("count", [1001, 2500])
def test_placements_do_not_share_an_id_with_the_next_solid(writer, count, tmp_path):
    write, _ = WRITERS[writer]
    out, again = tmp_path / "out.ifc", tmp_path / "again.ifc"
    assert write([count, count, 2], out)["solids_out"] == 3
    assert len(proxies(out)) == 2 * count + 2
    ids = [guid for _, guid in global_ids(out)]
    assert len(ids) - len(set(ids)) == 0
    write([count, count, 2], again)
    assert sorted(global_ids(again)) == sorted(global_ids(out))


@writers
def test_the_first_999_placements_keep_their_ids(writer, tmp_path):
    write, first = WRITERS[writer]
    out = tmp_path / "out.ifc"
    write([1001], out)
    near = [ifc_guid(first * 1000 + 1 + k) for k in range(999)]
    far = [ifc_guid(2**63 + first * 2**32 + 1 + k) for k in (999, 1000)]
    assert proxies(out) == near + far


def test_openings_do_not_share_an_id_with_the_next_member(tmp_path):
    g = Ngeom()
    square = g.profile([g.poly_bound([(0, 0), (0.1, 0), (0.1, 0.1), (0, 0.1)])])
    hole = g.blob(g.add(EXTRUDED_SOLID, struct.pack("<ii4d", square, g.placement3(), 0, 0, 1, 1)))
    outline = [(0, 0), (9, 0), (9, 9), (0, 9), (0, 0)]

    def plate(i, openings):
        return {
            "ifc_class": "IfcPlate",
            "guid": f"000000000000000000000{i}",
            "name": f"plate{i}",
            "placement": IDENTITY,
            "profile": {"kind": "curves", "name": None, "outer": {"kind": "polyline", "points": outline}, "inners": []},
            "extrusion": {"origin": (0, 0, 0), "axis": (0, 0, 1), "ref": (1, 0, 0), "direction": (0, 0, 1), "depth": 1},
            "openings": [{"blob": hole}] * openings,
        }

    out = tmp_path / "out.ifc"
    cad.stream_ngeom_to_ifc([("", b"", None, None, None, plate(i, 1001)) for i in (1, 2)], str(out))
    found = global_ids(out)
    for entity, base, far in (("IFCOPENINGELEMENT", 0, 2**63), ("IFCRELVOIDSELEMENT", 0xC0000000, 2**63 + 2**62)):
        ids = [guid for e, guid in found if e == entity]
        assert len(ids) == 2002
        assert ids[:1000] == [ifc_guid(base + 1000 + k) for k in range(1000)]
        assert ids[1000] == ifc_guid(far + 2**32 + 1000)
    assert len({guid for _, guid in found}) == len(found)


def test_ifcopenshell_finds_each_placement_by_its_id(tmp_path):
    ifcopenshell = pytest.importorskip("ifcopenshell")
    out = tmp_path / "out.ifc"
    from_records([1001, 2], out)
    f = ifcopenshell.open(str(out))
    found = f.by_type("IfcBuildingElementProxy")
    assert len(found) == 1003
    assert all(f.by_guid(p.GlobalId) == p for p in found)
