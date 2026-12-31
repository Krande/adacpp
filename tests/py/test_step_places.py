"""Where the solids of a STEP file stand, whichever way the file places them.

A part got its place only where the relation names it before the assembly, and its axes before the assembly's. The other
way round it stood on the wrong side of the origin or on it, and so did all that a transformation operator or a mapped
item places. Nothing told.

The files are made here. Each output is measured solid by solid: its box, and its volume from the triangles, which is
below 0 if the faces look inwards. OCCT's reader is asked too, where it does what the standard says: it takes a scale of
an operator for its inverse, a mirror for a turn, leaves out the origin of a map under an operator, and turns about the
wrong point if both the axes of a map are turned.
"""

import json
import math
import struct
import subprocess
import sys

import numpy as np
import pytest
from test_step_cavities import refs
from test_step_to_step_structure import BLUE, GREEN, RED, Model, by_stream

from adacpp import cad

SIZE = (1, 2, 3)
AT0 = ((0, 0, 0), (0, 0, 1), (1, 0, 0))  # origin, z, x
Y50 = ((0, 50, 0), (0, 0, 1), (1, 0, 0))
X10 = ((10, 0, 0), (0, 0, 1), (1, 0, 0))
TURNED = ((0, 50, 7), (1, 0, 0), (0, 1, 0))
MOVED = ((1, 0, 0), (0, 0, 1), (1, 0, 0))


def matrix(at):
    origin, z, x = (np.array(v, float) for v in at)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, np.cross(z, x), z, origin
    return m


def box(m, size=SIZE):
    """The box and the volume of a box in the corner of `m`."""
    corners = np.array([[x, y, z, 1] for x in (0, size[0]) for y in (0, size[1]) for z in (0, size[2])], float)
    points = (corners @ np.asarray(m).T)[:, :3]
    return rounded(points.min(0), points.max(0), abs(np.linalg.det(np.asarray(m)[:3, :3])) * math.prod(size))


def rounded(low, high, volume):
    digits = 5 if max(np.subtract(high, low)) < 0.1 else 2
    return (*(round(float(v), digits) + 0.0 for v in (*low, *high)), round(float(volume), 9 if digits == 5 else 2))


class Places(Model):
    millimetres = None

    def in_millimetres(self):
        if not self.millimetres:
            unit = self.add("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))")
            self.millimetres = self.add(
                f"(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNIT_ASSIGNED_CONTEXT((#{unit},#6,#7))"
                "REPRESENTATION_CONTEXT('',''))"
            )
        return self.millimetres

    def body(self, name="", size=SIZE, **options):
        return super().body(name, size, **options)

    def shape(self, *items, bodies=False, context=9):
        kind = "ADVANCED_BREP_SHAPE" if bodies else "SHAPE"
        return self.add(f"{kind}_REPRESENTATION('',{refs(items)},#{context})")

    def product(self, name, rep):
        product = self.add(f"PRODUCT('{name}','{name}','',(#3))")
        pd = self.add(f"PRODUCT_DEFINITION('design','',#{self.formation(product)},#4)")
        shape = self.add(f"PRODUCT_DEFINITION_SHAPE('','',#{pd})")
        self.add(f"SHAPE_DEFINITION_REPRESENTATION(#{shape},#{rep})")
        return pd

    def solid_part(self, name="part", size=SIZE, context=9, **options):
        """A product of one box: (its definition, its representation, its axes)."""
        axes = self.axis((0, 0, 0))
        rep = self.shape(axes, self.body(name, size, **options), bodies=True, context=context)
        return self.product(name, rep), rep, axes

    def operator(self, origin=(0, 0, 0), x=(1, 0, 0), y=(0, 1, 0), z=(0, 0, 1), scale=1.0, texts=3):
        def axis(v):
            return "$" if v is None else f"#{self.triple('DIRECTION', v)}"

        at = self.triple("CARTESIAN_POINT", origin)
        scale = "$" if scale is None else scale
        names = "'',''," if texts == 3 else ""
        return self.add(f"CARTESIAN_TRANSFORMATION_OPERATOR_3D('',{names}{axis(x)},{axis(y)},#{at},{scale},{axis(z)})")

    def assembly(self, *uses, name="whole", bodies=(), context=9):
        """`uses`: (part, how): the place, or a dictionary with `by` (an operator) or `at` and what is the other way
        round, in the `relation` or the `items`, or what `shared` axes have. Returns a part too."""
        placed = []
        axes = self.axis((0, 0, 0))
        for (pd, rep, own), how in uses:
            how = how if isinstance(how, dict) else {"at": how}
            target = how["by"] if "by" in how else self.axis(*how["at"])
            placed.append((pd, rep, axes if how.get("shared") else own, target, how))
        listed = [t for _, _, _, t, how in placed if "by" not in how and not how.get("unlisted")]
        whole = self.shape(axes, *listed, *bodies, bodies=bool(bodies), context=context)
        whole_pd = self.product(name, whole)
        for k, (pd, rep, own, target, how) in enumerate(placed):
            pair, items = (rep, whole), (own, target)
            pair = pair[::-1] if how.get("relation") == "turned" else pair
            items = items[::-1] if how.get("items") == "turned" else items
            move = target if "by" in how else self.add(f"ITEM_DEFINED_TRANSFORMATION('','',#{items[0]},#{items[1]})")
            relation = self.add(
                f"(REPRESENTATION_RELATIONSHIP('','',#{pair[0]},#{pair[1]})REPRESENTATION_RELATIONSHIP_WITH_"
                f"TRANSFORMATION(#{move})SHAPE_REPRESENTATION_RELATIONSHIP())"
            )
            self.occurrence(whole_pd, pd, relation, str(k + 1))
        return whole_pd, whole, axes

    def occurrence(self, whole, part, relation, name="1"):
        use = self.add(f"NEXT_ASSEMBLY_USAGE_OCCURRENCE('{name}','{name}','',#{whole},#{part},$)")
        if relation:
            use = self.add(f"PRODUCT_DEFINITION_SHAPE('','',#{use})")
            self.add(f"CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#{relation},#{use})")

    def map(self, rep, origin):
        return self.add(f"REPRESENTATION_MAP(#{origin},#{rep})")

    def mapped(self, source, target):
        return self.add(f"MAPPED_ITEM('',#{source},#{target})")

    def repeated(self, targets, origin=AT0, bodies=((SIZE, None),), context=9):
        """Boxes in a representation of their own, mapped to each of `targets`. Returns the mapped items."""
        axes = self.axis(*origin)
        solids = [self.body("", size, colour=colour) for size, colour in bodies]
        source = self.map(self.shape(axes, *solids, bodies=True, context=context), axes)
        return [self.mapped(source, self.axis(*t) if isinstance(t, tuple) else t) for t in targets]


# -- measuring -------------------------------------------------------------------------------------------------


def solids_of(triangles):
    """The box and the volume of each piece of a mesh."""
    points = np.round(np.asarray(triangles, float).reshape(-1, 3), 6)
    _, at = np.unique(points, axis=0, return_inverse=True)
    corners = at.reshape(-1, 3)
    group = np.arange(corners.max(initial=-1) + 1)
    while True:
        low = group[corners].min(axis=1)
        new = group.copy()
        for k in range(3):
            np.minimum.at(new, corners[:, k], low)
        if (new == group).all():
            break
        group = new
    pieces = group[corners[:, 0]]
    found = []
    for piece in np.unique(pieces):
        t = points.reshape(-1, 3, 3)[pieces == piece]
        volume = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6
        found.append(rounded(t.min((0, 1)), t.max((0, 1)), volume))
    return sorted(found)


def stl_triangles(path):
    data = path.read_bytes()
    record = np.dtype([("normal", "<3f4"), ("corners", "<9f4"), ("rest", "<u2")])
    return np.frombuffer(data[84:], record)["corners"].reshape(-1, 3, 3)


def obj_triangles(path):
    lines = [line.split() for line in path.read_text().splitlines()]
    points = np.array([[float(v) for v in w[1:4]] for w in lines if w and w[0] == "v"])
    return points[[[int(c.split("/")[0]) - 1 for c in w[1:4]] for w in lines if w and w[0] == "f"]]


def glb_triangles(path):
    data = path.read_bytes()
    (size,) = struct.unpack_from("<I", data, 12)
    doc, rest = json.loads(data[20 : 20 + size]), data[28 + size :]

    def read(index):
        a = doc["accessors"][index]
        kind = {5123: np.uint16, 5125: np.uint32, 5126: np.float32}[a["componentType"]]
        at = doc["bufferViews"][a["bufferView"]].get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(rest, kind, a["count"] * {"SCALAR": 1, "VEC3": 3}[a["type"]], at)

    parts = [p for m in doc["meshes"] for p in m["primitives"]]
    return np.concatenate([read(p["attributes"]["POSITION"]).reshape(-1, 3)[read(p["indices"])] for p in parts])


def by_occt(path):
    """What OCCT's reader makes of the file. It has no entry for a product of one mapped item."""
    found = []
    for entry in cad.read_step_shapes(path.read_bytes(), "M"):
        for solid in cad.solids(entry.shape):
            b = cad.bbox(solid)
            found.append(rounded(b[:3], b[3:], cad.volume(solid)))
    return sorted(found)


def to_mesh(kind, read):
    def convert(src, out):
        cad.stream_step_to_mesh(str(src), str(out), kind)
        return solids_of(read(out))

    return convert


def to_glb(src, out):
    cad.stream_step_to_glb(str(src), str(out), num_threads=2, meshopt=False)
    return solids_of(glb_triangles(out))


def to_glb_alone(src, out):
    cad.stream_step_to_glb_st(str(src), str(out))
    return solids_of(glb_triangles(out))


def to_step(src, out):
    cad.stream_step_to_step(str(src), str(out), num_threads=2)
    found = solids_of(stl_triangles(mesh_of(out)))
    if len(found) > 1:
        assert np.allclose(by_occt(out), found, atol=2e-5)
    return found


def mesh_of(path):
    cad.stream_step_to_mesh(str(path), str(path) + ".stl", "stl")
    return path.parent / (path.name + ".stl")


def to_ifc(src, out):
    cad.stream_step_to_ifc(str(src), str(out), num_threads=2)
    cad.stream_ifc_to_glb(str(out), str(out) + ".glb", meshopt=False)
    return solids_of(glb_triangles(out.parent / (out.name + ".glb")))


def to_records(src, out):
    records = [(m.id, bytes(blob), None, m.transforms) for blob, m in cad.StepNgeomStream(str(src))]
    cad.stream_ngeom_to_step(records, str(out), 1.0)
    return solids_of(stl_triangles(mesh_of(out)))


OUTPUTS = {
    "stl": to_mesh("stl", stl_triangles),
    "obj": to_mesh("obj", obj_triangles),
    "glb": to_glb,
    "glb-alone": to_glb_alone,
    "step": to_step,
    "ifc": to_ifc,
    "records": to_records,
}


@pytest.fixture
def made(tmp_path):
    def make(build):
        m = Places()
        build(m)
        return m.write(tmp_path / "in.step")

    return make


def check(src, expected, occt=True):
    """Every output has the solids of `expected`, and OCCT's reader finds the same in the file."""
    expected = sorted(expected)
    found = {name: convert(src, src.parent / f"out-{name}") for name, convert in OUTPUTS.items()}
    assert found == dict.fromkeys(OUTPUTS, expected)
    if occt:
        assert by_occt(src) == expected


def counts(src):
    """What STEP to STEP says: solids_in, solids_out, drop_reasons."""
    out = src.parent / "counted.step"
    stats = cad.stream_step_to_step(str(src), str(out), num_threads=2)
    assert stats["solids_in"] == stats["solids_out"] + sum(stats["drop_reasons"].values())
    return stats["solids_in"], stats["solids_out"], stats["drop_reasons"]


# -- which side is the part ------------------------------------------------------------------------------------

EITHER = pytest.mark.parametrize("relation", ["part first", "turned"])
WAY = pytest.mark.parametrize("items", ["part first", "turned"])


@EITHER
@WAY
@pytest.mark.parametrize("shared", [False, True], ids=["own axes", "shared axes"])
@pytest.mark.parametrize("at", [Y50, TURNED], ids=["moved", "turned"])
def test_a_part_stands_where_its_occurrence_puts_it(made, relation, items, shared, at):
    how = {"relation": relation, "items": items, "shared": shared}

    def build(m):
        m.assembly((m.solid_part("a"), {"at": AT0, **how}), (m.solid_part("b", (1, 1, 5)), {"at": at, **how}))

    # If the assembly lists both axes, the file's order tells which is which.
    placed = matrix(at) if not shared or relation == items else np.linalg.inv(matrix(at))
    src = made(build)
    check(src, [box(np.eye(4)), box(placed, (1, 1, 5))])
    assert counts(src) == (2, 2, {})


@EITHER
@WAY
def test_parts_in_parts_and_a_part_in_several_places(made, relation, items):
    how = {"relation": relation, "items": items}

    def build(m):
        part = m.solid_part()
        group = m.assembly((part, {"at": Y50, **how}), (part, {"at": X10, **how}), name="group")
        m.assembly((group, {"at": AT0, **how}), (group, {"at": TURNED, **how}), (part, {"at": ((99, 0, 0), *AT0[1:])}))

    src = made(build)
    inner = [matrix(Y50), matrix(X10)]
    placed = [*inner, *[matrix(TURNED) @ m for m in inner], matrix(((99, 0, 0), *AT0[1:]))]
    check(src, [box(m) for m in placed])


def test_axes_that_no_representation_lists_are_taken_in_order(made):
    src = made(lambda m: m.assembly((m.solid_part(), {"at": TURNED, "unlisted": True}), (m.solid_part("b"), AT0)))
    check(src, [box(matrix(TURNED)), box(np.eye(4))])


def test_an_occurrence_that_nothing_names_is_taken_in_order(made):
    src = made(lambda m: m.assembly((m.solid_part(), Y50), (m.solid_part("b"), AT0)))
    text = src.read_text()
    src.write_text(text.replace("NEXT_ASSEMBLY_USAGE_OCCURRENCE", "PRODUCT_DEFINITION_CONTEXT_ASSOCIATION"))
    check(src, [box(matrix(Y50)), box(np.eye(4))], occt=False)


def test_a_part_with_a_representation_beside_its_own(made):
    """The product's representation has the axes, one beside it the solid; an occurrence may name either."""

    def build(m, named):
        axes = m.axis((0, 0, 0))
        solid = m.shape(m.axis((0, 0, 0)), m.body(), bodies=True)
        own = m.shape(axes)
        m.add(f"SHAPE_REPRESENTATION_RELATIONSHIP('','',#{own},#{solid})")
        pd = m.product("part", own)
        m.assembly(((pd, {"own": own, "solid": solid}[named], axes), Y50), (m.solid_part("b"), AT0))

    for named in ("own", "solid"):
        check(made(lambda m, named=named: build(m, named)), [box(matrix(Y50)), box(np.eye(4))], occt=named == "own")


@pytest.mark.parametrize("complex_record", [False, True])
def test_a_relation_without_a_transformation_is_the_same_place(made, complex_record):
    def build(m):
        parts = []
        for name in ("one", "two"):  # both in a group that is placed itself
            pd, rep, _ = m.solid_part(name, (1, 1, 4) if name == "two" else SIZE)
            parts.append((pd, rep))
        axes = m.axis((0, 0, 0))
        group = m.shape(axes)
        group_pd = m.product("group", group)
        for pd, rep in parts:
            related = f"'','',#{rep},#{group}"
            m.occurrence(
                group_pd,
                pd,
                m.add(
                    f"(REPRESENTATION_RELATIONSHIP({related})SHAPE_REPRESENTATION_RELATIONSHIP())"
                    if complex_record
                    else f"SHAPE_REPRESENTATION_RELATIONSHIP({related})"
                ),
            )
        m.assembly(((group_pd, group, axes), Y50), ((group_pd, group, axes), X10))

    # OCCT's reader has each solid twice if the relation is a plain one.
    placed = [box(matrix(at), size) for at in (Y50, X10) for size in (SIZE, (1, 1, 4))]
    src = made(build)
    assert counts(src) == (2, 2, {})  # once in the group
    assert by_occt(src.parent / "counted.step") == sorted(placed)
    out = to_glb(src, src.parent / "o.glb")  # the two boxes of a group share a corner
    assert sum(s[-1] for s in out) == pytest.approx(sum(s[-1] for s in placed))
    assert {s[:3] for s in out} == {s[:3] for s in placed}


# -- operators -------------------------------------------------------------------------------------------------

O = (0, 50, 0)


def place(x=(1, 0, 0), y=(0, 1, 0), z=(0, 0, 1), scale=1.0):
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, O
    m[:3, :3] *= scale
    return m


H = math.sqrt(0.5)
OPERATORS = {  # what the record says, what it means, whether OCCT's reader takes it for that
    "moved": ({}, place(), True),
    "no axes": ({"x": None, "y": None, "z": None, "scale": None}, place(), True),
    "turned": ({"x": (0, 1, 0), "y": (-1, 0, 0)}, place((0, 1, 0), (-1, 0, 0)), True),
    "no second axis": ({"x": (0, 1, 0), "y": None}, place((0, 1, 0), (-1, 0, 0)), True),
    "no third axis": ({"x": (0, 1, 0), "y": (-1, 0, 0), "z": None}, place((0, 1, 0), (-1, 0, 0)), True),
    "third axis from the others": (
        {"x": (0, 1, 0), "y": (0, 0, 1), "z": None},
        place((0, 1, 0), (0, 0, 1), (1, 0, 0)),
        True,
    ),
    "not square": ({"x": (2, 2, 1), "y": (0, 1, 0)}, place((H, H, 0), (-H, H, 0)), True),
    "third axis alone": ({"x": None, "y": None, "z": (1, 0, 0)}, place((0, 1, 0), (0, 0, 1), (1, 0, 0)), False),
    "larger": ({"scale": 2.0}, place(scale=2), False),
    "smaller and turned": (
        {"x": (0, 1, 0), "y": (0, 0, 1), "z": (1, 0, 0), "scale": 0.5},
        place((0, 1, 0), (0, 0, 1), (1, 0, 0), 0.5),
        False,
    ),
    "mirrored in z": ({"z": (0, 0, -1)}, place(z=(0, 0, -1)), False),
    "mirrored in x": ({"x": (-1, 0, 0)}, place(x=(-1, 0, 0)), False),
    "mirrored by two axes": ({"y": (0, -1, 0), "z": None}, place(y=(0, -1, 0)), False),
    "larger and mirrored": ({"y": (0, -1, 0), "scale": 3.0}, place(y=(0, -1, 0), scale=3), False),
}
every_operator = pytest.mark.parametrize("name", OPERATORS)


@every_operator
def test_an_operator_places_a_part(made, name):
    given, means, occt = OPERATORS[name]
    src = made(
        lambda m: m.assembly((m.solid_part(), {"by": m.operator(O, **given)}), (m.solid_part("b", (1, 1, 5)), X10))
    )
    check(src, [box(means), box(matrix(X10), (1, 1, 5))], occt)
    assert counts(src) == (2, 2, {})


@every_operator
def test_an_operator_places_a_mapped_item(made, name):
    given, means, occt = OPERATORS[name]
    src = made(lambda m: m.product("p", m.shape(m.origin, *m.repeated([m.operator(O, **given), X10]))))
    check(src, [box(means), box(matrix(X10))], occt)
    assert counts(src) == (2, 2, {})


def test_an_operator_of_a_relation_that_names_the_assembly_first(made):
    """It takes the coordinates of the first representation to those of the second."""
    turned, _, _ = OPERATORS["larger and mirrored"]
    src = made(
        lambda m: m.assembly(
            (m.solid_part(), {"by": m.operator(O, **turned), "relation": "turned"}), (m.solid_part("b"), X10)
        )
    )
    check(src, [box(np.linalg.inv(place(y=(0, -1, 0), scale=3))), box(matrix(X10))], occt=False)


def test_an_operator_written_as_a_complex_record(made):
    def build(m):
        at = m.triple("CARTESIAN_POINT", O)
        z = m.triple("DIRECTION", (0, 0, -1))
        by = m.add(
            f"(CARTESIAN_TRANSFORMATION_OPERATOR($,$,#{at},2.)CARTESIAN_TRANSFORMATION_OPERATOR_3D(#{z})"
            "FUNCTIONALLY_DEFINED_TRANSFORMATION('','')GEOMETRIC_REPRESENTATION_ITEM()REPRESENTATION_ITEM(''))"
        )
        m.assembly((m.solid_part(), {"by": by}), (m.solid_part("b"), X10))

    check(made(build), [box(place(z=(0, 0, -1), scale=2)), box(matrix(X10))], occt=False)


def test_sizes_and_mirrors_go_down_through_the_assemblies(made):
    """A group of two parts as it is, twice as large, mirrored, and mirrored twice, which is a turn."""
    flip = {"z": (0, 0, -1)}

    def build(m):
        part = m.solid_part(colour=RED)
        inner = m.assembly((part, Y50), (part, {"by": m.operator((20, 0, 0), **flip)}), name="inner")
        ways = [((0, 0, 0), {}), ((200, 0, 0), {"scale": 2.0}), ((400, 0, 0), flip), ((600, 0, 0), flip)]
        outer = [(inner, {"by": m.operator(o, **w)}) for o, w in ways]
        m.assembly(*outer)

    f = np.diag([1.0, 1, -1, 1])

    def moved(x, m, scale=1.0):
        out = np.diag([scale, scale, scale, 1.0]) @ m
        out[0, 3] += x
        return out

    inner = [matrix(Y50), moved(20, f)]
    outer = [np.eye(4), moved(200, np.eye(4), 2), moved(400, f), moved(600, f)]
    src = made(build)
    check(src, [box(a @ b) for a in outer for b in inner], occt=False)
    out = src.parent / "out-step"
    assert {c for _, _, c in by_stream(out)} == {(1.0, 0.0, 0.0, 1.0)}
    # as it is, mirrored, and twice as large in both hands: each written once
    assert out.read_text().count("=MANIFOLD_SOLID_BREP(") == 4
    assert cad.stream_step_to_step(str(src), str(out))["not_kept"] == {}


# -- mapped items ----------------------------------------------------------------------------------------------


def test_a_representation_placed_three_times(made):
    both = ((SIZE, RED), ((1, 1, 5), GREEN))
    far = [((40.0 * k, 0, 0), *AT0[1:]) for k in range(3)]

    def build(m):  # the second solid beside the first
        axes = m.axis((0, 0, 0))
        solids = [m.body("", SIZE, colour=RED), m.body("", (1, 1, 5), colour=GREEN)]
        source = m.map(m.shape(axes, *solids, bodies=True), axes)
        m.product("p", m.shape(m.origin, *[m.mapped(source, m.axis(*t)) for t in far]))

    src = made(build)
    # OCCT's reader lists a solid with a colour of its own once more.
    assert sorted(set(by_occt(src))) == sorted(box(matrix(t), size) for t in far for size, _ in both)
    colours = sorted((place[12], colour) for _, place, colour in by_stream(src))
    assert colours == sorted((x * 40.0, (*c, 1.0)) for x in range(3) for c in (RED, GREEN))
    assert counts(src) == (6, 6, {})
    out = src.parent / "counted.step"
    assert out.read_text().count("=MANIFOLD_SOLID_BREP(") == 2  # the shapes once
    assert by_occt(out) == by_occt(src)
    stats = cad.stream_step_to_step(str(src), str(out))
    assert stats["instances_out"] == 6
    assert stats["not_kept"] == {}


@pytest.mark.parametrize("origin", [AT0, MOVED, ((1, 2, 3), (0, 1, 0), (0, 0, 1))], ids=["at 0", "moved", "turned"])
@pytest.mark.parametrize("target", [Y50, TURNED], ids=["moved", "turned"])
def test_the_origin_of_a_map_comes_to_lie_on_the_target(made, origin, target):
    src = made(lambda m: m.product("p", m.shape(m.origin, *m.repeated([target, X10], origin))))
    back = np.linalg.inv(matrix(origin))
    check(src, [box(matrix(t) @ back) for t in (target, X10)], occt=origin == AT0 or (origin, target) == (MOVED, Y50))


def test_a_map_in_a_map_beside_a_plain_solid(made):
    def build(m):
        axes = m.axis((0, 0, 0))
        middle = m.map(m.shape(axes, *m.repeated([Y50, X10]), m.body("", (1, 1, 5)), bodies=True), axes)
        targets = [((0, 0, 0), *AT0[1:]), ((200, 0, 7), (1, 0, 0), (0, 1, 0))]
        items = [m.mapped(middle, m.axis(*t)) for t in targets]
        m.product("p", m.shape(m.origin, m.body("", (7, 1, 1)), *items, bodies=True))

    outer = [np.eye(4), matrix(((200, 0, 7), (1, 0, 0), (0, 1, 0)))]
    src = made(build)
    found = [box(a @ matrix(b)) for a in outer for b in (Y50, X10)]
    found += [box(a, (1, 1, 5)) for a in outer] + [box(np.eye(4), (7, 1, 1))]
    assert by_occt(src) == sorted(found)
    assert counts(src) == (7, 7, {})
    assert by_occt(src.parent / "counted.step") == sorted(found)


def test_mixed_units(made):
    """The box is in millimetres, what places it in metres."""

    def build(m):
        small = m.in_millimetres()
        mapped = m.repeated([Y50, m.operator((0, 70, 0), scale=1.0)], ((1000, 0, 0), *AT0[1:]), context=small)
        # the first representation sets the unit of the file
        whole = m.shape(m.axis((0, 0, 0)), *mapped)
        m.product("p", whole)
        m.assembly((m.solid_part("part", context=small), X10), (m.solid_part("large"), AT0))

    src = made(build)
    scale = np.diag([1e-3, 1e-3, 1e-3, 1])
    back = matrix(((-1, 0, 0), *AT0[1:]))
    placed = [matrix(((0, y, 0), *AT0[1:])) @ back @ scale for y in (50, 70)] + [matrix(X10) @ scale]
    found = sorted([*map(box, placed), box(np.eye(4))])

    unit = cad.stream_step_to_step(str(src), str(src.parent / "o.step"))["unit_scale"]
    assert unit == 1e-3
    for name in ("glb", "step"):
        got = OUTPUTS[name](src, src.parent / name)
        assert np.allclose(np.array(got), np.array(found), atol=2e-3)


def test_a_product_mapped_into_an_assembly(made):
    """Without a CONTEXT_DEPENDENT_SHAPE_REPRESENTATION, and once with both, which is one part."""

    def build(m, both=False):
        pd, rep, axes = m.solid_part()
        targets = [m.axis(*t) for t in (Y50, X10)]
        source = m.map(rep, axes)
        whole_axes = m.axis((0, 0, 0))
        whole = m.shape(whole_axes, *targets, *[m.mapped(source, t) for t in targets])
        whole_pd = m.product("whole", whole)
        for t in targets:
            relation = None
            if both:
                move = m.add(f"ITEM_DEFINED_TRANSFORMATION('','',#{axes},#{t})")
                relation = m.add(
                    f"(REPRESENTATION_RELATIONSHIP('','',#{rep},#{whole})REPRESENTATION_RELATIONSHIP_WITH_"
                    f"TRANSFORMATION(#{move})SHAPE_REPRESENTATION_RELATIONSHIP())"
                )
            m.occurrence(whole_pd, pd, relation)
        m.assembly(((whole_pd, whole, whole_axes), AT0), name="top")

    for both in (False, True):
        src = made(lambda m, both=both: build(m, both))
        check(src, [box(matrix(Y50)), box(matrix(X10))], occt=not both)  # which has each twice
        assert {names for names, _, _ in by_stream(src)} == {("top", "whole", "part")}
        stats = cad.stream_step_to_step(str(src), str(src.parent / "o.step"))
        assert stats["not_kept"] == {}
        assert stats["drop_reasons"] == {}


def test_a_map_in_the_representation_beside_a_product_that_is_placed(made):
    def build(m):
        geometry = m.shape(m.origin, *m.repeated([Y50, X10]), bodies=True)
        axes = m.axis((0, 0, 0))
        own = m.shape(axes)
        m.add(f"SHAPE_REPRESENTATION_RELATIONSHIP('','',#{own},#{geometry})")
        m.assembly(((m.product("part", own), own, axes), ((0, 0, 30), *AT0[1:])))

    up = matrix(((0, 0, 30), *AT0[1:]))
    check(made(build), [box(up @ matrix(t)) for t in (Y50, X10)])


def test_a_mapped_item_of_a_drawing_places_nothing(made, capfd):
    def build(m):
        pd, rep, axes = m.solid_part()
        view = m.mapped(m.map(rep, axes), m.axis(*Y50))
        m.add(f"DRAUGHTING_MODEL('',(#{view}),#9)")
        m.assembly(((pd, rep, axes), X10), (m.solid_part("b"), AT0))

    check(made(build), [box(matrix(X10)), box(np.eye(4))])
    assert "1 mapped items are in no shape representation" in capfd.readouterr().err


def test_the_colour_of_a_mapped_item(made):
    """For a solid that has none itself."""

    def build(m, own, item):
        items = m.repeated([Y50, X10], bodies=((SIZE, own),))
        for i, colour in zip(items, item):
            m.paint(i, colour)
        m.product("p", m.shape(m.origin, *items))

    for own, item, shown, kept in (
        (None, (BLUE, BLUE), BLUE, {}),
        (RED, (BLUE, BLUE), RED, {"STYLED_ITEM": 2}),
        (None, (BLUE, GREEN), None, {"STYLED_ITEM": 2}),
        (None, (BLUE,), None, {"STYLED_ITEM": 1}),
    ):
        src = made(lambda m, own=own, item=item: build(m, own, item))
        colour = shown and (*shown, 1.0)
        assert {c for _, _, c in by_stream(src)} == {colour}
        out = src.parent / "o.step"
        assert cad.stream_step_to_step(str(src), str(out))["not_kept"] == kept
        assert {c for _, _, c in by_stream(out)} == {colour}


# -- what can't be placed --------------------------------------------------------------------------------------


def unread(m, kind):
    at = m.triple("CARTESIAN_POINT", O)
    return {
        "non-uniform": lambda: m.add(
            f"CARTESIAN_TRANSFORMATION_OPERATOR_3D_NON_UNIFORM('','','',$,$,#{at},1.,$,2.,3.)"
        ),
        "other type": lambda: m.add(f"SOME_TRANSFORMATION('','',#{at})"),
        "flattened": lambda: m.operator(O, z=(1, 0, 0)),
        "no scale": lambda: m.operator(O, scale=0.0),
        "missing": lambda: 99999,
    }[kind]()


REASONS = {
    "non-uniform": "not-placed:CARTESIAN_TRANSFORMATION_OPERATOR_3D_NON_UNIFORM",
    "other type": "not-placed:SOME_TRANSFORMATION",
    "flattened": "not-placed:CARTESIAN_TRANSFORMATION_OPERATOR_3D",
    "no scale": "not-placed:CARTESIAN_TRANSFORMATION_OPERATOR_3D",
    "missing": "not-placed:missing-record",
}


@pytest.mark.parametrize("kind", REASONS)
@pytest.mark.parametrize("mapped", [False, True], ids=["occurrence", "mapped item"])
@pytest.mark.parametrize("placed", [False, True], ids=["nowhere", "and placed once"])
def test_a_place_that_cannot_be_read_is_counted_and_named(made, capfd, kind, mapped, placed):
    def build(m):
        by = unread(m, kind)
        m.solid_part("beside", (1, 1, 5))
        if mapped:
            m.product("p", m.shape(m.origin, *m.repeated([by, *[Y50] * placed])))
        else:
            part = m.solid_part()
            m.assembly((part, {"by": by}), *[(part, Y50)] * placed)
        m.by = by

    src = made(build)
    there = [box(np.eye(4), (1, 1, 5)), *[box(matrix(Y50))] * placed]
    check(src, there, occt=False)
    line = next(text for text in capfd.readouterr().err.splitlines() if text.startswith("[STEP-PLACES] 1 occ"))
    assert REASONS[kind] in line
    assert "(#" in line
    assert counts(src) == (2 + placed, 1 + placed, {REASONS[kind]: 1})
    ifc = cad.stream_step_to_ifc(str(src), str(src.parent / "o.ifc"))
    assert ifc["drop_reasons"] == {REASONS[kind]: 1}
    parity = cad.step_parity(str(src))
    assert parity["step"]["drop_reasons"] == parity["ifc"]["drop_reasons"] == {REASONS[kind]: 1}


def test_a_damaged_relation(made):
    src = made(lambda m: m.assembly((m.solid_part(), Y50), (m.solid_part("b", (1, 1, 5)), X10)))
    text = src.read_text()
    src.write_text(text.replace("(REPRESENTATION_RELATIONSHIP(", "(SOME_RELATIONSHIP(", 1))
    assert OUTPUTS["glb"](src, src.parent / "o.glb") == [box(matrix(X10), (1, 1, 5))]
    assert counts(src) == (2, 1, {"not-placed:SOME_RELATIONSHIP": 1})


def test_a_map_that_leads_back_to_itself(made):
    def build(m, beside):
        body = m.body()
        first = len(m.lines) + 10
        # the map of a representation in that same one
        m.add(f"REPRESENTATION_MAP(#{m.origin},#{first + 2 + 3 * beside})")
        item = m.mapped(first, m.origin)
        if beside:
            m.triple("CARTESIAN_POINT", (0, 0, 0)), m.triple("DIRECTION", (0, 0, 1)), m.triple("DIRECTION", (1, 0, 0))
        rep = m.shape(m.origin, body, item, bodies=True)
        assert rep == first + 2 + 3 * beside
        items = [m.mapped(first, m.axis(*Y50))] if beside else []
        m.product("p", m.shape(m.origin, m.body("", (1, 1, 5)), *items, bodies=True))

    reason = "circular-reference:MAPPED_ITEM"
    src = made(lambda m: build(m, False))
    assert OUTPUTS["glb"](src, src.parent / "o.glb") == [box(np.eye(4), (1, 1, 5))]
    assert counts(src) == (2, 1, {reason: 1})
    src = made(lambda m: build(m, True))
    both = sorted([box(np.eye(4), (1, 1, 5)), box(matrix(Y50))])
    assert OUTPUTS["glb"](src, src.parent / "o.glb") == both
    assert counts(src) == (3, 2, {reason: 1})
    assert solids_of(stl_triangles(mesh_of(src.parent / "counted.step"))) == both


def test_products_that_are_in_each_other(made, capfd):
    """The link that closes the circle is left out; the solid stands in the outermost product."""

    def build(m):
        m.solid_part("beside", (1, 1, 5))
        part = m.solid_part()
        one = m.assembly((part, Y50), name="one")
        two = m.assembly((one, X10), name="two")
        move = m.add(f"ITEM_DEFINED_TRANSFORMATION('','',#{two[2]},#{one[2]})")
        relation = m.add(
            f"(REPRESENTATION_RELATIONSHIP('','',#{two[1]},#{one[1]})REPRESENTATION_RELATIONSHIP_WITH_"
            f"TRANSFORMATION(#{move})SHAPE_REPRESENTATION_RELATIONSHIP())"
        )
        m.occurrence(one[0], two[0], relation)

    src = made(build)
    capfd.readouterr()
    assert to_glb(src, src.parent / "o.glb") == sorted([box(np.eye(4), (1, 1, 5)), box(matrix(X10) @ matrix(Y50))])
    assert "1 links that close a circle of products are left out: #" in capfd.readouterr().err
    assert counts(src) == (2, 2, {})


CONVERT = """
import json, sys
from adacpp import cad
if sys.platform == "linux":  # a guard for the machine: Windows has no such limit, and macOS refuses it
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
src, out = sys.argv[1:]
cad.stream_step_to_glb(src, out + ".glb", meshopt=False)
stats = cad.stream_step_to_step(src, out + ".step")
with open(out + ".json", "w") as f:
    json.dump([stats["solids_in"], stats["solids_out"], stats["drop_reasons"]], f)
"""


@pytest.mark.parametrize(
    "levels, each, reason", [(40, 2, "not-placed:too-many-places"), (3000, 1, "not-placed:nested-too-deep")]
)
def test_maps_that_multiply_or_never_end(made, tmp_path, levels, each, reason):
    def build(m):
        rep, axes = m.shape(m.origin, m.body(), bodies=True), m.origin
        for _ in range(levels):
            source = m.map(rep, axes)
            rep = m.shape(m.origin, *[m.mapped(source, axes) for _ in range(each)])
        m.product("p", rep)
        m.solid_part("beside", (1, 1, 5))

    src, out = made(build), tmp_path / "out"
    subprocess.run([sys.executable, "-c", CONVERT, str(src), str(out)], check=True, timeout=60)
    assert solids_of(glb_triangles(tmp_path / "out.glb")) == [box(np.eye(4), (1, 1, 5))]
    assert json.loads((tmp_path / "out.json").read_text()) == [2, 1, {reason: 1}]


ON_A_SMALL_STACK = """
import json, sys, threading
from adacpp import cad

def convert():
    src, out = sys.argv[1:]
    cad.stream_step_to_glb(src, out + ".glb", meshopt=False)
    cad.stream_step_to_ifc(src, out + ".ifc")
    stats = cad.stream_step_to_step(src, out + ".step")
    with open(out + ".json", "w") as f:
        json.dump([stats["solids_in"], stats["solids_out"], stats["drop_reasons"]], f)

threading.stack_size(512 << 10)
thread = threading.Thread(target=convert)
thread.start()
thread.join()
"""


@pytest.mark.parametrize("levels", [400, 1000, 20000])
def test_products_deep_in_each_other_on_a_small_stack(made, tmp_path, levels):
    """400 is the most that is followed."""

    def build(m):
        part = m.solid_part()
        for k in range(levels):
            part = m.assembly((part, ((1, 0, 0), *AT0[1:]) if k < 10 else AT0), name=f"level {k}")
        m.solid_part("beside", (1, 1, 5))

    src, out = made(build), tmp_path / "out"
    subprocess.run([sys.executable, "-c", ON_A_SMALL_STACK, str(src), str(out)], check=True, timeout=60)
    beside, deep = box(np.eye(4), (1, 1, 5)), box(matrix(((10, 0, 0), *AT0[1:])))
    written = levels == 400
    assert solids_of(glb_triangles(tmp_path / "out.glb")) == ([beside, deep] if written else [beside])
    counted = [2, 2, {}] if written else [2, 1, {"not-placed:nested-too-deep": 1}]
    assert json.loads((tmp_path / "out.json").read_text()) == counted


# -- read_step_shapes ------------------------------------------------------------------------------------------


def test_native_shapes_stand_there_too_or_are_left_to_occt(made, monkeypatch):
    def boxes(src):
        shapes = cad.read_step_shapes(src.read_bytes(), "M")
        return sorted(rounded(b[:3], b[3:], cad.volume(s.shape)) for s in shapes for b in [cad.bbox(s.shape)]), {
            s.made_by for s in shapes
        }

    def build(m, how):
        m.assembly((m.solid_part(), {"at": TURNED, **how}), (m.solid_part("b", (1, 1, 5)), {"at": X10, **how}))

    monkeypatch.setenv("ADACPP_STEP_SHAPES", "native")
    for how in ({}, {"relation": "turned"}, {"items": "turned"}, {"relation": "turned", "items": "turned"}):
        found, by = boxes(made(lambda m, how=how: build(m, how)))
        assert found == sorted([box(matrix(TURNED)), box(matrix(X10), (1, 1, 5))])
        assert by == ({"native"} if not how else {"occt"})
    found, by = boxes(made(lambda m: m.product("p", m.shape(m.origin, *m.repeated([TURNED, X10])))))
    assert found == sorted([box(matrix(TURNED)), box(matrix(X10))])
    assert by == {"occt"}
