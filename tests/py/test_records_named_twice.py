"""STEP and IFC records that name another one twice, which names the next one twice, and so on.

Thirty such records stand for a thousand million pieces. Converting a file of a few kilobytes took gigabytes of memory,
or time without end. Now what can be shared is worked out once, and a solid that has too many pieces all the same is
left out and counted with the reason, while the rest of the file is converted.

Each file is read in a process of its own, with a limit of time and, on Linux, of memory.
"""

import json
import re
import subprocess
import sys

import pytest
from test_circular_references import SQUARE, Ifc, Step, refs, run, swept

LEVELS = (30, 200)
SECONDS = 30  # a file here takes one or two

STEP_VERBS = (
    "stream_step_to_glb",
    "stream_step_to_mesh",
    "stl",
    "records",
    "stream_step_to_step",
    "stream_step_to_ifc",
)
IFC_VERBS = ("stream_ifc_to_glb", "records", "stream_ifc_to_step", "ifc_glb_report")
CUBE, BAR = 12, 12  # triangles


def volume_of_stl(path):
    """Of its solids together; the order of the numbers is x, y, z of each corner."""
    data = path.read_bytes()
    import numpy as np

    kind = np.dtype([("normal", "<f4", 3), ("corner", "<f4", (3, 3)), ("rest", "<u2")])
    t = np.frombuffer(data[84:], kind)["corner"].astype(float)
    return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6)


# -- STEP: shared -----------------------------------------------------------------------------------------------------


def doubled(s, last, n):
    """Each boolean has the one before as both its operands."""
    for k in range(n):
        last = s.cut(last, last, "UNION" if k % 2 else "INTERSECTION")
    return last


@pytest.mark.parametrize("n", LEVELS)
def test_step_boolean_that_is_both_operands(n, tmp_path):
    s = Step()
    s.list(s.cube("before"))
    s.list(doubled(s, s.cube(low=(3, 0, 0), size=2), n))
    glb, mesh, stl, records, step, ifc = run(s.write(tmp_path), *STEP_VERBS, seconds=SECONDS)
    assert glb[0] == 2
    assert records[0] == [CUBE, CUBE]
    assert volume_of_stl(tmp_path / "in.stl") == pytest.approx(1 + 8)
    for (stats, _), name, kind in (
        (step, "stream_step_to_step", "=BOOLEAN_RESULT("),
        (ifc, "stream_step_to_ifc", "=IfcBooleanResult("),
    ):
        assert (stats["solids_in"], stats["solids_out"], stats["drop_reasons"]) == (2, 2, {})
        assert (tmp_path / f"in.{name}").read_text().count(kind) == n
    assert not any("DROPPED" in said for _, said in (glb, mesh, stl, records, step, ifc))


@pytest.mark.parametrize("n", LEVELS)
def test_step_boolean_of_what_cannot_be_read(n, tmp_path):
    s = Step()
    s.list(s.cube("before"))
    s.list(doubled(s, s.add("PLANE('',$)"), n))
    (stats, _), (drawn, _) = run(s.write(tmp_path), "stream_step_to_step", "stream_step_to_glb", seconds=SECONDS)
    assert (stats["solids_in"], stats["solids_out"], sum(stats["drop_reasons"].values())) == (2, 1, 1)
    assert drawn == 1


@pytest.mark.parametrize("n", LEVELS)
def test_step_shapes_of_a_boolean_that_is_both_operands(n, tmp_path):
    """The native reader leaves booleans to OCCT: what it gives is its own, but it ends."""
    s = Step()
    s.list(s.cube("before"))
    s.list(doubled(s, s.cube(size=2), n))
    ((found, _),) = run(s.write(tmp_path), "step_shapes", env={"ADACPP_STEP_SHAPES": "native"}, seconds=SECONDS)
    assert found[0] == pytest.approx(1)


# -- STEP: too many pieces --------------------------------------------------------------------------------------------


def curve_of_curves(s, c, n, segments=2):
    for _ in range(n):
        parts = [s.add(f"COMPOSITE_CURVE_SEGMENT(.CONTINUOUS.,.T.,#{c})") for _ in range(segments)]
        c = s.add(f"COMPOSITE_CURVE('',{refs(parts)},.F.)")
    return c


def square(s):
    return s.add(f"POLYLINE('',{refs([s.triple('CARTESIAN_POINT', (*p, 0)) for p in SQUARE])})")


def outline_twice(s, n):
    return swept(s, curve_of_curves(s, square(s), n)), "nested-too-deep:outline"


def outline_of_many_segments(s, n):
    """Few levels, but of `n` segments each."""
    return swept(s, curve_of_curves(s, square(s), 4, n)), "too-many-pieces:outline"


def triangle(s, times_edges, times_bounds):
    at = [(0, 0, 0), (1, 0, 0), (1, 1, 0)]
    vertex = [s.add(f"VERTEX_POINT('',#{s.triple('CARTESIAN_POINT', p)})") for p in at]
    edges = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        edge = s.add(f"EDGE_CURVE('',#{vertex[a]},#{vertex[b]},#{s.line(at[a], at[b])},.T.)")
        edges.append(s.add(f"ORIENTED_EDGE('',*,*,#{edge},.T.)"))
    loop = s.add(f"EDGE_LOOP('',{refs(edges * times_edges)})")
    bound = s.add(f"FACE_BOUND('',#{loop},.T.)")
    plane = s.add(f"PLANE('',#{s.axis((0, 0, 0), (0, 0, 1), (1, 0, 0))})")
    return s.add(f"ADVANCED_FACE('',{refs([bound] * times_bounds)},#{plane},.T.)")


def faces_of_repeated_bounds(s, n):
    """A shell has the face `10 n` times, the face the bound, and the bound's loop the edges."""
    shell = s.add(f"CLOSED_SHELL('',{refs([triangle(s, 10 * n, 10 * n)] * (10 * n))})")
    return s.add(f"MANIFOLD_SOLID_BREP('bad',#{shell})"), "too-many-pieces:faces"


TOO_MANY = [outline_twice, outline_of_many_segments, faces_of_repeated_bounds]


@pytest.mark.parametrize("n", LEVELS)
@pytest.mark.parametrize("case", TOO_MANY)
def test_step_solid_of_too_many_pieces(case, n, tmp_path):
    s = Step()
    s.list(s.cube("before"))
    bad, why = case(s, n)
    s.list(bad)
    s.list(s.cube("after", (9, 0, 0)))
    *drawn, step, ifc = run(s.write(tmp_path), *STEP_VERBS, seconds=SECONDS)
    for stats, said in (step, ifc):
        assert (stats["solids_in"], stats["solids_out"], stats["drop_reasons"]) == (3, 2, {why: 1})
    for result, said in drawn:
        assert result in (2, 2 * CUBE, [CUBE, CUBE])
        assert re.search(
            rf"^\[STEP-DROPPED\] 1 of 3 solids .*: #{bad} [A-Z_]+ '.*' \({why} \(#\d+\)\)$",
            said,
            re.MULTILINE,
        ), said


@pytest.mark.parametrize("n", LEVELS)
def test_step_shapes_of_too_many_pieces(n, tmp_path):
    """OCCT's reader would be next, and would go through each of them."""
    s = Step()
    bad, _ = faces_of_repeated_bounds(s, n)
    s.list(bad)
    ((result, _),) = run(s.write(tmp_path), "step_shapes", env={"ADACPP_STEP_SHAPES": "native"}, seconds=SECONDS)
    assert str(result).startswith("RuntimeError: read_step_shapes: a solid is over a limit: #"), result
    assert "too-many-pieces:faces" in result


REPEATED = 20_000  # pieces of a finished path or outline that may be there again


@pytest.mark.parametrize("levels, segments", [(3, 2), (8, 2), (5, 4), (6, 4)])
def test_step_outline_that_runs_over_itself_is_kept(levels, segments, tmp_path):
    """Its sides count in the finished outline, and not again for each level."""
    s = Step()
    s.list(swept(s, curve_of_curves(s, square(s), levels, segments)))
    ((stats, _),) = run(s.write(tmp_path), "stream_step_to_step", seconds=SECONDS)
    assert (stats["solids_out"], stats["drop_reasons"]) == (1, {})


@pytest.mark.parametrize("more", [0, 1])
def test_step_outline_at_the_limit(more, tmp_path):
    s = Step()
    s.list(swept(s, curve_of_curves(s, square(s), 1, 1 + REPEATED // 4 + more)))
    ((written, said),) = run(s.write(tmp_path), "stream_step_to_glb")
    assert written == 1 - more
    assert ("too-many-pieces:outline" in said) == bool(more)


@pytest.mark.parametrize("n", LEVELS)
def test_step_unit_of_units(n, tmp_path):
    """A unit that is said by another, six times over at each level, down to one that says nothing."""
    s = Step()
    unit = s.add("NAMED_UNIT(*)")
    for _ in range(n):
        measures = [s.add(f"LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(2.),#{unit})") for _ in range(6)]
        named = ",".join(f"#{m}" for m in measures)
        unit = s.add(f"(CONVERSION_BASED_UNIT('X',{named})LENGTH_UNIT()NAMED_UNIT(*))")
    s.context = s.add(
        f"(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNIT_ASSIGNED_CONTEXT((#{unit}))REPRESENTATION_CONTEXT('',''))"
    )
    s.list(s.cube())
    ((stats, _),) = run(s.write(tmp_path), "stream_step_to_step", seconds=SECONDS)
    assert stats["solids_out"] == 1


# -- STEP: assemblies -------------------------------------------------------------------------------------------------


class Assembly(Step):
    def node(self, name, items=()):
        at = self.axis((0, 0, 0), (0, 0, 1), (1, 0, 0))
        kind = "ADVANCED_BREP_SHAPE_REPRESENTATION" if items else "SHAPE_REPRESENTATION"
        shape = self.add(f"{kind}('{name}',{refs([at, *items])},#{self.context})")
        product = self.add(f"PRODUCT('{name}','{name}','',())")
        formation = self.add(f"PRODUCT_DEFINITION_FORMATION('','',#{product})")
        definition = self.add(f"PRODUCT_DEFINITION('','',#{formation},$)")
        is_of = self.add(f"PRODUCT_DEFINITION_SHAPE('','',#{definition})")
        self.add(f"SHAPE_DEFINITION_REPRESENTATION(#{is_of},#{shape})")
        return shape, at, definition

    def place(self, part, whole, at):
        move = self.add(f"ITEM_DEFINED_TRANSFORMATION('','',#{part[1]},#{self.axis(at, (0, 0, 1), (1, 0, 0))})")
        relation = self.add(
            f"(REPRESENTATION_RELATIONSHIP('','',#{part[0]},#{whole[0]})REPRESENTATION_RELATIONSHIP_WITH_"
            f"TRANSFORMATION(#{move})SHAPE_REPRESENTATION_RELATIONSHIP())"
        )
        use = self.add(f"NEXT_ASSEMBLY_USAGE_OCCURRENCE('u{self.next}','','',#{whole[2]},#{part[2]},$)")
        is_of = self.add(f"PRODUCT_DEFINITION_SHAPE('','',#{use})")
        self.add(f"CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#{relation},#{is_of})")

    def levels(self, n, times, part):
        """`n` assemblies, each with the one before `times` times."""
        for k in range(n):
            whole = self.node(f"a{k}")
            for t in range(times):
                self.place(part, whole, (3.0 * t * 2 ** min(k, 20), 0, 0))
            part = whole


def assembly_file(folder, n, times):
    s = Assembly()
    s.node("before", [s.cube("before")])
    part = s.cube("part")
    s.levels(n, times, s.node("part", [part]))
    return s.write(folder), part


@pytest.mark.parametrize(
    "n, times, reason",
    [
        (30, 2, "not-placed:too-many-places"),
        (200, 2, "not-placed:too-many-places"),
        (14_000, 1, "not-placed:nested-too-deep"),
    ],
)
def test_step_assembly_of_too_many_places_or_levels(n, times, reason, tmp_path):
    src, part = assembly_file(tmp_path, n, times)
    found = run(src, "stream_step_to_step", "stream_step_to_ifc", "stream_step_to_glb", "stl", seconds=SECONDS)
    for stats, said in found[:2]:
        assert (stats["solids_in"], stats["solids_out"], stats["drop_reasons"]) == (2, 1, {reason: 1})
    assert found[2][0] == 1
    assert volume_of_stl(tmp_path / "in.stl") == pytest.approx(1)
    for _, said in found:
        assert f"#{part}" in said


def maps_file(folder, n, times=2):
    """Shapes that have the one below `times` times as a mapped item, and no assembly."""
    s = Assembly()
    at = s.axis((0, 0, 0), (0, 0, 1), (1, 0, 0))
    shape = s.add(f"ADVANCED_BREP_SHAPE_REPRESENTATION('',{refs([at, s.cube()])},#{s.context})")
    for k in range(n):
        source = s.add(f"REPRESENTATION_MAP(#{at},#{shape})")
        items = [s.add(f"MAPPED_ITEM('',#{source},#{at})") for _ in range(times)]
        if n > k + 1:
            shape = s.add(f"SHAPE_REPRESENTATION('',{refs([at, *items])},#{s.context})")
    s.node("whole", items)
    return s.write(folder)


OCCT = ("step_shapes", "read_step_bytes", "step_bytes_to_glb_bytes", "stp_to_glb")


@pytest.mark.parametrize(
    "file, why",
    [
        (lambda folder: assembly_file(folder, 30, 2)[0], "more than 1000000 times"),
        (lambda folder: maps_file(folder, 30), "more than 1000000 times"),
        (lambda folder: assembly_file(folder, 14_000, 1)[0], "at more than 400 levels"),
    ],
    ids=["assemblies", "maps", "deep"],
)
def test_step_places_that_occt_would_go_through(file, why, tmp_path):
    for verb, (result, _) in zip(OCCT, run(file(tmp_path), *OCCT, seconds=SECONDS), strict=True):
        name = "read_step_shapes" if verb == "step_shapes" else verb
        assert re.match(rf"RuntimeError: {name}: the file .* {why} \(#\d+\)$", str(result)), result


ON_A_SMALL_STACK = """
import json, sys, threading
from adacpp import cad, cadit

src, out = sys.argv[1:]
data, found = open(src, "rb").read(), []


def read():
    found.append(len(cad.read_step_shapes(data, "M")))
    found.append(bool(cad.read_step_bytes(data)))
    found.append(bool(cad.step_bytes_to_glb_bytes(data)))
    found.append(cadit.conversion.stp_to_glb(src, out + ".glb"))


threading.stack_size(2_000_000 // 4096 * 4096)  # as the main thread of Python has on Windows
thread = threading.Thread(target=read)
thread.start()
thread.join()
json.dump(found, open(out, "w"))
"""


@pytest.mark.parametrize(
    "file, most",
    [(lambda to, n: assembly_file(to, n, 1)[0], 399), (lambda to, n: maps_file(to, n, 1), 199)],
    ids=["assemblies", "maps"],
)
def test_step_levels_that_occt_reads_on_a_small_stack(file, most, tmp_path):
    """As many as the limit allows; a mapped item and its map are two levels."""
    (tmp_path / "over").mkdir()
    src, out = file(tmp_path, most), tmp_path / "found"
    subprocess.run([sys.executable, "-c", ON_A_SMALL_STACK, str(src), str(out)], check=True, timeout=SECONDS)
    _, whole, glb, _ = json.loads(out.read_text())
    assert whole and glb
    ((result, _),) = run(file(tmp_path / "over", most + 1), "step_shapes", seconds=SECONDS)
    assert "at more than 400 levels" in str(result)


def test_step_places_that_occt_reads(tmp_path):
    for folder, file in (("a", lambda to: assembly_file(to, 5, 2)[0]), ("b", lambda to: maps_file(to, 5))):
        (tmp_path / folder).mkdir()
        shapes, whole, glb, other = run(file(tmp_path / folder), *OCCT, seconds=SECONDS)
        assert len(shapes[0]) >= 32
        assert whole[0] and glb[0] and other[0] is None


def test_step_part_that_is_placed_very_often(tmp_path):
    """Legal: 20,000 places by 15 records a place of 300, and each of them is written."""
    s = Assembly()
    part, row, whole = s.node("part", [s.cube("part")]), s.node("row"), s.node("whole")
    for k in range(200):
        s.place(part, row, (2 * k, 0, 0))
    for k in range(100):
        s.place(row, whole, (0, 2 * k, 0))
    glb, stl, step = run(s.write(tmp_path), "stream_step_to_glb", "stl", "stream_step_to_step", seconds=SECONDS)
    assert (step[0]["solids_out"], step[0]["instances_out"], step[0]["drop_reasons"]) == (1, 20_000, {})
    assert volume_of_stl(tmp_path / "in.stl") == pytest.approx(20_000, rel=1e-3)
    assert "STEP-" not in glb[1] + stl[1] + step[1]


# -- long chains ------------------------------------------------------------------------------------------------------

CUTS = 1001


def test_step_chain_of_a_thousand_cuts(tmp_path):
    s = Step()
    last, tool = s.cube(size=2), s.cube(low=(5, 0, 0))
    for _ in range(CUTS):
        last = s.cut(last, tool)
    s.list(last)
    glb, step, ifc = run(
        s.write(tmp_path), "stream_step_to_glb", "stream_step_to_step", "stream_step_to_ifc", seconds=SECONDS
    )
    assert glb[0] == 1
    assert step[0]["solids_out"] == ifc[0]["solids_out"] == 1
    assert (tmp_path / "in.stream_step_to_step").read_text().count("=BOOLEAN_RESULT(") == CUTS


def test_ifc_chain_of_a_thousand_cuts(tmp_path):
    m = Ifc()
    last, tool = m.block(2), m.add(f"IFCBLOCK(#{m.add(f'IFCAXIS2PLACEMENT3D(#{far(m)},$,$)')},1.,1.,1.)")
    for _ in range(CUTS):
        last = m.cut(last, tool)
    m.product("chain", last)
    glb, step = run(m.write(tmp_path), "stream_ifc_to_glb", "stream_ifc_to_step", seconds=SECONDS)
    assert (glb[0], step[0]["solids_out"]) == (1, 1)
    assert (tmp_path / "in.stream_ifc_to_step").read_text().count("=BOOLEAN_RESULT(") == CUTS


def far(m, x=5):
    return m.add(f"IFCCARTESIANPOINT(({x}.,0.,0.))")


# -- IFC --------------------------------------------------------------------------------------------------------------


def ifc_doubled(m, last, n):
    for k in range(n):
        last = m.add(f"IFCBOOLEANRESULT(.{'UNION' if k % 2 else 'INTERSECTION'}.,#{last},#{last})")
    return last


def ifc_of(folder, build):
    """A right product before and after the one of `build`, which is called with the model."""
    m = Ifc()
    m.product("before", m.extrusion())
    number = m.product("twice", *build(m))
    m.product("after", m.block())
    return m.write(folder), number


@pytest.mark.parametrize("csg", [False, True])
@pytest.mark.parametrize("n", LEVELS)
def test_ifc_boolean_that_is_both_operands(n, csg, tmp_path):
    def build(m):
        last = m.block(2)
        for k in range(n):
            last = ifc_doubled(m, last, 1)
            if csg and k % 10 == 0:
                last = m.add(f"IFCCSGSOLID(#{last})")
        return [last]

    src, _ = ifc_of(tmp_path, build)
    glb, records, step, report = run(src, *IFC_VERBS, seconds=SECONDS)
    assert (glb[0], records[0]) == (3, [BAR, CUBE, CUBE])
    assert [step[0][k] for k in ("products_total", "products_skipped", "solids_out")] == [3, 0, 3]
    assert (tmp_path / "in.stream_ifc_to_step").read_text().count("=BOOLEAN_RESULT(") == n
    assert report[0]["dropped"] == []


@pytest.mark.parametrize("n", (2, *LEVELS))
def test_ifc_opening_of_such_a_boolean(n, tmp_path):
    """The opening has a place of its own: the solid that is shared moves there once."""
    m = Ifc()
    host = m.product("host", m.block(5))
    opening = m.product("hole", ifc_doubled(m, m.block(), n))
    beam = m.lines.pop()
    at = m.add(f"IFCLOCALPLACEMENT($,#{m.add(f'IFCAXIS2PLACEMENT3D(#{far(m, 2)},$,$)')})")
    m.lines.append(beam.replace("IFCBEAM", "IFCOPENINGELEMENT").replace(f"#{m.at},", f"#{at},"))
    m.add(f"IFCRELVOIDSELEMENT('0voids0000000000000000',$,$,$,#{host},#{opening})")
    step, records = run(m.write(tmp_path), "stream_ifc_to_step", "records", seconds=SECONDS)
    assert (step[0]["products_skipped"], step[0]["solids_out"]) == (0, 1)
    assert records[0] == [2 * CUBE]  # one is gone from the middle of 5 x 1 x 1


def ifc_curve_of_curves(m, c, n, segments=2):
    for _ in range(n):
        parts = [m.add(f"IFCCOMPOSITECURVESEGMENT(.CONTINUOUS.,.T.,#{c})") for _ in range(segments)]
        c = m.add(f"IFCCOMPOSITECURVE({refs(parts)},.F.)")
    return c


def path(m, n):
    curve = ifc_curve_of_curves(m, m.polyline((0, 0, 0), (0, 0, 5), (0, 5, 5)), n)
    return m.add(f"IFCSWEPTDISKSOLID(#{curve},0.1,$,$,$)"), "too many repeated pieces in a path"


def path_of_many_segments(m, n):
    curve = ifc_curve_of_curves(m, m.polyline((0, 0, 0), (0, 0, 5), (0, 5, 5)), 4, n)
    return m.add(f"IFCSWEPTDISKSOLID(#{curve},0.1,$,$,$)"), "too many repeated pieces in a path"


def outline_of_many(m, n):
    curve = ifc_curve_of_curves(m, m.polyline(*SQUARE), 4, n)
    solid = m.extrusion(m.add(f"IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,$,#{curve})"))
    return solid, "too many repeated pieces in an outline"


def outline(m, n):
    curve = ifc_curve_of_curves(m, m.polyline(*SQUARE), min(n, 14))  # deeper ones were refused before
    solid = m.extrusion(m.add(f"IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,$,#{curve})"))
    return solid, "too many repeated pieces in an outline"


def boolean_of_an_unknown(m, n):
    return ifc_doubled(m, m.add("IFCSWEPTSURFACE($,$)"), n), "unreadable IFCSWEPTSURFACE"


def mapped(m, n):
    items = [m.block()]
    for _ in range(n):
        shape = m.representation(items)
        items = [m.add(m.mapped(shape)) for _ in range(2)]
    return items, "(too many mapped items inside others|mapped items nested too deeply)"


def path_of_one_point(m, n):
    """It never gets longer, and yet each level goes twice through the one below."""
    curve = ifc_curve_of_curves(m, m.polyline((1, 2, 3)), n)
    return m.add(f"IFCSWEPTDISKSOLID(#{curve},0.1,$,$,$)"), "too many repeated pieces in a path"


def path_of_nothing(m, n):
    curve = ifc_curve_of_curves(m, m.add("IFCPOLYLINE(())"), n)
    return m.add(f"IFCSWEPTDISKSOLID(#{curve},0.1,$,$,$)"), "unreadable IFCSWEPTDISKSOLID"


IFC = [
    path,
    path_of_many_segments,
    path_of_one_point,
    path_of_nothing,
    outline,
    outline_of_many,
    boolean_of_an_unknown,
    mapped,
]


def one_over_the_other(folder, c_of, body_of, levels, segments):
    def build(m):
        return [body_of(m, ifc_curve_of_curves(m, c_of(m), levels, segments))]

    src, number = ifc_of(folder, build)
    ((written, said),) = run(src, "stream_ifc_to_glb")
    assert written == 3 - ("IFC-DROPPED" in said)
    return "" if written == 3 else re.search(rf"#{number} IFCBEAM 'twice' \((.*?) \(#", said)[1]


IFC_SHAPES = {
    "path": (
        lambda m: m.polyline((0, 0, 0), (0, 0, 5), (0, 5, 5)),
        lambda m, c: m.add(f"IFCSWEPTDISKSOLID(#{c},0.1,$,$,$)"),
        3,
        "too many repeated pieces in a path",
    ),
    "outline": (
        lambda m: m.polyline(*SQUARE),
        lambda m, c: m.extrusion(m.add(f"IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,$,#{c})")),
        5,
        "too many repeated pieces in an outline",
    ),
}


@pytest.mark.parametrize("kind, levels", [("path", 9), ("path", 12), ("outline", 9), ("outline", 11)])
def test_ifc_curve_that_runs_over_itself_is_kept(kind, levels, tmp_path):
    """Its points count in the finished curve, and not again for each level."""
    curve, body, _, _ = IFC_SHAPES[kind]
    assert one_over_the_other(tmp_path, curve, body, levels, 2) == ""


@pytest.mark.parametrize("more", [0, 1])
@pytest.mark.parametrize("kind", IFC_SHAPES)
def test_ifc_curve_at_the_limit(kind, more, tmp_path):
    curve, body, points, reason = IFC_SHAPES[kind]
    found = one_over_the_other(tmp_path, curve, body, 1, 1 + REPEATED // points + more)
    assert found == (reason if more else "")


def alignment(m, n):
    """A curve that goes through one segment `n` times, in the plan and in the height."""
    at = m.add("IFCCARTESIANPOINT((0.,0.))")
    vector = m.add(f"IFCVECTOR(#{m.add('IFCDIRECTION((1.,0.))')},1.)")
    line = m.add(f"IFCLINE(#{at},#{vector})")
    place = m.add(f"IFCAXIS2PLACEMENT2D(#{at},$)")
    segment = m.add(f"IFCCURVESEGMENT(.CONTINUOUS.,#{place},IFCLENGTHMEASURE(0.),IFCLENGTHMEASURE(1.),#{line})")
    plan = m.add(f"IFCCOMPOSITECURVE({refs([segment] * n)},.F.)")
    return m.add(f"IFCGRADIENTCURVE({refs([segment] * n)},.F.,#{plan},$)")


def test_ifc_alignment_curve_of_one_segment(tmp_path):
    """A GLB has no curves by design. That is no loss, unless the curve has too many pieces to be read."""
    src, _ = ifc_of(tmp_path, lambda m: [alignment(m, 500)])
    (report, said), (records, _) = run(src, "ifc_glb_report", "ifc_ngeom")
    assert (report["total"], report["written"], report["curve_only"], report["dropped"]) == (3, 2, 1, [])
    assert "IFC-DROPPED" not in said
    assert records == {"names": ["before", "twice", "after"], "skipped": 0}

    src, number = ifc_of(tmp_path, lambda m: [alignment(m, 1000)])
    (report, said), (records, told), (step, also) = run(src, "ifc_glb_report", "ifc_ngeom", "stream_ifc_to_step")
    assert (report["total"], report["written"], report["curve_only"]) == (3, 2, 0)
    assert [p["id"] for p in report["dropped"]] == [number]
    assert records == {"names": ["before", "after"], "skipped": 1}
    assert (step["solids_out"], step["products_skipped"]) == (2, 1)
    for text in (said, told, also):
        assert re.search(rf"#{number} IFCBEAM 'twice' \(too many repeated pieces in a path \(#\d+", text)


@pytest.mark.parametrize("openings", [101, 102])
def test_ifc_openings_that_copy_a_solid(openings, tmp_path):
    """A tool of 100 solids: each opening after the first takes a copy, and 10,000 solids in them are the limit."""
    m = Ifc()
    host = m.product("host", m.block(500))
    tool = m.block()
    for _ in range(99):
        tool = m.add(f"IFCBOOLEANRESULT(.UNION.,#{tool},#{m.block()})")
    for k in range(openings):
        opening = m.product(f"h{k}", tool)
        m.lines[-1] = m.lines[-1].replace("IFCBEAM", "IFCOPENINGELEMENT")
        m.add(f"IFCRELVOIDSELEMENT('0v{k:0<20}',$,$,$,#{host},#{opening})")
    ((stats, said),) = run(m.write(tmp_path), "stream_ifc_to_step", seconds=SECONDS)
    assert (stats["solids_out"], stats["products_skipped"]) == ((1, 0) if openings == 101 else (0, 1))
    assert ("too many copies of solids for openings" in said) == (openings == 102)


@pytest.mark.parametrize("n", LEVELS)
@pytest.mark.parametrize("case", IFC)
def test_ifc_product_is_left_out_with_the_reason(case, n, tmp_path):
    why = []

    def build(m):
        bad, reason = case(m, n)
        why.append(reason)
        return bad if isinstance(bad, list) else [bad]

    src, number = ifc_of(tmp_path, build)
    glb, records, step, report = run(src, *IFC_VERBS, seconds=SECONDS)
    assert (glb[0], records[0]) == (2, [BAR, CUBE])
    assert [step[0][k] for k in ("products_total", "products_skipped", "solids_out")] == [3, 1, 2]
    assert [p["id"] for p in report[0]["dropped"]] == [number]
    for _, said in (glb, records, step, report):
        assert re.search(rf"1 of 3 products .*: #{number} IFCBEAM 'twice' \({why[0]} \(#\d+", said, re.MULTILINE), said


@pytest.mark.parametrize("n", LEVELS)
def test_ifc_axis_of_too_many_pieces_is_not_converted(n, tmp_path):
    """A curve that isn't a solid's: nothing is made of it, and nothing waits for it."""
    src, _ = ifc_of(tmp_path, lambda m: [ifc_curve_of_curves(m, m.polyline((0, 0, 0), (0, 0, 5), (0, 5, 5)), n)])
    ((stats, _),) = run(src, "stream_ifc_to_step", seconds=SECONDS)
    assert (stats["products_total"], stats["solids_out"]) == (3, 2)


def test_ifc_product_whose_cost_is_hard_to_tell(tmp_path):
    """Four levels of shapes, each with the one mapped item below 60 times: the work is ordered by an estimate."""

    def build(m):
        items = [m.block()]
        for _ in range(4):
            items = [m.add(m.mapped(m.representation(items * 60)))]
        return items * 60

    src, number = ifc_of(tmp_path, build)
    glb, step = run(src, "stream_ifc_to_glb", "stream_ifc_to_step", seconds=SECONDS)
    assert glb[0] == 2
    for _, said in (glb, step):
        assert f"#{number} IFCBEAM 'twice' (" in said
