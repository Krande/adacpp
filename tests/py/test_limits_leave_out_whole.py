"""What is over a limit is left out whole, and the same for any number of threads and any order of the records.

A part of such a body, or some of the cuts of such a host, would be another solid without a word.
"""

import json
import re
import struct

import pytest
from test_circular_references import SQUARE, Ifc, Step, refs, run
from test_records_named_twice import (
    LEVELS,
    SECONDS,
    faces_of_repeated_bounds,
    ifc_curve_of_curves,
    triangle,
)

from adacpp import cad

OFTEN = 250_000  # times 3 corners: over the limit together, and under it in each window of a third of the faces


def drawn_in(glb):
    """Of all meshes of a GLB, each once: the triangles, the volume, and how far along x it is."""
    import numpy as np

    data = glb.read_bytes()
    length = struct.unpack_from("<I", data, 12)[0]
    scene, binary = json.loads(data[20 : 20 + length]), data[28 + length :]

    def numbers(accessor, kind):
        of = scene["accessors"][accessor]
        at = scene["bufferViews"][of["bufferView"]].get("byteOffset", 0) + of.get("byteOffset", 0)
        return np.frombuffer(binary, kind, of["count"] * (3 if of["type"] == "VEC3" else 1), at)

    found = np.zeros(3)
    for part in (p for m in scene["meshes"] for p in m["primitives"]):
        wide = scene["accessors"][part["indices"]]["componentType"] == 5125
        corners = numbers(part["attributes"]["POSITION"], "<f4").reshape(-1, 3).astype(float)
        t = corners[numbers(part["indices"], "<u4" if wide else "<u2").reshape(-1, 3)]
        volumes = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6
        found += len(t), volumes.sum(), (volumes * t[:, :, 0].sum(axis=1)).sum() / 4
    return pytest.approx(tuple(found), rel=1e-4)


# -- bodies -----------------------------------------------------------------------------------------------------------


def ifc_shell(m, times):
    corners = [m.add(f"IFCCARTESIANPOINT(({x}.,{y}.,0.))") for x, y in ((0, 0), (1, 0), (1, 1))]
    bound = m.add(f"IFCFACEOUTERBOUND(#{m.add(f'IFCPOLYLOOP({refs(corners)})')},.T.)")
    return m.add(f"IFCCLOSEDSHELL({refs([m.add(f'IFCFACE((#{bound}))')] * times)})")


def faces(m):
    return [m.add(f"IFCFACETEDBREP(#{ifc_shell(m, OFTEN)})")]


def faces_of_several_items(m):
    return [m.add(f"IFCFACETEDBREP(#{ifc_shell(m, 50)})"), *faces(m)]


def outline_of_an_operand(m):
    curve = ifc_curve_of_curves(m, m.polyline(*SQUARE), 4, 30)
    bad = m.extrusion(m.add(f"IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,$,#{curve})"))
    return [m.cut(m.block(3), bad)]


def outline_beside_faces(m):
    curve = ifc_curve_of_curves(m, m.polyline(*SQUARE), 4, 30)
    bad = m.extrusion(m.add(f"IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,$,#{curve})"))
    return [m.add(f"IFCFACETEDBREP(#{ifc_shell(m, 50)})"), bad]


def path_beside_a_solid(m):
    return [m.block(), ifc_curve_of_curves(m, m.polyline((0, 0, 0), (0, 0, 5)), 4, 30)]


def maps_in_each_other(m):
    item = m.add(f"IFCFACETEDBREP(#{ifc_shell(m, 50)})")
    items = [item]
    for _ in range(70):
        items = [m.add(m.mapped(m.representation(items)))]
    return [m.add(m.mapped(m.representation([item]))), *items]


@pytest.mark.parametrize(
    "body",
    [
        faces,
        faces_of_several_items,
        outline_of_an_operand,
        outline_beside_faces,
        path_beside_a_solid,
        maps_in_each_other,
    ],
)
def test_ifc_body_over_a_limit(body, tmp_path):
    m = Ifc()
    m.product("good", m.block())
    bad = m.product("bad", *body(m))
    src = m.write(tmp_path)
    verbs = ("ifc_glb_report", "stream_ifc_to_glb/1", "stream_ifc_to_glb/4", "stream_ifc_to_step")
    (report, _), one, four, (step, _) = run(src, *verbs, seconds=SECONDS)
    assert ([p["id"] for p in report["dropped"]], report["incomplete"]) == ([bad], [])
    assert one == four
    assert one[0] == 1 and f"#{bad} IFCBEAM 'bad' (too " in one[1].replace("(mapped items nested too", "(too")
    assert (step["solids_out"], step["products_skipped"]) == (1, 1)


@pytest.mark.parametrize("threads", [1, 2, 4])
def test_step_corners_are_those_of_the_whole_solid(threads, tmp_path):
    """Each thread reads some of the faces."""
    for folder, times in (("under", 100_000), ("over", OFTEN)):
        (tmp_path / folder).mkdir()
        s = Step()
        s.list(s.cube("good"))
        shell = s.add(f"CLOSED_SHELL('',{refs([triangle(s, 1, 1)] * times)})")
        bad = s.list(s.add(f"MANIFOLD_SOLID_BREP('bad',#{shell})"))
        ((written, said),) = run(s.write(tmp_path / folder), f"stream_step_to_glb/{threads}", seconds=SECONDS)
        assert written == (2 if folder == "under" else 1)
        assert (f"#{bad} MANIFOLD_SOLID_BREP 'bad' (too-many-pieces:faces (#" in said) == (folder == "over")


def test_step_loop_of_faces_in_several_windows(tmp_path):
    """The faces are different ones, and have one loop."""
    s = Step()
    s.list(s.cube("good"))
    face = triangle(s, 20, 1)
    record = s.lines[-1].partition("=")[2].rstrip(";")
    shell = s.add(f"CLOSED_SHELL('',{refs([face, *(s.add(record) for _ in range(9_000))])})")
    s.list(s.add(f"MANIFOLD_SOLID_BREP('bad',#{shell})"))
    for written, said in run(s.write(tmp_path), *(f"stream_step_to_glb/{n}" for n in (1, 2, 4)), seconds=SECONDS):
        assert written == 1
        assert "too-many-pieces:faces" in said


@pytest.mark.parametrize("n", LEVELS)
def test_step_shapes_of_a_face_that_is_there_often(n, tmp_path):
    """With the units that the native reader asks for. It looks at each record once, and not at each use of it."""
    s = Step()
    length = s.add("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT($,.METRE.))")
    angle = s.add("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))")
    solid_angle = s.add("(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT())")
    near = s.add(f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-07),#{length},'distance_accuracy_value','')")
    s.context = s.add(
        f"(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{near}))"
        f"GLOBAL_UNIT_ASSIGNED_CONTEXT({refs([length, angle, solid_angle])})REPRESENTATION_CONTEXT('',''))"
    )
    bad, _ = faces_of_repeated_bounds(s, n)
    s.list(bad)
    ((result, _),) = run(s.write(tmp_path), "step_shapes", env={"ADACPP_STEP_SHAPES": "native"}, seconds=SECONDS)
    assert str(result).startswith(f"RuntimeError: read_step_shapes: a solid is over a limit: #{bad} "), result
    assert "too-many-pieces:faces" in result


# -- loops on tori, which are turned by the faces beside them ------------------------------------------------------------


def turned_ring(name, kind, folder, edit):
    """A ring whose torus has its loops turned, and the text of the file as `edit` gives it back."""
    from test_turned_torus_loops import file_of, ring, turn

    src = file_of(ring(name), kind, folder)
    assert turn(src, "TOROIDALSURFACE")
    text = src.read_text()
    src = src.rename(folder / ("in.stp" if kind == "step" else "in.ifc"))
    src.write_text(edit(text))
    return src


def face_on_a_plane(text):
    records = dict(re.findall(r"#(\d+)\s*=\s*([^;]*);", text))
    for number, body in records.items():
        face = re.match(r"(?i:(?:IFC)?ADVANCED_?FACE)\s*\(.*?\((#[^)]*)\),#(\d+)", body)
        if face and re.match(r"(?i:(?:IFC)?PLANE)\b", records[face[2]]):
            return number, body, face[1], max(map(int, records)) + 1
    raise AssertionError("no plane")


def with_a_hole(text, times):
    """The plane has a small outline `times` times more."""
    number, body, bounds, first = face_on_a_plane(text)
    ifc = body.upper().startswith("IFC")
    lines = []

    def add(name, args):
        given = args if ifc else "''," + args
        lines.append(f"#{first + len(lines)}={'IFC' + name.replace('_', '') if ifc else name}({given});")
        return first + len(lines) - 1

    at = ((-1.5, 0.0), (-1.4, 0.0), (-1.4, 0.1))
    points = [add("CARTESIAN_POINT", f"({x},{y},0.2)") for x, y in at]
    vertices = [add("VERTEX_POINT", f"#{p}") for p in points]
    edges = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        way = add("DIRECTION", f"({at[b][0] - at[a][0]:.6f},{at[b][1] - at[a][1]:.6f},0.)")
        line = add("LINE", f"#{points[a]},#{add('VECTOR', f'#{way},1.')}")
        edge = add("EDGE_CURVE", f"#{vertices[a]},#{vertices[b]},#{line},.T.")
        edges.append(add("ORIENTED_EDGE", f"*,*,#{edge},.T."))
    bound = add("FACE_BOUND", f"#{add('EDGE_LOOP', refs(edges))},.T.")
    more = body.replace(bounds, bounds + f",#{bound}" * times, 1)
    given = re.search(rf"^#{number}\s*=", text, re.MULTILINE).start()
    return text[:given] + "\n".join(lines) + "\n" + text[given:].replace(body, more, 1)


@pytest.mark.parametrize("times, told", [(3, "loop-turned"), (100_000, "loop-unclear")])
@pytest.mark.parametrize("kind", ["step", "ifc"])
def test_outline_that_is_there_often_beside_a_torus(kind, times, told, tmp_path):
    """Each was compared with all others: 30,000 of them took 25 s. Too many don't tell how the torus has to run."""
    src = turned_ring("top cut off", kind, tmp_path, lambda text: with_a_hole(text, times))
    verb = "stream_step_to_ifc" if kind == "step" else "stream_ifc_to_step"
    ((stats, _),) = run(src, verb, seconds=SECONDS)
    assert stats["solids_out"] == 1
    assert [what for what in stats["shell_notes"] if "shell:loop" in what] == ["shell:" + told]


@pytest.mark.parametrize("kind", ["step", "ifc"])
def test_no_loops_are_told_of_a_body_that_is_left_out(kind, tmp_path):
    """Each thread reads some of its faces, and turns loops there."""

    def often(text):
        shell = re.search(r"CLOSED_?SHELL\((?:'[^']*',)?\(([^)]*)\)", text)
        plane = f"#{face_on_a_plane(text)[0]}"
        return text[: shell.end(1)] + f",{plane}" * 300_000 + text[shell.end(1) :]

    src = turned_ring("top cut off", kind, tmp_path, often)
    verb = f"stream_{kind}_to_glb"
    found = run(src, *(f"{verb}/{n}" for n in (1, 2, 4)), seconds=SECONDS)
    for written, said in found:
        assert written == 0
        assert "DROPPED] 1 of 1 " in said and "loop" not in said, said[-500:]
    assert found[0] == found[1] == found[2]


# -- openings ---------------------------------------------------------------------------------------------------------


def block_at(m, x):
    at = m.add(f"IFCAXIS2PLACEMENT3D(#{m.add(f'IFCCARTESIANPOINT(({x}.,0.,0.))')},$,$)")
    return m.add(f"IFCBLOCK(#{at},1.,1.,1.)")


def tool_of(m, count, x):
    tool = block_at(m, x)
    for _ in range(count - 1):
        tool = m.add(f"IFCBOOLEANRESULT(.UNION.,#{tool},#{block_at(m, x)})")
    return tool


def cut_host(folder, host_items, tools, order):
    """What the host with these openings becomes, in this order of them: what is drawn, and the messages."""
    folder.mkdir()
    m = Ifc()
    host = m.product("host", *host_items(m))
    tools = tools(m)
    for k in order(range(len(tools))):
        opening = m.product(f"h{k}", *tools[k])
        m.lines[-1] = m.lines[-1].replace("IFCBEAM", "IFCOPENINGELEMENT")
        m.add(f"IFCRELVOIDSELEMENT('0v{k:0<20}',$,$,$,#{host},#{opening})")
    (report, _), (step, _) = run(m.write(folder), "ifc_glb_report", "stream_ifc_to_step", seconds=SECONDS)
    assert (report["written"], report["dropped"]) == (1, [])
    cad.stream_ifc_to_glb(str(folder / "in.ifc"), str(folder / "plain.glb"), meshopt=False)
    return drawn_in(folder / "plain.glb"), [p[4] for p in report["incomplete"]], step["solids_out"]


def long_block(m):
    return [m.add(f"IFCBLOCK(#{m.axes},20.,1.,1.)")]


def host_in_two_places(m):
    """One that has to be copied, as it consists of two solids itself."""
    body = m.representation([m.cut(long_block(m)[0], block_at(m, 0))])
    source = m.add(f"IFCREPRESENTATIONMAP(#{m.axes},#{body})")
    items = []
    for x in (0, 100):
        to = m.add(f"IFCCARTESIANPOINT(({x}.,0.,0.))")
        target = m.add(f"IFCCARTESIANTRANSFORMATIONOPERATOR3D($,$,#{to},$,$)")
        items.append(m.add(f"IFCMAPPEDITEM(#{source},#{target})"))
    return items


def copies_of_a_tool(m, count):
    """A cut of its own at each end of the others."""
    tool = tool_of(m, 100, 8)
    return [[block_at(m, 4)], *([[tool]] * count), [block_at(m, 12)]]


def maps_of_a_tool(m, count):
    shape = m.representation([tool_of(m, 100, 8)])
    return [[block_at(m, 4)], *([m.add(m.mapped(shape))] for _ in range(count)), [block_at(m, 12)]]


def maps_of_maps(m, count):
    items = [block_at(m, 8)]
    for _ in range(count):
        items = [m.add(m.mapped(m.representation(items * 30)))]
    return [[block_at(m, 4)], items, [m.add(m.mapped(m.representation([block_at(m, 12)])))]]


def one_plain_cut(m, _):
    return [[block_at(m, 4)], [block_at(m, 12)]]


@pytest.mark.parametrize(
    "tools, count, reason",
    [
        (copies_of_a_tool, 110, "too many copies of solids for openings"),
        (maps_of_a_tool, 110, "too many copies of solids for openings"),
        (maps_of_maps, 4, "too many mapped items inside others"),
    ],
)
def test_ifc_openings_that_ask_for_too_much(tools, count, reason, tmp_path):
    """None of them is cut, in any order, and those that ask for nothing are."""
    plain = cut_host(tmp_path / "plain", long_block, lambda m: one_plain_cut(m, 0), list)
    assert plain[1:] == ([], 1)
    first = cut_host(tmp_path / "first", long_block, lambda m: tools(m, count), list)
    last = cut_host(tmp_path / "last", long_block, lambda m: tools(m, count), lambda ks: list(ks)[::-1])
    for drawn, reasons, solids in (first, last):
        assert drawn.expected == plain[0]
        assert len(reasons) == 1 and reasons[0].startswith(reason)
        assert solids == 0


def test_ifc_host_in_places_whose_openings_ask_for_too_much(tmp_path):
    """Each cut is one of every copy of the host: it is drawn without any."""
    whole = cut_host(tmp_path / "whole", host_in_two_places, lambda m: [], list)
    for name, order in (("first", list), ("last", lambda ks: list(ks)[::-1])):
        drawn, reasons, _ = cut_host(tmp_path / name, host_in_two_places, lambda m: copies_of_a_tool(m, 110), order)
        assert drawn.expected == whole[0]
        assert len(reasons) == 1 and reasons[0].startswith("too many copies")


def test_ifc_opening_whose_own_outline_is_too_much(tmp_path):
    """It is a boolean: without the operand that can't be read it would cut something else."""

    def tools(m):
        curve = ifc_curve_of_curves(m, m.polyline(*SQUARE), 4, 30)
        bad = m.extrusion(m.add(f"IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,$,#{curve})"))
        return [[block_at(m, 4)], [m.cut(block_at(m, 8), bad)], [block_at(m, 12)]]

    plain = cut_host(tmp_path / "plain", long_block, lambda m: one_plain_cut(m, 0), list)
    drawn, reasons, _ = cut_host(tmp_path / "bad", long_block, tools, list)
    assert drawn.expected == plain[0]
    assert len(reasons) == 1 and "too many repeated pieces in an outline" in reasons[0]


# -- places that a CAD kernel's reader goes through --------------------------------------------------------------------


def in_header(text, quoted):
    return text.replace("HEADER;\n", f"HEADER;\nFILE_DESCRIPTION(('{quoted}'),'2;1');\n")


def ended_in_data(text):
    """By a name that is behind all other records."""
    return "\n#9999999=CARTESIAN_POINT('b*/',(0.,0.,0.));\nENDSEC;".join(text.rsplit("\nENDSEC;", 1))


COMMENTS = {
    "before the name": lambda t: t.replace("=NEXT_", "=/*c*/NEXT_").replace("=MAPPED", "=/*c*/MAPPED"),
    "after the name": lambda t: t.replace("OCCURRENCE(", "OCCURRENCE/* ' */(").replace("ITEM(", "ITEM/* ' */("),
    "in the list": lambda t: t.replace("OCCURRENCE(", "OCCURRENCE(/*a;b*/").replace("ITEM(", "ITEM(/*a;b*/"),
    "round the number": lambda t: t.replace("=NEXT_", "/*;'*/ = /* */NEXT_").replace("=MAPPED", "/*;'*/ = /* */MAPPED"),
    "before the record": lambda t: t.replace("\n#", "\n/* it's #1=NEXT_ASSEMBLY_USAGE_OCCURRENCE( */#"),
    "in the header": lambda t: t.replace("HEADER;", "HEADER;\n/* DATA; it's */"),
    "after quoted ones": lambda t: t.replace("'','',#", "'/*','it''s /* ',#").replace("=MAPPED", "=/*c*/MAPPED"),
    "quoted in the header": lambda t: in_header(t, "a/*b"),
    "quoted in the header and ended in the data": lambda t: ended_in_data(in_header(t, "a/*b")),
    "quoted in the header with its end": lambda t: ended_in_data(in_header(t, "/* DATA; */ /*")),
}


@pytest.mark.parametrize("file", ["assemblies", "maps"])
@pytest.mark.parametrize("where", COMMENTS)
def test_step_places_in_a_file_with_comments(where, file, tmp_path):
    from test_records_named_twice import assembly_file, maps_file

    for folder, n in (("few", 3), ("many", 30)):
        (tmp_path / folder).mkdir()
        src = assembly_file(tmp_path / folder, n, 2)[0] if file == "assemblies" else maps_file(tmp_path / folder, n)
        text = COMMENTS[where](src.read_text())
        assert "/*" in text
        src.write_text(text)
        ((result, _),) = run(src, "step_shapes", seconds=10)
        if folder == "few":
            # OCCT passes over a record with a comment behind its number
            assert len(result) >= (1 if where == "round the number" else 8)
        else:
            assert "more than 1000000 times" in str(result)
