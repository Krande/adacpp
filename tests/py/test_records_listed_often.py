"""STEP and IFC records that list another one thousands of times, and ways round the limits of what that may ask for.

A mapped item that is listed 10,000 times, of a shape that lists a solid as often, places it 100 million times. None of
the lists is long, and none of the records is in another of its kind. A solid that asks for too much by such lists is
left out and counted with the reason, and the rest of the file is converted.

Each file is read in a process of its own, with a limit of time and, on Linux, of memory.
"""

import math
import re

import pytest
from test_circular_references import SQUARE, Ifc, Step, refs, run, swept
from test_limits_leave_out_whole import block_at, cut_host, ifc_shell, long_block
from test_records_named_twice import (
    OCCT,
    Assembly,
    assembly_file,
    ifc_of,
    maps_file,
    square,
)

SECONDS = 30  # a file here takes one or two


# -- IFC: mapped items of a body --------------------------------------------------------------------------------------


def often_in_a_map(m, item, times_in_it, times):
    return [m.add(m.mapped(m.representation([item] * times_in_it)))] * times


def solids(m):
    return often_in_a_map(m, m.extrusion(), 10_000, 10_000)


def faces(m):
    return often_in_a_map(m, m.add(f"IFCFACETEDBREP(#{ifc_shell(m, 1)})"), 10_000, 10_000)


def many_faces(m):
    """15,000 places, of 1,500 faces each."""
    return often_in_a_map(m, m.add(f"IFCFACETEDBREP(#{ifc_shell(m, 1_500)})"), 1, 15_000)


def many_faces_in_one_list(m):
    return often_in_a_map(m, m.add(f"IFCFACETEDBREP(#{ifc_shell(m, 1_500)})"), 15_000, 1)


@pytest.mark.parametrize("body", [solids, faces, many_faces, many_faces_in_one_list])
def test_ifc_mapped_items_that_place_too_much(body, tmp_path):
    src, bad = ifc_of(tmp_path, body)
    (report, said), one, four, (step, _) = run(
        src, "ifc_glb_report", "stream_ifc_to_glb/1", "stream_ifc_to_glb/4", "stream_ifc_to_step", seconds=SECONDS
    )
    assert ([p["id"] for p in report["dropped"]], report["incomplete"], report["written"]) == ([bad], [], 2)
    assert one == four and one[0] == 2
    assert f"#{bad} IFCBEAM 'twice' (too many items placed by mapped items (#" in said
    assert (step["solids_out"], step["products_skipped"]) == (2, 1)


def test_ifc_body_of_many_mapped_items_is_kept(tmp_path):
    """3,000 maps of a body of their own, all at one place: that is 9,000 faces, and not 3,000 times as many."""
    src, _ = ifc_of(
        tmp_path,
        lambda m: [
            m.add(m.mapped(m.representation([m.add(f"IFCFACETEDBREP(#{ifc_shell(m, 3)})")]))) for _ in range(3_000)
        ],
    )
    ((report, _),) = run(src, "ifc_glb_report", seconds=SECONDS)
    assert (report["written"], report["dropped"], report["incomplete"]) == (3, [], [])


# -- IFC: copies of solids for openings -------------------------------------------------------------------------------


def ring(n, size=0.5):
    return [(size * math.cos(2 * math.pi * k / n), size * math.sin(2 * math.pi * k / n)) for k in range(n)]


def round_bar(m, sides=5_000):
    """An extrusion whose outline has many corners."""
    points = [m.add(f"IFCCARTESIANPOINT(({x:.7f},{y:.7f}))") for x, y in ring(sides)]
    curve = m.add(f"IFCPOLYLINE({refs([*points, points[0]])})")
    return m.extrusion(m.add(f"IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,$,#{curve})"))


def round_bar_of_segments(m):
    """The same of curves that are in another one."""
    points = [m.add(f"IFCCARTESIANPOINT(({x:.7f},{y:.7f}))") for x, y in ring(5_000)]
    lines = [m.add(f"IFCPOLYLINE({refs(pair)})") for pair in zip(points, points[1:] + points[:1])]
    parts = [m.add(f"IFCCOMPOSITECURVESEGMENT(.CONTINUOUS.,.T.,#{line})") for line in lines]
    curve = m.add(f"IFCCOMPOSITECURVE({refs(parts)},.F.)")
    return m.extrusion(m.add(f"IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,$,#{curve})"))


def doubled_maps(m, item, levels):
    for _ in range(levels):
        source = m.representation([item])
        item = m.add(m.mapped(m.representation([m.add(m.mapped(source)), m.add(m.mapped(source))])))
    return item


@pytest.mark.parametrize("levels, solid", [(16, Ifc.extrusion), (10, round_bar), (10, round_bar_of_segments)])
def test_ifc_host_at_so_many_places_that_its_openings_are_left_out(levels, solid, tmp_path):
    """The places of a host with openings are joined, which copies the host for each."""
    m = Ifc()
    host = m.product("host", doubled_maps(m, solid(m), levels))
    opening = m.product("hole", m.block())
    m.lines[-1] = m.lines[-1].replace("IFCBEAM", "IFCOPENINGELEMENT")
    m.add(f"IFCRELVOIDSELEMENT('0voids0000000000000000',$,$,$,#{host},#{opening})")
    (report, _), (step, _) = run(m.write(tmp_path), "ifc_glb_report", "stream_ifc_to_step", seconds=SECONDS)
    assert (report["written"], report["dropped"]) == (1, [])
    (left,) = report["incomplete"]
    assert host in left and any(str(said).startswith("too many copies of solids for openings") for said in left), left
    assert (step["solids_out"], step["products_skipped"]) == (0, 1)


def maps_of_a_round_bar(m):
    return [[doubled_maps(m, round_bar(m), 7)]]


def openings_with_maps_of_a_round_bar(m):
    """Each has its own mapped item, and one place."""
    shape = m.representation([round_bar(m)])
    return [[m.add(m.mapped(shape))] for _ in range(110)]


def openings_of_one_round_bar(m):
    return [[round_bar(m)]] * 110


def maps_of_a_box(m):
    return [[doubled_maps(m, block_at(m, 8), 14)], [doubled_maps(m, block_at(m, 8), 13)]]


@pytest.mark.parametrize(
    "tools",
    [maps_of_a_round_bar, openings_with_maps_of_a_round_bar, openings_of_one_round_bar, maps_of_a_box],
)
def test_ifc_openings_that_copy_an_uncut_solid_too_often(tools, tmp_path):
    """None of them is cut, in any order, and those that copy nothing are."""

    def with_two_more(m):
        alone = [m.add(m.mapped(m.representation([block_at(m, 12)])))]
        return [[block_at(m, 4)], *tools(m), alone]

    plain = cut_host(tmp_path / "plain", long_block, lambda m: [[block_at(m, 4)], [block_at(m, 12)]], list)
    for name, order in (("first", list), ("last", lambda ks: list(ks)[::-1])):
        drawn, reasons, _ = cut_host(tmp_path / name, long_block, with_two_more, order)
        assert drawn.expected == plain[0]
        assert len(reasons) == 1 and reasons[0].startswith("too many copies of solids for openings"), reasons


# -- holes that are named again ---------------------------------------------------------------------------------------

HOLE = [(0.4 + 0.2 * x, 0.5 + 0.2 * y) for x, y in ring(2_000)]


def ifc_hole(m):
    points = [m.add(f"IFCCARTESIANPOINT(({x:.7f},{y:.7f}))") for x, y in HOLE]
    return m.add(f"IFCPOLYLINE({refs([*points, points[0]])})")


def ifc_hole_of_segments(m):
    part = m.add(f"IFCCOMPOSITECURVESEGMENT(.CONTINUOUS.,.T.,#{ifc_hole(m)})")
    return m.add(f"IFCCOMPOSITECURVE({refs([part])},.F.)")


def ifc_circle(m):
    at = m.add(f"IFCAXIS2PLACEMENT2D(#{m.add('IFCCARTESIANPOINT((0.5,0.5))')},$)")
    return m.add(f"IFCCIRCLE(#{at},0.1)")


@pytest.mark.parametrize("hole, times", [(ifc_hole, 10_000), (ifc_hole_of_segments, 10_000), (ifc_circle, 200_000)])
def test_ifc_profile_with_a_hole_that_is_there_often(hole, times, tmp_path):
    def body(m, times):
        curves = f"#{m.polyline(*SQUARE)},{refs([hole(m)] * times)}"
        return [m.extrusion(m.add(f"IFCARBITRARYPROFILEDEFWITHVOIDS(.AREA.,$,{curves})"))]

    (tmp_path / "once").mkdir()
    src, _ = ifc_of(tmp_path / "once", lambda m: body(m, 1))
    ((report, _),) = run(src, "ifc_glb_report")
    assert (report["written"], report["dropped"], report["incomplete"]) == (3, [], [])

    src, bad = ifc_of(tmp_path, lambda m: body(m, times))
    (report, said), (step, _) = run(src, "ifc_glb_report", "stream_ifc_to_step", seconds=SECONDS)
    assert ([p["id"] for p in report["dropped"]], report["written"]) == ([bad], 2)
    assert re.search(rf"#{bad} IFCBEAM 'twice' \(too many repeated pieces in an outline \(#\d+\)", said)
    assert (step["solids_out"], step["products_skipped"]) == (2, 1)


def step_hole(s):
    points = [s.triple("CARTESIAN_POINT", (round(x, 7), round(y, 7), 0)) for x, y in HOLE]
    return s.add(f"POLYLINE('',{refs([*points, points[0]])})")


def profile_with_holes(s, times):
    at, up = s.axis((0, 0, 0), (0, 0, 1), (1, 0, 0)), s.triple("DIRECTION", (0, 0, 1))
    curves = f"#{square(s)},{refs([step_hole(s)] * times)}"
    profile = s.add(f"ARBITRARY_PROFILE_DEF_WITH_VOIDS(.AREA.,'',{curves})")
    return s.add(f"EXTRUDED_AREA_SOLID('bad',#{profile},#{at},#{up},1.)")


def bounded_surface(s, times):
    part = s.add(f"COMPOSITE_CURVE_SEGMENT(.CONTINUOUS.,.T.,#{step_hole(s)})")
    hole = s.add(f"COMPOSITE_CURVE('',{refs([part])},.F.)")
    return swept(s, ",#".join(map(str, [square(s), *([hole] * times)])))


def face_with_bounds(s, times):
    def bound(points):
        corners = [s.add(f"VERTEX_POINT('',#{s.triple('CARTESIAN_POINT', (*p, 0))})") for p in points]
        edges = []
        for k, a in enumerate(points):
            b = points[(k + 1) % len(points)]
            line = s.line((*a, 0), (*b, 0))
            edge = s.add(f"EDGE_CURVE('',#{corners[k]},#{corners[(k + 1) % len(points)]},#{line},.T.)")
            edges.append(s.add(f"ORIENTED_EDGE('',*,*,#{edge},.T.)"))
        loop = s.add(f"EDGE_LOOP('',{refs(edges)})")
        return s.add(f"FACE_BOUND('',#{loop},.T.)")

    plane = s.add(f"PLANE('',#{s.axis((0, 0, 0), (0, 0, 1), (1, 0, 0))})")
    hole = [(round(x, 7), round(y, 7)) for x, y in HOLE]
    face = s.add(f"FACE_SURFACE('',{refs([bound(SQUARE[:4]), *([bound(hole)] * times)])},#{plane},.T.)")
    return s.add(f"EXTRUDED_FACE_SOLID('bad',#{face},#{s.triple('DIRECTION', (0, 0, 1))},1.)")


@pytest.mark.parametrize("solid", [profile_with_holes, bounded_surface, face_with_bounds])
def test_step_area_with_a_hole_that_is_there_often(solid, tmp_path):
    for folder, times in (("once", 1), ("often", 10_000)):
        (tmp_path / folder).mkdir()
        s = Step()
        s.list(s.cube("good"))
        bad = s.list(solid(s, times))
        (stats, _), (drawn, said) = run(
            s.write(tmp_path / folder), "stream_step_to_ifc", "stream_step_to_glb", seconds=SECONDS
        )
        if folder == "once":
            assert (drawn, stats["solids_out"], stats["drop_reasons"]) == (2, 2, {})
        else:
            assert (drawn, stats["solids_out"]) == (1, 1)
            assert stats["drop_reasons"] == {"too-many-pieces:outline": 1}
            assert re.search(rf"#{bad} EXTRUDED_\w+ 'bad' \(too-many-pieces:outline \(#\d+\)\)", said)


# -- places that a CAD kernel's reader goes through -------------------------------------------------------------------


def related(folder, n, turned=False):
    """Assemblies of a part whose shape names one with mapped items by a relation that places nothing."""
    (folder / "maps").mkdir()
    shapes = re.findall(
        r"#(\d+)=SHAPE_DEFINITION_REPRESENTATION\(#\d+,#(\d+)\)", maps_file(folder / "maps", n).read_text()
    )
    s = Assembly()
    s.lines = (folder / "maps" / "in.stp").read_text().split("DATA;\n")[1].split("\nENDSEC;")[0].splitlines()
    of, mapped = map(int, shapes[-1])
    s.lines = [line for line in s.lines if not line.startswith(f"#{of}=")]
    s.next = 1 + max(int(line[1 : line.index("=")]) for line in s.lines)
    part = s.node("part")
    ends = (mapped, part[0]) if turned else (part[0], mapped)
    s.add("SHAPE_REPRESENTATION_RELATIONSHIP('','',#{},#{})".format(*ends))
    s.levels(n, 2, part)
    return s.write(folder)


def in_itself(folder, n):
    """The part is in itself, too."""
    src, _ = assembly_file(folder, n, 2)
    text = src.read_text()
    part = re.search(r"NEXT_ASSEMBLY_USAGE_OCCURRENCE\('\w*','','',#\d+,(#\d+),", text)[1]
    use = f"#9999999=NEXT_ASSEMBLY_USAGE_OCCURRENCE('u','','',{part},{part},$);\nENDSEC;\nEND-"
    src.write_text(text.replace("ENDSEC;\nEND-", use))
    return src


def edited(make, edit):
    def file(folder, n):
        src = make(folder, n)
        text = src.read_text()
        src.write_text(edit(text))
        assert src.read_text() != text
        return src

    return file


def complex_items(text):
    item = r"=MAPPED_ITEM\('',(#\d+,#\d+)\);"
    return re.sub(item, r"=(GEOMETRIC_REPRESENTATION_ITEM()MAPPED_ITEM(\1)REPRESENTATION_ITEM(''));", text)


def complex_uses(text):
    return re.sub(
        r"=NEXT_ASSEMBLY_USAGE_OCCURRENCE\(('\w*','','',#\d+,#\d+),\$\);",
        r"=(ASSEMBLY_COMPONENT_USAGE($)NEXT_ASSEMBLY_USAGE_OCCURRENCE()PRODUCT_DEFINITION_RELATIONSHIP(\1)"
        r"PRODUCT_DEFINITION_USAGE());",
        text,
    )


def complex_relations(text):
    return re.sub(
        r"=SHAPE_REPRESENTATION_RELATIONSHIP\(([^)]*)\);",
        r"=(REPRESENTATION_RELATIONSHIP(\1)SHAPE_REPRESENTATION_RELATIONSHIP());",
        text,
    )


def small_letters(text):
    head, data = text.split("DATA;")
    return head + ("DATA;" + data).lower()


PLACES = {
    "a relation": (related, 15),
    "a relation the other way": (lambda folder, n: related(folder, n, turned=True), 15),
    "a relation of several names": (edited(related, complex_relations), 15),
    "a part in itself": (in_itself, 30),
    "items of several names": (edited(maps_file, complex_items), 30),
    "uses of several names": (edited(lambda folder, n: assembly_file(folder, n, 2)[0], complex_uses), 30),
    "assemblies in small letters": (edited(lambda folder, n: assembly_file(folder, n, 2)[0], small_letters), 30),
    "maps in small letters": (edited(maps_file, small_letters), 30),
}


@pytest.mark.parametrize("way", PLACES)
def test_step_places_however_they_are_written(way, tmp_path):
    file, n = PLACES[way]
    found = run(file(tmp_path, n), *OCCT, seconds=SECONDS)
    for verb, (result, _) in zip(OCCT, found, strict=True):
        name = "read_step_shapes" if verb == "step_shapes" else verb
        assert re.match(rf"RuntimeError: {name}: the file .* more than 1000000 times \(#\d+\)$", str(result)), result


@pytest.mark.parametrize("turned", [False, True])
def test_step_few_places_by_a_relation_are_read(turned, tmp_path):
    ((shapes, _),) = run(related(tmp_path, 3, turned), "step_shapes", seconds=SECONDS)
    assert shapes and sum(shapes) > 63.9


def test_step_records_in_quoted_text_place_nothing(tmp_path):
    s = Step()
    s.list(s.cube())
    for k in range(60):
        use = f"#{9000 + k}=NEXT_ASSEMBLY_USAGE_OCCURRENCE(u,$,$,#{k // 2 + 1},#{k // 2 + 2},$);"
        s.add(f"CARTESIAN_POINT('{use}',(0.,0.,0.))")
    src = s.write(tmp_path)
    shapes, whole, glb, other = run(src, *OCCT, seconds=SECONDS)
    assert shapes[0] == pytest.approx([1])
    assert whole[0] and glb[0] and other[0] is None
