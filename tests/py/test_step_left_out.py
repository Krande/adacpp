"""What cad.stream_step_to_step says about the shapes of a file that it doesn't write.

It used to count the types of a list, so a shape of any other type was gone without a word. Now what a file holds is told
by the form of its records: kinds that nobody listed, made-up ones too, are counted, and what a written solid consists
of isn't. A solid counts in `solids_in` and `drop_reasons`, anything else in `not_kept`.
"""

import re

import pytest
from test_step_cavities import refs
from test_step_to_step_structure import AT0, MOVED, RED, Model, count, text_of

from adacpp import cad

THREADS = (1, 3)


class Shapes(Model):
    """`simple` and `complex`: a record of each kind of shape that is no solid of this library, by its type."""

    def polyline(self, *points):
        return self.add(f"POLYLINE('',{refs(self.triple('CARTESIAN_POINT', p) for p in points)})")

    def extrusion(self, depth=3.0):
        at = [(0, 0), (2, 0), (2, 1), (0, 1), (0, 0)]
        points = refs(self.add(f"CARTESIAN_POINT('',({x}.,{y}.))") for x, y in at)
        outline = self.add(f"POLYLINE('',{points})")
        profile = self.add(f"ARBITRARY_CLOSED_PROFILE_DEF(.AREA.,'',#{outline})")
        up = self.triple("DIRECTION", (0, 0, 1))
        return self.add(f"EXTRUDED_AREA_SOLID('',#{profile},#{self.origin},#{up},{depth})")

    def plane(self):
        return self.add(f"PLANE('',#{self.origin})")

    def wire(self):
        a, b = (0, 0, 0), (1, 0, 0)
        return self.add(f"CONNECTED_EDGE_SET('',(#{self.edge(a, b)[0]}))")

    def simple(self, solid):
        at = self.add(f"AXIS1_PLACEMENT('',#{self.triple('CARTESIAN_POINT', (0, 0, 0))},$)")
        move = self.add(f"CARTESIAN_TRANSFORMATION_OPERATOR_3D('','','',$,$,#{self.axis_point()},1.,$)")
        shell = self.add(f"WIRE_SHELL('',(#{self.add(f'EDGE_LOOP({chr(39) * 2},(#{self.oriented_edge()}))')}))")
        return {
            "BLOCK": self.add(f"BLOCK('',#{self.origin},1.,2.,3.)"),
            "RIGHT_CIRCULAR_CYLINDER": self.add(f"RIGHT_CIRCULAR_CYLINDER('',#{at},3.,1.)"),
            "SOLID_REPLICA": self.add(f"SOLID_REPLICA('',#{solid},#{move})"),
            "HALF_SPACE_SOLID": self.add(f"HALF_SPACE_SOLID('',#{self.plane()},.T.)"),
            "EDGE_BASED_WIREFRAME_MODEL": self.add(f"EDGE_BASED_WIREFRAME_MODEL('',(#{self.wire()}))"),
            "SHELL_BASED_WIREFRAME_MODEL": self.add(f"SHELL_BASED_WIREFRAME_MODEL('',(#{shell}))"),
            "POINT_CLOUD_DATASET": self.add("POINT_CLOUD_DATASET('',((0.,0.,0.),(1.,0.,0.),(0.,1.,0.)))"),
            "WOBBLY_SOLID": self.add(f"WOBBLY_SOLID('it''s; #1',#{self.origin},5.)"),
        }

    def complex(self):
        return {
            "WOBBLY_SHEET": self.add(
                f"(GEOMETRIC_REPRESENTATION_ITEM()REPRESENTATION_ITEM('a)b')WOBBLY_SHEET(#{self.origin},5.))"
            )
        }

    def axis_point(self):
        return self.triple("CARTESIAN_POINT", (9, 0, 0))

    def oriented_edge(self):
        return self.add(f"ORIENTED_EDGE('',*,*,#{self.edge((0, 0, 0), (0, 1, 0))[0]},.T.)")

    def listed(self, *items, kind="SHAPE_REPRESENTATION"):
        return self.add(f"{kind}('',{refs(items)},#9)")


SOLIDS = {  # of the kinds above
    "BLOCK",
    "RIGHT_CIRCULAR_CYLINDER",
    "SOLID_REPLICA",
    "HALF_SPACE_SOLID",
    "WOBBLY_SOLID",
    "WOBBLY_SHEET",
}


def left_out(m, tmp_path, **options):
    """The solids and the other shapes that aren't in the file, the same for each number of threads."""
    src, out = m.write(tmp_path / "in.stp"), tmp_path / "out.stp"
    stats = [cad.stream_step_to_step(str(src), str(out), num_threads=n, **options) for n in THREADS]
    assert stats[0] == stats[1]
    drops = stats[0]["drop_reasons"]
    assert stats[0]["solids_in"] == stats[0]["solids_out"] + sum(drops.values())
    assert all(why.startswith("not-read:") for why in drops)
    return {why.removeprefix("not-read:"): n for why, n in drops.items()}, stats[0]["not_kept"]


@pytest.mark.parametrize("place", ["with the solid", "in one of their own", "in none"])
def test_kinds_on_no_list(tmp_path, place):
    m = Shapes()
    body = m.body("body", colour=RED)
    shapes = {**m.simple(body), **m.complex()}
    m.part("part", body, *(shapes.values() if place == "with the solid" else ()))
    if place == "in one of their own":
        m.listed(m.origin, *shapes.values())
    solids, others = left_out(m, tmp_path)
    assert solids == dict.fromkeys(SOLIDS, 1)
    assert others == dict.fromkeys(set(shapes) - SOLIDS, 1)
    assert count(tmp_path / "out.stp", "MANIFOLD_SOLID_BREP") == (1,)


def test_each_record_counts_once(tmp_path):
    """Whether it is listed twice, or its representation is also of a kind that nobody knows."""
    m = Shapes()
    blocks = [m.add(f"BLOCK('',#{m.origin},1.,1.,{k}.)") for k in range(1, 6)]
    m.part("part", m.body("body"), *blocks[:3])
    m.listed(*blocks[2:4], kind="WOBBLY_SHAPE_REPRESENTATION")
    assert left_out(m, tmp_path) == ({"BLOCK": 5}, {})


def test_many_items(tmp_path):
    """A list longer than what is read of a record at first."""
    m = Shapes()
    points = [m.triple("CARTESIAN_POINT", (k, 0, 0)) for k in range(500)]
    m.part("part", m.body("body"))
    m.listed(*points, kind="WOBBLY_SHAPE_REPRESENTATION")
    assert left_out(m, tmp_path) == ({}, {"CARTESIAN_POINT": 500})


def test_complex_representation(tmp_path):
    m = Shapes()
    m.part("part", m.body("body"))
    ball = m.add("WOBBLY_BALL('',5.)")
    m.add(f"(REPRESENTATION('',(#{ball}),#9)SHAPE_REPRESENTATION()WOBBLY_SHAPE_REPRESENTATION())")
    assert left_out(m, tmp_path) == ({"WOBBLY_BALL": 1}, {})


def test_parts_of_a_product_and_areas(tmp_path):
    m = Shapes()
    pd, _ = m.part("part", m.body("body"))
    shape = m.add(f"PRODUCT_DEFINITION_SHAPE('','',#{pd})")
    m.add(f"SHAPE_ASPECT('hole','',#{shape},.T.)")
    m.add(f"WOBBLY_FEATURE('dent','',#{shape},.F.)")
    m.listed(m.origin, kind="MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION_AREA")
    m.add(
        f"(CHARACTERIZED_OBJECT(*,*)CHARACTERIZED_REPRESENTATION()DRAUGHTING_MODEL()REPRESENTATION('',(#{m.origin}),#9))"
    )
    m.listed(m.add("DESCRIPTIVE_REPRESENTATION_ITEM('note','text')"), kind="REPRESENTATION")
    solids, others = left_out(m, tmp_path)
    assert solids == {}
    assert others == {
        "DESCRIPTIVE_REPRESENTATION_ITEM": 1,
        "DRAUGHTING_MODEL": 1,
        "MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION_AREA": 1,
        "SHAPE_ASPECT": 1,
        "WOBBLY_FEATURE": 1,
    }


def test_a_property_counts_and_not_its_values(tmp_path):
    m = Shapes()
    pd, _ = m.part("part", m.body("body"))
    weight = m.add(f"PROPERTY_DEFINITION('weight','',#{pd})")
    values = [m.add("DESCRIPTIVE_REPRESENTATION_ITEM('weight','5')"), m.triple("CARTESIAN_POINT", (1, 1, 1))]
    m.add(f"PROPERTY_DEFINITION_REPRESENTATION(#{weight},#{m.listed(*values, kind='REPRESENTATION')})")
    assert left_out(m, tmp_path) == ({}, {"PROPERTY_DEFINITION": 1})


def test_what_a_written_solid_consists_of(tmp_path):
    """Its operands, faces, surfaces, curves and points may be listed beside it."""
    m = Shapes()
    first, second = m.extrusion(), m.extrusion(5.0)
    cut = m.add(f"BOOLEAN_RESULT('',.DIFFERENCE.,#{first},#{second})")
    body = m.body("body")
    shell = m.lines[body - 10].split("#")[-1].rstrip(");")
    face = m.lines[int(shell) - 10].split("#")[2].split(",")[0]
    bound, plane = m.lines[int(face) - 10].split("(#")[1].split(")")[0], m.lines[int(face) - 10].split("#")[-1]
    m.part("part", body, cut, first, second, shell, face, bound, plane.split(",")[0])
    loose = m.triple("CARTESIAN_POINT", (7, 7, 7))
    assert left_out(m, tmp_path) == ({}, {})
    m.listed(loose)
    assert left_out(m, tmp_path) == ({}, {"CARTESIAN_POINT": 1})


def test_parts_of_a_shape_that_is_left_out(tmp_path):
    """Only the topmost one counts."""
    m = Shapes()
    m.part("part", m.body("body"))
    bump = m.add(f"WOBBLY_BUMP('',#{m.origin},1.)")
    m.add(f"WOBBLY_SOLID('',(#{bump}),1.)")
    assert left_out(m, tmp_path) == ({"WOBBLY_SOLID": 1}, {})


KINDS = {  # of records that no reader here knows: is it a solid?
    "TESSELLATED_SOLID('',({face}),$)": True,
    "FACETED_BREP('',{shell})": True,
    "RIGHT_ANGULAR_WEDGE('',{at},1.,2.,3.,0.5)": True,
    "WOBBLY_THING('',{at},5.)": True,
    "WOBBLY_CURVE('',{at},5.)": False,
    "WOBBLY_SURFACE('',{at},5.)": False,
    "WOBBLY_NOTE('',({style}),{point})": False,
    "ANNOTATION_PLANE('',({style}),{plane},())": False,
    "FACE_BASED_SURFACE_MODEL('',({faces}))": False,
    "INTEGER_REPRESENTATION_ITEM('number of holes',4)": False,
    "WOBBLY_WORD('color','red')": False,
    "(MEASURE_REPRESENTATION_ITEM()MEASURE_WITH_UNIT(LENGTH_MEASURE(5.),#5)REPRESENTATION_ITEM('size'))": False,
    "(GEOMETRIC_REPRESENTATION_ITEM()REPRESENTATION_ITEM('')SOLID_MODEL()WOBBLY_FACE({at}))": True,
    "(CURVE()GEOMETRIC_REPRESENTATION_ITEM()REPRESENTATION_ITEM('')WOBBLY(5.))": False,
}


@pytest.mark.parametrize("record", KINDS)
def test_solids_are_told_from_the_rest(record, tmp_path):
    m = Shapes()
    sides = m.box((5, 0, 0), (1, 1, 1), False)
    points = m.add("COORDINATES_LIST('',3,((0.,0.,0.),(1.,0.,0.),(0.,1.,0.)))")
    parts = {
        "at": m.origin,
        "point": m.axis_point(),
        "plane": m.plane(),
        "shell": m.add(f"CLOSED_SHELL('',{refs(sides)})"),
        "faces": m.add(f"CONNECTED_FACE_SET('',{refs(sides)})"),
        "face": m.add(f"TRIANGULATED_FACE('',#{points},3,((0.,0.,1.)),$,(),((1,2,3)))"),
        "style": m.add("PRESENTATION_STYLE_ASSIGNMENT((.NULL.))"),
    }
    item = m.add(record.format(**{k: f"#{v}" for k, v in parts.items()}))
    m.part("part", m.body("body"))
    m.listed(m.origin, item)
    solids, others = left_out(m, tmp_path)
    assert (len(solids), len(others)) == ((1, 0) if KINDS[record] else (0, 1))


def test_a_layer_does_not_hide_a_shape(tmp_path):
    """It refers to a solid that is in no representation, which counts all the same."""
    m = Shapes()
    m.part("part", m.body("body"))
    m.add(f"PRESENTATION_LAYER_ASSIGNMENT('layer','',(#{m.add(f'BLOCK({chr(39) * 2},#{m.origin},1.,1.,1.)')}))")
    assert left_out(m, tmp_path) == ({"BLOCK": 1}, {"PRESENTATION_LAYER_ASSIGNMENT": 1})


def test_only_some_solids_asked_for(tmp_path):
    """What the others consist of isn't taken for a loss."""
    m = Shapes()
    first, second = m.extrusion(), m.extrusion(5.0)
    shell = int(m.lines[m.body("body") - 10].split("#")[-1].rstrip(");"))
    m.part("part", first, second, shell + 1, shell)
    assert left_out(m, tmp_path, max_solids=1) == ({}, {})


def test_shell_of_an_unknown_kind(tmp_path):
    """The model is written with the other shell, and nothing else would tell of this one."""
    m = Shapes()
    known = m.add(f"OPEN_SHELL('',{refs(m.box((0, 0, 0), (1, 1, 1), False))})")
    other = m.add(f"WOBBLY_SHELL('',{refs(m.box((5, 0, 0), (1, 1, 1), False))})")
    m.part("part", m.add(f"SHELL_BASED_SURFACE_MODEL('',(#{known},#{other}))"))
    assert left_out(m, tmp_path) == ({}, {"WOBBLY_SHELL": 1})


def test_curves_of_edges_on_their_surfaces(tmp_path):
    """The 2D twin of an edge's curve is an item of a representation too, and belongs to the solid."""
    m = Shapes()
    body = m.body("body")
    edge = next(k for k, line in enumerate(m.lines) if "=EDGE_CURVE(" in line)
    line = m.lines[edge].split("#")[4].split(",")[0]
    plane = next(k for k, text in enumerate(m.lines) if "=PLANE(" in text) + 10
    way = m.add(f"VECTOR('',#{m.add(f'DIRECTION({chr(39) * 2},(1.,0.))')},1.)")
    flat = m.add(f"LINE('',#{m.add(f'CARTESIAN_POINT({chr(39) * 2},(0.,0.))')},#{way})")
    context = m.add(
        "(GEOMETRIC_REPRESENTATION_CONTEXT(2)PARAMETRIC_REPRESENTATION_CONTEXT()REPRESENTATION_CONTEXT('',''))"
    )
    curve = m.add(f"PCURVE('',#{plane},#{m.add(f'DEFINITIONAL_REPRESENTATION({chr(39) * 2},(#{flat}),#{context})')})")
    both = m.add(f"SURFACE_CURVE('',#{line},(#{curve}),.PCURVE_S1.)")
    m.lines[edge] = m.lines[edge].replace(f",#{line},", f",#{both},")
    m.part("part", body)
    assert left_out(m, tmp_path) == ({}, {})


def test_items_in_a_list_too_many(tmp_path):
    """((#1)) in place of (#1): some files have it."""
    m = Shapes()
    m.part("part", m.body("body"))
    m.add(f"SHAPE_REPRESENTATION('',((#{m.origin})),#9)")
    assert left_out(m, tmp_path) == ({}, {})
    m.add(f"SHAPE_REPRESENTATION('',((#{m.add(f'WOBBLY_BALL({chr(39) * 2},5.)')})),#9)")
    assert left_out(m, tmp_path) == ({"WOBBLY_BALL": 1}, {})


def test_complex_records_only(tmp_path):
    """A file without a single simple record ended the process."""
    src = tmp_path / "in.stp"
    src.write_text(
        "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n"
        "#1=(GEOMETRIC_REPRESENTATION_ITEM()REPRESENTATION_ITEM('')WOBBLY_SHEET(5.));\nENDSEC;\nEND-ISO-10303-21;\n"
    )
    assert cad.stream_step_to_step(str(src), str(tmp_path / "out.stp"))["drop_reasons"] == {"not-read:WOBBLY_SHEET": 1}


def test_vertex_that_names_itself(tmp_path):
    """A damaged file: following the vertex to its point never ended, and ended the process."""
    m = Shapes()
    m.part("part", m.body("body", (4, 4, 4), [], RED, []))
    m.write(tmp_path / "in.stp")
    text = (tmp_path / "in.stp").read_text()
    vertex = re.search(r"#(\d+)=VERTEX_POINT\('',#\d+\)", text)
    (tmp_path / "in.stp").write_text(text.replace(vertex[0], f"#{vertex[1]}=VERTEX_POINT('',#{vertex[1]})"))
    cad.stream_step_to_step(str(tmp_path / "in.stp"), str(tmp_path / "out.stp"))


def test_complete_file(tmp_path):
    """An assembly with colours, placements and a solid of every form that is written."""
    m = Shapes()
    part = m.part("part", m.body("body", (4, 4, 4), [("box", (1, 1, 1), (1, 1, 1))], RED, [(0, RED)]), m.extrusion())
    m.part("whole", uses=[(part, AT0), (part, MOVED)])
    assert left_out(m, tmp_path) == ({}, {})
    first = tmp_path / "out.stp"
    assert cad.stream_step_to_step(str(first), str(tmp_path / "again.stp"))["not_kept"] == {}
    assert "WOBBLY" not in text_of(first)
