"""STEP and IFC records that lead back to themselves, directly or by way of others.

No file may have them, but a damaged one can. Following such a record ended the process by a segmentation fault, or
took time without end where every step of the circle asks for two things. Now what it belongs to is left out and
counted with the reason, and the rest of the file is converted.

Each file is read in a process of its own, with a time limit.
"""

import json
import os
import re
import subprocess
import sys

import pytest

cad = pytest.importorskip("adacpp.cad")

SECONDS = 60  # a file here takes far less than one
ROUND = (1, 2, 3)  # records in the circle

# argv: the file to read, the one to write, the one for the answers, and what to call, one after another. The answers
# don't go to stdout, as OCCT prints there too.
RUN = """
import json, sys
from adacpp import cad

src, out, answers, *verbs = sys.argv[1:]
if sys.platform == "linux":  # a guard for the machine: Windows has no such limit, and macOS refuses it
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (3 << 30, 3 << 30))


def call(verb):
    if verb == "step_ngeom":
        return [meta.id for _, meta in cad.StepNgeomStream(src)]
    if verb == "ifc_ngeom":
        stream = cad.IfcNgeomStream(src)
        return {"names": [meta.id for _, meta in stream], "skipped": stream.products_skipped}
    if verb == "step_shapes":
        return [cad.volume(s.shape) for s in cad.read_step_shapes(open(src, "rb").read(), "M")]
    if verb == "stream_step_to_mesh":
        return cad.stream_step_to_mesh(src, out + ".obj", "obj")
    if verb == "stl":
        return cad.stream_step_to_mesh(src, out + ".stl", "stl")
    if verb in ("read_step_bytes", "step_bytes_to_glb_bytes"):
        return bool(getattr(cad, verb)(open(src, "rb").read()))
    if verb == "stp_to_glb":
        from adacpp import cadit

        return cadit.conversion.stp_to_glb(src, out + ".occt.glb")
    if verb == "records":
        stream = cad.StepNgeomStream if src.endswith(".stp") else cad.IfcNgeomStream
        return [len(cad.tessellate_stream(record).indices) // 3 for record, _ in stream(src)]
    if verb == "ifc_glb_report":
        cad.stream_ifc_to_glb(src, out + ".glb")
        return cad.last_stream_ifc_to_glb_report()
    if verb == "ifc_members":
        return len(list(cad.IfcMemberScan(src)))
    name, _, threads = verb.partition("/")
    return getattr(cad, name)(src, f"{out}.{name}", **({"num_threads": int(threads)} if threads else {}))


found = []
for verb in verbs:
    print("--", verb, file=sys.stderr, flush=True)
    try:
        found.append(call(verb))
    except RuntimeError as e:
        found.append(f"RuntimeError: {e}")
json.dump(found, open(answers, "w"))
"""


def run(src, *verbs, env=None, seconds=SECONDS):
    """What each call gives, and what it writes to stderr."""
    out, answers = src.with_suffix(""), src.with_suffix(".json")
    done = subprocess.run(
        [sys.executable, "-c", RUN, str(src), str(out), str(answers), *verbs],
        capture_output=True,
        text=True,
        timeout=seconds,
        env={**os.environ, **(env or {})},
        check=False,
    )
    assert done.returncode == 0, f"ended with {done.returncode}: {done.stderr[-500:]}"
    said = re.split(r"^-- .*\n", done.stderr, flags=re.MULTILINE)[1:]
    return list(zip(json.loads(answers.read_text()), said, strict=True))


class Records:
    def __init__(self, first=1):
        self.next, self.lines = first, []

    def new(self):
        """A number for a record that others name before it is written."""
        self.next += 1
        return self.next - 1

    def put(self, number, body):
        self.lines.append(f"#{number}={body};")
        return number

    def add(self, body):
        return self.put(self.new(), body)

    def circle(self, count, body):
        """`count` records, each naming the next one and the last the first. `body` gives a record that names another."""
        numbers = [self.new() for _ in range(count)]
        for k, number in enumerate(numbers):
            self.put(number, body(numbers[(k + 1) % count]))
        return numbers[0]

    def text(self, schema):
        head = f"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('{schema}'));\nENDSEC;\nDATA;\n"
        return head + "\n".join(self.lines) + "\nENDSEC;\nEND-ISO-10303-21;\n"


def refs(numbers):
    return "(" + ",".join(f"#{n}" for n in numbers) + ")"


# -- STEP -------------------------------------------------------------------------------------------------------------


class Step(Records):
    def __init__(self):
        super().__init__()
        self.items = []
        unit = self.add("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT($,.METRE.))")
        self.context = self.add(
            f"(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNIT_ASSIGNED_CONTEXT((#{unit}))REPRESENTATION_CONTEXT('',''))"
        )

    def triple(self, kind, p):
        return self.add(f"{kind}('',({','.join(f'{float(v)}' for v in p)}))")

    def axis(self, at, z, x):
        at, z, x = self.triple("CARTESIAN_POINT", at), self.triple("DIRECTION", z), self.triple("DIRECTION", x)
        return self.add(f"AXIS2_PLACEMENT_3D('',#{at},#{z},#{x})")

    def line(self, a, b):
        way = self.triple("DIRECTION", [q - p for p, q in zip(a, b)])
        return self.add(
            f"LINE('',#{self.triple('CARTESIAN_POINT', a)},#{self.add(f'VECTOR({chr(39) * 2},#{way},1.)')})"
        )

    def shell(self, low, size, curve=None):
        """A cube. `curve`, called with its two ends, gives what the first edge is on."""
        corner = [[low[k] + size * (i >> k & 1) for k in range(3)] for i in range(8)]
        vertex = [self.add(f"VERTEX_POINT('',#{self.triple('CARTESIAN_POINT', p)})") for p in corner]
        edges, faces = {}, []

        def edge(a, b):
            low, high = min(a, b), max(a, b)
            if (low, high) not in edges:
                on = (curve if curve and not edges else self.line)(corner[low], corner[high])
                edges[low, high] = self.add(f"EDGE_CURVE('',#{vertex[low]},#{vertex[high]},#{on},.T.)")
            return self.add(f"ORIENTED_EDGE('',*,*,#{edges[low, high]},.{'T' if a < b else 'F'}.)")

        for k in range(3):
            u, v = (k + 1) % 3, (k + 2) % 3
            for side in (0, 1):
                ring = [side << k, side << k | 1 << u, side << k | 1 << u | 1 << v, side << k | 1 << v]
                ring = ring if side else ring[::-1]
                loop = self.add(f"EDGE_LOOP('',{refs([edge(a, b) for a, b in zip(ring, ring[1:] + ring[:1])])})")
                bound = self.add(f"FACE_OUTER_BOUND('',#{loop},.T.)")
                z = [(2 * side - 1) * (i == k) for i in range(3)]
                plane = self.add(f"PLANE('',#{self.axis(corner[ring[0]], z, [i == u for i in range(3)])})")
                faces.append(self.add(f"ADVANCED_FACE('',(#{bound}),#{plane},.T.)"))
        return self.add(f"CLOSED_SHELL('',{refs(faces)})")

    def cube(self, name="", low=(0, 0, 0), size=1, **kw):
        return self.add(f"MANIFOLD_SOLID_BREP('{name}',#{self.shell(low, size, **kw)})")

    def sphere(self, radius=1):
        return self.add(f"SPHERE('',{float(radius)},#{self.triple('CARTESIAN_POINT', (0, 0, 0))})")

    def cut(self, a, b, operator="DIFFERENCE"):
        return self.add(f"BOOLEAN_RESULT('',.{operator}.,#{a},#{b})")

    def list(self, item):
        self.items.append(item)
        return item

    def part(self, item):
        """A product of its own for a solid."""
        shape = self.add(f"ADVANCED_BREP_SHAPE_REPRESENTATION('',(#{item}),#{self.context})")
        product = self.add(f"PRODUCT('p{item}','p{item}','',())")
        formation = self.add(f"PRODUCT_DEFINITION_FORMATION('','',#{product})")
        definition = self.add(f"PRODUCT_DEFINITION('','',#{formation},$)")
        of = self.add(f"PRODUCT_DEFINITION_SHAPE('','',#{definition})")
        self.add(f"SHAPE_DEFINITION_REPRESENTATION(#{of},#{shape})")

    def write(self, folder):
        for item in self.items:
            self.part(item)
        path = folder / "in.stp"
        path.write_text(self.text("AP242"))
        return path


def oriented(s, n):
    return s.circle(n, lambda other: f"ORIENTED_CLOSED_SHELL('',*,#{other},.T.)")


def outer_shell(s, n):
    return s.add(f"MANIFOLD_SOLID_BREP('bad',#{oriented(s, n)})"), "ORIENTED_CLOSED_SHELL"


def cavity(s, n):
    return s.add(f"BREP_WITH_VOIDS('bad',#{s.shell((0, 0, 0), 4)},(#{oriented(s, n)}))"), "ORIENTED_CLOSED_SHELL"


def cavity_after_a_right_one(s, n):
    right = s.add(f"ORIENTED_CLOSED_SHELL('',*,#{s.shell((1, 1, 1), 1)},.F.)")
    outer = s.shell((0, 0, 0), 4)
    return s.add(f"BREP_WITH_VOIDS('bad',#{outer},(#{right},#{oriented(s, n)}))"), "ORIENTED_CLOSED_SHELL"


def surface_curve(s, n):
    kinds = ["SURFACE_CURVE", "SEAM_CURVE", "INTERSECTION_CURVE"]
    first = s.circle(n, lambda other: f"{kinds[other % 3]}('',#{other},(),.CURVE_3D.)")
    return first


def edge_curve(s, n):
    return s.cube("bad", curve=lambda a, b: surface_curve(s, n)), "_CURVE"


def surface(s, *shells, name=""):
    return s.add(f"SHELL_BASED_SURFACE_MODEL('{name}',{refs(shells)})")


def open_shell(s, curve=None):
    """Five sides of a cube."""
    closed = s.shell((5, 0, 0), 1, curve)
    faces = re.findall(r"#(\d+)", s.lines[-1])
    assert faces[0] == str(closed)
    return s.add(f"OPEN_SHELL('',{refs(faces[1:-1])})")


def oriented_open(s, n):
    return s.circle(n, lambda other: f"ORIENTED_OPEN_SHELL('',*,#{other},.F.)")


def open_shell_of_itself(s, n):
    return surface(s, oriented_open(s, n), name="bad"), "ORIENTED_OPEN_SHELL"


def open_shells_of_which_one_is_of_itself(s, n):
    return surface(s, open_shell(s), oriented_open(s, n), name="bad"), "ORIENTED_OPEN_SHELL"


def closed_shell_of_a_surface(s, n):
    return surface(s, oriented(s, n), name="bad"), "ORIENTED_CLOSED_SHELL"


def edge_of_an_open_shell(s, n):
    return surface(s, open_shell(s, lambda a, b: surface_curve(s, n)), name="bad"), "_CURVE"


def booleans(s, n, first=True, second=True):
    sphere = 0 if first and second else s.sphere()
    return s.circle(
        n,
        lambda other: f"BOOLEAN_RESULT('bad',.UNION.,#{other if first else sphere},#{other if second else sphere})",
    )


def both_operands(s, n):
    return booleans(s, n), "BOOLEAN_RESULT"


def first_operand(s, n):
    return booleans(s, n, second=False), "BOOLEAN_RESULT"


def second_operand(s, n):
    return booleans(s, n, first=False), "BOOLEAN_RESULT"


def under_a_csg_solid(s, n):
    return s.add(f"CSG_SOLID('bad',#{booleans(s, n)})"), "BOOLEAN_RESULT"


def csg_solid(s, n):
    return s.circle(n, lambda other: f"CSG_SOLID('bad',#{other})"), "CSG_SOLID"


def shell_of_an_operand(s, n):
    return s.cut(s.add(f"MANIFOLD_SOLID_BREP('',#{oriented(s, n)})"), s.sphere()), "ORIENTED_CLOSED_SHELL"


def edge_of_an_operand(s, n):
    return s.cut(s.cube(curve=lambda a, b: surface_curve(s, n)), s.sphere()), "_CURVE"


def swept(s, outline):
    plane = s.add(f"PLANE('',#{s.axis((0, 0, 0), (0, 0, 1), (1, 0, 0))})")
    area = s.add(f"CURVE_BOUNDED_SURFACE('',#{plane},(#{outline}),.F.)")
    return s.add(f"EXTRUDED_AREA_SOLID('bad',#{area},#{s.triple('DIRECTION', (0, 0, 1))},1.)")


def outline_of_segments(s, n):
    def body(other):
        segments = [s.add(f"COMPOSITE_CURVE_SEGMENT(.CONTINUOUS.,.T.,#{other})") for _ in range(20)]
        return f"COMPOSITE_CURVE('',{refs(segments)},.F.)"

    return swept(s, s.circle(n, body)), "COMPOSITE_CURVE"


def outline_on_a_surface(s, n):
    return swept(s, surface_curve(s, n)), "_CURVE"


STEP = [
    outer_shell,
    cavity,
    cavity_after_a_right_one,
    edge_curve,
    both_operands,
    first_operand,
    second_operand,
    under_a_csg_solid,
    csg_solid,
    shell_of_an_operand,
    edge_of_an_operand,
    outline_of_segments,
    outline_on_a_surface,
    open_shell_of_itself,
    open_shells_of_which_one_is_of_itself,
    closed_shell_of_a_surface,
    edge_of_an_open_shell,
]
OPEN = STEP[-4:]


DRAWN = ("stream_step_to_glb", "stream_step_to_glb_st", "stream_step_to_mesh")


def step_file(folder, case, n, alone=False):
    s = Step()
    if not alone:
        s.list(s.cube("before"))
    bad, kind = case(s, n)
    s.list(bad)
    if not alone:
        s.list(s.cube("after", (9, 0, 0)))
    return s.write(folder), kind


def left_out(stats, solids=2):
    """The reasons, when `solids` are written and no other is lost without one."""
    assert stats["solids_out"] == solids
    assert stats["solids_in"] == solids + sum(stats["drop_reasons"].values())
    return stats["drop_reasons"]


@pytest.mark.parametrize("n", ROUND)
@pytest.mark.parametrize("case", STEP)
def test_step_solid_is_left_out_with_the_reason(case, n, tmp_path):
    src, kind = step_file(tmp_path, case, n)
    for stats, _ in run(src, "stream_step_to_step", "stream_step_to_ifc", "stream_step_to_ifc/1"):
        ((reason, count),) = left_out(stats).items()
        assert count == 1
        assert re.fullmatch(f"circular-reference:[A-Z_]*{kind}", reason)


@pytest.mark.parametrize("n", ROUND)
@pytest.mark.parametrize("case", STEP)
def test_step_file_is_drawn_without_the_solid(case, n, tmp_path):
    src, kind = step_file(tmp_path, case, n)
    good = Step()
    good.list(good.cube("before"))
    good.list(good.cube("after", (9, 0, 0)))
    (tmp_path / "good").mkdir()
    good = good.write(tmp_path / "good")
    *drawn, (names, streamed) = run(src, *DRAWN, "step_ngeom")
    for verb, (result, said), (expected, silent) in zip(DRAWN, drawn, run(good, *DRAWN), strict=True):
        assert result == expected > 0, verb
        named = re.findall(r"^\[STEP-DROPPED\] 1 of 3 solids .*: #\d+ [A-Z_]+ '.*' \((.*)\)$", said, re.MULTILINE)
        assert len(named) == 1 and re.fullmatch(f"circular-reference:[A-Z_]*{kind} \\(#\\d+\\)", named[0])
        assert "STEP-DROPPED" not in silent
    assert names == ["before", "after"]
    assert streamed.count("[STEP-DROPPED]") == 1


@pytest.mark.parametrize("case", STEP)
def test_step_file_with_nothing_else(case, tmp_path):
    src, _ = step_file(tmp_path, case, 1, alone=True)
    *drawn, (stats, _) = run(src, *DRAWN, "stream_step_to_step")
    for result, said in drawn:
        assert result == 0
        assert re.search(r"^\[STEP-DROPPED\] 1 of 1 solids .*circular-reference:", said, re.MULTILINE)
    assert left_out(stats, solids=0)


@pytest.mark.parametrize("case", OPEN)
def test_step_surface_beside_one_of_itself(case, tmp_path):
    """The sound one is a surface in both formats, and nothing of the other is written."""
    s = Step()
    turned = s.add(f"ORIENTED_OPEN_SHELL('',*,#{open_shell(s)},.F.)")
    s.list(surface(s, turned, name="sound"))
    bad, kind = case(s, 2)
    s.list(bad)
    src = s.write(tmp_path)
    *found, (drawn, said) = run(src, "stream_step_to_step", "stream_step_to_ifc", "stream_step_to_glb")
    for stats, _ in found:
        ((reason, count),) = stats["drop_reasons"].items()
        assert count == 1 and re.fullmatch(f"circular-reference:[A-Z_]*{kind}", reason)
        assert [stats[k] for k in ("solids_in", "solids_out", "surfaces_out", "faces_out")] == [1, 0, 1, 5]
    assert drawn == 1
    assert re.search(rf"^\[STEP-DROPPED\] 1 of 2 solids .*#{bad} SHELL_BASED_SURFACE_MODEL 'bad'", said, re.MULTILINE)
    for verb, prefix in (("stream_step_to_step", ""), ("stream_step_to_ifc", "IFC")):
        text = (tmp_path / f"in.{verb}").read_text().upper().replace("_", "")
        kinds = ("OPENSHELL", "SHELLBASEDSURFACEMODEL", "CLOSEDSHELL")
        assert [text.count(f"={prefix}{kind}(") for kind in kinds] == [1, 1, 0]


def test_step_edge_of_one_of_many_faces(tmp_path):
    """A solid so large that several threads share its faces: only one of them meets the edge."""
    s = Step()
    s.list(s.cube("before"))
    shell = s.shell((0, 0, 0), 1, curve=lambda a, b: surface_curve(s, 1))
    faces = re.search(rf"#{shell}=CLOSED_SHELL\('',\((.*)\)\)", s.text(""))[1].split(",")
    name = re.search(r"=([A-Z_]*_CURVE)\('',#\d+,\(\)", s.text(""))[1]
    good = re.search(r"CLOSED_SHELL\('',\((.*?)\)\)", s.text(""))[1].split(",")
    large = s.add(f"CLOSED_SHELL('',({','.join(faces + good * 700)}))")
    s.list(s.add(f"MANIFOLD_SOLID_BREP('bad',#{large})"))
    src = s.write(tmp_path)
    several, one, copied = run(src, "stream_step_to_glb/4", "stream_step_to_glb_st", "stream_step_to_step")
    assert (several[0], several[1].count("'bad'")) == (1, 1)
    assert one[0] == 12
    assert left_out(copied[0], solids=1) == {f"circular-reference:{name}": 1}


def test_step_record_used_twice_is_no_circle(tmp_path):
    """The same shell, tool and curve in two places side by side."""
    s = Step()
    shell = s.shell((0, 0, 0), 1)
    turned = s.add(f"ORIENTED_CLOSED_SHELL('',*,#{shell},.T.)")
    a, b = (s.add(f"MANIFOLD_SOLID_BREP('',#{turned})") for _ in range(2))
    tool = s.sphere(0.25)
    s.list(s.cut(s.cut(a, tool), s.cut(b, tool), "UNION"))
    s.list(s.cut(tool, tool, "UNION"))
    s.list(s.cube(curve=lambda p, q: s.add(f"SURFACE_CURVE('',#{s.line(p, q)},(),.CURVE_3D.)")))
    ((stats, _),) = run(s.write(tmp_path), "stream_step_to_step")
    assert left_out(stats, solids=3) == {}


CUTS = 400


def test_step_chain_of_cuts(tmp_path):
    s = Step()
    last = s.cube()
    for k in range(CUTS):
        last = s.cut(last, s.sphere(0.001 * (k + 1)))
    s.list(last)
    (step, _), (ifc, _) = run(s.write(tmp_path), "stream_step_to_step", "stream_step_to_ifc")
    assert left_out(step, solids=1) == left_out(ifc, solids=1) == {}
    assert (tmp_path / "in.stream_step_to_step").read_text().count("=BOOLEAN_RESULT(") == CUTS
    assert (tmp_path / "in.stream_step_to_ifc").read_text().count("=IfcBooleanResult(") == CUTS


@pytest.mark.parametrize("n", ROUND)
@pytest.mark.parametrize("case", STEP)
def test_step_shapes_by_the_native_reader(case, n, tmp_path):
    """It doesn't take the file, and OCCT's reader, which would be next, crashes or never ends."""
    src, kind = step_file(tmp_path, case, n)
    ((result, _),) = run(src, "step_shapes", env={"ADACPP_STEP_SHAPES": "native"})
    assert re.match(f"RuntimeError: read_step_shapes: a solid refers to itself: #.*{kind} ", str(result))


def test_step_many_solids_are_named_up_to_a_limit(tmp_path):
    s = Step()
    shell = oriented(s, 1)
    for _ in range(30):
        s.list(s.add(f"MANIFOLD_SOLID_BREP('bad',#{shell})"))
    ((_, said),) = run(s.write(tmp_path), "stream_step_to_glb")
    assert "[STEP-DROPPED] 30 of 30 solids" in said
    assert (said.count("'bad'"), said.count(", ...")) == (20, 1)


def test_step_solids_that_share_an_edge_are_each_left_out(tmp_path):
    s = Step()
    shell = s.shell((0, 0, 0), 1, curve=lambda a, b: surface_curve(s, 2))
    for _ in range(3):
        s.list(s.add(f"MANIFOLD_SOLID_BREP('bad',#{shell})"))
    ((stats, _),) = run(s.write(tmp_path), "stream_step_to_step")
    reasons = left_out(stats, solids=0)
    assert (len(reasons), sum(reasons.values())) == (1, 3)


# -- IFC --------------------------------------------------------------------------------------------------------------


class Ifc(Records):
    def __init__(self):
        super().__init__()
        self.origin = self.add("IFCCARTESIANPOINT((0.,0.,0.))")
        self.axes = self.add(f"IFCAXIS2PLACEMENT3D(#{self.origin},$,$)")
        self.context = self.add(f"IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-05,#{self.axes},$)")
        units = self.add(f"IFCUNITASSIGNMENT((#{self.add('IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.)')}))")
        self.add(f"IFCPROJECT('0project00000000000000',$,'p',$,$,$,$,(#{self.context}),#{units})")
        self.at = self.add(f"IFCLOCALPLACEMENT($,#{self.axes})")
        self.up = self.add("IFCDIRECTION((0.,0.,1.))")
        self.square = self.add("IFCRECTANGLEPROFILEDEF(.AREA.,$,$,1.,1.)")

    def extrusion(self, profile=None):
        return self.add(f"IFCEXTRUDEDAREASOLID(#{profile or self.square},#{self.axes},#{self.up},2.)")

    def block(self, size=1):
        return self.add(f"IFCBLOCK(#{self.axes},{float(size)},1.,1.)")

    def cut(self, a, b):
        return self.add(f"IFCBOOLEANRESULT(.DIFFERENCE.,#{a},#{b})")

    def representation(self, items, number=None):
        body = f"IFCSHAPEREPRESENTATION(#{self.context},'Body','SolidModel',{refs(items)})"
        return self.put(number, body) if number else self.add(body)

    def mapped(self, representation):
        source = self.add(f"IFCREPRESENTATIONMAP(#{self.axes},#{representation})")
        target = self.add(f"IFCCARTESIANTRANSFORMATIONOPERATOR3D($,$,#{self.origin},$,$)")
        return f"IFCMAPPEDITEM(#{source},#{target})"

    def product(self, name, *items):
        shape = self.add(f"IFCPRODUCTDEFINITIONSHAPE($,$,(#{self.representation(items)}))")
        return self.add(f"IFCBEAM('0{name:0<21}',$,'{name}',$,$,#{self.at},#{shape},$,$)")

    def polyline(self, *points):
        numbers = [self.add(f"IFCCARTESIANPOINT(({','.join(f'{float(v)}' for v in p)}))") for p in points]
        return self.add(f"IFCPOLYLINE({refs(numbers)})")

    def write(self, folder):
        path = folder / "in.ifc"
        path.write_text(self.text("IFC4"))
        return path


def ifc_booleans(m, n, first=True, second=True):
    block = m.block()
    return m.circle(
        n, lambda other: f"IFCBOOLEANRESULT(.UNION.,#{other if first else block},#{other if second else block})"
    )


def ifc_both_operands(m, n):
    return ifc_booleans(m, n), "IFCBOOLEANRESULT"


def ifc_first_operand(m, n):
    return ifc_booleans(m, n, second=False), "IFCBOOLEANRESULT"


def ifc_second_operand(m, n):
    return ifc_booleans(m, n, first=False), "IFCBOOLEANRESULT"


def ifc_csg_solid(m, n):
    return m.circle(n, lambda other: f"IFCCSGSOLID(#{other})"), "IFCCSGSOLID"


def ifc_csg_of_a_boolean(m, n):
    first = m.new()
    m.put(first, f"IFCCSGSOLID(#{m.circle(n, lambda other: f'IFCBOOLEANRESULT(.UNION.,#{m.block()},#{first})')})")
    return first, "IFCCSGSOLID"


def ifc_mapped_item(m, n):
    """Each maps the representation that the next one is in."""
    items, representations = [[m.new() for _ in range(n)] for _ in range(2)]
    for k in range(n):
        m.representation([items[k]], representations[k])
        m.put(items[k], m.mapped(representations[(k + 1) % n]))
    return items[0], "a mapped item that contains itself"


def ifc_many_mapped_items(m, n):
    """Each of 150 maps the representation that all of them are in."""
    items, representation = [m.new() for _ in range(150)], m.new()
    m.representation(items, representation)
    for item in items:
        m.put(item, m.mapped(representation))
    return items[0], "a mapped item that contains itself"


def derived(m, n):
    operator = m.add(f"IFCCARTESIANTRANSFORMATIONOPERATOR2D($,$,#{m.add('IFCCARTESIANPOINT((0.,0.))')},$)")
    return m.circle(n, lambda other: f"IFCDERIVEDPROFILEDEF(.AREA.,$,#{other},#{operator},$)")


def ifc_derived_profile(m, n):
    return m.extrusion(derived(m, n)), "IFCDERIVEDPROFILEDEF"


def composite(m, n, *before, times=1):
    def body(other):
        parts = [m.add(f"IFCCOMPOSITECURVESEGMENT(.CONTINUOUS.,.T.,#{c})") for c in [*before, *[other] * times]]
        return f"IFCCOMPOSITECURVE({refs(parts)},.F.)"

    return m.circle(n, body)


def ifc_directrix(m, n):
    return m.add(f"IFCSWEPTDISKSOLID(#{composite(m, n)},0.1,$,$,$)"), "IFCCOMPOSITECURVE"


def ifc_directrix_after_a_part(m, n):
    path = composite(m, n, m.polyline((0, 0, 0), (0, 0, 5)), times=20)
    return m.add(f"IFCSWEPTDISKSOLID(#{path},0.1,$,$,$)"), "IFCCOMPOSITECURVE"


SQUARE = [(0, 0), (4, 0), (4, 4), (0, 4), (0, 0)]


def ifc_outline(m, n):
    """The segments alone would do for an outline. So many of them that a limit of depth doesn't end it."""
    curve = composite(m, n, m.polyline(*SQUARE), times=20)
    return m.extrusion(m.add(f"IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,$,#{curve})")), "IFCCOMPOSITECURVE"


def ifc_hole_of_a_profile(m, n):
    hole = composite(m, n, m.polyline((1, 1), (2, 1), (2, 2), (1, 2), (1, 1)))
    outer = m.polyline(*SQUARE)
    return m.extrusion(m.add(f"IFCARBITRARYPROFILEDEFWITHVOIDS(.AREA.,$,#{outer},(#{hole}))")), "IFCCOMPOSITECURVE"


IFC = [
    ifc_both_operands,
    ifc_first_operand,
    ifc_second_operand,
    ifc_csg_solid,
    ifc_csg_of_a_boolean,
    ifc_mapped_item,
    ifc_many_mapped_items,
    ifc_derived_profile,
    ifc_directrix,
    ifc_directrix_after_a_part,
    ifc_outline,
    ifc_hole_of_a_profile,
]


def ifc_file(folder, case, n, alone=False):
    m = Ifc()
    if not alone:
        m.product("before", m.extrusion())
    bad, why = case(m, n)
    number = m.product("bad", bad)
    if not alone:
        m.product("after", m.block())
    return m.write(folder), number, why if " " in why else f"a circular reference by an {why}"


@pytest.mark.parametrize("n", ROUND)
@pytest.mark.parametrize("case", IFC)
def test_ifc_product_is_left_out_with_the_reason(case, n, tmp_path):
    src, bad, why = ifc_file(tmp_path, case, n)
    named = rf"#{bad} IFCBEAM 'bad' \({why} \(#\d+(, #\d+)*( and \d+ more)?\)(; mapped items nested too deeply .*)?\)$"

    step, ngeom, glb, members = run(src, "stream_ifc_to_step", "ifc_ngeom", "ifc_glb_report", "ifc_members")
    for _, said in (step, ngeom, glb):
        assert re.search(rf"1 of 3 products .*: {named}", said, re.MULTILINE)
    assert [step[0][k] for k in ("products_total", "products_skipped", "solids_out")] == [3, 1, 2]
    assert ngeom[0] == {"names": ["before", "after"], "skipped": 1}
    assert (glb[0]["written"], [p["id"] for p in glb[0]["dropped"]], glb[0]["incomplete"]) == (2, [bad], [])
    assert members[0] == 3


@pytest.mark.parametrize("case", IFC)
def test_ifc_file_with_nothing_else(case, tmp_path):
    src, _, why = ifc_file(tmp_path, case, 1, alone=True)
    ((result, said),) = run(src, "stream_ifc_to_glb")
    assert result == 0
    assert why in said


def test_ifc_opening_in_a_circle(tmp_path):
    m = Ifc()
    host = m.product("host", m.block(5))
    opening = m.product("hole", ifc_booleans(m, 2))
    m.lines[-1] = m.lines[-1].replace("IFCBEAM", "IFCOPENINGELEMENT")
    m.add(f"IFCRELVOIDSELEMENT('0voids0000000000000000',$,$,$,#{host},#{opening})")
    ((stats, said),) = run(m.write(tmp_path), "stream_ifc_to_step")
    assert (stats["products_skipped"], stats["solids_out"]) == (1, 0)
    assert "a circular reference by an IFCBOOLEANRESULT" in said


def ifc_open_shell(m, *more):
    """Two sides, and what else is named as a face. `more`: called with the number of the shell."""
    number = m.new()
    faces = []
    for ring in (((0, 0, 0), (1, 0, 0), (1, 1, 0)), ((0, 0, 0), (0, 0, 1), (1, 0, 0))):
        loop = m.add(f"IFCPOLYLOOP({refs([m.add(f'IFCCARTESIANPOINT(({x}.,{y}.,{z}.))') for x, y, z in ring])})")
        faces.append(m.add(f"IFCFACE((#{m.add(f'IFCFACEOUTERBOUND(#{loop},.T.)')}))"))
    m.put(number, f"IFCOPENSHELL({refs([*faces, *(f(number) for f in more)])})")
    return m.add(f"IFCSHELLBASEDSURFACEMODEL((#{number}))")


def ifc_shell_of_itself(m):
    return [ifc_open_shell(m, lambda number: number)], r"unreadable IFCOPENSHELL \(#\d+\)"


def ifc_model_of_itself(m):
    number = m.new()
    m.put(number, f"IFCSHELLBASEDSURFACEMODEL((#{number}))")
    return [number], rf"unreadable IFCSHELLBASEDSURFACEMODEL \(#{number}\)"


def ifc_shell_beside_a_map_of_itself(m):
    return [ifc_open_shell(m), ifc_mapped_item(m, 2)[0]], r"a mapped item that contains itself \(#\d+\)"


@pytest.mark.parametrize("case", [ifc_shell_of_itself, ifc_model_of_itself, ifc_shell_beside_a_map_of_itself])
@pytest.mark.parametrize("alone", [True, False])
def test_ifc_surface_of_itself(case, alone, tmp_path):
    m = Ifc()
    if not alone:
        m.product("sound", ifc_open_shell(m))
    items, why = case(m)
    bad = m.product("bad", *items)
    (stats, said), (glb, _) = run(m.write(tmp_path), "stream_ifc_to_step", "ifc_glb_report")
    assert (stats["products_skipped"], stats["solids_out"], stats["surfaces_out"]) == (1, 0, 0 if alone else 1)
    assert re.search(rf"#{bad} IFCBEAM 'bad' \({why}", said)
    # a picture shows what there is of a product, and says that it isn't all
    assert [bad] == [p["id"] for p in glb["dropped"]] + [number for number, *_ in glb["incomplete"]]
    text = (tmp_path / "in.stream_ifc_to_step").read_text()
    assert text.count("=OPEN_SHELL(") == (0 if alone else 1)
    assert "=CLOSED_SHELL(" not in text


def test_ifc_record_used_twice_is_no_circle(tmp_path):
    """The same solid, tool, profile and curve side by side, and a mapped item placed many times."""
    m = Ifc()
    host, tool = m.block(4), m.extrusion()
    csg = m.add(f"IFCCSGSOLID(#{m.cut(host, tool)})")
    m.product("cuts", m.cut(m.cut(csg, tool), csg))
    operator = m.add(f"IFCCARTESIANTRANSFORMATIONOPERATOR2D($,$,#{m.add('IFCCARTESIANPOINT((0.,0.))')},$)")
    profile = m.square
    for _ in range(3):
        profile = m.add(f"IFCDERIVEDPROFILEDEF(.AREA.,$,#{profile},#{operator},$)")
    m.product("profile", m.cut(m.extrusion(profile), m.extrusion(profile)))
    part = m.add(f"IFCCOMPOSITECURVESEGMENT(.CONTINUOUS.,.T.,#{m.polyline((0, 0, 0), (0, 0, 5))})")
    curve = m.add(f"IFCCOMPOSITECURVE({refs([part, part])},.F.)")
    twice = [m.add(f"IFCCOMPOSITECURVESEGMENT(.CONTINUOUS.,.T.,#{curve})") for _ in range(2)]
    path = m.add(f"IFCCOMPOSITECURVE({refs(twice)},.F.)")
    m.product("path", m.add(f"IFCSWEPTDISKSOLID(#{path},0.1,$,$,$)"))
    shape = m.representation([m.block()])
    m.product("many", *[m.add(m.mapped(shape)) for _ in range(50)])
    ((result, said),) = run(m.write(tmp_path), "ifc_ngeom")
    assert result == {"names": ["cuts", "profile", "path", "many"], "skipped": 0}
    assert "IFC-DROPPED" not in said


def test_ifc_chain_of_cuts(tmp_path):
    m = Ifc()
    last = m.block(5)
    for k in range(CUTS):
        last = m.cut(last, m.block(0.001 * (k + 1)))
    m.product("chain", last)
    ((stats, _),) = run(m.write(tmp_path), "stream_ifc_to_step")
    assert stats["solids_out"] == 1
    assert (tmp_path / "in.stream_ifc_to_step").read_text().count("=BOOLEAN_RESULT(") == CUTS
