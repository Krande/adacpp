"""Solids that are cut hundreds or thousands of times, one cut in the other.

A plate with a thousand openings is such a solid, in STEP as in IFC, so its tree of booleans is as many levels deep.
Each conversion runs in a process of its own, on a thread with the smallest stack among the platforms (512 KiB, which
macOS gives a new thread): a level must not take any of it.
"""

import json
import re
import struct
import subprocess
import sys

import pytest
from ngeom_blob import BOOLEAN_RESULT, EXTRUDED_SOLID, Ngeom
from test_circular_references import Ifc, Step, refs

cad = pytest.importorskip("adacpp.cad")

SECONDS = 120
SIDE, THICK, HOLE = 60, 0.5, 0.25  # of the square plate, and the side of each square hole

RUN = """
import json, sys, threading
from adacpp import cad

src, *calls = sys.argv[1:]


def work():
    found = {}
    for call in calls:
        if call == "stream_step_to_mesh":
            found[call] = cad.stream_step_to_mesh(src, src + ".obj", "obj", num_threads=1)
        elif call == "tessellate_stream":
            found[call] = len(cad.tessellate_stream(open(src, "rb").read()).indices) // 3
        elif call in ("StepNgeomStream", "IfcNgeomStream"):
            found[call] = [len(blob) > 0 for blob, _ in getattr(cad, call)(src)]
        else:
            plain = {"meshopt": False} if call.endswith(("_glb", "_glb_st")) else {}
            found[call] = getattr(cad, call)(src, f"{src}.{call}", **plain)
    json.dump(found, open(src + ".json", "w"))


threading.stack_size(512 * 1024)
thread = threading.Thread(target=work)
thread.start()
thread.join()
"""


def run(src, *calls):
    done = subprocess.run(
        [sys.executable, "-c", RUN, str(src), *calls], capture_output=True, text=True, timeout=SECONDS, check=False
    )
    answers = src.parent / (src.name + ".json")
    assert done.returncode == 0 and answers.exists(), f"ended with {done.returncode}: {done.stderr[-500:]}"
    return json.loads(answers.read_text())


def output(src, call):
    return src.parent / f"{src.name}.{call}"


def corners(k):
    """Where the k-th hole is. Each has a place of its own in the plate."""
    return k % 40 - 20 + 0.25, k // 40 - 20 + 0.25


def step_bar(s, x, y, z, side, height):
    points = [(0, 0), (side, 0), (side, side), (0, side), (0, 0)]
    line = s.add(
        f"POLYLINE('',{refs([s.add(f'CARTESIAN_POINT({chr(39) * 2},({a:.6f},{b:.6f}))') for a, b in points])})"
    )
    profile = s.add(f"ARBITRARY_CLOSED_PROFILE_DEF(.AREA.,'',#{line})")
    up = s.triple("DIRECTION", (0, 0, 1))
    return s.add(f"EXTRUDED_AREA_SOLID('',#{profile},#{s.axis((x, y, z), (0, 0, 1), (1, 0, 0))},#{up},{height:.6f})")


def step_plate(folder, cuts):
    s = Step()
    last = step_bar(s, -SIDE / 2, -SIDE / 2, 0, SIDE, THICK)
    for k in range(cuts):
        last = s.cut(last, step_bar(s, *corners(k), -1, HOLE, 3))
    s.list(last)
    return s.write(folder)


def ifc_plate(folder, cuts):
    m = Ifc()

    def bar(x, y, z, side, height):
        at = m.add(f"IFCCARTESIANPOINT(({x + side / 2:.6f},{y + side / 2:.6f},{float(z)}))")
        profile = m.add(f"IFCRECTANGLEPROFILEDEF(.AREA.,$,$,{float(side)},{float(side)})")
        axes = m.add(f"IFCAXIS2PLACEMENT3D(#{at},$,$)")
        return m.add(f"IFCEXTRUDEDAREASOLID(#{profile},#{axes},#{m.up},{float(height)})")

    last = bar(-SIDE / 2, -SIDE / 2, 0, SIDE, THICK)
    for k in range(cuts):
        last = m.cut(last, bar(*corners(k), -1, HOLE, 3))
    m.product("plate", last)
    return m.write(folder)


def plate_volume(cuts):
    return (SIDE**2 - cuts * HOLE**2) * THICK


def triangles_volume(triangles):
    return (
        sum(
            a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0])
            for a, b, c in triangles
        )
        / 6
    )


def obj_volume(path):
    points, triangles = [], []
    for line in path.read_text().splitlines():
        kind, *rest = line.split() or [""]
        if kind == "v":
            points.append([float(v) for v in rest])
        elif kind == "f":
            triangles.append([points[int(v.split("/")[0]) - 1] for v in rest])
    return triangles_volume(triangles)


def glb_volume(path):
    data = path.read_bytes()
    size = struct.unpack_from("<I", data, 12)[0]
    tree, start = json.loads(data[20 : 20 + size]), 28 + size

    def values(index, code, wide):
        accessor = tree["accessors"][index]
        at = start + tree["bufferViews"][accessor["bufferView"]].get("byteOffset", 0) + accessor.get("byteOffset", 0)
        return struct.unpack_from(f"<{accessor['count'] * wide}{code}", data, at)

    total = 0
    for part in (p for mesh in tree["meshes"] for p in mesh["primitives"]):
        assert tree["accessors"][part["indices"]]["componentType"] == 5125
        flat = values(part["attributes"]["POSITION"], "f", 3)
        corner = [flat[3 * i : 3 * i + 3] for i in values(part["indices"], "I", 1)]
        total += triangles_volume(zip(corner[::3], corner[1::3], corner[2::3]))
    return total


def written_cuts(path):
    """The first ends of the bars that the one chain of a written file cuts off its first solid, and how many."""
    text = path.read_text()
    trees = {
        int(m[1]): (m[2], int(m[3]), int(m[4]))
        for m in re.finditer(r"#(\d+)=(?:BOOLEAN_RESULT\('',|IfcBooleanResult\()\.(\w+)\.,#(\d+),#(\d+)\)", text)
    }
    (last,) = trees.keys() - {operand for _, *operands in trees.values() for operand in operands}
    tools = []
    while last in trees:
        operator, last, tool = trees[last]
        assert operator == "DIFFERENCE"
        tools.append(tool)
    solids = {int(n) for n in re.findall(r"#(\d+)=(?:EXTRUDED_AREA_SOLID|IfcExtrudedAreaSolid)\(", text)}
    assert solids == {last, *tools}
    return len(tools), len(set(tools))


WRITERS = ("stream_step_to_step", "stream_step_to_ifc")


def assert_all_written(stats):
    assert (stats["solids_in"], stats["solids_out"], stats["drop_reasons"]) == (1, 1, {})


def test_step_plate_with_300_holes(tmp_path):
    src = step_plate(tmp_path, 300)
    found = run(src, *WRITERS, "stream_step_to_glb", "stream_step_to_glb_st", "stream_step_to_mesh")
    volume = pytest.approx(plate_volume(300), rel=1e-5)
    for writer in WRITERS:
        assert_all_written(found[writer])
        assert written_cuts(output(src, writer)) == (300, 300)
    assert glb_volume(output(src, "stream_step_to_glb")) == volume
    assert glb_volume(output(src, "stream_step_to_glb_st")) == volume
    assert obj_volume(output(src, "obj")) == volume
    for writer, reader, suffix in zip(WRITERS, ("stream_step_to_glb", "stream_ifc_to_glb"), (".stp", ".ifc")):
        again = output(src, writer).rename(tmp_path / f"again{suffix}")
        assert run(again, reader) == {reader: 1}
        assert glb_volume(output(again, reader)) == volume


def test_ifc_plate_with_300_holes(tmp_path):
    src = ifc_plate(tmp_path, 300)
    found = run(src, "stream_ifc_to_step", "stream_ifc_to_glb")
    volume = pytest.approx(plate_volume(300), rel=1e-5)
    assert_all_written(found["stream_ifc_to_step"])
    assert written_cuts(output(src, "stream_ifc_to_step")) == (300, 300)
    assert glb_volume(output(src, "stream_ifc_to_glb")) == volume
    again = output(src, "stream_ifc_to_step").rename(tmp_path / "again.stp")
    run(again, "stream_step_to_glb")
    assert glb_volume(output(again, "stream_step_to_glb")) == volume


def solids_volume(path):
    """The volume of the one chain in a written file, whose holes are apart: what the first solid has over the rest."""
    text = path.read_text()
    records = dict(re.findall(r"#(\d+)=(.*);", text))
    named = {k: re.findall(r"#(\d+)", body) for k, body in records.items()}

    def outline(profile):
        curve = records[named[profile][-1]]
        points = [re.search(r"\(([-\d.Ee+]+),([-\d.Ee+]+)", records[p]) for p in re.findall(r"#(\d+)", curve)]
        ring = [(float(p[1]), float(p[2])) for p in points]
        return abs(sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(ring, ring[1:] + ring[:1]))) / 2

    areas = [outline(named[k][0]) for k, body in records.items() if re.match(r"EXTRUDED_AREA_SOLID|IfcExtruded", body)]
    return (max(areas) - sum(sorted(areas)[:-1])) * THICK


@pytest.mark.parametrize("cuts", [199, 1001, 20_000])
def test_long_chains_are_written_whole(tmp_path, cuts):
    """Without the mesh, whose time grows with the square of the number."""
    step, ifc = step_plate(tmp_path, cuts), ifc_plate(tmp_path, cuts)
    found = {**run(step, *WRITERS, "StepNgeomStream"), **run(ifc, "stream_ifc_to_step", "IfcNgeomStream")}
    assert found["StepNgeomStream"] == found["IfcNgeomStream"] == [True]
    for src, writer in [(step, WRITERS[0]), (step, WRITERS[1]), (ifc, "stream_ifc_to_step")]:
        assert_all_written(found[writer])
        assert written_cuts(output(src, writer)) == (cuts, cuts)
        if cuts < 20_000:
            assert solids_volume(output(src, writer)) == pytest.approx(plate_volume(cuts), rel=1e-9)


def test_chains_along_the_second_operand(tmp_path):
    """Each solid joined to all the later ones, and trees that are deep on both sides."""
    s, m = Step(), Ifc()
    step, ifc = s.sphere(), m.block()
    for k in range(3000):
        step = s.cut(*((s.sphere(), step) if k % 3 else (step, s.sphere())), "UNION")
        ifc = m.cut(*((m.block(), ifc) if k % 3 else (ifc, m.block())))
    s.list(step)
    m.product("tree", ifc)
    step, ifc = s.write(tmp_path), m.write(tmp_path)
    found = {**run(step, *WRITERS), **run(ifc, "stream_ifc_to_step")}
    for stats in found.values():
        assert_all_written(stats)
    assert output(step, WRITERS[0]).read_text().count("=BOOLEAN_RESULT(") == 3000
    assert output(ifc, "stream_ifc_to_step").read_text().count("=BOOLEAN_RESULT(") == 3000


def test_mesh_of_a_deep_tree(tmp_path):
    g = Ngeom()
    square = [(0, 0), (1, 0), (1, 1), (0, 1)]
    profile = g.profile([g.poly_bound(square)])
    last, tool = (
        g.add(EXTRUDED_SOLID, struct.pack("<ii4d", profile, g.placement3((x, 0, 0)), 0, 0, 1, 1)) for x in (0, 5)
    )
    for _ in range(5000):
        last = g.add(BOOLEAN_RESULT, struct.pack("<3i", 0, last, tool))
    src = tmp_path / "deep.ngeom"
    src.write_bytes(g.blob(last))
    assert run(src, "tessellate_stream") == {"tessellate_stream": 12}
