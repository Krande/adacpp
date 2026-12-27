"""A damaged NGEOM buffer is refused with a reason, within the memory its size allows.

Counts, lengths and references in a buffer can hold anything. Used as they are, a count in 16 bytes
reserves gigabytes and a reference to the wrong kind of record ends the process. So every case runs in a
process of its own, with 2 GiB of address space and a time limit: a crash fails its test alone.
"""

import os
import struct
import subprocess
import sys

import pytest
from ngeom_blob import (
    BOOLEAN_RESULT,
    EDGE_CURVE,
    EDGE_LOOP,
    EXTRUDED_SOLID,
    FACE_BOUND,
    PLANE,
    POLY_LOOP,
    Ngeom,
)

pytest.importorskip("adacpp.cad")

LINE, COMPOSITE_CURVE, BSPLINE_CURVE, TRIMMED_CURVE, FACE_SET = 10, 14, 22, 24, 66
MAX_NESTING = 5000 if sys.platform == "linux" else 1000  # in ngeom_decode.h: it follows the stack
TOO_DEEP = f"nested {MAX_NESTING + 1} levels deep, the limit is {MAX_NESTING}"
SQUARE = [(0, 0), (1, 0), (1, 1), (0, 1)]

RUN = """
import sys
if sys.platform == "linux":  # macOS refuses the limit, Windows has no resource module
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
import adacpp.cad as cad
verb, blob, out = sys.argv[1], open(sys.argv[2], "rb").read(), sys.argv[3]
try:
    if verb == "tessellate_stream":
        print("TRIANGLES", len(cad.tessellate_stream(blob).indices) // 3)
    elif verb == "ngeom_to_ifc_body_spf":
        print("BODY", cad.ngeom_to_ifc_body_spf(blob, 1)[2])
    else:
        args = ("stl",) if verb == "stream_ngeom_to_mesh" else ()
        getattr(cad, verb)([("part", blob)], out, *args)
        print("WRITTEN")
except RuntimeError as e:
    print("ERROR", e)
"""


def run(verb, blob, tmp_path):
    path = tmp_path / "in.ngeom"
    path.write_bytes(blob)
    return subprocess.run(
        [sys.executable, "-c", RUN, verb, str(path), str(tmp_path / "out")],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)},
    )


def ints(*values) -> bytes:
    return struct.pack(f"<{len(values)}i", *values)


def header(records) -> bytes:
    return b"ADANGEOM" + ints(1, records)


def solid(g, at=(0, 0, 0)) -> int:
    face = g.profile([g.poly_bound(SQUARE)])
    return g.add(EXTRUDED_SOLID, struct.pack("<ii4d", face, g.placement3(at), 0, 0, 1, 1.0))


def face_on_curve(g, curve) -> int:
    edge = g.add(EDGE_CURVE, struct.pack("<6dii", 0, 0, 0, 1, 0, 0, curve, 1))
    return g.profile([g.add(FACE_BOUND, ints(g.add(EDGE_LOOP, ints(1, g.add(61, ints(edge, 1, 0, 0)))), 1))])


def loop_names_a_placement():
    g = Ngeom()
    return g.blob(g.profile([g.add(FACE_BOUND, ints(g.add(EDGE_LOOP, ints(1, g.placement3())), 1))]))


def face_names_a_loop():
    g = Ngeom()
    g.poly_bound(SQUARE)  # records 0 (the loop) and 1 (its bound)
    return g.blob(g.profile([0]))


def face_set_names_a_plane():
    g = Ngeom()
    plane = g.add(PLANE, ints(g.placement3()))
    return g.blob(g.add(FACE_SET, ints(1, plane)))


def boolean_of_itself():
    g = Ngeom()
    a = solid(g)
    return g.blob(g.add(BOOLEAN_RESULT, ints(0, a, a + 1)))


def curve_on_a_later_record():
    g = Ngeom()
    g.add(TRIMMED_CURVE, struct.pack("<iddii", 1, 0.0, 1.0, 1, 0))
    line = g.add(LINE, struct.pack("<6d", 0, 0, 0, 1, 0, 0))
    return g.blob(face_on_curve(g, line))


def with_length(nbytes):
    g = Ngeom()
    root = solid(g)
    g.recs[1] = ints(FACE_BOUND, nbytes) + g.recs[1][8:]
    return g.blob(root)


def with_count(tag, count):
    g = Ngeom()
    g.add(tag, ints(count) + bytes(24))
    return g.blob(0)


def with_knots(degree, mults):
    g = Ngeom()
    body = ints(degree, 0, 0, 3) + struct.pack("<9d", 0, 0, 0, 1, 1, 0, 2, 0, 0)
    body += ints(2) + struct.pack("<2d", 0, 1) + ints(*mults, 0)
    return g.blob(face_on_curve(g, g.add(BSPLINE_CURVE, body)))


def boolean_chain(levels):
    """A solid cut `levels` times, by a tool that misses it."""
    g = Ngeom()
    r, tool = solid(g), solid(g, (5, 0, 0))
    for _ in range(levels):
        r = g.add(BOOLEAN_RESULT, ints(0, r, tool))
    return g.blob(r)


def doubling_booleans():
    g = Ngeom()
    r = solid(g)
    for _ in range(60):
        r = g.add(BOOLEAN_RESULT, ints(1, r, r))
    return g.blob(r)


def curve_chain(levels, tag):
    g = Ngeom()
    c = g.add(LINE, struct.pack("<6d", 0, 0, 0, 1, 0, 0))
    for _ in range(levels):
        c = g.add(tag, struct.pack("<iddii", c, 0.0, 1.0, 1, 0) if tag == TRIMMED_CURVE else ints(1, c, 1))
    return g.blob(face_on_curve(g, c))


def roots_repeating_a_face_set():
    n = 20_000
    g = Ngeom()
    face = g.profile([g.poly_bound(SQUARE)])
    faces = g.add(FACE_SET, ints(n, *[face] * n))
    return header(len(g.recs)) + b"".join(g.recs) + ints(n) + ints(faces, 0) * n


GOOD = Ngeom()
GOOD = GOOD.blob(solid(GOOD))

# name: (buffer, what the reason holds)
DAMAGED = {
    "record count, 3 million": (header(3_000_000), "header: a count of 3000000"),
    "record count, negative": (header(-1), "header: a count of -1"),
    "root count": (header(0) + ints(100_000_000), "root count: a count of 100000000"),
    "cut off in a record": (GOOD[:100], "record 0 (tag 63): its length is"),
    "cut off at the roots": (GOOD[:-20], "are left"),
    "length, negative": (with_length(-8), "record 1 (tag 64): its length is -8"),
    "length, past the end": (with_length(1 << 30), "record 1 (tag 64): its length is 1073741824"),
    "length, short for its kind": (with_length(4), "record 1 (tag 64): truncated"),
    "faces, huge": (with_count(FACE_SET, 500_000_000), "record 0 (tag 66): a count of 500000000"),
    "points, huge": (with_count(POLY_LOOP, 100_000_000), "record 0 (tag 63): a count of 100000000"),
    "points, negative": (with_count(POLY_LOOP, -3), "record 0 (tag 63): a count of -3"),
    "knot multiplicity, huge": (with_knots(2, (3, 400_000_000)), "record 0 (tag 22): a B-spline of degree 2"),
    "knot multiplicity, negative": (with_knots(2, (6, -3)), "record 0 (tag 22): a knot multiplicity of -3"),
    "knots, too few": (with_knots(2, (1, 1)), "3 control points and 2 knots"),
    "degree, huge": (with_knots(1 << 30, (3, 3)), "a B-spline of degree 1073741824"),
    "loop names a placement": (loop_names_a_placement(), "refers to record 0 (tag 1), which is not an oriented edge"),
    "face names a loop": (face_names_a_loop(), "refers to record 0 (tag 63), which is not a face bound"),
    "face set names a plane": (face_set_names_a_plane(), "record 2 (tag 66): refers to record 1 (tag 40)"),
    "boolean of itself": (boolean_of_itself(), "record 7 (tag 52): refers to record 7, not one"),
    "curve on a later record": (curve_on_a_later_record(), "record 0 (tag 24): refers to record 1, not one"),
    "booleans, one level too deep": (boolean_chain(MAX_NESTING + 1), TOO_DEEP),
    "booleans, 100000 deep": (boolean_chain(100_000), TOO_DEEP),
    "trimmed curves, 100000 deep": (curve_chain(100_000, TRIMMED_CURVE), TOO_DEEP),
    "composite curves, 100000 deep": (curve_chain(100_000, COMPOSITE_CURVE), TOO_DEEP),
    "booleans doubling 60 times": (doubling_booleans(), "records, more than the buffer has bytes"),
    "a face set named by many roots": (roots_repeating_a_face_set(), "are named too many times"),
}


@pytest.mark.parametrize("name", DAMAGED)
def test_tessellate_stream_returns_an_empty_mesh_and_says_why(tmp_path, name):
    blob, reason = DAMAGED[name]
    proc = run("tessellate_stream", blob, tmp_path)
    assert proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr[-500:]}"
    assert proc.stdout.split() == ["TRIANGLES", "0"]
    said = [line for line in proc.stderr.splitlines() if "[NGEOM-REFUSED]" in line]
    assert len(said) == 1 and reason in said[0], proc.stderr


@pytest.mark.parametrize(
    "verb",
    [
        "stream_ngeom_to_step",
        "stream_ngeom_to_ifc",
        "stream_ngeom_to_glb",
        "stream_ngeom_to_mesh",
        "ngeom_to_ifc_body_spf",
    ],
)
@pytest.mark.parametrize("name", ["face set names a plane", "loop names a placement", "record count, 3 million"])
def test_the_writers_raise_the_reason(tmp_path, verb, name):
    blob, reason = DAMAGED[name]
    proc = run(verb, blob, tmp_path)
    assert proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr[-500:]}"
    assert proc.stdout.startswith("ERROR") and reason in proc.stdout


@pytest.mark.parametrize(
    "blob, triangles",
    [
        pytest.param(GOOD, 12, id="one solid"),
        pytest.param(boolean_chain(MAX_NESTING), 12, id="booleans at the limit"),
        pytest.param(header(0) + ints(0), 0, id="no records"),
    ],
)
def test_a_sound_buffer_is_read_in_silence(tmp_path, blob, triangles):
    proc = run("tessellate_stream", blob, tmp_path)
    assert proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr[-500:]}"
    assert "[NGEOM-REFUSED]" not in proc.stderr
    assert int(proc.stdout.split()[1]) == triangles


@pytest.mark.skipif(sys.platform != "linux", reason="the limit is lower where the stack is smaller")
def test_a_solid_cut_1500_times_reaches_step(tmp_path):
    proc = run("stream_ngeom_to_step", boolean_chain(1500), tmp_path)
    assert proc.stdout.split() == ["WRITTEN"], proc.stdout[-500:] + proc.stderr[-500:]
    assert (tmp_path / "out").read_text().count("=BOOLEAN_RESULT(") == 1500
