"""A malformed argument of adacpp.cad is refused with a ValueError that names it.

Edge records were read without a look at their length or at the counts in them: an empty record or a wrong
count ended the process, a record or a row of control points that is too short was filled up with what lay in
memory behind it. A file format, a region or a placement that is not what the function takes was replaced by
another one without a word. Whatever can end the process runs in one of its own.
"""

import json
import math
import os
import subprocess
import sys

import pytest

from adacpp import cad

NAN, INF = math.nan, math.inf
IDENTITY = [1.0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
FRAME = ((0, 0, 0), (0, 0, 1), (1, 0, 0))
CORNERS = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
SQUARE = [[0.0, *a, *b] for a, b in zip(CORNERS, CORNERS[1:] + CORNERS[:1])]
GRID = [[(i, j, 0.0) for j in range(4)] for i in range(4)]


def spline(n_poles=4, n_knots=2, degree=3, trim=(0, 0, 0), ends=(0,) * 6, knots=(0, 1), mults=(4, 4), y=1.0):
    """A cubic edge record (kind 3) with 4 poles, whatever the counts in it say."""
    poles = [0, 0, 0, 1, y, 0, 2, 1, 0, 3, 0, 0]
    return [3, degree, 0, *trim, *ends, n_poles, *poles, n_knots, *knots, *mults]


def pcurve(n_poles=2, n_knots=2, tail=()):
    """A straight 2D record (kind 6)."""
    return [6, 1, 0, 0, n_poles, 0, 0, 1, 1, n_knots, 0, 1, 2, 2, *tail]


def surface_args(points=GRID, u_knots=(0, 1), u_mults=(4, 4), weights=()):
    return [3, 3, points, list(u_knots), [0, 1], list(u_mults), [4, 4], list(weights)]


# (function, arguments, what the message names); the old code ended the process on each
CRASHES = {
    "wire": ("build_wire", [[SQUARE[0], []]], r"edges\[1\].*empty"),
    "filled face": ("build_filled_face", [[[], [], []]], r"edges\[0\].*empty"),
    "planar face hole": ("build_planar_face", [SQUARE, [[[]]], *FRAME], r"inners\[0\]\[0\].*empty"),
    "extrusion": ("build_extruded_area_solid", [[[]], [], *FRAME, 1.0], r"outer\[0\].*empty"),
    "tapered start": ("build_extruded_area_solid_tapered", [[[]], SQUARE, *FRAME, 1.0], r"outer_start\[0\]"),
    "tapered end": ("build_extruded_area_solid_tapered", [SQUARE, [[]], *FRAME, 1.0], r"outer_end\[0\]"),
    "revolution": ("build_revolved_area_solid", [[[]], [], *FRAME, *FRAME[:2], 90.0], r"outer\[0\]"),
    "sweep path": ("build_fixed_reference_swept_area_solid", [[[]], SQUARE, FRAME[0]], r"directrix\[0\]"),
    "sweep profile": (
        "build_fixed_reference_swept_area_solid",
        [[[0, 0, 0, 0, 0, 0, 1]], [[]], FRAME[0]],
        r"profile_outer\[0\]",
    ),
    "disk path": ("build_swept_disk_solid", [[[]], 1.0], r"directrix\[0\]"),
    "plane bounds": ("build_advanced_face_planar", [*FRAME, [SQUARE, [[]]]], r"bounds\[1\]\[0\]"),
    "cylinder bounds": ("build_advanced_face_cylindrical", [*FRAME, 1.0, [[[]]]], r"bounds\[0\]\[0\]"),
    "cone bounds": ("build_advanced_face_conical", [*FRAME, 1.0, 0.5, [[[]]]], r"bounds\[0\]\[0\]"),
    "torus bounds": ("build_advanced_face_toroidal", [*FRAME, 3.0, 1.0, [[[]]]], r"bounds\[0\]\[0\]"),
    "spline bounds": ("build_advanced_face_bspline", [*surface_args(), [[[]]]], r"bounds\[0\]\[0\]"),
    "generatrix": ("build_advanced_face_surface_of_revolution", [*FRAME[:2], [], [SQUARE]], "generatrix.*empty"),
    "swept curve": ("build_advanced_face_surface_of_linear_extrusion", [FRAME[1], [], [SQUARE]], "swept.*empty"),
    "negative poles": ("build_wire", [[spline(n_poles=-1)]], r"edges\[0\].*kind 3: number 12 .*no count"),
    "too many poles": ("build_wire", [[spline(n_poles=1e9)]], "kind 3 has 30 numbers, needs at least 3000000014"),
    "negative knots": ("build_wire", [[spline(n_knots=-1)]], "number 25 .*no count"),
    "too many knots": ("build_wire", [[spline(n_knots=1e9)]], "needs at least 2000000026"),
    "pcurve poles": (
        "build_advanced_face_cylindrical",
        [*FRAME, 1.0, [[pcurve(n_poles=1e9)]]],
        r"bounds\[0\]\[0\].*kind 6 has 14 numbers",
    ),
    "pcurve knots": ("build_advanced_face_cylindrical", [*FRAME, 1.0, [[pcurve(n_knots=-1)]]], "number 9 .*no count"),
    "empty row": ("build_bspline_surface_face", surface_args([GRID[0], [], *GRID[2:]]), r"control_points\[1\] has 0"),
    "weight rows": ("build_bspline_surface_face", surface_args(weights=[[1] * 4] * 3), "weights has 3 rows, needs 4"),
}

RUN = """
import json, sys
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
except (ImportError, OSError, ValueError):
    pass  # a system without that limit
from adacpp import cad
name, args = json.loads(sys.stdin.read())
try:
    getattr(cad, name)(*args)
    print(json.dumps(["nothing", ""]))
except Exception as e:
    print(json.dumps([type(e).__name__, str(e)]))
"""


@pytest.mark.parametrize("case", CRASHES)
def test_a_record_that_ended_the_process_is_refused(case):
    name, args, match = CRASHES[case]
    proc = subprocess.run(
        [sys.executable, "-c", RUN],
        input=json.dumps([name, args]),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr[-500:]}"
    kind, message = json.loads(proc.stdout)
    assert kind == "ValueError", message
    with pytest.raises(ValueError, match=match):
        raise ValueError(message)


CIRCLE = [2, 0, 0, 0, 0, 0, 1, 1]
ELLIPSE = [4, 0, 0, 0, 0, 0, 1, 1, 0, 0, 2, 1]


@pytest.mark.parametrize(
    "record, needs",
    [
        ([0, 0, 0, 0], 7),
        ([1, 0, 0, 0, 1, 1, 0], 10),
        (CIRCLE[:7], 8),
        ([5, *CIRCLE[1:], 0], 10),
        (ELLIPSE, 13),
        ([*ELLIPSE, 1, 2, 0, 0], 19),
        ([3, 3], 13),
        (spline()[:-1], 30),
    ],
)
def test_a_record_that_is_too_short_is_refused(record, needs):
    kind, has = record[0], len(record)
    match = rf"^edges\[1\]: the edge record of kind {kind} has {has} numbers, needs at least {needs}$"
    with pytest.raises(ValueError, match=match):
        cad.build_wire([SQUARE[0], record])


@pytest.mark.parametrize(
    "record",
    [
        [0, 0, 0, 0, NAN, 0, 0],
        [0, 0, 0, 0, INF, 0, 0],
        [2, NAN, *CIRCLE[2:]],
        [*CIRCLE[:7], NAN],
        [5, *CIRCLE[1:], 0, INF],
        spline(y=NAN),
        spline(knots=(0, NAN)),
        spline(mults=(4, NAN)),
        spline(mults=(4, 2.0**32 + 4)),
        spline(degree=2.0**32 + 3),
        spline(trim=(1, NAN, 0.5)),
        spline(ends=(NAN, 0, 0, 1, 1, 0)),
        spline(n_poles=NAN),
    ],
)
def test_a_number_that_cannot_be_used_is_refused(record):
    with pytest.raises(ValueError, match=rf"edges\[0\]: the edge record of kind {record[0]}: number \d+ "):
        cad.build_wire([record])


@pytest.mark.parametrize("kind", [NAN, INF, -INF, 2.0**32])
def test_a_kind_that_is_no_small_number_is_refused(kind):
    with pytest.raises(ValueError, match=r"edges\[0\]: .* is no edge kind"):
        cad.build_wire([[kind, 0, 0, 0, 1, 0, 0]])


def test_a_pcurve_trim_that_is_not_finite_is_refused():
    with pytest.raises(ValueError, match=r"bounds\[0\]\[0\]: the edge record of kind 6: number 15 "):
        cad.build_advanced_face_cylindrical(*FRAME, 1.0, [[pcurve(tail=(1, NAN, 1))]])


@pytest.mark.parametrize("build", ["revolution", "extrusion"])
def test_a_generatrix_that_is_too_short_is_refused(build):
    with pytest.raises(ValueError, match="^(generatrix|swept): the edge record of kind 2 has 3 numbers, needs"):
        if build == "revolution":
            cad.build_advanced_face_surface_of_revolution(*FRAME[:2], [2, 0, 0], [SQUARE])
        else:
            cad.build_advanced_face_surface_of_linear_extrusion(FRAME[1], [2, 0, 0], [SQUARE])


@pytest.mark.parametrize(
    "record, length",
    [
        (SQUARE[0], 1.0),
        ([1, 1, 0, 0, 0, 1, 0, -1, 0, 0], math.pi),
        (CIRCLE, 2 * math.pi),
        ([2, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0], 2 * math.pi),
        ([5, *CIRCLE[1:], 0, 1], 1.0),
        ([5, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 2], 2.0),
        ([*ELLIPSE[:-2], 1, 1, 0], 2 * math.pi),
        ([*ELLIPSE[:-2], 1, 1, 1, 1, 0, 0, 0, 1, 0], math.pi / 2),
        ([*ELLIPSE[:-2], 1, 1, 0, *[NAN] * 6], 2 * math.pi),  # not trimmed: the points are not read
        (spline(y=1), None),
        (spline(trim=(1, 0, 1), ends=(NAN,) * 6), None),  # trimmed by parameters: the points are not read
        (spline(trim=(0, NAN, NAN)), None),  # not trimmed by parameters: they are not read
    ],
)
def test_every_layout_still_builds_also_with_more_numbers_than_it_needs(record, length):
    def edge_length(r):
        return cad.analyze_edge_validity(cad.build_wire([r]))[0]["edges"][0]["length"]

    expected = edge_length(record)
    if length is not None:
        assert expected == pytest.approx(length, rel=1e-6)
    assert edge_length([*record, NAN]) == expected


def test_errors_of_another_kind_are_what_they_were():
    line = [0, 0, 0, 0, 1, 0, 0]
    with pytest.raises(RuntimeError, match="^edge_from_record: unknown edge kind 9$"):
        cad.build_wire([[9]])
    with pytest.raises(RuntimeError, match="^edge_from_record: unknown edge kind 6$"):
        cad.build_wire([pcurve()])
    with pytest.raises(RuntimeError, match="unsupported generatrix kind 1$"):
        cad.build_advanced_face_surface_of_revolution(*FRAME[:2], [1], [SQUARE])
    with pytest.raises(RuntimeError, match="need >= 3 boundary edges"):
        cad.build_filled_face([line, line])
    with pytest.raises(RuntimeError, match="at least 2 poles required"):
        cad.build_wire([spline(n_poles=0)[:13] + [2, 0, 1, 4, 4]])
    with pytest.raises(RuntimeError, match="Knot and Mult array size mismatch"):
        cad.build_bspline_surface_face(*surface_args(u_mults=(4, 4, 4)))


def test_a_surface_with_a_row_that_is_too_short_or_a_value_that_is_not_finite_is_refused():
    def refused(match, **kwargs):
        with pytest.raises(ValueError, match=match):
            cad.build_bspline_surface_face(*surface_args(**kwargs))

    ones = [1.0] * 4
    refused(r"^control_points\[1\] has 3 values, needs 4$", points=[GRID[0], GRID[1][:3], *GRID[2:]])
    refused(r"^weights\[2\] has 1 values, needs 4$", weights=[ones, ones, [1.0], ones])
    refused(r"^control_points\[3\]\[0\] is not finite$", points=[*GRID[:3], [(NAN, 0, 0), *GRID[3][1:]]])
    refused(r"^weights\[0\]\[3\] is not finite$", weights=[[1, 1, 1, INF], ones, ones, ones])
    refused(r"^u_knots\[1\] is not finite$", u_knots=(0, NAN))
    refused(r"^weights\[1\]\[2\] is not finite$", weights=[ones, [1, 1, NAN, 1], ones, ones])
    face = cad.build_bspline_surface_face(*surface_args(weights=[ones] * 4))
    assert cad.area(face) == pytest.approx(9.0)


def test_both_mesh_writers_refuse_an_unknown_format(tmp_path):
    step, out = tmp_path / "in.step", tmp_path / "out.ply"
    cad.write_step([cad.make_box(1, 1, 1)], ["box"], [(0.5, 0.5, 0.5)], str(step))
    with pytest.raises(ValueError, match="stream_step_to_mesh: fmt must be 'obj' or 'stl', got 'ply'"):
        cad.stream_step_to_mesh(str(step), str(out), fmt="ply")
    with pytest.raises(RuntimeError, match="stream_ngeom_to_mesh: fmt must be 'obj' or 'stl', got 'ply'"):
        cad.stream_ngeom_to_mesh([], str(out), fmt="ply")
    assert not out.exists()


@pytest.mark.skipif(not hasattr(cad, "fill_and_recut"), reason="extension built without fill_and_recut")
def test_a_region_is_six_values_or_none():
    body = cad.serialize(cad.make_box(1, 1, 1))
    for n in (3, 7):
        with pytest.raises(ValueError, match=f"region has {n} values, needs 6"):
            cad.fill_and_recut(body, [0.0] * n)
    assert "whole body replaced" in cad.fill_and_recut(body, [])[1]
    assert "region replaced" in cad.fill_and_recut(body, [0, 0, 0, 0.5, 0.5, 0.5])[1]


def _member(**kwargs):
    return {
        "ifc_class": "IfcBeam",
        "guid": "0000000000000000000B01",
        "name": "beam",
        "profile": {"kind": "circle", "radius": 0.1},
        "extrusion": {"origin": (0, 0, 0), "axis": (0, 0, 1), "ref": (1, 0, 0), "direction": (0, 0, 1), "depth": 1.0},
        **kwargs,
    }


def test_a_member_placement_that_is_too_short_is_refused(tmp_path):
    def write(member, name="out.ifc"):
        cad.stream_ngeom_to_ifc([("beam", b"", None, None, None, member)], str(tmp_path / name))
        return tmp_path / name

    with pytest.raises(ValueError, match="placement of member '0000000000000000000B01' has 12 numbers, needs 16"):
        write(_member(placement=IDENTITY[:12]))
    source = write(_member(placement=IDENTITY), "source.ifc")
    blob = next(bytes(b) for b, _ in cad.IfcNgeomStream(str(source)))
    good = {"blob": blob, "placement": IDENTITY}
    with pytest.raises(ValueError, match="placement of opening 1 of member '0000000000000000000B01' has 3 numbers"):
        write(_member(openings=[good, {"blob": blob, "placement": IDENTITY[:3]}]))
    assert "IFCOPENINGELEMENT(" in write(_member(openings=[good])).read_text(encoding="utf-8")


def _open_descriptors(path):
    """The descriptors of this process on `path`, also on one that is deleted; none known without /proc."""
    found = []
    for fd in os.listdir("/proc/self/fd") if os.path.isdir("/proc/self/fd") else []:
        try:
            target = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:  # the one that lists the directory
            continue
        if target.startswith(str(path)):
            found.append(target)
    return found


def _record(**kwargs):
    return ("beam", b"", None, None, None, _member(**kwargs))


MODELS = pytest.mark.parametrize("model", [None, {}], ids=["records", "model"])


@MODELS
@pytest.mark.parametrize("case", ["placement", "opening after 4 MiB", "iterator"])
def test_an_error_while_the_records_are_read_leaves_no_file(tmp_path, model, case):
    source, out = tmp_path / "source.ifc", tmp_path / "out.ifc"
    cad.stream_ngeom_to_ifc([_record()], str(source))
    blob = next(bytes(b) for b, _ in cad.IfcNgeomStream(str(source)))
    error = LookupError("from the iterator")

    def records():
        yield _record(description="x" * (5 << 20) if case == "opening after 4 MiB" else None)
        if case == "placement":
            yield _record(guid="0000000000000000000B02", placement=IDENTITY[:12])
        elif case == "opening after 4 MiB":
            assert out.stat().st_size > 4 << 20
            opening = {"name": "hole", "guid": "0000000000000000000H01", "blob": blob, "placement": IDENTITY[:3]}
            yield _record(guid="0000000000000000000B02", openings=[opening])
        raise error

    with pytest.raises(LookupError if case == "iterator" else ValueError) as caught:
        cad.stream_ngeom_to_ifc(records(), str(out), model=model)
    if case == "iterator":
        assert caught.value is error
    else:
        assert "16" in str(caught.value)
    assert _open_descriptors(out) == []
    assert not out.exists()


@MODELS
@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes here")
def test_an_error_does_not_remove_a_pipe(tmp_path, model):
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    reader = os.open(pipe, os.O_RDONLY | os.O_NONBLOCK)
    try:
        with pytest.raises(ValueError, match="16"):
            cad.stream_ngeom_to_ifc([_record(placement=IDENTITY[:12])], str(pipe), model=model)
    finally:
        os.close(reader)
    assert _open_descriptors(pipe) == []
    assert pipe.is_fifo()


@MODELS
def test_a_file_written_without_an_error_is_kept_and_closed(tmp_path, model):
    out = tmp_path / "out.ifc"
    cad.stream_ngeom_to_ifc([_record()], str(out), model=model)
    assert _open_descriptors(out) == []
    assert out.read_text(encoding="utf-8").endswith("END-ISO-10303-21;\n")
