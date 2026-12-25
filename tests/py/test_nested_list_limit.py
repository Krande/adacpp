"""A STEP or IFC record whose lists nest too deeply fails the conversion with an error, not the process.

The Part-21 parser reads a list by calling itself, once per level. Without a limit, 400,000 '(' in one
record overflow the stack, and an error in a worker thread of the streaming converters would end the
process just the same unless it is carried to the caller. The record that nests is a point, which
only the workers read. Everything over the limit runs in a subprocess: a crash fails its test alone.
"""

import importlib.util
import json
import os
import pathlib
import re
import subprocess
import sys

import pytest

import adacpp.cad

_GEN = pathlib.Path(__file__).parents[1] / "fixtures" / "gen_faceted_fixtures.py"
_spec = importlib.util.spec_from_file_location("gen_faceted_fixtures", _GEN)
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

LIMIT = 64  # kMaxListDepth in step_part21.h; a record's own argument list is level 1
FAR_OVER = 400_000
OPEN = {"list": "(", "typed": "A("}

# (source format, converter, output suffix, thread counts it takes)
CONVERTERS = [
    ("stp", "stream_step_to_glb", "glb", (1, 2)),
    ("stp", "stream_step_to_step", "stp", (1, 2)),
    ("stp", "stream_step_to_ifc", "ifc", (1, 2)),
    ("stp", "stream_step_to_mesh", "stl", (1, 2)),
    ("ifc", "stream_ifc_to_glb", "glb", (1, 2)),
    ("ifc", "stream_ifc_to_step", "stp", (None,)),
]
CASES = [
    pytest.param(src, verb, out, threads, id=f"{verb}-{threads or 'serial'}")
    for src, verb, out, counts in CONVERTERS
    for threads in counts
]

RUN = """
import json, sys
import adacpp.cad
verb, bad, good, out, kw = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], json.loads(sys.argv[5])
convert = getattr(adacpp.cad, verb)
try:
    convert(bad, out, **kw)
except RuntimeError as e:
    print("ERROR", e)
else:
    print("NO ERROR")
convert(good, out + ".good", **kw)
print("NEXT FILE CONVERTED")
"""


def kwargs(verb, threads):
    kw = {} if threads is None else {"num_threads": threads}
    return {**kw, "fmt": "stl"} if verb == "stream_step_to_mesh" else kw


def write_model(path, nu=8, nv=6):
    (gen.write_step if path.suffix == ".stp" else gen.write_ifc)(path, nu=nu, nv=nv, nboxes=6)
    return path


def nest_in_last_point(src, dst, levels, kind):
    """Copy `src` with one more argument on its last point: `levels` lists inside each other."""
    text = src.read_text()
    point = list(re.finditer(r"^#(\d+)=(?:IFC)?CARTESIAN_?POINT\(.*(?=\);$)", text, re.MULTILINE))[-1]
    nested = OPEN[kind] * levels + "1" + ")" * levels
    dst.write_text(f"{text[:point.end()]},{nested}{text[point.end():]}")
    return int(point[1])


def assert_refused(verb, bad, good, record, threads, tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    out = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, "-c", RUN, verb, str(bad), str(good), str(out), json.dumps(kwargs(verb, threads))],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env={**os.environ, "TMPDIR": str(scratch)},
    )
    assert proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr[-500:]}"
    error, following = proc.stdout.splitlines()
    assert error.startswith("ERROR") and f"#{record} " in error and f" {LIMIT} " in error
    assert following == "NEXT FILE CONVERTED"
    assert not out.exists(), "a failed conversion leaves no output"
    assert not list(scratch.iterdir()), "a failed conversion leaves no temporary files"


@pytest.mark.parametrize("kind", OPEN)
@pytest.mark.parametrize("src, verb, out, threads", CASES)
def test_just_under_the_limit_reads_the_same_model(tmp_path, src, verb, out, threads, kind):
    plain = write_model(tmp_path / f"plain.{src}")
    nested = tmp_path / f"nested.{src}"
    nest_in_last_point(plain, nested, LIMIT - 1, kind)
    convert, kw = getattr(adacpp.cad, verb), kwargs(verb, threads)
    expected, got = tmp_path / f"plain_out.{out}", tmp_path / f"nested_out.{out}"
    assert convert(str(nested), str(got), **kw) == convert(str(plain), str(expected), **kw)
    if threads != 2:  # with more threads the order of the solids is not fixed
        assert got.read_bytes() == expected.read_bytes()


@pytest.mark.parametrize("kind", OPEN)
@pytest.mark.parametrize("src, verb, out, threads", CASES)
def test_far_over_the_limit_is_an_error(tmp_path, src, verb, out, threads, kind):
    good = write_model(tmp_path / f"good.{src}")
    bad = tmp_path / f"bad.{src}"
    record = nest_in_last_point(good, bad, FAR_OVER, kind)
    assert_refused(verb, bad, good, record, threads, tmp_path)


@pytest.mark.parametrize("src, verb", [("stp", "stream_step_to_glb"), ("ifc", "stream_ifc_to_glb")])
def test_one_level_over_the_limit_is_an_error(tmp_path, src, verb):
    good = write_model(tmp_path / f"good.{src}")
    bad = tmp_path / f"bad.{src}"
    record = nest_in_last_point(good, bad, LIMIT, "list")
    assert_refused(verb, bad, good, record, 1, tmp_path)


@pytest.mark.parametrize("src, verb", [("stp", "stream_step_to_glb"), ("ifc", "stream_ifc_to_glb")])
def test_a_solid_split_over_the_threads_fails_too(tmp_path, src, verb):
    # one solid of 2560 faces and no other: resolved by face slices, on a pool of its own
    (gen.write_step if src == "stp" else gen.write_ifc)(tmp_path / f"good.{src}", nu=64, nv=40, nboxes=1)
    good, bad = tmp_path / f"good.{src}", tmp_path / f"bad.{src}"
    text = good.read_text()
    first = re.search(
        r"^#(\d+)=(?:IFC)?CARTESIAN_?POINT\((?=.*\n#\d+=(?:IFC)?CARTESIAN_?POINT).*(?=\);$)", text, re.MULTILINE
    )
    bad.write_text(f"{text[:first.end()]},{'(' * FAR_OVER}1{')' * FAR_OVER}{text[first.end():]}")
    assert_refused(verb, bad, good, int(first[1]), 2, tmp_path)
