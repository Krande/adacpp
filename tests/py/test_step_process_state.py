"""What a STEP call gives doesn't depend on the calls before it in the process.

OCCT keeps the unit it reads in, and its other STEP parameters, in one table for the process. It enters the defaults when
the first STEP reader or writer is made, so a call can meet the table empty, with defaults, or as another call left it.
Every order therefore runs in a process of its own: in one process with other tests the first call has long been made.
"""

import ctypes
import json
import os
import subprocess
import sys

import pytest

from adacpp import cad

# A box of 10 x 2 x 1 in the unit of the file, and that unit in millimetres.
UNITS = {"mm": 1.0, "m": 1000.0, "inch": 25.4}
BOX = (10.0, 2.0, 1.0)

COMMON = """
import json, pathlib, re, sys
from adacpp import cad, cadit
tmp = pathlib.Path(sys.argv[1])
files = {u: (tmp / f"{u}.step").read_bytes() for u in ("mm", "m", "inch")}
out = tmp / "out"
out.mkdir()
box, colour = cad.make_box(10, 2, 1), (1.0, 0.0, 0.0)

def size(shape):
    b = cad.bbox(shape)
    return [b[i + 3] - b[i] for i in range(3)]

def answer(value):  # in a file: OCCT prints to stdout as well
    (tmp / "answer.json").write_text(json.dumps(value))

def fails(call, *args):
    try:
        call(*args)
    except RuntimeError:
        return
    raise AssertionError("a damaged file was read")

def solids(name):
    cad.write_step_solids([box], ["a"], str(out / name), file_name="a", assembly_name="top")
    text = re.sub(r"\\d{4}-\\d\\d-\\d\\dT\\d\\d:\\d\\d:\\d\\d", "", (out / name).read_text())
    return re.sub(r"(NEXT_ASSEMBLY_USAGE_OCCURRENCE\\()'\\d+'", r"\\1''", text)  # counted through the process
"""

FIRST = {
    "nothing": "",
    "shapes in M": "cad.read_step_shapes(files['mm'], 'M')",
    "shapes in MM": "cad.read_step_shapes(files['m'], 'MM')",
    "shapes in INCH": "cad.read_step_shapes(files['mm'], 'INCH')",
    "bytes to glb": "cad.step_bytes_to_glb_bytes(files['mm'])",
    "bytes": "cad.read_step_bytes(files['m'])",
    "damaged shapes": "fails(cad.read_step_shapes, b'no STEP file', 'M')",
    "damaged bytes to glb": "fails(cad.step_bytes_to_glb_bytes, b'no STEP file')",
    "damaged bytes": "fails(cad.read_step_bytes, b'no STEP file')",
    "file to glb": "cadit.conversion.stp_to_glb(str(tmp / 'm.step'), str(out / 'a.glb'))",
    "write in m": "cad.write_step([box], ['a'], [colour], str(out / 'a.step'), unit='m')",
    "write in inch": "cad.write_step([box], ['a'], [colour], str(out / 'a.step'), unit='inch')",
    "write that fails": "fails(cad.write_step, [box], ['a'], [colour], str(out), 'm')",
    "write solids": "solids('a.step')",
}

SIZES = """
got = {u: size(cad.read_step_bytes(data)) for u, data in files.items()}
shapes = {f"{u} as {to}": cad.read_step_shapes(data, to)[0] for u, data in files.items() for to in ("M", "MM")}
got |= {name: size(s.shape) for name, s in shapes.items()}
got["made by"] = {name: s.made_by for name, s in shapes.items()}
cadit.write_box_to_step(str(out / "box.step"), (0, 0, 0), (10, 2, 1))
got["written box"] = size(cad.read_step_bytes((out / "box.step").read_bytes()))
answer(got)
"""


def run(tmp_path, code, reader=None):
    """What `code` answers, in a new process; `reader`: the one read_step_shapes is asked to use."""
    env = {k: v for k, v in os.environ.items() if k != "ADACPP_STEP_SHAPES"}
    if reader:
        env["ADACPP_STEP_SHAPES"] = reader
    done = subprocess.run(
        [sys.executable, "-c", COMMON + code, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env=env,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads((tmp_path / "answer.json").read_text())


@pytest.fixture
def files(tmp_path):
    for unit in UNITS:
        cad.write_step([cad.make_box(*BOX)], ["a"], [(1.0, 0.0, 0.0)], str(tmp_path / f"{unit}.step"), unit=unit)
    return tmp_path


def check_sizes(got):
    for unit, mm in UNITS.items():
        assert got[unit] == pytest.approx([mm * x for x in BOX], rel=1e-6), unit
        assert got[f"{unit} as MM"] == pytest.approx([mm * x for x in BOX], rel=1e-6), unit
        assert got[f"{unit} as M"] == pytest.approx([mm * x / 1000 for x in BOX], rel=1e-6, abs=1e-6), unit
    assert got["written box"] == pytest.approx(BOX, rel=1e-6)


READERS = [None, "native"]


@pytest.mark.parametrize("reader", READERS)
@pytest.mark.parametrize("first", FIRST)
def test_sizes_are_right_after_any_first_call(files, first, reader):
    got = run(files, FIRST[first] + SIZES, reader)
    check_sizes(got)
    assert set(got["made by"].values()) == {reader or "occt"}


@pytest.mark.parametrize("reader", READERS)
def test_sizes_are_right_when_other_code_left_its_unit(files, reader):
    """Code that uses the same OCCT libraries sets the same table."""
    code = """
import ctypes
set_value = ctypes.CDLL("libTKXSBase.so")["_ZN16Interface_Static7SetCValEPKcS1_"]
set_value.restype = ctypes.c_bool
cad.write_step([cad.make_cylinder(1.0, 2.0)], ["a"], [colour], str(out / "round.step"), unit="m")

def glb():
    cadit.conversion.stp_to_glb(str(out / "round.step"), str(out / "round.glb"))
    return (out / "round.glb").read_bytes()

before = glb()
assert set_value(b"xstep.cascade.unit", b"M")
assert glb() == before  # the deflection is a length too
"""
    try:
        ctypes.CDLL("libTKXSBase.so")
    except OSError:
        pytest.skip("OCCT's libraries can't be loaded by name here")
    check_sizes(run(files, code + SIZES, reader))


def test_first_written_solids_are_as_the_later_ones(files):
    first, second = run(files, "answer([solids('a.step'), solids('b.step')])")
    assert "PCURVE" in first
    assert first == second
