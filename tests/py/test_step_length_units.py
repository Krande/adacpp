"""Native STEP -> GLB / STL honour the file's length unit, whatever form it is declared in.

The three ``step_units_*`` fixtures are the same model (box, extruded profile, placed instances)
written in metres, SI millimetres and inches (``CONVERSION_BASED_UNIT('INCH')`` = 25.4 x SI mm), so
their outputs must have the same bounding box in metres. ``plate_3_curved.stp`` declares a
``CONVERSION_BASED_UNIT('MILLIMETRE')`` whose base SI unit lists ``NAMED_UNIT`` first; it must come
out exactly as the same file rewritten with a plain SI millimetre unit.

Before the fix the inch file was scaled by the base unit's 0.001 (not 0.0254) and the
conversion-based millimetre file was not scaled at all.
"""

import json
import pathlib
import struct

import pytest

cad = pytest.importorskip("adacpp.cad")

ROOT = pathlib.Path(__file__).resolve().parents[2]
UNITS = ROOT / "files" / "step_files" / "length_units"
REL = 1e-9


def _glb_bbox(path):
    data = pathlib.Path(path).read_bytes()
    (jlen,) = struct.unpack_from("<I", data, 12)
    j = json.loads(data[20 : 20 + jlen])
    lo = [float("inf")] * 3
    hi = [float("-inf")] * 3
    for m in j["meshes"]:
        for p in m["primitives"]:
            acc = j["accessors"][p["attributes"]["POSITION"]]
            lo = [min(a, b) for a, b in zip(lo, acc["min"])]
            hi = [max(a, b) for a, b in zip(hi, acc["max"])]
    return lo, hi


def _stl_bbox(path):
    data = pathlib.Path(path).read_bytes()
    (n,) = struct.unpack_from("<I", data, 80)
    lo = [float("inf")] * 3
    hi = [float("-inf")] * 3
    for t in range(n):
        off = 84 + 50 * t + 12  # skip the facet normal
        for v in range(3):
            p = struct.unpack_from("<3f", data, off + 12 * v)
            lo = [min(a, b) for a, b in zip(lo, p)]
            hi = [max(a, b) for a, b in zip(hi, p)]
    return lo, hi


def _glb(src, tmp_path):
    out = tmp_path / (pathlib.Path(src).stem + ".glb")
    # No meshopt: the accessors then hold the exact float positions (min/max in metres).
    assert cad.stream_step_to_glb(str(src), str(out), meshopt=False) > 0
    return _glb_bbox(out)


def _stl(src, tmp_path):
    out = tmp_path / (pathlib.Path(src).stem + ".stl")
    assert cad.stream_step_to_mesh(str(src), str(out), "stl") > 0
    return _stl_bbox(out)


def _assert_bbox_equal(a, b, rel=REL):
    for x, y in zip(a[0] + a[1], b[0] + b[1]):
        assert x == pytest.approx(y, rel=rel, abs=1e-12), (a, b)


@pytest.mark.parametrize("convert", [_glb, _stl], ids=["glb", "stl"])
@pytest.mark.parametrize("unit", ["mm", "inch"])
def test_length_unit_bbox_matches_metres(unit, convert, tmp_path):
    ref = convert(UNITS / "step_units_m.stp", tmp_path / "m")
    got = convert(UNITS / f"step_units_{unit}.stp", tmp_path / unit)
    # The fixtures' coordinates are decimal-rounded in each unit and the GLB/STL store float32,
    # so compare to float32 precision rather than 1e-9.
    _assert_bbox_equal(got, ref, rel=1e-6)


@pytest.mark.parametrize("convert", [_glb, _stl], ids=["glb", "stl"])
def test_conversion_based_millimetre_matches_si_millimetre(convert, tmp_path):
    src = UNITS / "plate_3_curved.stp"
    text = src.read_text()
    cbu = "#18= (CONVERSION_BASED_UNIT('MILLIMETRE',#28)LENGTH_UNIT()NAMED_UNIT(#31));"
    assert cbu in text
    si = tmp_path / "plate_3_curved_si_mm.stp"
    si.write_text(text.replace(cbu, "#18= (LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));"))
    got = convert(src, tmp_path / "cbu")
    ref = convert(si, tmp_path / "si")
    _assert_bbox_equal(got, ref)
    # and it is in metres: the plate's coordinates are tens of millimetres, so a few centimetres
    # across — unscaled it would read as tens of metres
    assert max(h - lo for lo, h in zip(*got)) < 1.0


@pytest.fixture(autouse=True)
def _mk_subdirs(tmp_path):
    for d in ("m", "mm", "inch", "cbu", "si"):
        (tmp_path / d).mkdir()
