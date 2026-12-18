"""The file converters raise RuntimeError with the reason; they used to return -1 and say nothing.

Callers that checked ``n < 0`` now see an exception instead, so a failed conversion can no longer be
mistaken for a count.
"""

from __future__ import annotations

import pathlib

import pytest

from adacpp import cad

STEP = pathlib.Path(__file__).parent.parent.parent / "files" / "flat_plate_abaqus_10x10_m_wColors.stp"
IFC = pathlib.Path(__file__).parent.parent.parent / "files" / "my_test.ifc"


def test_missing_input_raises_with_the_path(tmp_path):
    missing = str(tmp_path / "nope.stp")
    for verb, args in [
        (cad.stream_step_to_glb, (missing, str(tmp_path / "o.glb"))),
        (cad.stream_step_to_glb_st, (missing, str(tmp_path / "o.glb"))),
        (cad.stream_step_to_mesh, (missing, str(tmp_path / "o.stl"), "stl")),
        (cad.stream_ifc_to_glb, (missing, str(tmp_path / "o.glb"))),
        (cad.scan_ifc_members_to_jsonl, (missing, str(tmp_path / "o.jsonl"))),
    ]:
        with pytest.raises(RuntimeError, match="cannot read the input file") as e:
            verb(*args)
        assert "nope.stp" in str(e.value)


def test_unwritable_output_raises(tmp_path):
    out = str(tmp_path / "no" / "dir" / "o.glb")
    with pytest.raises(RuntimeError, match="directory does not exist"):
        cad.stream_step_to_glb(str(STEP), out)
    with pytest.raises(RuntimeError, match="directory does not exist"):
        cad.stream_step_to_glb_st(str(STEP), out)


def test_unknown_pipeline_raises_naming_it(tmp_path):
    with pytest.raises(RuntimeError, match="unknown tessellation track 'bogus'"):
        cad.stream_step_to_glb(str(STEP), str(tmp_path / "o.glb"), pipeline="bogus")
    with pytest.raises(RuntimeError, match="unknown tessellation track 'bogus'"):
        cad.stream_ifc_to_glb(str(IFC), str(tmp_path / "o.glb"), pipeline="bogus")


def test_a_good_conversion_still_returns_a_count(tmp_path):
    assert cad.stream_step_to_glb(str(STEP), str(tmp_path / "o.glb")) > 0
    assert cad.stream_step_to_mesh(str(STEP), str(tmp_path / "o.stl"), "stl") > 0
