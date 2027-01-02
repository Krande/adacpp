"""stream_ifc_to_glb accounts for every product: one whose body tessellates to nothing is named in
last_stream_ifc_to_glb_report() (and on stderr), never dropped silently.

A product used to vanish from the GLB when its boolean came back empty (a Manifold failure, a cutter
that swallows the host), and the only trace was a written-count one lower than the file's -- which no
caller could tell from a filter or a curve-only axis. The report splits the count: written,
curve_only (left out by design) and dropped ([{id, guid, name, type}]).
"""

import re

import pytest

import adacpp.cad

PLATE = "1cQMCXLayHxgKdv5utukF4"  # my_test.ifc: one IFCPLATE + six IFCBEAMs


@pytest.fixture
def ifc_file(files_dir):
    return str(files_dir / "my_test.ifc")


@pytest.fixture
def ifc_plate_cut_to_nothing(files_dir, tmp_path):
    """my_test.ifc with the plate's body replaced by (its extrusion - itself): an empty solid."""
    txt = (files_dir / "my_test.ifc").read_text()
    m = re.search(r"^#95=(IFCEXTRUDEDAREASOLID\(.*\));\s*$", txt, re.MULTILINE)
    assert m, "fixture changed: the plate body is no longer #95"
    txt = txt.replace(m.group(0), f"#95=IFCBOOLEANRESULT(.DIFFERENCE.,#990,#990);\n#990={m.group(1)};")
    p = tmp_path / "plate_cut_to_nothing.ifc"
    p.write_text(txt)
    return str(p)


def test_full_conversion_reports_every_product_written(ifc_file, tmp_path):
    n = adacpp.cad.stream_ifc_to_glb(ifc_file, str(tmp_path / "all.glb"))
    rep = adacpp.cad.last_stream_ifc_to_glb_report()
    assert n == 7
    assert rep == {"total": 7, "written": 7, "curve_only": 0, "dropped": [], "incomplete": [], "shell_notes": {}}


def test_a_body_that_tessellates_to_nothing_is_reported(ifc_plate_cut_to_nothing, tmp_path, capfd):
    n = adacpp.cad.stream_ifc_to_glb(ifc_plate_cut_to_nothing, str(tmp_path / "cut.glb"))
    rep = adacpp.cad.last_stream_ifc_to_glb_report()
    assert n == 6
    assert rep["total"] == 7 and rep["written"] == 6
    assert rep["total"] == rep["written"] + rep["curve_only"] + len(rep["dropped"])
    (d,) = rep["dropped"]
    assert d["guid"] == PLATE and d["name"] == "pl1" and d["type"].upper() == "IFCPLATE"
    assert "[IFC-DROPPED]" in capfd.readouterr().err


def test_report_follows_the_subset_filter(ifc_plate_cut_to_nothing, tmp_path):
    adacpp.cad.stream_ifc_to_glb(
        ifc_plate_cut_to_nothing, str(tmp_path / "beams.glb"), include_guids=["1cPZ5wLayHxeFFv5utukF4"]
    )
    rep = adacpp.cad.last_stream_ifc_to_glb_report()
    assert rep["total"] == 1 and rep["written"] == 1 and rep["dropped"] == []


def test_a_failed_run_leaves_no_stale_report(ifc_plate_cut_to_nothing, tmp_path):
    adacpp.cad.stream_ifc_to_glb(ifc_plate_cut_to_nothing, str(tmp_path / "cut.glb"))
    assert adacpp.cad.last_stream_ifc_to_glb_report()["dropped"]
    with pytest.raises(RuntimeError, match="include_guids"):
        adacpp.cad.stream_ifc_to_glb(
            ifc_plate_cut_to_nothing, str(tmp_path / "x.glb"), include_guids=["NOTAREALGUID0000000000"]
        )
    assert adacpp.cad.last_stream_ifc_to_glb_report()["dropped"] == []
