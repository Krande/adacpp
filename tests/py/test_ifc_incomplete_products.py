"""An IFC product the native reader can't read whole is counted and named, never written in part unsaid.

A representation item, a face, a hole or an opening the reader has no form for used to be left out while
the rest of its product was written, with products_skipped at 0 and nothing on stderr. Now
stream_ifc_to_step and IfcNgeomStream, whose callers have another way to convert a product, leave the
whole product out and count it; stream_ifc_to_glb, whose callers have none, writes what could be read and
lists the product under "incomplete" in its report. Each names it on stderr ([IFC-DROPPED]).
"""

import json
import pathlib
import struct

import numpy as np
import pytest

cad = pytest.importorskip("adacpp.cad")

HEAD = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION((''),'2;1');
FILE_NAME('','',(''),(''),'','','');
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
#1=IFCCARTESIANPOINT((0.,0.,0.));
#2=IFCAXIS2PLACEMENT3D(#1,$,$);
#3=IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-05,#2,$);
#4=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);
#5=IFCUNITASSIGNMENT((#4));
#6=IFCPROJECT('0project00000000000000',$,'p',$,$,$,$,(#3),#5);
#7=IFCLOCALPLACEMENT($,#2);
#8=IFCDIRECTION((0.,0.,1.));
#9=IFCDIRECTION((1.,0.,0.));
"""

# The parts the bodies below are made of. #20 is 1 x 1 x 2, #30 a disk of radius 0.5 swept over 1.
PARTS = """
#10=IFCRECTANGLEPROFILEDEF(.AREA.,$,$,1.,1.);
#11=IFCRECTANGLEPROFILEDEF(.AREA.,$,$,0.5,0.5);
#20=IFCEXTRUDEDAREASOLID(#10,#2,#8,2.);
#21=IFCCARTESIANPOINT((5.,0.,0.));
#22=IFCAXIS2PLACEMENT3D(#21,$,$);
#23=IFCEXTRUDEDAREASOLIDTAPERED(#10,#22,#8,1.,#11);
#26=IFCCARTESIANPOINT((9.,0.,0.));
#27=IFCCARTESIANPOINT((9.,0.,1.));
#28=IFCPOLYLINE((#26,#27));
#30=IFCSWEPTDISKSOLID(#28,0.5,$,$,$);
#40=IFCCARTESIANPOINT((10.,0.,0.));
#41=IFCCARTESIANPOINT((10.,10.,0.));
#42=IFCCARTESIANPOINT((0.,10.,0.));
#43=IFCCARTESIANPOINT((10.,0.,10.));
#44=IFCCARTESIANPOINT((0.,0.,10.));
#45=IFCPOLYLOOP((#1,#40,#41,#42));
#46=IFCPOLYLOOP((#1,#40,#43,#44));
#47=IFCFACEOUTERBOUND(#45,.T.);
#48=IFCFACEOUTERBOUND(#46,.T.);
#49=IFCPLANE(#2);
#50=IFCFACESURFACE((#47),#49,.T.);
#51=IFCDIRECTION((0.,-1.,0.));
#52=IFCAXIS2PLACEMENT3D(#1,#51,#9);
#53=IFCPLANE(#52);
#54=IFCRECTANGULARTRIMMEDSURFACE(#53,0.,10.,0.,10.,.T.,.T.);
#55=IFCFACESURFACE((#48),#54,.T.);
#56=IFCFACESURFACE((#48),#53,.T.);
#57=IFCOPENSHELL((#50,#55));
#58=IFCOPENSHELL((#50,#56));
#59=IFCSHELLBASEDSURFACEMODEL((#57));
#60=IFCSHELLBASEDSURFACEMODEL((#58));
#61=IFCAXIS2PLACEMENT2D(#62,$);
#62=IFCCARTESIANPOINT((0.,0.));
#63=IFCELLIPSE(#61,0.2,0.1);
#64=IFCCARTESIANPOINT((-0.5,-0.5));
#65=IFCCARTESIANPOINT((0.5,-0.5));
#66=IFCCARTESIANPOINT((0.5,0.5));
#67=IFCCARTESIANPOINT((-0.5,0.5));
#68=IFCPOLYLINE((#64,#65,#66,#67,#64));
#69=IFCARBITRARYPROFILEDEFWITHVOIDS(.AREA.,$,#68,(#63));
#70=IFCEXTRUDEDAREASOLID(#69,#2,#8,2.);
#71=IFCCARTESIANPOINTLIST3D(((0.,0.,0.),(10.,0.,0.),(10.,10.,0.),(0.,10.,0.),(1.,1.,0.),(2.,1.,0.),(2.,2.,0.)));
#72=IFCINDEXEDPOLYGONALFACEWITHVOIDS((1,2,3,4),((5,7,6)));
#73=IFCPOLYGONALFACESET(#71,.F.,(#72),$);
#74=IFCTRIMMEDCURVE(#75,(IFCPARAMETERVALUE(0.)),(IFCPARAMETERVALUE(1.)),.T.,.PARAMETER.);
#75=IFCCIRCLE(#22,1.);
#76=IFCCOMPOSITECURVESEGMENT(.CONTINUOUS.,.T.,#28);
#77=IFCCOMPOSITECURVESEGMENT(.DISCONTINUOUS.,.T.,#74);
#78=IFCCOMPOSITECURVE((#76,#77),.F.);
#79=IFCSWEPTDISKSOLID(#78,0.5,$,$,$);
#80=IFCREPRESENTATIONMAP(#2,#81);
#81=IFCSHAPEREPRESENTATION(#3,'Body','SweptSolid',(#20));
#82=IFCCARTESIANTRANSFORMATIONOPERATOR3D($,$,#1,$,$);
#83=IFCCARTESIANTRANSFORMATIONOPERATOR3D($,$,#26,$,$);
#84=IFCMAPPEDITEM(#80,#82);
#85=IFCMAPPEDITEM(#80,#83);
#90=IFCREPRESENTATIONMAP(#2,#91);
#91=IFCSHAPEREPRESENTATION(#3,'Body','AdvancedSweptSolid',(#20,#23));
#92=IFCMAPPEDITEM(#90,#82);
"""
WHOLE, PART = "0whole0000000000000000", "0part00000000000000000"


def product(first_id, guid, name, items, cls="IFCMEMBER"):
    refs = ",".join(f"#{i}" for i in items)
    return (
        f"#{first_id}=IFCSHAPEREPRESENTATION(#3,'Body','',({refs}));\n"
        f"#{first_id + 1}=IFCPRODUCTDEFINITIONSHAPE($,$,(#{first_id}));\n"
        f"#{first_id + 2}={cls}('{guid}',$,'{name}',$,$,#7,#{first_id + 1},$,$);\n"
    )


def write_ifc(path, items, extra=""):
    """Two members: 'whole', the extrusion alone, and 'part', made of `items`."""
    data = HEAD + PARTS + product(100, WHOLE, "whole", [20]) + product(200, PART, "part", items) + extra
    path.write_text(data + "ENDSEC;\nEND-ISO-10303-21;\n")
    return str(path)


def triangles(path):
    """Every triangle of a GLB written without meshopt, (n, 3, 3)."""
    b = pathlib.Path(path).read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    j, data = json.loads(b[20 : 20 + n]), b[28 + n :]

    def read(i, dtype):
        a = j["accessors"][i]
        view = j["bufferViews"][a["bufferView"]]
        count = a["count"] * {"SCALAR": 1, "VEC3": 3}[a["type"]]
        return np.frombuffer(data, dtype, count, view.get("byteOffset", 0) + a.get("byteOffset", 0))

    index = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32}
    out = [np.zeros((0, 3, 3))]
    for p in (p for m in j["meshes"] for p in m["primitives"]):
        corners = read(p["indices"], index[j["accessors"][p["indices"]]["componentType"]])
        out.append(read(p["attributes"]["POSITION"], np.float32).reshape(-1, 3)[corners].reshape(-1, 3, 3))
    return np.concatenate(out)


def area(tris):
    return 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1).sum()


def to_glb(ifc, tmp_path, capfd, threads):
    capfd.readouterr()
    out = tmp_path / f"t{threads}.glb"
    n = cad.stream_ifc_to_glb(ifc, str(out), meshopt=False, num_threads=threads)
    rep = cad.last_stream_ifc_to_glb_report()
    assert n == rep["written"] and rep["total"] == rep["written"] + rep["curve_only"] + len(rep["dropped"])
    return triangles(out), rep, capfd.readouterr().err


def to_step(ifc, tmp_path, capfd):
    capfd.readouterr()
    out = tmp_path / "out.stp"
    stats = cad.stream_ifc_to_step(ifc, str(out))
    return stats, out.read_text(), capfd.readouterr().err


def dropped_line(err):
    return [ln for ln in err.splitlines() if "[IFC-DROPPED]" in ln]


BOX_AREA = 2 * 1.0 + 4 * 2.0  # of #20
# items of 'part', what the message says was lost, area of 'part' in the GLB (None: the disk's, faceted)
LOSSES = {
    "unread item last": ([20, 23], "IFCEXTRUDEDAREASOLIDTAPERED (#23)", BOX_AREA),
    "unread item first": ([23, 20], "IFCEXTRUDEDAREASOLIDTAPERED (#23)", BOX_AREA),
    "unread item in a mapped item": ([92], "IFCEXTRUDEDAREASOLIDTAPERED (#23)", BOX_AREA),
    "missing item": ([20, 999], "a missing entity (#999)", BOX_AREA),
    "disk then extrusion": ([30, 20], "several solids", None),
    "extrusion then disk": ([20, 30], "several solids", None),
    "disk then shell": ([30, 60], "several solids", None),
    "shell then disk": ([60, 30], "several solids", None),
    "face on an unread surface": ([59], "unreadable IFCRECTANGULARTRIMMEDSURFACE (#55)", 100.0),
    "hole of an unread curve": ([70], "unreadable IFCELLIPSE (#63)", BOX_AREA),
    "holes of an indexed face": ([73], "the holes of a polygonal face (#72)", 100.0),
    "end of a swept path": ([79], "unreadable IFCTRIMMEDCURVE (#74)", None),
}


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("items, reason, part_area", LOSSES.values(), ids=LOSSES)
def test_glb_has_what_could_be_read_and_names_the_product(items, reason, part_area, threads, tmp_path, capfd):
    tris, rep, err = to_glb(write_ifc(tmp_path / "m.ifc", items), tmp_path, capfd, threads)
    assert rep["written"] == 2 and rep["dropped"] == []
    if part_area is None:  # a disk of radius 0.5 swept over 1, its circle a polygon of 12 or more sides
        assert 0.9 * 1.5 * np.pi < area(tris) - BOX_AREA < 1.5 * np.pi
        assert tris[:, :, 0].max() == pytest.approx(9.5, abs=0.02)
    else:
        assert area(tris) == pytest.approx(BOX_AREA + part_area, rel=1e-5)
    (row,) = rep.get("incomplete", [])
    assert row[:4] == (202, PART, "part", "IFCMEMBER") and reason in row[4]
    (line,) = dropped_line(err)
    assert "1 of 2 products" in line and "#202 IFCMEMBER 'part'" in line and reason in line
    assert "'whole'" not in line


@pytest.mark.parametrize("items, reason, part_area", LOSSES.values(), ids=LOSSES)
def test_step_leaves_the_product_out_and_counts_it(items, reason, part_area, tmp_path, capfd):
    stats, text, err = to_step(write_ifc(tmp_path / "m.ifc", items), tmp_path, capfd)
    assert (stats["products_total"], stats["products_skipped"], stats["solids_out"]) == (2, 1, 1)
    assert "PRODUCT('whole'" in text and "PRODUCT('part'" not in text
    (line,) = dropped_line(err)
    assert "1 of 2 products" in line and "#202 IFCMEMBER 'part'" in line and reason in line


@pytest.mark.parametrize("items, reason, part_area", LOSSES.values(), ids=LOSSES)
def test_ngeom_stream_leaves_the_product_out_and_counts_it(items, reason, part_area, tmp_path, capfd):
    capfd.readouterr()
    stream = cad.IfcNgeomStream(write_ifc(tmp_path / "m.ifc", items))
    assert [meta.guid for _, meta in stream] == [WHOLE]
    assert stream.products_skipped == 1
    (line,) = dropped_line(capfd.readouterr().err)
    assert "'part'" in line and reason in line


@pytest.mark.parametrize("a, b", [([20, 30], [30, 20]), ([60, 30], [30, 60]), ([20, 23], [23, 20])])
def test_the_order_of_the_items_does_not_matter(a, b, tmp_path, capfd):
    results = []
    for items in (a, b):
        ifc = write_ifc(tmp_path / "m.ifc", items)
        tris, rep, glb_err = to_glb(ifc, tmp_path, capfd, 1)
        stats, text, step_err = to_step(ifc, tmp_path, capfd)
        results.append((tris.tolist(), rep, glb_err, stats, text, step_err))
    assert results[0] == results[1]


# Bodies that are read whole: two shells' worth of faces, one solid placed twice, a point beside a solid.
COMPLETE = {
    "extrusion": ([20], BOX_AREA),
    "shell": ([60], 200.0),
    "one solid placed twice": ([84, 85], 2 * BOX_AREA),
    "point beside a solid": ([20, 1], BOX_AREA),
}


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("items, part_area", COMPLETE.values(), ids=COMPLETE)
def test_a_complete_product_is_not_counted(items, part_area, threads, tmp_path, capfd):
    ifc = write_ifc(tmp_path / "m.ifc", items)
    tris, rep, err = to_glb(ifc, tmp_path, capfd, threads)
    assert rep["written"] == 2 and rep["dropped"] == [] and rep.get("incomplete", []) == []
    assert area(tris) == pytest.approx(BOX_AREA + part_area, rel=1e-5)
    assert dropped_line(err) == []
    stats, _, err = to_step(ifc, tmp_path, capfd)
    assert stats["products_skipped"] == 0 and dropped_line(err) == []
    surfaces = int(items == [60])  # an open shell is a surface, not a solid
    assert (stats["solids_out"], stats["surfaces_out"]) == (2 - surfaces, surfaces)
    stream = cad.IfcNgeomStream(ifc)
    assert len(list(stream)) == 2 and stream.products_skipped == 0


def test_a_product_without_a_representation_is_empty_on_purpose(tmp_path, capfd):
    group = "#300=IFCELEMENTASSEMBLY('0group0000000000000000',$,'group',$,$,#7,$,$,$,$);\n"
    stream = cad.IfcNgeomStream(write_ifc(tmp_path / "m.ifc", [20], group))
    assert len(list(stream)) == 2
    assert stream.products_total == 3 and stream.products_skipped == 0
    assert dropped_line(capfd.readouterr().err) == []


def test_a_curve_beside_a_shell_does_not_hide_the_shell(tmp_path, capfd):
    """The shell was missing from the GLB, and the product counted as a curve. A GLB has no curves."""
    ifc = write_ifc(tmp_path / "m.ifc", [28, 60])
    tris, rep, _ = to_glb(ifc, tmp_path, capfd, 1)
    assert rep["written"] == 2 and rep["curve_only"] == 0 and rep.get("incomplete", []) == []
    assert area(tris) == pytest.approx(BOX_AREA + 200.0, rel=1e-5)
    stats, _, err = to_step(ifc, tmp_path, capfd)
    assert stats["products_skipped"] == 1 and "a curve beside the solid" in err


def test_a_solid_lost_beside_a_curve_is_not_a_curve_only_product(tmp_path, capfd):
    _, rep, err = to_glb(write_ifc(tmp_path / "m.ifc", [28, 23]), tmp_path, capfd, 1)
    assert rep["written"] == 1 and rep["curve_only"] == 0
    assert [d["guid"] for d in rep["dropped"]] == [PART]
    (line,) = dropped_line(err)
    assert "IFCEXTRUDEDAREASOLIDTAPERED" in line


def opening(items):
    refs = product(300, "0opening00000000000000", "opening", items, "IFCOPENINGELEMENT")
    return refs + "#310=IFCRELVOIDSELEMENT('0voids0000000000000000',$,$,$,#202,#302);\n"


CUTTERS = """
#320=IFCEXTRUDEDAREASOLID(#11,#2,#8,2.);
"""


@pytest.mark.parametrize(
    "items, reason",
    [([60], "an opening made of faces (#302)"), ([23], "unreadable IFCEXTRUDEDAREASOLIDTAPERED (#23)")],
    ids=["faces", "unread solid"],
)
def test_an_opening_that_is_not_cut_is_counted(items, reason, tmp_path, capfd):
    ifc = write_ifc(tmp_path / "m.ifc", [20], opening(items))
    tris, rep, err = to_glb(ifc, tmp_path, capfd, 1)
    assert rep["written"] == 2 and area(tris) == pytest.approx(2 * BOX_AREA, rel=1e-5)
    (row,) = rep.get("incomplete", [])
    assert row[1] == PART and reason in row[4] and reason in err
    stats, _, err = to_step(ifc, tmp_path, capfd)
    assert stats["products_skipped"] == 1 and reason in err


def test_an_opening_of_two_solids_is_counted_and_one_of_a_single_solid_is_not(tmp_path, capfd):
    one = write_ifc(tmp_path / "one.ifc", [20], CUTTERS + opening([320]))
    stats, _, err = to_step(one, tmp_path, capfd)
    assert stats["products_skipped"] == 0 and dropped_line(err) == []
    two = write_ifc(tmp_path / "two.ifc", [20], CUTTERS + opening([320, 30]))
    stats, _, err = to_step(two, tmp_path, capfd)
    assert stats["products_skipped"] == 1 and "all but the first item of an opening (#302)" in err


@pytest.mark.parametrize("threads", [1, 2])
def test_an_opening_that_is_cut_is_not_counted(threads, tmp_path, capfd):
    """A hole of 0.5 x 0.5 through the whole 1 x 1 x 2 box: two caps less 0.25, four walls of 0.5 x 2 more."""
    ifc = write_ifc(tmp_path / "m.ifc", [20], CUTTERS + opening([320]))
    tris, rep, err = to_glb(ifc, tmp_path, capfd, threads)
    assert rep["written"] == 2 and rep["dropped"] == [] and rep.get("incomplete", []) == []
    assert area(tris) == pytest.approx(BOX_AREA + BOX_AREA - 2 * 0.25 + 4 * 0.5 * 2.0, rel=1e-5)
    assert dropped_line(err) == []


def test_a_face_lost_from_a_body_read_in_slices(tmp_path, capfd):
    """Over 2048 faces, a body is read in face slices by every thread: same count and message."""
    n = 2200
    rows = [f"#{1000 + 2 * k}=IFCCARTESIANPOINT(({k}.,0.,0.));\n" for k in range(n + 1)]
    rows += [f"#{1001 + 2 * k}=IFCCARTESIANPOINT(({k}.,1.,0.));\n" for k in range(n + 1)]
    for k in range(n):
        a = 1000 + 2 * k
        rows.append(f"#{10000 + 3 * k}=IFCPOLYLOOP((#{a},#{a + 2},#{a + 3},#{a + 1}));\n")
        rows.append(f"#{10001 + 3 * k}=IFCFACEOUTERBOUND(#{10000 + 3 * k},.T.);\n")
        rows.append(f"#{10002 + 3 * k}=IFCFACE((#{10001 + 3 * k}));\n")
    faces = [f"#{10002 + 3 * k}" for k in range(n)]
    faces[n // 2] = "#55"
    rows.append(f"#20000=IFCOPENSHELL(({','.join(faces)}));\n#20001=IFCSHELLBASEDSURFACEMODEL((#20000));\n")
    ifc = write_ifc(tmp_path / "m.ifc", [20001], "".join(rows))
    reports = []
    for threads in (1, 2):
        tris, rep, err = to_glb(ifc, tmp_path, capfd, threads)
        assert area(tris) == pytest.approx(BOX_AREA + n - 1, rel=1e-5)
        reports.append((rep, dropped_line(err)))
    assert reports[0] == reports[1]
    (row,) = reports[0][0].get("incomplete", [])
    assert row[1] == PART and "IFCRECTANGULARTRIMMEDSURFACE (#55)" in row[4]
