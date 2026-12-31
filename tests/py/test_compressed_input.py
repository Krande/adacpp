"""A gzip-compressed STEP or IFC file is read like a plain one, up to a limit, and a cut-off one is an error.

gzip holds up to about 1,000 times its own size. It was inflated without a limit, so a small file could take all memory
there is, and one that ended early or was damaged came out as an empty model.
"""

import gzip
import itertools
import json
import subprocess
import sys

import pytest

from adacpp import cad
from adacpp._ada_cpp_ext_impl import cad as native

STEP = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION((''),'2;1');
FILE_NAME('','',(''),(''),'','','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));
ENDSEC;
DATA;
#1=CARTESIAN_POINT('',(0.,0.,0.));
#2=CARTESIAN_POINT('',(1.,0.,0.));
#3=CARTESIAN_POINT('',(0.,1.,0.));
#4=CARTESIAN_POINT('',(0.,0.,1.));
{faces}
#90=CLOSED_SHELL('',(#13,#23,#33,#43));
#91=MANIFOLD_SOLID_BREP('part',#90);
ENDSEC;
END-ISO-10303-21;
"""
FACE = """#{n}0=POLY_LOOP('',({loop}));
#{n}1=FACE_OUTER_BOUND('',#{n}0,.T.);
#{n}4=DIRECTION('',({normal}));
#{n}5=DIRECTION('',({ref}));
#{n}6=AXIS2_PLACEMENT_3D('',#{at},#{n}4,#{n}5);
#{n}2=PLANE('',#{n}6);
#{n}3=FACE_SURFACE('',(#{n}1),#{n}2,.T.);"""
FACES = [
    ("#1,#3,#2", "0.,0.,-1.", "1.,0.,0.", 1),
    ("#1,#2,#4", "0.,-1.,0.", "1.,0.,0.", 1),
    ("#1,#4,#3", "-1.,0.,0.", "0.,1.,0.", 1),
    ("#2,#3,#4", "1.,1.,1.", "1.,-1.,0.", 2),
]
STEP = STEP.format(
    faces="\n".join(FACE.format(n=k, loop=p, normal=n, ref=r, at=a) for k, (p, n, r, a) in enumerate(FACES, 1))
)
SHAPE = """#97=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT($,.METRE.));
#98=(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.));
#99=(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT());
#100=(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNIT_ASSIGNED_CONTEXT((#97,#98,#99))REPRESENTATION_CONTEXT('',''));
#101=ADVANCED_BREP_SHAPE_REPRESENTATION('',(#91),#100);
#102=APPLICATION_CONTEXT('');
#103=PRODUCT_CONTEXT('',#102,'');
#104=PRODUCT('part','part','',(#103));
#105=PRODUCT_DEFINITION_FORMATION('','',#104);
#106=PRODUCT_DEFINITION_CONTEXT('',#102,'');
#107=PRODUCT_DEFINITION('','',#105,#106);
#108=PRODUCT_DEFINITION_SHAPE('','',#107);
#109=SHAPE_DEFINITION_REPRESENTATION(#108,#101);
"""
IFC = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION((''),'2;1');
FILE_NAME('','',(''),(''),'','','');
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
#1=IFCCARTESIANPOINT((0.,0.,0.));
#2=IFCAXIS2PLACEMENT3D(#1,$,$);
#3=IFCDIRECTION((0.,0.,1.));
#4=IFCRECTANGLEPROFILEDEF(.AREA.,$,$,1.,2.);
#5=IFCEXTRUDEDAREASOLID(#4,#2,#3,3.);
#6=IFCSHAPEREPRESENTATION($,'Body','SweptSolid',(#5));
#7=IFCPRODUCTDEFINITIONSHAPE($,$,(#6));
#8=IFCLOCALPLACEMENT($,#2);
#9=IFCBUILDINGELEMENTPROXY('0000000000000000000001',$,'part',$,$,#8,#7,$,$);
ENDSEC;
END-ISO-10303-21;
"""


def stream(cls):
    return lambda path, _: [bytes(blob) for blob, _ in cls(path)]


def written(function, *args):
    def call(path, out):
        function(path, out, *args)
        with open(out, "rb") as f:
            return f.read()

    return call


READERS = {
    "stream_step_to_glb": (STEP, written(cad.stream_step_to_glb)),
    "stream_step_to_glb_st": (STEP, written(cad.stream_step_to_glb_st)),
    "stream_step_to_mesh": (STEP, written(cad.stream_step_to_mesh, "obj")),
    "stream_step_to_step": (STEP, lambda path, out: cad.stream_step_to_step(path, out)["solids_out"]),
    "stream_step_to_ifc, 1 thread": (STEP, lambda p, out: cad.stream_step_to_ifc(p, out, num_threads=1)["solids_out"]),
    "stream_step_to_ifc, 2 threads": (STEP, lambda p, out: cad.stream_step_to_ifc(p, out, num_threads=2)["solids_out"]),
    "stream_step_to_ngeom": (STEP, lambda path, _: cad.stream_step_to_ngeom(path)[0]),
    "stream_step_to_meshes": (STEP, lambda path, _: len(cad.stream_step_to_meshes(path).positions)),
    "step_parity": (STEP, lambda path, _: cad.step_parity(path)["solids_in"]),
    "step_emit_ifc_brep": (STEP, lambda path, _: cad.step_emit_ifc_brep(path, 0, 1)),
    "StepNgeomStream": (STEP, stream(cad.StepNgeomStream)),
    "stream_ifc_to_glb": (IFC, written(cad.stream_ifc_to_glb)),
    "stream_ifc_to_step": (IFC, lambda path, out: cad.stream_ifc_to_step(path, out)["solids_out"]),
    "scan_ifc_members_to_jsonl": (IFC, written(cad.scan_ifc_members_to_jsonl)),
    "IfcNgeomStream": (IFC, stream(cad.IfcNgeomStream)),
    "IfcMemberScan": (IFC, lambda path, _: len(list(cad.IfcMemberScan(path)))),
}


@pytest.mark.parametrize("name", READERS)
def test_a_compressed_file_is_read_like_a_plain_one_and_a_cut_off_one_is_an_error(name, tmp_path, monkeypatch):
    text, read = READERS[name]
    data = gzip.compress(text.encode())
    plain, whole, cut, damaged = (tmp_path / n for n in ("plain.txt", "whole.gz", "cut.gz", "damaged.gz"))
    plain.write_text(text)
    whole.write_bytes(data)
    cut.write_bytes(data[: len(data) // 2])
    damaged.write_bytes(data[:-5] + b"\xff" + data[-4:])
    monkeypatch.setenv("ADACPP_TMPDIR", str(tmp_path / "scratch"))
    (tmp_path / "scratch").mkdir()

    expected = read(str(plain), str(tmp_path / "plain.out"))
    assert expected
    assert read(str(whole), str(tmp_path / "whole.out")) == expected
    with pytest.raises(RuntimeError, match=r"cut\.gz' is gzip-compressed and cut off: it ends after \d+ bytes"):
        read(str(cut), str(tmp_path / "cut.out"))
    with pytest.raises(RuntimeError, match=r"damaged\.gz' is gzip-compressed and damaged, at byte \d+: incorrect"):
        read(str(damaged), str(tmp_path / "damaged.out"))
    assert not list(tmp_path.glob("cut.out*")) and not list((tmp_path / "scratch").iterdir())


def in_members(text, n=3):
    """`text`, compressed in n members that are cut in the middle of a record."""
    cuts = [0, *(text.index("(", len(text) * k // n) + 1 for k in range(1, n)), len(text)]
    return b"".join(gzip.compress(text[a:b].encode()) for a, b in itertools.pairwise(cuts))


@pytest.mark.parametrize("name", READERS)
def test_all_members_of_a_compressed_file_are_read(name, tmp_path, capfd):
    # RFC 1952: members one after the other are one file; compressors that work in blocks or in parallel write them
    text, read = READERS[name]
    plain, members = tmp_path / "plain.txt", tmp_path / "members.gz"
    plain.write_text(text)
    members.write_bytes(in_members(text) + bytes(512))
    expected = read(str(plain), str(tmp_path / "plain.out"))
    assert expected
    capfd.readouterr()
    assert read(str(members), str(tmp_path / "members.out")) == expected
    assert "gzip" not in capfd.readouterr().err


@pytest.mark.parametrize("text", [STEP, IFC], ids=["STEP", "IFC"])
def test_all_members_are_read_each_way_a_file_is_opened(text, tmp_path):
    path = tmp_path / "members.gz"
    path.write_bytes(in_members(text))
    found = native._step_index_parity(str(path))
    n = text.count(";\n#")
    assert (found["n_mmap"], found["n_pread"]) == (n, n)
    assert found["ids_match"] and found["offs_match"]


def test_all_members_are_read_from_memory():
    text = STEP.replace("ENDSEC;\nEND", SHAPE + "ENDSEC;\nEND")
    _, not_taken, shapes = expected = native._step_shape_list(text.encode())
    assert not_taken == "" and len(shapes) == 1
    assert native._step_shape_list(in_members(text)) == expected


def test_bytes_behind_the_members_are_named_once(tmp_path, capfd):
    path = tmp_path / "tail.gz"
    data = in_members(STEP) + bytes(10)
    path.write_bytes(data + b"tail")
    assert len(list(cad.StepNgeomStream(str(path)))) == 1
    err = capfd.readouterr().err
    assert err.count("tail.gz") == 1
    assert f"4 bytes at byte {len(data)}" in err


def test_the_limit_can_be_set(tmp_path, monkeypatch):
    # 2 MiB of one long list: regular text that shrinks 1,000 times is read, unless the limit is below its size
    text = STEP.replace("ENDSEC;\nEND", "#99=CLOSED_SHELL('',(" + ",".join(["#13"] * 524288) + "));\nENDSEC;\nEND")
    path = tmp_path / "regular.gz"
    path.write_bytes(gzip.compress(text.encode()))
    assert path.stat().st_size * 500 < len(text)
    for limit in (None, "", "no number", "0", "-1", "3", "99999999999999999999"):
        if limit is None:
            monkeypatch.delenv("ADACPP_GUNZIP_MAX_MB", raising=False)
        else:
            monkeypatch.setenv("ADACPP_GUNZIP_MAX_MB", limit)
        assert len(list(cad.StepNgeomStream(str(path)))) == 1, limit
    monkeypatch.setenv("ADACPP_GUNZIP_MAX_MB", "1")
    match = r"inflating stopped at \d{7} bytes, the limit is 1048576 \(ADACPP_GUNZIP_MAX_MB sets it, in MiB\)"
    with pytest.raises(RuntimeError, match=match):
        cad.StepNgeomStream(str(path))


BLANKS = """
import json, resource, sys
resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))  # so that the machine is safe if it isn't stopped
from adacpp import cad
def peak():
    return int(next(s for s in open("/proc/self/status") if s.startswith("VmHWM")).split()[1]) >> 10
before = peak()
try:
    cad.StepNgeomStream(sys.argv[1])
    error = ["nothing", ""]
except Exception as e:
    error = [type(e).__name__, str(e)]
with open(sys.argv[2], "w") as f:
    json.dump([*error, peak() - before], f)
"""


@pytest.mark.skipif(sys.platform != "linux", reason="limits and measures the memory of the process as Linux does")
def test_a_small_file_that_holds_far_more_than_the_limit_is_not_inflated_whole(tmp_path, monkeypatch):
    path, answer = tmp_path / "blanks.gz", tmp_path / "answer.json"
    with gzip.open(path, "wb", compresslevel=1) as f:
        for _ in range(1024):
            f.write(b" " * (1 << 20))
    assert path.stat().st_size < 8 << 20
    monkeypatch.setenv("ADACPP_GUNZIP_MAX_MB", "64")
    proc = subprocess.run(
        [sys.executable, "-c", BLANKS, str(path), str(answer)], capture_output=True, text=True, timeout=120, check=False
    )
    assert proc.returncode == 0, f"exit {proc.returncode}: {proc.stderr[-500:]}"
    kind, message, mib = json.loads(answer.read_text())
    assert kind == "RuntimeError" and "the limit is 67108864" in message, message
    assert mib < 256
