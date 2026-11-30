"""adacpp.fea.sin.build_index against adapy's sin_index.build_index: the same index bytes.

The fixtures (tests/fixtures/sin, see gen_sin_index_fixtures.py there) are a small generated deck and the
index adapy writes for it, and for variants of it, when it opens them as a range source (the browser's
open). Where adapy's index module is importable, the same comparison also runs live, and over any local
decks listed in ``ADACPP_SIN_INDEX_DECKS`` (paths separated by ``os.pathsep``).
"""

import json
import os
import pathlib
import time

import numpy as np
import pytest

fea = pytest.importorskip("adacpp.fea")
sin = fea.sin
if not hasattr(sin, "build_index"):
    pytest.skip("adacpp built without zlib: no SIN record index", allow_module_level=True)

FIXTURES = pathlib.Path(__file__).resolve().parents[1] / "fixtures" / "sin"
CASES = json.loads((FIXTURES / "cases.json").read_text())


def variant(data: bytes, case: dict) -> bytes:
    buf = bytearray(data[: case["truncate"]] if "truncate" in case else data)
    for off, value in case.get("patch", []):
        buf[off : off + 4] = int(value).to_bytes(4, "little")
    return bytes(buf)


def header(index: bytes) -> dict:
    assert index[:4] == b"ASIX"
    n = int.from_bytes(index[8:12], "little")
    return json.loads(index[12 : 12 + n])


def assert_same_index(got: bytes, want: bytes) -> None:
    """Byte equality, with the first difference named when there is one."""
    if got == want:
        return
    hg, hw = header(got), header(want)
    for key in hw:
        assert hg.get(key) == hw[key], f"header field {key!r} differs"
    assert got[:12] == want[:12], "magic, version or header length differs"
    assert got == want, "arrays differ"


def build(data: bytes, **kw) -> bytes:
    return sin.build_index(np.frombuffer(data, dtype=np.uint8), **kw)


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_index_matches_adapy_fixture(case):
    data = variant((FIXTURES / "synthetic.SIN").read_bytes(), case)
    assert_same_index(build(data), (FIXTURES / f"{case['name']}.sin_index.bin").read_bytes())


def test_index_header_describes_the_deck():
    data = (FIXTURES / "synthetic.SIN").read_bytes()
    meta = header(build(data))
    assert meta["format"] == "adapy-sin-index" and meta["version"] == 1
    assert meta["identity"]["size"] == len(data)
    import hashlib

    assert meta["identity"]["head_sha256"] == hashlib.sha256(data[: 64 << 10]).hexdigest()
    assert meta["identity"]["tail_sha256"] == hashlib.sha256(data[-(64 << 10) :]).hexdigest()
    names = {b["name"] for b in meta["blocks"]}
    assert {"GNODE", "GELMNT1", "RDPOINTS"} <= names and any(n.startswith("RV") for n in names)


def test_default_iref_override():
    data = (FIXTURES / "synthetic.SIN").read_bytes()
    own = build(data)
    assert header(own)["default_iref"] is not None
    assert header(build(data, default_iref=None))["default_iref"] is None
    assert header(build(data, default_iref=42))["default_iref"] == 42
    # Only the header's field changes.
    other = build(data, default_iref=header(own)["default_iref"])
    assert other == own


def test_not_a_sin():
    # No header records: an index of nothing, as adapy writes it.
    meta = header(build(b"\0" * 64))
    assert meta["blocks"] == [] and meta["default_iref"] is None
    with pytest.raises(IndexError):
        build(b"\x03\x08\0\0NOR")  # a header record cut short: the Python open raises too


# --- live, against adapy -------------------------------------------------------------------------------


def _adapy_index(data: bytes) -> bytes:
    from ada.fem.formats.sesam.results.byte_source import PagedByteSource
    from ada.fem.formats.sesam.results.sin_index import build_index
    from ada.fem.formats.sesam.results.sin_reader import SinFile

    class Fetcher:
        def size(self):
            return len(data)

        def fetch(self, offset, length):
            return data[offset : offset + length]

        def close(self):
            pass

    return build_index(SinFile(source=PagedByteSource(Fetcher()), prefetch_case="first"))


def _adapy():
    return pytest.importorskip("ada.fem.formats.sesam.results.sin_index")


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_index_matches_adapy_live(case):
    _adapy()
    data = variant((FIXTURES / "synthetic.SIN").read_bytes(), case)
    assert_same_index(build(data), _adapy_index(data))


_DECKS = [p for p in os.environ.get("ADACPP_SIN_INDEX_DECKS", "").split(os.pathsep) if p]


@pytest.mark.parametrize("path", _DECKS, ids=[pathlib.Path(p).name for p in _DECKS])
def test_index_matches_adapy_on_local_deck(path):
    _adapy()
    from ada.fem.formats.sesam.results.byte_source import (
        FileRangeSource,
        PagedByteSource,
    )
    from ada.fem.formats.sesam.results.sin_index import build_index
    from ada.fem.formats.sesam.results.sin_reader import SinFile

    t0 = time.perf_counter()
    sin_file = SinFile(
        source=PagedByteSource(FileRangeSource(path), max_resident_bytes=64 << 20), prefetch_case="first"
    )
    want = build_index(sin_file)
    t1 = time.perf_counter()
    buf = np.fromfile(path, dtype=np.uint8)
    t2 = time.perf_counter()
    got = sin.build_index(buf)
    t3 = time.perf_counter()
    print(
        f"\n{pathlib.Path(path).name}: adapy {t1 - t0:.2f}s, adacpp {t3 - t2:.2f}s (+{t2 - t1:.2f}s reading the file)"
    )
    assert_same_index(got, want)
