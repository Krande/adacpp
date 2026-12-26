"""adacpp.fea and adacpp.fea.sin with arguments that disagree and with damaged headers and records.

Each is refused with an error that names what is wrong, or gives the documented result of a record that
is not in the file. Sizes near 2^62 are those whose products and sums wrap around to a small number in
64 bits. Whatever could write or read outside an array runs in a process of its own.
"""

import json
import os
import struct
import subprocess
import sys

import numpy as np
import pytest

fea = pytest.importorskip("adacpp.fea")
sin = fea.sin

BIG = 1 << 62


def run_limited(code, *args):
    """Run ``code`` in a process with a time limit and, on Linux, 2 GiB of address space."""
    limit = """
import sys

if sys.platform == "linux":  # macOS refuses the limit, Windows has no resource module
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
import numpy as np
from adacpp import fea

sin = fea.sin
BIG = 1 << 62


def refused(words, call, *args, error=ValueError, **kw):
    try:
        got = call(*args, **kw)
    except error as e:
        assert all(w in str(e) for w in words.split()), e
    else:
        raise AssertionError(got)


def i64(*v):
    return np.array(v, np.int64)


def f32(*v):
    return np.array(v, np.float32)

"""
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1"}
    run = subprocess.run(
        [sys.executable, "-c", limit + code, *map(str, args)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert run.returncode == 0, (run.returncode, run.stderr[-2000:])


# --- blob headers --------------------------------------------------------------------------------------


def blob_header(kind="AFBL", drop=(), raw=None, **change):
    """The 1024-byte prefix of a blob of one step, 2 points, 3 components; ``raw`` replaces the JSON."""
    head = {"name": "F", "n_steps": 1, "n_points": 2, "n_components": 3, "dtype": "float32", "stride_bytes": 24}
    if kind == "AFEL":
        head = {"elem_type": "Q", "n_elements": 1, "n_ips": 2, **head}
        del head["n_points"]
    head.update(change)
    text = raw or json.dumps({k: v for k, v in head.items() if k not in drop}, separators=(",", ":"))
    data = kind.encode() + struct.pack("<II", 1, len(text)) + text.encode()
    return data.ljust(1024, b"\0")


def write_blob(tmp_path, payload=b"\0" * 24, **kw):
    path = tmp_path / "in.bin"
    path.write_bytes(blob_header(**kw) + payload)
    return path


@pytest.mark.parametrize(
    "kind, change",
    [
        ("AFBL", {"n_points": BIG, "n_components": 4, "stride_bytes": 0}),
        ("AFEL", {"n_elements": 1 << 32, "n_ips": 1 << 32, "n_components": 4, "stride_bytes": 0}),
        ("AFBL", {"n_steps": BIG, "stride_bytes": 24}),
    ],
)
def test_header_sizes_that_wrap_around_are_refused(tmp_path, kind, change):
    path = write_blob(tmp_path, kind=kind, **change)
    code = """
path, out = sys.argv[1:]
words = "blob header n_steps n_components too large"
refused(words, fea.combine_field, [path, path], 0, [1.0, 1.0], out, error=RuntimeError)
refused(words, fea.envelope_field, [path, path], 0, out, error=RuntimeError)
refused(words, fea.read_header, path, error=RuntimeError)
"""
    run_limited(code, path, tmp_path / "out.bin")
    assert not (tmp_path / "out.bin").exists()


@pytest.mark.parametrize(
    "change, words",
    [
        ({"n_points": 1 << 50, "stride_bytes": 12 << 50}, "short read step"),  # no buffer of that size first
        ({"n_components": 0, "stride_bytes": 0, "n_points": 1 << 50}, "n_components"),  # nor a loop over the rows
    ],
)
def test_file_smaller_than_its_header_is_refused_before_sizing_buffers(tmp_path, change, words):
    path = write_blob(tmp_path, **change)
    code = """
path, out, words = sys.argv[1:]
refused(words, fea.combine_field, [path], 0, [1.0], out, error=(RuntimeError, ValueError))
refused(words, fea.envelope_field, [path], 0, out, error=(RuntimeError, ValueError))
"""
    run_limited(code, path, tmp_path / "out.bin", words)


@pytest.mark.parametrize("n_components", [65537, 1 << 28, 1 << 50])
def test_component_count_of_a_blob_without_rows_is_bounded(tmp_path, n_components):
    good = tmp_path / "good.bin"
    good.write_bytes(blob_header(n_points=0, stride_bytes=0))
    code = """
path, good, out, n = *sys.argv[1:4], int(sys.argv[4])
words = "n_components without rows"
refused(words, fea.combine_field, [path], 0, [1.0], out, error=RuntimeError)
refused(words, fea.envelope_field, [path], 0, out, error=RuntimeError)
refused(words, fea.combine_field, [good], 0, [1.0], out, n_components=n)
"""
    paths = [write_blob(tmp_path, b"", n_points=0, n_components=n_components, stride_bytes=0), good]
    run_limited(code, *paths, tmp_path / "out.bin", n_components)
    assert not (tmp_path / "out.bin").exists()


@pytest.mark.parametrize("n_components", [1, 3, 6, 9, 65536])
@pytest.mark.parametrize("kind", ["AFBL", "AFEL"])
def test_blob_without_rows_is_combined_as_before(tmp_path, kind, n_components):
    rows = {"n_points": 0} if kind == "AFBL" else {"n_elements": 0}
    path, out = write_blob(tmp_path, b"", kind=kind, n_components=n_components, stride_bytes=0, **rows), tmp_path / "o"
    ranges = {"rows": 0, "n_components": n_components, "scalar_range_per_component": [[0, 0]] * n_components}
    ranges["scalar_range_magnitude"] = [0, 0]
    assert fea.combine_field([path, path], 0, [1.0, 2.0], out)["steps"] == [ranges]
    assert fea.read_header(out) == fea.read_header(path) and out.stat().st_size == 1024
    assert fea.envelope_field([path, path], 0, out)["steps"] == [ranges] * 2
    assert fea.read_header(out) == {**fea.read_header(path), "n_steps": 2}
    assert fea.combine_field([path], 0, [1.0], out, n_components=2)["steps"][0]["n_components"] == 2


def test_envelope_refuses_sizes_that_do_not_fit_two_steps(tmp_path):
    sizes = {"n_elements": (1 << 60) + 1, "n_ips": 0, "n_components": 1, "stride_bytes": 0}
    path, out = write_blob(tmp_path, b"", kind="AFEL", **sizes), tmp_path / "out.bin"
    assert fea.read_header(path)["n_elements"] == (1 << 60) + 1
    with pytest.raises(ValueError, match="n_steps x n_elements x n_ips x n_components is too large"):
        fea.envelope_field([path], 0, out)
    assert not out.exists()


AFBL_KEYS = ["name", "n_steps", "n_points", "n_components", "dtype", "stride_bytes"]
AFEL_KEYS = ["name", "elem_type", "n_steps", "n_elements", "n_ips", "n_components", "dtype", "stride_bytes"]


@pytest.mark.parametrize("kind, key", [("AFBL", k) for k in AFBL_KEYS] + [("AFEL", k) for k in AFEL_KEYS])
def test_header_key_missing_or_of_another_type_is_refused(tmp_path, kind, key):
    text = key in ("name", "elem_type", "dtype")
    wrong = [None, [1], 5 if text else "5"] + ([] if text else [2.0, -1])
    out = tmp_path / "out.bin"
    for head in [{"drop": [key]}] + [{key: w} for w in wrong]:
        path = write_blob(tmp_path, kind=kind, **head)
        with pytest.raises(RuntimeError, match=key):
            fea.read_header(path)
        with pytest.raises(RuntimeError, match=key):
            fea.combine_field([path], 0, [1.0], out)
        assert not out.exists()


def test_header_without_sizes_is_not_an_empty_field(tmp_path):
    path = write_blob(tmp_path, drop=["n_points", "stride_bytes"])
    with pytest.raises(RuntimeError, match="n_points|stride_bytes"):
        fea.read_header(path)
    with pytest.raises(RuntimeError, match="n_points|stride_bytes"):
        fea.combine_field([path], 0, [1.0], tmp_path / "out.bin")
    assert not (tmp_path / "out.bin").exists()


def test_header_integers_are_read_in_full_or_refused(tmp_path):
    largest = (1 << 63) - 1
    path = write_blob(tmp_path, n_steps=largest, n_points=0, stride_bytes=0, n_components=1)
    with pytest.raises(RuntimeError, match="too large"):  # 4 bytes a value: more than a file can have
        fea.read_header(path)
    steps = largest // 4
    assert (
        fea.read_header(write_blob(tmp_path, n_steps=steps, n_points=0, stride_bytes=0, n_components=1))["n_steps"]
        == steps
    )
    for n in (1 << 63, (1 << 64) + 1, 10**30):  # 2^64 + 1 would wrap to 1
        with pytest.raises(RuntimeError, match="n_steps"):
            fea.read_header(write_blob(tmp_path, n_steps=n))
    with pytest.raises(RuntimeError, match="number"):
        fea.read_header(write_blob(tmp_path, raw='{"name":"F","n_steps":-}'))
    # A key the format does not have may hold anything.
    head = fea.read_header(write_blob(tmp_path, extra=10**30, more={"a": [1, "}"]}))
    assert head["n_points"] == 2 and "extra" not in head


def test_encoded_header_sizes_that_wrap_around_are_refused():
    for call in (
        lambda: fea.encode_afbl_header("F", 1, BIG, 4),
        lambda: fea.encode_afel_header("F", "Q", 1, 1 << 32, 1 << 32, 4),
    ):
        with pytest.raises(ValueError, match="n_components is too large"):
            call()


def test_combine_field_refuses_a_layout_too_large(tmp_path):
    code = """
path, out = sys.argv[1:]
copy = [{"op": "copy", "args": [0], "out": [0]}]
refused("n_components too large", fea.combine_field, [path], 0, [1.0], out, derive=copy, n_components=1 << 63)
"""
    run_limited(code, write_blob(tmp_path), tmp_path / "out.bin")


# --- array kernels -------------------------------------------------------------------------------------


def test_combine_strides_and_envelope_refuse_shapes_that_differ():
    a, b = np.zeros((4, 3), np.float32), np.ones((3, 4), np.float32)
    for other in (b, b.ravel(), b[:, :3]):
        with pytest.raises(ValueError, match="combine_strides.*shape"):
            fea.combine_strides([a, other], [1.0, 1.0])
        with pytest.raises(ValueError, match="envelope.*shape"):
            fea.envelope([a, other])


def test_derive_refuses_out_without_the_rows_of_values():
    code = """
values = np.ones((3, 2, 3), np.float32)
for shape in [(), (3,), (3, 2, 0), (2, 3, 1), (5, 2, 1)]:
    refused("derive out", fea.derive, "copy", values, [0], [0], out=np.zeros(shape, np.float32))
out = np.zeros((3, 2, 1), np.float32)
assert fea.derive("copy", values, [0], [0], out=out).all()
"""
    run_limited(code)


def test_derive_refuses_a_thickness_count_that_does_not_fit():
    values = np.ones((8, 6), np.float32)
    args = ("shell_resultants", values, range(6), range(6))
    for count, per in [(8, 4), (3, 4), (1, 4), (9, 1), (1, 0)]:
        with pytest.raises(ValueError, match="thickness"):
            fea.derive(*args, thickness=np.ones(count), thickness_rows=per)
    for count, per in [(2, 4), (8, 1), (3, 3), (1, 8), (1, 1 << 63)]:
        fea.derive(*args, thickness=np.ones(count), thickness_rows=per, out=np.zeros((8, 6), np.float32))


# --- records -------------------------------------------------------------------------------------------


def test_pointers_that_wrap_around_are_outside_the_file():
    buf = np.array([3.0, 7.0, 8.0], np.float32).view(np.uint8).copy()  # one record: NFIELD 3 and its 2 data words
    lowest = -(1 << 63)
    for p in (BIG + 1, (1 << 61) + 1, (1 << 40), lowest, lowest + 1, -1):
        ptrs = np.array([1, p], np.int64)
        assert sin.first_invalid(buf, ptrs) == 1, p
        n_data, words = sin.gather_ragged(buf, ptrs)
        assert n_data.tolist() == [2] and words.tolist() == [7.0, 8.0], p
        assert sin.records(buf, ptrs, 0, 2) == [(7.0, 8.0)], p
        assert sin.CaseIndex(buf, ptrs).pointers(7).tolist() == [1], p


# NFIELD 1e6 is that of a record the file does not hold; the others must give the same.
NOT_IN_FILE = [2.0**61, 2.0**62, 1e20, 3e38, np.inf, -np.inf, np.nan, -1.0, -1e20]

# Which of four records have the damaged NFIELD, by the case (first data word) of each record.
DAMAGED = {
    "all of one case": ([1, 1, 1, 1], [0, 1, 2, 3]),
    "one of several in its case": ([1, 1, 1, 2], [1]),
    "the first of its case": ([1, 1, 1, 2], [0]),
    "the only one of its case": ([1, 1, 1, 2], [3]),
    "two of a case of two": ([1, 1, 2, 2], [2, 3]),
}


def _read_all(cases, damaged, nfield):
    words = np.array([[3.0, c, 10.0 + i] for i, c in enumerate(cases)], np.float32)
    words[damaged, 0] = nfield
    buf = words.reshape(-1).view(np.uint8).copy()
    ptrs = np.arange(4, dtype=np.int64) * 3 + 1
    table = np.zeros((4, 2), np.uint32)
    table[:, 1] = ptrs
    index = sin.CaseIndex(buf, ptrs)
    gathered = [index.gather(buf, c) for c in sorted(set(cases))]
    return {
        "first_invalid": sin.first_invalid(buf, ptrs),
        "read_pointer_table": sin.read_pointer_table(
            np.concatenate([buf, table.reshape(-1).view(np.uint8)]), buf.size, 4
        ).tolist(),
        "gather_ragged": [a.tolist() for a in sin.gather_ragged(buf, ptrs)],
        "records": sin.records(buf, ptrs, 0, 4),
        "records, filtered": sin.records(buf, ptrs, 0, 4, 1, [10, 11, 12]),
        "pointers": [index.pointers(c).tolist() for c in sorted(set(cases))],
        "gather": [None if t is None else (t.shape, t.tolist()) for t in gathered],
    }


@pytest.mark.parametrize("layout", DAMAGED)
@pytest.mark.parametrize("nfield", NOT_IN_FILE)
def test_nfield_of_any_record_not_in_the_file_gives_one_result(nfield, layout):
    cases, damaged = DAMAGED[layout]
    want = _read_all(cases, damaged, 1e6)
    whole = [(float(c), 10.0 + i) for i, c in enumerate(cases) if i not in damaged]
    assert want["records"] == whole and want["first_invalid"] == damaged[0]
    assert _read_all(cases, damaged, nfield) == want


def test_gather_result_of_one_damaged_record_of_several():
    for nfield in [1e6, *NOT_IN_FILE]:
        for layout in ("one of several in its case", "the first of its case"):
            assert _read_all(*DAMAGED[layout], nfield)["gather"] == [None, ((1, 3), [[3.0, 2.0, 13.0]])]
        assert _read_all(*DAMAGED["the only one of its case"], nfield)["gather"][1] == ((0, 0), [])


def test_gather_leaves_out_a_record_that_is_not_whole_in_the_file():
    buf = np.array([3.0, 1.0, 10.0, 3.0, 1.0, 11.0, 3.0, 1.0], np.float32).view(np.uint8).copy()  # the third is cut
    index = sin.CaseIndex(buf, np.array([1, 4, 7], np.int64))
    assert index.gather(buf, 1).tolist() == [[3.0, 1.0, 10.0], [3.0, 1.0, 11.0]]
    assert index.pointers(1).size == 3
    for p in (1 << 40, BIG + 1):  # a pointer outside the file is not in the index at all
        index = sin.CaseIndex(buf, np.array([1, p, 4], np.int64))
        assert len(index.gather(buf, 1)) == 2 and index.pointers(1).tolist() == [1, 4]


def test_read_pointer_table_offset_out_of_range():
    buf = np.zeros(64, np.uint8)
    with pytest.raises(ValueError, match="offset"):
        sin.read_pointer_table(buf, -(1 << 63), 4)
    assert sin.read_pointer_table(buf, (1 << 63) - 1, 4).size == 0


@pytest.mark.parametrize("nfield", [1e6, 2.0**61, 2.0**62, 1e20])
def test_case_of_records_longer_than_the_file(nfield):
    code = """
nfield = float(sys.argv[1])
record = [nfield, 1.0, 2.0]
buf = f32(*record * 4).view(np.uint8).copy()
assert sin.CaseIndex(buf, i64(1, 4, 7, 10)).gather(buf, 1).shape == (0, 0)
assert sin.CaseIndex(buf, i64(1)).gather(buf, 1).shape == (0, 0)
# Beside a record that fits, its case has none and the other case is read.
buf = f32(*record, 3.0, 5.0, 6.0).view(np.uint8).copy()
index = sin.CaseIndex(buf, i64(1, 4))
assert index.gather(buf, 1).shape == (0, 0)
assert index.gather(buf, 5).tolist() == [[3.0, 5.0, 6.0]]
"""
    run_limited(code, nfield)


def test_case_index_refuses_a_buffer_smaller_than_its_own():
    code = """
buf = np.zeros(200 << 20, np.uint8)
at = buf.size // 4 - 2
buf[(at - 1) * 4 :] = f32(3.0, 5.0, 6.0).view(np.uint8)
buf[:12] = f32(4.0, 1.0, 2.0).view(np.uint8)
index = sin.CaseIndex(buf, i64(1, at))
assert index.gather(buf, 5).tolist() == [[3.0, 5.0, 6.0]]
refused("gather buf smaller", index.gather, buf[:12].copy(), 5)
"""
    run_limited(code)


def test_present_complex_refuses_lengths_that_wrap_around():
    code = """
heads, lengths, flags = np.ones((4, 1)), i64(BIG, BIG, BIG, BIG), np.zeros(4, bool)
refused("present_complex lengths", sin.present_complex, heads, lengths, f32(), flags, 0.0)
"""
    run_limited(code)


def test_split_records_refuses_counts_that_wrap_around():
    run_limited('refused("split_records words counts", sin.split_records, i64(BIG, BIG, BIG, BIG), f32(), 1)')


def test_split_records_with_more_head_words_than_a_record_can_have():
    code = """
assert sin.split_records(i64(1, 1), f32(1, 2), 1 << 63) is None
assert sin.split_records(i64(-(1 << 63)), f32(), 1) is None
"""
    run_limited(code)


def test_split_records_without_records_bounds_value_start():
    none = np.empty(0, np.int64), np.empty(0, np.float32)
    for value_start in (1 << 60, 1 << 61, 1 << 63):
        with pytest.raises(ValueError, match="split_records: value_start"):
            sin.split_records(*none, value_start)
    for value_start in (1, 5):
        heads, lengths, values = sin.split_records(*none, value_start)
        assert heads.shape == (0, value_start) and lengths.size == values.size == 0


def test_present_complex_refuses_lengths_that_disagree():
    def present(lengths, n_values):
        n = len(lengths)
        values = np.zeros(n_values, np.float32)
        return sin.present_complex(np.ones((n, 1)), np.array(lengths, np.int64), values, np.zeros(n, bool), 0.0)

    for lengths, n_values in [([2, 2], 3), ([2, 2], 5), ([-1, 3], 2)]:
        with pytest.raises(ValueError, match="present_complex.*lengths"):
            present(lengths, n_values)
    assert present([2, 2], 4)[2].size == 4


def test_present_complex_refuses_heads_without_columns():
    code = """
for n in (1, 1000):
    lengths = np.full(n, 2, np.int64)
    values = np.ones(2 * n, np.float32)
    refused("present_complex heads", sin.present_complex, np.ones((n, 0)), lengths, values, np.ones(n, bool), 0.0)
"""
    run_limited(code)


# --- shell stresses ------------------------------------------------------------------------------------


def test_shell_resultants_thickness_counts():
    d = np.arange(2 * 3 * 4 * 7, dtype=np.float64).reshape(2, 3, 4, 7) + 1.0
    rng = np.random.default_rng(1)
    for shape in [(), (2,), (2, 3), (2, 3, 4)]:  # one for all, per entry of the leading axis, of two, per row
        t = rng.uniform(1.0, 2.0, size=shape)
        per_row = np.broadcast_to(t.reshape(shape + (1,) * (3 - len(shape))), (2, 3, 4))
        got = sin.shell_resultants(d, t.reshape(-1))
        assert np.array_equal(got[..., 0], d[..., 0] * per_row), shape
        assert np.array_equal(got[..., 3], d[..., 5] * (per_row * per_row / 6.0)), shape
    for n in (0, 3, 4, 8, 12, 48):
        with pytest.raises(ValueError, match="thickness"):
            sin.shell_resultants(d, np.ones(n))
    with pytest.raises(ValueError, match="thickness"):
        sin.shell_resultants(np.ones((3, 2, 7)), np.array([1.0, 10.0]))


def test_shell_kernels_without_rows_refuse_a_result_too_large():
    a, one = np.empty((0, 1 << 59, 3), np.float32), np.empty((0, 1 << 60, 1), np.float32)
    for name, call in {
        "shell_general_stress": lambda: sin.shell_general_stress(a),
        "shell_plane_principal": lambda: sin.shell_plane_principal(one, 0, 0, 0),
        "shell_decompose": lambda: sin.shell_decompose(a, a),
    }.items():
        with pytest.raises(ValueError, match=name):
            call()
    assert sin.shell_general_stress(np.empty((0, 8, 3))).shape == (0, 8, 4)


SHELL = {
    "shell_general_stress": lambda a: sin.shell_general_stress(a),
    "shell_plane_principal": lambda a: sin.shell_plane_principal(a, 0, 1, 2),
    "shell_decompose": lambda a: sin.shell_decompose(a, a),
}


@pytest.mark.parametrize("name", SHELL)
def test_shell_kernels_give_a_view_the_bits_of_its_copy(name):
    kernel = SHELL[name]
    rng = np.random.default_rng(2)
    for scale in (1e8, 1e60):
        wide = rng.normal(size=(50, 4, 3)) * scale
        want = kernel(wide)
        assert np.isfinite(want).all()
        padded = np.zeros((50, 4, 5))
        padded[..., 1:4] = wide
        for view in (padded[..., 1:4], np.asfortranarray(wide), wide[::-1][::-1].swapaxes(0, 1).swapaxes(0, 1)):
            assert kernel(view).tobytes() == want.tobytes()
        assert kernel(wide[::2]).tobytes() == want[::2].tobytes()
    whole = np.array([[(1 << 24) + 1, 3, 0], [(1 << 40) + 1, 5, 7]], np.int64)
    assert kernel(whole).tobytes() == kernel(whole.astype(np.float64)).tobytes()
    narrow = (rng.normal(size=(5000, 3)) * 1e8).astype(np.float32)
    want = kernel(narrow)
    assert want.dtype == np.float64
    assert want.tobytes() == kernel(narrow.astype(np.float64)).tobytes()
    assert kernel(np.asfortranarray(narrow)).tobytes() == want.tobytes()


def test_shell_decompose_of_one_float32_and_one_float64():
    narrow = np.ones((4, 3), np.float32)
    wide = np.full((4, 3), 1e8 + 1.0)
    want = sin.shell_decompose(narrow.astype(np.float64), wide)
    assert sin.shell_decompose(narrow, wide).tobytes() == want.tobytes()
    assert sin.shell_decompose(wide, narrow).tobytes() == sin.shell_decompose(wide, narrow.astype(np.float64)).tobytes()
