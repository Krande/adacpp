"""The meshopt byte codecs of adacpp.cad: a round trip, and failure as an exception with the reason.

The decoders used to return empty bytes for data that does not decode; a caller that did not compare
lengths went on with nothing. Arguments the codec cannot take (a stride that is not a multiple of 4,
an index size other than 2 or 4, fewer bytes than count x stride) are refused before it runs."""

from __future__ import annotations

import struct

import pytest

from adacpp import cad

POS = struct.pack("<12f", *[float(k) for k in range(12)])  # 4 vertices of 12 bytes
IDX = [0, 1, 2, 2, 1, 3]


def test_vertex_buffer_round_trip():
    enc = bytes(cad.meshopt_encode_vertex_buffer(POS, 4, 12))
    assert bytes(cad.meshopt_decode_vertex_buffer(enc, 4, 12)) == POS


@pytest.mark.parametrize("index_size, code", [(2, "H"), (4, "I")])
def test_index_sequence_round_trip(index_size, code):
    enc = bytes(cad.meshopt_encode_index_sequence(struct.pack("<6I", *IDX), 6, 4))
    assert bytes(cad.meshopt_decode_index_sequence(enc, 6, index_size)) == struct.pack(f"<6{code}", *IDX)


def test_nothing_decodes_to_nothing():
    enc = bytes(cad.meshopt_encode_vertex_buffer(b"", 0, 12))
    assert bytes(cad.meshopt_decode_vertex_buffer(enc, 0, 12)) == b""


def test_data_that_does_not_decode_raises():
    enc = bytes(cad.meshopt_encode_vertex_buffer(POS, 4, 12))
    with pytest.raises(ValueError, match="failed to decode"):
        cad.meshopt_decode_vertex_buffer(b"\xff" * len(enc), 4, 12)
    with pytest.raises(ValueError, match="failed to decode"):
        cad.meshopt_decode_vertex_buffer(enc[: len(enc) // 2], 4, 12)
    with pytest.raises(ValueError, match="failed to decode"):
        cad.meshopt_decode_vertex_buffer(b"", 4, 12)
    enc_i = bytes(cad.meshopt_encode_index_sequence(struct.pack("<6I", *IDX), 6, 4))
    with pytest.raises(ValueError, match="failed to decode"):
        cad.meshopt_decode_index_sequence(b"\xff" * len(enc_i), 6, 4)
    with pytest.raises(ValueError, match="failed to decode"):
        cad.meshopt_decode_index_sequence(enc, 6, 4)  # a vertex buffer is not an index sequence


@pytest.mark.parametrize("stride", [0, 3, 10, 260])
def test_a_stride_the_codec_does_not_take_raises(stride):
    with pytest.raises(ValueError, match="stride"):
        cad.meshopt_decode_vertex_buffer(b"\0" * 64, 2, stride)
    with pytest.raises(ValueError, match="stride"):
        cad.meshopt_encode_vertex_buffer(b"\0" * 1024, 2, stride)


@pytest.mark.parametrize("index_size", [0, 1, 3, 8])
def test_an_index_size_other_than_2_or_4_raises(index_size):
    with pytest.raises(ValueError, match="index_size"):
        cad.meshopt_decode_index_sequence(b"\0" * 16, 3, index_size)


def test_encoding_more_than_the_data_holds_raises():
    with pytest.raises(ValueError, match="needs 60"):
        cad.meshopt_encode_vertex_buffer(POS, 5, 12)
    with pytest.raises(ValueError, match="indices need more"):
        cad.meshopt_encode_index_sequence(struct.pack("<6I", *IDX), 7, 4)


def test_encode_index_sequence_out_of_bounds_raises():
    raw = struct.pack("<6I", *IDX)
    with pytest.raises(ValueError, match="vertex_count"):
        cad.meshopt_encode_index_sequence(raw, 6, 3)  # index 3 >= vertex_count 3
    with pytest.raises(ValueError, match="vertex_count"):
        cad.meshopt_encode_index_sequence(raw, 6, 0)
    with pytest.raises(ValueError, match="vertex_count"):
        cad.meshopt_encode_index_sequence(struct.pack("<3I", 0, 0xFFFFFFFF, 1), 3, 10)
    # Empty sequence still encodes and decodes cleanly.
    enc = bytes(cad.meshopt_encode_index_sequence(b"", 0, 0))
    assert len(enc) > 0
    assert bytes(cad.meshopt_decode_index_sequence(enc, 0, 4)) == b""


def test_simplify_mesh_valid_and_empty():
    # Empty mesh
    out_p, out_i = cad.meshopt_simplify_mesh([], [], 0.5, 0.0)
    assert out_p == [] and out_i == []

    # 5x5 flat grid on z=0 (25 vertices, 32 triangles)
    n = 5
    pos = [coord for y in range(n) for x in range(n) for coord in (float(x), float(y), 0.0)]
    idx = []
    for y in range(n - 1):
        for x in range(n - 1):
            v0 = y * n + x
            v1 = v0 + 1
            v2 = v0 + n
            v3 = v2 + 1
            idx.extend([v0, v1, v3, v0, v3, v2])
    sp, si = cad.meshopt_simplify_mesh(pos, idx, 0.5, 1e-2)
    assert len(sp) % 3 == 0 and len(si) % 3 == 0
    assert 0 < len(si) < len(idx)
    nv = len(sp) // 3
    assert all(i < nv for i in si)


@pytest.mark.parametrize(
    "positions, indices, threshold, target_error",
    [
        ([0.0, 1.0], [], 0.5, 0.0),
        ([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 4.0], [0, 1, 2], 0.5, 0.0),
        ([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0, 1], 0.5, 0.0),
        ([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0, 1, 2, 0], 0.5, 0.0),
        ([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0, 1, 3], 0.5, 0.0),
        ([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0, 1, 0x55555556], 0.5, 0.0),
        ([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0, 1, 0xFFFFFFFF], 0.5, 0.0),
        ([], [0, 0, 0], 0.5, 0.0),
        ([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0, 1, 2], float("nan"), 0.0),
        ([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0, 1, 2], float("inf"), 0.0),
        ([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0, 1, 2], float("-inf"), 0.0),
        ([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0, 1, 2], -0.1, 0.0),
        ([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0, 1, 2], 1.1, 0.0),
        ([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0, 1, 2], 0.5, float("nan")),
        ([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0, 1, 2], 0.5, float("inf")),
        ([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0, 1, 2], 0.5, -0.01),
    ],
)
def test_simplify_mesh_invalid_inputs_raise(positions, indices, threshold, target_error):
    with pytest.raises(ValueError):
        cad.meshopt_simplify_mesh(positions, indices, threshold, target_error)
