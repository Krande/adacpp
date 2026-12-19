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
