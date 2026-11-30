"""Regenerate the SIN record-index fixtures that tests/py/test_fea_sin_index.py checks adacpp against.

Needs adapy with ``ada.fem.formats.sesam.results.sin_index`` and its synthetic deck writer (adapy's
tests/core/fem/results/lazy_cases/synthetic_sin.py)::

    PYTHONPATH=<adapy>/src pixi run -e test python tests/fixtures/sin/gen_sin_index_fixtures.py <adapy>

Writes ``synthetic.SIN`` (a small generated deck: plate shells, beams, real and complex result cases), and
for every case in ``cases.json`` the index adapy writes for the range-streamed open of that variant of it
(``<case>.sin_index.bin``).
"""

from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent


def variant(data: bytes, case: dict) -> bytes:
    """The deck bytes of one case: cut at ``truncate`` bytes, ``patch`` [[offset, u32], ...] applied."""
    buf = bytearray(data[: case["truncate"]] if "truncate" in case else data)
    for off, value in case.get("patch", []):
        buf[off : off + 4] = int(value).to_bytes(4, "little")
    return bytes(buf)


def python_index(data: bytes) -> bytes:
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


def main(adapy: pathlib.Path) -> None:
    sys.path.insert(0, str(adapy / "tests" / "core" / "fem" / "results" / "lazy_cases"))
    from synthetic_sin import build_synthetic_deck

    deck = HERE / "synthetic.SIN"
    build_synthetic_deck(deck, nx=5, ny=3, n_tri_cols=1, web_rows=1, n_real=2, n_complex=1, n_combinations=2)
    data = deck.read_bytes()

    base = python_index(data)
    head = json.loads(base[12 : 12 + int.from_bytes(base[8:12], "little")])
    rv = next(b for b in head["blocks"] if b["name"].startswith("RV"))
    rd = next(b for b in head["blocks"] if b["name"] == "RDPOINTS")
    cases = [
        {"name": "base"},
        # Records past the end: pointer tables cut where their records leave the file.
        {"name": "truncated", "truncate": len(data) * 3 // 4},
        # A slot pointing at a word that is not an NFIELD ends the table there.
        {"name": "bad_pointer", "patch": [[rv["pointer_table_offset"] + 3 * 8 + 4, 3]]},
        # A slot pointing outside the file, in a static result table read whole.
        {"name": "outside_pointer", "patch": [[rd["pointer_table_offset"] + 2 * 8 + 4, 0xFFFFFFF0]]},
    ]
    for case in cases:
        (HERE / f"{case['name']}.sin_index.bin").write_bytes(python_index(variant(data, case)))
    (HERE / "cases.json").write_text(json.dumps(cases, indent=1) + "\n")
    for p in sorted(HERE.iterdir()):
        print(p.name, p.stat().st_size)


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]))
