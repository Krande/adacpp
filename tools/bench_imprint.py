"""Time adacpp.cad.imprint_planar_faces on a stiffened-deck grid, and fingerprint its output.

The model is generated (no data files; tests/py/imprint_grid.py, which the tests share): `levels` decks, each an nx x ny grid of 2 m square plate
outlines, and two beam-axis segments per plate lying on its low-x and low-y edges -- the layout of a
plated structure whose stiffeners follow the plate seams. Every axis therefore overlaps plate edges
collinearly, which is the case that made the imprint scale badly.

    pixi run -e test python tools/bench_imprint.py                 # 3,600 / 7,200 / 14,400 plates
    pixi run -e test python tools/bench_imprint.py 30x30 --no-axes
    pixi run -e test python tools/bench_imprint.py 30x30 --fingerprint

The fingerprint is a hash of the result in a form that does not depend on the order the kernel
numbers vertices, edges and faces in: the counts, each face as its loops of vertex coordinates, and
the outline -> faces and axis -> edges maps in those terms. Two builds that print the same
fingerprint imprint the model identically.
"""

from __future__ import annotations

import argparse
import importlib.util
import pathlib
import time

_spec = importlib.util.spec_from_file_location(
    "imprint_grid", pathlib.Path(__file__).resolve().parent.parent / "tests" / "py" / "imprint_grid.py"
)
_grid = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_grid)
grid, canonical, fingerprint = _grid.grid, _grid.canonical, _grid.fingerprint


def run(nx: int, ny: int, axes: bool = True, tolerance: float = 1e-6):
    """(seconds, result) of one imprint of the grid."""
    import adacpp.cad

    outlines, curves = grid(nx, ny, axes=axes)
    t0 = time.perf_counter()
    res = adacpp.cad.imprint_planar_faces(outlines, curves, tolerance)
    return time.perf_counter() - t0, res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sizes", nargs="*", default=["30x30", "30x60", "60x60"], help="NXxNY per level (4 levels)")
    ap.add_argument("--no-axes", action="store_true", help="plates only")
    ap.add_argument("--fingerprint", action="store_true", help="also print the order-free hash of the result")
    args = ap.parse_args()
    for size in args.sizes:
        nx, ny = (int(s) for s in size.lower().split("x"))
        dt, res = run(nx, ny, axes=not args.no_axes)
        line = (
            f"{4 * nx * ny:6d} plates{'' if args.no_axes else ' + axes'}: {dt:7.2f} s   "
            f"{len(res.vertices)} vertices, {len(res.edges)} edges, {len(res.faces)} faces"
        )
        if args.fingerprint:
            line += f"   {fingerprint(res)}"
        print(line, flush=True)


if __name__ == "__main__":
    main()
