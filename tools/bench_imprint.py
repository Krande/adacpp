"""Time adacpp.cad.imprint_planar_faces on a stiffened-deck grid, and fingerprint its output.

The model is generated here (no data files): `levels` decks, each an nx x ny grid of 2 m square plate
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
import hashlib
import time

PLATE = 2.0
LEVEL_HEIGHT = 3.0


def grid(nx: int, ny: int, levels: int = 4, axes: bool = True):
    """(outlines, imprint_curves) of the benchmark model."""
    outlines, curves = [], []
    for k in range(levels):
        z = k * LEVEL_HEIGHT
        for i in range(nx):
            for j in range(ny):
                x0, y0, x1, y1 = i * PLATE, j * PLATE, (i + 1) * PLATE, (j + 1) * PLATE
                outlines.append([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)])
                if axes:
                    curves.append([(x0, y0, z), (x1, y0, z)])
                    curves.append([(x0, y0, z), (x0, y1, z)])
    return outlines, curves


def _key(p, digits=6):
    return tuple(round(c, digits) + 0.0 for c in p)


def canonical(res):
    """The result without the kernel's numbering: see the module docstring."""
    vertices = [_key(v) for v in res.vertices]
    edges = [tuple(sorted((vertices[e.start], vertices[e.end]))) for e in res.edges]

    def face_key(f):
        loops = []
        for loop in f.loops:
            pts = [vertices[res.edges[i].start if fwd else res.edges[i].end] for i, fwd in loop]
            at = pts.index(min(pts)) if pts else 0  # a loop is the same loop from any start
            loops.append(tuple(pts[at:] + pts[:at]))
        return (_key(f.normal), loops[0], tuple(sorted(loops[1:])))

    faces = [face_key(f) for f in res.faces]
    return {
        "counts": (len(vertices), len(edges), len(faces)),
        "vertices": sorted(vertices),
        "edges": sorted(edges),
        "faces": sorted(faces),
        "free_edges": sorted(edges[i] for i in res.free_edges),
        "sources": [sorted(faces[i] for i in s) for s in res.sources],
        "curve_sources": [sorted(edges[i] for i in s) for s in res.curve_sources],
    }


def fingerprint(res) -> str:
    return hashlib.sha256(repr(sorted(canonical(res).items())).encode()).hexdigest()[:16]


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
