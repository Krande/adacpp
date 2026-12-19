"""The imprint benchmark model and a numbering-independent form of an imprint result.

Shared by the imprint tests here and by tools/bench_imprint.py. It lives under tests/ because the
package test ships tests/ only: a test must not need anything outside it.

The model: ``levels`` decks, each an nx x ny grid of 2 m square plate outlines, and two beam-axis
segments per plate lying on its low-x and low-y edges -- the layout of a plated structure whose
stiffeners follow the plate seams, so every axis overlaps plate edges collinearly.

``canonical`` is an ``adacpp.cad.imprint_planar_faces`` result without the order the kernel numbers
vertices, edges and faces in: the counts, each face as its loops of vertex coordinates, and the
outline -> faces and axis -> edges maps in those terms. ``fingerprint`` is a short hash of it.
"""

from __future__ import annotations

import hashlib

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
