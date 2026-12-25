"""Build NGEOM buffers record by record, for tests that need a profile or a sweep of their own."""

import math
import struct

import numpy as np

PLACEMENT3, PLACEMENT1, CIRCLE, PLANE = 1, 2, 20, 40
REVOLVED_SOLID, FIXED_REF_SWEPT_SOLID = 51, 54
EXTRUDED_SOLID, BOOLEAN_RESULT = 50, 52
EDGE_CURVE, ORIENTED_EDGE, EDGE_LOOP, POLY_LOOP, FACE_BOUND, FACE_SURFACE = 60, 61, 62, 63, 64, 65


class Ngeom:
    def __init__(self):
        self.recs: list[bytes] = []

    def add(self, tag, payload) -> int:
        self.recs.append(struct.pack("<ii", tag, len(payload)) + payload)
        return len(self.recs) - 1

    def placement3(self, loc=(0, 0, 0), axis=(0, 0, 1), ref=(1, 0, 0)) -> int:
        return self.add(PLACEMENT3, struct.pack("<9d", *loc, *axis, *ref))

    def poly_bound(self, pts2d) -> int:
        loop = self.add(
            POLY_LOOP, struct.pack("<i", len(pts2d)) + b"".join(struct.pack("<3d", x, y, 0.0) for x, y in pts2d)
        )
        return self.add(FACE_BOUND, struct.pack("<ii", loop, 1))

    def circle_bound(self, r) -> int:
        circ = self.add(CIRCLE, struct.pack("<id", self.placement3(), r))
        edge = self.add(EDGE_CURVE, struct.pack("<3d3dii", r, 0, 0, r, 0, 0, circ, 1))
        oedge = self.add(ORIENTED_EDGE, struct.pack("<iiiidd", edge, 1, 0, 1, 0.0, 2 * math.pi))
        loop = self.add(EDGE_LOOP, struct.pack("<ii", 1, oedge))
        return self.add(FACE_BOUND, struct.pack("<ii", loop, 1))

    def profile(self, bounds) -> int:
        plane = self.add(PLANE, struct.pack("<i", self.placement3()))
        return self.add(
            FACE_SURFACE, struct.pack("<iii", plane, 1, len(bounds)) + struct.pack(f"<{len(bounds)}i", *bounds)
        )

    def sweep(self, profile, origin, dx, dy) -> int:
        n = len(origin)
        flat = lambda a: struct.pack(f"<{3 * n}d", *np.asarray(a, float).reshape(-1))
        return self.add(
            FIXED_REF_SWEPT_SOLID,
            struct.pack("<iii", profile, self.placement3(), n) + flat(origin) + flat(dx) + flat(dy),
        )

    def revolve(self, profile, angle, origin=(0, 0, 0), axis=(0, 1, 0)) -> int:
        """The profile turned by `angle` (radians) about the line through `origin` along `axis`."""
        turn = self.add(PLACEMENT1, struct.pack("<6d", *origin, *axis))
        return self.add(REVOLVED_SOLID, struct.pack("<iiid", profile, self.placement3(), turn, angle))

    def blob(self, root) -> bytes:
        out = b"ADANGEOM" + struct.pack("<ii", 1, len(self.recs)) + b"".join(self.recs)
        return out + struct.pack("<i", 1) + struct.pack("<ii", root, 5) + b"swept"
