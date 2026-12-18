// Standalone test for ShapeTesselator with edges (OCCT only). See tests/visit/run.sh.
#include <BRepPrimAPI_MakeBox.hxx>
#include <BRepPrimAPI_MakeCylinder.hxx>
#include <cmath>
#include <cstdio>
#include <type_traits>

#include "ShapeTesselator.h"

// The tesselator owns raw buffers freed in its destructor, so a copy would free them twice.
static_assert(!std::is_copy_constructible_v<ShapeTesselator>, "ShapeTesselator must not be copyable");
static_assert(!std::is_copy_assignable_v<ShapeTesselator>, "ShapeTesselator must not be copy-assignable");

static int g_fail = 0;
#define CHECK(cond, msg)                                                                                               \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            std::printf("FAIL: %s  (%s:%d)\n", msg, __FILE__, __LINE__);                                               \
            ++g_fail;                                                                                                  \
        }                                                                                                              \
    } while (0)

int main() {
    {
        // Box 2 x 3 x 4: 12 edges, each a straight 2-node polygon on its faces' triangulations.
        TopoDS_Shape box = BRepPrimAPI_MakeBox(2.0, 3.0, 4.0).Shape();
        ShapeTesselator t(box);
        t.Compute(true, 1.0, false);
        std::printf("box: tris=%d verts=%d edges=%d\n", t.ObjGetTriangleCount(), t.ObjGetVertexCount(),
                    t.ObjGetEdgeCount());
        CHECK(t.ObjGetTriangleCount() == 12, "box triangle count");
        CHECK(t.ObjGetEdgeCount() == 12, "box edge count");
        for (int e = 0; e < t.ObjGetEdgeCount(); ++e) {
            CHECK(t.ObjEdgeGetVertexCount(e) == 2, "box edge has 2 vertices");
            float x0, y0, z0, x1, y1, z1;
            t.GetEdgeVertex(e, 0, x0, y0, z0);
            t.GetEdgeVertex(e, 1, x1, y1, z1);
            const double len =
                std::sqrt(double(x1 - x0) * (x1 - x0) + double(y1 - y0) * (y1 - y0) + double(z1 - z0) * (z1 - z0));
            CHECK(std::abs(len - 2.0) < 1e-5 || std::abs(len - 3.0) < 1e-5 || std::abs(len - 4.0) < 1e-5,
                  "box edge length is a box dimension");
        }
    }
    {
        // Cylinder: curved edges with many nodes; the last node of each edge lies on the shape.
        TopoDS_Shape cyl = BRepPrimAPI_MakeCylinder(1.0, 2.0).Shape();
        ShapeTesselator t(cyl);
        t.Compute(true, 1.0, false);
        std::printf("cyl: tris=%d verts=%d edges=%d\n", t.ObjGetTriangleCount(), t.ObjGetVertexCount(),
                    t.ObjGetEdgeCount());
        CHECK(t.ObjGetEdgeCount() > 0, "cylinder has edges");
        int curved = 0;
        for (int e = 0; e < t.ObjGetEdgeCount(); ++e) {
            const int n = t.ObjEdgeGetVertexCount(e);
            CHECK(n >= 2, "edge has at least 2 vertices");
            if (n > 2)
                ++curved;
            for (int i = 0; i < n; ++i) {
                float x, y, z;
                t.GetEdgeVertex(e, i, x, y, z);
                const double r = std::sqrt(double(x) * x + double(y) * y);
                CHECK(r < 1.0 + 1e-4 && z > -1e-4 && z < 2.0 + 1e-4, "edge vertex inside the cylinder bounds");
            }
        }
        CHECK(curved >= 2, "cylinder has discretised circular edges");
    }
    if (g_fail == 0)
        std::printf("test_shape_tesselator: OK\n");
    return g_fail ? 1 : 0;
}
