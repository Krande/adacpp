#ifndef ADACPP_CAD_CELL_TOPOLOGY_H
#define ADACPP_CAD_CELL_TOPOLOGY_H

// Schema-stable shared-topology extraction and batched point-in-solid classification for multi-cell
// B-rep partitions.
//
// Parallel phases use std::thread capped by adacpp::effective_concurrency() (clamped to 1 under
// Emscripten). Shared OCCT sub-shapes are never mutated in parallel: non-planar faces are
// tessellated once each on an isolated BRepBuilderAPI_Copy, and solid classification runs after
// canonical face normals are merged so adjacent cells sharing a curved face probe along the exact
// same normal sense.
//
// Also the mesher behind adacpp.cad.tessellate (append_shape_triangles).

#include "effective_concurrency.h"

#include <Bnd_Box.hxx>
#include <BRepAdaptor_Curve.hxx>
#include <BRepAdaptor_Surface.hxx>
#include <BRepBndLib.hxx>
#include <BRepBuilderAPI_Copy.hxx>
#include <BRepClass3d_SolidClassifier.hxx>
#include <BRepGProp.hxx>
#include <BRepMesh_IncrementalMesh.hxx>
#include <BRep_Tool.hxx>
#include <GCPnts_AbscissaPoint.hxx>
#include <GProp_GProps.hxx>
#include <GeomAbs_CurveType.hxx>
#include <GeomAbs_SurfaceType.hxx>
#include <Poly_Triangulation.hxx>
#include <ShapeFix_Shape.hxx>
#include <Standard_Failure.hxx>
#include <TopAbs_State.hxx>
#include <TopExp.hxx>
#include <TopExp_Explorer.hxx>
#include <TopLoc_Location.hxx>
#include <TopTools_IndexedMapOfShape.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Edge.hxx>
#include <TopoDS_Face.hxx>
#include <TopoDS_Shape.hxx>
#include <TopoDS_Vertex.hxx>
#include <gp_Dir.hxx>
#include <gp_Pln.hxx>
#include <gp_Pnt.hxx>
#include <gp_Trsf.hxx>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace adacpp {

// Mesh a single shape and APPEND its triangles into the shared buffers,
// offsetting triangle indices by the current vertex base. Shared by the single
// tessellate (one shape), the batch path (many shapes into one mesh) and the
// boxes of src/visit. Without `repair`, a shape that gets no triangles is left so.
inline void append_shape_triangles(const TopoDS_Shape &shape_in, double linear_deflection,
                                   std::vector<float> &positions, std::vector<uint32_t> &indices, bool parallel = true,
                                   bool repair = true) {
    TopoDS_Shape shape = shape_in;
    // Auto deflection: a fraction of the bbox diagonal keeps tessellation tight
    // on small shapes without exploding triangle counts on large ones.
    if (linear_deflection <= 0.0) {
        Bnd_Box bb;
        BRepBndLib::Add(shape, bb);
        Standard_Real xmin, ymin, zmin, xmax, ymax, zmax;
        bb.Get(xmin, ymin, zmin, xmax, ymax, zmax);
        const double dx = xmax - xmin;
        const double dy = ymax - ymin;
        const double dz = zmax - zmin;
        linear_deflection = std::sqrt(dx * dx + dy * dy + dz * dz) * 0.05;
    }
    // Angular deflection 0.2 rad (~11.5deg), not OCC's loose 0.5 default: a large-radius
    // arc (e.g. a curved beam swept on a 7 m radius) otherwise facets into a handful of
    // segments — the linear deflection alone can't keep it smooth because the sag tolerance
    // scales with radius. Caps the segment span so revolves/pipes/quadrics read as curved.
    BRepMesh_IncrementalMesh(shape, linear_deflection, /*relative=*/Standard_False,
                             /*angular=*/0.2, parallel);

    // BRepMesh grids nothing when a face is missing its 2D p-curves (the parametric
    // representation it triangulates against) — common for imported B-reps: a bspline/NURBS
    // face trimmed by 3D-only boundary curves (IfcPolyline pcurves, IfcIntersectionCurve).
    // The face is valid (exports to STEP) but renders empty. ShapeFix builds the missing
    // p-curves; retry the mesh once. Only fires when the first pass produced no triangles,
    // so there is no happy-path cost. Mirrors OccBackend's tessellate ShapeFix retry.
    if (repair) {
        bool any_tris = false;
        for (TopExp_Explorer e(shape, TopAbs_FACE); e.More() && !any_tris; e.Next()) {
            TopLoc_Location l;
            const Handle(Poly_Triangulation) t = BRep_Tool::Triangulation(TopoDS::Face(e.Current()), l);
            if (!t.IsNull() && t->NbTriangles() > 0)
                any_tris = true;
        }
        if (!any_tris) {
            ShapeFix_Shape sf(shape);
            sf.Perform();
            const TopoDS_Shape fixed = sf.Shape();
            if (!fixed.IsNull()) {
                shape = fixed;
                BRepMesh_IncrementalMesh(shape, linear_deflection, /*relative=*/Standard_False,
                                         /*angular=*/0.2, parallel);
            }
        }
    }

    // Pre-count this shape's nodes/triangles and grow the shared buffers once.
    // Appending without reserve reallocates repeatedly as the mesh grows — the
    // dominant allocation cost. The triangulation was already computed above, so
    // this extra face pass is cheap.
    size_t n_nodes = 0, n_tris = 0;
    for (TopExp_Explorer exp(shape, TopAbs_FACE); exp.More(); exp.Next()) {
        TopLoc_Location loc;
        const Handle(Poly_Triangulation) tri = BRep_Tool::Triangulation(TopoDS::Face(exp.Current()), loc);
        if (tri.IsNull())
            continue;
        n_nodes += static_cast<size_t>(tri->NbNodes());
        n_tris += static_cast<size_t>(tri->NbTriangles());
    }
    positions.reserve(positions.size() + n_nodes * 3);
    indices.reserve(indices.size() + n_tris * 3);

    for (TopExp_Explorer exp(shape, TopAbs_FACE); exp.More(); exp.Next()) {
        const TopoDS_Face face = TopoDS::Face(exp.Current());
        TopLoc_Location loc;
        const Handle(Poly_Triangulation) tri = BRep_Tool::Triangulation(face, loc);
        if (tri.IsNull())
            continue;

        const uint32_t base = static_cast<uint32_t>(positions.size() / 3);
        const gp_Trsf trsf = loc.Transformation();
        for (Standard_Integer i = 1; i <= tri->NbNodes(); ++i) {
            const gp_Pnt p = tri->Node(i).Transformed(trsf);
            positions.push_back(static_cast<float>(p.X()));
            positions.push_back(static_cast<float>(p.Y()));
            positions.push_back(static_cast<float>(p.Z()));
        }
        // Honor face orientation: OCCT stores each face's triangle nodes wound
        // for the FORWARD surface. A TopAbs_REVERSED face (common in solids,
        // where the surface normal opposes the outward solid normal) needs its
        // winding flipped so the emitted triangles face outward. Without this,
        // reversed faces tessellate with inward normals — e.g. swept/pipe
        // solids come out with a net-negative mesh volume.
        const bool reversed = (face.Orientation() == TopAbs_REVERSED);
        for (Standard_Integer i = 1; i <= tri->NbTriangles(); ++i) {
            Standard_Integer n1, n2, n3;
            tri->Triangle(i).Get(n1, n2, n3);
            if (reversed)
                std::swap(n2, n3);
            indices.push_back(base + static_cast<uint32_t>(n1 - 1));
            indices.push_back(base + static_cast<uint32_t>(n2 - 1));
            indices.push_back(base + static_cast<uint32_t>(n3 - 1));
        }
    }
}

} // namespace adacpp

namespace adacpp::cell_topo {

namespace detail {

inline size_t resolve_threads(size_t n_items, int threads) {
    if (n_items <= 1)
        return 1;
    size_t nth = threads > 0 ? static_cast<size_t>(threads) : static_cast<size_t>(adacpp::effective_concurrency());
    if (nth < 1)
        nth = 1;
    nth = std::min(nth, n_items);
#ifdef __EMSCRIPTEN__
    nth = 1;
#endif
    return nth;
}

template <typename Fn> inline void parallel_for_items(size_t n_items, int threads, Fn &&fn) {
    if (n_items == 0)
        return;
    const size_t nth = resolve_threads(n_items, threads);
    std::vector<std::string> errors(n_items);
    std::atomic<size_t> next{0};
    auto worker = [&]() {
        for (;;) {
            const size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= n_items)
                return;
            try {
                fn(i);
            } catch (const Standard_Failure &e) {
                const char *msg = e.GetMessageString();
                errors[i] = std::string("OCCT failure: ") + (msg ? msg : "");
            } catch (const std::exception &e) {
                errors[i] = e.what();
            } catch (...) {
                errors[i] = "unknown failure";
            }
        }
    };
    if (nth <= 1) {
        worker();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(nth - 1);
        try {
            for (size_t t = 0; t + 1 < nth; ++t)
                pool.emplace_back(worker);
        } catch (const std::system_error &) {
            // Threads that started plus the caller share the remaining work.
        }
        worker();
        for (std::thread &th : pool)
            th.join();
    }
    for (size_t i = 0; i < n_items; ++i) {
        if (!errors[i].empty())
            throw std::runtime_error(errors[i]);
    }
}

inline int64_t shape_id(const TopoDS_Shape &s) {
    return static_cast<int64_t>(std::hash<TopoDS_Shape>{}(s));
}

inline int64_t quant9(double v) {
    if (!std::isfinite(v))
        return 0;
    const double scaled = v * 1e9;
    // Clamp to avoid UB if an extreme coordinate ever exceeds int64 range.
    if (scaled >= 9.0e18)
        return 9000000000000000000LL;
    if (scaled <= -9.0e18)
        return -9000000000000000000LL;
    return static_cast<int64_t>(std::llround(scaled));
}

struct GeomKey {
    int64_t id = 0;
    int64_t qx = 0, qy = 0, qz = 0, qsize = 0;
    bool operator==(const GeomKey &o) const = default;
};

struct GeomKeyHash {
    size_t operator()(const GeomKey &k) const noexcept {
        uint64_t h = static_cast<uint64_t>(k.id) * 0x9E3779B97F4A7C15ULL;
        auto mix = [&](int64_t v) { h ^= static_cast<uint64_t>(v) + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2); };
        mix(k.qx);
        mix(k.qy);
        mix(k.qz);
        mix(k.qsize);
        return static_cast<size_t>(h);
    }
};

struct VertexKey {
    uint64_t x = 0, y = 0, z = 0;
    bool operator==(const VertexKey &o) const = default;
};

struct VertexKeyHash {
    size_t operator()(const VertexKey &k) const noexcept {
        uint64_t h = k.x * 0x9E3779B97F4A7C15ULL;
        h ^= k.y + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        h ^= k.z + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        return static_cast<size_t>(h);
    }
};

inline uint64_t canonical_double_bits(double v) noexcept {
    if (v == 0.0)
        v = 0.0; // collapse -0.0 to +0.0 so hash/eq matches Python float
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

inline VertexKey vertex_key(const std::array<double, 3> &p) noexcept {
    return {canonical_double_bits(p[0]), canonical_double_bits(p[1]), canonical_double_bits(p[2])};
}

inline std::string surface_kind_name(GeomAbs_SurfaceType st) {
    switch (st) {
    case GeomAbs_Plane:
        return "plane";
    case GeomAbs_Cylinder:
        return "cylinder";
    case GeomAbs_Cone:
        return "cone";
    case GeomAbs_Sphere:
        return "sphere";
    case GeomAbs_Torus:
        return "torus";
    case GeomAbs_BSplineSurface:
        return "bspline";
    default:
        return "other";
    }
}

inline std::string curve_kind_name(GeomAbs_CurveType ct) {
    switch (ct) {
    case GeomAbs_Line:
        return "line";
    case GeomAbs_Circle:
        return "circle";
    default:
        return "other";
    }
}

inline double dist2(const std::array<double, 3> &a, const std::array<double, 3> &b) noexcept {
    const double dx = a[0] - b[0];
    const double dy = a[1] - b[1];
    const double dz = a[2] - b[2];
    return dx * dx + dy * dy + dz * dz;
}

// Round-half-to-even (matches NumPy np.round for linspace subsampling).
inline size_t round_half_even_index(double x, size_t max_idx) noexcept {
    if (x <= 0.0)
        return 0;
    const double fl = std::floor(x);
    const double frac = x - fl;
    double r = fl;
    if (frac > 0.5) {
        r = fl + 1.0;
    } else if (frac == 0.5) {
        if (std::fmod(fl, 2.0) != 0.0)
            r = fl + 1.0;
    }
    const size_t idx = static_cast<size_t>(r);
    return idx > max_idx ? max_idx : idx;
}

struct RawEdge {
    TopoDS_Shape shape;
    GeomKey key;
    std::array<double, 3> mid{0.0, 0.0, 0.0};
    std::array<double, 3> start{0.0, 0.0, 0.0};
    std::array<double, 3> end{0.0, 0.0, 0.0};
    std::string kind = "other";
    double length = 0.0;
    std::vector<std::array<double, 3>> vert_pts;
};

inline RawEdge extract_raw_edge(const TopoDS_Edge &edge) {
    RawEdge r;
    r.shape = edge;
    TopTools_IndexedMapOfShape vmap;
    TopExp::MapShapes(edge, TopAbs_VERTEX, vmap);
    r.vert_pts.reserve(static_cast<size_t>(vmap.Extent()));
    for (Standard_Integer i = 1; i <= vmap.Extent(); ++i) {
        const gp_Pnt p = BRep_Tool::Pnt(TopoDS::Vertex(vmap(i)));
        r.vert_pts.push_back({p.X(), p.Y(), p.Z()});
    }
    if (!BRep_Tool::Degenerated(edge) && BRep_Tool::IsGeometric(edge)) {
        try {
            BRepAdaptor_Curve c(edge);
            const double u0 = c.FirstParameter();
            const double u1 = c.LastParameter();
            const gp_Pnt ps = c.Value(u0);
            const gp_Pnt pe = c.Value(u1);
            const gp_Pnt pm = c.Value(0.5 * (u0 + u1));
            r.start = {ps.X(), ps.Y(), ps.Z()};
            r.end = {pe.X(), pe.Y(), pe.Z()};
            r.mid = {pm.X(), pm.Y(), pm.Z()};
            r.kind = curve_kind_name(c.GetType());
            r.length = GCPnts_AbscissaPoint::Length(c);
        } catch (const Standard_Failure &) {
            if (!r.vert_pts.empty()) {
                r.start = r.vert_pts.front();
                r.end = r.vert_pts.back();
                r.mid = r.start;
            }
            r.kind = "other";
            r.length = 0.0;
        }
    } else if (!r.vert_pts.empty()) {
        r.start = r.vert_pts.front();
        r.end = r.vert_pts.back();
        r.mid = r.start;
    }
    r.key = {shape_id(edge), quant9(r.mid[0]), quant9(r.mid[1]), quant9(r.mid[2]), quant9(r.length)};
    return r;
}

struct RawFace {
    TopoDS_Shape shape;
    GeomKey key;
    std::string surface = "other";
    std::array<double, 3> centroid{0.0, 0.0, 0.0};
    double area = 0.0;
    bool has_plane_normal = false;
    std::array<double, 3> plane_normal{0.0, 0.0, 0.0};
    std::vector<RawEdge> edges;
};

struct RawCell {
    double volume = 0.0;
    std::array<double, 3> centroid{0.0, 0.0, 0.0};
    std::array<double, 6> bbox{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    std::unordered_map<GeomKey, RawEdge, GeomKeyHash> edge_map;
    std::vector<RawFace> faces;
};

// Tessellate a single non-planar face on an isolated copy (thread-safe, zero mutation of caller shapes)
// and sample up to `normal_samples` evenly spaced unit triangle normals.
inline std::vector<std::array<double, 3>> sample_face_normals(const TopoDS_Shape &face_in, int normal_samples) {
    if (normal_samples <= 0 || face_in.IsNull())
        return {};
    TopoDS_Shape shape;
    try {
        shape = BRepBuilderAPI_Copy(face_in, Standard_True, Standard_False).Shape();
    } catch (const Standard_Failure &) {
        return {};
    }
    if (shape.IsNull())
        return {};

    double linear_deflection = 0.0;
    {
        Bnd_Box bb;
        BRepBndLib::Add(shape, bb);
        if (!bb.IsVoid()) {
            Standard_Real xmin, ymin, zmin, xmax, ymax, zmax;
            bb.Get(xmin, ymin, zmin, xmax, ymax, zmax);
            const double dx = xmax - xmin;
            const double dy = ymax - ymin;
            const double dz = zmax - zmin;
            linear_deflection = std::sqrt(dx * dx + dy * dy + dz * dz) * 0.05;
        }
    }
    if (!(linear_deflection > 0.0))
        linear_deflection = 1e-3;

    try {
        BRepMesh_IncrementalMesh(shape, linear_deflection, /*relative=*/Standard_False,
                                 /*angular=*/0.2, /*parallel=*/Standard_False);
    } catch (const Standard_Failure &) {
        return {};
    }

    auto has_tris = [](const TopoDS_Shape &s) {
        for (TopExp_Explorer e(s, TopAbs_FACE); e.More(); e.Next()) {
            TopLoc_Location l;
            const Handle(Poly_Triangulation) t = BRep_Tool::Triangulation(TopoDS::Face(e.Current()), l);
            if (!t.IsNull() && t->NbTriangles() > 0)
                return true;
        }
        return false;
    };
    if (!has_tris(shape)) {
        try {
            ShapeFix_Shape sf(shape);
            sf.Perform();
            const TopoDS_Shape fixed = sf.Shape();
            if (!fixed.IsNull()) {
                shape = fixed;
                BRepMesh_IncrementalMesh(shape, linear_deflection, /*relative=*/Standard_False,
                                         /*angular=*/0.2, /*parallel=*/Standard_False);
            }
        } catch (const Standard_Failure &) {
            return {};
        }
    }

    std::vector<std::array<double, 3>> normals;
    for (TopExp_Explorer exp(shape, TopAbs_FACE); exp.More(); exp.Next()) {
        const TopoDS_Face face = TopoDS::Face(exp.Current());
        TopLoc_Location loc;
        const Handle(Poly_Triangulation) tri = BRep_Tool::Triangulation(face, loc);
        if (tri.IsNull() || tri->NbTriangles() <= 0)
            continue;
        const gp_Trsf trsf = loc.Transformation();
        const bool reversed = (face.Orientation() == TopAbs_REVERSED);
        normals.reserve(normals.size() + static_cast<size_t>(tri->NbTriangles()));
        for (Standard_Integer i = 1; i <= tri->NbTriangles(); ++i) {
            Standard_Integer n1, n2, n3;
            tri->Triangle(i).Get(n1, n2, n3);
            if (reversed)
                std::swap(n2, n3);
            const gp_Pnt p0 = tri->Node(n1).Transformed(trsf);
            const gp_Pnt p1 = tri->Node(n2).Transformed(trsf);
            const gp_Pnt p2 = tri->Node(n3).Transformed(trsf);
            const double ax = p1.X() - p0.X();
            const double ay = p1.Y() - p0.Y();
            const double az = p1.Z() - p0.Z();
            const double bx = p2.X() - p0.X();
            const double by = p2.Y() - p0.Y();
            const double bz = p2.Z() - p0.Z();
            const double nx = ay * bz - az * by;
            const double ny = az * bx - ax * bz;
            const double nz = ax * by - ay * bx;
            const double len = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (len > 0.0)
                normals.push_back({nx / len, ny / len, nz / len});
        }
    }

    const size_t n = normals.size();
    const size_t k = static_cast<size_t>(normal_samples);
    if (n <= k)
        return normals;
    std::vector<std::array<double, 3>> sub;
    sub.reserve(k);
    if (k == 1) {
        sub.push_back(normals[0]);
        return sub;
    }
    const double step = static_cast<double>(n - 1) / static_cast<double>(k - 1);
    for (size_t i = 0; i < k; ++i) {
        sub.push_back(normals[round_half_even_index(static_cast<double>(i) * step, n - 1)]);
    }
    return sub;
}

inline int8_t topabs_to_i8(TopAbs_State st) noexcept {
    switch (st) {
    case TopAbs_IN:
        return 0;
    case TopAbs_OUT:
        return 1;
    case TopAbs_ON:
        return 2;
    default:
        return 3;
    }
}

} // namespace detail

struct VertexRecord {
    int id = 0;
    std::array<double, 3> p{0.0, 0.0, 0.0};
};

struct EdgeRecord {
    int id = 0;
    std::vector<int> verts;
    std::array<double, 3> mid{0.0, 0.0, 0.0};
    std::array<double, 3> start{0.0, 0.0, 0.0};
    std::array<double, 3> end{0.0, 0.0, 0.0};
    std::string kind = "other";
    double length = 0.0;
};

struct FaceRecord {
    int id = 0;
    std::vector<int> edges;
    std::string surface = "other";
    std::array<double, 3> centroid{0.0, 0.0, 0.0};
    double area = 0.0;
    bool has_normal = false;
    std::array<double, 3> normal{0.0, 0.0, 0.0};
    bool has_normals = false;
    std::vector<std::array<double, 3>> normals;
};

struct CellRecord {
    int id = 0;
    std::vector<int> faces;
    std::array<double, 3> centroid{0.0, 0.0, 0.0};
    std::array<double, 6> bbox{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double volume = 0.0;
    // Aligned with `faces`: probes[j] = {inside(c0 + eps*n0), inside(c0 - eps*n0)}.
    std::vector<std::array<bool, 2>> probes;
};

struct TopologyResult {
    std::vector<VertexRecord> vertices;
    std::vector<EdgeRecord> edges;
    std::vector<FaceRecord> faces;
    std::vector<CellRecord> cells;
    // Dense, aligned with `edges`: edge_shapes[eid] is the OCCT edge for edge `eid`.
    std::vector<TopoDS_Shape> edge_shapes;
};

// Extract the shared topology of `shapes` (matching ada.hexpipe/cell-topology@1).
inline TopologyResult extract_cell_topology(const std::vector<TopoDS_Shape> &shapes, const std::vector<int> &ids,
                                            double probe_rel = 1e-4, int normal_samples = 16, int threads = 0) {
    const size_t n = shapes.size();
    if (ids.size() != n)
        throw std::invalid_argument("extract_cell_topology: ids length must match shapes length");
    for (size_t i = 0; i < n; ++i) {
        if (shapes[i].IsNull())
            throw std::invalid_argument("extract_cell_topology: null shape at index " + std::to_string(i));
    }

    TopologyResult out;
    if (n == 0)
        return out;

    // Phase 1 (parallel, read-only on OCCT shapes): per-cell mass props, edges, faces.
    std::vector<detail::RawCell> raw(n);
    detail::parallel_for_items(n, threads, [&](size_t ci) {
        const TopoDS_Shape &cell = shapes[ci];
        detail::RawCell &rc = raw[ci];

        GProp_GProps vprops;
        BRepGProp::VolumeProperties(cell, vprops);
        rc.volume = vprops.Mass();
        const gp_Pnt vc = vprops.CentreOfMass();
        rc.centroid = {vc.X(), vc.Y(), vc.Z()};

        Bnd_Box bb;
        BRepBndLib::AddOptimal(cell, bb, /*useTriangulation=*/Standard_False, /*useShapeTolerance=*/Standard_False);
        if (bb.IsVoid())
            BRepBndLib::Add(cell, bb, /*useTriangulation=*/Standard_False);
        if (!bb.IsVoid()) {
            Standard_Real xmin, ymin, zmin, xmax, ymax, zmax;
            bb.Get(xmin, ymin, zmin, xmax, ymax, zmax);
            rc.bbox = {xmin, ymin, zmin, xmax, ymax, zmax};
        }

        TopTools_IndexedMapOfShape emap;
        TopExp::MapShapes(cell, TopAbs_EDGE, emap);
        rc.edge_map.reserve(static_cast<size_t>(emap.Extent()));
        for (Standard_Integer ei = 1; ei <= emap.Extent(); ++ei) {
            detail::RawEdge re = detail::extract_raw_edge(TopoDS::Edge(emap(ei)));
            const detail::GeomKey ek = re.key;
            rc.edge_map.emplace(ek, std::move(re));
        }

        TopTools_IndexedMapOfShape fmap;
        TopExp::MapShapes(cell, TopAbs_FACE, fmap);
        rc.faces.reserve(static_cast<size_t>(fmap.Extent()));
        for (Standard_Integer fi = 1; fi <= fmap.Extent(); ++fi) {
            const TopoDS_Face face = TopoDS::Face(fmap(fi));
            detail::RawFace rf;
            rf.shape = face;

            GProp_GProps sprops;
            BRepGProp::SurfaceProperties(face, sprops);
            rf.area = sprops.Mass();
            const gp_Pnt fc = sprops.CentreOfMass();
            rf.centroid = {fc.X(), fc.Y(), fc.Z()};

            try {
                BRepAdaptor_Surface surf(face, Standard_True);
                const GeomAbs_SurfaceType st = surf.GetType();
                rf.surface = detail::surface_kind_name(st);
                if (st == GeomAbs_Plane) {
                    const gp_Pln pln = surf.Plane();
                    const gp_Dir nrm = pln.Axis().Direction();
                    rf.has_plane_normal = true;
                    rf.plane_normal = {nrm.X(), nrm.Y(), nrm.Z()};
                }
            } catch (const Standard_Failure &) {
                rf.surface = "other";
            }

            rf.key = {detail::shape_id(face), detail::quant9(rf.centroid[0]), detail::quant9(rf.centroid[1]),
                      detail::quant9(rf.centroid[2]), detail::quant9(rf.area)};

            TopTools_IndexedMapOfShape femap;
            TopExp::MapShapes(face, TopAbs_EDGE, femap);
            rf.edges.reserve(static_cast<size_t>(femap.Extent()));
            for (Standard_Integer fei = 1; fei <= femap.Extent(); ++fei) {
                rf.edges.push_back(detail::extract_raw_edge(TopoDS::Edge(femap(fei))));
            }
            rc.faces.push_back(std::move(rf));
        }
    });

    // Phase 2 (serial, deterministic cell order 0..n-1): deduplicate vertices, edges, faces.
    std::unordered_map<detail::VertexKey, int, detail::VertexKeyHash> vkey_map;
    std::unordered_map<detail::GeomKey, int, detail::GeomKeyHash> ekey_map;
    std::unordered_map<detail::GeomKey, int, detail::GeomKeyHash> fkey_map;

    auto get_or_add_vertex = [&](const std::array<double, 3> &p) -> int {
        const detail::VertexKey vk = detail::vertex_key(p);
        auto it = vkey_map.find(vk);
        if (it != vkey_map.end())
            return it->second;
        const int vid = static_cast<int>(out.vertices.size());
        vkey_map.emplace(vk, vid);
        out.vertices.push_back(VertexRecord{vid, p});
        return vid;
    };

    std::vector<std::pair<int, TopoDS_Shape>> non_planar_faces;
    out.cells.resize(n);

    for (size_t ci = 0; ci < n; ++ci) {
        const detail::RawCell &rc = raw[ci];
        CellRecord &cell_rec = out.cells[ci];
        cell_rec.id = ids[ci];
        cell_rec.centroid = rc.centroid;
        cell_rec.bbox = rc.bbox;
        cell_rec.volume = rc.volume;
        cell_rec.faces.reserve(rc.faces.size());

        for (const detail::RawFace &rf : rc.faces) {
            auto fit = fkey_map.find(rf.key);
            int fid = -1;
            if (fit == fkey_map.end()) {
                fid = static_cast<int>(out.faces.size());
                fkey_map.emplace(rf.key, fid);

                std::vector<int> fe;
                fe.reserve(rf.edges.size());
                for (const detail::RawEdge &fedge : rf.edges) {
                    const auto hit_it = rc.edge_map.find(fedge.key);
                    const detail::RawEdge &src = (hit_it != rc.edge_map.end()) ? hit_it->second : fedge;

                    auto eit = ekey_map.find(src.key);
                    int eid = -1;
                    if (eit == ekey_map.end()) {
                        std::vector<int> vp;
                        vp.reserve(src.vert_pts.size());
                        for (const auto &pt : src.vert_pts)
                            vp.push_back(get_or_add_vertex(pt));
                        if (vp.size() == 2) {
                            if (detail::dist2(out.vertices[static_cast<size_t>(vp[1])].p, src.start) <
                                detail::dist2(out.vertices[static_cast<size_t>(vp[0])].p, src.start)) {
                                std::swap(vp[0], vp[1]);
                            }
                        }
                        eid = static_cast<int>(out.edges.size());
                        ekey_map.emplace(src.key, eid);
                        EdgeRecord er;
                        er.id = eid;
                        if (!vp.empty())
                            er.verts = {vp.front(), vp.back()};
                        er.mid = src.mid;
                        er.start = src.start;
                        er.end = src.end;
                        er.kind = src.kind;
                        er.length = src.length;
                        out.edges.push_back(std::move(er));
                        out.edge_shapes.push_back(src.shape);
                    } else {
                        eid = eit->second;
                    }
                    fe.push_back(eid);
                }

                FaceRecord fr;
                fr.id = fid;
                fr.edges = std::move(fe);
                fr.surface = rf.surface;
                fr.centroid = rf.centroid;
                fr.area = rf.area;
                if (rf.surface == "plane" && rf.has_plane_normal) {
                    fr.has_normal = true;
                    fr.normal = rf.plane_normal;
                } else {
                    non_planar_faces.emplace_back(fid, rf.shape);
                }
                out.faces.push_back(std::move(fr));
            } else {
                fid = fit->second;
            }
            cell_rec.faces.push_back(fid);
        }
    }

    // Phase 3a (parallel over distinct non-planar faces): sample triangle normals on isolated copies.
    if (!non_planar_faces.empty()) {
        std::vector<std::vector<std::array<double, 3>>> sampled(non_planar_faces.size());
        detail::parallel_for_items(non_planar_faces.size(), threads, [&](size_t i) {
            sampled[i] = detail::sample_face_normals(non_planar_faces[i].second, normal_samples);
        });
        for (size_t i = 0; i < non_planar_faces.size(); ++i) {
            if (!sampled[i].empty()) {
                FaceRecord &fr = out.faces[static_cast<size_t>(non_planar_faces[i].first)];
                fr.normal = sampled[i][0];
                fr.has_normal = true;
                fr.normals = std::move(sampled[i]);
                fr.has_normals = true;
            }
        }
    }

    // Phase 3b (parallel per cell): classify [c0 + eps*n0, c0 - eps*n0] using canonical face normals.
    detail::parallel_for_items(n, threads, [&](size_t ci) {
        CellRecord &cell_rec = out.cells[ci];
        const size_t nf = cell_rec.faces.size();
        cell_rec.probes.resize(nf, {false, false});
        if (nf == 0)
            return;

        const double dx = cell_rec.bbox[3] - cell_rec.bbox[0];
        const double dy = cell_rec.bbox[4] - cell_rec.bbox[1];
        const double dz = cell_rec.bbox[5] - cell_rec.bbox[2];
        const double eps = probe_rel * std::sqrt(dx * dx + dy * dy + dz * dz);

        // The classifier calls a point within the tolerance of a face ON it, which counts as inside below.
        // A small step needs a smaller tolerance, or both probes land on the face. (A face's own
        // tolerance plays no part; only those of the vertices and edges do.)
        constexpr double kTol = 1e-7;
        double reach = 0.0;
        for (const double x : cell_rec.bbox)
            reach = std::max(reach, std::abs(x));
        // A centroid is rounded at the size of its coordinates, so a step of a few such errors has no side.
        const bool step_is_real = std::abs(eps) > 10.0 * std::numeric_limits<double>::epsilon() * reach;
        const bool small_step = step_is_real && 0.1 * std::abs(eps) < kTol;

        // Small steps are classified about the cell's own centre: intersecting a line with a cylinder or
        // cone far from the origin loses more digits than such a step has.
        gp_Vec to_origin(0.0, 0.0, 0.0);
        TopoDS_Shape centred = shapes[ci];
        if (small_step) {
            to_origin =
                gp_Vec(-(cell_rec.bbox[0] + 0.5 * dx), -(cell_rec.bbox[1] + 0.5 * dy), -(cell_rec.bbox[2] + 0.5 * dz));
            gp_Trsf shift;
            shift.SetTranslation(to_origin);
            centred.Move(TopLoc_Location(shift));
        }

        BRepClass3d_SolidClassifier clf;
        bool loaded_centred = false;
        for (size_t j = 0; j < nf; ++j) {
            // A face without a normal (none could be sampled) is classified at its centroid only, so
            // its two values are equal; the missing normal in its record tells it from a probed one.
            const FaceRecord &fr = out.faces[static_cast<size_t>(cell_rec.faces[j])];
            std::array<double, 3> n0 = fr.has_normal ? fr.normal : std::array<double, 3>{0.0, 0.0, 0.0};
            const double nlen = std::sqrt(n0[0] * n0[0] + n0[1] * n0[1] + n0[2] * n0[2]);
            if (nlen > 0.0) {
                n0[0] /= nlen;
                n0[1] /= nlen;
                n0[2] /= nlen;
            }
            // Loaded anew when the kind changes: the classifier starts from the line of its last point.
            const bool small = small_step && fr.has_normal;
            if (j == 0 || small != loaded_centred)
                clf.Load(small ? centred : shapes[ci]);
            loaded_centred = small;
            const double tol = small ? 0.1 * std::abs(eps) : kTol;
            std::array<double, 3> c0 = fr.centroid;
            if (small)
                c0 = {c0[0] + to_origin.X(), c0[1] + to_origin.Y(), c0[2] + to_origin.Z()};

            clf.Perform(gp_Pnt(c0[0] + eps * n0[0], c0[1] + eps * n0[1], c0[2] + eps * n0[2]), tol);
            const TopAbs_State s_plus = clf.State();
            const bool in_plus = (s_plus == TopAbs_IN || s_plus == TopAbs_ON);

            clf.Perform(gp_Pnt(c0[0] - eps * n0[0], c0[1] - eps * n0[1], c0[2] - eps * n0[2]), tol);
            const TopAbs_State s_minus = clf.State();
            const bool in_minus = (s_minus == TopAbs_IN || s_minus == TopAbs_ON);

            cell_rec.probes[j] = {in_plus, in_minus};
        }
    });

    return out;
}

// Batched parallel point-in-solid classification.
// Returns TopAbs_State int8 codes per solid: IN=0, OUT=1, ON=2, UNKNOWN=3.
inline std::vector<std::vector<int8_t>>
classify_points_batch(const std::vector<TopoDS_Shape> &solids,
                      const std::vector<std::vector<std::array<double, 3>>> &point_lists, double tol = 1e-7,
                      int threads = 0) {
    const size_t n = solids.size();
    if (point_lists.size() != n)
        throw std::invalid_argument("classify_points_batch: solids and point_lists lengths must match");
    for (size_t i = 0; i < n; ++i) {
        if (solids[i].IsNull())
            throw std::invalid_argument("classify_points_batch: null solid at index " + std::to_string(i));
    }

    std::vector<std::vector<int8_t>> out(n);
    detail::parallel_for_items(n, threads, [&](size_t i) {
        const auto &pts = point_lists[i];
        auto &states = out[i];
        states.resize(pts.size());
        if (pts.empty())
            return;
        BRepClass3d_SolidClassifier clf;
        clf.Load(solids[i]);
        for (size_t j = 0; j < pts.size(); ++j) {
            const auto &p = pts[j];
            clf.Perform(gp_Pnt(p[0], p[1], p[2]), tol);
            states[j] = detail::topabs_to_i8(clf.State());
        }
    });
    return out;
}

} // namespace adacpp::cell_topo

#endif // ADACPP_CAD_CELL_TOPOLOGY_H
