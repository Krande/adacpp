// NGEOM libtess2 tessellator — OCC-free: all surface evaluation goes through the neutral types.
//
// ATTRIBUTION: this whole NGEOM libtess2 path is a C++ port of step2glb
// (https://github.com/vegarringdal/step2glb), an open-source (MIT) Rust STEP->GLB
// converter. Comments throughout this path cite the original Rust module/function
// names (tessellate.rs, geom.rs, model.rs, mesh.rs, ...) purely as provenance for
// the algorithm being mirrored.
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "../MeshType.h"
#include "ngeom_tess_track.h"
#include "ngeom_topology.h"

namespace adacpp::ngeom {

// A solid of fewer faces is always meshed as a whole: never in slices of its faces, nor by several threads.
inline constexpr size_t SLICED_FACES = 64;

struct TessParams {
    double deflection = 0.0;          // chord tolerance for boundary discretization (0 => auto)
    double max_angle = 0.35;          // ~20 deg, max turn between boundary samples
    int threads = 1;                  // >1 tessellates a root's faces across a thread pool. Default 1
                                      // (serial) so callers already parallelising across roots/solids
                                      // (the STEP->GLB process pool) don't oversubscribe; a single
                                      // whole-model call (merge-preview generate) opts into all cores.
    bool weld = true;                 // weld coincident vertices + rebuild a shared index buffer with crease-angle
                                      // smooth normals (ngeom_weld.h) per root, turning the flat-shaded triangle
                                      // soup into a compact indexed mesh (matches OCC density). Off => raw soup.
    double model_scale = 0.0;         // model bbox diagonal (world units). 0 => OFF: the fixed max_angle
                                      // governs every surface (explicit-global-angle mode). >0 => ADAPTIVE:
                                      // the angular ceiling is relaxed for surfaces whose radius is small
                                      // relative to model_scale (imperceptible facets), so dense assemblies
                                      // of tiny curved features (bolts/pins) don't blow the triangle budget
                                      // while large visible surfaces keep the fine max_angle.
    bool capture_face_ranges = false; // record per-face triangle ranges (TessMesh::face_ranges) so the
                                      // GLB writer can emit clickable per-face regions. Opt-in (bloats
                                      // the output) and forces serial face tessellation for stable
                                      // face-order ranges. Off => no per-face bookkeeping.
    bool whole_solids = true;         // a root has all faces of its solid; false for a slice of them
    // Which tessellation track runs (ngeom_tess_track.h), plus each track's own options. Defaults
    // are today's behaviour, byte-for-byte. Each opts struct is read only on its own track. All POD,
    // so TessParams stays trivially copyable for the per-root/per-face copies.
    TessTrack track = TessTrack::Libtess2;
    Libtess2Opts libtess2;
    CdtOpts cdt;
};

struct TessMesh {
    std::vector<float> positions;  // flat xyz (3 per vertex)
    std::vector<uint32_t> indices; // flat (3 per triangle)
    std::vector<float> normals;    // flat xyz (3 per vertex, parallel to positions)
    // per source root: triangle-index range + vertex range (maps to adacpp GroupReference)
    struct Group {
        std::string id;
        uint32_t first_index = 0;  // flat index into `indices`
        uint32_t index_count = 0;  // number of indices (3 * triangles)
        uint32_t first_vertex = 0; // flat vertex index into `positions`/3
        uint32_t vertex_count = 0;
    };
    std::vector<Group> groups;
    // Per-face triangle range within `indices` — populated only when TessParams.capture_face_ranges
    // is set (clickable per-face regions). `first_index` is relative to this mesh; the GLB writer
    // re-bases it against the owning solid's draw range.
    struct FaceRange {
        uint32_t first_index = 0; // flat index into `indices`
        uint32_t index_count = 0; // number of indices (3 * triangles)
        int64_t face_id = 0;      // source entity id (STEP/IFC #id), 0 if unknown
        uint32_t face_seq = 0;    // 0-based face position within the solid
        // Per-face presentation colour (from FaceSurfaceN, STEP per-face styling). has_color=false =>
        // the face inherits the owning solid's base colour. Carried through so the GLB writer can split
        // a solid into one primitive/material per distinct face colour (merge-by-colour at face level).
        bool has_color = false;
        float cr = 0.5f, cg = 0.5f, cb = 0.5f, ca = 1.0f;
    };
    std::vector<FaceRange> face_ranges;
    // Primitive topology of `indices`: TRIANGLES for solids/faces, LINES for curve-only bodies
    // (index pairs). A single stream blob is one root, so it is homogeneous.
    MeshType mesh_type = MeshType::TRIANGLES;
};

// Tessellate one neutral face, appending into `out`. Returns true if it produced triangles.
bool tessellate_face(const FaceSurfaceN &face, const TessParams &tp, TessMesh &out);

// Per-conversion tessellation-health counters (thread-safe across the face/root pools): a face that
// carries a real trim boundary but fails to produce triangles is silently DROPPED geometry — the class
// of bug that otherwise only shows up on visual inspection. Reset before a conversion, read after, so
// the streaming entry points can report a dropped-face count for the audit to flag.
std::uint64_t tess_dropped_faces();
std::uint64_t tess_total_faces();
// Faces that tessellated but covered < half their expected surface area (a partial fill / hole) —
// present-but-incomplete geometry the zero-triangle dropped count can't catch.
std::uint64_t tess_suspect_faces();
// Dropped-face count split by kernel surface-kind token ("plane","cyl","cone","sphere","torus",
// "bspline","extrusion","revolution","?"), or by why the reader gave the face no surface
// ("surface:<type>", see LeftOutReasons). Only nonzero buckets are returned. Lets the audit bucket dropped geometry by
// surface type automatically.
std::vector<std::pair<std::string, std::uint64_t>> tess_dropped_by_surface();
// The full "[GEOMHEALTH-JSON]" payload body (no marker prefix / newline): the dropped/suspect/total
// counts plus the per-surface-type drop breakdown, as one JSON object. Shared by the STEP/IFC stream
// entry points so the shape stays identical across every conversion path. `edges_straightened`: what the reader
// counted (StraightEdges::counts()), in there only if there are any.
std::string tess_geomhealth_json(const std::map<std::string, long> &edges_straightened = {});
// That line on stderr, unless it has nothing to tell.
void report_geomhealth(const std::map<std::string, long> &edges_straightened = {});
void reset_tess_face_stats();
// The loops on tori that the readers turned, or left as unclear, in the bodies that were meshed (NgeomRoot::loops).
TurnedLoops tess_turned_loops();
void count_turned_loops(const TurnedLoops &n);

// Tessellate a whole decoded document (all roots), one TessMesh with a Group per root.
TessMesh tessellate_doc(const NgeomDoc &doc, const TessParams &tp);

// ---- standalone planar triangulation ---------------------------------------------------------
// The face pipeline above always arrives through a Surface. Callers holding a plain planar polygon
// (a swept profile's cap, a cross-section outline) want the same libtess2 machinery — including the
// shrunk-hole retry — without inventing a surface to hang it on.
struct PolyTriangulation {
    // libtess2 may introduce intersection vertices, so this is NOT necessarily the input points.
    std::vector<std::array<double, 2>> verts;
    std::vector<std::array<uint32_t, 3>> tris;
    bool ok = false;
};

// Triangulate a planar polygon in its own 2D coordinates. loops[0] is the outer boundary; any
// further loops are holes. Winding is irrelevant — the odd-winding rule classifies nesting, so a
// hole need not be counter-wound. Retries with shrunk holes when a hole touches the outer
// boundary, exactly as the face path does.
PolyTriangulation triangulate_polygon_with_holes(const std::vector<std::vector<std::array<double, 2>>> &loops);

// Constrained-Delaunay (detria) triangulation of a planar polygon with holes. Unlike the libtess2
// path above, the vertex set is EXACTLY the input: loop vertices in input order (loop 0, then each
// hole), constraint edges never split, no Steiner or intersection points. A self-intersecting
// boundary, a vertex on another edge, or a hole outside the outline is an error, not a repair.
//
// loops[0] is the outer boundary; further loops are holes. Winding is irrelevant. Loops are
// implicitly closed; a trailing point equal to the first is dropped (so it is NOT in `verts`).
// Triangles cover the polygon minus its holes and are all CCW (positive signed area).
// Fail-soft: ok=false and `error` says why (fewer than 3 points, non-finite coordinates, all
// collinear, duplicate points, intersecting constraints, ...).
struct CdtPolyTriangulation {
    std::vector<std::array<double, 2>> verts;
    std::vector<std::array<uint32_t, 3>> tris;
    bool ok = false;
    std::string error;
};
CdtPolyTriangulation triangulate_polygon_cdt(const std::vector<std::vector<std::array<double, 2>>> &loops);

} // namespace adacpp::ngeom
