#include "ngeom_tessellate.h"

#include <algorithm>
#include <atomic>
#include <thread>
#include <array>
#include <cmath>
#include <cstdio>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <string>
#include <utility>
#include <vector>

#include "ngeom_boolean.h" // OCC-free CSG (Manifold) for boolean roots
#include "ngeom_bspline.h"
#include "ngeom_weld.h" // vertex weld + crease-angle smooth normals (per root)
#include "ngeom_surfaces.h"
#include "detria.hpp"   // vendored constrained Delaunay (the `cdt` track)
#include "tesselator.h" // vendored libtess2 (fails soft via setjmp/longjmp -> tessTesselate
                        // returns 0 on any sweep error; no panic to guard against, unlike the original wasm build)

// 1:1 port of crates/core/src/tessellate.rs onto the OCC-free neutral geometry layer.
// Function names and logic mirror the Rust source so the two tessellators stay in lockstep; any
// remaining divergence localizes to the parsing/serialization stage that feeds this layer.
namespace adacpp::ngeom {

using Uv = std::array<double, 2>;
using Tri = std::array<uint32_t, 3>;

namespace {

constexpr double INF = std::numeric_limits<double>::infinity();
const bool FDBG = std::getenv("NGEOM_FDBG") != nullptr;
// NGEOM_TESSDBG: step-by-step tess-path logging (surface params, path, grid dims, pre/post-refine
// triangle counts, all tess params) — for head-to-head comparison with the reference tessellator's face-debug dump.
const bool TESSDBG = std::getenv("NGEOM_TESSDBG") != nullptr;

// ADA_BAND_DEBUG: per-band arc-length loft diagnostics (periodic tube bands). Prints, for each band,
// the two rings' sizes and the max cross-ring arc-length skew of BOTH the new aligned loft AND the
// legacy libtess2 monotone triangulation (run side by side), so the de-twist is measurable from one
// binary. A small loft skew (~one segment) vs a large legacy skew (drift toward ~0.5) IS the twist.
const bool BANDDBG = std::getenv("ADA_BAND_DEBUG") != nullptr;
// ADA_BAND_LEGACY: force the pre-fix polygon+libtess2 band path (the twisting one). Escape hatch and
// A/B lever; the arc-length loft is the default.
const bool BAND_LEGACY = std::getenv("ADA_BAND_LEGACY") != nullptr;
// Source entity id of the face currently being tessellated, for targeted band debug. Thread-local so
// the parallel face pool cannot interleave; set once per face in tessellate_face.
thread_local int64_t g_cur_face_id = 0;

// Face-merge batch size for the huge single-root face-parallel path (tessellate_one_root). The
// per-face local meshes are held resident until merged; on a 61k-face monster solid the full
// locals[] is a SECOND complete copy of the solid's soup (~0.5 GB with normals), inflating that
// root's transient peak. Processing faces in BATCHES caps the resident local meshes to one batch,
// keeping the merge byte-identical (same face-order append). Defensive memory hygiene — measurably
// trims the face-parallel merge transient, though it is not the dominant term in the 469826 case.
// ADA_TESS_FACE_MERGE_BATCH: batch size (default 4096); 0 disables batching (old all-at-once path).
inline size_t tess_face_merge_batch() {
    if (const char *e = std::getenv("ADA_TESS_FACE_MERGE_BATCH")) {
        char *end = nullptr;
        long v = std::strtol(e, &end, 10);
        if (end != e && v >= 0)
            return (size_t) v;
    }
    return 4096;
}

// ---- diagnostics (env-gated) ----------------------------------------------------------------
// Stable surface-kind tokens, indexed by surf_kind_index. Kept in lockstep with that function so the
// per-surface-type drop counters (g_dropped_by_kind) and surf_kind() share one vocabulary.
constexpr int kNumSurfKinds = 9;
inline const char *const *surf_kind_names() {
    static const char *const names[kNumSurfKinds] = {"plane",   "cyl",       "cone",       "sphere", "torus",
                                                     "bspline", "extrusion", "revolution", "?"};
    return names;
}
int surf_kind_index(const Surface &s) {
    if (dynamic_cast<const PlaneSurface *>(&s))
        return 0;
    if (dynamic_cast<const CylinderSurface *>(&s))
        return 1;
    if (dynamic_cast<const ConeSurface *>(&s))
        return 2;
    if (dynamic_cast<const SphereSurface *>(&s))
        return 3;
    if (dynamic_cast<const TorusSurface *>(&s))
        return 4;
    if (dynamic_cast<const BSplineSurface *>(&s))
        return 5;
    if (dynamic_cast<const LinearExtrusionSurface *>(&s))
        return 6;
    if (dynamic_cast<const RevolutionSurface *>(&s))
        return 7;
    return 8;
}
[[maybe_unused]] const char *surf_kind(const Surface &s) {
    return surf_kind_names()[surf_kind_index(s)];
}

// ---- UV-inversion residual diagnostic (ADA_TESS_DIAG=<path.csv>) -----------------------------
//
// Measures, per face, how far each boundary point lands from the surface after the UV round-trip:
// r = |surf.point(surf.uv(p)) - p|. This decides whether the shared-edge crack is a real
// surface-vs-edge gap or an inversion bug, and the two have opposite fixes.
//
// The quadric arm is the CONTROL: quadrics invert in closed form, so a large quadric residual
// cannot be numerical — it would mean the boundary genuinely doesn't lie on its surface. B-spline /
// revolution / extrusion invert iteratively and are the suspects (bspline_invert always returns
// true; newton_uv validates with an ABSOLUTE 1e-6).
//
// Off by default and observation-only — it never changes a tessellation decision.
struct TessDiag {
    std::FILE *fh = nullptr;
    std::mutex mu;
    ~TessDiag() {
        if (fh)
            std::fclose(fh);
    }
};

TessDiag &tess_diag() {
    static TessDiag d;
    return d;
}

const char *tess_diag_path() {
    static const char *p = std::getenv("ADA_TESS_DIAG");
    return (p && *p) ? p : nullptr;
}

const bool DIAG = tess_diag_path() != nullptr;

// Per-face accumulator: one row per face, so a 300k-face model stays a manageable CSV.
struct FaceDiag {
    std::vector<double> r;     // residual per boundary point (model units)
    size_t n_uv_fail = 0;      // surf.uv() returned false
    size_t n_collapsed = 0;    // ...and the handler collapsed point i onto i-1 (Defect 2 fired)
    const char *path = "?";    // which branch of face_to_mesh took the face
    double emitted_area = 0;   // 3D area actually tessellated for this face
    double expected_area = 0;  // expected trimmed surface area (region-fill faces only)
    bool has_coverage = false; // expected_area is meaningful (not a winding/periodic face)
    size_t n_tris = 0;         // triangles emitted for this face (characterization)
};

// thread_local: DIAG forces threads=1 (see tessellate_one_root), but a stray parallel caller must
// not interleave two faces' points into one row.
FaceDiag &face_diag() {
    static thread_local FaceDiag d;
    return d;
}

void diag_set_path(const char *p) {
    if (DIAG)
        face_diag().path = p;
}

// Per-face coverage health (always on, independent of DIAG): the expected trimmed surface area of a
// region-fill face, set by face_to_mesh from the UV loops, read back by tessellate_face to compare
// against the area actually emitted. Catches PARTIAL tessellation (a self-intersecting UV loop that
// tess2 fills only halfway -> a hole the zero-triangle drop counter never sees), which is the gap
// the drop counter alone leaves open. has_expected is false for winding/periodic faces, whose UV-loop
// area is not the face area, so they never false-flag.
struct FaceHealth {
    double expected_area = 0;
    bool has_expected = false;
};
FaceHealth &face_health() {
    static thread_local FaceHealth h;
    return h;
}

double pct(std::vector<double> &v, double q) {
    if (v.empty())
        return 0.0;
    size_t k = (size_t) (q * (double) (v.size() - 1));
    std::nth_element(v.begin(), v.begin() + k, v.end());
    return v[k];
}

void diag_flush_face(const Surface &surf, int64_t face_id, uint32_t face_seq, double model_scale) {
    if (!DIAG)
        return;
    FaceDiag &d = face_diag();
    TessDiag &t = tess_diag();
    std::lock_guard<std::mutex> lk(t.mu);
    if (!t.fh) {
        t.fh = std::fopen(tess_diag_path(), "w");
        if (!t.fh)
            return;
        std::fprintf(t.fh, "face_seq,face_id,surf_kind,is_quadric,path_taken,n_bpts,n_uv_fail,n_collapsed,"
                           "r_p50,r_p95,r_max,r_rel_p50,r_rel_p95,r_rel_max,approx_size,model_scale,"
                           "emitted_area,expected_area,coverage,n_tris\n");
    }
    double sz = std::max(surf.approx_size(), 1.0);
    double p50 = pct(d.r, 0.50), p95 = pct(d.r, 0.95);
    double mx = d.r.empty() ? 0.0 : *std::max_element(d.r.begin(), d.r.end());
    double coverage = (d.has_coverage && d.expected_area > 1e-12) ? d.emitted_area / d.expected_area : -1.0;
    std::fprintf(t.fh, "%u,%lld,%s,%d,%s,%zu,%zu,%zu,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.6g,%.6g,%.4g,%zu\n",
                 face_seq, (long long) face_id, surf_kind(surf), (int) surf.is_quadric(), d.path, d.r.size(),
                 d.n_uv_fail, d.n_collapsed, p50, p95, mx, p50 / sz, p95 / sz, mx / sz, sz, model_scale, d.emitted_area,
                 d.has_coverage ? d.expected_area : -1.0, coverage, d.n_tris);
    d = FaceDiag{};
}

// ---- refinement profile (ADA_TESS_EDGEPROF=1) -----------------------------------------------
// Reports where tessellation time actually goes. Two findings this settled, kept here because the
// numbers keep being needed:
//   * build_loops3d (edge discretization) is 0.4% of tessellate_doc, and each edge is discretized
//     exactly 2.00x (once per adjacent face). So sharing/caching edge discretization funds nothing
//     -- which is why the planned per-root edge cache was cancelled.
//   * refine passes x tris-scanned is what the boundary freeze inflates (1431 passes / 949k tris
//     scanned vs 812 / 578k unfrozen, for 3.7% more marks). Time tracks tris-scanned almost
//     exactly, which is how WatertightOpts::converged_frac was found.
const bool EDGEPROF = std::getenv("ADA_TESS_EDGEPROF") != nullptr;
std::atomic<uint64_t> g_loops3d_ns{0};
std::atomic<uint64_t> g_tess_ns{0};
std::atomic<uint64_t> g_passes{0};
std::atomic<uint64_t> g_marks{0};
std::atomic<uint64_t> g_scanned{0};
std::atomic<uint64_t> g_conform_ok{0};    // conforming grid applied
std::atomic<uint64_t> g_conform_bail{0};  // ...bailed on the blow-up guard
std::atomic<uint64_t> g_conform_lines{0}; // total conformed lines emitted
std::atomic<uint64_t> g_conform_want{0};  // total lines the loop WANTED

// distinctive surface params, so a face can be matched to the reference output by geometry
void log_surf_params(const Surface &s) {
    if (const auto *c = dynamic_cast<const CylinderSurface *>(&s))
        std::fprintf(stderr, " r=%.3f o=(%.1f,%.1f,%.1f)", c->r, c->f.o.x, c->f.o.y, c->f.o.z);
    else if (const auto *c = dynamic_cast<const ConeSurface *>(&s))
        std::fprintf(stderr, " r0=%.3f semi=%.4f", c->r0, c->semi_angle);
    else if (const auto *c = dynamic_cast<const SphereSurface *>(&s))
        std::fprintf(stderr, " r=%.3f", c->r);
    else if (const auto *c = dynamic_cast<const TorusSurface *>(&s))
        std::fprintf(stderr, " R=%.3f r=%.3f", c->R, c->r);
    else if (const auto *b = dynamic_cast<const BSplineSurface *>(&s))
        std::fprintf(stderr, " nu=%d nv=%d deg=(%d,%d) rational=%d size=%.2f", b->nu, b->nv, b->u_degree, b->v_degree,
                     (int) !b->weights.empty(), b->size());
}

// ---- local origin of a boolean root ---------------------------------------------------
// TessMesh positions are float32, and the mesh boolean (Manifold) sizes its merge/collapse tolerance
// from the largest coordinate it is handed. A solid a few hundred metres from the origin therefore
// reached the boolean with ~1e-4 of float noise AND a tolerance large enough to collapse the short
// chords of a small fillet: measured on a rounded hollow section cut by a half space, 0.7 mm off-plane
// at ~500 m and +22% volume with the fillet faces gone at ~5 km. So a boolean root is meshed about a
// local origin near itself (tessellate_one_root sets it, tessellate_doc moves the result back): every
// surface evaluation stays in double world coordinates, only the float32 store and everything
// downstream of it (the boolean, the weld) see small numbers.
//
// Only booleans: every other root is evaluated in double and rounded to float32 once, which is
// already the nearest float to the exact point -- a detour through a local origin could only round
// twice, and would let a root split into face slices (huge_root_tess.h) round its shared seam
// vertices differently per slice. 0 => nothing is subtracted (byte-identical to before).
inline Vec3 &tls_origin() {
    static thread_local Vec3 o{0, 0, 0};
    return o;
}

// ---- mesh accumulator with checkpoint/rollback (TriMesh) ----------------------------
class RoundPart;

// What the face just meshed says to the rest of its solid, and what the solid asks of a face (tessellate_one_root).
struct FaceNotes {
    bool repaired = false;     // mesh_round_face made it: it ends at the points of its own edges
    bool band = false;         // emit_band_loft made it: new points may lie on its border
    bool any_part = false;     // none of its paths made the part its loops bound
    bool keep_borders = false; // asked: a band without new points on its border
};
FaceNotes &face_notes() {
    static thread_local FaceNotes n;
    return n;
}

struct Mesh {
    TessMesh &m;
    RoundPart *part = nullptr; // what the triangles are held against, where set
    explicit Mesh(TessMesh &mm) : m(mm) {}
    uint32_t base() const {
        return (uint32_t) (m.positions.size() / 3);
    }
    void push_vertex(const Vec3 &p, const Vec3 &n) {
        const Vec3 &o = tls_origin();
        m.positions.push_back((float) (p.x - o.x));
        m.positions.push_back((float) (p.y - o.y));
        m.positions.push_back((float) (p.z - o.z));
        m.normals.push_back((float) n.x);
        m.normals.push_back((float) n.y);
        m.normals.push_back((float) n.z);
    }
    void push_index(uint32_t i) {
        m.indices.push_back(i);
    }
    std::array<size_t, 2> checkpoint() const {
        return {m.positions.size(), m.indices.size()};
    }
    void rollback(const std::array<size_t, 2> &cp) {
        m.positions.resize(cp[0]);
        m.normals.resize(cp[0]);
        m.indices.resize(cp[1]);
    }
};

// one boundary loop in 3D, FACE_BOUND orientation already applied
struct Loop3 {
    std::vector<Vec3> pts;
};
// A NaN Vec3 marks "no pin" — an interior/synthetic vertex whose 3D position is the surface point,
// not a shared boundary-edge point.
inline Vec3 nan_vec() {
    double q = std::numeric_limits<double>::quiet_NaN();
    return {q, q, q};
}
inline bool is_pinned(const Vec3 &p) {
    return p.x == p.x; // finite (not NaN)
}
// A face has "real pins" when at least one boundary vertex sits on a shared edge (a finite pin) —
// i.e. it borders a neighbour and its seam matters. Isolated faces (all-NaN pins) don't need the
// boundary-first CDT and keep the cheap grid.
inline bool has_real_pins(const std::vector<std::vector<Vec3>> &loops) {
    for (const auto &l : loops)
        for (const auto &p : l)
            if (is_pinned(p))
                return true;
    return false;
}

// per-loop UV polyline plus winding bookkeeping
struct LoopUv {
    std::vector<Uv> uv;
    std::vector<Vec3> pts3;      // 3D point per uv vertex — the SHARED EDGE discretization point for a
                                 // boundary vertex (NaN => synthetic/no pin). Lets the emitter place
                                 // boundary vertices on the shared edge (watertight) instead of on this
                                 // face's own surface re-projection, which diverges from the neighbour's.
    int w = 0;                   // net winding around the u period
    bool interior_above = false; // interior is on +v side of this winding loop
};

// ---- small geometry helpers ------------------------------------------------------------------
double poly_area(const std::vector<Uv> &c) {
    double a = 0;
    size_t n = c.size();
    for (size_t i = 0; i < n; ++i) {
        const Uv &p = c[i];
        const Uv &q = c[(i + 1) % n];
        a += p[0] * q[1] - q[0] * p[1];
    }
    return a * 0.5;
}

bool point_in_poly(const Uv &pt, const std::vector<Uv> &poly) {
    bool inside = false;
    size_t n = poly.size();
    size_t j = n - 1;
    for (size_t i = 0; i < n; ++i) {
        if (((poly[i][1] > pt[1]) != (poly[j][1] > pt[1])) &&
            (pt[0] <
             (poly[j][0] - poly[i][0]) * (pt[1] - poly[i][1]) / (poly[j][1] - poly[i][1] + 1e-300) + poly[i][0]))
            inside = !inside;
        j = i;
    }
    return inside;
}

bool segments_cross(const Uv &p1, const Uv &p2, const Uv &p3, const Uv &p4) {
    auto o = [](const Uv &a, const Uv &b, const Uv &c) {
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    };
    double d1 = o(p3, p4, p1), d2 = o(p3, p4, p2);
    double d3 = o(p1, p2, p3), d4 = o(p1, p2, p4);
    return ((d1 > 0) != (d2 > 0)) && ((d3 > 0) != (d4 > 0));
}

bool poly_self_intersects(const std::vector<Uv> &c) {
    size_t n = c.size();
    if (n < 4)
        return false;
    for (size_t i = 0; i < n; ++i) {
        const Uv &a1 = c[i];
        const Uv &a2 = c[(i + 1) % n];
        for (size_t j = i + 2; j < n; ++j) {
            if (i == 0 && j == n - 1)
                continue;
            if (segments_cross(a1, a2, c[j], c[(j + 1) % n]))
                return true;
        }
    }
    return false;
}

// Metric scale mapping UV toward the 3D arc-length metric (metric_scale).
std::pair<double, double> metric_scale(const Surface &s, double umin, double umax, double vmin, double vmax) {
    double du = std::max(umax - umin, 1e-12);
    double dv = std::max(vmax - vmin, 1e-12);
    double uc = (umin + umax) * 0.5, vc = (vmin + vmax) * 0.5;
    double h = 1e-4;
    double lu = (s.point(uc + h * du, vc) - s.point(uc - h * du, vc)).norm() / (2.0 * h * du);
    double lv = (s.point(uc, vc + h * dv) - s.point(uc, vc - h * dv)).norm() / (2.0 * h * dv);
    double size = std::max(std::max(lu * du, lv * dv), 1e-12);
    return {std::max(lu / size, 1e-9 / du), std::max(lv / size, 1e-9 / dv)};
}

// ---- round faces, up to their own edges -------------------------------------------------------
//
// tessellate_periodic_band, _winding and _complement and the grid of a v-winding face mesh the band or the box round
// the loops of a face. On a sphere, cone or torus that isn't always the part the loops bound: a ball with a hole
// beside its poles lost both caps. So there what a path covered is held against what the loops say (RoundPart), and
// only a face that got another part is meshed a second time, by mesh_round_face: opened so that nothing goes round
// any more, triangulated between the points of its own edges.

// Which part of a sphere, cone or torus is left of its loops, seen from outside (`side` 1) or right of them (-1): its
// area by Green's theorem, without a triangle.
class RoundPart {
public:
    static bool known(const Surface &s) {
        return dynamic_cast<const ConeSurface *>(&s) || dynamic_cast<const SphereSurface *>(&s) ||
               dynamic_cast<const TorusSurface *>(&s);
    }
    RoundPart(const Surface &s, const std::vector<LoopUv> &loops, bool same_sense) : side_(same_sense ? 1 : -1) {
        double from = 0; // the v areas are measured from
        if (const auto *c = dynamic_cast<const ConeSurface *>(&s)) {
            from_ = from = loops.empty() || loops[0].uv.empty() ? 0.0 : loops[0].uv[0][1];
            slope_ = std::tan(c->semi_angle);
            r_ = c->radius_at(from);
            stretch_ = 1.0 / std::cos(c->semi_angle);
        } else if (const auto *b = dynamic_cast<const SphereSurface *>(&s)) {
            round_ = b->r * b->r;
            whole_ = 2.0 * TWO_PI * round_;
        } else if (const auto *t = dynamic_cast<const TorusSurface *>(&s)) {
            round_ = t->r * t->r;
            r_ = t->R * t->r;
            whole_ = TWO_PI * TWO_PI * t->R * t->r;
            pv_ = TWO_PI;
        }
        for (const LoopUv &l : loops) {
            const size_t n = l.uv.size();
            if (n < 3)
                continue;
            const Uv &a = l.uv[0], &z = l.uv[n - 1];
            const int wv = pv_ > 0 ? (int) std::lround((z[1] - a[1]) / pv_) : 0;
            for (size_t i = 0; i + 1 < n; ++i)
                lines_.push_back({l.uv[i], l.uv[i + 1]});
            lines_.push_back({z, {a[0] + l.w * TWO_PI, a[1] + wv * pv_}});
            turns_ += l.w;
            area_ += a[0] * wv * TWO_PI * r_ * (pv_ > 0 ? 1.0 : 0.0);
        }
        for (const auto &[p, q] : lines_)
            area_ -= under(p, q);
        if (whole_ > 0)
            area_ -= pv_ > 0 ? 0.0 : turns_ * TWO_PI * round_; // from the lower pole
        else if (turns_ != 0 && slope_ != 0)
            area_ -= turns_ * TWO_PI * r_ * r_ / (2.0 * slope_) * stretch_; // from the tip
        area_ *= side_;
        if (whole_ > 0)
            area_ -= std::floor(area_ / whole_) * whole_;
    }

    // How many times a path is going to cover a piece; one, unless it says so.
    void expect(size_t pieces) {
        pieces_ = pieces;
    }
    // False once all pieces are there and are not this part: no use to refine them.
    bool cover(const std::vector<Uv> &verts, const std::vector<Tri> &tris) {
        for (const Tri &t : tris) {
            const Uv &a = verts[t[0]], &b = verts[t[1]], &c = verts[t[2]];
            const double x = std::abs(under(a, b) + under(b, c) + under(c, a)); // folds count twice
            covered_ += x;
            if (x > most_) {
                most_ = x;
                inside_ = {(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0};
            }
        }
        return ++covered_pieces_ < pieces_ || fits();
    }
    // The triangles were used up before all were as small as asked for: how large the angles they span are.
    void ran_out(const std::vector<Uv> &verts, const std::vector<Tri> &tris, double max_du, double max_dv) {
        const bool both = std::isfinite(max_dv);
        const double asked = both ? std::max(max_du, max_dv) : max_du;
        double all = 0, squares = 0;
        for (const Tri &t : tris) {
            const Uv &a = verts[t[0]], &b = verts[t[1]], &c = verts[t[2]];
            const auto span = [&](int i) { return std::max({a[i], b[i], c[i]}) - std::min({a[i], b[i], c[i]}); };
            const double x = std::abs(under(a, b) + under(b, c) + under(c, a));
            const double angle = both ? std::max(span(0), span(1)) : span(0);
            all += x;
            squares += x * angle * angle;
        }
        // Chords of an angle x leave out x^2 / 6 of a round section.
        coarse_ = coarse_ || (squares > 2.0 * asked * asked * all && squares > 6.0 * LOST * all);
    }
    bool is_right() const {
        return !coarse_ && fits();
    }
    // The loops bound nothing or everything, by the area: perhaps they are seams only.
    bool all_or_nothing() const {
        return whole_ > 0 && std::min(area_, whole_ - area_) <= PART * whole_;
    }
    double whole() const {
        return whole_;
    }

private:
    static constexpr double PART = 1e-3; // of the area
    static constexpr double LOST = 0.02; // of a round section
    bool coarse_ = false;
    size_t pieces_ = 1, covered_pieces_ = 0;
    int side_;
    int turns_ = 0;
    double from_ = 0, r_ = 0, slope_ = 0, stretch_ = 1, round_ = 0, whole_ = 0, pv_ = 0; // whole_ 0: it has no end
    double area_ = 0, covered_ = 0, most_ = 0;
    Uv inside_{};
    std::vector<std::pair<Uv, Uv>> lines_; // the loops

    // Equal areas can still be the two halves of a surface: one point tells.
    bool fits() const {
        double off = covered_ - area_;
        if (whole_ > 0)
            off -= std::round(off / whole_) * whole_;
        return std::abs(off) <= PART * std::max(covered_, area_) && (most_ == 0 || has(inside_));
    }
    // The area between a straight line in (u, v) and a fixed v.
    double under(const Uv &p, const Uv &q) const {
        const double du = q[0] - p[0];
        if (du == 0.0)
            return 0.0;
        const double m = (p[1] + q[1]) / 2.0, h = (q[1] - p[1]) / 2.0;
        if (whole_ == 0) {
            const double x = m - from_;
            return du * stretch_ * (r_ * x + slope_ * (x * x + h * h / 3.0) / 2.0);
        }
        const double sine = std::sin(m) * (std::abs(h) < 1e-4 ? 1.0 - h * h / 6.0 : std::sin(h) / h); // its mean
        return du * (r_ * m + round_ * sine);
    }
    // Whether the face is where p is: the next line above or below says it, or to the left or right.
    bool has(const Uv &p) const {
        std::vector<std::pair<double, int>> met; // how far, and what it says
        for (const int along : {1, 0}) {
            const int across = 1 - along;
            const double period = across == 0 ? TWO_PI : pv_, back = along == 0 ? TWO_PI : pv_;
            if (!(period > 0))
                break;
            met.clear();
            for (const auto &[a, b] : lines_) {
                const double d = b[across] - a[across], low = std::min(a[across], b[across]);
                const double at = p[across] + std::ceil((low - p[across]) / period) * period;
                if (d == 0.0 || at >= low + std::abs(d))
                    continue;
                double far = a[along] + (at - a[across]) / d * (b[along] - a[along]) - p[along];
                if (back > 0)
                    far -= std::round(far / back) * back;
                met.push_back({std::abs(far), ((far > 0) != (d > 0)) == (along == 1) ? side_ : -side_});
            }
            std::sort(met.begin(), met.end());
            for (size_t i = 0; i < met.size();) { // both sides of a seam are one line, which says nothing
                const double far = met[i].first;
                int says = 0;
                for (; i < met.size() && met[i].first - far < 1e-9; ++i)
                    says += met[i].second;
                if (says != 0)
                    return says > 0;
            }
        }
        return true;
    }
};

// ---- tess2 plumbing --------------------------------------------------------------------------
// Build tess2's flat (scaled) contour, dropping coincident points + closing dup (
// sanitize_contour). Returns empty for <3 distinct points.
// Sanitize the loop into a flat scaled contour AND (when p3 is given) the parallel 3D pin per
// surviving vertex — dropping the SAME coincident/closing-duplicate points from both, so pins stay
// index-aligned with the contour.
//
// The prototype forked this from sanitize_contour; that fork is inverted here — sanitize_contour is
// a one-line delegation with no pins, so the DEFAULT track is identical BY CONSTRUCTION rather than
// by inspecting two copies that must be kept in step.
std::vector<TESSreal> sanitize_contour_pinned(const std::vector<Uv> &l, const std::vector<Vec3> *p3, double su,
                                              double sv, std::vector<Vec3> *pin3_out) {
    if (l.size() < 3)
        return {};
    double w = 0, h = 0;
    for (const Uv &p : l) {
        w = std::max(w, std::abs(p[0] * su));
        h = std::max(h, std::abs(p[1] * sv));
    }
    double eps = 1e-9 * std::max(std::max(w, h), 1.0);
    std::vector<TESSreal> flat;
    std::vector<Vec3> pins;
    flat.reserve(l.size() * 2);
    for (size_t i = 0; i < l.size(); ++i) {
        double x = l[i][0] * su, y = l[i][1] * sv;
        if (flat.size() >= 2) {
            double lx = flat[flat.size() - 2], ly = flat[flat.size() - 1];
            if (std::abs(x - lx) <= eps && std::abs(y - ly) <= eps)
                continue;
        }
        flat.push_back((TESSreal) x);
        flat.push_back((TESSreal) y);
        if (pin3_out)
            pins.push_back(p3 && i < p3->size() ? (*p3)[i] : nan_vec());
    }
    if (flat.size() >= 4) {
        size_t n = flat.size();
        if (std::abs(flat[0] - flat[n - 2]) <= eps && std::abs(flat[1] - flat[n - 1]) <= eps) {
            flat.resize(n - 2);
            if (pin3_out && !pins.empty())
                pins.pop_back();
        }
    }
    if (flat.size() < 6)
        return {};
    if (pin3_out)
        *pin3_out = std::move(pins);
    return flat;
}

std::vector<TESSreal> sanitize_contour(const std::vector<Uv> &l, double su, double sv) {
    return sanitize_contour_pinned(l, nullptr, su, sv, nullptr);
}

struct Tess2Out {
    std::vector<Uv> verts;
    std::vector<Vec3> pin; // parallel to verts: shared-edge 3D point for a boundary vertex, else NaN
    std::vector<Tri> tris;
    bool ok = false;
};

// loops_p3 (parallel to loops_uv, may be null): per-vertex 3D pins so boundary vertices can be
// emitted on the shared edge. When present, out.pin is filled via libtess2's vertex-index map —
// original boundary vertices carry their pin; Steiner/new vertices get NaN. Null (the default track)
// => not one extra byte or branch in the hot loop.
Tess2Out run_tess2(const std::vector<std::vector<Uv>> &loops_uv_in, double su, double sv,
                   const std::vector<std::vector<Vec3>> *loops_p3 = nullptr) {
    Tess2Out out;
    // Re-center the UV loops to their min corner before handing them to libtess2. TESSreal is float,
    // so a face whose parametric coordinates carry a large offset — e.g. a cylinder whose STEP axis
    // placement sits kilometres from the face, giving an axial v ~6e6 — loses its sub-mm real extent
    // to float precision: every vertex snaps to the same value, the loop collapses to a line, tess2
    // returns no triangles and the face silently drops (violating "no geom left behind"). Translating
    // to the origin keeps the true extent representable; the offset is added back to the output verts,
    // so the transform is invisible to callers and composes with any su/sv scaling. (measured: cylinder
    // cylinder faces with v~6e6 on a large assembly, dropped -> recovered.)
    double u0 = INF, v0 = INF;
    for (const auto &lp : loops_uv_in)
        for (const Uv &p : lp) {
            u0 = std::min(u0, p[0]);
            v0 = std::min(v0, p[1]);
        }
    if (!std::isfinite(u0))
        u0 = 0.0;
    if (!std::isfinite(v0))
        v0 = 0.0;
    std::vector<std::vector<Uv>> shifted;
    shifted.reserve(loops_uv_in.size());
    for (const auto &lp : loops_uv_in) {
        std::vector<Uv> s;
        s.reserve(lp.size());
        for (const Uv &p : lp)
            s.push_back({p[0] - u0, p[1] - v0});
        shifted.push_back(std::move(s));
    }
    const std::vector<std::vector<Uv>> &loops_uv = shifted;
    TESStesselator *t = tessNewTess(nullptr);
    if (!t)
        return out;
    std::vector<std::vector<TESSreal>> store;
    std::vector<Vec3> flat_p3; // pin per concatenated input vertex, indexable by tessGetVertexIndices
    store.reserve(loops_uv.size());
    for (size_t li = 0; li < loops_uv.size(); ++li) {
        std::vector<Vec3> pins;
        const std::vector<Vec3> *p3 = (loops_p3 && li < loops_p3->size()) ? &(*loops_p3)[li] : nullptr;
        std::vector<TESSreal> flat = sanitize_contour_pinned(loops_uv[li], p3, su, sv, loops_p3 ? &pins : nullptr);
        if (flat.empty())
            continue;
        if (loops_p3)
            flat_p3.insert(flat_p3.end(), pins.begin(), pins.end());
        store.push_back(std::move(flat));
        tessAddContour(t, 2, store.back().data(), sizeof(TESSreal) * 2, (int) store.back().size() / 2);
    }
    if (store.empty() || !tessTesselate(t, TESS_WINDING_ODD, TESS_POLYGONS, 3, 2, nullptr)) {
        tessDeleteTess(t);
        return out;
    }
    const TESSreal *tv = tessGetVertices(t);
    const int nv = tessGetVertexCount(t);
    const TESSindex *vi = loops_p3 ? tessGetVertexIndices(t) : nullptr; // output vert -> input index
    const TESSindex *te = tessGetElements(t);
    const int ne = tessGetElementCount(t);
    if (nv <= 0 || ne <= 0) {
        tessDeleteTess(t);
        return out;
    }
    out.verts.reserve(nv);
    if (loops_p3)
        out.pin.reserve(nv);
    for (int i = 0; i < nv; ++i) {
        out.verts.push_back({tv[i * 2] / su + u0, tv[i * 2 + 1] / sv + v0}); // undo the re-centering
        if (loops_p3) {
            TESSindex oi = vi ? vi[i] : TESS_UNDEF;
            out.pin.push_back((oi != TESS_UNDEF && (size_t) oi < flat_p3.size()) ? flat_p3[oi] : nan_vec());
        }
    }
    for (int e = 0; e < ne; ++e) {
        const TESSindex *p = &te[e * 3];
        if (p[0] == TESS_UNDEF || p[1] == TESS_UNDEF || p[2] == TESS_UNDEF)
            continue;
        out.tris.push_back({(uint32_t) p[0], (uint32_t) p[1], (uint32_t) p[2]});
    }
    tessDeleteTess(t); // free the tessellator on the success path too (verts/tris are already copied
                       // out above) — otherwise every successful face leaks its libtess2 buckets,
                       // which accumulates to GBs over a whole model in a single long-lived process.
    // Rust returns Some(verts,tris) whenever tessellate succeeded + ne>0, even if every triangle
    // was UNDEF-filtered (caller then emits nothing rather than retrying shrunk holes). Match it.
    out.ok = true;
    return out;
}

// Retry tess2 with interior holes nudged toward their centroids (tess2_with_shrunk_holes).
Tess2Out tess2_with_shrunk_holes(const std::vector<std::vector<Uv>> &loops_uv, double su, double sv) {
    if (loops_uv.size() < 2)
        return {};
    size_t outer = 0;
    double best = -1;
    for (size_t i = 0; i < loops_uv.size(); ++i) {
        double a = std::abs(poly_area(loops_uv[i]));
        if (a >= best) { // >= : last maximal wins, matching Rust Iterator::max_by
            best = a;
            outer = i;
        }
    }
    for (double frac : {0.01, 0.04, 0.1}) {
        std::vector<std::vector<Uv>> shrunk;
        shrunk.reserve(loops_uv.size());
        for (size_t i = 0; i < loops_uv.size(); ++i) {
            const auto &c = loops_uv[i];
            if (i == outer || c.empty()) {
                shrunk.push_back(c);
                continue;
            }
            double n = (double) c.size();
            double cx = 0, cy = 0;
            for (const Uv &p : c) {
                cx += p[0];
                cy += p[1];
            }
            cx /= n;
            cy /= n;
            std::vector<Uv> s;
            s.reserve(c.size());
            for (const Uv &p : c)
                s.push_back({p[0] + (cx - p[0]) * frac, p[1] + (cy - p[1]) * frac});
            shrunk.push_back(std::move(s));
        }
        Tess2Out r = run_tess2(shrunk, su, sv);
        if (r.ok)
            return r;
    }
    return {};
}

// ---- refinement (refine_uv + delaunay_flip) -----------------------------------------
void delaunay_flip(const std::vector<Uv> &verts, std::vector<Tri> &tris, double su, double sv) {
    auto p = [&](uint32_t i) -> Uv { return {verts[i][0] * su, verts[i][1] * sv}; };
    auto len = [](const Uv &x, const Uv &y) {
        return std::sqrt((x[0] - y[0]) * (x[0] - y[0]) + (x[1] - y[1]) * (x[1] - y[1]));
    };
    auto min_angle = [&](const Uv &a, const Uv &b, const Uv &c) -> double {
        double ab = len(a, b), bc = len(b, c), ca = len(c, a);
        if (ab < 1e-300 || bc < 1e-300 || ca < 1e-300)
            return 0.0;
        auto ang = [](double opp, double s1, double s2) {
            return std::acos(clampd((s1 * s1 + s2 * s2 - opp * opp) / (2.0 * s1 * s2), -1.0, 1.0));
        };
        return std::min(std::min(ang(bc, ab, ca), ang(ca, ab, bc)), ang(ab, bc, ca));
    };
    auto area2 = [](const Uv &a, const Uv &b, const Uv &c) {
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    };
    for (int sweep = 0; sweep < 6; ++sweep) {
        std::map<std::pair<uint32_t, uint32_t>, std::vector<std::pair<size_t, uint32_t>>> edge_map;
        for (size_t ti = 0; ti < tris.size(); ++ti) {
            const Tri &t = tris[ti];
            for (int k = 0; k < 3; ++k) {
                uint32_t i = t[k], j = t[(k + 1) % 3], o = t[(k + 2) % 3];
                edge_map[{std::min(i, j), std::max(i, j)}].push_back({ti, o});
            }
        }
        std::vector<char> dirty(tris.size(), 0);
        int flips = 0;
        for (auto &kv : edge_map) { // std::map => sorted edge order => reproducible
            uint32_t i = kv.first.first, j = kv.first.second;
            auto &adj = kv.second;
            if (adj.size() != 2)
                continue;
            auto [t1, o1] = adj[0];
            auto [t2, o2] = adj[1];
            if (dirty[t1] || dirty[t2] || o1 == o2)
                continue;
            Uv pi = p(i), pj = p(j), po1 = p(o1), po2 = p(o2);
            if (area2(po1, po2, pj) <= 1e-18 || area2(po2, po1, pi) <= 1e-18)
                continue;
            double before = std::min(min_angle(pi, pj, po1), min_angle(pj, pi, po2));
            double after = std::min(min_angle(po1, po2, pj), min_angle(po2, po1, pi));
            if (after > before + 1e-12) {
                tris[t1] = {o1, o2, j};
                tris[t2] = {o2, o1, i};
                dirty[t1] = dirty[t2] = 1;
                ++flips;
            }
        }
        if (flips == 0)
            break;
    }
}

// Whether every edge became as short as asked for: false when the triangles were used up first.
bool refine_uv(const Surface &s, std::vector<Uv> &verts, std::vector<Tri> &tris, double max_du, double max_dv,
               double defl, bool have_metric, double su, double sv, double max_angle, bool freeze = false,
               double converged_frac = 0.0) {
    std::vector<Vec3> pts3(verts.size());
    for (size_t i = 0; i < verts.size(); ++i)
        pts3[i] = s.point(verts[i][0], verts[i][1]);
    bool check_dev = dynamic_cast<const PlaneSurface *>(&s) == nullptr;

    // deflection <= 0 means "auto": derive a scale-relative chord tolerance from the surface's
    // characteristic size instead of refining toward zero deviation (dev > 0 splits every curved
    // edge up to the 300k budget — catastrophic on a large B-spline patch, e.g. a coarse 6x6 cubic
    // exploding to ~1M tris). Mirrors the auto-guard the primitive builders already use
    // (tessellate_sphere/cylinder: `defl = tp.deflection > 0 ? tp.deflection : r * 0.01`).
    if (defl <= 0.0)
        defl = std::max(s.approx_size() * 0.005, 1e-4);

    double approx_area = 0;
    for (const Tri &t : tris) {
        Vec3 a = pts3[t[0]], b = pts3[t[1]], c = pts3[t[2]];
        approx_area += (b - a).cross(c - a).norm() * 0.5;
    }
    size_t budget;
    if (defl > 0.0) {
        double raw = 4.0 * approx_area / (defl * defl);
        size_t b = raw > 0 ? (size_t) raw : 0;
        b = std::max(b, tris.size() * 4);
        budget = std::min(std::max(b, (size_t) 2048), (size_t) 300000);
    } else {
        budget = 300000;
    }
    if (TESSDBG)
        std::fprintf(stderr, "TESSDBG     refine_uv approx_area=%.1f budget=%zu max_du=%.5f max_dv=%.5f check_dev=%d\n",
                     approx_area, budget, max_du, max_dv, (int) check_dev);

    auto key = [](uint32_t i, uint32_t j) { return std::make_pair(std::min(i, j), std::max(i, j)); };
    // Undirected edge as one uint64 — hashable without allocating a node per edge.
    auto pack = [](uint32_t i, uint32_t j) { return ((uint64_t) std::min(i, j) << 32) | (uint64_t) std::max(i, j); };

    // Angular refinement: split an edge whose surface normal turns more than the (adaptive) max_angle
    // across it. This is SCALE-INVARIANT, so it captures curved-but-shallow features (a bevel cut into
    // a large solid, whose chord sag is far below `defl` — the chord-deviation test alone misses it
    // entirely on a small model). Uses the SAME adaptive relaxation as the boundary discretization so a
    // tiny curved feature (a bolt on a big assembly) doesn't over-refine — only surfaces at/above ~1%
    // of the model diagonal get the fine angle. Floored by an absolute min 3D edge length so a sharp
    // fillet can't recurse without bound; the 12-pass + budget caps below also bound it.
    const double eff_angle = adaptive_max_angle(s.approx_size(), max_angle);
    const double cos_max_angle = eff_angle > 0.0 ? std::cos(eff_angle) : -2.0;
    const double ang_min_len2 = std::pow(std::max(s.approx_size() * 1e-3, 1e-6), 2.0);

    // Boundary-edge set for the freeze, computed ONCE. An incidence-1 edge is a trim-loop segment;
    // because the freeze never splits one, the set is INVARIANT across passes (refinement only
    // appends interior vertices, so existing index pairs keep their meaning), so there is no reason
    // to rebuild it per pass. (Measured: hoisting this out of the loop is NOT where the freeze's
    // cost was — see converged_frac below for what actually cost +65%.)
    std::unordered_set<uint64_t> boundary;
    if (freeze) {
        std::unordered_map<uint64_t, int> inc0;
        inc0.reserve(tris.size() * 3);
        for (const Tri &t : tris) {
            inc0[pack(t[0], t[1])]++;
            inc0[pack(t[1], t[2])]++;
            inc0[pack(t[2], t[0])]++;
        }
        for (const auto &kv : inc0)
            if (kv.second == 1)
                boundary.insert(kv.first);
    }
    auto is_interior = [&](uint32_t i, uint32_t j) { return !freeze || !boundary.count(pack(i, j)); };

    for (int pass = 0; pass < 12; ++pass) {
        std::set<std::pair<uint32_t, uint32_t>> marked;
        // 0 = no, 1 = parametric, 2 = deviation, 3 = angular
        auto edge_needs_split = [&](uint32_t i, uint32_t j) -> int {
            const Uv &a = verts[i];
            const Uv &b = verts[j];
            if (std::abs(b[0] - a[0]) > max_du || std::abs(b[1] - a[1]) > max_dv)
                return 1;
            if (!check_dev)
                return 0;
            Vec3 pa = pts3[i];
            Vec3 chord = pts3[j] - pa;
            double l2 = chord.dot(chord);
            // Angular split runs BEFORE the chord sub-resolution floor: a small edge across a rounded
            // feature has a large normal turn but a tiny chord sag, so the floor below would wrongly skip it.
            if (max_angle > 0.0 && l2 > ang_min_len2) {
                Vec3 na = s.normal(a[0], a[1]);
                Vec3 nb = s.normal(b[0], b[1]);
                if (na.dot(nb) < cos_max_angle)
                    return 3;
            }
            if (l2 < (4.0 * defl) * (4.0 * defl))
                return 0; // sub-resolution floor
            Vec3 m = s.point((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5);
            Vec3 d = m - pa;
            double dev;
            if (l2 < 1e-300) {
                dev = d.norm();
            } else {
                double tt = clampd(d.dot(chord) / l2, 0.0, 1.0);
                dev = (d - chord * tt).norm();
            }
            return dev > defl ? 2 : 0;
        };

        for (const Tri &t : tris) {
            const std::pair<uint32_t, uint32_t> es[3] = {{t[0], t[1]}, {t[1], t[2]}, {t[2], t[0]}};
            for (auto &e : es) {
                auto k = key(e.first, e.second);
                if (is_interior(e.first, e.second) && !marked.count(k) && edge_needs_split(e.first, e.second) != 0)
                    marked.insert(k);
            }
            // fold detection: split the longest edge of a folded triangle (first 3 passes)
            if (check_dev && pass < 3) {
                Vec3 a = pts3[t[0]], b = pts3[t[1]], c = pts3[t[2]];
                Vec3 gn = (b - a).cross(c - a);
                double lmax = std::max(std::max((b - a).norm(), (c - b).norm()), (a - c).norm());
                if (gn.norm() > 1e-4 * lmax * lmax) {
                    const Uv &ua = verts[t[0]];
                    const Uv &ub = verts[t[1]];
                    const Uv &uc = verts[t[2]];
                    double cu = (ua[0] + ub[0] + uc[0]) / 3.0, cv = (ua[1] + ub[1] + uc[1]) / 3.0;
                    Vec3 sn = s.normal(cu, cv);
                    if (gn.normalized().dot(sn) < 0.5) {
                        double l01 = (b - a).norm(), l12 = (c - b).norm(), l20 = (a - c).norm();
                        std::pair<uint32_t, uint32_t> e;
                        if (l01 >= l12 && l01 >= l20)
                            e = {t[0], t[1]};
                        else if (l12 >= l20)
                            e = {t[1], t[2]};
                        else
                            e = {t[2], t[0]};
                        const Uv &ea = verts[e.first];
                        const Uv &eb = verts[e.second];
                        if (is_interior(e.first, e.second) &&
                            (std::abs(eb[0] - ea[0]) > max_du / 8.0 || std::abs(eb[1] - ea[1]) > max_dv / 8.0))
                            marked.insert(key(e.first, e.second));
                    }
                }
            }
        }

        // NOTE: no early break on empty `marked` — Rust still runs phase-2 (a no-op copy) and the
        // terminal delaunay_flip, then breaks on !split_any below. Keeps the final flip faithful.
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> mid;
        auto midpoint = [&](uint32_t i, uint32_t j) -> uint32_t {
            auto k = key(i, j);
            auto it = mid.find(k);
            if (it != mid.end())
                return it->second;
            const Uv &a = verts[i];
            const Uv &b = verts[j];
            Uv m = {(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5};
            verts.push_back(m);
            pts3.push_back(s.point(m[0], m[1]));
            uint32_t idx = (uint32_t) (verts.size() - 1);
            mid[k] = idx;
            return idx;
        };

        std::vector<Tri> out;
        out.reserve(tris.size());
        bool split_any = false;
        for (const Tri &t : tris) {
            bool s0 = marked.count(key(t[0], t[1])) > 0;
            bool s1 = marked.count(key(t[1], t[2])) > 0;
            bool s2 = marked.count(key(t[2], t[0])) > 0;
            if (!s0 && !s1 && !s2) {
                out.push_back(t);
                continue;
            }
            split_any = true;
            bool h0 = s0, h1 = s1, h2 = s2;
            uint32_t a = s0 ? midpoint(t[0], t[1]) : 0;
            uint32_t b = s1 ? midpoint(t[1], t[2]) : 0;
            uint32_t c = s2 ? midpoint(t[2], t[0]) : 0;
            if (h0 && h1 && h2) {
                out.push_back({t[0], a, c});
                out.push_back({a, t[1], b});
                out.push_back({c, b, t[2]});
                out.push_back({a, b, c});
            } else if (h0 && h1 && !h2) {
                out.push_back({t[0], a, t[2]});
                out.push_back({a, b, t[2]});
                out.push_back({a, t[1], b});
            } else if (!h0 && h1 && h2) {
                out.push_back({t[0], t[1], b});
                out.push_back({t[0], b, c});
                out.push_back({c, b, t[2]});
            } else if (h0 && !h1 && h2) {
                out.push_back({t[0], a, c});
                out.push_back({a, t[1], c});
                out.push_back({c, t[1], t[2]});
            } else if (h0 && !h1 && !h2) {
                out.push_back({t[0], a, t[2]});
                out.push_back({a, t[1], t[2]});
            } else if (!h0 && h1 && !h2) {
                out.push_back({t[0], t[1], b});
                out.push_back({t[0], b, t[2]});
            } else { // !h0 && !h1 && h2
                out.push_back({t[0], t[1], c});
                out.push_back({c, t[1], t[2]});
            }
        }
        tris.swap(out);
        if (have_metric)
            delaunay_flip(verts, tris, su, sv);
        if (EDGEPROF) {
            g_passes.fetch_add(1, std::memory_order_relaxed);
            g_marks.fetch_add(marked.size(), std::memory_order_relaxed);
            g_scanned.fetch_add(tris.size(), std::memory_order_relaxed);
        }
        // Converged-enough exit (watertight track only — it changes which passes run, so it must
        // never touch the default track's output). The freeze slows triangle growth, so the
        // `tris.size() > budget` exit fires much later and the loop keeps rescanning the whole mesh
        // to chase a handful of stragglers: measured 1431 passes / 949k triangles scanned vs 812 /
        // 578k unfrozen, for only 3.7% more marks. Stop once a pass marks a negligible fraction.
        if (freeze && converged_frac > 0.0 && marked.size() * converged_frac < tris.size())
            break;
        if (!split_any)
            break;
        if (tris.size() > budget)
            return false;
    }
    return true;
}

// Shared tail of every UV tessellation (the GRID paths call this too): drop zero-area tris,
// normalize winding, refine, map to 3D.
//
// `pin` (parallel to the ORIGINAL verts; empty = none) places a boundary vertex at its shared-edge
// point instead of this face's own surface re-projection, so it coincides with the neighbouring
// face's vertex and the per-solid weld stitches the seam watertight. Refinement only APPENDS
// interior vertices, so pins stay index-aligned with the originals. Only POSITION is pinned — the
// normal stays the per-face surface normal, preserving the crease along the seam.
//
// Empty pin (the default track) => `is_pinned` is never consulted and the emit loop is unchanged.
void refine_and_emit(const Surface &s, std::vector<Uv> verts, std::vector<Tri> tris, double su, double sv,
                     const TessParams &tp, bool same_sense, Mesh &mesh, const std::vector<Vec3> &pin = {},
                     bool freeze = false, double converged_frac = 0.0, bool keep_thin = false) {
    double umin = INF, umax = -INF, vmin = INF, vmax = -INF;
    for (const Uv &p : verts) {
        umin = std::min(umin, p[0]);
        umax = std::max(umax, p[0]);
        vmin = std::min(vmin, p[1]);
        vmax = std::max(vmax, p[1]);
    }
    double eps_a = 1e-10 * std::max((umax - umin) * (vmax - vmin), 1e-300);
    auto uv_area2 = [&](const Tri &t) {
        const Uv &a = verts[t[0]];
        const Uv &b = verts[t[1]];
        const Uv &c = verts[t[2]];
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    };
    std::vector<Tri> kept;
    kept.reserve(tris.size());
    for (Tri &t : tris) {
        double a2 = uv_area2(t);
        // Without a triangle between corners almost on one line its neighbour across the edge meets a gap.
        if (std::abs(a2) <= eps_a && !keep_thin)
            continue;
        if (a2 < 0.0)
            std::swap(t[1], t[2]);
        kept.push_back(t);
    }
    tris.swap(kept);
    if (mesh.part && !mesh.part->cover(verts, tris))
        return;

    double max_du = s.u_step(tp.deflection, tp.max_angle);
    double max_dv = s.v_step(tp.deflection, tp.max_angle);
    bool needs_dev = dynamic_cast<const PlaneSurface *>(&s) == nullptr;
    size_t pre_refine = tris.size();
    if (std::isfinite(max_du) || std::isfinite(max_dv) || needs_dev) {
        // No flips where thin triangles stay: those come from detria and have the best diagonals already.
        const bool fine = refine_uv(s, verts, tris, max_du, max_dv, tp.deflection, needs_dev && !keep_thin, su, sv,
                                    tp.max_angle, freeze, converged_frac);
        if (!fine && mesh.part)
            mesh.part->ran_out(verts, tris, max_du, max_dv);
    }
    if (TESSDBG) {
        std::fprintf(stderr, "TESSDBG   refine_and_emit surf=%s", surf_kind(s));
        log_surf_params(s);
        std::fprintf(stderr,
                     " | defl=%.4f max_angle=%.4f u_step=%.5f v_step=%.5f metric_su=%.5f metric_sv=%.5f"
                     " | pre_refine_tris=%zu post_refine_tris=%zu\n",
                     tp.deflection, tp.max_angle, max_du, max_dv, su, sv, pre_refine, tris.size());
    }

    bool flip = !same_sense;
    uint32_t base = mesh.base();
    for (size_t i = 0; i < verts.size(); ++i) {
        const Uv &p = verts[i];
        Vec3 pos = (i < pin.size() && is_pinned(pin[i])) ? pin[i] : s.point(p[0], p[1]);
        Vec3 n = s.normal(p[0], p[1]);
        if (flip)
            n = n * -1.0;
        mesh.push_vertex(pos, n);
    }
    for (const Tri &t : tris) {
        if (flip) {
            mesh.push_index(base + t[0]);
            mesh.push_index(base + t[2]);
            mesh.push_index(base + t[1]);
        } else {
            mesh.push_index(base + t[0]);
            mesh.push_index(base + t[1]);
            mesh.push_index(base + t[2]);
        }
    }
}

// loops_p3 (parallel to loops_uv, may be null): shared-edge pins for the boundary vertices.
// Forward decls: the CDT track sits above these in the file but reuses both — the shared curvature
// grid (as Steiner points) and libtess2 as its per-face fallback.
void uv_grid_res(const Surface &s, int &nu, int &nv);
bool emit_uv_region(const Surface &s, const std::vector<std::vector<Uv>> &loops_uv, const TessParams &tp,
                    bool same_sense, Mesh &mesh, const std::vector<std::vector<Vec3>> *loops_p3,
                    const bool *freeze_override, double conv_override);

// ---- CDT track: one boundary-first path (trim loops as constraints, grid as Steiner) ----------
//
// The reason this exists: libtess2 takes no interior points, which forces a separate UV-grid fast
// path for near-full patches — and that grid tessellates the UV bbox, never sees the trim loop, and
// so has nothing to pin. It is the only remaining crack source. OCC and truck have no grid path at
// all: they classifier-filter grid points and insert them as Steiner points into a CDT whose
// boundary is already constraints. This is that.
//
// detria REFUSES to split a constraint edge (it errors instead), which is exactly the invariant
// pinning needs — a boundary vertex is always a loop vertex, so every boundary vertex can pin.
// artem-ogre/CDT was rejected precisely because it splits them silently.
//
// Fail-soft: any error returns ok=false and the caller falls back to libtess2 for THIS FACE only.
std::atomic<uint64_t> g_cdt_fallback_faces{0};
std::atomic<uint64_t> g_cdt_faces{0};

// Even-odd point-in-polygon in UV. Grid points outside the trim region must not be inserted (OCC
// classifier-filters the same way); an outside Steiner point would be triangulated into the hole.
//
// Per-point by default; ADA_TESS_CDT_SCANLINE=1 switches to the per-row variant above, which is
// asymptotically better (O(nv*loop + nu*nv) vs O(nu*nv*loop)) and produces byte-identical output.
// On Ventilator the two are EXACTLY neutral (min 3.73 both, median 3.87 both, 7 interleaved rounds
// on an idle box) because its trim loops are only ~4-40 vertices, so neither term dominates. An
// earlier A/B called the scanline a regression; that was measured under an audit run at load ~6 and
// was noise — do not trust it. The toggle stays so the choice can be settled on a model with large
// loops, where the asymptotics actually bite.
// A/B toggle (ADA_TESS_CDT_SCANLINE=1): per-row crossings instead of per-point. See uv_inside.
const bool CDT_SCANLINE = std::getenv("ADA_TESS_CDT_SCANLINE") != nullptr;

// Per-row even-odd crossings of every trim loop with v = vrow, sorted. O(nv*loop + nu*nv) instead of
// O(nu*nv*loop).
void uv_row_crossings(const std::vector<std::vector<Uv>> &loops, double vrow, std::vector<double> &xs) {
    xs.clear();
    for (const auto &l : loops) {
        if (l.size() < 2)
            continue;
        for (size_t i = 0, j = l.size() - 1; i < l.size(); j = i++) {
            const Uv &a = l[i];
            const Uv &b = l[j];
            if ((a[1] > vrow) != (b[1] > vrow)) {
                double t = (vrow - a[1]) / (b[1] - a[1]);
                xs.push_back(a[0] + t * (b[0] - a[0]));
            }
        }
    }
    std::sort(xs.begin(), xs.end());
}

inline bool uv_inside_row(const std::vector<double> &xs, double u) {
    return (size_t) (std::lower_bound(xs.begin(), xs.end(), u) - xs.begin()) % 2 == 1;
}

bool uv_inside(const std::vector<std::vector<Uv>> &loops, const Uv &p) {
    bool in = false;
    for (const auto &l : loops) {
        for (size_t i = 0, j = l.size() - 1; i < l.size(); j = i++) {
            const Uv &a = l[i];
            const Uv &b = l[j];
            if ((a[1] > p[1]) != (b[1] > p[1])) {
                double t = (p[1] - a[1]) / (b[1] - a[1]);
                if (p[0] < a[0] + t * (b[0] - a[0]))
                    in = !in;
            }
        }
    }
    return in;
}

Tess2Out run_detria(const Surface &surf, const std::vector<std::vector<Uv>> &loops_uv,
                    const std::vector<std::vector<Vec3>> *loops_p3, const TessParams &tp, double su, double sv,
                    const std::vector<Uv> *inner = nullptr) {
    Tess2Out out;
    if (loops_uv.empty() || loops_uv[0].size() < 3)
        return out;

    // thread_local so capacity survives across faces: measured zero allocations after the first
    // face, which matters at ~300k faces. detria ALIASES both the point and index arrays (it does
    // not copy), so these must outlive triangulate() — hence thread_local, not locals.
    thread_local detria::Triangulation<detria::PointD, uint32_t> tri;
    thread_local std::vector<detria::PointD> pts;
    thread_local std::vector<std::vector<uint32_t>> loop_idx;
    tri.clear();
    pts.clear();
    loop_idx.clear();

    std::map<Uv, uint32_t> met;
    // Loop vertices FIRST (indices [0,N)), Steiner after ([N,end)) — that keeps `out.pin`
    // index-aligned by construction, with no vertex-index indirection at all.
    double umin = INF, umax = -INF, vmin = INF, vmax = -INF;
    for (size_t li = 0; li < loops_uv.size(); ++li) {
        std::vector<uint32_t> idx;
        idx.reserve(loops_uv[li].size());
        for (size_t k = 0; k < loops_uv[li].size(); ++k) {
            const Uv &p = loops_uv[li][k];
            umin = std::min(umin, p[0]);
            umax = std::max(umax, p[0]);
            vmin = std::min(vmin, p[1]);
            vmax = std::max(vmax, p[1]);
            if (inner) { // loops may touch
                const auto [was, is_new] = met.emplace(p, (uint32_t) pts.size());
                if (!is_new) {
                    idx.push_back(was->second);
                    continue;
                }
            }
            idx.push_back((uint32_t) pts.size());
            pts.push_back({p[0] * su, p[1] * sv});
            out.verts.push_back({p[0], p[1]});
            out.pin.push_back((loops_p3 && li < loops_p3->size() && k < (*loops_p3)[li].size()) ? (*loops_p3)[li][k]
                                                                                                : nan_vec());
        }
        if (idx.size() >= 3)
            loop_idx.push_back(std::move(idx));
    }
    if (loop_idx.empty())
        return out;
    const size_t n_boundary = pts.size();

    // Interior Steiner points: the surface's own curvature grid, classifier-filtered to the trim
    // region. Skipping any point that coincides with a loop vertex is not optional — detria's dedup
    // runs BEFORE constraints, so DuplicatePointsFound is the first error you hit in practice.
    if (inner) {
        for (const Uv &p : *inner) {
            pts.push_back({p[0] * su, p[1] * sv});
            out.verts.push_back(p);
            out.pin.push_back(nan_vec());
        }
    } else if (tp.cdt.grid_steiner) {
        int nu = 0, nv = 0;
        uv_grid_res(surf, nu, nv);
        const double du = umax - umin, dv = vmax - vmin;
        const double eps = 1e-9 * std::max(std::max(du, dv), 1.0);
        // Quantized loop-vertex set, so the coincidence test is O(1) per grid point rather than
        // O(loop). It has to be cheap: the grid runs to 200k points per face (uv_grid_res's cap) and
        // loops carry hundreds of vertices, so the naive scan is the dominant per-face cost.
        // Skipping coincident points is not optional — detria's dedup runs BEFORE constraints, so
        // DuplicatePointsFound is the first error hit in practice, not PointOnConstrainedEdge.
        thread_local std::unordered_set<uint64_t> loop_keys;
        loop_keys.clear();
        const double inv = 1.0 / std::max(eps, 1e-300);
        auto key_of = [&](const Uv &q) {
            return ((uint64_t) (int64_t) std::llround(q[0] * inv) << 32) ^
                   (uint64_t) (uint32_t) (int64_t) std::llround(q[1] * inv);
        };
        for (const auto &l : loops_uv)
            for (const Uv &q : l)
                loop_keys.insert(key_of(q));
        thread_local std::vector<double> xs;
        for (int j = 1; j < nv; ++j) {
            const double vrow = vmin + dv * j / nv;
            if (CDT_SCANLINE) {
                uv_row_crossings(loops_uv, vrow, xs);
                if (xs.empty())
                    continue; // row misses the trim region entirely
            }
            for (int i = 1; i < nu; ++i) {
                Uv g{umin + du * i / nu, vrow};
                if (loop_keys.count(key_of(g)))
                    continue;
                if (!(CDT_SCANLINE ? uv_inside_row(xs, g[0]) : uv_inside(loops_uv, g)))
                    continue;
                pts.push_back({g[0] * su, g[1] * sv});
                out.verts.push_back(g);
                out.pin.push_back(nan_vec()); // interior: takes the surface point in refine_and_emit
            }
        }
    }

    tri.setPoints(pts);
    tri.addOutline(loop_idx[0]);
    for (size_t i = 1; i < loop_idx.size(); ++i)
        tri.addHole(loop_idx[i]);
    if (!tri.triangulate(true)) {
        if (TESSDBG)
            std::fprintf(stderr, "TESSDBG   detria failed: %s\n", tri.getErrorMessage().c_str());
        out.verts.clear();
        out.pin.clear();
        return out;
    }
    tri.forEachTriangle([&](detria::Triangle<uint32_t> t) { out.tris.push_back({t.x, t.y, t.z}); },
                        /*cwTriangles=*/false); // CCW, matching run_tess2's winding
    if (out.tris.empty()) {
        out.verts.clear();
        out.pin.clear();
        return out;
    }
    (void) n_boundary;
    out.ok = true;
    return out;
}

// Trim-respecting emit for the CDT track. Same contract as emit_uv_region.
bool emit_cdt_region(const Surface &s, const std::vector<std::vector<Uv>> &loops_uv, const TessParams &tp,
                     bool same_sense, Mesh &mesh, const std::vector<std::vector<Vec3>> *loops_p3) {
    double umin = INF, umax = -INF, vmin = INF, vmax = -INF;
    for (const auto &l : loops_uv)
        for (const Uv &p : l) {
            umin = std::min(umin, p[0]);
            umax = std::max(umax, p[0]);
            vmin = std::min(vmin, p[1]);
            vmax = std::max(vmax, p[1]);
        }
    auto [su, sv] = metric_scale(s, umin, umax, vmin, vmax);
    g_cdt_faces.fetch_add(1, std::memory_order_relaxed);
    Tess2Out r = run_detria(s, loops_uv, loops_p3, tp, su, sv);
    if (!r.ok) {
        // Per-face fallback, never per-model: a face detria rejects is only as bad as the status quo.
        g_cdt_fallback_faces.fetch_add(1, std::memory_order_relaxed);
        // Still freeze: the face is pinned, so refine_uv splitting its boundary would re-open the
        // seam detria was meant to close. Measured: without this the cdt track goes 0 -> 207 edges.
        return emit_uv_region(s, loops_uv, tp, same_sense, mesh, loops_p3, &tp.cdt.freeze_boundary,
                              tp.cdt.converged_frac);
    }
    refine_and_emit(s, std::move(r.verts), std::move(r.tris), su, sv, tp, same_sense, mesh, r.pin,
                    tp.cdt.freeze_boundary, tp.cdt.converged_frac);
    return true;
}

bool emit_uv_region(const Surface &s, const std::vector<std::vector<Uv>> &loops_uv, const TessParams &tp,
                    bool same_sense, Mesh &mesh, const std::vector<std::vector<Vec3>> *loops_p3 = nullptr,
                    const bool *freeze_override = nullptr, double conv_override = 0.0) {
    double umin = INF, umax = -INF, vmin = INF, vmax = -INF;
    for (const auto &l : loops_uv)
        for (const Uv &p : l) {
            umin = std::min(umin, p[0]);
            umax = std::max(umax, p[0]);
            vmin = std::min(vmin, p[1]);
            vmax = std::max(vmax, p[1]);
        }
    auto [su, sv] = metric_scale(s, umin, umax, vmin, vmax);
    Tess2Out r = run_tess2(loops_uv, su, sv, loops_p3);
    if (!r.ok) {
        // Shrunk-hole retry: no pins (rare degenerate-hole case — the shrunk contour no longer
        // corresponds 1:1 to the shared-edge points, so pinning it would misplace vertices).
        r = tess2_with_shrunk_holes(loops_uv, su, sv);
        if (!r.ok)
            return false;
    }
    refine_and_emit(s, std::move(r.verts), std::move(r.tris), su, sv, tp, same_sense, mesh, r.pin,
                    freeze_override ? *freeze_override : tp.libtess2.freeze_boundary,
                    freeze_override ? conv_override : tp.libtess2.converged_frac);
    return true;
}

// Grid a UV rectangle at ~2 samples/knot-span then refine (tessellate_uv_grid).
// Conforming grid lines: the uniform samples, PLUS the trim loop's own parameters along each side.
// `ring` are the loop's UV points; `along_u` picks which axis we are collecting.
//
// Why this is cheap here and not a redesign: tessellate_full_patch's gate is area_ratio >= 0.995,
// i.e. the trim loop IS the UV rectangle, so its points already lie on the bbox sides and the trim
// edge IS the iso-curve. The crack on these faces is therefore not a surface divergence at all — it
// is a SAMPLING mismatch on a curve both faces agree on: the grid samples the ring at uniform
// parameters while the neighbour samples the same shared edge at the edge-discretization's
// parameters. Putting the loop's parameters into the grid lines removes the mismatch and lets the
// ring pin. The interior stays a structured tensor grid, untouched.
//
// This is NOT the failed annulus (2026-07-13 #3), which ADDED a thin badly-shaped strip; and not
// grid_via_emit, which discards the grid and over-refines (+44% tris, 481 nonmanifold, measured).
std::vector<double> conform_lines(const std::vector<Uv> &ring, bool along_u, double a0, double a1, double b0, double b1,
                                  int n_uniform, int max_ratio, bool &ok) {
    std::vector<double> lines;
    lines.reserve(n_uniform + 1 + ring.size());
    for (int i = 0; i <= n_uniform; ++i)
        lines.push_back(a0 + (a1 - a0) * i / n_uniform);
    // A loop point contributes its parameter only if it lies on a side PERPENDICULAR to this axis —
    // i.e. a point on a b=const side pins a line at its `a`. Points on the other two sides already
    // sit on the a0/a1 lines and would contribute nothing but duplicates.
    const double db = std::abs(b1 - b0);
    const double eps_b = 1e-3 * (db > 0 ? db : 1.0);
    for (const Uv &p : ring) {
        const double a = along_u ? p[0] : p[1];
        const double b = along_u ? p[1] : p[0];
        if (std::abs(b - b0) <= eps_b || std::abs(b - b1) <= eps_b)
            lines.push_back(clampd(a, std::min(a0, a1), std::max(a0, a1)));
    }
    std::sort(lines.begin(), lines.end());
    const double da = std::abs(a1 - a0);
    const double eps_a = 1e-9 * (da > 0 ? da : 1.0);
    lines.erase(std::unique(lines.begin(), lines.end(), [&](double x, double y) { return std::abs(x - y) <= eps_a; }),
                lines.end());
    // Blow-up guard: a tensor grid cannot have a ring denser than its rows — N boundary samples on
    // one side force N columns across the whole patch. Past max_ratio x the uniform line count the
    // union is not worth it; bail and let the caller keep the plain grid.
    ok = (int) lines.size() <= max_ratio * (n_uniform + 1);
    return lines;
}

// `ring_uv`/`ring_p3` (both or neither): the trim loop's UV points and their shared-edge 3D points.
// When given, the grid lines conform to the loop's parameters and the ring vertices are pinned.
// Null (the default track) => the plain uniform grid, unchanged.
// Curvature grid resolution for a surface. Shared by the libtess2 grid fast path and the CDT
// track, which inserts the SAME grid as interior Steiner points instead of tessellating a bbox.
void uv_grid_res(const Surface &s, int &nu, int &nv) {
    if (const auto *b = dynamic_cast<const BSplineSurface *>(&s)) {
        nu = (int) std::clamp((std::max(b->nu - b->u_degree, 1) * 2), 2, 64);
        nv = (int) std::clamp((std::max(b->nv - b->v_degree, 1) * 2), 2, 8192);
    } else {
        nu = 8;
        nv = 8;
    }
    while ((long) nu * nv > 200000) {
        if (nv > nu)
            nv /= 2;
        else
            nu /= 2;
    }
}

bool tessellate_uv_grid(const Surface &s, double u0, double u1, double v0, double v1, const TessParams &tp,
                        bool same_sense, Mesh &mesh, const std::vector<Uv> *ring_uv = nullptr,
                        const std::vector<Vec3> *ring_p3 = nullptr) {
    int nu, nv;
    uv_grid_res(s, nu, nv);
    // Curvature-correct the initial resolution for quadrics (cyl/cone/sphere/torus) from the actual
    // parametric span and the curvature step, instead of the flat 8x8 seed. refine_uv can only HALVE
    // an edge, so an 8-division seed on a 2*pi minor circle overshoots the angular target on the way
    // down (8->16->32->64 to reach ~36), inflating a torus band ~3x. Sizing the grid AT the target
    // (ceil(span/u_step)) lands each edge already within the angular+chord tolerance, so refinement
    // adds ~nothing and the band matches OCC's ring density. B-splines keep their span-based seed
    // (their u_step is parametric, not curvature). u_step==INFINITY (flat direction) keeps the seed.
    if (dynamic_cast<const BSplineSurface *>(&s) == nullptr) {
        const double us = s.u_step(tp.deflection, tp.max_angle);
        const double vs = s.v_step(tp.deflection, tp.max_angle);
        if (std::isfinite(us) && us > 1e-12)
            nu = (int) std::clamp((long) std::ceil(std::abs(u1 - u0) / us), 2L, 4096L);
        if (std::isfinite(vs) && vs > 1e-12)
            nv = (int) std::clamp((long) std::ceil(std::abs(v1 - v0) / vs), 2L, 4096L);
        while ((long) nu * nv > 200000) {
            if (nv > nu)
                nv /= 2;
            else
                nu /= 2;
        }
    }
    // Grid lines. Without a ring these are exactly the uniform samples, so the default path is
    // bit-for-bit what it always was.
    std::vector<double> ul, vl;
    if (ring_uv && ring_p3 && tp.track == TessTrack::Libtess2 && tp.libtess2.conforming_grid) {
        bool uok = false, vok = false;
        const int mr = tp.libtess2.conform_max_ratio;
        ul = conform_lines(*ring_uv, true, u0, u1, v0, v1, nu, mr, uok);
        vl = conform_lines(*ring_uv, false, v0, v1, u0, u1, nv, mr, vok);
        if (EDGEPROF) {
            g_conform_want.fetch_add(ul.size() + vl.size(), std::memory_order_relaxed);
            (uok && vok ? g_conform_ok : g_conform_bail).fetch_add(1, std::memory_order_relaxed);
            if (uok && vok)
                g_conform_lines.fetch_add(ul.size() + vl.size(), std::memory_order_relaxed);
        }
        if (!uok || !vok) {
            ul.clear();
            vl.clear();
        }
    }
    if (ul.empty() || vl.empty()) {
        ul.clear();
        vl.clear();
        for (int i = 0; i <= nu; ++i)
            ul.push_back(u0 + (u1 - u0) * i / nu);
        for (int j = 0; j <= nv; ++j)
            vl.push_back(v0 + (v1 - v0) * j / nv);
        ring_uv = nullptr; // no conforming lines => nothing to pin against
    }
    const int gu = (int) ul.size() - 1, gv = (int) vl.size() - 1;
    std::vector<Uv> verts;
    verts.reserve((size_t) (gu + 1) * (gv + 1));
    for (int j = 0; j <= gv; ++j)
        for (int i = 0; i <= gu; ++i)
            verts.push_back({ul[i], vl[j]});
    uint32_t w = (uint32_t) (gu + 1);
    std::vector<Tri> tris;
    tris.reserve((size_t) gu * gv * 2);
    for (uint32_t j = 0; j < (uint32_t) gv; ++j)
        for (uint32_t i = 0; i < (uint32_t) gu; ++i) {
            uint32_t a = j * w + i;
            tris.push_back({a, a + 1, a + w + 1});
            tris.push_back({a, a + w + 1, a + w});
        }
    if (tris.empty())
        return false;
    if (TESSDBG)
        std::fprintf(stderr, "TESSDBG   tessellate_uv_grid nu=%d nv=%d (u=[%.4f,%.4f] v=[%.4f,%.4f]) init_tris=%zu\n",
                     nu, nv, u0, u1, v0, v1, tris.size());
    auto [su, sv] = metric_scale(s, u0, u1, v0, v1);
    // Pin the ring: every grid vertex on the border gets the shared-edge 3D point of the loop vertex
    // sitting at the same UV. The conforming lines put a grid crossing at each loop parameter, so the
    // match is exact; anything unmatched (interior, or a loop point the guard dropped) stays NaN and
    // falls back to the surface point in refine_and_emit.
    std::vector<Vec3> pin;
    if (ring_uv && ring_p3) {
        pin.assign(verts.size(), nan_vec());
        const double tol_u = 1e-9 * std::max(std::abs(u1 - u0), 1.0);
        const double tol_v = 1e-9 * std::max(std::abs(v1 - v0), 1.0);
        for (size_t k = 0; k < ring_uv->size() && k < ring_p3->size(); ++k) {
            const Uv &p = (*ring_uv)[k];
            auto iu = std::lower_bound(ul.begin(), ul.end(), p[0] - tol_u);
            auto iv = std::lower_bound(vl.begin(), vl.end(), p[1] - tol_v);
            if (iu == ul.end() || iv == vl.end())
                continue;
            if (std::abs(*iu - p[0]) > tol_u || std::abs(*iv - p[1]) > tol_v)
                continue;
            const int i = (int) (iu - ul.begin()), j = (int) (iv - vl.begin());
            if (i != 0 && i != gu && j != 0 && j != gv)
                continue; // only the border ring is shared with a neighbour
            pin[(size_t) j * (size_t) w + (size_t) i] = (*ring_p3)[k];
        }
    }
    refine_and_emit(s, std::move(verts), std::move(tris), su, sv, tp, same_sense, mesh, pin,
                    tp.libtess2.freeze_boundary, tp.libtess2.converged_frac);
    return true;
}

// ---- B-spline full-domain gates ---------------------------------------------------
struct Rect {
    double u0, u1, v0, v1;
    bool ok = false;
};

Rect full_patch_rect(const Surface &s, const std::vector<std::vector<Uv>> &contours) {
    const auto *b = dynamic_cast<const BSplineSurface *>(&s);
    if (!b)
        return {};
    if (contours.size() != 1 || contours[0].size() < 3)
        return {};
    double du0, du1, dv0, dv1;
    b->domain(du0, du1, dv0, dv1);
    double umin = INF, umax = -INF, vmin = INF, vmax = -INF;
    for (const Uv &p : contours[0]) {
        umin = std::min(umin, p[0]);
        umax = std::max(umax, p[0]);
        vmin = std::min(vmin, p[1]);
        vmax = std::max(vmax, p[1]);
    }
    double du = umax - umin, dv = vmax - vmin;
    double ddu = std::abs(du1 - du0), ddv = std::abs(dv1 - dv0);
    if (ddu < 1e-12 || ddv < 1e-12 || du < 1e-6 * ddu || dv < 1e-6 * ddv)
        return {};
    // Fill the UV bbox as a full grid ONLY when the trim loop essentially IS that rectangle. A truly
    // untrimmed patch fills its bbox exactly (straight u=const/v=const domain edges lose no area when
    // discretized, so ratio ~1.0); anything materially below that has curved trim edges cutting into
    // the bbox (e.g. a bevel cut to fit its neighbours — ratio ~0.95), and filling the rectangle would
    // replace those trim curves with straight bbox edges. Those must go through the trim-respecting
    // emit_uv_region path instead.
    double area_ratio = std::abs(poly_area(contours[0])) / (du * dv);
    if (area_ratio < 0.995)
        return {};
    Rect r = {clampd(umin, du0, du1), clampd(umax, du0, du1), clampd(vmin, dv0, dv1), clampd(vmax, dv0, dv1), true};
    // A loop lying (partly) outside the knot domain collapses under the clamp; a zero-extent rect
    // would grid to zero triangles yet report success, silently dropping the face. Refuse it so the
    // face falls through to the trim-respecting emit path (whose evaluation wraps periodics safely).
    if (r.u1 - r.u0 < 1e-9 * ddu || r.v1 - r.v0 < 1e-9 * ddv)
        return {};
    return r;
}

Rect full_domain_bspline(const Surface &s, const std::vector<std::vector<Uv>> &contours) {
    const auto *b = dynamic_cast<const BSplineSurface *>(&s);
    if (!b)
        return {};
    if (contours.size() != 1 || contours[0].size() < 3)
        return {};
    double du0, du1, dv0, dv1;
    b->domain(du0, du1, dv0, dv1);
    double umin = INF, umax = -INF, vmin = INF, vmax = -INF;
    for (const Uv &p : contours[0]) {
        umin = std::min(umin, p[0]);
        umax = std::max(umax, p[0]);
        vmin = std::min(vmin, p[1]);
        vmax = std::max(vmax, p[1]);
    }
    double ddu = std::abs(du1 - du0), ddv = std::abs(dv1 - dv0);
    if (ddu < 1e-12 || ddv < 1e-12)
        return {};
    if ((umax - umin) >= 0.9 * ddu && (vmax - vmin) >= 0.9 * ddv)
        return {du0, du1, dv0, dv1, true};
    return {};
}

Rect full_wrap_bspline(const Surface &s, const std::vector<std::vector<Uv>> &contours) {
    const auto *b = dynamic_cast<const BSplineSurface *>(&s);
    if (!b)
        return {};
    auto pu = s.u_period();
    auto pv = s.v_period();
    if (!pu && !pv)
        return {};
    double du0, du1, dv0, dv1;
    b->domain(du0, du1, dv0, dv1);
    double umin = INF, umax = -INF, vmin = INF, vmax = -INF;
    for (const auto &c : contours)
        for (const Uv &p : c) {
            umin = std::min(umin, p[0]);
            umax = std::max(umax, p[0]);
            vmin = std::min(vmin, p[1]);
            vmax = std::max(vmax, p[1]);
        }
    double ddu = std::abs(du1 - du0), ddv = std::abs(dv1 - dv0);
    if (ddu < 1e-12 || ddv < 1e-12)
        return {};
    bool u_full = (umax - umin) >= 0.9 * (pu ? *pu : ddu);
    bool v_full = (vmax - vmin) >= 0.9 * (pv ? *pv : ddv);
    if (u_full && v_full)
        return {du0, du1, dv0, dv1, true};
    return {};
}

bool bspline_has_v_pole(const Surface &s) {
    const auto *b = dynamic_cast<const BSplineSurface *>(&s);
    if (!b)
        return false;
    if (b->nu < 2 || b->nv == 0)
        return false;
    double eps = 1e-6 * std::max(b->size(), 1.0);
    auto collapsed = [&](int iv) {
        Vec3 first = b->ctrl[iv];
        for (int iu = 1; iu < b->nu; ++iu)
            if ((b->ctrl[iu * b->nv + iv] - first).norm() >= eps)
                return false;
        return true;
    };
    return collapsed(0) || collapsed(b->nv - 1);
}

// `contours_p3` (optional, parallel to contours): shared-edge pins. When present the grid conforms
// to contours[0] and its ring is pinned — contours[0] IS the rectangle here (area_ratio >= 0.995).
// ---- annulus patch: a structured interior stitched to the PINNED trim loop --------------------
//
// The grid is the right algorithm for a full patch (full_patch_rect gates area_ratio >= 0.995, so
// the trim loop IS the rectangle and a tensor grid is exactly correct, and cheap). Its ONLY defect
// is that its boundary ring sits at uniform parameters, not the loop's, so it cannot pin — which
// makes it the last crack source. detria fixes that but costs ~3-4x per face (crane: 10.4% of faces
// -> +25.6%).
//
// So: keep the grid, INSET it by one cell, and zipper the gap to the loop. The interior stays a
// tensor grid; only the ring is stitched, and the ring's outer vertices ARE the loop's vertices, so
// they pin. O(m+n) triangles, no CDT.
//
// Why this is not 2026-07-13's annulus (which over-refined, ~4k tris/face at ~0.42s/face): that one
// stitched to a loop that, for a full patch, lies essentially ON the rect border — a zero-width
// strip, hence slivers. Insetting by a full cell gives the strip real width. And the over-refinement
// it hit was refinement fighting a frozen boundary, which converged_frac now tames.
//
// Returns false (caller keeps the plain grid) whenever the shape isn't safely stitchable.

// Signed area in UV; used to put both rings in the same winding before zippering (opposite windings
// would cross the strip over itself).
double ring_area(const std::vector<Uv> &r) {
    double a = 0;
    for (size_t i = 0, j = r.size() - 1; i < r.size(); j = i++)
        a += (r[j][0] * r[i][1]) - (r[i][0] * r[j][1]);
    return a * 0.5;
}

// Normalized cumulative arc length per vertex, [0,1). The zipper merges the two rings on this
// parameter, which is what keeps the strip's triangles well-shaped when the rings have very
// different vertex counts (uniform inner ring vs the loop's own discretization).
void ring_params(const std::vector<Uv> &r, std::vector<double> &t) {
    t.assign(r.size(), 0.0);
    double total = 0;
    for (size_t i = 0; i < r.size(); ++i) {
        const Uv &a = r[i];
        const Uv &b = r[(i + 1) % r.size()];
        total += std::hypot(b[0] - a[0], b[1] - a[1]);
        t[i] = total;
    }
    if (total <= 0)
        return;
    for (double &x : t)
        x /= total;
    // t[i] is the param AT THE END of edge i; shift so t[i] is the param of vertex i.
    double last = 0;
    for (size_t i = 0; i < t.size(); ++i) {
        double cur = t[i];
        t[i] = last;
        last = cur;
    }
}

bool tessellate_annulus_patch(const Surface &s, const Rect &r, const std::vector<Uv> &loop_uv,
                              const std::vector<Vec3> &loop_p3, const TessParams &tp, bool same_sense, Mesh &mesh) {
    int nu = 0, nv = 0;
    uv_grid_res(s, nu, nv);
    if (nu < 3 || nv < 3 || loop_uv.size() < 3 || loop_uv.size() != loop_p3.size())
        return false; // too coarse to inset, or no usable loop

    const double du = (r.u1 - r.u0) / nu, dv = (r.v1 - r.v0) / nv;
    // Inset grid: interior nodes only, i in [1,nu-1], j in [1,nv-1].
    const int gu = nu - 2, gv = nv - 2; // cells across the inset grid
    if (gu < 1 || gv < 1)
        return false;

    std::vector<Uv> verts;
    std::vector<Vec3> pin;
    std::vector<Tri> tris;
    verts.reserve((size_t) (gu + 1) * (gv + 1) + loop_uv.size());
    for (int j = 0; j <= gv; ++j)
        for (int i = 0; i <= gu; ++i) {
            verts.push_back({r.u0 + du * (i + 1), r.v0 + dv * (j + 1)});
            pin.push_back(nan_vec()); // interior: the surface point is correct
        }
    const uint32_t w = (uint32_t) (gu + 1);
    for (uint32_t j = 0; j < (uint32_t) gv; ++j)
        for (uint32_t i = 0; i < (uint32_t) gu; ++i) {
            uint32_t a = j * w + i;
            tris.push_back({a, a + 1, a + w + 1});
            tris.push_back({a, a + w + 1, a + w});
        }

    // Inner ring, CCW: bottom L->R, right B->T, top R->L, left T->B.
    std::vector<uint32_t> inner;
    inner.reserve(2 * (gu + gv));
    for (int i = 0; i <= gu; ++i)
        inner.push_back((uint32_t) i);
    for (int j = 1; j <= gv; ++j)
        inner.push_back((uint32_t) (j * w + gu));
    for (int i = gu - 1; i >= 0; --i)
        inner.push_back((uint32_t) (gv * w + i));
    for (int j = gv - 1; j >= 1; --j)
        inner.push_back((uint32_t) (j * w));

    // Outer ring = the trim loop itself, appended as its own vertices and PINNED.
    std::vector<Uv> inner_uv;
    inner_uv.reserve(inner.size());
    for (uint32_t k : inner)
        inner_uv.push_back(verts[k]);
    std::vector<Uv> outer_uv = loop_uv;
    std::vector<Vec3> outer_p3 = loop_p3;
    if ((ring_area(inner_uv) > 0) != (ring_area(outer_uv) > 0)) {
        std::reverse(outer_uv.begin(), outer_uv.end());
        std::reverse(outer_p3.begin(), outer_p3.end());
    }
    const uint32_t obase = (uint32_t) verts.size();
    for (size_t k = 0; k < outer_uv.size(); ++k) {
        verts.push_back(outer_uv[k]);
        pin.push_back(outer_p3[k]); // the shared-edge point — this is what makes the seam close
    }

    // Zipper the strip on normalized arc length. Align the two rings' starts first, otherwise the
    // strip spirals: pick the outer vertex nearest the inner ring's start.
    std::vector<double> ti, to;
    ring_params(inner_uv, ti);
    ring_params(outer_uv, to);
    if (ti.empty() || to.empty())
        return false;
    size_t o0 = 0;
    double best = 1e300;
    for (size_t k = 0; k < outer_uv.size(); ++k) {
        double d = std::hypot(outer_uv[k][0] - inner_uv[0][0], outer_uv[k][1] - inner_uv[0][1]);
        if (d < best) {
            best = d;
            o0 = k;
        }
    }
    const size_t m = inner.size(), n = outer_uv.size();
    auto IN = [&](size_t i) { return inner[i % m]; };
    auto OUT = [&](size_t j) { return (uint32_t) (obase + (o0 + j) % n); };
    auto TI = [&](size_t i) { return ti[i % m] + (double) (i / m); };
    auto TO = [&](size_t j) {
        double t = to[(o0 + j) % n] - to[o0];
        if (t < 0)
            t += 1.0;
        return t + (double) (j / n);
    };
    size_t i = 0, j = 0;
    while (i < m || j < n) {
        const bool adv_inner = (j >= n) || (i < m && TI(i + 1) <= TO(j + 1));
        // Winding must MATCH the interior grid's, which is CCW ({a, a+1, a+w+1}). With both rings
        // CCW and the inner one inside, walking the inner ring forward puts the outer ring on the
        // right, so the naive {IN(i), IN(i+1), OUT(j)} is CLOCKWISE — inverted against the grid.
        // refine_and_emit only normalises winding GLOBALLY (one signed-area flip for the whole
        // face), so a strip wound the other way survives as inverted triangles and shows up as
        // non-manifold edges rather than as a visible flip.
        if (adv_inner) {
            tris.push_back({IN(i), OUT(j), IN(i + 1)});
            ++i;
        } else {
            tris.push_back({IN(i), OUT(j), OUT(j + 1)});
            ++j;
        }
    }

    auto [su, sv] = metric_scale(s, r.u0, r.u1, r.v0, r.v1);
    // Freeze: the outer ring is the shared boundary; splitting it would undo the pin. converged_frac
    // is what makes that affordable (see Libtess2Opts::converged_frac).
    refine_and_emit(s, std::move(verts), std::move(tris), su, sv, tp, same_sense, mesh, pin, true,
                    tp.libtess2.converged_frac);
    return true;
}

bool tessellate_full_patch(const Surface &s, const std::vector<std::vector<Uv>> &contours, const TessParams &tp,
                           bool same_sense, Mesh &mesh, const std::vector<std::vector<Vec3>> *contours_p3 = nullptr) {
    Rect r = full_patch_rect(s, contours);
    if (!r.ok)
        return false;
    const std::vector<Uv> *ring = nullptr;
    const std::vector<Vec3> *ring3 = nullptr;
    if (contours_p3 && !contours_p3->empty() && !contours.empty() && contours[0].size() == (*contours_p3)[0].size()) {
        ring = &contours[0];
        ring3 = &(*contours_p3)[0];
    }
    // Annulus: the grid's structured interior, but stitched to the PINNED trim loop instead of
    // ending at a uniform-parameter ring it cannot pin. Falls through to the plain grid if the face
    // isn't safely stitchable.
    if (tp.libtess2.annulus_patch && ring && ring3 &&
        tessellate_annulus_patch(s, r, *ring, *ring3, tp, same_sense, mesh))
        return true;
    return tessellate_uv_grid(s, r.u0, r.u1, r.v0, r.v1, tp, same_sense, mesh, ring, ring3);
}

// Full-domain tessellation for a closed quadric / B-spline whose only boundary is a slit/seam.
// `finer`: how many times finer than asked for, on a sphere or torus.
bool tessellate_unbounded(const Surface &s, const TessParams &tp, bool same_sense, Mesh &mesh, double finer = 1.0) {
    double u0, u1, v0, v1;
    if (dynamic_cast<const SphereSurface *>(&s)) {
        u0 = 0;
        u1 = TWO_PI;
        v0 = -PI / 2;
        v1 = PI / 2;
    } else if (dynamic_cast<const TorusSurface *>(&s)) {
        u0 = 0;
        u1 = TWO_PI;
        v0 = 0;
        v1 = TWO_PI;
    } else if (const auto *b = dynamic_cast<const BSplineSurface *>(&s)) {
        b->domain(u0, u1, v0, v1);
        // Full-domain B-spline via the knot-span grid + deflection refinement (budgeted),
        // NOT the raw parameter-step grid below: u/v parameter scales are unrelated, and
        // `dv = min(v_step, du)` explodes when one span is degenerate. Real case (Valve
        // Hall, a 6-face 'DC Voltage Divider' body): a slit-bounded deg-7x7 patch with
        // u-domain 6.5e-8 wide clamped dv to 6.5e-8 over v-range 0.5 -> nv = 7.8M rows
        // -> 62.4M triangles from ONE face, 114 s of a 123 s conversion.
        return tessellate_uv_grid(s, u0, u1, v0, v1, tp, same_sense, mesh);
    } else {
        return false;
    }
    // Angular parameter grid for the closed quadrics (u/v are both angles here, so the
    // isotropy clamp is sound).
    double du = s.u_step(tp.deflection, tp.max_angle) / finer;
    double dv = std::min(s.v_step(tp.deflection, tp.max_angle) / finer, du);
    int nu = std::max(4, (int) std::ceil((u1 - u0) / du));
    int nv = std::max(3, (int) std::ceil((v1 - v0) / dv));
    uint32_t base = mesh.base();
    for (int j = 0; j <= nv; ++j) {
        double v = v0 + (v1 - v0) * j / nv;
        for (int i = 0; i <= nu; ++i) {
            double u = u0 + (u1 - u0) * i / nu;
            Vec3 n = s.normal(u, v);
            if (!same_sense)
                n = n * -1.0;
            mesh.push_vertex(s.point(u, v), n);
        }
    }
    uint32_t w = (uint32_t) (nu + 1);
    for (uint32_t j = 0; j < (uint32_t) nv; ++j)
        for (uint32_t i = 0; i < (uint32_t) nu; ++i) {
            uint32_t a = base + j * w + i, b = a + 1, c = a + w, d = c + 1;
            if (same_sense) {
                mesh.push_index(a);
                mesh.push_index(b);
                mesh.push_index(d);
                mesh.push_index(a);
                mesh.push_index(d);
                mesh.push_index(c);
            } else {
                mesh.push_index(a);
                mesh.push_index(d);
                mesh.push_index(b);
                mesh.push_index(a);
                mesh.push_index(c);
                mesh.push_index(d);
            }
        }
    return true;
}

// ---- periodic paths ---------------------------------------------------------------
bool tessellate_periodic_winding(const Surface &s, const std::vector<LoopUv> &loops_uv, const TessParams &tp,
                                 bool same_sense, Mesh &mesh) {
    auto pu = s.u_period();
    if (!pu)
        return false;
    std::vector<const LoopUv *> winders;
    for (const LoopUv &l : loops_uv)
        if (l.w != 0)
            winders.push_back(&l);
    if (winders.size() != 1 || std::abs(winders[0]->w) != 1 || winders[0]->uv.size() < 3)
        return false;
    const LoopUv &wl = *winders[0];
    double vmin = INF, vmax = -INF;
    for (const Uv &p : wl.uv) {
        vmin = std::min(vmin, p[1]);
        vmax = std::max(vmax, p[1]);
    }
    if (FDBG)
        std::fprintf(stderr, "FDBG winding %-10s vext=%.4g caps=%d\n", surf_kind(s), vmax - vmin,
                     (int) s.v_caps().has_value());

    double cb = -INF, ct = INF;
    if (auto caps = s.v_caps()) {
        cb = caps->first;
        ct = caps->second;
    }
    // A FLAT winding loop — every vertex at one v, e.g. a full circle bounding a cone that closes at
    // its apex (r0 == 0), or a cylinder capped at a pole — has zero v-extent yet is NOT degenerate:
    // it winds a full period in u and the face is closed by sweeping to the surface's finite v-cap
    // (the apex/pole), which the vfar logic below already targets. Reject the zero-extent loop only
    // when there is no finite cap to close it toward (a genuinely collapsed loop).
    const bool flat_v = !(vmax - vmin > 1e-9 * std::max(std::max(std::abs(vmax), std::abs(vmin)), 1.0));
    if (flat_v && !(std::isfinite(cb) || std::isfinite(ct)))
        return false;
    auto below = [&](double c) { return c + 1e-4 * std::max(std::abs(vmax - c), 1.0); };
    auto above = [&](double c) { return c - 1e-4 * std::max(std::abs(c - vmin), 1.0); };
    double vfar;
    bool cbf = std::isfinite(cb), ctf = std::isfinite(ct);
    if (cbf && ctf) {
        vfar = wl.interior_above ? above(ct) : below(cb);
    } else if (cbf && !ctf) {
        vfar = below(cb);
    } else if (!cbf && ctf) {
        vfar = above(ct);
    } else {
        if (auto pv = s.v_period()) {
            if (vmax - vmin >= *pv - 1e-9)
                return false;
        }
        vfar = wl.interior_above ? vmax : vmin;
    }
    double u0 = wl.uv[0][0];
    double uend = wl.uv.back()[0];
    std::vector<Uv> poly = wl.uv;
    double du = s.u_step(tp.deflection, tp.max_angle);
    int n = (int) std::clamp((int) std::ceil(std::abs(uend - u0) / du), 2, 256);
    for (int k = 0; k <= n; ++k)
        poly.push_back({uend + (u0 - uend) * k / n, vfar});
    std::vector<std::vector<Uv>> all = {poly};
    for (const LoopUv &l : loops_uv)
        if (l.w == 0)
            all.push_back(l.uv);
    return emit_uv_region(s, all, tp, same_sense, mesh);
}

// Normalized cumulative 3D arc length along a ring of UV points (chord length between consecutive
// surface points / total). This is the correspondence parameter for the loft: two rings evaluated at
// the same fraction sit at the same angular position around the tube, so linking them makes a
// "vertical" quad strip rather than a diagonal spiral. Falls back to index-fraction for a null-length
// ring so the merge below still terminates.
std::vector<double> ring_arc_norm(const Surface &s, const std::vector<Uv> &r) {
    std::vector<double> c(r.size(), 0.0);
    if (r.size() < 2)
        return c;
    Vec3 prev = s.point(r[0][0], r[0][1]);
    for (size_t k = 1; k < r.size(); ++k) {
        Vec3 cur = s.point(r[k][0], r[k][1]);
        c[k] = c[k - 1] + (cur - prev).norm();
        prev = cur;
    }
    double tot = c.back();
    if (tot > 1e-300)
        for (double &x : c)
            x /= tot;
    else
        for (size_t k = 0; k < c.size(); ++k)
            c[k] = (double) k / (double) (c.size() - 1);
    return c;
}

// Two-pointer arc-length strip merge of the two boundary rings (bottom, top) of a periodic band.
// Returns the aligned quad triangulation (2 tris/quad) over a COMBINED vertex list [bottom | top]:
// bottom vertex i is index i, top vertex j is index bottom.size()+j. Every triangle uses ONLY
// original ring vertices — no interior/Steiner point is created — so no shared boundary vertex moves
// and the band stays watertight to its neighbours; the closed-U seam closes exactly as before because
// the ring endpoints (u=c and u=c+period) evaluate to the same surface point and the per-solid weld
// fuses them. Because we always advance whichever ring is BEHIND in normalized arc length, the two
// linked vertices never differ by more than one segment in arc length: the strip cannot drift/spiral,
// which is the whole point (libtess2's monotone triangulation of bottom+reversed-top drifts).
std::vector<Tri> band_loft_strip(const std::vector<double> &sb, const std::vector<double> &st, size_t nb, size_t nt) {
    std::vector<Tri> tris;
    if (nb < 2 || nt < 2)
        return tris;
    tris.reserve(nb + nt);
    auto BI = [](size_t i) { return (uint32_t) i; };
    auto TI = [&](size_t j) { return (uint32_t) (nb + j); };
    size_t i = 0, j = 0;
    while (i + 1 < nb || j + 1 < nt) {
        bool adv_bottom;
        if (i + 1 >= nb)
            adv_bottom = false;
        else if (j + 1 >= nt)
            adv_bottom = true;
        else
            adv_bottom = sb[i + 1] <= st[j + 1];
        if (adv_bottom) {
            tris.push_back({BI(i), BI(i + 1), TI(j)});
            ++i;
        } else {
            tris.push_back({BI(i), TI(j), TI(j + 1)});
            ++j;
        }
    }
    return tris;
}

// Max cross-ring arc-length skew of a strip: over every triangle edge that links a bottom vertex to a
// top vertex, the largest |arc_bottom - arc_top|. Aligned quads keep this ~one segment; a drifting
// (twisted) triangulation lets it grow toward ~0.5. Used only for ADA_BAND_DEBUG evidence.
double strip_arc_skew(const std::vector<Tri> &tris, const std::vector<double> &sb, const std::vector<double> &st,
                      size_t nb) {
    double mx = 0.0;
    for (const Tri &t : tris)
        for (int k = 0; k < 3; ++k) {
            uint32_t a = t[k], b = t[(k + 1) % 3];
            bool a_bot = a < nb, b_bot = b < nb;
            if (a_bot == b_bot)
                continue; // same ring: not a connecting edge
            double arc_b = a_bot ? sb[a] : sb[b];
            double arc_t = a_bot ? st[b - nb] : st[a - nb];
            mx = std::max(mx, std::abs(arc_b - arc_t));
        }
    return mx;
}

// Structured arc-length loft of a band's two boundary rings into aligned quads, then the SAME
// refine/emit tail as emit_uv_region (refine_uv adds curvature subdivision in u and v for a bending
// tube; no pins, so the boundary is handled exactly as the prior band path did). This REPLACES
// libtess2's monotone CDT of (bottom + reversed-top), which linked bottom[i] to a drifting top[k] and
// so spiralled the tube.
bool emit_band_loft(const Surface &s, const std::vector<Uv> &bottom, const std::vector<Uv> &top, const TessParams &tp,
                    bool same_sense, Mesh &mesh) {
    const size_t nb = bottom.size(), nt = top.size();
    if (nb < 2 || nt < 2)
        return false;
    std::vector<double> sb = ring_arc_norm(s, bottom);
    std::vector<double> st = ring_arc_norm(s, top);
    std::vector<Tri> tris = band_loft_strip(sb, st, nb, nt);
    if (tris.empty())
        return false;

    std::vector<Uv> verts;
    verts.reserve(nb + nt);
    for (const Uv &p : bottom)
        verts.push_back(p);
    for (const Uv &p : top)
        verts.push_back(p);

    if (BANDDBG) {
        // Side-by-side: the legacy libtess2 triangulation of the same rings, scored on the same skew
        // metric, so the twist is visible from one run. run_tess2 emits no interior points, so every
        // legacy output vertex is an original ring vertex — recoverable by nearest-ring-vertex match.
        double umn = INF, umx = -INF, vmn = INF, vmx = -INF;
        for (const Uv &p : verts) {
            umn = std::min(umn, p[0]);
            umx = std::max(umx, p[0]);
            vmn = std::min(vmn, p[1]);
            vmx = std::max(vmx, p[1]);
        }
        auto [su2, sv2] = metric_scale(s, umn, umx, vmn, vmx);
        std::vector<Uv> poly = bottom;
        for (auto it = top.rbegin(); it != top.rend(); ++it)
            poly.push_back(*it);
        Tess2Out lg = run_tess2({poly}, su2, sv2);
        double legacy_skew = -1.0;
        if (lg.ok) {
            // map each legacy vertex to (ring, arc) by nearest original ring vertex in UV
            std::vector<uint32_t> ring_idx(lg.verts.size());
            std::vector<char> ring_is_bot(lg.verts.size());
            for (size_t vk = 0; vk < lg.verts.size(); ++vk) {
                double best = INF;
                uint32_t bi = 0;
                char bot = 1;
                for (size_t q = 0; q < verts.size(); ++q) {
                    double d = std::abs(verts[q][0] - lg.verts[vk][0]) + std::abs(verts[q][1] - lg.verts[vk][1]);
                    if (d < best) {
                        best = d;
                        bot = q < nb ? 1 : 0;
                        bi = bot ? (uint32_t) q : (uint32_t) (q - nb);
                    }
                }
                ring_idx[vk] = bi;
                ring_is_bot[vk] = bot;
            }
            legacy_skew = 0.0;
            for (const Tri &t : lg.tris)
                for (int k = 0; k < 3; ++k) {
                    uint32_t a = t[k], b = t[(k + 1) % 3];
                    if (ring_is_bot[a] == ring_is_bot[b])
                        continue;
                    double arc_b = ring_is_bot[a] ? sb[ring_idx[a]] : sb[ring_idx[b]];
                    double arc_t = ring_is_bot[a] ? st[ring_idx[b]] : st[ring_idx[a]];
                    legacy_skew = std::max(legacy_skew, std::abs(arc_b - arc_t));
                }
        }
        double seg = 0.0;
        for (size_t k = 1; k < nb; ++k)
            seg = std::max(seg, sb[k] - sb[k - 1]);
        for (size_t k = 1; k < nt; ++k)
            seg = std::max(seg, st[k] - st[k - 1]);
        std::fprintf(stderr,
                     "[BANDDBG] face=%lld bottom=%zu top=%zu tris=%zu loft_arc_skew=%.4f "
                     "legacy_arc_skew=%.4f max_seg=%.4f%s\n",
                     (long long) g_cur_face_id, nb, nt, tris.size(), strip_arc_skew(tris, sb, st, nb), legacy_skew, seg,
                     strip_arc_skew(tris, sb, st, nb) <= seg + 1e-9 ? " ALIGNED" : " DRIFT");
    }

    double umin = INF, umax = -INF, vmin = INF, vmax = -INF;
    for (const Uv &p : verts) {
        umin = std::min(umin, p[0]);
        umax = std::max(umax, p[0]);
        vmin = std::min(vmin, p[1]);
        vmax = std::max(vmax, p[1]);
    }
    face_notes().band = true;
    const bool keep = tp.libtess2.freeze_boundary || face_notes().keep_borders;
    auto [su, sv] = metric_scale(s, umin, umax, vmin, vmax);
    refine_and_emit(s, std::move(verts), std::move(tris), su, sv, tp, same_sense, mesh, {}, keep,
                    tp.libtess2.converged_frac);
    return true;
}

bool tessellate_periodic_band(const Surface &s, const std::vector<LoopUv> &loops_uv, const TessParams &tp,
                              bool same_sense, Mesh &mesh) {
    auto puopt = s.u_period();
    if (!puopt)
        return false;
    double per = *puopt;
    struct BandCurve {
        std::vector<Uv> pts;
        bool interior_above;
    };
    std::vector<BandCurve> curves;
    std::vector<std::vector<Uv>> holes;
    std::optional<double> seam;
    for (const LoopUv &l : loops_uv) {
        if (l.w == 0) {
            holes.push_back(l.uv);
            continue;
        }
        if (std::abs(l.w) != 1 || l.uv.size() < 3)
            return false;
        std::vector<Uv> ext = l.uv;
        ext.push_back({l.uv[0][0] + l.w * per, l.uv[0][1]});
        if (!seam)
            seam = ext[0][0];
        double c = *seam;
        std::optional<std::pair<size_t, Uv>> cut;
        for (size_t i = 0; i + 1 < ext.size() && !cut; ++i) {
            double u0 = ext[i][0], u1 = ext[i + 1][0];
            long k0 = (long) std::floor((std::min(u0, u1) - c) / per);
            for (long k = k0; k <= k0 + 2; ++k) {
                double cv = c + k * per;
                if (std::abs(u0 - cv) < 1e-12) {
                    cut = std::make_pair(i, ext[i]);
                    break;
                }
                if ((u0 - cv) * (u1 - cv) <= 0.0 && std::abs(u1 - u0) > 1e-12) {
                    double t = (cv - u0) / (u1 - u0);
                    if (t >= 0.0 && t <= 1.0) {
                        double v = ext[i][1] + t * (ext[i + 1][1] - ext[i][1]);
                        cut = std::make_pair(i, Uv{cv, v});
                        break;
                    }
                }
            }
        }
        if (!cut)
            return false;
        size_t ci = cut->first;
        Uv cp = cut->second;
        size_t n = l.uv.size();
        std::vector<Uv> open;
        open.push_back(cp);
        for (size_t j = 1; j <= n; ++j) {
            size_t idx = (ci + j) % n;
            double wraps = (double) ((ci + j) / n);
            const Uv &p = l.uv[idx];
            open.push_back({p[0] + wraps * l.w * per, p[1]});
        }
        open.push_back({cp[0] + l.w * per, cp[1]});
        // dedup consecutive
        std::vector<Uv> dd;
        for (const Uv &p : open)
            if (dd.empty() || std::abs(p[0] - dd.back()[0]) >= 1e-12 || std::abs(p[1] - dd.back()[1]) >= 1e-12)
                dd.push_back(p);
        open.swap(dd);
        if (l.w < 0)
            std::reverse(open.begin(), open.end());
        double shift = std::round((open[0][0] - c) / per) * per;
        if (shift != 0.0)
            for (Uv &p : open)
                p[0] -= shift;
        curves.push_back({open, l.interior_above});
    }
    if (curves.empty())
        return false;
    auto mean_v = [](const BandCurve &c) {
        double s = 0;
        for (const Uv &p : c.pts)
            s += p[1];
        return s / c.pts.size();
    };
    std::stable_sort(curves.begin(), curves.end(),
                     [&](const BandCurve &a, const BandCurve &b) { return mean_v(a) < mean_v(b); });
    if (curves.size() % 2 == 1) {
        auto caps = s.v_caps();
        if (!caps)
            return false;
        double c = seam ? *seam : 0.0;
        bool top_wants = !curves.empty() && curves.back().interior_above;
        bool bot_wants = !curves.empty() && !curves.front().interior_above;
        auto cap_line = [&](double vcap) {
            int n = (int) std::clamp((int) std::ceil(per / s.u_step(tp.deflection, tp.max_angle)), 2, 256);
            std::vector<Uv> out;
            for (int i = 0; i <= n; ++i)
                out.push_back({c + per * i / n, vcap});
            return out;
        };
        if (top_wants && std::isfinite(caps->second)) {
            curves.push_back({cap_line(caps->second), false});
            std::stable_sort(curves.begin(), curves.end(),
                             [&](const BandCurve &a, const BandCurve &b) { return mean_v(a) < mean_v(b); });
        } else if (bot_wants && std::isfinite(caps->first)) {
            curves.insert(curves.begin(), {cap_line(caps->first), true});
        } else {
            return false;
        }
    }
    if (mesh.part)
        mesh.part->expect(curves.size() / 2);
    bool any = false;
    for (size_t i = 0; i + 1 < curves.size(); i += 2) {
        const BandCurve &bottom = curves[i];
        const BandCurve &top = curves[i + 1];
        double vb = mean_v(bottom), vt = mean_v(top);
        // Holes that fall inside this band's v-span: a simple ring-to-ring loft cannot carve a hole,
        // so a holed band keeps the libtess2 CDT path below (correctness over de-twist for that case).
        std::vector<std::vector<Uv>> band_holes;
        for (const auto &h : holes) {
            double hv = 0;
            for (const Uv &p : h)
                hv += p[1];
            hv /= std::max((size_t) 1, h.size());
            if (hv >= std::min(vb, vt) && hv <= std::max(vb, vt)) {
                double hu = 0;
                for (const Uv &p : h)
                    hu += p[0];
                hu /= std::max((size_t) 1, h.size());
                double c = bottom.pts[0][0];
                double shift = std::round((hu - (c + per / 2.0)) / per) * per;
                std::vector<Uv> hh = h;
                if (shift != 0.0)
                    for (Uv &p : hh)
                        p[0] -= shift;
                band_holes.push_back(std::move(hh));
            }
        }
        // Default: structured arc-length loft (aligned quads, cannot twist). Fall back to libtess2's
        // monotone triangulation only when the band has a hole (loft can't represent it) or a ring is
        // degenerate, or when ADA_BAND_LEGACY forces the pre-fix path.
        if (!BAND_LEGACY && band_holes.empty() && bottom.pts.size() >= 2 && top.pts.size() >= 2) {
            any |= emit_band_loft(s, bottom.pts, top.pts, tp, same_sense, mesh);
            continue;
        }
        if (BANDDBG)
            std::fprintf(stderr, "[BANDDBG] face=%lld FALLBACK-LEGACY bottom=%zu top=%zu band_holes=%zu\n",
                         (long long) g_cur_face_id, bottom.pts.size(), top.pts.size(), band_holes.size());
        std::vector<Uv> poly = bottom.pts;
        for (auto it = top.pts.rbegin(); it != top.pts.rend(); ++it)
            poly.push_back(*it);
        std::vector<std::vector<Uv>> contours = {poly};
        for (auto &hh : band_holes)
            contours.push_back(std::move(hh));
        any |= emit_uv_region(s, contours, tp, same_sense, mesh);
    }
    return any;
}

bool complement_interior(const std::vector<std::vector<Uv>> &contours) {
    if (contours.size() < 2)
        return false;
    auto centroid = [](const std::vector<Uv> &c) -> Uv {
        double n = std::max((size_t) 1, c.size());
        double x = 0, y = 0;
        for (const Uv &p : c) {
            x += p[0];
            y += p[1];
        }
        return {x / n, y / n};
    };
    size_t outer = 0;
    double best = -1;
    for (size_t i = 0; i < contours.size(); ++i) {
        double a = std::abs(poly_area(contours[i]));
        if (a >= best) { // >= : last maximal wins, matching Rust Iterator::max_by
            best = a;
            outer = i;
        }
    }
    for (size_t k = 0; k < contours.size(); ++k)
        if (k != outer && !point_in_poly(centroid(contours[k]), contours[outer]))
            return true;
    return false;
}

bool tessellate_periodic_complement(const Surface &s, const std::vector<std::vector<Uv>> &contours, double per_u,
                                    const TessParams &tp, bool same_sense, Mesh &mesh) {
    double umin = INF, vmin = INF, vmax = -INF;
    for (const auto &c : contours)
        for (const Uv &p : c) {
            umin = std::min(umin, p[0]);
            vmin = std::min(vmin, p[1]);
            vmax = std::max(vmax, p[1]);
        }
    double pad = (vmax - vmin) * 1e-3 + 1e-6;
    double vlo = vmin - pad, vhi = vmax + pad;
    if (auto caps = s.v_caps()) {
        double m = 1e-4 * std::max(std::abs(vhi - vlo), 1.0);
        if (std::isfinite(caps->first))
            vlo = std::max(vlo, caps->first + m);
        if (std::isfinite(caps->second))
            vhi = std::min(vhi, caps->second - m);
    }
    double u0 = umin - 1e-6;
    std::vector<std::vector<Uv>> all;
    all.push_back({{u0, vlo}, {u0 + per_u, vlo}, {u0 + per_u, vhi}, {u0, vhi}});
    for (const auto &c : contours)
        all.push_back(c);
    return emit_uv_region(s, all, tp, same_sense, mesh);
}

// ---- plane fit fallbacks ----------------------------------------------------------
bool surface_is_planar(const Surface &s) {
    if (dynamic_cast<const PlaneSurface *>(&s))
        return true;
    const auto *b = dynamic_cast<const BSplineSurface *>(&s);
    if (!b)
        return false;
    const auto &cps = b->ctrl;
    if (cps.size() < 3)
        return true;
    Vec3 o = cps[0];
    Vec3 a = cps[0];
    double amax = -1;
    for (const Vec3 &p : cps) {
        double d = (o - p).norm();
        if (d > amax) {
            amax = d;
            a = p;
        }
    }
    Vec3 da = a - o;
    if (da.norm() < 1e-9)
        return true;
    Vec3 normal{0, 0, 0};
    for (const Vec3 &p : cps) {
        Vec3 n = da.cross(p - o);
        if (n.norm() > normal.norm())
            normal = n;
    }
    if (normal.norm() < 1e-12)
        return true;
    Vec3 n = normal.normalized();
    double span = 0;
    for (const Vec3 &p : cps)
        span = std::max(span, (p - o).norm());
    for (const Vec3 &p : cps)
        if (std::abs((p - o).dot(n)) > 1e-3 * span + 1e-6)
            return false;
    return true;
}

std::shared_ptr<PlaneSurface> fit_plane(const std::vector<Loop3> &loops) {
    auto plane = loops.empty() ? nullptr : plane_of_polygon(loops[0].pts);
    if (!plane)
        return nullptr;
    const Vec3 c = plane->f.o, n = plane->f.z;
    double span = 0, dev = 0;
    for (const Loop3 &l : loops)
        for (const Vec3 &p : l.pts) {
            dev = std::max(dev, std::abs((p - c).dot(n)));
            span = std::max(span, (p - c).norm());
        }
    if (dev > 1e-3 * std::max(span, 1e-9) + 1e-6)
        return nullptr;
    return plane;
}

// A sphere as seen from a point of it: all others have one place each in a plane, with no seam and no pole, and circles
// stay circles, so a Delaunay triangulation there is one on the sphere.
struct SeenSphere : Surface {
    Frame f; // z towards the eye
    double r;
    SeenSphere(const SphereSurface &s, const Vec3 &eye)
        : f(Frame::from_axis_ref(s.f.o, eye, any_across(eye))), r(s.r) {}
    static Vec3 any_across(const Vec3 &d) {
        return std::abs(d.x) < 0.6 ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
    }
    Vec3 normal(double u, double v) const override {
        const double q = u * u + v * v, k = 1.0 / (q + 1.0);
        return f.x * (2.0 * u * k) - f.y * (2.0 * v * k) + f.z * ((q - 1.0) * k);
    }
    Vec3 point(double u, double v) const override {
        return f.o + normal(u, v) * r;
    }
    bool uv(const Vec3 &p, double, double, double &u, double &v) const override {
        const Vec3 l = f.to_local(p).normalized();
        const double k = 1.0 - l.z;
        if (!(k > 1e-14))
            return false;
        u = l.x / k;
        v = -l.y / k;
        return true;
    }
    double approx_size() const override {
        return std::abs(r) * 2.0;
    }
};

// A cone as seen along its axis: no seam, a tip like any other point, and a straight line stays one.
struct SeenCone : Surface {
    const ConeSurface &c;
    double nappe, turn; // +-1 each: side of the tip, and whether y is turned to keep outside up
    SeenCone(const ConeSurface &cone, double v)
        : c(cone), nappe(cone.radius_at(v) < 0 ? -1.0 : 1.0), turn(cone.semi_angle > 0 ? -1.0 : 1.0) {}
    double around(double x, double y) const {
        return std::atan2(turn * y * nappe, x * nappe);
    }
    Vec3 point(double x, double y) const override {
        return c.f.to_world(x, turn * y, (nappe * std::hypot(x, y) - c.r0) / std::tan(c.semi_angle));
    }
    Vec3 normal(double x, double y) const override {
        return c.normal(around(x, y), 0);
    }
    bool uv(const Vec3 &p, double, double, double &x, double &y) const override {
        const Vec3 l = c.f.to_local(p);
        x = l.x;
        y = turn * l.y;
        return true;
    }
    double approx_size() const override {
        return c.approx_size();
    }
};

// What a triangulation between fixed points starts from: outline first, holes after it.
struct Opened {
    std::vector<std::vector<Uv>> loops;
    std::vector<std::vector<Vec3>> pins;
    std::vector<Uv> inner;
};

double about_corner_area(const std::vector<Uv> &c) { // digits: far from (0, 0) poly_area has few
    double a = 0;
    for (size_t i = 1; i + 1 < c.size(); ++i)
        a += (c[i][0] - c[0][0]) * (c[i + 1][1] - c[0][1]) - (c[i][1] - c[0][1]) * (c[i + 1][0] - c[0][0]);
    return a / 2.0;
}

// The loops as seen: one of them has to be the outline, with the face inside it, and all others holes in it.
bool open_seen(const Surface &seen, const std::vector<Loop3> &loops, int side, Opened &out) {
    out = {};
    size_t outer = 0, outlines = 0;
    for (const Loop3 &l : loops) {
        std::vector<Uv> uv(l.pts.size());
        for (size_t i = 0; i < l.pts.size(); ++i)
            if (!seen.uv(l.pts[i], 0, 0, uv[i][0], uv[i][1]))
                return false;
        if (about_corner_area(uv) * side > 0) {
            outer = out.loops.size();
            ++outlines;
        }
        out.loops.push_back(std::move(uv));
        out.pins.push_back(l.pts);
    }
    if (outlines != 1)
        return false;
    std::swap(out.loops[0], out.loops[outer]);
    std::swap(out.pins[0], out.pins[outer]);
    return std::all_of(out.loops.begin() + 1, out.loops.end(), [&](const std::vector<Uv> &hole) {
        const auto in =
            std::count_if(hole.begin(), hole.end(), [&](const Uv &p) { return point_in_poly(p, out.loops[0]); });
        return 2 * in > (long) hole.size(); // some may lie on the outline
    });
}

// The face of a sphere, seen from a point that isn't on it: from there it has one outline, and all else are holes.
bool open_sphere(const SphereSurface &s, const std::vector<Loop3> &loops, const TessParams &tp, int side,
                 std::optional<SeenSphere> &seen, Opened &out) {
    std::vector<Vec3> all;
    for (const Loop3 &l : loops)
        for (const Vec3 &p : l.pts)
            all.push_back((p - s.f.o).normalized());
    // The middle of what each loop leaves out; beside its longest sides, where that is no simple shape.
    std::vector<std::pair<double, Vec3>> eyes;
    const auto add = [&](const Vec3 &d) {
        if (!(d.norm() > 1e-9))
            return;
        const Vec3 e = d.normalized();
        double near = INF;
        for (const Vec3 &p : all)
            near = std::min(near, (p - e).dot(p - e));
        eyes.push_back({-near, e});
    };
    size_t from = 0;
    for (const Loop3 &l : loops) {
        const size_t n = l.pts.size();
        Vec3 middle{0, 0, 0};
        std::vector<std::pair<double, size_t>> sides;
        for (size_t i = 0; i < n; ++i) {
            const Vec3 &p = all[from + i], &q = all[from + (i + 1) % n];
            middle = middle + (p - all[from]).cross(q - all[from]);
            sides.push_back({-(q - p).norm(), i});
        }
        add(middle * (double) -side);
        const size_t some = std::min<size_t>(n, 8);
        std::partial_sort(sides.begin(), sides.begin() + (long) some, sides.end());
        for (size_t k = 0; k < some; ++k) {
            const Vec3 &p = all[from + sides[k].second], &q = all[from + (sides[k].second + 1) % n];
            add(p + q + p.cross(q - p) * (double) -side); // off by half its length
        }
        from += n;
    }
    std::sort(eyes.begin(), eyes.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
    for (const auto &[near, eye] : eyes) {
        if (!(near < -1e-12))
            break;
        seen.emplace(s, eye);
        if (!open_seen(*seen, loops, side, out))
            continue;
        // Rings about the eye's axis, from the far side towards it.
        const double step = 0.85 * s.u_step(tp.deflection, tp.max_angle);
        const int rings = (int) std::ceil(PI / step);
        for (int j = 0; j < rings; ++j) {
            const double away = PI * j / rings, far = std::tan(away / 2.0);
            const int n = j == 0 ? 1 : std::max(3, (int) std::ceil(TWO_PI * std::sin(away) / step));
            for (int i = 0; i < n; ++i) {
                const double a = TWO_PI * (i + 0.5 * (j % 2)) / n;
                const Uv p{far * std::cos(a), far * std::sin(a)};
                if (!uv_inside(out.loops, p))
                    continue;
                const Vec3 at = seen->normal(p[0], p[1]);
                bool clear = true; // of the edges' points: no slivers
                for (size_t k = 0; k < all.size() && clear; ++k)
                    clear = (all[k] - at).dot(all[k] - at) > 0.16 * step * step;
                if (clear)
                    out.inner.push_back(p);
            }
        }
        return true;
    }
    return false;
}

// The face of a cone or torus in (u, v), cut open along one seam where it goes round.
class Unrolled {
public:
    Unrolled(const Surface &s, const TessParams &tp, int side)
        : s_(s), side_(side), pu_(s.u_period().value_or(TWO_PI)), pv_(s.v_period().value_or(0.0)),
          du_(s.u_step(tp.deflection, tp.max_angle)), dv_(s.v_step(tp.deflection, tp.max_angle)) {
        if (const auto caps = s.v_caps()) {
            has_tip_ = true;
            tip_ = std::isfinite(caps->first) ? caps->first : caps->second;
            at_tip_ = s.point(0, tip_);
        }
    }

    bool open(const std::vector<Loop3> &loops, Opened &out) {
        std::vector<Line> around, holes, outer;
        for (const Loop3 &l : loops) {
            Line o;
            if (!read(l.pts, o))
                return false;
            const bool left = about_corner_area(o.uv) * side_ > 0;
            (o.wu != 0 || o.wv != 0 ? around : left ? outer : holes).push_back(std::move(o));
        }
        if (outer.size() + (around.empty() ? 0 : 1) > 1)
            return false; // two faces
        Line all;
        if (!outer.empty())
            all = std::move(outer[0]);
        else if (around.empty() ? !everything(holes, all) : !band(around, holes, all))
            return false;
        out = {};
        out.loops.push_back(std::move(all.uv));
        out.pins.push_back(std::move(all.pin));
        for (Line &h : holes) {
            if (!bring_inside(h, out.loops[0]))
                return false;
            out.loops.push_back(std::move(h.uv));
            out.pins.push_back(std::move(h.pin));
        }
        if (pv_ > 0) // a cone is straight in one direction: its edges' points do
            fill(out);
        return true;
    }

private:
    struct Line {
        std::vector<Uv> uv;
        std::vector<Vec3> pin;
        int wu = 0, wv = 0; // how often it goes round

        void add(const Uv &p, const Vec3 &at) {
            uv.push_back(p);
            pin.push_back(at);
        }
        void shift(double du, double dv) {
            for (Uv &p : uv)
                p = {p[0] + du, p[1] + dv};
        }
    };
    const Surface &s_;
    int side_; // of a loop on which the face lies: 1 for the left, in parameters
    double pu_, pv_, du_, dv_;
    bool has_tip_ = false;
    double tip_ = 0; // its v
    Vec3 at_tip_{0, 0, 0};

    static double nearest(double x, double to, double period) {
        return period > 0 ? x + std::round((to - x) / period) * period : x;
    }
    bool is_tip(const Vec3 &p) const {
        return has_tip_ && (p - at_tip_).norm() < 1e-7 * std::max(s_.approx_size(), 1.0);
    }
    // Along the tip from u by d.
    void along_tip(Line &o, double u, double d) const {
        const int n = std::max(1, (int) std::ceil(std::abs(d) / du_));
        for (int k = 0; k <= n; ++k)
            o.add({u + d * k / n, tip_}, at_tip_);
    }
    bool read(const std::vector<Vec3> &pts, Line &o) const {
        const size_t n = pts.size();
        size_t start = 0;
        while (start < n && is_tip(pts[start]))
            ++start;
        if (start == n)
            return false;
        double u = 0, v = 0, u0 = 0, v0 = 0;
        for (size_t i = 0; i <= n; ++i) {
            const Vec3 &p = pts[(start + i) % n], &before = pts[(start + i + n - 1) % n];
            if (i > 0 && i < n && is_tip(p))
                continue; // drawn when it is left
            double a = 0, b = 0;
            if (!s_.uv(p, Surface::NAN_HINT, Surface::NAN_HINT, a, b))
                return false;
            if (i == 0) {
                u0 = a;
                v0 = b;
            } else if (is_tip(before)) { // the face lies to one side of its loop, so there is one way round only
                const int way = tip_ > v ? -side_ : side_;
                double d = nearest(a, u, pu_) - u;
                if (std::abs(d) < 1e-9)
                    d = way * pu_;
                else if (d * way < 0)
                    d += way * pu_;
                along_tip(o, u, d);
                a = u + d;
            } else {
                a = nearest(a, u, pu_);
                b = nearest(b, v, pv_);
            }
            u = a;
            v = b;
            if (i < n)
                o.add({u, v}, p);
        }
        o.wu = (int) std::lround((u - u0) / pu_);
        o.wv = pv_ > 0 ? (int) std::lround((v - v0) / pv_) : 0;
        return o.uv.size() >= 3;
    }
    // Points between two, the same for both sides of the seam.
    std::vector<Uv> between(const Uv &a, const Uv &b) const {
        const double by_u = std::isfinite(du_) ? std::abs(b[0] - a[0]) / du_ : 0;
        const double by_v = std::isfinite(dv_) ? std::abs(b[1] - a[1]) / dv_ : 0;
        const int n = std::max(1, (int) std::ceil(std::max(by_u, by_v)));
        std::vector<Uv> out;
        for (int k = 1; k < n; ++k)
            out.push_back({a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n});
        return out;
    }
    bool crosses(const Uv &from, const Uv &to, const std::vector<Line> &loops) const {
        const Uv d{(to[0] - from[0]) * 1e-6, (to[1] - from[1]) * 1e-6}; // it begins and ends on them
        const Uv a{from[0] + d[0], from[1] + d[1]}, b{to[0] - d[0], to[1] - d[1]};
        const double low = std::min(a[0], b[0]), high = std::max(a[0], b[0]);
        for (const Line &l : loops)
            for (size_t i = 0; i < l.uv.size(); ++i) {
                Uv p = l.uv[i], q = l.uv[(i + 1) % l.uv.size()];
                if (i + 1 == l.uv.size())
                    q = {q[0] + l.wu * pu_, q[1] + l.wv * pv_};
                const double lo = std::min(p[0], q[0]), hi = std::max(p[0], q[0]);
                for (int k = (int) std::floor((low - hi) / pu_); k <= (int) std::ceil((high - lo) / pu_); ++k)
                    for (int m = pv_ > 0 ? -2 : 0; m <= (pv_ > 0 ? 2 : 0); ++m)
                        if (segments_cross(a, b, {p[0] + k * pu_, p[1] + m * pv_}, {q[0] + k * pu_, q[1] + m * pv_}))
                            return true;
            }
        return false;
    }
    void start_at(Line &o, size_t to) const { // its first point at both ends
        Line r;
        r.wu = o.wu;
        r.wv = o.wv;
        const size_t n = o.uv.size();
        for (size_t i = 0; i <= n; ++i) {
            const size_t at = (to + i) % n;
            const size_t k = (to + i) / n; // how often it has gone round by then
            r.add({o.uv[at][0] + (double) k * o.wu * pu_, o.uv[at][1] + (double) k * o.wv * pv_}, o.pin[at]);
        }
        o = std::move(r);
    }
    void seam(Line &all, const std::vector<Uv> &points, double du, double dv, bool back) const {
        for (size_t i = 0; i < points.size(); ++i) {
            const Uv &p = points[back ? points.size() - 1 - i : i];
            all.add({p[0] + du, p[1] + dv}, s_.point(p[0], p[1]));
        }
    }
    // One loop round the surface and the tip beside it, or two loops.
    bool band(std::vector<Line> &around, const std::vector<Line> &holes, Line &all) const {
        Line &a = around[0];
        if (around.size() > 2 || std::abs(a.wu) + std::abs(a.wv) != 1)
            return false;
        std::vector<Line> in_the_way = holes;
        in_the_way.insert(in_the_way.end(), around.begin(), around.end());
        const size_t n = a.uv.size();
        const int axis = a.wu != 0 ? 0 : 1; // the parameter that goes round
        const int up = axis == 0 ? side_ * a.wu : -side_ * a.wv;
        struct Try {
            double far;
            size_t i, j;
            Uv to;
        };
        std::vector<Try> tries;
        if (around.size() == 1) {
            if (axis != 0 || !has_tip_ || (tip_ > a.uv[0][1]) != (up > 0))
                return false;
            for (size_t i = 0; i < n; ++i)
                tries.push_back({std::abs(tip_ - a.uv[i][1]), i, 0, {a.uv[i][0], tip_}});
        } else {
            const Line &b = around[1];
            if (a.wu + b.wu != 0 || a.wv + b.wv != 0)
                return false;
            const auto [su, sv] = metric_scale(s_, a.uv[0][0], a.uv[0][0] + pu_, a.uv[0][1] - 0.5, a.uv[0][1] + 0.5);
            const double wide = axis == 0 ? pv_ : pu_; // the period across
            for (size_t i = 0; i < n; ++i) {
                Try best{INF, i, 0, {}};
                for (size_t j = 0; j < b.uv.size(); ++j) {
                    Uv q = b.uv[j];
                    q[axis] = nearest(q[axis], a.uv[i][axis], axis == 0 ? pu_ : pv_);
                    double across = (q[1 - axis] - a.uv[i][1 - axis]) * up;
                    if (wide > 0)
                        across -= std::floor(across / wide) * wide;
                    if (across <= 0)
                        continue;
                    q[1 - axis] = a.uv[i][1 - axis] + across * up;
                    const double far = std::hypot((q[0] - a.uv[i][0]) * su, (q[1] - a.uv[i][1]) * sv);
                    if (far < best.far)
                        best = {far, i, j, q};
                }
                if (std::isfinite(best.far))
                    tries.push_back(best);
            }
        }
        std::sort(tries.begin(), tries.end(), [](const Try &x, const Try &y) { return x.far < y.far; });
        size_t t = 0;
        while (t < tries.size() && crosses(a.uv[tries[t].i], tries[t].to, in_the_way))
            ++t;
        if (t == tries.size())
            return false;
        const Uv from = a.uv[tries[t].i], to = tries[t].to;
        const std::vector<Uv> points = between(from, to);
        const double du = a.wu * pu_, dv = a.wv * pv_;
        start_at(a, tries[t].i);
        all = std::move(a);
        seam(all, points, du, dv, false);
        if (around.size() == 1) {
            along_tip(all, to[0] + du, -du);
        } else {
            Line &b = around[1];
            start_at(b, tries[t].j);
            b.shift(to[0] + du - b.uv[0][0], to[1] + dv - b.uv[0][1]);
            for (size_t i = 0; i < b.uv.size(); ++i)
                all.add(b.uv[i], b.pin[i]);
        }
        seam(all, points, 0, 0, true);
        all.wu = all.wv = 0;
        return true;
    }
    // The middle of the widest stretch of one parameter in which no loop lies.
    static bool gap(const std::vector<Line> &loops, int axis, double period, double &middle) {
        std::vector<std::pair<double, double>> spans;
        for (const Line &l : loops) {
            double lo = INF, hi = -INF;
            for (const Uv &p : l.uv) {
                lo = std::min(lo, p[axis]);
                hi = std::max(hi, p[axis]);
            }
            const double k = std::floor(lo / period) * period;
            spans.push_back({lo - k, hi - k});
            spans.push_back({lo - k + period, hi - k + period});
        }
        std::sort(spans.begin(), spans.end());
        double best = 1e-6, high = spans[0].second;
        for (const auto &[lo, hi] : spans) {
            if (lo - high > best) {
                best = lo - high;
                middle = (lo + high) / 2;
            }
            high = std::max(high, hi);
        }
        return best > 1e-6;
    }
    // A torus but for what is inside the loops.
    bool everything(const std::vector<Line> &holes, Line &all) const {
        double u = 0, v = 0;
        if (holes.empty() || !(pv_ > 0) || !gap(holes, 0, pu_, u) || !gap(holes, 1, pv_, v))
            return false;
        const std::vector<Uv> right = between({u, v}, {u + pu_, v}), up = between({u, v}, {u, v + pv_});
        const Vec3 corner = s_.point(u, v);
        all.add({u, v}, corner);
        seam(all, right, 0, 0, false);
        all.add({u + pu_, v}, corner);
        seam(all, up, pu_, 0, false);
        all.add({u + pu_, v + pv_}, corner);
        seam(all, right, 0, pv_, true);
        all.add({u, v + pv_}, corner);
        seam(all, up, 0, 0, true);
        return true;
    }
    bool bring_inside(Line &h, const std::vector<Uv> &outer) const {
        const Uv p = h.uv[0];
        double lo[2] = {INF, INF}, hi[2] = {-INF, -INF};
        for (const Uv &q : outer)
            for (int i = 0; i < 2; ++i) {
                lo[i] = std::min(lo[i], q[i]);
                hi[i] = std::max(hi[i], q[i]);
            }
        const auto first = [](double x, double low, double period) { return (int) std::ceil((low - x) / period); };
        for (int k = first(p[0], lo[0], pu_); p[0] + k * pu_ <= hi[0]; ++k)
            for (int m = pv_ > 0 ? first(p[1], lo[1], pv_) : 0; p[1] + m * pv_ <= hi[1]; ++m) {
                if (point_in_poly({p[0] + k * pu_, p[1] + m * pv_}, outer)) {
                    h.shift(k * pu_, m * pv_);
                    return true;
                }
                if (!(pv_ > 0))
                    break;
            }
        return false;
    }
    // Points inside, clear of the edges' points. In rows and columns, near enough for the diagonals to keep the angle:
    // with every other row moved by half, edges would join points two rows apart, and all be divided once more.
    void fill(Opened &out) const {
        double lo[2] = {INF, INF}, hi[2] = {-INF, -INF};
        for (const Uv &q : out.loops[0])
            for (int i = 0; i < 2; ++i) {
                lo[i] = std::min(lo[i], q[i]);
                hi[i] = std::max(hi[i], q[i]);
            }
        const int nu = std::max(1, (int) std::ceil((hi[0] - lo[0]) / (0.7 * du_)));
        const int nv = std::max(1, (int) std::ceil((hi[1] - lo[1]) / (0.7 * dv_)));
        const double hu = (hi[0] - lo[0]) / nu, hv = (hi[1] - lo[1]) / nv;
        for (int j = 1; j < nv; ++j)
            for (int i = 1; i <= nu; ++i) {
                const Uv p{lo[0] + hu * (i - 0.5), lo[1] + hv * j};
                if (!uv_inside(out.loops, p))
                    continue;
                bool clear = true;
                for (const auto &l : out.loops)
                    for (size_t k = 0; k < l.size() && clear; ++k)
                        clear = std::hypot((l[k][0] - p[0]) / hu, (l[k][1] - p[1]) / hv) > 0.4;
                if (clear)
                    out.inner.push_back(p);
            }
    }
};

// The loops, each closed where it comes back to a point: what it runs along and back, as a seam, is gone.
std::vector<Loop3> without_slits(const std::vector<Loop3> &loops) {
    std::vector<Loop3> out;
    for (const Loop3 &l : loops) {
        std::vector<Vec3> way;
        std::map<std::array<double, 3>, size_t> at;
        const auto cut = [&](size_t from) {
            if (way.size() - from >= 3)
                out.push_back({{way.begin() + (long) from, way.end()}});
            for (size_t i = from; i < way.size(); ++i)
                at.erase({way[i].x, way[i].y, way[i].z});
            way.resize(from);
        };
        for (const Vec3 &p : l.pts) {
            if (const auto was = at.find({p.x, p.y, p.z}); was != at.end())
                cut(was->second);
            at[{p.x, p.y, p.z}] = way.size();
            way.push_back(p);
        }
        cut(0);
    }
    return out;
}

bool mesh_opened(const Surface &s, const Opened &face, double su, double sv, const TessParams &tp, bool same_sense,
                 Mesh &mesh) {
    Tess2Out r = run_detria(s, face.loops, &face.pins, tp, su, sv, &face.inner);
    if (!r.ok)
        return false;
    // To the last long edge: between many points on the border a few can be most of the face.
    refine_and_emit(s, std::move(r.verts), std::move(r.tris), su, sv, tp, same_sense, mesh, r.pin, /*freeze=*/true,
                    /*converged_frac=*/0.0, /*keep_thin=*/true);
    return true;
}

// The face up to its own edges, whichever way its loops lie. False, and nothing in the mesh: it can't be opened.
bool mesh_round_face(const Surface &s, const std::vector<Loop3> &loops, const TessParams &tp, bool same_sense,
                     Mesh &mesh) {
    const int side = same_sense ? 1 : -1;
    const std::vector<Loop3> plain = without_slits(loops);
    Opened face;
    if (const auto *ball = dynamic_cast<const SphereSurface *>(&s)) {
        std::optional<SeenSphere> seen;
        return open_sphere(*ball, plain, tp, side, seen, face) && seen &&
               mesh_opened(*seen, face, 1.0, 1.0, tp, same_sense, mesh);
    }
    if (const auto *cone = dynamic_cast<const ConeSurface *>(&s); cone && s.v_caps() && !plain.empty()) {
        const Vec3 to = plain[0].pts[0] - cone->f.o, next = plain[0].pts[1] - cone->f.o; // one of them isn't the tip
        const double v = to.dot(cone->f.z), w = next.dot(cone->f.z);
        const SeenCone seen(*cone, std::abs(cone->radius_at(v)) > std::abs(cone->radius_at(w)) ? v : w);
        if (open_seen(seen, plain, side, face)) {
            if (uv_inside(face.loops, {0.0, 0.0}))
                face.inner.push_back({0.0, 0.0});
            if (mesh_opened(seen, face, 1.0, 1.0, tp, same_sense, mesh))
                return true;
        }
    }
    Unrolled cut(s, tp, side);
    if (!cut.open(loops, face) && !cut.open(plain, face))
        return false;
    Uv lo{INF, INF}, hi{-INF, -INF};
    for (const Uv &p : face.loops[0])
        for (int i = 0; i < 2; ++i) {
            lo[i] = std::min(lo[i], p[i]);
            hi[i] = std::max(hi[i], p[i]);
        }
    const auto [su, sv] = metric_scale(s, lo[0], hi[0], lo[1], hi[1]);
    return mesh_opened(s, face, su, sv, tp, same_sense, mesh);
}

// Whether the loops run each piece of theirs as often back as along: they are seams, and the face is all of the
// surface.
bool cancel_out(const std::vector<Loop3> &loops) {
    std::map<std::array<double, 6>, int> uses;
    for (const Loop3 &l : loops)
        for (size_t i = 0; i < l.pts.size(); ++i) {
            const Vec3 &p = l.pts[i], &q = l.pts[(i + 1) % l.pts.size()];
            const std::array<double, 3> a{p.x, p.y, p.z}, b{q.x, q.y, q.z};
            if (a < b)
                ++uses[{p.x, p.y, p.z, q.x, q.y, q.z}];
            else if (b < a)
                --uses[{q.x, q.y, q.z, p.x, p.y, p.z}];
        }
    return !uses.empty() && std::all_of(uses.begin(), uses.end(), [](const auto &u) { return u.second == 0; });
}

// Whether what the mesh got since `cp` is a closed surface of about that area. A seam has two rows of points: they are
// one where they lie together.
bool is_closed(const Mesh &mesh, const std::array<size_t, 2> &cp, double area) {
    const std::vector<float> &at = mesh.m.positions;
    const auto point = [&](uint32_t i) { return Vec3{at[3 * i], at[3 * i + 1], at[3 * i + 2]}; };
    std::vector<std::array<uint32_t, 3>> edges; // the ends, the lower first, and which way it ran
    const auto left_over = [&] {                // the edges not used as often back as along
        std::sort(edges.begin(), edges.end());
        size_t kept = 0;
        for (size_t i = 0; i < edges.size();) {
            const std::array<uint32_t, 3> e = edges[i];
            long uses = 0;
            for (; i < edges.size() && edges[i][0] == e[0] && edges[i][1] == e[1]; ++i)
                uses += edges[i][2] ? 1 : -1;
            for (long k = std::abs(uses); k > 0; --k)
                edges[kept++] = {e[0], e[1], uses > 0 ? 1u : 0u};
        }
        edges.resize(kept);
    };
    double got = 0;
    for (size_t t = cp[1]; t + 2 < mesh.m.indices.size(); t += 3) {
        const uint32_t *c = &mesh.m.indices[t];
        got += (point(c[1]) - point(c[0])).cross(point(c[2]) - point(c[0])).norm() / 2.0;
        for (int k = 0; k < 3; ++k) {
            const uint32_t a = c[k], b = c[(k + 1) % 3];
            edges.push_back({std::min(a, b), std::max(a, b), a < b ? 1u : 0u});
        }
    }
    if (got < 0.5 * area) // the largest angles still leave more
        return false;
    left_over();
    std::vector<uint32_t> ends;
    for (const auto &e : edges)
        ends.insert(ends.end(), {e[0], e[1]});
    std::sort(ends.begin(), ends.end(),
              [&](uint32_t a, uint32_t b) { return std::make_pair(at[3 * a], a) < std::make_pair(at[3 * b], b); });
    ends.erase(std::unique(ends.begin(), ends.end()), ends.end());
    double far = 0;
    for (const uint32_t i : ends)
        far = std::max(
            {far, std::abs((double) at[3 * i]), std::abs((double) at[3 * i + 1]), std::abs((double) at[3 * i + 2])});
    const double near = std::max(2e-6 * std::sqrt(area), 2.5e-7 * far); // two steps of a float
    std::map<uint32_t, uint32_t> one;
    for (size_t i = 0; i < ends.size(); ++i) {
        one.emplace(ends[i], ends[i]);
        for (size_t j = i + 1; j < ends.size() && at[3 * ends[j]] - at[3 * ends[i]] <= near; ++j)
            if ((point(ends[j]) - point(ends[i])).norm() <= near)
                one.emplace(ends[j], one[ends[i]]);
    }
    size_t kept = 0;
    for (const auto &e : edges) {
        const uint32_t a = one[e[0]], b = one[e[1]];
        if (a != b)
            edges[kept++] = {std::min(a, b), std::max(a, b), (a < b) == (e[2] == 1u) ? 1u : 0u};
    }
    edges.resize(kept);
    left_over();
    return edges.empty();
}

// ---- face mesher (face_to_mesh) -----------------------------------------------------
const char *loops_to_mesh(const Surface &surf, std::vector<LoopUv> &loops_uv, const TessParams &tp, bool same_sense,
                          Mesh &mesh);

// returns empty string on success, else a failure reason
const char *face_to_mesh(const Surface &surf, const std::vector<Loop3> &loops3d, const TessParams &tp, bool same_sense,
                         Mesh &mesh, bool any_part = false) {
    if (surf.is_quadric()) {
        double tol = std::max(surf.approx_size(), 1.0);
        for (const Loop3 &l : loops3d)
            for (const Vec3 &p : l.pts)
                if (surf.point_residual(p) > tol)
                    return "face boundary does not lie on its surface (malformed)";
    }
    auto per_u = surf.u_period();
    auto per_v = surf.v_period();

    double eps_cap = 1e-7 * std::max(surf.approx_size(), 1.0);
    std::vector<Vec3> cap_pts;
    if (per_u) {
        if (auto caps = surf.v_caps()) {
            for (double vv : {caps->first, caps->second})
                if (std::isfinite(vv))
                    cap_pts.push_back(surf.point(0.0, vv));
        }
    }
    auto singular = [&](const Vec3 &p) {
        for (const Vec3 &c : cap_pts)
            if ((p - c).norm() < eps_cap)
                return true;
        return false;
    };

    // Made for the first point that has no place, and only for this face: faces that share a surface don't share it, so
    // that what it finds depends on neither their order nor their threads.
    std::unique_ptr<CloserSearch> closer;
    bool closer_made = false;
    std::vector<LoopUv> loops_uv;
    std::optional<double> u_ref;
    for (const Loop3 &l : loops3d) {
        size_t n = l.pts.size();
        size_t start = n;
        for (size_t i = 0; i < n; ++i)
            if (!singular(l.pts[i])) {
                start = i;
                break;
            }
        if (start == n)
            start = 0;
        std::vector<Vec3> pts(n);
        for (size_t i = 0; i < n; ++i)
            pts[i] = l.pts[(start + i) % n];

        std::vector<Uv> uv;
        uv.reserve(n);
        std::vector<char> sing;
        sing.reserve(n);
        bool have_hint = false;
        double hu = 0, hv = 0;
        for (size_t i = 0; i < pts.size(); ++i) {
            double u = std::numeric_limits<double>::quiet_NaN();
            double v = u;
            bool uv_ok = surf.uv(pts[i], have_hint ? hu : Surface::NAN_HINT, have_hint ? hv : Surface::NAN_HINT, u, v);
            if (!uv_ok && std::isfinite(u) && std::isfinite(v)) {
                if (!closer_made)
                    closer = surf.closer_search();
                closer_made = true;
                uv_ok = closer && closer->uv(pts[i], u, v);
            }
            if (DIAG) {
                // Record the residual of the COMPUTED (u,v) — before the failure handler below
                // overwrites it — so the number reflects the inversion, not the recovery.
                FaceDiag &fd = face_diag();
                if (u == u && v == v)
                    fd.r.push_back((surf.point(u, v) - pts[i]).norm());
                if (!uv_ok) {
                    ++fd.n_uv_fail;
                    if (i > 0)
                        ++fd.n_collapsed;
                }
            }
            // The point can be computed with, so the surface can't, and no other point will find its place either.
            if (!uv_ok && !(std::isfinite(u) && std::isfinite(v)) && std::isfinite(pts[i].dot(pts[i])))
                return "no place on the surface for a boundary point (the surface's coordinates are too large)";
            if (!uv_ok) {
                u = i > 0 ? uv[i - 1][0] : 0.0;
                v = i > 0 ? uv[i - 1][1] : 0.0;
            }
            hu = u;
            hv = v;
            have_hint = true;
            if (i > 0) {
                double pu = uv[i - 1][0], pv = uv[i - 1][1];
                if (per_u) {
                    while (u - pu > *per_u / 2.0)
                        u -= *per_u;
                    while (pu - u > *per_u / 2.0)
                        u += *per_u;
                }
                if (per_v) {
                    while (v - pv > *per_v / 2.0)
                        v -= *per_v;
                    while (pv - v > *per_v / 2.0)
                        v += *per_v;
                }
            }
            uv.push_back({u, v});
            sing.push_back(singular(pts[i]) ? 1 : 0);
        }
        // pts3 is 1:1 with uv here — the shared-edge point behind each boundary vertex. Both faces
        // of an edge discretize it to byte-identical points, so pinning to these makes their
        // boundary vertices coincide. The singular-cap walk below inserts synthetic seam vertices,
        // which get no pin (NaN => the surface point).
        std::vector<Vec3> pts3 = pts;
        // walk a singular point along the cap line at the u-step
        if (per_u) {
            bool any_sing = false;
            for (char x : sing)
                if (x)
                    any_sing = true;
            if (any_sing) {
                double du = surf.u_step(tp.deflection, tp.max_angle);
                std::vector<Uv> out2;
                std::vector<Vec3> p3out;
                out2.reserve(uv.size() + 8);
                p3out.reserve(uv.size() + 8);
                for (size_t i = 0; i < uv.size(); ++i) {
                    out2.push_back(uv[i]);
                    p3out.push_back(pts3[i]);
                    if (sing[i]) {
                        double pu = uv[i][0];
                        double nu = uv[(i + 1) % uv.size()][0];
                        while (nu - pu > *per_u / 2.0)
                            nu -= *per_u;
                        while (pu - nu > *per_u / 2.0)
                            nu += *per_u;
                        int steps = (int) std::clamp((int) std::ceil(std::abs(nu - pu) / du), 1, 256);
                        for (int k = 1; k <= steps; ++k) {
                            out2.push_back({pu + (nu - pu) * k / steps, uv[i][1]});
                            p3out.push_back(nan_vec()); // synthetic seam vertex — surface point, no pin
                        }
                    }
                }
                uv.swap(out2);
                pts3.swap(p3out);
            }
        }
        int w = 0;
        if (per_u && uv.size() >= 3) {
            double uc = uv[0][0];
            double last = uv.back()[0];
            while (uc - last > *per_u / 2.0)
                uc -= *per_u;
            while (last - uc > *per_u / 2.0)
                uc += *per_u;
            w = (int) std::lround((uc - uv[0][0]) / *per_u);
        }
        bool interior_above = (w > 0) == same_sense;
        if (per_u && w == 0) {
            double mean = 0;
            for (const Uv &p : uv)
                mean += p[0];
            mean /= std::max((size_t) 1, uv.size());
            if (!u_ref) {
                u_ref = mean;
            } else {
                double shift = std::round((mean - *u_ref) / *per_u) * *per_u;
                if (shift != 0.0)
                    for (Uv &p : uv)
                        p[0] -= shift;
            }
        }
        loops_uv.push_back({std::move(uv), std::move(pts3), w, interior_above});
    }

    // Periodic B-spline domain normalization: the per-point unwrap above is anchored to the FIRST
    // point's inversion, which for a loop starting on the seam can come back on either branch —
    // the whole loop then unwinds one full period OUTSIDE the knot domain (e.g. u in [-per, 0] for
    // a domain [0, per]). Surface evaluation wraps (reduce_param), so triangles are right, but the
    // B-spline rect fast paths (full_patch_rect) clamp their UV bbox INTO the domain, collapsing
    // such a loop to a zero-width rect -> a "successful" grid of zero triangles -> dropped face
    // (audit fe84a414 residual: CO2_Comp/P311/P351 closed NURBS tubes). Shift ALL loops together by
    // the integer period multiple that centres their combined bbox in the domain; an integer-period
    // shift is an exact identity for a closed direction.
    if ((per_u || per_v) && !loops_uv.empty()) {
        if (const auto *bs = dynamic_cast<const BSplineSurface *>(&surf)) {
            double du0, du1, dv0, dv1;
            bs->domain(du0, du1, dv0, dv1);
            double umn = INF, umx = -INF, vmn = INF, vmx = -INF;
            for (const LoopUv &l : loops_uv)
                for (const Uv &p : l.uv) {
                    umn = std::min(umn, p[0]);
                    umx = std::max(umx, p[0]);
                    vmn = std::min(vmn, p[1]);
                    vmx = std::max(vmx, p[1]);
                }
            double ku = per_u ? std::round((0.5 * (du0 + du1) - 0.5 * (umn + umx)) / *per_u) : 0.0;
            double kv = per_v ? std::round((0.5 * (dv0 + dv1) - 0.5 * (vmn + vmx)) / *per_v) : 0.0;
            if (ku != 0.0 || kv != 0.0)
                for (LoopUv &l : loops_uv)
                    for (Uv &p : l.uv) {
                        p[0] += ku * (per_u ? *per_u : 0.0);
                        p[1] += kv * (per_v ? *per_v : 0.0);
                    }
        }
    }

    // Coverage health: expected trimmed surface area = |net signed UV-loop area| * surface Jacobian at
    // the UV centre. Exact for constant-Jacobian surfaces (plane/cylinder/cone), a good estimate for
    // B-splines. Skipped when any loop winds (w != 0) or a period is present: there the UV-loop area is
    // not the face area (the face wraps a seam), so a ratio against emitted would be meaningless.
    {
        FaceHealth &h = face_health();
        h = FaceHealth{};
        double umn = INF, umx = -INF, vmn = INF, vmx = -INF, net_uv = 0;
        bool wraps = false;
        for (const LoopUv &L : loops_uv) {
            if (L.w != 0)
                wraps = true; // u-winding loop: the face spans the seam, UV area != face area
            double a = 0;
            for (size_t i = 0; i < L.uv.size(); ++i) {
                const Uv &p = L.uv[i], &q = L.uv[(i + 1) % L.uv.size()];
                a += p[0] * q[1] - q[0] * p[1];
                umn = std::min(umn, p[0]);
                umx = std::max(umx, p[0]);
                vmn = std::min(vmn, p[1]);
                vmx = std::max(vmx, p[1]);
            }
            net_uv += 0.5 * a; // holes wind opposite the outer loop, so they subtract
        }
        // A period EXISTING doesn't disqualify a face (a 30-deg cylinder patch has u_period=2pi but a
        // small u-span); only a face whose UV region actually covers a full period wraps the seam, so
        // its UV-loop area is not the trimmed area. Those (and winding loops) are excluded; ordinary
        // quadric patches (the dropped-cylinder class) stay IN the coverage check.
        if (auto pu = surf.u_period(); pu && (umx - umn) > 0.99 * *pu)
            wraps = true;
        if (auto pv = surf.v_period(); pv && (vmx - vmn) > 0.99 * *pv)
            wraps = true;
        if (!wraps && !loops_uv.empty()) {
            double uc = 0.5 * (umn + umx), vc = 0.5 * (vmn + vmx);
            double hu = std::max((umx - umn) * 1e-4, 1e-9), hv = std::max((vmx - vmn) * 1e-4, 1e-9);
            Vec3 ru = surf.point(uc + hu, vc) - surf.point(uc - hu, vc);
            Vec3 rv = surf.point(uc, vc + hv) - surf.point(uc, vc - hv);
            double jac = ru.cross(rv).norm() / (4.0 * hu * hv); // |dP/du x dP/dv|
            h.expected_area = std::abs(net_uv) * jac;
            h.has_expected = std::isfinite(h.expected_area);
        }
    }

    if (any_part || !RoundPart::known(surf))
        return loops_to_mesh(surf, loops_uv, tp, same_sense, mesh);

    const auto cp = mesh.checkpoint();
    RoundPart part(surf, loops_uv, same_sense);
    mesh.part = &part;
    const char *reason = loops_to_mesh(surf, loops_uv, tp, same_sense, mesh);
    mesh.part = nullptr;
    const bool right = !reason && part.is_right();
    if (part.all_or_nothing() && cancel_out(loops3d)) {
        // The seams of a torus go round it one way or the other, and the other way it seemed to be nothing.
        if (right && is_closed(mesh, cp, part.whole()))
            return nullptr;
        mesh.rollback(cp);
        diag_set_path("whole");
        face_notes().band = false;
        // Finer than asked for: about as many triangles as the other paths make of a whole torus.
        return tessellate_unbounded(surf, tp, same_sense, mesh, 1.5) ? nullptr : "full-surface tessellation failed";
    }
    if (right)
        return nullptr;
    mesh.rollback(cp);
    if (mesh_round_face(surf, loops3d, tp, same_sense, mesh)) {
        diag_set_path("round");
        face_notes().repaired = true;
        face_notes().band = false; // what a band made of it is gone
        return nullptr;
    }
    face_notes().any_part = true;
    return face_to_mesh(surf, loops3d, tp, same_sense, mesh, /*any_part=*/true); // better than a hole
}

// The path that takes the face, by what its loops do. It takes the points of `loops_uv` with it.
const char *loops_to_mesh(const Surface &surf, std::vector<LoopUv> &loops_uv, const TessParams &tp, bool same_sense,
                          Mesh &mesh) {
    const auto per_u = surf.u_period(), per_v = surf.v_period();
    // ISO 10303-42 material-side selection for a single non-winding loop on a periodic surface. STEP
    // defines the face's material via same_sense + FACE_OUTER_BOUND.orientation relative to the
    // surface normal; the loop is INTERIOR-material iff sign(signed UV area) * sign(du x dv . normal)
    // * same_sense > 0, else the COMPLEMENT. run_tess2's TESS_WINDING_ODD always fills the interior,
    // so a complement-material face — e.g. a spherical gasket whose boundary encircles the hose
    // attachment — came out as the small hose-side cap with the gasket itself missing. Route those to
    // the complement tessellation. Measured on a large assembly: exactly 2 faces flip; every other
    // quadric face (1925 of them) is interior-material and unchanged.
    if (auto per_u = surf.u_period();
        per_u && loops_uv.size() == 1 && loops_uv[0].w == 0 && loops_uv[0].uv.size() >= 3) {
        const auto &L = loops_uv[0].uv;
        double area = 0, uc = 0, vc = 0;
        for (size_t i = 0; i < L.size(); ++i) {
            const Uv &a = L[i], &b = L[(i + 1) % L.size()];
            area += a[0] * b[1] - b[0] * a[1];
            uc += a[0];
            vc += a[1];
        }
        uc /= (double) L.size();
        vc /= (double) L.size();
        const double h = 1e-4;
        double jdot = (surf.point(uc + h, vc) - surf.point(uc - h, vc))
                          .cross(surf.point(uc, vc + h) - surf.point(uc, vc - h))
                          .dot(surf.normal(uc, vc));
        const int A = area > 0 ? 1 : -1, J = jdot > 0 ? 1 : -1, S = same_sense ? 1 : -1;
        if (A * J * S < 0) {
            diag_set_path("iso_complement");
            std::vector<std::vector<Uv>> contour = {L};
            return tessellate_periodic_complement(surf, contour, *per_u, tp, same_sense, mesh)
                       ? nullptr
                       : "iso-complement tessellation failed";
        }
    }

    auto uv_slit = [&](const LoopUv &l) {
        if (l.w != 0)
            return false;
        double area = 0, peri = 0;
        for (size_t i = 0; i < l.uv.size(); ++i) {
            const Uv &a = l.uv[i];
            const Uv &b = l.uv[(i + 1) % l.uv.size()];
            area += a[0] * b[1] - b[0] * a[1];
            peri += std::sqrt((b[0] - a[0]) * (b[0] - a[0]) + (b[1] - a[1]) * (b[1] - a[1]));
        }
        return std::abs(area) * 0.5 < 1e-9 * peri * peri;
    };
    bool all_slit = !loops_uv.empty();
    for (const LoopUv &l : loops_uv)
        if (!uv_slit(l))
            all_slit = false;
    // V-winding band: a doubly-periodic surface (torus/tube) whose boundary sweeps a full minor
    // circle in v while spanning only a short arc in u. The per-point unwrap keeps consecutive v
    // within half a period, so a full wrap DOESN'T fold back — v drifts monotonically past per_v and
    // the UV loop collapses to a near-degenerate vertical sliver. That sliver has ~zero polygon area,
    // so it's misclassified as a slit and tessellated as the WHOLE torus (measured: 118 such faces
    // produced 57x their true surface area on a large assembly). The u-winding case is handled above;
    // this is its v analog. Tessellate the real geometry directly: a grid band over the actual small
    // u-arc x one full minor period.
    if (per_v && !loops_uv.empty()) {
        double umn = INF, umx = -INF, vmn = INF, vmx = -INF;
        for (const auto &lp : loops_uv)
            for (const Uv &q : lp.uv) {
                umn = std::min(umn, q[0]);
                umx = std::max(umx, q[0]);
                vmn = std::min(vmn, q[1]);
                vmx = std::max(vmx, q[1]);
            }
        // dv > one full period means the boundary wrapped the minor circle and the v-unwrap drifted:
        // a full v-wrap MUST span >= per_v (you can't traverse the whole minor circle in less), while a
        // non-wrapping single-valued face spans < per_v. So per_v is the exact separatrix. The overshoot
        // beyond per_v is drift from the face's u-caps and SHRINKS as the sampling coarsens — measured
        // on one such face: 1.216x per_v at 128 boundary pts (fine) but only 1.084x at 83 pts under
        // adaptive coarsening. The old 1.1x line was calibrated on fine tessellation (drifters seen
        // >=1.12x) and wrongly dropped the coarsened 1.084x drifter into the periodic-complement branch
        // -> the whole torus tessellated (rogue-donut artifact). Non-winding torus faces top out at
        // 0.99x per_v on this model, so 1.02x clears them with margin while catching coarsened drifters.
        // Catching a genuine full ring here is harmless: the grid below tessellates [vmn, vmn+per_v],
        // which IS the full ring.
        if (vmx - vmn > 1.02 * *per_v && umx - umn < *per_v) {
            diag_set_path("v_wind_band");
            return tessellate_uv_grid(surf, umn, umx, vmn, vmn + *per_v, tp, same_sense, mesh)
                       ? nullptr
                       : "v-winding band tessellation failed";
        }
    }
    if (all_slit) {
        diag_set_path("unbounded_slit");
        return tessellate_unbounded(surf, tp, same_sense, mesh) ? nullptr : "slit/full-surface tessellation failed";
    }

    if (loops_uv.size() == 1 && bspline_has_v_pole(surf)) {
        std::vector<std::vector<Uv>> contour = {loops_uv[0].uv};
        Rect r = full_wrap_bspline(surf, contour);
        if (r.ok && tessellate_uv_grid(surf, r.u0, r.u1, r.v0, r.v1, tp, same_sense, mesh)) {
            diag_set_path("grid_vpole_wrap");
            return nullptr;
        }
    }

    bool any_wind = false;
    for (const LoopUv &l : loops_uv)
        if (l.w != 0)
            any_wind = true;
    if (any_wind) {
        auto cp = mesh.checkpoint();
        if (tessellate_periodic_band(surf, loops_uv, tp, same_sense, mesh)) {
            diag_set_path("periodic_band");
            return nullptr;
        }
        mesh.rollback(cp);
        diag_set_path("periodic_winding");
        return tessellate_periodic_winding(surf, loops_uv, tp, same_sense, mesh)
                   ? nullptr
                   : "periodic-band (wrap-around) tessellation failed";
    }

    std::vector<std::vector<Uv>> contours;
    std::vector<std::vector<Vec3>> contours_p3; // shared-edge pins parallel to contours
    contours.reserve(loops_uv.size());
    contours_p3.reserve(loops_uv.size());
    for (auto &l : loops_uv) {
        contours.push_back(std::move(l.uv));
        contours_p3.push_back(std::move(l.pts3));
    }
    // Pins are data-guarded: nullptr => the emit path runs the identical code it always did.
    const std::vector<std::vector<Vec3>> *pins =
        (tp.track == TessTrack::Libtess2 && tp.libtess2.pin_boundary) ? &contours_p3 : nullptr;
    const std::vector<std::vector<Vec3>> *cdt_pins = tp.cdt.pin_boundary ? &contours_p3 : nullptr;

    // cdt_full_patch: a near-full-patch face that shares edges with a neighbour cannot pin on the
    // UV-grid fast paths below (they tessellate the UV bbox, never the trim loop) — the sole residual
    // crack source on thickened shells. Route just those faces through the boundary-first CDT so every
    // boundary vertex is a shared-edge point and the per-solid weld stitches the seam. Gated on
    // near-full (would-take-grid) + has_real_pins so trimmed/isolated faces keep their normal path.
    if (tp.track == TessTrack::Libtess2 && tp.libtess2.cdt_full_patch && has_real_pins(contours_p3) &&
        (full_wrap_bspline(surf, contours).ok || full_domain_bspline(surf, contours).ok)) {
        diag_set_path("cdt_full_patch");
        return emit_cdt_region(surf, contours, tp, same_sense, mesh, &contours_p3)
                   ? nullptr
                   : "CDT full-patch tessellation produced no triangles";
    }

    {
        Rect r = full_wrap_bspline(surf, contours);
        if (r.ok && tessellate_uv_grid(surf, r.u0, r.u1, r.v0, r.v1, tp, same_sense, mesh)) {
            diag_set_path("grid_full_wrap");
            return nullptr;
        }
    }
    if (per_u && complement_interior(contours)) {
        diag_set_path("periodic_complement");
        return tessellate_periodic_complement(surf, contours, *per_u, tp, same_sense, mesh)
                   ? nullptr
                   : "periodic-complement tessellation failed";
    }
    {
        Rect r = full_domain_bspline(surf, contours);
        if (r.ok && poly_self_intersects(contours[0]) &&
            tessellate_uv_grid(surf, r.u0, r.u1, r.v0, r.v1, tp, same_sense, mesh)) {
            diag_set_path("grid_full_domain");
            return nullptr;
        }
    }
    // The CDT track has NO grid fast path, by design — that path tessellates the UV bbox, never sees
    // the trim loop, and so cannot pin, which makes it the only remaining crack source. Here the
    // grid becomes interior Steiner points inside a boundary-constrained triangulation instead, so
    // near-full patches and trimmed faces are ONE path and every boundary vertex is a loop vertex.
    // This is what OCC and truck do.
    if (tp.track == TessTrack::Cdt) {
        diag_set_path("emit_cdt_region");
        return emit_cdt_region(surf, contours, tp, same_sense, mesh, cdt_pins)
                   ? nullptr
                   : "CDT tessellation produced no triangles";
    }
    // grid_via_emit: skip the UV-bbox grid so this face goes through the pinned emit path below.
    // full_patch_rect's gate is area_ratio >= 0.995, i.e. the trim loop IS the rectangle, so emit
    // covers the same region -- but with a boundary it can pin.
    if (!(tp.track == TessTrack::Libtess2 && tp.libtess2.grid_via_emit) &&
        tessellate_full_patch(surf, contours, tp, same_sense, mesh, pins ? &contours_p3 : nullptr)) {
        diag_set_path("grid_full_patch");
        return nullptr;
    }
    diag_set_path("emit_uv_region");
    return emit_uv_region(surf, contours, tp, same_sense, mesh, pins) ? nullptr
                                                                      : "UV tessellation produced no triangles";
}

// ---- boundary building from neutral topology (build_loops3d / loop_polyline) --------
std::vector<Loop3> build_loops3d(const FaceSurfaceN &face, const TessParams &tp) {
    std::vector<Loop3> loops;
    auto _t0 = EDGEPROF ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    struct ProfScope {
        bool on;
        std::chrono::steady_clock::time_point t0;
        ~ProfScope() {
            if (on)
                g_loops3d_ns.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           std::chrono::steady_clock::now() - t0)
                                           .count(),
                                       std::memory_order_relaxed);
        }
    } _prof{EDGEPROF, _t0};
    for (const FaceBoundN &b : face.bounds) {
        if (!b.loop)
            continue;
        std::vector<Vec3> lp = b.loop->discretize(tp.deflection, tp.max_angle);
        if (lp.size() >= 3) {
            if (!b.orientation)
                std::reverse(lp.begin(), lp.end());
            loops.push_back({std::move(lp)});
        }
    }
    return loops;
}

bool boundary_is_degenerate(const FaceSurfaceN &face, const TessParams &tp) {
    std::vector<Vec3> pts;
    double area = 0;
    for (const FaceBoundN &b : face.bounds) {
        if (!b.loop)
            continue;
        std::vector<Vec3> lp = b.loop->discretize(tp.deflection, tp.max_angle);
        if (lp.size() >= 3) {
            Vec3 c{0, 0, 0};
            for (const Vec3 &p : lp)
                c = c + p;
            c = c * (1.0 / lp.size());
            Vec3 nrm{0, 0, 0};
            for (size_t i = 0; i < lp.size(); ++i)
                nrm = nrm + (lp[i] - c).cross(lp[(i + 1) % lp.size()] - c);
            area += nrm.norm() * 0.5;
        }
        for (const Vec3 &p : lp)
            pts.push_back(p);
    }
    if (pts.empty())
        return false;
    Vec3 lo = pts[0], hi = pts[0];
    for (const Vec3 &p : pts) {
        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
    }
    double diag = (hi - lo).norm();
    if (diag > 0.0 && area < 1e-6 * diag * diag)
        return true;
    double mx = 1.0;
    for (const Vec3 &p : pts)
        mx = std::max(mx, p.norm());
    double eps = 1e-7 * mx;
    std::vector<Vec3> distinct;
    for (const Vec3 &p : pts) {
        bool dup = false;
        for (const Vec3 &q : distinct)
            if ((q - p).norm() < eps) {
                dup = true;
                break;
            }
        if (!dup)
            distinct.push_back(p);
    }
    return distinct.size() < 3;
}

} // namespace

// Standalone planar triangulation (ngeom_tessellate.h). Same libtess2 call and same shrunk-hole
// retry the face path uses, minus the surface: the caller's polygon IS the parameter space, so
// su/sv are 1 and no pins are needed (there is no neighbouring face to stay watertight against).
PolyTriangulation triangulate_polygon_with_holes(const std::vector<std::vector<std::array<double, 2>>> &loops) {
    PolyTriangulation out;
    if (loops.empty() || loops.front().size() < 3)
        return out;
    std::vector<std::vector<Uv>> loops_uv;
    loops_uv.reserve(loops.size());
    for (const auto &lp : loops)
        if (lp.size() >= 3)
            loops_uv.push_back(std::vector<Uv>(lp.begin(), lp.end()));

    Tess2Out t = run_tess2(loops_uv, 1.0, 1.0);
    // A hole touching (or numerically grazing) the outer boundary makes tess2 fail soft; nudging
    // holes toward their centroids recovers it. Only meaningful when there IS a hole.
    if ((!t.ok || t.tris.empty()) && loops_uv.size() > 1)
        t = tess2_with_shrunk_holes(loops_uv, 1.0, 1.0);
    if (!t.ok || t.tris.empty())
        return out;

    out.verts.assign(t.verts.begin(), t.verts.end());
    out.tris = std::move(t.tris);
    out.ok = true;
    return out;
}

// Standalone planar CDT (ngeom_tessellate.h). The polygon's own vertices are the whole point set:
// detria refuses to split a constraint edge and is never handed a Steiner point, so the output
// vertices are the input vertices, index for index. Everything detria rejects comes back as an
// error string rather than a repaired triangulation — the caller asked for exactly this polygon.
CdtPolyTriangulation triangulate_polygon_cdt(const std::vector<std::vector<std::array<double, 2>>> &loops) {
    CdtPolyTriangulation out;
    auto fail = [&](std::string msg) {
        out.verts.clear();
        out.tris.clear();
        out.ok = false;
        out.error = std::move(msg);
        return out;
    };
    if (loops.empty())
        return fail("no loops given: loops[0] must be the outer boundary");

    // Locals, not thread_local like run_detria: detria aliases these, and this entry point is
    // per-polygon from Python, not a 300k-face hot loop.
    std::vector<detria::PointD> pts;
    std::vector<std::vector<uint32_t>> loop_idx;
    loop_idx.reserve(loops.size());
    for (size_t li = 0; li < loops.size(); ++li) {
        const auto &lp = loops[li];
        size_t n = lp.size();
        // Implicitly closed; tolerate an explicit closing point.
        if (n >= 2 && lp[n - 1][0] == lp[0][0] && lp[n - 1][1] == lp[0][1])
            --n;
        const std::string which = li == 0 ? std::string("outer loop") : "hole " + std::to_string(li);
        if (n < 3)
            return fail(which + " has fewer than 3 distinct points");
        std::vector<uint32_t> idx;
        idx.reserve(n);
        double area2 = 0.0;
        for (size_t k = 0; k < n; ++k) {
            const auto &p = lp[k];
            if (!std::isfinite(p[0]) || !std::isfinite(p[1]))
                return fail(which + " has a non-finite coordinate");
            const auto &q = lp[(k + 1) % n];
            area2 += p[0] * q[1] - q[0] * p[1];
            idx.push_back((uint32_t) pts.size());
            pts.push_back({p[0], p[1]});
            out.verts.push_back(p);
        }
        if (area2 == 0.0)
            return fail(which + " has zero area (all points collinear)");
        loop_idx.push_back(std::move(idx));
    }

    detria::Triangulation<detria::PointD, uint32_t> tri;
    tri.setPoints(pts);
    tri.addOutline(loop_idx[0]);
    for (size_t i = 1; i < loop_idx.size(); ++i)
        tri.addHole(loop_idx[i]);
    if (!tri.triangulate(true))
        return fail("constrained Delaunay triangulation failed: " + tri.getErrorMessage());

    tri.forEachTriangle([&](detria::Triangle<uint32_t> t) { out.tris.push_back({t.x, t.y, t.z}); },
                        /*cwTriangles=*/false);
    // Guarantee CCW in the caller's (x, y) frame regardless of detria's internal convention, and drop
    // anything degenerate (exact predicates should never produce one, but a zero-area triangle would
    // break the caller's orientation contract).
    size_t w = 0;
    for (size_t i = 0; i < out.tris.size(); ++i) {
        Tri t = out.tris[i];
        const auto &a = out.verts[t[0]], &b = out.verts[t[1]], &c = out.verts[t[2]];
        const double cr = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if (cr == 0.0)
            continue;
        if (cr < 0.0)
            std::swap(t[1], t[2]);
        out.tris[w++] = t;
    }
    out.tris.resize(w);
    if (out.tris.empty())
        return fail("triangulation produced no interior triangles");
    out.ok = true;
    return out;
}

namespace {
bool tessellate_face_impl(const FaceSurfaceN &face, const TessParams &tp, TessMesh &outm) {
    // NOTE: do NOT bail on empty bounds — a closed quadric (full sphere/torus) or B-spline patch
    // with no FACE_BOUND tessellates via tessellate_unbounded below (tessellate_face: it
    // never short-circuits on empty bounds; empty loops3d -> tessellate_unbounded).
    face_notes().repaired = face_notes().band = face_notes().any_part = false;
    if (!face.surface)
        return false;
    Mesh mesh(outm);
    const Surface &surf = *face.surface;
    const bool same_sense = face.same_sense;

    std::vector<Loop3> loops3d = build_loops3d(face, tp);
    // A face WITH bounds whose loops all discretized to <3 points: chord-simplification of a
    // small/gently-curved B-spline boundary (simplify_polyline_dp) can flatten every edge to its
    // endpoints and collapse the loop. Re-discretize progressively finer (which keeps more boundary
    // points) before giving up, so the simplification can never drop a face that used to tessellate.
    if (loops3d.empty() && !face.bounds.empty()) {
        for (double div : {8.0, 64.0, 512.0}) {
            TessParams fine = tp;
            fine.deflection = std::max(tp.deflection / div, 1e-5);
            loops3d = build_loops3d(face, fine);
            if (!loops3d.empty())
                break;
        }
    }
    if (loops3d.empty()) {
        if (tessellate_unbounded(surf, tp, same_sense, mesh))
            return true;
        if (boundary_is_degenerate(face, tp))
            return false; // degenerate, not a failure
        return false;
    }

    auto cp = mesh.checkpoint();
    const char *reason = face_to_mesh(surf, loops3d, tp, same_sense, mesh);
    auto produced = [&]() { return mesh.checkpoint()[1] > cp[1]; };
    if (!reason && produced())
        return true;

    // recovery: a tess2 failure on a thin curved face is usually a self-intersecting boundary
    // from coarse arc discretization — re-discretize much finer and retry. Also fires when the face
    // succeeded-but-emitted-nothing: chord-simplification (simplify_polyline_dp) can over-flatten a
    // winding/wrap boundary so a periodic/slit path misclassifies it and emits zero — the finer
    // re-discretization restores the boundary points the wrap detection needs.
    bool reason_tess2 = reason && (std::string(reason).find("tess2") != std::string::npos ||
                                   std::string(reason).find("UV tessellation") != std::string::npos);
    if (reason_tess2 || !produced()) {
        mesh.rollback(cp);
        for (double div : {8.0, 64.0, 512.0}) {
            TessParams fine = tp;
            fine.deflection = std::max(tp.deflection / div, 1e-4);
            fine.max_angle = std::max(tp.max_angle / std::sqrt(div), 0.02);
            std::vector<Loop3> fl = build_loops3d(face, fine);
            // A collapsed face may have lost loops under simplification, so the finer count is the
            // authoritative one; only bail if finer STILL yields nothing.
            if (fl.empty())
                continue;
            auto cp2 = mesh.checkpoint();
            if (!face_to_mesh(surf, fl, fine, same_sense, mesh) && mesh.checkpoint()[1] > cp2[1])
                return true;
            mesh.rollback(cp2);
        }
    }
    // a planar face whose declared surface trips the trimmer: re-fit a plane to the loop points
    if (surface_is_planar(surf)) {
        mesh.rollback(cp);
        if (auto fitted = fit_plane(loops3d)) {
            if (!face_to_mesh(*fitted, loops3d, tp, true, mesh))
                return true;
        }
        mesh.rollback(cp);
    }
    if (boundary_is_degenerate(face, tp))
        return false;
    return false;
}
} // namespace

// Per-conversion dropped/total face counters (see ngeom_tessellate.h). Atomic so the face + root pools
// increment safely; reset once single-threaded before a conversion, read after the pools join.
static std::atomic<std::uint64_t> g_dropped_faces{0};
static std::atomic<std::uint64_t> g_total_faces{0};
// Faces that tessellated but covered < half their expected surface area — a partial fill (e.g. a
// self-intersecting UV loop tess2 only half-filled). Distinct from dropped (zero triangles); this is
// the "detection gap" the drop counter alone leaves: geometry that is present but incomplete.
static std::atomic<std::uint64_t> g_suspect_faces{0};
// Dropped-face count split by surface kind (indexed by surf_kind_index), so the GEOMHEALTH marker can
// report a per-type breakdown ({"cone":N,...}) and the audit can bucket dropped geometry automatically
// rather than by a manual probe. Parallel to g_dropped_faces: their sum equals it.
static std::atomic<std::uint64_t> g_dropped_by_kind[kNumSurfKinds];
// Those that the reader left without a surface, by the reason it gave.
static std::atomic<std::uint64_t> g_dropped_by_reason[LeftOutReasons::COUNT];
static std::atomic<long> g_turned_loops{0}, g_unclear_loops{0};
TurnedLoops tess_turned_loops() {
    return {g_turned_loops.load(std::memory_order_relaxed), g_unclear_loops.load(std::memory_order_relaxed)};
}
void count_turned_loops(const TurnedLoops &n) {
    g_turned_loops.fetch_add(n.turned, std::memory_order_relaxed);
    g_unclear_loops.fetch_add(n.unclear, std::memory_order_relaxed);
}
std::uint64_t tess_dropped_faces() {
    return g_dropped_faces.load(std::memory_order_relaxed);
}
std::uint64_t tess_total_faces() {
    return g_total_faces.load(std::memory_order_relaxed);
}
std::uint64_t tess_suspect_faces() {
    return g_suspect_faces.load(std::memory_order_relaxed);
}
std::vector<std::pair<std::string, std::uint64_t>> tess_dropped_by_surface() {
    std::vector<std::pair<std::string, std::uint64_t>> out;
    for (int i = 0; i < kNumSurfKinds; ++i) {
        std::uint64_t c = g_dropped_by_kind[i].load(std::memory_order_relaxed);
        if (c)
            out.emplace_back(surf_kind_names()[i], c);
    }
    for (int i = 1; i < LeftOutReasons::COUNT; ++i)
        if (const std::uint64_t c = g_dropped_by_reason[i].load(std::memory_order_relaxed))
            out.emplace_back(LeftOutReasons::text(i), c);
    return out;
}
std::string tess_geomhealth_json(const std::map<std::string, long> &edges_straightened) {
    std::string straight;
    for (const auto &[why, n] : edges_straightened)
        straight += (straight.empty() ? ",\"edges_straightened\":{\"" : ",\"") + why + "\":" + std::to_string(n);
    if (!straight.empty())
        straight += '}';
    std::string by_surf;
    for (const auto &kv : tess_dropped_by_surface()) {
        if (!by_surf.empty())
            by_surf += ",";
        by_surf += "\"" + kv.first + "\":" + std::to_string(kv.second);
    }
    return "{\"dropped_faces\":" + std::to_string(tess_dropped_faces()) +
           ",\"suspect_faces\":" + std::to_string(tess_suspect_faces()) +
           ",\"total_faces\":" + std::to_string(tess_total_faces()) + ",\"drop_by_surface\":{" + by_surf + "}" +
           straight + "}";
}
void report_geomhealth(const std::map<std::string, long> &edges_straightened) {
    if (tess_dropped_faces() || tess_suspect_faces() || !edges_straightened.empty())
        std::fprintf(stderr, "[GEOMHEALTH-JSON] %s\n", tess_geomhealth_json(edges_straightened).c_str());
}
void reset_tess_face_stats() {
    g_dropped_faces.store(0, std::memory_order_relaxed);
    g_total_faces.store(0, std::memory_order_relaxed);
    g_suspect_faces.store(0, std::memory_order_relaxed);
    g_turned_loops.store(0, std::memory_order_relaxed);
    g_unclear_loops.store(0, std::memory_order_relaxed);
    for (auto &c : g_dropped_by_kind)
        c.store(0, std::memory_order_relaxed);
    for (auto &c : g_dropped_by_reason)
        c.store(0, std::memory_order_relaxed);
}

bool tessellate_face(const FaceSurfaceN &face, const TessParams &tp, TessMesh &outm) {
    const size_t i0 = outm.indices.size();
    g_cur_face_id = face.src_id; // for targeted band debug (ADA_BAND_DEBUG)
    bool ok;
    if (!FDBG && !TESSDBG) {
        ok = tessellate_face_impl(face, tp, outm);
    } else {
        size_t bpts = 0;
        for (const FaceBoundN &b : face.bounds)
            if (b.loop)
                bpts += b.loop->discretize(tp.deflection, tp.max_angle).size();
        if (TESSDBG && face.surface) {
            std::fprintf(stderr, "TESSDBG FACE surf=%s", surf_kind(*face.surface));
            log_surf_params(*face.surface);
            std::fprintf(stderr, " bounds=%zu bpts=%zu same_sense=%d\n", face.bounds.size(), bpts,
                         (int) face.same_sense);
        }
        ok = tessellate_face_impl(face, tp, outm);
        if (FDBG)
            std::fprintf(stderr, "FDBG FACE %-11s bounds=%zu bpts=%zu tris=%zu ok=%d\n",
                         face.surface ? surf_kind(*face.surface) : "?", face.bounds.size(), bpts,
                         (outm.indices.size() - i0) / 3, (int) ok);
        if (TESSDBG)
            std::fprintf(stderr, "TESSDBG FACE-DONE tris=%zu ok=%d\n", (outm.indices.size() - i0) / 3, (int) ok);
    }
    // Coverage health (always on): sum the 3D area this face actually emitted and compare it to the
    // expected trimmed area face_to_mesh computed from the UV loops. A partial fill (< half the
    // expected area) is a face that tessellated but left a hole — the gap the zero-triangle drop
    // counter can't see. FaceHealth is consumed (and reset) here regardless of DIAG.
    FaceHealth &fh = face_health();
    double emitted_area = 0;
    {
        const auto &pos = outm.positions;
        const auto &idx = outm.indices;
        for (size_t k = i0; k + 2 < idx.size(); k += 3) {
            uint32_t a = idx[k], b = idx[k + 1], c = idx[k + 2];
            if (3 * (size_t) c + 2 >= pos.size())
                continue;
            Vec3 A{pos[3 * a], pos[3 * a + 1], pos[3 * a + 2]};
            Vec3 B{pos[3 * b], pos[3 * b + 1], pos[3 * b + 2]};
            Vec3 C{pos[3 * c], pos[3 * c + 1], pos[3 * c + 2]};
            emitted_area += 0.5 * (B - A).cross(C - A).norm();
        }
    }
    if (DIAG && face.surface) {
        FaceDiag &d = face_diag();
        d.emitted_area = emitted_area;
        d.expected_area = fh.expected_area;
        d.has_coverage = fh.has_expected;
        d.n_tris = (outm.indices.size() - i0) / 3;
        static std::atomic<uint32_t> g_diag_seq{0};
        diag_flush_face(*face.surface, face.src_id, g_diag_seq.fetch_add(1, std::memory_order_relaxed),
                        tls_model_scale());
    }
    // silently dropped geometry — count it. Uses the emitted-triangle delta, not `ok`, since some
    // failures still return true with an empty result.
    g_total_faces.fetch_add(1, std::memory_order_relaxed);
    bool dropped = outm.indices.size() == i0 && (!face.bounds.empty() || face.left_out);
    if (dropped) {
        g_dropped_faces.fetch_add(1, std::memory_order_relaxed);
        if (face.surface)
            g_dropped_by_kind[surf_kind_index(*face.surface)].fetch_add(1, std::memory_order_relaxed);
        else if (face.left_out)
            g_dropped_by_reason[face.left_out].fetch_add(1, std::memory_order_relaxed);
    }
    // Partial fill: tessellated (not dropped) but covered < half the expected area — the detection gap.
    else if (face_notes().any_part ||
             (fh.has_expected && fh.expected_area > 1e-6 && emitted_area < 0.5 * fh.expected_area))
        g_suspect_faces.fetch_add(1, std::memory_order_relaxed);
    fh = FaceHealth{}; // reset for the next face (DIAG-independent)
    return ok;
}

// ---- analytic solid -> boundary mesh (OCC-free; gives the libtess2 path solid support) -------
namespace {
constexpr double TWO_PI = 6.283185307179586;

// flat-shaded triangle with an outward normal derived from the winding; skips degenerates.
void emit_tri(Mesh &mesh, const Vec3 &a, const Vec3 &b, const Vec3 &c) {
    Vec3 nrm = (b - a).cross(c - a);
    double l = nrm.norm();
    if (l < 1e-18)
        return;
    nrm = nrm * (1.0 / l);
    uint32_t base = (uint32_t) (mesh.m.positions.size() / 3);
    mesh.push_vertex(a, nrm);
    mesh.push_vertex(b, nrm);
    mesh.push_vertex(c, nrm);
    mesh.push_index(base);
    mesh.push_index(base + 1);
    mesh.push_index(base + 2);
}

// Rodrigues rotation of p about the line (o, unit k) by angle th.
Vec3 rotate_about(const Vec3 &p, const Vec3 &o, const Vec3 &k, double th) {
    Vec3 v = p - o;
    double c = std::cos(th), s = std::sin(th);
    return o + v * c + k.cross(v) * s + k * (k.dot(v) * (1.0 - c));
}

// Triangulate a swept solid's end cap (its planar profile, holes included) so that the cap's boundary
// IS the profile ring the side walls are built from, vertex for vertex.
//
// libtess2 does not guarantee that. Its output vertices are float32 round trips of the input, and
// where a vertex of one loop lies on the LINE of another loop's edge it can emit a triangle edge
// running along that line straight past the other loop's vertices: measured on a rounded hollow
// section, whose outer fillet has a chord point on the extension of the inner wall, the cap spanned
// the inner wall's two tangent points with a single edge -- area right, but a T-junction against the
// wall, so the solid did not close. A constrained Delaunay triangulation of exactly the ring points
// (detria: no Steiner points, constraint edges never split) cannot do either. libtess2 stays the
// fallback for the profiles detria refuses (self-touching loops, duplicate points).
//
// The triangles are wound like the outer loop, which is the winding libtess2 hands back and what
// the callers' cap/wall orientation (and their final inside-out check) are written against.
Tess2Out cap_triangulation(const std::vector<std::vector<Uv>> &loops_uv) {
    if (!loops_uv.empty()) {
        std::vector<std::vector<std::array<double, 2>>> loops(loops_uv.begin(), loops_uv.end());
        CdtPolyTriangulation cdt = triangulate_polygon_cdt(loops);
        if (cdt.ok) {
            const bool cw = poly_area(loops_uv.front()) < 0.0;
            Tess2Out out;
            out.verts.assign(cdt.verts.begin(), cdt.verts.end());
            out.tris = std::move(cdt.tris);
            if (cw)
                for (Tri &t : out.tris)
                    std::swap(t[1], t[2]);
            out.ok = true;
            return out;
        }
    }
    return run_tess2(loops_uv, 1.0, 1.0);
}

// Outward-facing triangles for a solid emitted by emit_tri from vertex `vbeg` on: each normal comes
// from the winding, and the winding from the direction the profile's outline runs in (and from the
// handedness of a sweep's frames), so a solid may come out inside-out as a whole (negative signed
// volume, shaded dark). Turn every triangle round when it did.
void turn_outward(Mesh &mesh, size_t vbeg) {
    auto &pos = mesh.m.positions;
    auto &nrm = mesh.m.normals;
    const size_t vend = pos.size() / 3;
    auto Pv = [&](size_t k) -> Vec3 { return {pos[3 * k], pos[3 * k + 1], pos[3 * k + 2]}; };
    double sv = 0.0;
    for (size_t k = vbeg; k + 2 < vend; k += 3)
        sv += Pv(k).dot(Pv(k + 1).cross(Pv(k + 2)));
    if (!(sv < 0.0))
        return;
    for (size_t k = vbeg; k + 2 < vend; k += 3) {
        for (int c = 0; c < 3; ++c)
            std::swap(pos[3 * (k + 1) + c], pos[3 * (k + 2) + c]);
        for (int c = 0; c < 9; ++c)
            nrm[3 * k + c] = -nrm[3 * k + c];
    }
}

// The boundary loops of a revolved or swept profile, outline first: `uv` for the caps, `rings` for
// the side walls.
struct ProfileLoops {
    std::vector<std::vector<Uv>> uv;
    std::vector<std::vector<Vec3>> rings; // without the closing point; holes run against the outline
};

// The caps are wound like the outline (cap_triangulation), so a hole's wall meets them edge against
// edge only when its ring runs the other way round than the outline's. Profiles come with their holes
// in either direction, so that is settled here by area. The outline itself keeps its direction:
// turn_outward turns the whole solid if that was the wrong one.
ProfileLoops profile_loops(const FaceSurfaceN &profile, const TessParams &tp) {
    ProfileLoops out;
    std::vector<double> areas; // parallel to out.rings
    for (const FaceBoundN &b : profile.bounds) {
        if (!b.loop)
            continue;
        std::vector<Vec3> ring = b.loop->discretize(tp.deflection, tp.max_angle);
        std::vector<Uv> uv;
        uv.reserve(ring.size());
        for (const Vec3 &p : ring)
            uv.push_back({p.x, p.y});
        const double area = poly_area(uv);
        if (ring.size() > 1 && (ring.front() - ring.back()).norm() < 1e-12)
            ring.pop_back();
        // the outline is the loop round the others, wherever it stands in the list
        const bool outline = areas.empty() || std::abs(area) > std::abs(areas.front());
        if (uv.size() >= 3)
            out.uv.insert(outline ? out.uv.begin() : out.uv.end(), std::move(uv));
        // fewer than 3 points is no hole (the caps leave it out too)
        if (outline || ring.size() >= 3) {
            out.rings.insert(outline ? out.rings.begin() : out.rings.end(), std::move(ring));
            areas.insert(outline ? areas.begin() : areas.end(), area);
        }
    }
    for (size_t l = 1; l < out.rings.size(); ++l)
        if ((areas[l] < 0.0) == (areas[0] < 0.0))
            std::reverse(out.rings[l].begin(), out.rings[l].end());
    return out;
}

// Room for the walls of every ring through `nst` stations and for two caps, flat-shaded, so that the
// output does not move while it grows.
void reserve_walls_and_caps(Mesh &mesh, const ProfileLoops &loops, size_t nst) {
    size_t n = 0;
    for (const std::vector<Vec3> &ring : loops.rings)
        n += ring.size();
    // two triangles per ring edge and span; a cap of n points and h holes has n + 2 * h - 2
    const size_t verts = 3 * (2 * n * (nst - 1) + 2 * (n + 2 * loops.rings.size()));
    mesh.m.positions.reserve(mesh.m.positions.size() + 3 * verts);
    mesh.m.normals.reserve(mesh.m.normals.size() + 3 * verts);
    mesh.m.indices.reserve(mesh.m.indices.size() + verts);
}

// Side walls of one profile ring carried through `nst` stations: at(j, p) is ring point p at station
// j, and a quad joins each ring edge to itself at the next station.
template <class At> void emit_walls(Mesh &mesh, const std::vector<Vec3> &ring, size_t nst, const At &at) {
    const size_t n = ring.size();
    if (n < 2)
        return;
    std::vector<Vec3> A(n), B(n);
    for (size_t i = 0; i < n; ++i)
        A[i] = at(0, ring[i]);
    for (size_t j = 1; j < nst; ++j) {
        for (size_t i = 0; i < n; ++i)
            B[i] = at(j, ring[i]);
        for (size_t i = 0; i < n; ++i) {
            const size_t i2 = (i + 1) % n;
            emit_tri(mesh, A[i], A[i2], B[i2]);
            emit_tri(mesh, A[i], B[i2], B[i]);
        }
        A.swap(B);
    }
}

// ExtrudedAreaSolid -> two caps (profile triangulated in local XY, with holes; cap_triangulation) +
// a quad side band per boundary loop. Profile lives in the local XY plane (z=0); the position
// frame F places the swept solid; d is the local sweep vector (direction * depth).
void tessellate_extrusion(const ExtrusionN &ex, const TessParams &tp, Mesh &mesh) {
    if (!ex.profile)
        return;
    const Frame &F = ex.frame;
    const Vec3 d = ex.direction * ex.depth;

    const auto cp0 = mesh.checkpoint(); // this extrusion's triangle range starts here

    std::vector<std::vector<Uv>> loops_uv;
    for (const FaceBoundN &b : ex.profile->bounds) {
        if (!b.loop)
            continue;
        std::vector<Vec3> ring = b.loop->discretize(tp.deflection, tp.max_angle);
        std::vector<Uv> uv;
        uv.reserve(ring.size());
        for (const Vec3 &p : ring)
            uv.push_back({p.x, p.y});
        if (uv.size() >= 3)
            loops_uv.push_back(std::move(uv));
    }
    Tess2Out cap = cap_triangulation(loops_uv);
    if (cap.ok) {
        for (const Tri &t : cap.tris) {
            const Uv &u0 = cap.verts[t[0]], &u1 = cap.verts[t[1]], &u2 = cap.verts[t[2]];
            // bottom cap (z=0), reversed winding so the normal faces away from the sweep
            emit_tri(mesh, F.to_world(u0[0], u0[1], 0), F.to_world(u2[0], u2[1], 0), F.to_world(u1[0], u1[1], 0));
            // top cap (translated by d)
            emit_tri(mesh, F.to_world(u0[0] + d.x, u0[1] + d.y, d.z), F.to_world(u1[0] + d.x, u1[1] + d.y, d.z),
                     F.to_world(u2[0] + d.x, u2[1] + d.y, d.z));
        }
    }
    for (const FaceBoundN &b : ex.profile->bounds) {
        if (!b.loop)
            continue;
        std::vector<Vec3> ring = b.loop->discretize(tp.deflection, tp.max_angle);
        size_t n = ring.size();
        if (n > 1 && (ring.front() - ring.back()).norm() < 1e-12) {
            ring.pop_back();
            --n;
        }
        for (size_t i = 0; i < n; ++i) {
            const Vec3 &p0 = ring[i], &p1 = ring[(i + 1) % n];
            Vec3 b0 = F.to_world(p0.x, p0.y, p0.z), b1 = F.to_world(p1.x, p1.y, p1.z);
            Vec3 t0 = F.to_world(p0.x + d.x, p0.y + d.y, p0.z + d.z);
            Vec3 t1 = F.to_world(p1.x + d.x, p1.y + d.y, p1.z + d.z);
            emit_tri(mesh, b0, b1, t1);
            emit_tri(mesh, b0, t1, t0);
        }
    }

    turn_outward(mesh, cp0[0] / 3);
}

// RevolvedAreaSolid -> sweep the profile boundary rings around (axis_origin, axis_dir) by angle.
// Points on the axis trace nothing (their quads collapse), so a profile touching the axis (e.g.
// a cone's apex/centre) closes correctly. Full revolutions need no end caps.
void tessellate_revolve(const RevolveN &rv, const TessParams &tp, Mesh &mesh) {
    if (!rv.profile)
        return;
    const Frame &F = rv.frame;
    const Vec3 axo = rv.axis_origin;
    Vec3 axd = rv.axis_dir;
    if (axd.norm() < 1e-12)
        axd = {0, 0, 1};
    axd = axd.normalized();
    const double ang = (rv.angle != 0.0) ? rv.angle : TWO_PI;

    const ProfileLoops loops = profile_loops(*rv.profile, tp);
    if (loops.rings.empty() || loops.rings.front().size() < 2)
        return;

    double rmax = 0;
    for (const Vec3 &p : loops.rings.front()) {
        Vec3 rel = p - axo;
        rmax = std::max(rmax, (rel - axd * axd.dot(rel)).norm());
    }
    double defl = tp.deflection > 0 ? tp.deflection : std::max(rmax * 0.01, 1e-4);
    double step = angle_step(rmax, defl, tp.max_angle);
    int nseg = std::max(3, (int) std::ceil(ang / std::max(step, 1e-6)));

    const auto cp0 = mesh.checkpoint(); // this revolve's triangle range starts here
    reserve_walls_and_caps(mesh, loops, (size_t) nseg + 1);
    for (const std::vector<Vec3> &ring : loops.rings)
        emit_walls(mesh, ring, (size_t) nseg + 1, [&](size_t j, const Vec3 &p) -> Vec3 {
            Vec3 pr = rotate_about(p, axo, axd, ang * (double) j / (double) nseg);
            return F.to_world(pr.x, pr.y, pr.z);
        });

    // Partial revolution (angle < 2pi): cap the two open ends with the triangulated
    // profile at th=0 and th=ang, so a swept beam is a closed solid instead of an open
    // tube. A full turn (cylinder/cone) closes on itself and needs no caps. Mirrors
    // tessellate_sweep's start/end-cap handling (start reversed so its normal faces out).
    if (ang < TWO_PI - 1e-6 && !loops.uv.empty()) {
        auto Pr = [&](double th, double u, double v) -> Vec3 {
            Vec3 pr = rotate_about({u, v, 0.0}, axo, axd, th);
            return F.to_world(pr.x, pr.y, pr.z);
        };
        Tess2Out cap = cap_triangulation(loops.uv);
        if (cap.ok) {
            for (const Tri &t : cap.tris) {
                const Uv &u0 = cap.verts[t[0]], &u1 = cap.verts[t[1]], &u2 = cap.verts[t[2]];
                emit_tri(mesh, Pr(0.0, u0[0], u0[1]), Pr(0.0, u2[0], u2[1]), Pr(0.0, u1[0], u1[1]));
                emit_tri(mesh, Pr(ang, u0[0], u0[1]), Pr(ang, u1[0], u1[1]), Pr(ang, u2[0], u2[1]));
            }
        }
    }

    turn_outward(mesh, cp0[0] / 3);
}

// FixedReferenceSweptAreaSolid -> sweep the profile along a precomputed field of per-station frames
// (origin + dir_x/dir_y). Side walls connect consecutive profile rings; the first/last stations get
// libtess2 end caps (profile triangulated in local UV, with holes). The directrix analytics (Fresnel
// clothoid + vertical gradient + fixed-reference frame) are evaluated producer-side; no OCC here.
void tessellate_sweep(const SweepN &sw, const TessParams &tp, Mesh &mesh) {
    const size_t ns = sw.origin.size();
    if (!sw.profile || ns < 2)
        return;
    const Frame &F = sw.frame;

    const ProfileLoops loops = profile_loops(*sw.profile, tp);
    if (loops.rings.empty() || loops.rings.front().size() < 2)
        return;

    // profile (u,v) at station j -> world point
    auto P = [&](size_t j, double u, double v) -> Vec3 {
        Vec3 local = sw.origin[j] + sw.dir_x[j] * u + sw.dir_y[j] * v;
        return F.to_world(local.x, local.y, local.z);
    };

    const auto cp0 = mesh.checkpoint(); // this sweep's triangle range starts here
    reserve_walls_and_caps(mesh, loops, ns);
    for (const std::vector<Vec3> &ring : loops.rings)
        emit_walls(mesh, ring, ns, [&](size_t j, const Vec3 &p) { return P(j, p.x, p.y); });

    // A path whose last section is its first has no ends.
    auto same = [](const Vec3 &a, const Vec3 &b) { return a.x == b.x && a.y == b.y && a.z == b.z; };
    const bool closed = ns > 3 && same(sw.origin.front(), sw.origin.back()) &&
                        same(sw.dir_x.front(), sw.dir_x.back()) && same(sw.dir_y.front(), sw.dir_y.back());
    Tess2Out cap;
    if (!closed)
        cap = cap_triangulation(loops.uv);
    if (cap.ok) {
        for (const Tri &t : cap.tris) {
            const Uv &u0 = cap.verts[t[0]], &u1 = cap.verts[t[1]], &u2 = cap.verts[t[2]];
            // start cap (station 0) reversed so its normal faces backward along the sweep
            emit_tri(mesh, P(0, u0[0], u0[1]), P(0, u2[0], u2[1]), P(0, u1[0], u1[1]));
            // end cap (last station)
            emit_tri(mesh, P(ns - 1, u0[0], u0[1]), P(ns - 1, u1[0], u1[1]), P(ns - 1, u2[0], u2[1]));
        }
    }
    turn_outward(mesh, cp0[0] / 3);
}

// Sphere primitive -> a UV (lat/long) sphere. Segment counts follow the deflection (angle_step),
// so it honours the requested tolerance; pole quads collapse (emit_tri skips degenerates).
void tessellate_sphere(const SphereN &sp, const TessParams &tp, Mesh &mesh) {
    const Vec3 c = sp.frame.o;
    const double r = sp.radius;
    if (r <= 0)
        return;
    const double PI = TWO_PI * 0.5;
    double defl = tp.deflection > 0 ? tp.deflection : std::max(r * 0.01, 1e-4);
    double step = std::max(angle_step(r, defl, tp.max_angle), 1e-6);
    int nlon = std::max(6, (int) std::ceil(TWO_PI / step));
    int nlat = std::max(3, (int) std::ceil(PI / step));
    auto P = [&](int i, int j) -> Vec3 {
        double lon = TWO_PI * (double) i / nlon, lat = -PI * 0.5 + PI * (double) j / nlat;
        double cl = std::cos(lat);
        return {c.x + r * cl * std::cos(lon), c.y + r * cl * std::sin(lon), c.z + r * std::sin(lat)};
    };
    for (int j = 0; j < nlat; ++j)
        for (int i = 0; i < nlon; ++i) {
            Vec3 a = P(i, j), b = P(i + 1, j), cc = P(i + 1, j + 1), d = P(i, j + 1);
            emit_tri(mesh, a, b, cc);
            emit_tri(mesh, a, cc, d);
        }
}

// Tessellate one boolean operand that is no boolean itself into its own world-space mesh.
TessMesh tessellate_solid_item(const SolidItemN &it, const TessParams &tp) {
    TessMesh m;
    if (it.extrusion) {
        Mesh mesh(m);
        tessellate_extrusion(*it.extrusion, tp, mesh);
    } else if (it.revolve) {
        Mesh mesh(m);
        tessellate_revolve(*it.revolve, tp, mesh);
    } else if (it.sweep) {
        Mesh mesh(m);
        tessellate_sweep(*it.sweep, tp, mesh);
    } else if (it.sphere) {
        Mesh mesh(m);
        tessellate_sphere(*it.sphere, tp, mesh);
    } else {
        for (const auto &f : it.faces)
            if (f)
                tessellate_face(*f, tp, m);
    }
    return m;
}

TessMesh tessellate_boolean_item(const BooleanN &bn, const TessParams &tp) {
    return fold_boolean(
        bn, [&](const SolidItemN &it) { return tessellate_solid_item(it, tp); },
        [](const BooleanN &of, const TessMesh &a, const TessMesh &b) {
            TessMesh out;
            mesh_boolean(of.op, a, b, out); // Manifold (native) / no-op stub (wasm)
            return out;
        });
}

// Concatenate src into dst, offsetting src's indices by dst's current vertex count.
void append_mesh(TessMesh &dst, const TessMesh &src) {
    uint32_t base = (uint32_t) (dst.positions.size() / 3);
    dst.positions.insert(dst.positions.end(), src.positions.begin(), src.positions.end());
    dst.normals.insert(dst.normals.end(), src.normals.begin(), src.normals.end());
    for (uint32_t i : src.indices)
        dst.indices.push_back(base + i);
}
} // namespace

static bool face_anchor(const std::vector<std::shared_ptr<FaceSurfaceN>> &faces, Vec3 &p) {
    for (const auto &f : faces) {
        if (!f)
            continue;
        for (const FaceBoundN &b : f->bounds) {
            if (!b.loop)
                continue;
            if (b.loop->is_poly && !b.loop->polygon.empty()) {
                p = b.loop->polygon.front();
                return true;
            }
            if (!b.loop->is_poly && !b.loop->edges.empty()) {
                p = b.loop->edges.front().start;
                return true;
            }
        }
    }
    return false;
}

// A point on (or at the placement of) a solid operand that is no boolean itself. False when there is none.
static bool item_anchor(const SolidItemN &it, Vec3 &p) {
    if (it.extrusion) {
        p = it.extrusion->frame.o;
        return true;
    }
    if (it.revolve) {
        p = it.revolve->frame.o;
        return true;
    }
    if (it.sweep) {
        const SweepN &sw = *it.sweep;
        p = sw.origin.empty() ? sw.frame.o : sw.frame.to_world(sw.origin[0].x, sw.origin[0].y, sw.origin[0].z);
        return true;
    }
    return face_anchor(it.faces, p);
}

// The same of the first operand that has one.
static bool boolean_anchor(const BooleanN &bn, Vec3 &p) {
    std::vector<const SolidItemN *> open{&bn.b, &bn.a};
    while (!open.empty()) {
        const SolidItemN *it = open.back();
        open.pop_back();
        if (it->boolean) {
            open.push_back(&it->boolean->b);
            open.push_back(&it->boolean->a);
        } else if (item_anchor(*it, p)) {
            return true;
        }
    }
    return false;
}

// The local origin a root is meshed about (see tls_origin): for a boolean root, a point of its
// first operand snapped to whole model units, so local + origin is exact in double and the move
// back rounds once. A boolean within kLocalOriginMin units of the origin keeps the world origin --
// its output does not change at all -- and so does every other kind of root.
static Vec3 root_origin(const NgeomRoot &root) {
    constexpr double kLocalOriginMin = 16.0;
    if (!root.boolean)
        return {0, 0, 0};
    Vec3 p{0, 0, 0};
    if (!boolean_anchor(*root.boolean, p) || !std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
        return {0, 0, 0};
    if (std::max({std::abs(p.x), std::abs(p.y), std::abs(p.z)}) < kLocalOriginMin)
        return {0, 0, 0};
    return {std::round(p.x), std::round(p.y), std::round(p.z)};
}

// Move a root's float positions from its local origin back to the world (normals are unchanged).
static void place_at_origin(TessMesh &m, const Vec3 &o) {
    if (o.x == 0.0 && o.y == 0.0 && o.z == 0.0)
        return;
    for (size_t i = 0; i + 2 < m.positions.size(); i += 3) {
        m.positions[i] = (float) ((double) m.positions[i] + o.x);
        m.positions[i + 1] = (float) ((double) m.positions[i + 1] + o.y);
        m.positions[i + 2] = (float) ((double) m.positions[i + 2] + o.z);
    }
}

// A repaired face ends at the points of its own edges, but a band beside it may have divided the edge they share. So
// the bands of a solid with a repaired face are meshed once more, up to the edges' points; every other solid stays as
// it is. Not from SLICED_FACES on: such a solid may come in slices, depending on the threads and the rest of the file,
// and a slice doesn't know of a repaired face in another one. It gets the right part of each face, but may stay open.
struct BandFaces {
    struct At {
        size_t face, v0, v1, i0, i1; // its vertices and indices in the mesh
    };
    bool wanted = false, repaired = false;
    std::vector<At> at;

    BandFaces(const NgeomRoot &root, const TessParams &tp)
        : wanted(tp.whole_solids && root.faces.size() < SLICED_FACES) {}
    void add(const FaceNotes &n, size_t face, size_t v0, size_t i0, const TessMesh &m) {
        repaired = repaired || n.repaired;
        if (wanted && n.band)
            at.push_back({face, v0, m.positions.size() / 3, i0, m.indices.size()});
    }
    void keep_borders(const NgeomRoot &root, const TessParams &tp, TessMesh &m) const {
        if (!repaired || at.empty())
            return;
        TessMesh out;
        out.mesh_type = m.mesh_type;
        out.face_ranges = std::move(m.face_ranges);
        size_t v = 0, i = 0;
        const auto copy = [&](size_t v1, size_t i1) {
            const uint32_t base = (uint32_t) (out.positions.size() / 3), from = (uint32_t) v;
            out.positions.insert(out.positions.end(), m.positions.begin() + 3 * v, m.positions.begin() + 3 * v1);
            out.normals.insert(out.normals.end(), m.normals.begin() + 3 * v, m.normals.begin() + 3 * v1);
            for (; i < i1; ++i)
                out.indices.push_back(m.indices[i] - from + base);
            v = v1;
        };
        auto range = out.face_ranges.begin();
        long moved = 0; // how much further on the indices are now
        struct Asked {  // until it is left, however it is left
            Asked() {
                face_notes().keep_borders = true;
            }
            ~Asked() {
                face_notes().keep_borders = false;
            }
            Asked(const Asked &) = delete;
            Asked &operator=(const Asked &) = delete;
        } const asked;
        for (const At &a : at) {
            copy(a.v0, a.i0);
            TessMesh again;
            tessellate_face_impl(*root.faces[a.face], tp, again); // not counted twice
            face_health() = FaceHealth{};
            if (again.indices.empty()) {
                copy(a.v1, a.i1);
            } else {
                append_mesh(out, again);
                v = a.v1;
                i = a.i1;
            }
            for (; range != out.face_ranges.end() && range->first_index < a.i1; ++range) {
                if (range->first_index == a.i0)
                    range->index_count = (uint32_t) (out.indices.size() - (a.i0 + moved));
                range->first_index = (uint32_t) (range->first_index + moved);
            }
            moved = (long) out.indices.size() - (long) a.i1;
        }
        for (; range != out.face_ranges.end(); ++range)
            range->first_index = (uint32_t) (range->first_index + moved);
        copy(m.positions.size() / 3, m.indices.size());
        m = std::move(out);
    }
};

// Tessellate ONE root's geometry into `out` (no group bookkeeping — the caller records ranges).
// `out` is left about root_origin(root), which is returned: the caller moves it back with
// place_at_origin once it has welded the root (the weld, too, is better off in small numbers).
static Vec3 tessellate_one_root(const NgeomRoot &root, const TessParams &tp, TessMesh &out) {
    // Publish the model scale for this worker thread so the curvature functions (angle_step ->
    // adaptive_max_angle) can relax density on small features without a signature change. Constant
    // for the whole call, so setting it per root (idempotent) is safe under the root/face pools.
    tls_model_scale() = tp.model_scale;
    const Vec3 origin = root_origin(root);
    struct OriginScope {
        explicit OriginScope(const Vec3 &o) {
            tls_origin() = o;
        }
        ~OriginScope() {
            tls_origin() = Vec3{0, 0, 0};
        }
    } origin_scope(origin);
    if (root.extrusion) {
        Mesh m(out);
        tessellate_extrusion(*root.extrusion, tp, m);
    } else if (root.revolve) {
        Mesh m(out);
        tessellate_revolve(*root.revolve, tp, m);
    } else if (root.sweep) {
        Mesh m(out);
        tessellate_sweep(*root.sweep, tp, m);
    } else if (root.boolean) {
        // CSG via Manifold (no-op on wasm until Manifold is wired there).
        append_mesh(out, tessellate_boolean_item(*root.boolean, tp));
    } else if (root.sphere) {
        Mesh m(out);
        tessellate_sphere(*root.sphere, tp, m);
    } else if (root.trimesh) {
        // Already triangles: pass the mesh through (area-weighted vertex normals, degenerate
        // triangles dropped), no re-tessellation.
        const TriMeshN &tm = *root.trimesh;
        const uint32_t base = (uint32_t) (out.positions.size() / 3);
        std::vector<Vec3> nrm(tm.positions.size(), Vec3{0, 0, 0});
        for (size_t k = 0; k + 2 < tm.indices.size(); k += 3) {
            const int a = tm.indices[k], b = tm.indices[k + 1], c = tm.indices[k + 2];
            if (a == b || b == c || a == c)
                continue;
            const Vec3 n = (tm.positions[b] - tm.positions[a]).cross(tm.positions[c] - tm.positions[a]);
            if (n.norm() <= 0.0)
                continue;
            nrm[a] = nrm[a] + n;
            nrm[b] = nrm[b] + n;
            nrm[c] = nrm[c] + n;
            out.indices.push_back(base + (uint32_t) a);
            out.indices.push_back(base + (uint32_t) b);
            out.indices.push_back(base + (uint32_t) c);
        }
        for (size_t i = 0; i < tm.positions.size(); ++i) {
            const Vec3 &p = tm.positions[i];
            out.positions.push_back((float) p.x);
            out.positions.push_back((float) p.y);
            out.positions.push_back((float) p.z);
            const double l = nrm[i].norm();
            const Vec3 n = l > 0.0 ? nrm[i] * (1.0 / l) : Vec3{0, 0, 1};
            out.normals.push_back((float) n.x);
            out.normals.push_back((float) n.y);
            out.normals.push_back((float) n.z);
        }
    } else if (!root.polylines.empty()) {
        // Curve-only body -> GL_LINES: emit each polyline's points as a line strip (index pairs).
        out.mesh_type = MeshType::LINES;
        for (const auto &line : root.polylines) {
            if (line.size() < 2)
                continue;
            uint32_t base = (uint32_t) (out.positions.size() / 3);
            for (const Vec3 &p : line) {
                out.positions.push_back((float) p.x);
                out.positions.push_back((float) p.y);
                out.positions.push_back((float) p.z);
                out.normals.push_back(0.0f);
                out.normals.push_back(0.0f);
                out.normals.push_back(1.0f);
            }
            for (uint32_t i = 0; i + 1 < line.size(); ++i) {
                out.indices.push_back(base + i);
                out.indices.push_back(base + i + 1);
            }
        }
    } else {
        if (FDBG) {
            size_t nnull = 0;
            for (const auto &f : root.faces)
                if (!f)
                    ++nnull;
            std::fprintf(stderr, "FDBG ROOT id=%s faces=%zu null=%zu\n", root.id.c_str(), root.faces.size(), nnull);
        }
        // Face-parallel path for a single HUGE face-set root (tp.threads > 1): one
        // 61k-face solid otherwise pins a lone worker for the whole conversion tail
        // (469826: 54 s on one thread while the other three idle after 20 s). Faces
        // are independent (each tessellate_face builds its own libtess2 tessellator);
        // per-face local meshes merged in face order keep the output identical to
        // the serial loop. The 64-face floor keeps small solids on the cheap path.
        // DIAG forces the serial loop: the per-face residual accumulator is thread_local, so a
        // face-parallel run would scatter rows across threads and lose the face-order sequence.
        // Face-range capture happens in the in-order merge below, so it no longer forces the serial
        // path — big colour-bearing solids stay parallel. DIAG still forces serial (its per-face
        // residual accumulator is thread_local and would scatter across face workers).
        if (tp.threads > 1 && root.faces.size() >= SLICED_FACES && !DIAG) {
            const size_t n = root.faces.size();
            TessParams tpl = tp;
            tpl.threads = 1; // no nested pools inside a face
            // Batch the parallel face tessellation + in-order merge so the resident per-face local
            // meshes never exceed one batch (a 61k-face locals[] is otherwise a full second copy of
            // the solid soup ~0.5 GB — the 469826 obj/stl OOM). Faces within a batch run in parallel;
            // batches (and faces within them) merge in face order, so the output is byte-identical to
            // the old all-at-once path. batch==0 or >=n => single batch (the original behaviour).
            size_t batch = tess_face_merge_batch();
            if (batch == 0 || batch > n)
                batch = n;
            for (size_t b0 = 0; b0 < n; b0 += batch) {
                const size_t b1 = std::min(n, b0 + batch);
                std::vector<TessMesh> locals(b1 - b0);
                std::atomic<size_t> next{b0};
                unsigned nt = std::min<unsigned>((unsigned) tp.threads, (unsigned) (b1 - b0));
                auto face_worker = [&]() {
                    // tls_model_scale is thread_local, set (line above) ONLY on the thread that runs
                    // tessellate_one_root. The SPAWNED face workers start at 0.0 => adaptive density
                    // OFF => full fine tessellation for whatever share of the faces they grab. So a
                    // huge solid's triangle count SCALED WITH THREAD COUNT and varied run-to-run with
                    // scheduling (measured 469826: 12.44M serial -> 14.6M at 4 threads -> 15.85M at 8;
                    // ~+17% at the 3-thread prod pod). Publishing the model scale on THIS worker makes
                    // every face use the adaptive density => tri count is thread-invariant + deterministic.
                    tls_model_scale() = tp.model_scale;
                    for (size_t i = next.fetch_add(1); i < b1; i = next.fetch_add(1))
                        if (root.faces[i])
                            tessellate_face(*root.faces[i], tpl, locals[i - b0]);
                };
                std::vector<std::thread> pool;
                pool.reserve(nt - 1);
                for (unsigned t = 1; t < nt; ++t)
                    pool.emplace_back(face_worker);
                face_worker();
                for (std::thread &th : pool)
                    th.join();
                // Merge in face order (identical to the serial loop). Capture per-face ranges HERE
                // when requested, measuring each face's [start,count) as it lands in the merged
                // buffer — same result as the serial capture path, but without giving up parallelism.
                for (size_t li = 0; li < locals.size(); ++li) {
                    const size_t fi = b0 + li;
                    if (tp.capture_face_ranges && root.faces[fi]) {
                        const uint32_t s = (uint32_t) out.indices.size();
                        append_mesh(out, locals[li]);
                        const uint32_t c = (uint32_t) out.indices.size() - s;
                        if (c > 0) {
                            const auto &f = *root.faces[fi];
                            out.face_ranges.push_back(
                                {s, c, f.src_id, (uint32_t) fi, f.has_color, f.cr, f.cg, f.cb, f.ca});
                        }
                    } else {
                        append_mesh(out, locals[li]);
                    }
                }
            } // locals freed here -> next batch's peak is one batch, not all n faces
            return origin;
        }
        BandFaces bands(root, tp);
        for (size_t fi = 0; fi < root.faces.size(); ++fi) {
            const auto &face = root.faces[fi];
            if (!face)
                continue;
            const size_t v0 = out.positions.size() / 3, i0 = out.indices.size();
            if (tp.capture_face_ranges) {
                const uint32_t s = (uint32_t) out.indices.size();
                tessellate_face(*face, tp, out);
                const uint32_t c = (uint32_t) out.indices.size() - s;
                if (c > 0)
                    out.face_ranges.push_back(
                        {s, c, face->src_id, (uint32_t) fi, face->has_color, face->cr, face->cg, face->cb, face->ca});
            } else {
                tessellate_face(*face, tp, out);
            }
            bands.add(face_notes(), fi, v0, i0, out);
        }
        bands.keep_borders(root, tp, out);
    }
    return origin;
}

TessMesh tessellate_doc(const NgeomDoc &doc, const TessParams &tp) {
    TessMesh mesh;
    const auto &roots = doc.roots;
    for (const NgeomRoot &root : roots)
        count_turned_loops(root.loops);
    auto _tess_t0 = std::chrono::steady_clock::now();
    struct DocProf {
        bool on;
        std::chrono::steady_clock::time_point t0;
        ~DocProf() {
            if (!on)
                return;
            g_tess_ns.fetch_add(
                (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0)
                    .count(),
                std::memory_order_relaxed);
            uint64_t tess = g_tess_ns.load(), loops = g_loops3d_ns.load();
            std::fprintf(stderr,
                         "[EDGEPROF] tessellate_doc=%.3fs  build_loops3d=%.3fs (%.1f%% of tess)\n"
                         "[EDGEPROF] refine passes=%llu  marks=%llu  tris scanned=%llu  marks/pass=%.1f\n"
                         "[EDGEPROF] conforming grid: applied=%llu bailed=%llu  lines wanted=%llu applied=%llu\n"
                         "[EDGEPROF] cdt: faces=%llu fell back to libtess2=%llu\n",
                         tess / 1e9, loops / 1e9, tess ? 100.0 * (double) loops / (double) tess : 0.0,
                         (unsigned long long) g_passes.load(), (unsigned long long) g_marks.load(),
                         (unsigned long long) g_scanned.load(),
                         g_passes.load() ? (double) g_marks.load() / (double) g_passes.load() : 0.0,
                         (unsigned long long) g_conform_ok.load(), (unsigned long long) g_conform_bail.load(),
                         (unsigned long long) g_conform_want.load(), (unsigned long long) g_conform_lines.load(),
                         (unsigned long long) g_cdt_faces.load(), (unsigned long long) g_cdt_fallback_faces.load());
        }
    } _docprof{EDGEPROF, _tess_t0};
    // Opt-in parallelism (tp.threads>1): tessellate ROOTS across a thread pool into per-root local
    // buffers, merged in root order. Roots are independent (each tessellate_face allocates its own
    // libtess2 tessellator, no shared state); merging in order makes the output byte-identical to
    // serial. Per-root parallelism is the right grain for the merge-preview generate, which streams
    // one root PER PLATE (thousands of roots) so every plate is its own pickable BatchMesh group.
    // Default (threads=1) keeps the serial path — the STEP->GLB process pool stays serial per call.
    // Weld each ROOT independently (a shared index buffer + crease-angle smooth normals), then append
    // — per-root keeps group boundaries + picking intact (never merges verts across solids). Skips
    // LINES (curve bodies). tp.weld=false leaves the raw flat-shaded soup.
    auto weld_root = [&](TessMesh &rm) {
        if (tp.weld && rm.mesh_type == MeshType::TRIANGLES && !rm.indices.empty())
            weld_mesh(rm.positions, rm.indices, rm.normals);
    };
    unsigned want = tp.threads > 1 ? (unsigned) tp.threads : 1u;
    if (want <= 1 || roots.size() < 2) {
        for (const NgeomRoot &root : roots) {
            TessMesh rm;
            const Vec3 origin = tessellate_one_root(root, tp, rm);
            weld_root(rm);
            place_at_origin(rm, origin);
            uint32_t first = (uint32_t) mesh.indices.size();
            uint32_t vfirst = (uint32_t) (mesh.positions.size() / 3);
            mesh.mesh_type = rm.mesh_type; // single-root streaming: propagate LINES/TRIANGLES
            append_mesh(mesh, rm);
            for (auto fr : rm.face_ranges) { // re-base per-face ranges onto the merged index buffer
                fr.first_index += first;
                mesh.face_ranges.push_back(fr);
            }
            mesh.groups.push_back({root.id, first, (uint32_t) mesh.indices.size() - first, vfirst,
                                   (uint32_t) (mesh.positions.size() / 3) - vfirst});
        }
        return mesh;
    }
    std::vector<TessMesh> locals(roots.size());
    std::atomic<size_t> next{0};
    unsigned nthreads = std::min<unsigned>(want, (unsigned) roots.size());
    TessParams tp1 = tp;
    tp1.threads = 1; // roots already saturate the pool — no nested face pools per root
    std::vector<std::thread> pool;
    pool.reserve(nthreads);
    for (unsigned t = 0; t < nthreads; ++t)
        pool.emplace_back([&]() {
            for (size_t i = next.fetch_add(1); i < roots.size(); i = next.fetch_add(1)) {
                const Vec3 origin = tessellate_one_root(roots[i], tp1, locals[i]);
                weld_root(locals[i]);
                place_at_origin(locals[i], origin);
            }
        });
    for (std::thread &th : pool)
        th.join();
    for (size_t i = 0; i < roots.size(); ++i) {
        uint32_t first = (uint32_t) mesh.indices.size();
        uint32_t vfirst = (uint32_t) (mesh.positions.size() / 3);
        append_mesh(mesh, locals[i]);
        for (auto fr : locals[i].face_ranges) { // re-base per-face ranges onto the merged index buffer
            fr.first_index += first;
            mesh.face_ranges.push_back(fr);
        }
        mesh.groups.push_back({roots[i].id, first, (uint32_t) mesh.indices.size() - first, vfirst,
                               (uint32_t) (mesh.positions.size() / 3) - vfirst});
    }
    return mesh;
}

} // namespace adacpp::ngeom
