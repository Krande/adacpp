// Parity test for weld_mesh (ngeom_weld.h): the CSR grouping must produce a mesh geometrically
// identical to the previous map-of-vectors grouping. The old algorithm is reproduced here verbatim
// as reference_weld(); both are run on the same fixtures and compared corner-by-corner (welded
// positions + smoothed/creased normals). Output vertices are renumbered by the rewrite, but every
// triangle reproduces the same original positions and the same per-corner normals, so a direct
// t-th-triangle comparison is exact (weld rewrites indices in place, never reorders triangles).
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <unordered_map>
#include <vector>

#include "ngeom_weld.h"

using adacpp::ngeom::Vec3;
using adacpp::ngeom::weld_mesh;

static int g_fail = 0;
#define CHECK(cond, msg)                                                                                               \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            std::printf("FAIL: %s  (%s:%d)\n", msg, __FILE__, __LINE__);                                               \
            ++g_fail;                                                                                                  \
        }                                                                                                              \
    } while (0)

// ---- reference weld: the pre-CSR map-of-vectors implementation, verbatim ---------------------------
static void reference_weld(std::vector<float> &positions, std::vector<uint32_t> &indices, std::vector<float> &normals,
                           double crease_deg = 40.0) {
    const size_t nt = indices.size() / 3;
    const size_t nv = positions.size() / 3;
    if (nt == 0 || nv == 0)
        return;
    const bool have_normals = normals.size() == positions.size();
    Vec3 lo{1e300, 1e300, 1e300}, hi{-1e300, -1e300, -1e300};
    for (size_t v = 0; v < nv; ++v) {
        double x = positions[3 * v], y = positions[3 * v + 1], z = positions[3 * v + 2];
        lo.x = std::min(lo.x, x);
        lo.y = std::min(lo.y, y);
        lo.z = std::min(lo.z, z);
        hi.x = std::max(hi.x, x);
        hi.y = std::max(hi.y, y);
        hi.z = std::max(hi.z, z);
    }
    double diag =
        std::sqrt((hi.x - lo.x) * (hi.x - lo.x) + (hi.y - lo.y) * (hi.y - lo.y) + (hi.z - lo.z) * (hi.z - lo.z));
    const double inv = 1.0 / (diag > 0 ? diag * 1e-6 : 1e-9);
    auto qcoord = [&](double c) -> int64_t { return (int64_t) std::llround(c * inv); };
    std::vector<Vec3> fnorm(nt);
    std::vector<double> farea(nt);
    for (size_t t = 0; t < nt; ++t) {
        uint32_t ia = indices[3 * t], ib = indices[3 * t + 1], ic = indices[3 * t + 2];
        Vec3 a{positions[3 * ia], positions[3 * ia + 1], positions[3 * ia + 2]};
        Vec3 b{positions[3 * ib], positions[3 * ib + 1], positions[3 * ib + 2]};
        Vec3 c{positions[3 * ic], positions[3 * ic + 1], positions[3 * ic + 2]};
        Vec3 n = (b - a).cross(c - a);
        double len = n.norm();
        farea[t] = 0.5 * len;
        fnorm[t] = len > 1e-30 ? Vec3{n.x / len, n.y / len, n.z / len} : Vec3{0, 0, 1};
    }
    struct KeyHash {
        size_t operator()(const std::array<int64_t, 3> &k) const {
            uint64_t h = 1469598103934665603ull;
            for (int64_t q : k) {
                h ^= (uint64_t) q;
                h *= 1099511628211ull;
            }
            return (size_t) h;
        }
    };
    std::unordered_map<std::array<int64_t, 3>, std::vector<uint32_t>, KeyHash> groups;
    groups.reserve(nv);
    for (size_t v = 0; v < nv; ++v)
        groups[{qcoord(positions[3 * v]), qcoord(positions[3 * v + 1]), qcoord(positions[3 * v + 2])}].push_back(
            (uint32_t) v);
    const double crease_cos = std::cos(crease_deg * 3.14159265358979323846 / 180.0);
    std::vector<float> npos, nnrm;
    std::vector<uint32_t> remap(nv);
    for (auto &[key, corners] : groups) {
        std::vector<Vec3> cluster_dir, cluster_acc;
        std::vector<int> which(corners.size());
        for (size_t ci = 0; ci < corners.size(); ++ci) {
            size_t t = corners[ci] / 3;
            const Vec3 &fn = fnorm[t];
            int found = -1;
            for (size_t cl = 0; cl < cluster_dir.size(); ++cl)
                if (cluster_dir[cl].dot(fn) >= crease_cos) {
                    found = (int) cl;
                    break;
                }
            if (found < 0) {
                found = (int) cluster_dir.size();
                cluster_dir.push_back(fn);
                cluster_acc.push_back(Vec3{0, 0, 0});
            }
            cluster_acc[found] = cluster_acc[found] + fn * farea[t];
            which[ci] = found;
        }
        uint32_t p0 = corners[0];
        std::vector<uint32_t> cluster_vid(cluster_dir.size());
        for (size_t cl = 0; cl < cluster_dir.size(); ++cl) {
            cluster_vid[cl] = (uint32_t) (npos.size() / 3);
            npos.push_back(positions[3 * p0]);
            npos.push_back(positions[3 * p0 + 1]);
            npos.push_back(positions[3 * p0 + 2]);
            if (have_normals) {
                Vec3 n = cluster_acc[cl];
                double l = n.norm();
                Vec3 un = l > 1e-30 ? Vec3{n.x / l, n.y / l, n.z / l} : cluster_dir[cl];
                nnrm.push_back((float) un.x);
                nnrm.push_back((float) un.y);
                nnrm.push_back((float) un.z);
            }
        }
        for (size_t ci = 0; ci < corners.size(); ++ci)
            remap[corners[ci]] = cluster_vid[which[ci]];
    }
    for (uint32_t &i : indices)
        i = remap[i];
    positions = std::move(npos);
    if (have_normals)
        normals = std::move(nnrm);
}

// ---- fixtures --------------------------------------------------------------------------------------

struct Mesh {
    std::vector<float> pos, nrm;
    std::vector<uint32_t> idx;
};

// A flat-shaded triangle soup: one triangle emits 3 fresh verts, each carrying the face normal.
static void add_tri(Mesh &m, Vec3 a, Vec3 b, Vec3 c) {
    Vec3 n = (b - a).cross(c - a);
    double l = n.norm();
    Vec3 fn = l > 1e-30 ? Vec3{n.x / l, n.y / l, n.z / l} : Vec3{0, 0, 1};
    for (const Vec3 &p : {a, b, c}) {
        uint32_t base = (uint32_t) (m.pos.size() / 3);
        m.pos.push_back((float) p.x);
        m.pos.push_back((float) p.y);
        m.pos.push_back((float) p.z);
        m.nrm.push_back((float) fn.x);
        m.nrm.push_back((float) fn.y);
        m.nrm.push_back((float) fn.z);
        m.idx.push_back(base);
    }
}

static void add_quad(Mesh &m, Vec3 a, Vec3 b, Vec3 c, Vec3 d) {
    add_tri(m, a, b, c);
    add_tri(m, a, c, d);
}

// Axis-aligned box as a flat soup (12 tris) — every corner is shared by 3 faces at 90 degrees, so
// welding must SPLIT it into (at least) 3 crease clusters, not average across the sharp edges.
static Mesh make_box(double s) {
    Mesh m;
    Vec3 p000{0, 0, 0}, p100{s, 0, 0}, p110{s, s, 0}, p010{0, s, 0};
    Vec3 p001{0, 0, s}, p101{s, 0, s}, p111{s, s, s}, p011{0, s, s};
    add_quad(m, p000, p010, p110, p100); // z-
    add_quad(m, p001, p101, p111, p011); // z+
    add_quad(m, p000, p100, p101, p001); // y-
    add_quad(m, p010, p011, p111, p110); // y+
    add_quad(m, p000, p001, p011, p010); // x-
    add_quad(m, p100, p110, p111, p101); // x+
    return m;
}

// A tessellated flat plate (grid of coplanar quads) — all incident faces coplanar, so every shared
// vertex welds into ONE smooth cluster; exercises high fan-in (interior verts shared by 6 corners).
static Mesh make_grid(int n, double s) {
    Mesh m;
    double d = s / n;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            Vec3 a{i * d, j * d, 0}, b{(i + 1) * d, j * d, 0}, c{(i + 1) * d, (j + 1) * d, 0}, e{i * d, (j + 1) * d, 0};
            add_quad(m, a, b, c, e);
        }
    return m;
}

// ---- comparison ------------------------------------------------------------------------------------

static bool feq(float a, float b, float eps = 1e-5f) {
    return std::fabs(a - b) <= eps;
}

// Both welds reproduce input triangle t from the same original positions and rewrite indices in place
// (no triangle reordering), so compare corner-by-corner: welded position must equal the ORIGINAL soup
// position, and the two impls' per-corner normals must match. Also require identical dedup vertex count.
static void compare(const char *name, const Mesh &orig) {
    Mesh a = orig, b = orig; // fresh copies (weld rewrites in place)
    weld_mesh(a.pos, a.idx, a.nrm);
    reference_weld(b.pos, b.idx, b.nrm);

    CHECK(a.pos.size() == b.pos.size(), name); // same dedup vertex count
    CHECK(a.idx.size() == b.idx.size() && a.idx.size() == orig.idx.size(), name);

    const size_t nt = orig.idx.size() / 3;
    bool pos_ok = true, nrm_ok = true;
    for (size_t k = 0; k < orig.idx.size(); ++k) {
        uint32_t oc = orig.idx[k]; // original soup corner index
        uint32_t ai = a.idx[k], bi = b.idx[k];
        for (int t = 0; t < 3; ++t) {
            if (!feq(a.pos[3 * ai + t], orig.pos[3 * oc + t]))
                pos_ok = false; // new weld must preserve the original corner position
            if (!feq(a.pos[3 * ai + t], b.pos[3 * bi + t]))
                pos_ok = false;
            if (!feq(a.nrm[3 * ai + t], b.nrm[3 * bi + t]))
                nrm_ok = false; // new normal == reference normal for this corner
        }
    }
    CHECK(pos_ok, name);
    CHECK(nrm_ok, name);
    std::printf("  %-16s tris=%zu  verts: soup=%zu welded=%zu (ref=%zu)  pos=%s nrm=%s\n", name, nt,
                orig.pos.size() / 3, a.pos.size() / 3, b.pos.size() / 3, pos_ok ? "ok" : "DIFF",
                nrm_ok ? "ok" : "DIFF");
}

// Independent sanity checks on the CSR output itself (not just parity vs the old code).
static void semantic_checks() {
    // Flat grid: interior vertices must fully weld (welded count == unique grid nodes).
    Mesh g = make_grid(4, 1.0);
    Mesh w = g;
    weld_mesh(w.pos, w.idx, w.nrm);
    CHECK(w.pos.size() / 3 == 25, "grid welds to (n+1)^2 nodes"); // 5x5 lattice, one smooth cluster each
    // Box: 8 geometric corners, each split into 3 crease clusters -> 24 welded verts.
    Mesh bx = make_box(2.0);
    Mesh wb = bx;
    weld_mesh(wb.pos, wb.idx, wb.nrm);
    CHECK(wb.pos.size() / 3 == 24, "box corners split into 3 crease clusters each");
    // Every box normal axis-aligned unit (crease kept the flat face normals, no averaging across edges).
    bool axis = true;
    for (size_t v = 0; v < wb.nrm.size() / 3; ++v) {
        float x = std::fabs(wb.nrm[3 * v]), y = std::fabs(wb.nrm[3 * v + 1]), z = std::fabs(wb.nrm[3 * v + 2]);
        float mx = std::max(x, std::max(y, z));
        if (!feq(mx, 1.0f, 1e-4f))
            axis = false;
    }
    CHECK(axis, "box welded normals stay axis-aligned (crease preserved)");
}

// ---- indexed input: triangles that share vertices ---------------------------------------------------

static uint32_t add_vert(Mesh &m, Vec3 p) {
    for (double x : {p.x, p.y, p.z})
        m.pos.push_back((float) x);
    for (float x : {0.0f, 0.0f, 1.0f}) // a placeholder: the weld takes normals from the triangles
        m.nrm.push_back(x);
    return (uint32_t) (m.pos.size() / 3 - 1);
}

// A convex face with vertices of its own, which its triangles share.
static void add_face(Mesh &m, const std::vector<Vec3> &loop) {
    std::vector<uint32_t> v;
    for (const Vec3 &p : loop)
        v.push_back(add_vert(m, p));
    for (size_t k = 1; k + 1 < v.size(); ++k)
        m.idx.insert(m.idx.end(), {v[0], v[k], v[k + 1]});
}

static Vec3 corner(const Mesh &m, size_t k) {
    const float *p = &m.pos[3 * m.idx[k]];
    return {p[0], p[1], p[2]};
}

// Weld `m` and check the vertex count, that every corner stays where it was, and that its normal is a
// unit vector within `max_deg` of its own triangle's.
static void check_indexed(const char *name, const Mesh &m, size_t want_verts, double max_deg) {
    Mesh w = m;
    weld_mesh(w.pos, w.idx, w.nrm);
    const size_t nv = w.pos.size() / 3;
    CHECK(nv == want_verts, name);
    CHECK(w.nrm.size() == w.pos.size() && w.idx.size() == m.idx.size(), name);
    size_t moved = 0, off = 0;
    for (size_t k = 0; k < w.idx.size(); ++k) {
        if (w.idx[k] >= nv || (corner(w, k) - corner(m, k)).norm() > 1e-5) {
            ++moved;
            continue;
        }
        const size_t t = k - k % 3;
        const Vec3 n = (corner(m, t + 1) - corner(m, t)).cross(corner(m, t + 2) - corner(m, t));
        const float *q = &w.nrm[3 * w.idx[k]];
        const Vec3 vn{q[0], q[1], q[2]};
        if (std::fabs(vn.norm() - 1.0) > 1e-5 ||
            vn.dot(n) < n.norm() * std::cos(max_deg * adacpp::ngeom::PI / 180.0) - 1e-5)
            ++off;
    }
    CHECK(moved == 0, name);
    CHECK(off == 0, name);
    std::printf("  %-16s corners=%zu  verts: %zu -> %zu (want %zu)  moved=%zu  normals off=%zu\n", name, m.idx.size(),
                m.pos.size() / 3, nv, want_verts, moved, off);
}

static void indexed_checks() {
    // A box of six faces: the faces meet at 90 degrees and stay apart.
    Mesh box;
    const Vec3 p000{0, 0, 0}, p100{2, 0, 0}, p110{2, 3, 0}, p010{0, 3, 0};
    const Vec3 p001{0, 0, 4}, p101{2, 0, 4}, p111{2, 3, 4}, p011{0, 3, 4};
    add_face(box, {p000, p010, p110, p100});
    add_face(box, {p001, p101, p111, p011});
    add_face(box, {p000, p100, p101, p001});
    add_face(box, {p010, p011, p111, p110});
    add_face(box, {p000, p001, p011, p010});
    add_face(box, {p100, p110, p111, p101});
    check_indexed("faces: box", box, 24, 0.1);

    // A cylinder of two caps and a wall in two halves: the wall is smooth across its seams, the rims
    // are sharp. 24 segments of 15 degrees: a wall vertex has two triangles of one segment and one of
    // the next, so its area-weighted normal is at most 10 degrees from a triangle's.
    Mesh cyl;
    const int n = 24;
    auto rim = [&](int i, double z) {
        const double a = 2.0 * adacpp::ngeom::PI * (i % n) / n;
        return Vec3{std::cos(a), std::sin(a), z};
    };
    std::vector<Vec3> bottom, top;
    for (int i = 0; i < n; ++i) {
        bottom.push_back(rim(n - i, 0));
        top.push_back(rim(i, 2));
    }
    add_face(cyl, bottom);
    add_face(cyl, top);
    for (int half : {0, n / 2}) {
        const uint32_t base = (uint32_t) (cyl.pos.size() / 3);
        for (int i = 0; i <= n / 2; ++i) {
            add_vert(cyl, rim(half + i, 0));
            add_vert(cyl, rim(half + i, 2));
        }
        for (uint32_t i = 0; i < (uint32_t) n / 2; ++i) {
            const uint32_t a = base + 2 * i;
            cyl.idx.insert(cyl.idx.end(), {a, a + 2, a + 3, a, a + 3, a + 1});
        }
    }
    check_indexed("faces: cylinder", cyl, 4 * n, 10.1);

    // One vertex per position, shared across the sharp edges, as a mesh boolean returns it: a box less
    // a box along one of its edges. Each of the 12 positions is in three planes.
    Mesh notched;
    const std::vector<Vec3> section{{0, 0, 0}, {2, 0, 0}, {2, 1, 0}, {1, 1, 0}, {1, 2, 0}, {0, 2, 0}};
    for (double z : {0.0, 3.0})
        for (const Vec3 &p : section)
            add_vert(notched, {p.x, p.y, z});
    for (uint32_t k = 0; k < 6; ++k) {
        const uint32_t l = (k + 1) % 6;
        notched.idx.insert(notched.idx.end(), {k, l, l + 6, k, l + 6, k + 6});
    }
    for (const auto &t : {std::array<uint32_t, 3>{3, 0, 1}, {3, 1, 2}, {3, 5, 0}, {3, 4, 5}}) {
        notched.idx.insert(notched.idx.end(), {t[0] + 6, t[1] + 6, t[2] + 6});
        notched.idx.insert(notched.idx.end(), {t[0], t[2], t[1]});
    }
    check_indexed("shared: notched", notched, 36, 0.1);

    // Vertices no triangle uses are dropped, and one far off does not widen the weld tolerance (1e-6 of
    // the size), which would join the tetrahedron's corners.
    Mesh tet;
    add_vert(tet, {1e7, 0, 0});
    for (const Vec3 &p : {Vec3{0, 0, 0}, Vec3{1, 0, 0}, Vec3{0, 1, 0}, Vec3{0, 0, 1}})
        add_vert(tet, p);
    tet.idx = {1, 3, 2, 1, 2, 4, 2, 3, 4, 1, 4, 3};
    check_indexed("unused, far off", tet, 12, 0.1);
    Mesh one; // more vertices than corners
    add_tri(one, {0, 0, 0}, {1, 0, 0}, {0, 1, 0});
    for (int i = 1; i <= 6; ++i)
        add_vert(one, {0, 0, (double) i});
    check_indexed("unused, 6 of 9", one, 3, 0.1);
}

int main() {
    std::printf("weld_mesh CSR parity + semantics:\n");
    compare("shared-edge", [] {
        Mesh m;
        add_quad(m, {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0});
        return m;
    }());
    compare("box", make_box(2.0));
    compare("grid8", make_grid(8, 3.0));
    compare("grid32", make_grid(32, 10.0)); // 2048 tris, high fan-in, scale stress
    semantic_checks();
    indexed_checks();
    if (g_fail) {
        std::printf("weld: %d checks FAILED\n", g_fail);
        return 1;
    }
    std::printf("weld: all checks passed\n");
    return 0;
}
