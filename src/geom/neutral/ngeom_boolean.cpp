// OCC-free CSG for the libtess2 path: boolean of two tessellated solid meshes via Manifold
// (Apache-2.0). Operands are welded into 2-manifolds, then Manifold's robust mesh Boolean runs.
// On builds without Manifold (wasm) mesh_boolean is a no-op stub.
#include "ngeom_boolean.h"

#ifdef ADACPP_HAVE_MANIFOLD

#include <manifold/manifold.h>

#include <algorithm>
#include <array>
#include <map>
#include <vector>
#include <cmath>
#include <cstdint>

namespace adacpp::ngeom {
namespace {

// TessMesh (triangle soup: positions xyz + uint32 indices) -> a welded Manifold. MeshGL::Merge
// recovers shared vertices by position so the soup becomes a watertight 2-manifold.
manifold::Manifold to_manifold(const TessMesh &m) {
    manifold::MeshGL gl;
    gl.numProp = 3;
    gl.vertProperties = m.positions; // interleaved xyz (float)
    gl.triVerts = m.indices;         // 3 uint32 indices per triangle
    gl.Merge();
    return manifold::Manifold(gl);
}

// Unit normal and first corner of triangle `t` (an index into m.indices); false when degenerate.
bool tri_plane(const TessMesh &m, size_t t, std::array<double, 3> &n, std::array<double, 3> &p0) {
    const float *q0 = &m.positions[3 * m.indices[t]], *q1 = &m.positions[3 * m.indices[t + 1]],
                *q2 = &m.positions[3 * m.indices[t + 2]];
    const double u[3] = {double(q1[0]) - q0[0], double(q1[1]) - q0[1], double(q1[2]) - q0[2]};
    const double v[3] = {double(q2[0]) - q0[0], double(q2[1]) - q0[1], double(q2[2]) - q0[2]};
    n = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
    const double ln = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    if (!(ln > 0))
        return false;
    for (double &x : n)
        x /= ln;
    p0 = {q0[0], q0[1], q0[2]};
    return true;
}

// Whether some face of the cutter `b` lies NEAR a face of the host `a` without lying ON it: the two
// face the same way and every corner of the host's face is within `band` of the cutter face's plane,
// but not all of them within `exact` (float rounding of one plane meshed twice). That is the cutter
// the sliver tolerance is for: a snipe tessellated from its own frame meets the plate's end face
// only to a few micrometres. A cutter none of whose faces is like that -- a tube's bore, its wall
// concentric with the tube's and 20 mm off it, its ends run past the tube's -- has nothing to leave
// a sliver against, and growing it only distorts it: it widened the bore, and the ring of bore
// vertices lying exactly in the tube's end plane (the bore's sweep station there) moved a
// micrometre off it, so the cut left the tube's ends with degenerate triangles, not watertight.
bool cutter_near_host(const TessMesh &a, const TessMesh &b, double band, double exact) {
    using V = std::array<double, 3>;
    // host triangles bucketed by quantized unit normal; a cutter face looks in the 27 cells around its
    // own (a cell, 1/64, is far wider than the parallel tolerance)
    constexpr double Q = 64.0;
    auto key = [](const V &n) {
        return std::array<int, 3>{(int) std::lround(n[0] * Q), (int) std::lround(n[1] * Q),
                                  (int) std::lround(n[2] * Q)};
    };
    std::map<std::array<int, 3>, std::vector<size_t>> cells;
    std::vector<V> hn(a.indices.size() / 3);
    for (size_t t = 0; t + 2 < a.indices.size(); t += 3) {
        V n, p;
        if (!tri_plane(a, t, n, p))
            continue;
        hn[t / 3] = n;
        cells[key(n)].push_back(t);
    }
    for (size_t t = 0; t + 2 < b.indices.size(); t += 3) {
        V n, p0;
        if (!tri_plane(b, t, n, p0))
            continue;
        const auto k = key(n);
        for (int i = -1; i <= 1; ++i)
            for (int j = -1; j <= 1; ++j)
                for (int l = -1; l <= 1; ++l) {
                    const auto it = cells.find({k[0] + i, k[1] + j, k[2] + l});
                    if (it == cells.end())
                        continue;
                    for (size_t h : it->second) {
                        const V &m = hn[h / 3];
                        if (m[0] * n[0] + m[1] * n[1] + m[2] * n[2] < 1.0 - 1e-6)
                            continue;
                        double dmax = 0;
                        for (int c = 0; c < 3; ++c) {
                            const float *q = &a.positions[3 * a.indices[h + c]];
                            dmax = std::max(
                                dmax, std::abs((q[0] - p0[0]) * n[0] + (q[1] - p0[1]) * n[1] + (q[2] - p0[2]) * n[2]));
                        }
                        if (dmax <= band && dmax > exact)
                            return true;
                    }
                }
    }
    return false;
}

// `b` offset outward by `rel` of `a`'s bounding-box diagonal: every vertex moved so that each of the
// distinct planes meeting at it moves out by that distance (the least-squares solution of
// n_i . u = d over its faces' unit normals) -- an exact offset at the corners of a convex polyhedral
// cutter, sharp wedges included, where a moved-along-the-average-normal vertex barely moves the
// faces of an acute corner. False when either mesh is degenerate, or when no face of `b` lies near
// but not on a face of `a` (cutter_near_host); the caller then cuts with `b` as it is.
bool grow_cutter(const TessMesh &a, const TessMesh &b, double rel, TessMesh &out) {
    double lo[3] = {INFINITY, INFINITY, INFINITY}, hi[3] = {-INFINITY, -INFINITY, -INFINITY};
    for (size_t i = 0; i + 2 < a.positions.size(); i += 3)
        for (int k = 0; k < 3; ++k) {
            lo[k] = std::min(lo[k], (double) a.positions[i + k]);
            hi[k] = std::max(hi[k], (double) a.positions[i + k]);
        }
    const double diag = std::sqrt((hi[0] - lo[0]) * (hi[0] - lo[0]) + (hi[1] - lo[1]) * (hi[1] - lo[1]) +
                                  (hi[2] - lo[2]) * (hi[2] - lo[2]));
    if (!std::isfinite(diag) || diag <= 0)
        return false;
    const double d = rel * diag;
    // `exact`: a few float ulps of the largest coordinate (both meshes are about the root's local
    // origin, so it stays small far from the world origin)
    double big = 0;
    for (const TessMesh *m : {&a, &b})
        for (float x : m->positions)
            big = std::max(big, (double) std::abs(x));
    if (!cutter_near_host(a, b, 2 * d, 4 * big * std::ldexp(1.0, -23)))
        return false;
    // weld by exact position (a soup repeats its corners per triangle); per vertex, its distinct planes
    using N = std::array<double, 3>;
    std::map<std::array<float, 3>, std::vector<N>> planes;
    auto P = [&](uint32_t i) {
        return std::array<float, 3>{b.positions[3 * i], b.positions[3 * i + 1], b.positions[3 * i + 2]};
    };
    for (size_t t = 0; t + 2 < b.indices.size(); t += 3) {
        const auto p0 = P(b.indices[t]), p1 = P(b.indices[t + 1]), p2 = P(b.indices[t + 2]);
        const double u[3] = {double(p1[0]) - p0[0], double(p1[1]) - p0[1], double(p1[2]) - p0[2]};
        const double v[3] = {double(p2[0]) - p0[0], double(p2[1]) - p0[1], double(p2[2]) - p0[2]};
        N n = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
        const double ln = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (ln <= 0)
            continue;
        for (double &x : n)
            x /= ln;
        for (const auto &p : {p0, p1, p2}) {
            auto &ns = planes[p];
            bool seen = false;
            for (const N &m : ns)
                seen = seen || (m[0] * n[0] + m[1] * n[1] + m[2] * n[2]) > 1.0 - 1e-9;
            if (!seen)
                ns.push_back(n);
        }
    }
    out = b;
    for (size_t i = 0; i + 2 < out.positions.size(); i += 3) {
        const auto it = planes.find({b.positions[i], b.positions[i + 1], b.positions[i + 2]});
        if (it == planes.end() || it->second.empty())
            continue;
        // (sum n n^T + eps I) u = d sum n: exact for three independent planes, the minimum-norm
        // displacement for one or two (a face's interior, an edge's)
        double A[3][3] = {{1e-9, 0, 0}, {0, 1e-9, 0}, {0, 0, 1e-9}}, r[3] = {0, 0, 0};
        for (const N &n : it->second)
            for (int p = 0; p < 3; ++p) {
                r[p] += d * n[p];
                for (int q = 0; q < 3; ++q)
                    A[p][q] += n[p] * n[q];
            }
        const double det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) -
                           A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
                           A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
        if (!(std::abs(det) > 1e-30))
            continue;
        double u[3];
        for (int c = 0; c < 3; ++c) { // Cramer
            double M[3][3];
            for (int p = 0; p < 3; ++p)
                for (int q = 0; q < 3; ++q)
                    M[p][q] = q == c ? r[p] : A[p][q];
            u[c] =
                (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) +
                 M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])) /
                det;
        }
        const double un = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
        if (!std::isfinite(un) || un > 50 * d) // a near-degenerate corner: leave it where it is
            continue;
        for (int k = 0; k < 3; ++k)
            out.positions[i + k] = (float) (b.positions[i + k] + u[k]);
    }
    return true;
}
} // namespace
bool mesh_boolean(int op, const TessMesh &a, const TessMesh &b, TessMesh &out) {
    if (a.indices.empty() || b.indices.empty())
        return false;
    using E = manifold::Manifold::Error;
    // A difference is taken with its cutter grown by a modelling tolerance. The Boolean is exact on
    // the meshes it is given, and a cutter modelled to meet its host's faces -- a snipe whose faces
    // ARE a plate's end and side faces, its apex the plate's corner -- meets them only to a few
    // micrometres once both are tessellated from their own frames. The exact difference then keeps
    // a sliver micrometres thick that still runs out to the corner the cut removes, so the plate's
    // box stays the uncut one (2 to 19 mm off on plates where it happens). Every cutter vertex is
    // pushed out along its vertex normal by 5e-6 of the host's size (4 um on a 0.8 m plate), which
    // moves each face of a convex cutter out by about that much: slivers thinner than it go, as a
    // CAD kernel's tolerance merges them, and a cut that really leaves material leaves all of it
    // but that. Only a cutter with a face near (not on) a host face is grown: a tube's bore, say,
    // is cut as it is (see cutter_near_host).
    TessMesh grown;
    const TessMesh *cut = &b;
    if (op != 1 && op != 2)
        if (grow_cutter(a, b, 5e-6, grown))
            cut = &grown;
    manifold::Manifold ma = to_manifold(a);
    manifold::Manifold mb = to_manifold(*cut);
    if (ma.Status() != E::NoError || mb.Status() != E::NoError)
        return false;

    manifold::OpType ot = op == 1   ? manifold::OpType::Add       // union
                          : op == 2 ? manifold::OpType::Intersect // intersection
                                    : manifold::OpType::Subtract; // 0 = difference
    manifold::Manifold r = ma.Boolean(mb, ot);
    if (r.Status() != E::NoError)
        return false;
    manifold::MeshGL gl = r.GetMeshGL(); // numProp == 3 (positions only)
    if (gl.triVerts.empty())
        return false;
    out.positions = gl.vertProperties;
    out.indices = gl.triVerts;

    // smooth per-vertex normals (Manifold output is indexed with shared vertices)
    out.normals.assign(out.positions.size(), 0.0f);
    for (size_t t = 0; t + 2 < out.indices.size(); t += 3) {
        uint32_t ia = out.indices[t], ib = out.indices[t + 1], ic = out.indices[t + 2];
        const float *A = &out.positions[ia * 3], *B = &out.positions[ib * 3], *C = &out.positions[ic * 3];
        float ux = B[0] - A[0], uy = B[1] - A[1], uz = B[2] - A[2];
        float vx = C[0] - A[0], vy = C[1] - A[1], vz = C[2] - A[2];
        float nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
        for (uint32_t k : {ia, ib, ic}) {
            out.normals[k * 3] += nx;
            out.normals[k * 3 + 1] += ny;
            out.normals[k * 3 + 2] += nz;
        }
    }
    for (size_t v = 0; v + 2 < out.normals.size(); v += 3) {
        float nx = out.normals[v], ny = out.normals[v + 1], nz = out.normals[v + 2];
        float l = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (l > 1e-20f) {
            out.normals[v] = nx / l;
            out.normals[v + 1] = ny / l;
            out.normals[v + 2] = nz / l;
        }
    }
    return true;
}

} // namespace adacpp::ngeom

#else // no Manifold (e.g. wasm): CSG not available on this build

namespace adacpp::ngeom {
bool mesh_boolean(int, const TessMesh &, const TessMesh &, TessMesh &) {
    return false;
}
} // namespace adacpp::ngeom

#endif
