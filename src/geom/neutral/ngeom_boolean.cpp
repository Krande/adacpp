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

// `b` offset outward by `rel` of `a`'s bounding-box diagonal: every vertex moved so that each of the
// distinct planes meeting at it moves out by that distance (the least-squares solution of
// n_i . u = d over its faces' unit normals) -- an exact offset at the corners of a convex polyhedral
// cutter, sharp wedges included, where a moved-along-the-average-normal vertex barely moves the
// faces of an acute corner. False when either mesh is degenerate (the caller then cuts with `b`).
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
    // but that.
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
