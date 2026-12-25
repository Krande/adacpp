// Weld a triangle mesh into a compact INDEXED mesh: coincident positions collapse to one shared vertex,
// and each vertex's normal becomes the area-weighted average of its incident faces — but split at a
// crease angle so hard edges stay sharp. The input is either a flat-shaded soup (3 independent verts per
// triangle, each carrying that triangle's face normal — emit_tri in ngeom_tessellate.cpp) or already
// indexed (B-rep faces, booleans, triangle meshes): faces are found through the index buffer, corner by
// corner, so a vertex the input shares across a crease is split too.
//
// This is what makes the native GLB match the OCC/ifcopenshell output density: a swept-disk rebar
// drops from 3 verts/tri (soup) to ~0.5 (indexed, smooth-shaded), curved surfaces shade smoothly, and
// box/prism corners keep crisp facets. Applies to any geometry type. Non-triangle (LINES) meshes and
// degenerate input pass through untouched.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "ngeom_math.h" // Vec3

namespace adacpp::ngeom {

// positions/normals: flat xyz (3 per vertex, parallel). indices: flat (3 per triangle). Rewrites all
// three in place to the welded, indexed form. crease_deg: incident faces whose normals differ by more
// than this at a shared position stay as separate vertices (hard edge). Vertices no triangle uses are
// dropped: they have no face to take a normal from.
inline void weld_mesh(std::vector<float> &positions, std::vector<uint32_t> &indices, std::vector<float> &normals,
                      double crease_deg = 40.0) {
    const size_t nt = indices.size() / 3;
    const size_t nv = positions.size() / 3;
    if (nt == 0 || nv == 0)
        return;
    const bool have_normals = normals.size() == positions.size();

    // Relative weld tolerance from the bbox diagonal (unit-independent; coincident soup verts are
    // near-identical so any small grid welds them, but this also tolerates fp noise).
    Vec3 lo{1e300, 1e300, 1e300}, hi{-1e300, -1e300, -1e300};
    for (const uint32_t v : indices) { // not every vertex: one far off that no triangle uses would coarsen it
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

    // Per-triangle face normal + area (area-weights the vertex-normal average).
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

    // Group triangle corners by quantized position. A corner is a place in `indices`, so corner k is of
    // triangle k / 3 whatever vertices the input shares. A dense group id per unique key + a CSR
    // (gstart offsets / corners) layout — one flat uint32 corner array instead of a
    // std::vector-per-key. The old map-of-vectors did one heap allocation PER soup vertex, so a
    // 61k-face solid's 16.9M-vertex soup churned ~2GB of tiny nodes/vectors; CSR holds the same
    // data in ~0.5GB and never allocates per vertex. Bonus: numbering output verts in
    // first-appearance (spatially coherent) order rather than hash order lets meshopt compress the
    // merged GLB markedly better (469826: 130MB -> 83MB).
    //
    // First-appearance dense group id per unique quantized position; gid_of[v] is the group of vertex v.
    // Hashed per vertex, not per corner: an indexed mesh has about 6 corners per vertex. The table is flat
    // (open addressing over the group ids, their keys beside it) and freed before the corners are stored:
    // a map with a node per position cost most of the time here and more memory than the corners.
    using Key = std::array<int64_t, 3>;
    std::vector<uint32_t> gid_of(nv);
    size_t ng = 0;
    {
        constexpr uint32_t EMPTY = UINT32_MAX;
        std::vector<Key> keys;                 // per group
        std::vector<uint32_t> slot(64, EMPTY); // group ids; a power of two, at most half full
        int shift = 64 - 6;
        auto find = [&](const Key &k) -> uint32_t & {
            uint64_t h = 1469598103934665603ull;
            for (int64_t q : k) {
                h ^= (uint64_t) q;
                h *= 1099511628211ull;
            }
            size_t at = (size_t) ((h * 0x9E3779B97F4A7C15ull) >> shift); // the product's top bits are the mixed ones
            while (slot[at] != EMPTY && keys[slot[at]] != k)
                at = (at + 1) & (slot.size() - 1);
            return slot[at];
        };
        for (size_t v = 0; v < nv; ++v) {
            const Key key{qcoord(positions[3 * v]), qcoord(positions[3 * v + 1]), qcoord(positions[3 * v + 2])};
            uint32_t &g = find(key);
            gid_of[v] = g != EMPTY ? g : (g = (uint32_t) keys.size());
            if (gid_of[v] < keys.size())
                continue;
            keys.push_back(key);
            if (2 * keys.size() > slot.size()) {
                slot.assign(2 * slot.size(), EMPTY);
                --shift;
                for (uint32_t i = 0; i < keys.size(); ++i)
                    find(keys[i]) = i;
            }
        }
        ng = keys.size();
    }
    // Counting sort corners into group order: gstart[g] is the start of group g's corner run, in which
    // the corners ascend (the greedy crease clustering below depends on their order).
    const size_t ncorners = 3 * nt;
    std::vector<uint32_t> gstart(ng + 1, 0);
    for (size_t k = 0; k < ncorners; ++k)
        ++gstart[gid_of[indices[k]] + 1];
    for (size_t g = 0; g < ng; ++g)
        gstart[g + 1] += gstart[g];
    std::vector<uint32_t> corners(ncorners);
    {
        std::vector<uint32_t> cur(gstart.begin(), gstart.end() - 1); // per-group write cursor
        for (size_t k = 0; k < ncorners; ++k)
            corners[cur[gid_of[indices[k]]]++] = (uint32_t) k;
    }

    const double crease_cos = std::cos(crease_deg * PI / 180.0);
    std::vector<float> npos, nnrm;
    npos.reserve(3 * ng); // one vertex per position, and more at creases
    if (have_normals)
        nnrm.reserve(3 * ng);
    std::vector<Vec3> cluster_dir; // representative (first face's normal), reused across groups
    std::vector<Vec3> cluster_acc; // area-weighted accumulated normal
    std::vector<int> which;
    std::vector<uint32_t> cluster_vid;
    for (size_t g = 0; g < ng; ++g) {
        const uint32_t cs = gstart[g], nc = gstart[g + 1] - cs;
        if (nc == 0)
            continue; // only vertices no triangle uses
        // Cluster this position's incident-face normals by crease angle (greedy — a vertex's incident
        // faces are locally coherent, so smooth surfaces make one cluster, a 90-degree edge makes two).
        cluster_dir.clear();
        cluster_acc.clear();
        which.assign(nc, 0);
        for (uint32_t ci = 0; ci < nc; ++ci) {
            size_t t = corners[cs + ci] / 3;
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
        const uint32_t p0 = indices[corners[cs]];
        cluster_vid.assign(cluster_dir.size(), 0);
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
        // In place: a corner is in one group, and p0 above was this group's only read of `indices`.
        for (uint32_t ci = 0; ci < nc; ++ci)
            indices[corners[cs + ci]] = cluster_vid[which[ci]];
    }

    positions = std::move(npos);
    if (have_normals)
        normals = std::move(nnrm);
}

} // namespace adacpp::ngeom
