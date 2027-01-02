#pragma once
// Tessellate ONE huge root on several threads by FACE RANGE -- resolve included. The native converters'
// phase A (stream_step_to_glb / stream_ifc_to_glb) used to resolve a huge root on one thread and only
// tessellate its faces in parallel; the serial resolve was a large share of a huge root's time, and it
// is why merely-large roots could not go through phase A without slowing a balanced file down.
//
// Here every thread resolves its own face slices with its own resolver (the readers' face windows:
// Resolver / IfcResolver::set_face_window) and tessellates them unwelded; the slices are appended in
// face order as soon as the next one in order is done (so at most the in-flight slices exist besides
// the joined mesh), and the joined root is welded once -- what the serial path does. Same triangles
// as the serial path, in the same order; per-face ranges are carried with their positions rebased.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include "../geom/neutral/amount_limits.h"
#include "../geom/neutral/ngeom_tessellate.h"
#include "../geom/neutral/ngeom_weld.h"
#include "sliced_loops.h"
#include "worker_pool.h"

namespace adacpp {

// Some faces of a root, and what the reader counted of them.
struct FaceSlice {
    ngeom::NgeomRoot root;
    limits::Corners::Log corners;
    bool over = false; // the root is over a limit that this slice tells, and is left out whole
};

struct HugeRootMesh {
    ngeom::TessMesh mesh;  // welded (when tp.weld), face ranges rebased onto the whole root
    ngeom::NgeomRoot meta; // the root's colour, transforms, names and paths (no faces)
    long too_much = 0;     // the record with which the faces of all slices had too many corners
    bool over = false;     // over a limit, this one or another: no mesh
};

// `slice(t, lo, hi)` resolves faces [lo, hi) of the root on thread `t`'s resolver and returns the
// FaceSlice (each thread uses only its own resolver). `nfaces` is the root's face count as the face
// window counts it. `pick(t, records)` resolves the faces of these records only.
template <class Slice, class Pick>
HugeRootMesh tessellate_root_by_faces(int nthreads, size_t nfaces, const ngeom::TessParams &tp, Slice slice,
                                      Pick pick) {
    HugeRootMesh out;
    nthreads = std::max(1, nthreads);
    // 16 slices per thread: face costs vary a lot across a solid, and smaller slices keep the in-flight
    // part of the root small (a 61k-face solid at 3 threads: peak RSS 1.17 -> 0.94 GB vs 4).
    const size_t nchunks = std::max<size_t>(1, std::min(nfaces, (size_t) nthreads * 16));
    const size_t chunk = (nfaces + nchunks - 1) / nchunks;
    ngeom::TessParams tpu = tp;
    tpu.weld = false;         // once, over the joined root
    tpu.threads = 1;          // the slices are the parallelism
    tpu.whole_solids = false; // see SLICED_FACES

    struct Done {
        ngeom::TessMesh tm;
        SlicedLoops loops;
        size_t nresolved = 0; // faces the slice resolved (face_seq continues across slices)
        limits::Corners::Log corners;
    };
    std::vector<std::optional<Done>> done(nchunks);
    std::mutex mu;
    SlicedLoops loops;
    size_t next_merge = 0, face_base = 0;
    bool have_meta = false;
    std::atomic<size_t> next{0};
    limits::Corners corners; // of all slices, counted in face order
    std::atomic<bool> too_many{false}, over{false};
    ngeom::TessMesh &m = out.mesh;

    auto append_ready = [&]() { // under mu: append every slice that is next in face order
        while (next_merge < nchunks && done[next_merge]) {
            Done &d = *done[next_merge];
            if (corners.too_many(d.corners)) {
                out.too_much = corners.too_much();
                too_many = true;
                m = {};
                return;
            }
            const uint32_t vbase = (uint32_t) (m.positions.size() / 3);
            const uint32_t ibase = (uint32_t) m.indices.size();
            loops.append(std::move(d.loops), vbase, ibase, (uint32_t) face_base);
            m.positions.insert(m.positions.end(), d.tm.positions.begin(), d.tm.positions.end());
            m.normals.insert(m.normals.end(), d.tm.normals.begin(), d.tm.normals.end());
            m.indices.reserve(m.indices.size() + d.tm.indices.size());
            for (uint32_t i : d.tm.indices)
                m.indices.push_back(vbase + i);
            for (auto fr : d.tm.face_ranges) {
                fr.first_index += ibase;
                fr.face_seq += (uint32_t) face_base;
                m.face_ranges.push_back(fr);
            }
            face_base += d.nresolved;
            done[next_merge].reset(); // free the slice now that it is in the joined mesh
            ++next_merge;
        }
    };
    auto worker = [&](int t) {
        for (size_t c = next.fetch_add(1); c < nchunks; c = next.fetch_add(1)) {
            if (too_many)
                return;
            const size_t lo = c * chunk, hi = std::min(nfaces, lo + chunk);
            ngeom::NgeomDoc one;
            FaceSlice faces = slice(t, lo, hi);
            if (faces.over)
                over = true;
            one.roots.push_back(std::move(faces.root));
            Done d;
            d.corners = std::move(faces.corners);
            d.nresolved = one.roots[0].faces.size();
            d.tm = d.loops.mesh_slice(one, tpu);
            std::lock_guard<std::mutex> lk(mu);
            if (too_many)
                return;
            // Meta from a slice that resolved faces: IFC composes the object placement onto a product
            // only when it has geometry.
            if (!have_meta && d.nresolved > 0) {
                out.meta = std::move(one.roots[0]);
                out.meta.faces.clear();
                have_meta = true;
            }
            done[c] = std::move(d);
            append_ready();
        }
    };
    adacpp::run_workers(nthreads, next, worker);
    out.over = over || too_many;
    if (out.over) {
        m = {};
        return out;
    }
    ngeom::count_turned_loops(loops.finish(m, tp, nthreads, pick));
    if (tp.weld && !m.indices.empty())
        ngeom::weld_mesh(m.positions, m.indices, m.normals);
    return out;
}

} // namespace adacpp
