#pragma once
// The loops on tori that run the wrong way round (ngeom_shell_sense.h) in a body that is meshed in slices of its faces.
//
// A slice sees a part of a shell only. mesh_slice() meshes a torus if all faces beside it are in the slice too, and
// holds it back otherwise. Of the other faces only the edges are kept that lead out of the slice. finish() puts the
// slices together, decides the rest and meshes it where it belongs. So each face is meshed once, and the result is that
// of the whole body, however it is sliced.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../geom/neutral/ngeom_shell_sense.h"
#include "../geom/neutral/ngeom_tessellate.h"
#include "worker_pool.h"

namespace adacpp {

class SlicedLoops {
public:
    using LoopOf = ngeom::shell_sense::LoopOf;
    using FaceOf = ngeom::shell_sense::FaceOf;
    // A torus and its piece of the mesh: vertices [v0, v1), indices [i0, i1). Nothing yet if it was held back.
    struct Torus {
        uint32_t shell, seq; // seq: as FaceRange::face_seq
        int64_t face;
        uint64_t v0, v1, i0, i1;
        bool held;
    };
    // All plain, so that a slice can go through a file (glb_shard_common.h).
    std::vector<ngeom::shell_sense::Use> uses;
    std::vector<ngeom::shell_sense::Says> says;
    std::vector<Torus> tori;
    std::vector<LoopOf> turned; // in the mesh

    // Mesh the one root of `one`, a slice that was read with a face window.
    ngeom::TessMesh mesh_slice(ngeom::NgeomDoc &one, const ngeom::TessParams &tp) {
        using namespace ngeom;
        NgeomRoot &root = one.roots[0];
        ShellSense sense;
        std::map<FaceOf, size_t> at; // tori
        std::vector<std::pair<FaceOf, size_t>> rest;
        for (const ShellN &s : root.shells) {
            if (s.called != ShellN::Called::Closed || s.records.size() != s.count)
                continue;
            for (size_t k = 0; k < s.count; ++k) {
                const auto &f = root.faces[s.first + k];
                if (!f)
                    continue;
                sense.add(s.number, s.records[k], *f);
                // one that the shell lists twice is taken once
                if (dynamic_cast<const TorusSurface *>(f->surface.get()) &&
                    at.emplace(FaceOf{s.number, s.records[k]}, s.first + k).second)
                    tori.push_back({s.number, (uint32_t) (s.first + k), s.records[k], 0, 0, 0, 0, false});
            }
        }
        if (tori.empty()) {
            sense.only_open();
            uses = std::move(sense.uses);
            return tessellate_doc(one, tp);
        }
        ask(sense, root);
        const ShellSense::Solved solved = sense.solve();
        for (const LoopOf &l : solved.open) // another slice has a say
            root.faces[at.at({l.shell, l.face})] = nullptr;
        for (const LoopOf &l : solved.turned)
            if (auto &f = root.faces[at.at({l.shell, l.face})]) {
                turn_loop(f, l.bound);
                turned.push_back(l);
            }
        sense.only_open();
        uses = std::move(sense.uses);
        says = std::move(sense.says);

        TessParams tpr = tp;
        tpr.capture_face_ranges = true;
        TessMesh m = tessellate_doc(one, tpr);
        std::sort(tori.begin(), tori.end(), [](const Torus &a, const Torus &b) { return a.seq < b.seq; });
        const auto top = [&](const TessMesh::FaceRange &r) {
            const auto from = m.indices.begin() + r.first_index;
            return (uint64_t) *std::max_element(from, from + r.index_count) + 1;
        };
        auto range = m.face_ranges.begin();
        for (Torus &t : tori) {
            range = std::lower_bound(range, m.face_ranges.end(), t.seq,
                                     [](const TessMesh::FaceRange &r, uint32_t seq) { return r.face_seq < seq; });
            t.held = !root.faces[t.seq];
            if (range != m.face_ranges.begin()) {
                const auto &before = *std::prev(range);
                t.i0 = before.first_index + before.index_count;
                t.v0 = top(before);
            }
            t.i1 = t.i0;
            t.v1 = t.v0;
            if (range != m.face_ranges.end() && range->face_seq == t.seq) {
                t.i1 = t.i0 + range->index_count;
                t.v1 = top(*range);
            }
        }
        if (!tp.capture_face_ranges)
            m.face_ranges.clear();
        return m;
    }

    // Add what the next slice left, whose mesh comes after `vertices` and `indices` and whose faces after `faces`.
    void append(SlicedLoops &&o, uint64_t vertices, uint64_t indices, uint32_t faces) {
        uses.insert(uses.end(), o.uses.begin(), o.uses.end());
        says.insert(says.end(), o.says.begin(), o.says.end());
        turned.insert(turned.end(), o.turned.begin(), o.turned.end());
        for (Torus t : o.tori) {
            t.v0 += vertices;
            t.v1 += vertices;
            t.i0 += indices;
            t.i1 += indices;
            t.seq += faces;
            tori.push_back(t);
        }
        o = {};
    }

    // Once all slices are in `m`, which isn't welded yet: decide and mesh what they left open. `read(t, records)` gives
    // the body with only the faces of these records, on thread `t`. Returns what was turned in the whole body.
    template <class Read>
    ngeom::TurnedLoops finish(ngeom::TessMesh &m, const ngeom::TessParams &tp, int nthreads, Read read) {
        using namespace ngeom;
        if (tori.empty())
            return {};
        ShellSense sense;
        sense.uses = std::move(uses);
        sense.says = std::move(says);
        const std::vector<FaceOf> wanted = sense.wanted();
        std::mutex mu;
        each_face(wanted, nthreads, read, [&](const ShellN &s, int64_t record, std::shared_ptr<FaceSurfaceN> &f) {
            ShellSense one;
            one.ask(s.number, s.kind, record, *f);
            const std::lock_guard<std::mutex> lock(mu);
            sense.merge(one);
        });
        const ShellSense::Solved solved = sense.solve();
        std::sort(turned.begin(), turned.end());

        std::map<FaceOf, size_t> again; // to mesh, and which of `tori` it is
        std::vector<FaceOf> faces;
        for (size_t i = 0; i < tori.size(); ++i) {
            const FaceOf of{tori[i].shell, tori[i].face};
            if ((tori[i].held || bounds(turned, of) != bounds(solved.turned, of)) && again.emplace(of, i).second)
                faces.push_back(of);
        }
        if (faces.empty())
            return solved.count;
        std::map<size_t, TessMesh> made; // by place in `tori`, which is the order of the faces
        TessParams tpf = tp;
        tpf.weld = false;
        tpf.threads = 1;
        tpf.whole_solids = false;
        tpf.capture_face_ranges = true;
        std::sort(faces.begin(), faces.end());
        each_face(faces, nthreads, read, [&](const ShellN &s, int64_t record, std::shared_ptr<FaceSurfaceN> &f) {
            const FaceOf of{s.number, record};
            for (const uint32_t b : bounds(solved.turned, of))
                turn_loop(f, b);
            NgeomDoc one;
            one.roots.emplace_back();
            one.roots[0].faces.push_back(f);
            TessMesh piece = tessellate_doc(one, tpf);
            const std::lock_guard<std::mutex> lock(mu);
            made.emplace(again.at(of), std::move(piece));
        });
        put_in(m, made, tp.capture_face_ranges);
        return solved.count;
    }

private:
    static void ask(ngeom::ShellSense &sense, const ngeom::NgeomRoot &root) {
        const std::vector<FaceOf> wanted = sense.wanted();
        for (const ngeom::ShellN &s : root.shells)
            for (size_t k = 0; k < s.records.size(); ++k)
                if (std::binary_search(wanted.begin(), wanted.end(), FaceOf{s.number, s.records[k]}))
                    sense.ask(s.number, s.kind, s.records[k], *root.faces[s.first + k]);
    }
    static std::vector<uint32_t> bounds(const std::vector<LoopOf> &sorted, const FaceOf &of) {
        std::vector<uint32_t> out;
        for (auto at = std::lower_bound(sorted.begin(), sorted.end(), LoopOf{of.first, of.second, 0});
             at != sorted.end() && at->shell == of.first && at->face == of.second; ++at)
            out.push_back(at->bound);
        return out;
    }
    // `f` for each of the faces `of` (sorted), read in a few parts: each goes through the whole list of the shell.
    template <class Read, class F> static void each_face(const std::vector<FaceOf> &of, int nthreads, Read &read, F f) {
        if (of.empty())
            return;
        nthreads = std::max(1, nthreads);
        const size_t part = std::max<size_t>(256, of.size() / (16 * (size_t) nthreads) + 1);
        const size_t nparts = (of.size() + part - 1) / part;
        std::atomic<size_t> next{0};
        const auto worker = [&](int t) {
            for (size_t c = next.fetch_add(1); c < nparts; c = next.fetch_add(1)) {
                const std::set<FaceOf> here(of.begin() + c * part, of.begin() + std::min(of.size(), (c + 1) * part));
                std::unordered_set<int64_t> records;
                for (const FaceOf &o : here)
                    records.insert(o.second);
                ngeom::NgeomRoot root = read(t, records);
                for (const ngeom::ShellN &s : root.shells)
                    for (size_t k = 0; k < s.records.size(); ++k)
                        if (here.count({s.number, s.records[k]}))
                            f(s, s.records[k], root.faces[s.first + k]);
            }
        };
        adacpp::run_workers((int) std::min<size_t>((size_t) nthreads, nparts), next, worker);
    }
    // Put the meshes of `tori` where the faces belong, in the place of what is there of them.
    void put_in(ngeom::TessMesh &m, const std::map<size_t, ngeom::TessMesh> &made, bool ranges) const {
        using namespace ngeom;
        TessMesh out;
        out.mesh_type = m.mesh_type;
        size_t more_v = 0, more_i = 0;
        for (const auto &[i, piece] : made) {
            more_v += piece.positions.size();
            more_i += piece.indices.size();
        }
        out.positions.reserve(m.positions.size() + more_v);
        out.normals.reserve(m.normals.size() + more_v);
        out.indices.reserve(m.indices.size() + more_i);
        uint64_t v = 0, i = 0;
        auto range = m.face_ranges.begin();
        const auto copy = [&](uint64_t v1, uint64_t i1, uint32_t before_seq) {
            const uint32_t to = (uint32_t) (out.positions.size() / 3), from = (uint32_t) v;
            const int64_t moved = (int64_t) out.indices.size() - (int64_t) i;
            out.positions.insert(out.positions.end(), m.positions.begin() + 3 * v, m.positions.begin() + 3 * v1);
            out.normals.insert(out.normals.end(), m.normals.begin() + 3 * v, m.normals.begin() + 3 * v1);
            for (; i < i1; ++i)
                out.indices.push_back(m.indices[i] - from + to);
            for (; range != m.face_ranges.end() && range->face_seq < before_seq; ++range) {
                out.face_ranges.push_back(*range);
                out.face_ranges.back().first_index = (uint32_t) (range->first_index + moved);
            }
            v = v1;
        };
        for (const auto &[k, piece] : made) {
            const Torus &t = tori[k];
            copy(t.v0, t.i0, t.seq);
            const uint32_t to = (uint32_t) (out.positions.size() / 3), first = (uint32_t) out.indices.size();
            out.positions.insert(out.positions.end(), piece.positions.begin(), piece.positions.end());
            out.normals.insert(out.normals.end(), piece.normals.begin(), piece.normals.end());
            for (const uint32_t n : piece.indices)
                out.indices.push_back(n + to);
            for (; range != m.face_ranges.end() && range->face_seq == t.seq; ++range) {}
            for (auto r : piece.face_ranges) {
                if (!ranges)
                    break;
                r.first_index += first;
                r.face_seq = t.seq;
                out.face_ranges.push_back(r);
            }
            v = t.v1;
            i = t.i1;
        }
        copy(m.positions.size() / 3, m.indices.size(), (uint32_t) -1);
        m = std::move(out);
    }
};

} // namespace adacpp
