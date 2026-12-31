// Native pure-C++ IFC -> GLB (no ifcopenshell, no OCC). IfcResolver resolves each product to an
// NgeomRoot (geometry + presentation colour + spatial-structure path + length unit), libtess2
// tessellates it, and the SHARED GLB spill writer (ngeom_glb.h — the same one stream_step_to_glb
// uses) bakes it to metres. So the viewer gets geometry + per-mesh colour + the spatial tree +
// names/guids — a viewer-equivalent GLB (IFC property sets never live in the GLB; they are fetched
// on selection from the source model).
//
// Mirrors stream_step_to_glb but drives IfcResolver (proxy_roots / resolve_product / unit_scale)
// instead of the STEP Resolver. Parallel: a master resolver builds the shared read-only metadata
// (colour + spatial maps) once, LPT-orders products by product_cost, and per-thread worker resolvers
// (copy_metadata_from) tessellate into per-thread lanes — same phase-A huge-prefix + dynamic phase-B
// pool as the STEP core. Curve-only bodies (alignment axes -> GL_LINES) are skipped (GlbSolid is
// triangles-only).
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <deque>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_set>
#include <vector>

#include "effective_concurrency.h"
#include "mem_trim.h"
#include "mem_tune.h"

#include "../geom/neutral/ada_ext_schema.h"
#include "../geom/neutral/ngeom_glb.h"
#include "../geom/neutral/ngeom_profile.h"
#include "../geom/neutral/ngeom_tessellate.h"
#include "face_colours.h"
#include "glb_shard_common.h"
#include "huge_root_tess.h"
#include "ifc_reader.h"
#include "step_reader.h" // StreamIndex
#include "scope_guards.h"
#include "worker_pool.h"

namespace adacpp {

// What became of one product: its triangles went into the GLB, it tessellated to nothing (a body
// that should have been drawn and was not -- a failed boolean, an unbuildable profile), or it is a
// curve-only body (an alignment axis), which a triangles-only GLB leaves out by design.
enum class IfcBake { Written, Empty, CurveOnly };

// Every product stream_ifc_to_glb did NOT write, or not wholly, so no caller has to infer drops from a
// count. `reason` is what its representation states and the reader could not read (empty when it was
// read whole, and tessellated to nothing).
using IfcDroppedProduct = ifc_read::DroppedProduct;
struct IfcGlbReport {
    long total = 0;                         // products attempted (after the include_guids filter)
    long written = 0;                       // products with triangles in the GLB
    long curve_only = 0;                    // curve-only bodies, left out by design
    std::vector<IfcDroppedProduct> dropped; // tessellated to nothing: never silent
    // Products counted in `written` that lost a part of their body. There is no other way to convert one
    // product here (the browser module has none at all), so what could be read is in the GLB.
    std::vector<IfcDroppedProduct> incomplete;
    // What else the source has and the GLB hasn't, by entity type and reason.
    std::map<std::string, long> not_kept;

    // (id, guid, name, type, reason) of each incomplete product.
    std::vector<std::tuple<long, std::string, std::string, std::string, std::string>> incomplete_rows() const {
        std::vector<std::tuple<long, std::string, std::string, std::string, std::string>> rows;
        rows.reserve(incomplete.size());
        for (const IfcDroppedProduct &p : incomplete)
            rows.emplace_back(p.id, p.guid, p.name, p.type, p.reason);
        return rows;
    }
};
// The report of the last stream_ifc_to_glb in this process (copied out under a lock).
inline IfcGlbReport &ifc_glb_report_slot(std::mutex *&mu) {
    static std::mutex m;
    static IfcGlbReport r;
    mu = &m;
    return r;
}
inline IfcGlbReport last_ifc_glb_report() {
    std::mutex *mu = nullptr;
    IfcGlbReport &r = ifc_glb_report_slot(mu);
    std::lock_guard<std::mutex> lk(*mu);
    return r;
}
inline void set_last_ifc_glb_report(IfcGlbReport rep) {
    std::mutex *mu = nullptr;
    IfcGlbReport &r = ifc_glb_report_slot(mu);
    std::lock_guard<std::mutex> lk(*mu);
    r = std::move(rep);
}

// Bake one tessellated product to metres and add it to `lane`. Returns true when it added triangles.
// `rr` carries the product's colour, transforms and names (its faces are not read).
inline IfcBake ifc_bake_mesh_status(const ngeom::NgeomRoot &rr, ngeom::TessMesh &&tm, double usc,
                                    adacpp::glb::GlbSpillWriter &lane, bool face_regions = false);
inline bool ifc_bake_mesh(const ngeom::NgeomRoot &rr, ngeom::TessMesh &&tm, double usc,
                          adacpp::glb::GlbSpillWriter &lane) {
    return ifc_bake_mesh_status(rr, std::move(tm), usc, lane) == IfcBake::Written;
}
inline IfcBake ifc_bake_mesh_status(const ngeom::NgeomRoot &rr, ngeom::TessMesh &&tm, double usc,
                                    adacpp::glb::GlbSpillWriter &lane, bool face_regions) {
    using namespace adacpp::ngeom;
    if (tm.mesh_type == MeshType::LINES)
        return IfcBake::CurveOnly; // curve-only body (alignment axis); GlbSolid is triangles-only
    if (tm.indices.empty())
        return IfcBake::Empty;
    adacpp::glb::GlbSolid gs;
    gs.positions = std::move(tm.positions);
    gs.indices = std::move(tm.indices);
    // Carry per-face clickable regions (relative to this product's index buffer) when captured --
    // mirrors stream_step_to_glb. Capturing them in TessParams is not enough: the writer reads them
    // off GlbSolid, so without this the flag would cost the serial face path and emit nothing.
    take_face_ranges(gs, tm);
    gs.color = {rr.cr, rr.cg, rr.cb, rr.ca}; // grey default when !has_color
    gs.transforms = rr.transforms;
    gs.id = rr.id;
    if (!rr.instance_paths.empty() && !rr.instance_paths[0].empty())
        gs.product_name = rr.instance_paths[0].back().second;
    gs.instance_paths = rr.instance_paths;
    if (usc != 1.0) {
        const float s = (float) usc;
        for (float &p : gs.positions)
            p *= s;
        for (auto &M : gs.transforms) {
            M[12] *= s;
            M[13] *= s;
            M[14] *= s;
        }
    }
    add_by_face_colour(lane, gs, face_regions);
    return IfcBake::Written;
}

// Resolve one product, tessellate it, bake it to metres and add it to `lane`. Returns true when the
// product produced triangles. The per-product body of stream_ifc_to_glb, shared with the sharded
// browser path (ifc_glb_shard.h) so both write the same solids. What the product lost is in r.loss().
inline IfcBake ifc_bake_product_status(adacpp::ifc_read::IfcResolver &r, long pid, const ngeom::TessParams &tpp,
                                       double usc, adacpp::glb::GlbSpillWriter &lane,
                                       adacpp::prof::StepProfiler *prof = nullptr) {
    using namespace adacpp::ngeom;
    NgeomRoot root = r.resolve_product_partial(pid);
    const bool coloured = r.face_colours() != adacpp::ifc_read::FaceColours::None;
    if (coloured && root.boolean)
        r.colour_maps().lose("cut-solid"); // the mesh of a cut doesn't tell which face a triangle is of
    r.clear_cache();                       // bounded memory: statement/surface caches don't grow across products
    const size_t nfaces = root.faces.size();
    NgeomDoc one;
    one.roots.push_back(std::move(root));
    const bool timed = prof && prof->timing();
    std::chrono::steady_clock::time_point t0;
    if (timed)
        t0 = std::chrono::steady_clock::now();
    TessParams with_ranges = tpp;
    with_ranges.capture_face_ranges |= coloured;
    TessMesh tm = tessellate_doc(one, with_ranges);
    if (timed)
        prof->solid_timed(pid, 0, nfaces, tm.indices.size() / 3,
                          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    if (prof)
        prof->solid(tm.indices.size() / 3);
    return ifc_bake_mesh_status(one.roots[0], std::move(tm), usc, lane, tpp.capture_face_ranges);
}
inline bool ifc_bake_product(adacpp::ifc_read::IfcResolver &r, long pid, const ngeom::TessParams &tpp, double usc,
                             adacpp::glb::GlbSpillWriter &lane, adacpp::prof::StepProfiler *prof = nullptr) {
    return ifc_bake_product_status(r, pid, tpp, usc, lane, prof) == IfcBake::Written;
}

// `pipeline` / `face_regions` / `pin_boundary` mean exactly what they do on stream_step_to_glb, and
// for the same reason: both converters feed the SAME neutral tessellator (TessParams) and the SAME
// GLB writer (ngeom_glb.h). Neither is a STEP feature — the track vocabulary and per-face region
// capture live in the ngeom layer, so the only thing that ever made them STEP-only was this
// function not forwarding them.
//
// `include_guids` streams a SUBSET of the file: only products whose IFC GlobalId is in the set.
// Empty (the default) means every product, so every existing caller is unchanged. The point is to
// build one branch of a published spatial tree without first slicing a subset file — slicing
// duplicates the bytes per build and is slower. Contract, and it is deliberately not a filter that
// shrugs:
//   * a requested GlobalId that IS a geometry-bearing product is streamed;
//   * a requested GlobalId that is absent, or present but carries no body (an IfcSpace, a
//     curve-only alignment axis, a grouping node), matches nothing — that is legal, because a
//     spatial branch names containers as well as parts, so it is REPORTED on stderr, not fatal;
//   * a filter that matches NOTHING returns -1. A caller that asked for a subset and got an empty
//     GLB has a spine that disagrees with the file, and a zero-product GLB written as if all were
//     well is exactly the silent widen-on-failure this filter exists to prevent.
inline long stream_ifc_to_glb(const std::string &in_path, const std::string &out_path, double deflection,
                              double angular_deg, bool meshopt, const std::string &spill_dir = "",
                              double model_scale = 0.0, int num_threads = 0, const std::string &pipeline = "",
                              bool face_regions = false, bool pin_boundary = true,
                              const std::vector<std::string> &include_guids = {}) {
    using namespace adacpp::ngeom;
    set_last_ifc_glb_report({}); // a failed run must not leave the previous run's report behind
    adacpp::tune_malloc_for_streaming();
    adacpp::ngeom::reset_tess_face_stats();               // count dropped faces (audit health flag)
    adacpp::prof::StepProfiler prof("stream_ifc_to_glb"); // ADACPP_STEP_PROFILE, same report as STEP's
    adacpp::step::StreamIndex idx = adacpp::step::StreamIndex::from_file(in_path);
    if (!idx.ok())
        return -1;
    prof.phase("scan_index");
    // Master resolver: build the expensive read-only metadata once (workers share it, never rebuild).
    adacpp::ifc_read::IfcResolver master(idx);
    master.build_metadata();
    prof.phase("metadata");
    std::vector<long> roots = master.proxy_roots();
    prof.phase("proxy_roots");
    // Subset filter (see the contract above). Done here, before LPT ordering and before any worker
    // exists, so the whole pipeline downstream — cost model, huge-prefix detection, lane count —
    // sizes itself to the subset rather than to the file.
    if (!include_guids.empty()) {
        const std::unordered_set<std::string> want(include_guids.begin(), include_guids.end());
        std::unordered_set<std::string> hit;
        std::vector<long> kept;
        kept.reserve(roots.size() < want.size() ? roots.size() : want.size());
        for (long pid : roots) {
            std::string g = master.product_guid(pid);
            if (!g.empty() && want.count(g)) {
                hit.insert(std::move(g));
                kept.push_back(pid);
            }
        }
        if (hit.size() != want.size()) {
            // Name them: on a spine/file mismatch the useful question is always *which* one.
            std::string missing;
            size_t shown = 0;
            for (const std::string &g : want)
                if (!hit.count(g) && shown < 8) {
                    missing += (shown++ ? ", " : "");
                    missing += g;
                }
            std::fprintf(stderr, "[IFC-SUBSET] %zu of %zu requested GlobalIds matched no body: %s%s\n",
                         want.size() - hit.size(), want.size(), missing.c_str(),
                         (want.size() - hit.size()) > 8 ? ", ..." : "");
        }
        if (kept.empty())
            return -1; // asked for a subset, matched nothing — never write an empty GLB as success
        roots.swap(kept);
    }
    const double usc = master.unit_scale(); // metres per file length-unit -> bake to metres

    // Unknown track => -1, never a silent fallback: a caller asking for a track that doesn't exist
    // wants to know, not to get different geometry than it asked for (same contract as STEP's).
    auto track = parse_track(pipeline);
    if (!track)
        return -1;
    TessParams tp;
    tp.track = *track;
    tp.libtess2.pin_boundary = pin_boundary;
    tp.capture_face_ranges = face_regions; // opt-in per-face clickable regions -> scenes[0].extras
    tp.deflection = deflection;
    tp.max_angle = angular_deg * PI / 180.0;
    tp.threads = 1;
    tp.model_scale = model_scale;

    int nthreads = num_threads > 0 ? num_threads : (int) adacpp::effective_concurrency();

    // LPT order (heaviest products first) + huge-prefix detection, mirroring stream_step_to_glb: a
    // product bigger than a thread's fair share of the whole file is resolved serially with the
    // face-level pool so it can't pin one worker (and its resolve+tess memory doesn't stack with the
    // other lanes').
    size_t n_huge = 0;
    if (nthreads > 1 && roots.size() > 1) {
        constexpr size_t HUGE_FACES = 2048;
        std::vector<std::pair<size_t, long>> cost;
        cost.reserve(roots.size());
        size_t total = 0;
        for (long pid : roots) {
            size_t c = master.product_cost(pid);
            total += c;
            cost.emplace_back(c, pid);
        }
        master.clear_cache();
        std::sort(cost.begin(), cost.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
        for (size_t i = 0; i < cost.size(); ++i)
            roots[i] = cost[i].second;
        const size_t fair_share = total / (size_t) nthreads;
        // HEAVY products go through phase A too, one at a time: an IFC product of ~10k+ faces holds about
        // 1 GB while it resolves and tessellates, so three of them concurrently in the pool took a 1 GB
        // IFC to 3.0 GB at 3 threads -- more than a memory-capped worker has; serialised (each still on
        // every thread, resolve included) it peaks at 1.06 GB in the same time. STEP solids are leaner
        // (the same model as STEP: 1.4 GB) and its pool keeps them concurrent.
        while (n_huge < cost.size() && cost[n_huge].first >= HUGE_FACES &&
               (cost[n_huge].first >= fair_share || cost[n_huge].first >= shard::IFC_HEAVY_FACES))
            ++n_huge;
        prof.phase("lpt_order");
    }

    // Spill dir: private mkdtemp (auto-removed) unless the caller supplied one.
    std::string spill;
    bool remove_after = false;
    std::string tmpl = adacpp::temp_template("adacpp_ifcglb");
    if (spill_dir.empty()) {
        if (char *dir = ::mkdtemp(tmpl.data())) {
            spill = dir;
            remove_after = true;
        }
    } else {
        std::error_code ec;
        std::filesystem::create_directories(spill_dir, ec);
        if (std::filesystem::is_directory(spill_dir, ec))
            spill = spill_dir;
    }
    if (spill.empty())
        return -1;

    std::atomic<long> nwritten{0};
    std::atomic<long> ncurve{0};
    std::mutex drop_mu;
    // Products that tessellated to nothing, and those short of a part, each with the reason (reported
    // below, never silent). Curves are left out of a GLB by design, so a lost one is no loss here; a solid
    // lost beside a curve is.
    std::vector<std::pair<long, std::string>> dropped, incomplete;
    std::vector<std::pair<long, std::string>> misfits; // complete, but not quite as stated (IfcResolver::misfit)
    auto account = [&](IfcBake st, long pid, const adacpp::ifc_read::ProductLoss &loss) {
        if (st == IfcBake::Written)
            nwritten.fetch_add(1, std::memory_order_relaxed);
        else if (st == IfcBake::CurveOnly && !loss.body)
            ncurve.fetch_add(1, std::memory_order_relaxed);
        if (st == IfcBake::Empty || loss.body) {
            std::lock_guard<std::mutex> lk(drop_mu);
            (st == IfcBake::Written ? incomplete : dropped).emplace_back(pid, loss.text());
        }
    };
    std::map<long, const char *> colour_faults = master.colour_maps().faults();
    auto lose_colours = [&](adacpp::ifc_read::IfcResolver &r) {
        std::lock_guard<std::mutex> lk(drop_mu);
        colour_faults.insert(r.colour_maps().faults().begin(), r.colour_maps().faults().end());
    };
    const TempDirGuard spill_guard(spill, remove_after); // when a worker's error leaves here
    bool ok = false;
    { // lanes scoped so their temp files are gone before the (maybe) rmdir
        std::deque<adacpp::glb::GlbSpillWriter> lanes;
        for (int t = 0; t < nthreads; ++t)
            lanes.emplace_back(spill, t);
        std::atomic<size_t> next{n_huge};

        // Resolve one product with the caller's resolver, tessellate (tpp.threads>1 => face pool),
        // bake to metres + spill. Shared by the huge-prefix phase and the worker pool.
        auto process = [&](adacpp::ifc_read::IfcResolver &r, adacpp::glb::GlbSpillWriter &lane, size_t i,
                           const TessParams &tpp) {
            const IfcBake st = ifc_bake_product_status(r, roots[i], tpp, usc, lane, &prof);
            account(st, roots[i], r.loss());
            if (r.misfit() && st == IfcBake::Written) {
                std::lock_guard<std::mutex> lk(drop_mu);
                misfits.emplace_back(roots[i], r.misfit());
            }
        };

        // Phase A — the huge prefix, one product at a time with every thread on its faces.
        if (n_huge > 0) {
            TessParams tph = tp;
            tph.threads = nthreads;
            adacpp::ifc_read::IfcResolver r0(idx);
            r0.copy_metadata_from(master);
            // Phase A resolves each huge product single-threaded (only tessellate_doc's face pool is
            // parallel), so bound cache_ mid-shell — without it a single 61k-face IFC product piles
            // parsed statements to ~GB during its one resolve, same failure the STEP glb/mesh paths hit.
            r0.enable_cache_bounding();
            // A splittable product (a pure face-set body: IfcResolver::splittable_faces) is resolved AND
            // tessellated by face slices on every thread, each with its own resolver
            // (tessellate_root_by_faces); the rest keep the one-resolver path above.
            std::vector<std::unique_ptr<adacpp::ifc_read::IfcResolver>> rs;
            for (size_t i = 0; i < n_huge; ++i) {
                const size_t nf = r0.splittable_faces(roots[i]);
                if (nf < SLICED_FACES) {
                    process(r0, lanes[0], i, tph);
                    continue;
                }
                if (rs.empty())
                    for (int t = 0; t < nthreads; ++t) {
                        rs.push_back(std::make_unique<adacpp::ifc_read::IfcResolver>(idx));
                        rs.back()->copy_metadata_from(master);
                    }
                adacpp::ifc_read::ProductLoss loss; // of all the slices
                TessParams tps = tp;
                tps.capture_face_ranges |= !master.colour_maps().empty(); // alike in every slice
                HugeRootMesh hm = tessellate_root_by_faces(nthreads, nf, tps, [&](int t, size_t lo, size_t hi) {
                    adacpp::ifc_read::IfcResolver &rt = *rs[(size_t) t];
                    rt.set_face_window(lo, hi);
                    NgeomRoot slice = rt.resolve_product_partial(roots[i]);
                    rt.clear_face_window();
                    rt.clear_cache();
                    if (!rt.loss().empty()) {
                        std::lock_guard<std::mutex> lk(drop_mu);
                        loss.merge(rt.loss());
                    }
                    return slice;
                });
                prof.solid(hm.mesh.indices.size() / 3);
                account(ifc_bake_mesh_status(hm.meta, std::move(hm.mesh), usc, lanes[0], face_regions), roots[i], loss);
            }
            lose_colours(r0);
            for (const auto &rt : rs)
                lose_colours(*rt);
            adacpp::mem_trim();
        }
        // Phase B — each worker pulls remaining products off the shared counter, resolving with its OWN
        // caches + a copy of the shared metadata, into its lane.
        auto worker = [&](int t) {
            adacpp::ifc_read::IfcResolver r(idx);
            r.copy_metadata_from(master);
            adacpp::glb::GlbSpillWriter &lane = lanes[t];
            int local = 0;
            for (;;) {
                size_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= roots.size())
                    break;
                process(r, lane, i, tp);
                if (++local % 128 == 0)
                    adacpp::mem_trim();
            }
            lose_colours(r);
        };
        adacpp::run_workers(nthreads, next, worker);
        prof.phase("stream(resolve+tess+spill)");

        std::vector<adacpp::glb::GlbSpillWriter *> lane_ptrs;
        for (adacpp::glb::GlbSpillWriter &l : lanes)
            lane_ptrs.push_back(&l);
        const std::string ada_ext = adacpp::ada_ext::AdaDesignAndAnalysisExtension{}.to_json();
        ok = adacpp::glb::write_glb_merged(out_path, lane_ptrs, ada_ext, meshopt);
        prof.phase(meshopt ? "write_glb_merged(meshopt)" : "write_glb_merged");
    }
    if (remove_after)
        ::rmdir(spill.c_str());
    if (adacpp::ngeom::tess_dropped_faces() || adacpp::ngeom::tess_suspect_faces())
        std::fprintf(stderr, "[GEOMHEALTH-JSON] %s\n", adacpp::ngeom::tess_geomhealth_json().c_str());
    // A product with a body that drew nothing is a converter failure, not a filter: name every one
    // (stderr for logs, last_ifc_glb_report() for callers that must not infer drops from a count).
    IfcGlbReport rep;
    rep.total = (long) roots.size();
    rep.written = nwritten.load();
    rep.curve_only = ncurve.load();
    auto name_products = [&](std::vector<std::pair<long, std::string>> &from, std::vector<IfcDroppedProduct> &to,
                             const char *what) {
        std::sort(from.begin(), from.end());
        for (auto &[pid, reason] : from)
            to.push_back(
                {pid, master.product_guid(pid), master.product_name(pid), master.product_type(pid), std::move(reason)});
        if (!to.empty())
            std::fprintf(stderr, "[IFC-DROPPED] %zu of %ld products %s: %s\n", to.size(), rep.total, what,
                         adacpp::ifc_read::dropped_text(to, to.size()).c_str());
    };
    name_products(dropped, rep.dropped, "tessellated to nothing and are NOT in the GLB");
    if (!misfits.empty()) {
        std::vector<IfcDroppedProduct> named;
        named.reserve(misfits.size());
        std::sort(misfits.begin(), misfits.end());
        for (const auto &[pid, reason] : misfits)
            named.push_back(
                {pid, master.product_guid(pid), master.product_name(pid), master.product_type(pid), reason});
        adacpp::ifc_read::report_misfits(named, named.size(), rep.total);
    }
    name_products(incomplete, rep.incomplete, "are in the GLB WITHOUT a part of their body");
    rep.not_kept = adacpp::ifc_read::count_colour_faults(colour_faults);
    adacpp::ifc_read::report_colour_faults(colour_faults, "the GLB");
    set_last_ifc_glb_report(std::move(rep));
    return ok ? nwritten.load() : -1;
}

} // namespace adacpp
