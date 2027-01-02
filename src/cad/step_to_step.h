// The STEP -> STEP (AP242) file writer: every solid is read, written into a worker's own part of the file, and the
// parts are joined. Like brep_file_convert.h, no nanobind, OCC or ifcopenshell.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../cadit/step/step_reader.h"
#include "../geom/neutral/ngeom_profile.h"
#include "brep_file_convert.h"
#include "effective_concurrency.h"
#include "mem_trim.h"
#include "mem_tune.h"
#include "posix_compat.h"
#include "scope_guards.h"
#include "step_left_out.h"
#include "worker_pool.h"

namespace adacpp::brep_convert {

// Append `src` to `out`, adding `offset` to every entity id (#N defs + refs) WHOSE id > `keep_below`
// — so references to the shared header block (#1..#keep_below, e.g. #4/#6/#11/#12) are left intact
// while the solid's local ids are shifted to its reserved global block. Skips '#' inside
// single-quoted SPF strings so a '#' in a name/GUID isn't mangled ('' is an escaped quote).
inline void renumber_into(std::string &out, const std::string &src, long offset, long keep_below) {
    out.reserve(out.size() + src.size() + src.size() / 8);
    bool in_str = false;
    size_t i = 0, nsz = src.size();
    while (i < nsz) {
        char ch = src[i];
        if (in_str) {
            out += ch;
            if (ch == '\'') {
                if (i + 1 < nsz && src[i + 1] == '\'') {
                    out += '\'';
                    i += 2;
                    continue;
                }
                in_str = false;
            }
            ++i;
            continue;
        }
        if (ch == '\'') {
            in_str = true;
            out += ch;
            ++i;
            continue;
        }
        if (ch == '#' && i + 1 < nsz && src[i + 1] >= '0' && src[i + 1] <= '9') {
            size_t j = i + 1;
            long v = 0;
            while (j < nsz && src[j] >= '0' && src[j] <= '9')
                v = v * 10 + (src[j++] - '0');
            out += '#';
            out += std::to_string(v > keep_below ? v + offset : v);
            i = j;
            continue;
        }
        out += ch;
        ++i;
    }
}

struct StepToStepStats : adacpp::ifc_emit::FileStats, StepFormCounts {
    // What the source has and the file hasn't, by entity type: the number of its records. No solids: each one that is
    // left out is in solids_in and has a reason in drop_reasons, "not-read:<type>" for a type that isn't read.
    std::map<std::string, long> not_kept;
};

// The product structure of a written file: what the workers wrote for each product, and the records above it.
class StepStructureWriter {
public:
    struct Item { // a piece of geometry of a product
        int node;
        long solid;         // in the source
        long id;            // in the file
        const char *rep_kw; // the representation it can be in: STEP_BREP_REP, ...
    };
    struct Styled { // an item or a face with a colour
        long source, id;
        std::array<float, 4> rgba;
    };

    StepStructureWriter(adacpp::step::Resolver &source, const adacpp::step::ProductStructure &structure)
        : source_(source), structure_(structure) {}

    // Every product that has a solid somewhere below it, once, and every link between two of them, once, with the
    // placement that it has in the source. `flush` is called now and then.
    template <class Flush>
    void emit_products(adacpp::step_emit::StepBrepEmitter &em, std::string &buf, std::vector<Item> &items,
                       Flush &&flush) {
        const auto &nodes = structure_.nodes;
        const auto &links = structure_.links;
        std::sort(items.begin(), items.end(), [](const Item &a, const Item &b) {
            return std::tie(a.node, a.solid, a.id) < std::tie(b.node, b.solid, b.id);
        });
        std::vector<std::vector<size_t>> above(nodes.size()), below(nodes.size());
        for (size_t l = 0; l < links.size(); ++l)
            above[links[l].child].push_back(l);
        std::vector<char> wanted(nodes.size(), 0);
        std::vector<int> next;
        auto want = [&](int n) {
            if (!wanted[n]) {
                wanted[n] = 1;
                next.push_back(n);
            }
        };
        for (const Item &i : items)
            want(i.node);
        while (!next.empty()) {
            const int n = next.back();
            next.pop_back();
            for (const size_t l : above[n]) {
                want(links[l].parent);
                below[links[l].parent].push_back(l);
            }
        }
        std::vector<long> rep(nodes.size(), 0), pd(nodes.size(), 0), axis(links.size(), IDENTITY_AXIS);
        std::set<long> products;
        auto item = items.begin();
        for (int n = 0; n < static_cast<int>(nodes.size()); ++n) {
            if (!wanted[n])
                continue;
            std::string refs = "(#" + std::to_string(IDENTITY_AXIS);
            const char *rep_kw = item != items.end() && item->node == n ? item->rep_kw : STEP_SHAPE_REP;
            for (; item != items.end() && item->node == n; ++item) {
                refs += ",#" + std::to_string(item->id);
                if (item->rep_kw != rep_kw)
                    rep_kw = STEP_SHAPE_REP;
            }
            std::sort(below[n].begin(), below[n].end());
            for (const size_t l : below[n]) {
                const adacpp::step::Mat4 M = source_.link_placement(structure_, links[l]);
                if (adacpp::step::mat4::is_identity(M))
                    continue;
                axis[l] = emit_step_axis(em, buf, M);
                refs += ",#" + std::to_string(axis[l]);
            }
            std::array<std::string, 3> text; // id, name, description
            if (const long product = source_.product_of(nodes[n].pd)) {
                products.insert(product);
                text = source_.leading_texts<3>(product);
            } else {
                text[1] = nodes[n].rep ? source_.leading_texts<1>(nodes[n].rep)[0] : "";
                if (text[1].empty())
                    text[1] = "asm_" + std::to_string(nodes[n].rep ? nodes[n].rep : nodes[n].pd);
                text[0] = text[1];
            }
            for (std::string &t : text)
                t = spf::text(t);
            rep[n] = em.emit_entity(buf, std::string(rep_kw) + "('" + text[1] + "'," + refs + "),#9)");
            pd[n] = emit_step_product(em, buf, rep[n], text[0], text[1], text[2]);
            tidy(n);
            flush();
        }
        products_ = static_cast<long>(products.size());
        for (size_t l = 0; l < links.size(); ++l) {
            const auto &link = links[l];
            if (!wanted[link.child])
                continue;
            StepLinkText text;
            if (link.nauo) {
                occurrences_ += !link.again;
                std::array<std::string, 3> t = source_.leading_texts<3>(link.nauo);
                text = {spf::text(t[0]), spf::text(t[1]), spf::text(t[2]), spf::text(source_.designator_of(link.nauo))};
            }
            emit_step_link(em, buf, text, pd[link.parent], rep[link.parent], pd[link.child], rep[link.child],
                           IDENTITY_AXIS, axis[l]);
            tidy(l);
            flush();
        }
        source_.clear_geom_cache();
    }

    // Every colour once, and a STYLED_ITEM for each item that has one.
    template <class Flush>
    void emit_colours(adacpp::step_emit::StepBrepEmitter &em, std::string &buf, std::vector<Styled> &styled,
                      Flush &&flush) {
        std::sort(styled.begin(), styled.end(),
                  [](const Styled &a, const Styled &b) { return std::tie(a.source, a.id) < std::tie(b.source, b.id); });
        StepColours colours;
        for (size_t i = 0; i < styled.size(); ++i) {
            styled_ +=
                (i == 0 || styled[i - 1].source != styled[i].source) && !source_.painted().count(styled[i].source);
            colours.add(em, buf, styled[i].rgba, styled[i].id);
            flush();
        }
        colours.finish(em, buf);
    }

    // Call after the two above. `left_out`: from StepLeftOut.
    // A solid that has the colour of the mapped items that place it stands for their styles.
    std::map<std::string, long> not_kept(const adacpp::step::StreamIndex &idx,
                                         std::map<std::string, long> left_out) const {
        std::map<std::string, long> out = std::move(left_out);
        for (const auto &[type, n] : idx.type_counts()) {
            const long left = type == "PRODUCT"                          ? n - products_
                              : type == "NEXT_ASSEMBLY_USAGE_OCCURRENCE" ? n - occurrences_
                                                                         : 0;
            if (left > 0)
                out[type] = left;
        }
        if (const long left = static_cast<long>(idx.lists.styled.size() - source_.painting().size()) - styled_;
            left > 0)
            out["STYLED_ITEM"] = left;
        return out;
    }

private:
    static constexpr long IDENTITY_AXIS = 13; // step_header_block
    adacpp::step::Resolver &source_;
    const adacpp::step::ProductStructure &structure_;
    long products_ = 0, occurrences_ = 0, styled_ = 0;

    // the source's records of a product or a link are not needed again
    void tidy(size_t k) {
        if (k % 1024 == 1023)
            source_.clear_geom_cache();
    }
};

// Native parallel STEP->STEP (AP242). Mirrors the parallel IFC writer: shared StreamIndex, per-worker
// Resolver, LPT, per-worker lanes, local ids -> atomic-reserve -> renumber. The workers write each solid once, in
// its own coordinates; the products, their links with the placements, and the colours come at the end
// (StepStructureWriter). A solid that is in no product gets one of its own. ADACPP_STEP_BAKE_INSTANCES=1 writes a
// solid for each placement instead, in world coordinates, and no assembly.
// `native_solids`: an extrusion that the source has as a definition is written as one; else as its faces.
// nth=1 = serial. NO parse_cache_ bounding (per-worker clear_geom_cache per solid).
inline StepToStepStats write_step_file_impl(const std::string &in_path, const std::string &out_path, double deflection,
                                            double angular_deg, int num_threads, long max_solids,
                                            bool native_solids = false) {
    using adacpp::ngeom::NgeomRoot;
    using adacpp::step_emit::StepBrepEmitter;
    StepToStepStats fs;
    adacpp::prof::StepProfiler prof("stream_step_to_step");
    adacpp::tune_malloc_for_streaming();
    auto idx = adacpp::step::StreamIndex::from_file(in_path);
    prof.phase("scan_index");
    adacpp::step::Resolver master(idx);
    const bool bake = step_bake_instances_forced();
    if (!bake)
        master.keep_structure();
    master.build_metadata(idx.lists);
    fs.unit_scale = master.unit_scale();
    prof.phase("metadata");
    std::vector<long> roots(idx.lists.roots.begin(), idx.lists.roots.end());
    if (max_solids > 0 && (long) roots.size() > max_solids)
        roots.resize(max_solids);
    const adacpp::step::ProductStructure structure =
        bake ? adacpp::step::ProductStructure{} : master.product_structure(roots);
    prof.phase("structure");
    {
        std::vector<std::pair<size_t, long>> cost;
        cost.reserve(roots.size());
        for (long sid : roots)
            cost.emplace_back(master.solid_cost_estimate(sid), sid);
        master.clear_geom_cache();
        std::sort(cost.begin(), cost.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
        for (size_t i = 0; i < cost.size(); ++i)
            roots[i] = cost[i].second;
    }
    prof.phase("lpt_order");
    const StepLeftOut left_out(idx);
    prof.phase("other_shapes");
    // ids up to K are the header's, which renumbering leaves alone
    const long K = step_header_last_id(fs.unit_scale, false);
    std::atomic<long> id_counter{K + 1};
    int nth = num_threads > 0 ? num_threads : (int) adacpp::effective_concurrency();
    if (nth > (int) roots.size())
        nth = std::max(1, (int) roots.size());
    std::string tmpl = adacpp::temp_template("adacpp_stp");
    char *dir = ::mkdtemp(tmpl.data());
    if (!dir)
        return fs;
    std::string tdir = dir;
    const adacpp::TempDirGuard tdir_guard(tdir); // when a worker's error leaves here
    struct Lane {
        Lane() = default;
        Lane(const Lane &) = delete;
        Lane &operator=(const Lane &) = delete;
        ~Lane() {
            if (fp)
                std::fclose(fp);
        }
        std::FILE *fp = nullptr;
        std::string path, buf;
        adacpp::ifc_emit::EmitStats stats;
        StepFormCounts forms;
        adacpp::ifc_emit::BodyCounts bodies;
        long instances_out = 0;
        std::vector<StepStructureWriter::Item> items;
        std::vector<StepStructureWriter::Styled> styled;
        std::unordered_set<long> used; // of left_out.candidates()
        adacpp::step::StraightEdges straight;
    };
    std::vector<Lane> lanes(nth);
    for (int t = 0; t < nth; ++t) {
        lanes[t].path = tdir + "/lane_" + std::to_string(t) + ".stp";
        lanes[t].fp = std::fopen(lanes[t].path.c_str(), "wb");
        lanes[t].buf.reserve(1 << 22);
    }
    std::atomic<size_t> next{0};
    std::atomic<long> solids_in{0};
    auto worker = [&](int t) {
        // All profiling costs vanish when ADACPP_STEP_PROFILE is unset: prof.solid()
        // early-returns on one bool, and the per-thread timestamps are guarded here.
        const bool prof_on = prof.on();
        auto w0 = prof_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        size_t w_solids = 0;
        adacpp::step::Resolver r(idx);
        r.copy_metadata_from(master);
        r.watch(left_out.candidates());
        Lane &L = lanes[t];
        std::string sb;
        auto flush = [&](bool force) {
            if (L.buf.size() >= (4u << 20) || force) {
                std::fwrite(L.buf.data(), 1, L.buf.size(), L.fp);
                L.buf.clear();
            }
        };
        int local = 0;
        for (;;) {
            size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= roots.size())
                break;
            const long degenerate = r.degenerate_faces_skipped_;
            NgeomRoot root = r.resolve_root(roots[i]);
            L.stats.note_loops(root.loops);
            prof.solid(root.faces.size());
            ++w_solids;
            bool skipped = false, any_solid = false, any_surface = false;
            StepFormOfSolid form;
            // Emit the solid under `tf` and shift its ids into a block of the file's. `node`: its product, or -1
            // to write one for it.
            const long uses = master.uses_of(roots[i]); // solids that this one is
            auto emit = [&](const double *tf, int node) {
                sb.clear();
                StepBrepEmitter em(K, tf, deflection, angular_deg);
                std::vector<long> ids;
                const char *rep_kw = STEP_BREP_REP;
                StepForms forms;
                forms.native_solids = native_solids;
                bool brep = true;
                if (node < 0) {
                    emit_solid_step(em, sb, root, roots[i], nullptr, &ids, forms, &brep);
                } else {
                    ids = emit_solid_items(em, sb, root, spf::text(r.leading_texts<1>(roots[i])[0]), rep_kw, forms);
                    brep = !forms.definition;
                }
                if (!ids.empty()) {
                    any_solid |= forms.solid;
                    any_surface |= forms.surface;
                    form.placed(brep, forms.why);
                    const long offset = id_counter.fetch_add(em.current_id() - K, std::memory_order_relaxed) - (K + 1);
                    renumber_into(L.buf, sb, offset, K);
                    for (const long id : ids) {
                        if (node >= 0)
                            L.items.push_back({node, roots[i], id + offset, rep_kw});
                        if (root.has_color)
                            L.styled.push_back({roots[i], id + offset, {root.cr, root.cg, root.cb, root.ca}});
                    }
                    for (const auto &[id, f] : em.styled_faces())
                        L.styled.push_back({static_cast<long>(f->src_id), id + offset, {f->cr, f->cg, f->cb, f->ca}});
                }
                if (!ids.empty())
                    L.stats.add(em.stats());
                else if (!skipped) // its reason once, however many placements it has
                    for (long k = 0; k < uses; ++k)
                        L.stats.add(em.stats().of_one_left_out());
                skipped = skipped || ids.empty();
                return !ids.empty();
            };
            const size_t ninst = std::max<size_t>(1, root.transforms.size());
            bool any = false;
            if (!bake) {
                const auto at = structure.bodies.find(roots[i]);
                const auto body = at == structure.bodies.end() ? adacpp::step::ProductStructure::Body{} : at->second;
                const double k = body.scale;
                const auto emit_sized = [&](double size, bool mirrored, int node) {
                    const double x = k * size, z = mirrored ? -x : x;
                    const std::array<double, 16> scale{x, 0, 0, 0, 0, x, 0, 0, 0, 0, z, 0, 0, 0, 0, 1};
                    return emit(mirrored || std::abs(x - 1.0) > 1e-12 ? scale.data() : nullptr, node);
                };
                if (const auto sizes = structure.sizes.find(body.node); sizes == structure.sizes.end())
                    any = emit_sized(1.0, false, body.node);
                else
                    for (const auto &s : sizes->second)
                        any = emit_sized(s.scale, s.mirrored, s.node) || any;
                L.instances_out += any ? static_cast<long>(ninst) : 0;
            }
            for (size_t k = 0; bake && k < ninst; ++k) {
                std::array<double, 16> tf{};
                if (!root.transforms.empty()) // column-major, and row-major for the emitter
                    for (int c = 0; c < 16; ++c)
                        tf[c] = root.transforms[k][(c % 4) * 4 + c / 4];
                if (emit(root.transforms.empty() ? nullptr : tf.data(), -1)) {
                    any = true;
                    ++L.instances_out;
                }
            }
            for (long k = 0; k < uses; ++k)
                L.bodies.count_body(any_solid, any_surface);
            solids_in.fetch_add(uses, std::memory_order_relaxed);
            for (const auto &[why, n] : master.lost_places(roots[i])) {
                solids_in.fetch_add(n, std::memory_order_relaxed);
                L.stats.count(why, n);
            }
            if (!any) // counted as a solid
                r.degenerate_faces_skipped_ = degenerate;
            form.count(root, L.forms);
            r.clear_geom_cache();
            if (++local % 128 == 0)
                adacpp::mem_trim();
            flush(false);
        }
        if (r.degenerate_faces_skipped_ > 0)
            L.stats.drop_reasons["face:degenerate-skipped(read)"] += r.degenerate_faces_skipped_;
        L.used = r.met();
        L.straight = r.straight_edges();
        flush(true);
        std::fclose(L.fp);
        L.fp = nullptr;
        if (prof_on)
            prof.thread_done(
                t, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count(), w_solids);
    };
    adacpp::run_workers(nth, next, worker);
    prof.phase("emit_lanes(parallel)");
    std::vector<StepStructureWriter::Item> items;
    std::vector<StepStructureWriter::Styled> styled;
    std::unordered_set<long> used;
    std::FILE *out_fp = std::fopen(out_path.c_str(), "wb");
    if (!out_fp) {
        std::filesystem::remove_all(tdir);
        return fs;
    }
    const adacpp::OutputFileGuard out_guard(out_fp, out_path); // when an error leaves here
    std::string hdr = step_header_block(master.unit_scale());
    std::fwrite(hdr.data(), 1, hdr.size(), out_fp);
    std::vector<char> io(1 << 20);
    for (int t = 0; t < nth; ++t) {
        Lane &L = lanes[t];
        if (std::FILE *lf = std::fopen(L.path.c_str(), "rb")) {
            while (!std::feof(lf) && !std::ferror(lf))
                std::fwrite(io.data(), 1, std::fread(io.data(), 1, io.size(), lf), out_fp);
            std::fclose(lf);
        }
        fs.add_bodies(L.bodies);
        fs.instances_out += L.instances_out;
        fs.geom.add(L.stats);
        fs.StepFormCounts::add(L.forms);
        items.insert(items.end(), L.items.begin(), L.items.end());
        styled.insert(styled.end(), L.styled.begin(), L.styled.end());
        used.insert(L.used.begin(), L.used.end());
        fs.edges_straightened.add(L.straight);
    }
    fs.solids_in = solids_in.load() - fs.surfaces_only;
    std::string tail;
    auto flush = [&](bool force = false) {
        if (tail.size() >= (4u << 20) || force) {
            std::fwrite(tail.data(), 1, tail.size(), out_fp);
            tail.clear();
        }
    };
    StepBrepEmitter em(id_counter.load() - 1);
    StepStructureWriter writer(master, structure);
    writer.emit_products(em, tail, items, flush);
    writer.emit_colours(em, tail, styled, flush);
    StepLeftOut::Counts left = left_out.count(used, roots.size() == idx.lists.roots.size(), master.mapped_items());
    for (const auto &[type, n] : left.solids) {
        fs.solids_in += n;
        fs.geom.count("not-read:" + type, n);
    }
    fs.not_kept = writer.not_kept(idx, std::move(left.others));
    tail += "ENDSEC;\nEND-ISO-10303-21;\n";
    flush(true);
    std::fclose(out_fp);
    out_fp = nullptr;
    std::filesystem::remove_all(tdir);
    prof.phase("assemble+write");
    return fs;
}

} // namespace adacpp::brep_convert
