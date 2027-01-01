// Convex-contact clash detection on a viewer GLB: the members' geometry exactly as the viewer shows it.
//
// WHY THE GLB. A clash check measures solids, and the one geometry a browser and a worker can both
// hold, byte for byte, is the GLB the viewer loads -- a derived GLB for a file, a built or published
// GLB for an asset node. Reading members out of those bytes here, in C++ compiled for both, means the
// browser (embind) and the worker (nanobind) measure the same triangles with the same code, so a
// clash found in one is the clash the other finds.
//
// WHAT A MEMBER IS. The viewer's GLB is merged by material: one mesh node per material, and per node a
// `draw_ranges_<node>` table in the scene extras mapping an element id to its [start, count) slice of
// that node's index buffer, with `id_hierarchy[id] = [name, parent]` naming it. An element split over
// several materials appears in several nodes under the SAME id, so members are keyed by id (names may
// repeat; ids do not) and gathered across nodes. This is the mapping the viewer's picking uses.
//
// COORDINATES. Positions are taken through each node's world transform (matrix or TRS, down from the
// scene's roots), then from the GLB's up axis to Z-up -- the model's own frame, which is what a
// connection builder cuts members in. adapy's own GLBs are Z-up already ("z", the default); a
// provider's mesh delivery declares "y" when it follows glTF's Y-up convention.
//
// Header-only: it needs nlohmann json and meshoptimizer, which every target that links it already
// compiles (the nanobind module, the adacpp_clash wasm module).

#ifndef ADACPP_CLASH_GLB_CONTACTS_H
#define ADACPP_CLASH_GLB_CONTACTS_H

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "../diff/glb_reader.h" // the bounds-checked GLB reader (shared with the diff)
#include "convex_contact.h"

namespace adacpp::clash {

/** One member read out of a GLB: its element id, its name, its vertices (xyz, Z-up model frame) and
 *  its triangles (index triples into its OWN vertices, so it is a MeshView on its own). */
struct GlbMember {
    std::string id;
    std::string name;
    std::vector<double> vertices;
    std::vector<std::uint32_t> triangles;
};

struct GlbContactResult {
    std::vector<GlbMember> members; //!< in first-appearance order; contact indices refer to this
    ConvexContactResult contacts;
};

/** The members of a viewer GLB with their vertices in the Z-up model frame.
 *
 *  `up_axis` is the GLB's up axis: "z" (adapy's GLBs; no conversion) or "y" (glTF's convention: the
 *  inverse of the Z-up -> Y-up export rotation, (x, y, z) -> (x, -z, y)). A member's vertices are the
 *  distinct vertices its triangles use, in first-use order (per draw range: an element split over
 *  several nodes keeps each node's vertices apart); its triangles are its draw ranges' index triples
 *  renumbered into those vertices (none for an element drawn as points or lines). A GLB that draws
 *  nothing has no members. Throws std::runtime_error naming the failed check for bytes that are not
 *  a GLB the viewer could have loaded. */
inline std::vector<GlbMember> glb_members_impl(const unsigned char *data, std::size_t size,
                                               const std::string &up_axis) {
    using gdiff::njson;
    if (up_axis != "z" && up_axis != "y")
        throw std::invalid_argument("up_axis must be \"z\" or \"y\", got \"" + up_axis + "\"");
    const gdiff::GlbDoc doc = gdiff::glb_parse(data, size);
    std::vector<GlbMember> members;
    gdiff::ViewerGlb tables;
    if (!gdiff::viewer_tables(doc.json, tables))
        return members;
    const njson &extras = *tables.extras;
    const njson &nodes = *tables.nodes;

    // World matrix per node, down from the scene's roots; identity for a node the scene doesn't reach.
    const std::vector<gdiff::Mat4> world = gdiff::world_matrices(*tables.scene, nodes);

    const std::unordered_map<std::string, std::string> name_of = gdiff::element_names(extras);
    const std::unordered_map<std::string, int> node_idx = gdiff::node_indices(nodes);

    std::unordered_map<std::string, std::size_t> member_of; // element id -> index into `members`
    const bool y_up = up_axis == "y";
    const std::string prefix = "draw_ranges_";
    for (auto kit = extras.begin(); kit != extras.end(); ++kit) {
        if (kit.key().rfind(prefix, 0) != 0 || !kit.value().is_object())
            continue;
        auto nit = node_idx.find(kit.key().substr(prefix.size()));
        if (nit == node_idx.end())
            continue;
        gdiff::PrimitiveView prim;
        if (!gdiff::node_primitive(nodes[nit->second], tables, doc.bin, doc.bin_size, false, prim))
            continue;
        const gdiff::Mat4 &m = world[nit->second];
        const bool identity = gdiff::is_identity(m);

        for (auto rit = kit.value().begin(); rit != kit.value().end(); ++rit) {
            std::size_t start, count;
            if (!gdiff::draw_range(rit.value(), rit.key(), prim.index_count, start, count))
                continue;
            const std::string &id = rit.key();
            auto [mit, fresh] = member_of.emplace(id, members.size());
            if (fresh) {
                auto name = name_of.find(id);
                members.push_back({id, name != name_of.end() ? name->second : id, {}, {}});
            }
            GlbMember &member = members[mit->second];
            // Distinct vertices only, in first-use order: an element's triangles share most of them.
            // `local` renumbers a buffer index into the member's own vertices.
            std::unordered_map<std::uint32_t, std::uint32_t> local;
            // A trailing partial triple is no triangle; points and lines have none at all.
            const std::size_t tri_end = prim.triangles ? start + count - count % 3 : start;
            for (std::size_t i = start; i < start + count; ++i) {
                const std::uint32_t vi = prim.index(i);
                float f[3];
                prim.position(vi, f); // checks vi against the position count
                const auto [lit, fresh_vertex] =
                    local.emplace(vi, static_cast<std::uint32_t>(member.vertices.size() / 3));
                if (i < tri_end)
                    member.triangles.push_back(lit->second);
                if (!fresh_vertex)
                    continue;
                double p[3] = {f[0], f[1], f[2]};
                if (!identity)
                    gdiff::place(m, f, p);
                if (y_up) {
                    const double y = p[1];
                    p[1] = -p[2];
                    p[2] = y;
                }
                member.vertices.insert(member.vertices.end(), {p[0], p[1], p[2]});
            }
        }
    }
    return members;
}

inline std::vector<GlbMember> glb_members(const unsigned char *data, std::size_t size,
                                          const std::string &up_axis = "z") {
    try {
        return glb_members_impl(data, size, up_axis);
    } catch (const std::runtime_error &e) { // the reader's reason: which check of the file failed
        throw std::invalid_argument(e.what());
    } catch (const gdiff::njson::exception &e) {
        throw std::invalid_argument(std::string("GLB JSON does not have the expected structure: ") + e.what());
    }
}

/** Every touching / overlapping pair of members of a viewer GLB (see glb_members). The hull of each
 *  member is taken (`options.hull` is forced on: a GLB element is a triangle soup, not a hull). Throws
 *  std::invalid_argument naming the member for a NaN or infinite vertex. */
inline GlbContactResult find_glb_contacts(const unsigned char *data, std::size_t size,
                                          ConvexContactOptions options = {}, const std::string &up_axis = "z") {
    GlbContactResult out;
    out.members = glb_members(data, size, up_axis);
    std::vector<MeshView> views(out.members.size());
    for (std::size_t k = 0; k < out.members.size(); ++k) {
        const GlbMember &m = out.members[k];
        views[k] = {m.vertices.data(), m.vertices.size() / 3, nullptr, 0};
        check_vertices(views[k], "member " + m.id + " (" + m.name + ")"); // by its id, not its index
    }
    options.hull = true;
    out.contacts = find_convex_contacts(views, options);
    return out;
}

} // namespace adacpp::clash

#endif // ADACPP_CLASH_GLB_CONTACTS_H
