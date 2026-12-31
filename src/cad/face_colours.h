// The colours of single faces on their way into a GLB.
#pragma once

#include <algorithm>
#include <utility>

#include "../geom/neutral/ngeom_glb.h"
#include "../geom/neutral/ngeom_tessellate.h"

namespace adacpp {

inline bool any_face_coloured(const ngeom::NgeomRoot &root) {
    return std::any_of(root.faces.begin(), root.faces.end(), [](const auto &f) { return f && f->has_color; });
}

// The faces of a mesh and where their triangles are, for a solid that takes over its index buffer.
inline void take_face_ranges(adacpp::glb::GlbSolid &gs, const ngeom::TessMesh &tm) {
    gs.face_ranges.reserve(tm.face_ranges.size());
    for (const auto &fr : tm.face_ranges)
        gs.face_ranges.push_back(
            {fr.first_index, fr.index_count, fr.face_id, fr.face_seq, fr.has_color, fr.cr, fr.cg, fr.cb, fr.ca});
}

// Add a solid, as one part for each colour of its faces. `keep_ranges`: the caller asked for the faces' regions, and
// not only their colours.
inline void add_by_face_colour(adacpp::glb::GlbSpillWriter &lane, adacpp::glb::GlbSolid &gs, bool keep_ranges) {
    if (std::none_of(gs.face_ranges.begin(), gs.face_ranges.end(), [](const auto &f) { return f.has_color; })) {
        if (!keep_ranges)
            gs.face_ranges.clear();
        lane.add(gs);
        return;
    }
    for (adacpp::glb::GlbSolid &part : adacpp::glb::split_solid_by_face_colour(gs)) {
        if (!keep_ranges)
            part.face_ranges.clear();
        lane.add(part);
    }
}

} // namespace adacpp
