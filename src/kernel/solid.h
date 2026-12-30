// A closed solid in the project's own terms: what the operations of src/kernel take and give. Its faces are
// those of the neutral geometry (ngeom_topology.h); this only says which of them form a closed shell together.
#pragma once

#include <cstddef>
#include <limits>
#include <memory>
#include <vector>

#include "../geom/neutral/ngeom_topology.h"

namespace adacpp::kernel {

// Every face points out of the material: outwards on an outer shell, into the hollow on a cavity's.
using Shell = std::vector<std::shared_ptr<ngeom::FaceSurfaceN>>;

struct Piece {
    Shell outer;
    std::vector<Shell> cavities;
};

// Pieces that share no volume. No piece is what is left when nothing is.
struct Solid {
    std::vector<Piece> pieces;
};

// f(face) for each face, the cavities' included.
template <class F> void for_each_face(const Solid &s, F &&f) {
    for (const Piece &p : s.pieces) {
        for (const auto &face : p.outer)
            f(face);
        for (const Shell &c : p.cavities)
            for (const auto &face : c)
                f(face);
    }
}

// How many edges are not used equally often in both directions, going by OrientedEdgeN::edge_id: 0 when every
// shell is closed. An edge without an id counts as open, and so does a side of a polygon.
size_t open_edges(const Solid &s);

// The first plane face whose loops don't run as its normal says: the outer one counter-clockwise about it, the holes
// clockwise. Null if there is none. Such a face spans everything but what it should: a kernel makes an invalid shape
// of it, and neither open_edges nor its volume shows it. For whoever hands such shapes on; the kernels don't ask. A
// loop without an area says nothing.
const ngeom::FaceSurfaceN *turned_plane(const Shell &s);

// The solid moved by `by`. Shares nothing with `s`.
Solid moved(const Solid &s, const ngeom::Vec3 &by);

// From corner to corner of the axes; empty as it starts.
struct Box {
    static constexpr double ENDLESS = std::numeric_limits<double>::infinity();
    ngeom::Vec3 low{ENDLESS, ENDLESS, ENDLESS}, high{-ENDLESS, -ENDLESS, -ENDLESS};

    void add(const ngeom::Vec3 &p);
    void add(const Box &b);
    double size() const;
    ngeom::Vec3 middle() const;
    bool apart(const Box &b, double by) const; // further than `by`, along one of the axes
};

// A box around the solid, without meshing it: it may be larger than the solid, never smaller. A kind of surface or
// curve that it doesn't know makes it endless.
Box box_of(const Solid &s);

} // namespace adacpp::kernel
