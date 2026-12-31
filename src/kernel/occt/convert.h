// Between the project's solids and OCCT's. For the adapter's own files only.
#pragma once

#include <exception>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <NCollection_Map.hxx>
#include <TopoDS_Face.hxx>
#include <TopoDS_Shape.hxx>

#include "../kernel.h"

namespace adacpp::kernel::occt {

struct FaceVolumes;
// Faces of a result that its first solid had, whole or in part, each in the way it is turned.
using OwnFaces = NCollection_Map<TopoDS_Shape>;

struct Taken {
    TopoDS_Shape shape; // a solid, or a compound of solids; null for nothing
    double volume = 0;  // NaN: not measured yet
    std::shared_ptr<const FaceVolumes> faces;
    size_t edges = 0; // of to_occt: how many different ones its solid had, before any was split or a seam added
    std::shared_ptr<const OwnFaces> own; // of a traced cut; null for a shape that wasn't one
};

double volume_of(const TopoDS_Shape &s);
// The same volume, by faces: only those that `before`, the shape this one was cut from, doesn't have are measured.
Taken measured(const TopoDS_Shape &s, const Taken &before);
// With free-form faces finer than `volume_of` measures them. Refuses one that isn't known closely after a bounded time.
double close_volume_of(const std::vector<TopoDS_Shape> &solids);
// The volume of a solid that is part of the measured `whole`.
double volume_in(const Taken &whole, const TopoDS_Shape &solid);

// Thrown inside the adapter when a solid can't be taken, cut or given; its Error is what leaves the adapter.
struct Refusal : std::exception {
    explicit Refusal(Error e) : error(std::move(e)) {}
    Error error;
};

// A cylinder's or cone's face with its edges' curves in (u, v), and its seam, where it is a rectangle there. Null, and
// nothing changed, for any other.
TopoDS_Face round_face(const TopoDS_Face &f);
// Without `plane_curves` the edges of plane faces have no 2D curves: smaller, but an operation then makes them anew.
Taken to_occt(const Solid &s, double tolerance, bool plane_curves = true);
Solid from_occt(const TopoDS_Shape &s);

// The solids of `s`. Refuses a shape that is anything else than closed solids.
std::vector<TopoDS_Shape> closed_solids(const TopoDS_Shape &s);
Apart apart(const std::vector<TopoDS_Shape> &solids);

} // namespace adacpp::kernel::occt
