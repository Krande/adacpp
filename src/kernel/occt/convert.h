// Between the project's solids and OCCT's. For the adapter's own files only.
#pragma once

#include <exception>
#include <memory>
#include <string>
#include <utility>

#include <TopoDS_Face.hxx>
#include <TopoDS_Shape.hxx>

#include "../kernel.h"

namespace adacpp::kernel::occt {

struct FaceVolumes;

struct Taken {
    TopoDS_Shape shape; // a solid, or a compound of solids; null for nothing
    double volume = 0;  // NaN: not measured yet
    std::shared_ptr<const FaceVolumes> faces;
    size_t edges = 0; // of to_occt: how many different ones its solid had, before any was split or a seam added
};

double volume_of(const TopoDS_Shape &s);
// The same volume, by faces: only those that `before`, the shape this one was cut from, doesn't have are measured.
Taken measured(const TopoDS_Shape &s, const Taken &before);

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

} // namespace adacpp::kernel::occt
