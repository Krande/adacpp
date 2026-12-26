// Between the project's solids and OCCT's. For the adapter's own files only.
#pragma once

#include <exception>
#include <string>
#include <utility>

#include <TopoDS_Shape.hxx>

#include "../kernel.h"

namespace adacpp::kernel::occt {

struct Taken {
    TopoDS_Shape shape; // a solid, or a compound of solids; null for nothing
    double volume = 0;
};

double volume_of(const TopoDS_Shape &s);
// Thrown inside the adapter when a solid can't be taken, cut or given; its Error is what leaves the adapter.
struct Refusal : std::exception {
    explicit Refusal(Error e) : error(std::move(e)) {}
    Error error;
};

Taken to_occt(const Solid &s, double tolerance);
Solid from_occt(const TopoDS_Shape &s);

} // namespace adacpp::kernel::occt
