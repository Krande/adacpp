// The way between the handles of the Python module and the layer's shapes, which only this adapter can open.
#pragma once

#include "../../cad/ShapeHandle.h"
#include "../kernel.h"

namespace adacpp::kernel::occt {

// The same shape, not a copy. An empty handle gives a shape that is nothing.
Shape from_handle(const ShapeHandle &h);
// `s` has to be one of occt_kernel().
ShapeHandle to_handle(const Shape &s);

struct Made {
    ShapeHandle shape;
    size_t edges = 0; // how many different ones the solid had, before any was split or a seam added
};
// A solid in the project's own geometry as a handle. Its plane faces have no curves in their parameters: smaller, and
// an operation makes them when it needs them. Throws std::bad_alloc when memory runs out.
Outcome<Made> make_handle(const Solid &s);

} // namespace adacpp::kernel::occt
