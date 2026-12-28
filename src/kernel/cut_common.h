// What the cut of two solids and that of a series share: their checks and their meshes. Not for callers.
#pragma once

#include "../geom/neutral/ngeom_tessellate.h"
#include "kernel.h"

namespace adacpp::kernel {

// Whether `s` has pieces, and its faces what a face needs.
Error check_input(const Solid &s);
// `tolerance` itself, or a millionth of the size of `s` for 0. An Error for one that isn't a length.
Outcome<double> tolerance_for(const Solid &s, double tolerance);

// Where a kernel should have its origin to cut solids in `box`: a kernel's tolerances are lengths, and so far away that
// they are near the last digit of a coordinate it loses cuts. 0 along each axis on which the box is not far from it. A
// number with few digits, so that a coordinate in the box less this, and that plus this again, is the same number.
ngeom::Vec3 origin_for(const Box &box);
// `s` moved by `by`; with the same faces, not copies of them, if that is 0.
Solid brought(const Solid &s, const ngeom::Vec3 &by);

// The operation whose volume tells what `op` should have.
Op partner(Op op);

struct Volumes {
    double a, b, result, partner;
};

// How far the volumes may be from adding up.
struct Limits {
    double of_smaller; // as a part of the smaller operand
    double of_sum;     // or of what they add up to, for a small operand beside a large one
};
inline constexpr Limits EXACT{1e-4, 1e-7}, MESH{1e-2, 1e-4};

// Whether the volumes add up. `error`: how far off they are, as a part of the smaller operand's.
Error check_volumes(Op op, const Volumes &v, const Limits &limits, double &error);

double mesh_volume(const ngeom::TessMesh &m);
ngeom::Vec3 point_on(const Solid &s);

// A solid's triangles about `origin`.
struct Part {
    ngeom::Vec3 origin;
    ngeom::TessMesh mesh; // empty if a face gives no triangles, which leaves a hole
    double volume = 0;
    ngeom::Vec3 low, high; // its box, in the solid's own place
    bool precise = false;  // single precision about `origin` holds each piece to a small part of its size

    Part(const Solid &s, const ngeom::Vec3 &about, ngeom::TessParams params);
};

// How many of them this thread has made.
size_t meshes_made();

// The volume, 0 for a result that is empty or could not be made: mesh_boolean doesn't tell them apart.
double cut_meshes(Op op, const ngeom::TessMesh &a, const ngeom::TessMesh &b, ngeom::TessMesh &out);

// Whether the mesh has no gaps, in the only way there is to ask: it can be cut, by something beside it.
bool closed(const Part &p, ngeom::TessMesh &same);

// Whether a face may curve into the material. The normals of cylinders, cones and spheres point away from the axis.
bool may_be_hollow(const Solid &s);

} // namespace adacpp::kernel
