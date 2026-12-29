// Difference, union and intersection of two solids: exact by a CAD kernel where there is one that can, else by mesh.
#pragma once

#include "../geom/neutral/ngeom_tessellate.h"
#include "kernel.h"

namespace adacpp::kernel {

struct CutOptions {
    // A length in the solids' unit: gaps up to it are closed, and what is thinner may vanish. 0 for a millionth of
    // the first solid's size, its box from corner to corner. That is above the rounding of a file with ten digits, and
    // small beside what is cut. A tolerance of a ten thousandth of the size doesn't make a cut safer: a kernel then
    // takes for touching what crosses at a small angle, and more of its results have lost a part.
    double tolerance = 0;
    // For the way by mesh, and for the check of the exact one. The track is always the one that gives closed meshes.
    ngeom::TessParams mesh;
};

struct CutResult {
    enum class Way {
        Exact, // `solid` is the result
        Mesh,  // `mesh` is the result, `not_exact` says why
        None,  // there is no result: `not_exact` says why not by a kernel, `failure` why not by mesh either
    };
    Way way = Way::None;
    // The operands are fine and nothing of them is left. `solid` and `mesh` are empty. Never set with Way::None.
    bool nothing_left = false;

    Solid solid;
    // Closed. Its positions are relative to `mesh_origin`, as single precision can't hold a small solid far away.
    ngeom::TessMesh mesh;
    ngeom::Vec3 mesh_origin;

    double volume = 0;
    // What the check found: how far the volumes are from adding up, as a part of the smaller operand's volume.
    double volume_error = 0;

    Error not_exact;
    Error failure;
};

// a op b. Both ways are checked by volume: V(a - b) + V(a & b) = V(a) and V(a + b) + V(a & b) = V(a) + V(b), up to
// 1e-4 of the smaller volume (1e-2 by mesh). That finds a result that lost or gained a part. A kernel that overlooks
// something the operands have in common has volumes that add up as well, so what is in common is compared with that
// of their meshes. What isn't found is below 1e-3 of the smaller volume; where an operand has hollow faces, such as a
// hole's, the meshes' own error comes on top, and CutOptions::mesh decides how much that is. A kernel's volume of an
// operand is compared with that of its mesh too. A mesh with gaps can't tell anything; the exact result then stands.
CutResult cut(Op op, const Solid &a, const Solid &b, const CutOptions &options);

// The same with a kernel of the caller's choice; null for none.
CutResult cut(const Kernel *exact, Op op, const Solid &a, const Solid &b, const CutOptions &options);

} // namespace adacpp::kernel
