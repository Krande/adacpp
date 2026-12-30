#pragma once

#include "ngeom_tessellate.h" // TessMesh

namespace adacpp::ngeom {

// CSG boolean of two tessellated solid meshes (OCC-free, via Manifold).
//   op: 0 = difference (a - b), 1 = union (a + b), 2 = intersection (a ∩ b)
// The operand meshes are welded into 2-manifolds (MeshGL::Merge) before the
// Boolean. Returns false (and leaves `out` untouched) when Manifold is not
// compiled in (e.g. the wasm build) or an operand is not a valid manifold.
bool mesh_boolean(int op, const TessMesh &a, const TessMesh &b, TessMesh &out);

// Whether mesh_boolean(0, a, b) grows its cutter `b` a little before it cuts: some face of `b` lies within `band` of a
// face of `a` that faces the same way, but not within `exact`, which has to be at least some float ulps of the largest
// coordinate. `tested` gets the number of pairs of triangles compared. Here for the tests; not there without Manifold.
bool cutter_near_host(const TessMesh &a, const TessMesh &b, double band, double exact, size_t *tested = nullptr);

} // namespace adacpp::ngeom
