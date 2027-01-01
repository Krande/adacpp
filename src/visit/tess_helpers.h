//
// Created by Kristoffer on 07/05/2023.
//

#ifndef NANO_OCCT_TESS_HELPERS_H
#define NANO_OCCT_TESS_HELPERS_H

#include <TopoDS_Shape.hxx>
#include "../geom/Mesh.h"

// The triangles cad.tessellate gives for the shape, with its default deflection. Only for a shape made here, such as
// a box: an imported one can need the repair that cad.tessellate makes when no face gets a triangle.
Mesh tessellate_shape(int id, const TopoDS_Shape &shape);

Mesh get_box_mesh(const std::vector<float> &box_origin, const std::vector<float> &box_dims);

#endif // NANO_OCCT_TESS_HELPERS_H
