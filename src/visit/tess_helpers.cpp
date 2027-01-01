//
// Created by Kristoffer on 07/05/2023.
//

#include <TopoDS_Shape.hxx>
#include <utility>
#include "tess_helpers.h"
#include "../cad/cell_topology.h"
#include "../helpers/helpers.h"

Mesh tessellate_shape(const int id, const TopoDS_Shape &shape) {
    std::vector<float> positions;
    std::vector<uint32_t> indices;
    // No repair: a box already has the 2D curves that it adds, and with a NaN for a size it can run forever.
    adacpp::append_shape_triangles(shape, -1.0, positions, indices, /*parallel=*/false, /*repair=*/false);
    return Mesh(id, std::move(positions), std::move(indices));
}

Mesh get_box_mesh(const std::vector<float> &box_origin, const std::vector<float> &box_dims) {

    TopoDS_Solid box = create_box(box_origin, box_dims);
    Mesh mesh = tessellate_shape(0, box);
    return mesh;
}
