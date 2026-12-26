// The identity of a B-rep vertex while one solid is written: its coordinates, rounded to 1e-6 model
// units in the IFC emitter, which writes one IfcVertexPoint per distinct corner. The STEP emitter's
// vertices have a tolerance relative to the solid (shell_topology.h), and look it up in cells.
//
// The map compares the coordinates. A hash of them alone is not an identity: XOR-ing the products is
// the same for (x, y, z) and (-x, -y, z) at many sizes, which made opposite corners of a shape centred
// on the origin one vertex.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>

#include "../geom/neutral/ngeom_math.h"

namespace adacpp::brep_emit {

struct VertexKey {
    int64_t x, y, z;

    explicit VertexKey(const ngeom::Vec3 &p)
        : x(std::llround(p.x * 1e6)), y(std::llround(p.y * 1e6)), z(std::llround(p.z * 1e6)) {}
    // the cell of that size which the point is in
    VertexKey(const ngeom::Vec3 &p, double cell)
        : x(std::llround(p.x / cell)), y(std::llround(p.y / cell)), z(std::llround(p.z / cell)) {}

    bool operator==(const VertexKey &o) const {
        return x == o.x && y == o.y && z == o.z;
    }
};

struct VertexKeyHash {
    size_t operator()(const VertexKey &k) const {
        uint64_t h = 0;
        for (const int64_t c : {k.x, k.y, k.z}) {
            h = (h ^ static_cast<uint64_t>(c)) * 0x9E3779B97F4A7C15ULL;
            h ^= h >> 32;
        }
        return static_cast<size_t>(h);
    }
};

// vertex -> the entity id of its IfcVertexPoint
using VertexIds = std::unordered_map<VertexKey, long, VertexKeyHash>;

} // namespace adacpp::brep_emit
