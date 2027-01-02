// Reading the GLB (internal): what tinygltf leaves to the caller -- accessors as floats and indices, Draco
// primitives, meshopt-compressed views, and the JSON a host wants passed through as written.
#pragma once

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "glb_gltf.h"
#include "glb_scene.h"

namespace adacpp::render::detail {

// What is wrong with a GLB's contents: which accessor, bufferView, buffer or node, and why. with_glb_name puts the
// file in front of it before it leaves the reader.
struct GlbError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

template <typename F> auto with_glb_name(const std::string &name, F f) {
    try {
        return f();
    } catch (const GlbError &e) {
        throw std::runtime_error("adacpp.render: failed to read " + name + ": " + e.what());
    }
}

const tinygltf::Accessor &accessor_at(const tinygltf::Model &model, int index);
// Read an accessor as floats (`comps` per element), honouring stride, component type and normalisation.
// Both check it against its bufferView and buffer, and throw GlbError for one that reaches outside them.
std::vector<float> read_floats(const tinygltf::Model &model, int accessor_index, int comps);
std::vector<uint32_t> read_indices(const tinygltf::Model &model, int accessor_index);
// A primitive compressed with KHR_draco_mesh_compression: its vertices and triangles from the Draco data
// (the accessors of such a primitive only describe them). False for a primitive without the extension.
bool read_draco(const tinygltf::Model &model, const tinygltf::Primitive &prim, std::vector<float> &positions,
                std::vector<float> &normals, std::vector<float> &colors, std::vector<uint32_t> &indices);
// What adapy's scene extras say of the objects.
struct NamedObject {
    std::string id, name, parent; // "id_hierarchy": {id: [name, parent]}
};
struct DrawRange {
    uint32_t start, count;
    std::string id; // "draw_ranges_<node>": {id: [start, count]}
};
// Those tables read straight from the GLB's text. In a model of many small objects they are nearly all of it, and
// tinygltf keeps every number and string of them as a value of its own, by way of a tree of the parser's. In the
// model such a table is `true` instead.
struct ObjectTables {
    std::vector<NamedObject> hierarchy;
    std::map<std::string, std::vector<DrawRange>> ranges; // by their key
};

// The GLB's document, EXT_/KHR_meshopt_compression views decoded, images skipped. Throws, naming the GLB `name`, when
// it cannot be read or needs Draco and the build has none. With `res`: also GlbLoadResult::extras and ::ada_ext_data,
// from the GLB as it was handed in. With `tables`: the tables of the default scene that are as adapy writes them; any
// other stays in the model.
tinygltf::Model parse_glb(std::vector<unsigned char> bytes, const std::string &name, GlbLoadResult *res = nullptr,
                          ObjectTables *tables = nullptr);
tinygltf::Model parse_glb_span(const unsigned char *bytes, size_t size, const std::string &name,
                               GlbLoadResult *res = nullptr, ObjectTables *tables = nullptr);

} // namespace adacpp::render::detail
