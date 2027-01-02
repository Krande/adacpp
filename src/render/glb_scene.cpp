#include "glb_scene.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#include "glb_animation.h"
#include "glb_batcher.h"
#include "glb_gltf.h"
#include "glb_math.h"
#include "glb_objects.h"
#include "glb_parse.h"

namespace adacpp::render {

using namespace detail;

namespace {

// Visits `roots` and the nodes below them, a parent before its children and those in the GLB's order: `visit(index,
// node, parent's world matrix, its own, state)`, where `state` is a copy of the parent's (`top` for a root) that it
// may change for its children. A loop, so depth costs memory and no stack. glTF asks for a tree. A node with several
// parents is still visited under each, but not one that is its own ancestor, nor so often that a few nodes naming
// each other twice become more than any memory holds.
constexpr size_t kMaxRepeatedNodes = 1'000'000;

template <typename State, typename Visit>
void walk_nodes(const tinygltf::Model &model, const std::vector<int> &roots, const Mat4 &root, const State &top,
                Visit visit) {
    struct Open {
        int node;
        size_t next; // of its children
        Mat4 world;
        State state;
    };
    std::vector<Open> open;
    std::vector<char> on_path(model.nodes.size(), 0);
    size_t visits = 0;
    auto enter = [&](int index, const Mat4 &parent, State state) {
        auto under = [&] { return open.empty() ? "the scene" : "node " + std::to_string(open.back().node); };
        if (index < 0 || size_t(index) >= model.nodes.size())
            throw GlbError(under() + " names node " + std::to_string(index) + ", of " +
                           std::to_string(model.nodes.size()));
        if (on_path[index])
            throw GlbError("node " + std::to_string(index) + " is its own ancestor (a child of " + under() + ")");
        if (++visits > model.nodes.size() + kMaxRepeatedNodes)
            throw GlbError("nodes with several parents put more than " + std::to_string(kMaxRepeatedNodes) +
                           " copies of them into the scene (at node " + std::to_string(index) + ")");
        const auto &n = model.nodes[index];
        const Mat4 world = mul(parent, node_matrix(n));
        if (n.mesh >= int(model.meshes.size()))
            throw GlbError("node " + std::to_string(index) + " names mesh " + std::to_string(n.mesh) + ", of " +
                           std::to_string(model.meshes.size()));
        try {
            visit(index, n, parent, world, state);
        } catch (const GlbError &e) {
            throw GlbError("node " + std::to_string(index) + ", mesh " + std::to_string(n.mesh) + ": " + e.what());
        }
        if (n.children.empty())
            return;
        on_path[index] = 1;
        open.push_back({index, 0, world, std::move(state)});
    };
    for (const int r : roots) {
        enter(r, root, top);
        while (!open.empty()) {
            Open &o = open.back();
            const std::vector<int> &children = model.nodes[o.node].children;
            if (o.next == children.size()) {
                on_path[o.node] = 0;
                open.pop_back();
                continue;
            }
            const int child = children[o.next++];
            enter(child, o.world, o.state);
        }
    }
}

// What the load does at a node.
struct Walk {
    // What a node hands to its children.
    struct State {
        int32_t object = -1;
        int32_t animated = -1; // the node kept apart that they hang under, -1 while in the merged part of the scene
    };
    Batcher &batcher;
    const tinygltf::Model &model;
    const tinygltf::Value &scene_extras;
    const ObjectTables &tables;
    ObjectTable &objects;
    bool node_objects; // every node is an object (no adapy extras to name them)
    AnimationBuilder *animation = nullptr;

    void operator()(int node_index, const tinygltf::Node &n, const Mat4 &parent, const Mat4 &world, State &s) const {
        s.object = node_objects ? objects.for_node(model, node_index, s.object) : -1;
        if (animation && (s.animated >= 0 || animation->targeted(node_index)))
            s.animated = animation->add_node(n, node_index, s.animated, parent);
        if (n.mesh < 0)
            return;
        const auto &prims = model.meshes[n.mesh].primitives;
        const std::string key = "draw_ranges_" + n.name;
        std::vector<DrawRange> kept;
        const std::vector<DrawRange> *ranges = nullptr;
        if (const auto it = tables.ranges.find(key); prims.size() == 1 && it != tables.ranges.end()) {
            ranges = &it->second;
        } else if (prims.size() == 1 && scene_extras.IsObject() && scene_extras.Has(key)) {
            kept = ranges_from_extras(scene_extras.Get(key));
            ranges = &kept;
        }
        for (const auto &prim : prims)
            batcher.add(prim, world, ranges, s.object, s.animated);
    }
};

// Above every node: glTF y-up -> z-up (+90 degrees about x) when asked, then the offset.
Mat4 root_matrix(bool y_up_to_z_up, const std::array<double, 3> &offset) {
    Mat4 m = y_up_to_z_up ? Mat4{1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1} : kIdentity;
    for (int k = 0; k < 3; ++k)
        m[12 + k] = offset[k];
    return m;
}

// The scene that is drawn; null for a GLB without scenes.
const tinygltf::Scene *default_scene(const tinygltf::Model &model) {
    if (model.scenes.empty())
        return nullptr;
    const int scene = std::max(model.defaultScene, 0);
    if (size_t(scene) >= model.scenes.size())
        throw GlbError("scene " + std::to_string(scene) + " is the default, of " + std::to_string(model.scenes.size()));
    return &model.scenes[scene];
}

// The default scene's nodes; for a GLB without scenes the nodes that are no other's child, so each is drawn once and
// where its parents put it. What those do not reach is a cycle: named too, for the walk to refuse.
std::vector<int> scene_roots(const tinygltf::Model &model) {
    if (const tinygltf::Scene *scene = default_scene(model))
        return scene->nodes;
    const size_t count = model.nodes.size();
    std::vector<char> child(count, 0), reached(count, 0);
    for (const auto &n : model.nodes)
        for (const int c : n.children)
            if (c >= 0 && size_t(c) < count)
                child[c] = 1;
    std::vector<int> roots, open;
    for (const bool cycles : {false, true})
        for (size_t i = 0; i < count; ++i) {
            if (reached[i] || (child[i] && !cycles))
                continue;
            roots.push_back(int(i));
            open.assign(1, int(i));
            while (!open.empty()) {
                const int n = open.back();
                open.pop_back();
                if (n < 0 || size_t(n) >= count || reached[n])
                    continue;
                reached[n] = 1;
                open.insert(open.end(), model.nodes[n].children.begin(), model.nodes[n].children.end());
            }
        }
    return roots;
}

// What a primitive of a node at `world` adds to the box glb_bounds_bytes reports.
void grow_primitive_bounds(const tinygltf::Model &model, const tinygltf::Primitive &prim, const Mat4 &world,
                           double out[6]) {
    if (prim.mode != -1 && prim.mode != TINYGLTF_MODE_TRIANGLES && prim.mode != TINYGLTF_MODE_LINE &&
        prim.mode != TINYGLTF_MODE_POINTS)
        return; // not drawn (Batcher::add)
    const auto pos = prim.attributes.find("POSITION");
    if (pos == prim.attributes.end())
        return;
    const auto &acc = accessor_at(model, pos->second);
    double box[6] = {3.4e38, 3.4e38, 3.4e38, -3.4e38, -3.4e38, -3.4e38};
    // min / max as glTF requires them of positions; what is read is what a load reads otherwise.
    if (acc.minValues.size() == 3 && acc.maxValues.size() == 3 && !acc.normalized &&
        acc.componentType == TINYGLTF_COMPONENT_TYPE_FLOAT) {
        for (int k = 0; k < 3; ++k) {
            box[k] = acc.minValues[k];
            box[3 + k] = acc.maxValues[k];
        }
    } else {
        std::vector<float> positions, normals, colors;
        std::vector<uint32_t> indices;
        if (!read_draco(model, prim, positions, normals, colors, indices)) {
            if (acc.bufferView < 0)
                return;
            positions = read_floats(model, pos->second, 3);
        }
        if (positions.empty())
            return;
        for (size_t i = 0; i < positions.size(); ++i) {
            box[i % 3] = std::min(box[i % 3], double(positions[i]));
            box[3 + i % 3] = std::max(box[3 + i % 3], double(positions[i]));
        }
    }
    grow_bounds(out, world, box);
}

} // namespace

GlbLoadResult load_glb(Renderer &renderer, const std::string &path, const GlbOptions &options) {
    std::vector<unsigned char> bytes;
    {
        std::ifstream f(path, std::ios::binary);
        if (!f)
            throw std::runtime_error("adacpp.render: cannot open " + path);
        // In one read where the file says its size; a pipe does not.
        std::error_code unknown;
        const uintmax_t size = std::filesystem::file_size(path, unknown);
        if (!unknown && size > 0) {
            bytes.resize(size_t(size));
            f.read(reinterpret_cast<char *>(bytes.data()), std::streamsize(size));
            bytes.resize(size_t(f.gcount()));
        }
        if (f)
            bytes.insert(bytes.end(), std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    return load_glb_bytes(renderer, std::move(bytes), options, path);
}

namespace {

struct RendererSink final : GeometrySink {
    Renderer &r;
    explicit RendererSink(Renderer &renderer) : r(renderer) {}
    uint32_t add_geometry(const GeometryDesc &desc) override {
        return geometries.emplace_back(r.add_geometry(desc));
    }
    uint32_t add_instance(uint32_t geometry) override {
        return instances.emplace_back(r.add_instance(geometry));
    }
    void set_instance(uint32_t instance, const InstanceDesc &desc) override {
        r.set_instance(instance, desc);
    }
    // Takes back what was added: a GLB refused part way leaves the renderer as it was.
    void undo() {
        for (const uint32_t i : instances)
            r.remove_instance(i);
        for (const uint32_t g : geometries)
            r.remove_geometry(g);
    }

private:
    std::vector<uint32_t> geometries, instances;
};

// Geometries as records appended to `out`, and their instances kept for the end: the ids are counted from 0.
struct PreparedSink final : GeometrySink {
    std::vector<unsigned char> &out;
    uint32_t geometries = 0;
    std::vector<std::pair<uint32_t, InstanceDesc>> instances; // the geometry each is of, and how it is drawn
    explicit PreparedSink(std::vector<unsigned char> &to) : out(to) {}
    uint32_t add_geometry(const GeometryDesc &desc) override {
        Renderer::prepare_geometry(desc, out);
        return geometries++;
    }
    uint32_t add_instance(uint32_t geometry) override {
        instances.push_back({geometry, InstanceDesc{}});
        return uint32_t(instances.size() - 1);
    }
    void set_instance(uint32_t instance, const InstanceDesc &desc) override {
        instances.at(instance).second = desc;
    }
};

// A prepared load as bytes: this header, the geometry records (Renderer::prepare_geometry), then from `tail` the
// options, the instances and the load's result. Read only by the build that wrote it.
constexpr uint32_t kPreparedGlbMagic = 0x424C4741; // "AGLB"
constexpr uint32_t kPreparedGlbVersion = 2;        // 2: edge_sizes in the prepared geometries
struct PreparedGlbHeader {
    uint32_t magic = kPreparedGlbMagic;
    uint32_t version = kPreparedGlbVersion;
    uint32_t geometries = 0, instances = 0;
    uint64_t tail = 0, size = 0;
};
static_assert(sizeof(PreparedGlbHeader) % 8 == 0);
static_assert(std::is_trivially_copyable_v<GlbOptions> && std::is_trivially_copyable_v<InstanceDesc>);

struct Writer {
    std::vector<unsigned char> &out;
    template <typename T> void pod(const T &v) {
        const auto *p = reinterpret_cast<const unsigned char *>(&v);
        out.insert(out.end(), p, p + sizeof(T));
    }
    template <typename T> void vec(const std::vector<T> &v) {
        pod(uint64_t(v.size()));
        const auto *p = reinterpret_cast<const unsigned char *>(v.data());
        out.insert(out.end(), p, p + v.size() * sizeof(T));
    }
    void str(const std::string &s) {
        pod(uint64_t(s.size()));
        out.insert(out.end(), s.begin(), s.end());
    }
};

struct Reader {
    const unsigned char *p, *end;
    void need(uint64_t n) const {
        if (n > uint64_t(end - p))
            throw std::invalid_argument("adacpp.render: a prepared GLB cut short");
    }
    template <typename T> T pod() {
        need(sizeof(T));
        T v{};
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    template <typename T> std::vector<T> vec() {
        const uint64_t n = pod<uint64_t>();
        need(n > UINT64_MAX / sizeof(T) ? UINT64_MAX : n * sizeof(T));
        std::vector<T> v;
        v.resize(size_t(n));
        if (n)
            std::memcpy(v.data(), p, size_t(n) * sizeof(T));
        p += size_t(n) * sizeof(T);
        return v;
    }
    std::string str() {
        const uint64_t n = pod<uint64_t>();
        need(n);
        std::string s(reinterpret_cast<const char *>(p), size_t(n));
        p += size_t(n);
        return s;
    }
};

void write_result(Writer &w, const GlbLoadResult &r) {
    w.pod(r.geometries);
    w.pod(r.instances);
    w.pod(r.vertices);
    w.pod(r.triangles);
    w.pod(r.segments);
    w.pod(r.feature_edges);
    w.pod(r.bounds);
    w.pod(uint8_t(r.node_objects));
    w.str(r.extras);
    w.str(r.ada_ext_data);
    w.pod(uint64_t(r.loaded.size()));
    for (const GlbGeometry &g : r.loaded) {
        w.pod(g.geometry);
        w.pod(g.instance);
        w.pod(uint32_t(g.topology));
        w.pod(g.vertex_count);
        w.pod(uint8_t(g.vertex_colors));
        w.pod(uint8_t(g.feature_edges));
        w.pod(g.node);
        w.vec(g.positions);
        w.vec(g.indices);
        w.vec(g.segment_objects);
    }
    w.pod(uint64_t(r.objects.size()));
    for (const GlbObject &o : r.objects) {
        w.str(o.id);
        w.str(o.name);
        w.pod(o.parent);
        w.pod(o.bounds);
        w.pod(o.triangles);
        w.vec(o.segments);
    }
}

// The result, its geometry and instance ids taken through `geometry` and `instance` (the renderer's, by the
// load's own).
GlbLoadResult read_result(Reader &rd, const std::vector<uint32_t> &geometry, const std::vector<uint32_t> &instance) {
    GlbLoadResult r;
    r.geometries = rd.pod<uint32_t>();
    r.instances = rd.pod<uint32_t>();
    r.vertices = rd.pod<uint64_t>();
    r.triangles = rd.pod<uint64_t>();
    r.segments = rd.pod<uint64_t>();
    r.feature_edges = rd.pod<uint64_t>();
    r.bounds = rd.pod<std::array<float, 6>>();
    r.node_objects = rd.pod<uint8_t>() != 0;
    r.extras = rd.str();
    r.ada_ext_data = rd.str();
    r.loaded.resize(size_t(rd.pod<uint64_t>()));
    for (GlbGeometry &g : r.loaded) {
        g.geometry = geometry.at(rd.pod<uint32_t>());
        g.instance = instance.at(rd.pod<uint32_t>());
        g.topology = Topology(rd.pod<uint32_t>());
        g.vertex_count = rd.pod<uint32_t>();
        g.vertex_colors = rd.pod<uint8_t>() != 0;
        g.feature_edges = rd.pod<uint8_t>() != 0;
        g.node = rd.pod<int32_t>();
        g.positions = rd.vec<float>();
        g.indices = rd.vec<uint32_t>();
        g.segment_objects = rd.vec<int32_t>();
    }
    r.objects.resize(size_t(rd.pod<uint64_t>()));
    for (GlbObject &o : r.objects) {
        o.id = rd.str();
        o.name = rd.str();
        o.parent = rd.pod<int32_t>();
        o.bounds = rd.pod<std::array<float, 6>>();
        o.triangles = rd.pod<uint32_t>();
        o.segments = rd.vec<std::array<uint32_t, 2>>();
        for (auto &pair : o.segments)
            pair[0] = instance.at(pair[0]);
    }
    return r;
}

GlbLoadResult load_glb_model(GeometrySink &renderer, const tinygltf::Model &model, ObjectTables tables,
                             GlbLoadResult res, const GlbOptions &options) {
    const Mat4 root = root_matrix(options.y_up_to_z_up, options.offset);
    const tinygltf::Scene *scene = default_scene(model);
    const tinygltf::Value no_extras;
    const tinygltf::Value &extras = scene ? scene->extras : no_extras;
    // adapy names the objects in the scene extras; without them the nodes are the objects.
    ObjectTable objects;
    bool adapy = false;
    if (extras.IsObject()) {
        if (!tables.hierarchy.empty() || (extras.Has("id_hierarchy") && extras.Get("id_hierarchy").IsObject())) {
            objects.add_hierarchy(tables.hierarchy.empty() ? hierarchy_from_extras(extras.Get("id_hierarchy"))
                                                           : std::move(tables.hierarchy));
            adapy = true;
        }
        for (const auto &key : extras.Keys())
            adapy |= key.rfind("draw_ranges_", 0) == 0;
    }
    res.node_objects = !adapy;
    std::unique_ptr<AnimationBuilder> animation;
    if (options.animations && !model.animations.empty())
        animation = std::make_unique<AnimationBuilder>(model);
    Batcher batcher(renderer, model, res, options, objects, animation.get());
    Walk walk{batcher, model, extras, tables, objects, res.node_objects, animation.get()};
    walk_nodes(model, scene_roots(model), root, Walk::State{}, walk);
    batcher.finish();
    objects.finish(res);
    if (animation)
        res.animations = animation->finish();
    return res;
}

GlbLoadResult load_into(Renderer &renderer, const tinygltf::Model &model, ObjectTables tables, GlbLoadResult res,
                        const GlbOptions &options, const std::string &name) {
    RendererSink sink(renderer);
    try {
        return with_glb_name(name,
                             [&] { return load_glb_model(sink, model, std::move(tables), std::move(res), options); });
    } catch (...) {
        sink.undo();
        throw;
    }
}

} // namespace

GlbLoadResult load_glb_bytes(Renderer &renderer, std::vector<unsigned char> bytes, const GlbOptions &options,
                             const std::string &name) {
    GlbLoadResult res;
    ObjectTables tables;
    const tinygltf::Model model = parse_glb(std::move(bytes), name, &res, &tables);
    return load_into(renderer, model, std::move(tables), std::move(res), options, name);
}

GlbLoadResult load_glb_span(Renderer &renderer, const unsigned char *bytes, size_t size, const GlbOptions &options,
                            const std::string &name) {
    GlbLoadResult res;
    ObjectTables tables;
    const tinygltf::Model model = parse_glb_span(bytes, size, name, &res, &tables);
    return load_into(renderer, model, std::move(tables), std::move(res), options, name);
}

std::vector<unsigned char> prepare_glb_span(const unsigned char *bytes, size_t size, const GlbOptions &options,
                                            const std::string &name) {
    GlbLoadResult res;
    ObjectTables tables;
    const tinygltf::Model model = parse_glb_span(bytes, size, name, &res, &tables);
    std::vector<unsigned char> out;
    if (options.animations && !model.animations.empty())
        return out; // what plays them is the renderer's: load_glb_span
    out.reserve(size * 2 + 4096);
    PreparedGlbHeader h;
    Writer w{out};
    w.pod(h);
    PreparedSink sink(out);
    res = with_glb_name(name, [&] { return load_glb_model(sink, model, std::move(tables), std::move(res), options); });
    h.geometries = sink.geometries;
    h.instances = uint32_t(sink.instances.size());
    h.tail = out.size();
    w.pod(options);
    for (const auto &[geometry, desc] : sink.instances) {
        w.pod(geometry);
        w.pod(desc);
    }
    write_result(w, res);
    h.size = out.size();
    std::memcpy(out.data(), &h, sizeof h);
    return out;
}

GlbLoadResult load_prepared_glb(Renderer &renderer, const unsigned char *prepared, size_t size, GlbOptions *options) {
    PreparedGlbHeader h;
    if (!prepared || size < sizeof h || (reinterpret_cast<uintptr_t>(prepared) & 7))
        throw std::invalid_argument("adacpp.render: not a prepared GLB");
    std::memcpy(&h, prepared, sizeof h);
    if (h.magic != kPreparedGlbMagic || h.version != kPreparedGlbVersion || h.size != size || h.tail > size ||
        h.tail < sizeof h)
        throw std::invalid_argument("adacpp.render: not a prepared GLB of this build");
    // The tail first, so nothing is added for bytes that end early.
    Reader rd{prepared + h.tail, prepared + size};
    const GlbOptions prepared_with = rd.pod<GlbOptions>();
    std::vector<std::pair<uint32_t, InstanceDesc>> instances(h.instances);
    for (auto &[geometry, desc] : instances) {
        geometry = rd.pod<uint32_t>();
        desc = rd.pod<InstanceDesc>();
        if (geometry >= h.geometries)
            throw std::invalid_argument("adacpp.render: a prepared GLB names a geometry it has not");
    }
    // As the load itself adds them: each geometry, then the instances of it.
    std::vector<uint32_t> geometry(h.geometries), instance(h.instances);
    const unsigned char *at = prepared + sizeof h;
    size_t next = 0;
    uint32_t added = 0;
    try {
        for (uint32_t g = 0; g < h.geometries; ++g, ++added) {
            size_t used = 0;
            geometry[g] = renderer.add_prepared_geometry(at, size_t(prepared + h.tail - at), &used);
            at += used;
            for (; next < instances.size() && instances[next].first == g; ++next) {
                instance[next] = renderer.add_instance(geometry[g]);
                renderer.set_instance(instance[next], instances[next].second);
            }
        }
        if (next != instances.size())
            throw std::invalid_argument("adacpp.render: a prepared GLB's instances are out of order");
        GlbLoadResult res = read_result(rd, geometry, instance);
        if (options)
            *options = prepared_with;
        return res;
    } catch (...) {
        // Refused part way: the renderer is left as it was, so the caller can load the GLB itself instead.
        for (size_t i = 0; i < next; ++i)
            renderer.remove_instance(instance[i]);
        for (uint32_t g = 0; g < added; ++g)
            renderer.remove_geometry(geometry[g]);
        throw;
    }
}

std::array<double, 6> glb_bounds_span(const unsigned char *bytes, size_t size, bool y_up_to_z_up) {
    const tinygltf::Model model = parse_glb_span(bytes, size, "GLB");
    std::array<double, 6> out{3.4e38, 3.4e38, 3.4e38, -3.4e38, -3.4e38, -3.4e38};
    const Mat4 root = root_matrix(y_up_to_z_up, {0, 0, 0});
    with_glb_name("GLB", [&] {
        walk_nodes(model, scene_roots(model), root, 0,
                   [&](int, const tinygltf::Node &n, const Mat4 &, const Mat4 &world, int) {
                       if (n.mesh >= 0)
                           for (const auto &prim : model.meshes[n.mesh].primitives)
                               grow_primitive_bounds(model, prim, world, out.data());
                   });
    });
    return out;
}

std::array<double, 6> glb_bounds_bytes(const std::vector<unsigned char> &bytes, bool y_up_to_z_up) {
    return glb_bounds_span(bytes.data(), bytes.size(), y_up_to_z_up);
}

Camera look_at(const float eye[3], const float target[3], std::array<float, 3> up, float fov_y_deg, float aspect,
               const std::array<float, 6> &bounds) {
    float zc[3] = {eye[0] - target[0], eye[1] - target[1], eye[2] - target[2]};
    normalize(zc);
    float xc[3] = {up[1] * zc[2] - up[2] * zc[1], up[2] * zc[0] - up[0] * zc[2], up[0] * zc[1] - up[1] * zc[0]};
    normalize(xc);
    float yc[3] = {zc[1] * xc[2] - zc[2] * xc[1], zc[2] * xc[0] - zc[0] * xc[2], zc[0] * xc[1] - zc[1] * xc[0]};
    Camera cam{};
    auto &v = cam.view;
    v = {xc[0], yc[0], zc[0], 0, xc[1], yc[1], zc[1], 0, xc[2], yc[2], zc[2], 0, 0, 0, 0, 1};
    v[12] = -(xc[0] * eye[0] + xc[1] * eye[1] + xc[2] * eye[2]);
    v[13] = -(yc[0] * eye[0] + yc[1] * eye[1] + yc[2] * eye[2]);
    v[14] = -(zc[0] * eye[0] + zc[1] * eye[1] + zc[2] * eye[2]);
    constexpr float near_z = 0.05f, far_z = 2000.0f;
    bool beyond = false; // whether the bounding sphere (and half its radius) reaches past far_z
    if (!empty_bounds(bounds)) {
        const auto &b = bounds;
        const float center[3] = {0.5f * (b[0] + b[3]), 0.5f * (b[1] + b[4]), 0.5f * (b[2] + b[5])};
        const float radius = 0.5f * std::hypot(b[3] - b[0], b[4] - b[1], b[5] - b[2]);
        // The view looks along -zc.
        const float depth = zc[0] * (eye[0] - center[0]) + zc[1] * (eye[1] - center[1]) + zc[2] * (eye[2] - center[2]);
        beyond = depth + 1.5f * radius > far_z;
    }
    const float f = 1.0f / std::tan(fov_y_deg * 3.14159265f / 360.0f);
    auto &p = cam.proj;
    p = {};
    p[0] = f / aspect;
    p[5] = f;
    p[11] = -1.0f;
    if (beyond) {
        // The limit of the terms below for a far plane at infinity. The depth buffer is a reversed float one, where
        // depth goes as near / distance: surfaces 2e-7 of their distance apart are told apart whatever near / far is.
        // A finite far would not hold: p[10] is -1 - 2 near / far, and a float near -1 rounds that to steps of 1.2e-7,
        // so with near at 0.05 a far plane at 500000 lands at 419000 and cuts the scene.
        p[10] = -1.0f;
        p[14] = -2.0f * near_z;
    } else {
        p[10] = (far_z + near_z) / (near_z - far_z);
        p[14] = 2.0f * far_z * near_z / (near_z - far_z);
    }
    return cam;
}

Camera frame_bounds(const std::array<float, 6> &bounds, std::array<float, 3> direction, std::array<float, 3> up,
                    float fov_y_deg, float aspect, float margin) {
    const std::array<float, 6> b = empty_bounds(bounds) ? std::array<float, 6>{} : bounds;
    float center[3] = {0.5f * (b[0] + b[3]), 0.5f * (b[1] + b[4]), 0.5f * (b[2] + b[5])};
    const float dx = b[3] - b[0], dy = b[4] - b[1], dz = b[5] - b[2];
    const float radius = std::max(0.5f * std::sqrt(dx * dx + dy * dy + dz * dz), 1e-3f);
    const float fov = fov_y_deg * 3.14159265f / 180.0f;
    const float fov_min = aspect < 1.0f ? 2.0f * std::atan(std::tan(fov * 0.5f) * aspect) : fov;
    const float dist = margin * radius / std::sin(fov_min * 0.5f);

    float d[3] = {direction[0], direction[1], direction[2]};
    normalize(d);
    float eye[3] = {center[0] + d[0] * dist, center[1] + d[1] * dist, center[2] + d[2] * dist};
    // Right-handed look-at: camera z axis points from the target to the eye.
    float zc[3] = {d[0], d[1], d[2]};
    float xc[3] = {up[1] * zc[2] - up[2] * zc[1], up[2] * zc[0] - up[0] * zc[2], up[0] * zc[1] - up[1] * zc[0]};
    normalize(xc);
    float yc[3] = {zc[1] * xc[2] - zc[2] * xc[1], zc[2] * xc[0] - zc[0] * xc[2], zc[0] * xc[1] - zc[1] * xc[0]};
    Camera cam{};
    auto &v = cam.view;
    v = {xc[0], yc[0], zc[0], 0, xc[1], yc[1], zc[1], 0, xc[2], yc[2], zc[2], 0, 0, 0, 0, 1};
    v[12] = -(xc[0] * eye[0] + xc[1] * eye[1] + xc[2] * eye[2]);
    v[13] = -(yc[0] * eye[0] + yc[1] * eye[1] + yc[2] * eye[2]);
    v[14] = -(zc[0] * eye[0] + zc[1] * eye[1] + zc[2] * eye[2]);

    const float near_z = std::max(dist - radius * 1.5f, dist * 1e-3f), far_z = dist + radius * 1.5f;
    const float f = 1.0f / std::tan(fov * 0.5f);
    auto &p = cam.proj;
    p = {};
    p[0] = f / aspect;
    p[5] = f;
    p[10] = (far_z + near_z) / (near_z - far_z);
    p[11] = -1.0f;
    p[14] = 2.0f * far_z * near_z / (near_z - far_z);
    return cam;
}

} // namespace adacpp::render
