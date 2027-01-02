// Damaged GLBs against the renderer's reader (src/render/glb_*.cpp): each has to end in a std::runtime_error that names
// the file and what is wrong, and no valid one may be refused. Every GLB is made here, in memory. No GPU: a load goes
// as far as prepare_glb_span, which is all of it but the upload. Built and registered with ctest by
// src/render/CMakeLists.txt; with -DADACPP_RENDER_SANITIZE=ON (pixi run -e render test-render-sanitized) a read or
// write outside memory that happens to do no harm is found too.
//
// Arguments: none = everything; --list = the names of the cases; a name = that case alone (the code it is about may
//   end the process).
// Environment variables:
//   ADACPP_TEST_FUZZ_SECONDS   change bytes at random for this long, instead of the same few thousand changes every run
//   ADACPP_TEST_SHOW           1: print every error a case gives
//   ADACPP_TEST_FUZZ_SAVE      a file every changed GLB is written to before it is read: the last one after a crash
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <meshoptimizer.h>

#include "glb_animation.h"
#include "glb_batcher.h"
#include "glb_parse.h"
#include "glb_scene.h"
#include "json.hpp"

#ifdef ADACPP_RENDER_DRACO
#include <draco/compression/encode.h>
#include <draco/mesh/triangle_soup_mesh_builder.h>
#endif

// What operator new has given and not got back, how often a thread other than `own` asked, and whether those get
// nothing.
namespace heap {
std::atomic<long> held{0}, elsewhere{0};
std::atomic<bool> only_own{false};
std::atomic<std::thread::id> own;

void *take(size_t bytes) {
    if (own.load() != std::this_thread::get_id()) {
        ++elsewhere;
        if (only_own)
            throw std::bad_alloc();
    }
    void *at = std::malloc(bytes ? bytes : 1);
    if (!at)
        throw std::bad_alloc();
    ++held;
    return at;
}
void give(void *p) noexcept {
    held -= p != nullptr;
    std::free(p);
}
} // namespace heap

void *operator new(size_t bytes) {
    return heap::take(bytes);
}
void *operator new[](size_t bytes) {
    return heap::take(bytes);
}
void operator delete(void *p) noexcept {
    heap::give(p);
}
void operator delete[](void *p) noexcept {
    heap::give(p);
}
void operator delete(void *p, size_t) noexcept {
    heap::give(p);
}
void operator delete[](void *p, size_t) noexcept {
    heap::give(p);
}

using namespace adacpp::render;
using json = nlohmann::json;

namespace {

using Bytes = std::vector<unsigned char>;

int failures = 0, checks = 0;

void check(bool ok, const std::string &what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAILED: %s\n", what.c_str());
    }
}

const char *env(const char *name) {
    return std::getenv(name); // NOLINT(concurrency-mt-unsafe): nothing here changes the environment
}

constexpr int kFloat = 5126, kU32 = 5125, kU16 = 5123, kU8 = 5121;

// A GLB as its document and BIN chunk, to change before bytes() puts it together.
struct Glb {
    json doc = {{"asset", {{"version", "2.0"}}}, {"buffers", json::array({{{"byteLength", 0}}})}};
    Bytes bin;

    int view(const void *data, size_t size, json more = json::object()) {
        bin.resize((bin.size() + 3) & ~size_t(3), 0);
        more["buffer"] = 0;
        more["byteOffset"] = bin.size();
        more["byteLength"] = size;
        const auto *p = static_cast<const unsigned char *>(data);
        bin.insert(bin.end(), p, p + size);
        doc["bufferViews"].push_back(more);
        return int(doc["bufferViews"].size()) - 1;
    }
    int accessor(int view, int component, size_t count, const char *type, json more = json::object()) {
        if (view >= 0)
            more["bufferView"] = view;
        more["componentType"] = component;
        more["count"] = count;
        more["type"] = type;
        doc["accessors"].push_back(more);
        return int(doc["accessors"].size()) - 1;
    }
    template <typename T>
    int data(const std::vector<T> &v, int component, const char *type, int comps, json more = json::object()) {
        return accessor(view(v.data(), v.size() * sizeof(T)), component, v.size() / comps, type, std::move(more));
    }
    Bytes bytes() const {
        json d = doc;
        Bytes b = bin;
        b.resize((b.size() + 3) & ~size_t(3), 0);
        if (d["buffers"].is_array() && !d["buffers"].empty() && d["buffers"][0].value("byteLength", 0) == 0)
            d["buffers"][0]["byteLength"] = b.size();
        std::string text = d.dump();
        text.resize((text.size() + 3) & ~size_t(3), ' ');
        Bytes out;
        auto put = [&](uint32_t v) {
            const auto *p = reinterpret_cast<const unsigned char *>(&v);
            out.insert(out.end(), p, p + 4);
        };
        put(0x46546C67u);
        put(2);
        put(uint32_t(28 + text.size() + b.size()));
        put(uint32_t(text.size()));
        put(0x4E4F534Au);
        out.insert(out.end(), text.begin(), text.end());
        put(uint32_t(b.size()));
        put(0x004E4942u);
        out.insert(out.end(), b.begin(), b.end());
        return out;
    }
};

void put_u32(Bytes &b, size_t at, uint32_t v) {
    std::memcpy(&b.at(at), &v, 4);
}

// A grid of n x n squares, a little bent.
struct Shape {
    std::vector<float> positions, normals;
    std::vector<uint8_t> colors;
    std::vector<uint32_t> indices;
    explicit Shape(int n) {
        for (int j = 0; j <= n; ++j)
            for (int i = 0; i <= n; ++i) {
                positions.insert(positions.end(), {float(i), float(j), 0.25f * float(i * j % 3)});
                normals.insert(normals.end(), {0, 0, 1});
                colors.insert(colors.end(), {uint8_t(i * 20), uint8_t(j * 20), 128, 255});
            }
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                const uint32_t a = j * (n + 1) + i, b = a + 1, c = a + n + 1, d = c + 1;
                indices.insert(indices.end(), {a, b, d, a, d, c});
            }
    }
};

// One node "part" with one mesh: accessors and views 0 POSITION, 1 indices, 2 NORMAL, 3 COLOR_0. Two objects.
void add_scene(Glb &g, size_t index_count) {
    g.doc["meshes"] = json::parse(
        R"([{"primitives":[{"attributes":{"POSITION":0,"NORMAL":2,"COLOR_0":3},"indices":1,"material":0}]}])");
    g.doc["materials"] = json::parse(R"([{"pbrMetallicRoughness":{"baseColorFactor":[1,0,0,1]}}])");
    g.doc["nodes"] = json::parse(R"([{"name":"part","mesh":0}])");
    g.doc["scene"] = 0;
    g.doc["scenes"] = json::parse(
        R"([{"nodes":[0],"extras":{"id_hierarchy":{"1":["first","*"],"2":["second","1"]},"draw_ranges_part":{}}}])");
    g.doc["scenes"][0]["extras"]["draw_ranges_part"] = {{"1", {0, 3}}, {"2", {3, index_count - 3}}};
}

Bytes pack_triangles(const std::vector<uint32_t> &indices, size_t vertices) {
    Bytes out(meshopt_encodeIndexBufferBound(indices.size(), vertices));
    out.resize(meshopt_encodeIndexBuffer(out.data(), out.size(), indices.data(), indices.size()));
    return out;
}

// `coded`: the triangles as they come out of meshopt's TRIANGLES codec, which may start one at another corner.
Glb plain(int n = 2, bool coded = false) {
    Shape s(n);
    if (coded) {
        const Bytes code = pack_triangles(s.indices, s.positions.size() / 3);
        check(meshopt_decodeIndexBuffer(s.indices.data(), s.indices.size(), 4, code.data(), code.size()) == 0,
              "the triangles are coded");
    }
    Glb g;
    g.data(s.positions, kFloat, "VEC3", 3);
    g.data(s.indices, kU32, "SCALAR", 1);
    g.data(s.normals, kFloat, "VEC3", 3);
    g.data(s.colors, kU8, "VEC4", 4, {{"normalized", true}});
    add_scene(g, s.indices.size());
    return g;
}

// The same with every view compressed: views 0 and 2 ATTRIBUTES (byteStride 12), 1 TRIANGLES or INDICES, 3 ATTRIBUTES
// (byteStride 4). All decode into buffer 1, a fallback buffer without data.
struct Packed {
    Bytes data;
    int stride;
    size_t count;
    const char *mode;
    const char *filter = "NONE";
};

Bytes pack_vertices(const void *v, size_t count, size_t stride) {
    Bytes out(meshopt_encodeVertexBufferBound(count, stride));
    out.resize(meshopt_encodeVertexBuffer(out.data(), out.size(), v, count, stride));
    return out;
}

void add_packed(Glb &g, const std::vector<Packed> &views, const char *ext) {
    size_t at = 0;
    for (const Packed &p : views) {
        json mx = {{"byteStride", p.stride}, {"count", p.count}, {"mode", p.mode}, {"filter", p.filter}};
        const int v = g.view(p.data.data(), p.data.size());
        json &view = g.doc["bufferViews"][v];
        for (const char *key : {"buffer", "byteOffset", "byteLength"})
            mx[key] = view[key];
        view = {{"buffer", 1}, {"byteOffset", at}, {"byteLength", p.stride * p.count}, {"extensions", {{ext, mx}}}};
        at += (p.stride * p.count + 3) & ~size_t(3);
    }
    g.doc["buffers"].push_back({{"byteLength", at}, {"extensions", {{ext, {{"fallback", true}}}}}});
    g.doc["extensionsUsed"] = {ext};
    g.doc["extensionsRequired"] = {ext};
}

Glb packed(int n = 2, const char *index_mode = "TRIANGLES", const char *ext = "EXT_meshopt_compression") {
    const Shape s(n);
    const size_t nv = s.positions.size() / 3, ni = s.indices.size();
    Bytes index;
    if (index_mode == std::string("TRIANGLES")) {
        index = pack_triangles(s.indices, nv);
    } else {
        index.resize(meshopt_encodeIndexSequenceBound(ni, nv));
        index.resize(meshopt_encodeIndexSequence(index.data(), index.size(), s.indices.data(), ni));
    }
    Glb g;
    add_packed(g,
               {{pack_vertices(s.positions.data(), nv, 12), 12, nv, "ATTRIBUTES"},
                {index, 4, ni, index_mode},
                {pack_vertices(s.normals.data(), nv, 12), 12, nv, "ATTRIBUTES"},
                {pack_vertices(s.colors.data(), nv, 4), 4, nv, "ATTRIBUTES"}},
               ext);
    g.accessor(0, kFloat, nv, "VEC3");
    g.accessor(1, kU32, ni, "SCALAR");
    g.accessor(2, kFloat, nv, "VEC3");
    g.accessor(3, kU8, nv, "VEC4", {{"normalized", true}});
    add_scene(g, ni);
    return g;
}

json &mx(Glb &g, int view) {
    return g.doc["bufferViews"][view]["extensions"]["EXT_meshopt_compression"];
}

#ifdef ADACPP_RENDER_DRACO
Glb draco_glb(int method = draco::MESH_EDGEBREAKER_ENCODING) {
    const Shape s(6);
    draco::TriangleSoupMeshBuilder builder;
    builder.Start(int(s.indices.size() / 3));
    const int att = builder.AddAttribute(draco::GeometryAttribute::POSITION, 3, draco::DT_FLOAT32);
    for (size_t f = 0; f < s.indices.size() / 3; ++f)
        builder.SetAttributeValuesForFace(att, draco::FaceIndex(uint32_t(f)), &s.positions[s.indices[f * 3] * 3],
                                          &s.positions[s.indices[f * 3 + 1] * 3],
                                          &s.positions[s.indices[f * 3 + 2] * 3]);
    const std::unique_ptr<draco::Mesh> mesh = builder.Finalize();
    draco::Encoder encoder;
    encoder.SetAttributeQuantization(draco::GeometryAttribute::POSITION, 14);
    encoder.SetEncodingMethod(method);
    draco::EncoderBuffer encoded;
    check(encoder.EncodeMeshToBuffer(*mesh, &encoded).ok(), "the Draco data is made");
    Glb g;
    g.view(encoded.data(), encoded.size());
    g.accessor(-1, kFloat, mesh->num_points(), "VEC3");
    g.accessor(-1, kU32, mesh->num_faces() * 3, "SCALAR");
    add_scene(g, mesh->num_faces() * 3);
    json &prim = g.doc["meshes"][0]["primitives"][0];
    prim["attributes"] = {{"POSITION", 0}};
    prim["extensions"]["KHR_draco_mesh_compression"] = {
        {"bufferView", 0}, {"attributes", {{"POSITION", mesh->attribute(att)->unique_id()}}}};
    g.doc["extensionsUsed"] = {"KHR_draco_mesh_compression"};
    g.doc["extensionsRequired"] = {"KHR_draco_mesh_compression"};
    return g;
}
#endif

Glb animated() {
    Glb g = plain();
    const int times = g.data(std::vector<float>{0, 1, 2}, kFloat, "SCALAR", 1);
    const int moves = g.data(std::vector<float>{0, 0, 0, 1, 0, 0, 2, 0, 0}, kFloat, "VEC3", 3);
    g.doc["animations"] =
        json::array({{{"channels", json::array({{{"sampler", 0}, {"target", {{"node", 0}, {"path", "translation"}}}}})},
                      {"samplers", json::array({{{"input", times}, {"output", moves}}})}}});
    return g;
}

Glb textured() {
    Glb g = plain();
    const std::array<unsigned char, 8> pixels{0x89, 'P', 'N', 'G', 13, 10, 26, 10};
    const int v = g.view(pixels.data(), pixels.size());
    g.doc["images"] = json::array({{{"bufferView", v}, {"mimeType", "image/png"}}});
    g.doc["textures"] = json::array({{{"source", 0}}});
    return g;
}

const char *kName = "made.glb";

// Everything of a load that needs no device, and the box read from the vertices.
Bytes read(const Bytes &glb) {
    GlbOptions o;
    o.feature_edge_angle_deg = 30;
    o.section_caps = true;
    o.keep_positions = true;
    // A copy of its own, so the sanitizer sees the first byte past the end.
    const std::unique_ptr<unsigned char[]> own(new unsigned char[glb.size()]);
    std::copy(glb.begin(), glb.end(), own.get());
    return prepare_glb_span(own.get(), glb.size(), o, kName);
}

void read_animations(const Bytes &glb) {
    const tinygltf::Model model = detail::parse_glb_span(glb.data(), glb.size(), kName);
    detail::with_glb_name(kName, [&] {
        detail::AnimationBuilder builder(model);
        for (size_t n = 0; n < model.nodes.size(); ++n)
            builder.add_node(model.nodes[n], int(n), -1, detail::kIdentity);
        float box[6] = {0, 0, 0, 1, 1, 1}, out[6] = {0, 0, 0, 0, 0, 0};
        if (!model.nodes.empty())
            builder.grow(out, 0, box);
        builder.finish();
    });
}

using Reader = std::function<void(const Bytes &)>;

void refused(
    const std::string &name, const Bytes &glb, const std::vector<std::string> &says,
    const Reader &reader = [](const Bytes &b) { read(b); }) {
    std::string got = "nothing was thrown";
    bool right_type = false;
    try {
        reader(glb);
    } catch (const std::runtime_error &e) {
        got = e.what();
        right_type = true;
    } catch (const std::exception &e) {
        got = std::string("not a runtime_error: ") + e.what();
    }
    bool ok = right_type && got.rfind("adacpp.render: failed to read ", 0) == 0;
    for (const std::string &s : says)
        ok &= got.find(s) != std::string::npos;
    std::string expected;
    for (const std::string &s : says)
        expected += " \"" + s + "\"";
    check(ok, name + ": expected an error with" + expected + ", got: " + got);
    if (env("ADACPP_TEST_SHOW"))
        std::printf("%-34s %s\n", name.c_str(), got.c_str());
}

// The geometries of a prepared load as they would be uploaded, segments among them: what is between its header and
// the offset the header has at byte 16 (PreparedGlbHeader). What follows has structs with unset padding.
Bytes geometries(const Bytes &glb) {
    const Bytes prepared = read(glb);
    uint64_t tail = 0;
    std::memcpy(&tail, prepared.data() + 16, 8);
    return {prepared.begin() + 32, prepared.begin() + std::ptrdiff_t(tail)};
}

void same(const std::string &name, const Bytes &glb, const Bytes &as) {
    try {
        check(geometries(glb) == geometries(as), name + ": read differently");
        check(glb_bounds_bytes(glb) == glb_bounds_bytes(as), name + ": another box");
    } catch (const std::exception &e) {
        check(false, name + ": refused: " + e.what());
    }
}

struct Case {
    std::string name;
    std::function<void(const std::string &)> run;
};

// A plain GLB with `change` made to it is refused with an error that has all of `says` in it.
Case plain_fault(const char *name, const std::function<void(Glb &)> &change, const std::vector<std::string> &says) {
    return {name, [=](const std::string &n) {
                Glb g = plain();
                change(g);
                refused(n, g.bytes(), says);
            }};
}
Case packed_fault(const char *name, const std::function<void(Glb &)> &change, const std::vector<std::string> &says) {
    return {name, [=](const std::string &n) {
                Glb g = packed();
                change(g);
                refused(n, g.bytes(), says);
            }};
}

json &accessor(Glb &g, int i) {
    return g.doc["accessors"][i];
}
json &view(Glb &g, int i) {
    return g.doc["bufferViews"][i];
}
json &primitive(Glb &g) {
    return g.doc["meshes"][0]["primitives"][0];
}

std::vector<Case> cases() {
    constexpr uint64_t kMax = UINT64_MAX;
    std::vector<Case> c;
    // Accessors, their views and buffers.
    c.push_back(plain_fault("index_past_vertices",
                            [](Glb &g) { put_u32(g.bin, view(g, 1)["byteOffset"], 4'000'000'000u); },
                            {"node 0, mesh 0", "index (4000000000)", "vertex count (9)"}));
    c.push_back(plain_fault("index_just_past_vertices", [](Glb &g) { put_u32(g.bin, view(g, 1)["byteOffset"], 9); },
                            {"index (9)", "vertex count (9)"}));
    c.push_back(plain_fault("accessor_count", [](Glb &g) { accessor(g, 0)["count"] = 1'000'000; },
                            {"accessor 0", "past its bufferView"}));
    c.push_back(plain_fault("index_count", [](Glb &g) { accessor(g, 1)["count"] = 100'000'000; },
                            {"accessor 1", "past its bufferView"}));
    if constexpr (sizeof(size_t) > 4) { // tinygltf keeps the lower 32 bits elsewhere, and those are checked
        c.push_back(plain_fault("count_overflows", [](Glb &g) { accessor(g, 0)["count"] = (uint64_t(1) << 62) + 1; },
                                {"accessor 0"}));
        c.push_back(plain_fault("index_count_overflows",
                                [](Glb &g) { accessor(g, 1)["count"] = (uint64_t(1) << 62) + 1; }, {"accessor 1"}));
    }
    c.push_back(plain_fault("accessor_offset", [](Glb &g) { accessor(g, 2)["byteOffset"] = 100'000'000; },
                            {"accessor 2", "past its bufferView"}));
    c.push_back(
        plain_fault("accessor_offset_wraps", [](Glb &g) { accessor(g, 2)["byteOffset"] = kMax - 63; }, {"accessor 2"}));
    c.push_back(plain_fault("view_offset", [](Glb &g) { view(g, 0)["byteOffset"] = 100'000'000; },
                            {"bufferView 0, buffer 0", "offset 100000000"}));
    c.push_back(plain_fault("view_length",
                            [](Glb &g) {
                                view(g, 0)["byteLength"] = 100'000'000;
                                accessor(g, 0)["count"] = 8'000'000;
                            },
                            {"bufferView 0, buffer 0", "length 100000000"}));
    c.push_back(plain_fault("view_range_wraps",
                            [](Glb &g) {
                                view(g, 0)["byteOffset"] = kMax - 1023;
                                view(g, 0)["byteLength"] = 2048;
                            },
                            {"bufferView 0, buffer 0"}));
    c.push_back(
        plain_fault("buffer_number", [](Glb &g) { view(g, 0)["buffer"] = 5; }, {"bufferView 0 is in buffer 5, of 1"}));
    c.push_back(plain_fault("buffer_number_negative", [](Glb &g) { view(g, 0)["buffer"] = -1; },
                            {"bufferView 0 is in buffer -1"}));
    c.push_back(plain_fault("view_number", [](Glb &g) { accessor(g, 0)["bufferView"] = 9; },
                            {"accessor 0", "bufferView 9 is named, of 4"}));
    c.push_back(plain_fault("accessor_number", [](Glb &g) { primitive(g)["attributes"]["POSITION"] = 42; },
                            {"accessor 42 is named, of 4"}));
    c.push_back(plain_fault("accessor_number_negative", [](Glb &g) { primitive(g)["attributes"]["NORMAL"] = -3; },
                            {"accessor -3 is named"}));
    c.push_back(plain_fault("no_buffer_view", [](Glb &g) { accessor(g, 0).erase("bufferView"); },
                            {"accessor 0", "no bufferView"}));
    c.push_back(plain_fault("stride_below_element", [](Glb &g) { view(g, 0)["byteStride"] = 8; },
                            {"accessor 0", "byteStride"}));
    c.push_back(plain_fault("component_type_unknown", [](Glb &g) { accessor(g, 0)["componentType"] = 5127; },
                            {"accessor 0", "component type 5127"}));
    c.push_back(plain_fault("position_type", [](Glb &g) { accessor(g, 0)["componentType"] = kU32; },
                            {"accessor 0", "component type 5125"}));
    c.push_back(plain_fault("index_type", [](Glb &g) { accessor(g, 1)["componentType"] = kFloat; },
                            {"accessor 1", "component type 5126"}));
    c.push_back(plain_fault("index_not_scalar",
                            [](Glb &g) {
                                accessor(g, 1)["type"] = "VEC2";
                                accessor(g, 1)["count"] = 12;
                            },
                            {"accessor 1", "not SCALAR"}));
    c.push_back(plain_fault("fewer_normals", [](Glb &g) { accessor(g, 2)["count"] = 1; },
                            {"NORMAL has 1 elements for 9 vertices"}));
    c.push_back(plain_fault("fewer_colors", [](Glb &g) { accessor(g, 3)["count"] = 1; },
                            {"COLOR_0 has 1 elements for 9 vertices"}));
    c.push_back(
        plain_fault("indices_without_vertices", [](Glb &g) { accessor(g, 0)["count"] = 0; }, {"vertex count (0)"}));
    c.push_back(
        plain_fault("material_number", [](Glb &g) { primitive(g)["material"] = 3; }, {"material 3 is named, of 1"}));
    c.push_back(plain_fault("image_view",
                            [](Glb &g) {
                                g.doc["images"] = json::array({{{"bufferView", 3}, {"mimeType", "image/png"}}});
                                view(g, 3)["byteOffset"] = kMax - 7;
                            },
                            {"image 0", "bufferView runs past"}));
    c.push_back({"buffer_without_bytes", [](const std::string &n) {
                     Bytes b = plain().bytes();
                     const std::string text(b.begin(), b.end());
                     const size_t at = text.find("\"buffers\":[{\"byteLength\":") + 25;
                     for (size_t i = at; b[i] >= '0' && b[i] <= '9'; ++i)
                         b[i] = i == at ? '0' : ' ';
                     refused(n, b, {"a buffer has a byteLength of 0"});
                 }});
    // The scene.
    c.push_back(
        plain_fault("mesh_number", [](Glb &g) { g.doc["nodes"][0]["mesh"] = 8; }, {"node 0 names mesh 8, of 1"}));
    c.push_back(plain_fault("child_number", [](Glb &g) { g.doc["nodes"][0]["children"] = {12}; },
                            {"node 0 names node 12, of 1"}));
    c.push_back(plain_fault("child_number_negative", [](Glb &g) { g.doc["nodes"][0]["children"] = {-2}; },
                            {"node 0 names node -2"}));
    c.push_back(plain_fault("scene_node_number", [](Glb &g) { g.doc["scenes"][0]["nodes"] = {12}; },
                            {"the scene names node 12, of 1"}));
    c.push_back(plain_fault("default_scene", [](Glb &g) { g.doc["scene"] = 4; }, {"scene 4 is the default, of 1"}));
    auto cycle = [](Glb &g) { g.doc["nodes"] = json::parse(R"([{"mesh":0,"children":[1]},{"children":[0]}])"); };
    c.push_back(plain_fault("nodes_in_a_cycle", cycle, {"node 0 is its own ancestor (a child of node 1)"}));
    c.push_back(plain_fault("node_in_itself", [](Glb &g) { g.doc["nodes"][0]["children"] = {0}; },
                            {"node 0 is its own ancestor"}));
    c.push_back(plain_fault("cycle_without_scenes",
                            [=](Glb &g) {
                                cycle(g);
                                g.doc["nodes"].push_back({{"mesh", 0}});
                                g.doc.erase("scenes");
                                g.doc.erase("scene");
                            },
                            {"node 0 is its own ancestor"}));
    c.push_back({"cycle_in_the_box", [=](const std::string &n) {
                     Glb g = plain();
                     cycle(g);
                     refused(n, g.bytes(), {"node 0 is its own ancestor"}, [](const Bytes &b) { glb_bounds_bytes(b); });
                 }});
    auto doubling = [](Glb &g) {
        json nodes = json::array();
        for (int i = 0; i < 60; ++i)
            nodes.push_back({{"children", {i + 1, i + 1}}});
        nodes.push_back({{"name", "part"}});
        g.doc["nodes"] = nodes;
    };
    c.push_back(plain_fault("nodes_doubling", doubling, {"nodes with several parents"}));
    c.push_back({"nodes_doubling_in_the_box", [=](const std::string &n) {
                     Glb g = plain();
                     doubling(g);
                     refused(n, g.bytes(), {"nodes with several parents"}, [](const Bytes &b) { glb_bounds_bytes(b); });
                 }});
    c.push_back(plain_fault("draw_ranges_overlap",
                            [](Glb &g) {
                                json ranges = json::object();
                                for (int i = 0; i < 1000; ++i)
                                    ranges[std::to_string(i)] = {0, 24};
                                g.doc["scenes"][0]["extras"]["draw_ranges_part"] = ranges;
                            },
                            {"node 0, mesh 0", "draw ranges cover the 24 indices more than 64 times"}));
    // Text nested so deep that reading it by recursion ends the stack. Put in as text: writing it recurses too.
    for (const char *key : {"extras", "extensions"})
        c.push_back({std::string("deep_") + key, [=](const std::string &n) {
                         Glb g = plain();
                         g.doc["asset"][key] = {{"x", "HERE"}};
                         Bytes b = g.bytes();
                         std::string text(b.begin() + 20, b.begin() + 20 + b[12] + b[13] * 256);
                         text.replace(text.find("\"HERE\""), 6, std::string(400'000, '[') + std::string(400'000, ']'));
                         text.resize((text.size() + 3) & ~size_t(3), ' ');
                         Bytes out(b.begin(), b.begin() + 20);
                         put_u32(out, 12, uint32_t(text.size()));
                         out.insert(out.end(), text.begin(), text.end());
                         out.insert(out.end(), b.begin() + 20 + b[12] + b[13] * 256, b.end());
                         put_u32(out, 8, uint32_t(out.size()));
                         refused(n, out, {"nests deeper than 200 levels"});
                     }});
    // The container.
    c.push_back({"json_length", [](const std::string &n) {
                     Bytes b = packed().bytes();
                     put_u32(b, 12, 0xFFFFFFF0u);
                     refused(n, b, {});
                 }});
    c.push_back({"bin_length", [](const std::string &n) {
                     Bytes b = packed().bytes();
                     put_u32(b, 20 + b[12] + b[13] * 256, 0x10000000u);
                     refused(n, b, {"BIN chunk (268435456 bytes) runs past the end"});
                 }});
    // Compressed views.
    c.push_back(packed_fault("meshopt_buffer_number", [](Glb &g) { view(g, 0)["buffer"] = 1'000'000; },
                             {"bufferView 0", "of 2"}));
    c.push_back(packed_fault("meshopt_view_offset", [](Glb &g) { view(g, 0)["byteOffset"] = 50'000'000; },
                             {"bufferView 0", "offset 50000000"}));
    c.push_back(packed_fault("meshopt_view_offset_wraps", [](Glb &g) { view(g, 0)["byteOffset"] = kMax - 4095; },
                             {"bufferView 0"}));
    c.push_back(packed_fault("meshopt_past_its_buffer", [](Glb &g) { g.doc["buffers"][1]["byteLength"] = 16; },
                             {"bufferView 0", "buffer 16 bytes"}));
    c.push_back({"meshopt_writes_outside", [](const std::string &n) {
                     // Data that decodes well, into a buffer that says it is a fraction of the size.
                     Glb g = packed(60);
                     g.doc["buffers"][1]["byteLength"] = 64;
                     refused(n, g.bytes(), {"bufferView 0", "buffer 64 bytes"});
                 }});
    c.push_back(packed_fault("meshopt_count", [](Glb &g) { mx(g, 0)["count"] = 300'000'000; },
                             {"bufferView 0", "count 300000000"}));
    c.push_back(packed_fault("meshopt_count_overflows", [](Glb &g) { mx(g, 1)["count"] = uint64_t(3) << 61; },
                             {"bufferView 1"}));
    c.push_back(packed_fault("meshopt_source_offset", [](Glb &g) { mx(g, 0)["byteOffset"] = 100'000'000; },
                             {"bufferView 0", "past the end of the BIN chunk"}));
    c.push_back(packed_fault("meshopt_source_wraps",
                             [](Glb &g) { mx(g, 0)["byteOffset"] = kMax - mx(g, 0)["byteLength"].get<uint64_t>() + 1; },
                             {"bufferView 0", "past the end of the BIN chunk"}));
    c.push_back(packed_fault("meshopt_source_buffer", [](Glb &g) { mx(g, 0)["buffer"] = 1; },
                             {"bufferView 0", "only buffer 0"}));
    c.push_back(packed_fault("meshopt_no_fallback", [](Glb &g) { g.doc["buffers"][1].erase("extensions"); },
                             {"bufferView 0", "not a fallback buffer"}));
    for (const int stride : {0, 6, 260})
        c.push_back(packed_fault(
            ("meshopt_stride_" + std::to_string(stride)).c_str(), [=](Glb &g) { mx(g, 0)["byteStride"] = stride; },
            {"bufferView 0", "byteStride " + std::to_string(stride) + " is not valid for mode ATTRIBUTES"}));
    c.push_back(packed_fault("meshopt_index_stride", [](Glb &g) { mx(g, 1)["byteStride"] = 8; },
                             {"bufferView 1", "byteStride 8 is not valid for mode TRIANGLES"}));
    c.push_back(packed_fault("meshopt_triangle_count", [](Glb &g) { mx(g, 1)["count"] = 23; },
                             {"bufferView 1", "not a multiple of 3"}));
    c.push_back(packed_fault("meshopt_mode", [](Glb &g) { mx(g, 1)["mode"] = "STRIPS"; },
                             {"bufferView 1", "unknown meshopt mode 'STRIPS'"}));
    c.push_back(packed_fault("meshopt_filter", [](Glb &g) { mx(g, 0)["filter"] = "ROUND"; },
                             {"bufferView 0", "filter 'ROUND'"}));
    for (const char *filter : {"OCTAHEDRAL", "QUATERNION", "COLOR"})
        c.push_back(packed_fault((std::string("meshopt_stride_of_") + filter).c_str(),
                                 [=](Glb &g) { mx(g, 2)["filter"] = filter; },
                                 {"bufferView 2", std::string("filter '") + filter + "' is not valid"}));
    c.push_back(packed_fault("meshopt_filter_of_indices", [](Glb &g) { mx(g, 1)["filter"] = "EXPONENTIAL"; },
                             {"bufferView 1", "filter 'EXPONENTIAL' is not valid"}));
    c.push_back(packed_fault("meshopt_data", [](Glb &g) { g.bin[mx(g, 0)["byteOffset"].get<size_t>()] = 0; },
                             {"bufferView 0", "meshopt decode failed (ATTRIBUTES)"}));
    c.push_back(packed_fault("meshopt_view_without_data", [](Glb &g) { view(g, 2).erase("extensions"); },
                             {"accessor 2", "past its bufferView"}));
    // Animations.
    c.push_back({"animation_times", [](const std::string &n) {
                     Glb g = animated();
                     accessor(g, 4)["count"] = 100'000'000;
                     refused(n, g.bytes(), {"accessor 4", "past its bufferView"}, read_animations);
                 }});
    c.push_back({"animation_accessor_number", [](const std::string &n) {
                     Glb g = animated();
                     g.doc["animations"][0]["samplers"][0]["output"] = 77;
                     refused(n, g.bytes(), {"accessor 77 is named, of 6"}, read_animations);
                 }});
#ifdef ADACPP_RENDER_DRACO
    auto draco_fault = [&](const char *name, const std::function<void(Glb &)> &change,
                           const std::vector<std::string> &says) {
        c.push_back({name, [=](const std::string &n) {
                         Glb g = draco_glb();
                         change(g);
                         refused(n, g.bytes(), says);
                     }});
    };
    auto ext = [](Glb &g) -> json & { return primitive(g)["extensions"]["KHR_draco_mesh_compression"]; };
    draco_fault("draco_view_number", [=](Glb &g) { ext(g)["bufferView"] = 3; }, {"bufferView 3 is named, of 1"});
    draco_fault("draco_view_offset", [](Glb &g) { view(g, 0)["byteOffset"] = 100'000'000; },
                {"bufferView 0, buffer 0"});
    draco_fault("draco_view_wraps", [](Glb &g) { view(g, 0)["byteOffset"] = kMax - 7; }, {"bufferView 0, buffer 0"});
    draco_fault("draco_attribute", [=](Glb &g) { ext(g)["attributes"]["POSITION"] = 9; },
                {"Draco data has no POSITION"});
    draco_fault("draco_cut_short", [](Glb &g) { view(g, 0)["byteLength"] = 40; }, {"Draco decode failed"});
#endif
    return c;
}

// Valid, or away from the format in a way that has always been drawn: read as the plain GLB is.
void test_accepted() {
    const Shape s(2);
    const Bytes reference = plain().bytes(), coded = plain(2, true).bytes();
    const size_t nv = s.positions.size() / 3;

    same("meshopt, TRIANGLES", packed().bytes(), coded);
    same("meshopt, INDICES", packed(2, "INDICES").bytes(), reference);
    {
        Glb g = packed(2, "TRIANGLES", "KHR_meshopt_compression");
        same("meshopt, by its other name", g.bytes(), coded);
        Glb big = packed(80), as = plain(80, true);
        same("meshopt, larger", big.bytes(), as.bytes());
    }
    {
        // Interleaved: positions, normals and colours every 28 bytes, the last without padding behind it.
        Bytes data;
        for (size_t v = 0; v < nv; ++v) {
            const auto *p = reinterpret_cast<const unsigned char *>(&s.positions[v * 3]);
            const auto *q = reinterpret_cast<const unsigned char *>(&s.normals[v * 3]);
            data.insert(data.end(), p, p + 12);
            data.insert(data.end(), q, q + 12);
            data.insert(data.end(), &s.colors[v * 4], &s.colors[v * 4] + 4);
        }
        Glb g;
        const int at = g.view(data.data(), data.size(), {{"byteStride", 28}});
        g.accessor(at, kFloat, nv, "VEC3");
        const int indices = g.view(s.indices.data(), s.indices.size() * 4);
        g.accessor(indices, kU32, s.indices.size(), "SCALAR");
        g.accessor(at, kFloat, nv, "VEC3", {{"byteOffset", 12}});
        g.accessor(at, kU8, nv, "VEC4", {{"byteOffset", 24}, {"normalized", true}});
        add_scene(g, s.indices.size());
        same("byteStride", g.bytes(), reference);
    }
    for (const int type : {kU16, kU8, 5124}) {
        Glb g = plain();
        if (type == kU16)
            g.data(std::vector<uint16_t>(s.indices.begin(), s.indices.end()), type, "SCALAR", 1);
        else if (type == kU8)
            g.data(std::vector<uint8_t>(s.indices.begin(), s.indices.end()), type, "SCALAR", 1);
        else
            g.data(s.indices, type, "SCALAR", 1); // signed: not allowed, but the same bits
        primitive(g)["indices"] = 4;
        same("indices of type " + std::to_string(type), g.bytes(), reference);
    }
    {
        Glb g = plain();
        g.accessor(-1, kFloat, 0, "VEC3");
        g.accessor(77, kFloat, 1'000'000, "VEC3");
        view(g, g.view(s.colors.data(), 4))["byteLength"] = 1'000'000;
        g.doc["skins"] = json::array({{{"joints", {55}}}});
        g.doc["nodes"][0]["skin"] = 9;
        g.doc["nodes"][0]["camera"] = 9;
        same("damage in what nothing draws", g.bytes(), reference);
    }
    {
        Glb g = plain();
        accessor(g, 2)["count"] = 0;
        Glb as = plain();
        primitive(as)["attributes"].erase("NORMAL");
        same("empty normals", g.bytes(), as.bytes());
        // An empty primitive beside a full one.
        Glb h = plain();
        const int none = h.accessor(-1, kFloat, 0, "VEC3");
        h.doc["meshes"].push_back({{"primitives", json::array({{{"attributes", {{"POSITION", none}}}}})}});
        h.doc["nodes"].push_back({{"mesh", 1}});
        h.doc["scenes"][0]["nodes"].push_back(1);
        check(!read(h.bytes()).empty(), "an empty primitive is accepted");
    }
    {
        // An offset that is no multiple of 4: every compressed view moved one byte on.
        Glb g = packed();
        for (int v = 0; v < 4; ++v)
            view(g, v)["byteOffset"] = view(g, v)["byteOffset"].get<int>() + 1;
        g.doc["buffers"][1]["byteLength"] = 100'000;
        same("meshopt at an odd offset", g.bytes(), coded);
    }
    {
        // Normals as OCTAHEDRAL and colours as COLOR against the values those filters decode to; positions as
        // EXPONENTIAL, which are exact with 24 bits.
        std::vector<float> unit;
        for (size_t v = 0; v < nv; ++v)
            unit.insert(unit.end(), {0.6f, 0.0f, 0.8f, 0.0f});
        std::vector<float> rgba;
        rgba.reserve(s.colors.size());
        for (const uint8_t v : s.colors)
            rgba.push_back(float(v) / 255.0f);
        std::vector<int8_t> oct(nv * 4);
        std::vector<int16_t> quat(nv * 4);
        std::vector<uint32_t> exponential(nv * 3);
        std::vector<uint8_t> color(nv * 4);
        meshopt_encodeFilterOct(oct.data(), nv, 4, 8, unit.data());
        meshopt_encodeFilterQuat(quat.data(), nv, 8, 16, unit.data());
        meshopt_encodeFilterExp(exponential.data(), nv, 12, 24, s.positions.data(), meshopt_EncodeExpSeparate);
        meshopt_encodeFilterColor(color.data(), nv, 4, 8, rgba.data());
        const Bytes index = pack_triangles(s.indices, nv);
        std::vector<uint32_t> triangles(s.indices.size());
        meshopt_decodeIndexBuffer(triangles.data(), triangles.size(), 4, index.data(), index.size());
        for (const bool quaternion : {false, true}) {
            Glb g;
            const Packed normals = quaternion
                                       ? Packed{pack_vertices(quat.data(), nv, 8), 8, nv, "ATTRIBUTES", "QUATERNION"}
                                       : Packed{pack_vertices(oct.data(), nv, 4), 4, nv, "ATTRIBUTES", "OCTAHEDRAL"};
            add_packed(g,
                       {{pack_vertices(exponential.data(), nv, 12), 12, nv, "ATTRIBUTES", "EXPONENTIAL"},
                        {index, 4, s.indices.size(), "TRIANGLES"},
                        normals,
                        {pack_vertices(color.data(), nv, 4), 4, nv, "ATTRIBUTES", "COLOR"}},
                       "KHR_meshopt_compression");
            g.accessor(0, kFloat, nv, "VEC3");
            g.accessor(1, kU32, s.indices.size(), "SCALAR");
            g.accessor(2, quaternion ? 5122 : 5120, nv, "VEC4", {{"normalized", true}});
            g.accessor(3, kU8, nv, "VEC4", {{"normalized", true}});
            add_scene(g, s.indices.size());

            auto o = oct;
            auto q = quat;
            auto e = exponential;
            auto k = color;
            meshopt_decodeFilterOct(o.data(), nv, 4);
            meshopt_decodeFilterQuat(q.data(), nv, 8);
            meshopt_decodeFilterExp(e.data(), nv, 12);
            meshopt_decodeFilterColor(k.data(), nv, 4);
            Glb as;
            as.data(e, kFloat, "VEC3", 3);
            as.data(triangles, kU32, "SCALAR", 1);
            if (quaternion)
                as.data(q, 5122, "VEC4", 4, {{"normalized", true}});
            else
                as.data(o, 5120, "VEC4", 4, {{"normalized", true}});
            as.data(k, kU8, "VEC4", 4, {{"normalized", true}});
            add_scene(as, s.indices.size());
            same(quaternion ? "meshopt filters, QUATERNION" : "meshopt filters, OCTAHEDRAL", g.bytes(), as.bytes());
            check(std::memcmp(e.data(), s.positions.data(), nv * 12) == 0, "EXPONENTIAL gives the positions back");
        }
    }
    {
        // One mesh under two nodes, and one node under two parents: a tree with a copy of the node instead.
        Glb g = plain(), as = plain();
        g.doc["nodes"] =
            json::parse(R"([{"children":[2]},{"children":[2],"translation":[5,0,0]},{"name":"part","mesh":0}])");
        g.doc["scenes"][0]["nodes"] = {0, 1};
        as.doc["nodes"] = json::parse(R"([{"name":"part","mesh":0},{"name":"part","mesh":0,"translation":[5,0,0]}])");
        as.doc["scenes"][0]["nodes"] = {0, 1};
        same("a node with two parents", g.bytes(), as.bytes());
    }
    {
        // Without scenes every node is drawn once, where its parents put it.
        Glb g = plain(), as = plain();
        for (Glb *x : {&g, &as}) {
            x->doc["nodes"] = json::parse(R"([{"mesh":0},{"translation":[5,0,0],"children":[0]}])");
            x->doc["scenes"] = json::parse(R"([{"nodes":[1]}])");
        }
        g.doc.erase("scenes");
        g.doc.erase("scene");
        same("no scenes", g.bytes(), as.bytes());
    }
    for (const bool scenes : {true, false}) {
        // A chain of 50 000 nodes, the last one drawn.
        Glb g = plain();
        json nodes = json::array();
        for (int i = 0; i < 50'000; ++i)
            nodes.push_back({{"children", {i + 1}}});
        nodes.push_back({{"name", "part"}, {"mesh", 0}});
        g.doc["nodes"] = nodes;
        if (!scenes) {
            g.doc.erase("scenes");
            g.doc.erase("scene");
        }
        const auto box = glb_bounds_bytes(g.bytes());
        check(box[0] == 0 && box[3] == 2, "a deep chain of nodes is placed");
        check(!read(g.bytes()).empty(), "a deep chain of nodes is read");
    }
    {
        // Ranges outside the indices are cut or left out, as before; integers past 2^31 too.
        Glb g = plain();
        g.doc["scenes"][0]["extras"]["draw_ranges_part"] = json::parse(
            R"({"1":[0,3],"2":[3,1000000],"3":[4000000000,3],"4":[-3,2],"5":[1e300,1],"6":[1],"7":"x","8":[1e300,1e300]})");
        const Bytes got = read(g.bytes());
        check(!got.empty(), "draw ranges outside the indices are accepted");
        g.doc["scenes"][0]["extras"]["id_hierarchy"]["9"] = {1e300, -1e300};
        check(!read(g.bytes()).empty(), "numbers for names are accepted");
    }
    // The tables of the scene extras are read from the text where they are as adapy writes them. Whatever is in them,
    // the load is the one the JSON parser's own reading gives: which is what a table named twice gets.
    const auto with_tables = [](const std::string &tables, bool direct) {
        Glb g = plain();
        g.doc["scenes"][0]["extras"] = "EXTRAS";
        const Bytes b = g.bytes();
        uint32_t length;
        std::memcpy(&length, &b[12], 4);
        std::string text(b.begin() + 20, b.begin() + 20 + std::ptrdiff_t(length));
        // As long either way: a load keeps the text of the extras, and only that may differ.
        const std::string extras =
            std::string(direct ? "{\"id_hierarchx\":0," : "{\"id_hierarchy\":0,") + tables + ",\"other\":[1,{}]}";
        text.replace(text.find("\"EXTRAS\""), 8, extras);
        text.resize((text.size() + 3) & ~size_t(3), ' ');
        Bytes out(b.begin(), b.begin() + 20);
        put_u32(out, 12, uint32_t(text.size()));
        out.insert(out.end(), text.begin(), text.end());
        out.insert(out.end(), b.begin() + 20 + std::ptrdiff_t(length), b.end());
        put_u32(out, 8, uint32_t(out.size()));
        return out;
    };
    struct Tables {
        const char *what, *hierarchy, *ranges;
        bool direct_hierarchy, direct_ranges;
    };
    const Tables tables[] = {
        {"plain", R"({"1":["a","*"],"2":["b","1"]})", R"({"1":[0,3],"2":[3,21]})", true, true},
        {"spaced", " { \"1\" : [ \"a\" ,\n\"*\" ] ,\t\"2\":[\"b\", \"1\" ] } ", "{ \"1\" : [ 0 , 3 ] }", true, true},
        {"escaped", R"({"\u0031":["a\"\\\u00e6\n","*"],"2":["\ud83d\ude00","\u0031"]})", R"({"\u0032":[0,3]})", true,
         true},
        {"UTF-8", "{\"\xc3\xa6\":[\"\xe2\x82\xac\",\"*\"]}", "{\"\xc3\xa6\":[0,3]}", true, true},
        {"numbers for names", R"({"1":[17,"*"],"2":["b",1]})", R"({"2":[0,3]})", true, true},
        {"not in order", R"({"10":["a","9"],"9":["b","x"],"x":["c",""]})", R"({"9":[6,3],"10":[0,3],"y":[3,3]})", true,
         true},
        {"overlapping", R"({"1":["a","1"]})", R"({"b":[0,6],"a":[0,6],"c":[0,3],"1":[99,3],"2":[3,0]})", true, true},
        {"in a circle", R"({"1":["a","2"],"2":["b","1"]})", R"({"1":[0,3]})", true, true},
        {"large counts", R"({"1":["a","*"]})", R"({"1":[0,4294967295],"2":[2147483648,1]})", true, true},
        {"larger counts", R"({"1":["a name longer than a sixty-fourth of this GLB, so worth taking","*"]})",
         R"({"1":[0,4294967296],"2":[3,99999999999]})", true, false},
        {"an id twice", R"({"1":["a","*"],"1":["b","*"]})", R"({"1":[0,3],"\u0031":[3,3]})", false, false},
        {"empty", "{}", "{}", false, false},
        {"other types", R"({"1":"a","2":[],"3":[null,"b"],"4":[1.5,true]})", R"({"1":[0],"2":[0.5,3],"3":[-3,9]})",
         false, false},
        {"more elements", R"({"1":["a","*",5]})", R"({"1":[0,3,5]})", false, false},
        {"tables of tables", R"({"1":[["a"],{"b":1}]})", R"({"1":[[0],3]})", false, false},
        {"no tables", "null", "5", false, false},
    };
    for (const Tables &t : tables)
        for (const bool order : {false, true}) {
            const std::string h = std::string("\"id_hierarchy\":") + t.hierarchy,
                              r = std::string("\"draw_ranges_part\":") + t.ranges;
            std::string both = order ? r : h;
            both.append(",").append(order ? h : r);
            const Bytes direct = with_tables(both, true), parsed = with_tables(both, false);
            detail::ObjectTables found, none;
            detail::parse_glb_span(direct.data(), direct.size(), kName, nullptr, &found);
            detail::parse_glb_span(parsed.data(), parsed.size(), kName, nullptr, &none);
            check(!found.hierarchy.empty() == t.direct_hierarchy && !found.ranges.empty() == t.direct_ranges,
                  std::string("tables read from the text: ") + t.what);
            check(none.hierarchy.empty() && none.ranges.empty(), std::string("a table named twice: ") + t.what);
            // From the text of the extras on, which is what the tables lead to: every geometry's segments and all
            // objects. Before it are the instances, with padding of any value.
            const auto result = [](const Bytes &glb, std::string_view text) {
                const Bytes all = read(glb);
                const auto at = std::search(all.begin(), all.end(), text.begin(), text.end());
                check(at != all.end(), "a load keeps the text of the extras");
                return at == all.end() ? Bytes() : Bytes(at + std::ptrdiff_t(text.size()), all.end());
            };
            const Bytes a = result(direct, "{\"id_hierarchx\""), b = result(parsed, "{\"id_hierarchy\"");
            check(geometries(direct) == geometries(parsed), std::string("the tables change the geometry: ") + t.what);
            check(a == b, std::string("tables read from the text and by the parser differ: ") + t.what);
        }
    for (const char *broken : {R"({"1":["a","*"],})", R"({"1":["a","*"})", R"({"1":["a" "*"]})", R"({"1":["a","\x"]})",
                               "{\"1\":[\"a\nb\",\"*\"]}", "{\"1\":[\"\xff\",\"*\"]}", R"({"1":[01,"*"]})",
                               R"({1:["a","*"]})", R"({"1":["a","\ud800"]})"})
        refused(std::string("a table that is no JSON: ") + broken,
                with_tables(std::string("\"id_hierarchy\":") + broken, true), {});
    {
        Glb g = plain();
        json nested = 1;
        for (int i = 0; i < 190; ++i)
            nested = json::array({nested});
        g.doc["asset"]["extras"] = nested;
        g.doc["asset"]["copyright"] = std::string(1000, '[') + "\"\\";
        same("extras 190 levels deep", g.bytes(), reference);
    }
    for (const int every : {1, 7, 1000}) {
        // Positions that are no numbers put nothing in a wrong place in memory.
        Glb g = plain(40);
        const float odd[] = {NAN, INFINITY, -INFINITY, 3e38f};
        for (size_t i = 0; i < 41 * 41 * 3; i += every)
            std::memcpy(&g.bin[i * 4], &odd[i / every % 4], 4);
        check(!read(g.bytes()).empty(), "positions that are not finite are accepted");
        glb_bounds_bytes(g.bytes());
    }
    for (const bool packed_views : {false, true}) {
        // The extras of the default scene and ADA_EXT_data come back as the text they are in the GLB, with spaces, and
        // with members of the same names elsewhere.
        const std::string extras = "{ \"scenes\" : [ 1 , \"}\\\"\" ] }", data = "[ 1,\n 2 ]";
        Glb g = packed_views ? packed() : plain();
        g.doc.erase("scene");
        g.doc["scenes"] = json::array({{{"extras", 5}}, {{"nodes", {0}}, {"extras", "EXTRAS"}}});
        g.doc["extensions"]["ADA_EXT_data"] = "DATA";
        g.doc["asset"]["extras"] = {{"extensions", {{"ADA_EXT_data", 0}}}};
        const Bytes b = g.bytes();
        const size_t length = b[12] + b[13] * 256;
        std::string text(b.begin() + 20, b.begin() + 20 + std::ptrdiff_t(length));
        text.replace(text.find("\"EXTRAS\""), 8, extras);
        text.replace(text.find("\"DATA\""), 6, data);
        text.insert(1, "\n \"scene\" : 1 ,\t\"generator\":\"scenes\", ");
        text.resize((text.size() + 3) & ~size_t(3), ' ');
        Bytes out(b.begin(), b.begin() + 20);
        put_u32(out, 12, uint32_t(text.size()));
        out.insert(out.end(), text.begin(), text.end());
        out.insert(out.end(), b.begin() + 20 + std::ptrdiff_t(length), b.end());
        put_u32(out, 8, uint32_t(out.size()));
        GlbLoadResult by_span, by_vector;
        detail::parse_glb_span(out.data(), out.size(), kName, &by_span);
        detail::parse_glb(out, kName, &by_vector);
        check(by_span.extras == extras && by_vector.extras == extras, "extras come back as written: " + by_span.extras);
        check(by_span.ada_ext_data == data && by_vector.ada_ext_data == data,
              "ADA_EXT_data comes back as written: " + by_span.ada_ext_data);
    }
    same("an image in a bufferView", textured().bytes(), reference);
    read_animations(animated().bytes());
#ifdef ADACPP_RENDER_DRACO
    for (const int method : {int(draco::MESH_EDGEBREAKER_ENCODING), int(draco::MESH_SEQUENTIAL_ENCODING)}) {
        const auto box = glb_bounds_bytes(draco_glb(method).bytes());
        check(box[0] == 0 && std::abs(box[3] - 6) < 1e-2 && std::abs(box[5] - 0.5) < 1e-2, "Draco positions");
        check(!read(draco_glb(method).bytes()).empty(), "Draco is accepted");
    }
#endif
}

// Whatever the bytes are, reading them ends: with a result or a std::runtime_error.
struct Fuzz {
    const char *save = env("ADACPP_TEST_FUZZ_SAVE");
    size_t inputs = 0, accepted = 0, refused = 0;
    double slowest = 0;

    void feed(const Bytes &glb, const char *what) {
        if (save) {
            std::ofstream f(save, std::ios::binary);
            f.write(reinterpret_cast<const char *>(glb.data()), std::streamsize(glb.size()));
        }
        const auto begun = std::chrono::steady_clock::now();
        ++inputs;
        for (const Reader &reader : {Reader([](const Bytes &b) { read(b); }),
                                     Reader([](const Bytes &b) { glb_bounds_bytes(b); }), Reader(read_animations)}) {
            try {
                reader(glb);
                ++accepted;
            } catch (const std::runtime_error &) {
                ++refused;
            } catch (const std::exception &e) {
                check(false, std::string(what) + ": not a runtime_error: " + e.what());
            }
        }
        slowest = std::max(slowest, std::chrono::duration<double>(std::chrono::steady_clock::now() - begun).count());
    }
};

void test_fuzz() {
    std::vector<std::pair<const char *, Bytes>> made = {
        {"plain", plain().bytes()},
        {"meshopt TRIANGLES", packed().bytes()},
        {"meshopt INDICES", packed(3, "INDICES").bytes()},
        {"animated", animated().bytes()},
        {"textured", textured().bytes()},
#ifdef ADACPP_RENDER_DRACO
        {"Draco", draco_glb().bytes()},
        {"Draco sequential", draco_glb(draco::MESH_SEQUENTIAL_ENCODING).bytes()},
#endif
    };
    Fuzz fuzz;
    // Cut at every length; and cut in the BIN chunk with the lengths in the header put right.
    for (const auto &[what, glb] : made)
        for (size_t n = 0; n < glb.size(); ++n) {
            Bytes cut(glb.begin(), glb.begin() + n);
            fuzz.feed(cut, what);
            const size_t bin = 20 + glb[12] + glb[13] * 256;
            if (n < bin + 12 || n % 4)
                continue;
            put_u32(cut, 8, uint32_t(n));
            put_u32(cut, bin, uint32_t(n - bin - 8));
            fuzz.feed(cut, what);
        }
    const size_t cuts = fuzz.inputs;
    const char *seconds = env("ADACPP_TEST_FUZZ_SECONDS");
    const auto until =
        std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds ? std::strtod(seconds, nullptr) : 0.0);
    std::mt19937 rng(seconds ? std::random_device{}() : 1u);
    auto below = [&](size_t n) { return size_t(rng() % n); };
    for (size_t round = 0; seconds ? std::chrono::steady_clock::now() < until : round < 600; ++round)
        for (const auto &[what, glb] : made) {
            Bytes b = glb;
            const size_t json_end = 20 + glb[12] + glb[13] * 256;
            for (size_t k = 1 + below(3); k-- > 0;) {
                switch (below(4)) {
                case 0: // the header
                    b[below(20)] ^= uint8_t(1u << below(8));
                    break;
                case 1: { // a digit of the JSON
                    size_t at = 20 + below(json_end - 20);
                    while (at < json_end && (b[at] < '0' || b[at] > '9'))
                        ++at;
                    if (at < json_end)
                        b[at] = below(8) ? uint8_t('0' + below(10)) : "-.e"[below(3)];
                    break;
                }
                case 2: // the BIN chunk's header and data
                    b[json_end + below(b.size() - json_end)] = uint8_t(rng());
                    break;
                default: { // a number written over with an awkward one, as far as it has room
                    size_t at = 20 + below(json_end - 20);
                    while (at < json_end && !(b[at] == ':' && b[at + 1] >= '0' && b[at + 1] <= '9'))
                        ++at;
                    size_t end = at + 1;
                    while (end < json_end && b[end] >= '0' && b[end] <= '9')
                        ++end;
                    if (at >= json_end)
                        break;
                    const std::string numbers[] = {"4294967295",
                                                   "18446744073709551615",
                                                   "9223372036854775807",
                                                   "-1",
                                                   "4611686018427387904",
                                                   "0",
                                                   "1e300",
                                                   "65536"};
                    const std::string &number = numbers[below(8)];
                    b.erase(b.begin() + at + 1, b.begin() + end);
                    b.insert(b.begin() + at + 1, number.begin(), number.end());
                    // The JSON chunk keeps its length a multiple of 4, and the header says what it is now.
                    size_t length = json_end - 20 - (end - at - 1) + number.size();
                    while (length % 4)
                        b.insert(b.begin() + 20 + length++, ' ');
                    put_u32(b, 12, uint32_t(length));
                    put_u32(b, 8, uint32_t(b.size()));
                    k = 0;
                }
                }
            }
            fuzz.feed(b, what);
        }
    std::printf(
        "fuzz: %zu GLBs cut short, %zu with changed bytes; %zu reads accepted, %zu refused; the slowest took %.3f s\n",
        cuts, fuzz.inputs - cuts, fuzz.accepted, fuzz.refused, fuzz.slowest);
}

// Takes a load's geometries as a renderer would.
struct TestSink final : detail::GeometrySink {
    std::thread::id caller = std::this_thread::get_id();
    bool refuses = false;
    int faces = 0, strangers = 0; // calls from another thread
    std::vector<float> edge_sizes;
    uint32_t next = 0;
    uint32_t add_geometry(const GeometryDesc &desc) override {
        strangers += std::this_thread::get_id() != caller;
        if (refuses)
            throw std::runtime_error("refused");
        faces += desc.topology == Topology::Triangles;
        if (desc.topology == Topology::Lines)
            edge_sizes.assign(desc.edge_sizes, desc.edge_sizes + desc.vertex_count / 2);
        return next++;
    }
    uint32_t add_instance(uint32_t) override {
        strangers += std::this_thread::get_id() != caller;
        return next++;
    }
    void set_instance(uint32_t, const InstanceDesc &) override {
        strangers += std::this_thread::get_id() != caller;
    }
};

// With many parts what their edges fade by is worked out on a second thread, while the faces go to the renderer: the
// same as in line, with no call to the renderer from there, and an error on either thread ends the load once both are
// done.
void test_second_thread() {
    std::vector<float> positions;
    std::vector<uint32_t> indices;
    std::mt19937 random(1); // NOLINT(bugprone-random-generator-seed): the same squares in every run
    const auto number = [&random] { return float(random() % 1000) / 1000.0f; };
    for (int k = 0; k < 3000; ++k) { // a square each, up to four times as large as the smallest
        const int row = k / 60;
        const float x = 0.6f * float(k % 60) + 0.2f * number(), y = 0.6f * float(row), size = 0.1f + 0.3f * number();
        const auto at = uint32_t(positions.size() / 3);
        positions.insert(positions.end(), {x, y, 0, x + size, y, 0, x + size, y + size, 0, x, y + size, 0});
        indices.insert(indices.end(), {at, at + 1, at + 2, at, at + 2, at + 3});
    }
    std::vector<float> lines;
    detail::EdgeSizes in_line;
    detail::append_feature_edges(positions, indices.data(), indices.size(), 30, lines, nullptr, &in_line);
    check(in_line.parts.size() == 3000, "second thread: the parts");
    in_line.finish();

    Glb g;
    const int p = g.data(positions, kFloat, "VEC3", 3), i = g.data(indices, kU32, "SCALAR", 1);
    g.doc["meshes"] = {{{"primitives", {{{"attributes", {{"POSITION", p}}}, {"indices", i}}}}}};
    const Bytes glb = g.bytes();
    const tinygltf::Model model = detail::parse_glb_span(glb.data(), glb.size(), kName);
    GlbOptions options;
    options.feature_edge_angle_deg = 30;
    const auto load = [&](TestSink &sink) {
        GlbLoadResult result;
        detail::ObjectTable objects;
        detail::Batcher batcher(sink, model, result, options, objects, nullptr);
        batcher.add(model.meshes[0].primitives[0], detail::kIdentity, nullptr, -1);
        batcher.finish();
    };
    {
        TestSink sink;
        const long before = heap::elsewhere;
        load(sink);
        check(heap::elsewhere > before, "second thread: there is one");
        check(sink.faces == 1 && sink.strangers == 0, "second thread: calls the renderer");
        check(sink.edge_sizes == in_line.size, "second thread: other sizes than in line");
    }
    for (int round = 0; round < 20; ++round)
        for (const bool from_search : {true, false}) {
            const long held = heap::held;
            bool caught = false, edges = false;
            {
                TestSink sink;
                sink.refuses = !from_search;
                heap::only_own = from_search;
                try {
                    load(sink);
                } catch (const std::bad_alloc &) {
                    caught = from_search;
                } catch (const std::runtime_error &) {
                    caught = !from_search;
                }
                heap::only_own = false;
                edges = !sink.edge_sizes.empty();
            }
            const bool done = heap::held == held;
            check(caught && !edges, "second thread: an error is lost");
            check(done, "second thread: still at work after an error");
        }
}

} // namespace

int main(int argc, char **argv) {
    const std::string only = argc > 1 ? argv[1] : "";
    heap::own = std::this_thread::get_id();
    std::vector<Case> all = cases();
    all.push_back({"accepted", [](const std::string &) { test_accepted(); }});
    all.push_back({"second thread", [](const std::string &) { test_second_thread(); }});
    all.push_back({"fuzz", [](const std::string &) { test_fuzz(); }});
    bool found = false;
    for (const Case &c : all) {
        if (only == "--list")
            std::printf("%s\n", c.name.c_str());
        else if (only.empty() || only == c.name) {
            found = true;
            try {
                c.run(c.name);
            } catch (const std::exception &e) {
                check(false, c.name + ": " + e.what());
            }
        }
    }
    if (only == "--list")
        return 0;
    if (!found) {
        std::fprintf(stderr, "no case is named %s\n", only.c_str());
        return 2;
    }
    std::printf("%d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
