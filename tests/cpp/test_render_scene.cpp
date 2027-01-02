// The parts of the renderer that need a GPU to check: GLB animations (glb_scene.h GlbAnimations), feature edges
// per object, the GLB offset and glb_bounds_bytes, Draco decoding in the GLB reader, textured quads (renderer.h
// QuadDesc), and depth: precision far away, feature edges on their faces, picking, occlusion culling and section
// caps. Every GLB is built here, in memory, and every image is drawn into an offscreen target and read back. Built
// and registered with ctest by src/render/CMakeLists.txt (pixi run -e render test-render); skipped where there is no
// adapter to draw with.
//
// Environment variables:
//   ADACPP_TEST_BACKEND       vulkan, dx12, gl or metal: the backend every device here is asked for (default: auto)
//   ADACPP_TEST_REQUIRE_GPU   1: fail, rather than skip or go on, without an adapter, on a software one, or on another
//                             backend than the one asked for
//   ADACPP_TEST_COST_FRAMES   a number, 2000 say: test_cost also times that many frames in each state, and prints how
//                             they spread and what the slow ones did; and how long a start takes
//                             (Linux and Windows). Then test_cost_scenes times the scenes of render_cost_scenes.h,
//                             and a summary of these is printed before all the other times
//   ADACPP_TEST_ONLY_SCENES   all, or a part of a name (hidden, say): only run test_cost_scenes, with those scenes
//   ADACPP_TEST_ONLY_STARTS   1: only time starts, as the long measurement does, after a check that processes are
//                             started, read and ended as they should be. That check needs no adapter; without one the
//                             rest is skipped and, unless ADACPP_TEST_REQUIRE_GPU is set, nothing has failed
//   ADACPP_TEST_START         1: only make a device and a renderer, load a model and draw two frames, and print the
//                             time of each step. Set by the test for the processes it starts to time a start; print,
//                             crash and hang are what it starts to check that
#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "glb_batcher.h"
#include "glb_effects.h"
#include "glb_scene.h"
#include "native_device.h"
#include "heap_peak.h"
#include "render_cost_scenes.h"
#include "renderer.h"
#include "wgpu_work.h"

#ifdef __linux__
#include <dlfcn.h> // the calls counted by the long measurement of a frame
// The processes started to time a start.
#include <cerrno>
#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#undef near
#undef far
#endif

#ifdef ADACPP_RENDER_DRACO
#include <draco/compression/encode.h>
#include <draco/mesh/triangle_soup_mesh_builder.h>
#endif

using namespace adacpp::render;

namespace {

int failures = 0, checks = 0;

// The lines of the long measurement. Those said while they are held come out after the summary of the scenes
// (render_cost_timing.h), so that what shows only the beginning of an output shows that. A failed check and an
// exception release them; a program that is killed takes them with it.
struct HeldLines {
    bool holding = false;
    std::string text;

    void release() {
        holding = false;
        std::fputs(text.c_str(), stdout);
        text.clear();
    }
} held_lines;

// printf, but for the holding.
#ifdef __GNUC__
[[gnu::format(printf, 1, 2)]]
#endif
void say(const char *format, ...) {
    va_list values;
    va_start(values, format);
    if (held_lines.holding) {
        va_list again;
        va_copy(again, values);
        const int length = std::vsnprintf(nullptr, 0, format, again);
        va_end(again);
        if (length > 0) {
            std::string &text = held_lines.text;
            const size_t before = text.size();
            text.resize(before + size_t(length) + 1); // and the 0 at the end
            std::vsnprintf(&text[before], size_t(length) + 1, format, values);
            text.pop_back();
        }
    } else {
        std::vprintf(format, values);
    }
    va_end(values);
}

void check(bool ok, const char *what, int line) {
    ++checks;
    if (!ok) {
        ++failures;
        held_lines.release();
        std::fprintf(stderr, "FAILED line %d: %s\n", line, what);
    }
}
#define CHECK(cond) check((cond), #cond, __LINE__)

std::string env_text(const char *name, const char *otherwise) {
    const char *value = std::getenv(name); // NOLINT(concurrency-mt-unsafe): nothing here changes the environment
    return value && *value ? value : otherwise;
}

int env_int(const char *name) {
    return int(std::strtol(env_text(name, "0").c_str(), nullptr, 10));
}

WGPUAdapterType adapter_type(const NativeDevice &dev) {
    return dev.info().type;
}

using Mat4 = std::array<float, 16>;
using Bytes = std::vector<unsigned char>;

bool close(float a, float b, float tol = 1e-4f) {
    return std::fabs(a - b) <= tol;
}

// A GLB put together by hand: binary data goes in through view() / floats() / indices(), the rest of the
// document (scenes, nodes, meshes, ...) as JSON text.
struct GlbBuilder {
    Bytes bin;
    std::string views, accessors;
    int view_count = 0, accessor_count = 0;

    int view(const void *data, size_t bytes) {
        while (bin.size() % 4)
            bin.push_back(0);
        const size_t at = bin.size();
        const auto *p = static_cast<const unsigned char *>(data);
        bin.insert(bin.end(), p, p + bytes);
        views += std::string(view_count ? "," : "") + "{\"buffer\":0,\"byteOffset\":" + std::to_string(at) +
                 ",\"byteLength\":" + std::to_string(bytes) + "}";
        return view_count++;
    }
    // `view` -1: an accessor that only describes data held elsewhere (a Draco-compressed primitive's).
    // `extra`: more members of the accessor, each with its leading comma.
    int accessor(int view, int component_type, size_t count, const char *type, const std::string &extra = "") {
        accessors += std::string(accessor_count ? "," : "") + "{" +
                     (view >= 0 ? "\"bufferView\":" + std::to_string(view) + "," : std::string()) +
                     "\"componentType\":" + std::to_string(component_type) + ",\"count\":" + std::to_string(count) +
                     ",\"type\":\"" + type + "\"" + extra + "}";
        return accessor_count++;
    }
    int floats(const std::vector<float> &v, const char *type, int comps) {
        return accessor(view(v.data(), v.size() * 4), 5126, v.size() / comps, type);
    }
    // VEC3 positions with the min and max glTF asks of them.
    int bounded_positions(const std::vector<float> &v) {
        float lo[3] = {3.4e38f, 3.4e38f, 3.4e38f}, hi[3] = {-3.4e38f, -3.4e38f, -3.4e38f};
        for (size_t i = 0; i < v.size(); ++i) {
            lo[i % 3] = std::min(lo[i % 3], v[i]);
            hi[i % 3] = std::max(hi[i % 3], v[i]);
        }
        char extra[256];
        std::snprintf(extra, sizeof extra, ",\"min\":[%.9g,%.9g,%.9g],\"max\":[%.9g,%.9g,%.9g]", lo[0], lo[1], lo[2],
                      hi[0], hi[1], hi[2]);
        return accessor(view(v.data(), v.size() * 4), 5126, v.size() / 3, "VEC3", extra);
    }
    int indices(const std::vector<uint32_t> &v) {
        return accessor(view(v.data(), v.size() * 4), 5125, v.size(), "SCALAR");
    }
    Bytes finish(const std::string &rest) {
        while (bin.size() % 4)
            bin.push_back(0);
        std::string json =
            "{\"asset\":{\"version\":\"2.0\"},\"buffers\":[{\"byteLength\":" + std::to_string(bin.size()) +
            "}],\"bufferViews\":[" + views + "],\"accessors\":[" + accessors + "]," + rest + "}";
        while (json.size() % 4)
            json += ' ';
        Bytes out;
        auto put = [&](uint32_t v) {
            const auto *p = reinterpret_cast<const unsigned char *>(&v);
            out.insert(out.end(), p, p + 4);
        };
        put(0x46546C67u);
        put(2);
        put(uint32_t(28 + json.size() + bin.size()));
        put(uint32_t(json.size()));
        put(0x4E4F534Au);
        out.insert(out.end(), json.begin(), json.end());
        put(uint32_t(bin.size()));
        put(0x004E4942u);
        out.insert(out.end(), bin.begin(), bin.end());
        return out;
    }
};

// A renderer drawing into a size x size image, looking straight down the z axis at the rectangle
// x in [x0, x1], y in [y0, y1] (x right, y up): an orthographic camera at z = 10.
struct Stage {
    static constexpr uint32_t kSize = 256;
    NativeDevice &dev;
    Renderer r;
    OffscreenTarget target;
    float x0, x1, y0, y1;
    std::vector<uint8_t> image;

    Stage(NativeDevice &d, float x0_, float x1_, float y0_, float y1_)
        : dev(d), r(d.device(), OffscreenTarget::kFormat), target(d, kSize, kSize), x0(x0_), x1(x1_), y0(y0_), y1(y1_) {
        const float n = 0.1f, f = 100.0f;
        const Mat4 view{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, -10, 1};
        Mat4 proj{};
        proj[0] = 2 / (x1 - x0);
        proj[5] = 2 / (y1 - y0);
        proj[10] = -2 / (f - n);
        proj[12] = -(x1 + x0) / (x1 - x0);
        proj[13] = -(y1 + y0) / (y1 - y0);
        proj[14] = -(f + n) / (f - n);
        proj[15] = 1;
        r.set_camera(view.data(), proj.data(), true);
        r.set_background(10 / 255.0f, 20 / 255.0f, 30 / 255.0f);
    }
    // Instead: a perspective camera at (0, 0, eye_z) looking down -z (`fov_deg` vertical), with the given near
    // and far planes, in the OpenGL convention as the viewer hands it over. pixel_of() then looks at the plane
    // z = plane_z.
    bool persp = false;
    float eye_z = 0, focal = 1, plane_z = 0;
    Mat4 persp_view{}, persp_proj{};
    void perspective(float eye, float fov_deg, float n, float f) {
        persp = true;
        eye_z = eye;
        focal = 1.0f / std::tan(fov_deg * 3.14159265f / 360.0f);
        const Mat4 view{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, -eye, 1};
        Mat4 proj{};
        proj[0] = focal;
        proj[5] = focal;
        proj[10] = (f + n) / (n - f);
        proj[11] = -1;
        proj[14] = 2 * f * n / (n - f);
        persp_view = view;
        persp_proj = proj;
        r.set_camera(view.data(), proj.data(), false);
    }
    void draw() {
        r.render(target.view(), kSize, kSize);
        image = target.read_rgba();
    }
    std::array<uint32_t, 2> pixel_of(float x, float y) const {
        if (persp) {
            const float d = eye_z - plane_z;
            return {uint32_t((focal * x / d + 1) * 0.5f * kSize), uint32_t((1 - focal * y / d) * 0.5f * kSize)};
        }
        return {uint32_t((x - x0) / (x1 - x0) * kSize), uint32_t((y1 - y) / (y1 - y0) * kSize)};
    }
    // The pixel of the last draw() showing world (x, y).
    std::array<int, 4> at(float x, float y) const {
        const auto p = pixel_of(x, y);
        const uint8_t *c = &image[(size_t(p[1]) * kSize + p[0]) * 4];
        return {c[0], c[1], c[2], c[3]};
    }
    bool shows(float x, float y, int red, int green, int blue, int tol = 2) const {
        const auto c = at(x, y);
        const bool ok = std::abs(c[0] - red) <= tol && std::abs(c[1] - green) <= tol && std::abs(c[2] - blue) <= tol;
        if (!ok)
            std::fprintf(stderr, "  pixel at (%g, %g) is %d %d %d, expected %d %d %d\n", x, y, c[0], c[1], c[2], red,
                         green, blue);
        return ok;
    }
    bool background(float x, float y) const {
        return shows(x, y, 10, 20, 30, 0);
    }
    PickResult pick(float x, float y) {
        const auto p = pixel_of(x, y);
        PickResult hit;
        bool done = false;
        r.pick(p[0], p[1], kSize, kSize, [&](const PickResult &res) {
            hit = res;
            done = true;
        });
        while (!done)
            dev.process_events();
        return hit;
    }
};

const float kS = std::sqrt(0.5f);

// Three squares, 0.8 wide, in the z = 0 plane: "base" at the origin, "arm" at x = 2 and, under it, "hand" a
// unit further out. Animations:
//   0 "move"    arm slides to y = 4 over 2 s (LINEAR); hand turns a quarter about z over 1 s
//   1 "step"    arm jumps to y = 2 at 1 s (STEP)
//   2 "spline"  arm eases to y = 2 over 1 s (CUBICSPLINE, flat tangents)
// `root` ("x,y,z"): all of it hangs under a node with that translation instead.
Bytes animated_glb(const std::string &root = "") {
    GlbBuilder b;
    const float h = 0.4f;
    const int positions = b.floats({-h, -h, 0, h, -h, 0, h, h, 0, -h, h, 0}, "VEC3", 3);
    const int indices = b.indices({0, 1, 2, 0, 2, 3});
    const int t02 = b.floats({0, 2}, "SCALAR", 1);
    const int slide = b.floats({2, 0, 0, 2, 4, 0}, "VEC3", 3);
    const int t01 = b.floats({0, 1}, "SCALAR", 1);
    const int turn = b.floats({0, 0, 0, 1, 0, 0, kS, kS}, "VEC4", 4);
    const int jump = b.floats({2, 0, 0, 2, 2, 0}, "VEC3", 3);
    const int ease = b.floats({0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0}, "VEC3", 3);
    CHECK(positions == 0 && indices == 1 && t02 == 2 && slide == 3 && t01 == 4 && turn == 5 && jump == 6 && ease == 7);
    const std::string scene =
        root.empty() ? R"("scene":0,"scenes":[{"nodes":[0,1]}],)" : R"("scene":0,"scenes":[{"nodes":[3]}],)";
    const std::string root_node =
        root.empty() ? "" : R"(,{"name":"root","translation":[)" + root + R"(],"children":[0,1]})";
    return b.finish(scene + R"("nodes":[{"name":"base","mesh":0},
                 {"name":"arm","mesh":0,"translation":[2,0,0],"children":[2]},
                 {"name":"hand","mesh":0,"translation":[1,0,0]})" +
                    root_node + R"(],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1,"material":0}]}],
        "materials":[{"pbrMetallicRoughness":{"baseColorFactor":[1,0,0,1]},"doubleSided":true,
                      "extensions":{"KHR_materials_unlit":{}}}],
        "extensionsUsed":["KHR_materials_unlit"],
        "animations":[
          {"name":"move",
           "channels":[{"sampler":0,"target":{"node":1,"path":"translation"}},
                       {"sampler":1,"target":{"node":2,"path":"rotation"}}],
           "samplers":[{"input":2,"output":3,"interpolation":"LINEAR"},{"input":4,"output":5}]},
          {"name":"step",
           "channels":[{"sampler":0,"target":{"node":1,"path":"translation"}}],
           "samplers":[{"input":4,"output":6,"interpolation":"STEP"}]},
          {"name":"spline",
           "channels":[{"sampler":0,"target":{"node":1,"path":"translation"}}],
           "samplers":[{"input":4,"output":7,"interpolation":"CUBICSPLINE"}]}])");
}

const GlbGeometry *geometry_of_node(const GlbLoadResult &res, int node) {
    for (const GlbGeometry &g : res.loaded)
        if (g.node == node)
            return &g;
    return nullptr;
}

int object_by_id(const GlbLoadResult &res, const std::string &id) {
    for (size_t i = 0; i < res.objects.size(); ++i)
        if (res.objects[i].id == id)
            return int(i);
    return -1;
}

void test_animation(NativeDevice &dev) {
    const Bytes glb = animated_glb();

    // Without the option the reader does what it always did: one merged batch, nothing to play.
    {
        Stage s(dev, -1, 7, -2, 6);
        const GlbLoadResult res = load_glb_bytes(s.r, glb);
        CHECK(res.geometries == 1 && res.instances == 1 && res.triangles == 6);
        CHECK(res.animations.count() == 0 && res.animations.nodes().empty());
        CHECK(res.loaded.size() == 1 && res.loaded[0].node == -1);
        CHECK(res.loaded[0].segment_objects.size() == 3);
        CHECK(close(res.bounds[0], -0.4f) && close(res.bounds[3], 3.4f) && close(res.bounds[4], 0.4f));
        CHECK(s.r.instance_desc(res.loaded[0].instance).model ==
              Mat4({1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}));
        s.draw();
        CHECK(s.shows(0, 0, 255, 0, 0) && s.shows(2, 0, 255, 0, 0) && s.shows(3, 0, 255, 0, 0));
        CHECK(s.background(1, 0) && s.background(3, 4));
    }

    Stage s(dev, -1, 7, -2, 6);
    GlbOptions options;
    options.animations = true;
    const GlbLoadResult res = load_glb_bytes(s.r, glb, options);
    const GlbAnimations &anim = res.animations;
    CHECK(res.geometries == 3 && res.instances == 3 && res.triangles == 6);
    CHECK(anim.count() == 3);
    CHECK(anim.name(0) == "move" && anim.name(1) == "step" && anim.name(2) == "spline");
    CHECK(close(anim.duration(0), 2) && close(anim.duration(1), 1) && close(anim.duration(2), 1));
    CHECK(anim.nodes() == std::vector<int32_t>({1, 2}));
    const GlbGeometry *base = geometry_of_node(res, -1), *arm = geometry_of_node(res, 1),
                      *hand = geometry_of_node(res, 2);
    CHECK(base && arm && hand);
    if (!base || !arm || !hand)
        return;
    auto model = [&](const GlbGeometry *g) { return s.r.instance_desc(g->instance).model; };
    auto origin = [&](const GlbGeometry *g, float x, float y) {
        const Mat4 m = model(g);
        const bool ok = close(m[12], x) && close(m[13], y) && close(m[14], 0);
        if (!ok)
            std::fprintf(stderr, "  node %d is at (%g, %g, %g), expected (%g, %g, 0)\n", g->node, m[12], m[13], m[14],
                         x, y);
        return ok;
    };

    // Loaded in the rest pose, and drawn as the merged model is.
    CHECK(origin(base, 0, 0) && origin(arm, 2, 0) && origin(hand, 3, 0));
    s.draw();
    CHECK(s.shows(0, 0, 255, 0, 0) && s.shows(2, 0, 255, 0, 0) && s.shows(3, 0, 255, 0, 0));
    CHECK(s.background(1, 0) && s.background(3, 4));

    // LINEAR translation; the child follows its parent and turns by slerp.
    anim.apply(s.r, 0, 0.5f);
    CHECK(origin(base, 0, 0) && origin(arm, 2, 1) && origin(hand, 3, 1));
    CHECK(close(model(hand)[0], kS) && close(model(hand)[1], kS) && close(model(hand)[4], -kS));
    CHECK(close(model(arm)[0], 1) && close(model(arm)[1], 0));
    anim.apply(s.r, 0, 1.0f);
    CHECK(origin(arm, 2, 2) && origin(hand, 3, 2));
    CHECK(close(model(hand)[0], 0) && close(model(hand)[1], 1) && close(model(hand)[4], -1) &&
          close(model(hand)[5], 0));
    const auto hand_matrix = anim.node_matrix(1);
    CHECK(hand_matrix == model(hand) && anim.node_matrix(0) == model(arm));
    // Past the end, and before the start, the nearest keyframe holds.
    anim.apply(s.r, 0, 9.0f);
    CHECK(origin(arm, 2, 4) && origin(hand, 3, 4) && close(model(hand)[1], 1));
    anim.apply(s.r, 0, -1.0f);
    CHECK(origin(arm, 2, 0) && origin(hand, 3, 0) && close(model(hand)[0], 1));

    // The instances moved are the ones drawn and picked, and a pick still names the object.
    anim.apply(s.r, 0, 2.0f);
    s.draw();
    CHECK(s.shows(0, 0, 255, 0, 0) && s.shows(2, 4, 255, 0, 0) && s.shows(3, 4, 255, 0, 0));
    CHECK(s.background(2, 0) && s.background(3, 0));
    CHECK(res.node_objects && res.objects.size() == 3);
    const int arm_object = object_by_id(res, "1"), hand_object = object_by_id(res, "2");
    CHECK(arm_object >= 0 && hand_object >= 0);
    if (arm_object < 0 || hand_object < 0)
        return;
    CHECK(res.objects[hand_object].parent == arm_object && res.objects[hand_object].name == "hand");
    CHECK(res.objects[hand_object].segments.size() == 1 && res.objects[hand_object].segments[0][0] == hand->instance);
    PickResult hit = s.pick(3, 4);
    CHECK(hit.hit && hit.instance == hand->instance);
    CHECK(hit.hit && hit.segment < hand->segment_objects.size() && hand->segment_objects[hit.segment] == hand_object);
    CHECK(close(hit.world[0], 3, 0.05f) && close(hit.world[1], 4, 0.05f) && close(hit.world[2], 0, 0.05f));
    hit = s.pick(2, 4);
    CHECK(hit.hit && hit.instance == arm->instance && arm->segment_objects[hit.segment] == arm_object);
    CHECK(!s.pick(3, 0).hit);

    // STEP holds the earlier keyframe; a node the animation does not name is at rest.
    anim.apply(s.r, 1, 0.99f);
    CHECK(origin(arm, 2, 0) && origin(hand, 3, 0) && close(model(hand)[0], 1));
    anim.apply(s.r, 1, 1.0f);
    CHECK(origin(arm, 2, 2) && origin(hand, 3, 2) && close(model(hand)[0], 1));
    // CUBICSPLINE with flat tangents: 3u^2 - 2u^3 of the way.
    anim.apply(s.r, 2, 0.25f);
    CHECK(origin(arm, 2, 2 * 0.15625f) && origin(hand, 3, 2 * 0.15625f));
    anim.apply(s.r, 2, 0.5f);
    CHECK(origin(arm, 2, 1));
    // -1: back to rest.
    anim.apply(s.r, -1, 0.0f);
    CHECK(origin(base, 0, 0) && origin(arm, 2, 0) && origin(hand, 3, 0) && close(model(hand)[0], 1));
    bool threw = false;
    try {
        anim.apply(s.r, 3, 0.0f);
    } catch (const std::out_of_range &) {
        threw = true;
    }
    CHECK(threw);

    // Bounds cover the motion: the arm reaches y = 4, the hand beside it, turning.
    CHECK(close(res.bounds[0], -0.4f) && close(res.bounds[1], -0.4f, 0.2f));
    CHECK(res.bounds[3] >= 3.4f && res.bounds[3] < 3.8f && res.bounds[4] >= 4.4f && res.bounds[4] < 4.8f);
    const auto &hb = res.objects[hand_object].bounds, &ab = res.objects[arm_object].bounds;
    CHECK(hb[0] > 2.3f && hb[1] <= -0.4f && hb[3] >= 3.4f && hb[4] >= 4.4f && hb[4] < 4.8f);
    CHECK(ab[0] <= 1.6f && ab[3] >= 3.4f && ab[4] >= 4.4f); // with the hand below it
    const auto &bb = res.objects[object_by_id(res, "0")].bounds;
    CHECK(close(bb[0], -0.4f) && close(bb[3], 0.4f) && close(bb[4], 0.4f));

    // Feature edges of an animated node ride with it.
    Stage e(dev, -1, 7, -2, 6);
    options.feature_edge_angle_deg = 30.0f;
    const GlbLoadResult with_edges = load_glb_bytes(e.r, glb, options);
    int edge_overlays = 0;
    for (const GlbGeometry &g : with_edges.loaded)
        if (g.feature_edges && g.node == 2) {
            ++edge_overlays;
            with_edges.animations.apply(e.r, 0, 2.0f);
            const Mat4 m = e.r.instance_desc(g.instance).model;
            CHECK(close(m[12], 3) && close(m[13], 4));
        }
    CHECK(edge_overlays == 1);
}

// Two unit squares side by side in one primitive, x in [-1, 0] and [0, 1], made objects "a" and "b" by
// draw ranges: each object's feature edges are its own outline, a segment of the overlay naming it.
void test_feature_edge_objects(NativeDevice &dev) {
    GlbBuilder b;
    const int pos = b.floats({-1, -1, 0, 0, -1, 0, 0, 1, 0, -1, 1, 0, 0, -1, 0, 1, -1, 0, 1, 1, 0, 0, 1, 0}, "VEC3", 3);
    const int idx = b.indices({0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7});
    const Bytes glb = b.finish(
        R"("scene":0,"scenes":[{"nodes":[0],"extras":{"id_hierarchy":{"a":["a","*"],"b":["b","*"]},
            "draw_ranges_n":{"a":[0,6],"b":[6,6]}}}],"nodes":[{"name":"n","mesh":0}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":)" +
        std::to_string(pos) + R"(},"indices":)" + std::to_string(idx) + "}]}]");
    Stage s(dev, -2, 2, -2, 2);
    GlbOptions options;
    options.feature_edge_angle_deg = 30.0f;
    options.line_color = {0, 0, 0, 1};
    options.line_width = 6.0f;
    const GlbLoadResult res = load_glb_bytes(s.r, glb, options);
    const int a = object_by_id(res, "a"), b_ = object_by_id(res, "b");
    const GlbGeometry *faces = nullptr, *edges = nullptr;
    for (const GlbGeometry &g : res.loaded)
        (g.feature_edges ? edges : faces) = &g;
    CHECK(faces && edges);
    if (!faces || !edges)
        return;
    // The shared edge at x = 0 is on both outlines.
    CHECK(res.feature_edges == 8);
    CHECK((edges->segment_objects == std::vector<int32_t>{a, b_}));
    CHECK(res.objects[a].segments.size() == 1 && res.objects[a].segments[0][0] == faces->instance);

    InstanceDesc hidden = s.r.instance_desc(faces->instance);
    hidden.flags |= kHidden;
    s.r.set_instance(faces->instance, hidden);
    s.draw();
    // An outline is drawn on its object's side of the edge, none of it outside.
    CHECK(s.shows(-0.96f, -0.5f, 0, 0, 0) && s.shows(0.96f, -0.5f, 0, 0, 0) && s.background(1.04f, -0.5f));
    // Hiding "a" hides its outline; b's stays.
    const uint32_t states[4] = {0, kSegmentHidden, 0, 0};
    s.r.set_segment_states(edges->instance, states, 2);
    s.draw();
    CHECK(s.background(-0.96f, -0.5f) && s.shows(0.96f, -0.5f, 0, 0, 0) && s.shows(0.04f, -0.5f, 0, 0, 0));

    // Up to a pixel wide an outline is a line along the edge itself, no longer on its object's side of it. What
    // hiding does stays: without "a" the shared edge has b's line, without both none. Samples all over a pixel's
    // width of the edge, as a software driver draws only part of a line on the border of two pixels.
    InstanceDesc thin = s.r.instance_desc(edges->instance);
    thin.line_width = 1.0f;
    s.r.set_instance(edges->instance, thin);
    auto line_at = [&](float x) {
        for (const float dx : {-0.012f, 0.0f, 0.012f})
            if (s.at(x + dx, -0.5f)[2] < 20)
                return true;
        return false;
    };
    s.draw();
    CHECK(!line_at(-1) && line_at(0) && line_at(1));
    const uint32_t both[4] = {0, kSegmentHidden, 0, kSegmentHidden};
    s.r.set_segment_states(edges->instance, both, 2);
    s.draw();
    CHECK(!line_at(-1) && !line_at(0) && !line_at(1));
}

// A translation far from the origin, as text for a GLB and as the double it parses to.
const char *kFarText = "1234567.891,-2345678.123,345678.5";
const double kFar[3] = {1234567.891, -2345678.123, 345678.5};
const std::vector<float> kFarTriangle = {0.3127f, 0.6473f, 0.1189f, 1.4381f, 0.2219f,
                                         0.0713f, 0.5531f, 1.3097f, 0.9257f};

// One triangle near the origin of a node at kFar; `bounded`: its positions carry min and max.
Bytes far_glb(bool bounded) {
    GlbBuilder b;
    const int pos = bounded ? b.bounded_positions(kFarTriangle) : b.floats(kFarTriangle, "VEC3", 3);
    const int idx = b.indices({0, 1, 2});
    return b.finish(
        std::string(R"("scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"name":"far","mesh":0,"translation":[)") +
        kFarText + R"(]}],"meshes":[{"primitives":[{"attributes":{"POSITION":)" + std::to_string(pos) +
        R"(},"indices":)" + std::to_string(idx) + "}]}]");
}

// glTF y-up -> z-up, as GlbOptions::y_up_to_z_up turns the model.
std::array<double, 3> z_up(double x, double y, double z) {
    return {x, -z, y};
}

void test_offset(NativeDevice &dev) {
    // Moved to the origin before anything is a float: the triangle keeps its own coordinates. Loaded where
    // it is and moved back afterwards, in float, it is off by up to half the float spacing out there.
    {
        Stage s(dev, -1, 2, -1, 2);
        GlbOptions o;
        o.keep_positions = true;
        o.offset = {-kFar[0], -kFar[1], -kFar[2]};
        const GlbLoadResult res = load_glb_bytes(s.r, far_glb(false), o);
        Stage t(dev, -1, 2, -1, 2);
        GlbOptions plain;
        plain.keep_positions = true;
        const GlbLoadResult far = load_glb_bytes(t.r, far_glb(false), plain);
        CHECK(res.loaded.size() == 1 && far.loaded.size() == 1);
        if (res.loaded.size() != 1 || far.loaded.size() != 1)
            return;
        const std::vector<float> &p = res.loaded[0].positions, &q = far.loaded[0].positions;
        CHECK(p.size() == 9 && q.size() == 9);
        double worst = 0, worst_float = 0;
        for (size_t i = 0; i < p.size() && i < q.size(); ++i) {
            worst = std::max(worst, std::fabs(double(p[i]) - kFarTriangle[i]));
            worst_float = std::max(worst_float, std::fabs(double(q[i] - float(kFar[i % 3])) - kFarTriangle[i]));
        }
        std::printf("offset: worst error %g with the offset, %g moved afterwards in float\n", worst, worst_float);
        CHECK(worst < 1e-6);
        CHECK(worst_float > 1e-2);
        // Bounds are in the offset frame.
        CHECK(close(res.bounds[0], 0.3127f, 1e-6f) && close(res.bounds[1], 0.2219f, 1e-6f) &&
              close(res.bounds[2], 0.0713f, 1e-6f) && close(res.bounds[3], 1.4381f, 1e-6f) &&
              close(res.bounds[4], 1.3097f, 1e-6f) && close(res.bounds[5], 0.9257f, 1e-6f));
        CHECK(res.objects.size() == 1 && res.objects[0].bounds == res.bounds);
        s.draw();
        const auto c = s.at(0.768f, 0.726f); // the triangle's centroid
        CHECK(c[0] != 10 || c[1] != 20 || c[2] != 30);
    }

    // y-up: the offset is in the turned (z-up) frame.
    {
        Stage s(dev, -1, 2, -1, 2);
        GlbOptions o;
        o.keep_positions = true;
        o.y_up_to_z_up = true;
        const auto t = z_up(kFar[0], kFar[1], kFar[2]);
        o.offset = {-t[0], -t[1], -t[2]};
        const GlbLoadResult res = load_glb_bytes(s.r, far_glb(true), o);
        CHECK(res.loaded.size() == 1 && res.loaded[0].positions.size() == 9);
        double worst = 0;
        if (res.loaded.size() == 1)
            for (size_t v = 0; v < 3 && v * 3 + 2 < res.loaded[0].positions.size(); ++v) {
                const auto e = z_up(kFarTriangle[v * 3], kFarTriangle[v * 3 + 1], kFarTriangle[v * 3 + 2]);
                for (int k = 0; k < 3; ++k)
                    worst = std::max(worst, std::fabs(double(res.loaded[0].positions[v * 3 + k]) - e[k]));
            }
        CHECK(worst < 1e-6);
    }

    // glb_bounds_bytes: exact in double, from the accessors' min / max or from the data without them.
    for (const bool bounded : {false, true})
        for (const bool y_up : {false, true}) {
            const auto b = glb_bounds_bytes(far_glb(bounded), y_up);
            std::array<double, 6> e{3.4e38, 3.4e38, 3.4e38, -3.4e38, -3.4e38, -3.4e38};
            for (size_t v = 0; v < 3; ++v) {
                const double x = double(kFarTriangle[v * 3]) + kFar[0], y = double(kFarTriangle[v * 3 + 1]) + kFar[1],
                             z = double(kFarTriangle[v * 3 + 2]) + kFar[2];
                const auto w = y_up ? z_up(x, y, z) : std::array<double, 3>{x, y, z};
                for (int k = 0; k < 3; ++k) {
                    e[k] = std::min(e[k], w[k]);
                    e[3 + k] = std::max(e[3 + k], w[k]);
                }
            }
            double worst = 0;
            for (int k = 0; k < 6; ++k)
                worst = std::max(worst, std::fabs(b[k] - e[k]));
            if (worst >= 1e-6)
                std::fprintf(stderr, "  glb_bounds (bounded %d, y_up %d) off by %g\n", bounded, y_up, worst);
            CHECK(worst < 1e-6);
            // ... and what load_glb reports, with the offset as without it.
            for (const bool offset : {false, true}) {
                Stage s(dev, -1, 1, -1, 1);
                GlbOptions o;
                o.y_up_to_z_up = y_up;
                if (offset)
                    o.offset = {-b[0], -b[1], -b[2]};
                const GlbLoadResult res = load_glb_bytes(s.r, far_glb(bounded), o);
                for (int k = 0; k < 6; ++k)
                    CHECK(close(res.bounds[k], float(b[k] + o.offset[k % 3]), offset ? 1e-6f : 0.25f));
            }
        }
    {
        const Bytes glb = animated_glb();
        Stage s(dev, -1, 1, -1, 1);
        const GlbLoadResult res = load_glb_bytes(s.r, glb);
        const auto b = glb_bounds_bytes(glb, false);
        for (int k = 0; k < 6; ++k)
            CHECK(close(res.bounds[k], float(b[k]), 1e-6f));
        // At rest, whatever the animations do.
        CHECK(close(float(b[3]), 3.4f, 1e-6f) && close(float(b[4]), 0.4f, 1e-6f));
    }
    {
        // Nothing drawable (a strip is not read): inverted.
        GlbBuilder g;
        const int pos = g.floats(kFarTriangle, "VEC3", 3);
        const auto b = glb_bounds_bytes(g.finish(R"("scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":)" +
                                                 std::to_string(pos) + R"(},"mode":5}]}])"),
                                        false);
        CHECK(b[0] > b[3] && b[1] > b[4] && b[2] > b[5]);
    }

    // The animated path: the offset is in every node's world matrix before it is a float.
    Stage s(dev, -1, 7, -2, 6);
    GlbOptions options;
    options.animations = true;
    options.offset = {-kFar[0], -kFar[1], -kFar[2]};
    const GlbLoadResult res = load_glb_bytes(s.r, animated_glb(kFarText), options);
    const GlbGeometry *base = geometry_of_node(res, -1), *arm = geometry_of_node(res, 1),
                      *hand = geometry_of_node(res, 2);
    CHECK(base && arm && hand && res.animations.count() == 3);
    if (!base || !arm || !hand || res.animations.count() != 3)
        return;
    auto at = [&](const GlbGeometry *g, float x, float y) {
        const Mat4 m = s.r.instance_desc(g->instance).model;
        const bool ok = close(m[12], x, 1e-6f) && close(m[13], y, 1e-6f) && close(m[14], 0, 1e-6f);
        if (!ok)
            std::fprintf(stderr, "  node %d is at (%.9g, %.9g, %.9g), expected (%g, %g, 0)\n", g->node, m[12], m[13],
                         m[14], x, y);
        return ok;
    };
    CHECK(at(arm, 2, 0) && at(hand, 3, 0));
    CHECK(close(res.bounds[0], -0.4f, 1e-6f) && res.bounds[4] >= 4.4f && res.bounds[4] < 4.8f);
    res.animations.apply(s.r, 0, 1.0f);
    CHECK(at(arm, 2, 2) && at(hand, 3, 2));
    CHECK(res.animations.node_matrix(0) == s.r.instance_desc(arm->instance).model);
    res.animations.apply(s.r, 0, 2.0f);
    s.draw();
    CHECK(s.shows(0, 0, 255, 0, 0) && s.shows(2, 4, 255, 0, 0) && s.shows(3, 4, 255, 0, 0));
    CHECK(s.background(2, 0) && s.background(3, 0));
}

#ifdef ADACPP_RENDER_DRACO
// A bumpy n x n grid over [-2, 2]^2, as an indexed mesh.
void grid(int n, std::vector<float> &positions, std::vector<uint32_t> &indices) {
    for (int j = 0; j <= n; ++j)
        for (int i = 0; i <= n; ++i) {
            const float x = -2 + 4.0f * i / n, y = -2 + 4.0f * j / n;
            positions.insert(positions.end(), {x, y, 0.5f * std::sin(x * 2) * std::cos(y * 2)});
        }
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
            const uint32_t a = j * (n + 1) + i, b = a + 1, c = a + n + 1, d = c + 1;
            indices.insert(indices.end(), {a, b, d, a, d, c});
        }
}

const char *kGridScene = R"("scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"name":"grid","mesh":0}],
    "materials":[{"pbrMetallicRoughness":{"baseColorFactor":[0.2,0.6,0.9,1],"metallicFactor":0},"doubleSided":true}],)";

void test_draco(NativeDevice &dev) {
    std::vector<float> positions;
    std::vector<uint32_t> indices;
    grid(16, positions, indices);

    GlbBuilder plain;
    const int p = plain.floats(positions, "VEC3", 3), i = plain.indices(indices);
    const Bytes plain_glb = plain.finish(
        std::string(kGridScene) + "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":" + std::to_string(p) +
        "},\"indices\":" + std::to_string(i) + ",\"material\":0}]}]");

    draco::TriangleSoupMeshBuilder builder;
    builder.Start(int(indices.size() / 3));
    const int att = builder.AddAttribute(draco::GeometryAttribute::POSITION, 3, draco::DT_FLOAT32);
    for (size_t f = 0; f < indices.size() / 3; ++f)
        builder.SetAttributeValuesForFace(att, draco::FaceIndex(uint32_t(f)), &positions[indices[f * 3] * 3],
                                          &positions[indices[f * 3 + 1] * 3], &positions[indices[f * 3 + 2] * 3]);
    const std::unique_ptr<draco::Mesh> mesh = builder.Finalize();
    draco::Encoder encoder;
    encoder.SetAttributeQuantization(draco::GeometryAttribute::POSITION, 14);
    draco::EncoderBuffer encoded;
    CHECK(encoder.EncodeMeshToBuffer(*mesh, &encoded).ok());
    CHECK(encoded.size() > 0 && encoded.size() < positions.size() * 4);

    auto draco_glb = [&](const char *data, size_t size, int unique_id) {
        GlbBuilder b;
        const int view = b.view(data, size);
        const int pos = b.accessor(-1, 5126, mesh->num_points(), "VEC3");
        const int idx = b.accessor(-1, 5125, mesh->num_faces() * 3, "SCALAR");
        return b.finish(
            std::string(kGridScene) +
            "\"extensionsUsed\":[\"KHR_draco_mesh_compression\"],"
            "\"extensionsRequired\":[\"KHR_draco_mesh_compression\"],"
            "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":" +
            std::to_string(pos) + "},\"indices\":" + std::to_string(idx) +
            ",\"material\":0,\"extensions\":{\"KHR_draco_mesh_compression\":{\"bufferView\":" + std::to_string(view) +
            ",\"attributes\":{\"POSITION\":" + std::to_string(unique_id) + "}}}}]}]");
    };
    const int unique_id = int(mesh->attribute(att)->unique_id());

    Stage a(dev, -2.5f, 2.5f, -2.5f, 2.5f), b(dev, -2.5f, 2.5f, -2.5f, 2.5f);
    const GlbLoadResult plain_res = load_glb_bytes(a.r, plain_glb);
    const GlbLoadResult draco_res = load_glb_bytes(b.r, draco_glb(encoded.data(), encoded.size(), unique_id));
    CHECK(plain_res.triangles == 512 && draco_res.triangles == 512);
    CHECK(draco_res.vertices == 17 * 17 && draco_res.geometries == 1);
    for (int k = 0; k < 6; ++k)
        CHECK(close(plain_res.bounds[k], draco_res.bounds[k], 1e-3f));
    // Without the accessors' min / max, glb_bounds_bytes reads the Draco data.
    const auto draco_bounds = glb_bounds_bytes(draco_glb(encoded.data(), encoded.size(), unique_id), false);
    const auto plain_bounds = glb_bounds_bytes(plain_glb, false);
    for (int k = 0; k < 6; ++k)
        CHECK(close(float(draco_bounds[k]), draco_res.bounds[k], 1e-6f) &&
              close(float(plain_bounds[k]), plain_res.bounds[k], 1e-6f));
    CHECK(draco_res.objects.size() == 1 && draco_res.objects[0].triangles == 512);
    // The same picture, but for the 14-bit positions.
    a.draw();
    b.draw();
    size_t differing = 0, drawn = 0;
    for (size_t px = 0; px < a.image.size(); px += 4) {
        int d = 0;
        for (int c = 0; c < 3; ++c)
            d = std::max(d, std::abs(int(a.image[px + c]) - int(b.image[px + c])));
        differing += d > 8;
        drawn += a.image[px] != 10 || a.image[px + 1] != 20 || a.image[px + 2] != 30;
    }
    CHECK(drawn > a.image.size() / 4 / 2);
    CHECK(differing < a.image.size() / 4 / 200);
    const PickResult hit = b.pick(0.3f, -0.7f);
    CHECK(hit.hit && close(hit.world[0], 0.3f, 0.05f) && close(hit.world[1], -0.7f, 0.05f));

    // Data that is not Draco, and an attribute the data does not have, are errors, not crashes.
    for (int broken = 0; broken < 2; ++broken) {
        Stage c(dev, -1, 1, -1, 1);
        bool threw = false;
        try {
            if (broken == 0) {
                const std::string junk(64, 'x');
                load_glb_bytes(c.r, draco_glb(junk.data(), junk.size(), unique_id));
            } else {
                load_glb_bytes(c.r, draco_glb(encoded.data(), encoded.size(), unique_id + 7));
            }
        } catch (const std::runtime_error &) {
            threw = true;
        }
        CHECK(threw);
    }
}
#endif

Mat4 scaled(float sx, float sy, float tx = 0, float ty = 0, float tz = 0) {
    return {sx, 0, 0, 0, 0, sy, 0, 0, 0, 0, 1, 0, tx, ty, tz, 1};
}

// A GLB found damaged when part of it is in the renderer already: what was added goes again. (What a damaged GLB is
// told, and all that needs no device: test_glb_damaged.cpp.)
void test_refused_glb(NativeDevice &dev) {
    // Two copies of a square with so many vertices that the second one sends the first to the renderer; then a
    // triangle with an index past them.
    const uint32_t vertices = 1'100'000;
    std::vector<float> positions(size_t(vertices) * 3, 0.0f);
    const float square[] = {-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0};
    std::copy(std::begin(square), std::end(square), positions.begin());
    for (const bool damaged : {true, false}) {
        GlbBuilder b;
        b.floats(positions, "VEC3", 3);
        b.indices({0, 1, 2, 0, 2, 3});
        b.indices({0, 1, damaged ? vertices : 2});
        const Bytes glb = b.finish(R"("scene":0,"scenes":[{"nodes":[0,1,2]}],
            "nodes":[{"mesh":0},{"mesh":0},{"mesh":1}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]},
                      {"primitives":[{"attributes":{"POSITION":0},"indices":2}]}])");
        Stage s(dev, -2, 2, -2, 2);
        std::string error;
        try {
            load_glb_bytes(s.r, glb);
        } catch (const std::runtime_error &e) {
            error = e.what();
        }
        CHECK((error.find("node 2, mesh 1: an index (1100000)") != std::string::npos) == damaged);
        CHECK((s.r.bounds() == std::array<float, 6>{}) == damaged);
        s.draw();
        CHECK((s.at(0.5f, 0.0f) == std::array<int, 4>{10, 20, 30, 255}) == damaged);
    }
}

void test_quads(NativeDevice &dev) {
    Stage s(dev, -3, 3, -3, 3);
    // Top row first: red, green; then blue, white.
    const uint8_t rgbw[16] = {255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255};
    const uint32_t tex = s.r.add_texture(rgbw, 2, 2, false);
    const uint32_t quad = s.r.add_quad();
    QuadDesc d;
    d.texture = tex;
    d.model = scaled(4, 4); // x, y in [-2, 2]
    d.flags = kNearest;
    s.r.set_quad(quad, d);

    // The texture's top row lies along +y, its left column along -x.
    s.draw();
    CHECK(s.shows(-1, 1, 255, 0, 0) && s.shows(1, 1, 0, 255, 0) && s.shows(-1, -1, 0, 0, 255) &&
          s.shows(1, -1, 255, 255, 255));
    CHECK(s.shows(-0.1f, 0.1f, 255, 0, 0) && s.shows(0.1f, -0.1f, 255, 255, 255)); // nearest: hard edges
    CHECK(s.background(-2.5f, 0) && s.background(0, 2.5f));
    CHECK(s.r.stats().draw_calls == 1);
    CHECK(!s.pick(-1, 1).hit); // never picked
    const auto bounds = s.r.bounds();
    CHECK(close(bounds[0], -2) && close(bounds[1], -2) && close(bounds[3], 2) && close(bounds[4], 2));

    // The matrix places it: a negative y scale puts the first row at the low edge.
    d.model = scaled(2, -2, 1, 1);
    s.r.set_quad(quad, d);
    s.draw();
    CHECK(s.shows(0.5f, 0.5f, 255, 0, 0) && s.shows(1.5f, 1.5f, 255, 255, 255) && s.background(-1, -1));
    d.model = scaled(4, 4);

    // Opacity and tint: blended over the background.
    d.color = {1, 1, 1, 0.5f};
    s.r.set_quad(quad, d);
    s.draw();
    CHECK(s.shows(-1, 1, 133, 10, 15, 2) && s.shows(1, -1, 133, 138, 143, 2));
    d.color = {0, 1, 0, 1};
    s.r.set_quad(quad, d);
    s.draw();
    CHECK(s.shows(-1, 1, 0, 0, 0) && s.shows(1, 1, 0, 255, 0) && s.shows(1, -1, 0, 255, 0));
    d.color = {1, 1, 1, 1};

    // Depth: a magenta plate above the left half hides a depth-tested quad and not a kOnTop one.
    const float plate[] = {-2, -2, 1, 0, -2, 1, 0, 2, 1, -2, 2, 1};
    const uint32_t plate_indices[] = {0, 1, 2, 0, 2, 3};
    GeometryDesc gd;
    gd.positions = plate;
    gd.vertex_count = 4;
    gd.indices = plate_indices;
    gd.index_count = 6;
    const uint32_t geometry = s.r.add_geometry(gd);
    const uint32_t instance = s.r.add_instance(geometry);
    InstanceDesc id;
    id.color = {1, 0, 1, 1};
    id.flags = kUnlit | kDoubleSided;
    s.r.set_instance(instance, id);
    s.r.set_quad(quad, d);
    s.draw();
    CHECK(s.shows(-1, 1, 255, 0, 255) && s.shows(-1, -1, 255, 0, 255) && s.shows(1, 1, 0, 255, 0));
    d.flags = kNearest | kOnTop;
    s.r.set_quad(quad, d);
    s.draw();
    CHECK(s.shows(-1, 1, 255, 0, 0) && s.shows(-1, -1, 0, 0, 255) && s.shows(1, 1, 0, 255, 0));
    // The quad writes no depth: a transparent plate drawn before it is still blended under it, and an
    // instance drawn on top stays on top.
    id.flags = kUnlit | kDoubleSided | kOnTop;
    s.r.set_instance(instance, id);
    d.flags = kNearest;
    s.r.set_quad(quad, d);
    s.draw();
    CHECK(s.shows(-1, 1, 255, 0, 255) && s.shows(1, 1, 0, 255, 0));
    id.flags = kUnlit | kDoubleSided | kHidden;
    s.r.set_instance(instance, id);

    // Section planes cut a kClipped quad only.
    const float plane[4] = {1, 0, 0, 0}; // keeps x > 0
    s.r.set_clip_planes(plane, 1);
    s.draw();
    CHECK(s.shows(-1, 1, 255, 0, 0) && s.shows(1, 1, 0, 255, 0));
    d.flags = kNearest | kClipped;
    s.r.set_quad(quad, d);
    s.draw();
    CHECK(s.background(-1, 1) && s.background(-1, -1) && s.shows(1, 1, 0, 255, 0) && s.shows(1, -1, 255, 255, 255));
    s.r.set_clip_planes(nullptr, 0);
    d.flags = kNearest | kHidden;
    s.r.set_quad(quad, d);
    s.draw();
    CHECK(s.background(-1, 1) && s.background(1, -1));
    CHECK(s.r.stats().draw_calls == 0);
    d.flags = kNearest;
    s.r.set_quad(quad, d);

    // New pixels, in place (the same size) and as a new image (another size); the id stays.
    const uint8_t yellow[16] = {255, 255, 0, 255, 255, 255, 0, 255, 255, 255, 0, 255, 255, 255, 0, 255};
    s.r.update_texture(tex, yellow, 2, 2);
    s.draw();
    CHECK(s.shows(-1, 1, 255, 255, 0) && s.shows(1, -1, 255, 255, 0));
    std::vector<uint8_t> wide(4 * 1 * 4, 255);
    for (int x = 0; x < 4; ++x) {
        wide[x * 4] = 0;
        wide[x * 4 + 1] = uint8_t(x < 2 ? 0 : 255);
    }
    s.r.update_texture(tex, wide.data(), 4, 1);
    s.draw();
    CHECK(s.shows(-1.5f, 0, 0, 0, 255) && s.shows(-0.5f, 1, 0, 0, 255) && s.shows(0.5f, -1, 0, 255, 255) &&
          s.shows(1.5f, 0, 0, 255, 255));
    for (int frame = 0; frame < 3; ++frame) { // every frame: each write is what the next draw shows
        const uint8_t v = uint8_t(60 * (frame + 1));
        const uint8_t grey[16] = {v, v, v, 255, v, v, v, 255, v, v, v, 255, v, v, v, 255};
        s.r.update_texture(tex, grey, 4, 1);
        s.draw();
        CHECK(s.shows(-1.5f, 0, v, v, v) && s.shows(1.5f, 0, v, v, v));
    }

    // Filtered or nearest: a black and a white texel, looked at just beside where they meet.
    const uint8_t bw[8] = {0, 0, 0, 255, 255, 255, 255, 255};
    for (const bool mipmaps : {false, true}) {
        const uint32_t t2 = s.r.add_texture(bw, 2, 1, mipmaps);
        d.texture = t2;
        d.flags = kNearest;
        s.r.set_quad(quad, d);
        s.draw();
        CHECK(s.shows(-0.2f, 0, 0, 0, 0) && s.shows(0.2f, 0, 255, 255, 255));
        d.flags = 0;
        s.r.set_quad(quad, d);
        s.draw();
        const int left = s.at(-0.2f, 0)[0], right = s.at(0.2f, 0)[0];
        CHECK(left > 100 && left < right && right < 240);
        CHECK(s.shows(-1.8f, 0, 0, 0, 0, 12) && s.shows(1.8f, 0, 255, 255, 255, 12));
        s.r.remove_texture(t2);
        s.draw(); // a quad whose texture is gone is not drawn
        CHECK(s.background(1.8f, 0));
    }

    // No texture: the tint alone. Draw order: render_order, then back to front.
    d.texture = kNoTexture;
    d.flags = 0;
    d.color = {1, 0, 0, 1};
    d.model = scaled(2, 2, 0, 0, 0);
    s.r.set_quad(quad, d);
    const uint32_t over = s.r.add_quad();
    QuadDesc o;
    o.color = {0, 0, 1, 1};
    o.model = scaled(2, 2, 0.5f, 0, -1); // farther from the camera
    s.r.set_quad(over, o);
    s.draw();
    CHECK(s.shows(-0.8f, 0, 255, 0, 0) && s.shows(0.2f, 0, 255, 0, 0) && s.shows(1.3f, 0, 0, 0, 255));
    o.flags = kOnTop;
    s.r.set_quad(over, o);
    s.draw();
    CHECK(s.shows(-0.8f, 0, 255, 0, 0) && s.shows(0.2f, 0, 0, 0, 255) && s.shows(1.3f, 0, 0, 0, 255));
    o.flags = 0;
    o.model = scaled(2, 2, 0.5f, 0, 0); // coplanar: the later render_order wins
    o.render_order = -1;
    s.r.set_quad(over, o);
    s.draw();
    CHECK(s.shows(0.2f, 0, 255, 0, 0));
    o.render_order = 1;
    s.r.set_quad(over, o);
    s.draw();
    CHECK(s.shows(0.2f, 0, 0, 0, 255));

    s.r.remove_quad(over);
    s.r.remove_quad(quad);
    s.draw();
    CHECK(s.background(0, 0));
    CHECK(s.r.add_quad() == 0); // ids are reused
    s.r.clear();
    s.draw();
    CHECK(s.background(0, 0));
}

// One instance of a geometry made from `positions` and `indices`: triangles, or line segments drawn
// `width` pixels wide.
uint32_t add_shape(Renderer &r, Topology topology, const std::vector<float> &positions,
                   const std::vector<uint32_t> &indices, std::array<float, 4> color, uint32_t flags,
                   float width = 1.0f) {
    GeometryDesc gd;
    gd.topology = topology;
    gd.positions = positions.data();
    gd.vertex_count = positions.size() / 3;
    gd.indices = indices.data();
    gd.index_count = indices.size();
    const uint32_t instance = r.add_instance(r.add_geometry(gd));
    InstanceDesc id;
    id.color = color;
    id.flags = flags;
    id.line_width = width;
    r.set_instance(instance, id);
    return instance;
}

// The rectangle [x0, x1] x [y0, y1] in the plane z, facing +z.
uint32_t add_rect(Renderer &r, float x0, float y0, float x1, float y1, float z, std::array<float, 4> color,
                  uint32_t flags) {
    return add_shape(r, Topology::Triangles, {x0, y0, z, x1, y0, z, x1, y1, z, x0, y1, z}, {0, 1, 2, 0, 2, 3}, color,
                     flags);
}

// Whether the pixel of the last draw() at `p` is (red, green, blue), give or take `tol`.
bool pixel_is(const Stage &s, std::array<uint32_t, 2> p, int red, int green, int blue, int tol = 2) {
    const uint8_t *c = &s.image[(size_t(p[1]) * Stage::kSize + p[0]) * 4];
    return std::abs(c[0] - red) <= tol && std::abs(c[1] - green) <= tol && std::abs(c[2] - blue) <= tol;
}

PickResult pick_pixel(Stage &s, std::array<uint32_t, 2> p) {
    PickResult hit;
    bool done = false;
    s.r.pick(p[0], p[1], Stage::kSize, Stage::kSize, [&](const PickResult &res) {
        hit = res;
        done = true;
    });
    while (!done)
        s.dev.process_events();
    return hit;
}

// The viewer's clip range for a model of radius 50: near and far 1e3 times the radius either way of it, a
// ratio of 1e6. With a 24-bit depth buffer and the usual depth mapping that leaves a step of several units
// between depth values at 2000 away, and surfaces closer together than that fight.
constexpr float kViewNear = 0.05f, kViewFar = 5e4f;

// A large model seen from far away: a face just in front of another wins everywhere, and picking finds it.
void test_depth_far(NativeDevice &dev) {
    // Drawn in either order: where the two land on one depth value, the one drawn last would win.
    for (const bool green_first : {false, true}) {
        Stage s(dev, -1, 1, -1, 1);
        s.perspective(2000, 30, kViewNear, kViewFar);
        // Red at z = 0, green 0.5 nearer (a 2.5e-4 part of the distance) over its right half.
        uint32_t red = 0, green = 0;
        if (green_first)
            green = add_rect(s.r, 0, -300, 300, 300, 0.5f, {0, 1, 0, 1}, kUnlit | kDoubleSided);
        red = add_rect(s.r, -300, -300, 300, 300, 0, {1, 0, 0, 1}, kUnlit | kDoubleSided);
        if (!green_first)
            green = add_rect(s.r, 0, -300, 300, 300, 0.5f, {0, 1, 0, 1}, kUnlit | kDoubleSided);
        s.draw();
        int wrong = 0, samples = 0;
        for (float x = -250; x <= 250; x += 12.5f)
            for (float y = -250; y <= 250; y += 12.5f) {
                if (std::fabs(x) < 10)
                    continue;
                ++samples;
                wrong += !(x < 0 ? pixel_is(s, s.pixel_of(x, y), 255, 0, 0) : pixel_is(s, s.pixel_of(x, y), 0, 255, 0));
            }
        if (wrong)
            std::fprintf(stderr, "  depth_far: %d of %d samples show the face behind\n", wrong, samples);
        CHECK(wrong == 0);

        // Picks find the nearer face, and where on it.
        s.plane_z = 0.5f;
        PickResult hit = pick_pixel(s, s.pixel_of(150, 100));
        CHECK(hit.hit && hit.instance == green);
        CHECK(close(hit.world[0], 150, 4) && close(hit.world[1], 100, 4) && close(hit.world[2], 0.5f, 1e-3f));
        s.plane_z = 0;
        hit = pick_pixel(s, s.pixel_of(-150, -100));
        CHECK(hit.hit && hit.instance == red);
        CHECK(close(hit.world[0], -150, 4) && close(hit.world[1], -100, 4) && close(hit.world[2], 0, 1e-3f));
        CHECK(!pick_pixel(s, s.pixel_of(-500, 0)).hit);
    }
}

// Feature edges on their (kDepthBack) faces win, and an edge just behind a face stays hidden: seen from far
// away and up close, square on and at a grazing angle (an I-beam's flange over the web-flange junction).
void test_edges_on_faces(NativeDevice &dev) {
    for (const float eye : {2000.0f, 3.0f})
        for (const float tilt : {0.0f, 2.75f}) { // z = tilt * y: square on, or turned 70 degrees
            Stage s(dev, -1, 1, -1, 1);
            s.perspective(eye, 30, kViewNear, kViewFar);
            const float h = eye * 0.12f; // the face spans [-h, h] in x and in y
            // How far behind the face (in z) the hidden edge runs: a 2.5e-4 part of the distance square on. At
            // the grazing angle a line 4 pixels wide, flat across its width, cuts into the face's depth over
            // that width (as three.js' wide lines do): there the gap is wider than that, to look at the depth
            // bias alone.
            const float gap = tilt == 0.0f ? eye * 2.5e-4f : 0.15f * h;
            auto z_at = [&](float y) { return tilt * y; };
            add_shape(s.r, Topology::Triangles, {-h, -h, z_at(-h), h, -h, z_at(-h), h, h, z_at(h), -h, h, z_at(h)},
                      {0, 1, 2, 0, 2, 3}, {0.5f, 0.5f, 0.5f, 1}, kUnlit | kDoubleSided | kDepthBack);
            // On the face: a line along x at y = -h / 3 and one along y at x = 0 (to y = 0). Behind it: a
            // line along x at y = h / 3.
            const float ya = -h / 3, yb = h / 3;
            add_shape(s.r, Topology::Lines,
                      {-0.9f * h, ya, z_at(ya), 0.9f * h, ya, z_at(ya), 0, -0.9f * h, z_at(-0.9f * h), 0, 0, z_at(0),
                       -0.9f * h, yb, z_at(yb) - gap, 0.9f * h, yb, z_at(yb) - gap},
                      {0, 1, 2, 3, 4, 5}, {0, 0, 0, 1}, kUnlit | kNoPick, 4.0f);
            s.draw();
            auto at = [&](float x, float y, float z) {
                s.plane_z = z;
                return s.pixel_of(x, y);
            };
            const auto face = at(0.6f * h, 0.6f * h, z_at(0.6f * h));
            const uint8_t *fc = &s.image[(size_t(face[1]) * Stage::kSize + face[0]) * 4];
            CHECK(fc[0] > 100 && fc[0] == fc[1] && fc[1] == fc[2]);
            int edge_missing = 0, hidden_shown = 0, samples = 0;
            for (float t = -0.8f; t <= 0.8f; t += 0.05f) {
                if (std::fabs(t) < 0.1f)
                    continue;
                ++samples;
                edge_missing += !pixel_is(s, at(t * h, ya, z_at(ya)), 0, 0, 0, 8);
                hidden_shown += !pixel_is(s, at(t * h, yb, z_at(yb)), fc[0], fc[1], fc[2], 8);
            }
            for (float t = -0.8f; t <= -0.45f; t += 0.05f) {
                ++samples;
                edge_missing += !pixel_is(s, at(0, t * h, z_at(t * h)), 0, 0, 0, 8);
            }
            if (edge_missing || hidden_shown)
                std::fprintf(stderr,
                             "  edges (eye %g, tilt %g): %d edge samples lost to the face, %d hidden ones "
                             "shown, of %d\n",
                             eye, tilt, edge_missing, hidden_shown, samples);
            CHECK(edge_missing == 0);
            CHECK(hidden_shown == 0);
        }
}

// A mesh of boxes ([x0, y0, z0, x1, y1, z1] each, a draw range per box named "a", "b", ...) as a GLB with one
// double-sided material, each corner turned by `turn` radians about x. `open`: the box left without its top.
Bytes boxes_glb(const std::vector<std::array<float, 6>> &boxes, float turn = 0.0f, int open = -1) {
    const uint32_t faces[36] = {0, 2, 1, 0, 3, 2, 0, 1, 5, 0, 5, 4, 3, 7, 6, 3, 6, 2,
                                0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5, 4, 5, 6, 4, 6, 7};
    std::vector<float> pos;
    std::vector<uint32_t> idx;
    std::string names, ranges;
    for (size_t b = 0; b < boxes.size(); ++b) {
        const auto &x = boxes[b];
        const uint32_t base = uint32_t(pos.size() / 3), first = uint32_t(idx.size());
        for (int c = 0; c < 8; ++c) {
            const float y = x[(c & 2) ? 4 : 1], z = x[(c & 4) ? 5 : 2];
            pos.push_back(x[((c + 1) & 2) ? 3 : 0]);
            pos.push_back(y * std::cos(turn) - z * std::sin(turn));
            pos.push_back(y * std::sin(turn) + z * std::cos(turn));
        }
        const int count = int(b) == open ? 30 : 36;
        for (int i = 0; i < count; ++i)
            idx.push_back(base + faces[i]);
        const std::string n(1, char('a' + b)), sep = b ? "," : "";
        names.append(sep).append("\"").append(n).append("\":[\"").append(n).append("\",\"*\"]");
        ranges.append(sep).append("\"").append(n).append("\":[").append(std::to_string(first)).append(",");
        ranges.append(std::to_string(count)).append("]");
    }
    GlbBuilder g;
    const int p = g.floats(pos, "VEC3", 3), i = g.indices(idx);
    return g.finish(R"("scene":0,"scenes":[{"nodes":[0],"extras":{"id_hierarchy":{)" + names +
                    R"(},"draw_ranges_n":{)" + ranges +
                    R"(}}}],"nodes":[{"name":"n","mesh":0}],"materials":[{"doubleSided":true,
        "pbrMetallicRoughness":{"baseColorFactor":[0.5,0.5,0.5,1],"metallicFactor":0}}],
        "meshes":[{"primitives":[{"material":0,"attributes":{"POSITION":)" +
                    std::to_string(p) + R"(},"indices":)" + std::to_string(i) + "}]}]");
}

// A plate thinner than a pixel on two beams, seen from above at ever lower angles: none of the beams' edges,
// which run along the plate's underside, comes through it, and the plate's own outline is whole. With one sample a
// pixel too.
void test_edges_under_plate(NativeDevice &dev, uint32_t samples_a_pixel) {
    const float eye = 30, h = 2.5f;
    const float pixel = 2 * eye * std::tan(15 * 3.14159265f / 180) / Stage::kSize;
    for (const float width : {1.0f, 2.0f})
        for (const float degrees : {0.0f, 45.0f, 70.0f, 80.0f})
            for (const float thick : {0.1f * pixel, 0.5f * pixel}) {
                const std::vector<std::array<float, 6>> plate = {{-h, -h, -thick, h, h, 0}};
                auto all = plate;
                all.push_back({-0.05f, -0.9f * h, -0.5f, 0.05f, 0.9f * h, -thick});
                all.push_back({-0.9f * h, -0.05f, -0.5f, 0.9f * h, 0.05f, -thick});
                const float turn = -degrees * 3.14159265f / 180;
                GlbOptions options;
                options.feature_edge_angle_deg = 30.0f;
                options.line_color = {1, 0, 0, 1};
                options.line_width = width;
                Stage alone(dev, -1, 1, -1, 1), s(dev, -1, 1, -1, 1);
                for (Stage *st : {&alone, &s}) {
                    st->perspective(eye, 30, kViewNear, kViewFar);
                    st->r.set_sample_count(samples_a_pixel);
                    load_glb_bytes(st->r, boxes_glb(st == &s ? all : plate, turn), options);
                    st->draw();
                }
                int shown = 0, samples = 0, missing = 0;
                for (int i = 0; i <= 170; ++i)
                    for (int k = 0; k <= 170; ++k) {
                        const float u = -0.85f + 0.01f * float(i), v = -0.85f + 0.01f * float(k);
                        const float y = v * h * std::cos(turn), z = v * h * std::sin(turn);
                        s.plane_z = z;
                        const auto px = s.pixel_of(u * h, y);
                        const uint8_t *c = &alone.image[(size_t(px[1]) * Stage::kSize + px[0]) * 4];
                        ++samples;
                        shown += !pixel_is(s, px, c[0], c[1], c[2], 4);
                    }
                // The outline: red in some pixel next to where each side runs.
                for (int i = 0; i <= 36; ++i)
                    for (const float t = -0.9f + 0.05f * float(i);
                         const auto &q : {std::array<float, 2>{t, -1}, {t, 1}, {-1, t}, {1, t}}) {
                        s.plane_z = q[1] * h * std::sin(turn);
                        const auto px = s.pixel_of(q[0] * h, q[1] * h * std::cos(turn));
                        bool red = false;
                        for (int dx = -1; dx <= 1; ++dx)
                            for (int dy = -1; dy <= 1; ++dy) {
                                const uint8_t *c = &s.image[(size_t(px[1] + dy) * Stage::kSize + px[0] + dx) * 4];
                                red |= c[0] > c[1] + 60;
                            }
                        missing += !red;
                    }
                if (shown || missing)
                    std::fprintf(stderr,
                                 "  under plate (%u samples, %g px wide, %g deg, %g thick): %d of %d samples show what "
                                 "is below, "
                                 "%d of the outline missing\n",
                                 samples_a_pixel, width, degrees, thick, shown, samples, missing);
                CHECK(shown == 0);
                CHECK(missing == 0);
            }
}

// A see-through overlay face (kDepthOffset) a little behind a model face, as a cell box lies just inside the plate
// modelled over it: the overlay shows over the whole face, at any angle. A depth bias worked out triangle by
// triangle let the plate win on some of the overlay's triangles, which cut it into wedges.
void test_overlay_under_plate(NativeDevice &dev) {
    const float eye = 30, h = 2.5f;
    const float pixel = 2 * eye * std::tan(15 * 3.14159265f / 180) / Stage::kSize;
    const uint32_t overlay = kUnlit | kNoPick | kDepthOffset | kTransparent | kDoubleSided;
    // (how far behind, its depth_reach, whether it shows): a modelled gap wider than the pixels shows only with a
    // reach across it along the line of sight (3 / cos 72 degrees, under 10, on the steepest ray), and then
    // everywhere; without one the face in front hides all of it, never a wedge.
    const std::array<std::array<float, 3>, 4> cases = {
        {{0.25f * pixel, 0, 1}, {0.5f * pixel, 0, 1}, {3 * pixel, 10 * pixel, 1}, {3 * pixel, 0, 0}}};
    for (const float degrees : {0.0f, 45.0f, 70.0f})
        for (const auto &[behind, reach, shows] : cases) {
            const float turn = -degrees * 3.14159265f / 180, cs = std::cos(turn), sn = std::sin(turn);
            // The plane z = -behind turned as boxes_glb turns its boxes: (y, z) -> (y cos - z sin, y sin + z cos).
            std::vector<float> rect;
            // A little larger than the plate: seen at an angle, a rect behind the face is offset on screen from it.
            const float r = 1.1f * h;
            for (const auto &[x, y] : {std::array<float, 2>{-r, -r}, {r, -r}, {r, r}, {-r, r}})
                rect.insert(rect.end(), {x, y * cs + behind * sn, y * sn - behind * cs});
            Stage alone(dev, -1, 1, -1, 1), s(dev, -1, 1, -1, 1);
            for (Stage *st : {&alone, &s}) {
                st->perspective(eye, 30, kViewNear, kViewFar);
                load_glb_bytes(st->r, boxes_glb({{-h, -h, -0.5f, h, h, 0}}, turn), GlbOptions{});
                if (st == &s) {
                    const uint32_t id =
                        add_shape(st->r, Topology::Triangles, rect, {0, 1, 2, 0, 2, 3}, {0, 0, 1, 0.5f}, overlay);
                    InstanceDesc d = st->r.instance_desc(id);
                    d.depth_reach = reach;
                    st->r.set_instance(id, d);
                }
                st->draw();
            }
            int hidden = 0, samples = 0;
            for (int i = 0; i <= 170; ++i)
                for (int k = 0; k <= 170; ++k) {
                    const float u = -0.85f + 0.01f * float(i), v = -0.85f + 0.01f * float(k);
                    s.plane_z = v * h * sn;
                    const auto px = s.pixel_of(u * h, v * h * cs);
                    const uint8_t *a = &alone.image[(size_t(px[1]) * Stage::kSize + px[0]) * 4];
                    const uint8_t *c = &s.image[(size_t(px[1]) * Stage::kSize + px[0]) * 4];
                    ++samples;
                    // Half blue over the plate: its blue up, or its red down, by a good part of the way.
                    hidden += int(c[2]) - int(a[2]) < 20 && int(a[0]) - int(c[0]) < 20;
                }
            const int wrong = shows > 0 ? hidden : samples - hidden;
            if (wrong)
                std::fprintf(stderr, "  overlay under plate (%g deg, %g behind, reach %g): %d of %d samples %s\n",
                             degrees, behind, reach, wrong, samples, shows > 0 ? "hidden" : "shown");
            CHECK(wrong == 0);
        }
}

// A part of a mesh: corners (3 floats each) and triangles.
struct Part {
    std::vector<float> positions;
    std::vector<uint32_t> indices;
};

// The flat sheet through four corners, in their order round it.
Part sheet(const std::vector<float> &corners) {
    return {corners, {0, 1, 2, 0, 2, 3}};
}

// `parts` as one mesh of a GLB, a draw range each, turned by `degrees` about x.
Bytes parts_glb(const std::vector<Part> &parts, float degrees = 0.0f) {
    const float turn = degrees * 3.14159265f / 180, cs = std::cos(turn), sn = std::sin(turn);
    std::vector<float> pos;
    std::vector<uint32_t> idx;
    std::string names, ranges;
    for (size_t k = 0; k < parts.size(); ++k) {
        const Part &p = parts[k];
        const std::string name = "\"p" + std::to_string(k) + "\"", comma = k ? "," : "";
        names.append(comma).append(name).append(":[").append(name).append(",\"*\"]");
        ranges.append(comma).append(name).append(":[").append(std::to_string(idx.size())).append(",");
        ranges.append(std::to_string(p.indices.size())).append("]");
        for (const uint32_t i : p.indices)
            idx.push_back(uint32_t(pos.size() / 3) + i);
        for (size_t v = 0; v < p.positions.size(); v += 3) {
            const float x = p.positions[v], y = p.positions[v + 1], z = p.positions[v + 2];
            pos.insert(pos.end(), {x, y * cs - z * sn, y * sn + z * cs});
        }
    }
    GlbBuilder b;
    const int p = b.floats(pos, "VEC3", 3), i = b.indices(idx);
    return b.finish(R"("scene":0,"scenes":[{"nodes":[0],"extras":{"id_hierarchy":{)" + names +
                    R"(},"draw_ranges_n":{)" + ranges +
                    R"(}}}],"nodes":[{"name":"n","mesh":0}],"materials":[{"doubleSided":true,
        "pbrMetallicRoughness":{"baseColorFactor":[0.5,0.5,0.5,1],"metallicFactor":0}}],
        "meshes":[{"primitives":[{"material":0,"attributes":{"POSITION":)" +
                    std::to_string(p) + R"(},"indices":)" + std::to_string(i) + "}]}]");
}

// The camera of these tests: `eye` from the origin, 30 degrees high. A pixel at the origin, in the world.
float pixel_at(float eye) {
    return 2 * eye * std::tan(15 * 3.14159265f / 180) / Stage::kSize;
}

// How much of each pixel the feature edges of a model cover: its picture against the same one without them, by the
// green that red lines take away.
struct Coverage {
    std::vector<float> of;
    float at(int x, int y) const {
        return of[size_t(y) * Stage::kSize + size_t(x)];
    }
    float column(int x, int y0, int y1) const {
        float sum = 0;
        for (int y = y0; y < y1; ++y)
            sum += at(x, y);
        return sum;
    }
    float all(int x0, int x1) const {
        float sum = 0;
        for (int x = x0; x < x1; ++x)
            sum += column(x, 0, Stage::kSize);
        return sum;
    }
};
Coverage edge_coverage(NativeDevice &dev, const Bytes &glb, float eye, uint32_t samples = 4, bool hdr = false,
                       float width = 1.0f) {
    std::vector<uint8_t> image[2];
    for (const int lines : {0, 1}) {
        Stage s(dev, -1, 1, -1, 1);
        s.perspective(eye, 30, kViewNear, kViewFar);
        s.r.set_background(1, 1, 1);
        s.r.set_sample_count(samples);
        if (hdr) {
            PostSettings post = s.r.post();
            post.hdr = true;
            s.r.set_post(post);
        }
        GlbOptions options;
        options.line_color = {1, 0, 0, 1};
        options.line_width = width;
        options.feature_edge_angle_deg = lines ? 30.0f : 0.0f;
        load_glb_bytes(s.r, glb, options);
        s.draw();
        image[lines] = s.image;
    }
    Coverage c;
    for (size_t i = 1; i < image[0].size(); i += 4)
        c.of.push_back(std::max(0.0f, 1.0f - float(image[1][i]) / std::max(float(image[0][i]), 1.0f)));
    return c;
}

// A line a pixel wide is a pixel wide: the seam of two flat sheets, which each draw it, and a sheet's free border;
// seen straight on, turned and at a low angle, from both sides. The lines run through the middle of a row of pixels:
// on a border between two rows a software driver drops part of a line.
void test_edge_width(NativeDevice &dev) {
    const float eye = 30, h = 2.5f, row = 0.5f * pixel_at(eye);
    for (const uint32_t samples : {4u, 1u})
        for (const float back : {0.0f, 180.0f})
            for (const float degrees : {0.0f, 45.0f, 75.0f}) {
                const float y = row / std::cos((degrees + back) * 3.14159265f / 180);
                const Part low = sheet({-h, -h, 0, h, -h, 0, h, y, 0, -h, y, 0});
                const Part high = sheet({-h, y, 0, h, y, 0, h, h, 0, -h, h, 0});
                const Coverage seam = edge_coverage(dev, parts_glb({low, high}, degrees + back), eye, samples);
                const Coverage border = edge_coverage(dev, parts_glb({low}, degrees + back), eye, samples);
                float widest = 0, narrowest = 9, border_widest = 0, border_narrowest = 9;
                for (int x = 100; x < 156; ++x) {
                    const float w = seam.column(x, 123, 132), b = border.column(x, 123, 132);
                    widest = std::max(widest, w);
                    narrowest = std::min(narrowest, w);
                    border_widest = std::max(border_widest, b);
                    border_narrowest = std::min(border_narrowest, b);
                }
                const bool ok = widest < 1.1f && narrowest > 0.9f && border_widest < 1.1f && border_narrowest > 0.9f;
                if (!ok)
                    std::fprintf(stderr, "  %u samples, %g degrees: seam %.2f to %.2f px, border %.2f to %.2f px\n",
                                 samples, degrees + back, narrowest, widest, border_narrowest, border_widest);
                CHECK(ok);
            }
}

// The line along the foot of a web that stands on a plate is there whole, though the plate hides whatever lies
// beyond the web's face. A sheet and a solid.
void test_edge_foot(NativeDevice &dev) {
    const float eye = 30, h = 2.5f;
    for (const uint32_t samples : {4u, 1u})
        for (const float degrees : {-45.0f, -70.0f})
            for (const bool solid : {false, true}) {
                const float y = 0.5f * pixel_at(eye) / std::cos(degrees * 3.14159265f / 180);
                std::vector<Part> parts = {sheet({-h, -h, 0, h, -h, 0, h, h, 0, -h, h, 0}),
                                           sheet({-2, y, 0, 2, y, 0, 2, y, 1.5f, -2, y, 1.5f})};
                if (solid) {
                    const float back = y + 0.2f;
                    parts[1] = {{-2, y, 0,    2, y, 0,    2, back, 0,    -2, back, 0,
                                 -2, y, 1.5f, 2, y, 1.5f, 2, back, 1.5f, -2, back, 1.5f},
                                {0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4,
                                 1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7}};
                }
                const Coverage c = edge_coverage(dev, parts_glb(parts, degrees), eye, samples);
                float least = 9;
                for (int x = 100; x < 156; ++x)
                    least = std::min(least, c.column(x, 125, 131));
                if (least < 0.9f)
                    std::fprintf(stderr, "  foot of a %s, %u samples, %g degrees: %.2f px\n", solid ? "solid" : "sheet",
                                 samples, degrees, least);
                CHECK(least >= 0.9f);
            }
}

// A plate 6 x 6 along the arc, bent to `radius` (0: flat), its middle at (x, 0, 0), towards the camera.
Part bent_plate(float x, float radius, int facets) {
    Part p;
    for (int i = 0; i <= facets; ++i) {
        const float a = 6 * (float(i) / float(facets) - 0.5f);
        const float px = radius > 0 ? radius * std::sin(a / radius) : a;
        const float pz = radius > 0 ? radius * std::cos(a / radius) - radius : 0;
        p.positions.insert(p.positions.end(), {x + px, -3, pz, x + px, 3, pz});
        const uint32_t n = uint32_t(i) * 2;
        if (i < facets)
            p.indices.insert(p.indices.end(), {n, n + 2, n + 3, n, n + 3, n + 1});
    }
    return p;
}

// A curved plate keeps its outline as far away as a flat one of its size does: an edge fades by the whole smooth
// face, not by the narrow facet beside it.
void test_edge_fade_curved(NativeDevice &dev) {
    const Bytes glb = parts_glb({bent_plate(-4, 6, 32), bent_plate(4, 0, 1)});
    for (const float eye : {45.0f, 90.0f, 180.0f}) {
        const Coverage c = edge_coverage(dev, glb, eye);
        const float unit = 1 / pixel_at(eye);
        const float curved = c.all(0, 128) / (24 * unit), flat = c.all(128, 256) / (24 * unit);
        std::printf("outline from %g away: curved %.2f, flat %.2f of its length\n", eye, curved, flat);
        CHECK(flat > 0.75f && flat < 1.25f);
        CHECK(curved > 0.65f && curved < 1.25f); // by the facet beside each edge: 0.50, 0.46, 0.48
    }
}

// The lines of a dense part do not paint it over from afar: a grating of 60 bars, against the same without lines.
void test_edge_fade_grating(NativeDevice &dev) {
    std::vector<Part> parts;
    for (int k = 0; k < 60; ++k) {
        const float x = 0.5f * float(k) - 15, y0 = -15, y1 = 15, x1 = x + 0.05f, z = -0.3f;
        parts.push_back({{x, y0, z, x1, y0, z, x1, y1, z, x, y1, z, x, y0, 0, x1, y0, 0, x1, y1, 0, x, y1, 0},
                         {0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4,
                          1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7}});
    }
    const Bytes glb = parts_glb(parts, -30);
    // How much of the grating's square the lines cover, and how much they did when an edge was drawn whole from 3
    // times the width it appears at, as strips and by a software driver. That driver leaves out up to a quarter of a
    // thin line, so a real one comes nearer to the bound.
    for (const auto &[eye, was] : {std::pair{65.0f, 0.198f}, {90.0f, 0.103f}, {130.0f, 0.018f}, {250.0f, 0.027f}}) {
        const Coverage c = edge_coverage(dev, glb, eye), hdr = edge_coverage(dev, glb, eye, 4, true);
        const float side = 30 / pixel_at(eye), area = side * side * std::cos(30 * 3.14159265f / 180);
        const float covered = c.all(0, 256) / area, in_hdr = hdr.all(0, 256) / area;
        std::printf("grating from %g away: lines cover %.3f of it, %.3f in the HDR target (it was %.3f)\n", eye,
                    covered, in_hdr, was);
        CHECK(covered <= 0.75f * was);
        CHECK(in_hdr <= 0.75f * was); // there edges did not fade at all
    }
}

// Bars that stand well clear of each other stay lines where they are only 2 pixels wide themselves, all as strong:
// the outer ones as the inner ones, and those with small parts between them as the others.
void test_edge_fade_bars(NativeDevice &dev) {
    const float eye = 90, px = pixel_at(eye), pitch = 12 * px, half = px, length = 160 * px;
    std::vector<Part> parts;
    auto strip = [&](float x0, float y0, float x1, float y1) {
        parts.push_back(sheet({x0, y0, 0, x1, y0, 0, x1, y1, 0, x0, y1, 0}));
    };
    for (int k = 0; k < 11; ++k) {
        const float x = (float(k) - 5) * pitch + px / 2; // edges in the middle of a column: see test_edge_width
        strip(x - half, -length / 2, x + half, length / 2);
    }
    for (int k = 0; k < 12; ++k) // near the middle of three of the bars
        strip((float(k % 3) + 0.4f) * pitch, float(k) * px, (float(k % 3) + 0.6f) * pitch, (float(k) + 0.4f) * px);
    for (const uint32_t samples : {4u, 1u}) {
        const Coverage c = edge_coverage(dev, parts_glb(parts), eye, samples);
        float least = 9, most = 0;
        for (int k = 0; k < 11; ++k) {
            const int at = 128 + (k - 5) * 12;
            float sum = 0;
            for (int x = at - 5; x < at + 5; ++x)
                sum += c.column(x, 60, 100) / 40;
            least = std::min(least, sum);
            most = std::max(most, sum);
        }
        std::printf("bars 2 px wide and 12 apart, %u samples: %.2f to %.2f px of line each\n", samples, least, most);
        CHECK(least > 1.5f && most < 1.15f * least);
    }
}

// Wider lines run together sooner: bars 8 pixels apart are apart with lines of 1 pixel, and one black surface with
// lines of 3, so there they fade.
void test_edge_fade_wide(NativeDevice &dev) {
    const float eye = 90, px = pixel_at(eye), length = 160 * px;
    std::vector<Part> parts;
    for (int k = -8; k <= 8; ++k) {
        const float x = 8 * float(k) * px + px / 2;
        parts.push_back(
            sheet({x - px, -length / 2, 0, x + px, -length / 2, 0, x + px, length / 2, 0, x - px, length / 2, 0}));
    }
    for (const float width : {1.0f, 3.0f}) {
        const Coverage c = edge_coverage(dev, parts_glb(parts), eye, 4, false, width);
        float sum = 0;
        for (int x = 96; x < 160; ++x)
            sum += c.column(x, 60, 100) / (40 * 64);
        std::printf("bars 8 px apart, lines %g px wide: they cover %.2f\n", width, sum);
        CHECK(width > 1 ? sum < 0.15f : sum > 0.2f);
    }
}

// With one sample a pixel an edge is a staircase: about a pixel in every column, no more than half a pixel off.
void test_edge_one_sample(NativeDevice &dev) {
    const float eye = 30, h = 2.5f;
    for (const float degrees : {3.0f, 10.0f, 30.0f}) {
        const float t = std::tan(degrees * 3.14159265f / 180);
        const Coverage c =
            edge_coverage(dev, parts_glb({sheet({-h, -2 * h, 0, h, -2 * h, 0, h, h * t, 0, -h, -h * t, 0})}), eye, 1);
        float least = 9, most = 0, off = 0;
        for (int x = 100; x < 156; ++x) {
            float sum = 0, middle = 0;
            for (int y = 70; y < 186; ++y) {
                sum += c.at(x, y);
                middle += c.at(x, y) * (float(y) + 0.5f);
            }
            least = std::min(least, sum);
            most = std::max(most, sum);
            off = std::max(off, std::fabs(middle / std::max(sum, 1e-6f) - (128 - (float(x) + 0.5f - 128) * t)));
        }
        std::printf("edge at %g degrees, 1 sample: %.2f to %.2f px a column, up to %.2f px off\n", degrees, least, most,
                    off);
        CHECK(least > 0.7f && most < 2.1f);
        CHECK(off < 0.6f);
    }
}

// Lines on a curved skin of plates, with stiffeners close behind it: each seam's line is whole, and nothing of what
// is behind comes through.
void test_edges_on_curved_faces(NativeDevice &dev) {
    const float eye = 30, radius = 4, pixel = pixel_at(eye);
    for (const float degrees : {0.0f, 40.0f, 70.0f})
        for (const float gap : {0.2f * pixel, pixel}) {
            // Four plates round a quarter turn each way of the camera, two high.
            std::vector<Part> skin;
            for (int k = 0; k < 8; ++k) {
                Part p;
                for (int i = 0; i <= 8; ++i) {
                    const float a = (float(k % 4) - 2 + float(i) / 8) * 0.6f, y = k < 4 ? -2.0f : 0.0f;
                    p.positions.insert(p.positions.end(), {radius * std::sin(a), y, radius * std::cos(a) - radius,
                                                           radius * std::sin(a), y + 2, radius * std::cos(a) - radius});
                    const uint32_t n = uint32_t(i) * 2;
                    if (i < 8)
                        p.indices.insert(p.indices.end(), {n, n + 2, n + 3, n, n + 3, n + 1});
                }
                skin.push_back(p);
            }
            std::vector<Part> all = skin;
            for (int k = 0; k < 4; ++k) {
                const float a = (float(k) - 1.5f) * 0.6f, r1 = radius - gap, r0 = r1 - 0.4f;
                all.push_back(sheet({r0 * std::sin(a), -1.9f, r0 * std::cos(a) - radius, r1 * std::sin(a), -1.9f,
                                     r1 * std::cos(a) - radius, r1 * std::sin(a), 1.9f, r1 * std::cos(a) - radius,
                                     r0 * std::sin(a), 1.9f, r0 * std::cos(a) - radius}));
            }
            GlbOptions options;
            options.feature_edge_angle_deg = 30.0f;
            options.line_color = {1, 0, 0, 1};
            Stage alone(dev, -1, 1, -1, 1), s(dev, -1, 1, -1, 1);
            for (Stage *st : {&alone, &s}) {
                st->perspective(eye, 30, kViewNear, kViewFar);
                load_glb_bytes(st->r, parts_glb(st == &s ? all : skin, -degrees), options);
                st->draw();
            }
            const float cs = std::cos(-degrees * 3.14159265f / 180), sn = std::sin(-degrees * 3.14159265f / 180);
            // The pixel showing the skin's point at angle a and height y.
            auto pixel_on = [&](float a, float y) {
                const float x = radius * std::sin(a), z = radius * std::cos(a) - radius;
                s.plane_z = y * sn + z * cs;
                return s.pixel_of(x, y * cs - z * sn);
            };
            int through = 0, lost = 0;
            for (int i = -110; i <= 110; ++i)
                for (int k = -90; k <= 90; ++k) {
                    const float a = 0.01f * float(i), y = 0.02f * float(k);
                    const auto p = pixel_on(a, y);
                    const uint8_t *c = &alone.image[(size_t(p[1]) * Stage::kSize + p[0]) * 4];
                    through += !pixel_is(s, p, c[0], c[1], c[2], 4);
                }
            auto is_red = [&](std::array<uint32_t, 2> p) {
                bool red = false;
                for (int dx = -1; dx <= 1; ++dx)
                    for (int dy = -1; dy <= 1; ++dy) {
                        const uint8_t *c =
                            &s.image[(size_t(int(p[1]) + dy) * Stage::kSize + size_t(int(p[0]) + dx)) * 4];
                        red |= c[0] > c[1] + 60;
                    }
                return red;
            };
            for (int i = -55; i <= 55; ++i)
                lost += !is_red(pixel_on(0.02f * float(i), 0));
            for (int k = -36; k <= 36; ++k)
                for (const float a : {-0.6f, 0.0f, 0.6f})
                    lost += !is_red(pixel_on(a, 0.05f * float(k)));
            if (through || lost)
                std::fprintf(stderr, "  curved skin, %g degrees, %g behind it: %d samples come through, %d lost\n",
                             degrees, gap, through, lost);
            CHECK(through == 0);
            CHECK(lost == 0);
        }
}

// So many triangles out of view that the scene is culled on the GPU.
void make_large(Stage &s) {
    const int n = 1001;
    std::vector<float> positions;
    std::vector<uint32_t> indices;
    grid(n, positions, indices);
    const uint32_t id = add_shape(s.r, Topology::Triangles, positions, indices, {0, 0, 1, 1}, kUnlit);
    InstanceDesc d = s.r.instance_desc(id);
    d.model = scaled(1, 1, 500, 0, 0);
    s.r.set_instance(id, d);
}

// An edge does not show in front of an object that is nearer than it, not even a solid's silhouette, which is drawn
// half a pixel beside its place. The object is a sheet without edges of its own, and right behind its border, a little
// askew to it, runs the edge of a block or of another sheet.
void test_edges_behind(NativeDevice &dev) {
    const float eye = 30, h = 2.5f, px = pixel_at(eye);
    for (const bool large : {false, true})
        for (const uint32_t samples : {4u, 1u})
            for (const bool block : {true, false})
                for (const float gap : {0.5f, 1.0f}) {
                    int shown = 0, looked = 0;
                    for (const float degrees : {0.0f, 45.0f, 75.0f})
                        for (const float off : {-0.25f, 0.25f, 0.75f}) {
                            const float turn = degrees * 3.14159265f / 180, cs = std::cos(turn), sn = std::sin(turn);
                            const float y0 = off * px / cs, askew = 1.5f * px / cs, z = -gap * px;
                            if (large && (gap != 1.0f || degrees != 45.0f || std::fabs(off) > 0.5f))
                                continue; // the same shaders: a few are enough
                            Part back = sheet({-h, -h, z, h, -h, z, h, y0 + askew, z, -h, y0 - askew, z});
                            if (block) {
                                for (int c = 0; c < 4; ++c)
                                    back.positions.insert(
                                        back.positions.end(),
                                        {back.positions[size_t(c) * 3], back.positions[size_t(c) * 3 + 1], z - 0.5f});
                                for (uint32_t c = 0; c < 4; ++c)
                                    for (const uint32_t v :
                                         {c, c + 4, (c + 1) % 4, (c + 1) % 4, c + 4, (c + 1) % 4 + 4})
                                        back.indices.push_back(v);
                                back.indices.insert(back.indices.end(), {4, 6, 5, 4, 7, 6});
                            }
                            Stage s(dev, -1, 1, -1, 1);
                            s.perspective(eye, 30, kViewNear, kViewFar);
                            s.r.set_sample_count(samples);
                            GlbOptions options;
                            options.feature_edge_angle_deg = 30.0f;
                            options.line_color = {1, 0, 0, 1};
                            load_glb_bytes(s.r, parts_glb({back}, degrees), options);
                            std::vector<float> front;
                            for (const auto &[x, y] : {std::array<float, 2>{-h, -h}, {h, -h}, {h, 0}, {-h, 0}})
                                front.insert(front.end(), {x, y * cs, y * sn});
                            add_shape(s.r, Topology::Triangles, front, {0, 1, 2, 0, 2, 3}, {0, 0, 1, 1}, kUnlit);
                            if (large)
                                make_large(s);
                            s.draw();
                            s.draw();
                            CHECK(s.r.stats().gpu_culled == large);
                            // The front sheet's top border is the picture's middle row: every pixel wholly on it.
                            for (int x = 100; x < 156; ++x)
                                for (int y = 128; y < 136; ++y) {
                                    const uint8_t *c = &s.image[(size_t(y) * Stage::kSize + size_t(x)) * 4];
                                    ++looked;
                                    shown += c[0] > 4 || c[2] < 251;
                                }
                        }
                    if (shown)
                        std::fprintf(stderr, "  %s %g px behind, %u samples, %s path: %d of %d pixels show it\n",
                                     block ? "block" : "sheet", gap, samples, large ? "large" : "small", shown, looked);
                    CHECK(shown == 0);
                }
}

// Parts that a nearer face covers darken no pixel of it, from wherever they are seen: the camera walks round the face
// and away from it, for both ways an edge can get its depth on the GPU culling's path (near and far chunks) and for the
// CPU culling's, with one sample a pixel and with four. The parts are slim, and lie at all angles: on a face seen
// almost edge-on, half a pixel beside its edge is a long way towards the camera. They lie on either side of the face's
// border, next to each other in the mesh, as the occlusion culling would leave out a chunk that is covered as a whole.
void test_edges_covered(NativeDevice &dev) {
    std::vector<Part> parts;
    for (int k = 0; k < 160; ++k) {
        const auto part_of = [&](float step) { // evenly spread over 0 to 1, in an order of its own
            const float v = (float(k) + 0.5f) * step;
            return v - std::floor(v);
        };
        const float x = (k % 2 ? 1.0f : -1.0f) * (0.1f + 1.9f * part_of(0.618034f)), y = 4 * part_of(0.754878f) - 2;
        const float a = 6.2831853f * part_of(0.569840f), b = 6.2831853f * part_of(0.438579f);
        const float u[3] = {std::cos(a), std::sin(a), 0};
        const float v[3] = {-std::sin(a) * std::cos(b), std::cos(a) * std::cos(b), std::sin(b)};
        const float w[3] = {std::sin(a) * std::sin(b), -std::cos(a) * std::sin(b), std::cos(b)};
        Part box;
        for (int c = 0; c < 8; ++c)
            for (int i = 0; i < 3; ++i)
                box.positions.push_back((i == 0   ? x
                                         : i == 1 ? y
                                                  : -0.75f) +
                                        ((c + 1) & 2 ? 0.45f : -0.45f) * u[i] + (c & 2 ? 0.05f : -0.05f) * v[i] +
                                        (c & 4 ? 0.025f : -0.025f) * w[i]);
        box.indices = {0, 2, 1, 0, 3, 2, 0, 1, 5, 0, 5, 4, 3, 7, 6, 3, 6, 2,
                       0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5, 4, 5, 6, 4, 6, 7};
        parts.push_back(box);
    }
    const Bytes glb = parts_glb(parts);
    enum Path { Cpu, GpuNear, GpuFar };
    for (const Path path : {Cpu, GpuNear, GpuFar}) {
        Stage alone(dev, -1, 1, -1, 1), s(dev, -1, 1, -1, 1);
        for (Stage *st : {&alone, &s}) {
            add_shape(st->r, Topology::Triangles, {-90, -90, 0, 0, -90, 0, 0, 90, 0, -90, 90, 0}, {0, 1, 2, 0, 2, 3},
                      {0, 0, 1, 1}, kUnlit);
            st->r.set_edge_min_face(0); // the thinnest parts too
        }
        GlbOptions options;
        options.feature_edge_angle_deg = 30.0f;
        options.line_color = {1, 0, 0, 1};
        load_glb_bytes(s.r, glb, options);
        if (path != Cpu)
            make_large(s);
        s.r.set_edge_lod(path == GpuFar ? 48.0f : 0.0f);
        for (const uint32_t samples : {4u, 1u})
            for (const bool hdr : {false, true}) {
                int shown = 0, looked = 0, views = 0;
                float worst[3] = {};
                int most = 0;
                for (Stage *st : {&alone, &s}) {
                    st->r.set_sample_count(samples);
                    PostSettings post = st->r.post();
                    post.hdr = hdr;
                    st->r.set_post(post);
                }
                for (int step = 0; step < 60; ++step) {
                    const float eye = 25 + 0.75f * float(step), tilt = 1.3f * std::fabs(std::sin(0.9f * float(step)));
                    const float round = 2.399963f * float(step);
                    const float z[3] = {std::sin(tilt) * std::cos(round), std::sin(tilt) * std::sin(round),
                                        std::cos(tilt)};
                    const float len = std::sqrt(z[0] * z[0] + z[2] * z[2]);
                    const float x[3] = {z[2] / len, 0, -z[0] / len};
                    const float y[3] = {z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2],
                                        z[0] * x[1] - z[1] * x[0]};
                    const Mat4 view{x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, 0, 0, -eye, 1};
                    for (Stage *st : {&alone, &s}) {
                        st->perspective(eye, 30, kViewNear, kViewFar);
                        st->r.set_camera(view.data(), st->persp_proj.data(), false);
                        st->draw();
                    }
                    CHECK(s.r.stats().gpu_culled == (path != Cpu));
                    // The pixels of the face that are not next to its border.
                    auto blue = [&](int px, int py) {
                        const uint8_t *c = &alone.image[(size_t(py) * Stage::kSize + size_t(px)) * 4];
                        return c[2] > c[0] + 100 && c[2] > c[1] + 100;
                    };
                    int here = 0;
                    for (int py = 2; py < int(Stage::kSize) - 2; ++py)
                        for (int px = 2; px < int(Stage::kSize) - 2; ++px) {
                            if (!blue(px - 2, py - 2) || !blue(px + 2, py - 2) || !blue(px - 2, py + 2) ||
                                !blue(px + 2, py + 2))
                                continue;
                            ++looked;
                            const size_t at = (size_t(py) * Stage::kSize + size_t(px)) * 4;
                            for (size_t i = at; i < at + 3; ++i)
                                if (std::abs(int(s.image[i]) - int(alone.image[i])) > 2) {
                                    ++here;
                                    break;
                                }
                        }
                    shown += here;
                    views += here > 0;
                    if (here > most) {
                        most = here;
                        worst[0] = eye, worst[1] = tilt, worst[2] = round;
                    }
                }
                CHECK(looked > 100000);
                if (shown)
                    std::fprintf(stderr,
                                 "  %s, %u samples%s: %d of %d pixels of the face show what it covers, in %d of 60 "
                                 "views, most (%d) from %g away, tilted %g towards %g\n",
                                 path == Cpu       ? "culled on the CPU"
                                 : path == GpuNear ? "near chunks"
                                                   : "far chunks",
                                 samples, hdr ? ", HDR target" : "", shown, looked, views, most, worst[0], worst[1],
                                 worst[2]);
                CHECK(shown == 0);
            }
        if (path != Cpu) { // the parts were drawn, and in the chunks this is about
            RenderStats st;
            bool done = false;
            s.r.read_cull_stats([&](const RenderStats &res) {
                st = res;
                done = true;
            });
            while (!done)
                dev.process_events();
            CHECK(st.line_chunks_drawn > 0);
            CHECK(st.line_chunks_far == (path == GpuFar ? st.line_chunks_drawn : 0));
        }
    }
}

// A chunk's lines lie in the same pixels with either way to get their depth, near and far: else what is far shows as a
// patch of its own next to what is near. Slats a few pixels wide, their outlines half a pixel onto them.
void test_edges_same_near_and_far(NativeDevice &dev) {
    std::vector<Part> parts;
    const float c = std::cos(0.4f), n = std::sin(0.4f);
    for (int k = -15; k < 15; ++k) {
        std::vector<float> at;
        for (const auto &[u, v] : {std::pair{-0.6f, 0.0f}, {0.6f, 0.0f}, {0.6f, 0.045f}, {-0.6f, 0.045f}}) {
            const float y = v + 0.09f * float(k);
            at.insert(at.end(), {c * u - n * y, n * u + c * y, 0});
        }
        parts.push_back(sheet(at));
        // And the same with thickness: outlines with two faces.
        Part slat = parts.back();
        slat.positions.insert(slat.positions.end(), at.begin(), at.end());
        for (size_t i = 0; i < 24; i += 3) {
            slat.positions[i] += 1.4f;
            slat.positions[i + 2] = i < 12 ? -0.02f : 0.0f;
        }
        for (size_t i = 0; i < 24; i += 3) { // seen at a slant: more of its edges are outlines
            const float y = slat.positions[i + 1], z = slat.positions[i + 2];
            slat.positions[i + 1] = 0.8f * y - 0.6f * z;
            slat.positions[i + 2] = 0.6f * y + 0.8f * z;
        }
        slat.indices = {0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4,
                        1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7};
        parts.push_back(slat);
    }
    GlbOptions options;
    options.feature_edge_angle_deg = 30.0f;
    options.line_color = {0, 0, 0, 1};
    Stage s(dev, -1.4f, 1.4f, -1.4f, 1.4f);
    s.r.set_background(1, 1, 1);
    s.r.set_edge_min_face(0); // no fading
    load_glb_bytes(s.r, parts_glb(parts), options);
    make_large(s);
    for (const uint32_t samples : {4u, 1u}) {
        s.r.set_sample_count(samples);
        std::vector<uint8_t> image[2];
        for (const int far : {0, 1}) {
            s.r.set_edge_lod(far ? INFINITY : 0.0f);
            s.draw();
            s.draw();
            image[far] = s.image;
            RenderStats st;
            bool done = false;
            s.r.read_cull_stats([&](const RenderStats &res) {
                st = res;
                done = true;
            });
            while (!done)
                dev.process_events();
            CHECK(st.gpu_culled && st.line_chunks_drawn > 0);
            CHECK(st.line_chunks_far == (far ? st.line_chunks_drawn : 0));
        }
        int lines = 0, other = 0;
        for (size_t i = 1; i < image[0].size(); i += 4) {
            lines += image[0][i] < 60;
            other += std::abs(int(image[0][i]) - int(image[1][i])) > 48;
        }
        std::printf("near and far, %u samples: %d dark pixels, %d differ\n", samples, lines, other);
        CHECK(lines > 1000);
        CHECK(other <= lines / 50);
    }
}

// Webs that stand on a plate's far side, seen through it: straight behind it each is a line on screen, its plane steep
// enough to come metres towards the camera within a pixel. No line of theirs comes through the plate, however its depth
// is worked out, and all show once the plate is gone.
void test_edges_of_hidden_webs(NativeDevice &dev) {
    const float eye = 30, pixel = 2 * eye * std::tan(15 * 3.14159265f / 180) / Stage::kSize;
    const Part plate = sheet({-3, -3, 0, 3, -3, 0, 3, 3, 0, -3, 3, 0});
    std::vector<Part> webs;
    for (int k = -20; k <= 20; ++k) {
        // Thin boxes: an outline with both its faces on one side is drawn half a pixel onto them. A line comes 0.75
        // pixels before its place at most, and the boxes begin a pixel behind the plate.
        const float x = 0.12f * float(k), w = 0.02f, top = -pixel, low = top - 0.4f;
        webs.push_back({{x, -2.5f, low, x + w, -2.5f, low, x + w, 2.5f, low, x, 2.5f, low, //
                         x, -2.5f, top, x + w, -2.5f, top, x + w, 2.5f, top, x, 2.5f, top},
                        {0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4,
                         1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7}});
    }
    std::vector<Part> both = webs;
    both.push_back(plate);
    GlbOptions options;
    options.feature_edge_angle_deg = 30.0f;
    options.line_color = {1, 0, 0, 1};
    for (const float degrees : {0.0f, 20.0f}) {
        Stage alone(dev, -1, 1, -1, 1), s(dev, -1, 1, -1, 1), open(dev, -1, 1, -1, 1);
        for (const auto &[st, parts] :
             {std::pair<Stage *, std::vector<Part>>{&alone, {plate}}, {&s, both}, {&open, webs}}) {
            st->perspective(eye, 30, kViewNear, kViewFar);
            load_glb_bytes(st->r, parts_glb(parts, degrees), options);
            make_large(*st);
        }
        for (const uint32_t samples : {4u, 1u})
            for (const bool far : {false, true}) {
                for (Stage *st : {&alone, &s, &open}) {
                    st->r.set_sample_count(samples);
                    st->r.set_edge_lod(far ? INFINITY : 0.0f);
                    st->draw();
                    st->draw();
                }
                int shown = 0, red = 0;
                for (size_t i = 0; i < s.image.size(); i += 4) {
                    shown += std::abs(int(s.image[i + 1]) - int(alone.image[i + 1])) > 4;
                    red += open.image[i] > open.image[i + 1] + 60;
                }
                if (shown)
                    std::fprintf(stderr, "  hidden webs (%u samples, %g deg, %s lines): %d pixels show them\n", samples,
                                 degrees, far ? "far" : "near", shown);
                CHECK(s.r.stats().gpu_culled);
                CHECK(shown == 0);
                CHECK(red > 1000);
            }
    }
}

// The same part has the same lines whether the CPU culls, as in small models, or the GPU: the big mesh that takes the
// scene over the GPU culling's threshold is out of view.
void test_edges_same_on_both_paths(NativeDevice &dev) {
    std::vector<Part> parts = {bent_plate(-1.5f, 6, 32), sheet({2, -3, 0, 4, -3, 0, 4, 3, 0, 2, 3, 0}),
                               sheet({2, -3, 0, 2, -3, 1, 2, 3, 1, 2, 3, 0})};
    const Bytes glb = parts_glb(parts, -35);
    GlbOptions options;
    options.feature_edge_angle_deg = 30.0f;
    options.line_color = {1, 0, 0, 1};
    for (const uint32_t samples : {4u, 1u}) {
        std::vector<uint8_t> image[2];
        for (const int large : {0, 1}) {
            Stage s(dev, -1, 1, -1, 1);
            s.perspective(20, 30, kViewNear, kViewFar);
            s.r.set_sample_count(samples);
            load_glb_bytes(s.r, glb, options);
            if (large)
                make_large(s);
            s.draw();
            s.draw();
            CHECK(s.r.stats().gpu_culled == bool(large));
            image[large] = s.image;
        }
        int differ = 0;
        for (size_t i = 0; i < image[0].size(); ++i)
            differ += std::abs(int(image[0][i]) - int(image[1][i])) > 3;
        if (differ)
            std::fprintf(stderr, "  %d values differ between the two paths, %u samples\n", differ, samples);
        CHECK(differ == 0);
    }
}

// How far the smooth face at an edge goes (GeometryDesc::edge_sizes), on shapes where it is plain to see.
void test_edge_sizes() {
    // The sizes at the edges whose length is within a tenth of `length`: the least and the most.
    auto sizes_at = [](const Part &p, float length) {
        std::vector<float> lines;
        detail::EdgeSizes edges;
        detail::append_feature_edges(p.positions, p.indices.data(), p.indices.size(), 30.0f, lines, nullptr, &edges);
        const std::vector<float> &sizes = edges.size;
        CHECK(sizes.size() * 6 == lines.size());
        std::array<float, 2> found{1e9f, 0};
        for (size_t e = 0; e < sizes.size(); ++e) {
            const float *q = &lines[e * 6];
            if (std::fabs(std::hypot(q[3] - q[0], q[4] - q[1], q[5] - q[2]) - length) > 0.1f * length)
                continue;
            found = {std::min(found[0], sizes[e]), std::max(found[1], sizes[e])};
        }
        return found;
    };
    auto within = [](std::array<float, 2> found, float least, float most) {
        const bool ok = found[0] >= least && found[1] <= most;
        if (!ok)
            std::fprintf(stderr, "  sizes %g to %g, expected %g to %g\n", found[0], found[1], least, most);
        return ok;
    };
    CHECK(within(sizes_at(sheet({0, 0, 0, 6, 0, 0, 6, 6, 0, 0, 6, 0}), 6), 5.99f, 6.01f));
    // A flange: its width at its long sides, and no more than half as much again at its ends.
    const Part flange = sheet({0, 0, 0, 10, 0, 0, 10, 0.2f, 0, 0, 0.2f, 0});
    CHECK(within(sizes_at(flange, 10), 0.199f, 0.201f));
    CHECK(within(sizes_at(flange, 0.2f), 0.19f, 0.3f));
    // A bent plate is as large as the flat one, however many facets it has.
    for (const int facets : {8, 64, 512}) {
        CHECK(within(sizes_at(bent_plate(0, 6, facets), 6), 5.5f, 6.01f));                // its straight sides
        CHECK(within(sizes_at(bent_plate(0, 6, facets), 6 / float(facets)), 5.5f, 6.5f)); // a facet of the bent ones
    }
    // Far from the origin, where a face is small beside its place.
    Part far = sheet({0, 0, 0, 6, 0, 0, 6, 6, 0, 0, 6, 0});
    for (size_t i = 0; i < far.positions.size(); i += 3)
        far.positions[i] += 100000;
    CHECK(within(sizes_at(far, 6), 5.99f, 6.01f));
    // A long pipe's ends count by its girth, not by its length.
    Part pipe;
    for (uint32_t k = 0; k < 24; ++k) {
        const float a = float(k) * 3.14159265f / 12, y = 0.1f * std::cos(a), z = 0.1f * std::sin(a);
        pipe.positions.insert(pipe.positions.end(), {0, y, z, 20, y, z});
        const uint32_t n = k * 2, m = (k + 1) % 24 * 2;
        pipe.indices.insert(pipe.indices.end(), {n, m, m + 1, n, m + 1, n + 1});
    }
    CHECK(within(sizes_at(pipe, 0.026f), 0.1f, 0.6f));
}

// The search for the parts nearest to a part (EdgeSizes::finish) looks at a few hundred others at most, however the
// parts lie and whatever they are like, and takes numbers that are none.
void test_edge_spacing_search() {
    using Part = detail::EdgeSizes::Part;
    const uint32_t n = 40000;
    uint32_t seed = 1;
    auto random = [&seed] { return float((seed = seed * 1664525u + 1013904223u) >> 8) / float(1 << 24); };
    auto heap = [&](auto &&of) {
        detail::EdgeSizes e;
        for (uint32_t i = 0; i < n; ++i) {
            const auto [length, size, at_one_point] = of(i);
            Part p;
            if (!at_one_point)
                p.centre = {2 * random(), 2 * random(), 2 * random()};
            p.length = length;
            p.size = size;
            p.most = INFINITY;
            e.parts.push_back(p);
            e.part.push_back(i);
            e.size.push_back(size);
        }
        return e;
    };
    struct Of {
        float length = 0, size = 0;
        bool at_one_point = false;
    };
    auto search = [&](const char *what, detail::EdgeSizes e) {
        const size_t visits = e.finish();
        std::printf("%s: %.0f of %zu parts looked at for each\n", what, double(visits) / double(e.parts.size()),
                    e.parts.size());
        // At most 1024 each, searched twice where the first guess of the distance is too short.
        CHECK(visits < 1000 * e.parts.size());
    };
    search("equal parts in a heap", heap([](uint32_t) { return Of{0.03f, 0.02f}; }));
    search("equal parts at one point", heap([](uint32_t) { return Of{0.03f, 0.02f, true}; }));
    search("as long, but of very different widths",
           heap([&](uint32_t) { return Of{1, 0.001f * std::pow(700.0f, random())}; }));
    search("a few much smaller ones among many", heap([](uint32_t i) { return i % 100 ? Of{1, 0.2f} : Of{1, 0.1f}; }));
    detail::EdgeSizes grid = heap([](uint32_t i) { return i < 39000 ? Of{1, 0.1f} : Of{6, 0.4f}; });
    for (uint32_t i = 0; i < 39000; ++i) {
        const uint32_t layer = i / 1600, row = i / 40 % 40;
        grid.parts[i].centre = {float(layer), float(row), float(i % 40)};
    }
    search("a grid of one kind and a heap of another", std::move(grid));

    detail::EdgeSizes odd = heap([](uint32_t) { return Of{0.03f, 0.02f}; });
    const float values[] = {NAN, INFINITY, -INFINITY, 3e38f, 1e-40f, 0, -1};
    for (uint32_t i = 0; i < n; i += 2) {
        Part &p = odd.parts[i];
        (i % 5 < 3 ? p.centre[i % 5] : i % 5 == 3 ? p.length : p.size) = values[i / 2 % 7];
    }
    search("numbers that are none", odd);
    odd.finish();
    for (uint32_t i = 0; i < n; ++i)
        if (!std::isfinite(odd.size[i])) {
            CHECK(std::isfinite(odd.size[i]));
            break;
        }

    // The same as corners of a mesh.
    std::vector<float> positions;
    std::vector<uint32_t> indices;
    for (uint32_t i = 0; i < 700; ++i) {
        const float a = float(i), v = values[i % 7];
        positions.insert(positions.end(),
                         {a, 0, 0, i % 3 ? a + 1 : v, i % 3 == 1 ? v : 0, 0, a, 1, i % 3 == 2 ? v : 0});
        indices.insert(indices.end(), {i * 3, i * 3 + 1, i * 3 + 2});
    }
    std::vector<float> lines, faces;
    detail::EdgeSizes edges;
    detail::append_feature_edges(positions, indices.data(), indices.size(), 30.0f, lines, &faces, &edges);
    edges.finish();
    CHECK(edges.size.size() * 6 == lines.size());
    CHECK(std::none_of(edges.size.begin(), edges.size.end(), [](float v) { return std::isnan(v); }));
}

// Feature edges seen from where their faces are all but edge-on, or running past the camera: a line stays where its
// edge is. Every line is drawn along one of a box's own edges, so nothing shows away from the boxes.
void test_edges_stay_put(NativeDevice &dev) {
    GlbOptions options;
    options.feature_edge_angle_deg = 30.0f;
    options.line_color = {1, 0, 0, 1};
    int stray = 0;
    for (int k = 0; k < 400; ++k) {
        options.line_width = k % 2 ? 1.5f : 1.0f; // strips and plain lines
        // The camera at (0, 0, 10) looks along the planes x = e and y = e: the boxes' sides there are edge-on.
        const int row = k / 20; // 20 offsets per turn
        const float e = float(k % 20 - 10) * 1e-4f, turn = float(row - 10) * 2e-4f;
        Stage s(dev, -1, 1, -1, 1);
        s.perspective(10, 60, kViewNear, kViewFar);
        load_glb_bytes(s.r,
                       boxes_glb({{e, -2, -3, e + 0.5f, e, 2},
                                  {e - 0.5f, e, -3, e, 2, 2},
                                  {8, e, -40, 8.5f, e + 1, 30}, // past the camera, to its right
                                  {-9, -30, -8, -8.5f, e, 30}}, // and to its left
                                 turn),
                       options);
        s.draw();
        // Between the boxes: x from 1 to 4 and -4 to -1 at depth 10, the upper left and lower right clear of them.
        for (int i = 0; i <= 9; ++i)
            for (int j = 0; j <= 80; ++j) {
                const float x = 1.0f + 0.1f * float(i), y = 1.0f + 0.05f * float(j);
                stray += !pixel_is(s, s.pixel_of(x, y), 10, 20, 30, 1);
                stray += !pixel_is(s, s.pixel_of(-x, -y), 10, 20, 30, 1);
            }
    }
    if (stray)
        std::fprintf(stderr, "  edges that stray: %d samples\n", stray);
    CHECK(stray == 0);
}

// GlbOptions::section_caps on a double-sided material: the closed object's cut is filled, the open one's is not,
// and neither upsets the other.
void test_glb_caps(NativeDevice &dev) {
    Stage s(dev, -3, 3, -3, 3);
    GlbOptions options;
    options.section_caps = true;
    options.feature_edge_angle_deg = 30.0f;
    load_glb_bytes(s.r, boxes_glb({{-2, -1, -1, -0.5f, 1, 1}, {0.5f, -1, -1, 2, 1, 1}}, 0.0f, 1), options);
    const float plane[4] = {0, 0, -1, 0}; // keeps z < 0
    s.r.set_clip_planes(plane, 1);
    s.r.set_section_cap_color(1, 0, 0);
    s.r.set_section_caps(true);
    s.draw();
    const auto solid = s.at(-1.25f, 0), shell = s.at(1.25f, 0);
    CHECK(solid[0] > 100 && solid[1] < 40 && solid[2] < 40);
    CHECK(shell[0] == shell[1] && shell[0] > 30); // its inside
    CHECK(s.background(0, 0));
}

// Two-pass occlusion culling (2M+ triangles): the depth pyramid holds the farthest depth of each block, so a
// grid behind an opaque plate is culled there and drawn everywhere the plate leaves it uncovered.
void test_occlusion(NativeDevice &dev) {
    Stage s(dev, -1, 1, -1, 1);
    s.perspective(2000, 30, kViewNear, kViewFar);
    const int nx = 1001, ny = 1000; // 2 x 1001 x 1000 triangles, just over the GPU culling threshold
    std::vector<float> positions;
    std::vector<uint32_t> indices;
    positions.reserve(size_t(nx + 1) * (ny + 1) * 3);
    indices.reserve(size_t(nx) * ny * 6);
    for (int j = 0; j <= ny; ++j)
        for (int i = 0; i <= nx; ++i)
            positions.insert(positions.end(), {-300 + 600.0f * i / nx, -300 + 600.0f * j / ny, -100});
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            const uint32_t a = j * (nx + 1) + i, b = a + 1, c = a + nx + 1, d = c + 1;
            indices.insert(indices.end(), {a, b, d, a, d, c});
        }
    add_shape(s.r, Topology::Triangles, positions, indices, {0, 0, 1, 1}, kUnlit);
    add_rect(s.r, -300, -300, 0, 300, 0, {1, 0, 0, 1}, kUnlit);
    auto check_image = [&](const char *when) {
        int wrong = 0, samples = 0;
        for (float x = -250; x <= 250; x += 25)
            for (float y = -250; y <= 250; y += 25) {
                if (std::fabs(x) < 10)
                    continue;
                ++samples;
                s.plane_z = x < 0 ? 0 : -100;
                wrong += !(x < 0 ? pixel_is(s, s.pixel_of(x, y), 255, 0, 0) : pixel_is(s, s.pixel_of(x, y), 0, 0, 255));
            }
        if (wrong)
            std::fprintf(stderr, "  occlusion (%s): %d of %d samples wrong\n", when, wrong, samples);
        return wrong == 0;
    };
    // The first frame has no visible set to build the pyramid from; the second one finds what is occluded,
    // and the third one draws without it.
    s.draw();
    CHECK(check_image("first frame"));
    s.draw();
    CHECK(check_image("second frame"));
    s.draw();
    CHECK(check_image("third frame"));
    RenderStats stats;
    bool done = false;
    s.r.read_cull_stats([&](const RenderStats &st) {
        stats = st;
        done = true;
    });
    while (!done)
        dev.process_events();
    std::printf("occlusion: %llu of %llu clusters occluded, %llu drawn\n", (unsigned long long) stats.clusters_occluded,
                (unsigned long long) stats.clusters_total, (unsigned long long) stats.clusters_drawn);
    CHECK(stats.gpu_culled);
    // About half the grid is behind the plate.
    CHECK(stats.clusters_occluded > stats.clusters_total / 4);
    CHECK(stats.clusters_drawn < stats.clusters_total * 3 / 4);
}

// A model's lines (its feature edges) are culled with its faces where the GPU culls: in chunks of consecutive
// segments, the ones behind a face not drawn, the others drawn as before. Thin lines, wide ones and vs_edge's.
void test_line_culling(NativeDevice &dev, uint32_t samples) {
    for (const int kind : {0, 1, 2, 3}) { // lines, wide lines, feature edges, wide feature edges
        Stage s(dev, -1, 1, -1, 1);
        s.perspective(2000, 30, kViewNear, kViewFar);
        s.r.set_sample_count(samples);
        s.r.set_edge_min_face(0);       // the edges' faces here are a unit wide, a fraction of a pixel: see below
        const int nx = 1001, ny = 1000; // over the GPU culling threshold, as in test_occlusion
        std::vector<float> positions;
        std::vector<uint32_t> indices;
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i)
                positions.insert(positions.end(), {-300 + 600.0f * i / nx, -300 + 600.0f * j / ny, -100});
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const uint32_t a = j * (nx + 1) + i, b = a + 1, c = a + nx + 1, d = c + 1;
                indices.insert(indices.end(), {a, b, d, a, d, c});
            }
        add_shape(s.r, Topology::Triangles, positions, indices, {0, 0, 1, 1}, kUnlit);
        add_rect(s.r, -500, -500, 0, 500, 0, {1, 0, 0, 1}, kUnlit); // hides everything at x < 0

        // Rows of 320 short segments just over the grid: five chunks of 64 a row, two of them behind the plate.
        const int rows = 21, per_row = 320;
        std::vector<float> lp, faces;
        std::vector<uint32_t> li;
        for (int r = 0; r < rows; ++r)
            for (int k = 0; k < per_row; ++k) {
                const float y = -250.0f + 25.0f * r, x0 = -300.0f + 600.0f * k / per_row,
                            x1 = -300.0f + 600.0f * (k + 1) / per_row;
                li.insert(li.end(), {uint32_t(lp.size() / 3), uint32_t(lp.size() / 3 + 1)});
                lp.insert(lp.end(), {x0, y, -99, x1, y, -99});
                faces.insert(faces.end(), {0, 1, 0, 0, 1, 0});
            }
        GeometryDesc gd;
        gd.topology = Topology::Lines;
        gd.positions = lp.data();
        gd.vertex_count = lp.size() / 3;
        gd.indices = li.data();
        gd.index_count = li.size();
        if (kind >= 2)
            gd.edge_faces = faces.data();
        const uint32_t lines = s.r.add_instance(s.r.add_geometry(gd));
        InstanceDesc id;
        id.color = {0, 1, 0, 1};
        id.flags = kUnlit | kNoPick;
        id.line_width = kind % 2 == 0 ? 1.0f : 3.0f;
        s.r.set_instance(lines, id);

        // Along the rows: green over the grid at x > 0, the plate alone at x < 0.
        auto check_image = [&](const char *when, bool shown) {
            int wrong = 0, samples = 0;
            for (int r = 1; r < rows; r += 3)
                for (int xi = -260; xi <= 260; xi += 20) {
                    const float x = float(xi);
                    if (std::fabs(x) < 30)
                        continue;
                    ++samples;
                    const float y = -250.0f + 25.0f * r;
                    s.plane_z = x < 0 ? 0 : -99;
                    const auto p = s.pixel_of(x, y);
                    const uint8_t *c = &s.image[(size_t(p[1]) * Stage::kSize + p[0]) * 4];
                    // vs_edge's strip lies to one side of its edge: the row of pixels above counts too. With one
                    // sample a pixel a thin line on the border of two rows lights either of them. And a software
                    // driver leaves out a pixel where two of a thin line's segments, shorter than one, meet.
                    const bool single = s.r.sample_count() == 1, thin = id.line_width <= 1.0f;
                    bool green = false;
                    for (int dy = kind >= 2 || single ? -1 : 0; dy <= (single ? 1 : 0); ++dy)
                        for (int dx = thin ? -1 : 0; dx <= (thin ? 1 : 0); ++dx) {
                            const size_t at = size_t(int(p[1]) + dy) * Stage::kSize + size_t(int(p[0]) + dx);
                            const uint8_t *q = &s.image[at * 4];
                            green |= q[1] > 40 && q[0] < 40;
                        }
                    if (x < 0)
                        wrong += !pixel_is(s, p, 255, 0, 0);
                    else
                        wrong += shown ? !green : !pixel_is(s, p, 0, 0, 255);
                }
            if (wrong)
                std::fprintf(stderr, "  line culling (kind %d, %s): %d of %d samples wrong\n", kind, when, wrong,
                             samples);
            return wrong == 0;
        };
        auto read_stats = [&] {
            RenderStats stats;
            bool done = false;
            s.r.read_cull_stats([&](const RenderStats &st) {
                stats = st;
                done = true;
            });
            while (!done)
                dev.process_events();
            return stats;
        };
        // Drawn whole first (no occlusion culling): what the culled frames after it must match.
        s.r.set_culling(true, true, false);
        s.draw();
        CHECK(check_image("drawn whole", true));
        s.r.set_culling(true, true, true);
        s.draw();
        CHECK(check_image("first frame", true));
        s.draw();
        CHECK(check_image("second frame", true));
        s.draw();
        CHECK(check_image("third frame", true));
        RenderStats stats = read_stats();
        std::printf("line culling (kind %d): %llu of %llu chunks drawn\n", kind,
                    (unsigned long long) stats.line_chunks_drawn, (unsigned long long) stats.line_chunks_total);
        CHECK(stats.gpu_culled);
        CHECK(stats.line_chunks_total == uint64_t(rows) * per_row / 64);
        // Three of a row's five chunks are over the grid or cross the plate's edge.
        CHECK(stats.line_chunks_drawn >= uint64_t(rows) * 3);
        CHECK(stats.line_chunks_drawn <= uint64_t(rows) * 3 + rows / 2);
        // Edges this small on screen are plain lines; other lines never are.
        CHECK(stats.line_chunks_far == (kind == 2 ? stats.line_chunks_drawn : 0));
        if (kind == 2) { // and with no such thing, strips again: the same picture
            s.r.set_edge_lod(0);
            s.draw();
            CHECK(check_image("strips", true));
            CHECK(read_stats().line_chunks_far == 0);
            s.r.set_edge_lod(48);
            s.draw();
            CHECK(check_image("plain lines again", true));
        }
        if (kind >= 2) {
            // Edges whose faces are too small for a pixel to hold are left out, by the chunk where the GPU
            // culls and one by one where it does not: the grid shows through, in its own colour.
            s.r.set_edge_min_face(1.5f);
            s.draw();
            s.draw();
            CHECK(check_image("faces too small", false));
            CHECK(read_stats().line_chunks_drawn == 0);
            s.r.set_culling(true, true, false);
            s.draw();
            CHECK(check_image("faces too small, drawn whole", false));
            s.r.set_culling(true, true, true);
            // Closer, the same faces are a few pixels wide and their edges are back.
            s.perspective(300, 10, kViewNear, kViewFar);
            s.draw();
            s.draw();
            CHECK(read_stats().line_chunks_drawn > 0);
            s.perspective(2000, 30, kViewNear, kViewFar);
            s.r.set_edge_min_face(0);
            s.draw();
            s.draw();
            CHECK(check_image("every edge again", true));
        }

        // Zoomed in on the middle: the chunks out of view are not drawn either.
        s.perspective(2000, 6, kViewNear, kViewFar);
        s.draw();
        s.draw();
        const RenderStats zoomed = read_stats();
        CHECK(zoomed.line_chunks_drawn > 0 && zoomed.line_chunks_drawn < stats.line_chunks_drawn * 2 / 3);
        CHECK(zoomed.line_chunks_far == 0); // five times the size on screen: strips
        s.perspective(2000, 30, kViewNear, kViewFar);

        // An overlay added and removed moves no line's chunks: the lines are still drawn.
        const uint32_t overlay =
            add_shape(s.r, Topology::Lines, {-1, 290, -99, 1, 290, -99}, {0, 1}, {1, 1, 1, 1}, kUnlit | kOnTop);
        s.draw();
        CHECK(check_image("with an overlay", true));
        s.r.remove_instance(overlay);
        s.draw();
        CHECK(check_image("overlay removed", true));

        // Transparent lines are drawn whole, as before; hidden ones not at all; opaque again, culled again.
        id.color = {0, 1, 0, 0.99f};
        id.flags = kUnlit | kNoPick | kTransparent;
        s.r.set_instance(lines, id);
        s.draw();
        CHECK(check_image("transparent", true));
        CHECK(read_stats().line_chunks_drawn == 0);
        id.flags = kUnlit | kNoPick | kHidden;
        s.r.set_instance(lines, id);
        s.draw();
        CHECK(check_image("hidden", false));
        id.color = {0, 1, 0, 1};
        id.flags = kUnlit | kNoPick;
        s.r.set_instance(lines, id);
        s.draw();
        s.draw();
        CHECK(check_image("opaque again", true));
        CHECK(read_stats().line_chunks_drawn >= uint64_t(rows) * 3);
    }
}

// nx * ny * nz boxes on a pitch of 10 with a hair between them, centred in x and y and below z = 0: one mesh,
// as a model of that many parts is one batch. 12 triangles and 12 feature edges a box. With nx a multiple of
// 16 no chunk of 64 edges runs from the end of one row into the next.
Bytes lattice_glb(int nx, int ny, int nz) {
    std::vector<float> positions;
    std::vector<uint32_t> indices;
    positions.reserve(size_t(nx) * ny * nz * 24);
    indices.reserve(size_t(nx) * ny * nz * 36);
    const uint32_t faces[36] = {0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4,
                                1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7};
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const float x = 10.0f * (i - nx * 0.5f), y = 10.0f * (j - ny * 0.5f), z = -10.0f * (k + 1);
                const uint32_t base = uint32_t(positions.size() / 3);
                for (int c = 0; c < 8; ++c)
                    positions.insert(positions.end(), {x + ((c == 1 || c == 2 || c == 5 || c == 6) ? 9.99f : 0.0f),
                                                       y + ((c == 2 || c == 3 || c == 6 || c == 7) ? 9.99f : 0.0f),
                                                       z + (c >= 4 ? 9.99f : 0.0f)});
                for (const uint32_t f : faces)
                    indices.push_back(base + f);
            }
    GlbBuilder b;
    const int pos = b.floats(positions, "VEC3", 3);
    const int idx = b.indices(indices);
    return b.finish(R"("scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"name":"lattice","mesh":0}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":)" +
                    std::to_string(pos) + R"(},"indices":)" + std::to_string(idx) + "}]}]");
}

// ---- The long measurement of a frame's time, on request: ADACPP_TEST_COST_FRAMES, the frames to time in each state.

// What the renderer made and wrote through WebGPU, and the time it spent submitting. On Linux alone: there the calls
// below take the place of the shared library's own, and pass on to them.
struct Made {
    uint32_t buffers = 0, textures = 0, pipelines = 0, bind_groups = 0;
    uint64_t written = 0; // bytes
    double submit_ms = 0;
};
Made made;
#ifdef __linux__
constexpr bool kCountsMade = true;
#else
constexpr bool kCountsMade = false;
#endif

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

#ifdef __linux__
// The call of the shared library that the one of the same name below stands before.
#define ADACPP_NEXT(name) static const auto next = reinterpret_cast<decltype(&(name))>(dlsym(RTLD_NEXT, #name))
extern "C" {
WGPUBuffer wgpuDeviceCreateBuffer(WGPUDevice device, const WGPUBufferDescriptor *d) {
    ADACPP_NEXT(wgpuDeviceCreateBuffer);
    ++made.buffers;
    return next(device, d);
}
WGPUTexture wgpuDeviceCreateTexture(WGPUDevice device, const WGPUTextureDescriptor *d) {
    ADACPP_NEXT(wgpuDeviceCreateTexture);
    ++made.textures;
    return next(device, d);
}
WGPURenderPipeline wgpuDeviceCreateRenderPipeline(WGPUDevice device, const WGPURenderPipelineDescriptor *d) {
    ADACPP_NEXT(wgpuDeviceCreateRenderPipeline);
    ++made.pipelines;
    return next(device, d);
}
WGPUComputePipeline wgpuDeviceCreateComputePipeline(WGPUDevice device, const WGPUComputePipelineDescriptor *d) {
    ADACPP_NEXT(wgpuDeviceCreateComputePipeline);
    ++made.pipelines;
    return next(device, d);
}
WGPUBindGroup wgpuDeviceCreateBindGroup(WGPUDevice device, const WGPUBindGroupDescriptor *d) {
    ADACPP_NEXT(wgpuDeviceCreateBindGroup);
    ++made.bind_groups;
    return next(device, d);
}
void wgpuQueueWriteBuffer(WGPUQueue queue, WGPUBuffer buffer, uint64_t at, const void *data, size_t size) {
    ADACPP_NEXT(wgpuQueueWriteBuffer);
    made.written += size;
    next(queue, buffer, at, data, size);
}
void wgpuQueueWriteTexture(WGPUQueue queue, const WGPUTexelCopyTextureInfo *to, const void *data, size_t size,
                           const WGPUTexelCopyBufferLayout *layout, const WGPUExtent3D *extent) {
    ADACPP_NEXT(wgpuQueueWriteTexture);
    made.written += size;
    next(queue, to, data, size, layout, extent);
}
void wgpuQueueSubmit(WGPUQueue queue, size_t count, const WGPUCommandBuffer *commands) {
    ADACPP_NEXT(wgpuQueueSubmit);
    const auto t0 = std::chrono::steady_clock::now();
    next(queue, count, commands);
    made.submit_ms += ms_since(t0);
}
}
#undef ADACPP_NEXT
#endif

struct FrameCost {
    double ms = 0, encode_ms = 0, submit_ms = 0, wait_ms = 0;
    Made made;
    uint32_t draws = 0;
    bool counted = false; // the counts below were read back
    uint64_t triangles = 0, line_chunks = 0;
    double gpu_span_ms = 0;
    std::vector<std::pair<std::string, double>> passes;
};

// The value `part` (0..1) of the way up, of `of(frame)` over the frames `take` picks.
template <typename Of, typename Take>
double quantile(const std::vector<FrameCost> &frames, double part, Of &&of, Take &&take) {
    std::vector<double> v;
    for (const FrameCost &f : frames)
        if (take(f))
            v.push_back(of(f));
    if (v.empty())
        return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, size_t(part * double(v.size())))];
}

// One line on the frames `take` picks: the middle of each number.
template <typename Take> void print_kind(const char *kind, const std::vector<FrameCost> &frames, Take &&take) {
    const auto n = std::count_if(frames.begin(), frames.end(), take);
    if (n == 0)
        return;
    auto mid = [&](auto &&of) { return quantile(frames, 0.5, of, take); };
    say("cost:   %s (%d): encode %.3f, submit %.3f, wait %.3f ms", kind, int(n),
        mid([](const FrameCost &f) { return f.encode_ms; }), mid([](const FrameCost &f) { return f.submit_ms; }),
        mid([](const FrameCost &f) { return f.wait_ms; }));
    if (kCountsMade)
        say("; made %.0f buffers, %.0f textures, %.0f pipelines, %.0f bind groups, %.0f bytes written",
            mid([](const FrameCost &f) { return double(f.made.buffers); }),
            mid([](const FrameCost &f) { return double(f.made.textures); }),
            mid([](const FrameCost &f) { return double(f.made.pipelines); }),
            mid([](const FrameCost &f) { return double(f.made.bind_groups); }),
            mid([](const FrameCost &f) { return double(f.made.written); }));
    say("; %.0f draws", mid([](const FrameCost &f) { return double(f.draws); }));
    auto counted = [&](const FrameCost &f) { return f.counted && take(f); };
    if (std::any_of(frames.begin(), frames.end(), counted))
        say(", %.0f triangles, %.0f edge chunks",
            quantile(
                frames, 0.5, [](const FrameCost &f) { return double(f.triangles); }, counted),
            quantile(frames, 0.5, [](const FrameCost &f) { return double(f.line_chunks); }, counted));
    say("\n");
    // The passes, where they were timed: by name, in the order they run.
    auto timed = [&](const FrameCost &f) { return !f.passes.empty() && take(f); };
    const auto first = std::find_if(frames.begin(), frames.end(), timed);
    if (first == frames.end())
        return;
    say("cost:     on the GPU %.3f ms:",
        quantile(frames, 0.5, [](const FrameCost &f) { return f.gpu_span_ms; }, timed));
    for (size_t i = 0; i < first->passes.size(); ++i)
        say(" %s %.3f", first->passes[i].first.c_str(),
            quantile(
                frames, 0.5, [&](const FrameCost &f) { return i < f.passes.size() ? f.passes[i].second : 0.0; },
                timed));
    say("\n");
}

// One line on how the frames' times spread. Returns their median.
double print_times(const char *state, const char *how, const std::vector<FrameCost> &frames) {
    auto ms = [](const FrameCost &f) { return f.ms; };
    auto any = [](const FrameCost &) { return true; };
    const double median = quantile(frames, 0.5, ms, any);
    auto slow = [&](const FrameCost &f) { return f.ms > 1.5 * median; };
    int count = 0, runs = 0, longest = 0, run = 0;
    for (const FrameCost &f : frames) {
        run = slow(f) ? run + 1 : 0;
        count += run > 0;
        runs += run == 1;
        longest = std::max(longest, run);
    }
    say("cost: %s, %s: %d frames, median %.3f, p95 %.3f, p99 %.3f, max %.3f ms; over 1.5 x the median: %d "
        "(%.2f %%) in %d runs, the longest %d\n",
        state, how, int(frames.size()), median, quantile(frames, 0.95, ms, any), quantile(frames, 0.99, ms, any),
        quantile(frames, 1, ms, any), count, 100.0 * count / double(frames.size()), runs, longest);
    return median;
}

// And one on how they change with time.
double print_spread(const char *state, const char *how, const std::vector<FrameCost> &frames) {
    const double median = print_times(state, how, frames);
    // A slow state that lasts shows here, not above: it moves the median itself.
    say("cost:   the median of each tenth:");
    for (size_t t = 0; t < 10 && frames.size() >= 10; ++t)
        say(" %.3f", quantile(
                         std::vector<FrameCost>(frames.begin() + std::ptrdiff_t(frames.size() * t / 10),
                                                frames.begin() + std::ptrdiff_t(frames.size() * (t + 1) / 10)),
                         0.5, [](const FrameCost &f) { return f.ms; }, [](const FrameCost &) { return true; }));
    say("\n");
    return median;
}

void print_frames(const char *state, const char *how, const std::vector<FrameCost> &frames) {
    const double median = print_spread(state, how, frames);
    auto slow = [&](const FrameCost &f) { return f.ms > 1.5 * median; };
    print_kind("typical", frames, [&](const FrameCost &f) { return !slow(f); });
    print_kind("slow", frames, slow);
}

// A device of the same adapter that can time its passes, which NativeDevice's does not ask for; null without one.
struct TimedDevice {
    WGPUInstance instance = nullptr;
    WGPUAdapter adapter = nullptr;
    WGPUDevice device = nullptr;

    explicit TimedDevice(WGPUBackendType backend) {
        WGPUInstanceDescriptor id = WGPU_INSTANCE_DESCRIPTOR_INIT;
        instance = wgpuCreateInstance(&id);
        WGPURequestAdapterOptions options = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
        options.powerPreference = WGPUPowerPreference_HighPerformance;
        options.backendType = backend;
        // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange): the mode is set below
        WGPURequestAdapterCallbackInfo on_adapter = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
        on_adapter.mode = WGPUCallbackMode_AllowProcessEvents;
        on_adapter.callback = [](WGPURequestAdapterStatus, WGPUAdapter a, WGPUStringView, void *self, void *done) {
            static_cast<TimedDevice *>(self)->adapter = a;
            *static_cast<bool *>(done) = true;
        };
        bool done = false;
        on_adapter.userdata1 = this;
        on_adapter.userdata2 = &done;
        wgpuInstanceRequestAdapter(instance, &options, on_adapter);
        while (!done)
            wgpuInstanceProcessEvents(instance);
        if (!adapter || !wgpuAdapterHasFeature(adapter, WGPUFeatureName_TimestampQuery))
            return;
        WGPULimits limits = WGPU_LIMITS_INIT, required = WGPU_LIMITS_INIT;
        wgpuAdapterGetLimits(adapter, &limits);
        required.maxStorageBufferBindingSize = limits.maxStorageBufferBindingSize;
        required.maxBufferSize = limits.maxBufferSize;
        std::vector<WGPUFeatureName> features{WGPUFeatureName_TimestampQuery};
        if (wgpuAdapterHasFeature(adapter, WGPUFeatureName_Depth32FloatStencil8))
            features.push_back(WGPUFeatureName_Depth32FloatStencil8);
        WGPUDeviceDescriptor dd = WGPU_DEVICE_DESCRIPTOR_INIT;
        dd.requiredLimits = &required;
        dd.requiredFeatures = features.data();
        dd.requiredFeatureCount = features.size();
        WGPURequestDeviceCallbackInfo on_device = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
        on_device.mode = WGPUCallbackMode_AllowProcessEvents;
        on_device.callback = [](WGPURequestDeviceStatus, WGPUDevice d, WGPUStringView, void *self, void *done_) {
            static_cast<TimedDevice *>(self)->device = d;
            *static_cast<bool *>(done_) = true;
        };
        done = false;
        on_device.userdata1 = this;
        on_device.userdata2 = &done;
        wgpuAdapterRequestDevice(adapter, &dd, on_device);
        while (!done)
            wgpuInstanceProcessEvents(instance);
    }
    ~TimedDevice() {
        if (device)
            wgpuDeviceRelease(device);
        if (adapter)
            wgpuAdapterRelease(adapter);
        wgpuInstanceRelease(instance);
    }
    TimedDevice(const TimedDevice &) = delete;
    TimedDevice &operator=(const TimedDevice &) = delete;
};

// What the frames of one renderer are drawn with: its device's wait and callbacks, and the target.
struct CostScene {
    WGPUDevice device = nullptr;
    WGPUInstance instance = nullptr; // null: `dev` runs the callbacks
    NativeDevice *dev = nullptr;
    WGPUTextureView target = nullptr;
    uint64_t drawn = 0; // frames, as the renderer's timings count them

    void wait() const {
        wgpuDevicePoll(device, true, nullptr);
    }
    void events() const {
        if (instance)
            wgpuInstanceProcessEvents(instance);
        else
            dev->process_events();
    }
};

FrameCost one_frame(Renderer &r, CostScene &scene, int batch) {
    using Clock = std::chrono::steady_clock;
    FrameCost cost;
    made = Made{};
    const auto t0 = Clock::now();
    for (int i = 0; i < batch; ++i)
        r.render(scene.target, Stage::kSize, Stage::kSize);
    const double rendered = ms_since(t0);
    scene.wait();
    cost.ms = ms_since(t0);
    cost.made = made;
    cost.submit_ms = made.submit_ms;
    cost.encode_ms = rendered - made.submit_ms;
    cost.wait_ms = cost.ms - rendered;
    for (double *part : {&cost.ms, &cost.submit_ms, &cost.encode_ms, &cost.wait_ms})
        *part /= batch;
    cost.draws = r.stats().draw_calls;
    scene.drawn += uint64_t(batch);
    return cost;
}

// `frames` frames after a warm-up. `batch` 1: each is waited for before the next. More: so many are submitted before
// waiting, which leaves the GPU little time to idle in; the times are then a frame's share of its batch.
std::vector<FrameCost> time_frames(Renderer &r, CostScene &scene, int frames, int batch, bool timed) {
    r.set_gpu_timing(timed ? 1 : 0);
    std::vector<FrameCost> costs;
    std::vector<double> warm;
    for (int i = 0; i < std::max(20, frames / 10); i += batch)
        warm.push_back(one_frame(r, scene, batch).ms);
    std::sort(warm.begin(), warm.end());
    const double usual = warm[warm.size() / 2];
    const uint64_t first = scene.drawn + 1;
    int slow_read = 0, typical_read = 0;
    for (int i = 0; i < frames; i += batch) {
        costs.push_back(one_frame(r, scene, batch));
        FrameCost &cost = costs.back();
        if (timed) {
            scene.events();
            const RenderStats st = r.stats(); // the timings of a frame come with a later one's
            if (st.gpu_timing_frame >= first && st.gpu_timing_frame - first < costs.size()) {
                FrameCost &then = costs[size_t(st.gpu_timing_frame - first)];
                then.gpu_span_ms = st.gpu_span_ms;
                then.passes.clear();
                for (uint32_t p = 0; p < st.gpu_pass_count; ++p)
                    then.passes.emplace_back(st.gpu_pass_names[p], st.gpu_pass_ms[p]);
                then.counted = true;
                then.triangles = st.triangles_drawn;
                then.line_chunks = st.line_chunks_drawn;
            }
        } else if (int &read = cost.ms > 1.5 * usual ? slow_read : typical_read; read < 20) {
            // What it drew, after the clock has stopped; of a few frames only, as reading it back is work too.
            ++read;
            bool done = false;
            r.read_cull_stats([&](const RenderStats &st) {
                cost.counted = true;
                cost.triangles = st.triangles_drawn;
                cost.line_chunks = st.line_chunks_drawn;
                done = true;
            });
            while (!done)
                scene.events();
        }
    }
    r.set_gpu_timing(0);
    return costs;
}

// Each state after the other: the renderer as it is, twice, then the presentation mode's where the renderer has the
// mode, so that the same text measures a build without it. A GPU that warms up or changes its clock draws the same
// frame in another time later on: the second state shows by how much, and is what a state measured after it compares
// with. A state's name is part of each line printed, so that the outputs of two builds compare line by line.
template <typename R> void measure_states(R &r, CostScene &scene, int frames, bool timed) {
    auto measure = [&](const char *state) {
        if (timed) {
            print_frames(state, "waited for one by one, passes timed", time_frames(r, scene, frames, 1, true));
            return;
        }
        print_frames(state, "waited for one by one", time_frames(r, scene, frames, 1, false));
        print_frames(state, "8 submitted before each wait", time_frames(r, scene, frames, 8, false));
    };
    measure("mode never on");
    measure("mode never on, later");
    if constexpr (requires { r.set_presentation_mode(true); }) {
        const auto ocean_before = r.ocean();
        const auto look_before = r.appearance();
        auto ocean = ocean_before;
        auto look = look_before;
        ocean.enabled = true;
        look.realistic = look.shadows = true;
        r.set_ocean(ocean);
        r.set_appearance(look);
        r.set_presentation_mode(true);
        measure("mode on");
        r.set_presentation_mode(false);
        measure("mode on, then off");
        r.set_ocean(ocean_before);
        r.set_appearance(look_before);
    }
}

WGPUBackendType backend_of(const NativeDevice &dev) {
    WGPUBackendType backend = WGPUBackendType_Undefined;
    const std::string &name = dev.info().backend;
    for (const auto &[text, type] :
         {std::pair{"vulkan", WGPUBackendType_Vulkan}, std::pair{"dx12", WGPUBackendType_D3D12},
          std::pair{"metal", WGPUBackendType_Metal}, std::pair{"gl", WGPUBackendType_OpenGL},
          std::pair{"gles", WGPUBackendType_OpenGLES}})
        if (name == text)
            backend = type;
    return backend;
}

void measure_cost(NativeDevice &dev, Stage &s, const Bytes &glb, const GlbOptions &options, int frames) {
    CostScene scene{dev.device(), nullptr, &dev, s.target.view()};
    s.draw();
    measure_states(s.r, scene, frames, false);

    // Once more with the passes timed, which costs time itself: on a device of its own, as `dev` has no timestamps.
    const TimedDevice timed(backend_of(dev));
    if (!timed.device) {
        say("cost: this adapter does not time passes\n");
        return;
    }
    WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
    td.size = {Stage::kSize, Stage::kSize, 1};
    td.format = OffscreenTarget::kFormat;
    td.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc;
    const TextureRef target(wgpuDeviceCreateTexture(timed.device, &td));
    const TextureViewRef view(wgpuTextureCreateView(target.get(), nullptr));
    {
        Renderer r(timed.device, OffscreenTarget::kFormat);
        load_glb_bytes(r, glb, options);
        r.set_background(10 / 255.0f, 20 / 255.0f, 30 / 255.0f);
        r.set_camera(s.persp_view.data(), s.persp_proj.data(), false);
        CostScene own{timed.device, timed.instance, nullptr, view.get()};
        measure_states(r, own, frames, true);
    }
    wgpuDevicePoll(timed.device, true, nullptr);
}

// ---- How long a start takes, with the long measurement: from nothing to a frame drawn, in a process of its own, as
// pipelines compiled earlier in this one would hide most of it.

constexpr const char *kStartVariable = "ADACPP_TEST_START";

GlbOptions cost_options() {
    GlbOptions options;
    options.feature_edge_angle_deg = 30.0f;
    options.section_caps = true;
    options.line_color = {0, 0, 0, 1};
    return options;
}

// The process that is timed, on `dev`, which it has just made; `begun` is when its main began. Prints a line for each
// step: its time in ms, the pipelines made in it (-1: not counted here), its name. The GPU has finished a step's work
// before the next. The model is the one whose frames test_cost times, all of it: a quarter has too few triangles for
// culling on the GPU, and the pipelines of that would be missing.
void time_start(NativeDevice &dev, std::chrono::steady_clock::time_point begun) {
    auto t0 = begun;
    int pipelines = 0;
    auto step_done = [&](const char *name) {
        dev.wait_idle();
        const int here = kCountsMade ? int(made.pipelines) : -1;
        std::printf("start: %.3f %d %s\n", ms_since(t0), here, name);
        pipelines = kCountsMade ? pipelines + here : -1;
        made = Made{};
        t0 = std::chrono::steady_clock::now();
    };
    step_done("device");
    const Bytes glb = lattice_glb(64, 64, 44);
    step_done("test data made");
    Stage s(dev, -1, 1, -1, 1);
    s.perspective(2000, 30, kViewNear, kViewFar);
    step_done("renderer");
    const GlbLoadResult res = load_glb_bytes(s.r, glb, cost_options());
    step_done("model loaded");
    s.r.render(s.target.view(), Stage::kSize, Stage::kSize);
    step_done("first frame");
    const double total = ms_since(begun);
    const int total_pipelines = pipelines;
    s.r.render(s.target.view(), Stage::kSize, Stage::kSize);
    step_done("second frame");
    std::printf("start: %.3f %d all up to the first frame\n", total, total_pipelines);
    CHECK(res.triangles == 180224ull * 12 && res.feature_edges == 180224ull * 12);
}

// A new folder among the temporary files, removed with all in it.
struct TemporaryFolder {
    std::filesystem::path path;
    TemporaryFolder() {
        std::random_device random;
        do
            path = std::filesystem::temp_directory_path() / ("adacpp-render-start-" + std::to_string(random()));
        while (!std::filesystem::create_directory(path)); // false: there already
    }
    ~TemporaryFolder() {
        // On Windows a file can stay in use for a moment after the process that used it has ended.
        std::error_code error;
        for (int attempt = 0; attempt < 20; ++attempt) {
            std::filesystem::remove_all(path, error);
            if (!error)
                return;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }
    TemporaryFolder(const TemporaryFolder &) = delete;
    TemporaryFolder &operator=(const TemporaryFolder &) = delete;
};

struct Ended {
    std::string printed;
    int code = -1;       // the exit code; -1: ended otherwise
    std::string problem; // empty: ended by itself, with exit code 0
    bool left = false;   // it, or a process it started, could not be ended
};

// Environment variables. The values are paths, to be in the system's own encoding.
using Variables = std::vector<std::pair<std::string, std::filesystem::path>>;

// Each system's own part: this program's file, and run_process(). That starts `program` with `set` added to a copy of
// this process's environment, reads what it prints while it runs, and waits for it, though not beyond `limit`: then it
// is killed. Nor does it outlive this process.
#ifdef __linux__
constexpr bool kRunsProcesses = true;

std::filesystem::path this_program() {
    return std::filesystem::read_symlink("/proc/self/exe");
}

Ended run_process(const std::filesystem::path &program, const Variables &set, std::chrono::seconds limit) {
    // Built before the process is made: with a driver's threads around, little may be done between fork and exec.
    std::vector<std::string> variables;
    for (char **v = environ; *v; ++v) {
        const std::string variable = *v;
        const std::string name = variable.substr(0, variable.find('='));
        if (std::none_of(set.begin(), set.end(), [&](const auto &s) { return s.first == name; }))
            variables.push_back(variable);
    }
    for (const auto &[name, value] : set)
        variables.push_back(std::string(name).append("=").append(value.native()));
    std::vector<char *> env;
    env.reserve(variables.size() + 1);
    for (std::string &v : variables)
        env.push_back(v.data());
    env.push_back(nullptr);
    std::string name = program.native();
    char *const argv[] = {name.data(), nullptr};

    Ended ended;
    int ends[2];
    if (pipe2(ends, O_CLOEXEC) != 0) {
        ended.problem = "no pipe: error " + std::to_string(errno);
        return ended;
    }
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, ends[1], STDOUT_FILENO);
    pid_t pid = 0;
    const int error = posix_spawn(&pid, program.c_str(), &actions, nullptr, argv, env.data());
    posix_spawn_file_actions_destroy(&actions);
    ::close(ends[1]);
    if (error) {
        ::close(ends[0]);
        ended.problem = "not started: error " + std::to_string(error);
        return ended;
    }

    const auto t0 = std::chrono::steady_clock::now();
    pollfd from{ends[0], POLLIN, 0};
    int status = 0;
    bool gone = false, killed = false;
    for (;;) {
        // What it prints is read as it comes; once it is gone, what is left is.
        bool read_some = false;
        if (poll(&from, 1, gone ? 0 : 20) > 0) {
            char text[4096];
            const ssize_t n = read(from.fd, text, sizeof text);
            read_some = n > 0;
            if (read_some)
                ended.printed.append(text, size_t(n));
            else
                from.fd = -1; // closed at the other end: poll only waits from here on
        }
        if (gone && !read_some)
            break;
        if (gone)
            continue;
        const auto waited = std::chrono::steady_clock::now() - t0;
        if (const pid_t got = waitpid(pid, &status, WNOHANG); got == pid) {
            gone = true;
        } else if (got < 0 && errno != EINTR) {
            status = -1;
            gone = true;
        } else if (!killed && waited > limit) {
            kill(pid, SIGKILL);
            killed = true;
        } else if (killed && waited > limit + std::chrono::seconds(5)) {
            break; // stuck in the driver, where no signal reaches it
        }
    }
    ::close(ends[0]);
    ended.left = !gone;
    if (killed)
        ended.problem = "killed after " + std::to_string(limit.count()) + " s";
    else if (WIFSIGNALED(status))
        ended.problem = "ended by signal " + std::to_string(WTERMSIG(status));
    else if (!WIFEXITED(status))
        ended.problem = "exit code unknown";
    else if (ended.code = WEXITSTATUS(status); ended.code != 0)
        ended.problem = "exit code " + std::to_string(ended.code);
    return ended;
}
#elif defined(_WIN32)
constexpr bool kRunsProcesses = true;

struct Handle {
    HANDLE h = nullptr;
    Handle() = default;
    explicit Handle(HANDLE handle) : h(handle) {}
    ~Handle() {
        reset();
    }
    void reset() {
        if (h)
            CloseHandle(h);
        h = nullptr;
    }
    Handle(const Handle &) = delete;
    Handle &operator=(const Handle &) = delete;
};

std::filesystem::path this_program() {
    std::wstring name(256, L'\0');
    for (;;) {
        const DWORD n = GetModuleFileNameW(nullptr, name.data(), DWORD(name.size()));
        if (n == 0)
            throw std::runtime_error("GetModuleFileNameW: error " + std::to_string(GetLastError()));
        if (n < name.size()) {
            name.resize(n);
            return name;
        }
        name.resize(name.size() * 2);
    }
}

// This process's environment with `set` in it, as CreateProcessW takes it: NAME=value, each with a null at its end,
// sorted by name without regard to case, and one more null.
std::wstring environment_with(const Variables &set) {
    std::vector<std::pair<std::wstring, std::wstring>> all;
    auto same = [](const std::wstring &a, const std::wstring &b) {
        return CompareStringOrdinal(a.c_str(), int(a.size()), b.c_str(), int(b.size()), TRUE) == CSTR_EQUAL;
    };
    for (const auto &[name, value] : set)
        all.emplace_back(std::wstring(name.begin(), name.end()), value.native());
    if (wchar_t *own = GetEnvironmentStringsW()) {
        for (const wchar_t *v = own; *v; v += std::wcslen(v) + 1) {
            const std::wstring variable = v;
            const size_t equals = variable.find(L'=', 1); // a drive's current folder is kept as "=C:=C:\..."
            if (equals == std::wstring::npos)
                continue;
            const std::wstring name = variable.substr(0, equals);
            if (std::none_of(set.begin(), set.end(),
                             [&](const auto &s) { return same(std::wstring(s.first.begin(), s.first.end()), name); }))
                all.emplace_back(name, variable.substr(equals + 1));
        }
        FreeEnvironmentStringsW(own);
    }
    std::sort(all.begin(), all.end(), [](const auto &a, const auto &b) {
        return CompareStringOrdinal(a.first.c_str(), int(a.first.size()), b.first.c_str(), int(b.first.size()), TRUE) ==
               CSTR_LESS_THAN;
    });
    std::wstring block;
    for (const auto &[name, value] : all)
        block.append(name).append(1, L'=').append(value).append(1, L'\0');
    return block.append(1, L'\0');
}

Ended run_process(const std::filesystem::path &program, const Variables &set, std::chrono::seconds limit) {
    Ended ended;
    auto failed = [&](const char *what) {
        ended.problem = std::string(what) + ": error " + std::to_string(GetLastError());
        return ended;
    };
    // All in the job ends when its last handle is closed, which the system does if this process is killed.
    const Handle job(CreateJobObjectW(nullptr, nullptr));
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits = {};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!job.h || !SetInformationJobObject(job.h, JobObjectExtendedLimitInformation, &limits, sizeof limits))
        return failed("no job object");
    Handle from, to;
    if (!CreatePipe(&from.h, &to.h, nullptr, 0) ||
        !SetHandleInformation(to.h, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT))
        return failed("no pipe");

    // It inherits its end of the pipe and nothing else.
    SIZE_T bytes = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &bytes);
    std::vector<unsigned char> space(bytes);
    auto *attributes = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(space.data());
    if (!InitializeProcThreadAttributeList(attributes, 1, 0, &bytes))
        return failed("no attribute list");
    STARTUPINFOEXW startup = {};
    startup.StartupInfo.cb = sizeof startup;
    startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    startup.StartupInfo.hStdOutput = to.h;
    startup.StartupInfo.hStdError = to.h;
    startup.lpAttributeList = attributes;
    std::wstring environment = environment_with(set);
    std::wstring command = L"\"" + program.native() + L"\"";
    PROCESS_INFORMATION made_process = {};
    const bool started =
        UpdateProcThreadAttribute(attributes, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, &to.h, sizeof to.h, nullptr,
                                  nullptr) &&
        CreateProcessW(program.c_str(), command.data(), nullptr, nullptr, TRUE,
                       CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT | DETACHED_PROCESS,
                       environment.data(), nullptr, &startup.StartupInfo, &made_process);
    if (!started)
        failed("not started");
    DeleteProcThreadAttributeList(attributes);
    if (!started)
        return ended;
    const Handle process(made_process.hProcess), thread(made_process.hThread);
    to.reset();
    if (!AssignProcessToJobObject(job.h, process.h) || ResumeThread(thread.h) == DWORD(-1)) {
        failed("not started");
        TerminateProcess(process.h, 1);
        ended.left = WaitForSingleObject(process.h, 5000) != WAIT_OBJECT_0;
        return ended;
    }

    // Reads what is in the pipe, without waiting for more.
    auto read_waiting = [&] {
        DWORD waiting = 0, n = 0;
        char text[4096];
        while (PeekNamedPipe(from.h, nullptr, 0, nullptr, &waiting, nullptr) && waiting > 0 &&
               ReadFile(from.h, text, std::min<DWORD>(waiting, sizeof text), &n, nullptr) && n > 0)
            ended.printed.append(text, n);
    };
    const auto t0 = std::chrono::steady_clock::now();
    bool gone = false, killed = false;
    while (!gone && !killed) {
        gone = WaitForSingleObject(process.h, 20) == WAIT_OBJECT_0;
        read_waiting();
        killed = !gone && std::chrono::steady_clock::now() - t0 > limit;
    }
    // Whatever it started itself and is still there ends too.
    TerminateJobObject(job.h, 1);
    auto running = [&] {
        JOBOBJECT_BASIC_ACCOUNTING_INFORMATION counts = {};
        return !QueryInformationJobObject(job.h, JobObjectBasicAccountingInformation, &counts, sizeof counts,
                                          nullptr) ||
               counts.ActiveProcesses > 0;
    };
    ended.left = WaitForSingleObject(process.h, 5000) != WAIT_OBJECT_0;
    for (int wait = 0; wait < 250 && running(); ++wait)
        Sleep(20);
    ended.left |= running();
    read_waiting();

    DWORD code = 0;
    if (killed) {
        ended.problem = "killed after " + std::to_string(limit.count()) + " s";
    } else if (!GetExitCodeProcess(process.h, &code)) {
        ended.problem = "exit code unknown";
    } else if (code >= 0xC0000000u) { // an exception nothing handled
        char text[32];
        std::snprintf(text, sizeof text, "crash code 0x%08lX", static_cast<unsigned long>(code));
        ended.problem = text;
    } else if (ended.code = int(code); code != 0) {
        ended.problem = "exit code " + std::to_string(code);
    }
    return ended;
}
#else
constexpr bool kRunsProcesses = false;

std::filesystem::path this_program() {
    return {};
}

Ended run_process(const std::filesystem::path &, const Variables &, std::chrono::seconds) {
    Ended ended;
    ended.problem = "not on this system";
    return ended;
}
#endif

constexpr std::chrono::seconds kStartLimit{60};

// Runs this program again to time a start, with `shader_cache` as the folder of the driver's shader cache. Empty: with
// the driver's cache as it is without a word from here.
Ended run_start(const std::filesystem::path &shader_cache) {
    Variables set{{kStartVariable, "1"}};
    if (!shader_cache.empty()) {
        std::filesystem::create_directories(shader_cache);
        // NVIDIA documents its two for Linux, OpenGL and Vulkan alike, and not for Windows: measure_starts looks
        // whether the driver heeds them.
        set.insert(set.end(), {{"__GL_SHADER_DISK_CACHE", "1"},
                               {"__GL_SHADER_DISK_CACHE_PATH", shader_cache},
                               {"MESA_SHADER_CACHE_DISABLE", "false"},
                               {"MESA_SHADER_CACHE_DIR", shader_cache}});
    }
    return run_process(this_program(), set, kStartLimit);
}

// The steps of starts with one kind of shader cache, in the order they are taken.
struct Starts {
    struct Step {
        std::string name;
        std::vector<double> ms, pipelines;
    };
    const char *shader_cache;
    std::vector<Step> steps;
    int measured = 0;

    void add(const Ended &ended, const std::string &which) {
        // Exit code 1: a check failed in there, and was printed where it did.
        check(ended.code != 1, "a start in a process of its own", __LINE__);
        check(!ended.left, "a start in a process of its own has ended", __LINE__);
        std::vector<Step> took;
        std::string others; // lines
        std::istringstream lines(ended.printed);
        for (std::string line; std::getline(lines, line);) {
            if (!line.empty() && line.back() == '\r')
                line.pop_back();
            std::istringstream words(line);
            std::string head, name;
            double ms = 0, pipelines = 0;
            if (words >> head >> ms >> pipelines && head == "start:" && std::getline(words >> std::ws, name))
                took.push_back({name, {ms}, {pipelines}});
            else if (head != "time_start:")
                others += line + "\n";
        }
        if (!ended.problem.empty() || took.empty()) {
            say("cost: start, %s, %s: not measured (%s)\n", shader_cache, which.c_str(),
                ended.problem.empty() ? "it printed no times" : ended.problem.c_str());
            std::istringstream printed(ended.printed);
            for (std::string line; std::getline(printed, line);)
                say("cost:   it printed: %s\n", line.c_str());
            return;
        }
        ++measured;
        std::fputs(others.c_str(), stderr); // errors, where it has no stderr of its own
        for (const Step &t : took) {
            auto known = std::find_if(steps.begin(), steps.end(), [&](const Step &s) { return s.name == t.name; });
            if (known == steps.end())
                known = steps.insert(steps.end(), {t.name, {}, {}});
            known->ms.push_back(t.ms[0]);
            known->pipelines.push_back(t.pipelines[0]);
        }
    }
    void print() {
        if (steps.empty())
            say("cost: start, %s: not measured\n", shader_cache);
        for (Step &s : steps) {
            std::sort(s.ms.begin(), s.ms.end());
            std::sort(s.pipelines.begin(), s.pipelines.end());
            say("cost: start, %s, %s: %d runs, median %.3f, lowest %.3f, highest %.3f ms", shader_cache, s.name.c_str(),
                int(s.ms.size()), s.ms[s.ms.size() / 2], s.ms.front(), s.ms.back());
            if (const double made_here = s.pipelines[s.pipelines.size() / 2]; made_here >= 0)
                say("; made %.0f pipelines\n", made_here);
            else
                say("; pipelines not counted\n");
        }
    }
};

struct Files {
    int count = 0;
    unsigned long long bytes = 0;
};

Files files_in(const std::filesystem::path &folder) {
    Files files;
    std::error_code error;
    for (std::filesystem::recursive_directory_iterator at(folder, error), end; !error && at != end; at.increment(error))
        if (std::error_code gone; at->is_regular_file(gone)) {
            const auto bytes = at->file_size(gone);
            ++files.count;
            files.bytes += gone ? 0 : bytes;
        }
    return files;
}

// What the processes of test_processes do, on no device. The exit code.
int act_as(const std::string &what) {
    if (what == "print") {
        // More than a pipe holds: it ends only if it is read while it runs.
        for (int line = 0; line < 20000; ++line)
            std::printf("line %d\n", line);
#ifdef _WIN32
        std::wstring folder(32768, L'\0');
        folder.resize(GetEnvironmentVariableW(L"MESA_SHADER_CACHE_DIR", folder.data(), DWORD(folder.size())));
#else
        const std::string folder = env_text("MESA_SHADER_CACHE_DIR", "");
#endif
        std::ofstream(std::filesystem::path(folder) / "written") << "here";
        return 3;
    }
    std::printf("about to %s\n", what.c_str());
    if (what == "crash") {
#ifdef _WIN32
        RaiseException(EXCEPTION_ACCESS_VIOLATION, 0, 0, nullptr);
#else
#ifdef __linux__
        prctl(PR_SET_DUMPABLE, 0); // no core file
#endif
        std::raise(SIGSEGV);
#endif
    }
    while (what == "hang")
        std::this_thread::sleep_for(std::chrono::seconds(1));
    return 1;
}

// That a process is started, read and ended, whatever it does: from a file and with a folder whose names have a space
// and letters no single 8-bit code page has.
void test_processes() {
    if (!kRunsProcesses) {
        std::printf("processes: not started on this system\n");
        return;
    }
    const TemporaryFolder folder;
    const std::filesystem::path place = folder.path / std::filesystem::path(u8"a \u00e9 \u0416");
    const std::filesystem::path program = place / this_program().filename();
    std::filesystem::create_directory(place);
    std::filesystem::copy_file(this_program(), program);
    auto act = [&](const char *what, int seconds) {
        const Ended ended = run_process(program, {{kStartVariable, what}, {"MESA_SHADER_CACHE_DIR", place}},
                                        std::chrono::seconds(seconds));
        std::printf("processes: %s: %s, %d bytes read, %s\n", what, ended.problem.c_str(), int(ended.printed.size()),
                    ended.left ? "a process is left" : "no process is left");
        CHECK(!ended.left);
        return ended;
    };
    const Ended printed = act("print", 60);
    CHECK(printed.code == 3 && printed.problem == "exit code 3");
    CHECK(std::count(printed.printed.begin(), printed.printed.end(), '\n') == 20000);
    CHECK(printed.printed.find("line 19999") != std::string::npos);
    CHECK(files_in(place).count == 2); // the program, and what it wrote where the variable said
    const Ended crashed = act("crash", 60);
    CHECK(crashed.code == -1 && crashed.printed.find("about to crash") == 0);
    CHECK(crashed.problem.find("crash code") == 0 || crashed.problem.find("ended by signal") == 0);
    const Ended hung = act("hang", 5);
    CHECK(hung.code == -1 && hung.problem == "killed after 5 s" && hung.printed.find("about to hang") == 0);
}

void measure_starts() {
    if (!kRunsProcesses) {
        say("cost: start: not measured on this system\n");
        return;
    }
    const TemporaryFolder folder;
    int too_long = 0;
    auto one = [&](Starts &starts, const std::filesystem::path &cache, int run) {
        const std::string which = "run " + std::to_string(run);
        if (too_long >= 2) { // and so would the rest: a minute each
            say("cost: start, %s, %s: not measured (two before it were killed)\n", starts.shader_cache, which.c_str());
            return;
        }
        const Ended ended = run_start(cache);
        too_long += ended.problem.rfind("killed", 0) == 0;
        starts.add(ended, which);
    };

    // The first is told to keep its cache in an empty folder. Whether the driver does is seen only by looking. It is
    // printed on its own: where the driver does not, it may be the only one to compile shaders that have changed.
    const std::filesystem::path shared = folder.path / "filled";
    Starts first{"first run", {}};
    one(first, shared, 1);
    first.print();
    if (first.measured && files_in(shared).count) {
        // Taken in turns, so that a GPU that warms up or changes its clock does it to both alike.
        Starts empty{"empty shader cache", {}}, filled{"filled shader cache", {}};
        for (int run = 1; run <= 5; ++run) {
            one(empty, folder.path / ("empty" + std::to_string(run)), run);
            one(filled, shared, run);
        }
        empty.print();
        filled.print();
        const Files files = files_in(folder.path);
        say("cost: start, shader cache: the driver wrote %d files, %llu bytes, into the folders given\n", files.count,
            files.bytes);
        return;
    }
    say(first.measured
            ? "cost: start, shader cache: the driver did not use the folder given, so an empty and a filled "
              "cache cannot be told apart\n"
            : "cost: start, shader cache: not known whether the driver uses the folder given, as the first run "
              "was not measured\n");
    Starts as_it_is{"shader cache as this computer has it", {}};
    for (int run = 1; run <= 5; ++run)
        one(as_it_is, {}, run);
    as_it_is.print();
}

// What a frame and a load cost, so that neither grows unnoticed: a model of 180 224 parts with its feature edges,
// seen whole, is drawn with the triangles and the edges in view only, the edges as plain lines; and loading four
// times the parts takes about four times as long. Counted where it can be (RenderStats), so it holds on any
// adapter; the times are compared with each other, never with a number of milliseconds.
void test_cost(NativeDevice &dev) {
    using Clock = std::chrono::steady_clock;
    const GlbOptions options = cost_options();

    // Loading: a quarter of the model, then all of it. The quarter twice, the faster one counting (the first
    // load also compiles the pipelines).
    double small_ms = 1e30;
    {
        const Bytes quarter = lattice_glb(32, 32, 44);
        for (int run = 0; run < 2; ++run) {
            Stage s(dev, -1, 1, -1, 1);
            const auto t0 = Clock::now();
            load_glb_bytes(s.r, quarter, options);
            dev.wait_idle();
            small_ms = std::min(small_ms, ms_since(t0));
        }
    }
    Stage s(dev, -1, 1, -1, 1);
    s.perspective(2000, 30, kViewNear, kViewFar);
    const Bytes glb = lattice_glb(64, 64, 44);
    const auto t0 = Clock::now();
    const GlbLoadResult res = load_glb_bytes(s.r, glb, options);
    dev.wait_idle();
    const double load_ms = ms_since(t0);
    std::printf("cost: loaded %llu triangles and %llu edges in %.0f ms, a quarter of them in %.0f ms (x%.1f)\n",
                (unsigned long long) res.triangles, (unsigned long long) res.feature_edges, load_ms, small_ms,
                load_ms / small_ms);
    CHECK(res.triangles == 180224ull * 12 && res.feature_edges == 180224ull * 12);
    CHECK(load_ms < small_ms * 10); // four times the work: well over twice that is not linear any more

    auto read_stats = [&] {
        RenderStats stats;
        bool done = false;
        s.r.read_cull_stats([&](const RenderStats &st) {
            stats = st;
            done = true;
        });
        while (!done)
            dev.process_events();
        return stats;
    };
    for (int f = 0; f < 3; ++f) // the third frame draws with what the second found hidden
        s.draw();
    const RenderStats whole = read_stats();
    std::printf("cost: seen whole, %llu of %llu triangles and %llu of %llu edge chunks (%llu vertices) in %u draws\n",
                (unsigned long long) whole.triangles_drawn, (unsigned long long) whole.triangles_total,
                (unsigned long long) whole.line_chunks_drawn, (unsigned long long) whole.line_chunks_total,
                (unsigned long long) whole.line_vertices_drawn, whole.draw_calls);
    CHECK(whole.gpu_culled);
    CHECK(whole.draw_calls <= 8); // however many parts
    // The top layers hide most of the ones below them.
    CHECK(whole.triangles_drawn < whole.triangles_total / 2);
    CHECK(whole.line_chunks_drawn > 0 && whole.line_chunks_drawn < whole.line_chunks_total / 2);
    // A part is a pixel wide here: every edge drawn is a plain line, two vertices.
    CHECK(whole.line_vertices_drawn == whole.line_chunks_drawn * 64 * 2);
    // Without the far lines too: a pixel-wide edge's near chunks are lines as well, their depth worked out in
    // the fragment shader. (Only wider edges are strips, twelve vertices an edge: test_line_culling.)
    s.r.set_edge_lod(0);
    s.draw();
    CHECK(read_stats().line_vertices_drawn == whole.line_chunks_drawn * 64 * 2);
    s.r.set_edge_lod(48);
    // One sample a pixel draws the same model: the cull's counts stay where they were, give or take what the
    // depth pyramid of one sample a pixel hides differently.
    s.r.set_sample_count(1);
    for (int f = 0; f < 3; ++f)
        s.draw();
    const RenderStats single = read_stats();
    CHECK(single.gpu_culled && single.line_vertices_drawn == single.line_chunks_drawn * 64 * 2);
    CHECK(single.triangles_drawn > whole.triangles_drawn * 9 / 10 &&
          single.triangles_drawn < whole.triangles_drawn * 11 / 10);
    s.r.set_sample_count(Renderer::kSampleCount);
    // Timing the passes changes nothing drawn, whether or not the device can time them.
    s.r.set_gpu_timing(1);
    for (int f = 0; f < 3; ++f)
        s.draw();
    const RenderStats timed = read_stats();
    CHECK(timed.triangles_drawn > whole.triangles_drawn * 9 / 10 &&
          timed.triangles_drawn < whole.triangles_drawn * 11 / 10);
    CHECK(timed.line_chunks_drawn > 0);
    s.r.set_gpu_timing(0);

    // What the edges add to a frame stays within a few times the faces' own time. Not held against a software
    // adapter, whose time goes to other things.
    const GlbGeometry *edges = nullptr;
    for (const GlbGeometry &g : res.loaded)
        if (g.feature_edges)
            edges = &g;
    CHECK(edges);
    if (edges) {
        auto frame_ms = [&] {
            double best = 1e30;
            for (int run = 0; run < 3; ++run) {
                dev.wait_idle();
                const auto f0 = Clock::now();
                for (int f = 0; f < 8; ++f) {
                    s.r.render(s.target.view(), Stage::kSize, Stage::kSize);
                    dev.wait_idle();
                }
                best = std::min(best, ms_since(f0) / 8);
            }
            return best;
        };
        const InstanceDesc shown = s.r.instance_desc(edges->instance);
        InstanceDesc hidden = shown;
        hidden.flags |= kHidden;
        // Two frames after the switch that are not timed, then two that are.
        auto run_ms = [&](const InstanceDesc &desc) {
            s.r.set_instance(edges->instance, desc);
            auto draw_two = [&] {
                for (int f = 0; f < 2; ++f) {
                    s.r.render(s.target.view(), Stage::kSize, Stage::kSize);
                    dev.wait_idle();
                }
            };
            draw_two();
            const auto f0 = Clock::now();
            draw_two();
            return ms_since(f0) / 2;
        };
        // Runs with and without the edges take turns, so that whatever else the computer is doing meets both, and
        // the best run of each counts. The first round warms up.
        double with = 1e30, without = 1e30, lowest = 1e30, highest = 0;
        for (int round = 0; round < 9; ++round) {
            const double a = run_ms(shown), b = run_ms(hidden);
            if (round == 0)
                continue;
            with = std::min(with, a);
            without = std::min(without, b);
            lowest = std::min(lowest, a / b);
            highest = std::max(highest, a / b);
        }
        s.r.set_instance(edges->instance, shown);
        std::string name = dev.info().device + " " + dev.info().description;
        std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return char(std::tolower(c)); });
        bool software = false;
        for (const char *word : {"llvmpipe", "lavapipe", "swiftshader", "softpipe", "warp", "basic render"})
            software |= name.find(word) != std::string::npos;
        std::printf(
            "cost: a frame takes %.2f ms with the edges, %.2f ms without (x%.2f, single rounds x%.2f to x%.2f)%s\n",
            with, without, with / without, lowest, highest, software ? ", on a software adapter: not checked" : "");
        if (!software)
            CHECK(with < without * 3.5); // about 2; over 5 with every edge a strip
        s.r.set_edge_lod(0);
        s.draw();
        std::printf("cost: and %.2f ms with no far edge chunks\n", frame_ms());
        s.r.set_edge_lod(48);
    }
    if (const int frames = env_int("ADACPP_TEST_COST_FRAMES"); frames > 0) {
        held_lines.holding = true; // until test_cost_scenes has its summary
        measure_cost(dev, s, glb, options, frames);
        measure_starts();
    }

    // Close on a corner of it: what is out of view is not drawn, edges included, though they are strips here.
    s.perspective(2000, 3, kViewNear, kViewFar);
    s.draw();
    s.draw();
    const RenderStats zoomed = read_stats();
    CHECK(zoomed.triangles_drawn > 0 && zoomed.triangles_drawn < whole.triangles_drawn / 8);
    CHECK(zoomed.line_chunks_drawn > 0 && zoomed.line_chunks_drawn < whole.line_chunks_drawn / 4);

    // Loaded in two steps, the thread that draws does little: the work was done where the model was prepared.
    Bytes prepared;
    std::thread([&] { prepared = prepare_glb_span(glb.data(), glb.size(), options); }).join();
    Stage two(dev, -1, 1, -1, 1);
    const auto t1 = Clock::now();
    const GlbLoadResult added = load_prepared_glb(two.r, prepared.data(), prepared.size());
    dev.wait_idle();
    const double add_ms = ms_since(t1);
    say("cost: prepared elsewhere, added in %.0f ms (a load: x%.1f)\n", add_ms, load_ms / add_ms);
    CHECK(added.triangles == res.triangles && added.feature_edges == res.feature_edges);
    CHECK(add_ms * 3 < load_ms); // over x10 here
}

#include "render_cost_timing.h"

// A GLB prepared (prepare_glb_span, on another thread, with no renderer) and then added is the GLB loaded: the
// same result, drawn and picked the same. Bytes that are not a prepared GLB are refused.
void test_prepared(NativeDevice &dev) {
    GlbOptions options;
    options.feature_edge_angle_deg = 30.0f;
    options.section_caps = true;
    options.keep_positions = true;
    options.line_color = {0, 0, 0, 1};
    options.offset = {3, -2, 0};
    auto same = [](const GlbLoadResult &a, const GlbLoadResult &b) {
        bool ok = a.geometries == b.geometries && a.instances == b.instances && a.vertices == b.vertices &&
                  a.triangles == b.triangles && a.segments == b.segments && a.feature_edges == b.feature_edges &&
                  a.bounds == b.bounds && a.node_objects == b.node_objects && a.extras == b.extras &&
                  a.ada_ext_data == b.ada_ext_data && a.loaded.size() == b.loaded.size() &&
                  a.objects.size() == b.objects.size();
        for (size_t i = 0; ok && i < a.loaded.size(); ++i) {
            const GlbGeometry &g = a.loaded[i], &h = b.loaded[i];
            ok = g.geometry == h.geometry && g.instance == h.instance && g.topology == h.topology &&
                 g.vertex_count == h.vertex_count && g.vertex_colors == h.vertex_colors &&
                 g.feature_edges == h.feature_edges && g.node == h.node && g.positions == h.positions &&
                 g.indices == h.indices && g.segment_objects == h.segment_objects;
        }
        for (size_t i = 0; ok && i < a.objects.size(); ++i) {
            const GlbObject &o = a.objects[i], &p = b.objects[i];
            ok = o.id == p.id && o.name == p.name && o.parent == p.parent && o.bounds == p.bounds &&
                 o.triangles == p.triangles && o.segments == p.segments;
        }
        return ok;
    };
    for (const bool nodes : {false, true}) {
        // A lattice of boxes (one batch, its feature edges), and the three named squares (objects by node).
        const Bytes glb = nodes ? animated_glb() : lattice_glb(8, 8, 4);
        Stage a(dev, -50, 50, -50, 50), b(dev, -50, 50, -50, 50);
        // Something there already, so the ids the load is given are not the ones it counted itself.
        for (Stage *st : {&a, &b})
            add_shape(st->r, Topology::Triangles, {60, 60, 0, 61, 60, 0, 60, 61, 0}, {0, 1, 2}, {1, 0, 0, 1}, kUnlit);
        const GlbLoadResult loaded = load_glb_bytes(a.r, glb, options);
        Bytes prepared;
        std::thread([&] { prepared = prepare_glb_span(glb.data(), glb.size(), options); }).join();
        CHECK(!prepared.empty());
        GlbOptions with;
        const GlbLoadResult added = load_prepared_glb(b.r, prepared.data(), prepared.size(), &with);
        CHECK(same(loaded, added));
        CHECK(!loaded.loaded.empty() && loaded.loaded[0].instance > 0 && !loaded.loaded[0].positions.empty());
        CHECK(with.offset == options.offset && with.feature_edge_angle_deg == 30.0f && with.section_caps);
        CHECK(a.r.bounds() == b.r.bounds());
        a.draw();
        b.draw();
        CHECK(a.image == b.image);
        const PickResult p = a.pick(3.2f, -1.8f), q = b.pick(3.2f, -1.8f);
        CHECK(p.hit && q.hit && p.instance == q.instance && p.segment == q.segment && p.triangle == q.triangle);

        // Cut short, or not one at all: refused, and nothing is added for it.
        Stage c(dev, -1, 1, -1, 1);
        int refused = 0;
        Bytes other = prepared;
        other[0] ^= 0xFF;
        Bytes earlier = prepared; // of a build whose edges had no edge_sizes
        earlier[4] = 1;
        for (const auto &[bytes, size] : {std::pair<const Bytes *, size_t>{&prepared, prepared.size() - 8},
                                          {&prepared, size_t(16)},
                                          {&other, other.size()},
                                          {&earlier, earlier.size()},
                                          {&glb, glb.size()}}) {
            try {
                load_prepared_glb(c.r, bytes->data(), size);
            } catch (const std::invalid_argument &) {
                ++refused;
            }
        }
        CHECK(refused == 5);
        // Refused only once some of it was added (its end is not what the header promised): taken out again.
        Bytes torn = prepared;
        std::fill(torn.end() - 64, torn.end(), static_cast<unsigned char>(0xFF));
        bool threw = false;
        try {
            load_prepared_glb(c.r, torn.data(), torn.size());
        } catch (const std::exception &) {
            threw = true;
        }
        CHECK(threw);
        CHECK(c.r.bounds() == Stage(dev, -1, 1, -1, 1).r.bounds());
        CHECK(c.r.stats().geometries == 0 && c.r.stats().instances == 0);
    }
    // What plays animations is the renderer's: such a GLB is loaded in one step.
    options.animations = true;
    const Bytes moving = animated_glb();
    CHECK(prepare_glb_span(moving.data(), moving.size(), options).empty());
    options.animations = false;
    CHECK(!prepare_glb_span(moving.data(), moving.size(), options).empty());
}

// Section caps (stencil counting) fill the cut through a closed solid, depth-tested against the rest,
// using either a uniform override colour or each sliced solid's own colour, with per-instance stencil
// isolation and transparent solids excluded.
void test_section_caps(NativeDevice &dev) {
    const std::vector<float> cube = {-1, -1, -1, 1, -1, -1, 1, 1, -1, -1, 1, -1,
                                     -1, -1, 1,  1, -1, 1,  1, 1, 1,  -1, 1, 1};
    const std::vector<uint32_t> faces = {0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4,
                                         3, 7, 6, 3, 6, 2, 0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5};
    // Switched on and off between frames, which changes the format of the depth target: multisampled, then one
    // sample a pixel.
    for (const uint32_t samples : {Renderer::kSampleCount, 1u}) {
        Stage s(dev, -2, 2, -2, 2);
        s.r.set_sample_count(samples);
        add_shape(s.r, Topology::Triangles, cube, faces, {0.5f, 0.5f, 0.5f, 1}, kUnlit | kClipped | kCapped);
        // Over the cube's left part, below the cut: a green plate, in front of the cap there.
        add_rect(s.r, -1.5f, -1.5f, -0.5f, 1.5f, 0.25f, {0, 1, 0, 1}, kUnlit | kDoubleSided);
        const float plane[4] = {0, 0, -1, 0}; // keeps z < 0
        s.r.set_clip_planes(plane, 1);
        s.r.set_section_cap_color(1, 0, 0);
        for (const bool caps : {false, true, false, true, false}) {
            s.r.set_section_caps(caps);
            s.draw();
            const auto c = s.at(0.5f, 0);
            if (caps)
                CHECK(c[0] > 100 && c[1] < 40 && c[2] < 40); // the cap, lit
            else
                CHECK(s.background(0.5f, 0)); // looking into the cut solid: its inside faces are back faces
            CHECK(s.shows(-1, 0, 0, 255, 0) && s.background(1.5f, 0));
        }
    }

    // Geometry-coloured caps (alpha 0): two solids of different colours keep their own colours on the cut,
    // and an uncoloured black solid with a non-selection segment override uses that override colour.
    {
        Stage s(dev, -4, 4, -2, 2);
        auto add_cube = [&](float tx, std::array<float, 4> col, uint32_t flags) {
            const uint32_t inst = add_shape(s.r, Topology::Triangles, cube, faces, col, flags);
            InstanceDesc d = s.r.instance_desc(inst);
            d.model[12] = tx;
            s.r.set_instance(inst, d);
            return inst;
        };
        add_cube(-2.2f, {1, 0, 0, 1}, kClipped | kCapped);
        add_cube(0.0f, {0, 0, 1, 1}, kClipped | kCapped);
        const uint32_t black_inst = add_cube(2.2f, {0, 0, 0, 1}, kClipped | kCapped);
        const uint32_t green_ov[2] = {0xff00ff00u, 0}; // linear green, non-matte
        s.r.set_segment_states(black_inst, green_ov, 1);

        const float plane[4] = {0, 0, -1, 0}; // keeps z < 0
        s.r.set_clip_planes(plane, 1);
        s.r.set_section_caps(true);
        s.r.set_section_cap_color(0, 0, 0, 0); // per-instance geometry colour
        s.draw();
        const auto red_cap = s.at(-2.2f, 0), blue_cap = s.at(0.0f, 0), ov_cap = s.at(2.2f, 0);
        CHECK(red_cap[0] > 100 && red_cap[1] < 40 && red_cap[2] < 40);
        CHECK(blue_cap[2] > 100 && blue_cap[0] < 40 && blue_cap[1] < 40);
        CHECK(ov_cap[1] > 100 && ov_cap[0] < 40 && ov_cap[2] < 40);

        // Switching to a uniform cap colour overrides all three.
        s.r.set_section_cap_color(1, 1, 0, 1);
        s.draw();
        const auto y0 = s.at(-2.2f, 0), y1 = s.at(0.0f, 0);
        CHECK(y0[0] > 100 && y0[1] > 100 && y0[2] < 40);
        CHECK(y1[0] > 100 && y1[1] > 100 && y1[2] < 40);
    }

    // Per-instance stencil isolation and transparent exclusion: an open single-sided mesh whose unbalanced
    // stencil extends outside its own cap quad must not leak into a subsequent solid's cap, and a transparent
    // kCapped solid must not draw an opaque cap.
    {
        Stage s(dev, -3, 3, -3, 3);
        // Open single-sided back-facing plate at z = -1.0 spanning x in [0.8, 2.2], with a tiny vertex at z = +0.02
        // so its bounding sphere just grazes z = 0: its own cap disc (half ~ 0.25 around x = 1.5) does NOT reach
        // x = 1.0, leaving unbalanced stencil there outside its cap quad.
        const std::vector<float> open_pos = {0.8f,  -0.4f, -1.0f, 2.2f,  -0.4f, -1.0f, 2.2f,  0.4f, -1.0f, 0.8f, 0.4f,
                                             -1.0f, 1.5f,  0.0f,  0.02f, 1.51f, 0.0f,  0.02f, 1.5f, 0.01f, 0.02f};
        const std::vector<uint32_t> open_idx = {0, 2, 1, 0, 3, 2, 4, 6, 5}; // back-facing (+1 stencil)
        add_shape(s.r, Topology::Triangles, open_pos, open_idx, {1, 0, 0, 1}, kClipped | kCapped);
        // Closed blue solid at x in [-0.5, 0.5], y in [-2.5, 2.5], z in [-1, 1]: its cap quad covers x in [-2.7, 2.7],
        // overlapping x = 1.0 where open_pos left unbalanced stencil.
        const std::vector<float> wide_cube = {-0.5f, -2.5f, -1, 0.5f, -2.5f, -1, 0.5f, 2.5f, -1, -0.5f, 2.5f, -1,
                                              -0.5f, -2.5f, 1,  0.5f, -2.5f, 1,  0.5f, 2.5f, 1,  -0.5f, 2.5f, 1};
        add_shape(s.r, Topology::Triangles, wide_cube, faces, {0, 0, 1, 1}, kClipped | kCapped);
        // Transparent capped cube at x = -2.0, y = 2.0: must NOT produce an opaque cap.
        const uint32_t trans =
            add_shape(s.r, Topology::Triangles, cube, faces, {1, 1, 0, 0.2f}, kClipped | kCapped | kTransparent);
        InstanceDesc td = s.r.instance_desc(trans);
        td.model[0] = td.model[5] = td.model[10] = 0.4f;
        td.model[12] = -2.0f;
        td.model[13] = 2.0f;
        s.r.set_instance(trans, td);

        const float plane[4] = {0, 0, -1, 0};
        s.r.set_clip_planes(plane, 1);
        s.r.set_section_caps(true);
        s.r.set_section_cap_color(0, 0, 0, 0);
        s.draw();
        // Inside the closed blue solid: blue cap.
        const auto in_cube = s.at(0.0f, 0.0f);
        CHECK(in_cube[2] > 100 && in_cube[0] < 40);
        // At (1.0, 0) where the open mesh left unbalanced stencil outside its own cap quad: must NOT be blue.
        const auto leak = s.at(1.0f, 0.0f);
        CHECK(leak[2] < 60);
        // At (-2.0, 2.0) inside the transparent yellow cube: must stay background (no opaque yellow cap).
        const auto trans_px = s.at(-2.0f, 2.0f);
        CHECK(trans_px[0] < 100 && trans_px[1] < 100);
    }
}

// A ground grid (kUnderlay lines) in the plane z = 0 under a box standing on it, with the viewer's clip range
// (a ratio of 1e6). The box has its bottom face on the plane under its left half only and is open under the
// right half; a second face lies on the plane beside it. Seen from below, the grid shows over the open half
// (in front of the box's inside, which is above the plane) and a face on the plane covers it; seen from
// above, from steep to grazing, a face on the plane still covers it. `fixed_point`: the main pass draws into
// the 24-bit depth + stencil fallback (section caps on, on a device without depth32float-stencil8).
void test_underlay(NativeDevice &dev, bool fixed_point) {
    constexpr uint32_t kS = Stage::kSize;
    Stage s(dev, -1, 1, -1, 1);
    s.r.set_background(200 / 255.0f, 200 / 255.0f, 200 / 255.0f);
    if (fixed_point)
        s.r.set_section_caps(true);
    std::vector<float> grid;
    std::vector<uint32_t> grid_idx;
    for (int k = -16; k <= 16; ++k) {
        const float t = 0.25f * k;
        grid.insert(grid.end(), {t, -4, 0, t, 4, 0, -4, t, 0, 4, t, 0});
    }
    for (uint32_t i = 0; i < grid.size() / 3; ++i)
        grid_idx.push_back(i);
    add_shape(s.r, Topology::Lines, grid, grid_idx, {0, 0, 0, 1}, kUnlit | kUnderlay | kNoPick);
    // The box: [-1, 1]^2 x [0, 1], walls and top; its bottom face under x < 0 only.
    const std::vector<float> box = {-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0, -1, -1, 1, 1, -1, 1, 1, 1, 1, -1, 1, 1};
    const std::vector<uint32_t> box_faces = {4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 3, 7, 6,
                                             3, 6, 2, 0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5};
    const uint32_t box_id = add_shape(s.r, Topology::Triangles, box, box_faces, {1, 0, 0, 1}, kUnlit | kDoubleSided);
    const uint32_t bottom = add_rect(s.r, -1, -1, 0, 1, 0, {0, 1, 0, 1}, kUnlit | kDoubleSided);
    const uint32_t beside = add_rect(s.r, 1.5f, -1, 2.5f, 1, 0, {0, 1, 0, 1}, kUnlit | kDoubleSided);
    auto show_model = [&](bool on) {
        for (const uint32_t id : {box_id, bottom, beside}) {
            InstanceDesc d = s.r.instance_desc(id);
            d.flags = on ? (d.flags & ~uint32_t(kHidden)) : (d.flags | kHidden);
            s.r.set_instance(id, d);
        }
    };

    struct View {
        float elevation, distance;
        bool ortho = false; // orthographic, showing what the perspective camera shows at the target
    };
    for (const View v : {View{-60, 15}, View{-89.9f, 15}, View{-30, 6}, View{89.9f, 15}, View{45, 15}, View{15, 15},
                         View{8, 6}, View{-60, 15, true}, View{45, 15, true}, View{8, 6, true}}) {
        // Look at (0.5, 0, 0) from that elevation (degrees; below the plane when negative), azimuth 30.
        const float el = v.elevation * 3.14159265f / 180, az = 30 * 3.14159265f / 180;
        const std::array<float, 3> target{0.5f, 0, 0};
        const std::array<float, 3> eye{target[0] + v.distance * std::cos(el) * std::sin(az),
                                       target[1] - v.distance * std::cos(el) * std::cos(az),
                                       target[2] + v.distance * std::sin(el)};
        std::array<float, 3> up{0, 0, 1};
        if (std::fabs(v.elevation) > 80)
            up = {0, 1, 0};
        auto sub = [](std::array<float, 3> a, std::array<float, 3> b) {
            return std::array<float, 3>{a[0] - b[0], a[1] - b[1], a[2] - b[2]};
        };
        auto cross = [](std::array<float, 3> a, std::array<float, 3> b) {
            return std::array<float, 3>{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                                        a[0] * b[1] - a[1] * b[0]};
        };
        auto norm = [](std::array<float, 3> a) {
            const float l = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
            return std::array<float, 3>{a[0] / l, a[1] / l, a[2] / l};
        };
        auto dot = [](std::array<float, 3> a, std::array<float, 3> b) {
            return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        };
        const auto f = norm(sub(target, eye)), r = norm(cross(f, up)), u = cross(r, f);
        const Mat4 view{r[0], u[0], -f[0], 0, r[1],         u[1],         -f[1],       0,
                        r[2], u[2], -f[2], 0, -dot(r, eye), -dot(u, eye), dot(f, eye), 1};
        const float n = 0.005f, fa = 5000.0f, focal = 1.0f / std::tan(22.5f * 3.14159265f / 180);
        const float half = v.distance / focal; // the half height the perspective view has at the target
        Mat4 proj{};
        if (v.ortho) {
            proj[0] = 1 / half;
            proj[5] = 1 / half;
            proj[10] = -2 / (fa - n);
            proj[14] = -(fa + n) / (fa - n);
            proj[15] = 1;
        } else {
            proj[0] = focal;
            proj[5] = focal;
            proj[10] = (fa + n) / (n - fa);
            proj[11] = -1;
            proj[14] = 2 * fa * n / (n - fa);
        }
        s.r.set_camera(view.data(), proj.data(), v.ortho);
        // The pixels showing the plane z = 0 over [x0, x1] x [y0, y1].
        auto region = [&](float x0, float y0, float x1, float y1) {
            std::vector<uint32_t> px;
            for (float x = x0; x <= x1; x += 0.005f)
                for (float y = y0; y <= y1; y += 0.005f) {
                    const float vz = view[2] * x + view[6] * y + view[14];
                    const float vx = view[0] * x + view[4] * y + view[12], vy = view[1] * x + view[5] * y + view[13];
                    const float w = -vz;
                    if (w <= 0)
                        continue;
                    const float nx = v.ortho ? vx / half : focal * vx / w, ny = v.ortho ? vy / half : focal * vy / w;
                    if (std::fabs(nx) >= 1 || std::fabs(ny) >= 1)
                        continue;
                    px.push_back(uint32_t((1 - ny) * 0.5f * kS) * kS + uint32_t((nx + 1) * 0.5f * kS));
                }
            std::sort(px.begin(), px.end());
            px.erase(std::unique(px.begin(), px.end()), px.end());
            // Less two pixels along its outline, which also show what is beside it.
            for (int pass = 0; pass < 2; ++pass) {
                std::vector<uint32_t> inner;
                auto has = [&](int64_t q) { return q >= 0 && std::binary_search(px.begin(), px.end(), uint32_t(q)); };
                for (const uint32_t p : px)
                    if (p % kS > 0 && p % kS + 1 < kS && has(int64_t(p) - 1) && has(int64_t(p) + 1) &&
                        has(int64_t(p) - kS) && has(int64_t(p) + kS))
                        inner.push_back(p);
                px = std::move(inner);
            }
            return px;
        };
        auto dark = [&](uint32_t p) {
            const uint8_t *c = &s.image[size_t(p) * 4];
            return c[0] < 100 && c[1] < 100 && c[2] < 100;
        };
        auto green = [&](uint32_t p) {
            const uint8_t *c = &s.image[size_t(p) * 4];
            return c[0] <= 8 && c[1] >= 247 && c[2] <= 8;
        };
        const bool below = v.elevation < 0;
        const auto open = region(0, -1, 1, 1), under = region(-1, -1, 0, 1), side = region(1.5f, -1, 2.5f, 1);
        show_model(false);
        s.draw();
        std::vector<uint32_t> grid_px;
        for (const uint32_t p : open)
            if (dark(p))
                grid_px.push_back(p);
        int grid_under = 0, grid_side = 0;
        for (const uint32_t p : under)
            grid_under += dark(p);
        for (const uint32_t p : side)
            grid_side += dark(p);
        show_model(true);
        s.draw();
        // Through the open half from below: the grid is in front of the box's inside.
        int shown = 0;
        for (const uint32_t p : grid_px)
            shown += dark(p);
        // A face on the plane covers the grid, from either side.
        int through = 0;
        for (const uint32_t p : side)
            through += !green(p);
        if (below)
            for (const uint32_t p : under)
                through += !green(p);
        const bool ok = (below ? shown >= int(grid_px.size()) * 95 / 100 && !grid_px.empty() : true) && through == 0 &&
                        grid_side > 0 && (!below || grid_under > 0);
        if (!ok)
            std::fprintf(stderr,
                         "  underlay (%s, %s, elevation %g, distance %g): grid shown at %d of %d pixels over the open "
                         "half; %d face pixels not the face (grid there without it: %d beside, %d under)\n",
                         fixed_point ? "24-bit" : "float", v.ortho ? "orthographic" : "perspective", v.elevation,
                         v.distance, shown, int(grid_px.size()), through, grid_side, grid_under);
        CHECK(ok);
    }
}

// The background (10, 20, 30) under `layers` (sRGB-encoded colour, alpha), blended in the order given: what the
// renderer's target holds after drawing them (it blends the sRGB-encoded values, as three.js' canvas does).
std::array<int, 3> blended(std::vector<std::array<float, 4>> layers) {
    float c[3] = {10, 20, 30};
    for (const auto &l : layers)
        for (int k = 0; k < 3; ++k)
            c[k] = l[k] * 255 * l[3] + c[k] * (1 - l[3]);
    return {int(std::lround(c[0])), int(std::lround(c[1])), int(std::lround(c[2]))};
}

// Transparency as three.js draws it: nothing transparent writes depth, transparent instances (triangles and lines)
// are drawn back to front whatever order they were added in (render_order first), a double-sided one is drawn
// back faces first, and kOnTop instances follow their render_order.
void test_transparency(NativeDevice &dev) {
    const uint32_t overlay = kUnlit | kNoPick | kDepthOffset | kMorphRelative;
    {
        // An edge behind a see-through face (an overlay cell's, culling its back faces) shows through it.
        Stage s(dev, -2, 2, -2, 2);
        add_rect(s.r, -1, -1, 1, 1, 0, {1, 1, 1, 0.3f}, overlay | kTransparent | kCullBack);
        add_shape(s.r, Topology::Lines, {-0.9f, 0.5f, -1, 0.9f, 0.5f, -1}, {0, 1}, {1, 0, 0, 1}, overlay, 3.0f);
        s.draw();
        const auto edge = blended({{1, 0, 0, 1}, {1, 1, 1, 0.3f}});
        CHECK(s.shows(0, 0.5f, edge[0], edge[1], edge[2], 3));
    }
    {
        // Three see-through planes, added front-most first, red over green over blue; and a see-through line
        // between the green and the blue one, sorted among them.
        Stage s(dev, -2, 2, -2, 2);
        add_rect(s.r, -1, -1, 1, 1, 2, {1, 0, 0, 0.5f}, kUnlit | kTransparent);
        add_rect(s.r, -1, -1, 1, 1, 1, {0, 1, 0, 0.5f}, kUnlit | kTransparent);
        add_rect(s.r, -1, -1, 1, 1, 0, {0, 0, 1, 0.5f}, kUnlit | kTransparent);
        add_shape(s.r, Topology::Lines, {-1.5f, 0.5f, 0.5f, 1.5f, 0.5f, 0.5f}, {0, 1}, {1, 1, 1, 0.5f},
                  kUnlit | kTransparent, 3.0f);
        s.draw();
        const auto planes = blended({{0, 0, 1, 0.5f}, {0, 1, 0, 0.5f}, {1, 0, 0, 0.5f}});
        CHECK(s.shows(0, -0.5f, planes[0], planes[1], planes[2], 3));
        const auto line = blended({{0, 0, 1, 0.5f}, {1, 1, 1, 0.5f}, {0, 1, 0, 0.5f}, {1, 0, 0, 0.5f}});
        CHECK(s.shows(0, 0.5f, line[0], line[1], line[2], 3));
        // Outside the planes the line is over the background alone.
        const auto bare = blended({{1, 1, 1, 0.5f}});
        CHECK(s.shows(1.25f, 0.5f, bare[0], bare[1], bare[2], 3));
    }
    {
        // render_order before depth: the blue plane, farthest, drawn last when its order is higher.
        Stage s(dev, -2, 2, -2, 2);
        add_rect(s.r, -1, -1, 1, 1, 1, {1, 0, 0, 0.5f}, kUnlit | kTransparent);
        const uint32_t blue = add_rect(s.r, -1, -1, 1, 1, 0, {0, 0, 1, 0.5f}, kUnlit | kTransparent);
        InstanceDesc d = s.r.instance_desc(blue);
        d.render_order = 1;
        s.r.set_instance(blue, d);
        s.draw();
        const auto c = blended({{1, 0, 0, 0.5f}, {0, 0, 1, 0.5f}});
        CHECK(s.shows(0, 0, c[0], c[1], c[2], 3));
    }
    {
        // A double-sided see-through box with its near face first in the index list: its far face (green) is
        // still drawn under its near face (red).
        Stage s(dev, -2, 2, -2, 2);
        const std::vector<float> faces = {-1, -1, 1,  1,  -1, 1,  1, 1, 1,  -1, 1,  1,   // near (z = 1), red
                                          -1, -1, -1, -1, 1,  -1, 1, 1, -1, 1,  -1, -1}; // far (z = -1), green
        const std::vector<uint32_t> indices = {0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7};
        const std::vector<uint32_t> colors = {0xff0000ffu, 0xff0000ffu, 0xff0000ffu, 0xff0000ffu,
                                              0xff00ff00u, 0xff00ff00u, 0xff00ff00u, 0xff00ff00u};
        GeometryDesc gd;
        gd.positions = faces.data();
        gd.vertex_count = 8;
        gd.colors = colors.data();
        gd.indices = indices.data();
        gd.index_count = indices.size();
        const uint32_t box = s.r.add_instance(s.r.add_geometry(gd));
        InstanceDesc d;
        d.color = {1, 1, 1, 0.5f};
        d.flags = kUnlit | kTransparent | kDoubleSided | kVertexColors;
        s.r.set_instance(box, d);
        s.draw();
        const auto c = blended({{0, 1, 0, 0.5f}, {1, 0, 0, 0.5f}});
        CHECK(s.shows(0, 0, c[0], c[1], c[2], 3));
        // kCullBack: the far face, which faces away, is not drawn.
        d.flags = (d.flags & ~uint32_t(kDoubleSided)) | kCullBack;
        s.r.set_instance(box, d);
        s.draw();
        const auto front = blended({{1, 0, 0, 0.5f}});
        CHECK(s.shows(0, 0, front[0], front[1], front[2], 3));
    }
    {
        // kOnTop instances by render_order, then id: the first one added drawn last when its order is higher.
        Stage s(dev, -2, 2, -2, 2);
        const uint32_t red = add_rect(s.r, -1, -1, 1, 1, -5, {1, 0, 0, 1}, kUnlit | kOnTop);
        add_rect(s.r, -1, -1, 1, 1, 5, {0, 1, 0, 1}, kUnlit | kOnTop);
        s.draw();
        CHECK(s.shows(0, 0, 0, 255, 0));
        InstanceDesc d = s.r.instance_desc(red);
        d.render_order = 2;
        s.r.set_instance(red, d);
        s.draw();
        CHECK(s.shows(0, 0, 255, 0, 0));
    }
}

// An overlay drawn lit (no kUnlit: three.js' MeshStandardMaterial on a helper) is shaded exactly as the model is,
// transparent, pulled forward, one-sided or not, with the normals it is given.
void test_lit_overlay(NativeDevice &dev) {
    Stage s(dev, -2, 2, -2, 2);
    // A face tilted 40 degrees about x, so the headlight (along -z) lights it partly; the model's on the left,
    // the overlay's on the right, both with given normals.
    const float c = std::cos(0.698f), sn = std::sin(0.698f);
    auto tilted = [&](float x0, uint32_t flags, float alpha) {
        const std::vector<float> p = {x0, -c, -sn, x0 + 1.5f, -c, -sn, x0 + 1.5f, c, sn, x0, c, sn};
        const std::vector<float> n = {0, -sn, c, 0, -sn, c, 0, -sn, c, 0, -sn, c};
        const std::vector<uint32_t> idx = {0, 1, 2, 0, 2, 3};
        GeometryDesc gd;
        gd.positions = p.data();
        gd.vertex_count = 4;
        gd.normals = n.data();
        gd.indices = idx.data();
        gd.index_count = 6;
        const uint32_t inst = s.r.add_instance(s.r.add_geometry(gd));
        InstanceDesc d;
        d.color = {0.6f, 0.5f, 0.4f, alpha};
        d.flags = flags;
        d.metalness = 0.2f;
        d.roughness = 0.5f;
        s.r.set_instance(inst, d);
    };
    tilted(-1.75f, kDepthBack, 1);
    tilted(0.25f, kNoPick | kDepthOffset | kMorphRelative | kCullBack, 1);
    s.draw();
    const auto model = s.at(-1, 0), over = s.at(1, 0);
    CHECK(model[0] > 60 && model[0] < 250 && model[0] > model[1] && model[1] > model[2]);
    CHECK(std::abs(model[0] - over[0]) <= 1 && std::abs(model[1] - over[1]) <= 1 && std::abs(model[2] - over[2]) <= 1);
    // Transparent: the lit colour blended over the background.
    s.r.clear();
    tilted(0.25f, kNoPick | kDepthOffset | kTransparent | kCullBack, 0.5f);
    s.draw();
    const auto t = s.at(1, 0);
    const auto expect = blended({{model[0] / 255.0f, model[1] / 255.0f, model[2] / 255.0f, 0.5f}});
    CHECK(s.shows(1, 0, expect[0], expect[1], expect[2], 3));
    (void) t;
}

// kVertexColorsSrgb: vertex colours blended in sRGB and decoded per pixel, so the middle of a black-to-white ramp is
// sRGB 128 (a legend's gradient) where linear colours give 188, and a dark value comes out as it went in.
void test_srgb_vertex_colors(NativeDevice &dev) {
    Stage s(dev, -2, 2, -2, 2);
    const std::vector<float> p = {-2, -2, 0, 2, -2, 0, 2, 0, 0, -2, 0, 0, -2, 0, 0, 2, 0, 0, 2, 2, 0, -2, 2, 0};
    // Lower half: a ramp from black (left) to white (right); upper half: sRGB 10, 20, 30 everywhere.
    const std::vector<uint32_t> colors = {0xff000000u, 0xffffffffu, 0xffffffffu, 0xff000000u,
                                          0xff1e140au, 0xff1e140au, 0xff1e140au, 0xff1e140au};
    const std::vector<uint32_t> idx = {0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7};
    const std::vector<uint32_t> segments = {0, 6, 6, 6};
    GeometryDesc gd;
    gd.positions = p.data();
    gd.vertex_count = 8;
    gd.colors = colors.data();
    gd.indices = idx.data();
    gd.index_count = idx.size();
    gd.segments = segments.data();
    gd.segment_count = 2;
    const uint32_t inst = s.r.add_instance(s.r.add_geometry(gd));
    InstanceDesc d;
    d.flags = kUnlit | kVertexColors | kVertexColorsSrgb;
    s.r.set_instance(inst, d);
    s.r.set_background(0, 0, 0);
    s.draw();
    const auto mid = s.at(0, -1);
    CHECK(std::abs(mid[0] - 128) <= 3 && mid[0] == mid[1] && mid[1] == mid[2]);
    CHECK(s.shows(0, 1, 10, 20, 30, 0));
    // The instance's colour multiplies them in linear light: half of white is sRGB 188.
    d.color = {0.5f, 0.5f, 0.5f, 1};
    s.r.set_instance(inst, d);
    s.draw();
    CHECK(s.shows(1.99f, -1, 188, 188, 188, 2));
    // A segment's colour override (the selection) is linear and replaces them.
    const uint32_t states[4] = {0, 0, 0xff000080u, 0}; // segment 1: linear red 0.5 -> sRGB 188
    s.r.set_segment_states(inst, states, 2);
    s.draw();
    CHECK(s.shows(0, 1, 188, 0, 0, 2));
    // Without the flag the same colours are linear: the ramp's middle is sRGB 188 (times 0.5 now: 128 linear 0.25).
    d.color = {1, 1, 1, 1};
    d.flags = kUnlit | kVertexColors;
    s.r.set_instance(inst, d);
    s.draw();
    CHECK(s.shows(0, -1, 188, 188, 188, 3));
}

// The pick's snap points: the hit triangle's nearest corner and the nearest point on its sides, as drawn (moved by
// the instance's matrix); a point's own position for a point.
void test_pick_snap(NativeDevice &dev) {
    Stage s(dev, -2, 2, -2, 2);
    const uint32_t rect = add_rect(s.r, -1, -1, 1, 1, 0, {1, 1, 1, 1}, kUnlit);
    InstanceDesc d = s.r.instance_desc(rect);
    d.model[12] = 0.5f; // moved right by 0.5: the square spans x in [-0.5, 1.5]
    s.r.set_instance(rect, d);
    add_shape(s.r, Topology::Points, {-1.5f, 1.5f, 0.5f}, {0}, {1, 0, 0, 1}, kUnlit, 4.0f);
    s.draw();
    // Triangle (0, 1, 2) of the square: (-0.5, -1), (1.5, -1), (1.5, 1). At (1.3, 0.7): the corner (1.5, 1), and the
    // diagonal from (-0.5, -1) to (1.5, 1) passes at (1.25, 0.75), nearer than the right side at (1.5, 0.7).
    PickResult hit = s.pick(1.3f, 0.7f);
    CHECK(hit.hit && hit.instance == rect && hit.topology == 0);
    CHECK(close(hit.vertex[0], 1.5f, 1e-4f) && close(hit.vertex[1], 1, 1e-4f) && close(hit.vertex[2], 0, 1e-4f));
    CHECK(close(hit.edge[0], hit.edge[1] + 0.5f, 0.02f) && close(hit.edge[2], 0, 1e-4f));
    CHECK(close(hit.edge[0], 0.5f * (hit.world[0] + hit.world[1] + 0.5f), 0.02f));
    // Near the right side, away from the diagonal: the side.
    hit = s.pick(1.45f, -0.6f);
    CHECK(hit.hit && close(hit.edge[0], 1.5f, 1e-3f) && close(hit.edge[1], hit.world[1], 1e-3f));
    CHECK(close(hit.vertex[0], 1.5f, 1e-4f) && close(hit.vertex[1], -1, 1e-4f));
    // A point: its position.
    hit = s.pick(-1.5f, 1.5f);
    CHECK(hit.hit && hit.topology == 2);
    CHECK(close(hit.vertex[0], -1.5f, 1e-4f) && close(hit.vertex[1], 1.5f, 1e-4f) && close(hit.vertex[2], 0.5f, 1e-4f));
}

// A picked triangle is named by its place in the list the geometry was given, though it is drawn in another order: also
// one of many at the same corner, and the first of those that are the same but for the order of their corners.
void test_pick_triangle(NativeDevice &dev) {
    Stage s(dev, -2, 2, -2, 2);
    constexpr uint32_t kAround = 200;
    std::vector<float> positions{0, 0, 0};
    std::vector<uint32_t> indices;
    const auto on_circle = [](float k, float radius) {
        const float a = k * 6.2831853f / float(kAround);
        return std::array<float, 2>{radius * std::cos(a), radius * std::sin(a)};
    };
    for (uint32_t k = 0; k < kAround; ++k) {
        const auto at = on_circle(float(k), 1.8f);
        positions.insert(positions.end(), {at[0], at[1], 0});
        indices.insert(indices.end(), {0, 1 + k, 1 + (k + 1) % kAround});
    }
    for (uint32_t k = 0; k < kAround; ++k) // once more
        indices.insert(indices.end(), {1 + (k + 1) % kAround, 0, 1 + k});
    const uint32_t disc =
        add_shape(s.r, Topology::Triangles, positions, indices, {1, 1, 1, 1}, kUnlit | kDoubleSided, 1.0f);
    s.draw();
    int wrong = 0;
    for (uint32_t k = 0; k < kAround; k += 7) {
        const auto at = on_circle(float(k) + 0.5f, 1.6f);
        const PickResult hit = s.pick(at[0], at[1]);
        wrong += !(hit.hit && hit.instance == disc && hit.triangle == k);
    }
    CHECK(wrong == 0);
}

// --- Realistic visuals (effects.h) ---------------------------------------------------------------------------------

int srgb8(float linear) {
    linear = std::clamp(linear, 0.0f, 1.0f);
    const float e = linear <= 0.0031308f ? linear * 12.92f : 1.055f * std::pow(linear, 1.0f / 2.4f) - 0.055f;
    return int(std::lround(e * 255.0f));
}

// The HDR target with no tone mapping draws an opaque lit scene as the plain path does, and every tone mapping
// leaves the background as it is.
void test_hdr_target(NativeDevice &dev) {
    Stage s(dev, -2, 2, -2, 2);
    const uint32_t rect = add_rect(s.r, -1, -1, 1, 1, 0, {0.6f, 0.4f, 0.3f, 1}, 0);
    InstanceDesc d = s.r.instance_desc(rect);
    d.metalness = 0.2f;
    d.roughness = 0.5f;
    s.r.set_instance(rect, d);
    s.draw();
    const auto plain = s.at(0.3f, 0.2f);
    PostSettings p;
    p.hdr = true;
    p.tone_mapping = ToneMapping::None;
    s.r.set_post(p);
    s.draw();
    CHECK(s.shows(0.3f, 0.2f, plain[0], plain[1], plain[2], 1));
    CHECK(s.shows(1.5f, 1.5f, 10, 20, 30, 1));
    for (ToneMapping op : {ToneMapping::Neutral, ToneMapping::Aces}) {
        p.tone_mapping = op;
        p.exposure = 1.3f;
        s.r.set_post(p);
        s.draw();
        CHECK(s.shows(1.5f, 1.5f, 10, 20, 30, 1)); // the background, through the inverse of the tone mapping
        const auto lit = s.at(0.3f, 0.2f);
        CHECK(lit[0] > 0 && (lit[0] != plain[0] || lit[1] != plain[1]));
    }
    // And back: the plain path again, exactly.
    p.hdr = false;
    s.r.set_post(p);
    s.draw();
    CHECK(s.shows(0.3f, 0.2f, plain[0], plain[1], plain[2], 0));
}

// Emissive light: constant, from a ramp at the renderer's time, and per segment of a batched geometry.
void test_emissive(NativeDevice &dev) {
    Stage s(dev, -2, 2, -2, 2);
    // Two squares in one geometry, a segment each.
    const std::vector<float> pos = {-1.5f, -0.5f, 0, -0.5f, -0.5f, 0, -0.5f, 0.5f, 0, -1.5f, 0.5f, 0,
                                    0.5f,  -0.5f, 0, 1.5f,  -0.5f, 0, 1.5f,  0.5f, 0, 0.5f,  0.5f, 0};
    const std::vector<uint32_t> idx = {0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7};
    const std::vector<uint32_t> segs = {0, 6, 6, 6};
    GeometryDesc gd;
    gd.positions = pos.data();
    gd.vertex_count = 8;
    gd.indices = idx.data();
    gd.index_count = idx.size();
    gd.segments = segs.data();
    gd.segment_count = 2;
    const uint32_t inst = s.r.add_instance(s.r.add_geometry(gd));
    InstanceDesc d;
    d.color = {0, 0, 0, 1};
    d.flags = kUnlit;
    d.emissive = {0.5f, 0.25f, 0.0f};
    s.r.set_instance(inst, d);
    s.draw();
    CHECK(s.shows(-1, 0, srgb8(0.5f), srgb8(0.25f), 0));
    CHECK(s.shows(1, 0, srgb8(0.5f), srgb8(0.25f), 0));

    // A ramp on the instance, read at the renderer's time.
    EmissiveRampDesc ramp;
    ramp.hot_color = {1, 0, 0};
    ramp.hot_intensity = 1.0f;
    ramp.cool_color = {0, 0, 1};
    ramp.cool_intensity = 0.5f;
    ramp.start = 1.0;
    ramp.duration = 2.0f;
    ramp.curve = 0.5f;
    const uint32_t r0 = s.r.add_emissive_ramp();
    s.r.set_emissive_ramp(r0, ramp);
    d.emissive_ramp = r0;
    s.r.set_instance(inst, d);
    for (double t : {0.0, 1.5, 2.0, 5.0}) {
        s.r.set_time(t);
        s.draw();
        const auto want = fx::ramp_value(ramp, t);
        CHECK(s.shows(1, 0, srgb8(want[0]), srgb8(want[1]), srgb8(want[2])));
    }
    CHECK(s.r.animating() == false); // t = 5: the ramp is over
    s.r.set_time(2.0);
    CHECK(s.r.animating());

    // A ramp on the right square alone: the left one keeps the instance's.
    EmissiveRampDesc green = ramp;
    green.hot_color = {0, 1, 0};
    green.duration = 0.0f; // constant
    const uint32_t r1 = s.r.add_emissive_ramp();
    s.r.set_emissive_ramp(r1, green);
    const uint32_t right = 1;
    s.r.set_segment_emissive(inst, &right, 1, r1);
    s.draw();
    const auto want = fx::ramp_value(ramp, 2.0);
    CHECK(s.shows(-1, 0, srgb8(want[0]), srgb8(want[1]), srgb8(want[2])));
    CHECK(s.shows(1, 0, 0, 255, 0));
    // The caller's own segment states do not disturb it, and removing the ramp ends it.
    const uint32_t states[4] = {0, 0, 0, 0};
    s.r.set_segment_states(inst, states, 2);
    s.draw();
    CHECK(s.shows(1, 0, 0, 255, 0));
    s.r.remove_emissive_ramp(r1);
    s.draw();
    CHECK(s.shows(1, 0, srgb8(want[0]), srgb8(want[1]), srgb8(want[2])));
}

// Point lights: three.js' falloff, the range cutoff, flicker in time and the on/off window.
void test_point_lights(NativeDevice &dev) {
    Stage s(dev, -2, 2, -2, 2);
    const uint32_t rect = add_rect(s.r, -2, -2, 2, 2, 0, {1, 1, 1, 1}, 0);
    InstanceDesc d = s.r.instance_desc(rect);
    d.specular = false; // Lambert: diffuse = irradiance / PI exactly
    s.r.set_instance(rect, d);
    s.r.set_lighting(0, 0);
    s.draw();
    CHECK(s.shows(0, 0, 0, 0, 0, 0));
    const uint32_t l = s.r.add_point_light();
    PointLightDesc pl;
    pl.position = {0, 0, 1};
    pl.intensity = 2.0f;
    s.r.set_point_light(l, pl);
    s.draw();
    const float pi = 3.14159265f;
    // Under the light: 2 / 1^2 x cos 0 / PI; at (1, 0): 2 / 2 x cos 45deg / PI.
    CHECK(s.shows(0, 0, srgb8(2.0f / pi), srgb8(2.0f / pi), srgb8(2.0f / pi)));
    CHECK(s.shows(1, 0, srgb8(1.0f / pi * 0.70710678f), srgb8(1.0f / pi * 0.70710678f), srgb8(0.70710678f / pi)));
    pl.range = 1.2f; // (1, 0) is sqrt(2) away: beyond the cutoff
    s.r.set_point_light(l, pl);
    s.draw();
    CHECK(s.shows(1, 0, 0, 0, 0, 0));
    pl.range = 0.0f;
    pl.intensity = 0.5f;
    pl.flicker = 0.6f;
    pl.flicker_rate = 10.0f;
    pl.seed = 7;
    s.r.set_point_light(l, pl);
    CHECK(s.r.animating());
    for (double t : {0.11, 0.37, 0.93}) {
        s.r.set_time(t);
        s.draw();
        const float k = 0.5f * fx::flicker_value(7, t, 10.0f, 0.6f) / pi;
        CHECK(s.shows(0, 0, srgb8(k), srgb8(k), srgb8(k)));
    }
    pl.start = 2.0;
    s.r.set_point_light(l, pl);
    s.draw(); // t = 0.93: not on yet
    CHECK(s.shows(0, 0, 0, 0, 0, 0));
    s.r.remove_point_light(l);
    CHECK(!s.r.animating());
}

// A segment's own paint finish (Renderer::set_segment_finish): semi-gloss (low roughness) vs matte (high
// roughness), overriding just that segment's roughness, independent of any colour override. Read via
// image-based lighting (the same mechanism test_environment below pins), not a point light: a flat metal
// mirror facing a camera straight above it reflects the sky's own zenith, and the environment is
// prefiltered into roughness-selected mips (shaders.h's own comment on env_spec), so a rough finish
// blends that small bright patch into the mostly-dark sky around it, dimmer than a near-mirror finish
// that reads close to the patch itself -- with no exact-alignment singularity to make the comparison
// fragile, unlike a specular point-light highlight would be straight under the light.
void test_segment_finish(NativeDevice &dev) {
    Stage s(dev, -2, 2, -2, 2);
    s.r.set_presentation_mode(true);
    const uint32_t rect = add_rect(s.r, -2, -2, 2, 2, 0, {1, 1, 1, 1}, 0);
    InstanceDesc d = s.r.instance_desc(rect);
    d.metalness = 1.0f;
    d.roughness = 1.0f; // fully blurred: the sky's own average, mostly the dark sky around the bright patch
    s.r.set_instance(rect, d);
    s.r.set_lighting(0, 0);
    EnvironmentDesc env;
    env.enabled = true;
    s.r.set_environment(env);
    // An equirectangular sky, black but for a small bright patch at the zenith -- the direction this flat,
    // +z-facing mirror reflects into when seen from straight above.
    const uint32_t w = 32, h = 16;
    std::vector<float> sky(size_t(w) * h * 3, 0.0f);
    for (uint32_t y = 0; y < 2; ++y)
        for (uint32_t x = 0; x < w; ++x)
            for (uint32_t c = 0; c < 3; ++c)
                sky[(size_t(y) * w + x) * 3 + c] = 5.0f;
    s.r.set_environment_map(sky.data(), w, h);
    s.draw();
    const auto blurred = s.at(0, 0);

    const uint32_t seg0 = 0;
    s.r.set_segment_finish(rect, &seg0, 1, 0.02f); // near-mirror: close to the unprefiltered sky itself
    s.draw();
    const auto sharp = s.at(0, 0);
    CHECK(sharp[0] > blurred[0]); // closer to the bright patch, not the whole sky's dark average

    s.r.set_segment_finish(rect, &seg0, 1, -1.0f); // clear it: back to the instance's own (rough) material
    s.draw();
    CHECK(s.shows(0, 0, blurred[0], blurred[1], blurred[2]));
    s.r.set_segment_finish(rect, &seg0, 1, 0.02f);
    s.r.set_segment_finish(rect, &seg0, 1, std::nanf("")); // no roughness either: the same
    s.draw();
    CHECK(s.shows(0, 0, blurred[0], blurred[1], blurred[2]));

    // Fully rough is a finish like any other, not the lack of one.
    InstanceDesc smooth = s.r.instance_desc(rect);
    smooth.roughness = 0.02f;
    s.r.set_instance(rect, smooth);
    s.r.set_segment_finish(rect, &seg0, 1, 1.0f);
    s.draw();
    CHECK(s.at(0, 0)[0] < sharp[0]);

    s.r.reset_environment_map();
    env.enabled = false;
    s.r.set_environment(env);
}

// The SteelMaterial table (effects.h, Renderer::set_steel_materials / set_segment_material): a segment
// given a material index is shaded from that material's own colour and roughness, over its own vertex/
// instance colour and roughness -- clearing the index (-1) returns it to what it had before. Read directly
// off the colour channel (simplest, most direct signal for "which material won"), not IBL, unlike
// test_segment_finish's own roughness check just above.
void test_steel_material(NativeDevice &dev) {
    Stage s(dev, -2, 2, -2, 2);
    s.r.set_presentation_mode(true);
    const uint32_t rect = add_rect(s.r, -2, -2, 2, 2, 0, {0.9f, 0.1f, 0.1f, 1}, 0); // a plain, bright red instance
    s.r.set_lighting(1.5f, 0.0f);                                                   // ambient only: flat, no specular
    s.draw();
    CHECK(s.at(0, 0)[0] > s.at(0, 0)[1] + 40); // red, as authored

    std::vector<SteelMaterial> materials(1);
    materials[0].color = {0.1f, 0.6f, 0.1f}; // green
    materials[0].roughness = 0.8f;
    s.r.set_steel_materials(materials.data(), materials.size());
    const uint32_t seg0 = 0;
    s.r.set_segment_material(rect, &seg0, 1, 0);
    s.draw();
    CHECK(s.at(0, 0)[1] > s.at(0, 0)[0] + 40); // green now: the material's own colour, not the instance's

    s.r.set_segment_material(rect, &seg0, 1, -1); // clear it
    s.draw();
    CHECK(s.at(0, 0)[0] > s.at(0, 0)[1] + 40); // back to red
}

// SteelMaterial::unpainted (effects.h): an explicit flag, read instead of realistic_surface's own colour-
// based guess at "is this bare steel" -- a BRIGHT, saturated material flagged unpainted still gets the
// strong bare-steel rust cast (the colour alone would never trigger the heuristic), and a GREY, dark
// material explicitly flagged NOT unpainted does not (the colour alone would have). Both plates sit far
// from the camera and the waterline, isolating this from the close-range detail terms and the position-
// based rust the waterline/underside already give every material regardless of this flag.
void test_steel_material_unpainted_overrides_heuristic(NativeDevice &dev) {
    Stage s(dev, -4, 4, -4, 4);
    s.r.set_presentation_mode(true);
    s.perspective(10, 30, kViewNear, kViewFar);
    s.plane_z = -190.0f;
    const uint32_t bright = add_rect(s.r, -3.9f, -3.9f, -0.1f, 3.9f, -190.0f, {0.9f, 0.6f, 0.05f, 1}, 0);
    const uint32_t grey = add_rect(s.r, 0.1f, -3.9f, 3.9f, 3.9f, -190.0f, {0.3f, 0.3f, 0.28f, 1}, 0);
    for (uint32_t id : {bright, grey}) {
        InstanceDesc d = s.r.instance_desc(id);
        d.metalness = 0.0f;
        d.roughness = 0.5f;
        s.r.set_instance(id, d);
    }
    std::vector<SteelMaterial> materials(2);
    materials[0].color = {0.9f, 0.6f, 0.05f}; // same bright colour as the instance's own
    materials[0].unpainted = true;            // but flagged as bare steel anyway
    materials[1].color = {0.3f, 0.3f, 0.28f}; // the SAME near-grey, dark colour the heuristic would catch
    materials[1].unpainted = false;           // explicitly told it is not
    s.r.set_steel_materials(materials.data(), materials.size());
    const uint32_t seg0 = 0;
    s.r.set_segment_material(bright, &seg0, 1, 0);
    s.r.set_segment_material(grey, &seg0, 1, 1);

    s.r.set_lighting(0.6f, 1.0f);
    AppearanceDesc ap;
    ap.realistic = true;
    ap.jitter_strength = 0.0f;
    ap.orange_peel_strength = 0.0f;
    ap.waterline_z = -1000.0f;
    ap.weathering_strength = 1.0f;
    s.r.set_appearance(ap);
    s.draw();
    const auto bright_on = s.at(-2.0f, 0.0f);
    const auto grey_on = s.at(2.0f, 0.0f);

    // The bright material: red-over-blue widens into a clear warm cast (the SAME signal
    // test_weathering_unpainted_steel reads), even though its own colour is nothing like bare steel.
    CHECK(bright_on[0] > bright_on[2] + 10);
    // The grey material: far from the waterline/underside (position_rust_amount ~ 0 at this distance from
    // `waterline_z`) and explicitly not unpainted, so it keeps its own near-neutral colour -- not the warm
    // cast its colour alone would otherwise have earned it.
    CHECK(std::abs(int(grey_on[0]) - int(grey_on[2])) <= 4);
}

// Image-based lighting: a metal lit by nothing but the environment, and how roughness spreads its reflection.
void test_environment(NativeDevice &dev) {
    Stage s(dev, -2, 2, -2, 2);
    const uint32_t rect = add_rect(s.r, -2, -2, 2, 2, 0, {0.9f, 0.9f, 0.9f, 1}, 0);
    InstanceDesc d = s.r.instance_desc(rect);
    d.metalness = 1.0f;
    d.roughness = 0.4f;
    s.r.set_instance(rect, d);
    s.r.set_lighting(0, 0);
    s.draw();
    CHECK(s.shows(0, 0, 0, 0, 0, 0)); // a metal without diffuse, and no light to reflect
    EnvironmentDesc env;
    env.enabled = true;
    s.r.set_environment(env);
    s.draw();
    const auto lit = s.at(0, 0);
    CHECK(lit[0] > 40 && lit[1] > 40 && lit[2] > 40);
    // Half the intensity, darker; a dielectric, lit diffusely by the irradiance.
    env.intensity = 0.5f;
    s.r.set_environment(env);
    s.draw();
    CHECK(s.at(0, 0)[1] < lit[1] && s.at(0, 0)[1] > 10);
    d.metalness = 0.0f;
    d.roughness = 1.0f;
    s.r.set_instance(rect, d);
    s.draw();
    CHECK(s.at(0, 0)[1] > 40);
    // A constant environment from an image: a white furnace. A rough white dielectric lit by L = 0.5 everywhere
    // reflects close to 0.5 (diffuse + specular, energy-conserving within a few per cent).
    const std::vector<float> grey(16 * 8 * 3, 0.5f);
    s.r.set_environment_map(grey.data(), 16, 8);
    env.intensity = 1.0f;
    s.r.set_environment(env);
    d.color = {1, 1, 1, 1};
    s.r.set_instance(rect, d);
    s.draw();
    const auto furnace = s.at(0, 0);
    CHECK(std::abs(furnace[1] - srgb8(0.5f)) <= 14);
    s.r.reset_environment_map();
    env.enabled = false;
    s.r.set_environment(env);
    s.draw();
    CHECK(s.shows(0, 0, 0, 0, 0, 0));
}

// Realistic shading (effects.h AppearanceDesc): a world-space sun, per-instance jitter, and
// waterline weathering -- all pure functions of instance/world position, never of frame count or wall-clock
// time, and all a no-op with `realistic` off (today's engineering look, unchanged).
void test_appearance(NativeDevice &dev) {
    Stage s(dev, -4, 4, -4, 4);
    s.r.set_presentation_mode(true);
    // Two identical, non-overlapping lit plates (same colour, same material, facing the camera the same
    // way) at different world z: one 5 m above a z = 0 waterline, one 5 m below it. Only the weathering
    // term can tell them apart.
    const uint32_t above = add_rect(s.r, -3, -3, -1, -1, 5, {0.6f, 0.6f, 0.6f, 1}, 0);
    const uint32_t below = add_rect(s.r, 1, 1, 3, 3, -5, {0.6f, 0.6f, 0.6f, 1}, 0);
    for (uint32_t id : {above, below}) {
        InstanceDesc d = s.r.instance_desc(id);
        d.metalness = 0.0f;
        d.roughness = 0.5f;
        s.r.set_instance(id, d);
    }
    s.r.set_lighting(0.6f, 1.0f);

    // Off (the default): both plates shade identically.
    s.draw();
    const auto plain_above = s.at(-2, -2);
    const auto plain_below = s.at(2, 2);
    CHECK(plain_above == plain_below);

    // On, with weathering: the submerged plate is darker than the one in the air -- the only thing that
    // differs between them is z versus `waterline_z`.
    AppearanceDesc ap;
    ap.realistic = true;
    ap.jitter_strength = 0.0f; // isolate weathering: no per-instance jitter in this check
    ap.weathering_strength = 1.0f;
    ap.waterline_z = 0.0f;
    s.r.set_appearance(ap);
    s.draw();
    const auto weathered_above = s.at(-2, -2);
    const auto weathered_below = s.at(2, 2);
    CHECK(weathered_below[1] < weathered_above[1] - 5); // visibly darker, not just rounding noise

    // Determinism: the SAME settings redrawn give the SAME pixels -- every term above is a pure function
    // of instance/world position, never time or frame count.
    s.draw();
    CHECK(s.at(-2, -2) == weathered_above);
    CHECK(s.at(2, 2) == weathered_below);

    // Off again: back to identical shading: the realistic terms left no residue once it is off.
    AppearanceDesc off;
    s.r.set_appearance(off);
    s.draw();
    CHECK(s.at(-2, -2) == plain_above);
    CHECK(s.at(2, 2) == plain_below);

    // Per-instance jitter: two more identical plates (same colour, material and z), jitter only. Different
    // instances (so different bounding-sphere centres, the jitter seed) must not shade identically.
    const uint32_t jitter_a = add_rect(s.r, -3, 1, -1, 3, 0, {0.6f, 0.6f, 0.6f, 1}, 0);
    const uint32_t jitter_b = add_rect(s.r, 1, -3, 3, -1, 0, {0.6f, 0.6f, 0.6f, 1}, 0);
    for (uint32_t id : {jitter_a, jitter_b}) {
        InstanceDesc d = s.r.instance_desc(id);
        d.metalness = 0.0f;
        d.roughness = 0.5f;
        s.r.set_instance(id, d);
    }
    ap.weathering_strength = 0.0f; // isolate jitter
    ap.jitter_strength = 1.0f;
    s.r.set_appearance(ap);
    s.draw();
    const auto ja = s.at(-2, 2);
    const auto jb = s.at(2, -2);
    CHECK(ja != jb); // different instances, different jitter
}

// Procedural weathering detail (effects.h AppearanceDesc::weathering_strength, shaders.h's panel_seam +
// realistic_surface): a plate panel seam darkens a surface right at a 2.6 m world-space gridline and does
// not at its own cell midpoint, close to the camera -- and that difference fades away at ~200 m, so a
// distant view stays clean.
void test_weathering_detail(NativeDevice &dev) {
    Stage s(dev, -4, 4, -4, 4);
    s.r.set_presentation_mode(true);
    // Two identical flat plates at the SAME world x/y range (so the position-only streak term matches
    // between them) but very different distances from the camera (Stage's own fixed eye, effectively at
    // world z = 10): one close (z = 9, ~1 m away: full detail), one far (z = -190, ~200 m away: the
    // seam/chip/unevenness terms fully faded). Both drawn in the SAME frame at the SAME screen position is
    // fine here -- only one is ever sampled per CHECK below, and occlusion does not matter since both are
    // opaque, z-tested, and never overlapping in world Z by anywhere near each other's extent.
    const uint32_t near_plate = add_rect(s.r, -3.9f, -3.9f, 3.9f, 3.9f, 9.0f, {0.6f, 0.6f, 0.6f, 1}, 0);
    for (uint32_t id : {near_plate}) {
        InstanceDesc d = s.r.instance_desc(id);
        d.metalness = 0.0f;
        d.roughness = 0.5f;
        s.r.set_instance(id, d);
    }
    s.r.set_lighting(0.6f, 1.0f);
    AppearanceDesc ap;
    ap.realistic = true;
    ap.jitter_strength = 0.0f;
    ap.weathering_strength = 1.0f;  // Weathered
    ap.waterline_z = -1000.0f;      // far from the plate: isolate the seam/chip/unevenness terms alone
    ap.orange_peel_strength = 0.0f; // a separate fine normal perturbation (see test_orange_peel); isolated here
    s.r.set_appearance(ap);
    s.draw();
    // x = 2.6*1 = 2.6 (exactly on a seam gridline), y = 1.3 (a cell's own midpoint, farthest from any
    // seam): the gridline point must read darker than the midpoint one, close up.
    const auto near_on_seam = s.at(2.6f, 0.0f);
    const auto near_midpoint = s.at(1.3f, 0.0f);
    CHECK(near_on_seam[1] < near_midpoint[1] - 3);

    // The SAME world x/y pattern, now ~200 m from the camera: the seam/gridline difference must have
    // faded away (detail_fade -> 0), leaving the two points reading the same, not just "less different".
    // The near plate is removed first -- otherwise, being so much closer to the camera, it alone would be
    // what every pixel shows.
    s.r.remove_instance(near_plate);
    const uint32_t far_plate = add_rect(s.r, -3.9f, -3.9f, 3.9f, 3.9f, -190.0f, {0.6f, 0.6f, 0.6f, 1}, 0);
    InstanceDesc fd = s.r.instance_desc(far_plate);
    fd.metalness = 0.0f;
    fd.roughness = 0.5f;
    s.r.set_instance(far_plate, fd);
    s.draw();
    const auto far_on_seam = s.at(2.6f, 0.0f);
    const auto far_midpoint = s.at(1.3f, 0.0f);
    CHECK(std::abs(far_on_seam[1] - far_midpoint[1]) <= 2);
}

// Painted steel's "orange peel" (effects.h AppearanceDesc::orange_peel_strength, shaders.h's
// orange_peel_normal): a fine, world-position-dependent perturbation of `n_spec` ALONE (fs_main) -- it
// must leave a pure Lambert (diffuse-only) surface completely untouched, and only ever show up as a
// difference where the SPECULAR term is itself sensitive to a small normal tilt: a low-roughness surface
// near its own mirror direction (the sun close to straight overhead of this flat, +z-facing plate, read
// through the Stage's own orthographic camera, where fs_main's `v` and `l` both come out equal to the sun
// direction -- so a base normal already close to it sits deep in the GGX lobe's own sharp peak, where even
// a barely-there tilt is highly visible). Four points a few noise periods apart (the noise repeats every
// ~1/40 m) are summed so no single sample can land on a lucky zero-crossing and make the test flaky.
// Isolated from every other weathering term (weathering/jitter both 0, shadows off).
void test_orange_peel(NativeDevice &dev) {
    Stage s(dev, -4, 4, -4, 4);
    s.r.set_presentation_mode(true);
    const std::array<std::array<float, 2>, 4> samples{{{-1.2f, -0.9f}, {-0.3f, 1.1f}, {0.6f, -0.4f}, {1.5f, 0.7f}}};
    auto sum_abs_diff = [](const std::array<std::array<int, 4>, 4> &a, const std::array<std::array<int, 4>, 4> &b) {
        int total = 0;
        for (size_t i = 0; i < a.size(); ++i)
            for (int c = 0; c < 3; ++c)
                total += std::abs(a[i][c] - b[i][c]);
        return total;
    };
    auto sample_all = [&](Stage &st) {
        std::array<std::array<int, 4>, 4> out{};
        for (size_t i = 0; i < samples.size(); ++i)
            out[i] = st.at(samples[i][0], samples[i][1]);
        return out;
    };

    s.r.set_lighting(0.05f, 3.0f); // almost no ambient floor: the direct sun term must carry it
    AppearanceDesc ap;
    ap.realistic = true;
    ap.jitter_strength = 0.0f;
    ap.weathering_strength = 0.0f;
    ap.shadows = false;
    ap.sun_elevation = 1.5f; // close to straight overhead: the Stage's own ortho v and l land near this
                             // flat plate's own normal, deep in a low-roughness GGX lobe's peak (see above)

    // A pure Lambert plate (no specular lobe at all): orange peel reads `n_spec`, nothing else, so this
    // must show NO difference whatsoever, however strong.
    const uint32_t lambert_plate = add_rect(s.r, -3.9f, -3.9f, 3.9f, 3.9f, 9.0f, {0.5f, 0.5f, 0.5f, 1}, 0);
    InstanceDesc ld = s.r.instance_desc(lambert_plate);
    ld.metalness = 0.0f;
    ld.roughness = 0.5f;
    ld.specular = false;
    s.r.set_instance(lambert_plate, ld);
    ap.orange_peel_strength = 0.0f;
    s.r.set_appearance(ap);
    s.draw();
    const auto lambert_off = sample_all(s);
    ap.orange_peel_strength = 1.0f;
    s.r.set_appearance(ap);
    s.draw();
    const auto lambert_on = sample_all(s);
    CHECK(sum_abs_diff(lambert_on, lambert_off) == 0); // a diffuse-only surface never sees it, at any strength
    s.r.remove_instance(lambert_plate);

    // A smooth (low-roughness) specular plate, same position: now it must show a real difference close up.
    const uint32_t near_plate = add_rect(s.r, -3.9f, -3.9f, 3.9f, 3.9f, 9.0f, {0.5f, 0.5f, 0.5f, 1}, 0);
    InstanceDesc nd = s.r.instance_desc(near_plate);
    nd.metalness = 0.0f;
    nd.roughness = 0.12f;
    s.r.set_instance(near_plate, nd);
    ap.orange_peel_strength = 0.0f;
    s.r.set_appearance(ap);
    s.draw();
    const auto near_off = sample_all(s);
    ap.orange_peel_strength = 1.0f;
    s.r.set_appearance(ap);
    s.draw();
    const auto near_on = sample_all(s);
    CHECK(sum_abs_diff(near_on, near_off) > 10); // a real, visible difference close up, not rounding noise

    // The SAME points, ~200 m out: orange peel's own LOD fade (detail_fade_at, shared with the seam/chip
    // terms test_weathering_detail already pins) must have faded it to nothing.
    s.r.remove_instance(near_plate);
    const uint32_t far_plate = add_rect(s.r, -3.9f, -3.9f, 3.9f, 3.9f, -190.0f, {0.5f, 0.5f, 0.5f, 1}, 0);
    InstanceDesc fd = s.r.instance_desc(far_plate);
    fd.metalness = 0.0f;
    fd.roughness = 0.12f;
    s.r.set_instance(far_plate, fd);
    s.draw();
    const auto far_on = sample_all(s);
    ap.orange_peel_strength = 0.0f;
    s.r.set_appearance(ap);
    s.draw();
    const auto far_off = sample_all(s);
    CHECK(sum_abs_diff(far_on, far_off) <= 2);
}

// Unpainted/bare steel (presentation_shaders.h's realistic_surface, its `bare_steel_like` term): a base colour close
// to grey AND dark, a mill-scale tone, reads a clear rust cast even with no waterline or underside nearby at all (the
// plates here are ~200 m from the camera too, isolating this from the close-range seam/chip/unevenness terms). An
// ordinary bright, saturated paint at the same height is not mistaken for it. The steel colour below is linear, as
// every colour without kVertexColorsSrgb is: sRGB #767a78 is (0.181, 0.195, 0.188) there, not the (0.463, 0.478,
// 0.471) its hex digits read as, which would be far too light for the term.
//
// What the paint does show is the streaks: `weather` is at most 0.15 here and darkens the colour by half of itself. How
// much of that a point gets hangs on the plate's own phase, a hash of where the plate is, so the test must hold for
// every value of it: the paint may darken by anything between nothing and that bound, all channels alike. A change of
// hue is what the rust would bring. The plates stand at several places, for as many phases.
void test_weathering_unpainted_steel(NativeDevice &dev) {
    constexpr float kStreak = 0.15f, kDarkening = 0.5f; // realistic_surface: streak * 0.15, 1 - weather * 0.5
    constexpr float kDarkest = 1.0f - kStreak * kDarkening;
    auto linear = [](int v) {
        const float c = float(v) / 255.0f;
        return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
    };
    auto srgb = [](float c) {
        return 255.0f * (c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
    };
    Stage s(dev, -4, 4, -4, 4);
    s.r.set_presentation_mode(true);
    s.r.set_lighting(0.6f, 1.0f);
    AppearanceDesc ap;
    ap.realistic = true;
    ap.jitter_strength = 0.0f;
    ap.orange_peel_strength = 0.0f; // a separate fine normal perturbation (see test_orange_peel); isolated here
    ap.waterline_z = -1000.0f;
    int least = 255, most = 0; // how much darker the paint's red got, over the places
    for (const float z : {-190.0f, -190.5f, -191.0f, -192.25f, -195.0f, -200.0f, -203.7f, -210.0f}) {
        // A real (not clipped-away) ~200 m view: the default orthographic Stage's own far plane (100) would
        // clip geometry this far out, so this test uses a perspective one instead, wide enough that
        // kViewFar (50 km) leaves it comfortably visible.
        s.perspective(10, 30, kViewNear, kViewFar);
        s.plane_z = z;
        const uint32_t steel = add_rect(s.r, -3.9f, -3.9f, -0.1f, 3.9f, z, {0.1812f, 0.1946f, 0.1878f, 1}, 0);
        const uint32_t paint = add_rect(s.r, 0.1f, -3.9f, 3.9f, 3.9f, z, {0.95f, 0.75f, 0.05f, 1}, 0);
        for (uint32_t id : {steel, paint}) {
            InstanceDesc d = s.r.instance_desc(id);
            d.metalness = 0.0f;
            d.roughness = 0.5f;
            s.r.set_instance(id, d);
        }
        ap.weathering_strength = 0.0f;
        s.r.set_appearance(ap);
        s.draw();
        const auto steel_off = s.at(-2.0f, 0.0f);
        const auto paint_off = s.at(2.0f, 0.0f);

        ap.weathering_strength = 1.0f;
        s.r.set_appearance(ap);
        s.draw();
        const auto steel_on = s.at(-2.0f, 0.0f);
        const auto paint_on = s.at(2.0f, 0.0f);
        s.r.remove_instance(steel);
        s.r.remove_instance(paint);

        // Rust (0.35, 0.19, 0.09) is a touch darker than this near-grey steel in red, clearly darker in green
        // and darkest of all in blue -- so mixing toward it widens red-over-blue into a clear warm cast, even
        // though every channel itself drops a little (this is a stain, not a brightening).
        CHECK(steel_on[0] - steel_on[2] > steel_off[0] - steel_off[2] + 15);
        CHECK(steel_on[0] > steel_on[2] + 10); // red over blue: a warm cast, not just a darkening

        // The paint: darker by no more than the streaks can make it, and never lighter. One level for the rounding
        // to 8 bits of each of the two colours, one for the highlight, which the streaks make a little rougher.
        for (int k = 0; k < 3; ++k) {
            CHECK(float(paint_on[k]) >= srgb(linear(paint_off[k]) * kDarkest) - 3.0f);
            CHECK(paint_on[k] <= paint_off[k] + 2);
        }
        // Its hue: what red became, green and blue became too.
        const float kept = linear(paint_on[0]) / linear(paint_off[0]);
        CHECK(std::abs(float(paint_on[1]) - srgb(linear(paint_off[1]) * kept)) <= 2.0f);
        CHECK(std::abs(float(paint_on[2]) - srgb(linear(paint_off[2]) * kept)) <= 2.0f);
        least = std::min(least, paint_off[0] - paint_on[0]);
        most = std::max(most, paint_off[0] - paint_on[0]);
    }
    CHECK(most > least); // the places do have phases of their own
}

// The pattern on a surface hangs on where it is, not on how its position was rounded: plates at whole-metre heights,
// near enough to show patches, grain, chips and seams, look the same when they are one float step higher or lower. (A
// height like that is where a cell border would be, were the cells not moved off it.)
void test_weathering_ignores_rounding(NativeDevice &dev) {
    Stage s(dev, -4, 4, -4, 4);
    s.r.set_presentation_mode(true);
    s.r.set_lighting(0.6f, 1.0f);
    AppearanceDesc ap;
    ap.realistic = true;
    ap.jitter_strength = 1.0f;
    ap.weathering_strength = 1.0f;
    ap.orange_peel_strength = 0.0f;
    ap.shadows = false;
    ap.waterline_z = -1000.0f;
    s.r.set_appearance(ap);
    for (const float z : {7.0f, 2.0f, -3.0f}) {
        std::vector<uint8_t> images[3];
        for (int step : {0, 1, 2}) {
            const float at = step == 0 ? z : std::nextafter(z, step == 1 ? 1e6f : -1e6f);
            const uint32_t steel = add_rect(s.r, -3.9f, -3.9f, -0.1f, 3.9f, at, {0.1812f, 0.1946f, 0.1878f, 1}, 0);
            const uint32_t paint = add_rect(s.r, 0.1f, -3.9f, 3.9f, 3.9f, at, {0.95f, 0.75f, 0.05f, 1}, 0);
            s.draw();
            images[step] = s.image;
            s.r.remove_instance(steel);
            s.r.remove_instance(paint);
        }
        for (int step : {1, 2}) {
            size_t other = 0; // pixels that look different: one on a cell's edge within the plate may go either way
            for (size_t p = 0; p < images[0].size(); p += 4) {
                int apart = 0;
                for (size_t k = 0; k < 3; ++k)
                    apart = std::max(apart, std::abs(int(images[0][p + k]) - int(images[step][p + k])));
                other += apart > 2;
            }
            CHECK(other < size_t(Stage::kSize) * Stage::kSize / 200);
        }
    }
    // Plates a fraction of a metre apart, in the same cell of any coarser grid, still have looks of their own.
    std::vector<int> reds;
    ap.weathering_strength = 0.0f;
    s.r.set_appearance(ap);
    for (int k = 0; k < 12; ++k) {
        const float x = 0.05f * float(k);
        const uint32_t id = add_rect(s.r, x - 2, -2, x + 2, 2, 1.0f, {0.5f, 0.5f, 0.5f, 1}, 0);
        s.draw();
        reds.push_back(s.at(0, 0)[0]);
        s.r.remove_instance(id);
    }
    std::sort(reds.begin(), reds.end());
    CHECK(std::unique(reds.begin(), reds.end()) - reds.begin() >= 5);
}

// Sun shadows (effects.h AppearanceDesc::shadows / renderer.cpp's cascaded shadow maps): a raised plate
// casts a visible shadow onto a lower one, lands exactly where the renderer's own sun direction
// (fx::ocean_sun_direction, the same one shadow_factor() lights from) says it must; off in engineering
// mode (realistic off leaves no shadow, whatever AppearanceDesc::shadows itself says); an empty scene does
// not crash.
void test_shadows(NativeDevice &dev) {
    Stage s(dev, -10, 10, -10, 10);
    s.r.set_presentation_mode(true);
    // A large flat lit receiver at z = 0, covering both the shadow's own landing point (the world origin,
    // by construction below) and a reference point well clear of it.
    const uint32_t receiver = add_rect(s.r, -9, -9, 9, 9, 0, {0.6f, 0.6f, 0.6f, 1}, 0);
    InstanceDesc rd = s.r.instance_desc(receiver);
    rd.metalness = 0.0f;
    rd.roughness = 1.0f;
    s.r.set_instance(receiver, rd);

    // The caster's own horizontal offset so its shadow (a ray from the sun through the caster, hitting
    // z = 0) lands exactly at the world origin: solving caster_xy + t * (-sun.xy) = 0 at t = h / sun.z
    // (the light travels along -sun; it reaches z = 0 after t = h / sun.z since -sun.z * t = -h) gives
    // caster_xy = h * sun.xy / sun.z.
    const auto sun = fx::ocean_sun_direction();
    const float h = 5.0f;
    const float caster_x = h * sun[0] / sun[2];
    const float caster_y = h * sun[1] / sun[2];
    const uint32_t caster =
        add_rect(s.r, caster_x - 1, caster_y - 1, caster_x + 1, caster_y + 1, h, {0.6f, 0.6f, 0.6f, 1}, 0);
    InstanceDesc cd = s.r.instance_desc(caster);
    cd.metalness = 0.0f;
    cd.roughness = 1.0f;
    s.r.set_instance(caster, cd);
    s.r.set_lighting(0.3f, 1.2f);

    AppearanceDesc ap;
    ap.realistic = true;
    ap.jitter_strength = 0.0f; // isolate the shadow term alone
    ap.weathering_strength = 0.0f;
    ap.shadows = true;
    s.r.set_appearance(ap);
    s.draw();
    const auto shadowed = s.at(0, 0); // the shadow's own landing point
    const auto lit = s.at(6, -6);     // well clear of the caster and its shadow: normally lit
    CHECK(lit[1] > shadowed[1] + 10); // visibly darker in the shadow, not rounding noise

    // Off in engineering mode: both points are flat, equally-angled plates under the SAME camera headlight
    // (no sun, no shadow query at all) once realistic is off, whatever AppearanceDesc::shadows still says.
    AppearanceDesc off;
    off.shadows = true; // deliberately left on: realistic alone must be what turns the whole term off
    s.r.set_appearance(off);
    s.draw();
    CHECK(s.at(0, 0) == s.at(6, -6));
}

// An empty scene (no instances at all) with realistic shading and shadows on must not crash: tri_inst_count
// == 0 is exactly the case encode_shadow_pass's own "nothing to cast" gate exists for.
void test_shadows_empty_scene(NativeDevice &dev) {
    Stage s(dev, -5, 5, -5, 5);
    s.r.set_presentation_mode(true);
    AppearanceDesc ap;
    ap.realistic = true;
    ap.shadows = true;
    s.r.set_appearance(ap);
    s.draw();
    CHECK(true);
}

// Adding instances grows the instance buffer, a new one, while the shadow pass's own buffers may still be large
// enough: the shadow follows what is moved afterwards, as in a renderer that had the scene from the start.
void test_shadows_after_the_instance_buffer_grows(NativeDevice &dev) {
    AppearanceDesc ap;
    ap.realistic = true;
    ap.jitter_strength = 0.0f;
    ap.weathering_strength = 0.0f;
    const auto sun = fx::ocean_sun_direction();
    const float h = 5.0f, over_x = h * sun[0] / sun[2], over_y = h * sun[1] / sun[2]; // its shadow falls on (0, 0)
    auto place = [](Renderer &r, uint32_t instance, float x, float y) {
        InstanceDesc d;
        d.color = {0.6f, 0.6f, 0.6f, 1};
        d.metalness = 0.0f;
        d.roughness = 1.0f;
        d.model[12] = x;
        d.model[13] = y;
        r.set_instance(instance, d);
    };
    // Instances of one geometry, one cluster each: only the instance buffer needs to grow for them.
    auto start = [&](Stage &s) {
        s.r.set_lighting(0.3f, 1.2f);
        s.r.set_appearance(ap);
        place(s.r, add_rect(s.r, -9, -9, 9, 9, 0, {1, 1, 1, 1}, 0), 0, 0);
        GeometryDesc g;
        const float corners[] = {-1, -1, h, 1, -1, h, 1, 1, h, -1, 1, h};
        const uint32_t indices[] = {0, 1, 2, 0, 2, 3};
        g.positions = corners;
        g.vertex_count = 4;
        g.indices = indices;
        g.index_count = 6;
        const uint32_t geometry = s.r.add_geometry(g);
        const uint32_t caster = s.r.add_instance(geometry);
        return std::array<uint32_t, 2>{geometry, caster};
    };
    auto add_more = [&](Stage &s, uint32_t geometry) {
        for (int i = 0; i < 8; ++i)
            place(s.r, s.r.add_instance(geometry), -8.0f + 2.2f * float(i), -8.0f);
    };
    Stage grown(dev, -10, 10, -10, 10), fresh(dev, -10, 10, -10, 10);
    grown.r.set_presentation_mode(true);
    fresh.r.set_presentation_mode(true);
    const auto a = start(grown);
    place(grown.r, a[1], 6, 6);
    grown.draw();
    add_more(grown, a[0]);
    place(grown.r, a[1], over_x, over_y);
    grown.draw();

    const auto b = start(fresh);
    add_more(fresh, b[0]);
    place(fresh.r, b[1], over_x, over_y);
    fresh.draw();
    CHECK(fresh.at(0, 0)[1] + 10 < fresh.at(5, -3)[1]); // the shadow is there to be compared
    CHECK(grown.image == fresh.image);
}

// Only opaque parts cast a sun shadow: a see-through one and one drawn on top of everything (a gizmo, a marker)
// leave the plate under them lit.
void test_shadow_casters_are_opaque(NativeDevice &dev) {
    const auto sun = fx::ocean_sun_direction();
    const float h = 5.0f, x = h * sun[0] / sun[2], y = h * sun[1] / sun[2]; // its shadow falls on (0, 0)
    for (const uint32_t flags : {0u, uint32_t(kTransparent), uint32_t(kOnTop), uint32_t(kHidden)}) {
        Stage s(dev, -10, 10, -10, 10);
        s.r.set_presentation_mode(true);
        s.r.set_lighting(0.3f, 1.2f);
        AppearanceDesc ap;
        ap.realistic = true;
        ap.jitter_strength = 0.0f;
        ap.weathering_strength = 0.0f;
        s.r.set_appearance(ap);
        add_rect(s.r, -9, -9, 9, 9, 0, {0.6f, 0.6f, 0.6f, 1}, 0);
        add_rect(s.r, x - 1, y - 1, x + 1, y + 1, h, {0.6f, 0.6f, 0.6f, flags == kTransparent ? 0.5f : 1.0f}, flags);
        s.draw();
        const auto under = s.at(0, 0), lit = s.at(6, -6);
        if (flags == 0)
            CHECK(under[1] + 10 < lit[1]);
        else
            CHECK(under == lit);
    }
}

// A highlighted segment (a colour override with kSegmentMatte) looks the same whether or not it has a steel
// material and a finish: its colour, roughness, orange peel and weathering are the highlight's. An override
// without kSegmentMatte stays under the material, and the material is back when the highlight goes.
void test_highlight_wins_over_steel_material(NativeDevice &dev) {
    Stage s(dev, -2, 2, -2, 2);
    s.r.set_presentation_mode(true);
    const uint32_t rect = add_rect(s.r, -2, -2, 2, 2, 0, {0.9f, 0.1f, 0.1f, 1}, 0);
    InstanceDesc d = s.r.instance_desc(rect);
    d.metalness = 0.6f;
    s.r.set_instance(rect, d);
    AppearanceDesc ap;
    ap.realistic = true;
    ap.jitter_strength = 0.0f;
    ap.weathering_strength = 0.6f;
    ap.orange_peel_strength = 1.0f;
    ap.sun_elevation = 1.5f; // near the mirror direction, where the roughness shows
    s.r.set_appearance(ap);
    SteelMaterial green;
    green.color = {0.1f, 0.6f, 0.1f};
    green.roughness = 0.1f;
    green.orange_peel = 2.0f;
    green.unpainted = true;
    s.r.set_steel_materials(&green, 1);
    const uint32_t seg = 0;
    const uint32_t blue = 0xffff2010u; // RGBA8, red in the low byte
    const uint32_t plain[] = {0, 0}, highlight[] = {blue, kSegmentMatte}, tinted[] = {blue, 0};
    auto look = [&](const uint32_t *state, bool material, bool finish) {
        s.r.set_segment_states(rect, state, 1);
        s.r.set_segment_material(rect, &seg, 1, material ? 0 : -1);
        s.r.set_segment_finish(rect, &seg, 1, finish ? 0.05f : -1.0f);
        s.draw();
        return s.image;
    };
    const auto highlighted = look(highlight, false, false), steel = look(plain, true, false);
    CHECK(highlighted != steel);
    CHECK(look(highlight, true, false) == highlighted);
    CHECK(look(highlight, false, true) == highlighted);
    CHECK(look(highlight, true, true) == highlighted);
    CHECK(look(tinted, true, false) == steel);
    CHECK(look(plain, true, false) == steel);
}

// A segment whose material index is past the end of the table is drawn as if it had none; the index counts once
// the table reaches it, and no longer when the table shrinks again.
void test_steel_material_index_past_the_table(NativeDevice &dev) {
    Stage s(dev, -2, 2, -2, 2);
    s.r.set_presentation_mode(true);
    const uint32_t rect = add_rect(s.r, -2, -2, 2, 2, 0, {0.9f, 0.1f, 0.1f, 1}, 0);
    s.r.set_lighting(1.5f, 0.0f);
    s.draw();
    const auto none = s.image;
    std::vector<SteelMaterial> materials(6);
    for (SteelMaterial &m : materials)
        m.color = {0.1f, 0.6f, 0.1f};
    const uint32_t seg = 0;
    auto with_table = [&](size_t count) {
        s.r.set_steel_materials(materials.data(), count);
        s.draw();
        return s.image;
    };
    s.r.set_segment_material(rect, &seg, 1, 5);
    s.draw();
    CHECK(s.image == none); // no table at all yet
    CHECK(with_table(1) == none);
    CHECK(with_table(5) == none);
    CHECK(with_table(6) != none);
    CHECK(s.at(0, 0)[1] > s.at(0, 0)[0] + 40); // the material's green
    CHECK(with_table(2) == none);
    CHECK(with_table(6) != none);
    CHECK(with_table(0) == none);
}

// What a section plane cuts away casts no sun shadow, what is left does, and a part the planes do not apply to
// (no kClipped) casts all of its own.
void test_cut_parts_cast_no_shadow(NativeDevice &dev) {
    const auto sun = fx::ocean_sun_direction();
    const float h = 5.0f, x = h * sun[0] / sun[2], y = h * sun[1] / sun[2];
    Stage s(dev, -10, 10, -10, 10);
    s.r.set_presentation_mode(true);
    s.r.set_lighting(0.3f, 1.2f);
    AppearanceDesc ap;
    ap.realistic = true;
    ap.jitter_strength = 0.0f;
    ap.weathering_strength = 0.0f;
    s.r.set_appearance(ap);
    add_rect(s.r, -9, -9, 9, 9, 0, {0.6f, 0.6f, 0.6f, 1}, 0);
    // Over the plate's x in [-2, 2] as the sun sees it.
    const uint32_t caster = add_rect(s.r, x - 2, y - 1, x + 2, y + 1, h, {0.6f, 0.6f, 0.6f, 1}, kClipped);
    auto shaded = [&](float px) { return s.at(px, 0)[1] + 10 < s.at(6, -6)[1]; };
    s.draw();
    CHECK(shaded(-1) && shaded(1));
    const float half[4] = {-1, 0, 0, x}; // keeps what is at x < the caster's middle
    s.r.set_clip_planes(half, 1);
    s.draw();
    CHECK(shaded(-1) && !shaded(1));
    const float all[4] = {0, 0, -1, 2}; // keeps what is under z = 2
    s.r.set_clip_planes(all, 1);
    s.draw();
    CHECK(!shaded(-1) && !shaded(1));
    InstanceDesc d = s.r.instance_desc(caster);
    d.flags = 0;
    s.r.set_instance(caster, d);
    s.draw();
    CHECK(shaded(-1) && shaded(1));
}

// Lighting presets (effects.h AppearanceDesc::sun_elevation/sun_azimuth/sun_color/overcast): overcast
// softens the shadow term (shaders.h's shadow_factor halves it), and the sun's own tint only colours the
// direct (sun-lit) term, not a surface lit by ambient alone.
void test_lighting_presets(NativeDevice &dev) {
    Stage s(dev, -10, 10, -10, 10);
    s.r.set_presentation_mode(true);
    const uint32_t receiver = add_rect(s.r, -9, -9, 9, 9, 0, {0.6f, 0.6f, 0.6f, 1}, 0);
    InstanceDesc rd = s.r.instance_desc(receiver);
    rd.metalness = 0.0f;
    rd.roughness = 1.0f;
    s.r.set_instance(receiver, rd);
    const auto sun = fx::ocean_sun_direction();
    const float h = 5.0f;
    const float caster_x = h * sun[0] / sun[2];
    const float caster_y = h * sun[1] / sun[2];
    const uint32_t caster =
        add_rect(s.r, caster_x - 1, caster_y - 1, caster_x + 1, caster_y + 1, h, {0.6f, 0.6f, 0.6f, 1}, 0);
    InstanceDesc cd = s.r.instance_desc(caster);
    cd.metalness = 0.0f;
    cd.roughness = 1.0f;
    s.r.set_instance(caster, cd);
    s.r.set_lighting(0.3f, 1.2f);

    AppearanceDesc clear_sky;
    clear_sky.realistic = true;
    clear_sky.jitter_strength = 0.0f;
    clear_sky.weathering_strength = 0.0f;
    clear_sky.shadows = true;
    clear_sky.overcast = false;
    s.r.set_appearance(clear_sky);
    s.draw();
    const auto shadowed_clear = s.at(0, 0);

    AppearanceDesc overcast = clear_sky;
    overcast.overcast = true;
    s.r.set_appearance(overcast);
    s.draw();
    const auto shadowed_overcast = s.at(0, 0);
    // A weak, soft shadow: still visibly darker than fully lit (not removed outright), but less dark than
    // the clear-sky shadow at the exact same spot.
    const auto lit_overcast = s.at(6, -6);
    CHECK(shadowed_overcast[1] > shadowed_clear[1]);
    CHECK(lit_overcast[1] > shadowed_overcast[1] + 5);

    AppearanceDesc warm = clear_sky;
    warm.sun_color = {1.0f, 0.7f, 0.45f}; // Evening's own warm tint
    s.r.set_appearance(warm);
    s.draw();
    const auto lit_warm = s.at(6, -6);
    s.r.set_appearance(clear_sky); // re-drawn fresh (un-tinted) for a fair same-point ratio comparison
    s.draw();
    const auto lit_neutral = s.at(6, -6);
    // Warmer: red grows relative to blue at the SAME lit point, un-tinted sky stays roughly neutral.
    const float warm_ratio = float(lit_warm[0]) / float(std::max(lit_warm[2], 1));
    const float neutral_ratio = float(lit_neutral[0]) / float(std::max(lit_neutral[2], 1));
    CHECK(warm_ratio > neutral_ratio + 0.05f);
}

// Bloom: a small bright square glows onto the background around it, only with bloom on.
void test_bloom(NativeDevice &dev) {
    Stage s(dev, -2, 2, -2, 2);
    const uint32_t rect = add_rect(s.r, -0.1f, -0.1f, 0.1f, 0.1f, 0, {0, 0, 0, 1}, kUnlit);
    InstanceDesc d = s.r.instance_desc(rect);
    d.emissive = {20, 15, 10};
    s.r.set_instance(rect, d);
    PostSettings p;
    p.hdr = true;
    s.r.set_post(p);
    s.draw();
    CHECK(s.shows(0.4f, 0, 10, 20, 30, 1));
    p.bloom = true;
    p.bloom_strength = 1.0f;
    s.r.set_post(p);
    s.draw();
    const auto glow = s.at(0.4f, 0);
    CHECK(glow[0] > 10 + 10);
    CHECK(s.at(1.8f, 1.8f)[0] < glow[0]); // fading with distance
}

// Effects carried in a GLB's scene extras ("ada_effects"): an emissive ramp on one object of a batched mesh, a point
// light placed with the model's offset; removed again with the model.
void test_glb_effects(NativeDevice &dev) {
    GlbBuilder b;
    const int pos = b.floats({-1, -1, 0, 0, -1, 0, 0, 1, 0, -1, 1, 0, 0, -1, 0, 1, -1, 0, 1, 1, 0, 0, 1, 0}, "VEC3", 3);
    const int idx = b.indices({0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7});
    const Bytes glb = b.finish(
        R"("scene":0,"scenes":[{"nodes":[0],"extras":{"id_hierarchy":{"a":["a","*"],"b":["b","*"]},
            "draw_ranges_n":{"a":[0,6],"b":[6,6]},
            "ada_effects":{"version":1,
              "emissive":[{"targets":["b","nope"],"hotColor":[0,1,0],"hotIntensity":1,"duration":0}],
              "lights":[{"position":[-0.5,0,1],"intensity":2,"color":[1,1,1]}],
              "post":{"hdr":true,"toneMapping":"none"}}}}],
            "nodes":[{"name":"n","mesh":0}],
            "materials":[{"pbrMetallicRoughness":{"baseColorFactor":[1,1,1,1],"metallicFactor":0}}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":)" +
        std::to_string(pos) + R"(},"indices":)" + std::to_string(idx) + R"(,"material":0}]}])");
    Stage s(dev, -2, 3, -2, 2);
    s.r.set_lighting(0, 0);
    GlbOptions options;
    options.offset = {1, 0, 0}; // the model, and its light, one to the right
    const GlbLoadResult res = load_glb_bytes(s.r, glb, options);
    const EffectHandles h = apply_glb_effects(s.r, res, options, false);
    CHECK(h.lights.size() == 1 && h.ramps.size() == 1 && h.emitters.empty());
    CHECK(h.unresolved.size() == 1 && h.unresolved[0] == "nope");
    CHECK(h.has_post && h.post.hdr && h.post.tone_mapping == ToneMapping::None);
    CHECK(!s.r.post().hdr); // the look is the host's to apply
    s.draw();
    const auto glow = s.at(1.5f, 0); // object "b", moved by the offset: lit a little, and glowing green
    CHECK(glow[1] == 255 && glow[0] < 200);
    const auto lit = s.at(0.5f, 0); // object "a", under the light (at x = 0.5 with the offset)
    CHECK(lit[0] > 30 && lit[1] == lit[0]);
    remove_effects(s.r, h);
    s.draw();
    CHECK(s.shows(1.5f, 0, 0, 0, 0, 0));
    CHECK(s.shows(0.5f, 0, 0, 0, 0, 0));
    // The same keys one at a time, as the browser and Python bindings take them.
    const PointLightDesc l = point_light_from_json(R"({"position":[1,2,3],"flicker":0.5,"seed":4,"end":9})");
    CHECK(l.position[2] == 3 && l.flicker == 0.5f && l.seed == 4 && l.end == 9.0);
    const EmitterDesc e = emitter_from_json(R"({"preset":"smoke","rate":3})");
    CHECK(e.blend == ParticleBlend::Alpha && e.rate == 3.0f);
    CHECK(!post_from_json("{}").hdr);
    CHECK(post_from_json(R"({"hdr":true,"toneMapping":"neutral"})").tone_mapping == ToneMapping::Neutral);
    // shadows/highQualityShadows: on by default (AppearanceDesc's own default), explicitly overridable.
    CHECK(appearance_from_json(R"({"realistic":true})").shadows);
    CHECK(!appearance_from_json(R"({"realistic":true,"shadows":false})").shadows);
    CHECK(appearance_from_json(R"({"realistic":true,"highQualityShadows":true})").high_quality_shadows);
    bool threw = false;
    try {
        emitter_from_json(R"({"blend":"sideways"})");
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    CHECK(threw);
}

// Particles: a stateless emitter is a function of the time alone.
void test_particles(NativeDevice &dev) {
    Stage s(dev, -2, 2, -2, 2);
    PostSettings p;
    p.hdr = true;
    s.r.set_post(p);
    EmitterDesc e;
    e.origin = {-1, 0, 0};
    e.direction = {1, 0, 0};
    e.spread = 0.3f;
    e.speed = 2.0f;
    e.gravity = {0, 0, 0};
    e.rate = 200.0f;
    e.lifetime = 0.8f;
    e.size_start = e.size_end = 0.05f;
    e.start = 1.0;
    e.end = 3.0;
    e.seed = 3;
    const uint32_t em = s.r.add_emitter();
    s.r.set_emitter(em, e);
    auto lit_pixels = [&] {
        int n = 0;
        for (size_t i = 0; i < s.image.size(); i += 4)
            n += (s.image[i] > 60) ? 1 : 0;
        return n;
    };
    s.r.set_time(0.5);
    s.draw();
    CHECK(lit_pixels() == 0);
    CHECK(!s.r.animating());
    s.r.set_time(1.6);
    CHECK(s.r.animating());
    s.draw();
    const auto first = s.image;
    CHECK(lit_pixels() > 100);
    int behind = 0; // nothing flies backwards: no particle left of x = -1.2 (pixel column 51)
    for (size_t y = 0; y < Stage::kSize; ++y)
        for (size_t x = 0; x < 51; ++x)
            behind += s.image[(y * Stage::kSize + x) * 4] > 60 ? 1 : 0;
    CHECK(behind == 0);
    s.draw();
    CHECK(s.image == first); // the same time draws the same particles
    s.r.set_time(1.65);
    s.draw();
    CHECK(s.image != first);
    s.r.set_time(10.0); // long after `end`: all dead
    s.draw();
    CHECK(lit_pixels() == 0);
    // Smoke (alpha-blended) draws too, and in the plain (non-HDR) path.
    p.hdr = false;
    s.r.set_post(p);
    EmitterDesc smoke = smoke_emitter({0, 0, 0});
    smoke.color_start = smoke.color_end = {1, 1, 1};
    smoke.alpha_start = 1.0f;
    smoke.start = 0.0;
    const uint32_t sm = s.r.add_emitter();
    s.r.set_emitter(sm, smoke);
    s.r.set_time(3.0);
    s.draw();
    CHECK(lit_pixels() > 0);
    s.r.remove_emitter(sm);
    s.r.remove_emitter(em);
    s.draw();
    CHECK(lit_pixels() == 0);
}

// Switching between targets that were drawn to before makes no pipeline for the particles, and draws the same picture.
void test_particle_pipelines_are_kept(NativeDevice &dev) {
    Stage s(dev, -2, 2, -2, 2);
    EmitterDesc sparks;
    sparks.direction = {1, 0, 0};
    sparks.gravity = {0, 0, 0};
    sparks.rate = 200.0f;
    sparks.lifetime = 0.8f;
    sparks.size_start = sparks.size_end = 0.05f;
    sparks.start = 0.0;
    sparks.end = 10.0;
    s.r.set_emitter(s.r.add_emitter(), sparks);
    EmitterDesc smoke = smoke_emitter({0, 0, 0});
    smoke.start = 0.0;
    s.r.set_emitter(s.r.add_emitter(), smoke);
    s.r.set_time(3.0);

    struct Target {
        bool hdr;
        uint32_t samples;
        std::vector<uint8_t> image;
    };
    Target targets[] = {
        {false, Renderer::kSampleCount, {}}, {false, 1, {}}, {true, Renderer::kSampleCount, {}}, {true, 1, {}}};
    auto draw = [&](const Target &t) {
        PostSettings p;
        p.hdr = t.hdr;
        s.r.set_post(p);
        s.r.set_sample_count(t.samples);
        s.draw();
    };
    for (Target &t : targets) {
        draw(t);
        draw(t); // the first frame of a target leaves some work to the second
        t.image = s.image;
    }
    CHECK(targets[0].image != targets[1].image);        // the sample count does change the picture
    for (const size_t first : {size_t(0), size_t(2)}) { // without HDR, then with it
        draw(targets[first + 1]);
        const uint32_t before = made.pipelines;
        for (size_t i = 0; i < 6; ++i) {
            const Target &t = targets[first + i % 2];
            draw(t);
            CHECK(s.image == t.image);
        }
        if (kCountsMade)
            CHECK(made.pipelines == before);
    }
}

// Shared device pipeline cache, lazy pipelines, fast pick (snap=false), cached bounds invalidation,
// dirty sub-range instance/segment uploads, and zero-copy GLB span loading.
void test_shared_device_and_opt(NativeDevice &dev) {
    // Two Renderers sharing one WGPUDevice: the second reuses DeviceCache shaders/pipelines, and destroying
    // the first leaves the second intact.
    {
        auto a = std::make_unique<Stage>(dev, -2, 2, -2, 2);
        Stage b(dev, -2, 2, -2, 2);
        add_rect(a->r, -1, -1, 1, 1, 0, {1, 0, 0, 1}, kUnlit | kDoubleSided);
        const uint32_t rect_b = add_rect(b.r, -1, -1, 1, 1, 0, {0, 1, 0, 1}, kUnlit | kDoubleSided);
        a->draw();
        b.draw();
        CHECK(a->shows(0, 0, 255, 0, 0));
        CHECK(b.shows(0, 0, 0, 255, 0));
        a.reset(); // destroy first renderer; shared cache must stay valid for `b`
        b.draw();
        CHECK(b.shows(0, 0, 0, 255, 0));

        // Cached bounds invalidation: move instance, hide it, show it.
        const auto b0 = b.r.bounds();
        CHECK(close(b0[0], -1) && close(b0[3], 1));
        CHECK(b.r.bounds() == b0); // cached hit
        const Mat4 shift{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0.5f, 0, 0, 1};
        b.r.set_instance_model(rect_b, shift.data());
        const auto b1 = b.r.bounds();
        CHECK(close(b1[0], -0.5f) && close(b1[3], 1.5f));
        b.draw();
        CHECK(b.shows(1.25f, 0, 0, 255, 0) && b.background(-0.8f, 0));

        // Fast pick (snap = false) skips the 2nd pass and returns world/instance/segment/triangle; repeated
        // picks exercise the readback buffer pool.
        for (int iter = 0; iter < 3; ++iter) {
            const auto p = b.pixel_of(0.5f, 0);
            PickResult hit;
            bool done = false;
            b.r.pick(
                p[0], p[1], Stage::kSize, Stage::kSize,
                [&](const PickResult &res) {
                    hit = res;
                    done = true;
                },
                false);
            while (!done)
                dev.process_events();
            CHECK(hit.hit && hit.instance == rect_b);
            CHECK(close(hit.world[0], 0.5f, 0.05f) && close(hit.world[1], 0.0f, 0.05f));
            CHECK(close(hit.vertex[0], hit.world[0]) && close(hit.edge[0], hit.world[0]));
        }
    }

    // Sub-range segment state updates & any_seg_hidden toggling on a multi-segment instance alongside another.
    {
        Stage s(dev, -3, 3, -2, 2);
        const float pts[] = {-2, -1, 0, -1, -1, 0, -1, 1, 0, -2, 1, 0, 1, -1, 0, 2, -1, 0, 2, 1, 0, 1, 1, 0};
        const uint32_t idx[] = {0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7};
        const uint32_t segs[] = {0, 6, 6, 6};
        GeometryDesc gd;
        gd.positions = pts;
        gd.vertex_count = 8;
        gd.indices = idx;
        gd.index_count = 12;
        gd.segments = segs;
        gd.segment_count = 2;
        const uint32_t geom = s.r.add_geometry(gd);
        const uint32_t inst = s.r.add_instance(geom);
        InstanceDesc id;
        id.color = {0, 0, 1, 1};
        id.flags = kUnlit | kDoubleSided;
        s.r.set_instance(inst, id);
        const uint32_t other = add_rect(s.r, -0.4f, -0.4f, 0.4f, 0.4f, 0, {1, 1, 0, 1}, kUnlit | kDoubleSided);
        (void) other;
        s.draw();
        CHECK(s.shows(-1.5f, 0, 0, 0, 255) && s.shows(1.5f, 0, 0, 0, 255) && s.shows(0, 0, 255, 255, 0));

        // Hide segment 0 only (any_seg_hidden flips false -> true).
        const uint32_t hide0[4] = {0, kSegmentHidden, 0, 0};
        s.r.set_segment_states(inst, hide0, 2);
        s.draw();
        CHECK(s.background(-1.5f, 0) && s.shows(1.5f, 0, 0, 0, 255) && s.shows(0, 0, 255, 255, 0));

        // Unhide all segments (any_seg_hidden flips true -> false).
        const uint32_t show_all[4] = {0, 0, 0, 0};
        s.r.set_segment_states(inst, show_all, 2);
        s.draw();
        CHECK(s.shows(-1.5f, 0, 0, 0, 255) && s.shows(1.5f, 0, 0, 0, 255));
    }

    // Zero-copy span GLB loading & bounds match vector-based entry points.
    {
        const Bytes glb = animated_glb();
        const auto b_vec = glb_bounds_bytes(glb, false);
        const auto b_span = glb_bounds_span(glb.data(), glb.size(), false);
        for (int k = 0; k < 6; ++k)
            CHECK(close(float(b_vec[k]), float(b_span[k]), 1e-6f));
        Stage s(dev, -1, 7, -2, 6);
        const GlbLoadResult res = load_glb_span(s.r, glb.data(), glb.size());
        CHECK(res.triangles == 6 && res.instances == 1);
        s.draw();
        CHECK(s.shows(0, 0, 255, 0, 0) && s.shows(2, 0, 255, 0, 0));
    }
}

const char *type_name(WGPUAdapterType type) {
    switch (type) {
    case WGPUAdapterType_DiscreteGPU:
        return "discrete GPU";
    case WGPUAdapterType_IntegratedGPU:
        return "integrated GPU";
    case WGPUAdapterType_CPU:
        return "CPU";
    default:
        return "unknown";
    }
}

void print_adapter(const NativeDevice &dev) {
    const AdapterInfo &info = dev.info();
    std::printf("adapter: %s (%s)\n", info.device.c_str(), info.backend.c_str());
    std::printf("vendor: %s, type: %s, driver: %s\n", info.vendor.c_str(), type_name(adapter_type(dev)),
                info.description.c_str());
}

// With ADACPP_TEST_REQUIRE_GPU: whether `dev` is a graphics card's, on the backend asked for. Says so if not.
bool is_wanted_gpu(const NativeDevice &dev, const std::string &backend) {
    const std::string &got = dev.info().backend;
    if (adapter_type(dev) == WGPUAdapterType_CPU) {
        std::printf("FAILED: a GPU is required, and %s is a software adapter\n", dev.info().device.c_str());
        return false;
    }
    if (backend != "auto" && got != backend && !(backend == "gl" && got == "gles")) {
        std::printf("FAILED: the backend asked for is %s, this one is %s\n", backend.c_str(), got.c_str());
        return false;
    }
    return true;
}

// Runs one test and prints a line on how it went.
// ADACPP_TEST_ONLY: the names of the tests to run, commas between them; with a "-" before them, those to leave out.
bool is_chosen(const char *name) {
    const std::string chosen = env_text("ADACPP_TEST_ONLY", "");
    if (chosen.empty())
        return true;
    const bool without = chosen[0] == '-';
    const std::string plain = std::string(name).substr(0, std::string(name).find(' '));
    const bool named = ("," + chosen.substr(without ? 1 : 0) + ",").find("," + plain + ",") != std::string::npos;
    return named != without;
}

template <typename Test> void run(const char *name, Test &&test) {
    if (!is_chosen(name))
        return;
    const int checks_before = checks, failures_before = failures;
    const auto t0 = std::chrono::steady_clock::now();
    try {
        test();
    } catch (const std::exception &e) {
        held_lines.release();
        std::fprintf(stderr, "FAILED: %s threw: %s\n", name, e.what());
        ++checks;
        ++failures;
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const int failed = failures - failures_before;
    say("%s: %s, %d checks, %d failed, %.2f s\n", name, failed ? "failed" : "passed", checks - checks_before, failed,
        seconds);
}

} // namespace

int main() {
    const auto begun = std::chrono::steady_clock::now();
    // Each line is written at once: what was printed is there when the program is killed on a time-out.
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const std::string backend = env_text("ADACPP_TEST_BACKEND", "auto");
    const std::string require = env_text("ADACPP_TEST_REQUIRE_GPU", "0");
    const bool require_gpu = require != "0";
    const std::string start = env_text(kStartVariable, "");
    const bool starting = !start.empty();
#ifdef __linux__
    if (starting) // it does not outlive the test that started it
        prctl(PR_SET_PDEATHSIG, SIGKILL);
#elif defined(_WIN32)
    if (starting) // a crash ends it, with no window that waits for an answer
        SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
#endif
    if (backend != "auto" && backend != "vulkan" && backend != "dx12" && backend != "gl" && backend != "metal") {
        std::printf("FAILED: ADACPP_TEST_BACKEND is \"%s\", not auto, vulkan, dx12, gl or metal\n", backend.c_str());
        return 1;
    }
    if (starting && start != "1")
        return act_as(start);
    const bool only_starts = !starting && env_int("ADACPP_TEST_ONLY_STARTS") != 0;
    if (only_starts)
        run("test_processes", test_processes);
    std::unique_ptr<NativeDevice> dev;
    try {
        dev = std::make_unique<NativeDevice>(backend);
    } catch (const std::exception &e) {
        std::printf("%s: no adapter to draw with (%s)\n", require_gpu ? "FAILED" : "SKIPPED", e.what());
        if (only_starts && !require_gpu)
            return failures ? 1 : 0;
        return require_gpu ? 1 : 77;
    }
    if (!starting)
        print_adapter(*dev);
    if (require_gpu && !is_wanted_gpu(*dev, backend))
        return 1;
    if (starting) {
        run("time_start", [&] { time_start(*dev, begun); });
        return failures ? 1 : 0;
    }
    if (only_starts) {
        run("measure_starts", measure_starts);
        std::printf("%d checks, %d failed\n", checks, failures);
        return failures ? 1 : 0;
    }
    if (!env_text("ADACPP_TEST_ONLY_SCENES", "").empty()) {
        run("test_cost_scenes", [&] { test_cost_scenes(*dev, env_int("ADACPP_TEST_COST_FRAMES")); });
        std::printf("%d checks, %d failed\n", checks, failures);
        return failures ? 1 : 0;
    }
    run("test_animation", [&] { test_animation(*dev); });
    run("test_feature_edge_objects", [&] { test_feature_edge_objects(*dev); });
    run("test_offset", [&] { test_offset(*dev); });
#ifdef ADACPP_RENDER_DRACO
    run("test_draco", [&] { test_draco(*dev); });
#else
    std::printf("built without Draco: its test is skipped\n");
#endif
    run("test_refused_glb", [&] { test_refused_glb(*dev); });
    run("test_quads", [&] { test_quads(*dev); });
    run("test_depth_far", [&] { test_depth_far(*dev); });
    run("test_edges_on_faces", [&] { test_edges_on_faces(*dev); });
    run("test_edges_under_plate", [&] { test_edges_under_plate(*dev, 4); });
    run("test_edges_under_plate_1_sample", [&] { test_edges_under_plate(*dev, 1); });
    run("test_edges_behind", [&] { test_edges_behind(*dev); });
    run("test_edges_covered", [&] { test_edges_covered(*dev); });
    run("test_edge_sizes", test_edge_sizes);
    run("test_edge_spacing_search", test_edge_spacing_search);
    run("test_edge_width", [&] { test_edge_width(*dev); });
    run("test_edge_foot", [&] { test_edge_foot(*dev); });
    run("test_edge_fade_curved", [&] { test_edge_fade_curved(*dev); });
    run("test_edge_fade_grating", [&] { test_edge_fade_grating(*dev); });
    run("test_edge_fade_bars", [&] { test_edge_fade_bars(*dev); });
    run("test_edge_fade_wide", [&] { test_edge_fade_wide(*dev); });
    run("test_edge_one_sample", [&] { test_edge_one_sample(*dev); });
    run("test_edges_on_curved_faces", [&] { test_edges_on_curved_faces(*dev); });
    run("test_edges_same_near_and_far", [&] { test_edges_same_near_and_far(*dev); });
    run("test_edges_of_hidden_webs", [&] { test_edges_of_hidden_webs(*dev); });
    run("test_edges_same_on_both_paths", [&] { test_edges_same_on_both_paths(*dev); });
    run("test_edges_stay_put", [&] { test_edges_stay_put(*dev); });
    run("test_overlay_under_plate", [&] { test_overlay_under_plate(*dev); });
    run("test_occlusion", [&] { test_occlusion(*dev); });
    run("test_line_culling", [&] { test_line_culling(*dev, Renderer::kSampleCount); });
    run("test_line_culling_1_sample", [&] { test_line_culling(*dev, 1); });
    run("test_cost", [&] { test_cost(*dev); });
    run("test_cost_scenes", [&] { test_cost_scenes(*dev, env_int("ADACPP_TEST_COST_FRAMES")); });
    run("test_edge_lod_size", [&] { test_edge_lod_size(*dev); });
    run("test_prepared", [&] { test_prepared(*dev); });
    run("test_section_caps", [&] { test_section_caps(*dev); });
    run("test_glb_caps", [&] { test_glb_caps(*dev); });
    run("test_underlay", [&] { test_underlay(*dev, false); });
    run("test_transparency", [&] { test_transparency(*dev); });
    run("test_lit_overlay", [&] { test_lit_overlay(*dev); });
    run("test_srgb_vertex_colors", [&] { test_srgb_vertex_colors(*dev); });
    run("test_pick_snap", [&] { test_pick_snap(*dev); });
    run("test_pick_triangle", [&] { test_pick_triangle(*dev); });
    run("test_hdr_target", [&] { test_hdr_target(*dev); });
    run("test_emissive", [&] { test_emissive(*dev); });
    run("test_point_lights", [&] { test_point_lights(*dev); });
    run("test_segment_finish", [&] { test_segment_finish(*dev); });
    run("test_steel_material", [&] { test_steel_material(*dev); });
    run("test_steel_material_unpainted_overrides_heuristic",
        [&] { test_steel_material_unpainted_overrides_heuristic(*dev); });
    run("test_environment", [&] { test_environment(*dev); });
    run("test_appearance", [&] { test_appearance(*dev); });
    run("test_weathering_detail", [&] { test_weathering_detail(*dev); });
    run("test_orange_peel", [&] { test_orange_peel(*dev); });
    run("test_weathering_unpainted_steel", [&] { test_weathering_unpainted_steel(*dev); });
    run("test_weathering_ignores_rounding", [&] { test_weathering_ignores_rounding(*dev); });
    run("test_shadows", [&] { test_shadows(*dev); });
    run("test_shadows_empty_scene", [&] { test_shadows_empty_scene(*dev); });
    run("test_shadows_after_the_instance_buffer_grows", [&] { test_shadows_after_the_instance_buffer_grows(*dev); });
    run("test_shadow_casters_are_opaque", [&] { test_shadow_casters_are_opaque(*dev); });
    run("test_highlight_wins_over_steel_material", [&] { test_highlight_wins_over_steel_material(*dev); });
    run("test_steel_material_index_past_the_table", [&] { test_steel_material_index_past_the_table(*dev); });
    run("test_cut_parts_cast_no_shadow", [&] { test_cut_parts_cast_no_shadow(*dev); });
    run("test_lighting_presets", [&] { test_lighting_presets(*dev); });
    run("test_bloom", [&] { test_bloom(*dev); });
    run("test_particles", [&] { test_particles(*dev); });
    run("test_particle_pipelines_are_kept", [&] { test_particle_pipelines_are_kept(*dev); });
    run("test_glb_effects", [&] { test_glb_effects(*dev); });
    run("test_shared_device_and_opt", [&] { test_shared_device_and_opt(*dev); });
    {
        // A device without depth32float-stencil8 (a browser's, unless asked for): caps on 24-bit depth + stencil.
        NativeDevice plain(backend, false);
        if (require_gpu && !is_wanted_gpu(plain, backend))
            return 1;
        std::printf("depth32float-stencil8: %s, without asking: %s\n",
                    wgpuDeviceHasFeature(dev->device(), WGPUFeatureName_Depth32FloatStencil8) ? "yes" : "no",
                    wgpuDeviceHasFeature(plain.device(), WGPUFeatureName_Depth32FloatStencil8) ? "yes" : "no");
        run("test_section_caps (plain device)", [&] { test_section_caps(plain); });
        run("test_glb_caps (plain device)", [&] { test_glb_caps(plain); });
        run("test_edges_under_plate (plain device)", [&] { test_edges_under_plate(plain, 4); });
        run("test_underlay (plain device)", [&] { test_underlay(plain, true); });
    }
    held_lines.release(); // nothing is left, unless test_cost_scenes did not get to its summary
    std::printf("%d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
