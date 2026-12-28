// The scenes that render_frame.cpp records, one for each way through a frame. Each function fills a renderer and
// returns what changes before every frame, as in a program that draws all the time: the camera, the clock, a part that
// moves.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <numbers>
#include <string_view>
#include <vector>

#include "renderer.h"

namespace render_frame {

using namespace adacpp::render;

using Vec = std::array<float, 3>;
using Color = std::array<float, 4>;
using Step = std::function<void(int frame)>; // before a frame, counted from 0; may be empty

constexpr Color kBlue{0.10f, 0.33f, 0.50f, 1}, kOrange{0.72f, 0.28f, 0.06f, 1}, kGreen{0.16f, 0.42f, 0.20f, 1},
    kSand{0.60f, 0.52f, 0.36f, 1}, kGrey{0.5f, 0.5f, 0.5f, 1}, kInk{0.01f, 0.01f, 0.01f, 1};

inline uint32_t add_geometry(Renderer &r, Topology topology, const std::vector<float> &positions,
                             const std::vector<uint32_t> &indices = {}, const std::vector<float> &edge_faces = {}) {
    GeometryDesc g;
    g.topology = topology;
    g.positions = positions.data();
    g.vertex_count = positions.size() / 3;
    if (!indices.empty()) {
        g.indices = indices.data();
        g.index_count = indices.size();
    }
    if (!edge_faces.empty())
        g.edge_faces = edge_faces.data();
    return r.add_geometry(g);
}

inline std::array<float, 16> placed(const Vec &at, const Vec &size) {
    return {size[0], 0, 0, 0, 0, size[1], 0, 0, 0, 0, size[2], 0, at[0], at[1], at[2], 1};
}

// `width`: of lines and points, in pixels.
inline uint32_t add_instance(Renderer &r, uint32_t geometry, const Vec &at, const Vec &size, const Color &color,
                             uint32_t flags = 0, float width = 1.0f, float dash = 0.0f) {
    InstanceDesc d;
    d.model = placed(at, size);
    d.color = color;
    d.flags = flags;
    d.roughness = 0.6f;
    d.line_width = width;
    d.dash = d.gap = dash;
    const uint32_t id = r.add_instance(geometry);
    r.set_instance(id, d);
    return id;
}

inline void look(Renderer &r, const Vec &eye, const Vec &target) {
    CameraPose pose;
    pose.eye = {eye[0], eye[1], eye[2]};
    pose.target = {target[0], target[1], target[2]};
    pose.up = {0, 0, 1};
    r.camera().set_up_axis(UpAxis::Z);
    r.camera().set_pose(pose);
    r.set_camera_controlled(true);
}

// The faces of a solid, and its edges with the two faces that meet at each.
struct Solid {
    uint32_t faces = 0, edges = 0;

    void add(Renderer &r, const Vec &at, const Vec &size, const Color &color, uint32_t flags = 0,
             float edge_width = 1.0f) const {
        add_instance(r, faces, at, size, color, flags);
        add_instance(r, edges, at, size, kInk, flags & kClipped, edge_width);
    }
};

// The unit cube, x and y about 0 and z from 0 up.
inline Solid cube(Renderer &r) {
    const auto corner = [](int c) {
        return Vec{(c & 1) ? 0.5f : -0.5f, (c & 2) ? 0.5f : -0.5f, (c & 4) ? 1.0f : 0.0f};
    };
    std::vector<float> p;
    for (int c = 0; c < 8; ++c)
        for (float v : corner(c))
            p.push_back(v);
    // An edge along one axis: from each of its ends a side runs into either face, along another axis.
    std::vector<float> ends, into;
    for (int axis = 0; axis < 3; ++axis)
        for (int c = 0; c < 8; ++c) {
            if ((c >> axis) & 1)
                continue;
            for (int end = 0; end < 2; ++end) {
                const Vec a = corner(c | (end << axis)), from = corner(c);
                const Vec b = corner(c ^ (1 << (axis + 1 + end) % 3));
                for (size_t k = 0; k < 3; ++k) {
                    ends.push_back(a[k]);
                    into.push_back(b[k] - from[k]);
                }
            }
        }
    return {add_geometry(r, Topology::Triangles, p, {0, 2, 3, 0, 3, 1, 4, 5, 7, 4, 7, 6, 0, 1, 5, 0, 5, 4,
                                                     2, 6, 7, 2, 7, 3, 0, 4, 6, 0, 6, 2, 1, 3, 7, 1, 7, 5}),
            add_geometry(r, Topology::Lines, ends, {}, into)};
}

// A round column of diameter 1, x and y about 0 and z from 0 to `height`, of `around` x `along` squares; its edges are
// the two rims.
inline Solid column(Renderer &r, uint32_t around, uint32_t along, float height = 1.0f) {
    const auto rim = [&](uint32_t i) {
        const float a = 2 * std::numbers::pi_v<float> * float(i % around) / float(around);
        return std::array<float, 2>{0.5f * std::cos(a), 0.5f * std::sin(a)};
    };
    std::vector<float> p, ends, into;
    std::vector<uint32_t> ix;
    for (uint32_t j = 0; j <= along; ++j)
        for (uint32_t i = 0; i < around; ++i)
            p.insert(p.end(), {rim(i)[0], rim(i)[1], height * float(j) / float(along)});
    for (uint32_t j = 0; j < along; ++j)
        for (uint32_t i = 0; i < around; ++i) {
            const uint32_t a = j * around + i, b = j * around + (i + 1) % around, up = around;
            ix.insert(ix.end(), {a, b, b + up, a, b + up, a + up});
        }
    const uint32_t top = along * around;
    for (uint32_t i = 1; i + 1 < around; ++i)
        ix.insert(ix.end(), {0, i + 1, i, top, top + i, top + i + 1});
    for (const float z : {0.0f, height})
        for (uint32_t i = 0; i < around; ++i) {
            const auto a = rim(i), b = rim(i + 1);
            ends.insert(ends.end(), {a[0], a[1], z, b[0], b[1], z});
            into.insert(into.end(), {0, 0, height - 2 * z, -b[0], -b[1], 0}); // down the side, and into the round face
        }
    return {add_geometry(r, Topology::Triangles, p, ix), add_geometry(r, Topology::Lines, ends, {}, into)};
}

// A square of side 1 standing on the ground, facing along y.
inline uint32_t sheet(Renderer &r) {
    return add_geometry(r, Topology::Triangles, {-0.5f, 0, 0, 0.5f, 0, 0, 0.5f, 0, 1, -0.5f, 0, 1}, {0, 1, 2, 0, 2, 3});
}

// Lines one apart on the ground, from -half to half.
inline uint32_t grid(Renderer &r, int half) {
    std::vector<float> lines;
    std::vector<uint32_t> ends;
    for (int i = -half; i <= half; ++i) {
        for (const float end : {float(-half), float(half)}) {
            lines.insert(lines.end(), {float(i), end, 0});
            lines.insert(lines.end(), {end, float(i), 0});
        }
        const uint32_t at = uint32_t(i + half) * 4;
        ends.insert(ends.end(), {at, at + 2, at + 1, at + 3});
    }
    return add_geometry(r, Topology::Lines, lines, ends);
}

// Few triangles, so the CPU culls: boxes with their edges (one of them out of view), a sheet seen from both sides,
// and a ground grid under it all.
inline Step small_scene(Renderer &r) {
    look(r, {6.5f, -9.5f, 6.0f}, {0, 0, 0.9f});
    r.set_background(0.93f, 0.94f, 0.95f);

    const Solid box = cube(r);
    box.add(r, {-2.2f, 0.2f, 0}, {1.4f, 1.4f, 2.6f}, kBlue);
    box.add(r, {0.4f, -1.4f, 0}, {2.0f, 1.2f, 0.9f}, kOrange);
    box.add(r, {2.4f, 1.0f, 0}, {1.0f, 1.0f, 1.6f}, kGreen);
    box.add(r, {0.0f, -40.0f, 0}, {1.0f, 1.0f, 1.0f}, kGrey); // behind the camera
    add_instance(r, sheet(r), {0.2f, 2.2f, 0}, {3.0f, 1, 1.8f}, kSand, kDoubleSided);
    add_instance(r, grid(r, 5), {0, 0, 0}, {1, 1, 1}, {0.45f, 0.48f, 0.52f, 1}, kUnderlay);
    return {};
}

// Over two million triangles, so the GPU culls, in two passes: rows of finely divided columns, many of them hidden
// behind a wall or behind one another. The camera moves sideways, so that in every frame some come out from behind the
// wall: the first pass doesn't draw those, the second one has to. Fast enough that they can be seen in the picture.
inline Step large_scene(Renderer &r) {
    r.set_background(0.93f, 0.94f, 0.95f);
    const Solid box = cube(r),
                fine = column(r, 128, 392, 3.25f); // not stretched: a cluster facing away is found only then
    constexpr Color colors[] = {kBlue, kOrange, kGreen};
    for (int row = 0; row < 3; ++row)
        for (int i = -3; i <= 3; ++i)
            fine.add(r, {1.7f * float(i), 1.0f + 2.0f * float(row), 0}, {0.8f, 0.8f, 0.8f}, colors[row]);
    box.add(r, {-3.2f, -1.6f, 0}, {5.6f, 0.2f, 3.0f}, kSand);
    for (int i = 0; i < 2; ++i) // with wide edges
        box.add(r, {2.6f + 1.3f * float(i), -1.8f, 0}, {0.9f, 0.9f, 0.7f}, kGrey, 0, 2.5f);

    // A line that sags from column to column: a wide one over the first row, a thin one over the others.
    std::vector<float> rope;
    for (int i = 0; i < 6 * 32; ++i)
        for (const int k : {i, i + 1}) {
            const float x = float(k) / 32, u = 2 * (x - std::floor(x)) - 1;
            rope.insert(rope.end(), {1.7f * (x - 3), 0, 2.9f - 0.3f * (1 - u * u)});
        }
    const uint32_t ropes = add_geometry(r, Topology::Lines, rope);
    for (int row = 0; row < 3; ++row)
        add_instance(r, ropes, {0, 1.0f + 2.0f * float(row), 0}, {1, 1, 1}, {0.35f, 0.02f, 0.05f, 1}, 0,
                     row == 0 ? 3.0f : 1.0f);
    add_instance(r, grid(r, 8), {0, 0, 0}, {1, 1, 1}, {0.45f, 0.48f, 0.52f, 1}, kUnderlay);
    return [&r](int frame) { look(r, {1.6f + 0.6f * float(frame - 4), -11.0f, 3.4f}, {0.2f, 1.0f, 1.1f}); };
}

// What comes after the solid faces: section planes with the cut faces filled, transparent parts, lines and points of
// every kind, textured quads, particles, what is drawn on top of the model, and sprites.
inline Step mixed_scene(Renderer &r) {
    look(r, {1.4f, -9.2f, 4.2f}, {0.1f, 0, 1.0f});
    r.set_background(0.93f, 0.94f, 0.95f);
    const Solid box = cube(r), round = column(r, 32, 1);
    const uint32_t panel = sheet(r);
    add_instance(r, grid(r, 6), {0, 0, 0}, {1, 1, 1}, {0.45f, 0.48f, 0.52f, 1}, kUnderlay);

    // Two solids with their front halves cut away.
    const float plane[4] = {0, 1, 0, 0};
    r.set_clip_planes(plane, 1);
    r.set_section_caps(true);
    box.add(r, {-3.6f, 0, 0}, {1.4f, 1.4f, 2.2f}, kBlue, kClipped | kCapped);
    round.add(r, {-1.7f, 0, 0}, {1.4f, 1.4f, 1.6f}, kOrange, kClipped | kCapped);

    // A solid with a panel lying on its front, pulled forward, and one whose own faces are pushed back.
    box.add(r, {0.4f, 1.6f, 0}, {1.4f, 1.0f, 1.8f}, kGreen);
    add_instance(r, panel, {0.4f, 1.1f, 0.5f}, {0.8f, 1, 0.8f}, kSand, kDepthOffset);
    add_instance(r, box.faces, {0.4f, 1.6f, 1.8f}, {1.0f, 0.8f, 0.4f}, kGrey, kDepthBack);

    // Transparent: a box seen through both its sides, a column that shows its front alone, and lines.
    add_instance(r, box.faces, {0.3f, -1.4f, 0}, {1.2f, 1.2f, 1.2f}, {0.05f, 0.45f, 0.65f, 0.35f}, kTransparent);
    add_instance(r, round.faces, {2.0f, -0.6f, 0}, {1.1f, 1.1f, 1.7f}, {0.70f, 0.10f, 0.08f, 0.45f},
                 kTransparent | kCullBack);
    std::vector<float> wave;
    for (int i = 0; i < 64; ++i)
        for (const int k : {i, i + 1})
            wave.insert(wave.end(), {float(k) / 64 - 0.5f, 0, std::sin(float(k) * 0.3f)});
    const uint32_t curve = add_geometry(r, Topology::Lines, wave);
    const Vec long_one{3.0f, 1, 0.18f};
    add_instance(r, curve, {3.6f, 1.5f, 2.6f}, long_one, kInk);
    add_instance(r, curve, {3.6f, 1.5f, 2.2f}, long_one, kOrange, 0, 4.0f);
    add_instance(r, curve, {3.6f, 1.5f, 1.8f}, long_one, {0.01f, 0.01f, 0.01f, 0.4f}, kTransparent);
    add_instance(r, curve, {3.6f, 1.5f, 1.4f}, long_one, {0.10f, 0.33f, 0.50f, 0.4f}, kTransparent, 6.0f);
    const uint32_t points = add_geometry(r, Topology::Points, wave);
    add_instance(r, points, {3.6f, 1.5f, 1.0f}, long_one, kInk);
    add_instance(r, points, {3.6f, 1.5f, 0.6f}, long_one, kGreen, 0, 5.0f);

    // Textures: squares of two colours, and a disc with a soft rim.
    constexpr uint32_t n = 32;
    std::vector<uint8_t> squares, disc;
    for (uint32_t y = 0; y < n; ++y)
        for (uint32_t x = 0; x < n; ++x) {
            const bool light = (x / 4 + y / 4) % 2 == 0;
            for (const int v : light ? std::array{235, 225, 200, 255} : std::array{60, 110, 120, 255})
                squares.push_back(uint8_t(v));
            const float from = std::hypot(float(x) - 15.5f, float(y) - 15.5f);
            for (const float v : {255.0f, 255.0f, 255.0f, std::fmax(0.0f, std::fmin(1.0f, 15.0f - from)) * 255})
                disc.push_back(uint8_t(v));
        }
    const uint32_t board = r.add_texture(squares.data(), n, n), dot = r.add_texture(disc.data(), n, n);
    const auto quad = [&](const std::array<float, 16> &model, uint32_t flags) {
        QuadDesc d;
        d.texture = board;
        d.model = model;
        d.flags = flags;
        r.set_quad(r.add_quad(), d);
    };
    quad(placed({-2.8f, -2.4f, 0}, {2.4f, 1.6f, 1}), kDepthOffset);                    // on the ground
    quad({1.2f, 0, 0, 0, 0, 0, 1.2f, 0, 0, -1, 0, 0, -3.4f, 2.4f, 2.1f, 1}, kNearest); // standing, partly hidden
    quad({0.7f, 0, 0, 0, 0, 0, 0.7f, 0, 0, -1, 0, 0, -4.6f, -1.0f, 2.9f, 1}, kOnTop | kNearest); // over everything

    // On top of the model, wherever it is.
    const Vec at{0.4f, 1.6f, 0.8f};
    const uint32_t axes = add_geometry(r, Topology::Lines, {0, 0, 0, 1.1f, 0, 0, 0, 0, 0, 0, 0, 1.1f});
    add_instance(r, axes, at, {1, 1, 1}, {0.7f, 0.02f, 0.02f, 1}, kOnTop | kUnlit, 4.0f);
    add_instance(r, axes, at, {-0.6f, 1, -0.6f}, kInk, kOnTop | kUnlit);
    add_instance(r, box.faces, at, {0.22f, 0.22f, 0.22f}, {0.8f, 0.6f, 0.05f, 1}, kOnTop | kUnlit);
    add_instance(r, box.faces, {0.4f, 1.6f, 0.6f}, {0.6f, 0.6f, 0.6f}, {0.8f, 0.6f, 0.05f, 0.3f},
                 kOnTop | kTransparent | kUnlit);

    const auto sprite = [&](const Vec &where, const Color &color, uint32_t flags) {
        SpriteDesc d;
        d.texture = dot;
        d.position = where;
        d.scale = {0.5f, 0.5f};
        d.color = color;
        d.flags = kSpriteSizeAttenuation | flags;
        r.set_sprite(r.add_sprite(), d);
    };
    sprite({-3.0f, 0.9f, 1.9f}, {0.8f, 0.05f, 0.05f, 1}, kSpriteDepthTest); // partly behind the first solid
    sprite({-1.7f, 0.9f, 1.0f}, {0.05f, 0.05f, 0.7f, 0.8f}, 0);             // shows through the second one

    EmitterDesc sparks;
    sparks.origin = {-3.4f, -0.6f, 0.9f}; // in front of the first solid: light shows on what is dark
    sparks.rate = 300;
    sparks.speed = 2.6f;
    sparks.size_start = 0.05f;
    r.set_emitter(r.add_emitter(), sparks);
    EmitterDesc smoke = smoke_emitter({3.6f, -1.6f, 0.2f});
    r.set_emitter(r.add_emitter(), smoke);
    return [&r](int frame) { r.set_time(3.0 + double(frame) / 60); };
}

// The presentation mode: a platform that stands in the sea, with the sun's shadows, its reflection in the water and
// the seabed. One part of it moves, so that every picture that is kept while the model stands still is drawn again.
inline Step sea_scene(Renderer &r) {
    look(r, {14.0f, -20.0f, 7.0f}, {0, 0, 1.0f});
    const Solid box = cube(r), round = column(r, 48, 1);
    const Color paint{0.75f, 0.55f, 0.08f, 1};
    for (const float x : {-6.0f, 6.0f})
        for (const float y : {-5.0f, 5.0f})
            round.add(r, {x, y, -12.0f}, {1.6f, 1.6f, 17.0f}, paint);
    round.add(r, {11.8f, -10.6f, -12.0f}, {0.7f, 0.7f, 14.5f},
              paint); // a post near the camera, for the first shadow map
    for (const float y : {-5.0f, 5.0f})
        box.add(r, {0, y, 1.6f}, {12.0f, 0.6f, 0.6f}, paint);
    box.add(r, {0, 0, 5.0f}, {16.0f, 14.0f, 0.8f}, kGrey);
    const uint32_t house = add_instance(r, box.faces, {-3.5f, 1.5f, 5.8f}, {6.0f, 6.0f, 3.6f}, {0.7f, 0.7f, 0.7f, 1});
    const uint32_t load = add_instance(r, box.faces, {4.0f, -2.0f, 5.8f}, {2.0f, 2.0f, 2.0f}, {0.6f, 0.08f, 0.05f, 1});

    const auto materials = default_steel_materials();
    r.set_steel_materials(materials.data(), materials.size());
    const uint32_t whole = 0;
    r.set_segment_material(house, &whole, 1, int32_t(SteelPreset::Weathered));
    r.set_segment_finish(load, &whole, 1, 0.2f);
    AppearanceDesc look;
    look.realistic = true;
    r.set_appearance(look);
    OceanDesc sea;
    sea.enabled = true;
    sea.swell_hs = 0.8f;
    r.set_ocean(sea);
    r.set_presentation_mode(true);
    return [&r, load](int frame) {
        r.set_time(10.0 + double(frame) / 60);
        r.set_instance_model(load, placed({4.0f, -2.0f, 6.5f + 0.1f * float(frame)}, {2.0f, 2.0f, 2.0f}).data());
    };
}

struct Scene {
    std::string_view name;
    Step (*make)(Renderer &);
};
inline constexpr Scene kScenes[] = {
    {"small", small_scene}, {"large", large_scene}, {"mixed", mixed_scene}, {"sea", sea_scene}};

} // namespace render_frame
