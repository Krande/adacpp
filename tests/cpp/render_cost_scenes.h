// Models to time the renderer with, made from numbers alone, and the cameras to see them from: a scene's index in, the
// bytes of a GLB and a camera path out. The same in every run and on every machine. Nothing here knows of a renderer, a
// device or a test, so any program that draws GLBs can include it. Lengths are metres, z is up.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace cost_scenes {

using Vec3 = std::array<float, 3>;

inline Vec3 operator+(Vec3 a, Vec3 b) {
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}
inline Vec3 operator*(Vec3 a, float s) {
    return {a[0] * s, a[1] * s, a[2] * s};
}
inline Vec3 operator-(Vec3 a, Vec3 b) {
    return a + b * -1.0f;
}
inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
inline Vec3 unit(Vec3 a) {
    return a * (1.0f / std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]));
}

// The triangles of one colour, facing outwards (counter-clockwise), and what adds parts to them.
struct Mesh {
    std::array<float, 3> color{0.6f, 0.6f, 0.6f}; // linear
    std::vector<float> positions;
    std::vector<uint32_t> indices;

    uint32_t vertex(Vec3 p) {
        positions.insert(positions.end(), p.begin(), p.end());
        return uint32_t(positions.size() / 3 - 1);
    }
    void quad(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        indices.insert(indices.end(), {a, b, c, a, c, d});
    }
    // A box from its corner `at` along the right-handed `x`, `y` and `z`: 12 triangles, 12 feature edges.
    void box(Vec3 at, Vec3 x, Vec3 y, Vec3 z) {
        const uint32_t v = uint32_t(positions.size() / 3);
        for (const Vec3 &p : {at, at + x, at + x + y, at + y, at + z, at + x + z, at + x + y + z, at + y + z})
            vertex(p);
        quad(v, v + 3, v + 2, v + 1);
        quad(v + 4, v + 5, v + 6, v + 7);
        for (uint32_t i = 0; i < 4; ++i)
            quad(v + i, v + (i + 1) % 4, v + (i + 1) % 4 + 4, v + i + 4);
    }
    void box(Vec3 at, Vec3 size) {
        box(at, {size[0], 0, 0}, {0, size[1], 0}, {0, 0, size[2]});
    }
    // A solid turned about the z axis through `at`: `profile` is its outline, (radius, height) from the bottom up,
    // closed by a flat face at both ends.
    void turned(Vec3 at, const std::vector<std::array<float, 2>> &profile, uint32_t facets) {
        const uint32_t first = uint32_t(positions.size() / 3);
        for (const auto &[radius, height] : profile)
            for (uint32_t i = 0; i < facets; ++i) {
                const float a = 6.2831853f * float(i) / float(facets);
                vertex(at + Vec3{radius * std::cos(a), radius * std::sin(a), height});
            }
        for (uint32_t p = 0; p + 1 < profile.size(); ++p)
            for (uint32_t i = 0; i < facets; ++i) {
                const uint32_t low = first + p * facets, next = (i + 1) % facets;
                quad(low + i, low + next, low + facets + next, low + facets + i);
            }
        const uint32_t bottom = vertex(at + Vec3{0, 0, profile.front()[1]});
        const uint32_t top = vertex(at + Vec3{0, 0, profile.back()[1]});
        const uint32_t last = first + uint32_t(profile.size() - 1) * facets;
        for (uint32_t i = 0; i < facets; ++i) {
            const uint32_t next = (i + 1) % facets;
            indices.insert(indices.end(), {bottom, first + next, first + i, top, last + i, last + next});
        }
    }
};

struct Camera {
    Vec3 eye{}, target{};
    float fov_y_deg = 40.0f;
};

struct Scene {
    const char *name = "";
    std::vector<Mesh> meshes;
    Camera at_rest;
    float swing_deg = 3.0f; // how far camera_at() goes from it, seen from the target

    uint64_t triangles() const {
        uint64_t n = 0;
        for (const Mesh &m : meshes)
            n += m.indices.size() / 3;
        return n;
    }
};

// The path of a moving camera: position `step` of kPathSteps on a closed loop round the target, so that it can be run
// through again and again without a jump.
constexpr int kPathSteps = 16;
inline Camera camera_at(const Scene &scene, int step) {
    Camera camera = scene.at_rest;
    const Vec3 d = camera.eye - camera.target;
    const float distance = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    const float t = 6.2831853f * float(step % kPathSteps) / float(kPathSteps), swing = scene.swing_deg * 0.017453293f;
    const float turn = std::atan2(d[1], d[0]) + swing * std::cos(t);
    const float rise = std::asin(d[2] / distance) + swing * std::sin(t);
    camera.eye = camera.target +
                 Vec3{std::cos(rise) * std::cos(turn), std::cos(rise) * std::sin(turn), std::sin(rise)} * distance;
    return camera;
}

// Small turned parts side by side, each a stack of ribs of 36 facets: rings of short edges several pixels apart fill
// the view. The camera is among them, so most of the model is out of view and what is in view is near.
inline Scene short_edges() {
    Scene s;
    s.name = "short edges close up";
    s.meshes.resize(2);
    s.meshes[0].color = {0.55f, 0.57f, 0.6f};
    s.meshes[1].color = {0.6f, 0.45f, 0.2f};
    constexpr int kParts = 36, kRibs = 6;
    constexpr float kPitch = 0.046f;
    for (int j = 0; j < kParts; ++j)
        for (int i = 0; i < kParts; ++i) {
            const float radius = 0.018f + 0.001f * float((i * 7 + j * 3) % 5), rib = 0.004f;
            std::vector<std::array<float, 2>> profile;
            for (int k = 0; k < kRibs; ++k) {
                const float z = 2 * rib * float(k);
                profile.insert(
                    profile.end(),
                    {{radius, z}, {radius, z + rib}, {radius * 0.8f, z + rib}, {radius * 0.8f, z + 2 * rib}});
            }
            s.meshes[size_t((i + j) % 2)].turned(
                {kPitch * (float(i) - kParts * 0.5f), kPitch * (float(j) - kParts * 0.5f), 0}, profile, 36);
        }
    s.at_rest = {{0.02f, -0.62f, 0.44f}, {0, -0.2f, 0.02f}, 40.0f};
    return s;
}

// Decks of open grating over each other with handrails and ladders, seen from far enough that the bars are a few pixels
// apart: long thin parts, whose lines cover the view and fade as their faces get too small for a pixel.
inline Scene dense_lines() {
    Scene s;
    s.name = "dense lines far away";
    s.meshes.resize(2);
    s.meshes[0].color = {0.5f, 0.52f, 0.55f};
    s.meshes[1].color = {0.7f, 0.55f, 0.05f};
    constexpr int kDecks = 8, kLong = 28, kWide = 26; // panels of 1 m x 1 m
    for (int deck = 0; deck < kDecks; ++deck) {
        const float z = 3.0f * float(deck);
        for (int j = 0; j < kWide; ++j)
            for (int i = 0; i < kLong; ++i) {
                const float x = float(i) - kLong * 0.5f, y = float(j) - kWide * 0.5f;
                for (int bar = 0; bar < 25; ++bar)
                    s.meshes[0].box({x, y + 0.04f * float(bar), z}, {0.995f, 0.005f, 0.03f});
                for (int rod = 0; rod < 5; ++rod)
                    s.meshes[0].box({x + 0.2f * float(rod) + 0.1f, y, z + 0.031f}, {0.006f, 0.965f, 0.006f});
            }
        // Along both long sides: posts with three rails; and a ladder up to the next deck.
        for (const float y : {-kWide * 0.5f, kWide * 0.5f}) {
            for (int i = 0; i < kLong; ++i) {
                const float x = float(i) - kLong * 0.5f;
                s.meshes[1].box({x, y, z + 0.04f}, {0.04f, 0.04f, 1.1f});
                for (int rail = 1; rail <= 3; ++rail)
                    s.meshes[1].box({x + 0.04f, y, z + 0.36f * float(rail)}, {0.96f, 0.04f, 0.04f});
            }
            for (int ladder = 0; ladder < 6; ++ladder) {
                const float x = 4.0f * float(ladder) - 10.0f;
                for (const float side : {0.0f, 0.5f})
                    s.meshes[1].box({x + side, y - 0.2f, z}, {0.03f, 0.06f, 3.0f});
                for (int rung = 0; rung < 12; ++rung)
                    s.meshes[1].box({x + 0.03f, y - 0.18f, z + 0.25f * float(rung)}, {0.47f, 0.02f, 0.02f});
            }
        }
    }
    s.at_rest = {{9, -16, 32}, {0, -2, 20}, 40.0f};
    return s;
}

// A large shell curved both ways, of plates that overlap a little, each with its own outline; close behind it
// stiffeners along it and frames across, and more frames further in, all following the shell in short lengths. Seen
// from outside nearly all their lines are hidden: those further in by the culling, those close behind by the depth test
// alone, as the spheres around them reach through the plates.
inline Scene hidden_lines() {
    Scene s;
    s.name = "hidden lines behind plates";
    s.meshes.resize(2);
    s.meshes[0].color = {0.35f, 0.08f, 0.05f};
    s.meshes[1].color = {0.4f, 0.42f, 0.4f};
    constexpr float kLength = 60.0f, kDepth = 12.0f, kBreadth = 9.0f;
    // The shell at `u` along it and `v` up it, both 0..1, and `in` metres behind it.
    auto shell = [&](float u, float v, float in) {
        auto on = [&](float a, float b) {
            const float end = 2 * a - 1, full = 1 - 0.75f * end * end * end * end;
            return Vec3{kLength * (a - 0.5f), -kBreadth * full * std::pow(std::sin(1.45f * b + 0.1f), 0.6f),
                        kDepth * (1 - std::cos(1.45f * b + 0.1f)) + 0.4f * end * end};
        };
        const Vec3 along = on(u + 1e-3f, v) - on(u - 1e-3f, v), up = on(u, v + 1e-3f) - on(u, v - 1e-3f);
        return on(u, v) - unit(cross(along, up)) * in;
    };
    constexpr int kPlatesLong = 48, kPlatesHigh = 18, kCells = 16;
    constexpr float kThick = 0.02f;
    for (int row = 0; row < kPlatesHigh; ++row)
        for (int column = 0; column < kPlatesLong; ++column) {
            Mesh &m = s.meshes[0];
            const uint32_t v0 = uint32_t(m.positions.size() / 3), n = kCells + 1;
            for (const float in : {0.0f, kThick})
                for (uint32_t j = 0; j < n; ++j)
                    for (uint32_t i = 0; i < n; ++i) {
                        // Every other plate lies a little further in and all reach over their neighbours: no gap to
                        // see through, and no edge shared, so each seam is drawn.
                        const float a = 1.004f * float(i) / kCells - 0.002f, b = 1.004f * float(j) / kCells - 0.002f;
                        m.vertex(shell((float(column) + a) / kPlatesLong, (float(row) + b) / kPlatesHigh,
                                       in + 0.004f * float((row + column) % 2)));
                    }
            const uint32_t back = n * n;
            for (uint32_t j = 0; j < kCells; ++j)
                for (uint32_t i = 0; i < kCells; ++i) {
                    const uint32_t v = v0 + j * n + i;
                    m.quad(v, v + 1, v + n + 1, v + n);
                    m.quad(v + back, v + back + n, v + back + n + 1, v + back + 1);
                }
            for (uint32_t i = 0; i < kCells; ++i) {
                const uint32_t top = v0 + kCells * n, left = v0 + i * n, right = left + kCells;
                m.quad(v0 + i + 1, v0 + i, v0 + i + back, v0 + i + 1 + back);
                m.quad(top + i, top + i + 1, top + i + 1 + back, top + i + back);
                m.quad(left, left + n, left + n + back, left + back);
                m.quad(right + n, right, right + back, right + n + back);
            }
        }
    // A length of a T section on the shell from `a` to `b`: its web, then its flange.
    auto length_of_bar = [&](std::array<float, 2> a, std::array<float, 2> b, float behind, float height) {
        const Vec3 from = shell(a[0], a[1], behind), to = shell(b[0], b[1], behind);
        const Vec3 in = unit(shell(a[0], a[1], 1.0f) - shell(a[0], a[1], 0.0f)), along = to - from;
        const Vec3 side = unit(cross(in, along));
        s.meshes[1].box(from - side * 0.005f, along, in * height, unit(cross(along, in)) * 0.01f);
        s.meshes[1].box(from + in * height + side * 0.05f, along, in * 0.012f, unit(cross(along, in)) * 0.1f);
    };
    constexpr int kStiffeners = 40, kStiffenerLengths = 600, kFrames = 100, kFrameLengths = 200;
    for (int k = 0; k < kStiffeners; ++k)
        for (int i = 0; i < kStiffenerLengths; ++i) {
            const float v = (float(k) + 0.5f) / kStiffeners;
            length_of_bar({float(i) / kStiffenerLengths, v}, {float(i + 1) / kStiffenerLengths, v}, 0.03f, 0.15f);
        }
    for (int k = 0; k < kFrames; ++k)
        for (int i = 0; i < kFrameLengths; ++i) {
            const float u = (float(k) + 0.5f) / kFrames;
            length_of_bar({u, float(i) / kFrameLengths}, {u, float(i + 1) / kFrameLengths}, k % 2 ? 2.0f : 0.03f, 0.4f);
        }
    s.at_rest = {{-9, -33, 9}, {-2, -6, 5.5f}, 40.0f};
    return s;
}

// Beams, columns, floor plates, pipes with flanges and bolts, of a moderate number: fewer triangles than the renderer
// culls on the GPU, so the CPU culls them and every edge is drawn as a strip.
inline Scene mixed() {
    Scene s;
    s.name = "mixed parts";
    s.meshes.resize(3);
    s.meshes[0].color = {0.5f, 0.5f, 0.52f};
    s.meshes[1].color = {0.15f, 0.3f, 0.5f};
    s.meshes[2].color = {0.6f, 0.6f, 0.2f};
    constexpr int kBays = 6, kFloors = 3;
    constexpr float kBay = 4.0f, kFloor = 3.5f;
    for (int floor = 0; floor < kFloors; ++floor)
        for (int j = 0; j < kBays; ++j)
            for (int i = 0; i < kBays; ++i) {
                const float x = kBay * (float(i) - kBays * 0.5f), y = kBay * (float(j) - kBays * 0.5f);
                const float z = kFloor * float(floor);
                Mesh &steel = s.meshes[0], &pipes = s.meshes[1], &small = s.meshes[2];
                steel.box({x - 0.15f, y - 0.15f, z}, {0.3f, 0.3f, kFloor - 0.31f}); // a column
                for (int beam = 0; beam < 4; ++beam) {                              // I sections: flange, web, flange
                    const float at = y + float(beam), top = z + kFloor;
                    steel.box({x, at - 0.1f, top - 0.3f}, {kBay, 0.2f, 0.015f});
                    steel.box({x, at - 0.005f, top - 0.285f}, {kBay, 0.01f, 0.27f});
                    steel.box({x, at - 0.1f, top - 0.015f}, {kBay, 0.2f, 0.015f});
                }
                if ((i + j + floor) % 3 != 0)
                    steel.box({x, y, z + kFloor + 0.002f}, {kBay - 0.01f, kBay - 0.01f, 0.01f});
                for (int pipe = 0; pipe < 3; ++pipe) { // upright, with three pairs of flanges and their bolts
                    const float px = x + 0.9f + 0.9f * float(pipe), py = y + 0.6f + 0.3f * float((i + pipe) % 3);
                    const float r = 0.06f + 0.02f * float((j + pipe) % 4);
                    std::vector<std::array<float, 2>> profile{{r, 0.0f}};
                    for (int f = 0; f < 3; ++f) {
                        const float at = 0.6f + 0.9f * float(f);
                        profile.insert(profile.end(),
                                       {{r, at}, {r * 1.8f, at}, {r * 1.8f, at + 0.06f}, {r, at + 0.06f}});
                        for (int bolt = 0; bolt < 8; ++bolt) {
                            const float a = 0.7853982f * float(bolt);
                            small.turned({px + 1.4f * r * std::cos(a), py + 1.4f * r * std::sin(a), z + at + 0.06f},
                                         {{0.018f, 0.0f}, {0.018f, 0.02f}}, 6);
                        }
                    }
                    profile.push_back({r, kFloor - 0.31f});
                    pipes.turned({px, py, z}, profile, 24);
                }
            }
    s.at_rest = {{16, -26, 17}, {0, 0, 4}, 40.0f};
    return s;
}

// Single small parts, boxes and hexagonal ones, the boxes turned every way about z, spread through a block of space and
// seen from so far that each covers a few pixels: most of their edges are at a width where the renderer draws them
// see-through, several over each other in a pixel, and next to nothing is hidden for the culling to leave out.
inline Scene small_parts() {
    Scene s;
    s.name = "small parts far away";
    s.meshes.resize(2);
    s.meshes[0].color = {0.55f, 0.55f, 0.58f};
    s.meshes[1].color = {0.6f, 0.35f, 0.1f};
    constexpr int kLong = 64, kDeep = 44, kHigh = 40; // a part a metre, each somewhere in its own cubic metre
    uint32_t state = 1;
    auto number = [&] { // 0..1, the next of a fixed sequence
        state = state * 1664525u + 1013904223u;
        return float(state >> 16) / 65536.0f;
    };
    for (int k = 0; k < kHigh; ++k)
        for (int j = 0; j < kDeep; ++j)
            for (int i = 0; i < kLong; ++i) {
                const float x = float(i) - kLong * 0.5f + 0.7f * number(),
                            y = float(j) - kDeep * 0.5f + 0.7f * number();
                const Vec3 at{x, y, float(k) + 0.7f * number()};
                const float size = 0.12f + 0.16f * number(), turn = 6.2831853f * number();
                if ((i + j + k) % 2)
                    s.meshes[0].box(at, {size * std::cos(turn), size * std::sin(turn), 0},
                                    {-size * std::sin(turn), size * std::cos(turn), 0}, {0, 0, size});
                else
                    s.meshes[1].turned(at, {{size * 0.7f, 0.0f}, {size * 0.7f, size}}, 6);
            }
    s.at_rest = {{34, -84, 52}, {0, 0, 19}, 40.0f};
    return s;
}

constexpr int kScenes = 5;
inline Scene make(int index) {
    return index == 0   ? short_edges()
           : index == 1 ? dense_lines()
           : index == 2 ? hidden_lines()
           : index == 3 ? mixed()
                        : small_parts();
}

// The scene as a GLB: a node, a mesh and a material for each of its colours.
inline std::vector<unsigned char> glb(const Scene &scene) {
    std::vector<unsigned char> bin;
    std::string nodes, meshes, materials, views, accessors, roots;
    auto text = [](const char *format, auto... values) {
        char line[400];
        std::snprintf(line, sizeof line, format, values...);
        return std::string(line);
    };
    for (size_t i = 0; i < scene.meshes.size(); ++i) {
        const Mesh &m = scene.meshes[i];
        const char *comma = i ? "," : "";
        const int k = int(i);
        Vec3 lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
        for (size_t c = 0; c < m.positions.size(); ++c) {
            lo[c % 3] = std::min(lo[c % 3], m.positions[c]);
            hi[c % 3] = std::max(hi[c % 3], m.positions[c]);
        }
        const size_t at = bin.size(), points = m.positions.size() * 4, list = m.indices.size() * 4;
        bin.resize(at + points + list);
        std::memcpy(bin.data() + at, m.positions.data(), points);
        std::memcpy(bin.data() + at + points, m.indices.data(), list);
        roots += text("%s%d", comma, k);
        nodes += text("%s{\"mesh\":%d}", comma, k);
        meshes += text("%s{\"primitives\":[{\"attributes\":{\"POSITION\":%d},\"indices\":%d,\"material\":%d}]}", comma,
                       2 * k, 2 * k + 1, k);
        materials += text("%s{\"pbrMetallicRoughness\":{\"baseColorFactor\":[%g,%g,%g,1]}}", comma, double(m.color[0]),
                          double(m.color[1]), double(m.color[2]));
        views += text("%s{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu},"
                      "{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu}",
                      comma, at, points, at + points, list);
        accessors += text("%s{\"bufferView\":%d,\"componentType\":5126,\"count\":%zu,\"type\":\"VEC3\","
                          "\"min\":[%.9g,%.9g,%.9g],\"max\":[%.9g,%.9g,%.9g]},",
                          comma, 2 * k, m.positions.size() / 3, double(lo[0]), double(lo[1]), double(lo[2]),
                          double(hi[0]), double(hi[1]), double(hi[2]));
        accessors += text("{\"bufferView\":%d,\"componentType\":5125,\"count\":%zu,\"type\":\"SCALAR\"}", 2 * k + 1,
                          m.indices.size());
    }
    std::string json = "{\"asset\":{\"version\":\"2.0\"},\"scene\":0,\"scenes\":[{\"nodes\":[" + roots +
                       "]}],\"nodes\":[" + nodes + "],\"meshes\":[" + meshes + "],\"materials\":[" + materials +
                       "],\"buffers\":[{\"byteLength\":" + std::to_string(bin.size()) + "}],\"bufferViews\":[" + views +
                       "],\"accessors\":[" + accessors + "]}";
    json.resize((json.size() + 3) / 4 * 4, ' ');
    std::vector<unsigned char> out;
    out.reserve(28 + json.size() + bin.size());
    auto put = [&](uint32_t v) {
        for (int shift = 0; shift < 32; shift += 8)
            out.push_back(static_cast<unsigned char>(v >> shift));
    };
    for (const uint32_t v :
         {0x46546C67u, 2u, uint32_t(28 + json.size() + bin.size()), uint32_t(json.size()), 0x4E4F534Au})
        put(v);
    out.insert(out.end(), json.begin(), json.end());
    put(uint32_t(bin.size()));
    put(0x004E4942u);
    out.insert(out.end(), bin.begin(), bin.end());
    return out;
}

} // namespace cost_scenes
