// adacpp_render_ocean_demo: the ocean environment (effects.h OceanDesc) on a synthetic jacket (four legs and
// their bracing standing on the seabed 32 m down, a deck above the sea), rendered headless to PNG stills and
// timed. Not real model data -- a stand-in with the properties the ocean needs to show off: steel above, in
// and below the water.
//
//   adacpp_render_ocean_demo <out_dir> [--size WxH] [--bench N] [--backend B] [--only NAME[,NAME...]]
//                            [--clip SECONDS] [--fps N] [--from SECOND]
//
// Writes <out_dir>/<name>.png for every view in main() and, with --bench, prints each one's mean frame time
// (ms). --only keeps the views whose name starts with one of the given ones. --clip writes <name>-0000.png and so on
// instead, the pictures of a film that long.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include "glb_scene.h"
#include "native_device.h"
#include "renderer.h"

using namespace adacpp::render;

namespace {

using Vec = std::array<float, 3>;

struct Mesh {
    std::vector<float> positions, normals;
    std::vector<uint32_t> indices;
};

Mesh box(float x0, float y0, float z0, float x1, float y1, float z1) {
    Mesh m;
    auto quad = [&](Vec o, Vec u, Vec v, Vec n) {
        const uint32_t b = uint32_t(m.positions.size() / 3);
        for (int c = 0; c < 4; ++c) {
            const float a = (c == 1 || c == 2) ? 1.0f : 0.0f, d = c >= 2 ? 1.0f : 0.0f;
            for (int k = 0; k < 3; ++k) {
                m.positions.push_back(o[k] + a * u[k] + d * v[k]);
                m.normals.push_back(n[k]);
            }
        }
        m.indices.insert(m.indices.end(), {b, b + 1, b + 2, b, b + 2, b + 3});
    };
    const float dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
    quad({x0, y0, z1}, {dx, 0, 0}, {0, dy, 0}, {0, 0, 1});
    quad({x0, y1, z0}, {dx, 0, 0}, {0, -dy, 0}, {0, 0, -1});
    quad({x0, y0, z0}, {dx, 0, 0}, {0, 0, dz}, {0, -1, 0});
    quad({x1, y1, z0}, {-dx, 0, 0}, {0, 0, dz}, {0, 1, 0});
    quad({x1, y0, z0}, {0, dy, 0}, {0, 0, dz}, {1, 0, 0});
    quad({x0, y1, z0}, {0, -dy, 0}, {0, 0, dz}, {-1, 0, 0});
    return m;
}

Vec cross(const Vec &a, const Vec &b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

Vec unit(Vec v) {
    const float l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    return {v[0] / l, v[1] / l, v[2] / l};
}

// A tube from `p` to `q`, radius r, capped (a leg or a brace).
Mesh tube(Vec p, Vec q, float r, uint32_t n = 24) {
    const Vec d = unit({q[0] - p[0], q[1] - p[1], q[2] - p[2]});
    const Vec u = unit(cross(std::fabs(d[2]) < 0.9f ? Vec{0, 0, 1} : Vec{1, 0, 0}, d));
    const Vec v = cross(d, u);
    Mesh m;
    // cap: 0 = the wall, else the sign of the cap's normal along d.
    auto rim = [&](const Vec &c, uint32_t i, float cap) {
        const float a = 2.0f * 3.14159265f * float(i) / float(n);
        for (int k = 0; k < 3; ++k) {
            const float out = std::cos(a) * u[k] + std::sin(a) * v[k];
            m.positions.push_back(c[k] + r * out);
            m.normals.push_back(cap != 0.0f ? cap * d[k] : out);
        }
    };
    for (uint32_t i = 0; i <= n; ++i) {
        rim(p, i, 0);
        rim(q, i, 0);
    }
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t a = i * 2;
        m.indices.insert(m.indices.end(), {a, a + 2, a + 3, a, a + 3, a + 1});
    }
    for (float side : {-1.0f, 1.0f}) {
        const Vec &c = side > 0 ? q : p;
        const uint32_t o = uint32_t(m.positions.size() / 3);
        for (int k = 0; k < 3; ++k) {
            m.positions.push_back(c[k]);
            m.normals.push_back(side * d[k]);
        }
        for (uint32_t i = 0; i <= n; ++i)
            rim(c, i, side);
        for (uint32_t i = 0; i < n; ++i)
            if (side > 0)
                m.indices.insert(m.indices.end(), {o, o + 1 + i, o + 2 + i});
            else
                m.indices.insert(m.indices.end(), {o, o + 2 + i, o + 1 + i});
    }
    return m;
}

void add(Renderer &r, const Mesh &m, std::array<float, 4> color, float metal, float rough, uint32_t floating = 0) {
    GeometryDesc g;
    g.positions = m.positions.data();
    g.vertex_count = m.positions.size() / 3;
    g.normals = m.normals.data();
    g.indices = m.indices.data();
    g.index_count = m.indices.size();
    const uint32_t inst = r.add_instance(r.add_geometry(g));
    InstanceDesc d;
    d.color = color;
    d.metalness = metal;
    d.roughness = rough;
    d.flags |= kClipped | kCapped; // for the cutaway that cuts the steel too
    r.set_instance(inst, d);
    r.set_instance_floating(inst, floating);
}

// Four legs from the seabed (z = -32) to the deck (z = +12), X bracing in three bays on every face with a
// horizontal frame between the bays, two conductors, and a deck with a module and a crane: a small,
// unmistakably offshore silhouette that straddles z = 0.
void build_jacket(Renderer &r) {
    const std::array<float, 4> yellow{0.75f, 0.6f, 0.08f, 1}, grey{0.55f, 0.55f, 0.58f, 1};
    const std::array<float, 4> white{0.72f, 0.73f, 0.74f, 1}, red{0.6f, 0.08f, 0.05f, 1};
    const float half = 9.0f, bays[] = {-32.0f, -18.0f, -4.0f, 10.0f};
    const float corner[4][2] = {{-half, -half}, {half, -half}, {half, half}, {-half, half}};
    auto at = [&](int i, float z) { return Vec{corner[i % 4][0], corner[i % 4][1], z}; };
    for (int i = 0; i < 4; ++i) {
        add(r, tube(at(i, -32.0f), at(i, 12.0f), 0.7f, 32), yellow, 0.2f, 0.45f);
        for (int b = 0; b < 3; ++b) {
            add(r, tube(at(i, bays[b]), at(i + 1, bays[b + 1]), 0.32f), yellow, 0.2f, 0.45f);
            add(r, tube(at(i + 1, bays[b]), at(i, bays[b + 1]), 0.32f), yellow, 0.2f, 0.45f);
            add(r, tube(at(i, bays[b + 1]), at(i + 1, bays[b + 1]), 0.3f), yellow, 0.2f, 0.45f);
        }
    }
    for (float x : {-1.5f, 1.5f})
        add(r, tube({x, 0, -32.0f}, {x, 0, 12.0f}, 0.4f), red, 0.1f, 0.5f);
    add(r, box(-11.0f, -11.0f, 12.0f, 11.0f, 11.0f, 13.0f), grey, 0.1f, 0.6f);
    add(r, box(-8.0f, -4.0f, 13.0f, 2.0f, 8.0f, 18.0f), white, 0.0f, 0.8f);
    add(r, tube({7.0f, -7.0f, 13.0f}, {7.0f, -7.0f, 20.0f}, 0.6f), yellow, 0.2f, 0.45f);
    add(r, tube({7.0f, -7.0f, 19.5f}, {16.0f, -14.0f, 26.0f}, 0.35f), yellow, 0.2f, 0.45f);
}

// A floating platform: two pontoons 18 m down, four columns, braces under water and up through it, and a deck.
void build_semi(Renderer &r) {
    const std::array<float, 4> yellow{0.75f, 0.6f, 0.08f, 1}, grey{0.55f, 0.55f, 0.58f, 1};
    const std::array<float, 4> white{0.72f, 0.73f, 0.74f, 1}, red{0.6f, 0.08f, 0.05f, 1};
    for (float y : {-22.0f, 22.0f}) {
        add(r, box(-32.0f, y - 6.0f, -18.0f, 32.0f, y + 6.0f, -11.0f), red, 0.1f, 0.5f, 1);
        for (float x : {-22.0f, 22.0f})
            add(r, tube({x, y, -12.0f}, {x, y, 16.0f}, 4.5f, 48), yellow, 0.2f, 0.45f, 1);
    }
    for (float x : {-22.0f, 22.0f})
        add(r, tube({x, -22.0f, -8.0f}, {x, 22.0f, -8.0f}, 1.0f), yellow, 0.2f, 0.45f, 1);
    for (float y : {-22.0f, 22.0f})
        for (float side : {-1.0f, 1.0f})
            add(r, tube({side * 18.0f, y, -8.0f}, {side * 2.0f, y, 16.0f}, 0.8f), yellow, 0.2f, 0.45f, 1);
    add(r, box(-29.0f, -29.0f, 16.0f, 29.0f, 29.0f, 20.0f), grey, 0.1f, 0.6f, 1);
    add(r, box(-24.0f, -14.0f, 20.0f, 2.0f, 20.0f, 32.0f), white, 0.0f, 0.8f, 1);
    add(r, tube({18.0f, -20.0f, 20.0f}, {18.0f, -20.0f, 34.0f}, 1.2f), yellow, 0.2f, 0.45f, 1);
    add(r, tube({18.0f, -20.0f, 33.0f}, {42.0f, -34.0f, 48.0f}, 0.7f), yellow, 0.2f, 0.45f, 1);
}

// A square bar of width `w` from `p` to `q`, level at its sides.
Mesh bar(Vec p, Vec q, float w) {
    const Vec d = unit({q[0] - p[0], q[1] - p[1], q[2] - p[2]});
    const Vec u = unit(cross(std::fabs(d[2]) < 0.99f ? Vec{0, 0, 1} : Vec{0, 1, 0}, d));
    const Vec v = cross(d, u);
    Mesh m;
    for (int side = 0; side < 6; ++side) {
        const Vec &out = side < 2 ? u : side < 4 ? v : d;
        const Vec &a = side < 2 ? v : side < 4 ? d : u, &b = side < 2 ? d : side < 4 ? u : v;
        const float sign = side % 2 ? -1.0f : 1.0f;
        const uint32_t o = uint32_t(m.positions.size() / 3);
        for (int i = 0; i < 4; ++i) {
            const float s = (i == 1 || i == 2 ? 0.5f : -0.5f), t = (i > 1 ? 0.5f : -0.5f);
            for (int k = 0; k < 3; ++k) {
                const auto part = [&](const Vec &axis, float amount) {
                    return &axis == &d ? (amount > 0 ? q[k] : p[k]) : amount * w * axis[k];
                };
                float at = part(a, s) + part(b, t);
                at += &out == &d ? (sign > 0 ? q[k] : p[k]) : 0.5f * sign * w * out[k];
                m.positions.push_back(at);
                m.normals.push_back(sign * out[k]);
            }
        }
        if (sign > 0)
            m.indices.insert(m.indices.end(), {o, o + 1, o + 2, o, o + 2, o + 3});
        else
            m.indices.insert(m.indices.end(), {o, o + 2, o + 1, o, o + 3, o + 2});
    }
    return m;
}

// A floating hull of square white columns on a ring of pontoons, with a deck of yellow trusses on top.
void build_hull(Renderer &r) {
    const std::array<float, 4> yellow{0.75f, 0.52f, 0.03f, 1}, white{0.74f, 0.75f, 0.74f, 1};
    const std::array<float, 4> grey{0.5f, 0.52f, 0.54f, 1};
    const float a = 28.0f;
    for (float s : {-a, a}) {
        add(r, box(-a - 6.0f, s - 6.0f, -20.0f, a + 6.0f, s + 6.0f, -12.0f), white, 0.0f, 0.5f, 1);
        add(r, box(s - 6.0f, -a + 6.0f, -20.0f, s + 6.0f, a - 6.0f, -12.0f), white, 0.0f, 0.5f, 1);
        for (float t : {-a, a})
            add(r, box(s - 6.0f, t - 6.0f, -12.0f, s + 6.0f, t + 6.0f, 15.0f), white, 0.0f, 0.5f, 1);
    }
    const float low = 16.0f, high = 25.0f, end = 35.0f, bay = 10.0f;
    auto beam = [&](Vec p, Vec q, float w) { add(r, bar(p, q, w), yellow, 0.0f, 0.5f, 1); };
    for (int way = 0; way < 2; ++way) {
        auto at = [&](float along, float across, float z) {
            return way ? Vec{across, along, z} : Vec{along, across, z};
        };
        for (float across : {-a, -a / 3.0f, a / 3.0f, a}) {
            for (float z : {low, high})
                beam(at(-end, across, z), at(end, across, z), 1.0f);
            for (int i = 0; i <= 7; ++i) {
                const float x = -end + bay * float(i);
                beam(at(x, across, low), at(x, across, high), 0.7f);
                if (i < 7)
                    beam(at(x, across, i % 2 ? low : high), at(x + bay, across, i % 2 ? high : low), 0.6f);
            }
        }
    }
    add(r, box(-end, -end, high + 0.5f, end, end, high + 0.8f), grey, 0.0f, 0.6f, 1);
    add(r, box(-24.0f, -10.0f, high + 0.8f, 4.0f, 22.0f, high + 11.0f), white, 0.0f, 0.6f, 1);
}

bool save(const std::filesystem::path &path, std::vector<uint8_t> rgba, uint32_t w, uint32_t h) {
    if (!stbi_write_png(path.string().c_str(), int(w), int(h), 4, rgba.data(), int(w * 4))) {
        std::fprintf(stderr, "failed to write %s\n", path.string().c_str());
        return false;
    }
    return true;
}

double time_frames(Renderer &r, NativeDevice &dev, OffscreenTarget &t, uint32_t w, uint32_t h, int n,
                   double t0 = 10.0) {
    r.render(t.view(), w, h);
    dev.wait_idle();
    const auto start = std::chrono::steady_clock::now();
    for (int f = 0; f < n; ++f) {
        r.set_time(t0 + f / 60.0);
        r.render(t.view(), w, h);
        dev.wait_idle();
    }
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / n;
}

// A picture: a camera, and what differs from the common sea state and sky.
struct View {
    const char *name;
    Vec eye, target;
    float fov;
    std::function<void(OceanDesc &)> ocean;
    std::function<void(AppearanceDesc &)> look = {};
    double time = 10.0;
    int model = 0; // 0 the jacket, 1 the floating platform, 2 the floating hull
};

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "usage: %s <out_dir> [--size WxH] [--bench N] [--backend B] [--only NAME[,NAME...]]\n"
                     "       [--clip SECONDS] [--fps N] [--from SECOND]\n",
                     argv[0]);
        return 2;
    }
    const std::filesystem::path out = argv[1];
    uint32_t w = 1280, h = 720;
    int bench = 0;
    std::string backend = "auto", only;
    double clip = 0.0, fps = 25.0, from = -1.0; // `from` below 0: the view's own time
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--size" && i + 1 < argc) {
            char *rest = nullptr;
            w = uint32_t(std::strtoul(argv[++i], &rest, 10));
            h = *rest == 'x' ? uint32_t(std::strtoul(rest + 1, nullptr, 10)) : 0;
            if (w == 0 || h == 0) {
                std::fprintf(stderr, "--size takes WxH, not '%s'\n", argv[i]);
                return 2;
            }
        } else if (a == "--bench" && i + 1 < argc)
            bench = int(std::strtol(argv[++i], nullptr, 10));
        else if (a == "--backend" && i + 1 < argc)
            backend = argv[++i];
        else if (a == "--only" && i + 1 < argc)
            only = argv[++i];
        else if (a == "--clip" && i + 1 < argc)
            clip = std::strtod(argv[++i], nullptr);
        else if (a == "--fps" && i + 1 < argc)
            fps = std::strtod(argv[++i], nullptr);
        else if (a == "--from" && i + 1 < argc)
            from = std::strtod(argv[++i], nullptr);
    }
    if (!(fps > 0.0)) {
        std::fprintf(stderr, "--fps takes a number above 0\n");
        return 2;
    }
    auto wanted = [&](const std::string &name) {
        if (only.empty())
            return true;
        for (size_t at = 0; at < only.size();) {
            const size_t end = std::min(only.find(',', at), only.size());
            if (end > at && name.compare(0, end - at, only, at, end - at) == 0)
                return true;
            at = end + 1;
        }
        return false;
    };
    // From a boat off the platform's corner, close to one leg, and from a helicopter.
    const Vec boat{24.0f, -30.0f, 9.0f}, boat_at{0.0f, 0.0f, -3.0f};
    const Vec leg{17.0f, -21.0f, 11.0f}, leg_at{8.0f, -8.0f, -3.0f};
    const Vec above{60.0f, -60.0f, 55.0f}, above_at{0.0f, 0.0f, 0.0f};
    // Looking level into the cutaway, down on it, and from a diver under the surface.
    const Vec side{6.0f, -52.0f, -9.0f}, side_at{0.0f, 0.0f, -13.0f};
    const Vec top{28.0f, -42.0f, 30.0f}, top_at{0.0f, 0.0f, -11.0f};
    const Vec diver{17.0f, -24.0f, -7.0f}, diver_at{0.0f, 0.0f, -13.0f};
    // Onto the platform's shadow on the water, and level at it for its reflection.
    const Vec lee{10.0f, -62.0f, 36.0f}, lee_at{-9.0f, -9.0f, 0.0f};
    const Vec level{26.0f, -62.0f, 6.0f}, level_at{0.0f, 0.0f, 3.0f};
    const Vec semi{70.0f, -120.0f, 16.0f}, semi_at{0.0f, 0.0f, 8.0f};
    auto calm = [](OceanDesc &o) {
        o.wind_speed = 3.0f;
        o.swell_hs = 0.2f;
    };
    auto cut = [](OceanDesc &o) { o.cutaway = true; };
    auto broken = [](AppearanceDesc &a) {
        a.cloud_cover = 0.5f;
        a.cloud_cover_high = 0.4f;
    };
    auto rough = [](OceanDesc &o) {
        o.wind_speed = 17.0f;
        o.swell_hs = 3.5f;
        o.swell_period = 11.0f;
    };
    auto fresh = [](OceanDesc &o) {
        o.wind_speed = 12.0f;
        o.swell_hs = 2.0f;
    };
    auto storm = [](OceanDesc &o) {
        o.wind_speed = 26.0f;
        o.swell_hs = 8.0f;
        o.swell_period = 13.0f;
        o.patch_size = 760.0f;
    };
    auto grey_sky = [](AppearanceDesc &a) {
        a.cloud_cover = 0.9f;
        a.cloud_cover_high = 0.6f;
    };
    const View views[] = {
        {"off-boat", boat, boat_at, 50, [](OceanDesc &o) { o.enabled = false; }},
        {"boat", boat, boat_at, 50, {}},
        {"boat-opaque", boat, boat_at, 50, [](OceanDesc &o) { o.transparent = false; }},
        {"boat-high", boat, boat_at, 50, [](OceanDesc &o) { o.quality = OceanQuality::High; }},
        {"boat-green", boat, boat_at, 50, [](OceanDesc &o) { o.water_color = {0.045f, 0.085f, 0.07f}; }},
        {"leg", leg, leg_at, 50, {}},
        {"leg-clear", leg, leg_at, 50, [](OceanDesc &o) { o.clarity = 50.0f; }},
        {"leg-murky", leg, leg_at, 50, [](OceanDesc &o) { o.clarity = 8.0f; }},
        {"above", above, above_at, 45, {}},
        {"above-high", above, above_at, 45, [](OceanDesc &o) { o.quality = OceanQuality::High; }},
        {"cut-side", side, side_at, 50, cut},
        {"cut-top", top, top_at, 50, cut},
        {"cut-high", top, top_at, 50,
         [](OceanDesc &o) {
             o.cutaway = true;
             o.quality = OceanQuality::High;
         }},
        {"cut-steel", side, side_at, 50,
         [](OceanDesc &o) {
             o.cutaway = o.cutaway_steel = true;
             o.cutaway_position = 0.45f;
         }},
        {"cut-x", top, top_at, 50,
         [](OceanDesc &o) {
             o.cutaway = true;
             o.cutaway_direction = OceanCut::X;
         }},
        {"diver", diver, diver_at, 60, {}},
        {"diver-up", diver, {6.0f, -6.0f, 1.0f}, 60, {}},
        {"diver-nobed", diver, diver_at, 60, [](OceanDesc &o) { o.seabed = false; }},
        {"shadow", lee, lee_at, 50, {}},
        {"shadow-off", lee, lee_at, 50, [](OceanDesc &o) { o.shadows = false; }},
        {"mirror-calm", level, level_at, 50, calm},
        {"mirror", level, level_at, 50, {}},
        {"mirror-high", level, level_at, 50, [](OceanDesc &o) { o.quality = OceanQuality::High; }},
        {"mirror-off", level, level_at, 50, [](OceanDesc &o) { o.reflections = false; }},
        // Out to the horizon: from a ship's bridge, from a helicopter, and from far too high up.
        {"far-bridge", {0.0f, -400.0f, 40.0f}, {0.0f, 0.0f, 20.0f}, 50, {}},
        {"far-helicopter", {0.0f, -2500.0f, 600.0f}, {0.0f, 0.0f, 0.0f}, 50, {}},
        {"far-plane", {0.0f, -20000.0f, 10000.0f}, {0.0f, 30000.0f, 0.0f}, 50, {}},
        {"far-orbit", {0.0f, -300000.0f, 300000.0f}, {0.0f, 900000.0f, 0.0f}, 50, {}},
        {"storm",
         {60.0f, -160.0f, 30.0f},
         {0.0f, 0.0f, 5.0f},
         50,
         [](OceanDesc &o) {
             o.wind_speed = 28.0f;
             o.swell_hs = 9.0f;
             o.swell_period = 14.0f;
             o.patch_size = 760.0f;
         }},
        // The sea around a platform on a calm day, in a fresh wind and in a storm, as from a neighbour's deck.
        {"sea-calm", {30.0f, -64.0f, 34.0f}, {0.0f, 0.0f, 0.0f}, 45, calm, broken},
        {"sea-fresh", {44.0f, -70.0f, 42.0f}, {-4.0f, 4.0f, 0.0f}, 45, fresh, grey_sky},
        {"sea-storm", {44.0f, -76.0f, 32.0f}, {-4.0f, 4.0f, 4.0f}, 50, storm, grey_sky},
        {"sea-storm-low", {50.0f, -60.0f, 14.0f}, {0.0f, 0.0f, 6.0f}, 50, storm, grey_sky},
        {"sea-storm-semi", {90.0f, -140.0f, 22.0f}, {0.0f, 0.0f, 8.0f}, 45, storm, grey_sky, 10.0, 1},
        // Spray, some seconds apart.
        {"spray-a", {50.0f, -60.0f, 14.0f}, {0.0f, 0.0f, 6.0f}, 40, storm, grey_sky, 10.8},
        {"spray-b", {50.0f, -60.0f, 14.0f}, {0.0f, 0.0f, 6.0f}, 40, storm, grey_sky, 11.6},
        {"spray-c", {50.0f, -60.0f, 14.0f}, {0.0f, 0.0f, 6.0f}, 40, storm, grey_sky, 12.4},
        {"spray-semi-a", {90.0f, -110.0f, 22.0f}, {0.0f, 0.0f, 8.0f}, 40, storm, grey_sky, 10.8, 1},
        {"spray-semi-b", {90.0f, -110.0f, 22.0f}, {0.0f, 0.0f, 8.0f}, 40, storm, grey_sky, 11.6, 1},
        {"spray-semi-c", {90.0f, -110.0f, 22.0f}, {0.0f, 0.0f, 8.0f}, 40, storm, grey_sky, 12.4, 1},
        // The water that piles up against a wide column, and the free wave.
        {"pile", {-62.0f, -52.0f, 13.0f}, {-19.0f, -20.0f, 4.0f}, 40, storm, grey_sky, 6.2, 1},
        {"pile-free", {-62.0f, -52.0f, 13.0f}, {-19.0f, -20.0f, 4.0f}, 40, [&](OceanDesc &o) { storm(o); o.structure_foam = 0.0f; }, grey_sky, 6.2, 1},
        // From where the waves come from.
        {"spray-hit-a", {-62.0f, -66.0f, 15.0f}, {-8.0f, -8.0f, 7.0f}, 45, storm, grey_sky, 9.4, 1},
        {"spray-hit-b", {-62.0f, -66.0f, 15.0f}, {-8.0f, -8.0f, 7.0f}, 45, storm, grey_sky, 10.8, 1},
        // At slender braces, from both sides.
        {"spray-brace-a", {-30.0f, -56.0f, 9.0f}, {-2.0f, -20.0f, 4.0f}, 45, storm, grey_sky, 9.0, 1},
        {"spray-brace-b", {30.0f, 62.0f, 10.0f}, {0.0f, 20.0f, 4.0f}, 45, storm, grey_sky, 11.0, 1},
        {"boat-nobed", boat, boat_at, 50, [](OceanDesc &o) { o.seabed = false; }},
        // The foam where the waves break on the legs: close, from above and in a rough sea, and without it.
        {"foam-leg", leg, leg_at, 50, [](OceanDesc &o) { o.quality = OceanQuality::High; }},
        {"foam-off", leg, leg_at, 50,
         [](OceanDesc &o) {
             o.quality = OceanQuality::High;
             o.structure_foam = 0.0f;
         }},
        {"foam-above", {36.0f, -44.0f, 34.0f}, {4.0f, -4.0f, 0.0f}, 45, {}},
        {"foam-rough", {30.0f, -36.0f, 9.0f}, {0.0f, 0.0f, 2.0f}, 55, rough},
        {"foam-calm", leg, leg_at, 50, calm},
        // Steel the waves have been over: a leg, the same dry, and the floating platform's columns.
        {"wet-leg", {21.0f, -27.0f, 3.5f}, {11.0f, -11.0f, 1.5f}, 40, rough},
        {"wet-off",
         {21.0f, -27.0f, 3.5f},
         {11.0f, -11.0f, 1.5f},
         40,
         [&](OceanDesc &o) {
             rough(o);
             o.wetness = 0.0f;
         }},
        {"wet-day", {21.0f, -27.0f, 3.5f}, {11.0f, -11.0f, 1.5f}, 40, {}},
        {"wet-calm", {21.0f, -27.0f, 3.5f}, {11.0f, -11.0f, 1.5f}, 40, calm},
        {"wet-semi", {44.0f, -62.0f, 9.0f}, {16.0f, -20.0f, 4.0f}, 45, rough, broken, 14.0, 1},
        // Painted steel, dry and wet: the hull in a storm from far and near, below its deck, and on a fine day.
        {"hull-storm", {105.0f, -120.0f, 19.0f}, {0.0f, 0.0f, 10.0f}, 45, storm, grey_sky, 8.0, 2},
        {"hull-column", {62.0f, -78.0f, 14.0f}, {27.0f, -27.0f, 6.0f}, 45, storm, grey_sky, 8.0, 2},
        {"hull-under", {48.0f, -56.0f, 9.0f}, {0.0f, 0.0f, 17.0f}, 55, rough, grey_sky, 8.0, 2},
        {"hull-day", {105.0f, -120.0f, 25.0f}, {0.0f, 0.0f, 10.0f}, 45, {}, broken, 8.0, 2},
        {"hull-near", {44.0f, -52.0f, 10.0f}, {30.0f, -30.0f, 7.0f}, 50, {}, broken, 8.0, 2},
        // Clouds: over the horizon, over the platform, down on their shadows, in the evening, under a grey sky.
        {"clouds-far", {0.0f, -400.0f, 40.0f}, {0.0f, 0.0f, 90.0f}, 60, {}, broken},
        {"clouds-few",
         {0.0f, -400.0f, 40.0f},
         {0.0f, 0.0f, 90.0f},
         60,
         {},
         [](AppearanceDesc &a) { a.cloud_cover = 0.25f; }},
        {"clouds-thin",
         {0.0f, -400.0f, 40.0f},
         {0.0f, 0.0f, 90.0f},
         60,
         {},
         [](AppearanceDesc &a) { a.cloud_cover_high = 0.6f; }},
        {"clouds-boat", {40.0f, -60.0f, 5.0f}, {0.0f, 0.0f, 22.0f}, 60, {}, broken},
        {"clouds-calm", {0.0f, -160.0f, 12.0f}, {0.0f, 0.0f, 6.0f}, 60, calm, broken},
        {"clouds-above", {0.0f, -2500.0f, 900.0f}, {0.0f, 0.0f, 0.0f}, 50, {}, broken},
        {"clouds-evening",
         {0.0f, -400.0f, 40.0f},
         {200.0f, 0.0f, 90.0f},
         60,
         {},
         [](AppearanceDesc &a) {
             a.cloud_cover = 0.45f;
             a.cloud_cover_high = 0.5f;
             a.sun_elevation = 0.12f;
         }},
        {"clouds-grey",
         {0.0f, -400.0f, 40.0f},
         {0.0f, 0.0f, 90.0f},
         60,
         {},
         [](AppearanceDesc &a) {
             a.cloud_cover = 0.6f;
             a.overcast = true;
         }},
        {"clouds-up", {17.0f, -24.0f, -7.0f}, {6.0f, -6.0f, 1.0f}, 60, calm, broken},
        // The floating platform on the waves, some seconds apart; held still; and in an ordinary sea.
        {"float-a", semi, semi_at, 45, rough, broken, 10.0, 1},
        {"float-b", semi, semi_at, 45, rough, broken, 14.0, 1},
        {"float-c", semi, semi_at, 45, rough, broken, 18.0, 1},
        {"float-still", semi, semi_at, 45,
         [&](OceanDesc &o) {
             rough(o);
             o.motion = 0.0f;
         },
         broken, 10.0, 1},
        {"float-day", {58.0f, -72.0f, 14.0f}, {4.0f, -4.0f, 4.0f}, 50, {}, broken, 10.0, 1},
        {"float-under", {8.0f, -46.0f, -9.0f}, {22.0f, 0.0f, -10.0f}, 60, calm, {}, 10.0, 1},
    };
    try {
        std::filesystem::create_directories(out);
        NativeDevice dev(backend);
        std::fprintf(stderr, "adapter: %s (%s)\n", dev.info().device.c_str(), dev.info().backend.c_str());
        Renderer jacket(dev.device(), OffscreenTarget::kFormat), platform(dev.device(), OffscreenTarget::kFormat),
            hull(dev.device(), OffscreenTarget::kFormat);
        build_jacket(jacket);
        build_semi(platform);
        build_hull(hull);
        PostSettings post;
        post.hdr = true;
        for (Renderer *r : {&jacket, &platform, &hull}) {
            r->set_presentation_mode(true);
            r->set_lighting(1.2f, 1.0f);
            r->set_post(post);
        }
        AppearanceDesc look;
        look.realistic = true;
        OffscreenTarget t(dev, w, h);

        for (const View &v : views) {
            if (!wanted(v.name))
                continue;
            Renderer &r = v.model == 2 ? hull : v.model == 1 ? platform : jacket;
            const Camera cam =
                look_at(v.eye.data(), v.target.data(), {0, 0, 1}, v.fov, float(w) / float(h), r.bounds());
            r.set_camera(cam.view.data(), cam.proj.data(), false);
            OceanDesc ocean;
            ocean.enabled = true;
            ocean.wind_speed = 9.0f;
            ocean.swell_hs = 1.2f;
            ocean.swell_period = 8.0f;
            if (v.ocean)
                v.ocean(ocean);
            r.set_ocean(ocean);
            AppearanceDesc sky = look;
            if (v.look)
                v.look(sky);
            r.set_appearance(sky);
            const int frames = int(std::lround(clip * fps));
            for (int i = 0; i < frames; ++i) {
                r.set_time((from >= 0.0 ? from : v.time) + i / fps);
                r.render(t.view(), w, h);
                char number[16];
                std::snprintf(number, sizeof(number), "-%04d.png", i);
                if (!save(out / (v.name + std::string(number)), t.read_rgba(), w, h))
                    return 1;
            }
            if (frames > 0)
                continue;
            r.set_time(v.time);
            r.render(t.view(), w, h);
            if (!save(out / (std::string(v.name) + ".png"), t.read_rgba(), w, h))
                return 1;
            if (bench > 0)
                std::fprintf(stderr, "%s: %.2f ms/frame over %d frames\n", v.name, time_frames(r, dev, t, w, h, bench),
                             bench);
        }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
