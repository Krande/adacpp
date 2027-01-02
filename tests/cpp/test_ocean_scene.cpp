// The ocean (effects.h OceanDesc, Renderer::set_ocean) needs a GPU: the FFT simulation's compute pipelines
// and the surface's render pipeline (ocean_shaders.h, ocean_gpu.h) are built and run for real, and the
// drawn image is read back and checked. Skips itself (exit code 77) on a machine with no adapter, like
// test_render_scene.cpp. Built and registered with ctest by src/render/CMakeLists.txt (pixi run -e render
// test-render).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <vector>

#include "glb_effects.h"
#include "effects_gpu.h"
#include "native_device.h"
#include "ocean_gpu.h"
#include "renderer.h"

using namespace adacpp::render;

namespace {

int failures = 0, checks = 0;

void check(bool ok, const char *what, int line) {
    ++checks;
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAILED line %d: %s\n", line, what);
    }
}
#define CHECK(cond) check((cond), #cond, __LINE__)

using Mat4 = std::array<float, 16>;
using Vec3 = std::array<float, 3>;

// A right-handed look-at view matrix (column-major, the convention set_camera/write_frame use: row 0 =
// world-space "right", row 1 = "up", row 2 = "-forward", translation = -R*eye). Lets the reflection test
// below use a grazing, off-axis camera -- the Stage's own top-down orthographic one is exactly on the
// mirror's axis, where a reflected point always lands on the SAME screen pixel as the real one (so a
// reflection can never be told apart from direct occlusion there; see that test's own comment).
Mat4 look_at(const Vec3 &eye, const Vec3 &target, const Vec3 &up) {
    auto sub = [](const Vec3 &a, const Vec3 &b) { return Vec3{a[0] - b[0], a[1] - b[1], a[2] - b[2]}; };
    auto norm = [](Vec3 v) {
        const float l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        return Vec3{v[0] / l, v[1] / l, v[2] / l};
    };
    auto cross = [](const Vec3 &a, const Vec3 &b) {
        return Vec3{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
    };
    auto dot = [](const Vec3 &a, const Vec3 &b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
    const Vec3 fwd = norm(sub(target, eye));
    const Vec3 right = norm(cross(fwd, up));
    const Vec3 up2 = cross(right, fwd);
    Mat4 m{};
    m[0] = right[0];
    m[4] = right[1];
    m[8] = right[2];
    m[1] = up2[0];
    m[5] = up2[1];
    m[9] = up2[2];
    m[2] = -fwd[0];
    m[6] = -fwd[1];
    m[10] = -fwd[2];
    m[12] = -dot(right, eye);
    m[13] = -dot(up2, eye);
    m[14] = dot(fwd, eye);
    m[15] = 1;
    return m;
}

// An OpenGL-convention perspective projection (set_camera remaps it to WebGPU's reversed-Z), as
// test_render_scene.cpp's own Stage::perspective derives it: square pixels (aspect baked in), vertical
// `fov_deg`.
Mat4 perspective_proj(float fov_deg, float aspect, float n, float f) {
    const float focal = 1.0f / std::tan(fov_deg * 3.14159265f / 360.0f);
    Mat4 proj{};
    proj[0] = focal / aspect;
    proj[5] = focal;
    proj[10] = (f + n) / (n - f);
    proj[11] = -1;
    proj[14] = 2 * f * n / (n - f);
    return proj;
}

float half_to_float(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 0 ? std::ldexp(float(m), -24) : std::ldexp(float(m + 1024), e - 25);
    return h & 0x8000 ? -v : v;
}

// A top-down orthographic view of the water from z = 10, as test_render_scene.cpp's own Stage: simple
// enough that "the ocean drew something" and "it keeps the model above the surface untouched" are a matter
// of reading a handful of pixels.
struct Stage {
    static constexpr uint32_t kSize = 128;
    Renderer r;
    OffscreenTarget target;
    float half;

    Stage(NativeDevice &dev, float half_extent)
        : r(dev.device(), OffscreenTarget::kFormat), target(dev, kSize, kSize), half(half_extent) {
        const Mat4 view{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, -10, 1};
        Mat4 proj{};
        proj[0] = 1.0f / half;
        proj[5] = 1.0f / half;
        proj[10] = -2.0f / 99.9f;
        proj[14] = -100.1f / 99.9f;
        proj[15] = 1;
        r.set_camera(view.data(), proj.data(), true);
        r.set_background(10 / 255.0f, 20 / 255.0f, 30 / 255.0f);
        r.set_presentation_mode(true); // what these tests draw is drawn in it alone
    }
    void draw() {
        r.render(target.view(), kSize, kSize);
    }
    std::array<int, 4> at(uint32_t px, uint32_t py) {
        const auto image = target.read_rgba();
        const uint8_t *c = &image[(size_t(py) * kSize + px) * 4];
        return {c[0], c[1], c[2], c[3]};
    }
    std::array<int, 4> center() {
        return at(kSize / 2, kSize / 2);
    }
};

void test_ocean_draws_and_animates(NativeDevice &dev) {
    Stage s(dev, 50.0f);
    s.draw();
    const auto bg = s.center();
    CHECK(bg[0] == 10 && bg[1] == 20 && bg[2] == 30); // nothing on: the plain background
    CHECK(!s.r.animating());

    EnvironmentDesc env;
    env.enabled = true; // isolates the ocean's own shading from set_ocean's environment auto-wiring
    s.r.set_environment(env);
    OceanDesc ocean;
    ocean.enabled = true;
    ocean.level_z = 0.0f;
    ocean.wind_speed = 10.0f;
    ocean.water_color = {0.02f, 0.3f, 0.4f}; // a saturated, unmistakable teal: not the grey background
    ocean.opacity = 1.0f;
    ocean.quality = OceanQuality::Low;
    s.r.set_ocean(ocean);
    CHECK(s.r.animating()); // it keeps redrawing while it is on
    s.r.set_time(0.0);
    s.draw();
    const auto on0 = s.center();
    CHECK(!(on0[0] == 10 && on0[1] == 20 && on0[2] == 30)); // the ocean drew over the background
    // Teal: green and blue well above red.
    CHECK(on0[1] > on0[0] + 5);
    CHECK(on0[2] > on0[0] + 5);

    // It animates: a later time looks different somewhere on the (necessarily choppy) surface, even
    // though the camera and the water colour did not change.
    bool any_pixel_moved = false;
    s.r.set_time(0.0);
    s.draw();
    const auto frame0 = s.target.read_rgba();
    s.r.set_time(3.0);
    s.draw();
    const auto frame1 = s.target.read_rgba();
    for (size_t i = 0; i < frame0.size() && !any_pixel_moved; ++i)
        any_pixel_moved = frame0[i] != frame1[i];
    CHECK(any_pixel_moved);

    ocean.enabled = false;
    s.r.set_ocean(ocean);
    CHECK(!s.r.animating());
    s.draw();
    CHECK(s.center()[0] == 10 && s.center()[1] == 20 && s.center()[2] == 30); // back to the plain background
}

// Both quality tiers build and draw without error (the FFT resolution / cascade count is baked into the
// WGSL per tier -- see ocean_gpu.cpp's expand()).
void test_quality_tiers(NativeDevice &dev) {
    for (OceanQuality q : {OceanQuality::Low, OceanQuality::High}) {
        Stage s(dev, 50.0f);
        OceanDesc ocean;
        ocean.enabled = true;
        ocean.quality = q;
        s.r.set_ocean(ocean);
        s.r.set_time(1.0);
        s.draw();
        const auto c = s.center();
        CHECK(!(c[0] == 10 && c[1] == 20 && c[2] == 30));
    }
}

// The largest increase in any one pixel's red channel from `before` to `after` (same camera, same scene,
// nothing else changed between the two draws that produced them): whether reflections being on moved any
// pixel's colour at all towards the plate's, wherever in the frame that turns out to land, with no need to
// classify a pixel as "water" / "sky" / "the plate's own silhouette" first.
int max_red_increase(const std::vector<uint8_t> &before, const std::vector<uint8_t> &after) {
    int best = 0;
    for (size_t i = 0; i < before.size(); i += 4) {
        const int d = int(after[i]) - int(before[i]);
        if (d > best)
            best = d;
    }
    return best;
}

// The planar reflection (OceanDesc::reflections): in both quality tiers a bright red plate held above and
// beyond the water's horizon moves some pixel's red channel up from where it was with reflections off. A grazing,
// off-axis camera is used, not the Stage's own top-down orthographic one: looking straight down the mirror's axis, a
// reflected point always lands on the exact same screen pixel as the real one (see look_at's own comment), so there
// everything the reflection could possibly show is already covered by the plate's own direct silhouette and the two can
// never be told apart. Also checks an EMPTY scene (no instances at all) with reflections on at High quality draws
// without crashing: the reflection pass's own cull sees zero opaque instances and must do nothing, not
// read past the end of an empty compacted-visible buffer.
void test_reflections_on_off_and_empty_scene(NativeDevice &dev) {
    Stage s(dev, 80.0f);
    // A grazing view from behind and above the origin, toward it and a little beyond.
    const Mat4 view = look_at({0, -25, 12}, {0, 0, 0}, {0, 0, 1});
    const Mat4 proj = perspective_proj(70.0f, 1.0f, 0.1f, 300.0f);
    s.r.set_camera(view.data(), proj.data(), false);

    // An unlit, double-sided red wall, elevated well above the water and beyond the origin (+y): a plain
    // vertical quad facing back toward the camera.
    const float plate[] = {-10, 20, 6, 10, 20, 6, 10, 20, 20, -10, 20, 20};
    const uint32_t plate_indices[] = {0, 1, 2, 0, 2, 3};
    GeometryDesc gd;
    gd.positions = plate;
    gd.vertex_count = 4;
    gd.indices = plate_indices;
    gd.index_count = 6;
    const uint32_t geometry = s.r.add_geometry(gd);
    const uint32_t instance = s.r.add_instance(geometry);
    InstanceDesc id;
    id.color = {1, 0, 0, 1};
    id.flags = kUnlit | kDoubleSided;
    s.r.set_instance(instance, id);

    OceanDesc ocean;
    ocean.enabled = true;
    ocean.level_z = 0.0f;
    ocean.quality = OceanQuality::High;
    ocean.reflections = false;
    s.r.set_ocean(ocean);
    s.r.set_time(0.0);
    s.draw();
    const auto off = s.target.read_rgba();

    ocean.reflections = true;
    s.r.set_ocean(ocean);
    s.draw();
    const auto on = s.target.read_rgba();
    CHECK(max_red_increase(off, on) > 10); // a solid margin: on genuinely reflects the plate somewhere

    // The wave simulation itself differs between quality tiers regardless of reflections, so this compares
    // Low-on against Low-off, not against the High-quality "off" above.
    ocean.quality = OceanQuality::Low;
    ocean.reflections = false;
    s.r.set_ocean(ocean);
    s.draw();
    const auto low_off = s.target.read_rgba();
    ocean.reflections = true;
    s.r.set_ocean(ocean);
    s.draw();
    const auto low_on = s.target.read_rgba();
    CHECK(max_red_increase(low_off, low_on) > 10);

    // An empty scene (the plate removed) with reflections on at High quality: the reflection pass's own
    // cull must handle zero opaque instances without reading past an empty compacted-visible buffer.
    s.r.remove_instance(instance);
    s.r.remove_geometry(geometry);
    ocean.quality = OceanQuality::High;
    s.r.set_ocean(ocean);
    s.draw(); // must not crash
    CHECK(true);
}

// A second set_ocean call, while the ocean is already enabled, must move the water: level_z is read
// fresh from OceanDesc every frame (Ocean::simulate -> write_ocean_uniform), with no "only on enable"
// gate anywhere in the path. Proven here without reflections or a grazing camera at all, with the
// Stage's own top-down orthographic view: a flat plate at z = 5 is occluded by the opaque pass when the
// water is below it (level_z = 0 < 5, the plate nearer the camera wins the depth test) and must become
// occluded BY the water once a later call raises the water above it (level_z = 7 > 5, the water surface
// is now the nearer one) -- the two states can only differ if the second set_ocean call's level_z
// actually reached this frame's draw.
void test_level_update_while_enabled_moves_the_water(NativeDevice &dev) {
    Stage s(dev, 50.0f);
    const float plate[] = {-10, -10, 5, 10, -10, 5, 10, 10, 5, -10, 10, 5};
    const uint32_t plate_indices[] = {0, 1, 2, 0, 2, 3};
    GeometryDesc gd;
    gd.positions = plate;
    gd.vertex_count = 4;
    gd.indices = plate_indices;
    gd.index_count = 6;
    const uint32_t geometry = s.r.add_geometry(gd);
    const uint32_t instance = s.r.add_instance(geometry);
    InstanceDesc id;
    id.color = {1, 0, 0, 1};
    id.flags = kUnlit | kDoubleSided;
    s.r.set_instance(instance, id);

    OceanDesc ocean;
    ocean.enabled = true;
    ocean.transparent = false; // hidden means hidden here: see-through water is tested below
    ocean.level_z = 0.0f;      // below the plate (z = 5): the plate wins the depth test, drawn opaquely first
    s.r.set_ocean(ocean);
    s.r.set_time(0.0);
    s.draw();
    const auto below = s.center(); // the plate's own red, not the water

    ocean.level_z = 7.0f; // above the plate (z = 5) but clear of the Stage's own camera (z = 10): an
                          // ordinary second call, same as a live UI change -- NOT a fresh enable
    s.r.set_ocean(ocean);
    s.draw();
    const auto above = s.center(); // the water, now nearer the camera than the plate, must occlude it

    CHECK(below[0] > 150 && below[1] < 50); // sanity: the plate really was visible (red) first
    CHECK(above[0] != below[0] || above[1] != below[1] || above[2] != below[2]); // the update moved it
    CHECK(above[1] > above[0]); // the water, teal-ish (its default colour), not the plate's red
}

// Regression for a bug where turning the ocean on in a host that had already called set_background
// (as every host does routinely, just to mirror its own scene's background colour) never got its auto sky/environment
// wiring: set_background used to mark env_touched_by_host, so set_ocean's guard treated that routine call as the host
// having deliberately taken over the environment, and silently left it disabled -- the ocean still drew (with its own
// water colour) but fully unlit, which is easy to miss visually against a dark background.
void test_ocean_enables_environment_after_routine_set_background(NativeDevice &dev) {
    Stage s(dev, 50.0f); // the constructor already calls set_background, like a real host does
    CHECK(!s.r.environment().enabled);
    OceanDesc ocean;
    ocean.enabled = true;
    s.r.set_ocean(ocean);
    CHECK(s.r.environment().enabled); // set_ocean's own auto-wiring must still have kicked in
    s.draw();                         // and must not crash with that environment now in play

    ocean.enabled = false;
    s.r.set_ocean(ocean);
    CHECK(!s.r.environment().enabled); // turning it off restores the no-environment default
}

// An unlit, double-sided quad.
uint32_t add_quad(Renderer &r, const std::array<float, 12> &corners, const std::array<float, 4> &color,
                  uint32_t flags = 0) {
    const uint32_t indices[] = {0, 1, 2, 0, 2, 3};
    GeometryDesc g;
    g.positions = corners.data();
    g.vertex_count = 4;
    g.indices = indices;
    g.index_count = 6;
    const uint32_t instance = r.add_instance(r.add_geometry(g));
    InstanceDesc d;
    d.color = color;
    d.flags = kUnlit | kDoubleSided | flags;
    r.set_instance(instance, d);
    return instance;
}

// The mean colour of the middle of the image.
std::array<double, 3> mean_center(const std::vector<uint8_t> &image, uint32_t size) {
    std::array<double, 3> sum{};
    int n = 0;
    for (uint32_t y = size / 2 - 8; y < size / 2 + 8; ++y)
        for (uint32_t x = size / 2 - 8; x < size / 2 + 8; ++x, ++n)
            for (int k = 0; k < 3; ++k)
                sum[k] += image[(size_t(y) * size + x) * 4 + k];
    for (double &c : sum)
        c /= n;
    return sum;
}

// How far a yellow plate `depth` metres under the water moves each channel from the open water's own colour.
std::array<double, 3> submerged_contrast(NativeDevice &dev, float depth, const OceanDesc &ocean) {
    std::array<std::array<double, 3>, 2> seen{};
    for (int with = 0; with < 2; ++with) {
        Stage s(dev, 20.0f);
        if (with)
            add_quad(s.r, {-15, -15, -depth, 15, -15, -depth, 15, 15, -depth, -15, 15, -depth}, {1, 1, 0, 1});
        s.r.set_ocean(ocean);
        s.r.set_time(0.0);
        s.draw();
        seen[with] = mean_center(s.target.read_rgba(), Stage::kSize);
    }
    return {seen[1][0] - seen[0][0], seen[1][1] - seen[0][1], seen[1][2] - seen[0][2]};
}

// See-through water: a yellow part shows just under the surface and fades out with depth, red before green,
// the sooner the lower the clarity; with `transparent` off nothing of it shows.
void test_submerged_part_fades_with_depth(NativeDevice &dev) {
    OceanDesc ocean;
    ocean.enabled = true;
    ocean.wind_speed = 5.0f;
    const auto at2 = submerged_contrast(dev, 2.0f, ocean);
    const auto at10 = submerged_contrast(dev, 10.0f, ocean);
    const auto at30 = submerged_contrast(dev, 30.0f, ocean);
    CHECK(at2[0] > 60 && at2[1] > 40);
    CHECK(at10[1] > 15);         // a leg shows its first ten metres at the default clarity
    CHECK(at10[1] > at10[0]);    // yellow has turned green on the way
    CHECK(at10[0] < at2[0] / 2); // and faded
    CHECK(std::fabs(at30[0]) < 4 && std::fabs(at30[1]) < 6);

    ocean.clarity = 50.0f;
    const auto clear = submerged_contrast(dev, 10.0f, ocean);
    ocean.clarity = 8.0f;
    const auto murky = submerged_contrast(dev, 10.0f, ocean);
    CHECK(clear[1] > at10[1] + 10 && at10[1] > murky[1] + 10);

    ocean.clarity = 25.0f;
    ocean.transparent = false;
    const auto opaque = submerged_contrast(dev, 2.0f, ocean);
    CHECK(opaque[0] == 0 && opaque[1] == 0 && opaque[2] == 0);
}

// The water's refraction must not pull what stands in front of it into the water beside it: a red post
// entirely above the surface leaves every pixel it does not cover as it was. The water's shadows are off: the
// post's own falls on the water too, and its soft edge has pixels that the opaque water shows one level darker,
// which is within the tolerance, and the see-through one two levels, on some adapters and not on others. The view
// and the waves of the last three cases put refracted lookups next to the post: they fail when see_through()
// takes in texels the post covers in part.
void test_refraction_leaves_parts_above_the_water_alone(NativeDevice &dev) {
    struct Case {
        double time = 0.0;
        Vec3 eye{};
        float x0 = 0.0f, x1 = 0.0f, z0 = 0.0f; // the post, up to z = 20
    };
    const Case cases[] = {{0.0, {0, -25, 12}, -1.0f, 1.0f, 2.0f},
                          {7.0, {-8, -18, 20}, -4.5f, -3.5f, 4.0f},
                          {3.0, {-8, -18, 25}, -5.0f, -3.0f, 3.0f},
                          {7.0, {0, -18, 20}, -0.5f, 0.5f, 3.0f}};
    constexpr size_t kCases = std::size(cases);
    std::array<std::vector<uint8_t>, kCases> image[2][2]; // [transparent][with the post]
    for (int transparent = 0; transparent < 2; ++transparent) {
        Stage s(dev, 20.0f);
        OceanDesc ocean;
        ocean.enabled = true;
        ocean.wind_speed = 12.0f; // steep enough waves to bend the view a good deal
        ocean.reflections = false;
        ocean.shadows = false;
        ocean.transparent = transparent != 0;
        s.r.set_ocean(ocean);
        const Mat4 proj = perspective_proj(50.0f, 1.0f, 0.1f, 300.0f);
        for (size_t c = 0; c < kCases; ++c) {
            const Case &at = cases[c];
            const Mat4 view = look_at(at.eye, {0, 0, 0}, {0, 0, 1});
            s.r.set_camera(view.data(), proj.data(), false);
            s.r.set_time(at.time);
            s.draw();
            image[transparent][0][c] = s.target.read_rgba();
            const uint32_t post =
                add_quad(s.r, {at.x0, 0, at.z0, at.x1, 0, at.z0, at.x1, 0, 20, at.x0, 0, 20}, {1, 0, 0, 1});
            s.draw();
            image[transparent][1][c] = s.target.read_rgba();
            s.r.remove_instance(post);
        }
    }
    for (size_t c = 0; c < kCases; ++c) {
        auto difference = [&](int t, size_t i) {
            int most = 0;
            for (size_t k = 0; k < 3; ++k)
                most = std::max(most, std::abs(int(image[t][1][c][i + k]) - int(image[t][0][c][i + k])));
            return most;
        };
        int covered = 0, stray = 0, largest = 0;
        size_t where = 0;
        for (size_t i = 0; i < image[0][0][c].size(); i += 4) {
            if (difference(0, i) > 1) {
                ++covered;
            } else if (const int d = difference(1, i); d > 1) {
                ++stray;
                if (d > largest) {
                    largest = d;
                    where = i;
                }
            }
        }
        CHECK(covered > 50);
        CHECK(stray == 0);
        if (stray) {
            const uint8_t *before = &image[1][0][c][where], *after = &image[1][1][c][where];
            std::fprintf(stderr,
                         "  case %d: %d pixels beside the post changed, by %d levels at most, at (%d, %d): "
                         "%d %d %d without the post, %d %d %d with it; %d with opaque water\n",
                         int(c), stray, largest, int(where / 4 % Stage::kSize), int(where / 4 / Stage::kSize),
                         before[0], before[1], before[2], after[0], after[1], after[2], difference(0, where));
        }
    }
}

// The frame is split around the water only while there is water: with it off, before or after it was on, at
// the first size or back from another, HDR or not, the image is the same to the byte. What is drawn after the
// water (a see-through part) still blends over it.
void test_ocean_off_leaves_the_frame_alone(NativeDevice &dev) {
    for (bool hdr : {false, true}) {
        Stage s(dev, 20.0f);
        add_quad(s.r, {-15, -15, -3, 0, -15, -3, 0, 15, -3, -15, 15, -3}, {1, 0.8f, 0, 1});
        add_quad(s.r, {-15, 5, 3, 15, 5, 3, 15, 15, 3, -15, 15, 3}, {1, 0, 0, 0.5f}, kTransparent);
        PostSettings post;
        post.hdr = hdr;
        s.r.set_post(post);
        s.draw();
        const auto before = s.target.read_rgba();
        OceanDesc ocean;
        ocean.enabled = true;
        s.r.set_ocean(ocean);
        s.r.set_time(0.0);
        s.draw();
        const uint32_t mid = Stage::kSize / 2;
        const auto pane = s.at(mid + 40, mid - 32), water = s.at(mid + 40, mid + 32);
        CHECK(pane[0] > water[0] + 20);
        // Another size and back, with the water on.
        OffscreenTarget small(dev, 40, 40);
        s.r.render(small.view(), 40, 40);
        s.draw();
        ocean.cutaway = ocean.cutaway_steel = true;
        s.r.set_ocean(ocean);
        s.draw();
        ocean.enabled = false; // with everything else of it still on
        s.r.set_ocean(ocean);
        s.draw();
        CHECK(s.target.read_rgba() == before);
    }
}

// The GPU-culled frame (2M+ triangles) goes through the same split: a finely meshed plate under the water
// looks like the same plate made of two triangles.
void test_gpu_culled_frame_sees_through_the_water(NativeDevice &dev) {
    const int n = 1010; // 2 x 1010 x 1010 triangles, just over the GPU culling threshold
    const std::array<float, 4> yellow{1, 1, 0, 1};
    std::vector<uint8_t> image[2];
    for (int fine = 0; fine < 2; ++fine) {
        Stage s(dev, 20.0f);
        if (fine) {
            std::vector<float> positions;
            std::vector<uint32_t> indices;
            for (int j = 0; j <= n; ++j)
                for (int i = 0; i <= n; ++i)
                    positions.insert(positions.end(), {-10 + 20.0f * i / n, -10 + 20.0f * j / n, -3});
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < n; ++i) {
                    const uint32_t a = j * (n + 1) + i, b = a + 1, c = a + n + 1, d = c + 1;
                    indices.insert(indices.end(), {a, b, d, a, d, c});
                }
            GeometryDesc g;
            g.positions = positions.data();
            g.vertex_count = positions.size() / 3;
            g.indices = indices.data();
            g.index_count = indices.size();
            InstanceDesc d;
            d.color = yellow;
            d.flags = kUnlit | kDoubleSided;
            s.r.set_instance(s.r.add_instance(s.r.add_geometry(g)), d);
        } else {
            add_quad(s.r, {-10, -10, -3, 10, -10, -3, 10, 10, -3, -10, 10, -3}, yellow);
        }
        OceanDesc ocean;
        ocean.enabled = true;
        s.r.set_ocean(ocean);
        s.r.set_time(0.0);
        s.draw();
        s.draw(); // the second frame is the one that culls against the first
        image[fine] = s.target.read_rgba();
        if (!fine)
            continue;
        RenderStats stats;
        bool done = false;
        s.r.read_cull_stats([&](const RenderStats &st) {
            stats = st;
            done = true;
        });
        while (!done)
            dev.process_events();
        CHECK(stats.gpu_culled);
    }
    int wrong = 0;
    for (size_t i = 0; i < image[0].size(); ++i)
        wrong += std::abs(int(image[0][i]) - int(image[1][i])) > 6;
    CHECK(wrong < 40); // a few samples on the plate's edge
    const auto c = mean_center(image[1], Stage::kSize);
    CHECK(c[0] > c[2] && c[1] > c[2]); // and yellow is what shows
}

// A look from the side at a dry and a submerged plate, 6 m before and behind the middle, x -6..6 and z -12..-2
// both, the front one in the left half of the picture and the back one in the right.
struct SideStage : Stage {
    explicit SideStage(NativeDevice &dev, uint32_t front_flags = 0) : Stage(dev, 20.0f) {
        look({0, -34, -7}, {0, 0, -7});
        add_quad(r, {-9, -6, -12, -1, -6, -12, -1, -6, -2, -9, -6, -2}, {1, 0, 0, 1}, front_flags);
        add_quad(r, {1, 6, -12, 9, 6, -12, 9, 6, -2, 1, 6, -2}, {1, 1, 0, 1});
    }
    void look(const Vec3 &eye, const Vec3 &target) {
        const Mat4 view = look_at(eye, target, {0, 0, 1}), proj = perspective_proj(50.0f, 1.0f, 0.1f, 300.0f);
        r.set_camera(view.data(), proj.data(), false);
    }
    // The pixel that shows the point (x, y, z), as look({0, -34, -7}, {0, 0, -7}) sees it.
    std::array<int, 4> shown(float x, float y, float z) {
        const float f = 1.0f / std::tan(25.0f * 3.14159265f / 180.0f) * 0.5f * kSize / (y + 34.0f);
        return at(uint32_t(0.5f * kSize + x * f), uint32_t(0.5f * kSize - (z + 7.0f) * f));
    }
    void draw_ocean(const OceanDesc &ocean) {
        r.set_ocean(ocean);
        r.set_time(0.0);
        draw();
    }
};

// A floating part goes up and down with the waves, and what is picked there with it; one that is fixed, or held
// still, does not, and without the ocean both are where they were.
void test_floating_part_moves_with_the_waves(NativeDevice &dev) {
    SideStage s(dev); // red to the left, yellow to the right, both 2 m under water
    const float up[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 8, 1};
    for (uint32_t i : {0u, 1u})
        s.r.set_instance_model(i, up); // now from 4 m under the surface to 6 m above it
    s.look({0, -34, 4}, {0, 0, 4});
    // The highest row that shows red or yellow.
    auto top = [&](bool yellow) {
        const auto image = s.target.read_rgba();
        for (uint32_t i = 0; i < image.size(); i += 4)
            if (image[i] > 250 && image[i + 2] < 5 && (image[i + 1] > 250) == yellow)
                return i / 4 / Stage::kSize;
        return Stage::kSize;
    };
    s.draw();
    const auto before = s.target.read_rgba();
    const uint32_t red = top(false), yellow = top(true);
    CHECK(red < 60 && yellow < 60);

    OceanDesc ocean;
    ocean.enabled = true;
    ocean.wind_speed = 14.0f;
    ocean.swell_hs = 4.0f;
    ocean.swell_period = 11.0f;
    s.r.set_ocean(ocean);
    s.r.set_instance_floating(0, 1);
    const auto bounds = s.r.bounds();
    uint32_t lowest = 0, highest = Stage::kSize;
    double high_at = 0.0;
    for (int i = 0; i < 12; ++i) {
        s.r.set_time(1.5 * i);
        s.draw();
        const uint32_t row = top(false);
        if (row < highest)
            high_at = 1.5 * i;
        highest = std::min(highest, row);
        lowest = std::max(lowest, row);
        CHECK(top(true) == yellow);
    }
    std::fprintf(stderr, "the floating part's top: row %u without waves, %u to %u on them\n", red, highest, lowest);
    CHECK(highest + 3 < red && lowest > red + 3);
    CHECK(s.r.bounds() == bounds);

    // Above where its top was, there is something to pick while it is up there.
    auto picked = [&](double time) {
        s.r.set_time(time);
        s.draw();
        bool done = false, hit = false;
        s.r.pick(64 - 24, highest + 1, Stage::kSize, Stage::kSize, [&](const PickResult &p) {
            done = true;
            hit = p.hit && p.instance == 0;
        });
        while (!done)
            dev.wait_idle();
        return hit;
    };
    CHECK(picked(high_at));
    ocean.motion = 0.0f;
    s.r.set_ocean(ocean);
    CHECK(!picked(high_at));
    CHECK(top(false) == red);
    ocean.motion = 1.0f;
    s.r.set_ocean(ocean);
    CHECK(picked(high_at));
    s.r.set_instance_floating(0, 0);
    s.draw();
    CHECK(top(false) == red);
    s.r.set_instance_floating(0, 3);
    s.draw();
    CHECK(top(false) != red);
    ocean.enabled = false;
    s.r.set_ocean(ocean);
    s.draw();
    CHECK(s.target.read_rgba() == before);
    // And with the mode itself off.
    ocean.enabled = true;
    s.r.set_ocean(ocean);
    s.draw();
    CHECK(top(false) != red);
    s.r.set_presentation_mode(false);
    s.draw();
    CHECK(top(false) == red);
}

// The cutaway: the water on the viewer's side is gone (the part that stood in it shows its own plain colour),
// behind the plane it still is there and the submerged part shows through it, over an earthen edge of the
// seabed. Moving the plane past a part takes the water from it too.
void test_cutaway_takes_the_water_on_the_viewers_side(NativeDevice &dev) {
    SideStage s(dev);
    OceanDesc ocean;
    ocean.enabled = true;
    ocean.wind_speed = 3.0f;
    ocean.water_depth = 16.0f;
    ocean.water_color = {0.02f, 0.08f, 0.11f};
    s.draw_ocean(ocean);
    const auto wet = s.shown(-5, -6, -7);
    CHECK(wet[0] < 120); // through 28 m of water
    ocean.cutaway = true;
    s.draw_ocean(ocean);
    const auto dry = s.shown(-5, -6, -7), behind = s.shown(5, 6, -7);
    CHECK(dry[0] == 255 && dry[1] == 0 && dry[2] == 0);
    CHECK(behind[1] > wet[1] + 30 && behind[0] < 200 && behind[2] > 20); // yellow, 6 m into the water
    const auto high = s.shown(-11, 0, -2), low = s.shown(-11, 0, -13);
    CHECK(high[2] > high[0] + 40);                                      // the face is water,
    CHECK(high[0] + high[1] + high[2] > low[0] + low[1] + low[2] + 20); // darker further down,
    CHECK(low[0] + low[1] + low[2] > 110);                              // but never black;
    const auto sand = s.shown(-11, 2, -16);
    CHECK(sand[0] > sand[2] - 25); // the seabed just behind the face still is sand;
    const auto ground = s.shown(0, 0, -18), sky = s.shown(-11, 0, 6);
    CHECK(ground[0] > ground[2] + 10);     // the ground is not blue,
    CHECK(sky[0] + sky[1] + sky[2] > 380); // and over the water there is sky.
    ocean.cutaway_position = 1.5f;         // behind both
    s.draw_ocean(ocean);
    const auto both = s.shown(5, 6, -7);
    CHECK(both[0] == 255 && both[1] == 255 && both[2] == 0);
    ocean.cutaway_position = 0.0f;
    ocean.seabed = false;
    s.draw_ocean(ocean);
    const auto no_ground = s.shown(0, 0, -18);
    CHECK(no_ground[2] > no_ground[0]);
}

// The structure stays whole unless `cutaway_steel` says so; then what may be cut (kClipped) goes with the
// water, also for pick(), and comes back with the option off.
void test_cutaway_cuts_the_steel_when_asked(NativeDevice &dev) {
    SideStage s(dev, kClipped);
    OceanDesc ocean;
    ocean.enabled = true;
    ocean.wind_speed = 3.0f;
    ocean.cutaway = true;
    auto picked = [&] {
        PickResult out;
        bool done = false;
        s.r.pick(uint32_t(64 - 24), 64, Stage::kSize, Stage::kSize, [&](const PickResult &p) {
            out = p;
            done = true;
        });
        while (!done)
            dev.process_events();
        return out.hit;
    };
    s.draw_ocean(ocean);
    CHECK(picked());
    CHECK(s.shown(-5, -6, -7)[0] == 255);
    ocean.cutaway_steel = true;
    s.draw_ocean(ocean);
    CHECK(s.shown(-5, -6, -7)[0] < 100);
    CHECK(!picked());
    ocean.cutaway = false; // the option alone does nothing
    s.draw_ocean(ocean);
    CHECK(picked());
}

// A camera under water without a cutaway: a part close by shows, one far off is lost in the water's own
// colour, which is neither black nor the background; the surface from below is brighter than the deep.
void test_camera_under_water(NativeDevice &dev) {
    std::array<int, 4> centre[3]; // nothing, a plate 6 m off, a plate 90 m off
    for (int i = 0; i < 3; ++i) {
        Stage s(dev, 20.0f);
        const Mat4 view = look_at({0, 0, -6}, {0, 10, -6}, {0, 0, 1});
        const Mat4 proj = perspective_proj(60.0f, 1.0f, 0.1f, 300.0f);
        s.r.set_camera(view.data(), proj.data(), false);
        const float y = i == 1 ? 6.0f : 90.0f, half = 0.3f * y;
        if (i > 0)
            add_quad(s.r, {-half, y, -6 - half, half, y, -6 - half, half, y, -6 + half, -half, y, -6 + half},
                     {1, 1, 0, 1});
        OceanDesc ocean;
        ocean.enabled = true;
        ocean.wind_speed = 5.0f;
        ocean.water_depth = 60.0f;
        s.r.set_ocean(ocean);
        s.r.set_time(0.0);
        s.draw();
        centre[i] = s.center();
        if (i == 0) {
            const auto up = s.at(64, 4), down = s.at(64, 124);
            CHECK(centre[0][2] > 40 && centre[0][2] > centre[0][0] + 20);
            CHECK(up[0] + up[1] + up[2] > down[0] + down[1] + down[2] + 20);
        }
    }
    CHECK(centre[1][1] > centre[0][1] + 50);
    for (int k = 0; k < 3; ++k)
        CHECK(std::abs(centre[2][k] - centre[0][k]) <= 3);
}

// The sea and its seabed go on past the camera's far plane, which a viewer keeps close behind the model: the
// picture is the same as with one kilometres away (it used to end there, with the bare sand behind it).
void test_far_plane_does_not_end_the_sea(NativeDevice &dev) {
    for (const bool cutaway : {false, true}) {
        std::vector<uint8_t> image[2];
        for (int i = 0; i < 2; ++i) {
            Stage s(dev, 20.0f);
            const Mat4 view = look_at({0, -34, 9}, {0, 0, 0}, {0, 0, 1});
            const Mat4 proj = perspective_proj(50.0f, 1.0f, 0.1f, i ? 5000.0f : 60.0f);
            s.r.set_camera(view.data(), proj.data(), false);
            add_quad(s.r, {-3, 5, -12, 3, 5, -12, 3, 5, 6, -3, 5, 6}, {1, 0, 0, 1});
            OceanDesc ocean;
            ocean.enabled = true;
            ocean.wind_speed = 5.0f;
            ocean.cutaway = cutaway;
            s.r.set_ocean(ocean);
            s.r.set_time(0.0);
            s.draw();
            image[i] = s.target.read_rgba();
        }
        int off = 0;
        for (size_t p = 0; p < image[0].size(); ++p)
            off += std::abs(int(image[0][p]) - int(image[1][p])) > 6;
        CHECK(off < int(image[0].size()) / 200);
    }
}

// The seabed shows through shallow water and not through deep, and is gone with `seabed` off; what reaches
// down to it darkens the sand around it.
// The waves the CPU works with (fx::ocean_waves) are the ones the GPU simulates: the height of the first cascade,
// read back, is the sum of all of them.
void test_cpu_knows_the_gpus_waves(NativeDevice &dev) {
    WGPUBindGroupLayoutEntry e = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
    e.binding = 0;
    e.visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
    e.buffer.type = WGPUBufferBindingType_Uniform;
    WGPUBindGroupLayoutDescriptor ld = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
    ld.entryCount = 1;
    ld.entries = &e;
    BindGroupLayoutRef frame(wgpuDeviceCreateBindGroupLayout(dev.device(), &ld));
    WGPUQueue queue = wgpuDeviceGetQueue(dev.device());
    detail::Environment env(dev.device(), queue);
    detail::Ocean ocean(dev.device(), queue, frame.get(), env.layout());
    OceanDesc d;
    d.enabled = true;
    d.wind_speed = 11.0f;
    d.wind_direction = 0.8f;
    d.swell_hs = 2.0f;
    d.swell_direction = -0.4f;
    d.quality = OceanQuality::Low;
    ocean.set_desc(d);
    for (double t : {0.0, 37.25}) {
        WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(dev.device(), nullptr);
        ocean.simulate(enc, t, {});
        WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
        wgpuQueueSubmit(queue, 1, &cmd);
        wgpuCommandBufferRelease(cmd);
        wgpuCommandEncoderRelease(enc);
        const uint32_t n = 128; // of the Low tier
        const auto texels = read_texels(dev, ocean.displacement(), n, n, 8);
        const auto all = fx::ocean_waves(d, n, size_t(n) * n);
        double off = 0, of = 0, off_some = 0;
        for (uint32_t y = 3; y < n; y += 13)
            for (uint32_t x = 5; x < n; x += 11) {
                uint16_t h;
                std::memcpy(&h, &texels[(size_t(y) * n + x) * 8 + 2], 2);
                const double gpu = half_to_float(h), step = double(d.patch_size) / n;
                const float at[2] = {float((x + 0.5) * step), float((y + 0.5) * step)};
                off += std::pow(fx::ocean_wave_height(all, at[0], at[1], t) - gpu, 2);
                off_some += std::pow(fx::ocean_wave_height(ocean.waves(), at[0], at[1], t) - gpu, 2);
                of += gpu * gpu;
            }
        std::printf("at %.2f s: all the waves are %.4f of the height off, the %zu largest %.3f\n", t,
                    std::sqrt(off / of), ocean.waves().size(), std::sqrt(off_some / of));
        CHECK(std::sqrt(off / of) < 0.01);
        CHECK(std::sqrt(off_some / of) < 0.45);
    }
    wgpuQueueRelease(queue);
}

// Clouds show in the sky and in the water, take sunlight from it, and are gone with the ocean.
void test_clouds(NativeDevice &dev) {
    auto image = [&](float cover, float high, bool on, bool level) {
        Stage s(dev, 300.0f);
        if (level)
            s.r.set_camera(look_at({0, 0, 12}, {0, 100, 32}, {0, 0, 1}).data(),
                           perspective_proj(60, 1, 0.5f, 5000).data(), false);
        OceanDesc ocean;
        ocean.enabled = on;
        ocean.wind_speed = 4.0f;
        ocean.quality = OceanQuality::Low;
        s.r.set_ocean(ocean);
        AppearanceDesc look;
        look.realistic = true;
        look.cloud_cover = cover;
        look.cloud_cover_high = high;
        s.r.set_appearance(look);
        s.r.set_time(3.0);
        s.draw();
        return s.target.read_rgba();
    };
    auto mean = [](const std::vector<uint8_t> &image, uint32_t y0, uint32_t y1, int k) {
        double sum = 0;
        for (uint32_t y = y0; y < y1; ++y)
            for (uint32_t x = 0; x < Stage::kSize; ++x)
                sum += image[(size_t(y) * Stage::kSize + x) * 4 + k];
        return sum / ((y1 - y0) * Stage::kSize);
    };
    auto blue = [&](const std::vector<uint8_t> &i, uint32_t y0, uint32_t y1) {
        return mean(i, y0, y1, 2) - mean(i, y0, y1, 0);
    };
    const auto clear = image(0, 0, true, true), full = image(1, 0, true, true), high = image(0, 1, true, true);
    CHECK(blue(full, 0, 30) < 0.6 * blue(clear, 0, 30));
    CHECK(blue(high, 0, 30) < 0.8 * blue(clear, 0, 30));
    const auto sea = image(0, 0, true, false), shaded = image(1, 0, true, false);
    CHECK(mean(shaded, 0, Stage::kSize, 1) < mean(sea, 0, Stage::kSize, 1) - 4);
    CHECK(image(0, 0, false, true) == image(1, 1, false, true));
}

// Steel is dark where the waves have just been, on what stands and on what floats, and dry well above them; what it
// shows at a time does not depend on what was drawn before.
void test_steel_is_wet_where_the_waves_have_been(NativeDevice &dev) {
    for (uint32_t floating : {0u, 1u}) {
        SideStage s(dev); // red to the left, yellow to the right
        const float up[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 9, 1};
        for (uint32_t i : {0u, 1u}) {
            InstanceDesc d = s.r.instance_desc(i);
            d.color = {0.4f, 0.4f, 0.4f, 1};
            d.flags = kDoubleSided;
            std::copy(up, up + 16, d.model.begin()); // from 3 m under the surface to 7 m above it
            s.r.set_instance(i, d);
            s.r.set_instance_floating(i, floating);
        }
        s.look({0, -34, 4}, {0, 0, 4});
        s.r.set_lighting(0.5f, 0.5f);
        AppearanceDesc look;
        look.realistic = true;
        look.jitter_strength = look.weathering_strength = look.orange_peel_strength = 0.0f;
        s.r.set_appearance(look);
        OceanDesc ocean;
        ocean.enabled = true;
        ocean.wind_speed = 10.0f;
        ocean.structure_foam = 0.0f;
        auto image = [&](float wetness, double time) {
            ocean.wetness = wetness;
            s.r.set_ocean(ocean);
            s.r.set_time(time);
            s.draw();
            return s.target.read_rgba();
        };
        // How much darker the wet steel is, in rows of the picture from `from` to `to`, on both plates.
        const auto wet = image(1.0f, 20.0), dry = image(0.0f, 20.0), half = image(0.5f, 20.0);
        auto darker = [&](const std::vector<uint8_t> &a, const std::vector<uint8_t> &b, uint32_t from, uint32_t to) {
            double sum = 0;
            for (uint32_t y = from; y < to; ++y)
                for (uint32_t x = 40; x < 60; ++x)
                    for (uint32_t c = 0; c < 3; ++c)
                        sum += int(b[(y * Stage::kSize + x) * 4 + c]) - int(a[(y * Stage::kSize + x) * 4 + c]);
            return sum / (20.0 * (to - from));
        };
        // The front plate is 28 m away: 4.9 pixels a metre, z = 4 in row 64. Its top is in row 49.
        const uint32_t water = 84;
        std::fprintf(stderr, "%s steel at the water %.1f darker, half wet %.1f, near its top %.2f\n",
                     floating ? "floating" : "standing", darker(wet, dry, water - 5, water),
                     darker(half, dry, water - 5, water), darker(wet, dry, 50, 58));
        // So small a thing goes up and down with the waves: they hardly wash over it.
        CHECK(darker(wet, dry, water - 5, water) > (floating ? 1.5 : 15.0));
        CHECK(darker(half, dry, water - 5, water) > 0.25 * darker(wet, dry, water - 5, water));
        CHECK(darker(half, dry, water - 5, water) < 0.85 * darker(wet, dry, water - 5, water));
        CHECK(darker(wet, dry, 50, 58) == 0.0);

        image(1.0f, 47.0);
        CHECK(image(1.0f, 20.0) == wet);
        look.realistic = false;
        s.r.set_appearance(look);
        CHECK(image(1.0f, 20.0) == image(0.0f, 20.0));
    }
}

// The wet edge runs down the steel evenly: it is never a line, and never jumps from one picture of a film to the next.
void test_wet_edge_moves_smoothly(NativeDevice &dev) {
    SideStage s(dev);
    const float up[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 9, 1};
    for (uint32_t i : {0u, 1u}) {
        InstanceDesc d = s.r.instance_desc(i);
        d.color = {0.6f, 0.6f, 0.6f, 1};
        d.flags = kDoubleSided;
        std::copy(up, up + 16, d.model.begin());
        s.r.set_instance(i, d);
    }
    s.look({0, -34, 4}, {0, 0, 4});
    s.r.set_lighting(0.5f, 0.5f);
    AppearanceDesc look;
    look.realistic = true;
    look.jitter_strength = look.weathering_strength = look.orange_peel_strength = 0.0f;
    s.r.set_appearance(look);
    OceanDesc ocean;
    ocean.enabled = true;
    ocean.wind_speed = 24.0f;
    ocean.swell_hs = 8.0f;
    ocean.swell_period = 12.0f;
    ocean.structure_foam = 0.0f;
    // How much darker the wet steel is, in bands of 0.4 m from 7 m above the still water down to 1.6 m above it.
    std::array<double, 13> before{};
    double most = 0, jump = 0, edge = 0;
    for (int i = 90; i < 150; ++i) {
        std::vector<uint8_t> image[2];
        for (int wet : {0, 1}) {
            ocean.wetness = float(wet);
            s.r.set_ocean(ocean);
            s.r.set_time(20.0 + i / 30.0);
            s.draw();
            image[wet] = s.target.read_rgba();
        }
        std::array<double, 13> dark{};
        for (uint32_t y = 50; y < 76; ++y)
            for (uint32_t x = 30; x < 62; ++x)
                for (uint32_t c = 0; c < 3; ++c) {
                    const size_t at = (y * Stage::kSize + x) * 4 + c;
                    dark[(y - 50) / 2] += (int(image[0][at]) - int(image[1][at])) / 64.0;
                }
        for (size_t k = 0; k < dark.size(); ++k) {
            most = std::max(most, dark[k]);
            if (i > 90)
                jump = std::max(jump, std::fabs(dark[k] - before[k]));
            if (k > 0)
                edge = std::max(edge, std::fabs(dark[k] - dark[k - 1]));
        }
        before = dark;
    }
    std::fprintf(stderr, "wet steel up to %.1f darker, %.1f more in 0.4 m, %.1f more from picture to picture\n", most,
                 edge, jump);
    CHECK(most > 10);
    CHECK(edge < 10);
    CHECK(jump < 4);
}

// The waves break white on what goes through the surface, and the foam drifts away with them: on the side they go to,
// not on the one they come from. The four thin walls of a tube, which cover nothing from above.
void test_foam_at_the_waterline(NativeDevice &dev) {
    auto image = [&](float foam, float direction, float bottom) {
        Stage s(dev, 32.0f);
        for (float a : {-3.0f, 3.0f}) {
            add_quad(s.r, {a, -3, bottom, a, 3, bottom, a, 3, 6, a, -3, 6}, {0.5f, 0.5f, 0.5f, 1});
            add_quad(s.r, {-3, a, bottom, 3, a, bottom, 3, a, 6, -3, a, 6}, {0.5f, 0.5f, 0.5f, 1});
        }
        OceanDesc ocean;
        ocean.enabled = true;
        ocean.seabed = ocean.shadows = ocean.reflections = false;
        ocean.wind_speed = 16.0f;
        ocean.wind_direction = ocean.swell_direction = 1.0f; // turned after the first picture
        ocean.structure_foam = foam;
        s.r.set_ocean(ocean);
        s.r.set_time(3.0);
        s.draw();
        ocean.wind_direction = ocean.swell_direction = direction;
        s.r.set_ocean(ocean);
        s.draw();
        return s.target.read_rgba();
    };
    // Mean brightness of a square of the picture, in metres from its middle; two pixels a metre.
    auto mean = [](const std::vector<uint8_t> &image, int x0, int x1, int y0, int y1) {
        double sum = 0;
        for (int y = 64 - 2 * y1; y < 64 - 2 * y0; ++y)
            for (int x = 64 + 2 * x0; x < 64 + 2 * x1; ++x)
                sum += image[(size_t(y) * Stage::kSize + x) * 4];
        return sum / (4.0 * (x1 - x0) * (y1 - y0));
    };
    const auto with = image(1, 0, -3), without = image(0, 0, -3);
    auto more = [&](int x0, int x1, int y0, int y1) {
        return mean(with, x0, x1, y0, y1) - mean(without, x0, x1, y0, y1);
    };
    std::fprintf(stderr, "foam at the wall %.1f, in its lee %.1f, on the other side %.1f\n", more(-2, 2, -3, 3),
                 more(10, 18, -4, 4), more(-18, -10, -4, 4));
    CHECK(more(-2, 2, -3, 3) > 15);
    CHECK(more(10, 18, -4, 4) > 4 * std::fabs(more(-18, -10, -4, 4)) + 1);
    CHECK(std::fabs(more(-32, -24, -32, 32)) < 0.01 && std::fabs(more(-32, 32, 20, 32)) < 0.01);
    // Out of the water there is nothing to break on.
    CHECK(image(1, 0, 3) == image(0, 0, 3));
}

// A storm throws spray up from steel that stands in the way of its waves, a moderate sea does not, nor is there any
// over steel that the water does not reach. What flies at a time does not depend on what was drawn before.
void test_spray_in_a_storm(NativeDevice &dev) {
    SideStage s(dev);
    s.look({0, -34, 4}, {0, 0, 4});
    s.r.set_lighting(0.5f, 0.5f);
    auto lift = [&](float z) {
        const float up[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, z, 1};
        for (uint32_t i : {0u, 1u}) {
            InstanceDesc d = s.r.instance_desc(i);
            d.flags = kDoubleSided;
            std::copy(up, up + 16, d.model.begin());
            s.r.set_instance(i, d);
        }
    };
    OceanDesc ocean;
    ocean.enabled = true;
    ocean.shadows = ocean.reflections = ocean.seabed = false;
    float towards = 1.5708f; // onto the plates
    auto image = [&](float foam, double time) {
        ocean.structure_foam = foam;
        ocean.wind_direction = ocean.swell_direction = towards;
        s.r.set_ocean(ocean);
        s.r.set_time(time);
        s.draw();
        return s.target.read_rgba();
    };
    // Over the horizon, which is in the middle of the picture, spray is all that the setting changes.
    auto flying = [&] {
        size_t most = 0;
        for (int i = 0; i < 8; ++i) {
            const auto with = image(1.0f, 20.0 + 1.7 * i), without = image(0.0f, 20.0 + 1.7 * i);
            size_t n = 0;
            for (size_t k = 0; k < size_t(Stage::kSize) * 60 * 4; k += 4)
                n += std::abs(int(with[k]) - int(without[k])) > 3;
            most = std::max(most, n);
        }
        return most;
    };
    lift(9); // from 3 m under the surface to 7 m above it
    ocean.wind_speed = 7.0f;
    ocean.swell_hs = 0.5f;
    const size_t moderate = flying();
    ocean.wind_speed = 22.0f;
    ocean.swell_hs = 5.0f;
    const size_t storm = flying();
    const auto then = image(1.0f, 21.7);
    image(1.0f, 90.0);
    CHECK(image(1.0f, 21.7) == then);
    towards = 0.8f;
    const size_t askew = flying();
    towards = 0.0f;
    const size_t edge = flying();
    towards = 1.5708f;
    lift(18);
    const size_t clear = flying();
    std::fprintf(
        stderr,
        "pixels with spray over the horizon: %zu in a storm, %zu when it comes askew, %zu at the plates' edges, "
        "%zu in a moderate sea, %zu clear of the water\n",
        storm, askew, edge, moderate, clear);
    CHECK(storm > 30);
    CHECK(askew > 30);
    CHECK(edge < askew);
    CHECK(moderate == 0);
    CHECK(clear == 0);
}

// The waves pile up against a wide column and leave a hollow behind it. They go round a slender one.
void test_water_piles_up(NativeDevice &dev) {
    // How much higher the water stands on the side of a square column, metres: the red it hides.
    auto rise = [&](float width, bool behind) {
        Stage s(dev, 20.0f);
        const float w = 0.5f * width, side = behind ? 1.0f : -1.0f;
        for (float a : {-w, w}) {
            add_quad(s.r, {a, -w, -9, a, w, -9, a, w, 6, a, -w, 6}, {1, 0, 0, 1}, kDoubleSided);
            add_quad(s.r, {-w, a, -9, w, a, -9, w, a, 6, -w, a, 6}, {1, 0, 0, 1}, kDoubleSided);
        }
        const float off = 0.75f * width + 6.0f;
        const Mat4 view = look_at({side * (w + off), 0, 3}, {0, 0, 3}, {0, 0, 1});
        const Mat4 proj = perspective_proj(50.0f, 1.0f, 0.1f, 300.0f);
        s.r.set_camera(view.data(), proj.data(), false);
        OceanDesc ocean;
        ocean.enabled = true;
        ocean.shadows = ocean.reflections = ocean.seabed = false;
        ocean.transparent = false; // or the red shows through the water
        ocean.wetness = 0.0f;
        ocean.wind_speed = 5.0f;
        ocean.swell_hs = 1.0f; // no spray yet
        ocean.wind_direction = ocean.swell_direction = 0.0f;
        const float metre = 0.5f * Stage::kSize / (std::tan(25.0f * 3.14159265f / 180.0f) * off); // pixels
        const int half = std::max(1, int(0.25f * width * metre));
        auto red = [&](float foam, double time) {
            ocean.structure_foam = foam;
            s.r.set_ocean(ocean);
            s.r.set_time(time);
            s.draw();
            const auto image = s.target.read_rgba();
            double n = 0;
            for (int y = 0; y < int(Stage::kSize); ++y)
                for (int x = int(Stage::kSize) / 2 - half; x < int(Stage::kSize) / 2 + half; ++x) {
                    const uint8_t *c = &image[(size_t(y) * Stage::kSize + x) * 4];
                    n += c[0] > 30 && c[0] > 2 * std::max(c[1], c[2]);
                }
            return n / (2 * half * metre);
        };
        double sum = 0;
        for (int i = 0; i < 12; ++i)
            sum += red(0.0f, 20.0 + 1.3 * i) - red(1.0f, 20.0 + 1.3 * i);
        return sum / 12;
    };
    const double front = rise(10.0f, false), back = rise(10.0f, true), slender = rise(0.6f, false);
    std::fprintf(stderr, "the water: %.2f m higher before a wide column, %.2f m behind it, %.2f m at a slender one\n",
                 front, back, slender);
    CHECK(front > 0.04);
    CHECK(back < -0.02);
    CHECK(std::fabs(slender) < 0.25 * front);
}

// The sea itself: little white on it in a light or a fresh wind, much in a storm.
void test_foam_goes_with_the_wind(NativeDevice &dev) {
    Stage s(dev, 60.0f);
    OceanDesc ocean;
    ocean.enabled = true;
    ocean.shadows = ocean.reflections = ocean.seabed = false;
    auto white = [&](float wind) {
        ocean.wind_speed = wind;
        s.r.set_ocean(ocean);
        s.r.set_time(12.0);
        s.draw();
        const auto image = s.target.read_rgba();
        double sum = 0;
        for (size_t k = 0; k < image.size(); k += 4)
            sum += image[k];
        return sum * 4.0 / double(image.size());
    };
    const double calm = white(4.0f), fresh = white(12.0f), storm = white(26.0f);
    std::fprintf(stderr, "the sea's red: %.1f in a light wind, %.1f in a fresh one, %.1f in a storm\n", calm, fresh,
                 storm);
    CHECK(std::fabs(fresh - calm) < 10);
    CHECK(storm > fresh + 20);
}

void test_seabed(NativeDevice &dev) {
    // A thin upright wall, from `bottom` to over the water: seen from straight above it covers nothing. Another
    // one, all over the water, puts it off the middle of the model.
    auto image = [&](bool seabed, float depth, float bottom) {
        Stage s(dev, 10.0f);
        add_quad(s.r, {-4, 0, bottom, 4, 0, bottom, 4, 0, 3, -4, 0, 3}, {0.5f, 0.5f, 0.5f, 1});
        add_quad(s.r, {-4, -6, 2, 4, -6, 2, 4, -6, 3, -4, -6, 3}, {0.5f, 0.5f, 0.5f, 1});
        OceanDesc ocean;
        ocean.enabled = true;
        ocean.wind_speed = 3.0f;
        ocean.seabed = seabed;
        ocean.water_depth = depth;
        s.r.set_ocean(ocean);
        s.r.set_time(0.0);
        s.draw();
        return s.target.read_rgba();
    };
    auto mean = [](const std::vector<uint8_t> &image, uint32_t y0, uint32_t y1, int k) {
        double sum = 0;
        for (uint32_t y = y0; y < y1; ++y)
            for (uint32_t x = 44; x < 84; ++x)
                sum += image[(size_t(y) * Stage::kSize + x) * 4 + k];
        return sum / ((y1 - y0) * 40);
    };
    const auto none = image(false, 4.0f, -1.0f), shallow = image(true, 4.0f, -1.0f), deep = image(true, 90.0f, -1.0f);
    CHECK(mean(shallow, 20, 40, 0) > mean(none, 20, 40, 0) + 15); // sand, by its red
    CHECK(std::fabs(mean(deep, 20, 40, 1) - mean(none, 20, 40, 1)) < 1);
    const auto standing = image(true, 4.0f, -4.5f);
    CHECK(mean(standing, 66, 70, 1) < mean(shallow, 66, 70, 1) - 4);              // half a metre from the wall
    CHECK(std::fabs(mean(standing, 10, 24, 1) - mean(shallow, 10, 24, 1)) < 0.5); // and 7 m from it
}

// The renderer's own camera, well outside a small model: its near plane does not cut the water in front of the
// model away. A clip range the caller has set stays as it is.
void test_controlled_camera_keeps_the_near_water(NativeDevice &dev) {
    Stage s(dev, 20.0f);
    add_quad(s.r, {-1, 0, -2, 1, 0, -2, 1, 0, 2, -1, 0, 2}, {1, 0, 0, 1});
    s.r.set_camera_controlled(true);
    s.r.camera().set_up_axis(UpAxis::Z);
    CameraPose pose;
    pose.eye = {0, -60, 6};
    pose.target = {0, 0, 0};
    pose.up = {0, 0, 1};
    s.r.camera().set_pose(pose);
    s.draw();
    CHECK(s.r.camera().clip_range()[0] > 50); // without the sea it wraps the model
    OceanDesc ocean;
    ocean.enabled = true;
    ocean.seabed = false;
    std::array<int, 4> bottom[2];
    for (int set = 0; set < 2; ++set) {
        s.r.set_ocean(ocean);
        s.r.camera().set_clip_range(set ? 0.05 : 0.0, set ? 500.0 : 0.0);
        s.draw();
        bottom[set] = s.at(Stage::kSize / 2, Stage::kSize - 4);
    }
    CHECK((s.r.camera().clip_range() == std::array<double, 2>{0.05, 500.0}));
    for (int c = 0; c < 3; ++c)
        CHECK(std::abs(bottom[0][c] - bottom[1][c]) <= 2);
}

// What goes through the surface is mirrored from its own waterline down, not from some way below it, and the
// water beside it reflects nothing of it. The plate under the water stands between the mirrored camera and that
// reflection: it is not part of it, though no section plane may cut it.
void test_reflection_starts_at_the_waterline(NativeDevice &dev) {
    for (OceanQuality quality : {OceanQuality::Low, OceanQuality::High}) {
        Stage s(dev, 20.0f);
        const Mat4 view = look_at({0, -30, 4}, {0, 0, 0}, {0, 0, 1});
        const Mat4 proj = perspective_proj(40.0f, 1.0f, 0.1f, 300.0f);
        s.r.set_camera(view.data(), proj.data(), false);
        add_quad(s.r, {-1, 0, -6, 1, 0, -6, 1, 0, 9, -1, 0, 9}, {1, 0, 0, 1});
        add_quad(s.r, {-2, -15, -6, 2, -15, -6, 2, -15, -0.5f, -2, -15, -0.5f}, {0, 1, 1, 1});
        OceanDesc ocean;
        ocean.enabled = true;
        ocean.wind_speed = 2.0f;
        ocean.swell_hs = 0.0f;
        ocean.transparent = false; // the part under the water does not show
        ocean.quality = quality;
        std::vector<uint8_t> image[2];
        for (int on = 0; on < 2; ++on) {
            ocean.reflections = on != 0;
            s.r.set_ocean(ocean);
            s.r.set_time(0.0);
            s.draw();
            image[on] = s.target.read_rgba();
        }
        auto red = [&](int on, uint32_t x, uint32_t y) {
            const uint8_t *c = &image[on][(size_t(y) * Stage::kSize + x) * 4];
            return int(c[0]) - int(c[2]);
        };
        const uint32_t mid = Stage::kSize / 2;
        uint32_t foot = mid - 20;
        while (foot < Stage::kSize && red(0, mid, foot) > 200)
            ++foot;
        CHECK(foot > mid - 20 && foot < mid + 12);
        for (uint32_t y = foot + 1; y < foot + 8; ++y) {
            CHECK(red(1, mid, y) > red(0, mid, y) + 40);
            CHECK(std::abs(red(1, mid + 30, y) - red(0, mid + 30, y)) <= 2);
        }
    }
}

// The mean brightness (all three channels) of the middle of a top-down view of the water, 5 m across, under what
// `add` puts in the scene.
template <typename Add>
double water_brightness(NativeDevice &dev, const OceanDesc &ocean, const AppearanceDesc &look, Add add) {
    Stage s(dev, 20.0f);
    s.r.set_appearance(look);
    add(s.r);
    s.r.set_ocean(ocean);
    s.r.set_time(0.0);
    s.draw();
    const auto c = mean_center(s.target.read_rgba(), Stage::kSize);
    return c[0] + c[1] + c[2];
}

// The model's shadow on the water: from a part outside the view (and over the camera), at a low sun too, less
// of it under an overcast sky, gone with `shadows` off, and with the part when it is hidden or moved.
void test_shadow_on_the_water(NativeDevice &dev) {
    OceanDesc ocean;
    ocean.enabled = true;
    ocean.wind_speed = 3.0f;
    ocean.seabed = false;
    OceanDesc off = ocean;
    off.shadows = false;
    const AppearanceDesc sunny;
    auto toward = [](const AppearanceDesc &look, float way) {
        const auto sun = fx::ocean_sun_direction(look.sun_elevation, look.sun_azimuth);
        return Vec3{sun[0] * way, sun[1] * way, sun[2] * way};
    };
    const Vec3 at = toward(sunny, 50.0f); // some 40 m to the side and 30 m up
    auto roof = [&](Renderer &r) {
        return add_quad(r,
                        {at[0] - 6, at[1] - 6, at[2], at[0] + 6, at[1] - 6, at[2], at[0] + 6, at[1] + 6, at[2],
                         at[0] - 6, at[1] + 6, at[2]},
                        {1, 1, 1, 1});
    };
    const double lit = water_brightness(dev, off, sunny, roof), shaded = water_brightness(dev, ocean, sunny, roof);
    CHECK(shaded < 0.75 * lit && shaded > 0.63 * lit); // the sky and the sunlit water around still light it
    CHECK(std::fabs(water_brightness(dev, ocean, sunny, [](Renderer &) {}) - lit) < 1);
    AppearanceDesc none = sunny;
    none.shadows = false;
    CHECK(std::fabs(water_brightness(dev, ocean, none, roof) - lit) < 1);

    AppearanceDesc overcast = sunny;
    overcast.overcast = true;
    const double grey = water_brightness(dev, off, overcast, roof), dim = water_brightness(dev, ocean, overcast, roof);
    CHECK(dim < grey - 5);
    CHECK(dim / grey > shaded / lit + 0.05);

    // Six degrees of sun: a wall 60 m away.
    AppearanceDesc evening = sunny;
    evening.sun_elevation = 0.1f;
    const Vec3 far = toward(evening, 60.0f);
    auto wall = [&](Renderer &r) {
        const float x = 8 * std::sin(evening.sun_azimuth), y = -8 * std::cos(evening.sun_azimuth);
        add_quad(r,
                 {far[0] - x, far[1] - y, 2, far[0] + x, far[1] + y, 2, far[0] + x, far[1] + y, 10, far[0] - x,
                  far[1] - y, 10},
                 {1, 1, 1, 1});
    };
    CHECK(water_brightness(dev, ocean, evening, wall) < water_brightness(dev, off, evening, wall) - 5);

    // The map is kept from frame to frame, but not when the model has changed.
    Stage s(dev, 20.0f);
    const uint32_t part = roof(s.r);
    add_quad(s.r, {60, 60, 1, 61, 60, 1, 61, 61, 1, 60, 61, 1}, {1, 1, 1, 1}); // so there still is a model
    s.r.set_ocean(ocean);
    s.r.set_time(0.0);
    auto brightness = [&] {
        s.draw();
        const auto c = mean_center(s.target.read_rgba(), Stage::kSize);
        return c[0] + c[1] + c[2];
    };
    CHECK(brightness() < 0.75 * lit);
    CHECK(brightness() < 0.75 * lit);
    InstanceDesc d;
    d.flags = kUnlit | kDoubleSided | kHidden;
    s.r.set_instance(part, d);
    CHECK(std::fabs(brightness() - lit) < 1);
    d.flags = kUnlit | kDoubleSided;
    s.r.set_instance(part, d);
    CHECK(brightness() < 0.75 * lit);
    d.model[12] = 30; // 30 m aside
    s.r.set_instance(part, d);
    CHECK(std::fabs(brightness() - lit) < 1);
}

// The shadow goes on under the surface: over the sand, and through the water behind the cutaway's face.
void test_shadow_in_the_water(NativeDevice &dev) {
    const auto sun = fx::ocean_sun_direction();
    // A roof 12 m across, 20 m up the sun's way from (x, y, z).
    auto roof = [&](Renderer &r, float x, float y, float z) {
        const float way = (20 - z) / sun[2], cx = x + sun[0] * way, cy = y + sun[1] * way;
        add_quad(r, {cx - 6, cy - 6, 20, cx + 6, cy - 6, 20, cx + 6, cy + 6, 20, cx - 6, cy + 6, 20}, {1, 1, 1, 1});
    };
    OceanDesc ocean;
    ocean.enabled = true;
    ocean.wind_speed = 3.0f;
    ocean.water_depth = 4.0f;
    ocean.clarity = 50.0f;
    double red[2][2]; // [seabed][shadows], red: sand under 4 m of clear water, next to nothing in deep water
    for (int bed = 0; bed < 2; ++bed)
        for (int on = 0; on < 2; ++on) {
            Stage s(dev, 20.0f);
            roof(s.r, 0, 0, -2);
            ocean.seabed = bed != 0;
            ocean.shadows = on != 0;
            s.r.set_ocean(ocean);
            s.r.set_time(0.0);
            s.draw();
            red[bed][on] = mean_center(s.target.read_rgba(), Stage::kSize)[0];
        }
    CHECK(red[1][0] - red[1][1] > red[0][0] - red[0][1] + 10);

    OceanDesc cut;
    cut.enabled = cut.cutaway = true;
    cut.wind_speed = 3.0f;
    cut.water_depth = 16.0f;
    int face[2], beside[2];
    for (int on = 0; on < 2; ++on) {
        SideStage s(dev);
        roof(s.r, -12, 2, -7);
        // So that the middle of the model, and with it the face, stays at y = 0.
        add_quad(s.r, {0, 40, 20, 1, 40, 20, 1, 41, 20, 0, 41, 20}, {1, 1, 1, 1});
        add_quad(s.r, {0, -41, 20, 1, -41, 20, 1, -40, 20, 0, -40, 20}, {1, 1, 1, 1});
        cut.cutaway_position = 0.0f;
        cut.cutaway_direction = OceanCut::Y;
        cut.shadows = on != 0;
        s.draw_ocean(cut);
        auto sum = [&](float x) {
            const auto c = s.shown(x, 0, -7);
            return c[0] + c[1] + c[2];
        };
        face[on] = sum(-12);
        beside[on] = sum(12);
    }
    CHECK(face[1] < face[0] - 15);
    CHECK(std::abs(beside[1] - beside[0]) <= 6);

    // From inside the water it dims what the water scatters at High only.
    int dimmed[2];
    for (const bool high : {false, true}) {
        int open[2];
        for (int on = 0; on < 2; ++on) {
            Stage s(dev, 20.0f);
            const Mat4 view = look_at({0, 0, -6}, {0, 10, -6}, {0, 0, 1});
            const Mat4 proj = perspective_proj(60.0f, 1.0f, 0.1f, 300.0f);
            s.r.set_camera(view.data(), proj.data(), false);
            roof(s.r, 0, 6, -6);
            OceanDesc in = ocean;
            in.clarity = 25.0f;
            in.seabed = false;
            in.quality = high ? OceanQuality::High : OceanQuality::Low;
            in.shadows = on != 0;
            s.r.set_ocean(in);
            s.r.set_time(0.0);
            s.draw();
            const auto c = mean_center(s.target.read_rgba(), Stage::kSize);
            open[on] = int(c[0] + c[1] + c[2]);
        }
        dimmed[high] = open[0] - open[1];
    }
    CHECK(dimmed[0] == 0);
    CHECK(dimmed[1] > 10);
}

// The ocean draws the model from three more places: mirrored, from the sun and from over the seabed. When the
// instance buffer (or the one with the segments' colours) grows, each of them follows what is moved or coloured
// afterwards, as in a renderer that had the scene from the start.
void test_ocean_passes_after_the_scene_buffers_grow(NativeDevice &dev) {
    enum What { Reflection, Shadow, Footprint, SegmentColor, Count };
    using Model = std::array<float, 16>;
    // The quad x, z in [-1, 1], y = 0, scaled and moved; `flat` lays it down (its z along the world's y).
    auto model = [](float sx, float sz, const Vec3 &at, bool flat) {
        if (flat)
            return Model{sx, 0, 0, 0, 0, 0, 1, 0, 0, sz, 0, 0, at[0], at[1], at[2], 1};
        return Model{sx, 0, 0, 0, 0, 1, 0, 0, 0, 0, sz, 0, at[0], at[1], at[2], 1};
    };
    const auto sun = fx::ocean_sun_direction();
    const Vec3 roof{50 * sun[0], 50 * sun[1], 50 * sun[2]};
    for (int what = 0; what < Count; ++what) {
        const bool mirrored = what == Reflection || what == SegmentColor;
        const Model before = mirrored           ? model(6, 5, {-20, 20, 12}, false)
                             : (what == Shadow) ? model(6, 6, {roof[0] + 40, roof[1], roof[2]}, true)
                                                : model(4, 4, {-9, 0, -0.5f}, false);
        const Model after = mirrored           ? model(6, 5, {10, 20, 12}, false)
                            : (what == Shadow) ? model(6, 6, roof, true)
                                               : model(4, 4, {0, 0, -0.5f}, false);
        OceanDesc ocean;
        ocean.enabled = true;
        ocean.wind_speed = 3.0f;
        ocean.reflections = mirrored;
        ocean.shadows = what == Shadow;
        ocean.seabed = what == Footprint;
        ocean.water_depth = 4.0f;
        ocean.transparent = !mirrored;

        struct Scene {
            uint32_t geometry = 0, part = 0;
        };
        auto put = [](Renderer &r, uint32_t instance, const Model &m, const std::array<float, 4> &color) {
            InstanceDesc d;
            d.color = color;
            d.flags = kUnlit | kDoubleSided;
            d.model = m;
            r.set_instance(instance, d);
        };
        auto start = [&](Stage &s, const Model &m) {
            if (mirrored) {
                const Mat4 view = look_at({0, -25, 12}, {0, 0, 0}, {0, 0, 1});
                const Mat4 proj = perspective_proj(70.0f, 1.0f, 0.1f, 300.0f);
                s.r.set_camera(view.data(), proj.data(), false);
            }
            const float corners[] = {-1, 0, -1, 1, 0, -1, 1, 0, 1, -1, 0, 1};
            const uint32_t indices[] = {0, 1, 2, 0, 2, 3};
            GeometryDesc g;
            g.positions = corners;
            g.vertex_count = 4;
            g.indices = indices;
            g.index_count = 6;
            Scene scene;
            scene.geometry = s.r.add_geometry(g);
            scene.part = s.r.add_instance(scene.geometry);
            put(s.r, scene.part, m, {1, 0, 0, 1});
            // Two that stay where they are, so the model's bounds, which the passes are fitted to, do too.
            for (const float side : {-1.0f, 1.0f})
                put(s.r, s.r.add_instance(scene.geometry), model(0.5f, 0.5f, {side * 100, side * 100, 45}, false),
                    {1, 1, 1, 1});
            s.r.set_ocean(ocean);
            s.r.set_time(0.0);
            return scene;
        };
        auto add_more = [&](Stage &s, uint32_t geometry) {
            if (what == SegmentColor) {
                // Lines of 60 segments: the buffer of the segments' states grows, that of the instances (it has
                // room for the one more) and those of the visible clusters do not.
                std::vector<float> points;
                std::vector<uint32_t> indices, segments;
                for (uint32_t i = 0; i < 60; ++i) {
                    points.insert(points.end(), {float(i), 90, 40, float(i), 91, 40});
                    indices.insert(indices.end(), {2 * i, 2 * i + 1});
                    segments.insert(segments.end(), {i, 2 * i, 2});
                }
                GeometryDesc g;
                g.topology = Topology::Lines;
                g.positions = points.data();
                g.vertex_count = points.size() / 3;
                g.indices = indices.data();
                g.index_count = indices.size();
                g.segments = segments.data();
                g.segment_count = 60;
                s.r.add_instance(s.r.add_geometry(g));
                return;
            }
            for (int i = 0; i < 8; ++i)
                put(s.r, s.r.add_instance(geometry), model(0.5f, 0.5f, {-80.0f + 4 * float(i), 90, 40}, false),
                    {1, 1, 1, 1});
        };
        auto change = [&](Stage &s, const Scene &scene) {
            put(s.r, scene.part, after, {1, 0, 0, 1});
            if (what == SegmentColor) {
                const uint32_t green[] = {0xff00ff00u, 0};
                s.r.set_segment_states(scene.part, green, 1);
            }
        };
        Stage grown(dev, 20.0f), fresh(dev, 20.0f), unchanged(dev, 20.0f);
        const Scene a = start(grown, what == SegmentColor ? after : before);
        grown.draw();
        add_more(grown, a.geometry);
        change(grown, a);
        grown.draw();
        const Scene b = start(fresh, after);
        add_more(fresh, b.geometry);
        change(fresh, b);
        fresh.draw();
        add_more(unchanged, start(unchanged, what == SegmentColor ? after : before).geometry);
        unchanged.draw();
        auto differ = [](const std::vector<uint8_t> &x, const std::vector<uint8_t> &y) {
            int n = 0;
            for (size_t i = 0; i < x.size(); ++i)
                n += std::abs(int(x[i]) - int(y[i])) > 2;
            return n;
        };
        const auto now = grown.target.read_rgba(), expected = fresh.target.read_rgba();
        CHECK(differ(unchanged.target.read_rgba(), expected) > 50); // what changed can be seen
        const int wrong = differ(now, expected);
        CHECK(wrong == 0);
        if (wrong)
            std::fprintf(stderr, "  pass %d: %d channels differ\n", what, wrong);
    }
}

// Switching the ocean off puts back the background and the environment there were before it, unless the host
// has set its own meanwhile, which stay.
void test_ocean_off_restores_background_and_environment(NativeDevice &dev) {
    OceanDesc on, off;
    on.enabled = true;
    // A polished plate in the lower left, which shows the environment (when that is on); the background elsewhere.
    auto scene = [&](Stage &s) {
        const uint32_t plate = add_quad(s.r, {-15, -15, 3, 0, -15, 3, 0, 0, 3, -15, 0, 3}, {1, 1, 1, 1});
        InstanceDesc d = s.r.instance_desc(plate);
        d.flags = kDoubleSided;
        d.metalness = 1.0f;
        d.roughness = 0.2f;
        s.r.set_instance(plate, d);
    };
    auto image = [](Stage &s) {
        s.draw();
        return s.target.read_rgba();
    };
    EnvironmentDesc env;
    env.enabled = true;
    env.intensity = 0.7f;
    AppearanceDesc evening;
    evening.sun_elevation = 0.2f;
    const std::array<float, 3> mine{0.8f, 0.2f, 0.4f};

    Stage never(dev, 20.0f); // the ocean was never on
    scene(never);
    const auto before = image(never);
    never.r.set_background(mine[0], mine[1], mine[2]);
    const auto with_mine = image(never);

    Stage s(dev, 20.0f);
    scene(s);
    for (int round = 0; round < 2; ++round) {
        s.r.set_ocean(on);
        s.draw();
        s.r.set_ocean(on); // on already: nothing to remember anew
        s.r.set_ocean(off);
        CHECK(!s.r.environment().enabled);
        CHECK(image(s) == before);
    }
    // A background set while the ocean is on stays, also when the sky changes afterwards.
    s.r.set_ocean(on);
    s.r.set_background(mine[0], mine[1], mine[2]);
    s.r.set_appearance(evening);
    s.r.set_ocean(off);
    s.r.set_appearance(AppearanceDesc{});
    CHECK(image(s) == with_mine);

    // An environment set while the ocean is on stays too; the background the host did not touch, and the
    // environment's image, are the ones from before.
    Stage t(dev, 20.0f), reference(dev, 20.0f);
    scene(t);
    scene(reference);
    t.r.set_ocean(on);
    t.r.set_environment(env);
    t.draw();
    t.r.set_ocean(off);
    CHECK(t.r.environment().enabled && t.r.environment().intensity == 0.7f);
    reference.r.set_environment(env);
    CHECK(image(t) == image(reference));

    // And an image of its own.
    const std::vector<float> red{2, 0, 0, 2, 0, 0};
    Stage u(dev, 20.0f), red_reference(dev, 20.0f);
    scene(u);
    scene(red_reference);
    u.r.set_ocean(on);
    u.r.set_environment_map(red.data(), 2, 1);
    u.r.set_environment(env);
    u.r.set_ocean(off);
    red_reference.r.set_environment_map(red.data(), 2, 1);
    red_reference.r.set_environment(env);
    CHECK(image(u) == image(red_reference));
}

// The ocean has its sky unless the host has an environment of its own: one that is switched off, or an image that is
// reset, is none, whether that was before the ocean went on or while it is.
void test_ocean_has_its_sky_when_the_host_has_no_environment(NativeDevice &dev) {
    OceanDesc on, off;
    on.enabled = true;
    EnvironmentDesc own, none;
    own.enabled = true;
    own.intensity = 0.3f;
    none.enabled = false;
    none.intensity = 1.0f;
    const std::vector<float> red{2, 0, 0, 2, 0, 0};
    AppearanceDesc evening;
    evening.sun_elevation = 0.2f;
    // A polished plate over the water, which shows the environment and how strong it is.
    auto scene = [](Stage &s) {
        s.r.set_lighting(0.0f, 0.0f); // or it is white whatever it reflects
        const uint32_t plate = add_quad(s.r, {-15, -15, 3, 0, -15, 3, 0, 0, 3, -15, 0, 3}, {1, 1, 1, 1});
        InstanceDesc d = s.r.instance_desc(plate);
        d.flags = kDoubleSided;
        d.metalness = 1.0f;
        d.roughness = 0.2f;
        s.r.set_instance(plate, d);
    };
    auto image = [](Stage &s) {
        s.r.set_time(0.0);
        s.draw();
        return s.target.read_rgba();
    };

    Stage plain(dev, 20.0f);
    scene(plain);
    const auto without = image(plain);
    plain.r.set_ocean(on);
    const auto with_sky = image(plain);
    plain.r.set_appearance(evening);
    const auto with_evening_sky = image(plain);
    CHECK(with_evening_sky != with_sky);

    // Before the ocean goes on.
    Stage s(dev, 20.0f);
    scene(s);
    s.r.set_environment(none);
    s.r.set_ocean(on);
    CHECK(image(s) == with_sky);
    s.r.set_ocean(off);
    s.r.set_environment(own);
    s.r.set_environment_map(red.data(), 2, 1);
    s.r.set_environment(none);
    s.r.reset_environment_map();
    s.r.set_ocean(on);
    CHECK(image(s) == with_sky);

    // While it is on: its own environment is drawn, then the sky is back, as the sun stands by then.
    s.r.set_environment(none);
    CHECK(image(s) == with_sky);
    s.r.set_environment(own);
    CHECK(image(s) != with_sky);
    s.r.set_appearance(evening);
    s.r.set_environment(none);
    CHECK(image(s) == with_evening_sky);
    s.r.set_environment_map(red.data(), 2, 1);
    CHECK(image(s) != with_evening_sky);
    s.r.reset_environment_map();
    CHECK(image(s) == with_evening_sky);
    s.r.set_ocean(off);
    CHECK(!s.r.environment().enabled);
    CHECK(image(s) == without);

    // An environment of its own when the ocean goes on, and off later: the background is the sky's too, unless the
    // host has set one meanwhile.
    Stage t(dev, 20.0f);
    scene(t);
    t.r.set_environment(own);
    t.r.set_ocean(on);
    t.r.set_environment(none);
    CHECK(image(t) == with_sky);
    t.r.set_background(0.8f, 0.2f, 0.4f);
    t.r.set_environment(own);
    t.r.set_environment(none);
    t.r.set_ocean(off);
    const auto c = (t.draw(), t.center());
    CHECK(c[0] == 204 && c[1] == 51 && c[2] == 102);
}

// What a section plane cuts away casts no shadow on the water either: the shadow map, which is kept from frame to
// frame, is drawn again when the planes change, and only parts the planes apply to are cut.
void test_cut_parts_cast_no_shadow_on_the_water(NativeDevice &dev) {
    const auto sun = fx::ocean_sun_direction();
    const float x = 50 * sun[0], y = 50 * sun[1], z = 50 * sun[2];
    Stage s(dev, 20.0f);
    const uint32_t part =
        add_quad(s.r, {x - 6, y - 6, z, x + 6, y - 6, z, x + 6, y + 6, z, x - 6, y + 6, z}, {1, 1, 1, 1}, kClipped);
    OceanDesc ocean;
    ocean.enabled = true;
    ocean.wind_speed = 3.0f;
    ocean.seabed = false;
    s.r.set_time(0.0);
    auto brightness = [&](bool shadows) {
        ocean.shadows = shadows;
        s.r.set_ocean(ocean);
        s.draw();
        const auto c = mean_center(s.target.read_rgba(), Stage::kSize);
        return c[0] + c[1] + c[2];
    };
    const double lit = brightness(false);
    CHECK(brightness(true) < 0.75 * lit);
    const float low[4] = {0, 0, -1, 10}; // keeps what is under z = 10
    s.r.set_clip_planes(low, 1);
    CHECK(std::fabs(brightness(true) - lit) < 1);
    s.r.set_clip_planes(nullptr, 0);
    CHECK(brightness(true) < 0.75 * lit);
    s.r.set_clip_planes(low, 1);
    InstanceDesc d = s.r.instance_desc(part);
    d.flags &= ~uint32_t(kClipped);
    s.r.set_instance(part, d);
    CHECK(brightness(true) < 0.75 * lit);
}

// Renderer::set_ocean sanitizes bad input instead of crashing or hanging the simulation.
void test_bad_input_does_not_crash(NativeDevice &dev) {
    Stage s(dev, 50.0f);
    OceanDesc ocean;
    ocean.enabled = true;
    ocean.wind_speed = -100.0f;
    ocean.fetch = -1.0f;
    ocean.swell_period = 0.0f;
    ocean.patch_size = 0.0f;
    s.r.set_ocean(ocean);
    s.r.set_time(0.5);
    s.draw(); // must not crash or hang
    CHECK(true);
}

} // namespace

// The settings as a host's JSON has them (what the browser's setOcean takes): every key reaches its field, and
// what is left out, of the wrong type or out of range falls back.
void test_settings_from_json() {
    const OceanDesc none, d = ocean_from_json("{}");
    CHECK(d.enabled && d.transparent && d.seabed && d.reflections && d.shadows && !d.cutaway && !d.cutaway_steel);
    CHECK(d.clarity == none.clarity && d.water_depth == 0.0f && d.cutaway_direction == OceanCut::Camera);
    const OceanDesc o = ocean_from_json(R"({"enabled":true,"transparent":false,"clarity":40,"seabed":false,
        "waterDepth":85,"cutaway":true,"cutawayDirection":"y","cutawayPosition":-0.5,"cutawaySteel":true,
        "quality":"high","reflections":false,"shadows":false})");
    CHECK(!o.transparent && o.clarity == 40.0f && !o.seabed && o.water_depth == 85.0f);
    CHECK(o.cutaway && o.cutaway_direction == OceanCut::Y && o.cutaway_position == -0.5f && o.cutaway_steel);
    CHECK(o.quality == OceanQuality::High && !o.reflections && !o.shadows);
    CHECK(ocean_from_json(R"({"cutawayDirection":"x"})").cutaway_direction == OceanCut::X);
    const OceanDesc bad = ocean_from_json(R"({"cutaway":true,"cutawayDirection":7,"cutawayPosition":90})");
    CHECK(bad.cutaway && bad.cutaway_direction == OceanCut::Camera && bad.cutaway_position == 4.0f);
    // `absorption` alone, from before `clarity`: it decides.
    CHECK(ocean_from_json(R"({"absorption":0.3})").clarity == 0.0f);
    bool threw = false;
    try {
        ocean_from_json("{");
    } catch (const std::exception &) {
        threw = true;
    }
    CHECK(threw);
}

int main() {
    std::unique_ptr<NativeDevice> dev;
    try {
        dev = std::make_unique<NativeDevice>();
    } catch (const std::exception &e) {
        std::printf("SKIPPED: no adapter to draw with (%s)\n", e.what());
        return 77;
    }
    std::printf("adapter: %s (%s)\n", dev->info().device.c_str(), dev->info().backend.c_str());
    test_ocean_draws_and_animates(*dev);
    test_quality_tiers(*dev);
    test_reflections_on_off_and_empty_scene(*dev);
    test_level_update_while_enabled_moves_the_water(*dev);
    test_ocean_enables_environment_after_routine_set_background(*dev);
    test_submerged_part_fades_with_depth(*dev);
    test_refraction_leaves_parts_above_the_water_alone(*dev);
    test_ocean_off_leaves_the_frame_alone(*dev);
    test_gpu_culled_frame_sees_through_the_water(*dev);
    test_cutaway_takes_the_water_on_the_viewers_side(*dev);
    test_cutaway_cuts_the_steel_when_asked(*dev);
    test_camera_under_water(*dev);
    test_far_plane_does_not_end_the_sea(*dev);
    test_cpu_knows_the_gpus_waves(*dev);
    test_clouds(*dev);
    test_foam_at_the_waterline(*dev);
    test_foam_goes_with_the_wind(*dev);
    test_spray_in_a_storm(*dev);
    test_water_piles_up(*dev);
    test_floating_part_moves_with_the_waves(*dev);
    test_steel_is_wet_where_the_waves_have_been(*dev);
    test_wet_edge_moves_smoothly(*dev);
    test_seabed(*dev);
    test_controlled_camera_keeps_the_near_water(*dev);
    test_reflection_starts_at_the_waterline(*dev);
    test_shadow_on_the_water(*dev);
    test_shadow_in_the_water(*dev);
    test_ocean_passes_after_the_scene_buffers_grow(*dev);
    test_ocean_off_restores_background_and_environment(*dev);
    test_ocean_has_its_sky_when_the_host_has_no_environment(*dev);
    test_cut_parts_cast_no_shadow_on_the_water(*dev);
    test_settings_from_json();
    test_bad_input_does_not_crash(*dev);
    std::printf("%d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
