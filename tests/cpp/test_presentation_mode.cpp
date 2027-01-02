// The presentation mode's switch (Renderer::set_presentation_mode): off, the renderer makes the calls to WebGPU it
// makes without any of the mode's settings, call by call; on and off again, it goes back to them and lets go of what
// the mode held. Every call is recorded by wgpu_calls.h. Needs a device; skips itself (exit code 77) without one.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "native_device.h"
#include "presentation_shaders.h"
#include "renderer.h"
#include "shaders.h"
#include "wgpu_calls.h"

using namespace adacpp::render;

namespace {

int failures = 0, checks = 0;

void check(bool ok, const char *what, int line) {
    ++checks;
    if (!ok) {
        ++failures;
        std::printf("FAIL line %d: %s\n", line, what);
    }
}
#define CHECK(x) check((x), #x, __LINE__)

using Trace = std::vector<std::string>;
using Image = std::vector<uint8_t>;

// The same calls; prints the first one that differs.
void check_same(const Trace &a, const Trace &b, int line) {
    ++checks;
    if (a == b)
        return;
    ++failures;
    size_t i = 0;
    while (i < a.size() && i < b.size() && a[i] == b[i])
        ++i;
    std::printf("FAIL line %d: %zu and %zu calls, first different at %zu:\n  %s\n  %s\n", line, a.size(), b.size(), i,
                i < a.size() ? a[i].c_str() : "(none)", i < b.size() ? b[i].c_str() : "(none)");
}
#define CHECK_SAME(a, b) check_same((a), (b), __LINE__)

bool mentions(const Trace &trace, const char *what) {
    return std::any_of(trace.begin(), trace.end(),
                       [&](const std::string &l) { return l.find(what) != std::string::npos; });
}

template <typename F> Trace calls_of(F &&f) {
    const size_t from = wgpu_calls::trace.size();
    f();
    return Trace(wgpu_calls::trace.begin() + long(from), wgpu_calls::trace.end());
}

uint32_t add_box(Renderer &r, std::array<float, 3> lo, std::array<float, 3> hi, uint32_t flags = 0, float alpha = 1) {
    std::vector<float> p;
    for (int c = 0; c < 8; ++c)
        for (int k = 0; k < 3; ++k)
            p.push_back(((c >> k) & 1) ? hi[size_t(k)] : lo[size_t(k)]);
    const uint32_t ix[36] = {0, 2, 3, 0, 3, 1, 4, 5, 7, 4, 7, 6, 0, 1, 5, 0, 5, 4,
                             2, 6, 7, 2, 7, 3, 0, 4, 6, 0, 6, 2, 1, 3, 7, 1, 7, 5};
    const uint32_t segments[4] = {0, 18, 18, 18};
    GeometryDesc g;
    g.positions = p.data();
    g.vertex_count = 8;
    g.indices = ix;
    g.index_count = 36;
    g.segments = segments;
    g.segment_count = 2;
    const uint32_t id = r.add_instance(r.add_geometry(g));
    InstanceDesc d;
    d.color = {0.6f, 0.5f, 0.4f, alpha};
    d.roughness = 0.4f;
    d.flags = flags;
    r.set_instance(id, d);
    return id;
}

// Boxes on both sides of z = 0 (one of them see-through), and lines.
struct Stage {
    static constexpr uint32_t kSize = 96;
    Renderer r;
    OffscreenTarget target;
    uint32_t box = 0;

    explicit Stage(NativeDevice &dev) : r(dev.device(), OffscreenTarget::kFormat), target(dev, kSize, kSize) {
        CameraPose pose;
        pose.eye = {6, -14, 5};
        pose.up = {0, 0, 1};
        r.camera().set_up_axis(UpAxis::Z);
        r.camera().set_pose(pose);
        r.set_camera_controlled(true);
        r.set_background(0.1f, 0.2f, 0.3f);
        box = add_box(r, {-3, -1, -4}, {-1, 1, 3}, kClipped | kCapped);
        add_box(r, {1, -1, -1}, {3, 1, 4}, kClipped);
        add_box(r, {-1, -3, 1}, {1, -2, 2}, kTransparent, 0.5f);
        const float line[] = {-4, 0, 3.5f, 4, 0, 3.5f};
        GeometryDesc g;
        g.topology = Topology::Lines;
        g.positions = line;
        g.vertex_count = 2;
        const uint32_t id = r.add_instance(r.add_geometry(g));
        InstanceDesc d;
        d.color = {1, 1, 0, 1};
        r.set_instance(id, d);
    }
    void draw() {
        r.render(target.view(), kSize, kSize);
    }
    Image image() {
        draw();
        return target.read_rgba();
    }
};

// Enough triangles behind the boxes for the frame to be culled on the GPU: other passes, dispatches and indirect draws.
void add_sheets(Renderer &r) {
    constexpr uint32_t n = 224, sheets = 20; // squares a side, 100 352 triangles a sheet: just over two million
    std::vector<float> p;
    std::vector<uint32_t> ix;
    for (uint32_t j = 0; j <= n; ++j)
        for (uint32_t i = 0; i <= n; ++i)
            for (float v : {-8.0f + 16.0f * float(i) / n, 6.0f, -8.0f + 16.0f * float(j) / n})
                p.push_back(v);
    for (uint32_t j = 0; j < n; ++j)
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t a = j * (n + 1) + i, b = a + n + 1;
            for (uint32_t v : {a, a + 1, b + 1, a, b + 1, b})
                ix.push_back(v);
        }
    GeometryDesc g;
    g.positions = p.data();
    g.vertex_count = uint32_t(p.size() / 3);
    g.indices = ix.data();
    g.index_count = uint32_t(ix.size());
    const uint32_t geometry = r.add_geometry(g);
    for (uint32_t i = 0; i < sheets; ++i) {
        InstanceDesc d;
        d.color = {0.3f, 0.5f, 0.6f, 1};
        d.model[12] = 100.0f * float(i); // all but the first out of view: they count, and cost little to draw
        r.set_instance(r.add_instance(geometry), d);
    }
}

// Everything the mode draws, as wild as it gets.
void set_all(Stage &s) {
    OceanDesc ocean;
    ocean.enabled = true;
    ocean.quality = OceanQuality::Low;
    ocean.cutaway = ocean.cutaway_steel = true;
    s.r.set_ocean(ocean);
    AppearanceDesc look;
    look.realistic = true;
    look.shadows = true;
    look.weathering_strength = 0.8f;
    look.jitter_strength = 1.0f;
    look.orange_peel_strength = 1.0f;
    s.r.set_appearance(look);
    SteelMaterial materials[2];
    materials[0].color = {0.7f, 0.1f, 0.1f};
    materials[1].color = {0.1f, 0.6f, 0.1f};
    s.r.set_steel_materials(materials, 2);
    const uint32_t first = 0, second = 1;
    s.r.set_segment_material(s.box, &first, 1, 1);
    s.r.set_segment_finish(s.box, &second, 1, 0.1f);
}

// The kinds of frame there are: plain, cut and capped, single-sampled, HDR; and a pick.
void draw_all(Stage &s, std::vector<Image> &images) {
    images.push_back(s.image());
    images.push_back(s.image());
    const float plane[4] = {0, 1, 0, 0.2f};
    s.r.set_clip_planes(plane, 1);
    s.r.set_section_caps(true);
    images.push_back(s.image());
    s.r.set_section_caps(false);
    s.r.set_clip_planes(nullptr, 0);
    s.r.set_sample_count(1);
    images.push_back(s.image());
    s.r.set_sample_count(4);
    PostSettings post;
    post.hdr = true;
    s.r.set_post(post);
    EnvironmentDesc env;
    env.enabled = true;
    s.r.set_environment(env);
    images.push_back(s.image());
    s.r.pick(40, 48, Stage::kSize, Stage::kSize, [](const PickResult &) {});
}

// Off by default, and nothing but its own call turns it on. With it off, a renderer that is given all of the mode's
// settings makes the very calls of one that is not, from its construction on, and draws the same images.
void test_off_is_the_normal_view(bool culled_on_gpu) {
    std::vector<Image> images[2];
    Trace traces[2];
    wgpu_calls::Counts counts[2];
    for (int with : {0, 1}) {
        NativeDevice dev; // its own: what is made once a device is made in both
        const wgpu_calls::Counts before = wgpu_calls::now;
        traces[with] = calls_of([&] {
            Stage s(dev);
            CHECK(!s.r.presentation_mode());
            if (culled_on_gpu)
                add_sheets(s.r);
            if (with)
                set_all(s);
            draw_all(s, images[with]);
            if (with) {
                set_all(s); // between frames too
                CHECK(!s.r.presentation_mode() && !s.r.animating());
                CHECK(s.r.ocean().enabled && s.r.appearance().realistic); // kept, though
                s.r.set_presentation_mode(false);                         // off already
            }
            draw_all(s, images[with]);
            counts[with] = wgpu_calls::now;
            dev.wait_idle();
        });
        for (int k = 0; k < wgpu_calls::Kinds; ++k) {
            counts[with].made[k] -= before.made[k];
            counts[with].live[k] -= before.live[k];
        }
        counts[with].live_bytes -= before.live_bytes;
        counts[with].written -= before.written;
    }
    CHECK_SAME(traces[0], traces[1]);
    CHECK(counts[0] == counts[1]);
    CHECK(images[0] == images[1]);
    CHECK(!mentions(traces[0], "ocean") && !mentions(traces[0], "shadow") && !mentions(traces[0], "presentation") &&
          !mentions(traces[0], "steel"));
    CHECK(mentions(traces[0], "compute pass adacpp.cull_early") == culled_on_gpu);
    // What the normal view's scene is drawn with.
    CHECK(mentions(traces[0], "bind group layout adacpp.frame_layout 5 entries"));
    CHECK(mentions(traces[0], "pipeline layout adacpp.pipeline_layout 3 groups"));
    CHECK(mentions(traces[0], "buffer adacpp.frame 832 bytes"));
}

// The normal view compiles its own text, whatever the mode's is made of.
void test_the_normal_shader_is_its_own() {
    std::string normal = kShaderWGSL;
    for (const char *name : {"SteelMaterial", "SEGMENT_FINISH", "SEGMENT_MATERIAL", "appearance", "steel", "seed",
                             "shadow", "realistic", "@group(3)", "n_spec"})
        CHECK(normal.find(name) == std::string::npos);
    const std::string token = "{{CLUSTER_VERTS}}";
    normal.replace(normal.find(token), token.size(), std::to_string(Renderer::kClusterMaxTriangles * 3));
    wgpu_calls::shaders.clear();
    NativeDevice dev;
    Stage s(dev);
    s.draw();
    const auto &made = wgpu_calls::shaders;
    CHECK(made.size() == 1 && made[0] == normal);
    s.r.set_presentation_mode(true);
    CHECK(made.size() == 2 && made[1] != normal && made[1].find("{{") == std::string::npos);
}

// On and off again: the calls and the images of a frame are those from before, and nothing the mode held is left.
// On again, it draws what it drew the first time, with as much as it held then.
void test_on_off_and_on_again(bool capped, bool culled_on_gpu) {
    NativeDevice dev;
    Stage s(dev);
    if (culled_on_gpu)
        add_sheets(s.r);
    if (capped) { // the host has caps of its own
        const float plane[4] = {0, 1, 0, 0.2f};
        s.r.set_clip_planes(plane, 1);
        s.r.set_section_caps(true);
    }
    Image before = s.image();
    const Trace frame = calls_of([&] { s.draw(); });
    const wgpu_calls::Counts normal = wgpu_calls::now;

    set_all(s);
    Image on[2];
    wgpu_calls::Counts held[2];
    for (int round : {0, 1}) {
        s.r.set_time(3.0);
        s.r.set_presentation_mode(true);
        CHECK(s.r.presentation_mode() && s.r.animating() && s.r.environment().enabled);
        s.draw();
        on[round] = s.image();
        CHECK(on[round] != before);
        held[round] = wgpu_calls::now;
        s.r.set_presentation_mode(false);
        CHECK(!s.r.presentation_mode() && !s.r.animating() && !s.r.environment().enabled);
        CHECK(s.r.ocean().enabled); // for the next time
        s.r.set_time(0.0);
        CHECK(s.image() == before);
        CHECK_SAME(calls_of([&] { s.draw(); }), frame);
        for (int k = 0; k < wgpu_calls::Kinds; ++k)
            CHECK(wgpu_calls::now.live[k] == normal.live[k]);
        CHECK(wgpu_calls::now.live_bytes == normal.live_bytes);
    }
    CHECK(on[0] == on[1]);
    CHECK(held[0].live_bytes > normal.live_bytes && held[0].live_bytes == held[1].live_bytes);
    for (int k = 0; k < wgpu_calls::Kinds; ++k)
        CHECK(held[0].live[k] == held[1].live[k]);
}

// Two renderers of a device: the mode of one leaves the frames of the other as they are. They share the mode's
// shader, which goes with the last of them.
void test_two_renderers_on_a_device() {
    using wgpu_calls::now;
    NativeDevice dev;
    Stage a(dev), b(dev);
    set_all(a);
    set_all(b);
    a.draw();
    const Image plain = b.image();
    const Trace frame = calls_of([&] { b.draw(); });
    const int64_t shaders = now.live[wgpu_calls::Shaders], pipelines = now.live[wgpu_calls::RenderPipelines];

    a.r.set_presentation_mode(true);
    const Image shown = a.image();
    CHECK(shown != plain);
    CHECK_SAME(calls_of([&] { b.draw(); }), frame);
    CHECK(b.image() == plain);

    CHECK(!mentions(calls_of([&] { b.r.set_presentation_mode(true); }), "shader adacpp.presentation_shader"));
    CHECK(b.image() == shown);
    a.r.set_presentation_mode(false);
    CHECK(a.image() == plain);
    CHECK(b.image() == shown);
    b.r.set_presentation_mode(false);
    CHECK(b.image() == plain);
    CHECK_SAME(calls_of([&] { b.draw(); }), frame);
    CHECK(now.live[wgpu_calls::Shaders] == shaders && now.live[wgpu_calls::RenderPipelines] == pipelines);
}

// Each setting takes effect with the mode, whether it was made before or after switching it on, and a segment's
// paint goes with its instance, not on to the next one that gets the id.
void test_settings_are_kept_for_the_mode() {
    NativeDevice dev;
    Stage early(dev), late(dev);
    set_all(early);
    early.draw();
    early.r.set_presentation_mode(true);
    late.r.set_presentation_mode(true);
    late.draw();
    set_all(late);
    CHECK(early.image() == late.image());

    Stage painted(dev), bare(dev);
    const uint32_t both[2] = {0, 1};
    SteelMaterial red;
    red.color = {0.8f, 0.0f, 0.0f};
    for (Stage *s : {&painted, &bare}) {
        s->r.set_steel_materials(&red, 1);
        if (s == &painted)
            s->r.set_segment_material(s->box, both, 2, 0);
        s->r.remove_instance(s->box);
        CHECK(add_box(s->r, {-3, -1, -4}, {-1, 1, 3}) == s->box);
        s->r.set_presentation_mode(true);
    }
    CHECK(painted.image() == bare.image());
    painted.r.set_segment_material(painted.box, both, 2, 0);
    const Image red_box = painted.image();
    CHECK(red_box != bare.image());
    // Off, the paint is not drawn; what is taken away meanwhile is not there when it is on again.
    painted.r.set_presentation_mode(false);
    painted.draw();
    painted.r.set_segment_material(painted.box, both, 2, -1);
    painted.r.set_presentation_mode(true);
    CHECK(painted.image() == bare.image());
}

// What the host sets while the mode is on stays when it goes off; what the ocean had taken over does not.
void test_the_hosts_own_settings_stay() {
    NativeDevice dev;
    Stage s(dev), never(dev);
    set_all(s);
    s.r.set_presentation_mode(true);
    s.draw();
    EnvironmentDesc env;
    env.enabled = true;
    env.intensity = 0.7f;
    const std::vector<float> sky{2, 0, 0, 0, 0, 2};
    const float plane[4] = {0, 1, 0, 0.2f};
    for (Stage *t : {&s, &never}) {
        t->r.set_background(0.8f, 0.2f, 0.4f);
        t->r.set_environment(env);
        t->r.set_environment_map(sky.data(), 2, 1);
        t->r.set_clip_planes(plane, 1);
        t->r.set_section_caps(true);
        t->draw();
    }
    s.r.set_presentation_mode(false);
    CHECK(s.r.environment().enabled && s.r.environment().intensity == 0.7f);
    CHECK(s.image() == never.image());
    CHECK_SAME(calls_of([&] { s.draw(); }), calls_of([&] { never.draw(); }));
}

// Setting an environment and map before enabling presentation mode with ocean lets the ocean sky take precedence
// while active, and turning presentation mode off restores the exact rendered image and identical WebGPU call trace
// as a renderer that never entered presentation mode.
void test_ocean_with_prior_host_environment() {
    NativeDevice dev;
    Image expected_ocean;
    {
        Stage ocean_only(dev);
        set_all(ocean_only);
        ocean_only.r.set_presentation_mode(true);
        ocean_only.r.set_time(2.0);
        expected_ocean = ocean_only.image();
        ocean_only.r.set_presentation_mode(false);
    }

    Stage s(dev), never(dev);
    EnvironmentDesc env;
    env.enabled = true;
    env.intensity = 1.8f;
    env.rotation = 0.9f;
    const std::vector<float> custom_map{2, 0, 0, 0, 0, 2};

    for (Stage *t : {&s, &never}) {
        t->r.set_environment(env);
        t->r.set_environment_map(custom_map.data(), 2, 1);
    }
    const Image expected = never.image();
    CHECK(s.image() == expected);
    const Trace expected_trace = calls_of([&] { never.draw(); });
    const wgpu_calls::Counts before = wgpu_calls::now;

    set_all(s);
    s.r.set_presentation_mode(true);
    s.r.set_time(2.0);
    const Image active = s.image();
    CHECK(active != expected);
    CHECK(active == expected_ocean);

    s.r.set_presentation_mode(false);
    s.r.set_time(0.0);
    CHECK(s.r.environment().enabled == env.enabled && s.r.environment().intensity == env.intensity &&
          s.r.environment().rotation == env.rotation && s.r.environment().up == env.up);
    CHECK(s.image() == expected);
    CHECK_SAME(calls_of([&] { s.draw(); }), expected_trace);
    for (int k = 0; k < wgpu_calls::Kinds; ++k)
        CHECK(wgpu_calls::now.live[k] == before.live[k]);
    CHECK(wgpu_calls::now.live_bytes == before.live_bytes);
}

} // namespace

int main() {
    try {
        const NativeDevice dev;
        std::printf("adapter: %s (%s)\n", dev.info().device.c_str(), dev.info().backend.c_str());
    } catch (const std::exception &e) {
        std::printf("SKIPPED: no adapter to draw with (%s)\n", e.what());
        return 77;
    }
    test_off_is_the_normal_view(false);
    test_off_is_the_normal_view(true);
    test_the_normal_shader_is_its_own();
    test_on_off_and_on_again(false, false);
    test_on_off_and_on_again(true, false);
    test_on_off_and_on_again(false, true);
    test_two_renderers_on_a_device();
    test_settings_are_kept_for_the_mode();
    test_the_hosts_own_settings_stay();
    test_ocean_with_prior_host_environment();
    std::printf("%d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
