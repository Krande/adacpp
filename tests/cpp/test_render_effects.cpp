// The CPU half of the renderer's realistic visuals (src/render/effects.h): flicker noise, emissive ramps, tone
// mapping and its inverse, half floats, the Radiance .hdr reader and the procedural environment. No GPU: runs
// anywhere (pixi run -e render test-render). What the shaders do with the same formulas is checked in
// test_render_scene.cpp.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "effects.h"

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

bool close(float a, float b, float tol) {
    return std::fabs(a - b) <= tol;
}

void test_flicker() {
    CHECK(fx::flicker_value(1, 3.0, 10.0f, 0.0f) == 1.0f); // no flicker
    float lo = 10, hi = -10, sum = 0, last = fx::flicker_value(5, 0.0, 12.0f, 0.5f), max_step = 0;
    const int n = 20000;
    for (int i = 0; i < n; ++i) {
        const double t = i * 0.001;
        const float v = fx::flicker_value(5, t, 12.0f, 0.5f);
        CHECK(v == fx::flicker_value(5, t, 12.0f, 0.5f)); // deterministic
        lo = std::min(lo, v);
        hi = std::max(hi, v);
        sum += v;
        max_step = std::max(max_step, std::fabs(v - last));
        last = v;
    }
    CHECK(lo >= 0.5f - 1e-5f && hi <= 1.5f + 1e-5f); // 1 +- amount
    CHECK(hi - lo > 0.3f);                           // it does move
    CHECK(close(sum / n, 1.0f, 0.1f));               // around the light's intensity
    CHECK(max_step < 0.05f);                         // continuous: 1 ms steps change it a little
    // Another seed, another flicker; never below zero, however strong.
    int same = 0;
    for (int i = 0; i < 100; ++i)
        same += fx::flicker_value(5, i * 0.1, 12.0f, 0.5f) == fx::flicker_value(6, i * 0.1, 12.0f, 0.5f);
    CHECK(same < 5);
    for (int i = 0; i < 1000; ++i)
        CHECK(fx::flicker_value(9, i * 0.013, 30.0f, 3.0f) >= 0.0f);
}

void test_ramp() {
    EmissiveRampDesc r;
    r.hot_color = {1, 0.5f, 0};
    r.hot_intensity = 10;
    r.cool_color = {0.5f, 0, 0};
    r.cool_intensity = 0;
    r.start = 2.0;
    r.duration = 4.0f;
    r.curve = 1.0f;
    auto v = fx::ramp_value(r, 0.0); // before the start: hot
    CHECK(close(v[0], 10, 1e-5f) && close(v[1], 5, 1e-5f) && close(v[2], 0, 1e-6f));
    v = fx::ramp_value(r, 4.0); // half way: colour and intensity half way
    CHECK(close(v[0], 0.75f * 5, 1e-4f) && close(v[1], 0.25f * 5, 1e-4f));
    v = fx::ramp_value(r, 100.0); // after: cool
    CHECK(close(v[0], 0, 1e-6f));
    // Monotonic for a ramp to black, and a fast early drop with curve < 1.
    float prev = 1e9f;
    for (int i = 0; i <= 40; ++i) {
        const float x = fx::ramp_value(r, 2.0 + i * 0.1)[0];
        CHECK(x <= prev + 1e-6f);
        prev = x;
    }
    EmissiveRampDesc fast = r;
    fast.curve = 0.3f;
    CHECK(fx::ramp_value(fast, 3.0)[0] < fx::ramp_value(r, 3.0)[0]);
    r.duration = 0.0f; // constant
    CHECK(close(fx::ramp_value(r, 50.0)[0], 10, 1e-5f));
}

void test_tone_mapping() {
    // None: clamp.
    auto c = fx::tone_map(ToneMapping::None, {0.25f, 1.5f, -1.0f}, 2.0f);
    CHECK(close(c[0], 0.5f, 1e-6f) && c[1] == 1.0f && c[2] == 0.0f);
    // Neutral keeps mid tones (but for its small offset) and rolls off highlights; ACES compresses everything.
    c = fx::tone_map(ToneMapping::Neutral, {0.5f, 0.5f, 0.5f}, 1.0f);
    CHECK(close(c[0], 0.46f, 1e-4f));
    for (ToneMapping op : {ToneMapping::Neutral, ToneMapping::Aces}) {
        float prev = -1;
        for (float x = 0; x < 50; x *= 1.2f, x += 0.001f) {
            const float y = fx::tone_map(op, {x, x, x}, 1.0f)[1];
            CHECK(y >= prev - 1e-6f && y <= 1.0f);
            prev = y;
        }
        CHECK(fx::tone_map(op, {100, 100, 100}, 1.0f)[0] > 0.95f);
    }
    // three.js' ACESFilmicToneMapping of mid grey at exposure 1.
    c = fx::tone_map(ToneMapping::Aces, {0.18f, 0.18f, 0.18f}, 1.0f);
    CHECK(c[0] > 0.2f && c[0] < 0.35f);
    // The inverse: what the HDR target is cleared to so a background shows unchanged.
    const std::vector<std::array<float, 3>> backgrounds = {{0.0f, 0.0f, 0.0f},
                                                           {0.0423f, 0.0423f, 0.0423f},
                                                           {0.003f, 0.007f, 0.013f},
                                                           {0.8f, 0.85f, 0.9f},
                                                           {0.9f, 0.2f, 0.05f}};
    for (ToneMapping op : {ToneMapping::None, ToneMapping::Neutral, ToneMapping::Aces})
        for (float exposure : {0.5f, 1.0f, 2.0f})
            for (const auto &bg : backgrounds) {
                const auto x = fx::inverse_tone_map(op, bg, exposure);
                const auto y = fx::tone_map(op, x, exposure);
                for (int k = 0; k < 3; ++k)
                    CHECK(close(y[k], bg[k], 2e-4f));
            }
}

void test_half() {
    for (float f : {0.0f, 1.0f, -2.5f, 0.333f, 1000.0f, 6.0e-5f, 65504.0f}) {
        const float back = fx::half_to_float(fx::float_to_half(f));
        CHECK(close(back, f, std::fabs(f) * 1e-3f + 1e-7f));
    }
    CHECK(fx::float_to_half(1.0f) == 0x3c00);
    CHECK(std::isinf(fx::half_to_float(fx::float_to_half(1e6f))));
}

void test_hdr_file() {
    // A 2 x 1 image, flat RGBE: (1, 0.5, 0.25) and (4, 0, 0).
    std::string text = "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 2\n";
    std::vector<uint8_t> bytes(text.begin(), text.end());
    const uint8_t px[8] = {128, 64, 32, 129, 128, 0, 0, 131};
    bytes.insert(bytes.end(), px, px + 8);
    const auto img = fx::decode_hdr(bytes.data(), bytes.size());
    CHECK(img.width == 2 && img.height == 1);
    CHECK(close(img.rgb[0], 1.0f, 1e-6f) && close(img.rgb[1], 0.5f, 1e-6f) && close(img.rgb[2], 0.25f, 1e-6f));
    CHECK(close(img.rgb[3], 4.0f, 1e-6f) && img.rgb[4] == 0.0f);
    // Run-length encoded scanlines: 8 wide, one run of 8 per channel.
    text = "#?RGBE\n\n-Y 1 +X 8\n";
    bytes.assign(text.begin(), text.end());
    const uint8_t rle[] = {2, 2, 0, 8, 128 + 8, 128, 128 + 8, 128, 128 + 8, 0, 128 + 8, 130};
    bytes.insert(bytes.end(), rle, rle + sizeof(rle));
    const auto rimg = fx::decode_hdr(bytes.data(), bytes.size());
    CHECK(rimg.width == 8 && close(rimg.rgb[7 * 3], 2.0f, 1e-6f) && close(rimg.rgb[7 * 3 + 1], 2.0f, 1e-6f));
    bool threw = false;
    try {
        const uint8_t junk[4] = {1, 2, 3, 4};
        fx::decode_hdr(junk, 4);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    CHECK(threw);
}

void test_environment() {
    // Directions and coordinates are inverses; the zenith is row 0.
    for (float u : {0.1f, 0.5f, 0.77f})
        for (float v : {0.2f, 0.5f, 0.9f}) {
            const auto uv = fx::env_uv(fx::env_direction(u, v));
            CHECK(close(uv[0], u, 1e-4f) && close(uv[1], v, 1e-4f));
        }
    CHECK(close(fx::env_direction(0.5f, 0.0f)[1], 1.0f, 1e-6f));
    const auto studio = fx::studio_environment(64, 32);
    CHECK(studio.rgb.size() == 64 * 32 * 3);
    float top = 0, bottom = 0, peak = 0;
    for (uint32_t x = 0; x < 64; ++x) {
        top += studio.rgb[(5 * 64 + x) * 3 + 1];
        bottom += studio.rgb[(28 * 64 + x) * 3 + 1];
    }
    for (float v : studio.rgb) {
        CHECK(v >= 0.0f && std::isfinite(v));
        peak = std::max(peak, v);
    }
    CHECK(top > bottom); // a lit ceiling over a darker floor
    CHECK(peak > 3.0f);  // and softboxes much brighter than both: what metal reflects
    const auto half = fx::resample(studio, 32, 16);
    double a = 0, b = 0;
    for (float v : studio.rgb)
        a += v;
    for (float v : half.rgb)
        b += v;
    CHECK(close(float(a / studio.rgb.size()), float(b / half.rgb.size()), 1e-3f)); // a box filter keeps the mean
}

void test_presets() {
    const EmitterDesc smoke = smoke_emitter({1, 2, 3});
    CHECK(smoke.blend == ParticleBlend::Alpha && smoke.origin[2] == 3.0f && smoke.size_end > smoke.size_start);
}

// No field of an AppearanceDesc or a SteelMaterial gets to a shader as NaN or infinity: it falls back to the
// default. What is only out of range is clamped.
void test_sanitize_non_finite() {
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    for (const float bad : {nan, inf, -inf}) {
        const AppearanceDesc a0;
        AppearanceDesc a;
        a.jitter_strength = a.weathering_strength = a.waterline_z = a.sun_elevation = a.sun_azimuth = bad;
        a.orange_peel_strength = bad;
        a.sun_color = {bad, bad, bad};
        a = sanitize_appearance(a);
        CHECK(a.jitter_strength == a0.jitter_strength);
        CHECK(a.weathering_strength == a0.weathering_strength);
        CHECK(a.waterline_z == a0.waterline_z);
        CHECK(a.sun_elevation == a0.sun_elevation);
        CHECK(a.sun_azimuth == a0.sun_azimuth);
        CHECK(a.orange_peel_strength == a0.orange_peel_strength);
        CHECK(a.sun_color == a0.sun_color);

        const SteelMaterial m0;
        SteelMaterial m;
        m.color = {bad, bad, bad};
        m.roughness = m.orange_peel = m.weathering_bias = m.rust_bias = bad;
        m = sanitize_steel_material(m);
        CHECK(m.color == m0.color && m.roughness == m0.roughness && m.orange_peel == m0.orange_peel);
        CHECK(m.weathering_bias == m0.weathering_bias && m.rust_bias == m0.rust_bias);
    }
    AppearanceDesc wide;
    wide.jitter_strength = 7.0f;
    wide.weathering_strength = -7.0f;
    wide.orange_peel_strength = 7.0f;
    wide = sanitize_appearance(wide);
    CHECK(wide.jitter_strength == 1.0f && wide.weathering_strength == 0.0f && wide.orange_peel_strength == 1.0f);
}

// Schlick Fresnel (fx::fresnel_schlick, shaders.h's own f0 + (1 - f0) * (1 - vdh)^5): at normal incidence
// (vdh = 1) a surface reflects exactly its own f0; at a grazing half-vector (vdh = 0) every surface reflects
// like a mirror (f90 = 1), and the reflectance rises smoothly and monotonically between the two -- the
// "Fresnel rim" a real material's edge shows, checked here as plain numbers, not a rendered pixel.
void test_fresnel() {
    const std::array<float, 3> f0{0.04f, 0.04f, 0.04f}; // a typical dielectric (unpainted glass/plastic look)
    CHECK(close(fx::fresnel_schlick(1.0f, f0)[0], f0[0], 1e-6f));
    CHECK(close(fx::fresnel_schlick(0.0f, f0)[0], 1.0f, 1e-6f));
    float prev = fx::fresnel_schlick(1.0f, f0)[0];
    for (int i = 9; i >= 0; --i) {
        const float f = fx::fresnel_schlick(0.1f * float(i), f0)[0];
        CHECK(f >= prev); // strictly rises (or holds) as the half-vector angle widens
        prev = f;
    }
    // Clamped, not undefined, outside [0, 1] -- a caller (shaders.h always clamps dot() itself too) need
    // not guard this on its own.
    CHECK(close(fx::fresnel_schlick(-0.5f, f0)[0], 1.0f, 1e-6f));
    CHECK(close(fx::fresnel_schlick(1.5f, f0)[0], f0[0], 1e-6f));
    // A metal's f0 is its own colour (effects.cpp/shaders.h: f0 = mix(0.04, albedo, metalness)); Fresnel
    // still lands exactly on it at normal incidence and still rises toward white at grazing.
    const std::array<float, 3> gold{1.0f, 0.78f, 0.34f};
    CHECK(close(fx::fresnel_schlick(1.0f, gold)[1], gold[1], 1e-6f));
    CHECK(fx::fresnel_schlick(0.05f, gold)[1] > gold[1]);
}

// GGX/Smith (fx::brdf_ggx, shaders.h's own copy): the distribution term peaks exactly at the mirror
// direction (l, v and n all aligned, so the half-vector IS the normal) and falls off smoothly away from it
// -- the renderer's own specular highlight, never negative and never NaN/Inf over a sweep of the roughness
// and incidence angles a real scene can hand it (energy stays finite, not necessarily normalised to exactly
// 1 -- this BRDF is multiplied by `irradiance` in fs_main, not asked to integrate to it on its own).
void test_ggx_brdf() {
    const std::array<float, 3> n{0, 0, 1};
    const std::array<float, 3> mirror{0, 0, 1}; // l = v = n: the half-vector is the normal itself
    const std::array<float, 3> f0{0.04f, 0.04f, 0.04f};
    for (float rough : {0.05f, 0.3f, 0.8f}) {
        const float peak = fx::brdf_ggx(mirror, mirror, n, f0, rough)[0];
        CHECK(std::isfinite(peak) && peak > 0.0f);
        // A few degrees off the mirror direction: the GGX lobe must have fallen from its own peak, and
        // fall farther for a smoother (lower-roughness) surface -- a tighter, taller lobe, not a flatter one.
        const std::array<float, 3> off{std::sin(0.1f), 0, std::cos(0.1f)};
        const float near_peak = fx::brdf_ggx(off, mirror, n, f0, rough)[0];
        CHECK(near_peak < peak);
    }
    const float smooth_peak = fx::brdf_ggx(mirror, mirror, n, f0, 0.05f)[0];
    const float rough_peak = fx::brdf_ggx(mirror, mirror, n, f0, 0.8f)[0];
    CHECK(smooth_peak > rough_peak); // a mirror-like surface concentrates energy into a taller, narrower peak

    // A sweep across incidence/roughness never goes negative or non-finite (a sign or divide-by-zero slip
    // would show up here long before it reached a rendered pixel).
    for (float rough : {0.0525f, 0.2f, 0.5f, 0.8f, 1.0f})
        for (int i = 0; i < 10; ++i) {
            const float elev = 0.05f + 0.15f * float(i);
            const std::array<float, 3> l{std::cos(elev), 0, std::sin(elev)};
            const std::array<float, 3> v{std::cos(elev * 0.7f), 0.1f, std::sin(elev * 0.7f)};
            const auto c = fx::brdf_ggx(l, v, n, f0, rough);
            for (float ch : c)
                CHECK(std::isfinite(ch) && ch >= 0.0f);
        }
}

} // namespace

int main() {
    test_flicker();
    test_ramp();
    test_tone_mapping();
    test_half();
    test_hdr_file();
    test_environment();
    test_presets();
    test_sanitize_non_finite();
    test_fresnel();
    test_ggx_brdf();
    std::printf("%d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
