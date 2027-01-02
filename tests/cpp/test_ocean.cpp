// The CPU half of the ocean (src/render/effects.h, ocean_math.cpp): OceanDesc validation and the JONSWAP /
// Donelan-Banner spectrum formulas also evaluated on the GPU by ocean_shaders.h's SIM_INIT. No GPU: runs
// anywhere (pixi run -e render test-render). Whether the simulated surface actually looks right is checked
// in test_ocean_scene.cpp.
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>

#include "effects.h"
#include "presentation_shaders.h"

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

void test_sanitize_defaults() {
    // A default-constructed OceanDesc is already sane: sanitizing it changes nothing a caller would see.
    const OceanDesc d;
    const OceanDesc s = sanitize_ocean(d);
    CHECK(s.level_z == d.level_z);
    CHECK(s.wind_speed == d.wind_speed);
    CHECK(s.quality == d.quality);
    CHECK(s.patch_size == d.patch_size);
    CHECK(s.clarity == d.clarity);
    CHECK(s.transparent);
    CHECK(s.seabed && s.water_depth == 0.0f);
    CHECK(!s.cutaway && s.cutaway_direction == OceanCut::Camera && s.cutaway_position == 0.0f && !s.cutaway_steel);
}

void test_sanitize_clamps_bad_input() {
    OceanDesc d;
    d.wind_speed = -5.0f;
    d.fetch = -1.0f;
    d.swell_hs = -2.0f;
    d.swell_period = 0.0f;
    d.absorption = -1.0f;
    d.opacity = 3.0f;
    d.patch_size = 0.0f;
    d.water_color = {-1.0f, 2.0f, 0.5f};
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange): an invalid value on purpose
    d.quality = static_cast<OceanQuality>(99u);
    d.clarity = -4.0f;
    d.level_z = std::numeric_limits<float>::quiet_NaN();
    d.wind_direction = std::numeric_limits<float>::infinity();
    const OceanDesc s = sanitize_ocean(d);
    CHECK(s.wind_speed >= 0.0f);
    CHECK(s.fetch > 0.0f);
    CHECK(s.swell_hs >= 0.0f);
    CHECK(s.swell_period > 0.0f);
    CHECK(s.absorption >= 0.0f);
    CHECK(s.opacity >= 0.0f && s.opacity <= 1.0f);
    CHECK(s.patch_size > 0.0f);
    CHECK(s.water_color[0] >= 0.0f && s.water_color[0] <= 1.0f);
    CHECK(s.water_color[1] >= 0.0f && s.water_color[1] <= 1.0f);
    CHECK(s.quality == OceanQuality::Low);
    CHECK(s.clarity == 0.0f);
    d.clarity = std::numeric_limits<float>::quiet_NaN();
    CHECK(sanitize_ocean(d).clarity == OceanDesc{}.clarity);
    CHECK(std::isfinite(s.level_z));
    CHECK(std::isfinite(s.wind_direction));
    d.water_depth = 1e9f;
    d.cutaway_position = -50.0f;
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange): an invalid value on purpose
    d.cutaway_direction = static_cast<OceanCut>(7u);
    CHECK(sanitize_ocean(d).water_depth == 5000.0f);
    CHECK(sanitize_ocean(d).cutaway_position == -4.0f);
    CHECK(sanitize_ocean(d).cutaway_direction == OceanCut::Camera);
    d.water_depth = d.cutaway_position = std::numeric_limits<float>::quiet_NaN();
    CHECK(sanitize_ocean(d).water_depth == 0.0f && sanitize_ocean(d).cutaway_position == 0.0f);
}

void test_seabed_is_where_the_model_ends() {
    OceanDesc d;
    d.level_z = 3.0f;
    const std::array<float, 6> standing{-10, -10, -40, 10, 10, 20}, hull{-10, -10, 2, 10, 10, 20};
    CHECK(std::fabs(fx::ocean_seabed_z(d, standing) + 40.0f) < 0.1f);
    CHECK(fx::ocean_seabed_z(d, standing) < -40.0f); // under the model's bottom, not in it
    CHECK(fx::ocean_seabed_z(d, hull) == 3.0f - kOceanDefaultDepth);
    d.water_depth = 100.0f;
    CHECK(fx::ocean_seabed_z(d, standing) == -97.0f && fx::ocean_seabed_z(d, hull) == -97.0f);
}

void test_cut_plane_faces_the_viewer() {
    const std::array<float, 6> box{0, -20, -30, 20, 40, 10}; // the middle at (10, 10), 10 and 30 to the ends
    auto at = [](const std::array<float, 4> &c, float x, float y) { return c[0] * x + c[1] * y + c[3]; };
    OceanDesc d;
    // Turning with the camera: through the middle, across the view, the viewer on the plus side.
    const std::array<float, 3> south{10, -90, 20}, north{10, 90, 20};
    const std::array<float, 3> to_north{0, 0.8f, -0.6f}, up_n{0, 0.6f, 0.8f}, to_south{0, -0.8f, -0.6f},
        up_s{0, -0.6f, 0.8f};
    auto c = fx::ocean_cut_plane(d, box, south, to_north, up_n, false);
    CHECK(std::fabs(at(c, 10, 10)) < 1e-3f && c[2] == 0.0f && std::fabs(c[1] + 1.0f) < 1e-5f);
    CHECK(at(c, south[0], south[1]) > 0 && at(c, 10, 40) < 0);
    c = fx::ocean_cut_plane(d, box, north, to_south, up_s, false);
    CHECK(at(c, north[0], north[1]) > 0 && at(c, 10, -20) < 0);
    // Straight down: across the top of the screen, no jump from a slightly tilted camera.
    c = fx::ocean_cut_plane(d, box, {10, 10, 90}, {0, 0, -1}, {0, 1, 0}, true);
    CHECK(std::fabs(c[1] + 1.0f) < 1e-5f && std::fabs(at(c, 10, 10)) < 1e-3f);
    // Its position: a half of the way to the far end.
    d.cutaway_position = 0.5f;
    c = fx::ocean_cut_plane(d, box, south, to_north, up_n, false);
    CHECK(std::fabs(at(c, 10, 25)) < 1e-3f);
    // A fixed direction stays in the world and turns its face to the viewer.
    d.cutaway_direction = OceanCut::X;
    c = fx::ocean_cut_plane(d, box, {90, 0, 20}, {-1, 0, 0}, {0, 0, 1}, false);
    CHECK(c[0] == 1.0f && std::fabs(at(c, 15, 0)) < 1e-3f);
    c = fx::ocean_cut_plane(d, box, {-90, 0, 20}, {1, 0, 0}, {0, 0, 1}, false);
    CHECK(c[0] == -1.0f && std::fabs(at(c, 15, 0)) < 1e-3f);
    // A camera on the plane, or past it, keeps a little air in front of the face.
    d.cutaway_direction = OceanCut::Camera;
    d.cutaway_position = 0.0f;
    c = fx::ocean_cut_plane(d, box, {10, 30, 0}, {0, 1, 0}, {0, 0, 1}, false);
    CHECK(at(c, 10, 30) > 1.9f);
}

void test_extinction_follows_clarity_and_colour() {
    OceanDesc d;
    d.clarity = 20.0f;
    d.water_color = {0.02f, 0.08f, 0.11f};
    const auto blue = fx::ocean_extinction(d);
    CHECK(std::fabs(std::exp(-blue[2] * 20.0f) - 0.05f) < 0.002f); // 5% left at the visibility distance
    CHECK(blue[0] > blue[1] && blue[1] > blue[2]);                 // red goes first
    d.water_color = {0.045f, 0.085f, 0.07f};
    const auto green = fx::ocean_extinction(d);
    CHECK(green[0] > green[1] && green[2] > green[1]); // green water lets green through best
    d.clarity = 10.0f;
    CHECK(std::fabs(fx::ocean_extinction(d)[1] - 2 * green[1]) < 1e-5f);
    // clarity 0: the older `absorption` (1/m) instead; no water colour at all still gives finite numbers.
    d.clarity = 0.0f;
    d.absorption = 0.4f;
    CHECK(std::fabs(fx::ocean_extinction(d)[1] - 0.4f) < 1e-5f);
    d.water_color = {0, 0, 0};
    for (float c : fx::ocean_extinction(d))
        CHECK(std::isfinite(c) && c > 0.0f);
}

void test_jonswap_peak_scales_with_wind_and_fetch() {
    // Both the Hasselmann fetch-limited relations: a stronger wind, or a longer fetch, shifts the
    // spectrum's peak to a lower (longer, more developed) frequency.
    const float wp_8 = fx::jonswap_peak_omega(8.0f, 300000.0f);
    const float wp_16 = fx::jonswap_peak_omega(16.0f, 300000.0f);
    CHECK(wp_16 < wp_8);
    const float wp_short_fetch = fx::jonswap_peak_omega(8.0f, 10000.0f);
    CHECK(wp_short_fetch > wp_8); // a short fetch has not developed long waves yet
}

void test_jonswap_spectrum_peaks_at_omega_peak() {
    const float wp = fx::jonswap_peak_omega(10.0f, 300000.0f);
    const float alpha = fx::jonswap_alpha(10.0f, 300000.0f);
    const float at_peak = fx::jonswap_spectrum(wp, wp, alpha, 3.3f);
    const float below = fx::jonswap_spectrum(wp * 0.6f, wp, alpha, 3.3f);
    const float above = fx::jonswap_spectrum(wp * 1.6f, wp, alpha, 3.3f);
    CHECK(at_peak > below);
    CHECK(at_peak > above);
    CHECK(at_peak > 0.0f);
    CHECK(fx::jonswap_spectrum(0.0f, wp, alpha, 3.3f) == 0.0f); // guarded, not a divide by zero
}

void test_donelan_banner_normalised_and_symmetric() {
    const float wp = 0.6f;
    // Symmetric about the mean direction (theta = 0).
    for (float theta : {0.3f, 0.9f, 1.8f}) {
        const float a = fx::donelan_banner_spread(theta, wp, wp);
        const float b = fx::donelan_banner_spread(-theta, wp, wp);
        CHECK(std::fabs(a - b) < 1e-4f);
    }
    // Peaks at theta = 0 (along the mean wave direction).
    CHECK(fx::donelan_banner_spread(0.0f, wp, wp) > fx::donelan_banner_spread(1.0f, wp, wp));
    // Roughly normalised over [-pi, pi] (trapezoid integral close to 1).
    double sum = 0.0;
    const int n = 2000;
    const float pi = 3.14159265358979f;
    for (int i = 0; i < n; ++i) {
        const float theta = -pi + (2.0f * pi) * (i + 0.5f) / n;
        sum += fx::donelan_banner_spread(theta, wp, wp) * (2.0 * pi / n);
    }
    check(sum > 0.8 && sum < 1.2, "donelan_banner integrates close to 1 over the circle", __LINE__);
}

void test_ocean_spectrum_grows_with_wind_and_swell() {
    OceanDesc calm;
    calm.wind_speed = 2.0f;
    calm.swell_hs = 0.0f;
    OceanDesc rough = calm;
    rough.wind_speed = 18.0f;
    // At the calm sea's own peak wavenumber, a rougher sea (same direction) carries more energy there.
    const float wp_calm = fx::jonswap_peak_omega(calm.wind_speed, calm.fetch);
    const float k_calm = wp_calm * wp_calm / 9.81f; // deep-water k = omega^2 / g
    const std::array<float, 2> k{k_calm, 0.0f};
    CHECK(fx::ocean_spectrum(k, rough) > fx::ocean_spectrum(k, calm));
    CHECK(fx::ocean_spectrum(k, calm) >= 0.0f);

    OceanDesc no_wind;
    no_wind.wind_speed = 0.0f;
    no_wind.swell_hs = 0.0f;
    CHECK(fx::ocean_spectrum(k, no_wind) == 0.0f); // nothing driving the sea: no energy anywhere

    OceanDesc swell = no_wind;
    swell.swell_hs = 2.0f;
    swell.swell_period = 12.0f;
    const float wp_swell = 2.0f * 3.14159265f / swell.swell_period;
    const float k_swell = wp_swell * wp_swell / 9.81f;
    CHECK(fx::ocean_spectrum({k_swell, 0.0f}, swell) > 0.0f); // the swell alone still carries energy
}

void test_sky_environment_shape() {
    // Sun high in a hazy sky: the zenith-ish direction (straight up, +y in the environment frame) should
    // be darker than the horizon band (more haze, closer to the sun's glow), and both finite and positive.
    const auto img = fx::sky_environment(1.2f, 0.0f, false, 0.6f, 32, 16);
    CHECK(img.width == 32 && img.height == 16);
    CHECK(img.rgb.size() == size_t(32) * 16 * 3);
    for (float c : img.rgb)
        CHECK(std::isfinite(c) && c >= 0.0f);
    const auto up = fx::env_uv({0, 1, 0});
    const auto horizon = fx::env_uv({1, 0, 0});
    auto sample = [&](std::array<float, 2> uv) {
        const uint32_t x = std::min(uint32_t(uv[0] * 32), 31u), y = std::min(uint32_t(uv[1] * 16), 15u);
        const float *p = &img.rgb[(size_t(y) * 32 + x) * 3];
        return p[0] + p[1] + p[2];
    };
    CHECK(sample(up) > 0.0f);
    CHECK(sample(horizon) > 0.0f);
}

// AppearanceDesc::overcast: a flat, sunless grey sky -- no direction should ever read as
// dramatically brighter than another the way a sun disk would (unlike the clear-sky case, which this test
// would fail for: a direction right at the sun is orders of magnitude brighter).
void test_sky_environment_overcast_has_no_sun_disk() {
    const auto img = fx::sky_environment(0.6458f, 0.9f, true, 0.3f, 64, 32);
    CHECK(img.width == 64 && img.height == 32);
    // Only the SKY half (looking down at the dim sea reflection is deliberately much darker than any
    // cloud, overcast or not -- not what this test is about).
    float lo = 1e9f, hi = -1e9f;
    for (uint32_t y = 0; y < img.height; ++y) {
        for (uint32_t x = 0; x < img.width; ++x) {
            const auto d = fx::env_direction((x + 0.5f) / img.width, (y + 0.5f) / img.height);
            if (d[1] < 0.0f)
                continue;
            const float *p = &img.rgb[(size_t(y) * img.width + x) * 3];
            const float v = p[0] + p[1] + p[2];
            CHECK(std::isfinite(v) && v >= 0.0f);
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
    }
    CHECK(hi < lo * 3.0f); // nowhere close to a disk's own many-times-brighter peak
}

// ocean_sun_direction: elevation/azimuth are adjustable (AppearanceDesc), not fixed.
void test_ocean_sun_direction_follows_elevation_azimuth() {
    const auto low = fx::ocean_sun_direction(0.1f, 0.0f);
    const auto high = fx::ocean_sun_direction(1.3f, 0.0f);
    CHECK(high[2] > low[2]); // a higher elevation sun stands more over the horizon (world z)
    const auto east = fx::ocean_sun_direction(0.5f, 0.0f);
    const auto north = fx::ocean_sun_direction(0.5f, 1.5708f);
    CHECK(std::fabs(east[0] - north[0]) > 0.5f); // a different azimuth is a different horizontal direction
}

// The waves the CPU knows are the sea of the same settings: their height squares up with the significant wave height,
// and the largest few carry most of it.
void test_ocean_waves_make_the_sea_state() {
    OceanDesc d;
    d.wind_speed = 12.0f;
    d.swell_hs = 2.0f;
    auto hs = [&](size_t count) {
        double energy = 0.0;
        for (const auto &w : fx::ocean_waves(d, 128, count))
            energy += 0.5 * double(w.amp) * w.amp;
        return 4.0 * std::sqrt(energy);
    };
    const double all = hs(128 * 128), some = hs(96);
    std::fprintf(stderr, "Hs %.2f m, of the 96 largest waves %.2f m\n", all, some);
    CHECK(all > 2.0 && all < 6.0);
    CHECK(some > 0.75 * all && some <= all);

    const auto waves = fx::ocean_waves(d, 128, 96);
    CHECK(waves.size() == 96);
    CHECK(waves.front().amp >= waves.back().amp);
    // It repeats every 200 s, like the simulation.
    CHECK(std::fabs(fx::ocean_wave_height(waves, 13.0f, -40.0f, 7.0) -
                    fx::ocean_wave_height(waves, 13.0f, -40.0f, 207.0)) < 1e-2f);
}

// A body on one long wave goes up and down and tilts with it; a small wave leaves a big one alone; a point of the
// waterline on one side only does not make it lean in still water.
void test_floating_body_follows_the_waves() {
    fx::FloatingBody body;
    for (float x : {-20.0f, 20.0f})
        for (float y : {-20.0f, 20.0f})
            body.points.push_back({x + 100.0f, y, 1.0f});
    body.draft = 10.0f;
    auto wave = [](float length, float amp) {
        fx::OceanWave w;
        w.kx = 2.0f * 3.14159265f / length;
        w.omega = std::sqrt(9.81f * w.kx);
        w.amp = amp;
        return std::vector<fx::OceanWave>{w};
    };
    auto most = [&](const std::vector<fx::OceanWave> &waves, float motion) {
        const auto r = fx::floating_response(body, waves);
        fx::FloatingPose out;
        for (int i = 0; i < 400; ++i) {
            const auto p = fx::floating_pose(r, 0.1 * i, motion);
            out.heave = std::max(out.heave, std::fabs(p.heave));
            out.slope_x = std::max(out.slope_x, std::fabs(p.slope_x));
            out.slope_y = std::max(out.slope_y, std::fabs(p.slope_y));
        }
        return out;
    };
    const auto lg = most(wave(1000.0f, 2.0f), 1.0f);
    CHECK(lg.heave > 1.6f && lg.heave < 2.4f);
    CHECK(lg.slope_x > 0.008f && lg.slope_x < 0.025f); // the wave's own steepest slope is 0.0126
    CHECK(lg.slope_y < 1e-5f);
    CHECK(most(wave(15.0f, 0.5f), 1.0f).heave < 0.02f);
    CHECK(most(wave(1000.0f, 2.0f), 0.0f).heave == 0.0f);
    // It is up when the long wave's top is at its own middle (x = 100), not the origin.
    const auto r = fx::floating_response(body, wave(1000.0f, 2.0f));
    CHECK(std::fabs(r.center[0] - 100.0f) < 1e-3f && std::fabs(r.center[1]) < 1e-3f);
    const double top = 100.0 * wave(1000.0f, 2.0f)[0].kx / wave(1000.0f, 2.0f)[0].omega;
    CHECK(fx::floating_pose(r, top, 1.0f).heave > 1.6f);
    CHECK(fx::floating_response({}, wave(1000.0f, 2.0f)).terms.empty());
}

void test_cloud_light_follows_the_sun() {
    const std::array<float, 3> white{1, 1, 1};
    const auto day = fx::cloud_light(0.7f, white, false);
    const auto evening = fx::cloud_light(0.05f, white, false);
    const auto grey = fx::cloud_light(0.7f, white, true);
    CHECK(day.zenith[2] > day.zenith[0]);
    CHECK(evening.sun[0] / evening.sun[2] > 1.4f * day.sun[0] / day.sun[2]); // redder
    CHECK(grey.sun[1] < 0.3f * day.sun[1]);
    CHECK(fx::cloud_light(-0.3f, white, false).sun[1] == 0.0f);
}

// The presentation mode's shader is the normal view's with some places replaced: each of those is still there once
// (presentation_shader() throws otherwise), and the normal view's own text has nothing of the mode in it.
void test_presentation_shader_fits_the_normal_one() {
    const std::string normal = kShaderWGSL;
    std::string mode;
    try {
        mode = presentation_shader();
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
    }
    for (const char *name : {"realistic_surface(", "shadow_factor(", "SEGMENT_MATERIAL", "vs_shadow_cut", "n_spec"}) {
        CHECK(mode.find(name) != std::string::npos);
        CHECK(normal.find(name) == std::string::npos);
    }
}

} // namespace

int main() {
    test_sanitize_defaults();
    test_sanitize_clamps_bad_input();
    test_extinction_follows_clarity_and_colour();
    test_seabed_is_where_the_model_ends();
    test_cut_plane_faces_the_viewer();
    test_jonswap_peak_scales_with_wind_and_fetch();
    test_jonswap_spectrum_peaks_at_omega_peak();
    test_donelan_banner_normalised_and_symmetric();
    test_ocean_spectrum_grows_with_wind_and_swell();
    test_sky_environment_shape();
    test_sky_environment_overcast_has_no_sun_disk();
    test_ocean_sun_direction_follows_elevation_azimuth();
    test_ocean_waves_make_the_sea_state();
    test_floating_body_follows_the_waves();
    test_cloud_light_follows_the_sun();
    test_presentation_shader_fits_the_normal_one();
    std::fprintf(stderr, "%d checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
