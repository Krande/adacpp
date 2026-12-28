// CPU port of the ocean spectrum formulas evaluated on the GPU by ocean_shaders.h's SIM_INIT (JONSWAP
// fetch-limited wind sea, Donelan-Banner directional spreading, a narrow swell): kept in step with the
// WGSL by hand, the same way effects.cpp's fx:: functions mirror shaders.h / effects_shaders.h. Having
// them here means the spectrum's shape (energy scaling with wind and fetch, symmetry, spreading) is unit
// tested without a GPU; see tests/cpp/test_ocean.cpp.
//
// The formulas themselves, and sanitize_ocean's defaults, are ported from noniv/web-ocean
// (js/wgsl/sim.js, SIM_INIT), MIT licensed:
//
// MIT License
//
// Copyright (c) 2026 Maksymilian Dendura
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "effects.h"

#include <algorithm>
#include <cmath>
#include <complex>

namespace adacpp::render {

namespace {
constexpr float kPi = 3.14159265358979f;
constexpr float kGrav = 9.81f;
// Standard JONSWAP peak-enhancement factor for the wind sea, and for the swell (a narrower, more peaked
// spectrum than a wind sea's), as web-ocean defaults them. Not exposed on OceanDesc, which
// drives the spectrum from wind/fetch/swell alone.
constexpr float kWindGamma = 3.3f;
constexpr float kSwellGamma = 6.0f;

float wrap_angle(float a) {
    return a - 2.0f * kPi * std::floor((a + kPi) / (2.0f * kPi));
}

// Low sun (Evening): warm the whole sky, not just the disk -- a real sunset/sunrise sky reddens well
// beyond the sun itself. Nothing above ~20 deg elevation, all of it at the horizon.
std::array<float, 3> warmed(std::array<float, 3> c, float sun_elevation) {
    const float warm = std::clamp(1.0f - sun_elevation / 0.35f, 0.0f, 1.0f);
    const std::array<float, 3> tint{1.08f, 0.85f, 0.62f};
    for (int k = 0; k < 3; ++k)
        c[k] *= 1.0f + (tint[k] - 1.0f) * warm;
    return c;
}

// The sky's own colours at the horizon and overhead.
struct SkyColors {
    std::array<float, 3> horizon, zenith;
};
SkyColors sky_colors(float sun_elevation, bool overcast, float haze) {
    if (overcast)
        return {warmed({0.58f, 0.60f, 0.62f}, sun_elevation), warmed({0.68f, 0.70f, 0.72f}, sun_elevation)};
    return {warmed({0.55f + 0.30f * haze, 0.62f + 0.20f * haze, 0.72f}, sun_elevation),
            warmed({0.10f, 0.28f, 0.62f}, sun_elevation)};
}

// SIM_INIT's random numbers, the same ones: pcgHash and rand01 in ocean_shaders.h.
uint32_t pcg_hash(uint32_t v) {
    const uint32_t s = v * 747796405u + 2891336453u;
    const uint32_t w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}
float rand01(uint32_t s) {
    return (float(pcg_hash(s) >> 8u) + 0.5f) / 16777216.0f;
}
} // namespace

OceanDesc sanitize_ocean(const OceanDesc &desc) {
    OceanDesc d = desc;
    auto fix = [](float v, float lo, float hi, float fallback) {
        if (!std::isfinite(v))
            return fallback;
        return std::clamp(v, lo, hi);
    };
    d.level_z = std::isfinite(d.level_z) ? d.level_z : 0.0f;
    d.wind_speed = fix(d.wind_speed, 0.0f, 40.0f, 8.0f);
    d.wind_direction = std::isfinite(d.wind_direction) ? wrap_angle(d.wind_direction) : 0.0f;
    d.fetch = fix(d.fetch, 10.0f, 5.0e6f, 300000.0f);
    d.swell_hs = fix(d.swell_hs, 0.0f, 20.0f, 0.0f);
    d.swell_direction = std::isfinite(d.swell_direction) ? wrap_angle(d.swell_direction) : 0.0f;
    d.swell_period = d.swell_period > 0.1f && std::isfinite(d.swell_period) ? d.swell_period : 10.0f;
    for (float &c : d.water_color)
        c = fix(c, 0.0f, 1.0f, 0.0f);
    d.absorption = fix(d.absorption, 0.0f, 10.0f, 0.12f);
    d.opacity = fix(d.opacity, 0.0f, 1.0f, 1.0f);
    d.clarity = fix(d.clarity, 0.0f, 1000.0f, 25.0f);
    if (d.quality != OceanQuality::Low && d.quality != OceanQuality::High)
        d.quality = OceanQuality::Low;
    d.patch_size = d.patch_size > 1.0f && std::isfinite(d.patch_size) ? d.patch_size : 400.0f;
    d.water_depth = d.water_depth > 0.0f ? fix(d.water_depth, 0.5f, 5000.0f, 0.0f) : 0.0f;
    if (d.cutaway_direction != OceanCut::X && d.cutaway_direction != OceanCut::Y)
        d.cutaway_direction = OceanCut::Camera;
    d.cutaway_position = fix(d.cutaway_position, -4.0f, 4.0f, 0.0f);
    d.structure_foam = fix(d.structure_foam, 0.0f, 2.0f, 1.0f);
    d.wetness = fix(d.wetness, 0.0f, 1.0f, 1.0f);
    d.motion = fix(d.motion, 0.0f, 2.0f, 1.0f);
    return d;
}

namespace fx {

std::array<float, 3> ocean_extinction(const OceanDesc &desc) {
    const float clearest = desc.clarity > 0.0f ? 3.0f / desc.clarity : desc.absorption;
    const float top = std::max({desc.water_color[0], desc.water_color[1], desc.water_color[2], 1e-4f});
    std::array<float, 3> c{};
    for (int k = 0; k < 3; ++k)
        c[k] = clearest * std::min(0.45f + 0.55f * top / std::max(desc.water_color[k], 1e-4f), 2.6f);
    return c;
}

float ocean_seabed_z(const OceanDesc &desc, const std::array<float, 6> &bounds) {
    if (desc.water_depth > 0.0f)
        return desc.level_z - desc.water_depth;
    // Less than a couple of metres under water is a floating or a hanging part, not one that stands there.
    // A little lower than it, so the two are never in the same plane.
    if (bounds[2] < desc.level_z - 2.0f)
        return bounds[2] - 0.05f;
    return desc.level_z - kOceanDefaultDepth;
}

std::array<float, 4> ocean_cut_plane(const OceanDesc &desc, const std::array<float, 6> &bounds,
                                     const std::array<float, 3> &eye, const std::array<float, 3> &forward,
                                     const std::array<float, 3> &up, bool ortho) {
    const float cx = 0.5f * (bounds[0] + bounds[3]), cy = 0.5f * (bounds[1] + bounds[4]);
    const float hx = 0.5f * (bounds[3] - bounds[0]), hy = 0.5f * (bounds[4] - bounds[1]);
    float nx, ny, along;
    if (desc.cutaway_direction == OceanCut::Camera) {
        // Away from the viewer: where the camera looks, or, looking straight down (or up), the top (bottom) of
        // the screen. The two together turn smoothly from one to the other.
        const float s = forward[2] < 0.0f ? 1.0f : -1.0f;
        float ax = forward[0] + s * up[0], ay = forward[1] + s * up[1];
        const float l = std::sqrt(ax * ax + ay * ay);
        if (l > 1e-4f)
            ax /= l, ay /= l;
        else
            ax = 0.0f, ay = 1.0f;
        nx = -ax;
        ny = -ay;
        along = -desc.cutaway_position;
    } else {
        const bool x = desc.cutaway_direction == OceanCut::X;
        nx = x ? 1.0f : 0.0f;
        ny = x ? 0.0f : 1.0f;
        along = desc.cutaway_position;
    }
    float c = -(nx * cx + ny * cy + along * (std::fabs(nx) * hx + std::fabs(ny) * hy));
    if (ortho) {
        // Every ray runs along `forward`: the viewer is on the side they come from.
        if (nx * forward[0] + ny * forward[1] > 0.0f)
            nx = -nx, ny = -ny, c = -c;
        return {nx, ny, 0.0f, c};
    }
    float to_eye = nx * eye[0] + ny * eye[1] + c;
    if (to_eye < 0.0f && desc.cutaway_direction != OceanCut::Camera)
        nx = -nx, ny = -ny, c = -c, to_eye = -to_eye;
    if (to_eye < 2.0f)
        c += 2.0f - to_eye;
    return {nx, ny, 0.0f, c};
}

float jonswap_spectrum(float omega, float omega_peak, float alpha, float gamma) {
    if (omega <= 0.0f || omega_peak <= 0.0f)
        return 0.0f;
    const float sigma = omega <= omega_peak ? 0.07f : 0.09f;
    const float d = (omega - omega_peak) / (sigma * omega_peak);
    const float r = std::exp(-0.5f * d * d);
    const float q = omega_peak / omega;
    const float q2 = q * q;
    const float w5 = omega * omega * omega * omega * omega;
    return alpha * kGrav * kGrav / w5 * std::exp(-1.25f * q2 * q2) * std::pow(std::max(gamma, 1.0f), r);
}

float donelan_banner_spread(float theta, float omega, float omega_peak) {
    if (omega_peak <= 0.0f)
        return 0.0f;
    const float ratio = omega / omega_peak;
    float beta;
    if (ratio < 0.95f)
        beta = 2.61f * std::pow(ratio, 1.3f);
    else if (ratio < 1.6f)
        beta = 2.28f * std::pow(ratio, -1.3f);
    else {
        const float eps = -0.4f + 0.8393f * std::exp(-0.567f * std::log(ratio * ratio));
        beta = std::pow(10.0f, eps);
    }
    const float sh = 1.0f / std::cosh(std::clamp(beta * theta, -20.0f, 20.0f));
    return beta / (2.0f * std::tanh(beta * kPi)) * sh * sh;
}

float jonswap_peak_omega(float wind_speed, float fetch) {
    const float u = std::max(wind_speed, 0.1f), f = std::max(fetch, 1.0f);
    return 22.0f * std::pow(kGrav * kGrav / (u * f), 1.0f / 3.0f);
}

float jonswap_alpha(float wind_speed, float fetch) {
    const float u = std::max(wind_speed, 0.1f), f = std::max(fetch, 1.0f);
    return 0.076f * std::pow(u * u / (f * kGrav), 0.22f);
}

// cos^2s(theta/2) spreading (Longuet-Higgins), normalised, for the swell.
static float cos_spread(float theta, float s) {
    const float q = std::sqrt(s + 0.25f) / (2.0f * std::sqrt(kPi));
    return q * std::pow(std::fabs(std::cos(theta * 0.5f)), 2.0f * s);
}

float ocean_spectrum(const std::array<float, 2> &k, const OceanDesc &desc) {
    const float kl = std::sqrt(k[0] * k[0] + k[1] * k[1]);
    if (kl < 1e-5f)
        return 0.0f;
    // Deep-water dispersion with a small capillary correction, as SIM_INIT's omegaOf.
    constexpr float kSurf = 7.4e-5f;
    const float omega = std::sqrt(kGrav * kl + kSurf * kl * kl * kl);
    const float theta = std::atan2(k[1], k[0]);
    float sw = 0.0f;
    if (desc.wind_speed > 0.1f) {
        const float wp = jonswap_peak_omega(desc.wind_speed, desc.fetch);
        const float alpha = jonswap_alpha(desc.wind_speed, desc.fetch);
        sw = jonswap_spectrum(omega, wp, alpha, kWindGamma) *
             donelan_banner_spread(wrap_angle(theta - desc.wind_direction), omega, wp);
    }
    if (desc.swell_hs > 0.001f) {
        const float ws = 2.0f * kPi / std::max(desc.swell_period, 0.1f);
        const float hs4 = desc.swell_hs * 0.25f;
        const float alpha_s =
            hs4 * hs4 * 5.0f * ws * ws * ws * ws / (kGrav * kGrav) * (1.0f - 0.287f * std::log(kSwellGamma));
        sw += jonswap_spectrum(omega, ws, alpha_s, kSwellGamma) *
              cos_spread(wrap_angle(theta - desc.swell_direction), 10.0f);
    }
    return sw;
}

std::vector<OceanWave> ocean_waves(const OceanDesc &desc, uint32_t n, size_t count) {
    constexpr float kSurf = 7.4e-5f;
    constexpr float kCutoff = 0.02f; // SIM_INIT's short-wave cutoff, S.misc.y
    constexpr uint32_t kSeed = 7919u;
    const float length = desc.patch_size, dk = 2.0f * kPi / length;
    const float w0 = 2.0f * kPi / 200.0f; // the simulation repeats every 200 s
    std::vector<OceanWave> waves;
    waves.reserve(size_t(n) * n);
    for (uint32_t y = 0; y < n; ++y) {
        for (uint32_t x = 0; x < n; ++x) {
            OceanWave w;
            w.kx = float(x >= n / 2 ? int(x) - int(n) : int(x)) * dk;
            w.ky = float(y >= n / 2 ? int(y) - int(n) : int(y)) * dk;
            const float kl = std::sqrt(w.kx * w.kx + w.ky * w.ky);
            if (kl < 1e-5f || kl >= kPi * float(n) / length)
                continue;
            const float omega = std::sqrt(kGrav * kl + kSurf * kl * kl * kl);
            const float jacobian = (kGrav + 3.0f * kSurf * kl * kl) / (2.0f * omega) / kl;
            const float s = ocean_spectrum({w.kx, w.ky}, desc) * std::exp(-kl * kl * kCutoff * kCutoff) * jacobian;
            const uint32_t seed = kSeed + y * n + x;
            const float r = std::sqrt(-2.0f * std::log(rand01(seed * 2u + 17u)));
            // An inverse FFT without a factor in front: the two halves of the spectrum make it 2 |a|.
            w.amp = std::sqrt(std::max(s, 0.0f)) * dk * r;
            if (!(w.amp > 0.0f))
                continue;
            w.omega = std::floor(omega / w0) * w0;
            // The texture's first texel is the point 0, and its centre is sampled half a texel further on.
            w.phase = 2.0f * kPi * rand01(seed * 2u + 18u + pcg_hash(seed)) -
                      (w.kx + w.ky) * 0.5f * length / float(n);
            waves.push_back(w);
        }
    }
    const size_t keep = std::min(count, waves.size());
    std::partial_sort(waves.begin(), waves.begin() + std::ptrdiff_t(keep), waves.end(),
                      [](const OceanWave &a, const OceanWave &b) { return a.amp > b.amp; });
    waves.resize(keep);
    return waves;
}

float ocean_wave_height(const std::vector<OceanWave> &waves, float x, float y, double time) {
    double h = 0.0;
    for (const OceanWave &w : waves)
        h += double(w.amp) * std::cos(double(w.kx) * x + double(w.ky) * y - double(w.omega) * time + double(w.phase));
    return float(h);
}

FloatingResponse floating_response(const FloatingBody &body, const std::vector<OceanWave> &waves) {
    FloatingResponse out;
    double sw = 0, sx = 0, sy = 0;
    for (const auto &p : body.points) {
        sw += p[2];
        sx += double(p[2]) * p[0];
        sy += double(p[2]) * p[1];
    }
    if (!(sw > 0.0))
        return out;
    const double cx = sx / sw, cy = sy / sw;
    out.center = {float(cx), float(cy)};
    // The plane through the water at the points, by weighted least squares: its height at the middle is their mean,
    // its slopes solve a 2x2 system. A body narrow in one direction would follow every ripple across it: it is
    // given a few metres.
    double xx = 0, yy = 0, xy = 0;
    for (const auto &p : body.points) {
        const double x = p[0] - cx, y = p[1] - cy;
        xx += p[2] * x * x;
        yy += p[2] * y * y;
        xy += p[2] * x * y;
    }
    xx += sw * 9.0;
    yy += sw * 9.0;
    const double det = xx * yy - xy * xy;
    // A hull's own period in heave, from its draft (wall-sided, and it moves about as much water again), and a
    // slower one in roll and pitch.
    const double wn = std::sqrt(double(kGrav) / (2.2 * std::max(body.draft, 0.5f)));
    auto oscillator = [](double omega, double natural, double damping) {
        const double r = omega / natural;
        return 1.0 / std::complex<double>(1.0 - r * r, -2.0 * damping * r); // time runs as exp(-i omega t)
    };
    out.terms.reserve(waves.size());
    for (const OceanWave &w : waves) {
        std::complex<double> h(0), gx(0), gy(0);
        for (const auto &p : body.points) {
            const auto e = std::polar(double(p[2]), double(w.kx) * p[0] + double(w.ky) * p[1] + double(w.phase));
            h += e;
            gx += e * (p[0] - cx);
            gy += e * (p[1] - cy);
        }
        const double k = std::sqrt(double(w.kx) * w.kx + double(w.ky) * w.ky);
        const double deep = double(w.amp) * std::exp(-k * body.draft);
        const auto heave = h / sw * deep * oscillator(w.omega, wn, 0.25);
        const auto turn = deep * oscillator(w.omega, 0.6 * wn, 0.3);
        const auto a = (gx * yy - gy * xy) / det * turn, b = (gy * xx - gx * xy) / det * turn;
        out.terms.push_back({w.omega, float(heave.real()), float(heave.imag()), float(a.real()), float(a.imag()),
                             float(b.real()), float(b.imag())});
    }
    return out;
}

FloatingPose floating_pose(const FloatingResponse &response, double time, float motion) {
    double heave = 0, sx = 0, sy = 0;
    for (const auto &t : response.terms) {
        // The real part of the response turned by exp(-i omega t).
        const double c = std::cos(double(t.omega) * time), s = std::sin(double(t.omega) * time);
        heave += t.heave_re * c + t.heave_im * s;
        sx += t.sx_re * c + t.sx_im * s;
        sy += t.sy_re * c + t.sy_im * s;
    }
    auto slope = [&](double v) { return float(std::clamp(v * motion, -0.35, 0.35)); };
    return {float(heave * motion), slope(sx), slope(sy)};
}

CloudLight cloud_light(float sun_elevation, const std::array<float, 3> &sun_color, bool overcast, float haze) {
    const SkyColors sky = sky_colors(sun_elevation, overcast, std::clamp(haze, 0.0f, 1.0f));
    CloudLight out;
    out.horizon = sky.horizon;
    out.zenith = sky.zenith;
    // Gone once the sun is under the horizon; under an overcast sky these clouds hang in the shade of the deck.
    const float up = std::clamp(std::sin(sun_elevation) * 8.0f + 0.4f, 0.0f, 1.0f);
    out.sun = warmed(sun_color, sun_elevation);
    for (float &c : out.sun)
        c *= (overcast ? 0.45f : 3.0f) * up;
    return out;
}

std::array<float, 3> ocean_sun_direction(float sun_elevation, float sun_azimuth) {
    return {std::cos(sun_elevation) * std::cos(sun_azimuth), std::cos(sun_elevation) * std::sin(sun_azimuth),
            std::sin(sun_elevation)};
}

EnvImage ocean_sky_environment(float sun_elevation, float sun_azimuth, bool overcast, float haze, uint32_t width,
                               uint32_t height) {
    // The renderer's default environment frame (EnvironmentDesc::up = {0, 0, 1}, rotation = 0) maps a
    // world direction (x, y, z) to the environment's own +y-up frame as (ex, ey, ez) = (x, z, -y) (derived
    // from Renderer::Impl::write_effects' basis for that up/rotation); sky_environment's own sun_dir is
    // (cos(se) sin(az), sin(se), -cos(se) cos(az)) in that frame. Matching the two: se stays the world
    // elevation, and az = pi/2 - (world azimuth).
    return sky_environment(sun_elevation, kPi * 0.5f - sun_azimuth, overcast, haze, width, height);
}

std::array<float, 3> ocean_horizon_color(bool overcast, float haze) {
    haze = std::clamp(haze, 0.0f, 1.0f);
    if (overcast)
        return {0.62f, 0.64f, 0.66f}; // sky_environment's own overcast `cloud`, flat and unsaturated
    return {0.55f + 0.30f * haze, 0.62f + 0.20f * haze, 0.72f}; // sky_environment's own clear-sky `horizon`
}

EnvImage sky_environment(float sun_elevation, float sun_azimuth, bool overcast, float haze, uint32_t width,
                         uint32_t height) {
    haze = std::clamp(haze, 0.0f, 1.0f);
    EnvImage img;
    img.width = width;
    img.height = height;
    img.rgb.resize(size_t(width) * height * 3);
    const float se = std::clamp(sun_elevation, -1.55f, 1.55f);
    const std::array<float, 3> sun_dir{std::cos(se) * std::sin(sun_azimuth), std::sin(se),
                                       -std::cos(se) * std::cos(sun_azimuth)};
    auto apply_warmth = [&](const std::array<float, 3> &c) { return warmed(c, se); };
    const std::array<float, 3> sea{0.015f, 0.05f, 0.07f}; // looking down: a dim sea-coloured underside
    if (overcast) {
        // A flat, bright, sunless cloud deck (soft light, no hard shadows): a little darker toward the horizon (real
        // overcast skies still have SOME gradient), a touch brighter on the sun's own side (clouds are not perfectly
        // opaque), no disk and no haze-dependent tinting at all.
        const SkyColors deck = sky_colors(se, true, haze);
        const std::array<float, 3> &cloud = deck.zenith, &cloud_low = deck.horizon;
        for (uint32_t y = 0; y < height; ++y) {
            for (uint32_t x = 0; x < width; ++x) {
                const auto d = env_direction((x + 0.5f) / width, (y + 0.5f) / height);
                const float up = d[1];
                std::array<float, 3> c{};
                if (up >= 0.0f) {
                    const float t = std::pow(up, 0.6f);
                    for (int k = 0; k < 3; ++k)
                        c[k] = cloud_low[k] + (cloud[k] - cloud_low[k]) * t;
                    // The sun's own side of an overcast sky still reads a little brighter: a very broad,
                    // low-contrast bias, never a disk (exponent 2, not in the thousands).
                    const float cang = std::max(0.0f, d[0] * sun_dir[0] + d[1] * sun_dir[1] + d[2] * sun_dir[2]);
                    const float side = cang * cang * 0.12f;
                    for (float &v : c)
                        v += side;
                } else {
                    const float t = std::min(1.0f, -up * 4.0f);
                    for (int k = 0; k < 3; ++k)
                        c[k] = cloud_low[k] * (1.0f - t) + sea[k] * t;
                }
                std::copy(c.begin(), c.end(), img.rgb.begin() + (size_t(y) * width + x) * 3);
            }
        }
        return img;
    }
    const std::array<float, 3> zenith{0.10f, 0.28f, 0.62f};
    const std::array<float, 3> horizon{0.55f + 0.30f * haze, 0.62f + 0.20f * haze, 0.72f};
    const float sun_strength = 10.0f * (1.0f - 0.6f * haze);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const auto d = env_direction((x + 0.5f) / width, (y + 0.5f) / height);
            const float up = d[1];
            std::array<float, 3> c{};
            if (up >= 0.0f) {
                const float t = std::pow(up, 0.45f + 0.5f * haze);
                for (int k = 0; k < 3; ++k)
                    c[k] = horizon[k] + (zenith[k] - horizon[k]) * t;
                c = apply_warmth(c);
            } else {
                const float t = std::min(1.0f, -up * 4.0f);
                for (int k = 0; k < 3; ++k)
                    c[k] = horizon[k] * (1.0f - t) + sea[k] * t;
                c = apply_warmth(c);
            }
            // The sun disk's own angular size at this texture's resolution (1024x512 equirect, ~0.35 deg a
            // texel): small enough to read as a point, not a glare, yet still a few texels across so it
            // does not flicker between samples as the camera turns. Earlier rounds' 2000/32 and 6000/180
            // put the still-overexposed (> 1.0 before tonemapping) radius at about 4.5/17 deg then 1.2/2.2
            // deg -- both still a visible glare at eye level, not the small bright point a photo shows;
            // these numbers (20000/300, much lower multipliers) bring the glow term under 1.0 everywhere
            // (a gentle brightening, never its own blown-out halo) and the disk's own radius under a
            // degree.
            const float cang = d[0] * sun_dir[0] + d[1] * sun_dir[1] + d[2] * sun_dir[2];
            const float disk = std::pow(std::clamp(cang, 0.0f, 1.0f), 20000.0f);
            const float glow = std::pow(std::clamp(cang, 0.0f, 1.0f), 300.0f) * 0.15f;
            const float s = sun_strength * (disk * 10.0f + glow) * std::max(sun_dir[1] + 0.05f, 0.0f);
            std::array<float, 3> sun_rgb{s, s * 0.92f, s * 0.80f};
            sun_rgb = apply_warmth(sun_rgb);
            for (int k = 0; k < 3; ++k)
                c[k] += sun_rgb[k];
            std::copy(c.begin(), c.end(), img.rgb.begin() + (size_t(y) * width + x) * 3);
        }
    }
    return img;
}

} // namespace fx
} // namespace adacpp::render
