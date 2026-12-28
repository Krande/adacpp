// Realistic-visuals parameters for the renderer, as plain data: post-processing (HDR target, tone mapping,
// bloom), image-based lighting, point lights with flicker, emissive ramps and particle emitters. Also the
// math behind them that runs on the CPU (flicker, ramps, tone mapping and its inverse, environment maps),
// kept free of any GPU so it can be tested anywhere. The shaders (shaders.h, effects_shaders.h) evaluate the
// same formulas; keep the two in step.
//
// Time: every effect that changes over time reads the renderer's clock, Renderer::set_time(seconds). It is a
// timeline, not a wall clock: effects are pure functions of it (nothing accumulates frame to frame), so a
// paused, scrubbed or replayed timeline, and a poster rendered at a given time, all show the same thing.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace adacpp::render {

enum class ToneMapping : uint32_t {
    None = 0,    // clamp: the look of the plain (non-HDR) path
    Neutral = 1, // Khronos PBR Neutral: colours kept up to ~0.8, only highlights rolled off
    Aces = 2,    // ACES filmic, as three.js' ACESFilmicToneMapping
};

// Post-processing. `hdr` off (the default) draws as the renderer always has: straight into the target,
// sRGB-encoded by the shaders, nothing changed and nothing extra paid. On, the scene is drawn into a
// half-float (rgba16float) target in linear light, so colours above 1 (emissive, point lights, the sun of an
// environment) survive, and resolved into the target through bloom and tone mapping. The background
// (set_background) is shown as it is either way: it is cleared to what the tone mapping maps onto it.
// Blending of transparent surfaces happens in linear light with `hdr` on (in sRGB-encoded values off).
struct PostSettings {
    bool hdr = false;
    ToneMapping tone_mapping = ToneMapping::Aces;
    float exposure = 1.0f;
    // Bloom (needs `hdr`): what is brighter than `bloom_threshold` (linear, after the exposure; a soft
    // knee `bloom_knee` x threshold wide below it) spreads over a chain of half-resolution levels and is
    // added back with `bloom_strength`. `bloom_radius` 0..1: how much the wider levels weigh against the
    // narrow ones.
    bool bloom = false;
    float bloom_threshold = 1.0f;
    float bloom_knee = 0.5f;
    float bloom_strength = 0.6f;
    float bloom_radius = 0.7f;
};

// Image-based lighting: an environment that every lit surface reflects (prefiltered by roughness, split-sum
// BRDF) and is lit by (its irradiance), on top of the ambient light and headlight of set_lighting(). By
// default the environment is a procedural studio (a soft gradient with a few softboxes); see
// Renderer::set_environment_map() for an equirectangular HDR image.
struct EnvironmentDesc {
    bool enabled = false;
    float intensity = 1.0f;
    // Radians about `up`, counter-clockwise looking down it.
    float rotation = 0.0f;
    // The world's up axis, which the environment's zenith points along (the viewer's world is z-up).
    std::array<float, 3> up{0, 0, 1};
};

// "Realistic" shading mode: off by default, and drawn in the presentation mode alone
// (Renderer::set_presentation_mode). On, the main
// shading (presentation_shaders.h's fs_main) does three things an engineering view never needs: lights painted-steel
// surfaces from a fixed world-space sun (fx::ocean_sun_direction(), the SAME direction the ocean's own
// sun-glitter term and sky environment use, so a model and its sea are always lit consistently) instead of
// the camera-tracking headlight; perturbs each instance's colour value and roughness by a small amount of
// noise seeded by the instance's own (stable, already-present) world-space bounding-sphere centre, so a
// run of identical-looking parts does not read as flat CAD plastic; and darkens and roughens a surface
// toward `waterline_z` and on downward-facing undersides, with faint vertical streaks, as paint actually
// weathers at a waterline. Every term is a pure function of the instance/world position and `waterline_z`
// -- nothing here depends on frame count or wall-clock time, so a re-rendered frame is bit-for-bit the same
// (test_render_scene.cpp's test_appearance checks that).
struct AppearanceDesc {
    bool realistic = false;
    // 0..1: how far an instance's colour value and roughness drift from their authored ones, seeded by the
    // instance. 0 = no jitter (every like part looks identical, the CAD-clean look).
    float jitter_strength = 0.12f;
    // 0..1: how strongly the waterline/underside/streak terms darken and roughen a surface. 0 = no
    // weathering (a uniform, freshly-painted look everywhere).
    float weathering_strength = 0.35f;
    // World z the weathering term treats as the waterline (typically the ocean's own level_z while it is
    // on; 0 with it off).
    float waterline_z = 0.0f;
    // Sun shadows (cascaded shadow maps, renderer.cpp's Shadows): on while `realistic` is, in both quality
    // tiers (a smaller map at `high_quality_shadows` false); never in engineering mode (shadows never built
    // or sampled with `realistic` off, whatever this says). Casters: opaque triangle instances
    // (not hidden, see-through or on-top ones) in each cascade's own light-space box, in the main view or not;
    // what the section planes cut away casts nothing.
    // Receivers: the opaque model (presentation_shaders.h's fs_main) -- group 3 (the shadow
    // sampling uniform/textures) is bound at the top of EVERY render pass that shares the main pipeline
    // layout, including the ocean's own reflection pass, so the reflection pass's opaque draws end up
    // shadowed too (free, since shadows are plain world-space data, not a second lighting pass). The ocean
    // does not sample them: it has a map of its own, fitted to the model and not to the view (OceanDesc::shadows).
    bool shadows = true;
    bool high_quality_shadows = false;
    // What a host's lighting presets (sunny, overcast, evening) set: the world-space sun's own elevation/
    // azimuth (radians, above/around the horizon -- the SAME convention fx::sky_environment takes) and a
    // linear-RGB tint (warm for Evening; {1,1,1} un-tinted for Sunny/Overcast). `overcast` swaps the
    // procedural sky for a flat, sunless grey-cloud look (fx::ocean_sky_environment) and halves the sun
    // shadow's own darkening (presentation_shaders.h's shadow_factor) for the "weak, soft shadow" an overcast sky casts
    // -- the direction/elevation still matter even then (a real overcast sky still has a brighter side),
    // just softened, not removed. A lighting preset is the host's own concept: this is
    // only ever the continuous knobs a preset sets, so "adjustable elevation/azimuth" needs no new seam.
    float sun_elevation = 0.6458f; // ~37 deg: Sunny's own default, from the side (see sun_azimuth)
    float sun_azimuth = 0.9f;      // ~51.6 deg
    std::array<float, 3> sun_color{1.0f, 1.0f, 1.0f};
    bool overcast = false;
    // 0..1: a fine (few-cm period), high-frequency perturbation of the shading normal -- painted steel's
    // own "orange peel" texture and small surface irregularities, not a real bump map (no texture, no UVs:
    // a deterministic world-space noise field, see presentation_shaders.h's orange_peel_normal). 0 = a perfectly smooth
    // paint film. Deliberately subtle even at 1.0 (a real orange-peel film is barely there at all): only
    // ever fed into the SPECULAR/reflection terms (presentation_shaders.h's fs_main's `n_spec`), never the diffuse one,
    // so it reads as a waviness in a highlight or reflection, not a roughening of the surface's own flat, diffuse-lit
    // colour -- the one real orange peel actually has. A SteelMaterial's own `orange_peel` (set_steel_materials)
    // multiplies this per material (a material with none of its own, e.g. a glossy custom colour, can turn it off
    // without touching this global knob); with no material assigned to a segment, the multiplier is 1 (the plain global
    // amount). Like the weathering detail terms, it fades out with distance/screen size (presentation_shaders.h's
    // detail_fade) so a far view stays as clean as a plain colour and the cost is only ever paid up close.
    float orange_peel_strength = 0.15f;
    // Clouds, 0..1 of the sky they take: broken ones at about 2 km, and a thin high deck at 4.5 km. They drift
    // with the ocean's wind, show in the water and shade it and the model. Drawn with the ocean's sky, so only while
    // it is on. 0 = none.
    float cloud_cover = 0.0f;
    float cloud_cover_high = 0.0f;
};

// Clamps every field to a valid, stable range (jitter/weathering/orange-peel strength to 0..1), and gives one that
// is not finite its default; pure data validation, no GPU. Renderer::set_appearance applies it.
AppearanceDesc sanitize_appearance(const AppearanceDesc &desc);

// A reusable steel paint/finish material: a small, shared set of these
// (Renderer::set_steel_materials, at most kMaxSteelMaterials of them) that any number of instances/segments
// can point at by index (Renderer::set_segment_material) -- no per-instance texture, no duplicated colour
// data, and batching/instancing are unaffected (the index is one more byte of existing per-segment state,
// the same storage set_segment_finish already writes into). The existing paint-colour and finish (semi-
// gloss/matte) UI maps onto this one level down: a host's own named presets (offshore yellow, off-white,
// light grey, grey, temporary-steel pink, unpainted steel, custom) are just particular SteelMaterial values
// it sends once and then refers to by index, rather than writing a colour into every painted vertex. The
// native renderer carries no opinion of its own on what a preset's colour should be -- see
// default_steel_materials() below for the generic placeholders the native tests and demo use; a host's own
// catalogue (e.g. RAL approximations) is sent through set_steel_materials instead.
struct SteelMaterial {
    // Linear RGB, not sRGB-encoded hex: a caller decodes its own paint colour first (fx::srgb_to_linear, or
    // three.js' ColorManagement in a browser host).
    std::array<float, 3> color{0.6f, 0.6f, 0.6f};
    float roughness = 0.5f;
    // 0..1: multiplies AppearanceDesc::orange_peel_strength for a segment using this material (0 turns the
    // fine normal perturbation off for this material specifically, e.g. a smooth temporary-steel coating;
    // >1 is allowed and brightens a material's own ripple beyond the global default, e.g. a heavily
    // weathered unpainted steel's coarser mill-scale texture).
    float orange_peel = 1.0f;
    // Multiplies AppearanceDesc::weathering_strength / the rust-coloured blend specifically, for this
    // material alone -- a freshly-applied temporary coating can weather less (or more) than the structure's
    // global weathering setting without a second global knob.
    float weathering_bias = 1.0f;
    float rust_bias = 1.0f;
    // Bare/mill-scale steel: no paint film to protect it, so presentation_shaders.h's realistic_surface always gives it
    // the strong "no coating" rust treatment it gives unpainted steel, regardless of this material's own
    // colour. Without a material it can only guess that from a segment's vertex colour.
    bool unpainted = false;
};

// Clamps every field to a valid, stable range (roughness 0..1; colour channels, orange_peel, weathering_bias and
// rust_bias finite and non-negative). Pure data validation, no GPU.
// Renderer::set_steel_materials applies it to every material it is given.
SteelMaterial sanitize_steel_material(const SteelMaterial &m);

// At most this many materials are live at once (Renderer::set_steel_materials; more are dropped, not an
// error -- comfortably more than offshore yellow/off-white/light grey/grey/temporary pink/unpainted/custom
// plus headroom for a host with its own larger catalogue).
inline constexpr uint32_t kMaxSteelMaterials = 64;

// Generic placeholders for the native tests and the effects demo: a host with its own named catalogue
// (offshore yellow, off-white, ...) sends its own list through Renderer::set_steel_materials instead --
// this renderer has no opinion on what a preset's own colour should be. Index order matches SteelPreset.
enum class SteelPreset : uint32_t {
    Painted = 0, // a generic painted finish: low orange peel, average weathering
    Glossy,      // a smooth, low-roughness painted finish: orange peel and weathering near zero
    Weathered,   // a heavily weathered painted finish: strong orange peel, weathering and rust bias
    Unpainted,   // bare/mill-scale steel: the `unpainted` flag set, always rust-prone
    Count
};
std::vector<SteelMaterial> default_steel_materials();

// Quality tier for the ocean's FFT simulation: how many cascades (octaves of the Tessendorf spectrum,
// each a finer patch of the sea) are simulated and at what resolution. Low is the default: cheap enough
// for an integrated GPU; High matches a capable discrete GPU.
enum class OceanQuality : uint32_t {
    Low = 0,  // 3 cascades, 128x128 each
    High = 1, // 6 cascades, 256x256 each (web-ocean's own tiering)
};

// Which way the ocean's cutaway faces (OceanDesc::cutaway).
enum class OceanCut : uint32_t {
    Camera = 0, // turns with the camera: always the water on the viewer's side that is taken away
    X = 1,      // the plane x = constant (world), Y the plane y = constant; still the viewer's side
    Y = 2,
};

// A wind-driven sea with one swell train, simulated with a Tessendorf FFT spectrum (ported from the MIT
// licensed web-ocean project; see ocean_shaders.h and THIRD_PARTY_LICENSES.txt) and drawn as a surface after the opaque
// model and before the transparent one, against the renderer's own depth buffer: a structure above `level_z` is never
// touched (it was already drawn, and the ocean fails the depth test there); a structure below it is seen through the
// water (`transparent`), refracted by the waves and faded with the distance travelled underwater (Beer-Lambert,
// `clarity`; red goes first) into the water's own colour, and so hidden entirely in deep water. The world is z-up:
// `level_z` is the still water level along world z, and wind/swell directions are radians measured in the world's xy
// (horizontal) plane.
//
// Driven by the same wind/swell/fetch parameters web-ocean exposes (not significant height / peak period
// directly): `swell_hs` is the swell's own significant height, independent of the wind sea it rides on.
// Drawn in the presentation mode alone (Renderer::set_presentation_mode).
struct OceanDesc {
    bool enabled = false;
    float level_z = 0.0f;         // still water level, world z (metres)
    float wind_speed = 8.0f;      // m/s at 10 m over the sea, 0..40 (JONSWAP fetch-limited wind sea)
    float wind_direction = 0.0f;  // radians, the direction the wind blows towards, world xy
    float fetch = 300000.0f;      // metres, the open water the wind has blown over (shapes the wind sea)
    float swell_hs = 0.0f;        // metres, 0 = no swell
    float swell_direction = 0.0f; // radians, world xy
    float swell_period = 10.0f;   // seconds, the swell's peak period
    // Linear RGB, the colour deep water fades to. Its hue also sets which light the water takes first
    // (fx::ocean_extinction): the channel it holds least of.
    std::array<float, 3> water_color{0.009f, 0.036f, 0.058f};
    // 1/m, the extinction `clarity` stands for (3 / clarity). Only read when `clarity` is 0.
    float absorption = 0.12f;
    // See-through water: what lies below the surface shows, refracted by the waves and faded with the distance
    // the view ray travels in the water. Off = the opaque surface, its body colour alone.
    bool transparent = true;
    // Metres of visibility: the distance in the water after which about 5% of a thing's contrast is left (in
    // the clearest channel). Around 50 is clear ocean water, 25 a clear day in the North Sea, 8 murky coastal
    // water. 0 = use `absorption` instead. That is in a calm sea: waves over a metre stir bubbles into it.
    float clarity = 25.0f;
    // The surface's own alpha where there is nothing beneath it to tint (open sea, or the far background):
    // 1 = opaque deep-water look: < 1 lets a little of the background show at the horizon.
    float opacity = 1.0f;
    OceanQuality quality = OceanQuality::Low;
    // World-space side length of the simulated tile (metres); it repeats (FFT spectra are periodic), so this
    // is how far apart the repeat is seen, not a hard limit on the drawn surface.
    float patch_size = 400.0f;
    // The opaque scene reflected in the water: a mirrored render of it (at half the resolution at
    // OceanQuality::High, a quarter at Low) that the waves break up, pull long and blur, the more the higher
    // the steel stands over the water; the sky outside its silhouette.
    bool reflections = true;
    // The model's shadow on the water, in it, on the seabed and on the cutaway's face, at any height of the sun
    // and from everything in the model, in view or not. Needs AppearanceDesc::shadows too (the switch for the
    // shadows on the model itself, which submerged steel already gets).
    bool shadows = true;
    // A sand floor under the water, hollowed and darkened around the members that stand in it.
    bool seabed = true;
    // Metres of water over the seabed. 0 = where the model ends below the water, or kOceanDefaultDepth when it
    // does not reach into it (fx::ocean_seabed_z).
    float water_depth = 0.0f;
    // The water (and the ground under it) cut open by a vertical plane, everything on the viewer's side of it
    // taken away: a clean face like an aquarium's, with the submerged steel and the seabed behind it.
    bool cutaway = false;
    OceanCut cutaway_direction = OceanCut::Camera;
    // Where the plane stands: 0 = through the middle of the model, +-1 = at its ends (along world x or y;
    // for OceanCut::Camera + is away from the viewer). May go further out, up to +-4.
    float cutaway_position = 0.0f;
    // Cut the model at the same plane too (a section plane, with its caps). Off = the structure stays whole.
    bool cutaway_steel = false;
    // The foam where the waves break against what goes through the surface, and its wake: 0 = none, 1 = as the sea
    // state gives it, up to 2.
    float structure_foam = 1.0f;
    // How dark and glossy the steel is where the waves have just been, and damp up to where they reached in the
    // last minute: 0 = dry, 1 = wet.
    float wetness = 1.0f;
    // Scales the movement of the floating instances (Renderer::set_instance_floating): 0 = held still, 1 = as the
    // waves move a hull of that size, up to 2.
    float motion = 1.0f;
};

inline constexpr float kOceanDefaultDepth = 30.0f;

// Clamps every field of an OceanDesc to the range the simulation and shading are valid and stable over
// (never NaN/negative where that would divide by zero or break the FFT), and defaults a non-positive
// `patch_size` / `swell_period` / `fetch`. Pure data validation, no GPU: Renderer::set_ocean applies it.
OceanDesc sanitize_ocean(const OceanDesc &desc);

namespace fx {
// Beer-Lambert extinction (1/m, linear RGB) of the water: 3 / clarity in the channel `water_color` is
// brightest in (so exp(-3), about 5%, is left at `clarity` metres), more in the others -- red goes first in
// blue or green water, which is why yellow steel turns green on its way down. ocean_shaders.h applies it.
std::array<float, 3> ocean_extinction(const OceanDesc &desc);
// One long-crested component of the simulated sea: the still water's point (x, y) is lifted by
// amp * cos(kx * x + ky * y - omega * t + phase), and moved along its k by -amp * sin(the same).
struct OceanWave {
    float kx = 0, ky = 0; // 1/m
    float omega = 0;      // rad/s
    float amp = 0;        // m
    float phase = 0;
};
// The `count` components with the most energy of the sea the GPU simulates (the first, coarsest cascade of an
// `n` x `n` FFT; the same random numbers), largest first: for what has to know the water at another time or place
// than the frame's own surface (floating structures, wet steel).
std::vector<OceanWave> ocean_waves(const OceanDesc &desc, uint32_t n, size_t count);
float ocean_wave_height(const std::vector<OceanWave> &waves, float x, float y, double time);

// How a floating body lies on the waves: up along z, and the slopes dz/dx and dz/dy of what was level.
struct FloatingPose {
    float heave = 0, slope_x = 0, slope_y = 0;
};
// Where a body meets the water: points of its waterline (world xy) and how much each counts.
struct FloatingBody {
    std::vector<std::array<float, 3>> points; // x, y, weight
    float draft = 10.0f;                      // metres
};
// What each of the wave components above does to a body: heave and the two slopes, as complex numbers (real,
// imaginary) turned by exp(-i omega t). It rides the plane that best fits the water at its waterline, less the
// deeper it lies (the pressure of short waves does not reach down there), with a delay and a resonance of its own.
struct FloatingResponse {
    std::array<float, 2> center{}; // world xy it turns about
    struct Term {
        float omega, heave_re, heave_im, sx_re, sx_im, sy_re, sy_im;
    };
    std::vector<Term> terms;
};
FloatingResponse floating_response(const FloatingBody &body, const std::vector<OceanWave> &waves);
FloatingPose floating_pose(const FloatingResponse &response, double time, float motion);

// World z of the seabed for a model with these bounds (min xyz, max xyz).
float ocean_seabed_z(const OceanDesc &desc, const std::array<float, 6> &bounds);
// The cutaway's plane as (nx, ny, nz, constant), nz = 0, its normal towards the viewer: the water is where
// dot(n, p) + constant < 0. `forward` and `up` are the camera's axes (unit, world). In front of a perspective
// camera it always stays at least 2 m away, so there is a face to look at.
std::array<float, 4> ocean_cut_plane(const OceanDesc &desc, const std::array<float, 6> &bounds,
                                     const std::array<float, 3> &eye, const std::array<float, 3> &forward,
                                     const std::array<float, 3> &up, bool ortho);
} // namespace fx

// A point light, three.js' PointLight: `intensity` in candela, falling off as 1 / distance^decay and to
// zero at `range` (0 = no cutoff). `flicker` 0..1 modulates the intensity with seeded noise in time
// (flicker_value), `flicker_rate` Hz its fastest variation. On only between `start` and `end` seconds of
// the renderer's clock.
struct PointLightDesc {
    std::array<float, 3> position{0, 0, 0};
    std::array<float, 3> color{1, 1, 1}; // linear RGB
    float intensity = 1.0f;
    float range = 0.0f;
    float decay = 2.0f;
    float flicker = 0.0f;
    float flicker_rate = 8.0f;
    uint32_t seed = 0;
    double start = -1e30;
    double end = 1e30;
    bool enabled = true;
};

// An emissive ramp: a glow that goes from `hot` to `cool` over `duration` seconds from `start` (a part
// cooling down). Linear RGB times intensity, which may well be above 1 (it is light: with PostSettings::hdr it
// is kept, and blooms). The mix weight is ((t - start) / duration)^curve, clamped to [0, 1]: `curve` below 1
// changes fast at first, as a cooling part does. Before `start` it is `hot`; a zero duration is `hot` always.
// Applied to an instance (InstanceDesc::emissive_ramp) or to some segments of one
// (Renderer::set_segment_emissive).
struct EmissiveRampDesc {
    std::array<float, 3> hot_color{1.0f, 0.55f, 0.15f};
    float hot_intensity = 8.0f;
    std::array<float, 3> cool_color{0.6f, 0.04f, 0.0f};
    float cool_intensity = 0.0f;
    double start = 0.0;
    float duration = 1.0f;
    float curve = 1.0f;
};

enum class ParticleBlend : uint32_t {
    Additive = 0, // light: sparks, spatter (colours add up; best with PostSettings::hdr)
    Alpha = 1,    // soft sprites over what is behind: smoke (unsorted, so keep them faint)
};

// A particle emitter: camera-facing billboards drawn instanced on the GPU, depth-tested against the model
// but writing no depth. Particle k is born at start + k / rate (until `end`) at `origin` (moving with the
// emitter's own `velocity` from `start`), within `radius` of it, flying off inside a cone of half-angle
// `spread` around `direction` at `speed` (+- speed_jitter, a share), under `gravity` and a linear `drag`
// (1/s), and lives `lifetime` (shortened by up to lifetime_jitter, a share) seconds. Its size, colour and
// opacity go from the _start to the _end values over its life. `stretch` > 0 draws it as a streak along its
// motion, as long as the distance it covers in `stretch` seconds. Stateless: what is on screen is a function
// of the renderer's time alone (see the note at the top).
struct EmitterDesc {
    std::array<float, 3> origin{0, 0, 0};
    std::array<float, 3> velocity{0, 0, 0};
    std::array<float, 3> direction{0, 0, 1};
    float spread = 0.6f;
    float speed = 2.0f;
    float speed_jitter = 0.5f;
    float rate = 200.0f;
    float lifetime = 0.6f;
    float lifetime_jitter = 0.5f;
    double start = 0.0;
    double end = 1e30;
    std::array<float, 3> gravity{0, 0, -9.81f};
    float drag = 0.0f;
    float radius = 0.0f;
    float size_start = 0.02f;
    float size_end = 0.005f;
    std::array<float, 3> color_start{1.0f, 0.75f, 0.35f}; // linear RGB
    float intensity_start = 6.0f;
    float alpha_start = 1.0f;
    std::array<float, 3> color_end{1.0f, 0.25f, 0.02f};
    float intensity_end = 1.5f;
    float alpha_end = 0.0f;
    float stretch = 0.02f;
    ParticleBlend blend = ParticleBlend::Additive;
    uint32_t seed = 0;
    bool enabled = true;
};

// A smoke preset: slow, growing, fading soft sprites (EmitterDesc with ParticleBlend::Alpha).
EmitterDesc smoke_emitter(const std::array<float, 3> &origin);

namespace fx {

// The flicker multiplier of a light at time `t`: 1 + amount x (smooth noise in [-1, 1], three octaves, the
// fastest at `rate` Hz), never below 0. Deterministic in (seed, t); continuous in t.
float flicker_value(uint32_t seed, double t, float rate, float amount);

// An emissive ramp's colour times intensity at time `t` (see EmissiveRampDesc).
std::array<float, 3> ramp_value(const EmissiveRampDesc &ramp, double t);

// Schlick's Fresnel approximation (f90 = 1, as shaders.h's brdf_ggx uses): `vdh` = dot(view, half-vector),
// 1 at normal incidence (returns `f0`, the surface's own reflectance looking straight at it) down to 0 at a
// grazing half-vector (returns 1: every surface looks like a mirror edge-on). `vdh` outside [0, 1] is
// clamped first, so a caller need not clamp it itself.
std::array<float, 3> fresnel_schlick(float vdh, const std::array<float, 3> &f0);
// The direct-light BRDF shaders.h's brdf_ggx evaluates on the GPU, ported here so it can be checked (energy,
// Fresnel) without a GPU: GGX distribution, height-correlated Smith visibility, Schlick Fresnel above.
// `l`/`v`/`n` unit vectors (light direction, view direction, surface normal); `roughness` 0..1 (0 = mirror,
// never fully 0 here -- shaders.h itself never shades with a roughness below 0.0525, see fs_main).
std::array<float, 3> brdf_ggx(const std::array<float, 3> &l, const std::array<float, 3> &v,
                              const std::array<float, 3> &n, const std::array<float, 3> &f0, float roughness);

// Tone mapping of a linear colour, as the composite shader does it (exposure applied first), in linear
// display values 0..1 (before sRGB encoding).
std::array<float, 3> tone_map(ToneMapping op, std::array<float, 3> rgb, float exposure);
// The linear scene colour tone_map() maps onto `display` (linear, 0..1): what the HDR target is cleared to
// so that the background shows unchanged. Solved iteratively; exact to ~1e-5 where an inverse exists.
std::array<float, 3> inverse_tone_map(ToneMapping op, std::array<float, 3> display, float exposure);

// IEEE half floats, as an rgba16float texture takes them.
uint16_t float_to_half(float f);
float half_to_float(uint16_t h);

// An equirectangular environment image: linear RGB, row 0 at the zenith; u = 0.5 looks along the
// environment's -z (see env_direction).
struct EnvImage {
    uint32_t width = 0, height = 0;
    std::vector<float> rgb; // 3 per texel
};
// The direction (environment frame: +y up) texel centre (u, v) in [0, 1]^2 looks along, and back.
std::array<float, 3> env_direction(float u, float v);
std::array<float, 2> env_uv(const std::array<float, 3> &dir);
// Radiance .hdr (RGBE, uncompressed or RLE) bytes. Throws std::runtime_error on anything it cannot read.
EnvImage decode_hdr(const uint8_t *bytes, size_t size);
// The procedural studio: a soft overhead gradient, a darker floor and three softboxes.
EnvImage studio_environment(uint32_t width = 512, uint32_t height = 256);
// Box-filtered to width x height (any size in, power-of-two sizes out are what the renderer uses).
EnvImage resample(const EnvImage &src, uint32_t width, uint32_t height);

// AppearanceDesc's own sun_elevation/sun_azimuth, converted to a world xyz direction, z-up, unit length
// (used consistently for the ocean's own lighting -- Ocean::draw's sun glitter and diffuse term,
// ocean_shaders.h's `U.sun` -- and for ocean_sky_environment below, shown as the background and sky
// reflection while the ocean is on: the two must agree, or the glitter would not line up with the bright
// spot in its own reflection). Defaults match AppearanceDesc's own, for a caller with no appearance of its
// own to read (a test, or the ocean before the first set_appearance).
std::array<float, 3> ocean_sun_direction(float sun_elevation = 0.6458f, float sun_azimuth = 0.9f);
// ocean_sun_direction(), as the equirectangular image sky_environment bakes (same sun, converted into the
// environment's own +y-up frame for the renderer's default EnvironmentDes::up = {0, 0, 1}, rotation = 0).
// `overcast`: a flat, sunless grey-cloud sky (AppearanceDesc::overcast) instead of the clear-sky gradient
// below -- elevation/azimuth still shape it a little (a touch brighter toward the sun's own side, as a
// real overcast sky still is), just with no disk and far less contrast.
EnvImage ocean_sky_environment(float sun_elevation = 0.6458f, float sun_azimuth = 0.9f, bool overcast = false,
                               float haze = 0.3f, uint32_t width = 1024, uint32_t height = 512);
// A flat stand-in for ocean_sky_environment(), for Renderer::set_background (which takes one colour, not an
// image): the same horizon band, but never the sun disk itself (sky_environment's own horizon colour alone
// would risk landing exactly on the sun at some azimuths; this does not sample the image at all).
std::array<float, 3> ocean_horizon_color(bool overcast = false, float haze = 0.3f);

// The light the clouds are drawn with (linear RGB): the sun's, and the sky's at the horizon and overhead, in the
// colours of the sky image they stand in front of.
struct CloudLight {
    std::array<float, 3> sun{}, horizon{}, zenith{};
};
CloudLight cloud_light(float sun_elevation, const std::array<float, 3> &sun_color, bool overcast, float haze = 0.3f);

// A procedural sky environment (sun, Rayleigh-ish blue gradient to the zenith, a hazy horizon band) in the
// same equirectangular, +y-up frame as studio_environment: the ocean's background and the source of its
// sky reflection (Renderer uses this, not the Hillaire multi-scatter LUTs web-ocean builds,
// which are not ported -- see ocean_shaders.h). `sun_elevation` / `sun_azimuth` in radians above / around
// the horizon (environment frame); `overcast` swaps the sun disk and blue gradient for a flat, brighter-
// toward-the-sun grey cloud look (AppearanceDesc::overcast); `haze` 0..1 thickens the
// horizon band and desaturates the sun (clear-sky only).
EnvImage sky_environment(float sun_elevation, float sun_azimuth, bool overcast = false, float haze = 0.3f,
                         uint32_t width = 512, uint32_t height = 256);

// The ocean's spectrum, ported to the CPU from ocean_shaders.h's SIM_INIT so it can be unit-tested without a
// GPU (see the note above fx::flicker_value): JONSWAP fetch-limited wind sea plus a narrow swell, with
// Donelan-Banner directional spreading. `k`: wavenumber vector, 1/m; `theta`: its direction minus the wind
// (or swell) direction, radians. Returns the (one-sided, directional) variance spectral density, m^2*s/rad.
float jonswap_spectrum(float omega, float omega_peak, float alpha, float gamma);
float donelan_banner_spread(float theta, float omega, float omega_peak);
// The wind sea's omega_peak (rad/s) and Phillips-style scale alpha for a fetch-limited JONSWAP sea, from
// wind speed U10 (m/s) and fetch (m) -- the Hasselmann et al. (1976) fetch relations SIM_INIT uses.
float jonswap_peak_omega(float wind_speed, float fetch);
float jonswap_alpha(float wind_speed, float fetch);
// The total directional spectrum S(k) at wavevector `k` (1/m) for the sea OceanDesc describes (wind sea +
// swell, each spread about its own direction), as SIM_INIT's `spectrum()` computes it.
float ocean_spectrum(const std::array<float, 2> &k, const OceanDesc &desc);

} // namespace fx

} // namespace adacpp::render
