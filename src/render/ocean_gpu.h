// GPU side of the ocean environment (effects.h OceanDesc): the Tessendorf FFT spectrum (ocean_shaders.h,
// ported from web-ocean), the surface mesh, and the render pipeline that draws it. Internal to the
// renderer, the same way effects_gpu.h's Environment/PostChain/Particles are; see ocean_shaders.h for what
// is ported, what is new, and what is dropped from web-ocean.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "effects.h"
#include "gpu.h"

namespace adacpp::render::detail {

// A planar reflection of the opaque scene, already rendered by Renderer::Impl's own reflection pass (the
// model mirrored in the still water, a reduced-resolution offscreen target, the SAME opaque pipelines the
// main pass uses -- see renderer.cpp's encode_reflection_pass) into `color` and the multisampled `depth`;
// both nullptr when it is off (OceanDesc::reflections) or not built yet, in which case Ocean::draw falls back
// to its sky/IBL reflection alone. The pass clears to transparent black and draws opaque geometry at alpha 1
// (its existing opaque pipelines' own, unchanged, output): that alpha IS the reflection's silhouette, read
// back in the shader to blend towards the sky/IBL reflection outside it. The depth tells the shader how far
// from the water the mirrored steel is, so how much the waves pull its image about.
struct OceanReflection {
    WGPUTextureView color = nullptr;
    WGPUTextureView depth = nullptr;
};

// The opaque scene already drawn this frame, for the water to look through: `color` resolved to one sample,
// `depth` the main target's own multisampled depth (its depth aspect), which the pass Ocean::draw runs in has
// attached read-only. `generation` changes whenever any view handed to draw() (the reflection's too) is a new
// one: a view's address alone may be reused.
struct OceanScene {
    WGPUTextureView color = nullptr;
    WGPUTextureView depth = nullptr;
    uint64_t generation = 0;
};

// The frame's camera, and where the seabed and the cutaway stand for it.
struct OceanView {
    std::array<float, 3> eye{};
    std::array<float, 3> forward{0, 0, -1}; // the view direction (unit), world
    bool ortho = false;
    std::array<float, 16> clip_to_rel{}; // NDC -> world position relative to the camera's
    float half_height = 1.0f;            // of the view: metres (orthographic), or per metre of distance
    float half_width = 1.0f;
    float pixels = 1.0f;           // the target's height
    std::array<float, 2> middle{}; // the model's, world xy
    float seabed_z = 0.0f;         // fx::ocean_seabed_z()
    std::array<float, 4> cut{};    // fx::ocean_cut_plane()
    std::array<float, 6> box{};    // the model's bounds, min xyz and max xyz; min x > max x = there is no model
    // The model's shadow (shadow_target()): the sun's own orthographic view of the whole model, near side at 0.
    bool shadow = false;
    std::array<float, 16> shadow_vp{};
    float shadow_strength = 1.0f; // how much of the sunlight it takes away (less under an overcast sky)
    float shadow_size = 1.0f;     // metres across the square map
    float shadow_depth = 1.0f;    // metres from its near side to its far side
};

// The sky over the water (AppearanceDesc's own values, handed over every frame so both always agree).
struct OceanSky {
    float sun_elevation = 0.6458f; // radians, the convention fx::ocean_sun_direction takes
    float sun_azimuth = 0.9f;
    std::array<float, 3> sun_color{1, 1, 1};
    bool overcast = false;
    float cloud_cover = 0.0f;
    float cloud_cover_high = 0.0f;
};

// A part of the model that moves as one -- what stands on the seabed, or one floating structure -- for the map of how
// wet its steel is (Ocean::encode_wet).
struct OceanWetPart {
    static constexpr uint32_t kSamples = 50; // the present, and whole seconds of the last minute
    std::array<float, 4> box{}; // min x, min y, size x, size y (m), where it is without waves; no size: there is none
    std::array<std::array<float, 3>, kSamples> planes{}; // at each of wet_times(): its lift at x = y = 0, its slopes
    std::array<std::array<float, 3>, kSamples> rates{};  // and how fast they change (1/s)
};

class Ocean {
public:
    // `frame_layout` (group 0, the Frame uniform) and `env_layout` (the renderer's group 2, Environment::
    // layout()) are the renderer's own; the ocean's pipelines put the environment at the SAME group
    // number (2) the main pipeline does, with the ocean's own data at group 1 instead (never group 2):
    // group 2 is set once for the whole frame and never re-set per draw, so the ocean draws must leave it
    // exactly as the main pipeline already expects, where group 1 (the main pipeline's vertex-pulling
    // data there) is re-set fresh before every opaque/transparent draw regardless of what the ocean left
    // there. Renderer::Impl passes its own frame_bind / environment->bind() straight through to draw().
    Ocean(WGPUDevice device, WGPUQueue queue, WGPUBindGroupLayout frame_layout, WGPUBindGroupLayout env_layout);
    ~Ocean();
    Ocean(const Ocean &) = delete;
    Ocean &operator=(const Ocean &) = delete;

    // `desc` is taken as given (Renderer::set_ocean sanitizes it first, see fx::sanitize_ocean).
    void set_desc(const OceanDesc &desc);
    const OceanDesc &desc() const;
    bool enabled() const;

    // Runs this frame's spectrum evolution + inverse FFT, and writes the uniform draw() will use (cheap
    // enough to call every frame the ocean is on; does nothing when it is not, besides remembering the sun
    // for the next time it is). Call once per render(), before the pass that draws the surface, once
    // `view` (the frame's camera) is known.
    void simulate(WGPUCommandEncoder enc, double time, const OceanView &view, const OceanSky &sky = {});

    // The largest waves of the sea as it is now (fx::ocean_waves), and the texture the first cascade of it is in
    // (layer 0; patch_size metres across, xyz = along world x, up, along world y): a test holds one against the other.
    const std::vector<fx::OceanWave> &waves() const;
    WGPUTexture displacement() const;

    // What stands on the seabed, for the hollows and the dark contact around it: the caller draws the model's
    // slice at the seabed from straight above into footprint_target() (a kFootprintSize square of 32-bit float
    // depth; 1 = nothing there), and this spreads it into the mask the seabed reads. The square covers `size`
    // metres from (min_x, min_y); size 0 = nothing stands there. Kept until the next call.
    static constexpr uint32_t kFootprintSize = 512;
    WGPUTextureView footprint_target() const;
    void encode_footprint(WGPUCommandEncoder enc, float min_x, float min_y, float size);

    // The same for the model's slice at the water's level, for the foam around it: kWaterlineSize square, and with
    // kWaterlineMargin metres of water around the model for that to drift away in. It holds for the direction
    // the waves have when it is made.
    static constexpr uint32_t kWaterlineSize = 1024;
    static constexpr float kWaterlineMargin = 41.0f;
    WGPUTextureView waterline_target() const;
    void encode_waterline(WGPUCommandEncoder enc, float min_x, float min_y, float size);

    // And for the model's slices at crest_level(0 .. kCrests - 1), the lowest first, always all of them: the heights at
    // which the waves that throw up spray hit it. A brace that leans is metres aside of where it goes through the still
    // water. They use waterline_target() again, one after the other, so encode_waterline() comes first if that is due.
    static constexpr uint32_t kCrests = 3;
    float crest_level(uint32_t i) const;
    void encode_crest(WGPUCommandEncoder enc, uint32_t i, float min_x, float min_y, float size);

    // The spray the waves throw up on the model, from that slice, at `time`; draw() draws it. Once per render(), after
    // encode_crest() if that is due. Its strength goes with OceanDesc::structure_foam and the height of the waves.
    void encode_spray(WGPUCommandEncoder enc, double time);

    // The sun's view of the model (a kShadowSize square of 32-bit float depth, 1 = nothing there), for its shadow
    // on the water, in it and on the seabed: the caller draws it with OceanView::shadow_vp. Kept between frames.
    // The map of how wet the steel of each part of the model is (kOceanWetWGSL): `kWetSize` texels across its box, and
    // `kWetLevels` up through wet_span(), one part's after the other's. The view stays the same as long as the ocean
    // lives; null before it is first on.
    static constexpr uint32_t kWetSize = 64, kWetParts = 4, kWetLevels = 40;
    std::array<float, 2> wet_span() const; // the lowest level and the highest, metres from the still water
    static std::array<double, OceanWetPart::kSamples> wet_times(double time);
    void encode_wet(WGPUCommandEncoder enc, double time, const std::array<OceanWetPart, kWetParts> &parts);
    WGPUTextureView wet_view() const;

    static constexpr uint32_t kShadowSize = 2048;
    WGPUTextureView shadow_target() const;

    // The seabed (and the ground, where the cutaway opens it), into the pass that draws the opaque model, after
    // it: it writes depth like the rest of that model. Sets bind groups 0 to 2 and leaves 3 alone. Does nothing
    // when there is none, or when no light would come back from it through the water.
    void draw_seabed(WGPURenderPassEncoder pass, WGPUBindGroup frame_bind, WGPUBindGroup env_bind,
                     WGPUTextureFormat color_format, WGPUTextureFormat depth_format, uint32_t sample_count);
    bool seabed_drawn() const;

    // Draws the surface, and after it the water behind the cutaway's face or around a camera that is in it, into the
    // pass already open: sets bind groups 0 (frame, `frame_bind`), 1 (the ocean's own data), 2 (environment, `env_bind`
    // -- the SAME slot and bind group object the main pipeline uses at group 2, set once for the whole frame and never
    // re-set per draw, so this leaves it exactly as it found it) and 3 (`scene` and `reflection`, the ocean's own). The
    // pass is one of its own, between the opaque model and everything drawn after the water: it samples what that model
    // left in `scene`, so neither texture may be written in it (the depth attachment is read-only).
    void draw(WGPURenderPassEncoder pass, WGPUBindGroup frame_bind, WGPUBindGroup env_bind,
              WGPUTextureFormat color_format, WGPUTextureFormat depth_format, uint32_t sample_count,
              const OceanScene &scene, const OceanReflection &reflection = {});

    // The sky as the background, for a perspective camera: a fullscreen pass drawn first in the pass
    // (before the opaque model), replacing the flat background colour with a per-pixel view-ray sample of
    // the same environment the surface reflects. Does nothing (the caller's existing flat background
    // shows through) when the ocean is off, or `ortho` is true (see ocean_shaders.h's kOceanSkyBgWGSL for
    // why orthographic keeps the flat colour). `view` / `proj_gl` are the renderer's own camera matrices
    // (Renderer::Impl::view / ::proj: column-major, OpenGL-convention proj, the same ones set_camera()
    // takes), read directly -- no swizzle needed, this derives the camera's world-space basis from them
    // the same way Renderer::Impl::write_frame derives cam_pos / fwd.
    void draw_sky(WGPURenderPassEncoder pass, WGPUBindGroup frame_bind, WGPUBindGroup env_bind,
                  WGPUTextureFormat color_format, WGPUTextureFormat depth_format, uint32_t sample_count,
                  const std::array<float, 16> &view, const std::array<float, 16> &proj_gl, bool ortho);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace adacpp::render::detail
