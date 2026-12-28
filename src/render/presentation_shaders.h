// The WGSL of the presentation mode (Renderer::set_presentation_mode): the sun and its shadows, the painted-steel
// surface, the steel materials and segment finishes, on top of the normal view's shader. The normal view's own text
// (shaders.h's kShaderWGSL) is not touched by any of it: presentation_shader() takes a copy of that text, makes the
// replacements of kPresentationEdits in it, and appends kPresentationWGSL. So what the normal view compiles, and what
// a vertex or a fragment costs there, does not depend on this file.
#pragma once

#include <stdexcept>
#include <string>

#include "shaders.h"

namespace adacpp::render {

// `find` occurs exactly once in kShaderWGSL; presentation_shader() throws when it does not, so a change to that text
// that takes one of these places away fails the tests, not the picture.
struct ShaderEdit {
    const char *find;
    const char *replace;
};

inline constexpr ShaderEdit kPresentationEdits[] = {
    {R"WGSL(    lights: array<Light, 16>,
)WGSL",
     R"WGSL(    lights: array<Light, 16>,
    // Realistic-shading mode (effects.h AppearanceDesc), appended after `lights` so every other
    // Frame struct bound to this same buffer (ocean_shaders.h's own copies, shorter prefixes of it)
    // needs no change: x = weathering strength (0 = off), y = per-instance jitter strength, z = the
    // waterline world z the weathering term measures distance from, w = 1.0 when realistic shading
    // is on (else the fragment shader's lighting is the plain headlight/ambient look, unchanged).
    appearance: vec4<f32>,
    // Lighting presets (effects.h AppearanceDesc): xyz = the sun's own linear-RGB tint (Evening's warm
    // colour; {1,1,1} un-tinted for Sunny/Overcast), w = 1.0 when the sky is overcast (shadow_factor halves
    // the shadow term's own darkening then, for a weak, soft-edged shadow instead of none at all).
    sun_color_overcast: vec4<f32>,
    // Appended after `sun_color_overcast` for the same reason `appearance` is appended after `lights` (see
    // above): x = AppearanceDesc::orange_peel_strength (the global amount; a SteelMaterial's own
    // `orange_peel` multiplies it, see materials[] below); y = 1 in the ocean's reflection
    // pass, which draws nothing below the height z; w = 1: vs_shadow draws the floating structures where they
    // are without waves.
    appearance2: vec4<f32>,
    // For the floating groups 1, 2 and 3, the three rows of the matrix that takes them back there (rest_point).
    floating: array<vec4<f32>, 9>,
    // The parts of `wet_tex`, one for what stands and one for each floating group: min xy, 1 / size xy of what each
    // covers (0: nothing); and x = how wet steel looks (OceanDesc::wetness; 0 = dry), y = the still water's level, z =
    // the lowest height it has from there (m), w = 1 / how much of the height.
    wet: array<vec4<f32>, 4>,
    wet_look: vec4<f32>,
    // The box `sky_tex` fills: its lowest corner (xyz) and 1 / size (xyz); w: how far from a surface it is looked up
    // (m), and how much it counts (0: it is not there).
    sky_box: vec4<f32>,
    sky_scale: vec4<f32>,
)WGSL"},
    {R"WGSL(    @location(7) @interpolate(flat) emissive: vec3<f32>, // linear light added after the lighting
)WGSL",
     R"WGSL(    @location(7) @interpolate(flat) emissive: vec3<f32>, // linear light added after the lighting
    // The instance's own (stable, already-computed) world-space bounding-sphere centre: realistic mode's
    // per-instance jitter seed (frame.appearance.y), so a run of identical parts does not jitter identically.
    @location(8) @interpolate(flat) seed: vec3<f32>,
    // A segment's own SteelMaterial (SEGMENT_MATERIAL), resolved once per vertex so fs_main never has to
    // read the `materials` table itself: x = orange-peel multiplier, y = weathering_strength
    // multiplier, z = rust-blend multiplier, w = unpainted override (-1 = none, use realistic_surface's own
    // colour-based guess; 0/1 = forced not-unpainted / unpainted). Defaults (1, 1, 1, -1) with no material.
    @location(9) @interpolate(flat) steel: vec4<f32>,
)WGSL"},
    {R"WGSL(    var material = inst.material;
)WGSL",
     R"WGSL(    var material = inst.material;
    var steel = vec4<f32>(1.0, 1.0, 1.0, -1.0); // no SteelMaterial: realistic_surface's own heuristic applies
)WGSL"},
    {R"WGSL(            flags = flags & ~FLAG_COLORS_SRGB;
            // A matte override (the selection highlight) is lit as its own material, not the instance's.
            if ((segstate[(inst.seg_base + u32(seg)) * 2u + 1u] & SEGMENT_MATTE) != 0u) {
                material = vec4<f32>(0.0, 1.0, 1.0, material.w);
            }
        }
    }
)WGSL",
     R"WGSL(            flags = flags & ~FLAG_COLORS_SRGB;
        }
        var finish_flags = segstate[(inst.seg_base + u32(seg)) * 2u + 1u];
        // A matte override (the selection highlight) is lit as its own material, not the instance's, and the
        // segment's own finish and SteelMaterial below do not apply to it.
        if (ov.a > 0.0 && (finish_flags & SEGMENT_MATTE) != 0u) {
            material = vec4<f32>(0.0, 1.0, 1.0, material.w);
            finish_flags = 0u;
        }
        // A segment's own paint finish (Renderer::set_segment_finish): its own roughness, bits 24..31,
        // over the structure's own metalness, whatever its colour.
        if ((finish_flags & SEGMENT_FINISH) != 0u) {
            let rough = f32((finish_flags >> 24u) & 0xffu) / 255.0;
            material = vec4<f32>(material.x, rough, material.z, material.w);
        }
        // A segment's own SteelMaterial (Renderer::set_segment_material), bits 16..23: its own colour and
        // roughness win over the vertex colour, a plain (not matte) colour override and SEGMENT_FINISH -- a
        // material index is a complete look, not one more layer on top of them.
        if ((finish_flags & SEGMENT_MATERIAL) != 0u) {
            let slot = (finish_flags >> 16u) & 0xffu;
            let m = materials[slot];
            c = vec4<f32>(m.color_unpainted.rgb, c.a);
            flags = flags & ~FLAG_COLORS_SRGB; // already linear -- see effects.h SteelMaterial's own note
            material = vec4<f32>(material.x, m.rough_peel_weather_rust.x, material.z, material.w);
            steel = vec4<f32>(m.rough_peel_weather_rust.y, m.rough_peel_weather_rust.z,
                              m.rough_peel_weather_rust.w, select(0.0, 1.0, m.color_unpainted.w > 0.5));
        }
    }
)WGSL"},
    {R"WGSL(    out.dist = vtx[vi * 6u + 3u];
)WGSL",
     R"WGSL(    out.dist = vtx[vi * 6u + 3u];
    out.seed = rest_point(inst.flags, inst.bounds.xyz);
    out.steel = steel;
)WGSL"},
    {R"WGSL(    out.material = vec4<f32>(0.1, 0.75, 1.0, 0.0);
)WGSL",
     R"WGSL(    out.material = vec4<f32>(0.1, 0.75, 1.0, 0.0);
    out.steel = vec4<f32>(1.0, 1.0, 1.0, -1.0);
)WGSL"},
    {R"WGSL(fn cut(flags: u32, world: vec3<f32>) -> bool {
)WGSL",
     R"WGSL(fn cut(flags: u32, world: vec3<f32>) -> bool {
    if (frame.appearance2.y > 0.5 && world.z < frame.appearance2.z) {
        return true; // the sea's reflection pass: what is under the water does not reflect, whatever its flags
    }
)WGSL"},
    {R"WGSL(fn ibl(n: vec3<f32>, v: vec3<f32>, diffuse: vec3<f32>, f0: vec3<f32>, rough: f32, specular: bool) -> vec3<f32> {
)WGSL",
     R"WGSL(// `n_spec`: the normal the specular reflection/lookup uses, separate from `n` (the diffuse irradiance
// sample) -- orange peel (orange_peel_normal, called once in fs_main) perturbs only
// this one, the same real-world reason a painted panel's orange peel shows as a waviness in its
// reflections/highlights but never visibly roughens its flat, diffuse-lit colour. `seen`: what the model itself
// leaves of the light there (sky_seen).
fn ibl(n: vec3<f32>, n_spec: vec3<f32>, v: vec3<f32>, diffuse: vec3<f32>, f0: vec3<f32>, rough: f32, specular: bool,
       seen: vec3<f32>) -> vec3<f32> {
)WGSL"},
    {R"WGSL(    var c = diffuse * irr / PI;
)WGSL",
     R"WGSL(    // What does not see the sky sees painted steel, which gives some of the light back.
    var c = diffuse * irr / PI * (seen.x / (1.0 - 0.5 * diffuse * (1.0 - seen.x)));
)WGSL"},
    {R"WGSL(        c = c + pre * fss + fms * ems * irr / PI;
)WGSL",
     R"WGSL(        c = c + (pre * fss + fms * ems * irr / PI) * seen.y;
)WGSL"},
    {R"WGSL(        let ndv = clamp(dot(n, v), 1e-4, 1.0);
        let r = reflect(-v, n);
)WGSL",
     R"WGSL(        let ndv = clamp(dot(n_spec, v), 1e-4, 1.0);
        let r = reflect(-v, n_spec);
)WGSL"},
    {R"WGSL(        let l = -frame.light_dir.xyz;
)WGSL",
     R"WGSL(        // The steel as it is there: its colour, how rough it is, and two normals. Every specular term below reads
        // `n_spec`, which has the orange peel and the water's ripples in it: both show in what the steel reflects, and
        // not in its flat, diffuse-lit colour.
        var n_spec = n;
        var rough = clamp(in.material.y, 0.0525, 1.0);
        if (frame.appearance.w > 0.5) {
            let rest = rest_point(in.flags, in.world);
            let pixel = pixel_at(in.world);
            var steel = realistic_surface(in.seed, rest, rest_direction(in.flags, n), rgb, rough, in.steel, pixel,
                                          detail_fade_at(in.world));
            steel = wet_steel(floating_group(in.flags), rest, rest_direction(in.flags, n), steel, pixel);
            rgb = steel.rgb;
            rough = steel.rough;
            n = rest_turn(in.flags, steel.n);
            n_spec = rest_turn(in.flags, steel.n_spec);
        }
        let l = -frame.light_dir.xyz;
)WGSL"},
    {R"WGSL(        let rough = clamp(in.material.y, 0.0525, 1.0);
)WGSL",
     R"WGSL()WGSL"},
    {R"WGSL(        let irradiance = frame.params.y * clamp(dot(n, l), 0.0, 1.0);
        var out_rgb = diffuse * (frame.params.x + irradiance) / PI;
)WGSL",
     R"WGSL(        // The sun shadow only ever attenuates the direct term (irradiance): ambient (params.x) and IBL stay
        // lit, the same way a real shadow still leaves a surface lit by the open sky. The sun's own tint
        // (Evening's warm colour; {1,1,1} un-tinted otherwise) only ever colours the direct term too -- the
        // ambient sky stays its own colour, the same reason a real sunset still leaves shadows blue-ish,
        // not orange.
        let shadow = shadow_factor(in.world, n, l);
        // The ambient light comes from the sky too, so there is most of it on a deck and little below one; and behind
        // clouds the sun has no direction left: most of its light is the sky's.
        let seen = sky_seen(in.flags, in.world, n, reflect(-v, n_spec));
        let behind_clouds = 0.7 * f32(frame.sun_color_overcast.w > 0.5 && frame.sky_scale.w > 0.0);
        // Un-tinted outside realistic mode: the camera headlight is not "the sun", whatever a lighting
        // preset last left frame.sun_color_overcast at.
        let sun_tint = select(vec3<f32>(1.0), frame.sun_color_overcast.rgb, frame.appearance.w > 0.5);
        let irradiance = frame.params.y * clamp(dot(n, l), 0.0, 1.0) * shadow * sun_tint * (1.0 - behind_clouds);
        let around = (frame.params.x + frame.params.y * 0.6 * behind_clouds) * seen.z;
        var out_rgb = diffuse * (vec3<f32>(around) + irradiance) / PI;
)WGSL"},
    {R"WGSL(brdf_ggx(l, v, n, f0, rough))WGSL", R"WGSL(brdf_ggx(l, v, n_spec, f0, rough))WGSL"},
    {R"WGSL(brdf_ggx(ld, v, n, f0, rough))WGSL", R"WGSL(brdf_ggx(ld, v, n_spec, f0, rough))WGSL"},
    {R"WGSL(ibl(n, v, diffuse, f0, rough, specular))WGSL",
     R"WGSL(ibl(n, n_spec, v, diffuse, f0, rough, specular, seen))WGSL"},
};

// The names only the presentation mode's shader has: none of them is in the normal view's (test_ocean.cpp).
inline constexpr const char *kPresentationWGSL =
    R"WGSL(
const SEGMENT_FINISH: u32 = 8u; // segment state flag: Renderer::set_segment_finish gave it its own roughness
// Segment state flag: Renderer::set_segment_material gave it a SteelMaterial table slot (bits 16..23 of the
// same word) -- its colour, roughness, orange peel and weathering/rust bias come from `materials[slot]`,
// over a plain colour override and SEGMENT_FINISH above, but not over a SEGMENT_MATTE one, the selection
// highlight (see shade_vertex_at).
const SEGMENT_MATERIAL: u32 = 16u;

// The SteelMaterial table (effects.h, Renderer::set_steel_materials -- group 0 binding 5, read in
// shade_vertex_at only): colour_unpainted.rgb = linear paint colour, .w = 1.0 for bare/mill-scale steel
// (realistic_surface's own "no coating" rust treatment, replacing its colour-based guess for any segment
// that names a material); rough_peel_weather_rust.x = roughness, .y = orange-peel multiplier (see
// `appearance2.x` above), .z = weathering_strength multiplier, .w = the rust-coloured blend's own multiplier.
struct SteelMaterial {
    color_unpainted: vec4<f32>,
    rough_peel_weather_rust: vec4<f32>,
};

@group(0) @binding(5) var<uniform> materials: array<SteelMaterial, {{MATERIAL_SLOTS}}>; // Renderer::set_steel_materials

// The floating group of an instance the waves move (Renderer::set_instance_floating), else 0; and a point or a
// direction of it back where it is without waves: paint, rust and wear are made there, and so stay on the steel.
fn floating_group(flags: u32) -> u32 {
    return (flags >> 24u) & 3u;
}
fn rest_point(flags: u32, world: vec3<f32>) -> vec3<f32> {
    let group = floating_group(flags);
    if (group == 0u) {
        return world;
    }
    return vec4<f32>(world, 1.0) * rest_rows(group);
}
fn rest_direction(flags: u32, d: vec3<f32>) -> vec3<f32> {
    let group = floating_group(flags);
    if (group == 0u) {
        return d;
    }
    return vec4<f32>(d, 0.0) * rest_rows(group);
}
// The way out again, of a direction.
fn rest_turn(flags: u32, d: vec3<f32>) -> vec3<f32> {
    let group = floating_group(flags);
    if (group == 0u) {
        return d;
    }
    return (rest_rows(group) * d).xyz;
}
fn rest_rows(group: u32) -> mat3x4<f32> {
    let row = group * 3u - 3u;
    return mat3x4<f32>(frame.floating[row], frame.floating[row + 1u], frame.floating[row + 2u]);
}

// Shadows (effects.h AppearanceDesc::shadows, Renderer::Impl::encode_shadow_pass): one cascade's depth-only cast pass,
// bound exactly as vs_tri is (group 0's `frame.view_proj` is the cascade's own light-space matrix for this
// draw, `visible` this pass's own compacted casters -- see Renderer::Impl::encode_shadow_pass) but with no
// colour output at all: position only, the same tri_at()/vertex_world() every other triangle pipeline uses,
// so a caster's geometry is exactly what vs_tri would draw, never a simplified stand-in. While there are section
// planes, vs_shadow_cut / fs_shadow_cut draw instead.
@vertex
fn vs_shadow(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let at = tri_at(vid);
    if (at.x == NONE) {
        return vec4<f32>(2.0, 2.0, 2.0, 1.0); // outside the clip volume: degenerate, drawn nowhere
    }
    let inst = instances[at.x];
    var wp = vertex_world(inst, tri_corner(at, at.w));
    if (frame.appearance2.w > 0.5) {
        wp = vec4<f32>(rest_point(inst.flags, wp.xyz), 1.0);
    }
    return frame.view_proj * wp;
}

// vs_shadow while there are section planes: what they cut away casts nothing.
struct ShadowVOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) flags: u32,
    @location(1) world: vec3<f32>,
};

@vertex
fn vs_shadow_cut(@builtin(vertex_index) vid: u32) -> ShadowVOut {
    var out: ShadowVOut;
    let at = tri_at(vid);
    if (at.x == NONE) {
        out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }
    let inst = instances[at.x];
    let wp = vertex_world(inst, tri_corner(at, at.w));
    out.pos = frame.view_proj * wp;
    out.flags = inst.flags;
    out.world = wp.xyz;
    return out;
}

@fragment
fn fs_shadow_cut(in: ShadowVOut) {
    if (cut(in.flags, in.world)) {
        discard;
    }
}

// Sun shadows (effects.h AppearanceDesc::shadows): up to 3 cascaded shadow maps, nearest first, cast by
// Renderer::Impl::encode_shadow_pass (vs_shadow above) and sampled only here -- the water has a map of its
// own (effects.h's OceanDesc::shadows). Each cascade's own orthographic projection (not
// reversed-Z: a plain 0 = near, 1 = far depth, `LessEqual` comparison, so "not farther than what is stored"
// reads as lit) -- a convention kept apart from the main renderer's reversed-Z on purpose, so the bias math
// below never has to remember which renderer's convention it is in.
struct ShadowU {
  cascade_vp: array<mat4x4<f32>, 3>,
  // x/y/z: camera-distance far edge of cascades 0/1/2 (distance, not true view-space z -- a cheap, visually
  // indistinguishable stand-in that needs no extra per-fragment data); w unused.
  splits: vec4<f32>,
  // x: cascade 0's own world-space texel size (for the normal-offset bias below; wider cascades scale it up
  // geometrically); y: 1.0 when shadows are on, 0.0 off;
  // z: the map's own size in texels (PCF's own step); w: unused.
  params: vec4<f32>,
};
@group(3) @binding(0) var<uniform> shadowU: ShadowU;
@group(3) @binding(1) var shadow_tex0: texture_depth_2d;
@group(3) @binding(2) var shadow_tex1: texture_depth_2d;
@group(3) @binding(3) var shadow_tex2: texture_depth_2d;
@group(3) @binding(4) var shadow_samp: sampler_comparison;
// How wet the waves have left each part of the model (ocean_shaders.h kOceanWetWGSL).
@group(3) @binding(5) var wet_tex: texture_3d<f32>;
@group(3) @binding(6) var wet_samp: sampler;
// How much of the sky is seen from each place in and around the model, as it is without waves (kSkyVisibilityWGSL).
@group(3) @binding(7) var sky_tex: texture_3d<f32>;

// How much of the light from around the model leaves for a surface: x for diffuse light, y for what it reflects in the
// direction `r`; under a deck and in a corner there is less of both. z: the diffuse light as a share of what an open deck
// gets, so that a wall has about half and what faces the sea next to none.
fn sky_seen(flags: u32, world: vec3<f32>, n: vec3<f32>, r: vec3<f32>) -> vec3<f32> {
    if (frame.sky_scale.w <= 0.0) {
        return vec3<f32>(1.0);
    }
    let up = rest_direction(flags, n);
    let to = rest_direction(flags, r);
    let at = (rest_point(flags, world) + up * frame.sky_box.w - frame.sky_box.xyz) * frame.sky_scale.xyz;
    let sky = textureSampleLevel(sky_tex, wet_samp, at, 0.0);
    // The share of what there would be on open water; the open side of a wall is half of what a reflection can see.
    let light = max(sky.w + dot(sky.xyz, up) * 2.0 / 3.0, 0.0);
    let diffuse = min(light / (1.0 + SKY_UP * up.z * 2.0 / 3.0), 1.0);
    let mirrored = clamp(1.8 * (sky.w + dot(sky.xyz, to)) / max(1.0 + SKY_UP * to.z, 0.3), 0.0, 1.0);
    let share = min(0.05 + 0.95 * light / (1.0 + SKY_UP * 2.0 / 3.0), 1.0); // some comes back from the steel around
    return mix(vec3<f32>(1.0), vec3<f32>(diffuse, mirrored, share), frame.sky_scale.w);
}

// The model from every side the light comes from, side by side in one picture, for kSkyVisibilityWGSL: each instance of
// a draw is one of them. frame.view_proj puts the model into the ball of radius 1.
struct SkyVOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) flags: u32,
    @location(1) world: vec3<f32>,
};
@vertex
fn vs_sky(@builtin(vertex_index) vid: u32, @builtin(instance_index) view: u32) -> SkyVOut {
    var out: SkyVOut;
    let at = tri_at(vid);
    if (at.x == NONE) {
        out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }
    let inst = instances[at.x];
    out.flags = inst.flags;
    out.world = vertex_world(inst, tri_corner(at, at.w)).xyz;
    let seen = sky_view(view, (frame.view_proj * vec4<f32>(rest_point(inst.flags, out.world), 1.0)).xyz);
    out.pos = vec4<f32>(2.0 * seen.x - 1.0, 1.0 - 2.0 * seen.y, seen.z, 1.0);
    return out;
}
@fragment
fn fs_sky_cut(in: SkyVOut) {
    if (cut(in.flags, in.world)) {
        discard;
    }
}

fn sample_cascade(tex: texture_depth_2d, uv: vec2<f32>, depth_ref: f32) -> f32 {
  let texel = 1.0 / shadowU.params.z;
  var sum = 0.0;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      sum += textureSampleCompareLevel(tex, shadow_samp, uv + vec2<f32>(f32(dx), f32(dy)) * texel, depth_ref);
    }
  }
  return sum / 9.0;
}

// 1.0 = fully lit, 0.0 = fully in the sun's own shadow; `n`/`l` the surface normal and the direction TO the
// sun (realistic_surface's own convention). Picks the nearest cascade that reaches this fragment's own
// camera distance; a fragment past every cascade's reach (the far field, beyond the CSM's own range) reads
// as lit rather than guessing.
fn shadow_factor(world: vec3<f32>, n: vec3<f32>, l: vec3<f32>) -> f32 {
    if (shadowU.params.y < 0.5) {
        return 1.0;
    }
    let dist = length(frame.cam_pos.xyz - world);
    var cascade = -1;
    if (dist < shadowU.splits.x) {
        cascade = 0;
    } else if (dist < shadowU.splits.y) {
        cascade = 1;
    } else if (dist < shadowU.splits.z) {
        cascade = 2;
    }
    if (cascade < 0) {
        return 1.0; // past the CSM's own far reach: no data, assume lit rather than wrong
    }
    // Normal-offset bias (not a plain depth bias): the sample point itself moves along the surface normal
    // before it is projected into light space, scaled by the cascade's own world-space texel size (wider
    // cascades need a wider offset to clear the same shadow-map texel) and by the light's grazing angle (a
    // texel at a steep angle covers more world distance, so needs more offset) -- tuned for thin tubular
    // members, where a plain depth bias wide enough for a flat plate punches straight through a thin wall.
    let ndotl = clamp(dot(n, l), 0.0, 1.0);
    let texel_world = shadowU.params.x * pow(2.0, f32(cascade));
    let offset = n * texel_world * mix(3.0, 0.75, ndotl);
    let clip = shadowU.cascade_vp[cascade] * vec4<f32>(world + offset, 1.0);
    if (clip.w <= 0.0) {
        return 1.0;
    }
    let ndc = clip.xy / clip.w;
    if (abs(ndc.x) > 1.0 || abs(ndc.y) > 1.0) {
        return 1.0; // outside this cascade's own coverage
    }
    let uv = ndc * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5, 0.5);
    let depth_ref = clamp(clip.z / clip.w, 0.0, 1.0);
    var raw = 1.0;
    if (cascade == 0) {
        raw = sample_cascade(shadow_tex0, uv, depth_ref);
    } else if (cascade == 1) {
        raw = sample_cascade(shadow_tex1, uv, depth_ref);
    } else {
        raw = sample_cascade(shadow_tex2, uv, depth_ref);
    }
    // Overcast (AppearanceDesc::overcast): a real overcast sky still casts a shadow, just a weak,
    // soft-edged one (the cloud layer scatters light into it) -- halfway back to fully lit, not removed.
    if (frame.sun_color_overcast.w > 0.5) {
        return mix(1.0, raw, 0.5);
    }
    return raw;
}

)WGSL"
    // (One raw string is limited to 16 KiB by some compilers: the rest of it follows.)
    R"WGSL(
// A hash in 0..1 of a cell of space, by integer arithmetic alone, so it is the same on every adapter. One of floats,
// fract(sin(dot(p, ...)) * 43758.5), is not: a rounding step of the dot product, or another adapter's sin, moves it
// by whole periods. `salt` sets apart what is hashed for different things. The terms below are functions of world and
// instance position alone (never time or frame count), so a re-rendered frame is bit-for-bit the same.
fn cell_bits(c: vec3<i32>, salt: u32) -> u32 {
    var h = bitcast<u32>(c.x) * 0x8da6b343u + bitcast<u32>(c.y) * 0xd8163841u + bitcast<u32>(c.z) * 0xcb1ab31fu + salt;
    h = (h ^ (h >> 15u)) * 0x2c1b3c6du;
    h = (h ^ (h >> 12u)) * 0x297a2d39u;
    return h ^ (h >> 15u);
}
fn cell_hash(c: vec3<i32>, salt: u32) -> f32 {
    return f32(cell_bits(c, salt) >> 8u) / 16777216.0; // exact: 24 bits, a power of two
}

// The cell `p` is in, `per_metre` cells a metre. Moved by 5/16 of a cell: with borders at whole numbers, a plate at a
// round height would lie on one, and rounding would pick the cell on this side or that, from pixel to pixel and from
// adapter to adapter. With the scales used here no border is at a whole millimetre.
fn cell_at(p: vec3<f32>, per_metre: f32) -> vec3<i32> {
    return vec3<i32>(floor(p * per_metre + 0.3125));
}

// Plates and the welds between them: rows of 2.6 m, each of plates 7.8 m long, on what faces along an axis; around a
// column only the rows. x: how much of the pixel is weld, y: how far it is to the nearest one (m), z: a number of the
// plate's own, 0..1.
const PLATE: vec2<f32> = vec2<f32>(7.8, 2.6);
fn plates(p: vec3<f32>, n: vec3<f32>, pixel: f32) -> vec3<f32> {
    let an = abs(n);
    var at = vec2<f32>(p.x, p.z);
    var along = smoothstep(0.96, 0.99, an.y);
    var up = 1.0 - smoothstep(0.04, 0.12, an.z);
    if (an.z > 0.9) {
        at = p.xy;
        along = smoothstep(0.96, 0.99, an.z);
        up = along;
    } else if (an.x > an.y) {
        at.x = p.y;
        along = smoothstep(0.96, 0.99, an.x);
    }
    let row = floor(at.y / PLATE.y + 0.3125);
    let q = vec2<f32>(at.x / PLATE.x + 0.3125 + 0.37 * row, at.y / PLATE.y + 0.3125);
    let f = fract(q);
    let to = min(f, 1.0 - f) * PLATE;
    let half = 0.012; // of a weld's width
    let line = clamp((half + 0.5 * pixel - to) / pixel, vec2<f32>(0.0), vec2<f32>(1.0)) * min(1.0, 2.0 * half / pixel);
    let far = vec2<f32>(1e3);
    let near = select(far, to, vec2<f32>(along, up) > vec2<f32>(0.5));
    return vec3<f32>(max(line.x * along, line.y * up), min(near.x, near.y),
                     mix(0.5, cell_hash(vec3<i32>(vec2<i32>(floor(q)), i32(an.z > 0.9)), 31u), along));
}

// How much of the close-up detail (welds, chips, orange peel) shows at `world`'s own distance from the camera: 1 under
// ~40 m, 0 past 200 m.
fn detail_fade_at(world: vec3<f32>) -> f32 {
    let cam_dist = length(frame.cam_pos.xyz - world);
    return 1.0 - smoothstep(40.0, 200.0, cam_dist);
}

// How large a pixel is there (m).
fn pixel_at(world: vec3<f32>) -> f32 {
    let zoom = length(vec3<f32>(frame.view_proj[0].y, frame.view_proj[1].y, frame.view_proj[2].y));
    let away = select(1.0, length(frame.cam_pos.xyz - world), frame.cam_pos.w > 0.5);
    return max(2.0 * away / max(zoom * frame.params.w, 1e-6), 1e-5);
}
// How well what is `size` metres large shows: 0 when it is no larger than a pixel.
fn seen(size: f32, pixel: f32) -> f32 {
    return smoothstep(1.0, 3.0, size / pixel);
}

// A cheap, smooth value-noise lattice (trilinear-interpolated hash corners): orange_peel_normal's own
// height field, continuous enough that its finite-difference slope below does not look like static.
fn value_noise3(p: vec3<f32>) -> f32 {
    let i = vec3<i32>(floor(p)); // on a border both cells give the same value: there is nothing to move away from
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let c000 = cell_hash(i, 0u);
    let c100 = cell_hash(i + vec3<i32>(1, 0, 0), 0u);
    let c010 = cell_hash(i + vec3<i32>(0, 1, 0), 0u);
    let c110 = cell_hash(i + vec3<i32>(1, 1, 0), 0u);
    let c001 = cell_hash(i + vec3<i32>(0, 0, 1), 0u);
    let c101 = cell_hash(i + vec3<i32>(1, 0, 1), 0u);
    let c011 = cell_hash(i + vec3<i32>(0, 1, 1), 0u);
    let c111 = cell_hash(i + vec3<i32>(1, 1, 1), 0u);
    let x00 = mix(c000, c100, u.x);
    let x10 = mix(c010, c110, u.x);
    let x01 = mix(c001, c101, u.x);
    let x11 = mix(c011, c111, u.x);
    let y0 = mix(x00, x10, u.y);
    let y1 = mix(x01, x11, u.y);
    return mix(y0, y1, u.z);
}

// Painted steel's own "orange peel" texture and small surface irregularities (effects.h
// AppearanceDesc::orange_peel_strength x a material's own multiplier, VOut.steel.x): a fine (~2.5 cm
// period), deterministic world-space bump, perturbing the shading normal by its own central-difference
// slope in two tangent directions -- no texture, no UVs, so it costs nothing per material and scales to
// any number of instances. Real orange peel is a MICRON-scale film texture: by itself it barely changes
// how much light a diffuse surface scatters (Lambertian shading is a slow, smooth function of the normal),
// but it visibly wobbles a SPECULAR highlight or reflection, which is a sharp, fast function of it,
// especially at low roughness -- the amplitude below is tuned to roughly a 1-2 degree tilt even at full
// strength, deliberately far too small to read as a diffuse-lit bump, and fs_main only ever feeds the
// result into the specular/reflection terms (n_spec), never the diffuse one. `strength` is the caller's
// own already-LOD-faded amount (see detail_fade_at): 0 returns `n` unchanged, skipping the noise lookups
// entirely.
fn orange_peel_normal(world: vec3<f32>, n: vec3<f32>, strength: f32) -> vec3<f32> {
    if (strength <= 0.0005) {
        return n;
    }
    let up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.z) > 0.99);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    let freq = 40.0; // ~1/40 m period: a fine paint-film ripple, finer than a visible dent or weave
    let e = 0.25;    // finite-difference step, in lattice units (freq already applied to `p`)
    let p = world * freq;
    let h0 = value_noise3(p);
    let ht = value_noise3(p + t * e);
    let hb = value_noise3(p + b * e);
    let slope_t = (ht - h0) / e;
    let slope_b = (hb - h0) / e;
    // A barely-there tilt (several times more reads as hammered metal), only ever visible
    // where the specular/reflection terms are themselves sensitive to it (a sharp, low-roughness highlight).
    let amount = strength * 0.06;
    return normalize(n - (t * slope_t + b * slope_b) * amount);
}

)WGSL"
    R"WGSL(
// Smooth noise of cells of the size of 1: how it changes (xyz) and its value in 0..1 (w).
fn noise_slope(p: vec3<f32>, salt: u32) -> vec4<f32> {
    let c = vec3<i32>(floor(p));
    let f = fract(p);
    let t = f * f * (3.0 - 2.0 * f);
    let dt = 6.0 * f * (1.0 - f);
    var sum = vec4<f32>(0.0);
    for (var i = 0; i < 8; i++) {
        let o = vec3<i32>(i & 1, (i >> 1u) & 1, (i >> 2u) & 1);
        let w = mix(1.0 - t, t, vec3<f32>(o));
        let dw = select(-dt, dt, o == vec3<i32>(1));
        let h = cell_hash(c + o, salt);
        sum += h * vec4<f32>(dw.x * w.y * w.z, w.x * dw.y * w.z, w.x * w.y * dw.z, w.x * w.y * w.z);
    }
    return sum;
}
fn soft_noise(p: vec3<f32>, salt: u32) -> f32 {
    return noise_slope(p, salt).w;
}
// Most of such noise is near its middle: spread out over 0..1.
fn spread(noise: f32) -> f32 {
    return clamp((noise - 0.5) * 1.7 + 0.5, 0.0, 1.0);
}
// Where there is an `amount` (0..1) of something that comes in patches, `noise` says which: all of it at 1, nothing at 0.
fn patchy(amount: f32, noise: f32, soft: f32) -> f32 {
    return clamp((amount * (1.0 + soft) - noise) / soft, 0.0, 1.0);
}
// `n` turned by a slope, of which only what lies along the surface counts.
fn turned_by(n: vec3<f32>, slope: vec3<f32>) -> vec3<f32> {
    return normalize(n - slope + n * dot(n, slope));
}

// The steel at a point of the surface: its colour, how rough it is, its normal for diffuse light, and that for
// reflections and highlights.
struct Steel {
    rgb: vec3<f32>,
    rough: f32,
    n: vec3<f32>,
    n_spec: vec3<f32>,
};

const RUST: vec3<f32> = vec3<f32>(0.35, 0.19, 0.09);

// Paint on steel that has been outside for a while (effects.h AppearanceDesc): all of it hangs on where the point is, so
// it is the same in every frame. `p`, `n`: on the steel, as it is without waves; `seed`: the middle of its part.
// `material`: VOut.steel, the bias of its SteelMaterial: x the orange peel, y the weathering, z the rust, w whether it is
// bare (0, 1; -1: its colour tells). `pixel`: what a pixel covers there (m); `close`: detail_fade_at().
// Nothing in it has an edge that is not one of the steel's own (a weld, a chip): dirt, stains and rust are smooth noise
// of several sizes, and what is smaller than a pixel goes over into its mean.
fn realistic_surface(seed: vec3<f32>, p: vec3<f32>, n: vec3<f32>, rgb_in: vec3<f32>, rough_in: f32,
                     material: vec4<f32>, pixel: f32, close: f32) -> Steel {
    // The part's own number, from the 1/64 m cell its centre is in: identical parts do not look identical.
    let part = cell_bits(cell_at(seed, 64.0), 0u);
    let jitter = frame.appearance.y;
    var rgb = rgb_in * (1.0 + (cell_hash(vec3<i32>(0), part + 1u) - 0.5) * 0.3 * jitter);
    var rough = clamp(rough_in + (cell_hash(vec3<i32>(0), part + 2u) - 0.5) * 0.2 * jitter, 0.0, 1.0);
    var bend = vec3<f32>(0.0);

    let strength = clamp(frame.appearance.x * material.y, 0.0, 1.0);
    if (strength > 0.0) {
        let wall = 1.0 - smoothstep(0.5, 0.9, abs(n.z)); // on what stands, dirt and rust run down
        let plate = plates(p, n, pixel);

        // No plate is flat: it gives way a little between the frames behind it, and where it was welded.
        let dents = noise_slope(p * 1.1, 41u);
        bend = (dents.xyz * 0.010 + noise_slope(p * 0.31, 42u).xyz * 0.006) * seen(0.9, pixel) * min(1.0, 3.0 * strength);

        // Its paint has faded and picked up dirt unevenly: clouds of several metres, and from plate to plate.
        // Rain does not reach what faces down: that is evenly dull.
        let sheltered = smoothstep(0.3, 0.8, -n.z);
        let clouds = (soft_noise(p * 0.17, 43u) * 0.6 + dents.w * 0.4 - 0.5) * (1.0 - 0.6 * sheltered);
        rgb *= 1.0 + (0.45 * clouds + 0.10 * (plate.z - 0.5)) * strength;
        rough += 0.5 * clouds * strength;

        let spots = mix(0.5, soft_noise(p * 13.0, 49u), seen(0.08, pixel));

        // Dirt, washed down a wall in streaks and lying in patches on a deck.
        let streaks = soft_noise(vec3<f32>(p.xy * 2.3, p.z * mix(1.1, 0.21, wall)), 44u);
        let fine = mix(0.5, soft_noise(vec3<f32>(p.xy * 9.0, p.z * mix(4.0, 0.45, wall)), 45u), seen(0.11, pixel));
        let dirt = smoothstep(0.38, 0.85, streaks * 0.55 + fine * 0.25 + (clouds + 0.5) * 0.2) * strength * (1.0 - 0.75 * sheltered);
        rgb *= mix(vec3<f32>(1.0), vec3<f32>(0.50, 0.47, 0.41), dirt);
        rough += 0.25 * dirt;

        // Around the water: a stain that reaches up in tongues, and what grows below it. Both get less over many metres,
        // and the paint shows through everywhere: a hull that heaves out of the water shows no line on it.
        let above = p.z - frame.appearance.z + (soft_noise(p * vec3<f32>(0.35, 0.35, 0.12), 50u) - 0.5) * 4.0 +
                    (streaks - 0.5) * 3.0;
        let stain = patchy(0.9 * (1.0 - smoothstep(-4.0, 7.0, above)), spread(streaks * 0.5 + fine * 0.5), 1.5);
        let grown = patchy(0.8 * (1.0 - smoothstep(-9.0, 2.5, above)), spread(streaks * 0.3 + fine * 0.4 + spots * 0.3), 1.3);
        let growth = mix(vec3<f32>(0.16, 0.14, 0.10), vec3<f32>(0.105, 0.112, 0.062), f32(frame.wet_look.x > 0.0));
        rgb *= mix(vec3<f32>(1.0), vec3<f32>(0.74, 0.71, 0.60), stain * min(1.0, 1.5 * strength));
        rgb = mix(rgb, growth * (0.6 + 0.8 * dents.w), grown * min(0.7, 1.5 * strength));
        rough += (0.15 * stain + 0.2 * grown) * strength;

        // Bare steel has nothing to protect it, and rusts all over. Its SteelMaterial says that it is bare; without one,
        // a colour that is grey and dark does (linear light: bare steel is about 0.19, a mid-grey paint 0.37).
        let most = max(rgb_in.r, max(rgb_in.g, rgb_in.b));
        let grey = 1.0 - smoothstep(0.08, 0.22, (most - min(rgb_in.r, min(rgb_in.g, rgb_in.b))) / max(most, 0.001));
        let dark = 1.0 - smoothstep(0.20, 0.28, (rgb_in.r + rgb_in.g + rgb_in.b) / 3.0);
        let bare = select(grey * dark, clamp(material.w, 0.0, 1.0), material.w >= 0.0) *
                   clamp(strength * 1.4, 0.0, 1.0) * material.z;
        let mottled = clamp(0.5 + clouds + 0.8 * (fine - 0.5), 0.0, 1.0);
        rgb = mix(rgb, RUST * (0.75 + 0.35 * mottled), clamp(bare, 0.0, 1.0) * (0.70 + 0.25 * mottled));
        rough += 0.3 * bare;

        // Where paint has come off, by a weld most of all, rust shows, and runs down from there.
        let row = p.z / PLATE.y + 0.3125;
        let level = floor(row);
        let below = (1.0 - fract(row)) * PLATE.y; // from the weld above
        let where_ = soft_noise(vec3<f32>(p.xy * 4.5, level), 46u) * 0.65 +
                     mix(0.5, soft_noise(vec3<f32>(p.xy * 15.0, level), 47u), seen(0.07, pixel)) * 0.35;
        let reach = 0.15 + 2.6 * pow(soft_noise(vec3<f32>(p.xy * 1.1, level), 48u), 2.0);
        let run = smoothstep(0.80 - 0.18 * strength, 0.92 - 0.12 * strength, where_) * exp(-below / reach) * wall;
        let flaked = smoothstep(0.86 - 0.22 * strength, 0.92 - 0.18 * strength, spots * 0.6 + dents.w * 0.4) *
                     (0.25 + 0.75 * exp(-plate.y / 0.15)) * close;
        let under = clamp(-n.z, 0.0, 1.0) * 0.12 * strength;
        let rusty = clamp(max(run * 1.1, flaked * 1.4) * sqrt(strength) + under, 0.0, 0.85) * min(material.z, 1.0);
        rgb = mix(rgb, RUST * (0.55 + 0.6 * fine), rusty);
        rough += 0.35 * rusty;

        // The welds themselves.
        let weld = plate.x * close * min(1.0, 2.0 * strength);
        rgb *= 1.0 - 0.38 * weld;
        rough = clamp(rough + 0.2 * weld, 0.0, 1.0);
    }
    let bent = turned_by(n, bend);
    return Steel(rgb, clamp(rough, 0.0525, 1.0), bent, orange_peel_normal(p, bent, frame.appearance2.x * material.x * close));
}

)WGSL"
    R"WGSL(
// What the waves have been over: a film of water runs off it, breaks up into runs and patches and dries. Paint hardly
// gets darker by that, but it shines, and the film's ripples go down with it. While the water has just left, some of it
// is white.
fn wet_steel(group: u32, p: vec3<f32>, n: vec3<f32>, dry: Steel, pixel: f32) -> Steel {
    let part = frame.wet[group];
    let look = frame.wet_look;
    let above = p.z - look.y;
    if (look.x <= 0.0 || part.z <= 0.0 || above > look.z + 1.0 / look.w + 2.0) {
        return dry;
    }
    let sea = max(1.0 / look.w - 1.5, 0.0) / 2.7; // the significant wave height (Ocean::wet_span)
    let wall = 1.0 - smoothstep(0.5, 0.9, abs(n.z));
    let broad = soft_noise(vec3<f32>(p.xy * 0.7, p.z * mix(0.7, 0.22, wall)), 21u);
    let runs = soft_noise(vec3<f32>(p.xy * 2.7, p.z * mix(2.7, 0.24, wall)), 22u);
    let thin = mix(0.5, soft_noise(vec3<f32>(p.xy * 10.0, p.z * mix(10.0, 0.6, wall)), 23u), seen(0.1, pixel));
    // The tops of the waves are as uneven as the water that made them, and there is less and less of it towards them:
    // what is left is what there is from here up to some way above.
    let uneven = ((broad - 0.5) * 0.8 + (runs - 0.5) * 0.2) * clamp(0.9 * sea, 0.4, 4.0);
    let levels = f32(textureDimensions(wet_tex).z) * 0.25;
    let reach = clamp(0.22 * sea, 0.15, 1.2);
    var left = vec4<f32>(0.0);
    for (var i = 0; i < 4; i++) {
        let height = clamp((above + uneven + (f32(i) - 0.5) * reach - look.z) * look.w, 0.5 / levels, 1.0 - 0.5 / levels);
        let there = textureSampleLevel(wet_tex, wet_samp,
                                       vec3<f32>((p.xy - part.xy) * part.zw, (f32(group) + height) * 0.25), 0.0);
        left += vec4<f32>(0.25 * there.xy, select(0.0, there.z, i == 0), 0.25 * there.w);
    }
    // Under water there is no such surface: that is the water's own to draw.
    let here = look.x * (1.0 - left.z);
    let film = patchy(left.x, spread(runs * 0.6 + thin * 0.4), 1.3) * here;
    // High seas fill the air with spray: nothing near them is ever quite dry.
    let spray = 0.5 * smoothstep(3.0, 9.0, sea) * (1.0 - smoothstep(0.0, 2.0 * sea, above));
    let damp = patchy(max(left.y, spray), spread(broad * 0.5 + runs * 0.5), 0.9) * here;

    var wet = dry;
    wet.rgb = dry.rgb * (1.0 - 0.10 * damp) * (1.0 - 0.18 * film);
    wet.rough = mix(mix(dry.rough, min(dry.rough, 0.32), 0.7 * damp), 0.06, film);
    let ripple = seen(0.16, pixel) * film;
    if (ripple > 0.0) {
        let down = mix(0.3, 1.0, wall) * frame.fx.x;
        let slope = noise_slope(vec3<f32>(p.xy * 6.0, p.z * mix(6.0, 1.3, wall) + 1.7 * down), 24u).xyz * vec3<f32>(1.0, 1.0, 0.25);
        wet.n_spec = turned_by(dry.n_spec, slope * 0.12 * ripple);
    }
    let fresh = left.w * here * wall * smoothstep(0.7, 3.5, sea);
    if (fresh > 0.01) {
        let fall = vec3<f32>(p.xy * 3.6, p.z * 0.45 + 1.3 * frame.fx.x);
        let threads = mix(0.5, soft_noise(vec3<f32>(p.xy * 12.0, p.z * 1.1 + 2.6 * frame.fx.x), 26u), seen(0.09, pixel));
        let white = patchy(0.5 * fresh, spread(soft_noise(fall, 25u) * 0.4 + threads * 0.6), 0.7);
        wet.rgb = mix(wet.rgb, vec3<f32>(0.62, 0.68, 0.71), 0.4 * white);
        wet.rough = mix(wet.rough, 0.7, white);
    }
    return wet;
}
)WGSL";

// The views of vs_sky and kSkyVisibilityWGSL: from all around but from below, for the sea gives hardly any light.
inline constexpr const char *kSkyViewsWGSL = R"WGSL(
const SKY_ACROSS: vec2<f32> = vec2<f32>(8.0, 6.0);
const SKY_VIEWS: u32 = 48u;
const SKY_UP: f32 = 1.306; // how much more light an open place gets from above than from the sides (see sky_light)
fn sky_direction(view: u32) -> vec3<f32> {
    let z = 1.0 - 1.25 * (f32(view) + 0.5) / f32(SKY_VIEWS);
    let turn = 2.399963 * f32(view);
    return vec3<f32>(sqrt(1.0 - z * z) * vec2<f32>(cos(turn), sin(turn)), z);
}
// The light from there: the sky's, and at the horizon it goes over into the sea's (ocean_math.cpp sky_environment).
fn sky_light(d: vec3<f32>) -> f32 {
    return clamp(1.0 + 4.0 * d.z, 0.0, 1.0);
}
// Where a point of the ball of radius 1 is in the picture of all the views (xy, 0..1), and how far (z, 0 the nearest).
fn sky_view(view: u32, p: vec3<f32>) -> vec3<f32> {
    let d = sky_direction(view);
    let right = normalize(vec3<f32>(-d.y, d.x, 0.0));
    let q = vec3<f32>(dot(right, p), dot(cross(d, right), p), dot(d, p)) * 0.495 + 0.5;
    let tile = vec2<f32>(f32(view % u32(SKY_ACROSS.x)), f32(view / u32(SKY_ACROSS.x)));
    return vec3<f32>((tile + q.xy) / SKY_ACROSS, 1.0 - q.z);
}
)WGSL";

// How much of the light from around each cell of a box around the model gets, and from which side: from how many of the
// views nothing is in front of it. w: the light, xyz: three times its mean direction; both as shares of what there is
// where nothing stands (1, and SKY_UP upwards).
inline constexpr const char *kSkyVisibilityWGSL = R"WGSL(
struct SkyU {
  ball: vec4<f32>, // what is times p + xyz: a point p in the ball of radius 1 (w: that factor)
  box: vec4<f32>,  // the lowest corner, how large a cell is
};
@group(0) @binding(0) var<uniform> B: SkyU;
@group(0) @binding(1) var views: texture_depth_2d;
@group(0) @binding(2) var skyOut: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn sky(@builtin(global_invocation_id) id: vec3<u32>) {
  if (any(id >= textureDimensions(skyOut))) { return; }
  let p = (B.box.xyz + (vec3<f32>(id) + 0.5) * B.box.w) * B.ball.w + B.ball.xyz;
  let size = vec2<f32>(textureDimensions(views));
  var sum = vec4<f32>(0.0);
  for (var i = 0u; i < SKY_VIEWS; i++) {
    let at = sky_view(i, p);
    // A cell's own size of slack would let the light through a deck: the surfaces look further away instead (sky_box.w).
    if (at.z <= textureLoad(views, vec2<i32>(at.xy * size), 0) + 0.075 * B.box.w * B.ball.w) {
      let d = sky_direction(i);
      sum += sky_light(d) * vec4<f32>(3.0 * d, 1.0);
    }
  }
  textureStore(skyOut, id, sum / (0.9 * f32(SKY_VIEWS)));
}
)WGSL";

// The mode's shader text: kShaderWGSL with its edits made, then what only the mode has.
inline std::string presentation_shader() {
    std::string text = kShaderWGSL;
    for (const ShaderEdit &e : kPresentationEdits) {
        const std::string find = e.find;
        const size_t at = text.find(find);
        if (at == std::string::npos || text.find(find, at + 1) != std::string::npos)
            throw std::logic_error("adacpp.render: the presentation shader does not fit the normal one at: " + find);
        text.replace(at, find.size(), e.replace);
    }
    return text + kSkyViewsWGSL + kPresentationWGSL;
}

} // namespace adacpp::render
