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
    // The layers of `wet_tex`, one for what stands and one for each floating group: min xy, 1 / size xy of what each
    // covers (0: nothing); and x = how wet steel looks (OceanDesc::wetness; 0 = dry), y = the still water's level.
    wet: array<vec4<f32>, 4>,
    wet_look: vec4<f32>,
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
// reflections/highlights but never visibly roughens its flat, diffuse-lit colour.
fn ibl(n: vec3<f32>, n_spec: vec3<f32>, v: vec3<f32>, diffuse: vec3<f32>, f0: vec3<f32>, rough: f32, specular: bool) -> vec3<f32> {
)WGSL"},
    {R"WGSL(        let ndv = clamp(dot(n, v), 1e-4, 1.0);
        let r = reflect(-v, n);
)WGSL",
     R"WGSL(        let ndv = clamp(dot(n_spec, v), 1e-4, 1.0);
        let r = reflect(-v, n_spec);
)WGSL"},
    {R"WGSL(        let l = -frame.light_dir.xyz;
)WGSL",
     R"WGSL(        // Painted steel's own orange peel (effects.h AppearanceDesc::orange_peel_strength x in.steel.x,
        // this segment's own SteelMaterial multiplier): `n_spec` ALONE carries it -- every specular/
        // reflection term below reads `n_spec`, every diffuse one keeps reading the true `n` -- so it only
        // ever shows up as a waviness in a highlight or a reflection, never as a visible roughening of the
        // flat, diffuse-lit colour (see orange_peel_normal's own comment for why that is the real thing).
        var n_spec = n;
        if (frame.appearance.w > 0.5) {
            let peel_strength = frame.appearance2.x * in.steel.x * detail_fade_at(in.world);
            n_spec = rest_turn(in.flags, orange_peel_normal(rest_point(in.flags, in.world),
                                                           rest_direction(in.flags, n), peel_strength));
        }
        let l = -frame.light_dir.xyz;
)WGSL"},
    {R"WGSL(        let rough = clamp(in.material.y, 0.0525, 1.0);
)WGSL",
     R"WGSL(        let weathered = realistic_surface(in.seed, rest_point(in.flags, in.world), rest_direction(in.flags, n), rgb,
                                          clamp(in.material.y, 0.0525, 1.0), in.steel);
        let wetted = wet_steel(floating_group(in.flags), rest_point(in.flags, in.world), rest_direction(in.flags, n),
                               weathered);
        rgb = wetted.rgb;
        let rough = wetted.w;
)WGSL"},
    {R"WGSL(        let irradiance = frame.params.y * clamp(dot(n, l), 0.0, 1.0);
        var out_rgb = diffuse * (frame.params.x + irradiance) / PI;
)WGSL",
     R"WGSL(        // The sun shadow only ever attenuates the direct term (irradiance): ambient (params.x) and IBL stay
        // lit, the same way a real shadow still leaves a surface lit by the open sky. The sun's own tint
        // (Evening's warm colour; {1,1,1} un-tinted otherwise) only ever colours the direct term too -- the
        // ambient sky stays its own colour, the same reason a real sunset still leaves shadows blue-ish,
        // not orange.
        let shadow = shadow_factor(in.world, n, l);
        // Un-tinted outside realistic mode: the camera headlight is not "the sun", whatever a lighting
        // preset last left frame.sun_color_overcast at.
        let sun_tint = select(vec3<f32>(1.0), frame.sun_color_overcast.rgb, frame.appearance.w > 0.5);
        let irradiance = frame.params.y * clamp(dot(n, l), 0.0, 1.0) * shadow * sun_tint;
        var out_rgb = diffuse * (vec3<f32>(frame.params.x) + irradiance) / PI;
)WGSL"},
    {R"WGSL(brdf_ggx(l, v, n, f0, rough))WGSL", R"WGSL(brdf_ggx(l, v, n_spec, f0, rough))WGSL"},
    {R"WGSL(brdf_ggx(ld, v, n, f0, rough))WGSL", R"WGSL(brdf_ggx(ld, v, n_spec, f0, rough))WGSL"},
    {R"WGSL(ibl(n, v, diffuse, f0, rough, specular))WGSL",
     R"WGSL(ibl(n, n_spec, v, diffuse, f0, rough, specular))WGSL"},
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
// How high the waves have wet each part of the model (ocean_shaders.h kOceanWetWGSL).
@group(3) @binding(5) var wet_tex: texture_2d_array<f32>;
@group(3) @binding(6) var wet_samp: sampler;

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

// A thin, dark line wherever a world-space axis-aligned grid of period `spacing` is crossed, in whichever
// 2D plane best fits this surface (the two world axes `n` leans away from least): plate panel seams and
// their weld beads both read as this one line (a real seam IS usually welded) -- `width` the line's own
// world-space half-width. Also returns, in .y, this cluster's own distance to the NEAREST seam (world
// units), for chips() below to cluster near them.
fn panel_seam(world: vec3<f32>, n: vec3<f32>, spacing: f32, width: f32) -> vec2<f32> {
    // A face at 45 degrees is as near to one plane as to the other: the weights settle it, not the rounding of `n`.
    let an = abs(n) * vec3<f32>(1.01, 1.0, 1.02);
    var uv: vec2<f32>;
    if (an.z >= an.x && an.z >= an.y) {
        uv = world.xy;
    } else if (an.x >= an.y) {
        uv = world.yz;
    } else {
        uv = world.xz;
    }
    let f = fract(uv / spacing);
    let cell = min(f, vec2<f32>(1.0) - f) * spacing; // distance to the nearest seam (fract = 0 or 1), each axis
    let dist = min(cell.x, cell.y);
    return vec2<f32>(1.0 - smoothstep(0.0, width, dist), dist);
}

// How much of the fine, close-up-only detail (panel seams, paint unevenness, chips, orange peel) should
// show at `world`'s own distance from the camera: 1 under ~40 m, 0 past 200 m. Shared by realistic_surface
// and orange_peel_normal below so both fade out at exactly the same distance.
fn detail_fade_at(world: vec3<f32>) -> f32 {
    let cam_dist = length(frame.cam_pos.xyz - world);
    return 1.0 - smoothstep(40.0, 200.0, cam_dist);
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
// Realistic mode's "not perfect" terms (effects.h AppearanceDesc), applied to a surface's base colour and
// roughness before lighting: `seed` (the instance's own stable bounding-sphere centre) gives every
// instance its own small, fixed colour-value/roughness jitter, so a run of identical parts does not read
// as flat CAD plastic; `world`/`n` give a procedural weathering term, scaled by `frame.appearance.x`
// (0 = none, a freshly-painted look; named presets between the two are the host's own)
// -- as paint actually weathers:
//   - darker and rougher toward `frame.appearance.z` (the waterline) and on downward-facing undersides,
//     tinted toward rust rather than just darkened (a real stain is coloured, not merely dimmer), in faint
//     vertical streaks so it does not read as a flat band;
//   - plate panel seams/weld lines (~2.6 m world-space grid) and a sparse paint chip at some of them
//     (bare steel showing through);
//   - paint unevenness: blotchy brightness noise at two scales (broad touch-up patches, fine grain).
// The last two (seams/chips/unevenness -- not the waterline/underside term, which real steel still shows
// from a distance) fade out with distance from the camera, so a far view stays clean and only a close-up
// reads as weathered.
// `steel`: the resolved per-fragment SteelMaterial bias (VOut.steel -- see shade_vertex_at): y multiplies
// `weathering_strength` for this material, z multiplies the rust-coloured blend specifically, w forces
// (0/1) or leaves (-1, the default) the bare-steel classification below instead of guessing it from
// `rgb_in`. Returns (weathered rgb, weathered roughness). A no-op (returns the inputs unchanged) with
// `frame.appearance.w` (the realistic-mode flag) off.
fn realistic_surface(seed: vec3<f32>, world: vec3<f32>, n: vec3<f32>, rgb_in: vec3<f32>, rough_in: f32,
                     steel: vec4<f32>) -> vec4<f32> {
    if (frame.appearance.w < 0.5) {
        return vec4<f32>(rgb_in, rough_in);
    }
    let jitter_strength = frame.appearance.y;
    // The instance's own number, from the 1/64 m cell its centre is in.
    let part = cell_bits(cell_at(seed, 64.0), 0u);
    let h1 = cell_hash(vec3<i32>(0), part + 1u);
    let h2 = cell_hash(vec3<i32>(0), part + 2u);
    let value_jitter = 1.0 + (h1 - 0.5) * 0.3 * jitter_strength;
    let rough_jitter = (h2 - 0.5) * 0.2 * jitter_strength;
    var rgb = rgb_in * value_jitter;
    var rough = clamp(rough_in + rough_jitter, 0.0, 1.0);

    let weathering_strength = clamp(frame.appearance.x * steel.y, 0.0, 1.0);
    let rust_bias = steel.z;
    if (weathering_strength > 0.0) {
        let depth_below = frame.appearance.z - world.z; // positive below the waterline
        let below_water = clamp(depth_below / 3.0, 0.0, 1.0); // ramps in over ~3 m under it
        let near_water = exp(-abs(depth_below) * 0.3); // peaks right at it either side
        let underside = clamp(-n.z, 0.0, 1.0); // a downward-facing surface
        // Faint vertical streaks: a low-frequency wave of world xy, per-instance phase-shifted by `seed` so
        // neighbouring identical parts do not streak in lockstep.
        let streak = 0.5 + 0.5 * sin(world.x * 0.7 + world.y * 1.3 + h1 * 6.2831853);
        let weather =
            clamp(below_water * 0.6 + near_water * 0.4 + underside * 0.5 + streak * 0.15, 0.0, 1.0) * weathering_strength;
        // A rust-coloured stain, not just a darkening: real run-off below a fixture or at the waterline
        // picks up an orange-brown tint, strongest exactly where it would actually collect (underside/near-
        // water) -- unchanged from before (`position_rust_amount`, its own 0.35 blend).
        let rust_color = vec3<f32>(0.35, 0.19, 0.09);
        let position_rust_amount = clamp(near_water * 0.7 + underside * 0.5, 0.0, 1.0) * weathering_strength * rust_bias;
        rgb = mix(rgb * (1.0 - weather * 0.5), rust_color, position_rust_amount * 0.35);
        rough = clamp(rough + weather * 0.3, 0.0, 1.0);

        // Unpainted/bare steel has no paint film to protect it at
        // all, so it picks up a strong rust cast everywhere, not only at the positions a painted structure's
        // run-off would reach: a SEPARATE, much stronger layer on top of the above. `steel.w` (a segment's
        // own SteelMaterial, Renderer::set_segment_material) says so explicitly when a material is assigned
        // -- the host's own "Unpainted steel" preset sets SteelMaterial::unpainted, so this never has to
        // guess. With no material (steel.w < 0, the default -- a plain vertex-coloured mesh with no material
        // assigned) it falls back to a colour-based guess: close to grey (`greyish`, from how little its
        // channels spread) AND dark (`darkish`) -- both measured in the LINEAR colour this fragment actually
        // receives (GeometryDesc::colors are linear unless FLAG_COLORS_SRGB is set, so the host has
        // decoded a paint's sRGB value already and no decode belongs here. Typical linear-light values: bare
        // steel ~0.19, a painted mid grey ~0.37 -- the band below is comfortably between the two, not
        // calibrated to either preset's raw, un-decoded hex fraction). A coarse per-metre mottling
        // (`rust_patch`) keeps it blotchy (0.7..1.0: always clearly rusty, never washed out to nothing by
        // wherever this noise happens to land), not an even wash.
        let maxc = max(rgb_in.r, max(rgb_in.g, rgb_in.b));
        let minc = min(rgb_in.r, min(rgb_in.g, rgb_in.b));
        let sat = (maxc - minc) / max(maxc, 0.001);
        let greyish = 1.0 - smoothstep(0.08, 0.22, sat);
        let value = (rgb_in.r + rgb_in.g + rgb_in.b) / 3.0;
        let darkish = 1.0 - smoothstep(0.20, 0.28, value);
        let guessed_bare_steel = greyish * darkish;
        let bare_steel_like = select(guessed_bare_steel, clamp(steel.w, 0.0, 1.0), steel.w >= 0.0);
        let rust_patch = cell_hash(cell_at(world, 1.0), part + 3u);
        let mottle = 0.75 + 0.25 * rust_patch;
        // weathering_strength itself is boosted here (never past 1): bare steel has no coating holding it
        // back, so even a moderate strength reads substantially rusted, not just a shade warmer than its
        // mill-scale base.
        let bare_rust_amount = bare_steel_like * clamp(weathering_strength * 1.4, 0.0, 1.0) * rust_bias;
        rgb = mix(rgb, rust_color, clamp(bare_rust_amount, 0.0, 1.0) * 0.95 * mottle);
        rough = clamp(rough + bare_rust_amount * 0.3, 0.0, 1.0);

        // Fine surface detail: present at any distance in principle, but only worth its own cost (and only
        // reads as anything but noise) close up -- fading it to 0 keeps a far view
        // clean. 1 under ~40 m, 0 past 200 m.
        let detail_fade = detail_fade_at(world);
        if (detail_fade > 0.0) {
            let seam = panel_seam(world, n, 2.6, 0.045);
            let seam_mask = seam.x * weathering_strength * detail_fade;
            rgb = rgb * (1.0 - seam_mask * 0.35);
            rough = clamp(rough + seam_mask * 0.2, 0.0, 1.0);

            // Touch-up patches: coarse (~7 m) blocky brightness AND colour variation -- a patch is a
            // discrete repainted rectangle (not quite the same colour), not a smooth gradient, so a
            // quantized cell (not interpolated noise) is the more faithful shape here. Grain: a finer
            // version of the same idea, in cells of 1/32 m. Both are strong enough that
            // a high weathering_strength clearly reads as patchy, not just a flat tint shift, a lower one is
            // milder and one near 0 shows nothing.
            let patch_cell = cell_at(world, 0.14);
            let patch_noise = cell_hash(patch_cell, part + 4u);
            let patch_tint_noise = cell_hash(patch_cell, part + 5u);
            let grain = cell_hash(cell_at(world, 32.0), part + 6u);
            let uneven = ((patch_noise - 0.5) * 0.4 + (grain - 0.5) * 0.14) * weathering_strength * detail_fade;
            rgb = rgb * (1.0 + uneven);
            // A fraction of those same patches read as an actual touch-up: tinted slightly toward rust/
            // bare steel, not just brighter/darker.
            let touchup = smoothstep(0.82, 0.94, patch_tint_noise) * weathering_strength * detail_fade;
            rgb = mix(rgb, mix(rgb, rust_color, 0.5), touchup);

            // Rust run-off below a seam or edge: reads as "how far below the nearest seam above this point"
            // using world Z as the vertical axis, so only on a mostly-VERTICAL face (a wall, a leg: `vertical`,
            // from how little of its normal points along Z) -- a horizontal deck or plate has no such seam
            // axis to run off below at all, and skips this term entirely (0 there, not a stray streak at
            // whatever height its own flat seam grid happens to sit at). A streak fades over within about a
            // metre and a half, the same way real run-off does not travel far from its edge.
            let vertical = 1.0 - abs(n.z);
            let seam_spacing = 2.6;
            let above_lower_seam = fract(world.z / seam_spacing) * seam_spacing;
            let below_upper_seam = seam_spacing - above_lower_seam;
            let seam_run_off = (1.0 - smoothstep(0.0, 1.5, below_upper_seam)) * streak * vertical;
            let streak_amount = seam_run_off * weathering_strength * detail_fade;
            rgb = mix(rgb, rust_color, streak_amount * 0.55);
            rough = clamp(rough + streak_amount * 0.25, 0.0, 1.0);

            // A paint chip at a seam/corner (bare steel showing through): how common one is scales with
            // weathering_strength itself (near 0: almost never; near 1: clearly present at close range),
            // and only within a few centimetres of a seam line (edges/corners wear first).
            let chip_noise = cell_hash(cell_at(world, 3.0), part + 7u);
            let chip_threshold = 1.0 - 0.09 * weathering_strength;
            let chip = step(chip_threshold, chip_noise) * (1.0 - smoothstep(0.0, 0.3, seam.y));
            let bare_steel = vec3<f32>(0.5, 0.5, 0.47);
            let chip_mix = chip * weathering_strength * detail_fade;
            rgb = mix(rgb, bare_steel, chip_mix);
            rough = clamp(rough + chip_mix * 0.4, 0.0, 1.0);
        }
    }
    return vec4<f32>(rgb, rough);
}

// Smooth noise in 0..1, of cells of the size of 1.
fn soft_noise(p: vec3<f32>, salt: u32) -> f32 {
    let c = vec3<i32>(floor(p));
    let f = fract(p);
    let t = f * f * (3.0 - 2.0 * f);
    var sum = 0.0;
    for (var i = 0; i < 8; i++) {
        let o = vec3<i32>(i & 1, (i >> 1u) & 1, (i >> 2u) & 1);
        let w = mix(1.0 - t, t, vec3<f32>(o));
        sum += w.x * w.y * w.z * cell_hash(c + o, salt);
    }
    return sum;
}

// What the waves have been over is dark and glossy while the water runs off it, and stays a little darker up to where
// they reached in the last minute. `p`, `n`: on the steel, as it is without waves. `surface`: rgb and roughness.
fn wet_steel(group: u32, p: vec3<f32>, n: vec3<f32>, surface: vec4<f32>) -> vec4<f32> {
    let part = frame.wet[group];
    let above = p.z - frame.wet_look.y;
    if (frame.wet_look.x <= 0.0 || part.z <= 0.0 || above > 30.0) {
        return surface;
    }
    let reached = textureSampleLevel(wet_tex, wet_samp, (p.xy - part.xy) * part.zw, group, 0.0);
    if (above > reached.y + 2.0) {
        return surface;
    }
    // It runs down in tongues on a wall and lies in patches on a deck.
    let upright = 1.0 - abs(n.z);
    let tongues = soft_noise(p * vec3<f32>(2.2, 2.2, mix(2.2, 0.35, upright)), 11u) * 0.65 +
                  soft_noise(p * vec3<f32>(7.0, 7.0, mix(7.0, 0.8, upright)), 12u) * 0.35 - 0.5;
    let film = 1.0 - smoothstep(reached.x - 0.7, reached.x + 0.1, above + tongues * 1.6);
    let damp = 1.0 - smoothstep(reached.y - 1.2, reached.y + 0.2, above + tongues * 1.8);
    // Under water there is no such surface: that is the water's own to draw.
    let out_of_water = smoothstep(reached.z - 1.2, reached.z - 0.1, above) * frame.wet_look.x;
    let dark = (1.0 - 0.3 * damp * out_of_water) * (1.0 - 0.3 * film * out_of_water);
    var rough = mix(surface.w, min(surface.w, 0.3), 0.5 * damp * out_of_water);
    rough = mix(rough, 0.08, film * out_of_water);
    return vec4<f32>(surface.rgb * dark, rough);
}
)WGSL";

// The mode's shader text, still with the {{...}} tokens the renderer fills in.
inline std::string presentation_shader() {
    std::string text = kShaderWGSL;
    for (const ShaderEdit &e : kPresentationEdits) {
        const std::string find = e.find;
        const size_t at = text.find(find);
        if (at == std::string::npos || text.find(find, at + 1) != std::string::npos)
            throw std::logic_error("adacpp.render: the presentation shader does not fit the normal one at: " + find);
        text.replace(at, find.size(), e.replace);
    }
    return text + kPresentationWGSL;
}

} // namespace adacpp::render
