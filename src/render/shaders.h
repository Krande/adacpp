// WGSL for the renderer, embedded so neither host needs a shader toolchain or loose files.
#pragma once

namespace adacpp::render {

// Layout contract with renderer.cpp:
//   Frame     uniform, 832 bytes (with the section planes, the effects' time and flags, the environment
//             rotation and 16 point lights)
//   Instance  storage, 144 bytes each (model, colour, flags, segment base, morph influence, visible base,
//             material: metalness, roughness, specular on/off; world-space bounding sphere; emissive + ramp)
//   segstate  2 x u32 per segment: RGBA8 colour override (alpha 0 = none), flags (1 hidden, 2 matte override,
//             bits 8..15 the segment's emissive ramp slot)
//   ramps     emissive ramps, 48 bytes each, slot 0 none
//   group 2   the environment: sampler, prefiltered radiance, irradiance, BRDF table
//   visible   visible clusters as (instance, cluster) pairs, one region per instance starting at
//             Instance.vis_base; a draw starts at vertex vis_base x CLUSTER_VERTS, so vs_tri finds its
//             slot from the vertex index alone (indirect draws cannot rely on firstInstance)
//   vtx       6 x f32 per vertex: position, normal (zero normal = derive a flat one; lines: x = distance
//             along the line, for dashes)
//   colors    packed RGBA8 per vertex: linear, or sRGB-encoded with FLAG_COLORS_SRGB
//   morph     3 x f32 per vertex
//   prim      triangles: cluster records (4 x u32: vertex offset, triangle offset, triangle count,
//             segment) followed by the cluster vertex lists and the packed local triangles (3 x u8 in
//             one u32, followed by that triangle's index in the original index list and its segment:
//             3 x u32 per triangle); lines/points: the index list followed by the segment of every index entry
//             (at Instance.material.w, bit-cast), so hidden segments drop out without extra draws, then the
//             plane the geometry lies in (4 x f32 bits: normal, 1; zeros when it is not flat), for underlay()
inline constexpr const char *kShaderWGSL =
    R"WGSL(
struct Frame {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    light_dir: vec4<f32>, // w: feature edges whose faces are under this many pixels wide are left out (0: none)
    params: vec4<f32>, // ambient, headlight, target width, target height (pixels)
    // x: section plane count, y: the plane being capped + 1 (cap passes, else 0), z: the least size of a
    // point in pixels (the pick pass, else 0), w: 1 when the depth target is 24-bit fixed point (else float)
    clip_info: vec4<u32>,
    clip: array<vec4<f32>, 6>, // section planes (normal, constant): cut where dot(n, p) + constant < 0
    cap_color: vec4<f32>, // section caps: linear rgb for every cap; a = 0: each instance's base colour
    // Effects (effects.h). x: the renderer's time (s), y: environment intensity, z: the environment's last
    // prefiltered mip (roughness 1)
    fx: vec4<f32>,
    fx_info: vec4<u32>, // x: point lights, y: FX_* flags, z: 1 when any emissive ramp is in use
    env_rot: array<vec4<f32>, 3>, // rows: world -> environment frame (+y up)
    lights: array<Light, 16>,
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
    // pass, which draws nothing below the height z; w unused.
    appearance2: vec4<f32>,
};

// The SteelMaterial table (effects.h, Renderer::set_steel_materials -- group 0 binding 5, read in
// shade_vertex_at only): colour_unpainted.rgb = linear paint colour, .w = 1.0 for bare/mill-scale steel
// (realistic_surface's own "no coating" rust treatment, replacing its colour-based guess for any segment
// that names a material); rough_peel_weather_rust.x = roughness, .y = orange-peel multiplier (see
// `appearance2.x` above), .z = weathering_strength multiplier, .w = the rust-coloured blend's own multiplier.
struct SteelMaterial {
    color_unpainted: vec4<f32>,
    rough_peel_weather_rust: vec4<f32>,
};

struct Light {
    pos_range: vec4<f32>,   // position, range (0 = no cutoff)
    color_decay: vec4<f32>, // linear colour x intensity (flicker applied), decay exponent
};

// An emissive ramp (EmissiveRampDesc): colour, intensity at either end; start, duration, curve.
struct Ramp {
    hot: vec4<f32>,
    cool: vec4<f32>,
    timing: vec4<f32>,
};

// The pipelines made with FX false (Renderer::Impl::effects_in_use) leave the effects' lighting out altogether, so a
// scene without them runs the shader it always did.
override FX: bool = true;
// The scene targets are multisampled (4 samples a pixel); false: one sample, at the pixel's centre.
override MSAA: bool = true;

const FX_LINEAR: u32 = 1u; // write linear light (the HDR target), else sRGB-encoded values
const FX_IBL: u32 = 2u;    // image-based lighting from group 2

struct Instance {
    model: mat4x4<f32>,
    color: vec4<f32>,
    flags: u32,
    seg_base: u32,
    morph: f32,
    vis_base: u32,
    material: vec4<f32>, // metalness, roughness, specular (0 = Lambert), lines/points: segment-id offset (u32 bits)
                         // lines/points: x = width / diameter in pixels; dashed lines: y = dash, z = gap
    bounds: vec4<f32>,   // world-space bounding sphere: centre, radius
    emissive: vec4<f32>, // linear rgb x strength; w: emissive ramp slot (u32 bits, 0 = none)
};

const FLAG_VERTEX_COLORS: u32 = 1u;
const FLAG_UNLIT: u32 = 2u;
const FLAG_TRANSPARENT: u32 = 8u;
const FLAG_MORPH_RELATIVE: u32 = 32u;
const FLAG_HAS_MORPH: u32 = 64u;
const FLAG_POINTS: u32 = 1024u; // internal: a points instance (vs_wide draws squares, not segments)
const FLAG_CLIPPED: u32 = 2048u;
const FLAG_DEPTH_OFFSET: u32 = 4096u; // overlays (faces, lines, points): see in_front()
const FLAG_DASHED: u32 = 8192u; // internal: dashed lines
const SEGMENT_MATTE: u32 = 2u; // segment state flag: the colour override is a matte surface
const SEGMENT_OPEN: u32 = 4u;  // segment state flag, set by the renderer: not a closed surface, so never capped
const SEGMENT_FINISH: u32 = 8u; // segment state flag: Renderer::set_segment_finish gave it its own roughness
// Segment state flag: Renderer::set_segment_material gave it a SteelMaterial table slot (bits 16..23 of the
// same word) -- its colour, roughness, orange peel and weathering/rust bias come from `materials[slot]`,
// over any colour override and SEGMENT_FINISH above (see shade_vertex_at).
const SEGMENT_MATERIAL: u32 = 16u;
const FLAG_UNDERLAY: u32 = 32768u; // lines under the model (a ground grid): drawn first and pushed back
const FLAG_CAPPED: u32 = 65536u; // its cut is capped; the renderer picks the instances, the shaders do not read it
const FLAG_ON_TOP: u32 = 131072u; // drawn last with no depth test; the renderer picks the pipeline, as above
const FLAG_CAP: u32 = 1073741824u; // internal, set by vs_cap: a fragment of the cap on plane clip_info.y - 1
// The vertex colours are sRGB-encoded: VOut.color carries them as they are, blended across the primitive in
// sRGB, and fs_main decodes them and multiplies by VOut.tint (the instance's colour). Cleared per vertex where
// a segment's colour override replaces them.
const FLAG_COLORS_SRGB: u32 = 1048576u;

// An underlay line (a ground grid) a hair farther away than a face lying in its plane, so the face wins even
// where the two rasterise to different depths; and no farther, so whatever stands above the plane is still
// behind it seen from below. Depth is reversed (near 1, far 0): farther is smaller. As polygonOffset(1, 1)
// does for a face (WebGPU's depth bias applies to triangles only):
//   - the plane's depth slope over one pixel (UNDERLAY_SLOPE): a line's depth at a sample is its depth where
//     the sample projects onto it, up to half a pixel across the line from where the face has it, so seen
//     at an angle the two part by a share of the slope. The plane is the geometry's own (flat_plane() in
//     renderer.cpp, after the segment ids in `prim`); its depth is affine on screen, so the slope is the same
//     at every point and taken here from three points on the plane.
//   - a share of the depth itself (UNDERLAY_PUSH), i.e. of the distance (perspective depth goes as
//     near / distance; orthographic depth is linear, but a float's spacing is still relative to its value):
//     about eight times a float depth's rounding (1.2e-7 of it); square on, the only term. A
//     24-bit target (the section caps' fallback, clip_info.w = 1) cannot resolve less than its step: never
//     less than two of those.
// A fixed step in depth (as before) pushed the line back by about step x distance^2 / near: from an overview,
// by as much as the model's size, and the grid showed behind a model seen from below it.
const UNDERLAY_PUSH: f32 = 1e-6;
const UNDERLAY_SLOPE: f32 = 1.0;
fn underlay(inst: Instance, c: vec4<f32>, world: vec3<f32>) -> vec4<f32> {
    if ((inst.flags & FLAG_UNDERLAY) == 0u) {
        return c;
    }
    var push = max(UNDERLAY_PUSH * c.z, select(0.0, 1.2e-7 * c.w, frame.clip_info.w != 0u));
    let at = bitcast<u32>(inst.material.w) * 2u;
    if (bitcast<f32>(prim[at + 3u]) > 0.5 && c.w > 0.0) {
        let n_model = vec3<f32>(bitcast<f32>(prim[at]), bitcast<f32>(prim[at + 1u]), bitcast<f32>(prim[at + 2u]));
        let n = normalize((inst.model * vec4<f32>(n_model, 0.0)).xyz);
        let t1 = normalize(cross(n, select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.x) > 0.7)));
        let t2 = cross(n, t1);
        let s = max(length(frame.cam_pos.xyz - world), 1e-20) * 1e-3;
        let q0 = frame.view_proj * vec4<f32>(world, 1.0);
        let q1 = frame.view_proj * vec4<f32>(world + s * t1, 1.0);
        let q2 = frame.view_proj * vec4<f32>(world + s * t2, 1.0);
        if (q0.w > 0.0 && q1.w > 0.0 && q2.w > 0.0) {
            let a = q1.xyz / q1.w - q0.xyz / q0.w;
            let b = q2.xyz / q2.w - q0.xyz / q0.w;
            let det = a.x * b.y - b.x * a.y;
            if (abs(det) > 1e-30) {
                // d(depth) / d(ndc x, ndc y) on the plane, then per pixel.
                let gx = (a.z * b.y - b.z * a.y) / det;
                let gy = (a.x * b.z - b.x * a.z) / det;
                let slope = max(abs(gx) * 2.0 / frame.params.z, abs(gy) * 2.0 / frame.params.w);
                push = push + UNDERLAY_SLOPE * slope * c.w;
            }
        }
    }
    return vec4<f32>(c.xy, max(c.z - push, 0.0), c.w);
}
const CLUSTER_VERTS: u32 = {{CLUSTER_VERTS}}u; // Renderer::kClusterMaxTriangles x 3, filled in at load

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> instances: array<Instance>;
@group(0) @binding(2) var<storage, read> segstate: array<u32>;
@group(0) @binding(3) var<storage, read> visible: array<u32>;
@group(0) @binding(4) var<storage, read> ramps: array<Ramp>; // slot 0 is no ramp
@group(0) @binding(5) var<uniform> materials: array<SteelMaterial, {{MATERIAL_SLOTS}}>; // Renderer::set_steel_materials

@group(1) @binding(0) var<storage, read> vtx: array<f32>;
@group(1) @binding(1) var<storage, read> colors: array<u32>;
@group(1) @binding(2) var<storage, read> morph: array<f32>;
@group(1) @binding(3) var<storage, read> prim: array<u32>;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) @interpolate(flat) flags: u32,
    @location(4) @interpolate(flat) material: vec4<f32>,
    @location(5) dist: f32, // lines: distance along the line
    @location(6) @interpolate(flat) tint: vec4<f32>, // FLAG_COLORS_SRGB: the instance's colour
    @location(7) @interpolate(flat) emissive: vec3<f32>, // linear light added after the lighting
    // The instance's own (stable, already-computed) world-space bounding-sphere centre: realistic mode's
    // per-instance jitter seed (frame.appearance.y), so a run of identical parts does not jitter identically.
    @location(8) @interpolate(flat) seed: vec3<f32>,
    // A segment's own SteelMaterial (SEGMENT_MATERIAL), resolved once per vertex so fs_main never has to
    // read the `materials` storage buffer itself: x = orange-peel multiplier, y = weathering_strength
    // multiplier, z = rust-blend multiplier, w = unpainted override (-1 = none, use realistic_surface's own
    // colour-based guess; 0/1 = forced not-unpainted / unpainted). Defaults (1, 1, 1, -1) with no material.
    @location(9) @interpolate(flat) steel: vec4<f32>,
};

struct PickVOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) @interpolate(flat) flags: u32,
    @location(2) @interpolate(flat) pick: vec4<u32>, // instance + 1, primitive, segment, topology (0 or 2)
};

// An emissive ramp's colour x intensity now (fx::ramp_value in effects.cpp).
fn ramp_at(slot: u32) -> vec3<f32> {
    let r = ramps[slot];
    var w = 0.0;
    if (r.timing.y > 0.0) {
        let s = clamp((frame.fx.x - r.timing.x) / r.timing.y, 0.0, 1.0);
        if (s > 0.0) {
            w = pow(s, max(r.timing.z, 1e-3));
        }
    }
    return mix(r.hot.rgb, r.cool.rgb, w) * mix(r.hot.w, r.cool.w, w);
}

)WGSL"
    // (One raw string is limited to 16 KiB by some compilers: the rest of it follows.)
    R"WGSL(
// Vertex `vi` in the world, morphed.
fn vertex_world(inst: Instance, vi: u32) -> vec4<f32> {
    var p = vec3<f32>(vtx[vi * 6u], vtx[vi * 6u + 1u], vtx[vi * 6u + 2u]);
    if ((inst.flags & FLAG_HAS_MORPH) != 0u) {
        let m = vec3<f32>(morph[vi * 3u], morph[vi * 3u + 1u], morph[vi * 3u + 2u]);
        if ((inst.flags & FLAG_MORPH_RELATIVE) != 0u) {
            p = p + inst.morph * m;
        } else {
            p = mix(p, m, inst.morph);
        }
    }
    return inst.model * vec4<f32>(p, 1.0);
}

fn shade_vertex_at(inst: Instance, vi: u32, seg: i32, wp: vec4<f32>, clip_pos: vec4<f32>) -> VOut {
    let n = vec3<f32>(vtx[vi * 6u + 3u], vtx[vi * 6u + 4u], vtx[vi * 6u + 5u]);
    var c = inst.color;
    var flags = inst.flags;
    if ((flags & FLAG_VERTEX_COLORS) != 0u) {
        let vc = unpack4x8unorm(colors[vi]).rgb;
        if ((flags & FLAG_COLORS_SRGB) != 0u) {
            c = vec4<f32>(vc, c.a); // decoded per pixel, see fs_main
        } else {
            c = vec4<f32>(c.rgb * vc, c.a);
        }
    }
    var material = inst.material;
    var steel = vec4<f32>(1.0, 1.0, 1.0, -1.0); // no SteelMaterial: realistic_surface's own heuristic applies
    if (seg >= 0) {
        let ov = unpack4x8unorm(segstate[(inst.seg_base + u32(seg)) * 2u]);
        if (ov.a > 0.0) {
            c = vec4<f32>(ov.rgb, c.a);
            flags = flags & ~FLAG_COLORS_SRGB;
            // A matte override (the selection highlight) is lit as its own material, not the instance's.
            if ((segstate[(inst.seg_base + u32(seg)) * 2u + 1u] & SEGMENT_MATTE) != 0u) {
                material = vec4<f32>(0.0, 1.0, 1.0, material.w);
            }
        }
        let finish_flags = segstate[(inst.seg_base + u32(seg)) * 2u + 1u];
        // A segment's own paint finish (Renderer::set_segment_finish): its own roughness, bits 24..31,
        // over the structure's own metalness -- independent of any colour override above.
        if ((finish_flags & SEGMENT_FINISH) != 0u) {
            let rough = f32((finish_flags >> 24u) & 0xffu) / 255.0;
            material = vec4<f32>(material.x, rough, material.z, material.w);
        }
        // A segment's own SteelMaterial (Renderer::set_segment_material), bits 16..23: its own colour and
        // roughness win over the vertex/segment colour and SEGMENT_FINISH above -- a material index is a
        // complete look, not one more layer on top of them.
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
    var out: VOut;
    if (FX) {
        out.emissive = inst.emissive.rgb;
    }
    if (FX && frame.fx_info.z != 0u) {
        var slot = bitcast<u32>(inst.emissive.w);
        if (seg >= 0) {
            // A segment's own ramp (Renderer::set_segment_emissive), in bits 8..15 of its flags.
            let own = (segstate[(inst.seg_base + u32(seg)) * 2u + 1u] >> 8u) & 0xffu;
            if (own != 0u) {
                slot = own;
            }
        }
        if (slot != 0u) {
            out.emissive = ramp_at(slot);
        }
    }
    out.pos = clip_pos;
    out.world = wp.xyz;
    out.normal = (inst.model * vec4<f32>(n, 0.0)).xyz;
    out.color = c;
    out.flags = flags;
    out.tint = inst.color;
    out.material = material;
    out.dist = vtx[vi * 6u + 3u];
    out.seed = inst.bounds.xyz;
    out.steel = steel;
    return out;
}

fn shade_vertex(inst: Instance, vi: u32, seg: i32) -> VOut {
    let wp = vertex_world(inst, vi);
    return shade_vertex_at(inst, vi, seg, wp, frame.view_proj * wp);
}

// Where vertex `vid` of a vs_tri draw is: x the instance, y its triangle's record in `prim` (packed corners,
// original index, segment), z its cluster's vertex list in `prim`, w which corner; x = NONE when it draws
// nothing: an unused slot of a partial cluster, or a triangle of a hidden object sharing the cluster.
const NONE: u32 = 0xffffffffu;
fn tri_at(vid: u32) -> vec4<u32> {
    let slot = vid / CLUSTER_VERTS;
    let ii = visible[slot * 2u];
    let local = vid % CLUSTER_VERTS;
    let tri = local / 3u;
    let cl = visible[slot * 2u + 1u] * 4u;
    if (tri >= prim[cl + 2u]) {
        return vec4<u32>(NONE);
    }
    let t = prim[cl + 1u] + tri * 3u;
    // Hidden; or, in a cap pass, an open surface: it has no inside to count.
    let skip = select(1u, 1u | SEGMENT_OPEN, frame.clip_info.y != 0u);
    if ((segstate[(instances[ii].seg_base + prim[t + 2u]) * 2u + 1u] & skip) != 0u) {
        return vec4<u32>(NONE);
    }
    return vec4<u32>(ii, t, prim[cl], local % 3u);
}

// The vertex at `corner` (0, 1, 2) of the triangle tri_at() found.
fn tri_corner(at: vec4<u32>, corner: u32) -> u32 {
    return prim[at.z + ((prim[at.y] >> (corner * 8u)) & 0xffu)];
}

@vertex
fn vs_tri(@builtin(vertex_index) vid: u32) -> VOut {
    let at = tri_at(vid);
    if (at.x == NONE) {
        var dead: VOut;
        dead.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0); // all three corners equal: zero-area, outside the clip volume
        return dead;
    }
    let inst = instances[at.x];
    var out = shade_vertex(inst, tri_corner(at, at.w), i32(prim[at.y + 2u]));
    // An overlay's faces come towards the camera as its lines do: the same few pixels' worth of the world at
    // each corner, where the pipeline's depth bias alone is a share of each triangle's own depth and slope and
    // so differs from one triangle to the next. An overlay box on a plate a little thicker than the bias then
    // lost to it triangle by triangle, cut into wedges that moved with the camera. A modelled gap wider than the
    // pixels (a plate a few centimetres outside the box, seen close up) is the instance's depth_reach.
    if ((inst.flags & FLAG_DEPTH_OFFSET) != 0u && out.pos.w > 0.0) {
        let reach = max(inst.material.w, 0.0); // triangles: InstanceDesc::depth_reach
        out.pos = vec4<f32>(out.pos.xy, min(depth_towards_by(out.pos, 2.0, reach), 1.0) * out.pos.w, out.pos.w);
    }
    return out;
}

// Shadows (effects.h AppearanceDesc::shadows, renderer.cpp's Shadows): one cascade's depth-only cast pass,
// bound exactly as vs_tri is (group 0's `frame.view_proj` is the cascade's own light-space matrix for this
// draw, `visible` this pass's own compacted casters -- see Renderer::Impl::encode_shadow_pass) but with no
// colour output at all: position only, the same tri_at()/vertex_world() every other triangle pipeline uses,
// so a caster's geometry is exactly what vs_tri would draw, never a simplified stand-in.
@vertex
fn vs_shadow(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let at = tri_at(vid);
    if (at.x == NONE) {
        return vec4<f32>(2.0, 2.0, 2.0, 1.0); // outside the clip volume: degenerate, drawn nowhere
    }
    let inst = instances[at.x];
    let wp = vertex_world(inst, tri_corner(at, at.w));
    return frame.view_proj * wp;
}

@vertex
fn vs_tri_pick(@builtin(vertex_index) vid: u32) -> PickVOut {
    var out: PickVOut;
    let at = tri_at(vid);
    if (at.x == NONE) {
        out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }
    let inst = instances[at.x];
    let wp = vertex_world(inst, tri_corner(at, at.w));
    out.pos = frame.view_proj * wp;
    out.world = wp.xyz;
    out.flags = inst.flags;
    out.pick = vec4<u32>(at.x + 1u, prim[at.y + 1u], prim[at.y + 2u], 0u);
    return out;
}

// The pick's second pass (Renderer::pick): vs_tri's triangles, each fragment knowing its triangle's corners.
struct COut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) @interpolate(flat) flags: u32,
    @location(2) @interpolate(flat) a: vec3<f32>,
    @location(3) @interpolate(flat) b: vec3<f32>,
    @location(4) @interpolate(flat) c: vec3<f32>,
};

@vertex
fn vs_tri_corners(@builtin(vertex_index) vid: u32) -> COut {
    var out: COut;
    let at = tri_at(vid);
    if (at.x == NONE) {
        out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }
    let inst = instances[at.x];
    let wp = vertex_world(inst, tri_corner(at, at.w));
    out.pos = frame.view_proj * wp;
    out.world = wp.xyz;
    out.flags = inst.flags;
    out.a = vertex_world(inst, tri_corner(at, 0u)).xyz;
    out.b = vertex_world(inst, tri_corner(at, 1u)).xyz;
    out.c = vertex_world(inst, tri_corner(at, 2u)).xyz;
    return out;
}
)WGSL"
    // (One raw string is limited to 16 KiB by some compilers: the rest of it follows.)
    R"WGSL(

// Where vertex `vid` of a culled line draw is (vs_list_culled, vs_wide_culled, vs_edge_culled; `per` vertices a
// segment): x the instance, y the segment, z which of the segment's vertices; x = NONE past the last segment
// of the instance's last chunk. The draw's vertices are the chunks the culling found visible, LINE_CHUNK
// segments each (kLineChunk in renderer.cpp), listed in `visible` as the triangle clusters are.
const LINE_CHUNK: u32 = 64u;
fn line_at(vid: u32, per: u32) -> vec3<u32> {
    let chunk_verts = LINE_CHUNK * per;
    let slot = vid / chunk_verts;
    let ii = visible[slot * 2u];
    let local = vid % chunk_verts;
    let item = visible[slot * 2u + 1u] * LINE_CHUNK + local / per;
    if (item * 2u >= bitcast<u32>(instances[ii].material.w)) {
        return vec3<u32>(NONE);
    }
    return vec3<u32>(ii, item, local % per);
}

// Vertex `vid` of line / point instance `ii`'s index list.
fn list_vertex(ii: u32, vid: u32) -> VOut {
    let inst = instances[ii];
    let seg = prim[bitcast<u32>(inst.material.w) + vid];
    if ((segstate[(inst.seg_base + seg) * 2u + 1u] & 1u) != 0u) {
        var dead: VOut;
        dead.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0); // hidden segment: both ends collapse outside the clip volume
        return dead;
    }
    var out = shade_vertex(inst, prim[vid], i32(seg));
    out.pos = in_front(inst, underlay(inst, out.pos, out.world));
    return out;
}

@vertex
fn vs_list(@builtin(vertex_index) vid: u32, @builtin(instance_index) ii: u32) -> VOut {
    return list_vertex(ii, vid);
}

@vertex
fn vs_list_culled(@builtin(vertex_index) vid: u32) -> VOut {
    let at = line_at(vid, 2u);
    if (at.x == NONE) {
        var dead: VOut;
        dead.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return dead;
    }
    return list_vertex(at.x, at.y * 2u + at.z);
}

// Lines wider than a pixel and points larger than one: WebGPU rasterises only 1-pixel lines and points,
// so each segment / point is a screen-space quad of 6 vertices (material.x pixels across), as three.js'
// LineSegments2 does; points are squares, like three.js' untextured PointsMaterial. A segment crossing
// the near plane is clipped there first.
// Corner `corner` (0..5) of the quad of segment / point `item` of instance `ii`.
fn wide_vertex(ii: u32, item: u32, corner: u32) -> VOut {
    let inst = instances[ii];
    let along = select(0.0, 1.0, corner == 1u || corner == 2u || corner == 4u); // which end
    let side = select(-1.0, 1.0, corner == 2u || corner == 4u || corner == 5u);
    let points = (inst.flags & FLAG_POINTS) != 0u;
    let ia = select(item * 2u, item, points);
    let seg = prim[bitcast<u32>(inst.material.w) + ia];
    var dead: VOut;
    dead.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    if ((segstate[(inst.seg_base + seg) * 2u + 1u] & 1u) != 0u) {
        return dead;
    }
    let half_px = 0.5 * max(inst.material.x, max(1.0, f32(frame.clip_info.z)));
    let viewport = frame.params.zw;
    if (points) {
        var out = shade_vertex(inst, prim[ia], i32(seg));
        var c = out.pos;
        if (c.w - c.z < 0.0) {
            return dead;
        }
        let offset = vec2<f32>(along * 2.0 - 1.0, side) * half_px;
        c = vec4<f32>(c.xy + offset * 2.0 / viewport * c.w, c.z, c.w);
        out.pos = in_front(inst, underlay(inst, c, out.world));
        return out;
    }
    let ib = item * 2u + 1u;
    let via = prim[ia];
    let vib = prim[ib];
    let wa = vertex_world(inst, via);
    let wb = vertex_world(inst, vib);
    var ca = frame.view_proj * wa;
    var cb = frame.view_proj * wb;
    // In front of the near plane: w - z >= 0 (reversed depth, the near plane at z = w).
    let na = ca.w - ca.z;
    let nb = cb.w - cb.z;
    if (na < 0.0 && nb < 0.0) {
        return dead;
    }
    if (na < 0.0) {
        ca = mix(ca, cb, na / (na - nb));
    } else if (nb < 0.0) {
        cb = mix(cb, ca, nb / (nb - na));
    }
    var dir = (cb.xy / cb.w - ca.xy / ca.w) * viewport;
    if (dot(dir, dir) < 1e-12) {
        dir = vec2<f32>(1.0, 0.0);
    }
    dir = normalize(dir);
    let offset = vec2<f32>(-dir.y, dir.x) * side * half_px;
    let use_b = along > 0.5;
    var c = select(ca, cb, use_b);
    let wp = select(wa, wb, use_b);
    let vi = select(via, vib, use_b);
    // Pixels -> clip space at this vertex's depth.
    c = vec4<f32>(c.xy + offset * 2.0 / viewport * c.w, c.z, c.w);
    var out = shade_vertex_at(inst, vi, i32(seg), wp, c);
    out.pos = in_front(inst, underlay(inst, c, out.world));
    return out;
}

@vertex
fn vs_wide(@builtin(vertex_index) vid: u32, @builtin(instance_index) ii: u32) -> VOut {
    return wide_vertex(ii, vid / 6u, vid % 6u);
}

@vertex
fn vs_wide_culled(@builtin(vertex_index) vid: u32) -> VOut {
    let at = line_at(vid, 6u);
    if (at.x == NONE) {
        var dead: VOut;
        dead.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return dead;
    }
    return wide_vertex(at.x, at.y, at.z);
}
)WGSL"
    R"WGSL(
// The depth (ndc) of clip-space point `c` moved `px` pixels' worth of world towards the camera: a pixel covers
// 2 w / (P11 * height) of the world there, P11 being the length of the view-projection's y row.
fn depth_towards(c: vec4<f32>, px: f32) -> f32 {
    return depth_towards_by(c, px, 0.0);
}

// As depth_towards, by at least `reach` of the world (InstanceDesc::depth_reach) where that is more than `px` pixels.
fn depth_towards_by(c: vec4<f32>, px: f32, reach: f32) -> f32 {
    let vp = frame.view_proj;
    var f = vec3<f32>(vp[0].w, vp[1].w, vp[2].w); // the view direction, a unit vector; 0 when orthographic
    if (dot(f, f) < 1e-12) {
        f = normalize(frame.light_dir.xyz);
    }
    let p11 = max(length(vec3<f32>(vp[0].y, vp[1].y, vp[2].y)), 1e-20);
    let q = c - vp * vec4<f32>(f * max(px * 2.0 * c.w / (p11 * frame.params.w), reach), 0.0);
    return q.z / q.w;
}

// A FLAG_DEPTH_OFFSET line or point lies on a face it should win over (an overlay), but knows nothing of it: it
// comes a little towards the camera. Enough for a face up to about 75 degrees from square on; unlike a share of
// the face's slope it stays a few pixels' worth of the world, so it does not come through what is well in front.
fn in_front(inst: Instance, c: vec4<f32>) -> vec4<f32> {
    if ((inst.flags & FLAG_DEPTH_OFFSET) == 0u || c.w <= 0.0) {
        return c;
    }
    return vec4<f32>(c.xy, min(depth_towards(c, 2.0), 1.0) * c.w, c.w);
}

// A feature edge (GeometryDesc::edge_faces) at the depth of the faces it belongs to, so it draws cleanly on them
// with the faces left where they are. Pushing the faces back instead has to be by their depth slope over a pixel,
// and seen at a low angle that is more than a plate is thick: what lies right under the plate came through it.
//
// The line is two strips, one to each side of the edge on screen. Across a strip the depth follows the edge's own
// face on that side, the nearer if both are there, as far as that face goes. Those are points of the model's own
// surface, so whatever hides the surface hides the edge. Where no face is on one side (a silhouette) there is no
// telling what the line would lie on there (the plate a web stands on, or the one on top of it), so that strip is
// left out and the other is drawn twice as wide instead.
//
// EDGE_SLOPE: a share of a pixel's depth slope, for the rasteriser snapping corners to 1/256 pixel, up to
// EDGE_SLOPE_MAX pixels' worth of the world (a face seen almost edge-on has no end of slope);
// EDGE_PULL: a few float roundings of the depth.
const EDGE_SLOPE: f32 = 0.012;
const EDGE_SLOPE_MAX: f32 = 0.08;
const EDGE_PULL: f32 = 2e-6;
// How far a strip's outer corners may lean along the edge, in strip widths: faces skewed on screen up to 76 degrees.
const EDGE_LEAN: f32 = 4.0;

// d(ndc) along world direction `d` at clip-space point `c`.
fn ndc_along(d: vec3<f32>, c: vec4<f32>) -> vec3<f32> {
    let q = frame.view_proj * vec4<f32>(d, 0.0);
    return (q.xyz - c.xyz / c.w * q.w) / c.w;
}

struct EdgeFace {
    ok: bool,       // the face is there and not seen edge-on
    st: vec2<f32>,  // the strip's outer side, in the face's plane: along the edge, and into the face (world lengths)
    a: vec3<f32>,   // ndc_along the edge
    bz: f32,        // d(depth) into the face
    extent: f32,    // how far the face goes
    slope: f32,     // its depth slope over a pixel
};

// `a`: ndc_along the edge. `offset`: from the edge to the strip's outer side, in ndc.
fn edge_face(d: vec3<f32>, a: vec3<f32>, offset: vec2<f32>, c: vec4<f32>) -> EdgeFace {
    var f: EdgeFace;
    f.extent = length(d);
    if (f.extent < 1e-12) {
        return f;
    }
    let b = ndc_along(d / f.extent, c);
    let det = a.x * b.y - b.x * a.y;
    if (abs(det) <= 1e-3 * length(a.xy) * length(b.xy)) {
        return f;
    }
    f.ok = true;
    f.st = vec2<f32>(offset.x * b.y - b.x * offset.y, a.x * offset.y - offset.x * a.y) / det;
    f.a = a;
    f.bz = b.z;
    let grad = vec2<f32>(a.z * b.y - b.z * a.y, a.x * b.z - b.x * a.z) / det;
    f.slope = abs(grad.x) * 2.0 / frame.params.z + abs(grad.y) * 2.0 / frame.params.w;
    return f;
}

// Where the strip's outer corner goes, `k` strips' width out: how far along the edge on screen (ndc xy), and the
// depth there from the edge's (z). Straight out from the edge's end is past the end of the face if the face leans
// the other way on screen, and that may be through the plate on top of it: so the corner leans with the face, by
// up to `lean` pixels, and takes the depth of the point of the face that is as far in as that; or, where the
// face's plane goes on away from the camera past the end of the face, the plane's, which is the farther.
fn edge_corner(f: EdgeFace, k: f32, lean: f32) -> vec3<f32> {
    let st = f.st * k;
    let leans = abs(st.x) * length(f.a.xy * 0.5 * frame.params.zw);
    let share = 1.0 / max(1.0, max(abs(st.y) / max(f.extent, 1e-20), leans / lean));
    let plane = st.x * (1.0 - share) * f.a.z + st.y * f.bz;
    return vec3<f32>(-st.x * share * f.a.xy, min(st.y * share * f.bz, plane));
}

)WGSL"
    R"WGSL(
// Whether edge `item` is left out as too small to show: neither of its faces (`d0`, `d1`: into them, as far as
// they go, in world space) is frame.light_dir.w pixels wide at `c`, the nearer end of the edge. Such an edge
// outlines nothing a pixel can hold, and many of them together (a grating, a ladder far away) paint the surface
// over in the line colour. Up to twice that width an edge stays or goes by its own number, so edges come in a
// few at a time as the camera closes in, the same ones every frame. The width is the face's size at that depth,
// whichever way it is turned -- what the culling's edge_small bounds for a whole chunk. Not its width as drawn:
// a face seen edge-on is drawn no wider than a line however large it is, and its edges -- the outline of a column
// seen along its side -- would go, and come back, as the camera turns.
//
// Rather than there or not, an edge FADES: gone under that width, drawn whole from EDGE_FADE_SPAN + 1 times it, and
// in between see-through in proportion. Zooming out, the edges of small parts thin away first and those of large
// ones stay, with nothing popping in or out. Returns the edge's opacity, 0: not drawn.
const EDGE_FADE_SPAN: f32 = 2.0;
fn edge_fade(d0: vec3<f32>, d1: vec3<f32>, c: vec4<f32>) -> f32 {
    let least = frame.light_dir.w;
    let l0 = length(d0);
    let l1 = length(d1);
    if (least <= 0.0 || c.w <= 1e-6 || max(l0, l1) < 1e-12) {
        return 1.0;
    }
    let vp = frame.view_proj;
    let hv = 0.5 * frame.params.zw;
    let focal = length(vec3<f32>(vp[0].x, vp[1].x, vp[2].x)) / c.w * hv.x;
    let px = max(l0, l1) * focal;
    return clamp((px - least) / (EDGE_FADE_SPAN * least), 0.0, 1.0);
}

// Vertex `k` (0..11: the two strips' six corners) of edge `item` of instance `ii`.
fn edge_vertex(ii: u32, item: u32, k: u32) -> VOut {
    let inst = instances[ii];
    let side = select(-1.0, 1.0, k >= 6u);
    let corner = k % 6u;
    let use_b = corner == 1u || corner == 2u || corner == 4u; // which end
    let outer = corner == 2u || corner == 4u || corner == 5u;
    var dead: VOut;
    dead.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    let seg = prim[bitcast<u32>(inst.material.w) + item * 2u];
    if ((segstate[(inst.seg_base + seg) * 2u + 1u] & 1u) != 0u) {
        return dead;
    }
    let via = prim[item * 2u];
    let vib = prim[item * 2u + 1u];
    let wa = vertex_world(inst, via);
    let wb = vertex_world(inst, vib);
    var ca = frame.view_proj * wa;
    var cb = frame.view_proj * wb;
    let na = ca.w - ca.z; // in front of the near plane: see vs_wide
    let nb = cb.w - cb.z;
    if (na < 0.0 && nb < 0.0) {
        return dead;
    }
    if (na < 0.0) {
        ca = mix(ca, cb, na / (na - nb));
    } else if (nb < 0.0) {
        cb = mix(cb, ca, nb / (nb - na));
    }
    let viewport = frame.params.zw;
    var dir = (cb.xy / cb.w - ca.xy / ca.w) * viewport;
    if (dot(dir, dir) < 1e-12) {
        dir = vec2<f32>(1.0, 0.0);
    }
    dir = normalize(dir);
    let half_px = 0.5 * max(inst.material.x, 1.0);
    let offset = vec2<f32>(-dir.y, dir.x) * side * half_px * 2.0 / viewport;
    let c = select(ca, cb, use_b);

    let along = wb.xyz - wa.xyz;
    let unit = along / max(length(along), 1e-20);
    // The faces' inward directions are in the normal slots of the edge's two ends.
    let d0 = (inst.model * vec4<f32>(vtx[via * 6u + 3u], vtx[via * 6u + 4u], vtx[via * 6u + 5u], 0.0)).xyz;
    let d1 = (inst.model * vec4<f32>(vtx[vib * 6u + 3u], vtx[vib * 6u + 4u], vtx[vib * 6u + 5u], 0.0)).xyz;
    let fade = edge_fade(d0, d1, select(ca, cb, cb.w < ca.w));
    if (fade <= 0.0) {
        return dead;
    }
    // Which face the strip follows, worked out at one place, the farther end, for all its corners: decided at each,
    // rounding can tell a face seen nearly edge-on differently at the two ends, and tears the strip apart.
    let far = select(ca, cb, cb.w > ca.w);
    let a_far = ndc_along(unit, far);
    let f0 = edge_face(d0, a_far, offset, far);
    let f1 = edge_face(d1, a_far, offset, far);
    let here0 = f0.ok && f0.st.y > 0.0;
    let here1 = f1.ok && f1.st.y > 0.0;
    let there = (f0.ok && f0.st.y <= 0.0) || (f1.ok && f1.st.y <= 0.0);
    if (!here0 && !here1 && there) {
        return dead;
    }
    var wide = 1.0;
    var at = vec3<f32>(0.0);
    var slope = 0.0;
    if (here0 || here1) {
        wide = select(2.0, 1.0, there);
        let lean = EDGE_LEAN * wide * half_px;
        let first = here0 && (!here1 || edge_corner(f0, wide, lean).z >= edge_corner(f1, wide, lean).z);
        let f = edge_face(select(d1, d0, first), ndc_along(unit, c), offset, c);
        if (f.ok && f.st.y > 0.0) {
            at = edge_corner(f, wide, lean);
            slope = f.slope;
        }
    }
    let z = c.z / c.w;
    let pull = min(EDGE_SLOPE * slope, depth_towards(c, EDGE_SLOPE_MAX) - z) +
               max(EDGE_PULL * z, select(0.0, 2.4e-7, frame.clip_info.w != 0u));
    let depth = clamp(z + pull + select(0.0, at.z, outer), 0.0, 1.0);
    let xy = c.xy + select(vec2<f32>(0.0), offset * wide + at.xy, outer) * c.w;
    var shaded = shade_vertex_at(inst, select(via, vib, use_b), i32(seg), select(wa, wb, use_b),
                              vec4<f32>(xy, depth * c.w, c.w));
    shaded.color.a = shaded.color.a * fade;
    return shaded;
}

@vertex
fn vs_edge(@builtin(vertex_index) vid: u32, @builtin(instance_index) ii: u32) -> VOut {
    return edge_vertex(ii, vid / 12u, vid % 12u);
}

// A feature edge far away, where its strips are too small to tell from a line: end `end` (0, 1) of edge `item`
// of instance `ii` as a plain line. It comes towards the camera by EDGE_FAR_SLOPE of its faces' depth slope over a pixel (the line's
// pixels are that far onto the faces), by no more than EDGE_FAR_MAX pixels' worth of the world: what a face seen
// almost edge-on would take is more than that, and such a line may lose some pixels to the face.
const EDGE_FAR_MAX: f32 = 0.75;
const EDGE_FAR_SLOPE: f32 = 0.5;
fn edge_far_vertex(ii: u32, item: u32, end: u32) -> VOut {
    let inst = instances[ii];
    var dead: VOut;
    dead.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    let seg = prim[bitcast<u32>(inst.material.w) + item * 2u];
    if ((segstate[(inst.seg_base + seg) * 2u + 1u] & 1u) != 0u) {
        return dead;
    }
    let via = prim[item * 2u];
    let vib = prim[item * 2u + 1u];
    let wa = vertex_world(inst, via);
    let wb = vertex_world(inst, vib);
    let vi = select(via, vib, end == 1u);
    let wp = select(wa, wb, end == 1u);
    let c = frame.view_proj * wp;
    if (c.w <= 1e-6 || c.z > c.w) {
        return shade_vertex_at(inst, vi, i32(seg), wp, c); // in front of the near plane: the rasteriser clips the line
    }
    let along = wb.xyz - wa.xyz;
    let a = ndc_along(along / max(length(along), 1e-20), c);
    let d0 = (inst.model * vec4<f32>(vtx[via * 6u + 3u], vtx[via * 6u + 4u], vtx[via * 6u + 5u], 0.0)).xyz;
    let d1 = (inst.model * vec4<f32>(vtx[vib * 6u + 3u], vtx[vib * 6u + 4u], vtx[vib * 6u + 5u], 0.0)).xyz;
    let ca = frame.view_proj * wa;
    let cb = frame.view_proj * wb;
    // The nearer end that is in front of the camera, the same for both ends of the line.
    let nearer = select(ca, cb, cb.w > 1e-6 && (cb.w < ca.w || ca.w <= 1e-6));
    let fade = edge_fade(d0, d1, nearer);
    if (fade <= 0.0) {
        return dead;
    }
    let f0 = edge_face(d0, a, vec2<f32>(0.0), c);
    let f1 = edge_face(d1, a, vec2<f32>(0.0), c);
    let slope = max(select(0.0, f0.slope, f0.ok), select(0.0, f1.slope, f1.ok));
    let z = c.z / c.w;
    let pull = min(EDGE_FAR_SLOPE * slope, depth_towards(c, EDGE_FAR_MAX) - z) +
               max(EDGE_PULL * z, select(0.0, 2.4e-7, frame.clip_info.w != 0u));
    var shaded = shade_vertex_at(inst, vi, i32(seg), wp, vec4<f32>(c.xy, clamp(z + pull, 0.0, 1.0) * c.w, c.w));
    shaded.color.a = shaded.color.a * fade;
    return shaded;
}

@vertex
fn vs_edge_far_culled(@builtin(vertex_index) vid: u32) -> VOut {
    let at = line_at(vid, 2u);
    if (at.x == NONE) {
        var dead: VOut;
        dead.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return dead;
    }
    return edge_far_vertex(at.x, at.y, at.z);
}

@vertex
fn vs_edge_culled(@builtin(vertex_index) vid: u32) -> VOut {
    let at = line_at(vid, 12u);
    if (at.x == NONE) {
        var dead: VOut;
        dead.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return dead;
    }
    return edge_vertex(at.x, at.y, at.z);
}

)WGSL"
    R"WGSL(
// A feature edge as a plain line, its depth worked out sample by sample in fs_edge from the planes of its faces.
// Two vertices an edge instead of vs_edge's twelve. e0: the line's (clipped) first end in ndc and its depth, and
// d(depth) per unit of dot(q, dir); e1: dir (ndc, end to end), the slope pull's cap; e2: per face, d(depth) per
// unit of cross(dir, q) and how far the face goes in those units, signed by its side (0: none / seen edge-on).
struct EdgeVOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) @interpolate(flat) flags: u32,
    @location(4) @interpolate(flat) material: vec4<f32>,
    @location(5) dist: f32,
    @location(6) @interpolate(flat) tint: vec4<f32>,
    @location(7) @interpolate(flat) emissive: vec3<f32>,
    @location(8) @interpolate(flat) e0: vec4<f32>,
    @location(9) @interpolate(flat) e1: vec4<f32>,
    @location(10) @interpolate(flat) e2: vec4<f32>,
};

fn edge_vout(e: EdgeVOut) -> VOut {
    var v: VOut;
    v.pos = e.pos;
    v.world = e.world;
    v.normal = e.normal;
    v.color = e.color;
    v.flags = e.flags;
    v.material = e.material;
    v.dist = e.dist;
    v.tint = e.tint;
    v.emissive = e.emissive;
    return v;
}

fn edge_line_vertex(ii: u32, item: u32, end: u32) -> EdgeVOut {
    var out: EdgeVOut;
    out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    let inst = instances[ii];
    let seg = prim[bitcast<u32>(inst.material.w) + item * 2u];
    if ((segstate[(inst.seg_base + seg) * 2u + 1u] & 1u) != 0u) {
        return out;
    }
    let via = prim[item * 2u];
    let vib = prim[item * 2u + 1u];
    let wa = vertex_world(inst, via);
    let wb = vertex_world(inst, vib);
    var ca = frame.view_proj * wa;
    var cb = frame.view_proj * wb;
    let na = ca.w - ca.z;
    let nb = cb.w - cb.z;
    if (na < 0.0 && nb < 0.0) {
        return out;
    }
    let d0 = (inst.model * vec4<f32>(vtx[via * 6u + 3u], vtx[via * 6u + 4u], vtx[via * 6u + 5u], 0.0)).xyz;
    let d1 = (inst.model * vec4<f32>(vtx[vib * 6u + 3u], vtx[vib * 6u + 4u], vtx[vib * 6u + 5u], 0.0)).xyz;
    let fade = edge_fade(d0, d1, select(ca, cb, cb.w < ca.w && nb >= 0.0));
    if (fade <= 0.0) {
        return out;
    }
    if (na < 0.0) {
        ca = mix(ca, cb, na / (na - nb));
    } else if (nb < 0.0) {
        cb = mix(cb, ca, nb / (nb - na));
    }
    let a = ca.xyz / ca.w;
    let b = cb.xyz / cb.w;
    let dir = b.xy - a.xy;
    let dd = max(dot(dir, dir), 1e-30);
    let k = select(0.0, (b.z - a.z) / dd, dd > 1e-20);
    var e2 = vec4<f32>(0.0);
    let dlen = sqrt(dd);
    for (var i = 0u; i < 2u; i = i + 1u) {
        let d = select(d1, d0, i == 0u);
        let ext = length(d);
        if (ext < 1e-12) {
            continue;
        }
        let bf = ndc_along(d / ext, ca);
        let cr = dir.x * bf.y - dir.y * bf.x;
        if (abs(cr) <= 1e-3 * dlen * length(bf.xy)) {
            continue; // seen edge-on
        }
        e2[i] = (bf.z - k * dot(bf.xy, dir)) / cr;
        e2[i + 2u] = cr * ext;
    }
    let c = select(ca, cb, end == 1u);
    var shaded = shade_vertex_at(inst, select(via, vib, end == 1u), i32(seg), select(wa, wb, end == 1u), c);
    shaded.color.a = shaded.color.a * fade;
    out.pos = c;
    out.world = shaded.world;
    out.normal = shaded.normal;
    out.color = shaded.color;
    out.flags = shaded.flags;
    out.material = shaded.material;
    out.dist = shaded.dist;
    out.tint = shaded.tint;
    out.emissive = shaded.emissive;
    out.e0 = vec4<f32>(a, k);
    out.e1 = vec4<f32>(dir, max(depth_towards(ca, EDGE_SLOPE_MAX) - a.z, 0.0), 0.0);
    out.e2 = e2;
    return out;
}

@vertex
fn vs_edge_line_culled(@builtin(vertex_index) vid: u32) -> EdgeVOut {
    let at = line_at(vid, 2u);
    if (at.x == NONE) {
        var dead: EdgeVOut;
        dead.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return dead;
    }
    return edge_line_vertex(at.x, at.y, at.z);
}
)WGSL"
    R"WGSL(

@vertex
fn vs_wide_pick(@builtin(vertex_index) vid: u32, @builtin(instance_index) ii: u32) -> PickVOut {
    let inst = instances[ii];
    let item = vid / 6u;
    let corner = vid % 6u;
    let along = select(0.0, 1.0, corner == 1u || corner == 2u || corner == 4u);
    let side = select(-1.0, 1.0, corner == 2u || corner == 4u || corner == 5u);
    let seg = prim[bitcast<u32>(inst.material.w) + item];
    var dead: PickVOut;
    dead.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    if ((segstate[(inst.seg_base + seg) * 2u + 1u] & 1u) != 0u) {
        return dead;
    }
    let wp = vertex_world(inst, prim[item]);
    var c = frame.view_proj * wp;
    if (c.w - c.z < 0.0) {
        return dead;
    }
    let half_px = 0.5 * max(inst.material.x, max(1.0, f32(frame.clip_info.z)));
    let viewport = frame.params.zw;
    let offset = vec2<f32>(along * 2.0 - 1.0, side) * half_px;
    c = vec4<f32>(c.xy + offset * 2.0 / viewport * c.w, c.z, c.w);
    if (frame.clip_info.z > 0u) {
        // Picking: the square is flat at the point's depth, so a point lying on a face would lose half of
        // itself to that face. Nearer by 0.2% of its distance (perspective: the reversed depth goes as
        // near / distance, so 0.2% more of it) or 0.02% of the depth range (orthographic, w = 1).
        c.z = c.z + select(2e-4, 2e-3 * c.z, frame.cam_pos.w > 0.5);
    }
    var out: PickVOut;
    out.pos = underlay(inst, c, wp.xyz);
    out.world = wp.xyz;
    out.flags = inst.flags;
    out.pick = vec4<u32>(ii + 1u, item, seg, 2u);
    return out;
}

// Section caps, as three.js' stencil capping (webgl_clipping_stencil). Per plane and capped solid:
//   vs_tri + fs_stencil   the solid cut by that plane alone, no colour or depth: back faces increment the
//                         stencil and front faces decrement it, leaving non-zero where the plane runs
//                         through the solid's interior
//   vs_cap + fs_main      a quad in the plane over the solid's bounding sphere, drawn where the stencil is
//                         non-zero (and zeroing it), cut by the other planes, lit as three.js'
//                         MeshStandardMaterial(metalness 0.1, roughness 0.75)
// vs_reset zeroes what an open mesh's unbalanced faces left outside the quads before the next plane.
@vertex
fn vs_cap(@builtin(vertex_index) vid: u32, @builtin(instance_index) ii: u32) -> VOut {
    let inst = instances[ii];
    let pl = frame.clip[frame.clip_info.y - 1u];
    let len = max(length(pl.xyz), 1e-20);
    let n = pl.xyz / len;
    let dist = (dot(pl.xyz, inst.bounds.xyz) + pl.w) / len;
    // The plane cuts the bounding sphere in a disc of this radius around the centre's projection.
    let half = sqrt(max(inst.bounds.w * inst.bounds.w - dist * dist, 0.0)) * 1.01;
    let centre = inst.bounds.xyz - dist * n;
    let u = normalize(cross(n, select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.x) > 0.7)));
    let v = cross(n, u);
    let corner = vid % 6u;
    let x = select(-1.0, 1.0, corner == 1u || corner == 2u || corner == 4u);
    let y = select(-1.0, 1.0, corner == 2u || corner == 4u || corner == 5u);
    let wp = centre + (x * u + y * v) * half;
    var cap_rgb = inst.color.rgb;
    if (frame.cap_color.a > 0.0) {
        cap_rgb = frame.cap_color.rgb;
    } else if (dot(cap_rgb, cap_rgb) < 1e-8) {
        // Uncoloured black material overridden per segment: fall back to its non-selection override colour.
        let ov = unpack4x8unorm(segstate[inst.seg_base * 2u]);
        if (ov.a > 0.0 && (segstate[inst.seg_base * 2u + 1u] & SEGMENT_MATTE) == 0u) {
            cap_rgb = ov.rgb;
        }
    }
    var out: VOut;
    out.pos = frame.view_proj * vec4<f32>(wp, 1.0);
    out.world = wp;
    out.normal = n;
    out.color = vec4<f32>(cap_rgb, 1.0);
    out.flags = FLAG_CLIPPED | FLAG_CAP;
    out.material = vec4<f32>(0.1, 0.75, 1.0, 0.0);
    out.steel = vec4<f32>(1.0, 1.0, 1.0, -1.0);
    return out;
}

@vertex
fn vs_reset(@builtin(vertex_index) vid: u32) -> VOut {
    var out: VOut;
    out.pos = vec4<f32>(f32(vid & 1u) * 4.0 - 1.0, f32(vid >> 1u) * 4.0 - 1.0, 0.0, 1.0);
    out.steel = vec4<f32>(1.0, 1.0, 1.0, -1.0);
    return out;
}

)WGSL";

// The rest of the same shader, from the fragment stage on. A constant of its own because some compilers also limit
// a string to 64 KiB once its pieces are joined: renderer.cpp puts the two together.
inline constexpr const char *kShaderFragmentWGSL =
    R"WGSL(
const PI: f32 = 3.141592653589793;

// three.js MeshStandardMaterial's direct-light BRDF (lights_physical_pars_fragment): GGX distribution,
// height-correlated Smith visibility, Schlick Fresnel with f90 = 1. Ported to the CPU as effects.h/.cpp's
// fx::brdf_ggx (and fx::fresnel_schlick alone) so it can be checked -- energy, Fresnel -- without a GPU
// (test_render_effects.cpp); keep the two in step.
fn brdf_ggx(l: vec3<f32>, v: vec3<f32>, n: vec3<f32>, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    let alpha = roughness * roughness;
    let h = normalize(l + v);
    let ndl = clamp(dot(n, l), 0.0, 1.0);
    let ndv = clamp(dot(n, v), 0.0, 1.0);
    let ndh = clamp(dot(n, h), 0.0, 1.0);
    let vdh = clamp(dot(v, h), 0.0, 1.0);
    let f = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - vdh, 5.0);
    let a2 = alpha * alpha;
    let gv = ndl * sqrt(a2 + (1.0 - a2) * ndv * ndv);
    let gl = ndv * sqrt(a2 + (1.0 - a2) * ndl * ndl);
    let vis = 0.5 / max(gv + gl, 1e-6);
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let d = a2 / (PI * denom * denom);
    return f * (vis * d);
}

struct PickOut {
    @location(0) id: vec4<u32>,
    @location(1) world: vec4<f32>,
};

// Whether the section planes cut a fragment away (three.js' clippingPlanes, union: any plane cuts).
fn cut(flags: u32, world: vec3<f32>) -> bool {
    if (frame.appearance2.y > 0.5 && world.z < frame.appearance2.z) {
        return true; // the sea's reflection pass: what is under the water does not reflect, whatever its flags
    }
    if ((flags & FLAG_CLIPPED) == 0u) {
        return false;
    }
    // A cap lies in its own plane: only the other planes cut it.
    let own = select(0u, frame.clip_info.y, (flags & FLAG_CAP) != 0u);
    for (var i = 0u; i < min(frame.clip_info.x, 6u); i = i + 1u) {
        let pl = frame.clip[i];
        if (i + 1u != own && dot(pl.xyz, world) + pl.w < 0.0) {
            return true;
        }
    }
    return false;
}

fn clipped(in: VOut) -> bool {
    return cut(in.flags, in.world);
}

@fragment
fn fs_pick(in: PickVOut) -> PickOut {
    if (cut(in.flags, in.world)) {
        discard;
    }
    var o: PickOut;
    o.id = in.pick;
    o.world = vec4<f32>(in.world, 1.0);
    return o;
}

fn nearest_on_segment(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    let ab = b - a;
    return a + clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-30), 0.0, 1.0) * ab;
}

// The pick's second pass: the corner of the picked triangle nearest to the picked point (its xyz bits in
// id.xyz, 1 in id.w) and the nearest point on the triangle's edges (world.xyz).
@fragment
fn fs_pick_corner(in: COut) -> PickOut {
    if (cut(in.flags, in.world)) {
        discard;
    }
    let p = in.world;
    var v = in.a;
    if (distance(p, in.b) < distance(p, v)) {
        v = in.b;
    }
    if (distance(p, in.c) < distance(p, v)) {
        v = in.c;
    }
    var e = nearest_on_segment(p, in.a, in.b);
    let e1 = nearest_on_segment(p, in.b, in.c);
    let e2 = nearest_on_segment(p, in.c, in.a);
    if (distance(p, e1) < distance(p, e)) {
        e = e1;
    }
    if (distance(p, e2) < distance(p, e)) {
        e = e2;
    }
    var o: PickOut;
    o.id = vec4<u32>(bitcast<u32>(v.x), bitcast<u32>(v.y), bitcast<u32>(v.z), 1u);
    o.world = vec4<f32>(e, 1.0);
    return o;
}

// Stencil-only draws: nothing reaches the colour target (its write mask is empty).
@fragment
fn fs_stencil(in: VOut) -> @location(0) vec4<f32> {
    let own = frame.clip_info.y;
    if (own > 0u && (in.flags & FLAG_CLIPPED) != 0u) {
        let pl = frame.clip[own - 1u];
        if (dot(pl.xyz, in.world) + pl.w < 0.0) {
            discard;
        }
    }
    return vec4<f32>(0.0);
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((max(c, vec3<f32>(0.0)) + 0.055) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

// Image-based lighting (effects.h EnvironmentDesc): the environment prefiltered by roughness into the mips of
// an equirectangular image, its irradiance, and the split-sum BRDF table (x scale, y bias of F0).
@group(2) @binding(0) var env_samp: sampler;
@group(2) @binding(1) var env_spec: texture_2d<f32>;
@group(2) @binding(2) var env_irr: texture_2d<f32>;
@group(2) @binding(3) var env_brdf: texture_2d<f32>;

// Equirectangular coordinates of a world direction (fx::env_uv in effects.cpp).
fn env_uv(d: vec3<f32>) -> vec2<f32> {
    let e = normalize(vec3<f32>(dot(frame.env_rot[0].xyz, d), dot(frame.env_rot[1].xyz, d),
                                dot(frame.env_rot[2].xyz, d)));
    return vec2<f32>(atan2(e.x, -e.z) / (2.0 * PI) + 0.5, acos(clamp(e.y, -1.0, 1.0)) / PI);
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
  // geometrically); y: 1.0 when shadows are on, 0.0 off (engineering mode, or AppearanceDesc::shadows off);
  // z: the map's own size in texels (PCF's own step); w: unused.
  params: vec4<f32>,
};
@group(3) @binding(0) var<uniform> shadowU: ShadowU;
@group(3) @binding(1) var shadow_tex0: texture_depth_2d;
@group(3) @binding(2) var shadow_tex1: texture_depth_2d;
@group(3) @binding(3) var shadow_tex2: texture_depth_2d;
@group(3) @binding(4) var shadow_samp: sampler_comparison;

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
    // Overcast (Visualize's own lighting preset): a real overcast sky still casts a shadow, just a weak,
    // soft-edged one (the cloud layer scatters light into it) -- halfway back to fully lit, not removed.
    if (frame.sun_color_overcast.w > 0.5) {
        return mix(1.0, raw, 0.5);
    }
    return raw;
}

// `n_spec`: the normal the specular reflection/lookup uses, separate from `n` (the diffuse irradiance
// sample) -- orange peel (shaders.h's own fx::orange_peel_normal, called once in fs_main) perturbs only
// this one, the same real-world reason a painted panel's orange peel shows as a waviness in its
// reflections/highlights but never visibly roughens its flat, diffuse-lit colour.
fn ibl(n: vec3<f32>, n_spec: vec3<f32>, v: vec3<f32>, diffuse: vec3<f32>, f0: vec3<f32>, rough: f32, specular: bool) -> vec3<f32> {
    let irr = textureSampleLevel(env_irr, env_samp, env_uv(n), 0.0).rgb;
    var c = diffuse * irr / PI;
    if (specular) {
        let ndv = clamp(dot(n_spec, v), 1e-4, 1.0);
        let r = reflect(-v, n_spec);
        let pre = textureSampleLevel(env_spec, env_samp, env_uv(r), rough * frame.fx.z).rgb;
        let lut = clamp(vec2<f32>(ndv, rough), vec2<f32>(1.0 / 64.0), vec2<f32>(63.0 / 64.0));
        let ab = textureSampleLevel(env_brdf, env_samp, lut, 0.0).rg;
        // Single scattering plus the energy a rough metal loses to it, as three.js' multiscattering term.
        let fss = f0 * ab.x + ab.y;
        let ems = 1.0 - (ab.x + ab.y);
        let favg = f0 + (1.0 - f0) / 21.0;
        let fms = fss * favg / (1.0 - ems * favg);
        c = c + pre * fss + fms * ems * irr / PI;
    }
    return c * frame.fx.y;
}

)WGSL"
    // (One raw string is limited to 16 KiB by some compilers: the rest of it follows.)
    R"WGSL(
// A cheap deterministic hash in 0..1, pure in `p`: the realistic-mode jitter and streak terms below are
// functions of world/instance position alone (never time or frame count), so a re-rendered frame is
// bit-for-bit the same.
fn hash3(p: vec3<f32>) -> f32 {
    return fract(sin(dot(p, vec3<f32>(12.9898, 78.233, 37.719))) * 43758.5453123);
}

// A thin, dark line wherever a world-space axis-aligned grid of period `spacing` is crossed, in whichever
// 2D plane best fits this surface (the two world axes `n` leans away from least): plate panel seams and
// their weld beads both read as this one line (a real seam IS usually welded) -- `width` the line's own
// world-space half-width. Also returns, in .y, this cluster's own distance to the NEAREST seam (world
// units), for chips() below to cluster near them.
fn panel_seam(world: vec3<f32>, n: vec3<f32>, spacing: f32, width: f32) -> vec2<f32> {
    let an = abs(n);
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
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let c000 = hash3(i);
    let c100 = hash3(i + vec3<f32>(1.0, 0.0, 0.0));
    let c010 = hash3(i + vec3<f32>(0.0, 1.0, 0.0));
    let c110 = hash3(i + vec3<f32>(1.0, 1.0, 0.0));
    let c001 = hash3(i + vec3<f32>(0.0, 0.0, 1.0));
    let c101 = hash3(i + vec3<f32>(1.0, 0.0, 1.0));
    let c011 = hash3(i + vec3<f32>(0.0, 1.0, 1.0));
    let c111 = hash3(i + vec3<f32>(1.0, 1.0, 1.0));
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
    // ~1/8 of the old (too strong, visibly "hammered") amplitude: a barely-there tilt, only ever visible
    // where the specular/reflection terms are themselves sensitive to it (a sharp, low-roughness highlight).
    let amount = strength * 0.06;
    return normalize(n - (t * slope_t + b * slope_b) * amount);
}

)WGSL"
    // (One raw string is limited to 16 KiB by some compilers: the rest of it follows.)
    R"WGSL(
// Realistic mode's "not perfect" terms (effects.h AppearanceDesc), applied to a surface's base colour and
// roughness before lighting: `seed` (the instance's own stable bounding-sphere centre) gives every
// instance its own small, fixed colour-value/roughness jitter, so a run of identical parts does not read
// as flat CAD plastic; `world`/`n` give a procedural weathering term, scaled by `frame.appearance.x`
// (0 = none, a freshly-painted look; Clean/Normal/Weathered presets are the host's own, see oceanTypes.ts)
// -- as paint actually weathers:
//   - darker and rougher toward `frame.appearance.z` (the waterline) and on downward-facing undersides,
//     tinted toward rust rather than just darkened (a real stain is coloured, not merely dimmer), in faint
//     vertical streaks so it does not read as a flat band;
//   - plate panel seams/weld lines (~2.6 m world-space grid) and a sparse paint chip at some of them
//     (bare steel showing through);
//   - paint unevenness: blotchy brightness noise at two scales (broad touch-up patches, fine grain).
// The last two (seams/chips/unevenness -- not the waterline/underside term, which a real photo still shows
// from a distance) fade out with distance from the camera, so a far view stays as clean as the brief's own
// distance reference photos and only a close-up reads as weathered.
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
    let h1 = hash3(seed);
    let h2 = hash3(seed + vec3<f32>(7.0, 0.0, 0.0));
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

        // Unpainted/bare steel -- the brief's own hull-interior photo -- has no paint film to protect it at
        // all, so it picks up a strong rust cast everywhere, not only at the positions a painted structure's
        // run-off would reach: a SEPARATE, much stronger layer on top of the above. `steel.w` (a segment's
        // own SteelMaterial, Renderer::set_segment_material) says so explicitly when a material is assigned
        // -- the host's own "Unpainted steel" preset sets SteelMaterial::unpainted, so this never has to
        // guess. With no material (steel.w < 0, the default -- a plain vertex-coloured mesh with no material
        // assigned) it falls back to a colour-based guess: close to grey (`greyish`, from how little its
        // channels spread) AND dark (`darkish`) -- both measured in the LINEAR colour this fragment actually
        // receives (vertex colours are linear already: three.js' own ColorManagement decodes a paint hex to
        // linear before it reaches the geometry's "color" attribute, and packColorsInto packs it unchanged --
        // see sceneSync.ts; no renderer-side sRGB decode belongs here, and FLAG_COLORS_SRGB staying off for
        // paint is correct, not the bug an earlier pass assumed. A fixture's own linear-light value: bare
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
        let rust_patch = hash3(floor(world * 1.0) + seed + vec3<f32>(77.0, 0.0, 0.0));
        let mottle = 0.75 + 0.25 * rust_patch;
        // weathering_strength itself is boosted here (never past 1): bare steel has no coating holding it
        // back, so even "Normal" reads substantially rusted, not just a shade warmer than its mill-scale
        // base -- the brief's own hull-interior photo is not a SUBTLE look.
        let bare_rust_amount = bare_steel_like * clamp(weathering_strength * 1.4, 0.0, 1.0) * rust_bias;
        rgb = mix(rgb, rust_color, clamp(bare_rust_amount, 0.0, 1.0) * 0.95 * mottle);
        rough = clamp(rough + bare_rust_amount * 0.3, 0.0, 1.0);

        // Fine surface detail: present at any distance in principle, but only worth its own cost (and only
        // reads as anything but noise) close up -- a far view fading it to 0 keeps the distance photos'
        // own clean look. 1 under ~40 m, 0 past 200 m.
        let detail_fade = detail_fade_at(world);
        if (detail_fade > 0.0) {
            let seam = panel_seam(world, n, 2.6, 0.045);
            let seam_mask = seam.x * weathering_strength * detail_fade;
            rgb = rgb * (1.0 - seam_mask * 0.35);
            rough = clamp(rough + seam_mask * 0.2, 0.0, 1.0);

            // Touch-up patches: coarse (~7 m) blocky brightness AND colour variation -- a patch is a
            // discrete repainted rectangle (not quite the same colour), not a smooth gradient, so a
            // quantized cell (not interpolated noise) is the more faithful shape here. Grain: a finer,
            // per-fragment version of the same idea. Both scale well past the original subtle pass so
            // Weathered clearly reads as patchy, not just a flat tint shift; Normal (a lower
            // weathering_strength) is milder, Clean (near 0) is unaffected.
            let patch_noise = hash3(floor(world * 0.14) + seed + vec3<f32>(50.0, 0.0, 0.0));
            let patch_tint_noise = hash3(floor(world * 0.14) + seed + vec3<f32>(61.0, 0.0, 0.0));
            let grain = hash3(world * 2.0 + seed);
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
            // weathering_strength itself (Clean: almost never: Weathered: clearly present at close range),
            // and only within a few centimetres of a seam line (edges/corners wear first).
            let chip_noise = hash3(floor(world * 3.0) + seed + vec3<f32>(99.0, 0.0, 0.0));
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

@fragment
fn fs_main(in: VOut) -> @location(0) vec4<f32> {
    return main_color(in);
}

// A feature edge drawn as a plain line (vs_edge_line_culled) at the exact depth of its faces, sample by sample:
// each sample takes the depth of the face on its side of the edge (the nearer if both are), as far as the face
// goes, so the line lies on the surface like the strips of vs_edge do.
struct EdgeFrag {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

// The standard 4x MSAA sample positions in a pixel (D3D / Vulkan / Metal).
fn sample_offset(si: u32) -> vec2<f32> {
    switch (si) {
        case 0u: { return vec2<f32>(0.375, 0.125); }
        case 1u: { return vec2<f32>(0.875, 0.375); }
        case 2u: { return vec2<f32>(0.125, 0.625); }
        default: { return vec2<f32>(0.625, 0.875); }
    }
}

@fragment
fn fs_edge(in: EdgeVOut, @builtin(sample_index) si: u32) -> EdgeFrag {
    var o: EdgeFrag;
    o.color = main_color(edge_vout(in));
    let px = floor(in.pos.xy) + select(vec2<f32>(0.5), sample_offset(si), MSAA);
    let vp = frame.params.zw;
    let p = vec2<f32>(px.x / vp.x * 2.0 - 1.0, 1.0 - px.y / vp.y * 2.0);
    let q = p - in.e0.xy;
    let dir = in.e1.xy;
    let zl = in.e0.z + in.e0.w * dot(q, dir);
    let cr = dir.x * q.y - dir.y * q.x;
    var z = zl;
    var slope = 0.0;
    var found = false;
    for (var i = 0u; i < 2u; i = i + 1u) {
        let h = in.e2[i];
        let ext = in.e2[i + 2u]; // signed: the side of the edge the face is on; 0: no face
        if (ext != 0.0 && ext * cr >= 0.0) {
            let zi = zl + min(h * cr, h * clamp(cr, -abs(ext), abs(ext)));
            if (!found || zi > z) {
                z = zi;
                slope = abs(h);
            }
            found = true;
        }
    }
    let len = length(dir);
    let slope_px = (slope * len + abs(in.e0.w) * len * len) * 2.0 / min(vp.x, vp.y);
    let pull = min(EDGE_SLOPE * slope_px, in.e1.z) +
               max(EDGE_PULL * z, select(0.0, 2.4e-7, frame.clip_info.w != 0u));
    o.depth = clamp(z + pull, 0.0, 1.0);
    return o;
}
)WGSL"
    R"WGSL(

fn main_color(in: VOut) -> vec4<f32> {
    // Derivatives first, in uniform control flow: the flat normal for geometry without normals.
    let flat_n = cross(dpdx(in.world), dpdy(in.world));
    if (clipped(in)) {
        discard;
    }
    // three.js' dashed lines: the gap part of each dash + gap period is not drawn.
    if ((in.flags & FLAG_DASHED) != 0u && in.dist % (in.material.y + in.material.z) > in.material.y) {
        discard;
    }
    var rgb = in.color.rgb;
    if ((in.flags & FLAG_COLORS_SRGB) != 0u) {
        rgb = srgb_to_linear(rgb) * in.tint.rgb;
    }
    if ((in.flags & FLAG_UNLIT) == 0u) {
        var n = in.normal;
        if (dot(n, n) < 1e-12) {
            n = flat_n;
        }
        n = normalize(n);
        // The viewer's lights: an ambient light (irradiance params.x) and a directional headlight
        // (intensity params.y) shining along the view direction, i.e. from the camera.
        var v = -frame.light_dir.xyz;
        if (frame.cam_pos.w > 0.5) {
            v = normalize(frame.cam_pos.xyz - in.world);
        }
        if (dot(n, v) < 0.0) {
            n = -n; // double-sided: light the face the camera sees
        }
        // Painted steel's own orange peel (effects.h AppearanceDesc::orange_peel_strength x in.steel.x,
        // this segment's own SteelMaterial multiplier): `n_spec` ALONE carries it -- every specular/
        // reflection term below reads `n_spec`, every diffuse one keeps reading the true `n` -- so it only
        // ever shows up as a waviness in a highlight or a reflection, never as a visible roughening of the
        // flat, diffuse-lit colour (see orange_peel_normal's own comment for why that is the real thing).
        var n_spec = n;
        if (frame.appearance.w > 0.5) {
            let peel_strength = frame.appearance2.x * in.steel.x * detail_fade_at(in.world);
            n_spec = orange_peel_normal(in.world, n, peel_strength);
        }
        let l = -frame.light_dir.xyz;
        let metal = clamp(in.material.x, 0.0, 1.0);
        let weathered = realistic_surface(in.seed, in.world, n, rgb, clamp(in.material.y, 0.0525, 1.0), in.steel);
        rgb = weathered.rgb;
        let rough = weathered.w;
        let diffuse = rgb * (1.0 - metal);
        let specular = in.material.z > 0.5;
        let f0 = mix(vec3<f32>(0.04), rgb, metal);
        // The sun shadow only ever attenuates the direct term (irradiance): ambient (params.x) and IBL stay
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
        if (specular) {
            out_rgb = out_rgb + irradiance * brdf_ggx(l, v, n_spec, f0, rough);
        }
        // Point lights, three.js' PointLight (getDistanceAttenuation).
        for (var i = 0u; FX && i < min(frame.fx_info.x, 16u); i = i + 1u) {
            let pl = frame.lights[i];
            let to = pl.pos_range.xyz - in.world;
            let d = max(length(to), 1e-6);
            let ld = to / d;
            var fall = 1.0 / max(pow(d, pl.color_decay.w), 0.01);
            if (pl.pos_range.w > 0.0) {
                let q = clamp(1.0 - pow(d / pl.pos_range.w, 4.0), 0.0, 1.0);
                fall = fall * q * q;
            }
            let e = pl.color_decay.rgb * (fall * clamp(dot(n, ld), 0.0, 1.0));
            out_rgb = out_rgb + e * diffuse / PI;
            if (specular) {
                out_rgb = out_rgb + e * brdf_ggx(ld, v, n_spec, f0, rough);
            }
        }
        if (FX && (frame.fx_info.y & FX_IBL) != 0u) {
            out_rgb = out_rgb + ibl(n, n_spec, v, diffuse, f0, rough, specular);
        }
        rgb = out_rgb;
    }
    if (FX) {
        rgb = rgb + in.emissive;
    }
    if ((frame.fx_info.y & FX_LINEAR) != 0u) {
        // The HDR target keeps coverage in alpha for the composite: an opaque surface covers its pixel.
        return vec4<f32>(rgb, select(1.0, in.color.a, (in.flags & FLAG_TRANSPARENT) != 0u));
    }
    return vec4<f32>(linear_to_srgb(rgb), in.color.a);
}
)WGSL";

// Sprites: camera-facing textured quads, three.js' Sprite (its vertex shader, sprite.glsl.js, is reproduced
// here). One draw of 6 vertices per sprite, in sorted order; the instance index is its slot in `sprites`.
//
// Layout contract with renderer.cpp:
//   SpriteFrame  uniform, 240 bytes
//   Sprite       storage, 64 bytes each
//   tex          rgba8unorm-srgb with straight alpha, row 0 at the top of the quad
inline constexpr const char *kSpriteWGSL = R"WGSL(
struct SpriteFrame {
    view: mat4x4<f32>,
    proj: mat4x4<f32>, // WebGPU clip space (z in [0, w]), depth reversed: near w, far 0
    clip_info: vec4<u32>, // x: section plane count
    clip: array<vec4<f32>, 6>,
};

struct Sprite {
    anchor: vec4<f32>, // world position, rotation (radians)
    shape: vec4<f32>,  // scale x y, centre x y
    tint: vec4<f32>,   // linear rgb, opacity
    flags: vec4<u32>,  // x: SpriteFlags
};

const SPRITE_SIZE_ATTENUATION: u32 = 1u;
const SPRITE_DEPTH_TEST: u32 = 2u; // picks the pipeline; the shader does not read it
const SPRITE_HIDDEN: u32 = 4u;     // dropped by the renderer
const SPRITE_CLIPPED: u32 = 8u;

@group(0) @binding(0) var<uniform> sf: SpriteFrame;
@group(0) @binding(1) var<storage, read> sprites: array<Sprite>;
@group(0) @binding(2) var samp: sampler;
@group(1) @binding(0) var tex: texture_2d<f32>;

struct SOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) world: vec3<f32>,
    @location(2) @interpolate(flat) tint: vec4<f32>,
    @location(3) @interpolate(flat) flags: u32,
};

@vertex
fn vs_sprite(@builtin(vertex_index) vid: u32, @builtin(instance_index) ii: u32) -> SOut {
    let s = sprites[ii];
    let corner = vid % 6u;
    let p = vec2<f32>(select(-0.5, 0.5, corner == 1u || corner == 2u || corner == 4u),
                      select(-0.5, 0.5, corner == 2u || corner == 4u || corner == 5u));
    var mv = sf.view * vec4<f32>(s.anchor.xyz, 1.0);
    var scale = s.shape.xy;
    // three.js: without size attenuation a perspective camera (projectionMatrix[2][3] == -1) scales the
    // sprite by its depth, which the perspective divide then cancels; an orthographic one changes nothing.
    if ((s.flags.x & SPRITE_SIZE_ATTENUATION) == 0u && sf.proj[2][3] == -1.0) {
        scale = scale * -mv.z;
    }
    let aligned = (p - (s.shape.zw - vec2<f32>(0.5))) * scale;
    let c = cos(s.anchor.w);
    let sn = sin(s.anchor.w);
    let rotated = vec2<f32>(c * aligned.x - sn * aligned.y, sn * aligned.x + c * aligned.y);
    mv = vec4<f32>(mv.xy + rotated, mv.zw);
    var out: SOut;
    out.pos = sf.proj * mv;
    out.uv = vec2<f32>(p.x + 0.5, 0.5 - p.y);
    // Back to world space for the section planes: the view matrix is a rotation and a translation.
    let rot = mat3x3<f32>(sf.view[0].xyz, sf.view[1].xyz, sf.view[2].xyz);
    out.world = transpose(rot) * (mv.xyz - sf.view[3].xyz);
    out.tint = s.tint;
    out.flags = s.flags.x;
    return out;
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

@fragment
fn fs_sprite(in: SOut) -> @location(0) vec4<f32> {
    let texel = textureSample(tex, samp, in.uv); // sampled first: derivatives need uniform control flow
    if ((in.flags & SPRITE_CLIPPED) != 0u) {
        for (var i = 0u; i < min(sf.clip_info.x, 6u); i = i + 1u) {
            if (dot(sf.clip[i].xyz, in.world) + sf.clip[i].w < 0.0) {
                discard;
            }
        }
    }
    let c = texel * in.tint;
    if (sf.clip_info.y != 0u) {
        return c; // the HDR target: linear light
    }
    return vec4<f32>(linear_to_srgb(c.rgb), c.a);
}
)WGSL";

// Textured quads in the world (QuadDesc): the unit square placed by a model matrix, sampled and blended as a
// sprite is. Shares the sprites' layouts: SpriteFrame, then one 96-byte record per quad drawn.
inline constexpr const char *kQuadWGSL = R"WGSL(
struct SpriteFrame {
    view: mat4x4<f32>,
    proj: mat4x4<f32>, // WebGPU clip space (z in [0, w]), depth reversed: near w, far 0
    clip_info: vec4<u32>, // x: section plane count
    clip: array<vec4<f32>, 6>,
};

struct Quad {
    model: mat4x4<f32>,
    tint: vec4<f32>,  // linear rgb, opacity
    flags: vec4<u32>, // x: InstanceFlags
};

const FLAG_CLIPPED: u32 = 2048u;

@group(0) @binding(0) var<uniform> sf: SpriteFrame;
@group(0) @binding(1) var<storage, read> quads: array<Quad>;
@group(0) @binding(2) var samp: sampler;
@group(1) @binding(0) var tex: texture_2d<f32>;

struct QOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) world: vec3<f32>,
    @location(2) @interpolate(flat) tint: vec4<f32>,
    @location(3) @interpolate(flat) flags: u32,
};

@vertex
fn vs_quad(@builtin(vertex_index) vid: u32, @builtin(instance_index) ii: u32) -> QOut {
    let q = quads[ii];
    let corner = vid % 6u;
    let p = vec2<f32>(select(-0.5, 0.5, corner == 1u || corner == 2u || corner == 4u),
                      select(-0.5, 0.5, corner == 2u || corner == 4u || corner == 5u));
    let world = q.model * vec4<f32>(p, 0.0, 1.0);
    var out: QOut;
    out.pos = sf.proj * (sf.view * world);
    out.uv = vec2<f32>(p.x + 0.5, 0.5 - p.y); // the texture's top row at y = +0.5
    out.world = world.xyz;
    out.tint = q.tint;
    out.flags = q.flags.x;
    return out;
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

@fragment
fn fs_quad(in: QOut) -> @location(0) vec4<f32> {
    let texel = textureSample(tex, samp, in.uv); // sampled first: derivatives need uniform control flow
    if ((in.flags & FLAG_CLIPPED) != 0u) {
        for (var i = 0u; i < min(sf.clip_info.x, 6u); i = i + 1u) {
            if (dot(sf.clip[i].xyz, in.world) + sf.clip[i].w < 0.0) {
                discard;
            }
        }
    }
    let c = texel * in.tint;
    if (sf.clip_info.y != 0u) {
        return c; // the HDR target: linear light
    }
    return vec4<f32>(linear_to_srgb(c.rgb), c.a);
}
)WGSL";

// GPU cluster culling with two-pass occlusion culling (the "previous frame's visible set" scheme):
//   cs_early   draws clusters that were visible last frame and still pass the frustum / cone tests
//   hzb_*      build a farthest-depth pyramid from what the early pass drew (depth is reversed, near 1 and
//              far 0: the farthest is the least)
//   cs_late    tests every cluster against the pyramid: draws the visible ones the early pass did not,
//              and records this frame's visibility for the next one
// Anything visible in the final image passes the late test (the early depth is never nearer than the final
// depth), so nothing is lost when the camera moves; at worst a cluster is drawn late instead of early.
//
// Layout contract with renderer.cpp:
//   CullFrame  uniform, 208 bytes
//   items      one 64-byte record per (instance, cluster), in visible-region order: item i of an instance
//              with vis_base b is item b + cluster
//   history    u32 per item: drawn last frame
//   visible    (instance, cluster) pairs, see the render shader
//   args       drawIndirect args per instance (vertex count, 1, vis_base x CLUSTER_VERTS, 0)
//   counters   early clusters, early triangles, late clusters, late triangles, occluded clusters, line
//              chunks drawn, of them far edge chunks (plain lines)
inline constexpr const char *kCullWGSL = R"WGSL(
struct Instance {
    model: mat4x4<f32>,
    color: vec4<f32>,
    flags: u32,
    seg_base: u32,
    morph: f32,
    vis_base: u32,
    material: vec4<f32>,
    bounds: vec4<f32>,
    emissive: vec4<f32>,
};

struct CullFrame {
    view_proj: mat4x4<f32>,
    planes: array<vec4<f32>, 6>, // world space, normalised
    cam_pos: vec4<f32>,          // w: 1 = perspective
    size: vec4<f32>,             // target width, height in pixels; z: edge chunks under this radius in pixels are far;
                                 // w: edges whose faces are under this many pixels wide are left out (0: none)
    params: vec4<u32>,           // pyramid levels, options (1 frustum, 2 cone, 4 occlusion), item count, where the
                                 // far edge chunks' draw arguments start (in draws)
    proj: vec4<f32>,             // perspective: the projection's x and y scales (xy) and where its centre
                                 // lies in ndc (zw: 0 unless the frustum is off-centre), see sphere_rect
};

struct Item {
    center: vec4<f32>, // xyz, radius (model space)
    axis: vec4<f32>,   // normal cone axis, cutoff
    morph_extent: f32,
    instance: u32,
    cluster: u32,
    triangles: u32,
    seg_first: u32,
    seg_last: u32,
    kind: u32, // 1: a chunk of LINE_CHUNK segments of a line instance, not a triangle cluster
    edge_extent: f32, // a chunk of feature edges: how far the widest of their faces goes (model space)
};

const FLAG_TRANSPARENT: u32 = 8u;
const FLAG_HIDDEN: u32 = 16u;
const FLAG_HAS_MORPH: u32 = 64u;
const FLAG_ANY_SEG_HIDDEN: u32 = 128u; // set by the renderer only when >= 1 segment of the instance is hidden
const FLAG_CONE_OK: u32 = 512u; // set by the renderer: single-sided, opaque, unmorphed, similarity transform
const FLAG_LINE_CULLED: u32 = 2097152u; // set by the renderer: lines drawn from the visible list
const FLAG_LINE_EDGE: u32 = 4194304u;   // set by the renderer: lines drawn by vs_edge
const CLUSTER_VERTS: u32 = {{CLUSTER_VERTS}}u;
const LINE_CHUNK: u32 = 64u; // kLineChunk in renderer.cpp

@group(0) @binding(0) var<uniform> cf: CullFrame;
@group(0) @binding(1) var<storage, read> instances: array<Instance>;
@group(0) @binding(2) var<storage, read> segstate: array<u32>;
@group(0) @binding(3) var<storage, read> items: array<Item>;
@group(0) @binding(4) var<storage, read_write> history: array<u32>;
@group(0) @binding(5) var<storage, read_write> visible: array<u32>;
@group(0) @binding(6) var<storage, read_write> args: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(8) var hzb: texture_2d<f32>;

// The cluster's bounding sphere in world space.
fn world_sphere(it: Item, inst: Instance) -> vec4<f32> {
    let m = inst.model;
    let scale = max(length(m[0].xyz), max(length(m[1].xyz), length(m[2].xyz)));
    var r = it.center.w;
    if ((inst.flags & FLAG_HAS_MORPH) != 0u) {
        r = r + abs(inst.morph) * it.morph_extent;
    }
    return vec4<f32>((m * vec4<f32>(it.center.xyz, 1.0)).xyz, r * scale);
}

// Hidden, outside the frustum or facing away: the tests that need no depth.
fn passes(it: Item, inst: Instance, s: vec4<f32>) -> bool {
    if ((inst.flags & FLAG_HIDDEN) != 0u) {
        return false;
    }
    if ((inst.flags & FLAG_ANY_SEG_HIDDEN) != 0u) {
        var any_visible = false;
        for (var sg = it.seg_first; sg <= it.seg_last; sg = sg + 1u) {
            if ((segstate[(inst.seg_base + sg) * 2u + 1u] & 1u) == 0u) {
                any_visible = true;
                break;
            }
        }
        if (!any_visible) {
            return false;
        }
    }
    if ((cf.params.y & 1u) != 0u) {
        for (var p = 0u; p < 6u; p = p + 1u) {
            if (dot(cf.planes[p].xyz, s.xyz) + cf.planes[p].w < -s.w) {
                return false;
            }
        }
    }
    if (it.kind == 0u && (cf.params.y & 2u) != 0u && (inst.flags & FLAG_CONE_OK) != 0u && cf.cam_pos.w > 0.5) {
        let axis = normalize((inst.model * vec4<f32>(it.axis.xyz, 0.0)).xyz);
        let d = s.xyz - cf.cam_pos.xyz;
        if (dot(d, axis) >= it.axis.w * length(d) + s.w) {
            return false;
        }
    }
    return true;
}

// Behind what the pyramid holds: the nearest depth of the sphere's box is farther than the farthest depth
// over the screen rectangle it covers. Conservative: the box bounds the sphere, the rectangle the box.
// The NDC rectangle (lo.xy, hi.xy) and nearest depth (hi.z) of the sphere's world-axis box; false if it reaches
// behind the camera.
fn box_rect(s: vec4<f32>, lo: ptr<function, vec3<f32>>, hi: ptr<function, vec3<f32>>) -> bool {
    let c = cf.view_proj * vec4<f32>(s.xyz, 1.0);
    let ex = cf.view_proj[0] * s.w;
    let ey = cf.view_proj[1] * s.w;
    let ez = cf.view_proj[2] * s.w;
    var l = vec3<f32>(1e30);
    var h = vec3<f32>(-1e30);
    for (var k = 0u; k < 8u; k = k + 1u) {
        let p = c + select(-ex, ex, (k & 1u) != 0u) + select(-ey, ey, (k & 2u) != 0u) +
                select(-ez, ez, (k & 4u) != 0u);
        if (p.w <= 1e-6) {
            return false; // reaches behind the camera
        }
        let n = p.xyz / p.w;
        l = min(l, n);
        h = max(h, n);
    }
    *lo = l;
    *hi = h;
    return true;
}

// The same for the sphere itself (perspective only): its exact screen rectangle (2D sphere projection, as in
// "2D Polyhedral Bounds of a Clipped, Perspective-Projected 3D Sphere") and the depth of its nearest point.
fn sphere_rect(s: vec4<f32>, lo: ptr<function, vec3<f32>>, hi: ptr<function, vec3<f32>>) -> bool {
    let vp = cf.view_proj;
    let c = vp * vec4<f32>(s.xyz, 1.0);
    let wrow = vec3<f32>(vp[0].w, vp[1].w, vp[2].w);
    let wl = length(wrow);
    let r = s.w;
    let p00 = cf.proj.x;
    let p11 = cf.proj.y;
    // View space with +z forward, in units where w is the distance along the view direction.
    let cz = c.w / wl;
    if (cz - r <= 1e-4 * max(cz, 1.0)) {
        return false;
    }
    let cx = (c.x / wl - cf.proj.z * cz) / p00;
    let cy = (c.y / wl - cf.proj.w * cz) / p11;
    let czr2 = cz * cz - r * r;
    let vx = sqrt(cx * cx + czr2);
    let minx = (vx * cx - r * cz) / (vx * cz + r * cx);
    let maxx = (vx * cx + r * cz) / (vx * cz - r * cx);
    let vy = sqrt(cy * cy + czr2);
    let miny = (vy * cy - r * cz) / (vy * cz + r * cy);
    let maxy = (vy * cy + r * cz) / (vy * cz - r * cy);
    let np = vp * vec4<f32>(s.xyz - wrow / wl * r, 1.0);
    if (np.w <= 1e-6) {
        return false;
    }
    *lo = vec3<f32>(minx * p00 + cf.proj.z, miny * p11 + cf.proj.w, 0.0);
    *hi = vec3<f32>(maxx * p00 + cf.proj.z, maxy * p11 + cf.proj.w, np.z / np.w);
    return true;
}

fn occluded(s: vec4<f32>) -> bool {
    var lo = vec3<f32>(0.0);
    var hi = vec3<f32>(0.0);
    if (cf.cam_pos.w > 0.5) {
        if (!sphere_rect(s, &lo, &hi)) {
            return false;
        }
    } else if (!box_rect(s, &lo, &hi)) {
        return false;
    }
    // Reversed depth: hi.z is the box's nearest.
    if (hi.z >= 1.0) {
        return false; // crosses the near plane
    }
    let size = cf.size.xy;
    let x0 = u32(clamp((lo.x * 0.5 + 0.5) * size.x, 0.0, size.x - 1.0));
    let x1 = u32(clamp((hi.x * 0.5 + 0.5) * size.x, 0.0, size.x - 1.0));
    let y0 = u32(clamp((0.5 - hi.y * 0.5) * size.y, 0.0, size.y - 1.0));
    let y1 = u32(clamp((0.5 - lo.y * 0.5) * size.y, 0.0, size.y - 1.0));
    // The level where the rectangle spans at most 2 x 2 texels.
    let extent = f32(max(x1 - x0, y1 - y0) + 1u);
    var level = min(u32(ceil(log2(extent))), cf.params.x - 1u);
    // One finer where the rectangle, as it lies, still spans 2 x 2 texels there.
    if (level > 0u) {
        let f = level - 1u;
        if ((x1 >> f) - (x0 >> f) < 2u && (y1 >> f) - (y0 >> f) < 2u) {
            level = f;
        }
    }
    let dims = textureDimensions(hzb, level) - vec2<u32>(1u);
    let a = min(vec2<u32>(x0, y0) >> vec2<u32>(level), dims);
    let b = min(vec2<u32>(x1, y1) >> vec2<u32>(level), dims);
    let far = min(min(textureLoad(hzb, a, level).r, textureLoad(hzb, vec2<u32>(b.x, a.y), level).r),
                  min(textureLoad(hzb, vec2<u32>(a.x, b.y), level).r, textureLoad(hzb, b, level).r));
    return hi.z < far;
}

var<workgroup> wg_clusters: atomic<u32>;
var<workgroup> wg_tris: atomic<u32>;
var<workgroup> wg_occluded: atomic<u32>;

// The vertices one chunk of a culled line instance is drawn with: Impl::line_verts in renderer.cpp.
fn line_chunk_verts(inst: Instance) -> u32 {
    if ((inst.flags & FLAG_LINE_EDGE) != 0u) {
        return LINE_CHUNK * select(2u, 12u, inst.material.x > 1.0); // vs_edge_line_culled / vs_edge_culled
    }
    return LINE_CHUNK * select(2u, 6u, inst.material.x > 1.0);
}

// One more slot of `verts` vertices in the instance's draw.
fn emit_slot(it: Item, inst: Instance, verts: u32) {
    let n = atomicAdd(&args[it.instance * 4u], verts) / verts;
    let o = (inst.vis_base + n) * 2u;
    visible[o] = it.instance;
    visible[o + 1u] = it.cluster;
}

// Whether a chunk of feature edges is small enough on screen for plain lines (vs_edge_far_culled): its sphere's
// radius in pixels is under cf.size.z. A line a pixel wide: wider edges keep their strips.
fn edge_far(inst: Instance, s: vec4<f32>) -> bool {
    if ((inst.flags & FLAG_LINE_EDGE) == 0u || inst.material.x > 1.0) {
        return false;
    }
    let vp = cf.view_proj;
    let w = (vp * vec4<f32>(s.xyz, 1.0)).w - s.w * length(vec3<f32>(vp[0].w, vp[1].w, vp[2].w));
    if (w <= 1e-6) {
        return false;
    }
    let px = s.w * length(vec3<f32>(vp[0].x, vp[1].x, vp[2].x)) / w * cf.size.x * 0.5;
    return px < cf.size.z;
}

// Whether every edge of a chunk of feature edges is too small to show (edge_too_small in the drawing shader): the
// widest of their faces, as near as the chunk's sphere comes, is under cf.size.w pixels.
fn edge_small(it: Item, inst: Instance, s: vec4<f32>) -> bool {
    if ((inst.flags & FLAG_LINE_EDGE) == 0u || cf.size.w <= 0.0 || it.edge_extent <= 0.0) {
        return false;
    }
    let vp = cf.view_proj;
    let w = (vp * vec4<f32>(s.xyz, 1.0)).w - s.w * length(vec3<f32>(vp[0].w, vp[1].w, vp[2].w));
    if (w <= 1e-6) {
        return false;
    }
    let m = inst.model;
    let scale = max(length(m[0].xyz), max(length(m[1].xyz), length(m[2].xyz)));
    let px = it.edge_extent * scale * length(vec3<f32>(vp[0].x, vp[1].x, vp[2].x)) / w * cf.size.x * 0.5;
    return px < cf.size.w;
}

// One more far chunk of an edge instance: LINE_CHUNK plain lines, in the instance's slots from the last one down.
fn emit_far(it: Item, inst: Instance) {
    let a = (cf.params.w + it.instance) * 4u;
    let verts = LINE_CHUNK * 2u;
    atomicAdd(&args[a], verts);
    let slot = (atomicSub(&args[a + 2u], verts) / verts - 1u) * 2u;
    visible[slot] = it.instance;
    visible[slot + 1u] = it.cluster;
}

// Items beyond 65535 workgroups spill into the dispatch's second dimension.
fn item_index(gid: vec3<u32>, groups: vec3<u32>) -> u32 {
    return gid.x + gid.y * groups.x * 64u;
}

@compute @workgroup_size(64)
fn cs_early(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
            @builtin(num_workgroups) groups: vec3<u32>) {
    if (lid.x == 0u) {
        atomicStore(&wg_clusters, 0u);
        atomicStore(&wg_tris, 0u);
    }
    workgroupBarrier();
    let i = item_index(gid, groups);
    if (i < cf.params.z && history[i] != 0u) {
        let it = items[i];
        let inst = instances[it.instance];
        let s = world_sphere(it, inst);
        if (it.kind == 0u && (inst.flags & FLAG_TRANSPARENT) == 0u && passes(it, inst, s)) {
            emit_slot(it, inst, CLUSTER_VERTS);
            atomicAdd(&wg_clusters, 1u);
            atomicAdd(&wg_tris, it.triangles);
        }
    }
    workgroupBarrier();
    if (lid.x == 0u) {
        let c = atomicLoad(&wg_clusters);
        if (c != 0u) {
            atomicAdd(&counters[0], c);
            atomicAdd(&counters[1], atomicLoad(&wg_tris));
        }
    }
}

@compute @workgroup_size(64)
fn cs_late(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
           @builtin(num_workgroups) groups: vec3<u32>) {
    if (lid.x == 0u) {
        atomicStore(&wg_clusters, 0u);
        atomicStore(&wg_tris, 0u);
        atomicStore(&wg_occluded, 0u);
    }
    workgroupBarrier();
    let i = item_index(gid, groups);
    if (i < cf.params.z) {
        let it = items[i];
        let inst = instances[it.instance];
        let s = world_sphere(it, inst);
        let drawn_last = history[i] != 0u;
        if (it.kind != 0u) {
            // Lines are drawn once, after the faces, and occlude nothing: no history, and what is not behind
            // the early pass's depth is drawn now.
            if ((inst.flags & FLAG_LINE_CULLED) != 0u && passes(it, inst, s) && !edge_small(it, inst, s) &&
                !((cf.params.y & 4u) != 0u && occluded(s))) {
                if (edge_far(inst, s)) {
                    emit_far(it, inst);
                    atomicAdd(&counters[6], 1u);
                    atomicAdd(&counters[7], LINE_CHUNK * 2u);
                } else {
                    emit_slot(it, inst, line_chunk_verts(inst));
                    atomicAdd(&counters[7], line_chunk_verts(inst));
                }
                atomicAdd(&counters[5], 1u);
            }
        } else if (!passes(it, inst, s)) {
            history[i] = 0u;
        } else if ((cf.params.y & 4u) != 0u && occluded(s)) {
            history[i] = 0u;
            atomicAdd(&wg_occluded, 1u);
        } else {
            let transparent = (inst.flags & FLAG_TRANSPARENT) != 0u;
            history[i] = select(1u, 0u, transparent); // transparent clusters never occlude, so never draw early
            if (!drawn_last || transparent) {
                emit_slot(it, inst, CLUSTER_VERTS);
                atomicAdd(&wg_clusters, 1u);
                atomicAdd(&wg_tris, it.triangles);
            }
        }
    }
    workgroupBarrier();
    if (lid.x == 0u) {
        let c = atomicLoad(&wg_clusters);
        if (c != 0u) {
            atomicAdd(&counters[2], c);
            atomicAdd(&counters[3], atomicLoad(&wg_tris));
        }
        let occ = atomicLoad(&wg_occluded);
        if (occ != 0u) {
            atomicAdd(&counters[4], occ);
        }
    }
}

// Depth pyramid. Level 0: the farthest sample of each pixel of the multisampled depth buffer.
@group(0) @binding(0) var depth_ms: texture_depth_multisampled_2d;
@group(0) @binding(1) var hzb_out0: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn hzb_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(hzb_out0);
    if (gid.x >= size.x || gid.y >= size.y) {
        return;
    }
    var d = 1.0; // reversed: the farthest is the least
    for (var s = 0u; s < textureNumSamples(depth_ms); s = s + 1u) {
        d = min(d, textureLoad(depth_ms, gid.xy, s));
    }
    textureStore(hzb_out0, gid.xy, vec4<f32>(d, 0.0, 0.0, 0.0));
}

// Level n from level n - 1: the farthest of each 2 x 2 block. Mip sizes round down, so the last texel of
// a row / column also takes the finer level's odd last row / column; the coarser level then still covers
// every pixel (a pixel p at level n lies in texel min(p >> n, size - 1)).
@group(0) @binding(0) var hzb_src: texture_2d<f32>;
@group(0) @binding(1) var hzb_dst: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn hzb_reduce(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(hzb_dst);
    if (gid.x >= size.x || gid.y >= size.y) {
        return;
    }
    let src = textureDimensions(hzb_src);
    let last = src - vec2<u32>(1u);
    let odd = (gid.xy == size - vec2<u32>(1u)) & ((src & vec2<u32>(1u)) == vec2<u32>(1u));
    let span = select(vec2<u32>(2u), vec2<u32>(3u), odd);
    var d = 1.0;
    for (var y = 0u; y < span.y; y = y + 1u) {
        for (var x = 0u; x < span.x; x = x + 1u) {
            d = min(d, textureLoad(hzb_src, min(gid.xy * 2u + vec2<u32>(x, y), last), 0).r);
        }
    }
    textureStore(hzb_dst, gid.xy, vec4<f32>(d, 0.0, 0.0, 0.0));
}
)WGSL";

} // namespace adacpp::render
