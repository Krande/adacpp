// WGSL for the ocean environment (effects.h OceanDesc; host side in ocean_gpu.cpp/.h).
//
// kOceanSimInitWGSL, kOceanSimEvolveWGSL, kOceanFftRowsWGSL, kOceanFftColsWGSL and kOceanFoamTexWGSL are
// ported with only mechanical changes (parameterising N/LOGN/CASCADES as {{N}}/{{LOGN}}/{{CASCADES}}, see
// ocean_gpu.cpp's expand()) from noniv/web-ocean's js/wgsl/sim.js. The simulation itself needs no axis
// swizzle: it runs on abstract 2D wavevectors and a vertical scalar; only kOceanSurfaceWGSL (new, not from
// web-ocean), which turns that simulation into a drawn surface, has to know the world is z-up rather than
// y-up, and does the swizzle once, at the point the displacement texture's channels become a world position
// (world.z = level + disp.y; see the comment above it). kOceanSurfaceWGSL's shading (the water body, sun
// glitter, foam) follows web-ocean's js/wgsl/ocean.js fragment shader's formulas, rewritten against this
// renderer's own Frame uniform and image-based-lighting group (shaders.h's `ibl`/`env_uv`) instead of
// web-ocean's own Hillaire-atmosphere cubemap and CDLOD instancing. kOceanCloudWGSL's clouds are its js/wgsl/sky.js's.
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
#pragma once

namespace adacpp::render::detail {

// Constants and pure functions every ocean compute shader needs, with no binding of its own: {{N}} is the
// per-cascade FFT resolution, substituted by ocean_gpu.cpp's expand(). The FFT passes (kOceanFftRowsWGSL /
// kOceanFftColsWGSL, via kOceanFftCoreWGSL) use only this -- they have no need of the Sim uniform below,
// so it is kept out of their group(0) binding(0), which they use for their own storage buffers instead.
inline constexpr const char *kOceanSimConstsWGSL = R"WGSL(
const N: u32 = {{N}}u;
const LOGN: u32 = {{LOGN}}u;
const PI: f32 = 3.14159265358979;
const GRAV: f32 = 9.81;
const SURF: f32 = 7.4e-5;

fn waveVec(x: u32, y: u32, L: f32) -> vec2<f32> {
  let nx = select(i32(x), i32(x) - i32(N), x >= N / 2u);
  let ny = select(i32(y), i32(y) - i32(N), y >= N / 2u);
  return vec2<f32>(f32(nx), f32(ny)) * (2.0 * PI / L);
}
fn omegaOf(k: f32) -> f32 { return sqrt(GRAV * k + SURF * k * k * k); }
fn dOmegaOf(k: f32) -> f32 { return (GRAV + 3.0 * SURF * k * k) / (2.0 * omegaOf(k)); }
fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
fn mulI(a: vec2<f32>) -> vec2<f32> { return vec2<f32>(-a.y, a.x); }
)WGSL";

// The spectrum uniform (one per simulated tier): cascade patch sizes/bounds, wind, swell, misc, time.
// Used by kOceanSimInitWGSL and kOceanSimEvolveWGSL only (see kOceanSimConstsWGSL's comment); its group(0)
// binding(0) leaves bindings 1.. for each shader's own buffers.
inline constexpr const char *kOceanSimUniformWGSL = R"WGSL(
struct Sim {
  L:          array<vec4<f32>, 2>, // patch size per cascade (m), index [c>>2][c&3]
  kMin:       array<vec4<f32>, 2>, // band-limit per cascade (1/m): 0 unless a coarser cascade covers it
  kMax:       array<vec4<f32>, 2>, // Nyquist wavenumber per cascade (1/m)
  wind:       vec4<f32>,  // U10 m/s, direction rad, fetch m, gamma
  swell:      vec4<f32>,  // Hs m, direction rad, peak omega, spreading exponent
  misc:       vec4<f32>,  // choppiness, short wave cut (m), loop period s, seed
  timeP:      vec4<f32>,  // time (looped), dt, foam gain, spectrum gain
};
@group(0) @binding(0) var<uniform> S: Sim;
)WGSL";

inline constexpr const char *kOceanNoiseWGSL = R"WGSL(
fn pcgHash(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn hashGrad(i: vec2<i32>) -> vec2<f32> {
  let h = pcgHash(u32(i.x) * 1664525u + pcgHash(u32(i.y) + 1013904223u));
  let a = f32(h) * (6.28318530718 / 4294967296.0);
  return vec2<f32>(cos(a), sin(a));
}
fn gnoise(p: vec2<f32>) -> f32 {
  let i = vec2<i32>(floor(p));
  let f = p - floor(p);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let a = dot(hashGrad(i), f);
  let b = dot(hashGrad(i + vec2<i32>(1, 0)), f - vec2<f32>(1.0, 0.0));
  let c = dot(hashGrad(i + vec2<i32>(0, 1)), f - vec2<f32>(0.0, 1.0));
  let d = dot(hashGrad(i + vec2<i32>(1, 1)), f - vec2<f32>(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}
fn pnoise(p: vec2<f32>, period: i32) -> f32 {
  let i = vec2<i32>(floor(p));
  let f = p - floor(p);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let i00 = (i % period + period) % period;
  let i10 = ((i + vec2<i32>(1, 0)) % period + period) % period;
  let i01 = ((i + vec2<i32>(0, 1)) % period + period) % period;
  let i11 = ((i + vec2<i32>(1, 1)) % period + period) % period;
  let a = dot(hashGrad(i00), f);
  let b = dot(hashGrad(i10), f - vec2<f32>(1.0, 0.0));
  let c = dot(hashGrad(i01), f - vec2<f32>(0.0, 1.0));
  let d = dot(hashGrad(i11), f - vec2<f32>(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}
fn pfbm(p: vec2<f32>, period: i32, oct: i32) -> f32 {
  var s = 0.0; var a = 0.5; var q = p; var per = period;
  for (var o = 0; o < oct; o++) {
    s += a * pnoise(q, per);
    q *= 2.0; per *= 2; a *= 0.5;
  }
  return s;
}
)WGSL";

// h0(k): the time-zero spectrum amplitude, one complex sample per wavevector per cascade (dispatched
// {{N}} x {{N}} x CASCADES, workgroup 16x16x1).
inline constexpr const char *kOceanSimInitWGSL = R"WGSL(
@group(0) @binding(1) var<storage, read_write> h0: array<vec4<f32>>;

fn rand01(s: u32) -> f32 { return (f32(pcgHash(s) >> 8u) + 0.5) / 16777216.0; }
fn gauss2(seed: u32) -> vec2<f32> {
  let u1 = rand01(seed * 2u + 17u);
  let u2 = rand01(seed * 2u + 18u + pcgHash(seed));
  let r = sqrt(-2.0 * log(u1));
  let a = 2.0 * PI * u2;
  return r * vec2<f32>(cos(a), sin(a));
}
fn wrapAngle(a: f32) -> f32 {
  var x = a;
  x = x - 2.0 * PI * floor((x + PI) / (2.0 * PI));
  return x;
}
fn jonswap(w: f32, wp: f32, alpha: f32, gamma: f32) -> f32 {
  let sigma = select(0.09, 0.07, w <= wp);
  let d = (w - wp) / (sigma * wp);
  let r = exp(-0.5 * d * d);
  let q = wp / w;
  let q2 = q * q;
  return alpha * GRAV * GRAV / (w * w * w * w * w) * exp(-1.25 * q2 * q2) * pow(gamma, r);
}
fn donelanBanner(theta: f32, w: f32, wp: f32) -> f32 {
  let ratio = w / wp;
  var beta: f32;
  if (ratio < 0.95) {
    beta = 2.61 * pow(ratio, 1.3);
  } else if (ratio < 1.6) {
    beta = 2.28 * pow(ratio, -1.3);
  } else {
    let eps = -0.4 + 0.8393 * exp(-0.567 * log(ratio * ratio));
    beta = pow(10.0, eps);
  }
  // sech and tanh, from exp(): what DXC makes of cosh() and tanh() comes out wrong on Windows' software adapter (a tanh
  // of 1.9), and wgpu takes DXC wherever it finds one on the PATH.
  let e = exp(clamp(beta * theta, -20.0, 20.0));
  let sech = 2.0 / (e + 1.0 / e);
  let th = 1.0 - 2.0 / (exp(2.0 * beta * PI) + 1.0);
  return beta / (2.0 * th) * sech * sech;
}
fn cosSpread(theta: f32, s: f32) -> f32 {
  let q = sqrt(s + 0.25) / (2.0 * sqrt(PI));
  return q * pow(abs(cos(theta * 0.5)), 2.0 * s);
}

fn spectrum(k: vec2<f32>) -> f32 {
  let kl = length(k);
  let w = omegaOf(kl);
  let theta = atan2(k.y, k.x);
  let U = S.wind.x;
  let F = S.wind.z;
  var Sw = 0.0;
  if (U > 0.1) {
    let alpha = 0.076 * pow(U * U / (F * GRAV), 0.22);
    let wp = 22.0 * pow(GRAV * GRAV / (U * F), 1.0 / 3.0);
    Sw = jonswap(w, wp, alpha, S.wind.w) * donelanBanner(wrapAngle(theta - S.wind.y), w, wp);
  }
  if (S.swell.x > 0.001) {
    let ws = S.swell.z;
    let gs = 6.0;
    let hs4 = S.swell.x * 0.25;
    let alphaS = hs4 * hs4 * 5.0 * ws * ws * ws * ws / (GRAV * GRAV) * (1.0 - 0.287 * log(gs));
    Sw += jonswap(w, ws, alphaS, gs) * cosSpread(wrapAngle(theta - S.swell.y), S.swell.w);
  }
  let sc = S.misc.y;
  Sw *= exp(-kl * kl * sc * sc);
  return Sw * dOmegaOf(kl) / kl * S.timeP.w;
}

fn amplitude(k: vec2<f32>, c: u32) -> f32 {
  let kl = length(k);
  if (kl < 1e-5 || kl < S.kMin[c >> 2u][c & 3u] || kl >= S.kMax[c >> 2u][c & 3u]) { return 0.0; }
  let dk = 2.0 * PI / S.L[c >> 2u][c & 3u];
  let g = select(1.0, select(0.85, 0.6, c == 5u), c >= 4u);
  return sqrt(max(spectrum(k), 0.0)) * dk * 0.5 * g;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let c = id.z;
  let L = S.L[c >> 2u][c & 3u];
  let k = waveVec(id.x, id.y, L);
  let mx = (N - id.x) % N;
  let my = (N - id.y) % N;
  let seed = u32(S.misc.w) * 7919u + c * 1000003u;
  let a = gauss2(seed + (id.y * N + id.x)) * amplitude(k, c);
  let b = gauss2(seed + (my * N + mx)) * amplitude(-k, c);
  h0[(c * N + id.y) * N + id.x] = vec4<f32>(a, b.x, -b.y);
}
)WGSL";

// h0 -> the spectrum at S.timeP.x (looped, quantised to the base frequency so the whole tile repeats every
// S.misc.z seconds), plus the slope-moment terms the surface shader needs for foam and glitter.
inline constexpr const char *kOceanSimEvolveWGSL = R"WGSL(
@group(0) @binding(1) var<storage, read> h0: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> specA: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> specB: array<vec4<f32>>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let c = id.z;
  let idx = (c * N + id.y) * N + id.x;
  let k = waveVec(id.x, id.y, S.L[c >> 2u][c & 3u]);
  let kl = length(k);
  if (kl < 1e-5) {
    specA[idx] = vec4<f32>(0.0);
    specB[idx] = vec4<f32>(0.0);
    return;
  }
  let w0 = 2.0 * PI / S.misc.z;
  let w = floor(omegaOf(kl) / w0) * w0;
  let ph = w * S.timeP.x;
  let e = vec2<f32>(cos(ph), sin(ph));
  let H0 = h0[idx];
  let h = cmul(H0.xy, vec2<f32>(e.x, -e.y)) + cmul(H0.zw, e);
  let ih = mulI(h);
  let lam = S.misc.x;
  let ik = 1.0 / kl;
  let Dx = ih * (lam * k.x * ik);
  let Dz = ih * (lam * k.y * ik);
  let jxz = h * (-lam * k.x * k.y * ik);
  let sx = ih * k.x;
  let sz = ih * k.y;
  let jxx = h * (-lam * k.x * k.x * ik);
  let jzz = h * (-lam * k.y * k.y * ik);
  specA[idx] = vec4<f32>(Dx + mulI(Dz), h + mulI(jxz));
  specB[idx] = vec4<f32>(sx + mulI(sz), jxx + mulI(jzz));
}
)WGSL";

inline constexpr const char *kOceanFftCoreWGSL = R"WGSL(
var<workgroup> wa: array<vec4<f32>, {{N}}>;
var<workgroup> wb: array<vec4<f32>, {{N}}>;
fn bitrev(i: u32) -> u32 { return reverseBits(i) >> (32u - LOGN); }
fn butterflies(t: u32) {
  for (var s = 0u; s < LOGN; s++) {
    let half = 1u << s;
    let pos = t & (half - 1u);
    let i0 = ((t >> s) << (s + 1u)) + pos;
    let i1 = i0 + half;
    let ang = PI * f32(pos) / f32(half);
    let w = vec2<f32>(cos(ang), sin(ang));
    let a0 = wa[i0]; let a1 = wa[i1];
    let b0 = wb[i0]; let b1 = wb[i1];
    let ta = vec4<f32>(cmul(a1.xy, w), cmul(a1.zw, w));
    let tb = vec4<f32>(cmul(b1.xy, w), cmul(b1.zw, w));
    wa[i0] = a0 + ta; wa[i1] = a0 - ta;
    wb[i0] = b0 + tb; wb[i1] = b0 - tb;
    workgroupBarrier();
  }
}
)WGSL";

// Row pass of the 2D inverse FFT (in place over shared memory, input already bit-reversed per row).
inline constexpr const char *kOceanFftRowsWGSL = R"WGSL(
@group(0) @binding(0) var<storage, read> inA: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> inB: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> outA: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> outB: array<vec4<f32>>;

@compute @workgroup_size({{N_HALF}})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let base = (wg.z * N + wg.x) * N;
  let e0 = t;
  let e1 = t + N / 2u;
  wa[bitrev(e0)] = inA[base + e0];
  wa[bitrev(e1)] = inA[base + e1];
  wb[bitrev(e0)] = inB[base + e0];
  wb[bitrev(e1)] = inB[base + e1];
  workgroupBarrier();
  butterflies(t);
  outA[base + e0] = wa[e0];
  outA[base + e1] = wa[e1];
  outB[base + e0] = wb[e0];
  outB[base + e1] = wb[e1];
}
)WGSL";

// Column pass + final assembly into the three per-cascade texture arrays the surface shader samples:
// displacement (world-offset xyz + the xz slope-moment cross term), the horizontal-plane slope
// derivatives + diagonal Jacobian terms, and the slope second moments (for foam / glitter statistics).
inline constexpr const char *kOceanFftColsWGSL = R"WGSL(
@group(0) @binding(0) var<storage, read> inA: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> inB: array<vec4<f32>>;
@group(0) @binding(2) var dispOut: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(3) var derivOut: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(4) var momOut: texture_storage_2d_array<rgba16float, write>;

fn emit(x: u32, y: u32, c: u32, a: vec4<f32>, b: vec4<f32>) {
  // a = (Dx, Dz, Dy, jxz): Dy (vertical, world z after the surface shader's swizzle) goes to channel 1 so
  // the surface shader can read disp.xyz as (world x offset, vertical offset, world y offset) uniformly.
  let p = vec2<u32>(x, y);
  textureStore(dispOut, p, c, vec4<f32>(a.x, a.z, a.y, a.w));
  textureStore(derivOut, p, c, b);
  textureStore(momOut, p, c, vec4<f32>(b.x * b.x, b.y * b.y, b.x * b.y, 0.0));
}

@compute @workgroup_size({{N_HALF}})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let x = wg.x;
  let c = wg.z;
  let e0 = t;
  let e1 = t + N / 2u;
  let i0 = (c * N + e0) * N + x;
  let i1 = (c * N + e1) * N + x;
  wa[bitrev(e0)] = inA[i0];
  wa[bitrev(e1)] = inA[i1];
  wb[bitrev(e0)] = inB[i0];
  wb[bitrev(e1)] = inB[i1];
  workgroupBarrier();
  butterflies(t);
  emit(x, e0, c, wa[e0], wb[e0]);
  emit(x, e1, c, wa[e1], wb[e1]);
}
)WGSL";

// A tileable foam micro-structure (R soft lumps; G fine wisps; B a web, highest on its threads, that closes to a sheet
// as less of it is asked for; A rows drawn out along x), built once at startup: what the surface shader breaks the foam
// up with.
inline constexpr const char *kOceanFoamMipWGSL = R"WGSL(
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(8, 8, 1) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let p = id.xy * 2u;
  textureStore(dst, id.xy, 0.25 * (textureLoad(src, p, 0) + textureLoad(src, p + vec2<u32>(1u, 0u), 0) +
                                   textureLoad(src, p + vec2<u32>(0u, 1u), 0) + textureLoad(src, p + vec2<u32>(1u, 1u), 0)));
}
)WGSL"; // half as large a copy of it
inline constexpr const char *kOceanFoamTexWGSL = R"WGSL(
@group(0) @binding(0) var dst: texture_storage_2d<rgba8unorm, write>;
const SIZE: f32 = 512.0;

fn h2(i: vec2<i32>, salt: u32) -> vec2<f32> {
  let h = pcgHash((u32(i.x) * 73856093u) ^ pcgHash(u32(i.y) * 19349663u + salt));
  let h2v = pcgHash(h + 0x9e3779b9u);
  return vec2<f32>(f32(h >> 8u), f32(h2v >> 8u)) / 16777216.0;
}
// 1 along the lines where the noise is 0, drawn out by the noise under it, falling off to both sides.
fn wisps(uv: vec2<f32>, period: i32, at: f32) -> f32 {
  let p = uv * f32(period) + at;
  let w = vec2<f32>(pfbm(p + 3.7, period, 4), pfbm(p + 9.1, period, 4));
  return exp(-7.0 * abs(pfbm(p + w * 1.6, period, 5)));
}
// 1 on the borders between cells of all sizes, falling to 0 inside them.
fn web(uv: vec2<f32>, period: i32, salt: u32) -> f32 {
  let w = vec2<f32>(pfbm(uv * f32(period), period, 4), pfbm(uv * f32(period) + 11.0, period, 4));
  let p = uv * f32(period) + w * 1.1;
  let ip = vec2<i32>(floor(p));
  let fp = p - floor(p);
  var a = 9.0;
  var b = 9.0;
  for (var j = -1; j <= 1; j++) {
    for (var i = -1; i <= 1; i++) {
      let o = vec2<i32>(i, j);
      let d = length(vec2<f32>(o) + h2(((ip + o) % period + period) % period, salt) - fp);
      if (d < a) { b = a; a = d; } else { b = min(b, d); }
    }
  }
  return 1.0 - smoothstep(0.0, 0.6, b - a);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let uv = (vec2<f32>(id.xy) + 0.5) / SIZE;
  let w1 = vec2<f32>(pfbm(uv * 5.0, 5, 3), pfbm(uv * 5.0 + vec2<f32>(3.7, 9.1), 5, 3));
  let lumps = 0.5 + 0.95 * pfbm(uv * 6.0 + w1 * 1.2, 6, 6);
  let fine = 0.6 * wisps(uv, 7, 0.0) + 0.4 * wisps(uv, 17, 31.0);
  let threads = max(web(uv, 8, 71u), 0.9 * web(uv, 19, 83u)) * (0.72 + 0.45 * pfbm(uv * 9.0 + 5.0, 9, 4));
  let rows = pfbm(uv * vec2<f32>(3.0, 18.0) + w1 * 0.35, 3, 5);
  let streak = 1.0 - smoothstep(0.0, 0.45, abs(rows));
  textureStore(dst, id.xy, clamp(vec4<f32>(lumps, fine, threads, streak), vec4<f32>(0.0), vec4<f32>(1.0)));
}
)WGSL";

// What every ocean draw shares: the bindings, and the optics of the water. Frame/env_uv/env_spec/env_irr
// mirror shaders.h exactly (same buffer, same group 2 -- see the comment above OceanUniform in ocean_gpu.h
// for why this must stay in step with it), so the ocean reads this renderer's own image-based lighting
// instead of web-ocean's Hillaire sky cubemap.
inline constexpr const char *kOceanCommonWGSL = R"WGSL(
struct Frame {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    light_dir: vec4<f32>,
    params: vec4<f32>,
    clip_info: vec4<u32>,
    clip: array<vec4<f32>, 6>,
    cap_color: vec4<f32>,
    fx: vec4<f32>,
    fx_info: vec4<u32>,
    env_rot: array<vec4<f32>, 3>,
};
@group(0) @binding(0) var<uniform> F: Frame;
const PI: f32 = 3.14159265358979;

struct OceanU {
  center:    vec4<f32>,  // grid centre.xy, level_z, time
  windDir:   vec4<f32>,  // wind direction (unit, world xy), swell direction (unit, world xy)
  water:     vec4<f32>,  // water_color.rgb, opacity
  cascL:     array<vec4<f32>, 2>,
  cascInvL:  array<vec4<f32>, 2>,
  misc:      vec4<f32>,  // cascades, radius, unresolved roughness, foam_gain
  sun:       vec4<f32>,  // fx::ocean_sun_direction(), world xyz (unit), w: the horizon / misc.y
  ext:       vec4<f32>,  // fx::ocean_extinction() (1/m, linear RGB), w: 1 = see-through water
  cut:       vec4<f32>,  // the cutaway: normal.xy (to the viewer), the camera's distance to it, w: 1 = on
  bed:       vec4<f32>,  // the seabed's z
  foot:      vec4<f32>,  // the footprint mask's square: min.xy, 1 / size, w: 1 = there is one
  grid:      vec4<f32>,  // the drawn grid (grid_mesh()): H, k, k / rings, 2 pi / spokes
  px:        vec4<f32>,  // a pixel in metres: per metre of distance (perspective), or as it is (orthographic)
  fwd:       vec4<f32>,  // the view direction (unit), w: 1 = orthographic
  clip_to_rel: mat4x4<f32>, // NDC -> world, relative to the camera position (so no precision is lost)
  shadow_vp: mat4x4<f32>,   // world -> the sun's view of the model (shadowTex; not reversed)
  shadow:    vec4<f32>,  // 1 = on, how much of the sun it takes away, 1 / its width, 1 / its depth (1/m)
  box_lo:    vec4<f32>,  // the model's bounds, world; lo.x > hi.x: no model
  box_hi:    vec4<f32>,
  cloud:     vec4<f32>,  // cloudShade's square: min.xy (m), 1 / size, w: 1 = there are clouds
  line:      vec4<f32>,  // lineTex's square: min.xy (m), 1 / size, w: how much foam there is on it
  waves:     vec4<f32>,  // significant wave height (m), y: how far a wave folds (its Jacobian) when it breaks,
                         // z: how much old foam the wind leaves on the sea (0..1), w: how far one sees in the air (m)
};
@group(1) @binding(0) var<uniform> U: OceanU;
@group(1) @binding(1) var dispTex: texture_2d_array<f32>;
@group(1) @binding(2) var derivTex: texture_2d_array<f32>;
@group(1) @binding(3) var momTex: texture_2d_array<f32>;
@group(1) @binding(4) var foamTex: texture_2d<f32>;
@group(1) @binding(5) var sampR: sampler;
@group(1) @binding(6) var footTex: texture_2d<f32>;
@group(1) @binding(7) var shadowTex: texture_depth_2d;
@group(1) @binding(8) var shadowSamp: sampler_comparison;
@group(1) @binding(9) var cloudDome: texture_2d<f32>;  // kOceanCloudPassWGSL
@group(1) @binding(10) var cloudShade: texture_2d<f32>;
@group(1) @binding(11) var lineTex: texture_2d<f32>;   // kOceanWaterlineWGSL

// Image-based lighting (effects_gpu.h's Environment, shared with the main pipeline's group 2 -- the
// SAME slot number, and the same bind group object; see ocean_gpu.h's constructor comment for why):
// sampler, prefiltered radiance, irradiance. binding(3) (the split-sum BRDF table) is part of the same
// layout but not declared here -- the ocean's water shading uses plain Schlick Fresnel terms instead, not
// the split-sum metal/dielectric BRDF the model's surfaces do.
@group(2) @binding(0) var env_samp: sampler;
@group(2) @binding(1) var env_spec: texture_2d<f32>;
@group(2) @binding(2) var env_irr: texture_2d<f32>;

// The drawn scene as the water sees it (group 3, the ocean's own; ocean_gpu.h's OceanReflection and
// OceanScene). `reflect_tex` is the model mirrored in the still water, as the frame's own camera sees that,
// and `reflect_depth` its depth (multisampled). They are always bound to something valid (the real reflection,
// or a 1x1 dummy, alpha 0 and depth 0, while it is off): its own alpha IS the reflection's silhouette, 0 outside
// it falls back to the sky/IBL term with no separate flag. `scene_tex` is the opaque model resolved,
// `scene_depth` its depth, still multisampled (the ocean pass has that same depth attached read-only).
@group(3) @binding(0) var reflect_depth: texture_depth_multisampled_2d;
@group(3) @binding(1) var reflect_tex: texture_2d<f32>;
@group(3) @binding(2) var clamp_samp: sampler;
@group(3) @binding(3) var scene_tex: texture_2d<f32>;
@group(3) @binding(4) var scene_depth: texture_depth_multisampled_2d;

const FX_LINEAR: u32 = 1u;
const FAR: f32 = 1e5;         // metres: the "scene point" where nothing was drawn
const WATER_ETA: f32 = 0.752; // 1 / 1.33

// The scene copy and the reflection hold what the model's own shader wrote: linear light in the HDR target,
// sRGB-encoded without it (shaders.h's fs_main). The water works in linear light and writes the same way.
fn from_target(c: vec3<f32>) -> vec3<f32> {
  if ((F.fx_info.y & FX_LINEAR) != 0u) { return c; }
  let v = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
  return select(pow((v + 0.055) / 1.055, vec3<f32>(2.4)), v / 12.92, v <= vec3<f32>(0.04045));
}
fn to_target(c: vec3<f32>) -> vec3<f32> {
  if ((F.fx_info.y & FX_LINEAR) != 0u) { return c; }
  let v = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
  return select(1.055 * pow(v, vec3<f32>(1.0 / 2.4)) - 0.055, v * 12.92, v <= vec3<f32>(0.0031308));
}

// The camera's far plane may be close behind the model, but the water and the seabed go on to the horizon: from
// about there on their depth is BEYOND over the distance ahead (metres), which stays in order, stays over 0 and
// can be read back.
const BEYOND: f32 = 1e-4;
fn ahead(rel: vec3<f32>) -> f32 { return max(dot(rel, U.fwd.xyz), 1.0); }

// Camera-relative world position <-> the main target's uv.
fn rel_at(uv: vec2<f32>, depth: f32) -> vec3<f32> {
  let h = U.clip_to_rel * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
  let p = h.xyz / h.w;
  if (depth <= 0.0 || depth > BEYOND || depth * ahead(p) > BEYOND) { return p; }
  let dist = BEYOND / depth;
  return select(p * (dist / ahead(p)), p + U.fwd.xyz * (dist - ahead(p)), U.fwd.w > 0.5);
}
fn uv_of(rel: vec3<f32>) -> vec2<f32> {
  let c = F.view_proj * vec4<f32>(rel + F.cam_pos.xyz, 1.0);
  return c.xy / max(c.w, 1e-5) * vec2<f32>(0.5, -0.5) + 0.5;
}

// What is left of a colour after `len` metres of water with the thing `drop` metres under the surface: the
// light out to the eye, and (less, it comes from the whole sky) the daylight down to it.
const DOWN: f32 = 0.25;
fn water_transmission(len: f32, drop: f32) -> vec3<f32> {
  return exp(-U.ext.rgb * (len + DOWN * max(drop, 0.0)));
}

fn env_uv(d: vec3<f32>) -> vec2<f32> {
  let e = normalize(vec3<f32>(dot(F.env_rot[0].xyz, d), dot(F.env_rot[1].xyz, d), dot(F.env_rot[2].xyz, d)));
  return vec2<f32>(atan2(e.x, -e.z) / (2.0 * PI) + 0.5, acos(clamp(e.y, -1.0, 1.0)) / PI);
}
// The sky along `d` (its z over 0), with its clouds.
fn sky_at(d: vec3<f32>) -> vec3<f32> {
  let c = textureSampleLevel(env_spec, env_samp, env_uv(d), 0.0).rgb;
  if (U.cloud.w < 0.5) { return c; }
  let u = normalize(d);
  let cloud = textureSampleLevel(cloudDome, sampR, u.xy / (1.0 + max(u.z, 0.0)) * 0.5 + 0.5, 0.0);
  return c * (1.0 - cloud.a) + cloud.rgb;
}
fn sky_light(n: vec3<f32>) -> vec3<f32> {
  return textureSampleLevel(env_irr, env_samp, env_uv(n), 0.0).rgb / PI;
}
fn sun_light() -> f32 { return max(U.sun.z, 0.0) * 3.0 + 0.3; }

// How much of the sun the clouds let through to the water point `xy` (world): all of it outside their image.
fn cloud_reach(xy: vec2<f32>) -> f32 {
  if (U.cloud.w < 0.5) { return 1.0; }
  let uv = (xy - U.cloud.xy) * U.cloud.z;
  let in2 = min(uv, 1.0 - uv);
  let inside = clamp(min(in2.x, in2.y) * 8.0, 0.0, 1.0);
  return mix(1.0, textureSampleLevel(cloudShade, sampR, uv, 0.0).r, inside);
}

// How much of the sun reaches the camera-relative point `rel`, past the model and the clouds: 1 = all of it. `soft` is how far
// (metres) the light around it is mixed in, at `taps` points. Below the surface the sun's rays are taken to go straight on: what
// stands in the water then casts its shadow from its own foot, and lines up with the shadows on the steel.
fn sun_reach(rel: vec3<f32>, soft: f32, taps: i32) -> f32 {
  return model_reach(rel, soft, taps) * cloud_reach(rel.xy + F.cam_pos.xy);
}
fn model_reach(rel: vec3<f32>, soft: f32, taps: i32) -> f32 {
  if (U.shadow.x < 0.5) { return 1.0; }
  let c = U.shadow_vp * vec4<f32>(rel + F.cam_pos.xyz, 1.0);
  if (any(abs(c.xy) >= vec2<f32>(1.0)) || c.z <= 0.0) { return 1.0; }
  let uv = c.xy * vec2<f32>(0.5, -0.5) + 0.5;
  let r = max(soft * U.shadow.z, 1.2 / f32(textureDimensions(shadowTex).x));
  let depth = clamp(c.z - 0.1 * U.shadow.w, 0.0, 1.0); // behind it all: still in the shadow of what is there
  var lit = 0.0;
  for (var i = 0; i < taps; i++) {
    let a = f32(i) * 2.399963;
    let o = vec2<f32>(cos(a), sin(a)) * r * sqrt((f32(i) + 0.5) / f32(taps));
    lit += textureSampleCompareLevel(shadowTex, shadowSamp, uv + o, depth);
  }
  return mix(1.0, lit / f32(taps), U.shadow.y);
}

// The colour deep water settles to, seen from above with the surface normal `n`; `lit` of the sun reaches it.
// What keeps the sun off keeps a little of the sky off too, but the sunlit water around still shines into it.
fn water_body(n: vec3<f32>, lit: f32) -> vec3<f32> {
  let sun = sun_light() * max(U.sun.z, 0.0) * 0.8 * mix(0.09, 1.0, lit);
  let c = U.water.rgb * (sky_light(n) * 1.6 * mix(0.9, 1.0, lit) + sun);
  return mix(vec3<f32>(dot(c, vec3<f32>(0.2126, 0.7152, 0.0722))), c, 0.85); // what floats in it is grey
}

// A camera-relative point's distance to the cutaway plane: > 0 on the viewer's side, where the water is gone.
fn cut_side(rel: vec3<f32>) -> f32 { return dot(U.cut.xy, rel.xy) + U.cut.z; }

// The view ray through `uv`: where it starts (camera-relative) and its direction.
struct Ray { o: vec3<f32>, d: vec3<f32> };
fn view_ray(uv: vec2<f32>) -> Ray {
  let near = rel_at(uv, 1.0);
  if (U.fwd.w > 0.5) { return Ray(near, U.fwd.xyz); }
  return Ray(vec3<f32>(0.0), normalize(near));
}
// A pixel's size in metres at the camera-relative point `rel`.
fn pixel_at(rel: vec3<f32>) -> f32 { return U.px.x * max(dot(rel, U.fwd.xyz), 0.0) + U.px.y; }
// The metres of sea a pixel at `rel` covers along the view direction `dir`, 0 where that is no more than a few.
fn wide_pixel(rel: vec3<f32>, dir: vec3<f32>) -> f32 {
  let m = pixel_at(rel) / max(-dir.z, 1e-3);
  return m * smoothstep(2.0, 10.0, m);
}
fn depth_of(rel: vec3<f32>) -> f32 {
  let c = F.view_proj * vec4<f32>(rel + F.cam_pos.xyz, 1.0);
  return clamp(c.z / max(c.w, 1e-6), BEYOND / ahead(rel), 1.0);
}
// An oversized triangle over the whole target.
fn screen_corner(i: u32) -> vec4<f32> {
  return vec4<f32>(vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0, 0.0, 1.0);
}

// The earth's curve: how far the still sea has dropped `r` metres out. Not with the water cut open, which is a
// look at a flat piece of it, nor in an orthographic view, which has no horizon.
const EARTH: f32 = 6.371e6;
fn curved() -> bool { return U.fwd.w < 0.5 && U.cut.w < 0.5; }
fn earth_drop(r: f32) -> f32 { return select(0.0, r * r / (2.0 * EARTH), curved()); }

// How far apart the drawn grid's vertices stand at `xy`.
fn grid_cell(xy: vec2<f32>) -> f32 {
  let r = distance(xy, U.center.xy);
  return max(U.grid.z * sqrt(U.grid.x * U.grid.x + r * r), U.grid.w * r);
}
// The displacement of the surface point that rests at `xy`, summed over the cascades whose waves a grid of
// `cell` metres can carry: a finer one would only make the vertices jump about as the grid moves.
fn surface_disp(xy: vec2<f32>, cell: f32) -> vec3<f32> {
  var d = vec3<f32>(0.0);
  let n = f32(textureDimensions(dispTex).x);
  for (var c = 0u; c < {{CASCADES}}u; c++) {
    var longest = 60.0; // metres: the waves that matter in the first cascade
    if (c > 0u) { longest = 2.0 * U.cascL[(c - 1u) >> 2u][(c - 1u) & 3u] / n; }
    let w = 1.0 - smoothstep(0.35 * longest, 0.8 * longest, cell);
    if (w > 0.0) { d += w * textureSampleLevel(dispTex, sampR, xy * U.cascInvL[c >> 2u][c & 3u], c, 0.0).xyz; }
  }
  return d;
}
// How far the water at the world point `p` stands over (or under) the free wave of the height `h` because the model is
// in its way (kOceanWaterlineWGSL's w): it is a crest that piles up, and a crest that is missed behind.
fn pile_at(p: vec2<f32>) -> f32 {
  let uv = (p - U.line.xy) * U.line.z;
  if (U.line.w <= 0.0 || any(uv <= vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) { return 0.0; }
  let b = textureSampleLevel(lineTex, sampR, vec2<f32>(uv.x, 1.0 - uv.y), 0.0).w;
  return min(U.line.w, 1.0) * select(0.35, 0.42, b > 0.0) * b;
}
fn pushed(h: f32) -> f32 { let c = h + 0.3 * U.waves.x; return 0.5 * (c + sqrt(c * c + 0.02 * U.waves.x * U.waves.x)); }
// The height of the surface over its still level above the world point `p`: the point that has moved there.
fn surface_height(p: vec2<f32>) -> f32 {
  let cell = grid_cell(p);
  var d = surface_disp(p, cell);
  for (var i = 0; i < 3; i++) { d = surface_disp(p - d.xz, cell); }
  return d.y + pile_at(p) * pushed(d.y);
}

)WGSL";

// The drawn surface: a single camera-centred polar grid (ocean_gpu.cpp's grid_mesh()), its cells about the
// same size on the screen near and far (a continuous, seamless stand-in for web-ocean's CDLOD quadtree),
// displaced by summing every cascade's FFT output. Follows kOceanCommonWGSL.
inline constexpr const char *kOceanSurfaceWGSL = R"WGSL(
struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) rel: vec3<f32>,
  @location(1) xy: vec2<f32>,
  @location(2) height: f32,
  @location(3) free: f32, // what it would be without the model
};

// `at`: a direction, and how far out along it (0..1, then on to 2 at the horizon; ocean_gpu.cpp's grid_mesh()).
@vertex fn vs(@location(0) at: vec3<f32>) -> VSOut {
  let e = exp(U.grid.y * min(at.z, 1.0));
  let r = U.grid.x * 0.5 * (e - 1.0 / e) * pow(U.sun.w, max(at.z - 1.0, 0.0)); // H sinh(k u); see donelanBanner()
  let xy = at.xy * r + U.center.xy;
  var disp = surface_disp(xy, grid_cell(xy));
  let free = disp.y;
  disp.y += pile_at(xy + disp.xz) * pushed(free);
  var o: VSOut;
  // world.xy: horizontal + the two horizontal FFT offsets (disp.x, disp.z); world.z: still-water level +
  // the vertical offset (disp.y) -- the one swizzle the simulation's output needs for a z-up world.
  let world = vec3<f32>(xy.x + disp.x, xy.y + disp.z, U.center.z + disp.y - earth_drop(r));
  // o.rel (camera-relative) is for the fragment shader's distance/view-vector only (fresnelWater, the
  // sun-glitter term): F.view_proj already carries the camera's own translation (every other shader in
  // this renderer projects the ABSOLUTE world position, e.g. shaders.h's `frame.view_proj * vec4(world,
  // 1.0)` -- see its own frame.cam_pos uses, all for lighting, never for the clip position), so applying
  // it a second time here, to o.rel instead of world, shifted the whole surface by -cam_pos in world
  // space every frame: invisible against an empty background (nothing
  // there competes for depth), but silently wrong depth everywhere, including against water level
  // changes bigger than the camera-height error happened to hide.
  o.rel = world - F.cam_pos.xyz;
  o.pos = F.view_proj * vec4<f32>(world, 1.0);
  o.pos.z = max(o.pos.z, BEYOND * o.pos.w / ahead(o.rel));
  o.xy = xy;
  o.height = disp.y;
  o.free = free;
  return o;
}

fn fresnelWater(c: f32) -> f32 {
  let x = 1.0 - clamp(c, 0.0, 1.0);
  let x2 = x * x;
  return 0.02 + 0.98 * x2 * x2 * x;
}

// The same seen by a pixel that waves too small for it make rough, `v` the variance of their slopes along the view:
// they turn to the eye, so the sea never gets to be a mirror far off (Bruneton et al. 2010).
fn fresnel_rough(c: f32, v: f32) -> f32 {
  let s = sqrt(v);
  return 0.02 + 0.98 * pow(1.0 - clamp(c, 0.0, 1.0), 5.0 * exp(-2.69 * s)) / (1.0 + 22.7 * s * sqrt(s));
}

// What breaks the foam up, 0..1: lumps of some metres down to wisps of a hand's width.
fn foamPattern(xy: vec2<f32>, t: f32) -> f32 {
  let drift = vec2<f32>(0.013, 0.0) * t;
  let bend = textureSample(foamTex, sampR, xy * 0.031).rg - 0.5;
  let a = textureSample(foamTex, sampR, xy * 0.043 + 0.2 * drift).r;
  let b = textureSample(foamTex, sampR, vec2<f32>(xy.y, -xy.x) * 0.17 + bend * 0.2 + drift).r;
  let c = textureSample(foamTex, sampR, xy * 0.12 + bend * 0.3).g;
  let d = textureSample(foamTex, sampR, vec2<f32>(xy.y, -xy.x) * 0.47 + bend * 0.5).g;
  return 0.34 * a + 0.24 * b + 0.25 * c + 0.17 * d;
}

// The web that foam turns into as it gets old, drawn out along the wind the more there is of it.
fn foam_web(xy: vec2<f32>, t: f32) -> f32 {
  let w = U.windDir.xy;
  let p = vec2<f32>(dot(xy, w), dot(xy, vec2<f32>(-w.y, w.x))) * vec2<f32>(mix(1.0, 0.5, U.waves.z), 1.0);
  let bend = textureSample(foamTex, sampR, p * 0.017 + vec2<f32>(0.002, 0.0) * t).rg - 0.5;
  let a = textureSample(foamTex, sampR, p * 0.055 + bend * 0.09).b;
  let b = textureSample(foamTex, sampR, vec2<f32>(p.y, -p.x) * 0.21 + bend * 0.2 + vec2<f32>(0.004, 0.007) * t).b;
  let c = textureSample(foamTex, sampR, p * 0.6 + bend * 0.3).g;
  return max(a, b * (0.35 + 0.55 * a)) * (0.55 + 0.6 * c);
}

const SURFACE_LOSS: f32 = 0.75; // light spreads out as it leaves water: what is under it looks darker

// The light that comes up through the surface at `s` (camera-relative) along the view direction `dir`: the
// scene behind it, refracted by the wave slope `sl`, faded over the way through the water into the water's
// own colour `body`. `frag` is the fragment's position; the scene's depth samples in front of it are not
// under water, so a refracted lookup that lands on one is dropped for the straight one -- else a leg above
// the surface smears into the water behind it.
fn see_through(frag: vec4<f32>, s: vec3<f32>, dir: vec3<f32>, sl: vec2<f32>, body: vec3<f32>) -> vec3<f32> {
  let size = vec2<f32>(textureDimensions(scene_depth));
  let uv0 = frag.xy / size;
  // Straight on, to know how much water there is to bend the ray in.
  var at = FAR;
  let d0 = textureLoad(scene_depth, vec2<i32>(frag.xy), 0);
  if (d0 > 0.0 && d0 <= frag.z) { at = dot(rel_at(uv0, d0) - s, dir); }
  // Twice: what the bent ray finds may be nearer than what is straight behind, and then bends it less (or a
  // leg spreads sideways into the water next to it where it goes through the surface). From 3 m on it is always
  // bent the same: were it not, the outline of a member would be torn where the water behind it begins.
  var uv = uv0;
  var bend = 0.0; // the metres of water `uv` is bent for
  for (var i = 0; i < 2; i++) {
    bend = clamp(at, 0.0, 3.0);
    let bent = uv_of(s + vec3<f32>(sl * 0.5 * bend, 0.0));
    if (any(bent <= vec2<f32>(0.0)) || any(bent >= vec2<f32>(1.0))) { uv = uv0; bend = 0.0; break; }
    uv = bent;
    let d = textureLoad(scene_depth, vec2<i32>(uv * size), 0);
    if (d <= 0.0) { continue; }
    let p = rel_at(uv, d) - s;
    if (d > frag.z || p.z > 0.0) { uv = uv0; bend = 0.0; break; }
    at = min(at, length(p));
  }
  // The four texels around it, filtered by hand: the scene copy is resolved, so one on the outline of something
  // in front of the water holds that colour too, and is left out; and one on the outline of a member with
  // nothing behind it holds the backdrop's, so it gives its share of the member but not its colour. What is much
  // nearer than the ray was bent for does not belong here: it would be a dotted line beside its member.
  let corner = uv * size - 0.5;
  let base = vec2<i32>(floor(corner));
  let last = vec2<i32>(size) - 1;
  var q = array<vec2<i32>, 4>();
  var d = array<f32, 4>();
  var any_scene = false;
  for (var j = 0; j < 4; j++) {
    q[j] = clamp(base + vec2<i32>(j & 1, j >> 1u), vec2<i32>(0), last);
    d[j] = textureLoad(scene_depth, q[j], 0);
    any_scene = any_scene || (d[j] > 0.0 && d[j] <= frag.z);
  }
  if (!any_scene) { return body; }
  // The refracted ray goes down more steeply than the straight one the scene was drawn along: the water in
  // front of a point `drop` below the surface is shorter than the straight distance to it.
  let cosr = sqrt(1.0 - (1.0 - dir.z * dir.z) * WATER_ETA * WATER_ETA);
  let f = fract(corner);
  var scene = vec4<f32>(0.0);
  var trans = vec3<f32>(0.0);
  var sum = 0.0;
  for (var j = 0; j < 4; j++) {
    var share = f32(d[j] > 0.0);
    var clear = d[j] <= frag.z;
    for (var k = 1; k < 4 && clear; k++) {
      let dk = textureLoad(scene_depth, q[j], k);
      clear = dk <= frag.z;
      share += f32(dk > 0.0);
    }
    if (!clear) { continue; }
    let w = mix(1.0 - f.x, f.x, f32(j & 1)) * mix(1.0 - f.y, f.y, f32(j >> 1u)) + 1e-4;
    if (d[j] <= 0.0) { sum += w; continue; }
    let p = rel_at(uv, d[j]) - s;
    let geo = length(p);
    if (geo < 0.6 * bend) { continue; }
    sum += w;
    let drop = max(-p.z, 0.0);
    let len = mix(geo, min(drop / cosr, geo), smoothstep(0.0, 0.5, drop));
    trans += w * 0.25 * share * water_transmission(len, drop);
    scene += w * select(0.01, 1.0, share == 4.0) * vec4<f32>(from_target(textureLoad(scene_tex, q[j], 0).rgb), 1.0);
  }
  if (scene.w == 0.0) { return body; }
  trans /= sum;
  // Where one pixel covers many metres of sea the depth samples in it are too far apart to tell how much water
  // there is, but all there is to see is the seabed, and that depth is known.
  let bed = max(U.center.z - U.bed.x, 0.0);
  let wide = min(0.1 * wide_pixel(s, dir), 1.0);
  trans = mix(trans, water_transmission(bed / cosr, bed), wide);
  return scene.rgb / scene.w * SURFACE_LOSS * trans + body * (1.0 - trans);
}

// The reflection of the model at the water point `s` (camera-relative), premultiplied, a = its share: along the
// ray the wave slope `sl` really mirrors the view to, so its image is pulled about more the further the steel is
// from the water: a leg wavers at its foot and breaks up at the top. The slopes too small to see, their variance
// `rough`, blur it along the view, and so do a long way more than across it, as on real water.
fn mirrored_model(s: vec3<f32>, V: vec3<f32>, sl: vec2<f32>, rough: f32) -> vec4<f32> {
  let size = vec2<f32>(textureDimensions(reflect_depth));
  if (size.x < 2.0 || U.box_lo.x > U.box_hi.x) { return vec4<f32>(0.0); }
  var up = reflect(-V, normalize(vec3<f32>(-sl, 1.0)));
  up = normalize(vec3<f32>(up.xy, max(up.z, 0.02)));
  // Where the ray is near the model at all: nowhere, for most of the sea.
  let wide = 0.5 + 0.02 * length(s);
  let inv = 1.0 / select(up, vec3<f32>(1e-5), abs(up) < vec3<f32>(1e-5));
  let a = (U.box_lo.xyz - F.cam_pos.xyz - wide - s) * inv;
  let b = (U.box_hi.xyz - F.cam_pos.xyz + wide - s) * inv;
  let far3 = max(a, b);
  let near3 = min(a, b);
  let t0 = max(max(near3.x, near3.y), max(near3.z, 0.0));
  let t1 = min(far3.x, min(far3.y, far3.z));
  if (t1 <= t0) { return vec4<f32>(0.0); }

  // From here on in the mirrored world, which is what was drawn: the ray goes down from the mirrored point.
  let level = U.center.z - F.cam_pos.z;
  let o = vec3<f32>(s.xy, 2.0 * level - s.z);
  // How far away what it meets is: where a step along it comes closest to what is drawn there.
  let steps = 8;
  let stride = (t1 - t0) / f32(steps);
  var at = 0.5 * (t0 + t1);
  var best = FAR;
  for (var i = 0; i < steps; i++) {
    let t = t0 + (f32(i) + 0.5) * stride;
    let q = o + vec3<f32>(up.xy, -up.z) * t;
    let uv = uv_of(q);
    if (any(uv <= vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) { continue; }
    let d = textureLoad(reflect_depth, vec2<i32>(uv * size), 0);
    if (d <= 0.0) { continue; }
    let off = length(rel_at(uv, d) - q);
    if (off < best) { best = off; at = clamp(length(rel_at(uv, d) - o), t0, t1); }
    if (best < 0.6 * stride) { break; }
  }
  for (var i = 0; i < 2; i++) {
    let uv = uv_of(o + vec3<f32>(up.xy, -up.z) * at);
    if (any(uv <= vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) { break; }
    let d = textureLoad(reflect_depth, vec2<i32>(uv * size), 0);
    if (d > 0.0) { at = clamp(length(rel_at(uv, d) - o), t0, t1); }
  }
  let along = V.xy / max(length(V.xy), 1e-3) * sqrt(rough);
  var sum = vec4<f32>(0.0);
  for (var i = 0; i < 5; i++) {
    let k = (f32(i) - 2.0) * 0.7;
    var r = reflect(-V, normalize(vec3<f32>(-sl + along * k, 1.0)));
    r = normalize(vec3<f32>(r.xy, max(r.z, 0.01)));
    let uv = uv_of(o + vec3<f32>(r.xy, -r.z) * at);
    if (any(uv <= vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) { continue; }
    let c = textureSampleLevel(reflect_tex, clamp_samp, uv, 0.0);
    sum += exp(-0.5 * k * k) * vec4<f32>(from_target(c.rgb / max(c.a, 1e-3)) * c.a, c.a);
  }
  return sum / 3.0014; // the sum of the weights
}

)WGSL"
                                                 R"WGSL(
// The foam where the waves break on the model, at the world point `xy` with the water `height` over its level: the
// fresh foam against the steel, most of it as a crest goes by (x), and the web of old foam it leaves around the model
// and that drifts away in the lee (y).
fn wash(xy: vec2<f32>, height: f32) -> vec2<f32> {
  let uv = (xy - U.line.xy) * U.line.z;
  if (U.line.w <= 0.0 || any(uv <= vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) { return vec2<f32>(0.0); }
  let m = textureSampleLevel(lineTex, sampR, vec2<f32>(uv.x, 1.0 - uv.y), 0.0).rgb; // drawn with +y up
  let crest = clamp(0.5 + height / max(U.waves.x, 0.2), 0.0, 1.2);
  let patches = textureSampleLevel(foamTex, sampR, xy * 0.013 - U.windDir.xy * U.center.w * 0.004, 0.0).r;
  let old = (m.x * 0.2 + m.y * 1.1 + m.z * 0.5) * (0.6 + 0.6 * patches);
  return U.line.w * vec2<f32>(min(m.x * (0.55 + 0.65 * crest) + m.y * 0.15 * crest, 1.15), min(old, 0.65));
}

// The foam a wave left at `xy` when it broke there: the wave is that much further along the wind by now, and what it
// left has thinned out since. Not kept anywhere, only read off the waves as they are.
fn left_behind(xy: vec2<f32>) -> f32 {
  var foam = 0.0;
  for (var i = 1; i <= 5; i++) {
    let d = f32(i * i) * 1.6 + 1.0;
    var jx = 1.0;
    var jz = 1.0;
    for (var c = 0u; c < {{CASCADES}}u; c++) {
      let dv = textureSampleLevel(derivTex, sampR, (xy + U.windDir.xy * d) * U.cascInvL[c >> 2u][c & 3u], c, 1.0);
      jx += dv.z;
      jz += dv.w;
    }
    foam = max(foam, clamp((U.waves.y - jx * jz) * 3.0, 0.0, 1.0) * exp(-d / 26.0));
  }
  return foam;
}

@fragment fn fs(in: VSOut, @builtin(front_facing) from_above: bool) -> @location(0) vec4<f32> {
  let xy = in.xy;
  // The cutaway takes the surface away on the viewer's side. From below it is the volume (kOceanVolumeWGSL)
  // that shows it, except in the one view that has none: orthographic, not cut.
  let side = cut_side(in.rel);
  let edge = clamp(0.5 - side / max(fwidth(side), 1e-5), 0.0, 1.0);
  if (U.cut.w > 0.5 && edge <= 0.0) { discard; }
  if (!from_above && !(U.fwd.w > 0.5 && U.cut.w < 0.5)) { discard; }
  var s = vec2<f32>(0.0);
  var jxx = 0.0; var jzz = 0.0; var jxz = 0.0;
  var cov = vec3<f32>(0.0);
  let dist = length(in.rel);
  let V = select(-in.rel / max(dist, 1e-6), -U.fwd.xyz, U.fwd.w > 0.5);
  // The slope the reflection is bent by: waves smaller than a pixel only blur it.
  var smooth_s = vec2<f32>(0.0);
  var rough = 0.002;
  let fp = pixel_at(in.rel) / max(V.z, 0.05) * {{N}}.0; // times invL: how many of the cascade's texels
  for (var c = 0u; c < {{CASCADES}}u; c++) {
    let invL = U.cascInvL[c >> 2u][c & 3u];
    let uv = xy * invL;
    let dv = textureSample(derivTex, sampR, uv, c);
    let mv = textureSample(momTex, sampR, uv, c);
    let av = textureSample(dispTex, sampR, uv, c);
    let w = 1.0 - smoothstep(3.0, 12.0, fp * invL);
    smooth_s += w * dv.xy;
    s += mix(0.35, 1.0, w) * dv.xy; // or the far sea is all sparks
    rough += (1.0 - w) * 0.5 * (mv.x + mv.y);
    jxx += dv.z; jzz += dv.w; jxz += av.w;
    cov += vec3<f32>(max(mv.x - dv.x * dv.x, 0.0), max(mv.y - dv.y * dv.y, 0.0), mv.z - dv.x * dv.y) +
           (1.0 - w) * vec3<f32>(vec2<f32>(0.25 * (mv.x + mv.y)), 0.0);
  }
  let Ld = U.sun.xyz;
  let lit = sun_reach(in.rel, 0.3, 16);

  let unres = U.misc.z + 0.0035 * smoothstep(30.0, 500.0, dist);
  cov.x += unres; cov.y += unres;
  let along = V.xy / max(length(V.xy), 1e-3);
  let rugged = max(dot(along * along, cov.xy) + 2.0 * along.x * along.y * cov.z, 1e-4);
  let jx = max(1.0 + jxx, 0.15);
  let jz = max(1.0 + jzz, 0.15);
  var sl = vec2<f32>(s.x / jx, s.y / jz);
  if (curved()) { sl -= in.rel.xy / EARTH; }
  // Where the model piles the water up its own slope comes on top.
  if (U.line.w > 0.0) {
    let q = in.rel.xy + F.cam_pos.xy;
    let e = 0.6;
    let pile = pile_at(q);
    sl = sl * (1.0 + pile) + vec2<f32>(pile_at(q + vec2<f32>(e, 0.0)) - pile_at(q - vec2<f32>(e, 0.0)),
                                       pile_at(q + vec2<f32>(0.0, e)) - pile_at(q - vec2<f32>(0.0, e))) *
                                 pushed(in.free) / (2.0 * e);
  }
  // The one other swizzle: the "up" slot in the surface normal is z here, not y.
  let nrm = normalize(vec3<f32>(-sl.x, -sl.y, 1.0));
  let J = (1.0 + jxx) * (1.0 + jzz) - jxz * jxz;

  let sunE = sun_light();
  let skyN = sky_light(nrm);

  // Sun glitter: an isotropic Gaussian slope distribution (Cook-Torrance with a Beckmann-style D term from
  // the same slope covariance the shading uses, not a separate anisotropic fit).
  let Hv = normalize(V + Ld);
  let hs = -Hv.xy / max(Hv.z, 1e-3);
  let dsl = hs - sl;
  let det = max(cov.x * cov.y - cov.z * cov.z, 1e-10);
  let e = (dsl.x * dsl.x * cov.y + dsl.y * dsl.y * cov.x - 2.0 * dsl.x * dsl.y * cov.z) / det;
  let pdf = exp(-0.5 * e) / (2.0 * PI * sqrt(det));
  let hz2 = Hv.z * Hv.z;
  let Dm = pdf / max(hz2 * hz2, 1e-6);
  let Fh = fresnelWater(dot(V, Hv));
  let disc = cloud_reach(in.rel.xy + F.cam_pos.xy); // no sparkle from a sun that a cloud makes a bright patch of
  let spec = sunE * (Fh * Dm / (4.0 * max(V.z, 0.02))) * step(0.0, Ld.z) * lit * disc * disc * disc;

  var R = reflect(-V, nrm);
  R.z = max(R.z, 0.02);
  R.z = sqrt(R.z * R.z + 2.0 * rugged); // what the small waves turn to is higher up
  R = normalize(R);
  let skyRefl = sky_at(R);
  let model = mirrored_model(in.rel, V, smooth_s, rough);
  let refl = skyRefl * (1.0 - model.a) + model.rgb;
  let Fr = fresnel_rough(max(dot(nrm, V), 0.0), rugged);

  var body = water_body(nrm, lit);

  // Foam: white where a crest breaks (from the Jacobian fold, which has to be fairly severe, so whitecaps stay
  // scattered) or beats on the model, and the thin web that is left of it afterwards, in rows along a strong wind.
  let fresh = clamp((U.waves.y - J) * 4.0, 0.0, 1.0);
  let beaten = wash(in.rel.xy + F.cam_pos.xy, in.height);
  let cover = clamp(fresh * U.misc.w + beaten.x, 0.0, 1.5);
  let pat = foamPattern(xy, U.center.w);
  let fm = clamp((1.15 * cover + pat - 0.95) / 0.5, 0.0, 1.0);
  let white = fm * fm * (3.0 - 2.0 * fm) * smoothstep(0.0, 0.4, cover);
  let down = vec2<f32>(dot(xy, U.windDir.xy), dot(xy, vec2<f32>(-U.windDir.y, U.windDir.x)));
  let rows = textureSample(foamTex, sampR, down * vec2<f32>(0.0045, 0.011)).a *
             textureSample(foamTex, sampR, down * vec2<f32>(0.0013, 0.0021) + 0.4).r;
  let left = left_behind(xy);
  let old = clamp(0.6 * left + 0.4 * fresh + beaten.y + U.waves.z * (0.12 + 0.5 * rows), 0.0, 0.8);
  let threads = foam_web(xy, U.center.w);
  let tw = fwidth(threads) + 0.22;
  let lace = smoothstep(1.0 - old - tw, 1.0 - old + tw, threads * (0.6 + 0.8 * pat)) * smoothstep(0.02, 0.35, old) *
             (0.35 + 0.6 * old);
  // Far off a pixel holds many waves, and only how much of the sea is white is left of them.
  let near = 1.0 - smoothstep(0.4, 3.0, pixel_at(in.rel) / max(V.z, 0.05));
  let foamMask = max(white, mix(old * old * 0.45, lace, near));
  let foamAlb = vec3<f32>(0.85, 0.9, 0.93);
  let foamSky = mix(skyN, vec3<f32>(dot(skyN, vec3<f32>(0.2126, 0.7152, 0.0722))), 0.6);
  let foamLit = foamAlb * (sunE * max(dot(nrm, Ld), 0.0) * 0.3 * lit + foamSky * 1.35 * mix(0.75, 1.0, lit));

  if (U.ext.w > 0.5) { body = see_through(in.pos, in.rel, -V, sl, body); }
  // The water under and around the foam is full of small bubbles: milky and green. And light shines through the top of
  // a high wave.
  let milk = 0.9 * clamp(1.1 * beaten.x + 1.1 * beaten.y + 0.4 * left + 0.4 * fresh - 0.1, 0.0, 1.0) * (0.55 + 0.8 * pat);
  let thin = smoothstep(1.0, 4.0, U.waves.x) * smoothstep(0.15, 0.75, in.height / max(U.waves.x, 0.2)) * (1.0 - V.z);
  let glow = sunE * max(Ld.z, 0.0) * 0.25 * lit + foamSky;
  body = mix(body, vec3<f32>(0.13, 0.36, 0.38) * glow, milk) + vec3<f32>(0.01, 0.075, 0.08) * glow * thin;
  var col = body * (1.0 - Fr) + refl * Fr + spec;
  col = mix(col, foamLit * mix(0.85, 1.1, white) * (0.75 + 0.45 * pat), foamMask * 0.97);

  // The haze between the eye and the water, in the colour of the sky at the horizon behind it. It lies low:
  // a camera high up looks through less of it.
  if (U.fwd.w < 0.5) {
    let up = max(U.grid.x / 2000.0, 1e-3);
    let hz = exp(-dist / U.waves.w * (1.0 - exp(-up)) / up);
    let behind = normalize(vec3<f32>(-V.xy, 0.01 * max(length(V.xy), 1e-3)));
    col = mix(textureSampleLevel(env_spec, env_samp, env_uv(behind), 0.0).rgb, col, hz);
  }
  return vec4<f32>(to_target(col), U.water.a * select(1.0, edge, U.cut.w > 0.5));
}
)WGSL";

// The spray in the air (kOceanSprayFlyWGSL), each burst a small volume of its own that the view ray is followed
// through, the furthest first, after the surface in the same pass. A burst is looked up in the coordinates its water
// was thrown out with, `q`: what flies straight on keeps its place in them, so the fingers and the mist between them
// grow with the burst and thin out as they do. Follows kOceanCommonWGSL.
inline constexpr const char *kOceanSprayWGSL = R"WGSL(
struct Burst { at: vec4<f32>, size: vec4<f32>, axis: vec4<f32>, foot: vec4<f32> };
@group(1) @binding(12) var<storage, read> bursts: array<Burst>;
@group(1) @binding(13) var noise: texture_3d<f32>;
const LO: vec3<f32> = vec3<f32>(-1.35, -1.1, -0.05);
const HI: vec3<f32> = vec3<f32>(1.35, 1.35, 1.35);
struct VOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) @interpolate(flat) i: u32,
  @location(1) @interpolate(flat) water: f32, // the surface under it, over the still level
  @location(2) @interpolate(flat) low: f32,   // how far down its box goes, in the burst's coordinates
};

fn out_of(b: Burst) -> vec2<f32> { return vec2<f32>(-b.axis.y, b.axis.x); }
// The part of the target the burst's box covers: min, max in NDC.
fn covered(b: Burst, low: f32) -> vec4<f32> {
  var lo = vec2<f32>(1.0);
  var hi = vec2<f32>(-1.0);
  for (var c = 0u; c < 8u; c++) {
    var q = select(vec3<f32>(LO.xy, low), HI, vec3<bool>((c & 1u) > 0u, (c & 2u) > 0u, (c & 4u) > 0u)) * b.size.xyz;
    q.z += b.foot.x * q.x;
    let p = F.view_proj * vec4<f32>(b.at.xyz + vec3<f32>(b.axis.xy * q.x + out_of(b) * q.y, q.z), 1.0);
    if (p.w < 0.05) { return vec4<f32>(-1.0, -1.0, 1.0, 1.0); }
    lo = min(lo, p.xy / p.w);
    hi = max(hi, p.xy / p.w);
  }
  return vec4<f32>(max(lo, vec2<f32>(-1.0)), min(hi, vec2<f32>(1.0)));
}
fn away(b: Burst) -> f32 {
  let middle = b.at.xyz + vec3<f32>(0.0, 0.0, 0.5 * b.size.z) - F.cam_pos.xyz;
  return select(length(middle), dot(middle, U.fwd.xyz), U.fwd.w > 0.5) - 0.2 * b.at.w; // a mist in front of its jet
}

@vertex fn vs(@builtin(vertex_index) corner: u32, @builtin(instance_index) rank: u32) -> VOut {
  // The one that `rank` others are further away than.
  let n = arrayLength(&bursts);
  var i = 0u;
  for (var j = 0u; j < n; j++) {
    if (bursts[j].size.w <= 0.0) { continue; }
    let own = away(bursts[j]);
    var before = 0u;
    for (var k = 0u; k < n; k++) {
      if (bursts[k].size.w <= 0.0 || k == j) { continue; }
      let other = away(bursts[k]);
      before += u32(other > own || (other == own && k < j));
    }
    if (before == rank) { i = j; break; }
  }
  let b = bursts[i];
  let at = vec2<f32>(f32(corner % 2u), f32(((corner + 1u) / 3u) % 2u));
  var o: VOut;
  o.water = surface_height(b.at.xy);
  // What still comes out of the water reaches down to it, all along its foot.
  o.low = LO.z;
  if (b.at.w < 0.5 && b.axis.w < 0.4) {
    let side = b.axis.xy * b.size.x;
    let gap = min(o.water, min(surface_height(b.at.xy + side) - b.foot.x * b.size.x,
                               surface_height(b.at.xy - side) + b.foot.x * b.size.x)) + U.center.z - b.at.z;
    o.low = min(LO.z, max(gap, -6.0) / b.size.z);
  }
  let r = covered(b, o.low);
  o.pos = vec4<f32>(mix(r.xy, r.zw, at), 1.0, 1.0);
  // Not where the water is cut away, nor for a camera in the water, under a surface that hides it.
  if (any(r.xy >= r.zw) || (U.cut.w > 0.5 && cut_side(b.at.xyz - F.cam_pos.xyz) > 0.0) ||
      (U.cut.w < 0.5 && U.fwd.w < 0.5 && F.cam_pos.z < U.center.z + surface_height(F.cam_pos.xy))) {
    o.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
  }
  o.i = i;
  return o;
}

fn grain(p: vec3<f32>) -> vec4<f32> { return textureSampleLevel(noise, sampR, p, 0.0); }

// How much water there is at `q`, 0..1. `fine`: with all its detail, else only its outline.
//
// The jet follows what it is thrown up from: a sheet along the wall, thick at its foot, that leans out and tears into
// strands and drops towards its top.
fn jet(b: Burst, q: vec3<f32>, fine: bool) -> f32 {
  let seed = b.axis.z;
  let old = b.axis.w;
  let fine_as = clamp(3.0 / b.size.x, 1.0, 3.0); // a small one is not one lump of what tears a large one up
  let x = q.x * b.size.x * fine_as + seed * 90.0; // metres
  let top = (0.5 + 0.8 * grain(vec3<f32>(x * 0.055, seed * 3.0, 0.2)).r) * (1.0 - 0.45 * q.x * q.x);
  let z = max(q.z, 0.0);
  // One that has just come out is a few metres high, and as uneven as that: single tongues, the middle ones first.
  let first = max(1.5 / b.size.z - 0.15, 0.0) * (1.8 * grain(vec3<f32>(x * 0.11, seed * 7.0, 0.6)).a + 0.8 * q.x * q.x);
  let up = q.z * min(b.size.z / 8.0, 1.0); // for the noise, which is not to be squeezed flat with it
  let wide = 0.2 + 0.25 * z + 0.45 * exp(-7.0 * z);
  let rim = min((top - first - q.z) / 0.4, min(1.0 - abs(q.y - 0.4 * z * z) / wide, (1.15 - abs(q.x) * (1.0 + 0.2 * z)) / 0.45));
  if (!fine) { return smoothstep(0.0, 0.5, rim); }
  if (rim < -0.8) { return 0.0; }
  let bend = grain(vec3<f32>(x * 0.04, seed, up * 0.5)).ra - 0.5;
  let y = q.y * b.size.y * fine_as + 2.5 * bend.y;
  let u = x + 3.5 * bend.x;
  let strands = grain(vec3<f32>(u * 0.13, y * 0.13 + seed, up * 0.45)).g;
  let drops = grain(vec3<f32>(u * 0.3, y * 0.3, up * 1.4 + seed)).b;
  let torn = clamp(0.35 + 0.5 * z + 0.6 * old + 0.5 * b.foot.y * old, 0.0, 1.6);
  let body = rim + (strands - 0.5) * (0.7 + 1.5 * torn) + (drops - 0.5) * (0.3 + 1.2 * torn);
  // Once nothing follows from below, it frays there too.
  let foot = mix(1.0, smoothstep(0.0, 0.45, q.z + 0.6 * (strands - 0.5)), smoothstep(0.1, 0.4, old));
  return smoothstep(0.05, 1.0, body) * mix(1.0, 0.1 + 0.9 * drops, min(torn, 1.0)) * (1.0 - 0.5 * min(z, 1.0)) * foot;
}
fn mist(q: vec3<f32>, seed: f32, old: f32, fine: bool) -> f32 {
  let c = (q - vec3<f32>(0.0, 0.1, 0.45)) * vec3<f32>(0.95, 0.95, 1.15);
  let ball = 1.0 - length(c);
  if (!fine) { return smoothstep(0.0, 0.7, ball); }
  if (ball < -0.3) { return 0.0; }
  let at = q + vec3<f32>(seed * 5.0, seed * 9.0, seed - old * 0.35);
  let big = grain(at * 0.42);
  let small = grain(at * 1.1 + big.a * 0.15);
  // Torn all through, not a ball with a rough skin.
  return smoothstep(0.1, 1.1, ball * 0.95 + (big.r - 0.5) * 2.6 + (small.g - 0.5) * 1.1) * smoothstep(-0.3, 0.25, ball);
}
fn thickness(b: Burst, q: vec3<f32>, fine: bool) -> f32 {
  if (b.at.w > 0.5) { return mist(q, b.axis.z, b.axis.w, fine); }
  return jet(b, q, fine);
}

@fragment fn fs(in: VOut) -> @location(0) vec4<f32> {
  let b = bursts[in.i];
  let size = vec2<f32>(textureDimensions(scene_depth));
  let ray = view_ray(in.pos.xy / size);
  let turn = mat3x3<f32>(vec3<f32>(b.axis.x, -b.axis.y, -b.foot.x * b.axis.x),
                         vec3<f32>(b.axis.y, b.axis.x, -b.foot.x * b.axis.y), vec3<f32>(0.0, 0.0, 1.0));
  let o = turn * (ray.o + F.cam_pos.xyz - b.at.xyz) / b.size.xyz;
  let d = turn * ray.d / b.size.xyz;
  let inv = 1.0 / select(d, vec3<f32>(1e-6), abs(d) < vec3<f32>(1e-6));
  let t0 = (vec3<f32>(LO.xy, in.low) - o) * inv;
  let t1 = (HI - o) * inv;
  let a3 = min(t0, t1);
  let b3 = max(t0, t1);
  var start = max(max(a3.x, a3.y), max(a3.z, 0.5));
  var end = min(b3.x, min(b3.y, b3.z));
  let depth = textureLoad(scene_depth, vec2<i32>(in.pos.xy), 0);
  if (depth > 0.0) { end = min(end, dot(rel_at(in.pos.xy / size, depth) - ray.o, ray.d)); }
  // The ball in the box that there can be any of it in.
  let ball = select(vec4<f32>(0.0, 0.1, 0.55, 1.5 + LO.z - in.low), vec4<f32>(0.0, 0.1, 0.45, 1.4), b.at.w > 0.5);
  let oc = o - ball.xyz;
  let dd = dot(d, d);
  let half_b = dot(oc, d) / dd;
  let disc = half_b * half_b - (dot(oc, oc) - ball.w * ball.w) / dd;
  if (disc <= 0.0) { discard; }
  start = max(start, -half_b - sqrt(disc));
  end = min(end, -half_b + sqrt(disc));
  if (end <= start) { discard; }

  // The water: under the burst about a plane through its heights where the ray comes in and goes out; and a crest
  // nearer than the burst may hide it.
  let level = U.center.z - F.cam_pos.z;
  let p0 = ray.o + ray.d * start;
  let p1 = ray.o + ray.d * end;
  var h0 = in.water;
  var h1 = in.water;
  let top = level + 0.8 * U.waves.x;
  if (p0.z < top || p1.z < top) {
    h0 = surface_height(p0.xy + F.cam_pos.xy);
    h1 = surface_height(p1.xy + F.cam_pos.xy);
    if (p0.z < top && ray.d.z < 0.0) {
      let first = max((top - ray.o.z) / ray.d.z, 0.0);
      for (var i = 0; i < 4; i++) {
        let p = ray.o + ray.d * mix(first, start, (f32(i) + 0.5) / 4.0);
        if (p.z < level + surface_disp(p.xy + F.cam_pos.xy, 2.0).y) { discard; }
      }
    }
  }

  let steps = select(28, 12, b.at.w > 0.5);
  let stride = (end - start) / f32(steps);
  let shift = 0.15 + 0.7 * fract(52.9829189 * fract(dot(floor(in.pos.xy), vec2<f32>(0.06711056, 0.00583715))));
  let per_m = b.size.w / (b.size.x + b.size.y); // optical depth
  let dark = min(b.size.w, 6.0); // light finds its way through a dense one too, from drop to drop
  let sun_q = normalize(turn * U.sun.xyz / b.size.xyz);
  var clear = 1.0;
  var sun = 0.0;
  var sky = 0.0;
  var foot = 0.0;
  for (var i = 0; i < steps; i++) {
    let t = start + (f32(i) + shift) * stride;
    let p = ray.o + ray.d * t;
    let over = p.z - level - mix(h0, h1, (t - start) / (end - start));
    if (over < 0.0) { continue; }
    let q = o + d * t;
    let w = thickness(b, q, true);
    if (w <= 0.001) { continue; }
    // Less of the sky deep in it, less of the sun behind it.
    let above = thickness(b, q + vec3<f32>(0.0, 0.0, 0.2), false) + thickness(b, q + vec3<f32>(0.0, 0.0, 0.5), false);
    let before = thickness(b, q + sun_q * 0.25, false) + thickness(b, q + sun_q * 0.6, false);
    let gone = 1.0 - exp(-w * per_m * stride * smoothstep(0.0, 0.5, over));
    sky += clear * gone * exp(-0.16 * dark * above * mix(1.0, w, 0.5));
    sun += clear * gone * exp(-0.22 * dark * before);
    foot += clear * gone * (1.0 - smoothstep(0.0, 0.45, q.z)) * w;
    clear *= 1.0 - gone;
    if (clear < 0.02) { break; }
  }
  var a = 1.0 - clear;
  if (a < 0.004) { discard; }
  sky /= a;
  sun /= a;
  foot /= a;
  a *= smoothstep(0.5, 4.0, start + 0.3 * (end - start)); // not a white screen for a camera in the middle of it
  let lit = sun_reach(ray.o + ray.d * mix(start, end, 0.4), 1.0, 4);
  let up = sky_light(vec3<f32>(0.0, 0.0, 1.0));
  let grey = mix(up, vec3<f32>(dot(up, vec3<f32>(0.2126, 0.7152, 0.0722))), 0.6);
  // Light comes through it: brightest against the sun.
  let through = 0.3 + 0.5 * pow(max(dot(ray.d, U.sun.xyz), 0.0), 6.0);
  let white = mix(vec3<f32>(0.93, 0.95, 0.96), vec3<f32>(0.62, 0.78, 0.8), 0.6 * foot * (1.0 - b.at.w));
  let c = white * (sun_light() * through * lit * (0.15 + 0.85 * sun) + grey * mix(mix(0.4, 0.75, lit), 1.5, sky) * mix(0.85, 1.0, lit));
  return vec4<f32>(to_target(c), min(a, 0.98));
}
)WGSL";

// What breaks the spray up, a tileable block of noise built once at startup: r soft lumps, g billows, b fine billows,
// a more soft lumps. Follows kOceanNoiseWGSL.
inline constexpr uint32_t kOceanSprayNoiseSize = 64;
inline constexpr const char *kOceanSprayNoiseWGSL = R"WGSL(
@group(0) @binding(0) var dst: texture_storage_3d<rgba8unorm, write>;

fn corner(i: vec3<i32>, period: i32, salt: u32) -> vec3<f32> {
  let j = vec3<u32>((i % period + period) % period);
  let h = pcgHash(j.x + pcgHash(j.y + pcgHash(j.z + salt)));
  return vec3<f32>(vec3<u32>(h, h >> 10u, h >> 20u) & vec3<u32>(1023u)) / 1023.0;
}
fn lumps(p: vec3<f32>, period: i32, salt: u32) -> f32 {
  let i = vec3<i32>(floor(p));
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  var s = 0.0;
  for (var c = 0; c < 8; c++) {
    let o = vec3<i32>(c & 1, (c >> 1u) & 1, c >> 2u);
    let w = mix(1.0 - u, u, vec3<f32>(o));
    s += w.x * w.y * w.z * dot(corner(i + o, period, salt) * 2.0 - 1.0, f - vec3<f32>(o));
  }
  return s;
}
fn billows(p: vec3<f32>, period: i32, salt: u32) -> f32 {
  let i = vec3<i32>(floor(p));
  let f = fract(p);
  var near = 9.0;
  for (var c = 0; c < 27; c++) {
    let o = vec3<i32>(c % 3, (c / 3) % 3, c / 9) - 1;
    let d = vec3<f32>(o) + corner(i + o, period, salt) - f;
    near = min(near, dot(d, d));
  }
  return 1.0 - sqrt(near);
}
@compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let p = (vec3<f32>(id) + 0.5) / f32(textureDimensions(dst).x);
  let soft = lumps(p * 4.0, 4, 1u) + 0.5 * lumps(p * 8.0, 8, 2u) + 0.25 * lumps(p * 16.0, 16, 3u);
  let other = lumps(p * 6.0, 6, 4u) + 0.5 * lumps(p * 12.0, 12, 5u);
  let g = 0.6 * billows(p * 5.0, 5, 6u) + 0.27 * billows(p * 10.0, 10, 7u) + 0.13 * billows(p * 20.0, 20, 8u);
  let b = 0.65 * billows(p * 12.0, 12, 9u) + 0.35 * billows(p * 24.0, 24, 10u);
  textureStore(dst, id, clamp(vec4<f32>(0.5 + 0.75 * soft, (g - 0.45) * 1.6 + 0.5, (b - 0.45) * 1.6 + 0.5, 0.5 + 0.75 * other),
                              vec4<f32>(0.0), vec4<f32>(1.0)));
}
)WGSL";

// The water as a volume, for whoever looks into it from the side or from inside: a fullscreen triangle after
// the surface, in the same pass. The view ray enters at the cutaway's face, or starts at a camera that is
// under water, and ends at the scene behind it or at the surface seen from below; what it ends at is faded
// into the light the water itself scatters on the way, which gets less with depth. The face is put at its own
// depth, so what stands in front of it hides it. Follows kOceanCommonWGSL.
inline constexpr const char *kOceanVolumeWGSL = R"WGSL(
struct VOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) @interpolate(flat) under: f32, // 1: the camera is in the water
};
struct FOut { @location(0) color: vec4<f32>, @builtin(frag_depth) depth: f32 };

@vertex fn vs(@builtin(vertex_index) i: u32) -> VOut {
  var o: VOut;
  o.pos = screen_corner(i);
  o.under = 0.0;
  if (U.cut.w < 0.5) {
    if (F.cam_pos.z < U.center.z + surface_height(F.cam_pos.xy)) { o.under = 1.0; }
    else { o.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0); } // in the air, and nothing cut open: nothing to draw
  }
  return o;
}

// The water's extinction (1/m) on the way to the eye, and for the daylight on the way down. Both less than what
// is right for one that looks in from above: a diver's eye gets used to the water, or there is little but fog to
// see; and an opened sea is there to show the steel and the seabed in it, so its light keeps more of its colours
// and reaches further down.
var<private> ext: vec3<f32>;
var<private> ext_down: vec3<f32>;

fn transmission(len: f32, drop: f32) -> vec3<f32> { return exp(-ext * len - ext_down * max(drop, 0.0)); }

// The light scattered towards the eye over `len` metres along `dir`, from `drop` metres under the surface on:
// most of it from above, where the light comes from.
fn scattered(body: vec3<f32>, drop: f32, dir: vec3<f32>, len: f32) -> vec3<f32> {
  let k = ext - ext_down * dir.z; // the way back to the eye, and the change in the daylight down to it
  return body * exp(0.5 * dir.z) * transmission(0.0, drop) * (vec3<f32>(1.0) - exp(-k * len)) * ext / k;
}

// What a ray from `s` along `dir` meets of the drawn scene under water, as far as the scene copy shows it (a: 1
// when it does): the members mirrored in the surface above them. A step that ends behind something is halved down
// to where the ray goes in; what it passes behind of is no hit.
fn mirrored_scene(s: vec3<f32>, dir: vec3<f32>, body: vec3<f32>) -> vec4<f32> {
  let size = vec2<f32>(textureDimensions(scene_depth));
  var before = 0.0;
  var t = 0.1;
  var stride = 0.3;
  var left = 5; // halvings
  for (var i = 0; i < 34 && left > 0; i++) {
    let q = s + dir * t;
    let uv = uv_of(q);
    if (any(uv <= vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0)) || dot(q, U.fwd.xyz) <= 0.0) { break; }
    let xy = vec2<i32>(uv * size);
    let d = textureLoad(scene_depth, xy, 0);
    var behind = -1.0;
    if (d > 0.0) { behind = dot(q - rel_at(uv, d), U.fwd.xyz); }
    if (behind > 0.0 && behind < 1.0 + 1.5 * stride) {
      left -= 1;
      if (left == 0) {
        let there = 1.0 - smoothstep(0.35, 0.8, behind);
        let drop = max(U.center.z - F.cam_pos.z - q.z, 0.0);
        let c = from_target(textureLoad(scene_tex, xy, 0).rgb) * transmission(t, drop) + scattered(body, 0.0, dir, t);
        return vec4<f32>(c, there);
      }
      stride = 0.5 * (t - before);
      t -= stride;
    } else {
      before = t;
      t += stride;
      if (left == 5) { stride *= 1.09; }
    }
  }
  return vec4<f32>(0.0);
}

const SHAFT_TAPS: i32 = 10;
const SHAFTS: bool = {{CASCADES}}u > 3u; // from inside the water, at High only: hardly seen for what they cost

// The surface from below at `s` (camera-relative): the sky squeezed into a bright round window overhead, the
// water and what stands in it mirrored outside that. Into under_open, and into under_over with `scene`, what
// stands over the water there, in the window.
var<private> under_open: vec3<f32>;
var<private> under_over: vec3<f32>;
fn underside(s: vec3<f32>, dir: vec3<f32>, body: vec3<f32>, scene: vec3<f32>) {
  let xy = s.xy + F.cam_pos.xy;
  var sl = vec2<f32>(0.0);
  let fp = pixel_at(s) / max(dir.z, 0.05); // waves smaller than a pixel would only be noise
  for (var c = 0u; c < {{CASCADES}}u; c++) {
    let invL = U.cascInvL[c >> 2u][c & 3u];
    let w = 1.0 - smoothstep(0.03, 0.12, fp * invL);
    if (w > 0.0) { sl += w * textureSampleLevel(derivTex, sampR, xy * invL, c, 0.0).xy; }
  }
  let n = normalize(vec3<f32>(-sl * exp(-length(s) / 150.0), 1.0));
  let down = reflect(dir, -n);
  let member = mirrored_scene(s, down, body);
  let mirrored = mix(scattered(body, 0.0, down, FAR), member.rgb, member.a);
  let out = refract(dir, -n, 1.0 / WATER_ETA);
  under_open = mirrored;
  under_over = mirrored;
  if (dot(out, out) < 0.5) { return; }
  let c = 1.0 - clamp(dot(out, n), 0.0, 1.0);
  let fr = 0.02 + 0.98 * c * c * c * c * c;
  var sky = sky_at(vec3<f32>(out.xy, max(out.z, 0.02)));
  sky += vec3<f32>(1.0, 0.95, 0.85) * sun_light() * pow(max(dot(out, U.sun.xyz), 0.0), 300.0) * step(0.0, U.sun.z);
  under_open = mix(sky, mirrored, fr);
  under_over = mix(scene, mirrored, fr);
}

@fragment fn fs(in: VOut) -> FOut {
  let size = vec2<f32>(textureDimensions(scene_depth));
  let uv = in.pos.xy / size;
  let ray = view_ray(uv);
  let dir = ray.d;
  let level = U.center.z - F.cam_pos.z; // camera-relative, as every point here
  let clearest = vec3<f32>(min(U.ext.r, min(U.ext.g, U.ext.b)));
  ext = select(mix(clearest, U.ext.rgb, 0.6) * 0.8, U.ext.rgb * 0.55, in.under > 0.5);
  ext_down = select(mix(clearest, U.ext.rgb, 0.25) * 0.6, ext, in.under > 0.5) * DOWN;
  let grain = fract(52.9829189 * fract(dot(in.pos.xy, vec2<f32>(0.06711056, 0.00583715))));
  var p = vec3<f32>(0.0);
  var cover = 1.0;
  var rim = 0.0;
  var out: FOut;
  out.depth = 1.0;
  if (in.under < 0.5) {
    let toward = dot(U.cut.xy, dir.xy);
    if (toward > -1e-5) { discard; }
    let t = -cut_side(ray.o) / min(toward, -1e-5);
    if (t <= 0.0) { discard; }
    p = ray.o + dir * t;
    let px = pixel_at(p) / max(length(dir.xy), 0.2);
    let below = level + surface_height(p.xy + F.cam_pos.xy) - p.z;
    cover = clamp(below / px + 0.5, 0.0, 1.0);
    if (cover <= 0.0 || p.z + F.cam_pos.z < U.bed.x) { discard; }
    let w = max(0.07, 1.5 * px);
    rim = 1.0 - smoothstep(0.5 * w, w, below);
    out.depth = depth_of(p);
  }

  // Where the ray comes up through the surface, if it does.
  var up_at = FAR;
  if (dir.z > 1e-3) {
    up_at = max((level - p.z) / dir.z, 0.0);
    if (up_at < 400.0) {
      for (var i = 0; i < 5; i++) {
        let q = p + dir * up_at;
        up_at = max(up_at + 0.7 * (level + surface_height(q.xy + F.cam_pos.xy) - q.z) / max(dir.z, 0.25), 0.0);
      }
    }
  }

  // The scene copy is resolved: on the outline of something in front of the face it holds that colour too, so
  // it is read one pixel over there.
  let here = vec2<i32>(in.pos.xy);
  var at = here;
  var steps = array<vec2<i32>, 5>(vec2<i32>(0, 0), vec2<i32>(1, 0), vec2<i32>(-1, 0), vec2<i32>(0, 1), vec2<i32>(0, -1));
  for (var j = 0; j < 5; j++) {
    let xy = clamp(here + steps[j], vec2<i32>(0), vec2<i32>(size) - 1);
    var clear = true;
    for (var k = 0; k < 4; k++) { clear = clear && textureLoad(scene_depth, xy, k) <= out.depth; }
    if (clear) { at = xy; break; }
  }
  let scene = from_target(textureLoad(scene_tex, at, 0).rgb);
  let drop = level - p.z;
  // How much of the light on the way is sunlight past the model: at a few points, closer together where more of
  // what is scattered there still comes out.
  var lit = 1.0;
  if (U.shadow.x > 0.5 && (SHAFTS || in.under < 0.5)) {
    let d = textureLoad(scene_depth, at, 0);
    let k = max(min(ext.r, min(ext.g, ext.b)), 1e-4);
    let len = select(up_at, min(up_at, max(dot(rel_at(uv, d) - p, dir), 0.0)), d > 0.0);
    lit = 0.0;
    for (var i = 0; i < SHAFT_TAPS; i++) {
      let part = (f32(i) + grain) / f32(SHAFT_TAPS) * (1.0 - exp(-k * len));
      lit += sun_reach(p - dir * log(1.0 - part) / k, 0.5, 4) / f32(SHAFT_TAPS);
    }
  }
  let body = water_body(vec3<f32>(0.0, 0.0, 1.0), lit);
  var col = vec3<f32>(0.0);
  // The surface from below, once for the pixel: with nothing over the water, and with the scene there.
  var open = vec3<f32>(0.0);
  var over = vec3<f32>(0.0);
  if (up_at < FAR) {
    let fade = transmission(up_at, 0.0);
    if (max(fade.r, max(fade.g, fade.b)) > 0.004) {
      underside(p + dir * up_at, dir, body, scene);
      open = under_open * fade;
      over = under_over * fade;
    }
  }
  for (var k = 0; k < 4; k++) {
    let d = textureLoad(scene_depth, at, k);
    var to = FAR;
    if (d > 0.0) { to = max(dot(rel_at(uv, d) - p, dir), 0.0); }
    let len = min(to, up_at);
    col += scattered(body, drop, dir, len);
    if (to < up_at) {
      col += scene * transmission(len, drop - dir.z * len);
    } else {
      col += select(open, over, d > 0.0);
    }
  }
  col = col / 4.0 * (1.0 + 0.02 * (grain - 0.5)); // the grain hides the steps of an 8-bit gradient
  col += rim * 0.6 * (sky_light(vec3<f32>(0.0, 0.0, 1.0)) * 0.9 + 0.12 * sun_light());
  out.color = vec4<f32>(to_target(col), cover * U.water.a);
  return out;
}
)WGSL";

// The seabed, drawn with the opaque model (it writes depth, so the water shows it like everything else that
// stands in it): a fullscreen triangle whose view ray meets the sand floor, or the face of the ground where
// the cutaway opens it. The sand is ripples and patches of value noise, hollowed around the members that stand
// in it (footTex), with the light the waves focus moving over it in shallow water. Follows kOceanCommonWGSL
// (it reads no group 3: that is the drawn scene, which it is part of).
inline constexpr const char *kOceanSeabedWGSL = R"WGSL(
struct FOut { @location(0) color: vec4<f32>, @builtin(frag_depth) depth: f32 };

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return screen_corner(i); }

fn hash(c: vec2<i32>) -> f32 {
  var h = bitcast<u32>(c.x) * 0x8da6b343u + bitcast<u32>(c.y) * 0xd8163841u;
  h = (h ^ (h >> 15u)) * 0x2c1b3c6du;
  h = (h ^ (h >> 12u)) * 0x297a2d39u;
  return f32((h ^ (h >> 15u)) & 0xffffffu) / 16777215.0;
}
fn noise(p: vec2<f32>) -> f32 {
  let i = vec2<i32>(floor(p));
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2<i32>(1, 0)), u.x),
             mix(hash(i + vec2<i32>(0, 1)), hash(i + vec2<i32>(1, 1)), u.x), u.y);
}
// Detail `size` metres across, faded out before it gets smaller than two pixels of `fp` metres.
fn seen(size: f32, fp: f32) -> f32 { return 1.0 - smoothstep(0.25 * size, 0.6 * size, fp); }
fn fbm(p: vec2<f32>, size: f32, fp: f32) -> f32 {
  var s = 0.0;
  var a = 0.5;
  var q = p / size;
  var l = size;
  for (var i = 0; i < 4; i++) {
    s += a * mix(0.5, noise(q), seen(l, fp));
    q = mat2x2<f32>(1.6, 1.2, -1.2, 1.6) * q + 17.3;
    a *= 0.5;
    l *= 0.5;
  }
  return s / 0.9375;
}

// How much stands around `xy` on the seabed: x close by (contact), y in a wide ring (the scour hole).
fn footprint(xy: vec2<f32>) -> vec2<f32> {
  let uv = (xy - U.foot.xy) * U.foot.z;
  if (U.foot.w < 0.5 || any(uv <= vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) { return vec2<f32>(0.0); }
  return textureSampleLevel(footTex, sampR, vec2<f32>(uv.x, 1.0 - uv.y), 0.0).rg; // drawn with +y up
}

// The sand's height at `p` (metres; its slope is what shows).
fn sand(p: vec2<f32>, fp: f32) -> f32 {
  let along = U.windDir.xy;
  let q = vec2<f32>(dot(p, along), dot(p, vec2<f32>(-along.y, along.x)));
  let warp = noise(q * 0.21) * 5.0 + noise(q * 0.9 + 9.1) * 1.1;
  var h = 0.22 * noise(p * 0.09) + 0.06 * noise(p * 0.45);
  h += 0.05 * sin(q.x * 1.5 + warp * 1.7 + 0.25 * sin(q.y * 0.4)) * seen(4.0, fp);
  let small = sin(q.x * 13.0 + warp * 7.0 + 0.6 * sin(q.y * 1.7));
  h += 0.011 * (small + 0.35 * small * small) * seen(0.45, fp) * (0.35 + 0.65 * noise(q * 0.3 + 4.0));
  return h - 0.4 * footprint(p).y;
}

// Light focused by the waves above: the bright net where two drifting ridge patterns meet.
fn caustic(p: vec2<f32>, t: f32) -> f32 {
  let w = vec2<f32>(noise(p * 0.7 + t * 0.21), noise(p * 0.7 + 31.0 - t * 0.17)) * 1.5;
  let a = 1.0 - abs(2.0 * noise(p * 0.85 + w + vec2<f32>(t * 0.33, 0.0)) - 1.0);
  let b = 1.0 - abs(2.0 * noise(p * 1.15 - w + vec2<f32>(5.0, -t * 0.29)) - 1.0);
  return pow(min(a, b), 5.0) * 2.4;
}

fn floor_color(p: vec3<f32>, fp: f32, lit: f32) -> vec3<f32> {
  let e = max(0.03, 0.5 * fp);
  let h = sand(p.xy, fp);
  let g = vec2<f32>(sand(p.xy + vec2<f32>(e, 0.0), fp) - h, sand(p.xy + vec2<f32>(0.0, e), fp) - h) / e;
  let n = normalize(vec3<f32>(-g * 1.6, 1.0));
  let foot = footprint(p.xy);
  let patches = fbm(p.xy, 14.0, fp);
  let grain = mix(0.5, noise(p.xy * 9.0), seen(0.11, fp));
  var alb = mix(vec3<f32>(0.30, 0.245, 0.165), vec3<f32>(0.47, 0.40, 0.285), smoothstep(0.25, 0.75, patches));
  alb *= 0.86 + 0.28 * grain;
  alb *= (1.0 - 0.25 * foot.y) * (1.0 - 0.45 * foot.x);
  let deep = max(U.center.z - p.z, 0.0);
  let net = caustic(p.xy, U.center.w) * exp(-deep / 9.0) * seen(1.2, fp);
  let sun = sun_light() * max(dot(n, normalize(U.sun.xyz + vec3<f32>(0.0, 0.0, 0.6))), 0.0) * 0.45;
  return alb * (sun * lit * (1.0 + net) + sky_light(n) * 1.1);
}

// The ground cut open, `under` metres below the seabed: sand, then layers of silt and clay, dark further down.
fn ground_color(p: vec3<f32>, under: f32, px: f32) -> vec3<f32> {
  let q = vec2<f32>(dot(p.xy, vec2<f32>(-U.cut.y, U.cut.x)), p.z);
  let bend = 0.7 * noise(vec2<f32>(q.x * 0.05 + 3.0, 3.0)) + 0.15 * noise(vec2<f32>(q.x * 0.4, 0.0));
  let d = under + bend * 2.0 * smoothstep(0.0, 2.0, under);
  let band = mix(0.5, noise(vec2<f32>(d * 0.9, 1.5)), 0.7) + 0.25 * (noise(vec2<f32>(d * 3.7, 7.5)) - 0.5) * seen(0.3, px);
  var alb = mix(vec3<f32>(0.17, 0.125, 0.08), vec3<f32>(0.33, 0.25, 0.16), band);
  alb = mix(vec3<f32>(0.40, 0.33, 0.225), alb, smoothstep(0.25, 1.1, under + 0.5 * bend));
  alb *= 0.8 + 0.4 * fbm(q, 1.2, px);
  // Pebbles: one in every few cells, somewhere in it.
  let cell = q * vec2<f32>(2.6, 3.4);
  let id = vec2<i32>(floor(cell));
  let r = 0.07 + 0.2 * hash(id + 41);
  let off = fract(cell) - vec2<f32>(0.3 + 0.4 * hash(id), 0.3 + 0.4 * hash(id + 17));
  let stone = (1.0 - smoothstep(0.7 * r, r, length(off))) * step(0.62, hash(id + 71)) * smoothstep(0.7, 1.4, under);
  alb = mix(alb, vec3<f32>(0.36, 0.30, 0.22), stone * 0.55 * seen(0.35, px));
  let n = vec3<f32>(U.cut.xy, 0.0);
  let light = sky_light(normalize(n + vec3<f32>(0.0, 0.0, 0.5))) + sun_light() * (0.12 + 0.2 * max(dot(n, U.sun.xyz), 0.0));
  return alb * light * mix(0.35, 1.0, exp(-under / 9.0));
}

// Whether less than 2% of the seabed at `p` comes up through the surface to a camera over it: then its detail
// is not worth working out (deep or murky water, or far away).
fn lost_in_water(p: vec3<f32>, dir: vec3<f32>) -> bool {
  let level = U.center.z - F.cam_pos.z;
  if (U.cut.w > 0.5 || level > -3.0) { return false; }
  let drop = level - p.z;
  let t = water_transmission(drop / sqrt(1.0 - (1.0 - dir.z * dir.z) * WATER_ETA * WATER_ETA), drop);
  return max(t.r, max(t.g, t.b)) < 0.02;
}

@fragment fn fs(@builtin(position) pos: vec4<f32>) -> FOut {
  let ray = view_ray(pos.xy / F.params.zw);
  let bed = U.bed.x - F.cam_pos.z;
  let cutting = U.cut.w > 0.5;
  var hit = false;
  var ground = false;
  var p = vec3<f32>(0.0);
  if (ray.d.z < -1e-4) {
    // The seabed curves with the sea over it: past its own horizon the ray misses it.
    let bend = earth_drop(length(ray.d.xy));
    let over = ray.o.z - bed;
    let disc = ray.d.z * ray.d.z - 4.0 * bend * over;
    let t = 2.0 * over / (-ray.d.z + sqrt(max(disc, 0.0)));
    p = ray.o + ray.d * t;
    hit = t > 0.0 && disc >= 0.0 && !(cutting && cut_side(p) > 0.0);
  }
  let toward = dot(U.cut.xy, ray.d.xy);
  if (!hit && cutting && toward < -1e-5) {
    let t = -cut_side(ray.o) / toward;
    p = ray.o + ray.d * t;
    ground = t > 0.0 && p.z <= bed;
  }
  if (!hit && !ground) { discard; }
  let px = pixel_at(p);
  let world = p + F.cam_pos.xyz;
  let lit = sun_reach(p, 0.3 + 0.02 * max(U.center.z - world.z, 0.0), 16); // the water spreads the light
  var col: vec3<f32>;
  if (ground) {
    col = ground_color(world, bed - p.z, px / max(-toward, 0.15));
    // Far down it goes over into the backdrop instead of ending somewhere.
    let backdrop = textureSampleLevel(env_spec, env_samp, env_uv(ray.d), 0.0).rgb;
    col = mix(col, backdrop, smoothstep(8.0, 40.0, bed - p.z));
    // The lip of the seabed, picked out by a light line.
    let w = max(0.09, 2.5 * px);
    col = mix(col, vec3<f32>(0.62, 0.54, 0.40) * (sky_light(vec3<f32>(0.0, 0.0, 1.0)) + 0.35 * sun_light()),
              0.8 * (1.0 - smoothstep(0.4 * w, w, bed - p.z)));
  } else if (lost_in_water(p, ray.d)) {
    col = vec3<f32>(0.39, 0.32, 0.225) * 0.9 * (sun_light() * 0.4 * lit + sky_light(vec3<f32>(0.0, 0.0, 1.0)) * 1.1);
  } else {
    col = floor_color(world, px / max(-ray.d.z, 0.05), lit);
  }
  var out: FOut;
  out.color = vec4<f32>(to_target(col), 1.0);
  // One depth for the whole pixel, while the surface has one for each of its samples: far out, where a pixel
  // covers more metres of sea than there are under it, the seabed would come up through some of them.
  out.depth = depth_of(p + ray.d * select(wide_pixel(p, ray.d), 0.0, ground));
  return out;
}
)WGSL";

// Clouds, ported from web-ocean's js/wgsl/sky.js (its two flat layers, their shapes and their light; z-up here, and
// drifting with the ocean's wind): a broken low one and a thin high one, both spheres around the earth so they sink
// to the horizon. The sky draws them per pixel; the water takes them from kOceanCloudPassWGSL's two images. Wants
// kOceanNoiseWGSL and a uniform `C: CloudU` (ocean_gpu.cpp's write_cloud_uniform()). Lengths in kilometres.
inline constexpr const char *kOceanCloudWGSL = R"WGSL(
struct CloudU {
  layers:  vec4<f32>,  // cover of the low and the high layer (0..1), how thick each is (optical depth)
  sun:     vec4<f32>,  // its direction, world (unit), w: haze 0..1
  sun_col: vec4<f32>,  // the light on the clouds, w: seconds, for their slow change of shape
  horizon: vec4<f32>,  // the sky's colour there, w: the dome image's texel, radians
  zenith:  vec4<f32>,
  drift:   vec4<f32>,  // how far each layer has come with the wind, km
  eye:     vec4<f32>,  // the camera: world xy and height over the water, km
  area:    vec4<f32>,  // the shadow image's square on the water: min xy, km across
};

const CLOUD_ROT: mat2x2<f32> = mat2x2<f32>(0.8, 0.6, -0.6, 0.8);
const CLOUD_LOW: f32 = 2.0;
const CLOUD_HIGH: f32 = 4.5;
const CLOUD_EARTH: f32 = 6371.0;

// `fp`: the size of what one sample stands for, in the same unit as `p`: octaves finer than that are left out.
fn cloud_fbm(p: vec2<f32>, fp: f32, octaves: i32, billow: f32) -> f32 {
  var s = 0.0; var a = 0.5; var q = p; var f = 1.0;
  for (var i = 0; i < octaves; i++) {
    let w = 1.0 - smoothstep(0.08, 0.28, fp * f);
    if (w <= 0.0) { break; }
    var n = gnoise(q);
    if (i >= 2) { n = mix(n, abs(n) * 2.0 - 0.38, billow); }
    s += a * n * w;
    q = CLOUD_ROT * q * 2.03 + vec2<f32>(13.1, 7.7);
    f *= 2.03; a *= 0.5;
  }
  return s;
}
// Over 0: there is cloud at `at`.
fn low_edge(at: vec2<f32>, fp: f32, octaves: i32) -> f32 {
  let q = at - C.drift.xy;
  var p = q * 0.38 + vec2<f32>(C.sun_col.w * 0.0004, C.sun_col.w * 0.00012);
  p += vec2<f32>(gnoise(p * 0.3 + vec2<f32>(1.7, 9.2)), gnoise(p * 0.3 + vec2<f32>(8.3, 2.8))) * 1.4;
  return cloud_fbm(p * vec2<f32>(1.0, 1.7), fp * 0.65, octaves, 0.35) * 1.3 + 0.5 +
         gnoise(q * 0.05 + vec2<f32>(3.1, 1.3)) * 0.7 - (1.0 - C.layers.x);
}
// Its density from that: a wisp at the edge, full a little way in.
fn low_soft(edge: f32, fp: f32) -> f32 { return smoothstep(0.0, 0.45 + min(fp * 0.65, 1.0) * 0.3, edge); }
fn low_density(at: vec2<f32>, fp: f32, octaves: i32) -> f32 {
  return low_soft(low_edge(at, fp, octaves), fp);
}
fn high_edge(at: vec2<f32>, fp: f32, octaves: i32) -> f32 {
  let q = at - C.drift.zw;
  let p = CLOUD_ROT * (q * vec2<f32>(0.09, 0.20)) + vec2<f32>(C.sun_col.w * 0.00015, 0.0);
  return cloud_fbm(p, fp * 0.2, octaves, 0.0) * 1.25 + 0.5 + gnoise(q * 0.012 + vec2<f32>(7.0, 3.0)) * 0.6 -
         (1.0 - C.layers.y);
}
fn high_density(at: vec2<f32>, fp: f32, octaves: i32) -> f32 {
  return clamp(high_edge(at, fp, octaves) / (0.85 + min(fp * 0.2, 1.0) * 0.3), 0.0, 1.0);
}

struct CloudHit { at: vec2<f32>, dist: f32, mu: f32 }; // mu: the cosine it goes through the layer at
fn cloud_hit(dir: vec3<f32>, height: f32) -> CloudHit {
  let h = max(height - C.eye.z, 0.1);
  let b = dir.z * CLOUD_EARTH;
  let t = -b + sqrt(b * b + 2.0 * CLOUD_EARTH * h + h * h);
  let p = vec3<f32>(0.0, 0.0, CLOUD_EARTH) + dir * t;
  return CloudHit(p.xy + C.eye.xy, t, max(dot(normalize(p), dir), 0.03));
}
fn cloud_phase(c: f32, g: f32) -> f32 { return (1.0 - g * g) / (12.566371 * pow(1.0 + g * g - 2.0 * g * c, 1.5)); }

// The light a layer of density `d` sends down along `dir`, and how much it hides. s1..s3: the density further and
// further towards the sun.
fn cloud_shade(dir: vec3<f32>, mu: f32, d: f32, s1: f32, s2: f32, s3: f32, sigma: f32, g: f32) -> vec4<f32> {
  let tau = d * sigma / mu;
  let alpha = 1.0 - exp(-tau);
  let through = exp(-(d * 0.5 + s1 * 0.6 + s2 + s3 * 0.7) * sigma * 0.55);
  let c = dot(dir, C.sun.xyz);
  let phase = mix(cloud_phase(c, g), cloud_phase(c, -0.2), 0.25);
  let single = through * phase * mix(alpha * 0.55, tau * exp(-tau) * 2.2, smoothstep(-0.2, 0.7, c)) * 3.0;
  let rim = clamp((d - s1) * 2.5, 0.0, 1.0);
  let many = (0.025 + 0.22 * rim) * mix(1.0, through, 0.5) * alpha * (0.25 + 0.75 * smoothstep(-0.3, 0.9, c));
  let sky = (C.horizon.rgb * 0.5 + C.zenith.rgb * 0.3) * alpha * (1.0 - 0.35 * d);
  return vec4<f32>(C.sun_col.rgb * (single + many) + sky, alpha);
}

// The clouds along `dir` (world, unit), `angle` (radians) wide: their light, and how much of the sky they hide.
fn clouds_at(dir: vec3<f32>, angle: f32) -> vec4<f32> {
  if (dir.z <= 0.0) { return vec4<f32>(0.0); }
  let sun = C.sun.xy / max(length(C.sun.xy), 1e-4);
  var lo = vec4<f32>(0.0);
  var hi = vec4<f32>(0.0);
  var lo_seen = 1.0;
  var hi_seen = 1.0;
  if (C.layers.x > 0.0) {
    let h = cloud_hit(dir, CLOUD_LOW);
    let fp = h.dist * angle / h.mu;
    let here = (1.0 - smoothstep(18.0, 36.0, h.dist)) * (1.0 - smoothstep(1.2, 1.8, C.eye.z));
    let edge = select(-1.0, low_edge(h.at, fp, 7), here > 0.0);
    let d = low_soft(edge, fp) * here;
    if (d > 0.002) {
      lo = cloud_shade(dir, h.mu, d, low_density(h.at + sun * 0.08, fp, 5) * here,
                       low_density(h.at + sun * 0.25, fp, 4) * here, low_density(h.at + sun * 0.6, fp, 3) * here,
                       C.layers.z, 0.75);
      lo *= smoothstep(0.0, fp * 1.4 + 1e-6, edge);
      lo_seen = exp(-h.dist * 0.02 * (0.6 + 0.4 * C.sun.w));
    }
  }
  if (C.layers.y > 0.0) {
    let h = cloud_hit(dir, CLOUD_HIGH);
    let fp = h.dist * angle / h.mu;
    let here = (1.0 - smoothstep(30.0, 70.0, h.dist)) * (1.0 - smoothstep(3.0, 4.2, C.eye.z));
    let edge = select(-1.0, high_edge(h.at, fp, 6), here > 0.0);
    let d = clamp(edge / (0.85 + min(fp * 0.2, 1.0) * 0.3), 0.0, 1.0) * here;
    if (d > 0.002) {
      let s1 = high_density(h.at + sun * 0.15, fp, 4) * here;
      let s2 = high_density(h.at + sun * 0.5, fp, 3) * here;
      hi = cloud_shade(dir, h.mu, d, s1, s2, s2, C.layers.w, 0.8);
      hi *= smoothstep(0.0, fp * 0.75 + 1e-6, edge);
      hi_seen = exp(-h.dist * 0.01 * (0.6 + 0.4 * C.sun.w));
    }
  }
  return vec4<f32>(lo.rgb * lo_seen + hi.rgb * hi_seen * (1.0 - lo.a),
                   lo.a * lo_seen + hi.a * hi_seen * (1.0 - lo.a));
}
)WGSL";

// What the water needs of the clouds, once a frame: `dome`, the upper half of the sky around the camera (uv = dir.xy /
// (1 + dir.z) / 2 + 1/2), for its reflection and for looking up through it; and `shade`, how much of the sun reaches
// each point of a square of the sea.
inline constexpr const char *kOceanCloudPassWGSL = R"WGSL(
@group(0) @binding(0) var<uniform> C: CloudU;
@group(0) @binding(1) var dst: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8) fn dome(@builtin(global_invocation_id) id: vec3<u32>) {
  let p = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(textureDimensions(dst)) * 2.0 - 1.0;
  let r2 = dot(p, p);
  // A little past the horizon too, so the last texels before it are filtered with something like themselves.
  let dir = normalize(vec3<f32>(2.0 * p, max(1.0 - r2, 0.01)));
  textureStore(dst, id.xy, select(clouds_at(dir, C.horizon.w), vec4<f32>(0.0), r2 > 1.2));
}

@compute @workgroup_size(8, 8) fn shade(@builtin(global_invocation_id) id: vec3<u32>) {
  let size = f32(textureDimensions(dst).x);
  let fp = C.area.z / size;
  let ground = C.area.xy + (vec2<f32>(id.xy) + 0.5) * fp;
  let mu = max(C.sun.z, 0.12); // a low sun's shadows would come from clouds out of sight
  let along = C.sun.xy / mu;
  var tau = 0.0;
  if (C.layers.x > 0.0) { tau += low_density(ground + along * CLOUD_LOW, fp, 6) * C.layers.z / mu; }
  if (C.layers.y > 0.0) { tau += high_density(ground + along * CLOUD_HIGH, fp, 4) * C.layers.w / mu; }
  // What a cloud takes from the sun it mostly gives back as light from everywhere: never quite dark.
  textureStore(dst, id.xy, vec4<f32>(0.12 + 0.88 * exp(-tau), 0.0, 0.0, 1.0));
}
)WGSL";

// What stands on (or goes through) the seabed, seen from straight above and spread out: the depth map is the
// model's slice at the seabed (renderer.cpp's encode_ocean_footprint), 1 where there is nothing. r: what is
// close by (the dark line of contact), g: within the scour hole's few metres.
// kOceanSliceWGSL is what both begin with; kOceanWaterlineWGSL does the same for the slice at the water's level.
inline constexpr const char *kOceanSliceWGSL = R"WGSL(
@group(0) @binding(0) var slice: texture_depth_2d;
@group(0) @binding(1) var dst: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> P: vec4<f32>; // x: metres per texel of `slice`, yz: the way the waves go (unit), w: their height

fn around(at: vec2<f32>, radius: f32, taps: i32) -> f32 {
  let size = vec2<i32>(textureDimensions(slice));
  var s = 0.0;
  var w = 0.0;
  for (var i = 0; i < taps; i++) {
    let r = sqrt((f32(i) + 0.5) / f32(taps));
    let a = f32(i) * 2.399963;
    let k = 1.0 - r * r;
    let q = vec2<i32>(floor(at + vec2<f32>(cos(a), sin(a)) * r * radius));
    w += k;
    if (all(q >= vec2<i32>(0)) && all(q < size) && textureLoad(slice, q, 0) < 1.0) { s += k; }
  }
  return s / w;
}
)WGSL";

inline constexpr const char *kOceanFootprintWGSL = R"WGSL(
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let at = (vec2<f32>(id.xy) + 0.5) * vec2<f32>(textureDimensions(slice)) / vec2<f32>(textureDimensions(dst));
  let near = around(at, max(0.9 / P.x, 1.5), 32);
  let wide = around(at, max(3.2 / P.x, 3.0), 96);
  textureStore(dst, id.xy, vec4<f32>(clamp(near * 2.0, 0.0, 1.0), clamp(wide * 5.0, 0.0, 1.0), 0.0, 1.0));
}
)WGSL";

// The same slice with its hollows filled, a fourth as fine, for what the water meets: most of what is wide is made of
// plates, and only their edges are in the slice. 1 where there are walls all around, else how much of it is steel.
inline constexpr const char *kOceanSolidWGSL = R"WGSL(
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let size = vec2<i32>(textureDimensions(slice));
  let step = f32(size.x) / f32(textureDimensions(dst).x);
  let at = (vec2<f32>(id.xy) + 0.5) * step;
  var walls = 0;
  for (var i = 0; i < 8; i++) {
    let a = (f32(i) + 0.31) * 0.785398;
    let way = vec2<f32>(cos(a), sin(a)) * 1.7;
    var p = at;
    var found = false;
    loop {
      p += way;
      let q = vec2<i32>(floor(p));
      if (any(q < vec2<i32>(0)) || any(q >= size)) { break; }
      // A wall goes up through the slice, a bar that lies in it does not reach its top.
      if (textureLoad(slice, q, 0) < 0.4) { found = true; break; }
    }
    if (!found) { break; }
    walls++;
  }
  var full = 1.0;
  if (walls < 8) {
    full = 0.0;
    for (var i = 0; i < 16; i++) {
      let q = vec2<i32>(floor(at + (vec2<f32>(f32(i % 4), f32(i / 4)) - 1.5) * 0.25 * step));
      if (all(q >= vec2<i32>(0)) && all(q < size) && textureLoad(slice, q, 0) < 1.0) { full += 1.0 / 16.0; }
    }
  }
  textureStore(dst, id.xy, vec4<f32>(full, 0.0, 0.0, 1.0));
}
)WGSL";
// How full the filled slice is at the point `at` of the slice. For the shaders that look at both.
inline constexpr const char *kOceanFilledWGSL = R"WGSL(
@group(0) @binding(4) var filled: texture_2d<f32>;
fn full_at(at: vec2<f32>) -> f32 {
  let size = vec2<i32>(textureDimensions(filled));
  let q = vec2<i32>(floor(at * f32(size.x) / f32(textureDimensions(slice).x)));
  if (any(q < vec2<i32>(0)) || any(q >= size)) { return 0.0; }
  return textureLoad(filled, q, 0).r;
}
)WGSL";

// Where the waves break on what goes through the surface: x close to it, y in a ring some metres wide, z in the lee
// of it, where the water it stirred up drifts away. w: how far the waves pile up against it, over 0, and leave a hollow
// behind it, under 0: about 1 at a wall that is wide next to all the distances it is felt at, next to nothing at a
// tube the water just goes round.
// Both follow kOceanSliceWGSL and kOceanFilledWGSL.
inline constexpr const char *kOceanWaterlineWGSL = R"WGSL(
// 1 where the steel at the point `q` goes up through the surface, less where it lies in it: the waves wash over a bar
// like that and only break on what stands. The slice is a metre thick, so its depths are metres.
fn stands(q: vec2<i32>) -> f32 {
  if (any(q < vec2<i32>(0)) || any(q >= vec2<i32>(textureDimensions(slice)))) { return 0.0; }
  let z = textureLoad(slice, q, 0);
  if (z >= 1.0) { return 0.0; }
  // A wall is drawn leaning (encode_ocean_slice()), so it goes up this much from one texel to the next.
  let step = 0.5 * P.x / max(2.5 * P.x, 0.15);
  for (var i = 0; i < 4; i++) {
    let way = vec2<i32>(i32(i == 0) - i32(i == 1), i32(i == 2) - i32(i == 3));
    let next = textureLoad(slice, clamp(q + way, vec2<i32>(0), vec2<i32>(textureDimensions(slice)) - 1), 0);
    if (next < 1.0 && abs(next - z) > 0.85 * step) { return 1.0; }
  }
  return 0.1;
}
fn stands_around(at: vec2<f32>, radius: f32, taps: i32) -> f32 {
  var s = 0.0;
  var w = 0.0;
  for (var i = 0; i < taps; i++) {
    let r = sqrt((f32(i) + 0.5) / f32(taps));
    let a = f32(i) * 2.399963;
    w += 1.0 - r * r;
    s += (1.0 - r * r) * stands(vec2<i32>(floor(at + vec2<f32>(cos(a), sin(a)) * r * radius)));
  }
  return s / w;
}
// How much more steel there is within `radius` ahead, along the waves, than back.
fn ahead_of(at: vec2<f32>, along: vec2<f32>, radius: f32) -> f32 {
  var s = 0.0;
  for (var i = 0; i < 384; i++) {
    let r = sqrt((f32(i) + 0.5) / 384.0);
    let a = f32(i) * 2.399963;
    let u = vec2<f32>(cos(a), sin(a)) * r;
    s += (1.0 - r * r) * dot(u, along) * full_at(at + u * radius / P.x);
  }
  return clamp(s * (5.89 / 192.0), -1.0, 1.0);
}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let size = vec2<i32>(textureDimensions(slice));
  let at = (vec2<f32>(id.xy) + 0.5) * vec2<f32>(size) / vec2<f32>(textureDimensions(dst));
  let near = stands_around(at, max((0.9 + 0.3 * P.w) / P.x, 1.5), 64);
  let wide = stands_around(at, max(9.0 / P.x, 3.0), 160);
  // Back against the waves, in a wedge that widens: what is there sent its foam here, less the further it has come.
  let back = vec2<f32>(-P.y, P.z); // +y is up in the slice
  var lee = 0.0;
  for (var i = 0; i < 128; i++) {
    let along = (f32(i) + 0.5) / 128.0;
    let d = along * 40.0;
    let side = (fract(f32(i) * 0.618034) - 0.5) * (0.8 + 0.22 * d);
    lee += (1.0 - along) * stands(vec2<i32>(floor(at + (back * d + vec2<f32>(-back.y, back.x) * side) / P.x)));
  }
  let pile = 0.2 * ahead_of(at, -back, 3.0) + 0.5 * ahead_of(at, -back, 8.0) + 0.3 * ahead_of(at, -back, 18.0);
  textureStore(dst, id.xy, vec4<f32>(clamp(vec3<f32>(sqrt(near * 5.0), sqrt(wide * 3.0), lee / 10.0), vec3<f32>(0.0), vec3<f32>(1.0)), pile));
}
)WGSL";

// The spray thrown up where the waves hit the model. `kOceanSprayFindWGSL`, run when the slices at the crests' levels
// are made: the points of the steel's outline that face the waves, one for each square of about 4 m that has any.
// Follows kOceanSliceWGSL.
inline constexpr const char *kOceanSprayFindWGSL = R"WGSL(
struct Points {
  count: atomic<u32>,
  at: array<vec4<f32>, {{POINTS}}>, // xy: metres from the slice's corner, z: how long it is, w: how solid what is there is
  out: array<vec4<f32>, {{POINTS}}>, // xy: the way the wall faces there, z: 1 a broad wall .. 0 a slender brace, w: P.w
};
@group(0) @binding(3) var<storage, read_write> points: Points;
// Here P.w is how high the slice is above the still water.

fn steel(q: vec2<i32>) -> bool {
  let size = vec2<i32>(textureDimensions(slice));
  return all(q >= vec2<i32>(0)) && all(q < size) && textureLoad(slice, q, 0) < 1.0;
}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let size = f32(textureDimensions(slice).x);
  let cell = max(i32(textureDimensions(slice).x / 64u), i32(ceil(4.0 / P.x)));
  if (any(vec2<i32>(id.xy) * cell >= vec2<i32>(textureDimensions(slice)))) { return; }
  let back = vec2<f32>(-P.y, P.z); // to where the waves come from; +y is up in the slice
  let away = vec2<i32>(round(back * 2.0));
  var n = 0.0;
  var sum = vec2<f32>(0.0);
  var sq = vec3<f32>(0.0); // xx, xy, yy, from the middle of the square
  for (var j = 0; j < cell; j++) {
    for (var i = 0; i < cell; i++) {
      let q = vec2<i32>(id.xy) * cell + vec2<i32>(i, j);
      if (steel(q) && !steel(q + away) && !steel(q + 2 * away) && full_at(vec2<f32>(q + 3 * away)) < 0.9) {
        n += 1.0;
        sum += vec2<f32>(q) + 0.5;
        let c = vec2<f32>(vec2<i32>(i, j)) + 0.5 - 0.5 * f32(cell);
        sq += vec3<f32>(c.x * c.x, c.x * c.y, c.y * c.y);
      }
    }
  }
  if (n < 1.0) { return; }
  let at = sum / n;
  let slot = atomicAdd(&points.count, 1u);
  if (slot >= {{POINTS}}u) { return; }
  var solid = 0.0; // within 4 m of a point behind the wall
  for (var i = 0; i < 64; i++) {
    let r = sqrt((f32(i) + 0.5) / 64.0);
    let a = f32(i) * 2.399963;
    solid += full_at(at + (vec2<f32>(cos(a), sin(a)) * r * 4.0 - back * 2.0) / P.x) * (1.0 - r * r) / 32.0;
  }
  solid = min(solid * 1.2, 1.0);
  // The wall faces away from what is full. Where nothing is, at a plate alone, across the way its outline runs here.
  var out = vec2<f32>(0.0);
  for (var i = 0; i < 64; i++) {
    let r = sqrt((f32(i) + 0.5) / 64.0);
    let a = f32(i) * 2.399963;
    let o = vec2<f32>(cos(a), sin(a)) * r;
    out += o * (1.0 - full_at(at + o * max(1.5 / P.x, 6.0)));
  }
  let mid = at - vec2<f32>(vec2<i32>(id.xy) * cell) - 0.5 * f32(cell);
  let v = sq / n - vec3<f32>(mid.x * mid.x, mid.x * mid.y, mid.y * mid.y);
  let turn = 0.5 * atan2(2.0 * v.y, v.x - v.z);
  let across = vec2<f32>(-sin(turn), cos(turn));
  if (length(out) < 5.0 && max(v.x, v.z) > 4.0) { out += 10.0 * across * select(-1.0, 1.0, dot(across, back) >= 0.0); }
  out = normalize(out + back * 0.5);
  // How far the wall runs on to both sides, of 4 m: a plate is broad too, though there is nothing behind it.
  var run = 0.0;
  for (var side = -1.0; side < 2.0; side += 2.0) {
    for (var i = 1; i <= 8; i++) {
      let next = at + vec2<f32>(out.y, -out.x) * side * 0.5 * f32(i) / P.x;
      var on = false;
      for (var d = -2; d <= 2; d++) { on = on || steel(vec2<i32>(floor(next + out * f32(d)))); }
      if (!on) { break; }
      run += 1.0 / 16.0;
    }
  }
  let broad = max(smoothstep(0.1, 0.6, solid), smoothstep(0.3, 0.7, run));
  // The outline is two texels deep here, seen along the waves.
  let long = min(0.5 * n / max(dot(out, back), 0.35), 1.4 * f32(cell)) * P.x;
  points.at[slot] = vec4<f32>(vec2<f32>(at.x, size - at.y) * P.x, long, solid);
  points.out[slot] = vec4<f32>(out.x, -out.y, broad, P.w);
}
)WGSL";

// And `kOceanSprayFlyWGSL`, each frame: the spray in the air. It looks back over the waves of the last seconds, which
// are known for any moment, for the times when one hit the model at a point, and what flies now are the bursts they
// threw up there, each where its age puts it. Nothing is kept from the frame before. Follows kOceanNoiseWGSL.
inline constexpr const char *kOceanSprayFlyWGSL = R"WGSL(
const G: f32 = 9.81;
struct SprayU {
  past: vec4<f32>,  // the time from one look at the waves to the next (s), how long ago the last was, its number, waves in use
  place: vec4<f32>, // the slice's corner (m), the level of the still water, how much spray there is
  sea: vec4<f32>,   // the way the waves go (unit), their significant height, from one slice of the crests to the next (m)
  wind: vec4<f32>,  // m/s
  waves: array<array<vec4<f32>, 2>, {{WAVES}}>, // k, amplitude, phase now; angular frequency
};
struct Points { count: u32, at: array<vec4<f32>, {{POINTS}}>, out: array<vec4<f32>, {{POINTS}}> };
struct Burst {
  at: vec4<f32>,   // world: where the water that was thrown out with no speed is now; w: 0 a jet, 1 its mist
  size: vec4<f32>, // how far the fastest has come: along the wall, out from it, up (m); w: optical depth, 0: none
  axis: vec4<f32>, // the direction along the wall, a random number, how far it is through its life (0..1)
  foot: vec4<f32>, // x: how the water it was thrown out of rose along the wall, y: 1 thrown past the wall's end
};
struct Args { corners: u32, bursts: atomic<u32>, first: u32, base: u32 };
@group(0) @binding(0) var<uniform> S: SprayU;
@group(0) @binding(1) var<storage, read> points: Points;
@group(0) @binding(2) var<storage, read_write> bursts: array<Burst>;
@group(0) @binding(3) var<storage, read_write> args: Args;

fn rand01(s: u32) -> f32 { return f32(pcgHash(s) >> 8u) / 16777216.0; }
// The height of the water `age` seconds ago, and what a wall there feels of it: most just before the crest.
fn water(xy: vec2<f32>, age: f32) -> vec2<f32> {
  var h = vec2<f32>(0.0);
  for (var i = 0; i < i32(S.past.w); i++) {
    let w = S.waves[i];
    let a = dot(w[0].xy, xy) + w[0].w + w[1].x * age;
    let c = w[0].z * cos(a);
    h += vec2<f32>(c, c + 0.6 * w[1].x * w[0].z * sin(a));
  }
  return h;
}
fn add(b: Burst) {
  if (b.size.w <= 0.0) { return; } // kOceanSprayWGSL counts on it
  let i = atomicAdd(&args.bursts, 1u);
  if (i < {{BURSTS}}u) { bursts[i] = b; } else { atomicSub(&args.bursts, 1u); }
}

// Whether the steel at a point, a wall or a brace, is also there in another of the crests' slices.
fn goes_on(own: u32, level: f32) -> bool {
  for (var i = 0u; i < min(points.count, {{POINTS}}u); i++) {
    if (abs(points.out[i].w - level) < 0.5 * S.sea.w && abs(points.out[i].z - points.out[own].z) < 0.5 &&
        distance(points.at[i].xy, points.at[own].xy) < 5.0) { return true; }
  }
  return false;
}

const LOOKS: i32 = {{LOOKS}};
const ASIDE: i32 = 3; // a hit is the hardest of so many looks before and after it
@compute @workgroup_size(8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= min(points.count, {{POINTS}}u)) { return; }
  let p = points.at[id.x];
  let xy = S.place.xy + p.xy;
  let hs = S.sea.z;
  let own = pcgHash(u32(p.x * 16.0) + pcgHash(u32(p.y * 16.0)));
  var felt = array<f32, LOOKS>();
  for (var i = 0; i < LOOKS; i++) { felt[i] = water(xy, S.past.y + f32(i - ASIDE - 1) * S.past.x).y; }
  for (var i = ASIDE; i < LOOKS - ASIDE; i++) {
    var hardest = true;
    for (var j = 1; j <= ASIDE; j++) { hardest = hardest && felt[i] >= felt[i - j] && felt[i] > felt[i + j]; }
    if (!hardest) { continue; }
    let bow = felt[i - 1] - 2.0 * felt[i] + felt[i + 1];
    let hit_age = S.past.y + (f32(i - ASIDE - 1) + clamp(0.5 * (felt[i - 1] - felt[i + 1]) / min(bow, -1e-6), -0.5, 0.5)) * S.past.x;
    let number = u32(i32(S.past.z) + 65536 - i) % 65536u;
    let seed = pcgHash(own + number * 911u);
    let age = hit_age - 0.3 * rand01(seed + 6u); // not all along a wall at the same moment
    if (age <= 0.0) { continue; }
    // The slice that is nearest to the crest that comes right after, which is about as high as what is felt, has the
    // points for it, or for what ends below that the highest one it is in.
    let level = points.out[id.x].w;
    let nearest = (clamp(round(felt[i] / S.sea.w - 0.6), 0.0, 2.0) + 0.6) * S.sea.w;
    var used = level < nearest + 0.3 * S.sea.w;
    for (var above = level + S.sea.w; used && above < nearest + 0.3 * S.sea.w; above += S.sea.w) {
      used = !goes_on(id.x, above);
    }
    if (!used) { continue; }
    // A deck's side has nothing below it: the waves go through under it, and only the top of one that is high enough
    // hits it.
    var hung = 1.0;
    if (level > S.sea.w && points.out[id.x].z > 0.5 && !goes_on(id.x, level - S.sea.w)) {
      hung = smoothstep(0.0, 0.3, (felt[i] - level) / hs) * 0.6;
    }
    let crest = water(xy, age).x;
    let hit = smoothstep(0.33, 1.1, felt[i] / (0.5 * hs) + 0.25 * (rand01(seed) - 0.5));
    // How high it goes: a wide wall that faces the waves sends the whole of one up, it goes round a slender tube and
    // slides along a wall that is turned away, which has only a low wash.
    let out = points.out[id.x].xy;
    let along = vec2<f32>(out.y, -out.x);
    let faces = clamp(-dot(out, S.sea.xy), 0.0, 1.0);
    let broad = points.out[id.x].z;
    let square = mix(1.0, smoothstep(0.25, 0.9, faces), broad);
    let high = hit * hs * mix(0.24, 1.2, broad) * mix(0.3, 1.0, faces) * mix(0.15, 1.0, square) * (0.8 + 0.4 * rand01(seed + 1u)) * smoothstep(1.2, 6.0, hs) * hung;
    if (high < 0.5) { continue; }
    // Along a wall each runs into the next one; a brace's is as wide as the brace.
    let wide = mix(0.5 * p.z + 0.2, 0.7 * p.z + 0.4, broad);
    let slide = along * dot(along, S.sea.xy) * 0.2 * sqrt(2.0 * G * high);
    // From the top of what piles up there, about as pile_at() of kOceanCommonWGSL has it, and as that slopes.
    let pile = 0.42 * min(S.place.w, 1.0) * p.w * faces;
    let start = vec3<f32>(xy, S.place.z + crest + pile * max(crest + 0.3 * hs, 0.0) - 0.5);
    let rise = (water(xy + along * wide, age).x - water(xy - along * wide, age).x) * (1.0 + pile) / (2.0 * wide);
    let foot = vec4<f32>(clamp(rise, -0.8, 0.8), min(2.0 * abs(dot(along, S.sea.xy)), 1.0), 0.0, 0.0);
    // Little is thrown off a wall the waves only run along, and from its end all of it is seen at once.
    let strength = S.place.w * smoothstep(0.0, 0.25, hit) * mix(0.18, 1.0, broad) * mix(0.03, 1.0, square * square);

    // The jet: thrown up hard, held back a little by the air, and it falls again.
    let slow = 1.7; // s until the air has stopped it
    let up = sqrt(2.0 * G * high) * 1.25;
    let gone = slow * (1.0 - exp(-age / slow));
    let life = 2.0 * up / G * 1.15 + 0.4;
    if (age < life) {
      let far = up * gone + 0.4;
      var b: Burst;
      b.at = vec4<f32>(start.xy + slide * gone + S.wind.xy * 0.12 * (age - gone), start.z - G * slow * (age - gone), 0.0);
      b.size = vec4<f32>(wide + 0.1 * far, 0.7 + 0.2 * far, far,
                         strength * (5.0 + 45.0 / (1.0 + 1.3 * age * age)) * smoothstep(0.0, 0.12, age) *
                             (1.0 - smoothstep(0.55, 1.0, age / life)));
      b.axis = vec4<f32>(along, rand01(seed + 3u), age / life);
      b.foot = foot;
      add(b);
    }
    // Its mist: soon stopped, then the wind has it.
    let soft = 0.9;
    let still = soft * (1.0 - exp(-age / soft));
    let stays = 2.8 + 1.8 * rand01(seed + 4u);
    if (age < stays) {
      let far = high * 1.15 * still / soft + 0.5 + 0.5 * age;
      var b: Burst;
      b.at = vec4<f32>(start.xy + slide * still + S.wind.xy * 0.35 * (age - still), start.z - 0.6 * (age - still), 1.0);
      b.size = vec4<f32>(wide + 0.3 * far, 0.8 + 0.4 * far, far,
                         strength * 3.5 * smoothstep(0.1, 0.8, age) * smoothstep(1.0, 7.0, high) * pow(1.0 - age / stays, 1.8));
      b.axis = vec4<f32>(along, rand01(seed + 5u), age / stays);
      b.foot = foot;
      add(b);
    }
  }
}
)WGSL";

// How wet the steel is: for each part of the model (what stands, and each floating structure) a map over its own square
// of the sea and up through the waves' reach, in `LEVELS` levels as the part itself sees them, one part's after the
// other's. Each place has how long ago the water was last there, as what comes of it: r the film that runs off (1 when
// it has just left .. 0), g how damp it still is (1 .. 0 when WINDOW seconds are over), b whether it is under water now
// for sure (the small waves are not in it), a the first moments, when white water streams off. All of it is worked out
// anew from the waves of the CPU's table, at whole seconds of the past and with the waves' own curve between them:
// nothing is kept, and a wet edge does not jump from one moment to the next.
inline constexpr const char *kOceanWetWGSL = R"WGSL(
const WAVES: u32 = {{WAVES}}u;
const SAMPLES: u32 = {{SAMPLES}}u; // the present, then whole seconds back from it
const LEVELS: u32 = {{LEVELS}}u;
const WINDOW: f32 = {{WINDOW}};
struct Wave {
  k: vec2<f32>,
  amp: f32,
  omega: f32,
  now: f32,          // its phase at present, and at the first whole second before
  first: f32,
  turn: vec2<f32>,   // exp(i omega 1 s)
};
struct WetU {
  info: vec4<f32>,                         // x: waves in use, y: how far spray and run-up reach over the water (m),
                                           // z: significant wave height, w: seconds since the first whole one
  line: vec4<f32>,                         // where lineTex lies: min xy, 1 / size, how much of it there is
  span: vec4<f32>,                         // the lowest level and the highest, from the still water (m)
  boxes: array<vec4<f32>, 4>,              // min xy, size xy; no size: there is no such part
  planes: array<vec4<f32>, 4u * SAMPLES>,  // the part's own lift (x) and slopes (yz) at the sample
  rates: array<vec4<f32>, 4u * SAMPLES>,   // and how fast they change (1/s)
  waves: array<Wave, WAVES>,
};
@group(0) @binding(0) var<storage, read> W: WetU;
@group(0) @binding(1) var wetOut: texture_storage_3d<rgba16float, write>;
@group(0) @binding(2) var lineTex: texture_2d<f32>; // kOceanWaterlineWGSL

// As pile_at() of kOceanCommonWGSL, but between the texels it takes the nearest.
fn pile_at(p: vec2<f32>) -> f32 {
  let uv = (p - W.line.xy) * W.line.z;
  if (W.line.w <= 0.0 || any(uv <= vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) { return 0.0; }
  let b = textureLoad(lineTex, vec2<i32>(vec2<f32>(uv.x, 1.0 - uv.y) * vec2<f32>(textureDimensions(lineTex))), 0).w;
  return W.line.w * select(0.35, 0.42, b > 0.0) * b;
}

fn turned(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// The water's height between two samples, u = 0 at the older one, from the heights (x) and how fast they rise (y).
struct Curve { h: f32, rise: f32, b: f32, c: f32 };
fn curve(older: vec2<f32>, newer: vec2<f32>, seconds: f32) -> Curve {
  let d = newer.x - older.x;
  let r = vec2<f32>(older.y, newer.y) * seconds;
  return Curve(older.x, r.x, 3.0 * d - 2.0 * r.x - r.y, r.x + r.y - 2.0 * d);
}
fn on(c: Curve, u: f32) -> f32 {
  return c.h + u * (c.rise + u * (c.b + u * c.c));
}

// What is left `age` seconds after the water was there: the film, how damp it is, the white water.
fn leaves(age: f32) -> vec3<f32> {
  let left = clamp(1.0 - age / WINDOW, 0.0, 1.0);
  return vec3<f32>(exp(-age / 5.0) * smoothstep(0.0, 0.3, left), left * sqrt(left), exp(-age / 1.2));
}

@compute @workgroup_size(8, 8)
fn wet(@builtin(global_invocation_id) id: vec3<u32>) {
  let box = W.boxes[id.z];
  if (box.z <= 0.0) { return; }
  let p = box.xy + (vec2<f32>(id.xy) + 0.5) / vec2<f32>(textureDimensions(wetOut).xy) * box.zw;
  var water: array<vec2<f32>, SAMPLES>; // height and how fast it rises
  for (var i = 0u; i < u32(W.info.x); i++) {
    let w = W.waves[i];
    let at = dot(w.k, p);
    water[0] += w.amp * vec2<f32>(cos(at + w.now), w.omega * sin(at + w.now));
    var c = w.amp * vec2<f32>(cos(at + w.first), sin(at + w.first));
    for (var s = 1u; s < SAMPLES; s++) {
      water[s] += vec2<f32>(c.x, w.omega * c.y);
      c = turned(c, w.turn);
    }
  }
  let pile = pile_at(p);
  for (var s = 0u; s < SAMPLES; s++) {
    let c = water[s].x + 0.3 * W.info.z;
    let root = sqrt(c * c + 0.02 * W.info.z * W.info.z);
    let plane = W.planes[id.z * SAMPLES + s];
    let rate = W.rates[id.z * SAMPLES + s];
    water[s] = vec2<f32>(water[s].x + pile * 0.5 * (c + root) - plane.x - dot(plane.yz, p),
                         water[s].y * (1.0 + pile * 0.5 * (1.0 + c / max(root, 1e-4))) - rate.x - dot(rate.yz, p));
  }

  // Back in time and up: the last time the water was at a level is not after the last time it was at a lower one.
  let step = (W.span.y - W.span.x) / f32(LEVELS);
  let ragged = 2.5 * step; // no wave ends in a line: this far above its top the steel is wet in part
  var left: array<vec3<f32>, LEVELS>;
  var level = 0u;
  for (var s = 0u; s + 1u < SAMPLES && level < LEVELS; s++) {
    let seconds = select(1.0, W.info.w, s == 0u);
    let since = select(W.info.w + f32(s) - 1.0, 0.0, s == 0u); // since the newer end
    let c = curve(water[s + 1u], water[s], seconds);
    var top = select(1.0, 0.0, water[s + 1u].x > water[s].x); // where it is highest
    if (water[s + 1u].y > 0.0 && water[s].y < 0.0) {
      top = clamp(c.rise / max(sqrt(max(c.b * c.b - 3.0 * c.c * c.rise, 0.0)) - c.b, 1e-6), 0.0, 1.0);
    }
    let highest = max(on(c, top), water[s].x);
    while (level < LEVELS) {
      let z = W.span.x + (f32(level) + 0.5) * step - W.info.y;
      if (z > highest) { break; }
      var a = since;
      if (water[s].x < z) { // it fell past the level after it was highest
        var lo = top;
        var hi = 1.0;
        for (var i = 0; i < 6; i++) {
          let mid = 0.5 * (lo + hi);
          if (on(c, mid) >= z) { lo = mid; } else { hi = mid; }
        }
        a += (1.0 - 0.5 * (lo + hi)) * seconds;
      }
      left[level] = max(left[level], leaves(a));
      level++;
    }
    for (var l = level; l < min(level + 3u, LEVELS); l++) {
      let z = W.span.x + (f32(l) + 0.5) * step - W.info.y;
      left[l] = max(left[l], leaves(since + (1.0 - top) * seconds) * (1.0 - smoothstep(0.0, ragged, z - highest)));
    }
  }

  for (var l = 0u; l < LEVELS; l++) {
    let z = W.span.x + (f32(l) + 0.5) * step;
    let under = smoothstep(0.0, 1.0, water[0].x - 0.3 * W.info.z - z);
    textureStore(wetOut, vec3<u32>(id.xy, id.z * LEVELS + l), vec4<f32>(left[l].xy, under, left[l].z));
  }
}
)WGSL";

// The sky as the background while the ocean is on, for a PERSPECTIVE camera (new, not from web-ocean,
// which builds its own atmosphere for this instead -- see this file's top comment): a fullscreen triangle
// whose vertex shader hands each corner a world-space view ray (reconstructed from the camera's basis and
// tan(fov/2), via SkyU -- see Ocean::draw_sky's comment for the derivation), interpolated correctly across
// the triangle because every corner's clip w is the same (1.0); the fragment shader samples the same
// image-based-lighting group the surface reads (group 1), so the background is exactly the sky the ocean
// reflects. Drawn first, before the opaque model, with no depth write: the renderer already clears depth
// to the far plane (reversed-Z), so it is naturally drawn over wherever nothing else is, and whatever is
// behind the model would have won anyway. Orthographic cameras keep the flat colour (set_ocean's own
// Renderer::set_background call) instead: an orthographic projection's rays are parallel, so the "right"
// answer there already IS one flat colour, not a per-pixel gradient.
inline constexpr const char *kOceanSkyBgWGSL = R"WGSL(
struct Frame {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    light_dir: vec4<f32>,
    params: vec4<f32>,
    clip_info: vec4<u32>,
    clip: array<vec4<f32>, 6>,
    cap_color: vec4<f32>,
    fx: vec4<f32>,
    fx_info: vec4<u32>,
    env_rot: array<vec4<f32>, 3>,
};
@group(0) @binding(0) var<uniform> F: Frame;
const PI: f32 = 3.14159265358979;

struct SkyU {
  camRight: vec4<f32>, // world xyz * tan(fovX / 2), w: a pixel in radians
  camUp:    vec4<f32>, // world xyz * tan(fovY / 2), w unused
  camFwd:   vec4<f32>, // world xyz (unit), w: 1 = sky all the way down to the sea
};
@group(1) @binding(0) var<uniform> S: SkyU;
@group(1) @binding(1) var<uniform> C: CloudU;

// The SAME slot number (2), and the same bind group object, as the main pipeline's own environment group
// (and the ocean surface's -- see ocean_gpu.h's constructor comment for why).
@group(2) @binding(0) var env_samp: sampler;
@group(2) @binding(1) var env_spec: texture_2d<f32>;

fn env_uv(d: vec3<f32>) -> vec2<f32> {
  let e = normalize(vec3<f32>(dot(F.env_rot[0].xyz, d), dot(F.env_rot[1].xyz, d), dot(F.env_rot[2].xyz, d)));
  return vec2<f32>(atan2(e.x, -e.z) / (2.0 * PI) + 0.5, acos(clamp(e.y, -1.0, 1.0)) / PI);
}

struct VO { @builtin(position) pos: vec4<f32>, @location(0) dir: vec3<f32> };

@vertex fn vs(@builtin(vertex_index) i: u32) -> VO {
  // The standard oversized fullscreen triangle: i in 0..2 -> NDC (-1,-1), (3,-1), (-1,3), which covers
  // the [-1,1] viewport exactly once each (the extra area outside it is clipped).
  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
  var o: VO;
  o.pos = vec4<f32>(p, 0.0, 1.0);
  o.dir = S.camFwd.xyz + p.x * S.camRight.xyz + p.y * S.camUp.xyz;
  return o;
}

@fragment fn fs(in: VO) -> @location(0) vec4<f32> {
  // From high up the curved sea ends well below eye level: down to there it is still sky.
  var dir = normalize(in.dir);
  if (S.camFwd.w > 0.5) { dir.z = max(dir.z, 0.01); }
  dir = normalize(dir);
  var c = textureSampleLevel(env_spec, env_samp, env_uv(dir), 0.0).rgb;
  if (max(C.layers.x, C.layers.y) > 0.0) {
    let cloud = clouds_at(normalize(in.dir), S.camRight.w);
    c = c * (1.0 - cloud.a) + cloud.rgb;
  }
  if ((F.fx_info.y & 1u) != 0u) { return vec4<f32>(c, 1.0); } // FX_LINEAR, the HDR target
  let v = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
  return vec4<f32>(select(1.055 * pow(v, vec3<f32>(1.0 / 2.4)) - 0.055, v * 12.92, v <= vec3<f32>(0.0031308)), 1.0);
}
)WGSL";

} // namespace adacpp::render::detail
