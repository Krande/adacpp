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
  let sh = 1.0 / cosh(clamp(beta * theta, -20.0, 20.0));
  return beta / (2.0 * tanh(beta * PI)) * sh * sh;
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

// A tileable foam micro-structure (R/G bubble lace at two scales; B a web, highest on its threads, that closes to a
// sheet as less of it is asked for; A rows drawn out along x), built once at startup: what the surface shader breaks
// the foam up with.
inline constexpr const char *kOceanFoamTexWGSL = R"WGSL(
@group(0) @binding(0) var dst: texture_storage_2d<rgba8unorm, write>;
const SIZE: f32 = 512.0;

fn h2(i: vec2<i32>, salt: u32) -> vec2<f32> {
  let h = pcgHash((u32(i.x) * 73856093u) ^ pcgHash(u32(i.y) * 19349663u + salt));
  let h2v = pcgHash(h + 0x9e3779b9u);
  return vec2<f32>(f32(h >> 8u), f32(h2v >> 8u)) / 16777216.0;
}
fn bubbles(uv: vec2<f32>, period: i32, salt: u32, rmin: f32, rmax: f32) -> f32 {
  let w = vec2<f32>(pfbm(uv * f32(period) * 0.5, period / 2, 3), pfbm(uv * f32(period) * 0.5 + 17.0, period / 2, 3));
  let p = uv * f32(period) + w * 0.9;
  let ip = vec2<i32>(floor(p));
  let fp = p - floor(p);
  var v = 9.0;
  for (var j = -1; j <= 1; j++) {
    for (var i = -1; i <= 1; i++) {
      let o = vec2<i32>(i, j);
      let cell = ((ip + o) % period + period) % period;
      let hh = h2(cell, salt);
      let r = vec2<f32>(o) + hh * 0.9 + 0.05 - fp;
      let rad = mix(rmin, rmax, h2(cell, salt + 7u).x);
      v = min(v, length(r) / rad);
    }
  }
  return smoothstep(0.8, 1.25, v);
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
  let m1 = smoothstep(-0.14, 0.06, pfbm(uv * 10.0 + w1 * 1.4, 10, 5));
  let w2 = vec2<f32>(pfbm(uv * 12.0 + 1.3, 12, 2), pfbm(uv * 12.0 + 7.9, 12, 2));
  let m2 = smoothstep(-0.16, 0.04, pfbm(uv * 27.0 + w2 * 0.9, 27, 4));
  let b3 = bubbles(uv, 29, 37u, 0.06, 0.45);
  let b4 = bubbles(uv, 61, 53u, 0.05, 0.42);
  let dens = pfbm(uv * 4.0, 4, 5) * 0.5 + 0.5;
  let threads = max(web(uv, 8, 71u), 0.9 * web(uv, 19, 83u)) * (0.72 + 0.45 * pfbm(uv * 9.0 + 5.0, 9, 4));
  let fineD = pfbm(uv * 16.0, 16, 3) * 0.5 + 0.5;
  let big = m1 * (0.55 + 0.45 * m2) * (0.75 + 0.25 * b3);
  let fine = 0.45 + 0.55 * b3 * (0.7 + 0.3 * b4);
  let rows = pfbm(uv * vec2<f32>(3.0, 18.0) + w1 * 0.35, 3, 5);
  let streak = 1.0 - smoothstep(0.0, 0.45, abs(rows));
  textureStore(dst, id.xy, vec4<f32>(clamp(big * 0.6 + dens * 0.4, 0.0, 1.0), clamp(fine * 0.8 + fineD * 0.2, 0.0, 1.0),
                                        clamp(threads, 0.0, 1.0), streak));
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
// The height of the surface over its still level above the world point `p`: the point that has moved there.
fn surface_height(p: vec2<f32>) -> f32 {
  let cell = grid_cell(p);
  var d = surface_disp(p, cell);
  for (var i = 0; i < 3; i++) { d = surface_disp(p - d.xz, cell); }
  return d.y;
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
};

// `at`: a direction, and how far out along it (0..1, then on to 2 at the horizon; ocean_gpu.cpp's grid_mesh()).
@vertex fn vs(@location(0) at: vec3<f32>) -> VSOut {
  let r = U.grid.x * sinh(U.grid.y * min(at.z, 1.0)) * pow(U.sun.w, max(at.z - 1.0, 0.0));
  let xy = at.xy * r + U.center.xy;
  let disp = surface_disp(xy, grid_cell(xy));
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
  return o;
}

fn fresnelWater(c: f32) -> f32 {
  let x = 1.0 - clamp(c, 0.0, 1.0);
  let x2 = x * x;
  return 0.02 + 0.98 * x2 * x2 * x;
}

fn foamPattern(xy: vec2<f32>, t: f32) -> f32 {
  let a = textureSample(foamTex, sampR, xy * 0.23 + vec2<f32>(0.013, 0.0) * t).r;
  let b = textureSample(foamTex, sampR, xy * 0.71 + vec2<f32>(0.37, 0.71)).g;
  return a * 0.78 + b * 0.22;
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
    s += dv.xy;
    let w = 1.0 - smoothstep(3.0, 12.0, fp * invL);
    smooth_s += w * dv.xy;
    rough += (1.0 - w) * 0.5 * (mv.x + mv.y);
    jxx += dv.z; jzz += dv.w; jxz += av.w;
    cov += vec3<f32>(max(mv.x - dv.x * dv.x, 0.0), max(mv.y - dv.y * dv.y, 0.0), mv.z - dv.x * dv.y);
  }
  let Ld = U.sun.xyz;
  let lit = sun_reach(in.rel, 0.3, 16);

  let unres = U.misc.z + 0.0035 * smoothstep(30.0, 500.0, dist);
  cov.x += unres; cov.y += unres;
  let jx = max(1.0 + jxx, 0.15);
  let jz = max(1.0 + jzz, 0.15);
  var sl = vec2<f32>(s.x / jx, s.y / jz);
  if (curved()) { sl -= in.rel.xy / EARTH; }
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
  let spec = sunE * (Fh * Dm / (4.0 * max(V.z, 0.02))) * step(0.0, Ld.z) * lit;

  var R = reflect(-V, nrm);
  R.z = max(R.z, 0.02);
  R = normalize(R);
  let skyRefl = sky_at(R);
  let model = mirrored_model(in.rel, V, smooth_s, rough);
  let refl = skyRefl * (1.0 - model.a) + model.rgb;
  let Fr = fresnelWater(max(dot(nrm, V), 0.0));

  var body = water_body(nrm, lit);

  // Foam: white where a crest breaks (from the Jacobian fold, which has to be fairly severe, so whitecaps stay
  // scattered) or beats on the model, and the thin web that is left of it afterwards, in rows along a strong wind.
  let fresh = clamp((U.waves.y - J) * 4.0, 0.0, 1.0);
  let beaten = wash(in.rel.xy + F.cam_pos.xy, in.height);
  let cover = clamp(fresh * U.misc.w + beaten.x, 0.0, 1.5);
  let pat = foamPattern(xy, U.center.w);
  let fw = fwidth(pat) + 0.06;
  let fm = smoothstep(1.0 - cover - fw, 1.0 - cover + fw, pat);
  let white = clamp(fm * smoothstep(0.0, 0.5, cover), 0.0, 1.0);
  let down = vec2<f32>(dot(xy, U.windDir.xy), dot(xy, vec2<f32>(-U.windDir.y, U.windDir.x)));
  let rows = textureSample(foamTex, sampR, down * vec2<f32>(0.0045, 0.011)).a *
             textureSample(foamTex, sampR, down * vec2<f32>(0.0013, 0.0021) + 0.4).r;
  let old = clamp(0.6 * left_behind(xy) + 0.4 * fresh + beaten.y + U.waves.z * (0.12 + 0.5 * rows), 0.0, 0.8);
  let threads = foam_web(xy, U.center.w);
  let tw = fwidth(threads) + 0.12;
  let lace = smoothstep(1.0 - old - tw, 1.0 - old + tw, threads) * smoothstep(0.02, 0.35, old) * (0.35 + 0.5 * old);
  // Far off a pixel holds many waves, and only how much of the sea is white is left of them.
  let near = 1.0 - smoothstep(0.4, 3.0, pixel_at(in.rel) / max(V.z, 0.05));
  let foamMask = max(white, mix(old * old * 0.45, lace, near));
  let foamAlb = vec3<f32>(0.85, 0.9, 0.93);
  let foamSky = mix(skyN, vec3<f32>(dot(skyN, vec3<f32>(0.2126, 0.7152, 0.0722))), 0.6);
  let foamLit = foamAlb * (sunE * max(dot(nrm, Ld), 0.0) * 0.3 * lit + foamSky * 1.2 * mix(0.75, 1.0, lit));

  if (U.ext.w > 0.5) { body = see_through(in.pos, in.rel, -V, sl, body); }
  var col = body * (1.0 - Fr) + refl * Fr + spec;
  col = mix(col, foamLit * mix(0.85, 1.25, white), foamMask * 0.95);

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

// The spray in the air (kOceanSprayFlyWGSL): a soft sprite each, drawn after the surface in the same pass. They fade
// out close in front of the scene behind them, not to be seen as the flat pictures they are. Follows kOceanCommonWGSL.
inline constexpr const char *kOceanSprayWGSL = R"WGSL(
struct Sprite { at: vec4<f32>, move_: vec4<f32>, look: vec4<f32> };
@group(1) @binding(12) var<storage, read> sprites: array<Sprite>;
struct VOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) at: vec2<f32>, // -1..1 across the sprite
  @location(1) rel: vec3<f32>,
  @location(2) @interpolate(flat) look: vec4<f32>,
  @location(3) @interpolate(flat) size: vec3<f32>, // its radius, how opaque it is, the water's height under it
};

@vertex fn vs(@builtin(vertex_index) corner: u32, @builtin(instance_index) i: u32) -> VOut {
  let s = sprites[i];
  let at = vec2<f32>(f32(corner % 2u), f32(((corner + 1u) / 3u) % 2u)) * 2.0 - 1.0;
  let middle = s.at.xyz - F.cam_pos.xyz;
  let V = select(-normalize(middle), -U.fwd.xyz, U.fwd.w > 0.5);
  var tall = s.move_.xyz - V * dot(s.move_.xyz, V);
  if (dot(tall, tall) < 1e-3) { tall = vec3<f32>(0.0, 0.0, 1.0) - V * V.z; }
  tall = normalize(tall + vec3<f32>(1e-4, 0.0, 0.0));
  let rel = middle + s.at.w * (normalize(cross(tall, V)) * at.x + tall * at.y * s.look.w);
  var o: VOut;
  o.pos = F.view_proj * vec4<f32>(rel + F.cam_pos.xyz, 1.0);
  // Not where the water is cut away, nor for a camera in the water, under a surface that hides it.
  if (U.cut.w > 0.5) {
    if (cut_side(middle) > 0.0) { o.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0); }
  } else if (U.fwd.w < 0.5 && F.cam_pos.z < U.center.z + surface_height(F.cam_pos.xy)) {
    o.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
  }
  o.at = at;
  o.rel = rel;
  o.look = s.look;
  o.size = vec3<f32>(s.at.w, s.move_.w, U.center.z + surface_height(s.at.xy));
  return o;
}
@fragment fn fs(in: VOut) -> @location(0) vec4<f32> {
  let r2 = dot(in.at, in.at);
  // Torn up more and more as it gets older, in the grain of the foam's own noise.
  let where_ = in.at * vec2<f32>(0.075, 0.045) * max(sqrt(in.size.x), 1.7) + in.look.yz;
  let coarse = textureSample(foamTex, sampR, where_).rg;
  let fine = textureSample(foamTex, sampR, where_ * 3.7 + 0.3).rg;
  let grain = coarse.x * 0.45 + fine.x * 0.35 + fine.y * 0.2;
  let body = (1.0 - r2) * (0.1 + 1.6 * grain * grain + 0.35 * grain);
  var a = smoothstep(0.12 + 0.3 * in.look.x, 0.55 + 0.4 * in.look.x, body) * in.size.y;
  a *= smoothstep(-0.1, 0.5, in.rel.z + F.cam_pos.z - in.size.z);
  let own = max(dot(in.rel, U.fwd.xyz), 0.0);
  let size = vec2<f32>(textureDimensions(scene_depth));
  let d = textureLoad(scene_depth, vec2<i32>(in.pos.xy), 0);
  if (d > 0.0) {
    let behind = dot(rel_at(in.pos.xy / size, d), U.fwd.xyz) - own;
    a *= clamp(behind / (0.6 * in.size.x), 0.0, 1.0);
  }
  if (U.fwd.w < 0.5) { a *= smoothstep(0.5, 3.0, own); } // not a white screen for a camera in the middle of it
  if (a < 0.004) { discard; }
  let V = normalize(in.rel);
  let lit = sun_reach(in.rel, 0.5, 4);
  let sky = sky_light(vec3<f32>(0.0, 0.0, 1.0));
  let grey = mix(sky, vec3<f32>(dot(sky, vec3<f32>(0.2126, 0.7152, 0.0722))), 0.6);
  // Light comes through it: brightest against the sun.
  let through = 0.16 + 0.5 * pow(max(dot(V, U.sun.xyz), 0.0), 6.0);
  let c = vec3<f32>(0.88, 0.92, 0.94) * (sun_light() * through * lit + grey * mix(0.8, 2.3, grain) * mix(0.8, 1.0, lit));
  return vec4<f32>(to_target(c), min(a, 0.95));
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
@group(0) @binding(1) var dst: texture_storage_2d<rgba8unorm, write>;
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

// Where the waves break on what goes through the surface: x close to it, y in a ring some metres wide, z in the lee
// of it, where the water it stirred up drifts away.
inline constexpr const char *kOceanWaterlineWGSL = R"WGSL(
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let size = vec2<i32>(textureDimensions(slice));
  let at = (vec2<f32>(id.xy) + 0.5) * vec2<f32>(size) / vec2<f32>(textureDimensions(dst));
  let near = around(at, max((0.9 + 0.3 * P.w) / P.x, 1.5), 64);
  let wide = around(at, max(9.0 / P.x, 3.0), 160);
  // Back against the waves, in a wedge that widens: what is there sent its foam here, less the further it has come.
  let back = vec2<f32>(-P.y, P.z); // +y is up in the slice
  var lee = 0.0;
  for (var i = 0; i < 128; i++) {
    let along = (f32(i) + 0.5) / 128.0;
    let d = along * 40.0;
    let side = (fract(f32(i) * 0.618034) - 0.5) * (0.8 + 0.22 * d);
    let q = vec2<i32>(floor(at + (back * d + vec2<f32>(-back.y, back.x) * side) / P.x));
    if (all(q >= vec2<i32>(0)) && all(q < size) && textureLoad(slice, q, 0) < 1.0) { lee += 1.0 - along; }
  }
  textureStore(dst, id.xy, vec4<f32>(clamp(vec3<f32>(sqrt(near * 5.0), sqrt(wide * 3.0), lee / 10.0), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
}
)WGSL";

// The spray thrown up where the waves hit the model. `kOceanSprayFindWGSL`, run when the slice at the water's level is
// made: the points of the steel's outline that face the waves, one for each of 64 x 64 cells of the slice that has any.
// Follows kOceanSliceWGSL.
inline constexpr const char *kOceanSprayFindWGSL = R"WGSL(
struct Points {
  count: atomic<u32>,
  at: array<vec4<f32>, {{POINTS}}>, // xy: metres from the slice's corner, z: how wide it is, w: how solid what is there is
};
@group(0) @binding(3) var<storage, read_write> points: Points;

fn steel(q: vec2<i32>) -> bool {
  let size = vec2<i32>(textureDimensions(slice));
  return all(q >= vec2<i32>(0)) && all(q < size) && textureLoad(slice, q, 0) < 1.0;
}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let size = f32(textureDimensions(slice).x);
  let cell = i32(textureDimensions(slice).x / 64u);
  let back = vec2<f32>(-P.y, P.z); // to where the waves come from; +y is up in the slice
  let away = vec2<i32>(round(back * 2.0));
  var n = 0.0;
  var sum = vec2<f32>(0.0);
  for (var j = 0; j < cell; j++) {
    for (var i = 0; i < cell; i++) {
      let q = vec2<i32>(id.xy) * cell + vec2<i32>(i, j);
      if (steel(q) && !steel(q + away) && !steel(q + 2 * away)) {
        n += 1.0;
        sum += vec2<f32>(q) + 0.5;
      }
    }
  }
  if (n < 1.0) { return; }
  let at = sum / n;
  let slot = atomicAdd(&points.count, 1u);
  if (slot >= {{POINTS}}u) { return; }
  let solid = clamp(around(at - back * 2.0 / P.x, 4.0 / P.x, 64) * 1.6, 0.0, 1.0);
  points.at[slot] = vec4<f32>(vec2<f32>(at.x, size - at.y) * P.x, n * P.x, solid);
}
)WGSL";

// And `kOceanSprayFlyWGSL`, each frame: the spray in the air. Time is cut into slots; in each of them a wave that is
// high at a point at that moment throws a burst up there, and what flies now are the bursts of the last few slots, each
// where its age puts it. Nothing is kept from the frame before. Follows kOceanNoiseWGSL.
inline constexpr const char *kOceanSprayFlyWGSL = R"WGSL(
const G: f32 = 9.81;
struct SprayU {
  slot: vec4<f32>,  // the slot's length (s), how much of it has gone, its number, waves in use
  place: vec4<f32>, // the slice's corner (m), the level of the still water, how much spray there is
  sea: vec4<f32>,   // the way the waves go (unit), their significant height (m)
  wind: vec4<f32>,  // m/s
  waves: array<array<vec4<f32>, 2>, {{WAVES}}>, // k, amplitude, phase now; angular frequency
};
struct Points { count: u32, at: array<vec4<f32>, {{POINTS}}> };
struct Sprite {
  at: vec4<f32>,   // world, w: its radius (m)
  move_: vec4<f32>, // m/s, w: how opaque it is
  look: vec4<f32>, // how far it is through its life (0..1), two random numbers, how long it is drawn out
};
struct Args { corners: u32, sprites: atomic<u32>, first: u32, base: u32 };
@group(0) @binding(0) var<uniform> S: SprayU;
@group(0) @binding(1) var<storage, read> points: Points;
@group(0) @binding(2) var<storage, read_write> sprites: array<Sprite>;
@group(0) @binding(3) var<storage, read_write> args: Args;

fn rand01(s: u32) -> f32 { return f32(pcgHash(s) >> 8u) / 16777216.0; }
fn water(xy: vec2<f32>, age: f32) -> f32 {
  var h = 0.0;
  for (var i = 0; i < i32(S.slot.w); i++) {
    let w = S.waves[i];
    h += w[0].z * cos(dot(w[0].xy, xy) + w[0].w + w[1].x * age);
  }
  return h;
}

@compute @workgroup_size(16, 4) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= min(points.count, {{POINTS}}u)) { return; }
  let p = points.at[id.x];
  let xy = S.place.xy + p.xy;
  let whole = fract(S.slot.y + rand01(id.x * 7919u + 3u));
  let number = u32(S.slot.z) + select(0u, 1u, whole < S.slot.y) + 65536u - id.y;
  let age = (whole + f32(id.y)) * S.slot.x;
  let seed = pcgHash(id.x * 911u + pcgHash(number % 65536u));
  let hs = S.sea.z;
  // A crest that comes in hits hard, a trough not at all.
  let h = water(xy, age);
  let hit = smoothstep(0.1, 0.85, h / (0.5 * hs) + 0.5 * (rand01(seed) - 0.5));
  // How high it goes: a wide wall sends the whole wave up, it goes round a slender tube.
  let high = hit * hs * mix(0.55, 2.0, p.w) * (0.6 + 0.8 * rand01(seed + 1u)) * smoothstep(1.2, 6.0, hs);
  if (high < 0.35) { return; }
  let now = water(xy, 0.0);
  let along = vec2<f32>(-S.sea.y, S.sea.x);
  for (var j = 0u; j < {{SPRITES}}u; j++) {
    let s = seed + 101u * (j + 1u);
    let mist = j >= {{SPRITES}}u / 2u;
    let a = rand01(s);
    let b = rand01(s + 1u);
    let c = rand01(s + 2u);
    let up = sqrt(2.0 * G * high * mix(0.15, 1.0, a)) * select(1.2, 1.35, mist);
    let slow = select(1.7, 0.75, mist);  // s until the air has stopped it
    let fall = select(G, 1.3, mist);     // drops fall, mist sinks
    let life = select(up / G * 2.0 + 0.6, 1.8 + 2.4 * c, mist);
    if (age >= life) { continue; }
    let out = along * (b - 0.5) * 1.1 * up - S.sea.xy * (0.05 + 0.3 * c) * up;
    let gone = slow * (1.0 - exp(-age / slow));
    let drift = S.wind.xy * select(0.2, 0.4, mist);
    let start = xy + along * (c - 0.5) * p.z - S.sea.xy * 0.3;
    let z = h + (up + fall * slow) * gone - fall * slow * age;
    let speed = vec3<f32>(out, up) * exp(-age / slow) + vec3<f32>(drift, -fall * slow) * (1.0 - exp(-age / slow));
    let radius = (0.3 + 0.1 * high * (0.5 + b)) * (select(0.7, 1.1, mist) + age * select(0.55, 0.75, mist));
    if (z + 0.5 * radius < now) { continue; }
    var q: Sprite;
    q.at = vec4<f32>(start + out * gone + drift * (age - gone), S.place.z + z, radius);
    q.move_ = vec4<f32>(speed, S.place.w * smoothstep(0.0, 0.15, age) * (1.0 - smoothstep(0.45, 1.0, age / life)) *
                                 select(0.95, 0.32, mist) * smoothstep(0.0, 0.3, hit) *
                                 smoothstep(-0.5, 0.6, (z - now) / radius));
    q.look = vec4<f32>(age / life, rand01(s + 3u), rand01(s + 4u), select(1.0 + 0.06 * length(speed), 1.0, mist));
    sprites[atomicAdd(&args.sprites, 1u)] = q;
  }
}
)WGSL";

// How far up the steel is wet: for each part of the model (what stands, and each floating structure, in the array's
// layers) a map over its own square of the sea with, in metres from the still water's level and as the part itself
// sees it, how high the water has just been (r: a film still runs off up to there), how high in the last minute
// (g: damp) and how high it is now (b). All of it is worked out anew from the waves of the CPU's table, at moments of
// the past that stay the same from frame to frame: nothing is kept.
inline constexpr const char *kOceanWetWGSL = R"WGSL(
const WAVES: u32 = {{WAVES}}u;
const FILM: u32 = {{FILM}}u;       // samples: the present, then the film's
const SAMPLES: u32 = {{SAMPLES}}u; // and then the damp's
struct Wave {
  k: vec2<f32>,
  amp: f32,
  now: f32,      // phase at present, at the first sample of the film and at the first of the damp
  film: f32,
  damp: f32,
  film_turn: vec2<f32>, // exp(i angle) from one sample to the one before it
  damp_turn: vec2<f32>,
  pad: vec2<f32>,
};
struct WetU {
  info: vec4<f32>,                         // x: waves in use, y: how far spray and run-up reach over the water (m)
  boxes: array<vec4<f32>, 4>,              // min xy, size xy; no size: there is no such part
  drops: array<vec4<f32>, SAMPLES>,        // how much the film (x) and the damp (y) have sunk since the sample
  planes: array<vec4<f32>, 4u * SAMPLES>,  // the part's own lift (x) and slopes (yz) at the sample
  waves: array<Wave, WAVES>,
};
@group(0) @binding(0) var<storage, read> W: WetU;
@group(0) @binding(1) var wetOut: texture_storage_2d_array<rgba16float, write>;

fn turned(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

@compute @workgroup_size(8, 8)
fn wet(@builtin(global_invocation_id) id: vec3<u32>) {
  let box = W.boxes[id.z];
  if (box.z <= 0.0) { return; }
  let p = box.xy + (vec2<f32>(id.xy) + 0.5) / vec2<f32>(textureDimensions(wetOut)) * box.zw;
  var height: array<f32, SAMPLES>;
  for (var i = 0u; i < u32(W.info.x); i++) {
    let w = W.waves[i];
    let at = dot(w.k, p);
    height[0] += w.amp * cos(at + w.now);
    var c = w.amp * vec2<f32>(cos(at + w.film), sin(at + w.film));
    for (var s = 1u; s < FILM; s++) {
      height[s] += c.x;
      c = turned(c, w.film_turn);
    }
    c = w.amp * vec2<f32>(cos(at + w.damp), sin(at + w.damp));
    for (var s = FILM; s < SAMPLES; s++) {
      height[s] += c.x;
      c = turned(c, w.damp_turn);
    }
  }
  var film = -1000.0;
  var damp = -1000.0;
  var now = 0.0;
  for (var s = 0u; s < SAMPLES; s++) {
    let plane = W.planes[id.z * SAMPLES + s];
    let h = height[s] - plane.x - dot(plane.yz, p);
    if (s == 0u) { now = h; }
    if (s < FILM) { film = max(film, h - W.drops[s].x); }
    damp = max(damp, h - W.drops[s].y);
  }
  textureStore(wetOut, vec2<i32>(id.xy), i32(id.z), vec4<f32>(film + W.info.y, damp + 1.5 * W.info.y, now, 1.0));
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
