#include "renderer.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

#include <meshoptimizer.h>

#include "effects_gpu.h"
#include "ocean_gpu.h"
#include "presentation_shaders.h"
#include "shaders.h"

namespace adacpp::render {

namespace {

constexpr uint32_t kHasMorph = 1u << 6;     // internal: set when the instance's geometry carries a morph target
constexpr uint32_t kAnySegHidden = 1u << 7; // internal: >= 1 segment of the instance is hidden
constexpr uint32_t kConeOk = 1u << 9;       // internal: cone culling is exact for this instance (GPU culling)
constexpr uint32_t kSegmentOpen = 1u << 2;  // internal: a segment state flag, SEGMENT_OPEN in the shader
constexpr uint32_t kPoints = 1u << 10;      // internal: a points instance, for vs_wide
constexpr uint32_t kDashed = 1u << 13;      // internal: a dashed lines instance (material.y dash, .z gap)
constexpr uint32_t kLineCulled = 1u << 21;  // internal: lines the GPU culling draws chunk by chunk
constexpr uint32_t kLineEdge = 1u << 22;    // internal: lines drawn by vs_edge (12 vertices a segment)
constexpr uint32_t kFloatingShift = 24;     // internal: bits 24 and 25, the floating group of what the waves move
// Lines are culled in chunks of this many consecutive segments (LINE_CHUNK in both shaders), each with a
// bounding sphere: a surface's feature edges come object by object, so a run of them is one place in the model.
// Drawn whole, the edges of a 50M-triangle model (34M segments, 12 vertices each in vs_edge) cost far more than
// its faces, which are culled.
constexpr uint32_t kLineChunk = 64;
constexpr uint32_t kNoItems = 0xffffffffu;      // Instance::items_base: its cull items are written nowhere
constexpr size_t kInstanceBytes = 144;          // WGSL `Instance`
constexpr size_t kFrameBytes = 832;             // WGSL `Frame`
constexpr size_t kRampBytes = 48;               // WGSL `Ramp`
constexpr size_t kRampSlots = 256;              // slot 0 = none, then Renderer::kMaxEmissiveRamps
constexpr uint32_t kFxLinear = 1u, kFxIbl = 2u; // WGSL FX_* flags
constexpr size_t kItemWords = 16;               // WGSL `Item` (cull shader)
constexpr size_t kCullFrameBytes = 224;         // WGSL `CullFrame`
constexpr size_t kSpriteBytes = 64;             // WGSL `Sprite`
constexpr size_t kSpriteFrameBytes = 240;       // WGSL `SpriteFrame`
constexpr size_t kQuadBytes = 96;               // WGSL `Quad`
constexpr size_t kCounters = 8;                 // cull counters, see kCullWGSL

// WGSL `Frame` in the presentation mode: 3 x vec4 more, 3 for each floating group, and 5 for the wet steel
constexpr size_t kPresentationFrameBytes = kFrameBytes + 48 + 48 * Renderer::kMaxFloatingGroups + 80 + 32;
static_assert(detail::Ocean::kWetParts == Renderer::kMaxFloatingGroups + 1);
constexpr size_t kMaterialBytes = 32;                 // WGSL `SteelMaterial` (2 x vec4)
constexpr size_t kMaterialSlots = kMaxSteelMaterials; // no "slot 0 = none" here, see kSegmentMaterial

// Two-pass occlusion culling costs ~0.35 ms a frame where nothing is hidden (an extra render pass, the
// multisampled targets stored and reloaded, the depth pyramid) and saves tens of ms where most of a big
// model is (a 62M-triangle crane: 93 -> 17 ms). Below this many triangles the CPU culls instead.
constexpr uint64_t kOcclusionMinTriangles = 2'000'000;
// Depth is reversed (near 1, far 0; cleared to 0, nearer is greater) and 32-bit float: the float's own
// spacing, finest near 0, makes up for the perspective depth's crowding near the near plane, so the precision
// stays near-constant relative to the distance (about 1e-7 of it). A 24-bit depth spread over a
// near / far ratio of 1e6 left steps of several units at a large model's far end, where faces and edges fought.
constexpr WGPUTextureFormat kDepthFormat = WGPUTextureFormat_Depth32Float;
// The main depth target once section caps have been switched on: they count faces in the stencil.
// depth32float-stencil8 is an optional WebGPU feature (requested by the host along with the device); without
// it the caps fall back to the 24-bit depth + stencil format, reversed all the same: the precision there is
// what it was before reversed-Z, no worse.
constexpr WGPUTextureFormat kDepthStencilFormat = WGPUTextureFormat_Depth32FloatStencil8;
constexpr WGPUTextureFormat kDepthStencilFallback = WGPUTextureFormat_Depth24PlusStencil8;
constexpr float kDepthClear = 0.0f; // the far plane, reversed
constexpr WGPUCompareFunction kDepthNearer = WGPUCompareFunction_Greater;
constexpr WGPUCompareFunction kDepthNearerOrEqual = WGPUCompareFunction_GreaterEqual;
// three.js' polygonOffset(units, factor) as WebGPU depth bias. `toward`: +1 pushes away from the camera
// (faces under their feature edges), -1 pulls towards it (overlays), 0 none. Reversed, away is a negative
// bias. A float depth's bias unit is 2^-23 of the primitive's largest depth (relative, a few 1e-7 of the
// distance) where a 24-bit one's is 2^-24 absolute, so a float target takes more units for a margin over
// rounding that still stays far below any modelled gap (16 units: a few 1e-6 of the distance). The slope
// term is in depth per pixel either way: factor 1, as before.
void set_depth_bias(WGPUDepthStencilState &ds, int toward) {
    if (toward == 0)
        return;
    const bool is_float = ds.format == WGPUTextureFormat_Depth32Float || ds.format == kDepthStencilFormat;
    ds.depthBias = -toward * (is_float ? 16 : 1);
    ds.depthBiasSlopeScale = -float(toward);
}
// Minimum triangles per clustering batch (runs of consecutive segments); see build_clusters. Measured on a
// 1M-triangle / 25k-object frame model: larger batches fill clusters better, 8192 keeps load time low.
constexpr size_t kBatchTriangles = 8192;
constexpr size_t kClusterMinTriangles = 16;

using Mat4 = std::array<float, 16>;

Mat4 mul(const Mat4 &a, const Mat4 &b) {
    Mat4 r{};
    for (int c = 0; c < 4; ++c)
        for (int row = 0; row < 4; ++row) {
            float s = 0.0f;
            for (int k = 0; k < 4; ++k)
                s += a[k * 4 + row] * b[c * 4 + k];
            r[c * 4 + row] = s;
        }
    return r;
}

bool invert(const Mat4 &m, Mat4 &out) {
    Mat4 inv{};
    inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15] + m[9] * m[7] * m[14] +
             m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
    inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15] - m[8] * m[7] * m[14] -
             m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
    inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15] + m[8] * m[7] * m[13] +
             m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
    inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14] - m[8] * m[6] * m[13] -
              m[12] * m[5] * m[10] + m[12] * m[6] * m[9];
    inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15] - m[9] * m[3] * m[14] -
             m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
    inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15] + m[8] * m[3] * m[14] +
             m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
    inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15] - m[8] * m[3] * m[13] -
             m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
    inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14] + m[8] * m[2] * m[13] +
              m[12] * m[1] * m[10] - m[12] * m[2] * m[9];
    inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15] + m[5] * m[3] * m[14] +
             m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
    inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15] - m[4] * m[3] * m[14] -
             m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
    inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15] + m[4] * m[3] * m[13] +
              m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
    inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14] - m[4] * m[2] * m[13] -
              m[12] * m[1] * m[6] + m[12] * m[2] * m[5];
    inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11] - m[5] * m[3] * m[10] -
             m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
    inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11] + m[4] * m[3] * m[10] +
             m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
    inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11] - m[4] * m[3] * m[9] -
              m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
    inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10] + m[4] * m[2] * m[9] + m[8] * m[1] * m[6] -
              m[8] * m[2] * m[5];
    float det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
    if (std::fabs(det) < 1e-30f)
        return false;
    for (int i = 0; i < 16; ++i)
        out[i] = inv[i] / det;
    return true;
}

float det3(const Mat4 &m) {
    return m[0] * (m[5] * m[10] - m[9] * m[6]) - m[4] * (m[1] * m[10] - m[9] * m[2]) +
           m[8] * (m[1] * m[6] - m[5] * m[2]);
}

// The unit normal of the plane all `count` points lie in, with 1 in w; all zeros when they do not lie in
// one (within 1e-5 of their extent) or span no plane (one point, a straight line).
// `aabb_extent` (optional precomputed AABB diagonal) enables O(1) early rejection on 3D non-planar wireframes.
std::array<float, 4> flat_plane(const float *p, size_t count, double aabb_extent = 0.0) {
    if (!p || count < 3)
        return {0, 0, 0, 0};
    auto at = [&](size_t i) { return std::array<double, 3>{p[i * 3], p[i * 3 + 1], p[i * 3 + 2]}; };
    auto sub = [](std::array<double, 3> a, std::array<double, 3> b) {
        return std::array<double, 3>{a[0] - b[0], a[1] - b[1], a[2] - b[2]};
    };
    auto dot = [](std::array<double, 3> a, std::array<double, 3> b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
    auto cross = [](std::array<double, 3> a, std::array<double, 3> b) {
        return std::array<double, 3>{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
    };
    const auto p0 = at(0);
    // Fast rejection for 3D wireframes: find a well-conditioned triple early and bail on the first off-plane vertex.
    if (count > 16 && aabb_extent > 0.0) {
        const double min_d1_sq = (0.01 * aabb_extent) * (0.01 * aabb_extent);
        size_t q1 = 0;
        for (size_t i = 1; i < count; ++i) {
            const auto d = sub(at(i), p0);
            if (dot(d, d) >= min_d1_sq) {
                q1 = i;
                break;
            }
        }
        if (q1 != 0) {
            const auto d1 = sub(at(q1), p0);
            const double d1_len = std::sqrt(dot(d1, d1));
            const double min_area_sq = (1e-4 * d1_len * aabb_extent) * (1e-4 * d1_len * aabb_extent);
            std::array<double, 3> qn{0, 0, 0};
            double qlen = 0.0;
            size_t q2 = 0;
            for (size_t i = 1; i < count; ++i) {
                if (i == q1)
                    continue;
                const auto c = cross(d1, sub(at(i), p0));
                const double l2 = dot(c, c);
                if (l2 >= min_area_sq) {
                    qlen = std::sqrt(l2);
                    qn = {c[0] / qlen, c[1] / qlen, c[2] / qlen};
                    q2 = i;
                    break;
                }
            }
            if (q2 != 0) {
                const double reject_tol = 1e-3 * aabb_extent;
                for (size_t i = 1; i < count; ++i) {
                    if (std::fabs(dot(qn, sub(at(i), p0))) > reject_tol)
                        return {0, 0, 0, 0};
                }
            }
        }
    }
    size_t i1 = 0;
    double best_d1 = 0.0;
    for (size_t i = 1; i < count; ++i) {
        const auto d = sub(at(i), p0);
        const double l2 = dot(d, d);
        if (l2 > best_d1) {
            best_d1 = l2;
            i1 = i;
        }
    }
    const auto d1 = sub(at(i1), p0);
    const double extent = std::sqrt(best_d1);
    if (!(extent > 0))
        return {0, 0, 0, 0};
    std::array<double, 3> n{0, 0, 0};
    double best = 0;
    for (size_t i = 1; i < count; ++i) {
        const auto c = cross(d1, sub(at(i), p0));
        const double l = dot(c, c);
        if (l > best) {
            best = l;
            n = c;
        }
    }
    const double len = std::sqrt(best);
    if (!(len > 1e-6 * extent * extent))
        return {0, 0, 0, 0};
    for (double &v : n)
        v /= len;
    for (size_t i = 0; i < count; ++i)
        if (std::fabs(dot(n, sub(at(i), p0))) > 1e-5 * extent)
            return {0, 0, 0, 0};
    return {float(n[0]), float(n[1]), float(n[2]), 1.0f};
}

// The six clip planes of `mvp` in the space `mvp` maps from, normalised so distances come out in that
// space's units. WebGPU clip volume: -w <= x,y <= w, 0 <= z <= w (reversed depth: z >= 0 is the far plane,
// z <= w the near one).
std::array<std::array<float, 4>, 6> frustum_planes(const Mat4 &m) {
    auto row = [&](int r) { return std::array<float, 4>{m[r], m[4 + r], m[8 + r], m[12 + r]}; };
    auto r0 = row(0), r1 = row(1), r2 = row(2), r3 = row(3);
    std::array<std::array<float, 4>, 6> p{};
    for (int i = 0; i < 4; ++i) {
        p[0][i] = r3[i] + r0[i];
        p[1][i] = r3[i] - r0[i];
        p[2][i] = r3[i] + r1[i];
        p[3][i] = r3[i] - r1[i];
        p[4][i] = r2[i];
        p[5][i] = r3[i] - r2[i];
    }
    for (auto &pl : p) {
        float len = std::sqrt(pl[0] * pl[0] + pl[1] * pl[1] + pl[2] * pl[2]);
        if (len > 0.0f)
            for (float &v : pl)
                v /= len;
    }
    return p;
}

struct ClusterCull {
    float center[3];
    float radius;
    float axis[3];
    float cutoff;
    float morph_extent; // max |morph displacement| over the cluster's vertices
    uint32_t triangles;
    uint32_t seg_first, seg_last; // the segments its triangles belong to (a contiguous run)
    float edge_extent;            // a chunk of feature edges: how far the widest of their faces goes
};

struct Range {
    uint32_t start, count;
};

// A geometry as the CPU knows it: everything but its buffers. Made without a device (Renderer::prepare_geometry),
// so on any thread, or by another instance of the module than the one that draws it.
struct GeometryCpu {
    Topology topology = Topology::Triangles;
    uint32_t vertex_count = 0;
    uint32_t list_count = 0; // lines/points: index count
    bool has_colors = false;
    bool has_morph = false;
    bool edge_faces = false; // lines: GeometryDesc::edge_faces were given
    std::vector<ClusterCull> clusters;
    std::vector<ClusterCull> line_chunks; // lines: one per kLineChunk segments, what the GPU culling tests
    std::vector<Range> segments;
    std::vector<uint8_t> open_segments; // GeometryDesc::open_segments, empty when none is open
    uint64_t triangles = 0;
    float aabb[6] = {0, 0, 0, 0, 0, 0};
    float sphere[4] = {0, 0, 0, 0};
    float morph_extent = 0.0f;
};

// A prepared geometry as bytes (Renderer::prepare_geometry): this header, then the arrays it counts, each a
// whole number of 32 bit words. Read only by the build that wrote it.
constexpr uint32_t kPreparedMagic = 0x31504741; // "AGP1"
struct PreparedHeader {
    uint32_t magic = kPreparedMagic;
    uint32_t bytes = 0; // of the whole record, this header included
    uint32_t topology = 0, vertex_count = 0, list_count = 0;
    uint32_t has_colors = 0, has_morph = 0, edge_faces = 0;
    uint32_t clusters = 0, line_chunks = 0, segments = 0, open_segments = 0, prim_words = 0;
    float aabb[6] = {0, 0, 0, 0, 0, 0};
    float sphere[4] = {0, 0, 0, 0};
    float morph_extent = 0.0f;
    uint32_t reserved = 0;
    uint64_t triangles = 0;
};
static_assert(sizeof(PreparedHeader) % 8 == 0 && sizeof(ClusterCull) % 4 == 0 && sizeof(Range) % 4 == 0);

void put_words(std::vector<uint8_t> &out, const void *data, size_t bytes) {
    if (!bytes)
        return;
    const auto *p = static_cast<const uint8_t *>(data);
    out.insert(out.end(), p, p + bytes);
    out.resize((out.size() + 3) & ~size_t(3), 0);
}

// A triangle by its (sorted) vertices: maps a meshlet's triangles back to their original index.
struct TriKey {
    uint32_t a, b, c;
    bool operator==(const TriKey &o) const {
        return a == o.a && b == o.b && c == o.c;
    }
};
struct TriKeyHash {
    uint64_t operator()(const TriKey &k) const {
        uint64_t h = k.a * 0x9E3779B97F4A7C15ull;
        h ^= (uint64_t(k.b) + 0x632BE59BD9B4E019ull + (h << 6) + (h >> 2));
        h ^= (uint64_t(k.c) + 0x94D049BB133111EBull + (h << 6) + (h >> 2));
        return h * 0x9E3779B97F4A7C15ull; // well mixed in its high bits, which the table takes
    }
};
TriKey tri_key(uint32_t a, uint32_t b, uint32_t c) {
    if (a > b)
        std::swap(a, b);
    if (b > c)
        std::swap(b, c);
    if (a > b)
        std::swap(a, b);
    return {a, b, c};
}

// Sprite textures arrive sRGB-encoded with straight alpha. Their mip chain is filtered in linear light,
// weighted by alpha so that transparent texels (whatever colour they hold) do not darken a label's edge.
float srgb8_to_linear(uint8_t v) {
    static const std::array<float, 256> table = [] {
        std::array<float, 256> t{};
        for (int i = 0; i < 256; ++i) {
            const float c = float(i) / 255.0f;
            t[i] = c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
        }
        return t;
    }();
    return table[v];
}

uint8_t linear_to_srgb8(float c) {
    c = std::clamp(c, 0.0f, 1.0f);
    const float e = c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
    return uint8_t(std::lround(e * 255.0f));
}

// The next mip level (half size, rounded down, at least 1) of a w x h RGBA8 image.
std::vector<uint8_t> half_mip(const std::vector<uint8_t> &src, uint32_t w, uint32_t h) {
    const uint32_t mw = std::max(1u, w / 2), mh = std::max(1u, h / 2);
    std::vector<uint8_t> dst(size_t(mw) * mh * 4);
    for (uint32_t y = 0; y < mh; ++y)
        for (uint32_t x = 0; x < mw; ++x) {
            float rgb[3] = {0, 0, 0}, plain[3] = {0, 0, 0}, alpha = 0.0f;
            for (uint32_t k = 0; k < 4; ++k) {
                const uint32_t sx = std::min(x * 2 + (k & 1), w - 1), sy = std::min(y * 2 + (k >> 1), h - 1);
                const uint8_t *t = &src[(size_t(sy) * w + sx) * 4];
                const float a = float(t[3]) / 255.0f;
                for (int c = 0; c < 3; ++c) {
                    const float lin = srgb8_to_linear(t[c]);
                    rgb[c] += lin * a;
                    plain[c] += lin;
                }
                alpha += a;
            }
            uint8_t *o = &dst[(size_t(y) * mw + x) * 4];
            for (int c = 0; c < 3; ++c)
                o[c] = linear_to_srgb8(alpha > 0.0f ? rgb[c] / alpha : plain[c] * 0.25f);
            o[3] = uint8_t(std::lround(alpha * 0.25f * 255.0f));
        }
    return dst;
}

constexpr WGPUTextureFormat kPickIdFormat = WGPUTextureFormat_RGBA32Uint;
constexpr WGPUTextureFormat kPickPosFormat = WGPUTextureFormat_RGBA32Float;
constexpr size_t kPickReadback = 4 * 256; // id, world, corner, edge: a 256-byte row each

enum class MainPipe : uint8_t {
    TriDouble = 0,
    TriSingle,
    TriDoubleBack,
    TriSingleBack,
    TriDoubleFront,
    TriSingleFront,
    TriBlendCull,
    TriBlendCullBack,
    TriBlendCullFront,
    TriBlendInner,
    TriBlendInnerBack,
    TriBlendInnerFront,
    Lines,
    LinesBlend,
    Points,
    Wide,
    WideBlend,
    Edge,
    LinesCulled, // Lines, Wide and Edge through the visible list: the GPU culling's chunks (see kLineChunk)
    WideCulled,
    EdgeCulled,
    EdgeFarCulled,  // an edge instance's chunks that are small on screen: plain lines (vs_edge_far_culled)
    EdgeLineCulled, // a 1-pixel edge instance's near chunks: plain lines at their faces' depth (fs_edge)
    TopDouble,
    TopSingle,
    TopBlendCull,
    TopBlendInner,
    TopLines,
    TopLinesBlend,
    TopPoints,
    TopWide,
    TopWideBlend,
    CapCount,
    CapFill,
    CapReset,
};

enum class SpritePipe : uint8_t {
    SpriteTested = 0,
    SpriteUntested,
    QuadTested,
    QuadFront,
    QuadUntested,
};

enum class PickPipe : uint8_t {
    Double = 0,
    Single,
    Points,
    CornerDouble,
    CornerSingle,
};

MainPipe opaque_tri_pipe(uint32_t flags) {
    const bool front = (flags & kDepthOffset) != 0;
    const bool back = !front && (flags & kDepthBack) != 0;
    if (flags & kDoubleSided)
        return front ? MainPipe::TriDoubleFront : back ? MainPipe::TriDoubleBack : MainPipe::TriDouble;
    return front ? MainPipe::TriSingleFront : back ? MainPipe::TriSingleBack : MainPipe::TriSingle;
}

// The scene's pipelines of one shader: the normal view's (DeviceCache), or the presentation mode's.
struct PipeSet {
    PipelineLayoutRef pipeline_layout;
    ShaderModuleRef shader;
    std::unordered_map<uint64_t, RenderPipelineRef> main_pipes; // made when first drawn with, see get_main()
};

struct PresentationCache;

// Shared per-WGPUDevice cache of bind group layouts, pipeline layouts, shader modules, samplers, and
// lazily-compiled render/compute pipelines. Multiple Renderer instances on the same device (e.g., multi-pane
// Partition viewports) share every compiled shader and pipeline, and unused pipelines are never compiled.
struct DeviceCache : PipeSet {
    WGPUDevice device; // non-owning; every Renderer::Impl holds a device ref and drops cache before releasing device
    std::mutex mu;

    BindGroupLayoutRef frame_layout, geom_layout, env_layout;

    BindGroupLayoutRef sprite_frame_layout, sprite_texture_layout;
    PipelineLayoutRef sprite_pipeline_layout;
    SamplerRef sprite_sampler, nearest_sampler;
    ShaderModuleRef sprite_shader, quad_shader;

    BindGroupLayoutRef cull_layout, hzb_init_layout, hzb_reduce_layout;
    PipelineLayoutRef cull_pipeline_layout, hzb_init_pipeline_layout, hzb_reduce_pipeline_layout;
    ShaderModuleRef cull_shader;
    ComputePipelineRef cull_early, cull_late, hzb_init, hzb_reduce;
    BindGroupLayoutRef hzb_init_ss_layout; // the single-sampled depth variant of hzb_init
    PipelineLayoutRef hzb_init_ss_pipeline_layout;
    ShaderModuleRef cull_shader_ss;
    ComputePipelineRef hzb_init_ss;

    std::unordered_map<uint64_t, RenderPipelineRef> sprite_pipes;
    RenderPipelineRef pick_pipes[5];
    std::weak_ptr<PresentationCache> presentation; // held by the renderers with the presentation mode on

    static std::shared_ptr<DeviceCache> acquire(WGPUDevice dev) {
        static std::mutex map_mu;
        static std::unordered_map<WGPUDevice, std::weak_ptr<DeviceCache>> cache_map;
        std::lock_guard<std::mutex> lock(map_mu);
        auto it = cache_map.find(dev);
        if (it != cache_map.end()) {
            if (auto existing = it->second.lock())
                return existing;
        }
        auto deleter = [](DeviceCache *p) {
            WGPUDevice d = p->device;
            delete p;
            std::lock_guard<std::mutex> g(map_mu);
            auto found = cache_map.find(d);
            if (found != cache_map.end() && found->second.expired())
                cache_map.erase(found);
        };
        std::shared_ptr<DeviceCache> created(new DeviceCache(dev), deleter);
        cache_map[dev] = created;
        return created;
    }

    explicit DeviceCache(WGPUDevice dev) : device(dev) {
        // Group 0: frame, instances, segment states, visible clusters, emissive ramps.
        WGPUBindGroupLayoutEntry fe[5] = {WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT, WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT,
                                          WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT, WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT,
                                          WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT};
        for (uint32_t i = 0; i < 5; ++i) {
            fe[i].binding = i;
            fe[i].visibility = i == 0 ? (WGPUShaderStage_Vertex | WGPUShaderStage_Fragment) : WGPUShaderStage_Vertex;
            fe[i].buffer.type = i == 0 ? WGPUBufferBindingType_Uniform : WGPUBufferBindingType_ReadOnlyStorage;
        }
        WGPUBindGroupLayoutDescriptor fd = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
        fd.label = sv("adacpp.frame_layout");
        fd.entryCount = 5;
        fd.entries = fe;
        frame_layout.reset(wgpuDeviceCreateBindGroupLayout(device, &fd));

        // Group 1: geometry buffers.
        WGPUBindGroupLayoutEntry ge[4] = {WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT, WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT,
                                          WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT, WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT};
        for (uint32_t i = 0; i < 4; ++i) {
            ge[i].binding = i;
            ge[i].visibility = WGPUShaderStage_Vertex;
            ge[i].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
        }
        WGPUBindGroupLayoutDescriptor gd = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
        gd.label = sv("adacpp.geometry_layout");
        gd.entryCount = 4;
        gd.entries = ge;
        geom_layout.reset(wgpuDeviceCreateBindGroupLayout(device, &gd));

        // Group 2: environment (shared with detail::Environment).
        WGPUBindGroupLayoutEntry ee[4] = {WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT, WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT,
                                          WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT, WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT};
        for (uint32_t i = 0; i < 4; ++i) {
            ee[i].binding = i;
            ee[i].visibility = WGPUShaderStage_Fragment;
            if (i == 0) {
                ee[i].sampler.type = WGPUSamplerBindingType_Filtering;
            } else {
                ee[i].texture.sampleType = WGPUTextureSampleType_Float;
                ee[i].texture.viewDimension = WGPUTextureViewDimension_2D;
            }
        }
        WGPUBindGroupLayoutDescriptor ed = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
        ed.label = sv("adacpp.env_layout");
        ed.entryCount = 4;
        ed.entries = ee;
        env_layout.reset(wgpuDeviceCreateBindGroupLayout(device, &ed));

        WGPUBindGroupLayout layouts[3] = {frame_layout.get(), geom_layout.get(), env_layout.get()};
        WGPUPipelineLayoutDescriptor pd = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
        pd.label = sv("adacpp.pipeline_layout");
        pd.bindGroupLayoutCount = 3;
        pd.bindGroupLayouts = layouts;
        pipeline_layout.reset(wgpuDeviceCreatePipelineLayout(device, &pd));

        std::string shader_source = kShaderWGSL;
        const std::string token = "{{CLUSTER_VERTS}}";
        shader_source.replace(shader_source.find(token), token.size(),
                              std::to_string(Renderer::kClusterMaxTriangles * 3));
        WGPUShaderSourceWGSL src = WGPU_SHADER_SOURCE_WGSL_INIT;
        src.code = sv(shader_source);
        WGPUShaderModuleDescriptor sd = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
        sd.nextInChain = &src.chain;
        sd.label = sv("adacpp.shader");
        shader.reset(wgpuDeviceCreateShaderModule(device, &sd));

        // Sprite / quad shared layouts & default filtering sampler.
        WGPUBindGroupLayoutEntry sfe[3] = {WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT, WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT,
                                           WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT};
        sfe[0].binding = 0;
        sfe[0].visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
        sfe[0].buffer.type = WGPUBufferBindingType_Uniform;
        sfe[1].binding = 1;
        sfe[1].visibility = WGPUShaderStage_Vertex;
        sfe[1].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
        sfe[2].binding = 2;
        sfe[2].visibility = WGPUShaderStage_Fragment;
        sfe[2].sampler.type = WGPUSamplerBindingType_Filtering;
        WGPUBindGroupLayoutDescriptor sfd = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
        sfd.label = sv("adacpp.sprite_frame_layout");
        sfd.entryCount = 3;
        sfd.entries = sfe;
        sprite_frame_layout.reset(wgpuDeviceCreateBindGroupLayout(device, &sfd));

        WGPUBindGroupLayoutEntry ste = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
        ste.binding = 0;
        ste.visibility = WGPUShaderStage_Fragment;
        ste.texture.sampleType = WGPUTextureSampleType_Float;
        ste.texture.viewDimension = WGPUTextureViewDimension_2D;
        WGPUBindGroupLayoutDescriptor std_ = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
        std_.label = sv("adacpp.sprite_texture_layout");
        std_.entryCount = 1;
        std_.entries = &ste;
        sprite_texture_layout.reset(wgpuDeviceCreateBindGroupLayout(device, &std_));

        WGPUBindGroupLayout slayouts[2] = {sprite_frame_layout.get(), sprite_texture_layout.get()};
        WGPUPipelineLayoutDescriptor spd = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
        spd.label = sv("adacpp.sprite_pipeline_layout");
        spd.bindGroupLayoutCount = 2;
        spd.bindGroupLayouts = slayouts;
        sprite_pipeline_layout.reset(wgpuDeviceCreatePipelineLayout(device, &spd));

        WGPUSamplerDescriptor smp = WGPU_SAMPLER_DESCRIPTOR_INIT;
        smp.label = sv("adacpp.sprite_sampler");
        smp.addressModeU = WGPUAddressMode_ClampToEdge;
        smp.addressModeV = WGPUAddressMode_ClampToEdge;
        smp.magFilter = WGPUFilterMode_Linear;
        smp.minFilter = WGPUFilterMode_Linear;
        smp.mipmapFilter = WGPUMipmapFilterMode_Linear;
        sprite_sampler.reset(wgpuDeviceCreateSampler(device, &smp));
    }

    enum class Stencil { None, Count, Fill, Reset };

    WGPURenderPipeline get_main(PipeSet &set, MainPipe kind, WGPUTextureFormat color_fmt, WGPUTextureFormat depth_fmt,
                                bool fx_on, uint32_t samples = Renderer::kSampleCount) {
        const uint64_t key = (uint64_t(kind) << 40) | (uint64_t(samples > 1 ? 1 : 0) << 33) |
                             (uint64_t(fx_on ? 1 : 0) << 32) | (uint64_t(uint32_t(color_fmt) & 0xFFFFu) << 16) |
                             uint64_t(uint32_t(depth_fmt) & 0xFFFFu);
        std::lock_guard<std::mutex> lock(mu);
        auto it = set.main_pipes.find(key);
        if (it != set.main_pipes.end())
            return it->second.get();

        const char *label = "adacpp.pipe";
        const char *vs = "vs_tri";
        const char *frag = nullptr;
        WGPUPrimitiveTopology topo = WGPUPrimitiveTopology_TriangleList;
        WGPUCullMode cull = WGPUCullMode_None;
        bool blend = false;
        int depth_bias = 0;
        Stencil stencil = Stencil::None;
        bool on_top = false;
        switch (kind) {
        case MainPipe::TriDouble:
            label = "adacpp.tri_double";
            break;
        case MainPipe::TriSingle:
            label = "adacpp.tri_single";
            cull = WGPUCullMode_Back;
            break;
        case MainPipe::TriDoubleBack:
            label = "adacpp.tri_double_back";
            depth_bias = 1;
            break;
        case MainPipe::TriSingleBack:
            label = "adacpp.tri_single_back";
            cull = WGPUCullMode_Back;
            depth_bias = 1;
            break;
        case MainPipe::TriDoubleFront:
            label = "adacpp.tri_double_front";
            depth_bias = -1;
            break;
        case MainPipe::TriSingleFront:
            label = "adacpp.tri_single_front";
            cull = WGPUCullMode_Back;
            depth_bias = -1;
            break;
        case MainPipe::TriBlendCull:
            label = "adacpp.tri_blend_cull";
            cull = WGPUCullMode_Back;
            blend = true;
            break;
        case MainPipe::TriBlendCullBack:
            label = "adacpp.tri_blend_cull_back";
            cull = WGPUCullMode_Back;
            blend = true;
            depth_bias = 1;
            break;
        case MainPipe::TriBlendCullFront:
            label = "adacpp.tri_blend_cull_front";
            cull = WGPUCullMode_Back;
            blend = true;
            depth_bias = -1;
            break;
        case MainPipe::TriBlendInner:
            label = "adacpp.tri_blend_inner";
            cull = WGPUCullMode_Front;
            blend = true;
            break;
        case MainPipe::TriBlendInnerBack:
            label = "adacpp.tri_blend_inner_back";
            cull = WGPUCullMode_Front;
            blend = true;
            depth_bias = 1;
            break;
        case MainPipe::TriBlendInnerFront:
            label = "adacpp.tri_blend_inner_front";
            cull = WGPUCullMode_Front;
            blend = true;
            depth_bias = -1;
            break;
        case MainPipe::Lines:
            label = "adacpp.lines";
            vs = "vs_list";
            topo = WGPUPrimitiveTopology_LineList;
            break;
        case MainPipe::LinesBlend:
            label = "adacpp.lines_blend";
            vs = "vs_list";
            topo = WGPUPrimitiveTopology_LineList;
            blend = true;
            break;
        case MainPipe::Points:
            label = "adacpp.points";
            vs = "vs_list";
            topo = WGPUPrimitiveTopology_PointList;
            break;
        case MainPipe::Wide:
            label = "adacpp.wide";
            vs = "vs_wide";
            break;
        case MainPipe::WideBlend:
            label = "adacpp.wide_blend";
            vs = "vs_wide";
            blend = true;
            break;
        // Feature edges blend: they fade out as their faces get small on screen (edge_fade in the shader).
        case MainPipe::Edge:
            label = "adacpp.edge";
            vs = "vs_edge";
            blend = true;
            break;
        case MainPipe::LinesCulled:
            label = "adacpp.lines_culled";
            vs = "vs_list_culled";
            topo = WGPUPrimitiveTopology_LineList;
            break;
        case MainPipe::WideCulled:
            label = "adacpp.wide_culled";
            vs = "vs_wide_culled";
            break;
        case MainPipe::EdgeCulled:
            label = "adacpp.edge_culled";
            vs = "vs_edge_culled";
            blend = true;
            break;
        case MainPipe::EdgeFarCulled:
            label = "adacpp.edge_far_culled";
            vs = "vs_edge_far_culled";
            topo = WGPUPrimitiveTopology_LineList;
            blend = true;
            break;
        case MainPipe::EdgeLineCulled:
            label = "adacpp.edge_line_culled";
            vs = "vs_edge_line_culled";
            frag = "fs_edge";
            topo = WGPUPrimitiveTopology_LineList;
            blend = true;
            break;
        case MainPipe::TopDouble:
            label = "adacpp.top_double";
            on_top = true;
            break;
        case MainPipe::TopSingle:
            label = "adacpp.top_single";
            cull = WGPUCullMode_Back;
            on_top = true;
            break;
        case MainPipe::TopBlendCull:
            label = "adacpp.top_blend_cull";
            cull = WGPUCullMode_Back;
            blend = true;
            on_top = true;
            break;
        case MainPipe::TopBlendInner:
            label = "adacpp.top_blend_inner";
            cull = WGPUCullMode_Front;
            blend = true;
            on_top = true;
            break;
        case MainPipe::TopLines:
            label = "adacpp.top_lines";
            vs = "vs_list";
            topo = WGPUPrimitiveTopology_LineList;
            on_top = true;
            break;
        case MainPipe::TopLinesBlend:
            label = "adacpp.top_lines_blend";
            vs = "vs_list";
            topo = WGPUPrimitiveTopology_LineList;
            blend = true;
            on_top = true;
            break;
        case MainPipe::TopPoints:
            label = "adacpp.top_points";
            vs = "vs_list";
            topo = WGPUPrimitiveTopology_PointList;
            on_top = true;
            break;
        case MainPipe::TopWide:
            label = "adacpp.top_wide";
            vs = "vs_wide";
            on_top = true;
            break;
        case MainPipe::TopWideBlend:
            label = "adacpp.top_wide_blend";
            vs = "vs_wide";
            blend = true;
            on_top = true;
            break;
        case MainPipe::CapCount:
            label = "adacpp.cap_count";
            stencil = Stencil::Count;
            break;
        case MainPipe::CapFill:
            label = "adacpp.cap_fill";
            vs = "vs_cap";
            stencil = Stencil::Fill;
            break;
        case MainPipe::CapReset:
            label = "adacpp.cap_reset";
            vs = "vs_reset";
            stencil = Stencil::Reset;
            break;
        }

        WGPUBlendState bs = WGPU_BLEND_STATE_INIT;
        bs.color.srcFactor = WGPUBlendFactor_SrcAlpha;
        bs.color.dstFactor = WGPUBlendFactor_OneMinusSrcAlpha;
        bs.color.operation = WGPUBlendOperation_Add;
        bs.alpha.srcFactor = WGPUBlendFactor_One;
        bs.alpha.dstFactor = WGPUBlendFactor_OneMinusSrcAlpha;
        bs.alpha.operation = WGPUBlendOperation_Add;

        WGPUColorTargetState ct = WGPU_COLOR_TARGET_STATE_INIT;
        ct.format = color_fmt;
        ct.blend = blend ? &bs : nullptr;
        const bool stencil_only = stencil == Stencil::Count || stencil == Stencil::Reset;
        ct.writeMask = stencil_only ? WGPUColorWriteMask_None : WGPUColorWriteMask_All;

        WGPUFragmentState fs = WGPU_FRAGMENT_STATE_INIT;
        fs.module = set.shader.get();
        fs.entryPoint = sv(stencil_only ? "fs_stencil" : frag ? frag : "fs_main");
        fs.targetCount = 1;
        fs.targets = &ct;

        WGPUDepthStencilState ds = WGPU_DEPTH_STENCIL_STATE_INIT;
        ds.format = depth_fmt;
        const bool no_depth = stencil_only || on_top;
        ds.depthWriteEnabled = blend || no_depth ? WGPUOptionalBool_False : WGPUOptionalBool_True;
        ds.depthCompare = no_depth ? WGPUCompareFunction_Always : kDepthNearerOrEqual;
        auto ops = [](WGPUStencilFaceState &f, WGPUCompareFunction compare, WGPUStencilOperation op) {
            f.compare = compare;
            f.failOp = op;
            f.depthFailOp = op;
            f.passOp = op;
        };
        if (stencil == Stencil::Count) {
            ops(ds.stencilFront, WGPUCompareFunction_Always, WGPUStencilOperation_DecrementWrap);
            ops(ds.stencilBack, WGPUCompareFunction_Always, WGPUStencilOperation_IncrementWrap);
        } else if (stencil == Stencil::Fill) {
            ops(ds.stencilFront, WGPUCompareFunction_NotEqual, WGPUStencilOperation_Zero);
            ops(ds.stencilBack, WGPUCompareFunction_NotEqual, WGPUStencilOperation_Zero);
        } else if (stencil == Stencil::Reset) {
            ops(ds.stencilFront, WGPUCompareFunction_Always, WGPUStencilOperation_Zero);
            ops(ds.stencilBack, WGPUCompareFunction_Always, WGPUStencilOperation_Zero);
        }
        set_depth_bias(ds, depth_bias);

        WGPURenderPipelineDescriptor d = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
        d.label = sv(label);
        d.layout = set.pipeline_layout.get();
        d.vertex.module = set.shader.get();
        d.vertex.entryPoint = sv(vs);
        d.primitive.topology = topo;
        d.primitive.frontFace = WGPUFrontFace_CCW;
        d.primitive.cullMode = cull;
        d.depthStencil = &ds;
        d.multisample.count = samples > 1 ? Renderer::kSampleCount : 1;
        d.multisample.mask = 0xFFFFFFFFu;
        d.fragment = &fs;
        WGPUConstantEntry fx = WGPU_CONSTANT_ENTRY_INIT;
        fx.key = sv("FX");
        fx.value = fx_on ? 1.0 : 0.0;
        d.vertex.constantCount = 1;
        d.vertex.constants = &fx;
        // fs_edge places its depth by sample: where the samples are depends on how many there are.
        WGPUConstantEntry fs_consts[2] = {fx, WGPU_CONSTANT_ENTRY_INIT};
        fs_consts[1].key = sv("MSAA");
        fs_consts[1].value = samples > 1 ? 1.0 : 0.0;
        fs.constantCount = frag ? 2 : 1;
        fs.constants = fs_consts;
        RenderPipelineRef p(wgpuDeviceCreateRenderPipeline(device, &d));
        WGPURenderPipeline raw = p.get();
        set.main_pipes.emplace(key, std::move(p));
        return raw;
    }

    WGPUSampler get_nearest_sampler() {
        std::lock_guard<std::mutex> lock(mu);
        if (!nearest_sampler) {
            WGPUSamplerDescriptor smp = WGPU_SAMPLER_DESCRIPTOR_INIT;
            smp.label = sv("adacpp.nearest_sampler");
            smp.addressModeU = WGPUAddressMode_ClampToEdge;
            smp.addressModeV = WGPUAddressMode_ClampToEdge;
            smp.magFilter = WGPUFilterMode_Nearest;
            smp.minFilter = WGPUFilterMode_Nearest;
            smp.mipmapFilter = WGPUMipmapFilterMode_Nearest;
            smp.lodMaxClamp = 0.0f;
            nearest_sampler.reset(wgpuDeviceCreateSampler(device, &smp));
        }
        return nearest_sampler.get();
    }

    WGPURenderPipeline get_sprite(SpritePipe kind, WGPUTextureFormat color_fmt, WGPUTextureFormat depth_fmt,
                                  uint32_t samples = Renderer::kSampleCount) {
        const uint64_t key = (uint64_t(kind) << 32) | (uint64_t(samples > 1 ? 1 : 0) << 48) |
                             (uint64_t(uint32_t(color_fmt) & 0xFFFFu) << 16) | uint64_t(uint32_t(depth_fmt) & 0xFFFFu);
        std::lock_guard<std::mutex> lock(mu);
        auto it = sprite_pipes.find(key);
        if (it != sprite_pipes.end())
            return it->second.get();

        const bool is_quad =
            kind == SpritePipe::QuadTested || kind == SpritePipe::QuadFront || kind == SpritePipe::QuadUntested;
        WGPUShaderModule mod = nullptr;
        if (is_quad) {
            if (!quad_shader) {
                WGPUShaderSourceWGSL src = WGPU_SHADER_SOURCE_WGSL_INIT;
                src.code = sv(kQuadWGSL);
                WGPUShaderModuleDescriptor sd = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
                sd.nextInChain = &src.chain;
                sd.label = sv("adacpp.quad_shader");
                quad_shader.reset(wgpuDeviceCreateShaderModule(device, &sd));
            }
            mod = quad_shader.get();
        } else {
            if (!sprite_shader) {
                WGPUShaderSourceWGSL src = WGPU_SHADER_SOURCE_WGSL_INIT;
                src.code = sv(kSpriteWGSL);
                WGPUShaderModuleDescriptor sd = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
                sd.nextInChain = &src.chain;
                sd.label = sv("adacpp.sprite_shader");
                sprite_shader.reset(wgpuDeviceCreateShaderModule(device, &sd));
            }
            mod = sprite_shader.get();
        }
        const char *label =
            is_quad ? (kind == SpritePipe::QuadUntested ? "adacpp.quad_untested"
                       : kind == SpritePipe::QuadFront  ? "adacpp.quad_front"
                                                        : "adacpp.quad_tested")
                    : (kind == SpritePipe::SpriteTested ? "adacpp.sprite_tested" : "adacpp.sprite_untested");
        const char *vs = is_quad ? "vs_quad" : "vs_sprite";
        const char *frag = is_quad ? "fs_quad" : "fs_sprite";
        const bool depth_test = kind != SpritePipe::SpriteUntested && kind != SpritePipe::QuadUntested;
        const int depth_bias = kind == SpritePipe::QuadFront ? -1 : 0;

        WGPUBlendState bs = WGPU_BLEND_STATE_INIT;
        bs.color.srcFactor = WGPUBlendFactor_SrcAlpha;
        bs.color.dstFactor = WGPUBlendFactor_OneMinusSrcAlpha;
        bs.color.operation = WGPUBlendOperation_Add;
        bs.alpha.srcFactor = WGPUBlendFactor_One;
        bs.alpha.dstFactor = WGPUBlendFactor_OneMinusSrcAlpha;
        bs.alpha.operation = WGPUBlendOperation_Add;
        WGPUColorTargetState ct = WGPU_COLOR_TARGET_STATE_INIT;
        ct.format = color_fmt;
        ct.blend = &bs;
        ct.writeMask = WGPUColorWriteMask_All;
        WGPUFragmentState fs = WGPU_FRAGMENT_STATE_INIT;
        fs.module = mod;
        fs.entryPoint = sv(frag);
        fs.targetCount = 1;
        fs.targets = &ct;
        WGPUDepthStencilState ds = WGPU_DEPTH_STENCIL_STATE_INIT;
        ds.format = depth_fmt;
        ds.depthWriteEnabled = WGPUOptionalBool_False;
        ds.depthCompare = depth_test ? kDepthNearerOrEqual : WGPUCompareFunction_Always;
        set_depth_bias(ds, depth_bias);
        WGPURenderPipelineDescriptor d = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
        d.label = sv(label);
        d.layout = sprite_pipeline_layout.get();
        d.vertex.module = mod;
        d.vertex.entryPoint = sv(vs);
        d.primitive.topology = WGPUPrimitiveTopology_TriangleList;
        d.primitive.frontFace = WGPUFrontFace_CCW;
        d.primitive.cullMode = WGPUCullMode_None;
        d.depthStencil = &ds;
        d.multisample.count = samples > 1 ? Renderer::kSampleCount : 1;
        d.multisample.mask = 0xFFFFFFFFu;
        d.fragment = &fs;
        RenderPipelineRef p(wgpuDeviceCreateRenderPipeline(device, &d));
        WGPURenderPipeline raw = p.get();
        sprite_pipes.emplace(key, std::move(p));
        return raw;
    }

    WGPURenderPipeline get_pick(PickPipe kind) {
        std::lock_guard<std::mutex> lock(mu);
        auto &slot = pick_pipes[size_t(kind)];
        if (slot)
            return slot.get();
        const char *label = "adacpp.pick";
        const char *vs = "vs_tri_pick";
        const char *frag = "fs_pick";
        WGPUCullMode cull = WGPUCullMode_None;
        switch (kind) {
        case PickPipe::Double:
            label = "adacpp.pick_double";
            break;
        case PickPipe::Single:
            label = "adacpp.pick_single";
            cull = WGPUCullMode_Back;
            break;
        case PickPipe::Points:
            label = "adacpp.pick_points";
            vs = "vs_wide_pick";
            break;
        case PickPipe::CornerDouble:
            label = "adacpp.pick_corner_double";
            vs = "vs_tri_corners";
            frag = "fs_pick_corner";
            break;
        case PickPipe::CornerSingle:
            label = "adacpp.pick_corner_single";
            cull = WGPUCullMode_Back;
            vs = "vs_tri_corners";
            frag = "fs_pick_corner";
            break;
        }
        WGPUColorTargetState ct[2] = {WGPU_COLOR_TARGET_STATE_INIT, WGPU_COLOR_TARGET_STATE_INIT};
        ct[0].format = kPickIdFormat;
        ct[0].writeMask = WGPUColorWriteMask_All;
        ct[1].format = kPickPosFormat;
        ct[1].writeMask = WGPUColorWriteMask_All;
        WGPUFragmentState fs = WGPU_FRAGMENT_STATE_INIT;
        fs.module = shader.get();
        fs.entryPoint = sv(frag);
        fs.targetCount = 2;
        fs.targets = ct;
        WGPUDepthStencilState ds = WGPU_DEPTH_STENCIL_STATE_INIT;
        ds.format = kDepthFormat;
        ds.depthWriteEnabled = WGPUOptionalBool_True;
        ds.depthCompare = kDepthNearer;
        WGPURenderPipelineDescriptor d = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
        d.label = sv(label);
        d.layout = pipeline_layout.get();
        d.vertex.module = shader.get();
        d.vertex.entryPoint = sv(vs);
        d.primitive.topology = WGPUPrimitiveTopology_TriangleList;
        d.primitive.frontFace = WGPUFrontFace_CCW;
        d.primitive.cullMode = cull;
        d.depthStencil = &ds;
        d.multisample.count = 1;
        d.multisample.mask = 0xFFFFFFFFu;
        d.fragment = &fs;
        WGPUConstantEntry fx = WGPU_CONSTANT_ENTRY_INIT;
        fx.key = sv("FX");
        fx.value = 0.0;
        d.vertex.constantCount = 1;
        d.vertex.constants = &fx;
        fs.constantCount = 1;
        fs.constants = &fx;
        slot.reset(wgpuDeviceCreateRenderPipeline(device, &d));
        return slot.get();
    }

    void ensure_cull() {
        std::lock_guard<std::mutex> lock(mu);
        if (cull_shader)
            return;
        auto make_layout = [&](const char *label, std::vector<WGPUBindGroupLayoutEntry> entries) {
            for (uint32_t i = 0; i < entries.size(); ++i) {
                entries[i].binding = i;
                entries[i].visibility = WGPUShaderStage_Compute;
            }
            WGPUBindGroupLayoutDescriptor d = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
            d.label = sv(label);
            d.entryCount = entries.size();
            d.entries = entries.data();
            return BindGroupLayoutRef(wgpuDeviceCreateBindGroupLayout(device, &d));
        };
        auto make_compute = [&](const char *entry, const BindGroupLayoutRef &layout, PipelineLayoutRef &pl) {
            if (!pl) {
                WGPUBindGroupLayout l = layout.get();
                WGPUPipelineLayoutDescriptor pd = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
                pd.bindGroupLayoutCount = 1;
                pd.bindGroupLayouts = &l;
                pl.reset(wgpuDeviceCreatePipelineLayout(device, &pd));
            }
            WGPUComputePipelineDescriptor d = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
            d.label = sv(entry);
            d.layout = pl.get();
            d.compute.module = cull_shader.get();
            d.compute.entryPoint = sv(entry);
            return ComputePipelineRef(wgpuDeviceCreateComputePipeline(device, &d));
        };
        auto buffer = [](WGPUBufferBindingType type) {
            WGPUBindGroupLayoutEntry e = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
            e.buffer.type = type;
            return e;
        };
        auto texture = [](WGPUTextureSampleType type, bool multisampled) {
            WGPUBindGroupLayoutEntry e = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
            e.texture.sampleType = type;
            e.texture.viewDimension = WGPUTextureViewDimension_2D;
            e.texture.multisampled = multisampled;
            return e;
        };
        WGPUBindGroupLayoutEntry store = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
        store.storageTexture.access = WGPUStorageTextureAccess_WriteOnly;
        store.storageTexture.format = WGPUTextureFormat_R32Float;
        store.storageTexture.viewDimension = WGPUTextureViewDimension_2D;
        const auto ro = WGPUBufferBindingType_ReadOnlyStorage, rw = WGPUBufferBindingType_Storage;
        cull_layout = make_layout("adacpp.cull_layout", {buffer(WGPUBufferBindingType_Uniform), buffer(ro), buffer(ro),
                                                         buffer(ro), buffer(rw), buffer(rw), buffer(rw), buffer(rw),
                                                         texture(WGPUTextureSampleType_UnfilterableFloat, false)});
        hzb_init_layout = make_layout("adacpp.hzb_init_layout", {texture(WGPUTextureSampleType_Depth, true), store});
        hzb_reduce_layout =
            make_layout("adacpp.hzb_reduce_layout", {texture(WGPUTextureSampleType_UnfilterableFloat, false), store});

        std::string src_text = kCullWGSL;
        const std::string token = "{{CLUSTER_VERTS}}";
        src_text.replace(src_text.find(token), token.size(), std::to_string(Renderer::kClusterMaxTriangles * 3));
        WGPUShaderSourceWGSL src = WGPU_SHADER_SOURCE_WGSL_INIT;
        src.code = sv(src_text);
        WGPUShaderModuleDescriptor sd = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
        sd.nextInChain = &src.chain;
        sd.label = sv("adacpp.cull_shader");
        cull_shader.reset(wgpuDeviceCreateShaderModule(device, &sd));
        cull_early = make_compute("cs_early", cull_layout, cull_pipeline_layout);
        cull_late = make_compute("cs_late", cull_layout, cull_pipeline_layout);
        hzb_init = make_compute("hzb_init", hzb_init_layout, hzb_init_pipeline_layout);
        hzb_reduce = make_compute("hzb_reduce", hzb_reduce_layout, hzb_reduce_pipeline_layout);

        // Level 0 of the pyramid from a single-sampled depth buffer (Renderer::set_sample_count(1)).
        hzb_init_ss_layout =
            make_layout("adacpp.hzb_init_ss_layout", {texture(WGPUTextureSampleType_Depth, false), store});
        std::string ss_text = src_text;
        auto swap = [&](const std::string &from, const std::string &to) {
            const size_t at = ss_text.find(from);
            if (at != std::string::npos)
                ss_text.replace(at, from.size(), to);
        };
        swap("texture_depth_multisampled_2d", "texture_depth_2d");
        swap("textureNumSamples(depth_ms)", "1u"); // the loop's one pass loads mip level 0
        WGPUShaderSourceWGSL ss_src = WGPU_SHADER_SOURCE_WGSL_INIT;
        ss_src.code = sv(ss_text);
        WGPUShaderModuleDescriptor ssd = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
        ssd.nextInChain = &ss_src.chain;
        ssd.label = sv("adacpp.cull_shader_ss");
        cull_shader_ss.reset(wgpuDeviceCreateShaderModule(device, &ssd));
        {
            WGPUBindGroupLayout l = hzb_init_ss_layout.get();
            WGPUPipelineLayoutDescriptor pd = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
            pd.bindGroupLayoutCount = 1;
            pd.bindGroupLayouts = &l;
            hzb_init_ss_pipeline_layout.reset(wgpuDeviceCreatePipelineLayout(device, &pd));
            WGPUComputePipelineDescriptor d = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
            d.label = sv("hzb_init_ss");
            d.layout = hzb_init_ss_pipeline_layout.get();
            d.compute.module = cull_shader_ss.get();
            d.compute.entryPoint = sv("hzb_init");
            hzb_init_ss = ComputePipelineRef(wgpuDeviceCreateComputePipeline(device, &d));
        }
    }
};

// The presentation mode's side of DeviceCache (Renderer::set_presentation_mode): its shader module, layouts and
// pipelines. Shared by the renderers of a device that have the mode on, and gone with the last of them.
struct PresentationCache : PipeSet {
    WGPUDevice device; // non-owning, as in DeviceCache
    std::mutex mu;
    BindGroupLayoutRef frame_layout;  // group 0: the normal view's, then the steel materials
    BindGroupLayoutRef shadow_layout; // group 3: the sun shadows
    // vs_shadow reads neither the environment nor the shadows: groups 0 and 1 alone.
    PipelineLayoutRef shadow_cast_pipeline_layout;
    RenderPipelineRef shadow_cast_pipes[2], sky_views_pipes[2]; // [1]: cut by the section planes
    ComputePipelineRef sky_pipe;

    static std::shared_ptr<PresentationCache> acquire(DeviceCache &shared) {
        std::lock_guard<std::mutex> lock(shared.mu);
        if (auto existing = shared.presentation.lock())
            return existing;
        auto created = std::make_shared<PresentationCache>(shared);
        shared.presentation = created;
        return created;
    }

    explicit PresentationCache(const DeviceCache &shared) : device(shared.device) {
        // Group 0: as the normal view's (frame, instances, segment states, visible clusters, emissive ramps),
        // then the steel materials: small and of one size, so a uniform buffer.
        WGPUBindGroupLayoutEntry fe[6] = {WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT, WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT,
                                          WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT, WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT,
                                          WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT, WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT};
        for (uint32_t i = 0; i < 6; ++i) {
            fe[i].binding = i;
            fe[i].visibility = i == 0 ? (WGPUShaderStage_Vertex | WGPUShaderStage_Fragment) : WGPUShaderStage_Vertex;
            fe[i].buffer.type =
                i == 0 || i == 5 ? WGPUBufferBindingType_Uniform : WGPUBufferBindingType_ReadOnlyStorage;
        }
        WGPUBindGroupLayoutDescriptor fd = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
        fd.label = sv("adacpp.presentation_frame_layout");
        fd.entryCount = 6;
        fd.entries = fe;
        frame_layout.reset(wgpuDeviceCreateBindGroupLayout(device, &fd));

        // Group 3: the sun shadows (ShadowU, a depth texture a cascade, a comparison sampler), the map of how wet the
        // steel is with its sampler, and the one of how much of the sky it sees.
        WGPUBindGroupLayoutEntry se[8];
        for (auto &e : se)
            e = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
        se[0].binding = 0;
        se[0].visibility = WGPUShaderStage_Fragment;
        se[0].buffer.type = WGPUBufferBindingType_Uniform;
        for (uint32_t i = 1; i <= 3; ++i) {
            se[i].binding = i;
            se[i].visibility = WGPUShaderStage_Fragment;
            se[i].texture.sampleType = WGPUTextureSampleType_Depth;
            se[i].texture.viewDimension = WGPUTextureViewDimension_2D;
        }
        se[4].binding = 4;
        se[4].visibility = WGPUShaderStage_Fragment;
        se[4].sampler.type = WGPUSamplerBindingType_Comparison;
        se[5].binding = 5;
        se[5].visibility = WGPUShaderStage_Fragment;
        se[5].texture.sampleType = WGPUTextureSampleType_Float;
        se[5].texture.viewDimension = WGPUTextureViewDimension_3D;
        se[6].binding = 6;
        se[6].visibility = WGPUShaderStage_Fragment;
        se[6].sampler.type = WGPUSamplerBindingType_Filtering;
        se[7] = se[5];
        se[7].binding = 7;
        WGPUBindGroupLayoutDescriptor shd = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
        shd.label = sv("adacpp.shadow_layout");
        shd.entryCount = 8;
        shd.entries = se;
        shadow_layout.reset(wgpuDeviceCreateBindGroupLayout(device, &shd));

        const WGPUBindGroupLayout layouts[4] = {frame_layout.get(), shared.geom_layout.get(), shared.env_layout.get(),
                                                shadow_layout.get()};
        WGPUPipelineLayoutDescriptor pd = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
        pd.label = sv("adacpp.presentation_pipeline_layout");
        pd.bindGroupLayoutCount = 4;
        pd.bindGroupLayouts = layouts;
        pipeline_layout.reset(wgpuDeviceCreatePipelineLayout(device, &pd));
        pd.label = sv("adacpp.shadow_cast_pipeline_layout");
        pd.bindGroupLayoutCount = 2;
        shadow_cast_pipeline_layout.reset(wgpuDeviceCreatePipelineLayout(device, &pd));

        std::string shader_source = presentation_shader();
        const auto fill = [&](const std::string &token, size_t value) {
            shader_source.replace(shader_source.find(token), token.size(), std::to_string(value));
        };
        fill("{{CLUSTER_VERTS}}", Renderer::kClusterMaxTriangles * 3);
        fill("{{MATERIAL_SLOTS}}", kMaterialSlots);
        WGPUShaderSourceWGSL src = WGPU_SHADER_SOURCE_WGSL_INIT;
        src.code = sv(shader_source);
        WGPUShaderModuleDescriptor sd = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
        sd.nextInChain = &src.chain;
        sd.label = sv("adacpp.presentation_shader");
        shader.reset(wgpuDeviceCreateShaderModule(device, &sd));
    }

    // The sun shadow cast pass's one pipeline (vs_shadow, no fragment stage, depth only): every opaque
    // caster drawn the same way regardless of its own main-pass pipeline (double/single-sided, its own
    // depth-offset back/front bias, blended) -- a cast pass only ever needs where the geometry IS, not how
    // the main pass shades it. No culling (WGPUCullMode_None): a thin tubular's own back face must still
    // cast, the same reason the reflection pass draws every instance double-sided (see its own comment).
    // Not reversed-Z (presentation_shaders.h's own note on why): `LessEqual` against a plain 0 = near, 1 = far depth.
    // `cut`: with a fragment stage, which leaves out what the section planes cut away.
    WGPURenderPipeline get_shadow_cast(bool cut) {
        return cast_pipeline(shadow_cast_pipes[cut ? 1 : 0], "adacpp.shadow_cast", cut ? "vs_shadow_cut" : "vs_shadow",
                             cut ? "fs_shadow_cut" : nullptr);
    }
    // The same from all the sides of kSkyViewsWGSL at once.
    WGPURenderPipeline get_sky_views(bool cut) {
        return cast_pipeline(sky_views_pipes[cut ? 1 : 0], "adacpp.sky_views", "vs_sky", cut ? "fs_sky_cut" : nullptr);
    }
    WGPURenderPipeline cast_pipeline(RenderPipelineRef &pipe, const char *label, const char *vertex,
                                     const char *fragment) {
        std::lock_guard<std::mutex> lock(mu);
        if (pipe)
            return pipe.get();
        WGPUDepthStencilState ds = WGPU_DEPTH_STENCIL_STATE_INIT;
        ds.format = kDepthFormat;
        ds.depthWriteEnabled = WGPUOptionalBool_True;
        ds.depthCompare = WGPUCompareFunction_LessEqual;

        WGPURenderPipelineDescriptor d = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
        d.label = sv(label);
        d.layout = shadow_cast_pipeline_layout.get();
        d.vertex.module = shader.get();
        d.vertex.entryPoint = sv(vertex);
        d.primitive.topology = WGPUPrimitiveTopology_TriangleList;
        d.primitive.frontFace = WGPUFrontFace_CCW;
        d.primitive.cullMode = WGPUCullMode_None;
        d.depthStencil = &ds;
        d.multisample.count = 1;
        d.multisample.mask = 0xFFFFFFFFu;
        WGPUFragmentState fs = WGPU_FRAGMENT_STATE_INIT;
        fs.module = shader.get();
        if (fragment)
            fs.entryPoint = sv(fragment);
        d.fragment = fragment ? &fs : nullptr;
        pipe.reset(wgpuDeviceCreateRenderPipeline(device, &d));
        return pipe.get();
    }

    // How much of the sky is seen from everywhere in and around the model (kSkyVisibilityWGSL).
    WGPUComputePipeline get_sky() {
        std::lock_guard<std::mutex> lock(mu);
        if (sky_pipe)
            return sky_pipe.get();
        const std::string source = std::string(kSkyViewsWGSL) + kSkyVisibilityWGSL;
        WGPUShaderSourceWGSL src = WGPU_SHADER_SOURCE_WGSL_INIT;
        src.code = sv(source);
        WGPUShaderModuleDescriptor sd = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
        sd.nextInChain = &src.chain;
        sd.label = sv("adacpp.sky");
        const ShaderModuleRef module(wgpuDeviceCreateShaderModule(device, &sd));
        WGPUComputePipelineDescriptor d = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
        d.label = sv("adacpp.sky");
        d.compute.module = module.get();
        d.compute.entryPoint = sv("sky");
        sky_pipe.reset(wgpuDeviceCreateComputePipeline(device, &d));
        return sky_pipe.get();
    }
};

} // namespace

struct Renderer::Impl {
    struct Geometry : GeometryCpu {
        BufferRef vtx, colors, morph, prim;
        BindGroupRef bind;
    };
    struct Instance {
        uint32_t geometry = 0;
        InstanceDesc desc;
        std::vector<uint32_t> segstate; // 2 per segment
        std::vector<uint8_t> seg_ramp;  // per segment: its own emissive ramp slot (0 = none), see set_segment_emissive
        std::vector<uint8_t> cluster_hidden; // per cluster (only allocated when any_seg_hidden)
        bool any_seg_hidden = false;
        bool cluster_hidden_dirty = false;
        bool inst_dirty = true;
        bool seg_dirty = true;
        bool has_emissive = false;
        uint8_t floating = 0; // Renderer::set_instance_floating
        bool afloat = false;  // drawn at `placed`, where the waves have moved it (pose_floating), not at desc.model
        Mat4 placed{};
        uint32_t id = 0, gpu_index = 0, seg_base = 0, vis_base = 0, vis_draw_base = 0, vis_count = 0;
        // Lines: where its chunks' cull items were last written (ensure_gpu_cull_data); kNoItems: nowhere.
        uint32_t items_base = kNoItems, items_index = 0, items_geometry = 0;
    };

    struct Texture {
        uint32_t width = 0, height = 0;
        bool mipmaps = true;
        TextureRef tex;
        TextureViewRef view;
        BindGroupRef bind;
    };

    WGPUDevice device;
    WGPUQueue queue;
    WGPUTextureFormat color_format;
    std::shared_ptr<DeviceCache> cache;
    std::shared_ptr<bool> alive = std::make_shared<bool>(true);

    // GPU pass timing (Renderer::set_gpu_timing). Each timed frame writes a begin / end timestamp a pass into
    // `gpu_queries`, resolves them, and copies them (and the cull counters) into a mappable buffer from a small
    // pool that is read back whenever it lands. With every buffer still in flight, a frame goes untimed: the
    // frame never waits for the GPU.
    static constexpr uint32_t kGpuTimingInFlight = 6;
    static constexpr size_t kGpuCountersAt = 256; // byte offset of the counters in a timing readback
    int gpu_timing_mode = 0;
    bool gpu_timing_supported = false;
    WGPUQuerySet gpu_queries = nullptr;
    BufferRef gpu_resolve;
    std::vector<BufferRef> gpu_timing_pool;
    uint32_t gpu_timing_in_flight = 0;
    bool gpu_timing_active = false; // this frame is timed
    uint32_t gpu_pass_n = 0;        // passes timed so far this frame
    const char *gpu_pass_names[RenderStats::kMaxGpuPasses] = {};
    WGPUPassTimestampWrites gpu_writes[RenderStats::kMaxGpuPasses] = {};
    uint64_t frame_serial = 0;
    RenderStats gpu_last; // the latest frame read back: only its gpu_* and drawn counts are used

    // The timestamp writes for the next pass, `name` (a static string), or null when this frame is not timed.
    const WGPUPassTimestampWrites *gpu_pass(const char *name) {
        if (!gpu_timing_active || gpu_pass_n >= RenderStats::kMaxGpuPasses)
            return nullptr;
        const uint32_t i = gpu_pass_n++;
        gpu_pass_names[i] = name;
        WGPUPassTimestampWrites &w = gpu_writes[i];
        w = WGPUPassTimestampWrites{};
        w.querySet = gpu_queries;
        w.beginningOfPassWriteIndex = i * 2;
        w.endOfPassWriteIndex = i * 2 + 1;
        return &w;
    }

    void gpu_timing_begin_frame() {
        gpu_pass_n = 0;
        gpu_timing_active = false;
        if (gpu_timing_mode <= 0 || !gpu_timing_supported)
            return;
        if (gpu_timing_pool.empty() && gpu_timing_in_flight >= kGpuTimingInFlight)
            return;
        if (!gpu_queries) {
            WGPUQuerySetDescriptor qd = WGPU_QUERY_SET_DESCRIPTOR_INIT;
            qd.label = sv("adacpp.gpu_timing");
            qd.type = WGPUQueryType_Timestamp;
            qd.count = RenderStats::kMaxGpuPasses * 2;
            gpu_queries = wgpuDeviceCreateQuerySet(device, &qd);
            gpu_resolve =
                make_buffer(RenderStats::kMaxGpuPasses * 16, WGPUBufferUsage_QueryResolve | WGPUBufferUsage_CopySrc,
                            "adacpp.gpu_timing_resolve");
        }
        gpu_timing_active = gpu_queries != nullptr;
    }

    struct PendingTiming {
        Impl *impl = nullptr;
        std::shared_ptr<bool> alive;
        BufferRef readback;
        uint64_t frame = 0;
        uint32_t n = 0;
        bool counters = false;
        const char *names[RenderStats::kMaxGpuPasses] = {};
    };

    // Resolves this frame's timestamps (and the cull counters, `counters`) into a readback buffer: before submit.
    PendingTiming *gpu_timing_encode(WGPUCommandEncoder enc, bool counters) {
        if (!gpu_timing_active || gpu_pass_n == 0)
            return nullptr;
        auto *p = new PendingTiming();
        p->impl = this;
        p->alive = alive;
        p->frame = frame_serial;
        p->n = gpu_pass_n;
        p->counters = counters && counters_buf;
        std::copy(gpu_pass_names, gpu_pass_names + gpu_pass_n, p->names);
        if (!gpu_timing_pool.empty()) {
            p->readback = std::move(gpu_timing_pool.back());
            gpu_timing_pool.pop_back();
        } else {
            p->readback = make_buffer(kGpuCountersAt + kCounters * 4, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead,
                                      "adacpp.gpu_timing_readback");
        }
        wgpuCommandEncoderResolveQuerySet(enc, gpu_queries, 0, gpu_pass_n * 2, gpu_resolve.get(), 0);
        wgpuCommandEncoderCopyBufferToBuffer(enc, gpu_resolve.get(), 0, p->readback.get(), 0,
                                             uint64_t(gpu_pass_n) * 16);
        if (p->counters)
            wgpuCommandEncoderCopyBufferToBuffer(enc, counters_buf.get(), 0, p->readback.get(), kGpuCountersAt,
                                                 kCounters * 4);
        gpu_timing_in_flight++;
        return p;
    }

    // After submit: map the readback; it lands in gpu_last whenever the GPU is done with that frame.
    void gpu_timing_read(PendingTiming *pending) {
        if (!pending)
            return;
        WGPUBufferMapCallbackInfo cb = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
#ifdef __EMSCRIPTEN__
        cb.mode = WGPUCallbackMode_AllowSpontaneous;
#else
        cb.mode = WGPUCallbackMode_AllowProcessEvents;
#endif
        cb.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void *ud1, void *) {
            std::unique_ptr<PendingTiming> p(static_cast<PendingTiming *>(ud1));
            if (!*p->alive)
                return;
            Impl &r = *p->impl;
            r.gpu_timing_in_flight--;
            if (status != WGPUMapAsyncStatus_Success)
                return;
            const auto *bytes = static_cast<const uint8_t *>(
                wgpuBufferGetConstMappedRange(p->readback.get(), 0, kGpuCountersAt + kCounters * 4));
            uint64_t ts[RenderStats::kMaxGpuPasses * 2];
            std::memcpy(ts, bytes, size_t(p->n) * 16);
            uint32_t c[kCounters];
            std::memcpy(c, bytes + kGpuCountersAt, sizeof(c));
            wgpuBufferUnmap(p->readback.get());
            if (p->frame > r.gpu_last.gpu_timing_frame) {
                RenderStats &g = r.gpu_last;
                g.gpu_timing_frame = p->frame;
                g.gpu_pass_count = p->n;
                uint64_t first = UINT64_MAX, last = 0;
                for (uint32_t i = 0; i < p->n; ++i) {
                    const uint64_t b = ts[i * 2], e = ts[i * 2 + 1];
                    g.gpu_pass_names[i] = p->names[i];
                    g.gpu_pass_ms[i] = e > b ? double(e - b) * 1e-6 : 0.0;
                    first = std::min(first, b);
                    last = std::max(last, e);
                }
                g.gpu_span_ms = last > first ? double(last - first) * 1e-6 : 0.0;
                if (p->counters) {
                    g.gpu_counts_frame = p->frame;
                    g.clusters_drawn = uint64_t(c[0]) + c[2];
                    g.triangles_drawn = uint64_t(c[1]) + c[3];
                    g.clusters_occluded = c[4];
                    g.line_chunks_drawn = c[5];
                    g.line_chunks_far = c[6];
                    g.line_vertices_drawn = c[7];
                }
            }
            if (r.gpu_timing_pool.size() < kGpuTimingInFlight)
                r.gpu_timing_pool.push_back(std::move(p->readback));
        };
        cb.userdata1 = pending;
        wgpuBufferMapAsync(pending->readback.get(), WGPUMapMode_Read, 0, kGpuCountersAt + kCounters * 4, cb);
    }

    // The latest read-back timing (and, with GPU culling, drawn counts) into this frame's stats.
    void gpu_timing_fill(RenderStats &st) const {
        const RenderStats &g = gpu_last;
        st.gpu_timing_frame = g.gpu_timing_frame;
        st.gpu_pass_count = g.gpu_pass_count;
        std::copy(g.gpu_pass_names, g.gpu_pass_names + RenderStats::kMaxGpuPasses, st.gpu_pass_names);
        std::copy(g.gpu_pass_ms, g.gpu_pass_ms + RenderStats::kMaxGpuPasses, st.gpu_pass_ms);
        st.gpu_span_ms = g.gpu_span_ms;
        if (st.gpu_culled && g.gpu_counts_frame) {
            st.gpu_counts_frame = g.gpu_counts_frame;
            st.clusters_drawn = g.clusters_drawn;
            st.triangles_drawn = g.triangles_drawn;
            st.clusters_occluded = g.clusters_occluded;
            st.line_chunks_drawn = g.line_chunks_drawn;
            st.line_chunks_far = g.line_chunks_far;
            st.line_vertices_drawn = g.line_vertices_drawn;
        }
    }

    WGPUTextureFormat depth_format = kDepthFormat;
    bool caps_enabled = false;
    bool caps_wanted = false; // by the host; the ocean's cutaway may switch them on by itself (update_caps)
    float cap_color[4] = {0, 0, 0, 0};
    BufferRef cap_frame_bufs[kMaxClipPlanes]; // lazily created on first cap draw
    BindGroupRef cap_binds[kMaxClipPlanes];

    // Sprites & quads: lazily initialized when first used.
    BufferRef sprite_frame_buf, sprite_buf;
    size_t sprite_cap = 0;
    BindGroupRef sprite_bind;
    Texture white; // what a kNoTexture sprite/quad samples (lazy)
    std::vector<std::unique_ptr<Texture>> textures;
    std::vector<std::unique_ptr<SpriteDesc>> sprites;
    BufferRef quad_buf;
    size_t quad_cap = 0;
    BindGroupRef quad_bind, quad_bind_nearest;
    std::vector<std::unique_ptr<QuadDesc>> quads;
    struct QuadItem {
        float order, depth;
        uint32_t id;
    };
    std::vector<QuadItem> quad_items; // this frame's quads in draw order: the depth-tested, then the kOnTop
    size_t quad_tested_count = 0;
    bool sprite_frame_written = false;
    BufferRef dummy;

    // GPU culling (2M+ triangles only): lazily allocated on first GPU-culled frame.
    BufferRef cull_frame_buf, items_buf, history_buf, vis_early_buf, vis_late_buf, args_early_buf, args_late_buf;
    BufferRef counters_buf;
    size_t items_cap = 0, history_cap = 0, vis_gpu_cap = 0, args_cap = 0;
    std::vector<uint32_t> args_template;
    uint32_t item_count = 0;     // every cull item: the triangle clusters, then the line chunks
    uint32_t tri_item_count = 0; // the triangle clusters
    bool line_items_dirty = true;
    float edge_far_px = 48.0f;                 // see Renderer::set_edge_lod
    float edge_min_px = 1.5f;                  // see Renderer::set_edge_min_face
    uint32_t samples = Renderer::kSampleCount; // see Renderer::set_sample_count
    uint32_t target_samples = 0;               // what the current targets were made with
    // Their depth format: a change of `depth_format` makes them again.
    WGPUTextureFormat target_depth_format = WGPUTextureFormat_Undefined;
    uint32_t tri_inst_count = 0;
    uint64_t scene_triangles = 0;
    BindGroupRef frame_bind_early, frame_bind_late, cull_bind_early, cull_bind_late, hzb_init_bind;
    std::vector<BindGroupRef> hzb_reduce_binds;
    TextureRef hzb_tex;
    TextureViewRef hzb_view;
    std::vector<TextureViewRef> hzb_mips;
    uint32_t hzb_levels = 0, hzb_w = 0, hzb_h = 0;
    bool gpu_cull_dirty = true;
    bool cull_binds_dirty = true;

    BufferRef frame_buf, instance_buf, segstate_buf, visible_buf;
    size_t instance_cap = 0, segstate_cap = 0, visible_cap = 0;
    BindGroupRef frame_bind, pick_frame_bind;
    BufferRef pick_frame_buf;
    TextureRef pick_id_tex, pick_pos_tex, pick_depth_tex, pick_corner_tex, pick_edge_tex;
    TextureViewRef pick_id_view, pick_pos_view, pick_depth_view, pick_corner_view, pick_edge_view;
    std::vector<BufferRef> pick_readback_pool, stats_readback_pool;

    TextureRef msaa_tex, depth_tex;
    TextureViewRef msaa_view, depth_view;
    TextureViewRef depth_only_view; // the depth aspect alone, for the occlusion pyramid
    uint32_t target_w = 0, target_h = 0;

    std::vector<std::unique_ptr<Geometry>> geometries;
    std::vector<std::unique_ptr<Instance>> instances;
    std::vector<Instance *> order;                  // live instances in GPU order (triangles first, then lines/points)
    std::vector<Instance *> opaque_tri_order;       // opaque triangle instances sorted by (pipeline, geometry, id)
    std::vector<Instance *> blend_order, top_order; // this frame's sorted draws, see sort_draw_order()
    std::vector<uint32_t> visible;

    // The presentation mode (Renderer::set_presentation_mode). What the host has set of it, kept on the CPU alone,
    // whether the mode is on or not:
    struct SegmentPaint {              // per segment, 0 = none
        std::vector<uint8_t> finish;   // set_segment_finish(): the roughness in 1/255 (at most 254) + 1
        std::vector<uint8_t> material; // set_segment_material(): the index + 1
    };
    OceanDesc ocean_desc;
    AppearanceDesc appearance;
    std::vector<SteelMaterial> materials;
    std::unordered_map<uint32_t, SegmentPaint> paint; // by instance id
    // What the host has of an environment of its own, see set_ocean(): one that is on, or an image.
    bool host_env_on = false, host_env_image = false;

    // What the mode holds on the GPU, and what it has taken over: all of it exists only while the mode is on.
    // NOLINTNEXTLINE(clang-analyzer-optin.performance.Padding): one a renderer, in the order it reads best
    struct Presentation {
        std::shared_ptr<PresentationCache> cache;
        std::unique_ptr<detail::Ocean> ocean;
        bool ocean_on = false; // ocean_desc.enabled, as last applied (apply_ocean)

        BufferRef materials_buf;
        bool materials_dirty = true;

        // What the ocean has replaced of the host's, each thing until the host sets it anew or the ocean goes off.
        struct Replaced {
            bool background = false, env = false;
            bool background_set = false; // by the host, since the ocean went on: not to be replaced again
            float clear[4] = {};
            EnvironmentDesc env_desc;
            std::unique_ptr<detail::Environment> environment; // null: the host's own is in use
        } replaced;
        WGPUTextureFormat host_depth_format = kDepthFormat; // what depth_format would be without the ocean's caps

        // The model's opaque bounds, for the ocean (solid_bounds()).
        std::array<float, 6> solid{0, 0, 0, 0, 0, 0};
        std::array<float, 6> standing{0, 0, 0, 0, 0, 0}; // those of what does not float; min > max: all of it does
        bool solid_dirty = true;

        // The floating structures (Renderer::set_instance_floating), by group - 1: how the waves move each, where it
        // is now, and the way back. `reach`: about the most that takes a point of theirs from its place, in x, y, z.
        struct Body {
            fx::FloatingResponse response;
            Mat4 pose{}, inverse{};
            std::array<float, 6> box{}; // its bounds without waves
        };
        std::array<Body, Renderer::kMaxFloatingGroups> bodies;
        std::array<float, 3> reach{};
        bool bodies_dirty = true;
        bool moving = false; // this frame, the waves move what floats
        double posed_time = 0.0;

        // The opaque scene resolved to one sample, for the water to look through. `ocean_views` counts the views
        // handed to the ocean (detail::OceanScene::generation).
        TextureRef scene_copy_tex;
        TextureViewRef scene_copy_view;
        uint64_t ocean_views = 0;

        // A cull of the scene from another view than the frame's (cull_view): the clusters, and per instance (by
        // its gpu_index) the range of them it draws.
        struct Range {
            uint32_t base = 0, count = 0;
        };
        std::vector<uint32_t> visible;
        std::vector<Range> ranges;

        // The model mirrored in the water (encode_reflection_pass), at a part of the target's size.
        TextureRef reflect_msaa_tex, reflect_depth_tex, reflect_resolve_tex;
        TextureViewRef reflect_msaa_view, reflect_depth_view, reflect_depth_only_view, reflect_resolve_view;
        uint32_t reflect_w = 0, reflect_h = 0;
        WGPUTextureFormat reflect_formats[2] = {}; // colour and depth: those of the main targets, which can change
        BufferRef reflect_frame_buf, visible_buf_reflect;
        size_t visible_cap_reflect = 0;
        BindGroupRef frame_bind_reflect;

        // The sun shadows' cascades (encode_shadow_pass); 1 x 1 while there are none, for group 3 is always bound.
        static constexpr uint32_t kShadowCascades = 3;
        TextureRef shadow_tex[kShadowCascades];
        TextureViewRef shadow_view[kShadowCascades];
        uint32_t shadow_map_size = 0; // 0 = not yet built
        BufferRef shadow_cast_frame_bufs[kShadowCascades];
        BufferRef visible_shadow_bufs[kShadowCascades];
        size_t visible_cap_shadow[kShadowCascades] = {};
        BindGroupRef shadow_cast_frame_binds[kShadowCascades];
        BufferRef shadow_sample_buf; // group 3's ShadowU uniform
        SamplerRef shadow_sampler;
        // The map of how wet the steel is, and the one bound: a dry stand-in until there is an ocean.
        SamplerRef wet_sampler;
        TextureRef dry_tex;
        TextureViewRef dry_view;
        WGPUTextureView wet_bound = nullptr;
        BindGroupRef shadow_bind; // group 3, rebuilt only when the shadow textures themselves are (re)built
        bool shadow_bind_dirty = true;

        // A level slice through the model (encode_ocean_slice): what stands on the seabed, and what goes through
        // the water's surface.
        struct Slice {
            static constexpr uint32_t kLeans = 4;
            BufferRef frame_bufs[kLeans], visible_buf;
            BindGroupRef frame_binds[kLeans];
            size_t visible_cap = 0;
            bool dirty = true;
            float z = 0.0f;
            const char *label = "adacpp.ocean_crest", *frame_label = "adacpp.ocean_crest_frame",
                       *visible_label = "adacpp.visible_crest";
        };
        Slice foot{.label = "adacpp.ocean_foot",
                   .frame_label = "adacpp.ocean_foot_frame",
                   .visible_label = "adacpp.visible_foot"};
        Slice waterline{.label = "adacpp.ocean_line",
                        .frame_label = "adacpp.ocean_line_frame",
                        .visible_label = "adacpp.visible_line"};
        Slice crests[detail::Ocean::kCrests];

        // The model's shadow on the water (encode_water_shadow), kept from frame to frame.
        BufferRef water_shadow_frame_buf, visible_water_shadow_buf;
        BindGroupRef water_shadow_frame_bind;
        size_t visible_cap_water_shadow = 0;
        bool water_shadow_dirty = true;
        Mat4 water_shadow_vp{};
        std::vector<float> water_shadow_planes; // and the section planes it was cut by

        // How much of the sky each place in and around the model sees (encode_sky), kept from frame to frame.
        TextureRef sky_views_tex, sky_tex;
        TextureViewRef sky_views_view, sky_view;
        std::array<uint32_t, 3> sky_cells{};
        BufferRef sky_buf, sky_frame_buf, visible_sky_buf;
        BindGroupRef sky_frame_bind, sky_bind;
        size_t visible_cap_sky = 0;
        bool sky_dirty = true;
        std::vector<float> sky_planes;

        // The scene's buffers have been made anew: so must every bind group that holds one.
        void drop_scene_binds() {
            frame_bind_reflect.reset();
            water_shadow_frame_bind.reset();
            sky_frame_bind.reset();
            for (auto &b : shadow_cast_frame_binds)
                b.reset();
            for (Slice *s : slices())
                for (auto &b : s->frame_binds)
                    b.reset();
        }
        std::array<Slice *, 2 + detail::Ocean::kCrests> slices() {
            return {&foot, &waterline, &crests[0], &crests[1], &crests[2]};
        }
    };
    static constexpr uint32_t kShadowCascades = Presentation::kShadowCascades;
    std::unique_ptr<Presentation> mode; // null: the mode is off
    PipeSet *pipes = nullptr;           // the scene's pipelines: the device cache's own, or the mode's

    bool ocean_on() const {
        return mode && mode->ocean_on;
    }

    // Set while a view takes the floating structures where the waves have not moved them.
    bool at_rest = false;
    // The matrix the instance is drawn with.
    const Mat4 &placed(const Instance &inst) const {
        return inst.afloat && !at_rest ? inst.placed : inst.desc.model;
    }

    // Reusable scratch vectors (avoid per-frame heap alloc/free).
    struct SortItem {
        float order, z;
        bool blend;
        Instance *inst;
    };
    struct SpriteItem {
        float order, depth;
        uint32_t id;
    };
    std::vector<SortItem> sort_blend_scratch, sort_top_scratch;
    std::vector<SpriteItem> sprite_items_scratch;
    std::vector<uint32_t> upload_scratch, quad_data_scratch, sprite_data_scratch;
    std::vector<const EmitterDesc *> particle_emitters_scratch;
    std::vector<char> in_view_scratch;

    bool structure_dirty = true, tri_structure_dirty = true;
    bool instances_dirty = true, instances_all_dirty = true;
    bool segstate_dirty = true, segstate_all_dirty = true;
    bool opaque_order_dirty = true;
    mutable std::array<float, 6> cached_bounds{0, 0, 0, 0, 0, 0};
    mutable bool bounds_dirty = true;

    Mat4 view{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    // In the renderer's clip space: WebGPU's, depth reversed (near 1, far 0). See set_camera_gl().
    Mat4 proj{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -0.5f, 0, 0, 0, 0.5f, 1};
    bool ortho = false;
    std::vector<float> clip_planes;                     // 4 floats per section plane
    float clear[4] = {0.2235f, 0.2235f, 0.2235f, 1.0f}; // #393939, the viewer's background
    float ambient = 1.5707964f;                         // the viewer's AmbientLight(0xffffff, PI / 2)
    float diffuse = 1.4f;                               // its camera-tracking DirectionalLight(0xffffff, 1.4)
    bool cull_frustum = true, cull_cone = true, cull_occlusion = true;

    // Realistic visuals (effects.h, effects_gpu.h).
    PostSettings post;
    EnvironmentDesc env;
    double time = 0.0;
    std::vector<std::unique_ptr<PointLightDesc>> lights;
    std::vector<std::unique_ptr<EmissiveRampDesc>> ramps; // id = slot - 1
    std::vector<std::unique_ptr<EmitterDesc>> emitters;
    BufferRef ramps_buf;
    bool ramps_dirty = true;
    std::unique_ptr<detail::Environment> environment;
    std::unique_ptr<detail::PostChain> post_chain; // made when HDR is first switched on
    std::unique_ptr<detail::Particles> particles;  // made when the first emitter is drawn

    bool hdr() const {
        return post.hdr;
    }
    // The format the scene is drawn in: the host's, or the HDR target's.
    WGPUTextureFormat scene_format() const {
        return hdr() ? detail::PostChain::kFormat : color_format;
    }
    bool ramps_in_use() const {
        for (const auto &r : ramps)
            if (r)
                return true;
        return false;
    }
    bool fx_variant = false;
    bool any_emissive = false; // an instance with InstanceDesc::emissive (upload_instances)
    bool effects_in_use() const {
        if (env.enabled || any_emissive || ramps_in_use())
            return true;
        for (const auto &l : lights)
            if (l && l->enabled)
                return true;
        return false;
    }

    Impl(WGPUDevice dev, WGPUTextureFormat fmt) : device(dev), queue(wgpuDeviceGetQueue(dev)), color_format(fmt) {
        wgpuDeviceAddRef(device);
        cache = DeviceCache::acquire(device);
        pipes = cache.get();
        environment = std::make_unique<detail::Environment>(device, queue, cache->env_layout.get());
        ramps_buf =
            make_buffer(kRampSlots * kRampBytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst, "adacpp.ramps");
        dummy = make_buffer(16, WGPUBufferUsage_Storage, "adacpp.dummy");
        frame_buf = make_buffer(kFrameBytes, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst, "adacpp.frame");
        gpu_timing_supported = wgpuDeviceHasFeature(device, WGPUFeatureName_TimestampQuery);
    }
    ~Impl() {
        *alive = false;
        pick_readback_pool.clear();
        stats_readback_pool.clear();
        gpu_timing_pool.clear();
        if (gpu_queries)
            wgpuQuerySetRelease(gpu_queries);
        geometries.clear();
        instances.clear();
        textures.clear();
        mode.reset();
        particles.reset();
        post_chain.reset();
        environment.reset();
        cache.reset();
        wgpuQueueRelease(queue);
        wgpuDeviceRelease(device);
    }

    BufferRef make_buffer(size_t size, WGPUBufferUsage usage, const char *label) {
        WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
        d.label = sv(label);
        d.size = std::max<size_t>(16, (size + 3) & ~size_t(3));
        d.usage = usage;
        return BufferRef(wgpuDeviceCreateBuffer(device, &d));
    }

    BufferRef upload(const void *data, size_t bytes, const char *label) {
        auto b = make_buffer(bytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst, label);
        if (bytes)
            wgpuQueueWriteBuffer(queue, b.get(), 0, data, (bytes + 3) & ~size_t(3));
        return b;
    }

    void ensure_sprite_frame() {
        if (!sprite_frame_buf) {
            sprite_frame_buf = make_buffer(kSpriteFrameBytes, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst,
                                           "adacpp.sprite_frame");
        }
        if (!white.tex) {
            const uint8_t texel[4] = {255, 255, 255, 255};
            set_texture(white, texel, 1, 1);
        }
    }

    // (Re)fill a texture, with its mip chain when it has one; a new size makes a new texture.
    void set_texture(Texture &t, const uint8_t *rgba, uint32_t w, uint32_t h) {
        if (!rgba || w == 0 || h == 0)
            throw std::invalid_argument("adacpp.render: texture without pixels");
        uint32_t levels = 1;
        while (t.mipmaps && (std::max(w, h) >> levels) > 0)
            ++levels;
        if (!t.tex || t.width != w || t.height != h) {
            WGPUTextureDescriptor d = WGPU_TEXTURE_DESCRIPTOR_INIT;
            d.label = sv("adacpp.sprite_texture");
            d.size = {w, h, 1};
            d.format = WGPUTextureFormat_RGBA8UnormSrgb;
            d.mipLevelCount = levels;
            d.usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst;
            t.tex.reset(wgpuDeviceCreateTexture(device, &d));
            t.view.reset(wgpuTextureCreateView(t.tex.get(), nullptr));
            t.bind = make_bind(cache->sprite_texture_layout, {view_entry(t.view.get())}, "adacpp.sprite_texture");
            t.width = w;
            t.height = h;
        }
        std::vector<uint8_t> mip;
        const uint8_t *texels = rgba; // level 0 goes up as it was handed in
        for (uint32_t l = 0; l < levels; ++l) {
            WGPUTexelCopyTextureInfo dst = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
            dst.texture = t.tex.get();
            dst.mipLevel = l;
            WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
            layout.bytesPerRow = w * 4;
            layout.rowsPerImage = h;
            const WGPUExtent3D size = {w, h, 1};
            wgpuQueueWriteTexture(queue, &dst, texels, size_t(w) * h * 4, &layout, &size);
            if (l + 1 < levels) {
                if (l == 0)
                    mip.assign(rgba, rgba + size_t(w) * h * 4);
                mip = half_mip(mip, w, h);
                texels = mip.data();
                w = std::max(1u, w / 2);
                h = std::max(1u, h / 2);
            }
        }
    }

    void ensure_pick_targets(bool need_snap) {
        auto make = [&](WGPUTextureFormat fmt, WGPUTextureUsage usage, TextureRef &tex, TextureViewRef &view,
                        const char *label) {
            if (tex)
                return;
            WGPUTextureDescriptor d = WGPU_TEXTURE_DESCRIPTOR_INIT;
            d.label = sv(label);
            d.size = {1, 1, 1};
            d.format = fmt;
            d.usage = usage;
            tex.reset(wgpuDeviceCreateTexture(device, &d));
            view.reset(wgpuTextureCreateView(tex.get(), nullptr));
        };
        if (!pick_frame_buf)
            pick_frame_buf =
                make_buffer(kFrameBytes, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst, "adacpp.pick_frame");
        if (!pick_frame_bind && instance_buf && segstate_buf && visible_buf)
            pick_frame_bind = make_frame_bind(pick_frame_buf.get(), visible_buf.get(), "adacpp.pick_frame");
        const auto readable = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc;
        make(kPickIdFormat, readable, pick_id_tex, pick_id_view, "adacpp.pick_id");
        make(kPickPosFormat, readable, pick_pos_tex, pick_pos_view, "adacpp.pick_pos");
        make(kDepthFormat, WGPUTextureUsage_RenderAttachment, pick_depth_tex, pick_depth_view, "adacpp.pick_depth");
        if (need_snap) {
            make(kPickIdFormat, readable, pick_corner_tex, pick_corner_view, "adacpp.pick_corner");
            make(kPickPosFormat, readable, pick_edge_tex, pick_edge_view, "adacpp.pick_edge");
        }
    }

    void ensure_cap_binds() {
        for (size_t k = 0; k < kMaxClipPlanes; ++k) {
            if (!cap_frame_bufs[k])
                cap_frame_bufs[k] =
                    make_buffer(frame_bytes(), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst, "adacpp.cap_frame");
            if (!cap_binds[k])
                cap_binds[k] = make_scene_bind(cap_frame_bufs[k].get(), visible_buf.get(), "adacpp.cap_frame");
        }
    }

    // Section caps need a stencil, which the depth target only gets once they are asked for: a viewer that
    // never caps keeps the plain depth format, and its memory. ensure_targets() remakes the targets on a change.
    void set_section_caps(bool enabled) {
        caps_enabled = enabled;
        if (enabled) {
            if (has_stencil())
                return;
            depth_format = wgpuDeviceHasFeature(device, WGPUFeatureName_Depth32FloatStencil8) ? kDepthStencilFormat
                                                                                              : kDepthStencilFallback;
        } else if (depth_format == kDepthStencilFallback) {
            // Restore 32-bit float depth when leaving the 24-bit fixed-point fallback.
            depth_format = kDepthFormat;
        }
    }

    // ---- The presentation mode: switching it, and what it takes over and gives back.

    // The scene's frame block: the mode's shader has more in it.
    size_t frame_bytes() const {
        return mode ? kPresentationFrameBytes : kFrameBytes;
    }

    // set_presentation_mode(): everything of the mode is made here or when it is first drawn with, and goes with
    // `mode`; the scene's own buffers, targets and the normal view's pipelines stay as they are.
    void set_mode(bool on) {
        if (on == bool(mode))
            return;
        if (on) {
            auto made = std::make_unique<Presentation>();
            made->cache = PresentationCache::acquire(*cache);
            made->ocean = std::make_unique<detail::Ocean>(device, queue, made->cache->frame_layout.get(),
                                                          cache->env_layout.get());
            made->materials_buf =
                make_buffer(kMaterialSlots * kMaterialBytes, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst,
                            "adacpp.steel_materials");
            made->host_depth_format = depth_format;
            mode = std::move(made);
            pipes = mode->cache.get();
            apply_ocean();
        } else {
            give_back_sky();
            depth_format = mode->host_depth_format; // ensure_targets() remakes the targets on a change
            caps_enabled = caps_wanted;
            pipes = cache.get();
            mode.reset();
        }
        // The frame block has another size and group 0 another layout.
        frame_buf = make_buffer(frame_bytes(), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst, "adacpp.frame");
        for (size_t k = 0; k < kMaxClipPlanes; ++k) {
            cap_frame_bufs[k].reset();
            cap_binds[k].reset();
        }
        if (frame_bind)
            frame_bind = make_scene_bind(frame_buf.get(), visible_buf.get(), "adacpp.frame");
        if (frame_bind_early)
            frame_bind_early = make_scene_bind(frame_buf.get(), vis_early_buf.get(), "adacpp.frame_early");
        if (frame_bind_late)
            frame_bind_late = make_scene_bind(frame_buf.get(), vis_late_buf.get(), "adacpp.frame_late");
        if (!paint.empty())
            segstate_dirty = segstate_all_dirty = true; // the paint comes in, or goes (append_segstate)
    }

    // Brings the ocean in line with `ocean_desc`, while the mode is on (else it waits for it).
    void apply_ocean() {
        if (!mode)
            return;
        const bool was_on = mode->ocean_on;
        mode->ocean_on = ocean_desc.enabled;
        mode->ocean->set_desc(ocean_desc);
        for (Presentation::Slice *s : mode->slices()) // the foam drifts with the waves, and they hit that side
            s->dirty = s->dirty || s != &mode->foot;
        mode->bodies_dirty = true;
        if (mode->ocean_on && !was_on)
            take_over_sky();
        else if (!mode->ocean_on && was_on)
            give_back_sky();
        update_caps();
    }

    // The ocean supplies the environment (its sky) and the background, unless the host has set an environment of
    // its own: see Renderer::set_ocean.
    void take_over_sky() {
        if (host_has_environment())
            return;
        auto &r = mode->replaced;
        if (!r.background && !r.background_set) {
            r.background = true;
            std::copy(clear, clear + 4, r.clear);
        }
        if (!r.env) {
            r.env = true;
            r.env_desc = env;
        }
        env.enabled = true;
        if (!r.environment)
            r.environment = std::exchange(
                environment, std::make_unique<detail::Environment>(device, queue, cache->env_layout.get()));
        refresh_ocean_sky();
    }

    bool host_has_environment() const {
        return host_env_on || host_env_image;
    }

    // Puts back what take_over_sky() replaced, each thing on its own: what the host has set meanwhile stays.
    void give_back_sky() {
        auto &r = mode->replaced;
        if (r.background)
            std::copy(r.clear, r.clear + 4, clear);
        if (r.env)
            env = r.env_desc;
        host_environment();
        r.background = r.env = r.background_set = false;
    }

    // The host's own environment object, back in use when the ocean's sky had its place.
    detail::Environment &host_environment() {
        if (mode && mode->replaced.environment)
            environment = std::move(mode->replaced.environment);
        return *environment;
    }

    // The ocean's sky for the sun as it stands now, as the environment's image, and its horizon as the background,
    // while they are the ocean's to set.
    void refresh_ocean_sky() {
        if (!ocean_on() || host_has_environment())
            return;
        environment->set_image(
            fx::ocean_sky_environment(appearance.sun_elevation, appearance.sun_azimuth, appearance.overcast));
        if (!mode->replaced.background)
            return; // the host has set its own meanwhile
        const auto horizon = fx::ocean_horizon_color(appearance.overcast);
        clear[0] = horizon[0];
        clear[1] = horizon[1];
        clear[2] = horizon[2];
        clear[3] = 1.0f;
    }

    // Whether the ocean's vertical cut goes through the model too: a section plane of its own, which has to be
    // capped, or the cut members are open pipes.
    bool ocean_cuts_steel() const {
        return ocean_on() && ocean_desc.cutaway && ocean_desc.cutaway_steel;
    }

    // Section caps as the host asked for them, and for as long as the ocean cuts the model whatever it asked for.
    void update_caps() {
        if (mode) {
            const WGPUTextureFormat now = std::exchange(depth_format, mode->host_depth_format);
            set_section_caps(caps_wanted);
            mode->host_depth_format = std::exchange(depth_format, now);
        }
        set_section_caps(caps_wanted || ocean_cuts_steel());
    }

    // The scene's structure, placing or visibility has changed: what the mode keeps of it from frame to frame is old.
    void scene_changed() {
        if (!mode)
            return;
        mode->water_shadow_dirty = mode->sky_dirty = mode->bodies_dirty = true;
        for (Presentation::Slice *s : mode->slices())
            s->dirty = true;
    }

    // Packs the SteelMaterial table (effects.h) into the WGSL `SteelMaterial` layout: x/y/z = colour (linear
    // RGB), w = unpainted (0/1); then x = roughness, y = orange_peel, z = weathering_bias, w = rust_bias.
    void upload_materials() {
        std::vector<float> data(kMaterialSlots * kMaterialBytes / 4, 0.0f);
        const size_t n = std::min(materials.size(), kMaterialSlots);
        for (size_t i = 0; i < n; ++i) {
            const SteelMaterial &m = materials[i];
            float *o = data.data() + i * (kMaterialBytes / 4);
            o[0] = m.color[0];
            o[1] = m.color[1];
            o[2] = m.color[2];
            o[3] = m.unpainted ? 1.0f : 0.0f;
            o[4] = m.roughness;
            o[5] = m.orange_peel;
            o[6] = m.weathering_bias;
            o[7] = m.rust_bias;
        }
        wgpuQueueWriteBuffer(queue, mode->materials_buf.get(), 0, data.data(), data.size() * 4);
        mode->materials_dirty = false;
    }

    bool has_stencil() const {
        return depth_format != kDepthFormat;
    }

    bool caps_active() const {
        return caps_enabled && !clip_planes.empty();
    }

    // The instance's cut is capped: opaque solids the section planes cut. Single- or double-sided: that is how
    // they are drawn, and most writers mark everything double-sided.
    bool cap_source(const Instance &inst, const Geometry &g) const {
        const uint32_t f = inst.desc.flags;
        return caps_active() && g.topology == Topology::Triangles && (f & kCapped) && (f & kClipped) &&
               !(f & (kHidden | kOnTop | kTransparent));
    }

    BindGroupRef make_frame_bind(WGPUBuffer frame, WGPUBuffer vis, const char *label) {
        WGPUBindGroupEntry e[5] = {WGPU_BIND_GROUP_ENTRY_INIT, WGPU_BIND_GROUP_ENTRY_INIT, WGPU_BIND_GROUP_ENTRY_INIT,
                                   WGPU_BIND_GROUP_ENTRY_INIT, WGPU_BIND_GROUP_ENTRY_INIT};
        WGPUBuffer bufs[5] = {frame, instance_buf.get(), segstate_buf.get(), vis, ramps_buf.get()};
        for (uint32_t i = 0; i < 5; ++i) {
            e[i].binding = i;
            e[i].buffer = bufs[i];
            e[i].size = wgpuBufferGetSize(bufs[i]);
        }
        WGPUBindGroupDescriptor d = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
        d.label = sv(label);
        d.layout = cache->frame_layout.get();
        d.entryCount = 5;
        d.entries = e;
        return BindGroupRef(wgpuDeviceCreateBindGroup(device, &d));
    }

    // Group 0 for what the scene's pipelines draw: the presentation mode's has the steel materials too. (Picking
    // keeps the normal view's shader and layout, make_frame_bind().)
    BindGroupRef make_scene_bind(WGPUBuffer frame, WGPUBuffer vis, const char *label) {
        if (!mode)
            return make_frame_bind(frame, vis, label);
        const WGPUBuffer bufs[6] = {frame, instance_buf.get(), segstate_buf.get(),
                                    vis,   ramps_buf.get(),    mode->materials_buf.get()};
        WGPUBindGroupEntry e[6];
        for (uint32_t i = 0; i < 6; ++i) {
            e[i] = WGPU_BIND_GROUP_ENTRY_INIT;
            e[i].binding = i;
            e[i].buffer = bufs[i];
            e[i].size = wgpuBufferGetSize(bufs[i]);
        }
        WGPUBindGroupDescriptor d = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
        d.label = sv(label);
        d.layout = mode->cache->frame_layout.get();
        d.entryCount = 6;
        d.entries = e;
        return BindGroupRef(wgpuDeviceCreateBindGroup(device, &d));
    }

    BindGroupRef make_bind(const BindGroupLayoutRef &layout, std::vector<WGPUBindGroupEntry> e, const char *label) {
        for (uint32_t i = 0; i < e.size(); ++i)
            e[i].binding = i;
        WGPUBindGroupDescriptor d = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
        d.label = sv(label);
        d.layout = layout.get();
        d.entryCount = e.size();
        d.entries = e.data();
        return BindGroupRef(wgpuDeviceCreateBindGroup(device, &d));
    }
    static WGPUBindGroupEntry buffer_entry(WGPUBuffer b) {
        WGPUBindGroupEntry e = WGPU_BIND_GROUP_ENTRY_INIT;
        e.buffer = b;
        e.size = wgpuBufferGetSize(b);
        return e;
    }
    static WGPUBindGroupEntry view_entry(WGPUTextureView v) {
        WGPUBindGroupEntry e = WGPU_BIND_GROUP_ENTRY_INIT;
        e.textureView = v;
        return e;
    }

    // The depth pyramid for a w x h target: level 0 at full resolution, halving (rounded down) to 1 x 1.
    // Lazily created only when GPU occlusion culling runs (2M+ triangles).
    void ensure_hzb(uint32_t w, uint32_t h) {
        if (hzb_tex && hzb_w == w && hzb_h == h)
            return;
        hzb_w = w;
        hzb_h = h;
        hzb_levels = 1;
        while ((std::max(w, h) >> hzb_levels) > 0)
            ++hzb_levels;
        WGPUTextureDescriptor d = WGPU_TEXTURE_DESCRIPTOR_INIT;
        d.label = sv("adacpp.hzb");
        d.size = {w, h, 1};
        d.format = WGPUTextureFormat_R32Float;
        d.mipLevelCount = hzb_levels;
        d.usage = WGPUTextureUsage_StorageBinding | WGPUTextureUsage_TextureBinding;
        hzb_tex.reset(wgpuDeviceCreateTexture(device, &d));
        hzb_view.reset(wgpuTextureCreateView(hzb_tex.get(), nullptr));
        hzb_mips.clear();
        for (uint32_t l = 0; l < hzb_levels; ++l) {
            WGPUTextureViewDescriptor vd = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
            vd.baseMipLevel = l;
            vd.mipLevelCount = 1;
            hzb_mips.emplace_back(wgpuTextureCreateView(hzb_tex.get(), &vd));
        }
        hzb_init_bind =
            make_bind(target_samples > 1 ? cache->hzb_init_layout : cache->hzb_init_ss_layout,
                      {view_entry(depth_only_view.get()), view_entry(hzb_mips[0].get())}, "adacpp.hzb_init");
        hzb_reduce_binds.clear();
        for (uint32_t l = 1; l < hzb_levels; ++l)
            hzb_reduce_binds.push_back(make_bind(cache->hzb_reduce_layout,
                                                 {view_entry(hzb_mips[l - 1].get()), view_entry(hzb_mips[l].get())},
                                                 "adacpp.hzb"));
        cull_binds_dirty = true;
    }

    void create_cull_binds() {
        auto make = [&](const BufferRef &vis, const BufferRef &args, const char *label) {
            return make_bind(cache->cull_layout,
                             {buffer_entry(cull_frame_buf.get()), buffer_entry(instance_buf.get()),
                              buffer_entry(segstate_buf.get()), buffer_entry(items_buf.get()),
                              buffer_entry(history_buf.get()), buffer_entry(vis.get()), buffer_entry(args.get()),
                              buffer_entry(counters_buf.get()), view_entry(hzb_view.get())},
                             label);
        };
        cull_bind_early = make(vis_early_buf, args_early_buf, "adacpp.cull_early");
        cull_bind_late = make(vis_late_buf, args_late_buf, "adacpp.cull_late");
        cull_binds_dirty = false;
    }

    void bind_geometry(Geometry &g) {
        WGPUBindGroupEntry e[4] = {WGPU_BIND_GROUP_ENTRY_INIT, WGPU_BIND_GROUP_ENTRY_INIT, WGPU_BIND_GROUP_ENTRY_INIT,
                                   WGPU_BIND_GROUP_ENTRY_INIT};
        WGPUBuffer bufs[4] = {g.vtx.get(), g.has_colors ? g.colors.get() : dummy.get(),
                              g.has_morph ? g.morph.get() : dummy.get(), g.prim.get()};
        for (uint32_t i = 0; i < 4; ++i) {
            e[i].binding = i;
            e[i].buffer = bufs[i];
            e[i].offset = 0;
            e[i].size = wgpuBufferGetSize(bufs[i]);
        }
        WGPUBindGroupDescriptor d = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
        d.label = sv("adacpp.geometry");
        d.layout = cache->geom_layout.get();
        d.entryCount = 4;
        d.entries = e;
        g.bind.reset(wgpuDeviceCreateBindGroup(device, &d));
    }

    // The cull records of a line geometry: one per kLineChunk consecutive segments of its index list `prim`
    // (the indices, then each index entry's segment id), bounding the chunk's vertices.
    static void build_line_chunks(GeometryCpu &g, const GeometryDesc &desc, const std::vector<uint32_t> &prim) {
        const uint32_t lines = g.list_count / 2;
        g.line_chunks.reserve((lines + kLineChunk - 1) / kLineChunk);
        for (uint32_t first = 0; first < lines; first += kLineChunk) {
            const uint32_t end = std::min(lines, first + kLineChunk) * 2;
            float lo[3] = {INFINITY, INFINITY, INFINITY}, hi[3] = {-INFINITY, -INFINITY, -INFINITY};
            ClusterCull cl{};
            cl.seg_first = UINT32_MAX;
            for (uint32_t i = first * 2; i < end; ++i) {
                const uint32_t v = std::min<uint32_t>(prim[i], g.vertex_count - 1);
                for (int k = 0; k < 3; ++k) {
                    lo[k] = std::min(lo[k], desc.positions[size_t(v) * 3 + k]);
                    hi[k] = std::max(hi[k], desc.positions[size_t(v) * 3 + k]);
                }
                if (desc.edge_faces) {
                    const float *d = desc.edge_faces + size_t(v) * 3;
                    cl.edge_extent = std::max(cl.edge_extent, std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]));
                }
                const uint32_t seg = prim[g.list_count + i];
                cl.seg_first = std::min(cl.seg_first, seg);
                cl.seg_last = std::max(cl.seg_last, seg);
            }
            float r2 = 0.0f;
            for (int k = 0; k < 3; ++k) {
                cl.center[k] = 0.5f * (lo[k] + hi[k]);
                r2 += 0.25f * (hi[k] - lo[k]) * (hi[k] - lo[k]);
            }
            cl.radius = std::sqrt(r2);
            cl.morph_extent = g.morph_extent;
            g.line_chunks.push_back(cl);
        }
    }

    // Vertices a segment of this line instance is drawn with: see Drawer::list.
    static uint32_t line_verts(const Instance &inst, const Geometry &g) {
        if (g.edge_faces)
            return inst.desc.line_width > 1.0f ? 12u : 2u; // vs_edge_culled / vs_edge_line_culled
        return inst.desc.line_width > 1.0f ? 6u : 2u;
    }

    // Whether the GPU culling draws this line instance, chunk by chunk through the visible list: the opaque
    // lines of the main pass. The others are few and short (overlays, a ground grid) and are drawn whole.
    // Neither are lines so many that a chunk's first vertex would not fit the draw's 32 bits.
    // Whether the chunks of a culled edge instance that are small on screen are drawn as plain lines: the
    // strips of vs_edge are a pixel wide, as a line is.
    static bool edge_far(const Instance &inst, const Geometry &g) {
        return g.edge_faces && !(inst.desc.line_width > 1.0f); // as the cull shader's edge_far: NaN is not wide
    }

    bool line_culled(const Instance &inst, const Geometry &g) const {
        if (g.line_chunks.empty() || (inst.desc.flags & (kTransparent | kOnTop | kUnderlay | kDepthOffset)))
            return false;
        return (uint64_t(inst.vis_base) + g.line_chunks.size()) * kLineChunk * line_verts(inst, g) <= UINT32_MAX;
    }

    // Build the cluster records + vertex lists + packed triangles for one triangle geometry.
    static void build_clusters(GeometryCpu &g, const GeometryDesc &desc, const std::vector<uint32_t> &indices,
                               std::vector<uint32_t> &prim) {
        const float *pos = desc.positions;
        const size_t nv = desc.vertex_count;

        // The segment of every triangle: clusters may span several (small) segments, so hiding and
        // per-object colour are resolved per triangle.
        const size_t tri_total = indices.size() / 3;
        std::vector<uint32_t> tri_segment(tri_total, 0);
        for (uint32_t s = 0; s < g.segments.size(); ++s) {
            const Range r = g.segments[s];
            for (size_t t = r.start / 3; t < (size_t(r.start) + r.count) / 3 && t < tri_total; ++t)
                tri_segment[t] = s;
        }

        // Batches: runs of consecutive segments of at least kBatchTriangles (a large segment is a batch on
        // its own). Clustering a batch instead of each segment keeps clusters full on models of many tiny
        // objects (beams average ~20 triangles), where per-segment clusters were ~17% occupied.
        std::vector<Range> batches;
        for (const Range r : g.segments) {
            if (r.count < 3)
                continue;
            const bool contiguous = !batches.empty() && batches.back().start + batches.back().count == r.start;
            if (contiguous && batches.back().count / 3 < kBatchTriangles)
                batches.back().count += r.count;
            else
                batches.push_back(r);
        }

        std::vector<uint32_t> all_vertices, all_triangles; // per triangle: packed, original index, segment
        std::vector<meshopt_Meshlet> meshlets;
        std::vector<unsigned int> mv;
        std::vector<unsigned char> mt;
        // Open-addressed: per slot a triangle of the batch, or none.
        std::vector<uint32_t> tri_lookup;
        int tri_bits = 4;
        for (const Range r : batches) {
            const unsigned int *idx = indices.data() + r.start;
            const size_t count = r.count - r.count % 3;
            // Meshlet building reorders triangles; remember where each came from (picking, segment).
            {
                tri_bits = 4; // the table: twice the triangles, a power of two
                while ((size_t(1) << tri_bits) < count / 3 * 2)
                    ++tri_bits;
                tri_lookup.assign(size_t(1) << tri_bits, UINT32_MAX);
                for (uint32_t t = 0; t < count / 3; ++t) {
                    const TriKey key = tri_key(idx[t * 3], idx[t * 3 + 1], idx[t * 3 + 2]);
                    size_t at = size_t(TriKeyHash{}(key) >> (64 - tri_bits));
                    // The first of equal triangles keeps the slot.
                    while (tri_lookup[at] != UINT32_MAX) {
                        const uint32_t o = tri_lookup[at];
                        if (tri_key(idx[o * 3], idx[o * 3 + 1], idx[o * 3 + 2]) == key)
                            break;
                        at = (at + 1) & (tri_lookup.size() - 1);
                    }
                    if (tri_lookup[at] == UINT32_MAX)
                        tri_lookup[at] = t;
                }
            }
            const size_t max_m = meshopt_buildMeshletsBound(count, kClusterMaxVertices, kClusterMinTriangles);
            meshlets.resize(max_m);
            mv.resize(max_m * kClusterMaxVertices);
            mt.resize(max_m * kClusterMaxTriangles * 3);
            // Spatial builder: compact clusters whatever the triangle order, so frustum culling stays
            // precise when a batch spans many objects (the order-based scan builder made clusters that
            // joined distant objects: 3x more triangles drawn in a close-up).
            size_t n = meshopt_buildMeshletsSpatial(meshlets.data(), mv.data(), mt.data(), idx, count, pos, nv,
                                                    sizeof(float) * 3, kClusterMaxVertices, kClusterMinTriangles,
                                                    kClusterMaxTriangles, 0.5f);
            for (size_t m = 0; m < n; ++m) {
                const meshopt_Meshlet &ml = meshlets[m];
                meshopt_Bounds b = meshopt_computeMeshletBounds(&mv[ml.vertex_offset], &mt[ml.triangle_offset],
                                                                ml.triangle_count, pos, nv, sizeof(float) * 3);
                ClusterCull c{};
                for (int k = 0; k < 3; ++k) {
                    c.center[k] = b.center[k];
                    c.axis[k] = b.cone_axis[k];
                }
                c.radius = b.radius;
                c.cutoff = b.cone_cutoff;
                c.triangles = ml.triangle_count;
                c.seg_first = UINT32_MAX;
                c.seg_last = 0;
                if (desc.morph) {
                    float ext = 0.0f;
                    for (uint32_t v = 0; v < ml.vertex_count; ++v) {
                        const size_t vi = mv[ml.vertex_offset + v];
                        float d2 = 0.0f;
                        for (int k = 0; k < 3; ++k) {
                            float d = desc.morph[vi * 3 + k];
                            d2 += d * d;
                        }
                        ext = std::max(ext, d2);
                    }
                    c.morph_extent = std::sqrt(ext);
                }
                // GPU record: vertex offset / triangle offset are patched once the sections are laid out.
                prim.push_back(uint32_t(all_vertices.size()));
                prim.push_back(uint32_t(all_triangles.size()));
                prim.push_back(ml.triangle_count);
                prim.push_back(0);
                for (uint32_t v = 0; v < ml.vertex_count; ++v)
                    all_vertices.push_back(mv[ml.vertex_offset + v]);
                const unsigned int *mvp = &mv[ml.vertex_offset];
                for (uint32_t t = 0; t < ml.triangle_count; ++t) {
                    const unsigned char *tri = &mt[ml.triangle_offset + t * 3];
                    const TriKey key = tri_key(mvp[tri[0]], mvp[tri[1]], mvp[tri[2]]);
                    size_t at = size_t(TriKeyHash{}(key) >> (64 - tri_bits));
                    uint32_t orig = 0xFFFFFFFFu;
                    while (tri_lookup[at] != UINT32_MAX) {
                        const uint32_t o = tri_lookup[at];
                        if (tri_key(idx[o * 3], idx[o * 3 + 1], idx[o * 3 + 2]) == key) {
                            orig = uint32_t(r.start / 3) + o;
                            break;
                        }
                        at = (at + 1) & (tri_lookup.size() - 1);
                    }
                    const uint32_t seg = orig < tri_total ? tri_segment[orig] : tri_segment[r.start / 3];
                    all_triangles.push_back(uint32_t(tri[0]) | (uint32_t(tri[1]) << 8) | (uint32_t(tri[2]) << 16));
                    all_triangles.push_back(orig);
                    all_triangles.push_back(seg);
                    c.seg_first = std::min(c.seg_first, seg);
                    c.seg_last = std::max(c.seg_last, seg);
                }
                g.clusters.push_back(c);
                g.triangles += ml.triangle_count;
            }
        }
        const uint32_t vbase = uint32_t(prim.size());
        const uint32_t tbase = vbase + uint32_t(all_vertices.size());
        for (size_t c = 0; c < g.clusters.size(); ++c) {
            prim[c * 4] += vbase;
            prim[c * 4 + 1] += tbase;
        }
        prim.insert(prim.end(), all_vertices.begin(), all_vertices.end());
        prim.insert(prim.end(), all_triangles.begin(), all_triangles.end());
    }

    // The CPU share of add_geometry: what `g` is, and the two buffers worked out from `desc` (the vertices
    // interleaved, the primitive data). Touches no device.
    static void prepare(GeometryCpu &g, const GeometryDesc &desc, std::vector<float> &vtx,
                        std::vector<uint32_t> &prim) {
        if (!desc.positions || desc.vertex_count == 0)
            throw std::invalid_argument("adacpp.render: geometry without positions");
        g.topology = desc.topology;
        g.vertex_count = uint32_t(desc.vertex_count);

        std::vector<uint32_t> indices;
        if (desc.indices) {
            indices.assign(desc.indices, desc.indices + desc.index_count);
        } else {
            indices.resize(desc.vertex_count);
            for (uint32_t i = 0; i < desc.vertex_count; ++i)
                indices[i] = i;
        }
        if (desc.segments && desc.segment_count) {
            for (size_t s = 0; s < desc.segment_count; ++s) {
                uint32_t start = desc.segments[s * 2], count = desc.segments[s * 2 + 1];
                start = std::min<uint32_t>(start, uint32_t(indices.size()));
                count = std::min<uint32_t>(count, uint32_t(indices.size()) - start);
                g.segments.push_back({start, count});
            }
        } else {
            g.segments.push_back({0, uint32_t(indices.size())});
        }

        // Interleaved position + normal; a zero normal tells the shader to derive a flat one.
        vtx.assign(desc.vertex_count * 6, 0.0f);
        float lo[3] = {INFINITY, INFINITY, INFINITY}, hi[3] = {-INFINITY, -INFINITY, -INFINITY};
        for (size_t v = 0; v < desc.vertex_count; ++v) {
            for (int k = 0; k < 3; ++k) {
                float p = desc.positions[v * 3 + k];
                vtx[v * 6 + k] = p;
                lo[k] = std::min(lo[k], p);
                hi[k] = std::max(hi[k], p);
                if (desc.normals)
                    vtx[v * 6 + 3 + k] = desc.normals[v * 3 + k];
            }
            // Lines have no normals: the distance along the line goes in that slot instead.
            if (desc.distances && desc.topology == Topology::Lines)
                vtx[v * 6 + 3] = desc.distances[v];
            // Or, for a surface's edges, the direction into one of their faces (see vs_edge).
            if (desc.edge_faces && desc.topology == Topology::Lines)
                std::copy(desc.edge_faces + v * 3, desc.edge_faces + v * 3 + 3, &vtx[v * 6 + 3]);
        }
        g.edge_faces = desc.edge_faces && desc.topology == Topology::Lines;
        if (desc.open_segments && desc.segment_count &&
            std::any_of(desc.open_segments, desc.open_segments + desc.segment_count, [](uint8_t o) { return o != 0; }))
            g.open_segments.assign(desc.open_segments, desc.open_segments + desc.segment_count);
        for (int k = 0; k < 3; ++k) {
            g.aabb[k] = lo[k];
            g.aabb[3 + k] = hi[k];
            g.sphere[k] = 0.5f * (lo[k] + hi[k]);
        }
        g.sphere[3] = 0.5f * std::sqrt((hi[0] - lo[0]) * (hi[0] - lo[0]) + (hi[1] - lo[1]) * (hi[1] - lo[1]) +
                                       (hi[2] - lo[2]) * (hi[2] - lo[2]));
        g.has_colors = desc.colors != nullptr;
        if (desc.morph) {
            g.has_morph = true;
            float ext = 0.0f;
            for (size_t v = 0; v < desc.vertex_count; ++v) {
                float d2 = 0.0f;
                for (int k = 0; k < 3; ++k)
                    d2 += desc.morph[v * 3 + k] * desc.morph[v * 3 + k];
                ext = std::max(ext, d2);
            }
            g.morph_extent = std::sqrt(ext);
        }

        if (desc.topology == Topology::Triangles) {
            build_clusters(g, desc, indices, prim);
        } else {
            // Index list, then the segment of each index entry (vs_list reads it to drop hidden segments).
            g.list_count = uint32_t(indices.size());
            prim = std::move(indices);
            prim.resize(size_t(g.list_count) * 2, 0);
            for (uint32_t s = 0; s < g.segments.size(); ++s) {
                const Range r = g.segments[s];
                for (uint32_t i = r.start; i < r.start + r.count && i < g.list_count; ++i)
                    prim[g.list_count + i] = s;
            }
            // Then the plane the geometry lies in, if it is flat (normal xyz, 1; else all 0): what a kUnderlay
            // instance (a ground grid) is pushed back from by its depth slope, see underlay() in the shader.
            const auto plane = flat_plane(desc.positions, desc.vertex_count, double(g.sphere[3]) * 2.0);
            for (float v : plane)
                prim.push_back(std::bit_cast<uint32_t>(v));
            if (desc.topology == Topology::Lines)
                build_line_chunks(g, desc, prim);
        }
    }

    // The GPU share: the buffers of a prepared geometry (`colors` and `morph` null unless it has them), and its
    // place among the geometries.
    uint32_t commit(std::unique_ptr<Geometry> g, const float *vtx, const uint32_t *colors, const float *morph,
                    const uint32_t *prim, size_t prim_words) {
        g->vtx = upload(vtx, size_t(g->vertex_count) * 6 * sizeof(float), "adacpp.vtx");
        if (g->has_colors)
            g->colors = upload(colors, size_t(g->vertex_count) * sizeof(uint32_t), "adacpp.colors");
        if (g->has_morph)
            g->morph = upload(morph, size_t(g->vertex_count) * 3 * sizeof(float), "adacpp.morph");
        g->prim = upload(prim, prim_words * sizeof(uint32_t), "adacpp.prim");
        bind_geometry(*g);

        for (uint32_t id = 0; id < geometries.size(); ++id) {
            if (!geometries[id]) {
                geometries[id] = std::move(g);
                return id;
            }
        }
        geometries.push_back(std::move(g));
        return uint32_t(geometries.size() - 1);
    }

    uint32_t add_geometry(const GeometryDesc &desc) {
        auto g = std::make_unique<Geometry>();
        std::vector<float> vtx;
        std::vector<uint32_t> prim;
        prepare(*g, desc, vtx, prim);
        return commit(std::move(g), vtx.data(), desc.colors, desc.morph, prim.data(), prim.size());
    }

    static void prepare_bytes(const GeometryDesc &desc, std::vector<uint8_t> &out) {
        GeometryCpu g;
        std::vector<float> vtx;
        std::vector<uint32_t> prim;
        prepare(g, desc, vtx, prim);
        PreparedHeader h;
        h.topology = uint32_t(g.topology);
        h.vertex_count = g.vertex_count;
        h.list_count = g.list_count;
        h.has_colors = g.has_colors;
        h.has_morph = g.has_morph;
        h.edge_faces = g.edge_faces;
        h.clusters = uint32_t(g.clusters.size());
        h.line_chunks = uint32_t(g.line_chunks.size());
        h.segments = uint32_t(g.segments.size());
        h.open_segments = uint32_t(g.open_segments.size());
        h.prim_words = uint32_t(prim.size());
        std::copy(g.aabb, g.aabb + 6, h.aabb);
        std::copy(g.sphere, g.sphere + 4, h.sphere);
        h.morph_extent = g.morph_extent;
        h.triangles = g.triangles;
        const size_t at = out.size();
        out.reserve(at + sizeof h + (g.clusters.size() + g.line_chunks.size()) * sizeof(ClusterCull) +
                    g.segments.size() * sizeof(Range) + g.open_segments.size() + 16 +
                    (vtx.size() + prim.size() + size_t(g.vertex_count) * 4) * 4);
        put_words(out, &h, sizeof h);
        put_words(out, g.clusters.data(), g.clusters.size() * sizeof(ClusterCull));
        put_words(out, g.line_chunks.data(), g.line_chunks.size() * sizeof(ClusterCull));
        put_words(out, g.segments.data(), g.segments.size() * sizeof(Range));
        put_words(out, g.open_segments.data(), g.open_segments.size());
        put_words(out, vtx.data(), vtx.size() * sizeof(float));
        if (g.has_colors)
            put_words(out, desc.colors, size_t(g.vertex_count) * sizeof(uint32_t));
        if (g.has_morph)
            put_words(out, desc.morph, size_t(g.vertex_count) * 3 * sizeof(float));
        put_words(out, prim.data(), prim.size() * sizeof(uint32_t));
        out.resize((out.size() + 7) & ~size_t(7), 0); // the next record's 64 bit fields stay aligned
        const uint64_t bytes = out.size() - at;
        if (bytes > UINT32_MAX)
            throw std::length_error("adacpp.render: a prepared geometry over 4 GB");
        const uint32_t b = uint32_t(bytes);
        std::memcpy(out.data() + at + offsetof(PreparedHeader, bytes), &b, sizeof b);
    }

    uint32_t add_prepared(const uint8_t *bytes, size_t size, size_t *used) {
        PreparedHeader h;
        if (!bytes || size < sizeof h)
            throw std::invalid_argument("adacpp.render: not a prepared geometry");
        std::memcpy(&h, bytes, sizeof h);
        if (h.magic != kPreparedMagic || h.bytes > size || h.vertex_count == 0)
            throw std::invalid_argument("adacpp.render: not a prepared geometry of this build");
        // Everything the header counts lies inside the record.
        const auto words = [](uint64_t n) { return (n + 3) & ~uint64_t(3); };
        const uint64_t v = h.vertex_count;
        const uint64_t need = sizeof h + (uint64_t(h.clusters) + h.line_chunks) * sizeof(ClusterCull) +
                              uint64_t(h.segments) * sizeof(Range) + words(h.open_segments) + v * 24 +
                              (h.has_colors ? v * 4 : 0) + (h.has_morph ? v * 12 : 0) + uint64_t(h.prim_words) * 4;
        if (need > h.bytes || (reinterpret_cast<uintptr_t>(bytes) & 3))
            throw std::invalid_argument("adacpp.render: a prepared geometry cut short");
        auto g = std::make_unique<Geometry>();
        g->topology = Topology(h.topology);
        g->vertex_count = h.vertex_count;
        g->list_count = h.list_count;
        g->has_colors = h.has_colors != 0;
        g->has_morph = h.has_morph != 0;
        g->edge_faces = h.edge_faces != 0;
        std::copy(h.aabb, h.aabb + 6, g->aabb);
        std::copy(h.sphere, h.sphere + 4, g->sphere);
        g->morph_extent = h.morph_extent;
        g->triangles = h.triangles;
        const uint8_t *p = bytes + sizeof h;
        const auto take = [&p](void *to, size_t n) {
            if (n)
                std::memcpy(to, p, n);
            p += (n + 3) & ~size_t(3);
        };
        g->clusters.resize(h.clusters);
        take(g->clusters.data(), h.clusters * sizeof(ClusterCull));
        g->line_chunks.resize(h.line_chunks);
        take(g->line_chunks.data(), h.line_chunks * sizeof(ClusterCull));
        g->segments.resize(h.segments);
        take(g->segments.data(), h.segments * sizeof(Range));
        g->open_segments.resize(h.open_segments);
        take(g->open_segments.data(), h.open_segments);
        // The buffers go to the GPU straight from the record.
        const auto *vtx = reinterpret_cast<const float *>(p);
        p += size_t(v) * 24;
        const auto *colors = reinterpret_cast<const uint32_t *>(p);
        p += g->has_colors ? size_t(v) * 4 : 0;
        const auto *morph = reinterpret_cast<const float *>(p);
        p += g->has_morph ? size_t(v) * 12 : 0;
        const auto *prim = reinterpret_cast<const uint32_t *>(p);
        if (used)
            *used = h.bytes;
        return commit(std::move(g), vtx, colors, morph, prim, h.prim_words);
    }

    Geometry &geometry(uint32_t id) {
        if (id >= geometries.size() || !geometries[id])
            throw std::out_of_range("adacpp.render: unknown geometry " + std::to_string(id));
        return *geometries[id];
    }
    Instance &instance(uint32_t id) {
        if (id >= instances.size() || !instances[id])
            throw std::out_of_range("adacpp.render: unknown instance " + std::to_string(id));
        return *instances[id];
    }

    void ensure_targets(uint32_t w, uint32_t h) {
        // The ocean draws between two passes over the same targets, which takes multisampled ones.
        const uint32_t want = ocean_on() ? Renderer::kSampleCount : samples;
        if (w == target_w && h == target_h && depth_tex && target_samples == want &&
            target_depth_format == depth_format && (want == 1 || msaa_tex))
            return;
        target_w = w;
        target_h = h;
        target_samples = want;
        target_depth_format = depth_format;
        auto make = [&](WGPUTextureFormat fmt, TextureRef &tex, TextureViewRef &view, const char *label) {
            WGPUTextureDescriptor d = WGPU_TEXTURE_DESCRIPTOR_INIT;
            d.label = sv(label);
            d.size = {w, h, 1};
            d.format = fmt;
            d.sampleCount = want;
            // Depth also feeds the occlusion pyramid when GPU culling is active.
            d.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding;
            tex.reset(wgpuDeviceCreateTexture(device, &d));
            view.reset(wgpuTextureCreateView(tex.get(), nullptr));
        };
        if (want > 1) {
            make(scene_format(), msaa_tex, msaa_view, "adacpp.msaa");
        } else {
            msaa_view.reset(); // single-sampled: drawn straight into the frame's target
            msaa_tex.reset();
        }
        make(depth_format, depth_tex, depth_view, "adacpp.depth");
        WGPUTextureViewDescriptor vd = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
        vd.aspect = WGPUTextureAspect_DepthOnly;
        depth_only_view.reset(wgpuTextureCreateView(depth_tex.get(), &vd));
        if (mode) {
            mode->scene_copy_tex.reset();
            mode->scene_copy_view.reset();
        }
        // HZB is lazily allocated in encode_gpu_culled() only when 2M+ triangles trigger GPU culling.
        hzb_tex.reset();
        hzb_view.reset();
        hzb_mips.clear();
        hzb_init_bind.reset();
        hzb_reduce_binds.clear();
        hzb_w = hzb_h = hzb_levels = 0;
        cull_binds_dirty = true;
    }

    bool grow_buffer(BufferRef &buf, size_t &cap, size_t need, WGPUBufferUsage usage, const char *label) {
        if (need <= cap && buf)
            return false;
        cap = std::max<size_t>(need + need / 2, 256);
        buf = make_buffer(cap, usage, label);
        return true;
    }

    void rebuild_structure() {
        scene_changed();
        order.clear();
        uint32_t seg_total = 0, vis_total = 0;
        uint64_t tris_total = 0;
        // Place triangle instances first so adding/removing line/point overlays never shifts any
        // triangle instance's gpu_index, seg_base, vis_base, GPU cull items, or occlusion history.
        for (auto &inst : instances) {
            if (!inst)
                continue;
            Geometry &g = geometry(inst->geometry);
            if (g.topology != Topology::Triangles)
                continue;
            inst->gpu_index = uint32_t(order.size());
            inst->seg_base = seg_total;
            inst->vis_base = vis_total;
            seg_total += uint32_t(g.segments.size());
            vis_total += uint32_t(g.clusters.size());
            tris_total += g.triangles;
            order.push_back(inst.get());
        }
        tri_inst_count = uint32_t(order.size());
        tri_item_count = vis_total;
        for (auto &inst : instances) {
            if (!inst)
                continue;
            Geometry &g = geometry(inst->geometry);
            if (g.topology == Topology::Triangles)
                continue;
            inst->gpu_index = uint32_t(order.size());
            inst->seg_base = seg_total;
            inst->vis_base = vis_total;
            seg_total += uint32_t(g.segments.size());
            vis_total += uint32_t(g.line_chunks.size());
            order.push_back(inst.get());
        }
        visible.resize(size_t(vis_total) * 2);

        const auto st = WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst;
        bool rebind = !frame_bind;
        rebind |= grow_buffer(instance_buf, instance_cap, order.size() * kInstanceBytes, st, "adacpp.instances");
        rebind |= grow_buffer(segstate_buf, segstate_cap, size_t(seg_total) * 8, st, "adacpp.segstate");
        rebind |= grow_buffer(visible_buf, visible_cap, size_t(vis_total) * 8, st, "adacpp.visible");
        if (rebind) {
            frame_bind = make_scene_bind(frame_buf.get(), visible_buf.get(), "adacpp.frame");
            pick_frame_bind.reset(); // lazily recreated if/when pick() runs
            for (auto &cb : cap_binds)
                cb.reset(); // lazily recreated if/when caps draw
            if (mode)
                mode->drop_scene_binds();
            if (vis_early_buf)
                frame_bind_early = make_scene_bind(frame_buf.get(), vis_early_buf.get(), "adacpp.frame_early");
            if (vis_late_buf)
                frame_bind_late = make_scene_bind(frame_buf.get(), vis_late_buf.get(), "adacpp.frame_late");
            cull_binds_dirty = true;
        }

        item_count = vis_total;
        line_items_dirty = true;
        scene_triangles = tris_total;
        if (tri_structure_dirty) {
            gpu_cull_dirty = true;
            tri_structure_dirty = false;
        }
        structure_dirty = false;
        instances_dirty = true;
        instances_all_dirty = true;
        segstate_dirty = true;
        segstate_all_dirty = true;
        opaque_order_dirty = true;
    }

    // Lazily allocate & populate GPU-culling buffers only on scenes that actually run GPU culling (>= 2M tris).
    void ensure_gpu_cull_data() {
        cache->ensure_cull();
        if (!cull_frame_buf)
            cull_frame_buf =
                make_buffer(kCullFrameBytes, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst, "adacpp.cull_frame");
        if (!counters_buf)
            counters_buf =
                make_buffer(kCounters * 4, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc,
                            "adacpp.cull_counters");
        if (!gpu_cull_dirty && !line_items_dirty && items_buf)
            return;

        // A buffer that grows is a new one: what it held (the items, last frame's visibility) is gone, so
        // everything is written again. Otherwise only what changed is: every triangle item when a triangle
        // instance came or went, and the items of the line instances that moved (an overlay added or removed
        // must not cost the triangles their occlusion history, nor the model's edges an upload).
        const auto st = WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst;
        const auto args_usage = st | WGPUBufferUsage_Indirect;
        bool rebind = !frame_bind_early || !frame_bind_late;
        bool lost = grow_buffer(items_buf, items_cap, size_t(item_count) * kItemWords * 4, st, "adacpp.cull_items");
        lost |= grow_buffer(history_buf, history_cap, size_t(item_count) * 4, st, "adacpp.cull_history");
        rebind |= lost;
        if (grow_buffer(vis_late_buf, vis_gpu_cap, size_t(item_count) * 8, st, "adacpp.visible_late")) {
            vis_early_buf = make_buffer(vis_gpu_cap, st, "adacpp.visible_early");
            rebind = true;
        }
        // Two sets of arguments an instance: its draw, and an edge instance's far chunks (edge_far).
        if (grow_buffer(args_late_buf, args_cap, order.size() * 32, args_usage, "adacpp.args_late")) {
            args_early_buf = make_buffer(args_cap, args_usage, "adacpp.args_early");
            rebind = true;
        }
        if (rebind) {
            frame_bind_early = make_scene_bind(frame_buf.get(), vis_early_buf.get(), "adacpp.frame_early");
            frame_bind_late = make_scene_bind(frame_buf.get(), vis_late_buf.get(), "adacpp.frame_late");
            cull_binds_dirty = true;
        }

        const auto pack = [](uint32_t *rec, const ClusterCull &cl, uint32_t instance, uint32_t index, uint32_t line) {
            const float f[9] = {cl.center[0], cl.center[1], cl.center[2], cl.radius, cl.morph_extent,
                                cl.axis[0],   cl.axis[1],   cl.axis[2],   cl.cutoff};
            std::memcpy(rec, f, 16);
            std::memcpy(rec + 4, f + 5, 16);
            std::memcpy(rec + 8, f + 4, 4);
            rec[9] = instance;
            rec[10] = index;
            rec[11] = cl.triangles;
            rec[12] = cl.seg_first;
            rec[13] = cl.seg_last;
            rec[14] = line;
            std::memcpy(rec + 15, &cl.edge_extent, 4);
        };
        if (gpu_cull_dirty || lost) {
            std::vector<uint32_t> items(size_t(tri_item_count) * kItemWords, 0);
            args_template.assign(size_t(tri_inst_count) * 4, 0);
            for (uint32_t i = 0; i < tri_inst_count; ++i) {
                Instance *inst = order[i];
                const Geometry &g = geometry(inst->geometry);
                uint32_t *a = args_template.data() + inst->gpu_index * 4;
                a[1] = 1;
                a[2] = inst->vis_base * kClusterMaxTriangles * 3;
                for (uint32_t c = 0; c < g.clusters.size(); ++c)
                    pack(items.data() + size_t(inst->vis_base + c) * kItemWords, g.clusters[c], inst->gpu_index, c, 0);
            }
            if (!items.empty())
                wgpuQueueWriteBuffer(queue, items_buf.get(), 0, items.data(), items.size() * 4);
            if (item_count > 0) {
                const std::vector<uint32_t> zeros(item_count, 0);
                wgpuQueueWriteBuffer(queue, history_buf.get(), 0, zeros.data(), zeros.size() * 4);
            }
        }
        std::vector<uint32_t> items;
        for (size_t i = tri_inst_count; i < order.size(); ++i) {
            Instance *inst = order[i];
            const Geometry &g = geometry(inst->geometry);
            if (g.line_chunks.empty())
                continue;
            if (!lost && inst->items_base == inst->vis_base && inst->items_index == inst->gpu_index &&
                inst->items_geometry == inst->geometry)
                continue;
            items.assign(g.line_chunks.size() * kItemWords, 0);
            for (uint32_t c = 0; c < g.line_chunks.size(); ++c)
                pack(items.data() + size_t(c) * kItemWords, g.line_chunks[c], inst->gpu_index, c, 1);
            wgpuQueueWriteBuffer(queue, items_buf.get(), uint64_t(inst->vis_base) * kItemWords * 4, items.data(),
                                 items.size() * 4);
            inst->items_base = inst->vis_base;
            inst->items_index = inst->gpu_index;
            inst->items_geometry = inst->geometry;
        }
        gpu_cull_dirty = false;
        line_items_dirty = false;
    }

    // This frame's indirect draw arguments before the culling counts into them: the triangle instances' (set
    // with their items) and the culled line instances', whose first vertex follows how they are drawn now.
    void write_args_template() {
        args_template.resize(order.size() * 8);
        std::fill(args_template.begin() + order.size() * 4, args_template.end(), 0u);
        for (size_t i = tri_inst_count; i < order.size(); ++i) {
            const Instance *inst = order[i];
            const Geometry &g = geometry(inst->geometry);
            uint32_t *a = args_template.data() + size_t(inst->gpu_index) * 4;
            const bool culled = line_culled(*inst, g);
            a[0] = 0;
            a[1] = culled ? 1 : 0;
            a[2] = culled ? inst->vis_base * kLineChunk * line_verts(*inst, g) : 0;
            a[3] = 0;
            if (culled && edge_far(*inst, g)) {
                // The far chunks fill the instance's slots from the last one down: the culling takes its
                // slots off this first vertex.
                uint32_t *f = args_template.data() + (order.size() + inst->gpu_index) * 4;
                f[1] = 1;
                f[2] = uint32_t((inst->vis_base + g.line_chunks.size()) * kLineChunk * 2);
            }
        }
        if (args_template.empty())
            return;
        wgpuQueueWriteBuffer(queue, args_early_buf.get(), 0, args_template.data(), args_template.size() * 4);
        wgpuQueueWriteBuffer(queue, args_late_buf.get(), 0, args_template.data(), args_template.size() * 4);
    }

    void pack_instance(Instance *inst, uint32_t *rec) {
        const Geometry &g = geometry(inst->geometry);
        std::memset(rec, 0, kInstanceBytes);
        std::memcpy(rec, placed(*inst).data(), 64);
        std::memcpy(rec + 16, inst->desc.color.data(), 16);
        uint32_t flags = inst->desc.flags;
        if (g.has_morph && inst->desc.morph_influence != 0.0f)
            flags |= kHasMorph;
        if (inst->any_seg_hidden)
            flags |= kAnySegHidden;
        if (g.topology != Topology::Triangles)
            flags |= kUnlit;
        if (!g.has_colors)
            flags &= ~uint32_t(kVertexColors);
        if (!(flags & kVertexColors))
            flags &= ~uint32_t(kVertexColorsSrgb);
        if (cone_exact(*inst, g))
            flags |= kConeOk;
        if (line_culled(*inst, g))
            flags |= kLineCulled;
        if (g.edge_faces)
            flags |= kLineEdge;
        if (inst->afloat)
            flags |= uint32_t(inst->floating) << kFloatingShift;
        rec[20] = flags;
        rec[21] = inst->seg_base;
        std::memcpy(rec + 22, &inst->desc.morph_influence, 4);
        rec[23] = inst->vis_base;
        float material[3] = {inst->desc.metalness, inst->desc.roughness, inst->desc.specular ? 1.0f : 0.0f};
        if (g.topology != Topology::Triangles) {
            material[0] = inst->desc.line_width;
            if (g.topology == Topology::Points)
                rec[20] |= kPoints;
            if (g.topology == Topology::Lines && inst->desc.dash > 0.0f) {
                material[1] = inst->desc.dash;
                material[2] = std::max(inst->desc.gap, 0.0f);
                rec[20] |= kDashed;
            }
        }
        std::memcpy(rec + 24, material, 12);
        rec[27] = g.list_count;                // lines/points: where the per-index segment ids start in `prim`
        if (g.topology == Topology::Triangles) // triangles have no list: InstanceDesc::depth_reach instead
            std::memcpy(rec + 27, &inst->desc.depth_reach, 4);
        float sphere[4];
        sphere[3] = world_sphere(*inst, sphere);
        std::memcpy(rec + 28, sphere, 16);
        std::memcpy(rec + 32, inst->desc.emissive.data(), 12);
        rec[35] = ramp_slot(inst->desc.emissive_ramp);
        inst->has_emissive = inst->desc.emissive[0] > 0.0f || inst->desc.emissive[1] > 0.0f ||
                             inst->desc.emissive[2] > 0.0f || rec[35] != 0;
        inst->inst_dirty = false;
    }

    void upload_instances() {
        scene_changed();
        constexpr size_t words = kInstanceBytes / 4;
        if (instances_all_dirty) {
            upload_scratch.resize(order.size() * words);
            for (Instance *inst : order)
                pack_instance(inst, upload_scratch.data() + inst->gpu_index * words);
            if (!upload_scratch.empty())
                wgpuQueueWriteBuffer(queue, instance_buf.get(), 0, upload_scratch.data(), upload_scratch.size() * 4);
            instances_all_dirty = false;
        } else {
            upload_dirty_instances();
        }
        any_emissive = false;
        for (Instance *inst : order)
            any_emissive |= inst->has_emissive;
        instances_dirty = false;
    }

    // Sub-range dirty upload: coalesce contiguous dirty runs in GPU order.
    void upload_dirty_instances() {
        constexpr size_t words = kInstanceBytes / 4;
        size_t i = 0;
        while (i < order.size()) {
            if (!order[i]->inst_dirty) {
                ++i;
                continue;
            }
            const size_t start = i;
            while (i < order.size() && order[i]->inst_dirty)
                ++i;
            const size_t count = i - start;
            upload_scratch.resize(count * words);
            for (size_t k = 0; k < count; ++k)
                pack_instance(order[start + k], upload_scratch.data() + k * words);
            wgpuQueueWriteBuffer(queue, instance_buf.get(), uint64_t(start) * kInstanceBytes, upload_scratch.data(),
                                 count * kInstanceBytes);
        }
    }

    // How the waves move each of the floating structures, from where its triangles go through the still water.
    void rebuild_bodies() {
        mode->bodies_dirty = false;
        mode->reach = {};
        const float level = ocean_desc.level_z;
        for (uint32_t group = 1; group <= Renderer::kMaxFloatingGroups; ++group) {
            auto &body = mode->bodies[group - 1];
            body.response = {};
            std::array<float, 6> b{INFINITY, INFINITY, INFINITY, -INFINITY, -INFINITY, -INFINITY};
            std::vector<std::array<float, 3>> wet; // x, y, weight
            for (const Instance *inst : order) {
                const Geometry &g = geometry(inst->geometry);
                if (inst->floating != group || !is_opaque(*inst) || g.topology != Topology::Triangles)
                    continue;
                const Mat4 &m = inst->desc.model;
                grow_box(b, g.aabb, m);
                const float scale = std::cbrt(std::fabs(det3(m)));
                for (const ClusterCull &c : g.clusters) {
                    float p[3];
                    for (int k = 0; k < 3; ++k)
                        p[k] = m[k] * c.center[0] + m[4 + k] * c.center[1] + m[8 + k] * c.center[2] + m[12 + k];
                    const float dz = p[2] - level, r = c.radius * scale;
                    if (std::fabs(dz) < r)
                        wet.push_back({p[0], p[1], std::sqrt(r * r - dz * dz)});
                }
            }
            if (b[0] > b[3] || b[2] >= level)
                continue; // there is none, or it does not reach the water
            fx::FloatingBody at;
            at.draft = level - b[2];
            at.points = gathered(wet, b);
            if (at.points.empty()) // nothing goes through the surface: all of it is under water
                at.points = {{b[0], b[1], 1}, {b[3], b[1], 1}, {b[0], b[4], 1}, {b[3], b[4], 1}};
            body.response = fx::floating_response(at, mode->ocean->waves());
            body.box = b;

            // 3.5 standard deviations: a wave train this long hardly ever has more.
            double heave = 0, sx = 0, sy = 0;
            for (const auto &t : body.response.terms) {
                heave += double(t.heave_re) * t.heave_re + double(t.heave_im) * t.heave_im;
                sx += double(t.sx_re) * t.sx_re + double(t.sx_im) * t.sx_im;
                sy += double(t.sy_re) * t.sy_re + double(t.sy_im) * t.sy_im;
            }
            const auto most = [&](double v) { return 3.5f * ocean_desc.motion * float(std::sqrt(0.5 * v)); };
            const float x = std::min(most(sx), 0.35f), y = std::min(most(sy), 0.35f);
            const float tall = std::max(std::fabs(b[5] - level), std::fabs(b[2] - level));
            const auto &c = body.response.center;
            const float wide[2] = {std::max(b[3] - c[0], c[0] - b[0]), std::max(b[4] - c[1], c[1] - b[1])};
            mode->reach[0] = std::max(mode->reach[0], x * tall);
            mode->reach[1] = std::max(mode->reach[1], y * tall);
            mode->reach[2] = std::max(mode->reach[2], most(heave) + x * wide[0] + y * wide[1]);
        }
    }

    // The points (x, y, weight) in each cell of a 12 x 12 grid over the box `b` as one.
    static std::vector<std::array<float, 3>> gathered(const std::vector<std::array<float, 3>> &points,
                                                      const std::array<float, 6> &b) {
        constexpr int kSide = 12;
        std::vector<std::array<double, 3>> cells(size_t(kSide) * kSide, {0, 0, 0});
        const auto cell = [&](float v, float lo, float hi) {
            return std::clamp(int((v - lo) / std::max(hi - lo, 1e-3f) * kSide), 0, kSide - 1);
        };
        for (const auto &p : points) {
            auto &c = cells[size_t(cell(p[1], b[1], b[4])) * kSide + size_t(cell(p[0], b[0], b[3]))];
            c[0] += double(p[0]) * p[2];
            c[1] += double(p[1]) * p[2];
            c[2] += p[2];
        }
        std::vector<std::array<float, 3>> out;
        for (const auto &c : cells)
            if (c[2] > 0.0)
                out.push_back({float(c[0] / c[2]), float(c[1] / c[2]), float(c[2])});
        return out;
    }

    // Where a floating structure is now: turned about the middle of its waterline, and lifted.
    void pose_body(Presentation::Body &body) const {
        const auto p = fx::floating_pose(body.response, time, ocean_desc.motion);
        // The shortest turn that takes the upright to the normal of the plane it lies in; by columns.
        const double z = 1.0 / std::sqrt(1.0 + double(p.slope_x) * p.slope_x + double(p.slope_y) * p.slope_y);
        const double x = -p.slope_x * z, y = -p.slope_y * z, k = 1.0 / (1.0 + z);
        const double r[9] = {1 - x * x * k, -x * y * k, -x, -x * y * k, 1 - y * y * k, -y, x, y, z};
        const double from[3] = {body.response.center[0], body.response.center[1], ocean_desc.level_z};
        const double to[3] = {from[0], from[1], from[2] + p.heave};
        body.pose = body.inverse = {};
        for (int i = 0; i < 3; ++i) {
            double there = to[i], back = from[i];
            for (int c = 0; c < 3; ++c) {
                body.pose[c * 4 + i] = float(r[c * 3 + i]);
                body.inverse[c * 4 + i] = float(r[i * 3 + c]);
                there -= r[c * 3 + i] * from[c];
                back -= r[i * 3 + c] * to[c];
            }
            body.pose[12 + i] = float(there);
            body.inverse[12 + i] = float(back);
        }
        body.pose[15] = body.inverse[15] = 1.0f;
    }

    // Puts the floating structures where the waves have them now, or back in their places without waves; returns
    // whether any instance is to be uploaded for it.
    bool pose_floating() {
        const bool any = std::any_of(order.begin(), order.end(), [](const Instance *i) { return i->floating != 0; });
        const bool on = any && ocean_on() && ocean_desc.motion > 0.0f;
        bool posed = false;
        if (mode)
            mode->moving = on;
        if (on) {
            const bool rebuild = mode->bodies_dirty || instances_dirty;
            if (rebuild)
                rebuild_bodies();
            posed = rebuild || mode->posed_time != time;
            mode->posed_time = time;
            for (auto &body : mode->bodies)
                if (posed && !body.response.terms.empty())
                    pose_body(body);
        } else if (mode) {
            mode->reach = {};
            mode->bodies_dirty = true;
        }
        bool moved = false;
        for (Instance *inst : order) {
            const bool afloat = on && inst->floating && !mode->bodies[inst->floating - 1].response.terms.empty();
            if (afloat ? !posed && inst->afloat : !inst->afloat)
                continue;
            inst->afloat = afloat;
            if (afloat)
                inst->placed = mul(mode->bodies[inst->floating - 1].pose, inst->desc.model);
            inst->inst_dirty = moved = true;
        }
        if (moved && mode)
            mode->water_shadow_dirty = true;
        return moved;
    }

    // What takes a point of a floating structure back to its place without waves, for the shader (rest_point).
    void write_floating(float *f) const {
        for (const auto &body : mode->bodies)
            for (int row = 0; row < 3; ++row)
                for (int c = 0; c < 4; ++c)
                    *f++ = body.inverse[c * 4 + row];
    }

    void rebuild_opaque_order() {
        opaque_tri_order.clear();
        opaque_tri_order.reserve(tri_inst_count);
        for (uint32_t i = 0; i < tri_inst_count; ++i) {
            Instance *inst = order[i];
            const Geometry &g = geometry(inst->geometry);
            if ((inst->desc.flags & (kHidden | kOnTop | kTransparent)) || g.clusters.empty())
                continue;
            opaque_tri_order.push_back(inst);
        }
        std::sort(opaque_tri_order.begin(), opaque_tri_order.end(), [](const Instance *a, const Instance *b) {
            const uint32_t pa = uint32_t(opaque_tri_pipe(a->desc.flags));
            const uint32_t pb = uint32_t(opaque_tri_pipe(b->desc.flags));
            if (pa != pb)
                return pa < pb;
            if (a->geometry != b->geometry)
                return a->geometry < b->geometry;
            return a->gpu_index < b->gpu_index;
        });
        opaque_order_dirty = false;
    }

    // Cone culling on the GPU tests in world space, which is exact only for single-sided, unmorphed geometry
    // under a rotation + uniform scale with positive determinant.
    static bool cone_exact(const Instance &inst, const Geometry &g) {
        if (inst.desc.flags & (kDoubleSided | kTransparent))
            return false;
        if (g.has_morph && inst.desc.morph_influence != 0.0f)
            return false;
        const Mat4 &m = inst.desc.model;
        if (det3(m) <= 0.0f)
            return false;
        float len[3];
        for (int c = 0; c < 3; ++c)
            len[c] = std::sqrt(m[c * 4] * m[c * 4] + m[c * 4 + 1] * m[c * 4 + 1] + m[c * 4 + 2] * m[c * 4 + 2]);
        const float tol = 1e-4f * len[0];
        return std::fabs(len[1] - len[0]) <= tol && std::fabs(len[2] - len[0]) <= tol;
    }

    // The instance's bounding sphere in world space: its centre into `c`, returns the radius.
    float world_sphere(const Instance &inst, float c[3]) const {
        const Geometry &g = *geometries[inst.geometry];
        const Mat4 &m = placed(inst);
        float scale = 0.0f;
        for (int k = 0; k < 3; ++k) {
            c[k] = m[k] * g.sphere[0] + m[4 + k] * g.sphere[1] + m[8 + k] * g.sphere[2] + m[12 + k];
            scale = std::max(scale, m[k * 4] * m[k * 4] + m[k * 4 + 1] * m[k * 4 + 1] + m[k * 4 + 2] * m[k * 4 + 2]);
        }
        float r = g.sphere[3];
        if (g.has_morph && inst.desc.morph_influence != 0.0f)
            r += std::fabs(inst.desc.morph_influence) * g.morph_extent;
        return r * std::sqrt(scale);
    }

    // The instance's bounding sphere is inside or crossing the frustum `planes` (world space).
    bool instance_in_view(const Instance &inst, const std::array<std::array<float, 4>, 6> &planes) const {
        float c[3];
        const float r = world_sphere(inst, c);
        for (const auto &p : planes)
            if (p[0] * c[0] + p[1] * c[1] + p[2] * c[2] + p[3] < -r)
                return false;
        return true;
    }

    // The GPU slot of emissive ramp `id` (0: none, or a ramp that is gone).
    uint32_t ramp_slot(uint32_t id) const {
        return id < ramps.size() && ramps[id] ? id + 1 : 0u;
    }

    void upload_ramps() {
        std::vector<float> data(kRampSlots * kRampBytes / 4, 0.0f);
        for (size_t id = 0; id < ramps.size(); ++id) {
            if (!ramps[id])
                continue;
            const EmissiveRampDesc &r = *ramps[id];
            float *o = data.data() + (id + 1) * (kRampBytes / 4);
            const float rec[12] = {r.hot_color[0],  r.hot_color[1],  r.hot_color[2],  r.hot_intensity,
                                   r.cool_color[0], r.cool_color[1], r.cool_color[2], r.cool_intensity,
                                   float(r.start),  r.duration,      r.curve,         0.0f};
            std::copy(rec, rec + 12, o);
        }
        wgpuQueueWriteBuffer(queue, ramps_buf.get(), 0, data.data(), data.size() * 4);
        ramps_dirty = false;
    }

    // The segments' own finish and steel material (kSegmentFinish, kSegmentMaterial) in an instance's segment states.
    void append_paint(const Instance &inst, uint32_t *states) const {
        const auto found = paint.find(inst.id);
        const SegmentPaint none;
        const SegmentPaint &p = found == paint.end() ? none : found->second;
        for (size_t s = 0; 2 * s + 1 < inst.segstate.size(); ++s) {
            uint32_t &flags = states[2 * s + 1];
            flags &= ~(kSegmentFinish | kSegmentMaterial | 0xffff0000u);
            if (s < p.finish.size() && p.finish[s])
                flags |= kSegmentFinish | (uint32_t(p.finish[s] - 1) << 24);
            // An index past the end of the table reads no slot of it: the segment is drawn as without a material.
            if (s < p.material.size() && p.material[s] && p.material[s] <= materials.size())
                flags |= kSegmentMaterial | (uint32_t(p.material[s] - 1) << 16);
        }
    }

    void append_segstate(Instance *inst, std::vector<uint32_t> &out) {
        const size_t at = out.size();
        out.insert(out.end(), inst->segstate.begin(), inst->segstate.end());
        const auto &open = geometry(inst->geometry).open_segments;
        // A segment's own emissive ramp in bits 8..15 of its flags (the shader's segstate contract), and whether
        // it is an open surface (SEGMENT_OPEN).
        for (size_t s = 0; 2 * s + 1 < inst->segstate.size(); ++s) {
            uint32_t &flags = out[at + 2 * s + 1];
            flags &= ~(0xff00u | kSegmentOpen);
            if (s < open.size() && open[s])
                flags |= kSegmentOpen;
            if (s < inst->seg_ramp.size() && inst->seg_ramp[s] && ramp_slot(inst->seg_ramp[s] - 1u))
                flags |= uint32_t(inst->seg_ramp[s]) << 8;
        }
        if (mode)
            append_paint(*inst, out.data() + at);
        inst->seg_dirty = false;
    }

    void upload_segstate() {
        scene_changed(); // a segment may have been hidden or shown
        if (segstate_all_dirty) {
            upload_scratch.clear();
            for (Instance *inst : order)
                append_segstate(inst, upload_scratch);
            if (!upload_scratch.empty())
                wgpuQueueWriteBuffer(queue, segstate_buf.get(), 0, upload_scratch.data(), upload_scratch.size() * 4);
            segstate_all_dirty = false;
        } else {
            size_t i = 0;
            while (i < order.size()) {
                if (!order[i]->seg_dirty) {
                    ++i;
                    continue;
                }
                const uint32_t run_seg_base = order[i]->seg_base;
                upload_scratch.clear();
                while (i < order.size() && order[i]->seg_dirty) {
                    append_segstate(order[i], upload_scratch);
                    ++i;
                }
                if (!upload_scratch.empty())
                    wgpuQueueWriteBuffer(queue, segstate_buf.get(), uint64_t(run_seg_base) * 8, upload_scratch.data(),
                                         upload_scratch.size() * 4);
            }
        }
        segstate_dirty = false;
    }

    // Cull one triangle instance's clusters contiguously into `visible` starting at `vis_cursor`.
    void cull(Instance &inst, const Mat4 &view_proj, const float cam_world[3], uint32_t &vis_cursor, RenderStats &st) {
        const Geometry &g = geometry(inst.geometry);
        const Mat4 &model = placed(inst);
        const Mat4 mvp = mul(view_proj, model);
        const auto planes = frustum_planes(mvp);
        const bool morph = g.has_morph && inst.desc.morph_influence != 0.0f;
        const float morph_scale = morph ? std::fabs(inst.desc.morph_influence) : 0.0f;

        // Whole-geometry sphere first: most instances are entirely in or out.
        bool all_inside = true;
        if (cull_frustum) {
            const float r = g.sphere[3] + morph_scale * g.morph_extent;
            for (const auto &p : planes) {
                float d = p[0] * g.sphere[0] + p[1] * g.sphere[1] + p[2] * g.sphere[2] + p[3];
                if (d < -r) {
                    inst.vis_count = 0;
                    return;
                }
                if (d < r)
                    all_inside = false;
            }
        }

        // A capped solid keeps its back-facing clusters: the stencil count needs every face.
        const bool cone = cull_cone && !ortho && !morph && !(inst.desc.flags & (kDoubleSided | kTransparent)) &&
                          det3(model) > 0.0f && !cap_source(inst, g);
        float cam[3] = {0, 0, 0};
        if (cone) {
            Mat4 inv;
            if (invert(model, inv)) {
                for (int k = 0; k < 3; ++k)
                    cam[k] =
                        inv[k] * cam_world[0] + inv[4 + k] * cam_world[1] + inv[8 + k] * cam_world[2] + inv[12 + k];
            }
        }
        // Precompute per-cluster hidden bit only when >= 1 segment is hidden and segstate changed.
        if (inst.any_seg_hidden && inst.cluster_hidden_dirty) {
            const uint32_t *seg = inst.segstate.data();
            inst.cluster_hidden.resize(g.clusters.size());
            for (uint32_t c = 0; c < g.clusters.size(); ++c) {
                const ClusterCull &cl = g.clusters[c];
                bool any_visible = false;
                for (uint32_t sg = cl.seg_first; sg <= cl.seg_last && !any_visible; ++sg)
                    any_visible = !(seg[sg * 2 + 1] & kSegmentHidden);
                inst.cluster_hidden[c] = any_visible ? 0 : 1;
            }
            inst.cluster_hidden_dirty = false;
        }
        const uint8_t *cl_hidden = inst.any_seg_hidden ? inst.cluster_hidden.data() : nullptr;
        inst.vis_draw_base = vis_cursor;
        uint32_t *out = visible.data() + size_t(vis_cursor) * 2;
        uint32_t n = 0;
        for (uint32_t c = 0; c < g.clusters.size(); ++c) {
            if (cl_hidden && cl_hidden[c])
                continue;
            const ClusterCull &cl = g.clusters[c];
            if (cull_frustum && !all_inside) {
                const float r = cl.radius + morph_scale * cl.morph_extent;
                bool out_of_view = false;
                for (const auto &p : planes) {
                    if (p[0] * cl.center[0] + p[1] * cl.center[1] + p[2] * cl.center[2] + p[3] < -r) {
                        out_of_view = true;
                        break;
                    }
                }
                if (out_of_view)
                    continue;
            }
            if (cone) {
                const float d[3] = {cl.center[0] - cam[0], cl.center[1] - cam[1], cl.center[2] - cam[2]};
                const float len = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                if (d[0] * cl.axis[0] + d[1] * cl.axis[1] + d[2] * cl.axis[2] >= cl.cutoff * len + cl.radius)
                    continue;
            }
            out[n * 2] = inst.gpu_index;
            out[n * 2 + 1] = c;
            ++n;
            st.triangles_drawn += cl.triangles;
        }
        inst.vis_count = n;
        vis_cursor += n;
        st.clusters_drawn += n;
    }

    // An OpenGL-convention projection (clip z in [-w, w], near at -w) into `proj`: z' = 0.5 w - 0.5 z, so
    // near -> w and far -> 0. In double: the perspective z row of a large near / far ratio is all but the w
    // row, and their difference is what places the far plane.
    void set_camera_gl(const float proj_gl[16]) {
        std::copy(proj_gl, proj_gl + 16, proj.begin());
        for (int c = 0; c < 4; ++c)
            proj[c * 4 + 2] = float(0.5 * double(proj_gl[c * 4 + 3]) - 0.5 * double(proj_gl[c * 4 + 2]));
    }
    Mat4 webgpu_proj() const {
        return proj;
    }
    Mat4 webgpu_view_proj() const {
        return mul(webgpu_proj(), view);
    }

    // World bounds of everything drawn (Renderer::bounds).
    const std::array<float, 6> &scene_bounds() const {
        if (!bounds_dirty)
            return cached_bounds;
        std::array<float, 6> b{INFINITY, INFINITY, INFINITY, -INFINITY, -INFINITY, -INFINITY};
        bool any = false;
        for (auto &inst : instances) {
            if (!inst || (inst->desc.flags & kHidden))
                continue;
            grow_box(b, geometries[inst->geometry]->aabb, inst->desc.model);
            any = true;
        }
        for (auto &quad : quads) {
            if (!quad || (quad->flags & kHidden))
                continue;
            const auto &m = quad->model;
            for (int corner = 0; corner < 4; ++corner) {
                const float x = (corner & 1) ? 0.5f : -0.5f, y = (corner & 2) ? 0.5f : -0.5f;
                for (int k = 0; k < 3; ++k) {
                    const float w = m[k] * x + m[4 + k] * y + m[12 + k];
                    b[k] = std::min(b[k], w);
                    b[3 + k] = std::max(b[3 + k], w);
                }
            }
            any = true;
        }
        if (!any)
            b.fill(0.0f);
        cached_bounds = b;
        bounds_dirty = false;
        if (mode)
            mode->solid_dirty = true;
        return cached_bounds;
    }

    // Grows the box `b` (min xyz, max xyz) by the box `aabb` under `m`.
    template <class Box> static void grow_box(std::array<float, 6> &b, const Box &aabb, const Mat4 &m) {
        for (int corner = 0; corner < 8; ++corner) {
            const float p[3] = {aabb[(corner & 1) ? 3 : 0], aabb[(corner & 2) ? 4 : 1], aabb[(corner & 4) ? 5 : 2]};
            for (int k = 0; k < 3; ++k) {
                const float w = m[k] * p[0] + m[4 + k] * p[1] + m[8 + k] * p[2] + m[12 + k];
                b[k] = std::min(b[k], w);
                b[3 + k] = std::max(b[3 + k], w);
            }
        }
    }

    // Drawn, and part of the opaque model: what casts a shadow, is mirrored in the sea and hollows its bed.
    static bool is_opaque(const Instance &inst) {
        return !(inst.desc.flags & (kHidden | kTransparent | kOnTop));
    }

    // World bounds of the opaque model alone: what the ocean measures itself by. Not the lines, points and quads,
    // for a ground grid or a label is not in the sea; all of it when there is no such instance.
    const std::array<float, 6> &solid_bounds() const {
        const auto &all = scene_bounds(); // says when they are old
        if (!mode->solid_dirty)
            return mode->solid;
        std::array<float, 6> s{INFINITY, INFINITY, INFINITY, -INFINITY, -INFINITY, -INFINITY}, standing = s;
        for (const auto &inst : instances) {
            if (!inst || !is_opaque(*inst))
                continue;
            const auto &g = *geometries[inst->geometry];
            if (g.topology != Topology::Triangles)
                continue;
            grow_box(s, g.aabb, inst->desc.model);
            if (!inst->floating)
                grow_box(standing, g.aabb, inst->desc.model);
        }
        mode->solid = s[0] <= s[3] ? s : all;
        mode->standing = standing;
        mode->solid_dirty = false;
        return mode->solid;
    }

    // The seabed: under what stands on it, and with nothing there well below what floats.
    float seabed_z() const {
        const auto &all = solid_bounds();
        const auto &standing = mode->standing;
        const bool stands = standing[0] <= standing[3] && standing[2] < ocean_desc.level_z - 2.0f;
        const float z = fx::ocean_seabed_z(ocean_desc, stands ? standing : all);
        const bool floats = std::any_of(order.begin(), order.end(), [](const Instance *i) { return i->floating; });
        if (stands || !floats || ocean_desc.water_depth > 0.0f)
            return z;
        return std::min(ocean_desc.level_z - kOceanDefaultDepth, all[2] - 10.0f);
    }

    std::array<float, 4> ocean_cut() const {
        std::array<float, 3> eye{};
        for (int i = 0; i < 3; ++i)
            eye[i] = -(view[i * 4 + 0] * view[12] + view[i * 4 + 1] * view[13] + view[i * 4 + 2] * view[14]);
        return fx::ocean_cut_plane(ocean_desc, solid_bounds(), eye, {-view[2], -view[6], -view[10]},
                                   {view[1], view[5], view[9]}, ortho);
    }

    // While it lives, the model is cut where the ocean's cutaway is (OceanDesc::cutaway_steel): one more
    // section plane, unless the host already uses them all.
    struct SteelCut {
        std::vector<float> &planes;
        const size_t before;
        explicit SteelCut(Impl &r) : planes(r.clip_planes), before(planes.size()) {
            if (!r.ocean_cuts_steel() || before / 4 >= kMaxClipPlanes)
                return;
            const auto c = r.ocean_cut();
            planes.insert(planes.end(), {-c[0], -c[1], 0.0f, -c[3]});
        }
        ~SteelCut() {
            planes.resize(before);
        }
        SteelCut(const SteelCut &) = delete;
        SteelCut &operator=(const SteelCut &) = delete;
    };
    detail::OceanView ocean_view(const float cam[3]) const {
        detail::OceanView v;
        std::copy(cam, cam + 3, v.eye.begin());
        v.forward = {-view[2], -view[6], -view[10]};
        v.ortho = ortho;
        // Without the camera's translation: a position relative to the camera keeps its precision however far
        // from the origin the model stands.
        Mat4 turn = view, inv{};
        turn[12] = turn[13] = turn[14] = 0.0f;
        if (invert(mul(webgpu_proj(), turn), inv))
            v.clip_to_rel = inv;
        v.half_width = proj[0] != 0.0f ? 1.0f / std::fabs(proj[0]) : 1.0f;
        v.half_height = proj[5] != 0.0f ? 1.0f / std::fabs(proj[5]) : 1.0f;
        v.pixels = float(target_h);
        const auto &b = solid_bounds();
        v.middle = {0.5f * (b[0] + b[3]), 0.5f * (b[1] + b[4])};
        v.seabed_z = seabed_z();
        v.cut = ocean_cut();
        v.box = b;
        for (int k = 0; k < 3; ++k) {
            v.box[k] -= mode->reach[k];
            v.box[3 + k] += mode->reach[k];
        }
        if (tri_inst_count == 0)
            v.box = {1, 1, 1, 0, 0, 0};
        fit_water_shadow(v);
        return v;
    }

    // The sun's orthographic view that just holds the whole model, wherever the camera is: what lies in the
    // model's shadow projects into it at any height of the sun. Not reversed, like the cascades below.
    void fit_water_shadow(detail::OceanView &v) const {
        const auto sun = fx::ocean_sun_direction(appearance.sun_elevation, appearance.sun_azimuth);
        v.shadow = ocean_desc.shadows && appearance.shadows && tri_inst_count > 0 && sun[2] > 0.0f;
        if (!v.shadow)
            return;
        const float flat = std::hypot(sun[0], sun[1]);
        const std::array<float, 3> right =
            flat > 1e-4f ? std::array<float, 3>{-sun[1] / flat, sun[0] / flat, 0.0f} : std::array<float, 3>{1, 0, 0};
        const std::array<float, 3> up{sun[1] * right[2] - sun[2] * right[1], sun[2] * right[0] - sun[0] * right[2],
                                      sun[0] * right[1] - sun[1] * right[0]};
        const std::array<float, 3> axes[3] = {right, up, {-sun[0], -sun[1], -sun[2]}};
        float lo[3], hi[3];
        for (int k = 0; k < 3; ++k) {
            lo[k] = hi[k] = 0.0f;
            for (int i = 0; i < 3; ++i) {
                const float a = axes[k][i] * v.box[i], b = axes[k][i] * v.box[3 + i];
                lo[k] += std::min(a, b);
                hi[k] += std::max(a, b);
            }
        }
        const float size = 1.04f * std::max({hi[0] - lo[0], hi[1] - lo[1], 0.1f});
        const float depth = 1.02f * std::max(hi[2] - lo[2], 0.1f);
        v.shadow_vp.fill(0.0f);
        for (int k = 0; k < 3; ++k) {
            const float scale = k < 2 ? 2.0f / size : 1.0f / depth;
            for (int i = 0; i < 3; ++i)
                v.shadow_vp[i * 4 + k] = axes[k][i] * scale;
            v.shadow_vp[12 + k] = -0.5f * (lo[k] + hi[k]) * scale + (k < 2 ? 0.0f : 0.5f);
        }
        v.shadow_vp[15] = 1.0f;
        v.shadow_size = size;
        v.shadow_depth = depth;
        v.shadow_strength = appearance.overcast ? 0.45f : 1.0f;
    }

    // The mode's frame block: `frame` as the normal view has it, lit by the sun instead of from the camera while the
    // appearance is realistic, and what the mode's shader has after it. `floor_z`: nothing below it is drawn (the
    // reflection's own frame).
    bool steel_gets_wet() const {
        return ocean_on() && appearance.realistic && ocean_desc.wetness > 0.0f;
    }

    // World xy the wet steel's map covers for what stands (0) and each floating group: min and size, or no size.
    std::array<float, 4> wet_box(uint32_t part) const {
        const auto afloat = [&](uint32_t p) { return mode->moving && !mode->bodies[p - 1].response.terms.empty(); };
        bool any = false;
        for (uint32_t p = 1; p < detail::Ocean::kWetParts; ++p)
            any = any || afloat(p);
        const auto &all = solid_bounds();
        const auto &b = part ? mode->bodies[part - 1].box : any ? mode->standing : all;
        if ((part && !afloat(part)) || !(b[0] <= b[3]) || !std::isfinite(b[3] - b[0]))
            return {};
        return {b[0] - 1.0f, b[1] - 1.0f, b[3] - b[0] + 2.0f, b[4] - b[1] + 2.0f};
    }

    void encode_wet(WGPUCommandEncoder enc) {
        if (!steel_gets_wet())
            return;
        std::array<detail::OceanWetPart, detail::Ocean::kWetParts> parts;
        const auto times = detail::Ocean::wet_times(time);
        for (uint32_t p = 0; p < parts.size(); ++p) {
            parts[p].box = wet_box(p);
            if (p == 0 || parts[p].box[2] <= 0.0f)
                continue;
            const auto &response = mode->bodies[p - 1].response;
            const auto plane = [&](double t) -> std::array<float, 3> {
                const auto pose = fx::floating_pose(response, t, ocean_desc.motion);
                return {pose.heave - pose.slope_x * response.center[0] - pose.slope_y * response.center[1],
                        pose.slope_x, pose.slope_y};
            };
            constexpr double kStep = 0.05;
            for (size_t s = 0; s < times.size(); ++s) {
                parts[p].planes[s] = plane(times[s]);
                const auto before = plane(times[s] - kStep), after = plane(times[s] + kStep);
                for (int k = 0; k < 3; ++k)
                    parts[p].rates[s][k] = (after[k] - before[k]) / float(2.0 * kStep);
            }
        }
        mode->ocean->encode_wet(enc, time, parts);
    }

    void write_wet(float *f) const {
        if (!steel_gets_wet())
            return;
        for (uint32_t p = 0; p < detail::Ocean::kWetParts; ++p, f += 4) {
            const auto b = wet_box(p);
            if (b[2] > 0.0f) {
                f[0] = b[0];
                f[1] = b[1];
                f[2] = 1.0f / b[2];
                f[3] = 1.0f / b[3];
            }
        }
        f[0] = ocean_desc.wetness;
        f[1] = ocean_desc.level_z;
        const auto span = mode->ocean->wet_span();
        f[2] = span[0];
        f[3] = 1.0f / (span[1] - span[0]);
    }

    void write_presentation_frame(WGPUBuffer buf, const float *frame, const float *floor_z = nullptr) {
        float f[kPresentationFrameBytes / 4] = {};
        std::memcpy(f, frame, kFrameBytes);
        const AppearanceDesc &a = appearance;
        if (a.realistic) {
            const auto sun = fx::ocean_sun_direction(a.sun_elevation, a.sun_azimuth);
            for (int k = 0; k < 3; ++k)
                f[20 + k] = -sun[k]; // frame.light_dir: the direction the light travels
        }
        const float tail[12] = {a.weathering_strength,
                                a.jitter_strength,
                                a.waterline_z,
                                a.realistic ? 1.0f : 0.0f,
                                a.sun_color[0],
                                a.sun_color[1],
                                a.sun_color[2],
                                a.overcast ? 1.0f : 0.0f,
                                a.orange_peel_strength,
                                floor_z ? 1.0f : 0.0f,
                                floor_z ? *floor_z : 0.0f,
                                0.0f};
        std::copy(tail, tail + 12, f + kFrameBytes / 4);
        write_floating(f + kFrameBytes / 4 + 12);
        write_wet(f + kFrameBytes / 4 + 12 + 12 * Renderer::kMaxFloatingGroups);
        if (sees_sky()) {
            const SkyGrid g = sky_grid();
            float *sky = f + kFrameBytes / 4 + 12 + 12 * Renderer::kMaxFloatingGroups + 20;
            for (int k = 0; k < 3; ++k) {
                sky[k] = g.min[k];
                sky[4 + k] = 1.0f / (float(g.cells[k]) * g.cell);
            }
            sky[3] = 1.3f * g.cell; // so that what the surface itself is in does not count
            sky[7] = std::clamp(1.5f - 0.125f * g.cell, 0.0f, 1.0f); // over cells as large as that it says little
        }
        wgpuQueueWriteBuffer(queue, buf, 0, f, sizeof(f));
    }

    // The Frame uniform for `view_proj` into `buf`; returns the camera position in `cam`. `cap_plane`: the
    // section plane a cap pass works on, + 1. `pick`: for the pick pass, whose 1 x 1 target is one pixel of
    // the image, so a pixel is the whole of clip space there.
    void write_frame(WGPUBuffer buf, const Mat4 &view_proj, float cam[3], uint32_t cap_plane = 0, bool pick = false,
                     const float *floor_z = nullptr) {
        float fwd[3];
        for (int i = 0; i < 3; ++i) {
            cam[i] = -(view[i * 4 + 0] * view[12] + view[i * 4 + 1] * view[13] + view[i * 4 + 2] * view[14]);
            fwd[i] = -view[i * 4 + 2];
        }
        float frame[kFrameBytes / 4] = {};
        std::memcpy(frame, view_proj.data(), 64);
        frame[16] = cam[0];
        frame[17] = cam[1];
        frame[18] = cam[2];
        frame[19] = ortho ? 0.0f : 1.0f;
        frame[20] = fwd[0];
        frame[21] = fwd[1];
        frame[22] = fwd[2];
        frame[23] = pick ? 0.0f : edge_min_px; // a pick's pixel is the whole of clip space: no telling sizes
        frame[24] = ambient;
        frame[25] = diffuse;
        frame[26] = pick ? 1.0f : float(std::max(target_w, 1u));
        frame[27] = pick ? 1.0f : float(std::max(target_h, 1u));
        // w: the main target's depth is 24-bit fixed point (the caps' fallback), for the underlay push.
        const uint32_t fixed_point = !pick && depth_format == kDepthStencilFallback ? 1u : 0u;
        const uint32_t clip_info[4] = {uint32_t(clip_planes.size() / 4), cap_plane, pick ? kPickPointPixels : 0u,
                                       fixed_point};
        std::memcpy(frame + 28, clip_info, sizeof(clip_info));
        std::copy(clip_planes.begin(), clip_planes.end(), frame + 32);
        std::copy(cap_color, cap_color + 4, frame + 56);
        write_effects(frame + 60);
        if (mode && !pick)
            return write_presentation_frame(buf, frame, floor_z);
        wgpuQueueWriteBuffer(queue, buf, 0, frame, sizeof(frame));
    }

    // The effects' part of the Frame uniform (from `fx` on): time, flags, environment rotation, point lights.
    void write_effects(float *f) const {
        if (!effects_in_use() && !hdr())
            return; // caller zero-initialized `frame`
        const bool ibl = env.enabled && environment->built();
        f[0] = float(time);
        f[1] = ibl ? std::max(env.intensity, 0.0f) : 0.0f;
        f[2] = environment->max_lod();
        uint32_t info[4] = {0, (hdr() ? kFxLinear : 0u) | (ibl ? kFxIbl : 0u), ramps_in_use() ? 1u : 0u, 0};
        // World -> environment frame: rows x, up, z, the azimuth turned by env.rotation about up.
        std::array<float, 3> up = env.up;
        float len = std::sqrt(up[0] * up[0] + up[1] * up[1] + up[2] * up[2]);
        if (!(len > 0.0f))
            up = {0, 0, 1}, len = 1.0f;
        for (float &v : up)
            v /= len;
        const std::array<float, 3> ref =
            std::fabs(up[1]) < 0.9f ? std::array<float, 3>{0, 1, 0} : std::array<float, 3>{1, 0, 0};
        auto cross = [](const std::array<float, 3> &a, const std::array<float, 3> &b) {
            return std::array<float, 3>{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                                        a[0] * b[1] - a[1] * b[0]};
        };
        std::array<float, 3> x0 = cross(ref, up);
        const float xl = std::sqrt(x0[0] * x0[0] + x0[1] * x0[1] + x0[2] * x0[2]);
        for (float &v : x0)
            v /= xl;
        const std::array<float, 3> z0 = cross(x0, up);
        const float c = std::cos(env.rotation), s = std::sin(env.rotation);
        for (int k = 0; k < 3; ++k) {
            f[8 + k] = c * x0[k] + s * z0[k];
            f[12 + k] = up[k];
            f[16 + k] = -s * x0[k] + c * z0[k];
        }
        // Point lights on now, flicker applied, the first Renderer::kMaxPointLights of them.
        float *l = f + 20;
        for (const auto &p : lights) {
            if (info[0] >= Renderer::kMaxPointLights)
                break;
            if (!p || !p->enabled || time < p->start || time > p->end)
                continue;
            const float k = p->intensity * fx::flicker_value(p->seed, time, p->flicker_rate, p->flicker);
            const float rec[8] = {p->position[0],  p->position[1],  p->position[2],  std::max(p->range, 0.0f),
                                  p->color[0] * k, p->color[1] * k, p->color[2] * k, p->decay};
            std::copy(rec, rec + 8, l + info[0] * 8);
            ++info[0];
        }
        std::memcpy(f + 4, info, sizeof(info));
    }

    // Whether anything drawn changes with time() now (see Renderer::animating).
    bool animating() const {
        if (ocean_on())
            return true;
        for (const auto &p : lights)
            if (p && p->enabled && p->flicker > 0.0f && time >= p->start && time <= p->end)
                return true;
        for (const auto &r : ramps)
            if (r && r->duration > 0.0f && time >= r->start && time <= r->start + r->duration)
                return true;
        for (const auto &e : emitters)
            if (e && detail::Particles::alive(*e, time))
                return true;
        return false;
    }

    // The colour the target is cleared to: the background, or in the HDR target the linear light the tone
    // mapping turns into it.
    std::array<float, 4> clear_value() const {
        if (!hdr())
            return {clear[0], clear[1], clear[2], clear[3]};
        const std::array<float, 6> key{clear[0],     clear[1], clear[2], clear[3], float(uint32_t(post.tone_mapping)),
                                       post.exposure};
        if (key != hdr_clear_key) {
            auto lin = [](float c) {
                c = std::clamp(c, 0.0f, 1.0f);
                return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
            };
            const auto x =
                fx::inverse_tone_map(post.tone_mapping, {lin(clear[0]), lin(clear[1]), lin(clear[2])}, post.exposure);
            hdr_clear = {x[0], x[1], x[2], clear[3]};
            hdr_clear_key = key;
        }
        return hdr_clear;
    }
    mutable std::array<float, 6> hdr_clear_key{-1, -1, -1, -1, -1, -1};
    mutable std::array<float, 4> hdr_clear{0, 0, 0, 1};

    struct PendingPick {
        Impl *impl = nullptr;
        std::shared_ptr<bool> alive;
        BufferRef readback;
        bool snap = true;
        std::vector<uint32_t> ids; // instance id by GPU index, as of the pick
        std::function<void(const PickResult &)> done;
    };

    void pick(uint32_t px, uint32_t py, uint32_t w, uint32_t h, std::function<void(const PickResult &)> done,
              bool snap) {
        if (w == 0 || h == 0 || px >= w || py >= h) {
            done(PickResult{});
            return;
        }
        if (structure_dirty)
            rebuild_structure();
        if (instances_dirty)
            upload_instances();
        if (segstate_dirty)
            upload_segstate();
        ensure_pick_targets(snap);

        // Pick matrix: scale + shift clip space so the clicked pixel fills the 1x1 target.
        const float cx = 2.0f * (float(px) + 0.5f) / float(w) - 1.0f;
        const float cy = 1.0f - 2.0f * (float(py) + 0.5f) / float(h);
        Mat4 pm{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
        pm[0] = float(w);
        pm[5] = float(h);
        pm[12] = -float(w) * cx;
        pm[13] = -float(h) * cy;
        const Mat4 view_proj = mul(pm, webgpu_view_proj());
        const SteelCut steel_cut(*this);
        float cam[3];
        write_frame(pick_frame_buf.get(), view_proj, cam, 0, true);

        RenderStats scratch;
        uint32_t vis_cursor = 0;
        for (uint32_t i = 0; i < tri_inst_count; ++i) {
            Instance *inst = order[i];
            inst->vis_count = 0;
            if (!(inst->desc.flags & (kHidden | kNoPick)))
                cull(*inst, view_proj, cam, vis_cursor, scratch);
        }
        // Upload only the clusters actually intersecting the 1x1 pick frustum.
        if (vis_cursor > 0)
            wgpuQueueWriteBuffer(queue, visible_buf.get(), 0, visible.data(), size_t(vis_cursor) * 8);

        WGPUCommandEncoderDescriptor ed = WGPU_COMMAND_ENCODER_DESCRIPTOR_INIT;
        WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(device, &ed);
        auto begin = [&](WGPUTextureView id, WGPUTextureView pos, const char *label) {
            WGPURenderPassColorAttachment ca[2] = {WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT,
                                                   WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT};
            ca[0].view = id;
            ca[1].view = pos;
            for (auto &a : ca) {
                a.loadOp = WGPULoadOp_Clear;
                a.storeOp = WGPUStoreOp_Store;
                a.clearValue = {0, 0, 0, 0};
            }
            WGPURenderPassDepthStencilAttachment da = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
            da.view = pick_depth_view.get();
            da.depthLoadOp = WGPULoadOp_Clear;
            da.depthStoreOp = WGPUStoreOp_Discard;
            da.depthClearValue = kDepthClear;
            WGPURenderPassDescriptor rp = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
            rp.label = sv(label);
            rp.colorAttachmentCount = 2;
            rp.colorAttachments = ca;
            rp.depthStencilAttachment = &da;
            WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(enc, &rp);
            wgpuRenderPassEncoderSetBindGroup(pass, 0, pick_frame_bind.get(), 0, nullptr);
            wgpuRenderPassEncoderSetBindGroup(pass, 2, environment->bind(), 0, nullptr);
            return pass;
        };
        // The pickable triangles, with `single` / `both` for one-sided / double-sided instances.
        auto triangles = [&](WGPURenderPassEncoder pass, PickPipe single_k, PickPipe both_k) {
            WGPURenderPipeline bound = nullptr;
            WGPUBindGroup bound_geom = nullptr;
            for (uint32_t i = 0; i < tri_inst_count; ++i) {
                Instance *inst = order[i];
                if (inst->vis_count == 0)
                    continue;
                const Geometry &g = geometry(inst->geometry);
                WGPURenderPipeline p =
                    cache->get_pick((inst->desc.flags & (kDoubleSided | kTransparent)) ? both_k : single_k);
                if (p != bound) {
                    wgpuRenderPassEncoderSetPipeline(pass, p);
                    bound = p;
                }
                if (g.bind.get() != bound_geom) {
                    wgpuRenderPassEncoderSetBindGroup(pass, 1, g.bind.get(), 0, nullptr);
                    bound_geom = g.bind.get();
                }
                wgpuRenderPassEncoderDraw(pass, inst->vis_count * kClusterMaxTriangles * 3, 1,
                                          inst->vis_draw_base * kClusterMaxTriangles * 3, 0);
            }
        };
        WGPURenderPassEncoder pass = begin(pick_id_view.get(), pick_pos_view.get(), "adacpp.pick");
        triangles(pass, PickPipe::Single, PickPipe::Double);
        // Points, as the squares they are drawn as (never smaller than kPickPointPixels), against the
        // triangles' depth.
        bool points_bound = false;
        for (size_t i = tri_inst_count; i < order.size(); ++i) {
            Instance *inst = order[i];
            const Geometry &g = geometry(inst->geometry);
            if (g.topology != Topology::Points || (inst->desc.flags & (kHidden | kNoPick)) || g.list_count == 0)
                continue;
            if (!points_bound) {
                wgpuRenderPassEncoderSetPipeline(pass, cache->get_pick(PickPipe::Points));
                points_bound = true;
            }
            wgpuRenderPassEncoderSetBindGroup(pass, 1, g.bind.get(), 0, nullptr);
            wgpuRenderPassEncoderDraw(pass, g.list_count * 6, 1, 0, inst->gpu_index);
        }
        wgpuRenderPassEncoderEnd(pass);
        wgpuRenderPassEncoderRelease(pass);
        if (snap && vis_cursor > 0) {
            // Optional 2nd pass: hit triangle's nearest corner and edge point for measurement/snapping.
            pass = begin(pick_corner_view.get(), pick_edge_view.get(), "adacpp.pick_corner");
            triangles(pass, PickPipe::CornerSingle, PickPipe::CornerDouble);
            wgpuRenderPassEncoderEnd(pass);
            wgpuRenderPassEncoderRelease(pass);
        }

        auto *pending = new PendingPick();
        pending->impl = this;
        pending->alive = alive;
        pending->snap = snap && vis_cursor > 0;
        pending->done = std::move(done);
        pending->ids.reserve(order.size());
        for (Instance *inst : order)
            pending->ids.push_back(inst->id);
        if (!pick_readback_pool.empty()) {
            pending->readback = std::move(pick_readback_pool.back());
            pick_readback_pool.pop_back();
        } else {
            pending->readback =
                make_buffer(kPickReadback, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead, "adacpp.pick_readback");
        }
        WGPUExtent3D one = {1, 1, 1};
        WGPUTexelCopyTextureInfo src = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
        WGPUTexelCopyBufferInfo dst = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
        dst.buffer = pending->readback.get();
        dst.layout.bytesPerRow = 256;
        dst.layout.rowsPerImage = 1;
        const uint32_t copy_count = pending->snap ? 4u : 2u;
        const WGPUTexture texels[4] = {pick_id_tex.get(), pick_pos_tex.get(), pick_corner_tex.get(),
                                       pick_edge_tex.get()};
        for (uint32_t k = 0; k < copy_count; ++k) {
            src.texture = texels[k];
            dst.layout.offset = k * 256;
            wgpuCommandEncoderCopyTextureToBuffer(enc, &src, &dst, &one);
        }
        WGPUCommandBufferDescriptor cd = WGPU_COMMAND_BUFFER_DESCRIPTOR_INIT;
        WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, &cd);
        wgpuQueueSubmit(queue, 1, &cmd);
        wgpuCommandBufferRelease(cmd);
        wgpuCommandEncoderRelease(enc);

        const size_t map_bytes = pending->snap ? kPickReadback : 2 * 256;
        WGPUBufferMapCallbackInfo cb = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
#ifdef __EMSCRIPTEN__
        cb.mode = WGPUCallbackMode_AllowSpontaneous;
#else
        cb.mode = WGPUCallbackMode_AllowProcessEvents;
#endif
        cb.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void *ud1, void *) {
            std::unique_ptr<PendingPick> p(static_cast<PendingPick *>(ud1));
            PickResult r;
            if (status == WGPUMapAsyncStatus_Success) {
                const size_t bytes_len = p->snap ? kPickReadback : 2 * 256;
                const auto *bytes =
                    static_cast<const uint8_t *>(wgpuBufferGetConstMappedRange(p->readback.get(), 0, bytes_len));
                uint32_t id[4], corner[4] = {0, 0, 0, 0};
                float pos[4], edge[4] = {0, 0, 0, 0};
                std::memcpy(id, bytes, 16);
                std::memcpy(pos, bytes + 256, 16);
                if (p->snap) {
                    std::memcpy(corner, bytes + 512, 16);
                    std::memcpy(edge, bytes + 768, 16);
                }
                wgpuBufferUnmap(p->readback.get());
                if (id[0] != 0 && id[0] - 1 < p->ids.size()) {
                    r.hit = true;
                    r.instance = p->ids[id[0] - 1];
                    r.triangle = id[1];
                    r.segment = id[2];
                    r.topology = id[3];
                    const bool triangle = p->snap && r.topology == uint32_t(Topology::Triangles) && corner[3] == 1;
                    for (int k = 0; k < 3; ++k) {
                        r.world[k] = pos[k];
                        r.vertex[k] = triangle ? std::bit_cast<float>(corner[k]) : pos[k];
                        r.edge[k] = triangle ? edge[k] : pos[k];
                    }
                }
                if (*p->alive && p->impl->pick_readback_pool.size() < 4)
                    p->impl->pick_readback_pool.push_back(std::move(p->readback));
            }
            p->done(r);
        };
        cb.userdata1 = pending;
        wgpuBufferMapAsync(pending->readback.get(), WGPUMapMode_Read, 0, map_bytes, cb);
    }

    // One render pass. `clear` starts from the background (else loads what an earlier pass left), `resolve`
    // ends the frame into `target`; `copy`: what a pass that does not end it resolves into as well (the ocean's).
    WGPURenderPassEncoder begin_pass(WGPUCommandEncoder enc, WGPUTextureView target, bool clear_targets, bool resolve,
                                     const char *label, WGPUTextureView copy = nullptr) {
        WGPURenderPassColorAttachment ca = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
        if (target_samples > 1) {
            ca.view = msaa_view.get();
            ca.resolveTarget = resolve ? target : copy;
            ca.storeOp = resolve ? WGPUStoreOp_Discard : WGPUStoreOp_Store;
        } else {
            ca.view = target; // single-sampled: the target itself, kept from pass to pass
            ca.storeOp = WGPUStoreOp_Store;
        }
        ca.loadOp = clear_targets ? WGPULoadOp_Clear : WGPULoadOp_Load;
        const auto cv = clear_value();
        ca.clearValue = {cv[0], cv[1], cv[2], cv[3]};
        WGPURenderPassDepthStencilAttachment da = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
        da.view = depth_view.get();
        da.depthLoadOp = clear_targets ? WGPULoadOp_Clear : WGPULoadOp_Load;
        da.depthStoreOp = resolve ? WGPUStoreOp_Discard : WGPUStoreOp_Store;
        da.depthClearValue = kDepthClear;
        if (has_stencil()) {
            // The caps leave the stencil zeroed and are all drawn within one pass: nothing to carry over.
            da.stencilLoadOp = WGPULoadOp_Clear;
            da.stencilStoreOp = WGPUStoreOp_Discard;
            da.stencilClearValue = 0;
        }
        WGPURenderPassDescriptor rp = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
        rp.label = sv(label);
        rp.colorAttachmentCount = 1;
        rp.colorAttachments = &ca;
        rp.depthStencilAttachment = &da;
        rp.timestampWrites = gpu_pass(label);
        WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(enc, &rp);
        wgpuRenderPassEncoderSetBindGroup(pass, 2, environment->bind(), 0, nullptr);
        if (mode)
            wgpuRenderPassEncoderSetBindGroup(pass, 3, mode->shadow_bind.get(), 0, nullptr);
        return pass;
    }

    void ensure_scene_copy() {
        if (mode->scene_copy_tex)
            return;
        WGPUTextureDescriptor d = WGPU_TEXTURE_DESCRIPTOR_INIT;
        d.label = sv("adacpp.scene_copy");
        d.size = {target_w, target_h, 1};
        d.format = scene_format();
        d.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding;
        mode->scene_copy_tex.reset(wgpuDeviceCreateTexture(device, &d));
        mode->scene_copy_view.reset(wgpuTextureCreateView(mode->scene_copy_tex.get(), nullptr));
        ++mode->ocean_views;
    }

    // The reflection pass's own targets, sized `w` x `h` (already scaled down from target_w/h by the
    // caller -- see reflection_scale_for). A no-op when unchanged, the same debounce as ensure_targets().
    void ensure_reflection_targets(uint32_t w, uint32_t h) {
        if (w == mode->reflect_w && h == mode->reflect_h && mode->reflect_formats[0] == scene_format() &&
            mode->reflect_formats[1] == depth_format)
            return;
        mode->reflect_w = w;
        mode->reflect_h = h;
        mode->reflect_formats[0] = scene_format();
        mode->reflect_formats[1] = depth_format;
        WGPUTextureDescriptor d = WGPU_TEXTURE_DESCRIPTOR_INIT;
        d.size = {w, h, 1};
        d.sampleCount = kSampleCount;
        d.usage = WGPUTextureUsage_RenderAttachment;
        d.label = sv("adacpp.reflect_msaa");
        d.format = scene_format();
        mode->reflect_msaa_tex.reset(wgpuDeviceCreateTexture(device, &d));
        mode->reflect_msaa_view.reset(wgpuTextureCreateView(mode->reflect_msaa_tex.get(), nullptr));
        d.label = sv("adacpp.reflect_depth");
        d.format = depth_format;
        d.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding;
        mode->reflect_depth_tex.reset(wgpuDeviceCreateTexture(device, &d));
        mode->reflect_depth_view.reset(wgpuTextureCreateView(mode->reflect_depth_tex.get(), nullptr));
        WGPUTextureViewDescriptor vd = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
        vd.aspect = WGPUTextureAspect_DepthOnly;
        mode->reflect_depth_only_view.reset(wgpuTextureCreateView(mode->reflect_depth_tex.get(), &vd));
        // The resolved (single-sample) colour: what Ocean::draw's fragment shader samples, with the depth. Its
        // alpha is the reflection's own silhouette (see ocean_shaders.h's mirrored_model).
        d.sampleCount = 1;
        d.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding;
        d.label = sv("adacpp.reflect_resolve");
        d.format = scene_format();
        mode->reflect_resolve_tex.reset(wgpuDeviceCreateTexture(device, &d));
        mode->reflect_resolve_view.reset(wgpuTextureCreateView(mode->reflect_resolve_tex.get(), nullptr));
        ++mode->ocean_views;
    }

    // kShadowCascades square depth-only textures, `size` texels each (512 at the Low quality tier, 1024 at
    // High -- effects.h AppearanceDesc::high_quality_shadows). A no-op once already built at this size;
    // marks the group-3 sampling bind group for rebuild (it holds these texture VIEWS, which a resize
    // replaces).
    void ensure_shadow_targets(uint32_t size) {
        if (size == mode->shadow_map_size && mode->shadow_tex[0])
            return;
        mode->shadow_map_size = size;
        WGPUTextureDescriptor d = WGPU_TEXTURE_DESCRIPTOR_INIT;
        d.size = {size, size, 1};
        d.sampleCount = 1;
        d.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding;
        d.format = kDepthFormat;
        for (uint32_t i = 0; i < kShadowCascades; ++i) {
            d.label = sv("adacpp.shadow_cascade");
            mode->shadow_tex[i].reset(wgpuDeviceCreateTexture(device, &d));
            mode->shadow_view[i].reset(wgpuTextureCreateView(mode->shadow_tex[i].get(), nullptr));
        }
        mode->shadow_bind_dirty = true;
    }

    void ensure_shadow_sampling_objects() {
        if (!mode->shadow_sample_buf)
            mode->shadow_sample_buf =
                make_buffer(sizeof(float) * (3 * 16 + 4 + 4), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst,
                            "adacpp.shadow_sample");
        for (uint32_t c = 0; c < kShadowCascades; ++c)
            if (!mode->shadow_cast_frame_bufs[c])
                mode->shadow_cast_frame_bufs[c] =
                    make_buffer(kPresentationFrameBytes, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst,
                                "adacpp.shadow_cast_frame");
        if (!mode->shadow_sampler) {
            WGPUSamplerDescriptor sd = WGPU_SAMPLER_DESCRIPTOR_INIT;
            sd.label = sv("adacpp.shadow_sampler");
            sd.addressModeU = WGPUAddressMode_ClampToEdge;
            sd.addressModeV = WGPUAddressMode_ClampToEdge;
            sd.magFilter = WGPUFilterMode_Linear;
            sd.minFilter = WGPUFilterMode_Linear;
            sd.compare = WGPUCompareFunction_LessEqual;
            mode->shadow_sampler.reset(wgpuDeviceCreateSampler(device, &sd));
        }
        if (!mode->wet_sampler) {
            WGPUSamplerDescriptor sd = WGPU_SAMPLER_DESCRIPTOR_INIT;
            sd.label = sv("adacpp.wet_sampler");
            sd.addressModeU = WGPUAddressMode_ClampToEdge;
            sd.addressModeV = WGPUAddressMode_ClampToEdge;
            sd.addressModeW = WGPUAddressMode_ClampToEdge;
            sd.magFilter = WGPUFilterMode_Linear;
            sd.minFilter = WGPUFilterMode_Linear;
            mode->wet_sampler.reset(wgpuDeviceCreateSampler(device, &sd));
            WGPUTextureDescriptor d = WGPU_TEXTURE_DESCRIPTOR_INIT;
            d.label = sv("adacpp.dry");
            d.dimension = WGPUTextureDimension_3D;
            d.size = {1, 1, 1};
            d.usage = WGPUTextureUsage_TextureBinding;
            d.format = WGPUTextureFormat_RGBA16Float;
            mode->dry_tex.reset(wgpuDeviceCreateTexture(device, &d));
            mode->dry_view.reset(wgpuTextureCreateView(mode->dry_tex.get(), nullptr));
        }
        WGPUTextureView wet = mode->ocean ? mode->ocean->wet_view() : nullptr;
        if (!wet)
            wet = mode->dry_view.get();
        if (mode->shadow_bind_dirty || !mode->shadow_bind || wet != mode->wet_bound) {
            mode->wet_bound = wet;
            WGPUBindGroupEntry e[8];
            for (auto &entry : e)
                entry = WGPU_BIND_GROUP_ENTRY_INIT;
            e[0].binding = 0;
            e[0].buffer = mode->shadow_sample_buf.get();
            e[0].size = wgpuBufferGetSize(mode->shadow_sample_buf.get());
            for (uint32_t i = 0; i < kShadowCascades; ++i) {
                e[1 + i].binding = 1 + i;
                e[1 + i].textureView = mode->shadow_view[i].get();
            }
            e[4].binding = 4;
            e[4].sampler = mode->shadow_sampler.get();
            e[5].binding = 5;
            e[5].textureView = wet;
            e[6].binding = 6;
            e[6].sampler = mode->wet_sampler.get();
            e[7].binding = 7;
            e[7].textureView = mode->sky_view ? mode->sky_view.get() : mode->dry_view.get();
            WGPUBindGroupDescriptor d = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
            d.label = sv("adacpp.shadow_bind");
            d.layout = mode->cache->shadow_layout.get();
            d.entryCount = 8;
            d.entries = e;
            mode->shadow_bind.reset(wgpuDeviceCreateBindGroup(device, &d));
            mode->shadow_bind_dirty = false;
        }
    }

    // The opaque triangle instances as `view_proj` from `eye` sees them, into mode->visible and mode->ranges and up to
    // `buf` (grown to hold them all; returns whether it is a new one). The frame's own cull, its ranges and its counts
    // are left alone. `parallel`: an orthographic view, whatever the camera's is: the cone test needs to know.
    bool cull_view(const Mat4 &view_proj, const float eye[3], bool parallel, BufferRef &buf, size_t &cap,
                   const char *label) {
        auto &m = *mode;
        m.visible.resize(visible.size());
        m.ranges.assign(order.size(), {});
        const bool saved_ortho = std::exchange(ortho, parallel);
        visible.swap(m.visible); // cull() writes there
        RenderStats unused;
        uint32_t vis_cursor = 0;
        for (uint32_t i = 0; i < tri_inst_count; ++i) {
            Instance &inst = *order[i];
            if (!is_opaque(inst))
                continue;
            const uint32_t base = inst.vis_draw_base, count = inst.vis_count;
            cull(inst, view_proj, eye, vis_cursor, unused);
            m.ranges[i] = {inst.vis_draw_base, inst.vis_count};
            inst.vis_draw_base = base;
            inst.vis_count = count;
        }
        visible.swap(m.visible);
        ortho = saved_ortho;
        const bool made =
            grow_buffer(buf, cap, visible.size() * 4, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst, label);
        if (vis_cursor > 0)
            wgpuQueueWriteBuffer(queue, buf.get(), 0, m.visible.data(), size_t(vis_cursor) * 8);
        return made;
    }

    // The ocean's planar reflection pass's own render pass: always clears and resolves (it is drawn once,
    // fresh, before the main pass each frame), into mode->reflect_msaa_view/mode->reflect_depth_view, resolving colour
    // into mode->reflect_resolve_view -- alpha 0, so wherever nothing is drawn, Ocean::draw's shader falls back
    // to its sky/IBL reflection (see ocean_shaders.h's mirrored_model). The depth is kept, it reads that
    // too. Group 2 (environment) is set once here, same as begin_pass(), since the opaque pipelines this pass reuses
    // read it too.
    WGPURenderPassEncoder begin_reflection_pass(WGPUCommandEncoder enc) {
        WGPURenderPassColorAttachment ca = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
        ca.view = mode->reflect_msaa_view.get();
        ca.resolveTarget = mode->reflect_resolve_view.get();
        ca.loadOp = WGPULoadOp_Clear;
        ca.storeOp = WGPUStoreOp_Discard;
        ca.clearValue = {0.0, 0.0, 0.0, 0.0};
        WGPURenderPassDepthStencilAttachment da = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
        da.view = mode->reflect_depth_view.get();
        da.depthLoadOp = WGPULoadOp_Clear;
        da.depthStoreOp = WGPUStoreOp_Store;
        da.depthClearValue = kDepthClear;
        if (has_stencil()) {
            da.stencilLoadOp = WGPULoadOp_Clear;
            da.stencilStoreOp = WGPUStoreOp_Discard;
            da.stencilClearValue = 0;
        }
        WGPURenderPassDescriptor rp = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
        rp.label = sv("adacpp.ocean_reflection");
        rp.colorAttachmentCount = 1;
        rp.colorAttachments = &ca;
        rp.depthStencilAttachment = &da;
        WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(enc, &rp);
        wgpuRenderPassEncoderSetBindGroup(pass, 2, environment->bind(), 0, nullptr);
        wgpuRenderPassEncoderSetBindGroup(pass, 3, mode->shadow_bind.get(), 0, nullptr);
        return pass;
    }

    // How much smaller than the main target the reflection is drawn at (0 = off): the waves break it up and
    // blur it, so a quarter will do at Low.
    static float reflection_scale_for(const OceanDesc &d) {
        if (!d.reflections)
            return 0.0f;
        return d.quality == OceanQuality::High ? 0.5f : 0.25f;
    }

    // About how far below the still level the wave troughs go (metres), from the significant heights of a fully
    // developed wind sea and of the swell.
    static float wave_reach(const OceanDesc &d) {
        return std::clamp(0.7f * std::hypot(0.022f * d.wind_speed * d.wind_speed, d.swell_hs), 0.2f, 15.0f);
    }

    // The Frame uniform of a shadow cast pass: only its matrix and the section planes count there.
    void write_cast_frame(WGPUBuffer buf, const Mat4 &view_proj) {
        float frame[kPresentationFrameBytes / 4] = {};
        std::memcpy(frame, view_proj.data(), 64);
        const uint32_t clip_info[4] = {uint32_t(clip_planes.size() / 4), 0, 0, 0};
        std::memcpy(frame + 28, clip_info, sizeof(clip_info));
        std::copy(clip_planes.begin(), clip_planes.end(), frame + 32);
        wgpuQueueWriteBuffer(queue, buf, 0, frame, sizeof(frame));
    }

    // Renders the opaque scene mirrored about the still-water plane (z = level_z) into a reduced-
    // resolution offscreen target, for Ocean::draw to sample as a planar reflection: the SAME opaque
    // pipelines the main pass uses (MainPipe::TriDouble*, forced regardless of an instance's own cull
    // flag -- see Drawer::opaque_tris_reflected's comment), a limit at the water level (write_frame's `floor_z`,
    // for every instance, not only those the section planes cut; as low as the wave troughs go, or the
    // reflection would end short of a member standing in one) so submerged geometry does not reflect, and this pass's
    // OWN cull (never the main camera's: see cull_view), so it works the same way whichever of encode_cpu_culled /
    // encode_gpu_culled the main camera's own pass takes this frame. Returns `{}` (OceanReflection's own "off" value)
    // when the ocean is off, OceanDesc::reflections is off, or there is nothing to reflect (no opaque triangle
    // instances at all).
    detail::OceanReflection encode_reflection_pass(WGPUCommandEncoder enc) {
        if (!ocean_on() || tri_inst_count == 0)
            return {};
        const float scale = reflection_scale_for(ocean_desc);
        if (!(scale > 0.0f))
            return {};
        const uint32_t rw = std::max(1u, uint32_t(float(target_w) * scale));
        const uint32_t rh = std::max(1u, uint32_t(float(target_h) * scale));
        ensure_reflection_targets(rw, rh);

        const float level_z = ocean_desc.level_z;
        Mat4 mirror{}; // reflects a world point about the plane z = level_z (its own inverse).
        mirror[0] = 1.0f;
        mirror[5] = 1.0f;
        mirror[10] = -1.0f;
        mirror[14] = 2.0f * level_z;
        mirror[15] = 1.0f;
        const Mat4 reflect_view = mul(view, mirror);
        const Mat4 reflect_vp = mul(webgpu_proj(), reflect_view);

        // write_frame() reads `view` (for cam_pos / fwd) as a member, not a parameter: borrow it for one call,
        // then put it straight back -- the main pass right after this must see the real camera.
        const Mat4 saved_view = view;
        view = reflect_view;
        float reflect_cam[3];
        const float floor_z = level_z - wave_reach(ocean_desc);
        if (!mode->reflect_frame_buf)
            mode->reflect_frame_buf = make_buffer(
                kPresentationFrameBytes, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst, "adacpp.frame_reflect");
        write_frame(mode->reflect_frame_buf.get(), reflect_vp, reflect_cam, 0, false, &floor_z);
        view = saved_view;

        const bool made = cull_view(reflect_vp, reflect_cam, ortho, mode->visible_buf_reflect,
                                    mode->visible_cap_reflect, "adacpp.visible_reflect");
        if (made || !mode->frame_bind_reflect)
            mode->frame_bind_reflect =
                make_scene_bind(mode->reflect_frame_buf.get(), mode->visible_buf_reflect.get(), "adacpp.frame_reflect");

        WGPURenderPassEncoder pass = begin_reflection_pass(enc);
        wgpuRenderPassEncoderSetBindGroup(pass, 0, mode->frame_bind_reflect.get(), 0, nullptr);
        RenderStats unused;
        Drawer d{*this, pass, unused};
        d.opaque_tris_reflected();
        end_pass(pass);

        return detail::OceanReflection{mode->reflect_resolve_view.get(), mode->reflect_depth_only_view.get()};
    }

    // Sun shadows (effects.h AppearanceDesc::shadows): kShadowCascades cascaded shadow maps, cast once per
    // frame before the main (and reflection) colour pass(es) sample them through group 3 (presentation_shaders.h's
    // shadow_factor). Casters: opaque triangle instances (order[0..tri_inst_count)), each cascade re-culled
    // against its OWN orthographic frustum (cull_view, never the main camera's own cull). Always writes the group-3
    // sampling uniform, even when shadows are off: with `params.y` zeroed, shadow_factor() returns fully lit without
    // ever reading the (then-1x1 dummy) textures -- the bind group itself must stay valid every frame regardless, since
    // it is part of the layout of all of the mode's scene pipelines.
    void encode_shadow_pass(WGPUCommandEncoder enc, const Mat4 &main_view_proj) {
        const bool on = appearance.realistic && appearance.shadows && tri_inst_count > 0;
        ensure_shadow_targets(on ? (appearance.high_quality_shadows ? 1024u : 512u) : 1u);
        ensure_shadow_sampling_objects();

        constexpr size_t kShadowFloats = 3 * 16 + 4 + 4; // 3 cascade_vp mat4s + splits + params
        float su[kShadowFloats] = {};                    // zeroed: params.y (index 3*16+4+1 = 53) stays 0 -- "off"
        if (!on) {
            wgpuQueueWriteBuffer(queue, mode->shadow_sample_buf.get(), 0, su, sizeof(su));
            return;
        }

        // Near/far of the main camera's own projection, algebraically, from this renderer's reversed-Z
        // convention (set_camera_gl): a symmetric PERSPECTIVE projection makes proj[10] = n/(f-n),
        // proj[14] = nf/(f-n) (solved from ndc_z(n) = 1, ndc_z(f) = 0, ndc_z(d) = -proj[10] + proj[14]/d for
        // a view-space distance d); an ORTHOGRAPHIC one (no perspective divide: ndc_z(d) = -proj[10]*d +
        // proj[14], LINEAR in d) makes proj[10] = 1/(f-n), proj[14] = f/(f-n) instead -- same two equations,
        // solved the same way, just without the `/d`. Both cases fall back to a generous fixed range if the
        // matrix looks degenerate (proj[10] too small to divide by safely).
        float n, f;
        if (std::fabs(proj[10]) > 1e-6f) {
            if (ortho) {
                f = proj[14] / proj[10];
                n = (proj[14] - 1.0f) / proj[10];
            } else {
                f = proj[14] / proj[10];
                n = proj[14] / (1.0f + proj[10]);
            }
        } else {
            n = 0.1f;
            f = 500.0f;
        }
        n = std::max(n, 0.05f);
        f = std::max(f, n + 1.0f);

        // Practical split scheme (log/uniform blend, lambda 0.6), capped to where shadows actually matter
        // for a single structure's own scale -- little is gained casting a cascade out past ~150 m.
        const float shadow_far = std::min(f, std::max(n * 4.0f, 150.0f));
        float splits[kShadowCascades];
        for (uint32_t i = 0; i < kShadowCascades; ++i) {
            const float t = float(i + 1) / float(kShadowCascades);
            const float log_split = n * std::pow(shadow_far / n, t);
            const float uni_split = n + (shadow_far - n) * t;
            splits[i] = 0.6f * log_split + 0.4f * uni_split;
        }

        Mat4 inv_vp{};
        if (!invert(main_view_proj, inv_vp))
            return; // a degenerate camera matrix: nothing sensible to fit cascades to this frame
        auto unproject = [&](float ndc_x, float ndc_y, float ndc_z) {
            float r[4] = {0, 0, 0, 0};
            const float v[4] = {ndc_x, ndc_y, ndc_z, 1.0f};
            for (int row = 0; row < 4; ++row)
                for (int col = 0; col < 4; ++col)
                    r[row] += inv_vp[col * 4 + row] * v[col];
            const float w = r[3];
            return std::array<float, 3>{r[0] / w, r[1] / w, r[2] / w};
        };

        const auto sun = fx::ocean_sun_direction(appearance.sun_elevation, appearance.sun_azimuth);
        float light_fwd[3] = {-sun[0], -sun[1], -sun[2]}; // the direction the light travels
        float up_ref[3] = {0, 0, 1};
        if (std::fabs(light_fwd[0] * up_ref[0] + light_fwd[1] * up_ref[1] + light_fwd[2] * up_ref[2]) > 0.99f)
            up_ref[0] = 0, up_ref[1] = 1, up_ref[2] = 0;
        auto cross3 = [](const float a[3], const float b[3]) {
            return std::array<float, 3>{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                                        a[0] * b[1] - a[1] * b[0]};
        };
        auto norm3 = [](std::array<float, 3> v) {
            const float len = std::max(std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]), 1e-8f);
            return std::array<float, 3>{v[0] / len, v[1] / len, v[2] / len};
        };
        const auto right = norm3(cross3(light_fwd, up_ref));
        const auto up = norm3(cross3(right.data(), light_fwd));
        auto dot3 = [](const float a[3], const float b[3]) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };

        float prev_d = n;
        float cascade0_texel = 0.0f; // the bias's own scale (presentation_shaders.h's normal-offset comment): cascade
                                     // 0's own world-space texel size, widened geometrically per cascade there
        for (uint32_t c = 0; c < kShadowCascades; ++c) {
            const float near_d = prev_d, far_d = splits[c];
            prev_d = far_d;
            // ndc_z(d): linear for an orthographic main camera, the perspective-divide form otherwise (see
            // the near/far derivation above for both).
            const float ndc_near =
                ortho ? -proj[10] * near_d + proj[14] : -proj[10] + proj[14] / std::max(near_d, 0.01f);
            const float ndc_far = ortho ? -proj[10] * far_d + proj[14] : -proj[10] + proj[14] / std::max(far_d, 0.01f);
            std::array<std::array<float, 3>, 8> corners{};
            uint32_t k = 0;
            for (float z : {ndc_near, ndc_far})
                for (float x : {-1.0f, 1.0f})
                    for (float y : {-1.0f, 1.0f})
                        corners[k++] = unproject(x, y, z);
            float center[3] = {0, 0, 0};
            for (auto &cn : corners)
                center[0] += cn[0] / 8.0f, center[1] += cn[1] / 8.0f, center[2] += cn[2] / 8.0f;
            float radius = 1.0f;
            for (auto &cn : corners) {
                const float dx = cn[0] - center[0], dy = cn[1] - center[1], dz = cn[2] - center[2];
                radius = std::max(radius, std::sqrt(dx * dx + dy * dy + dz * dz));
            }
            // Texel-snap `center`'s own position along the light's right/up axes (its depth along light_fwd
            // needs no snapping): stabilises the cascade against shimmering as the camera moves, by keeping
            // the shadow map's own texel grid fixed in light space rather than sliding continuously with it.
            const float texel = (2.0f * radius) / float(mode->shadow_map_size);
            if (c == 0)
                cascade0_texel = texel;
            float lx = dot3(right.data(), center), ly = dot3(up.data(), center), lz = dot3(light_fwd, center);
            lx = std::round(lx / texel) * texel;
            ly = std::round(ly / texel) * texel;
            const float center_s[3] = {
                right[0] * lx + up[0] * ly + light_fwd[0] * lz,
                right[1] * lx + up[1] * ly + light_fwd[1] * lz,
                right[2] * lx + up[2] * ly + light_fwd[2] * lz,
            };
            const float eye[3] = {center_s[0] - light_fwd[0] * radius * 2.0f,
                                  center_s[1] - light_fwd[1] * radius * 2.0f,
                                  center_s[2] - light_fwd[2] * radius * 2.0f};

            // A look-at view (right/up/light_fwd are already an orthonormal basis) and a symmetric
            // orthographic projection covering +-radius, NOT reversed-Z (presentation_shaders.h's own note on why).
            Mat4 light_view{};
            light_view[0] = right[0];
            light_view[4] = right[1];
            light_view[8] = right[2];
            light_view[1] = up[0];
            light_view[5] = up[1];
            light_view[9] = up[2];
            light_view[2] = -light_fwd[0];
            light_view[6] = -light_fwd[1];
            light_view[10] = -light_fwd[2];
            light_view[12] = -dot3(right.data(), eye);
            light_view[13] = -dot3(up.data(), eye);
            light_view[14] = dot3(light_fwd, eye);
            light_view[15] = 1.0f;
            // View-space z is NEGATIVE in front of the camera (light_view's own row 2 is -light_fwd, the
            // standard look-down-$-Z$ convention), so z_ndc(-near_p) = 0 and z_ndc(-far_p) = 1 solve to
            // light_proj[10] = -1/(far_p-near_p) -- the positive form would put every real point's NDC z
            // outside 0..1, failing cull()'s own frustum test for literally everything.
            const float near_p = 0.01f, far_p = radius * 4.0f;
            Mat4 light_proj{};
            light_proj[0] = 1.0f / radius;
            light_proj[5] = 1.0f / radius;
            light_proj[10] = -1.0f / (far_p - near_p);
            light_proj[14] = -near_p / (far_p - near_p);
            light_proj[15] = 1.0f;
            const Mat4 light_vp = mul(light_proj, light_view);
            std::memcpy(su + c * 16, light_vp.data(), 64);
            su[48 + c] = far_d; // splits.x/y/z: camera-distance far edge of this cascade

            write_cast_frame(mode->shadow_cast_frame_bufs[c].get(), light_vp);

            // Sized BEFORE cull() ever writes into it (the same order the reflection pass's own parallel
            // cull uses): resizing AFTER the loop would let the very first cull() call of the
            // session write past an empty vector's end.
            const bool made = cull_view(light_vp, eye, true, mode->visible_shadow_bufs[c], mode->visible_cap_shadow[c],
                                        "adacpp.visible_shadow");
            if (made || !mode->shadow_cast_frame_binds[c])
                mode->shadow_cast_frame_binds[c] =
                    make_scene_bind(mode->shadow_cast_frame_bufs[c].get(), mode->visible_shadow_bufs[c].get(),
                                    "adacpp.shadow_cast_frame");

            WGPURenderPassDepthStencilAttachment da = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
            da.view = mode->shadow_view[c].get();
            da.depthLoadOp = WGPULoadOp_Clear;
            da.depthStoreOp = WGPUStoreOp_Store;
            da.depthClearValue = 1.0f; // the far plane: this pass is NOT reversed-Z
            WGPURenderPassDescriptor rp = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
            rp.label = sv("adacpp.shadow_cast");
            rp.colorAttachmentCount = 0;
            rp.depthStencilAttachment = &da;
            WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(enc, &rp);
            wgpuRenderPassEncoderSetPipeline(pass, mode->cache->get_shadow_cast(!clip_planes.empty()));
            wgpuRenderPassEncoderSetBindGroup(pass, 0, mode->shadow_cast_frame_binds[c].get(), 0, nullptr);
            draw_shadow_casters(pass);
            end_pass(pass);
        }

        // params: x = cascade 0's own world-space texel size (the bias's own scale -- see presentation_shaders.h's
        // normal-offset comment), y = enabled, z = the map's own size in texels, w unused.
        su[52] = cascade0_texel;
        su[53] = 1.0f;
        su[54] = float(mode->shadow_map_size);
        su[55] = 0.0f;
        wgpuQueueWriteBuffer(queue, mode->shadow_sample_buf.get(), 0, su, sizeof(su));
    }

    // The model as the sun sees it, into the ocean's own shadow map (OceanView::shadow_vp). Every caster, in the
    // main view or not; only when the model, the sun or a section plane has moved.
    void encode_water_shadow(WGPUCommandEncoder enc, const detail::OceanView &v) {
        if (!v.shadow || (!mode->water_shadow_dirty && v.shadow_vp == mode->water_shadow_vp &&
                          clip_planes == mode->water_shadow_planes))
            return;
        mode->water_shadow_dirty = false;
        mode->water_shadow_vp = v.shadow_vp;
        mode->water_shadow_planes = clip_planes;
        if (!mode->water_shadow_frame_buf)
            mode->water_shadow_frame_buf = make_buffer(
                kPresentationFrameBytes, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst, "adacpp.ocean_shadow_u");
        write_cast_frame(mode->water_shadow_frame_buf.get(), v.shadow_vp);

        // The shadow pass's own scratch: each is done with it once its draws are encoded.
        const float eye[3] = {0, 0, 0}; // not used: a parallel view culls no back faces
        const bool made = cull_view(v.shadow_vp, eye, true, mode->visible_water_shadow_buf,
                                    mode->visible_cap_water_shadow, "adacpp.visible_water_shadow");
        if (made || !mode->water_shadow_frame_bind)
            mode->water_shadow_frame_bind = make_scene_bind(
                mode->water_shadow_frame_buf.get(), mode->visible_water_shadow_buf.get(), "adacpp.ocean_shadow");

        WGPURenderPassDepthStencilAttachment da = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
        da.view = mode->ocean->shadow_target();
        da.depthLoadOp = WGPULoadOp_Clear;
        da.depthStoreOp = WGPUStoreOp_Store;
        da.depthClearValue = 1.0f;
        WGPURenderPassDescriptor rp = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
        rp.label = sv("adacpp.ocean_shadow");
        rp.colorAttachmentCount = 0;
        rp.depthStencilAttachment = &da;
        WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(enc, &rp);
        wgpuRenderPassEncoderSetPipeline(pass, mode->cache->get_shadow_cast(!clip_planes.empty()));
        wgpuRenderPassEncoderSetBindGroup(pass, 0, mode->water_shadow_frame_bind.get(), 0, nullptr);
        draw_shadow_casters(pass);
        end_pass(pass);
    }

    // What the last cull_view() left, with the pipeline and bind group 0 set.
    void draw_shadow_casters(WGPURenderPassEncoder pass, uint32_t views = 1) {
        WGPUBindGroup bound = nullptr;
        for (uint32_t i = 0; i < tri_inst_count; ++i) {
            const Presentation::Range range = mode->ranges[i];
            if (range.count == 0)
                continue;
            const WGPUBindGroup geom = geometry(order[i]->geometry).bind.get();
            if (bound != geom)
                wgpuRenderPassEncoderSetBindGroup(pass, 1, geom, 0, nullptr);
            bound = geom;
            wgpuRenderPassEncoderDraw(pass, range.count * kClusterMaxTriangles * 3, views,
                                      range.base * kClusterMaxTriangles * 3, 0);
        }
    }

    // What stands on or goes through the seabed, for the hollows the ocean draws around it, and what goes through
    // the water's surface and stands in the way of the crests, for the foam and the spray there: the model's slices at
    // those levels, seen from straight above, into the ocean's own targets. A wall that stands upright covers nothing
    // from above, so it is drawn leaning a couple of texels to each of the four sides. Only when the model or the level
    // has moved.
    void encode_ocean_slices(WGPUCommandEncoder enc, float bed) {
        auto &o = *mode->ocean;
        auto place = [&](Presentation::Slice &s, float z, float above, float below, float margin, uint32_t texels,
                         WGPUTextureView target, const auto &made) {
            if (!s.dirty && z == s.z)
                return;
            s.dirty = false;
            s.z = z;
            float min[2] = {0, 0}, size = 0;
            encode_ocean_slice(enc, s, above, below, margin, texels, target, min, size);
            made(min[0], min[1], size);
        };
        if (o.seabed_drawn()) // the margin: room for the hollows at the edges
            place(mode->foot, bed, 0.8f, 1.0f, 6.0f, detail::Ocean::kFootprintSize, o.footprint_target(),
                  [&](float x, float y, float size) { o.encode_footprint(enc, x, y, size); });
        if (o.desc().structure_foam > 0.0f) {
            place(mode->waterline, o.desc().level_z, 0.5f, 0.5f, detail::Ocean::kWaterlineMargin,
                  detail::Ocean::kWaterlineSize, o.waterline_target(),
                  [&](float x, float y, float size) { o.encode_waterline(enc, x, y, size); });
            for (uint32_t i = 0; i < detail::Ocean::kCrests; ++i)
                place(mode->crests[i], o.crest_level(i), 0.5f, 0.5f, detail::Ocean::kWaterlineMargin,
                      detail::Ocean::kWaterlineSize, o.waterline_target(),
                      [&](float x, float y, float size) { o.encode_crest(enc, i, x, y, size); });
        }
    }
    // Draws the model from `above` over s.z down to `below` it into the depth texture `target`; the square of
    // the world it covers is [min, min + size], size 0 = the model does not reach there.
    void encode_ocean_slice(WGPUCommandEncoder enc, Presentation::Slice &s, float above, float below, float margin,
                            uint32_t texels, WGPUTextureView target, float min[2], float &size) {
        const float z = s.z;
        const auto &b = solid_bounds();
        if (tri_inst_count == 0 || b[2] > z + above || b[5] < z - below)
            return;
        size = std::max(b[3] - b[0], b[4] - b[1]) + 2.0f * margin;
        const float cx = 0.5f * (b[0] + b[3]), cy = 0.5f * (b[1] + b[4]);
        min[0] = cx - 0.5f * size;
        min[1] = cy - 0.5f * size;
        const float lean = std::max(2.5f * size / float(texels), 0.15f) / above;
        // As the shadow maps: not reversed, the near side (the top of the slice) at 0.
        auto slice = [&](float half, float lean_x, float lean_y) {
            Mat4 m{};
            m[0] = m[5] = 1.0f / half;
            m[8] = lean_x / half;
            m[9] = lean_y / half;
            m[10] = -1.0f / (above + below);
            m[12] = -(cx + lean_x * z) / half;
            m[13] = -(cy + lean_y * z) / half;
            m[14] = (z + above) / (above + below);
            m[15] = 1.0f;
            return m;
        };
        const float sides[][2] = {{lean, 0}, {-lean, 0}, {0, lean}, {0, -lean}};
        for (uint32_t k = 0; k < s.kLeans; ++k) {
            if (!s.frame_bufs[k])
                s.frame_bufs[k] = make_buffer(kPresentationFrameBytes,
                                              WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst, s.frame_label);
            float frame[kPresentationFrameBytes / 4] = {};
            const Mat4 vp = slice(0.5f * size, sides[k][0], sides[k][1]);
            std::memcpy(frame, vp.data(), 64);
            // The floating structures where they are without waves: the slice is kept while they come and go.
            frame[kFrameBytes / 4 + 11] = 1.0f;
            write_floating(frame + kFrameBytes / 4 + 12);
            wgpuQueueWriteBuffer(queue, s.frame_bufs[k].get(), 0, frame, sizeof(frame));
        }

        const Mat4 all = slice(0.5f * size + lean * (above + below), 0, 0);
        const float eye[3] = {cx, cy, z + above};
        at_rest = true;
        const bool made = cull_view(all, eye, true, s.visible_buf, s.visible_cap, s.visible_label);
        at_rest = false;

        WGPURenderPassDepthStencilAttachment da = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
        da.view = target;
        da.depthLoadOp = WGPULoadOp_Clear;
        da.depthStoreOp = WGPUStoreOp_Store;
        da.depthClearValue = 1.0f;
        WGPURenderPassDescriptor rp = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
        rp.label = sv(s.label);
        rp.colorAttachmentCount = 0;
        rp.depthStencilAttachment = &da;
        WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(enc, &rp);
        // Not cut by the section planes: a member hollows the sand it stands in, also with its top taken off.
        wgpuRenderPassEncoderSetPipeline(pass, mode->cache->get_shadow_cast(false));
        for (uint32_t k = 0; k < s.kLeans; ++k) {
            if (made || !s.frame_binds[k])
                s.frame_binds[k] = make_scene_bind(s.frame_bufs[k].get(), s.visible_buf.get(), s.frame_label);
            wgpuRenderPassEncoderSetBindGroup(pass, 0, s.frame_binds[k].get(), 0, nullptr);
            draw_shadow_casters(pass);
        }
        end_pass(pass);
    }

    // The sea, once the opaque model is drawn in `pass`: the seabed, which is like more of that model, at the end of
    // it; then the water in a pass of its own, for it samples that model's colour (mode->scene_copy_view) and depth, so
    // the depth is attached read-only. Returns the pass everything after the water goes in, with only group 0 bound.
    WGPURenderPassEncoder encode_ocean(WGPUCommandEncoder enc, WGPURenderPassEncoder pass, WGPUTextureView target,
                                       WGPUBindGroup frame, const detail::OceanReflection &reflection) {
        mode->ocean->draw_seabed(pass, frame, environment->bind(), scene_format(), depth_format, kSampleCount);
        end_pass(pass);

        WGPURenderPassColorAttachment ca = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
        ca.view = msaa_view.get();
        ca.loadOp = WGPULoadOp_Load;
        ca.storeOp = WGPUStoreOp_Store;
        WGPURenderPassDepthStencilAttachment da = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
        da.view = depth_view.get();
        da.depthReadOnly = true;
        da.depthClearValue = kDepthClear; // not used, but a browser refuses the initialiser's NaN
        da.stencilReadOnly = has_stencil();
        WGPURenderPassDescriptor rp = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
        rp.label = sv("adacpp.ocean");
        rp.colorAttachmentCount = 1;
        rp.colorAttachments = &ca;
        rp.depthStencilAttachment = &da;

        detail::OceanScene scene;
        scene.color = mode->scene_copy_view.get();
        scene.depth = depth_only_view.get();
        scene.generation = mode->ocean_views;

        pass = wgpuCommandEncoderBeginRenderPass(enc, &rp);
        mode->ocean->draw(pass, frame, environment->bind(), scene_format(), depth_format, kSampleCount, scene,
                          reflection);
        end_pass(pass);

        pass = begin_pass(enc, target, false, true, "after_ocean");
        wgpuRenderPassEncoderSetBindGroup(pass, 0, frame, 0, nullptr);
        return pass;
    }

    // The sky behind everything, first in the frame's first pass.
    void draw_ocean_sky(WGPURenderPassEncoder pass, WGPUBindGroup frame) {
        mode->ocean->draw_sky(pass, frame, environment->bind(), scene_format(), depth_format, kSampleCount, view, proj,
                              ortho);
    }

    // Whether the light from around the model is less where that is in the way: with the shadows, which are the sun's.
    bool sees_sky() const {
        return appearance.realistic && appearance.shadows && tri_inst_count > 0 &&
               solid_bounds()[0] < solid_bounds()[3];
    }

    // The box of cells in and around the model that encode_sky() looks from.
    struct SkyGrid {
        float min[3], cell;
        uint32_t cells[3];
    };
    SkyGrid sky_grid() const {
        const auto &b = solid_bounds();
        SkyGrid g{};
        float volume = 1.0f, longest = 0.0f;
        for (int k = 0; k < 3; ++k) {
            volume *= std::max(b[3 + k] - b[k], 1.0f);
            longest = std::max(longest, b[3 + k] - b[k]);
        }
        g.cell = std::max({std::cbrt(volume / 700000.0f), longest / 250.0f, 0.4f});
        for (int k = 0; k < 3; ++k) {
            g.cells[k] = std::min(uint32_t((b[3 + k] - b[k]) / g.cell) + 5, 256u); // two more on each side
            g.min[k] = 0.5f * (b[k] + b[3 + k] - float(g.cells[k]) * g.cell);
        }
        return g;
    }

    // How much of the sky each place in and around the model sees: the model drawn from 48 sides into one depth
    // texture, then looked up from every cell. Only when the model or a section plane has moved; what floats is where
    // it is without waves, and takes its light with it.
    void encode_sky(WGPUCommandEncoder enc) {
        if (!sees_sky() || (!mode->sky_dirty && clip_planes == mode->sky_planes))
            return;
        mode->sky_dirty = false;
        mode->sky_planes = clip_planes;
        const auto &b = solid_bounds();
        const SkyGrid g = sky_grid();
        const float radius = 0.5f * std::hypot(b[3] - b[0], b[4] - b[1], b[5] - b[2]) + 2.0f * g.cell;
        Mat4 ball{};
        for (int k = 0; k < 3; ++k) {
            ball[k * 5] = 1.0f / radius;
            ball[12 + k] = -0.5f * (b[k] + b[3 + k]) / radius;
        }
        ball[15] = 1.0f;
        if (!mode->sky_frame_buf) {
            mode->sky_frame_buf = make_buffer(kPresentationFrameBytes,
                                              WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst, "adacpp.sky_views_u");
            mode->sky_buf = make_buffer(32, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst, "adacpp.sky_u");
        }
        write_cast_frame(mode->sky_frame_buf.get(), ball);
        const float u[8] = {ball[12], ball[13], ball[14], 1.0f / radius, g.min[0], g.min[1], g.min[2], g.cell};
        wgpuQueueWriteBuffer(queue, mode->sky_buf.get(), 0, u, sizeof(u));

        // All of it, whichever the side: what takes the ball to clip space with nothing outside.
        Mat4 all = ball;
        all[10] *= 0.5f;
        all[14] = 0.5f * all[14] + 0.5f;
        const float eye[3] = {0, 0, 0};
        at_rest = true;
        const bool made = cull_view(all, eye, true, mode->visible_sky_buf, mode->visible_cap_sky, "adacpp.visible_sky");
        at_rest = false;
        if (made || !mode->sky_frame_bind)
            mode->sky_frame_bind =
                make_scene_bind(mode->sky_frame_buf.get(), mode->visible_sky_buf.get(), "adacpp.sky_views");

        WGPUComputePipeline pl = mode->cache->get_sky();
        if (const std::array<uint32_t, 3> cells{g.cells[0], g.cells[1], g.cells[2]};
            !mode->sky_tex || cells != mode->sky_cells) {
            mode->sky_cells = cells;
            WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
            if (!mode->sky_views_tex) {
                td.label = sv("adacpp.sky_views");
                td.size = {8 * kSkyViewSize, 6 * kSkyViewSize, 1};
                td.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding;
                td.format = kDepthFormat;
                mode->sky_views_tex.reset(wgpuDeviceCreateTexture(device, &td));
                mode->sky_views_view.reset(wgpuTextureCreateView(mode->sky_views_tex.get(), nullptr));
            }
            td.label = sv("adacpp.sky");
            td.dimension = WGPUTextureDimension_3D;
            td.size = {cells[0], cells[1], cells[2]};
            td.usage = WGPUTextureUsage_StorageBinding | WGPUTextureUsage_TextureBinding;
            td.format = WGPUTextureFormat_RGBA16Float;
            mode->sky_tex.reset(wgpuDeviceCreateTexture(device, &td));
            mode->sky_view.reset(wgpuTextureCreateView(mode->sky_tex.get(), nullptr));
            mode->shadow_bind_dirty = true; // which holds it
            const BindGroupLayoutRef layout(wgpuComputePipelineGetBindGroupLayout(pl, 0));
            std::vector<WGPUBindGroupEntry> e(3, WGPU_BIND_GROUP_ENTRY_INIT);
            e[0].buffer = mode->sky_buf.get();
            e[0].size = 32;
            e[1].textureView = mode->sky_views_view.get();
            e[2].textureView = mode->sky_view.get();
            mode->sky_bind = make_bind(layout, e, "adacpp.sky");
        }

        WGPURenderPassDepthStencilAttachment da = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
        da.view = mode->sky_views_view.get();
        da.depthLoadOp = WGPULoadOp_Clear;
        da.depthStoreOp = WGPUStoreOp_Store;
        da.depthClearValue = 1.0f;
        WGPURenderPassDescriptor rp = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
        rp.label = sv("adacpp.sky_views");
        rp.colorAttachmentCount = 0;
        rp.depthStencilAttachment = &da;
        WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(enc, &rp);
        wgpuRenderPassEncoderSetPipeline(pass, mode->cache->get_sky_views(!clip_planes.empty()));
        wgpuRenderPassEncoderSetBindGroup(pass, 0, mode->sky_frame_bind.get(), 0, nullptr);
        draw_shadow_casters(pass, 48);
        end_pass(pass);

        WGPUComputePassDescriptor cd = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
        cd.label = sv("adacpp.sky");
        WGPUComputePassEncoder cp = wgpuCommandEncoderBeginComputePass(enc, &cd);
        wgpuComputePassEncoderSetPipeline(cp, pl);
        wgpuComputePassEncoderSetBindGroup(cp, 0, mode->sky_bind.get(), 0, nullptr);
        wgpuComputePassEncoderDispatchWorkgroups(cp, (g.cells[0] + 3) / 4, (g.cells[1] + 3) / 4, (g.cells[2] + 3) / 4);
        wgpuComputePassEncoderEnd(cp);
        wgpuComputePassEncoderRelease(cp);
    }
    static constexpr uint32_t kSkyViewSize = 320;

    // What the mode draws before the frame's own passes: the waves, and the views of the model from the sun, from
    // the seabed and in the water. Returns the last.
    detail::OceanReflection encode_presentation(WGPUCommandEncoder enc, const Mat4 &view_proj, const float cam[3]) {
        if (ocean_on()) {
            const detail::OceanView ov = ocean_view(cam);
            const detail::OceanSky sky{appearance.sun_elevation, appearance.sun_azimuth, appearance.sun_color,
                                       appearance.overcast,      appearance.cloud_cover, appearance.cloud_cover_high};
            mode->ocean->simulate(enc, time, ov, sky);
            encode_ocean_slices(enc, ov.seabed_z);
            encode_wet(enc);
            mode->ocean->encode_spray(enc, time);
            encode_water_shadow(enc, ov);
        }
        encode_sky(enc);
        encode_shadow_pass(enc, view_proj);
        return encode_reflection_pass(enc);
    }

    // Draws triangle instances (opaque or transparent) and/or line / point instances into `pass`.
    // `args`: the GPU-culled indirect args, else the CPU visible counts.
    struct Drawer {
        Impl &r;
        WGPURenderPassEncoder pass;
        RenderStats &st;
        WGPURenderPipeline bound = nullptr;
        WGPUBindGroup bound_geom = nullptr;
        WGPUBuffer line_args = nullptr; // set: the culled line instances are drawn from these indirect arguments
        void use(MainPipe kind) {
            WGPURenderPipeline p =
                r.cache->get_main(*r.pipes, kind, r.scene_format(), r.depth_format, r.fx_variant, r.target_samples);
            if (bound != p) {
                wgpuRenderPassEncoderSetPipeline(pass, p);
                bound = p;
            }
        }
        void use_geom(const Geometry &g) {
            if (bound_geom != g.bind.get()) {
                wgpuRenderPassEncoderSetBindGroup(pass, 1, g.bind.get(), 0, nullptr);
                bound_geom = g.bind.get();
            }
        }
        // One triangle instance, from the GPU-culled indirect `args` or its CPU-culled clusters.
        void tri(Instance *inst, const Geometry &g, WGPUBuffer args) {
            const uint32_t flags = inst->desc.flags;
            const bool front = flags & kDepthOffset;
            const bool back = !front && (flags & kDepthBack);
            const bool cull = (flags & kCullBack) && !(flags & kDoubleSided);
            const bool blend = flags & kTransparent;
            auto draw = [&] {
                if (args)
                    wgpuRenderPassEncoderDrawIndirect(pass, args, uint64_t(inst->gpu_index) * 16);
                else
                    wgpuRenderPassEncoderDraw(pass, inst->vis_count * kClusterMaxTriangles * 3, 1,
                                              inst->vis_draw_base * kClusterMaxTriangles * 3, 0);
                st.draw_calls++;
            };
            use_geom(g);
            if (blend && !cull) {
                // Double-sided and see-through: its back faces first, then (below) its front faces over them,
                // as three.js draws a transparent DoubleSide material. Neither writes depth, so in one pass a
                // near face drawn before a far one would end up under it.
                use((flags & kOnTop) ? MainPipe::TopBlendInner
                    : front          ? MainPipe::TriBlendInnerFront
                    : back           ? MainPipe::TriBlendInnerBack
                                     : MainPipe::TriBlendInner);
                draw();
            }
            if (flags & kOnTop)
                use(blend                    ? MainPipe::TopBlendCull
                    : (flags & kDoubleSided) ? MainPipe::TopDouble
                                             : MainPipe::TopSingle);
            else if (blend)
                use(front ? MainPipe::TriBlendCullFront : back ? MainPipe::TriBlendCullBack : MainPipe::TriBlendCull);
            else
                use(opaque_tri_pipe(flags));
            draw();
        }
        // The opaque triangles as encode_reflection_pass() has culled them, always both sides of them, whatever
        // their own kDoubleSided flag: a mirror image turns the winding round.
        void opaque_tris_reflected() {
            for (const Instance *inst : r.opaque_tri_order) {
                const Presentation::Range range = r.mode->ranges[inst->gpu_index];
                if (range.count == 0)
                    continue;
                use_geom(r.geometry(inst->geometry));
                use(opaque_tri_pipe(inst->desc.flags | kDoubleSided));
                wgpuRenderPassEncoderDraw(pass, range.count * kClusterMaxTriangles * 3, 1,
                                          range.base * kClusterMaxTriangles * 3, 0);
            }
        }
        void tris(bool transparent, WGPUBuffer args, const std::vector<char> *in_view) {
            if (!transparent) {
                for (Instance *inst : r.opaque_tri_order) {
                    if (args ? !(*in_view)[inst->gpu_index] : inst->vis_count == 0)
                        continue;
                    tri(inst, r.geometry(inst->geometry), args);
                }
                return;
            }
            for (uint32_t i = 0; i < r.tri_inst_count; ++i) {
                Instance *inst = r.order[i];
                const Geometry &g = r.geometry(inst->geometry);
                if ((inst->desc.flags & (kHidden | kOnTop)) || g.clusters.empty())
                    continue;
                if (!(inst->desc.flags & kTransparent))
                    continue;
                if (args ? !(*in_view)[inst->gpu_index] : inst->vis_count == 0)
                    continue;
                tri(inst, g, args);
            }
        }
        // One line / point instance.
        void list(Instance *inst, const Geometry &g) {
            const bool transparent = inst->desc.flags & kTransparent;
            const bool top = inst->desc.flags & kOnTop;
            use_geom(g);
            if (line_args && r.line_culled(*inst, g)) {
                // The chunks the culling found visible, counted into the instance's indirect arguments.
                use(g.edge_faces ? (inst->desc.line_width > 1.0f ? MainPipe::EdgeCulled : MainPipe::EdgeLineCulled)
                    : inst->desc.line_width > 1.0f ? MainPipe::WideCulled
                                                   : MainPipe::LinesCulled);
                wgpuRenderPassEncoderDrawIndirect(pass, line_args, uint64_t(inst->gpu_index) * 16);
                if (edge_far(*inst, g)) {
                    use(MainPipe::EdgeFarCulled);
                    wgpuRenderPassEncoderDrawIndirect(pass, line_args, (r.order.size() + inst->gpu_index) * 16);
                    st.draw_calls++;
                }
            } else if (g.edge_faces && !top && !transparent && !(inst->desc.flags & kUnderlay)) {
                use(MainPipe::Edge);
                wgpuRenderPassEncoderDraw(pass, g.list_count / 2 * 12, 1, 0, inst->gpu_index);
            } else if (inst->desc.line_width > 1.0f) {
                if (top)
                    use(transparent ? MainPipe::TopWideBlend : MainPipe::TopWide);
                else
                    use(transparent ? MainPipe::WideBlend : MainPipe::Wide);
                const uint32_t items = g.topology == Topology::Points ? g.list_count : g.list_count / 2;
                wgpuRenderPassEncoderDraw(pass, items * 6, 1, 0, inst->gpu_index);
            } else {
                if (g.topology == Topology::Points)
                    use(top ? MainPipe::TopPoints : MainPipe::Points);
                else if (top)
                    use(transparent ? MainPipe::TopLinesBlend : MainPipe::TopLines);
                else
                    use(transparent ? MainPipe::LinesBlend : MainPipe::Lines);
                wgpuRenderPassEncoderDraw(pass, g.list_count, 1, 0, inst->gpu_index);
            }
            st.draw_calls++;
        }
        // `underlay`: only the kUnderlay lines, opaque or not (drawn before the faces); otherwise every other
        // line of the given transparency (drawn after them, so edges on a face win).
        void lists(bool pass_transparent, bool underlay = false, const std::vector<char> *in_view = nullptr) {
            for (size_t i = r.tri_inst_count; i < r.order.size(); ++i) {
                Instance *inst = r.order[i];
                const Geometry &g = r.geometry(inst->geometry);
                if (inst->desc.flags & (kHidden | kOnTop))
                    continue;
                if (bool(inst->desc.flags & kUnderlay) != underlay)
                    continue;
                if (!underlay && bool(inst->desc.flags & kTransparent) != pass_transparent)
                    continue;
                if (in_view && !(*in_view)[inst->gpu_index]) {
                    // Preserve single-point wide squares whose center may sit a few pixels outside the frustum.
                    if (!(g.topology == Topology::Points && inst->desc.line_width > 1.0f && g.sphere[3] == 0.0f))
                        continue;
                }
                list(inst, g);
            }
        }
        // The transparent instances, triangles and lines, in the frame's sorted order (blend_order: render
        // order, then back to front).
        void blended(WGPUBuffer args, const std::vector<char> *in_view) {
            for (Instance *inst : r.blend_order) {
                const Geometry &g = r.geometry(inst->geometry);
                if (g.topology != Topology::Triangles) {
                    if (in_view && !(*in_view)[inst->gpu_index]) {
                        if (!(g.topology == Topology::Points && inst->desc.line_width > 1.0f && g.sphere[3] == 0.0f))
                            continue;
                    }
                    list(inst, g);
                    continue;
                }
                if (g.clusters.empty() || (args ? !(*in_view)[inst->gpu_index] : inst->vis_count == 0))
                    continue;
                tri(inst, g, args);
            }
        }
        // The kOnTop instances, whatever they are made of, in the frame's sorted order (top_order: render order,
        // the opaque before the transparent, these back to front); triangles from their CPU-culled clusters (the
        // frame bound must be the one over `visible_buf`).
        void on_top() {
            for (Instance *inst : r.top_order) {
                const Geometry &g = r.geometry(inst->geometry);
                if (g.topology != Topology::Triangles)
                    list(inst, g);
                else if (inst->vis_count != 0)
                    tri(inst, g, nullptr);
            }
        }
    };

    // The section caps of every capped solid, plane by plane (see vs_cap), from the CPU-culled clusters in
    // `visible_buf`. Leaves the caps' frame bound: the caller binds its own again.
    void draw_caps(Drawer &d, const Mat4 &view_proj) {
        if (!caps_active())
            return;
        ensure_cap_binds();
        bool stencil_dirty = false;
        for (uint32_t k = 0; k < clip_planes.size() / 4; ++k) {
            const float *pl = &clip_planes[k * 4];
            const float len = std::sqrt(pl[0] * pl[0] + pl[1] * pl[1] + pl[2] * pl[2]);
            bool any = false;
            for (uint32_t i = 0; i < tri_inst_count; ++i) {
                Instance *inst = order[i];
                const Geometry &g = geometry(inst->geometry);
                if (!cap_source(*inst, g) || inst->vis_count == 0 || len <= 0.0f)
                    continue;
                // No cut face unless the plane runs through the solid.
                float c[3];
                const float r = world_sphere(*inst, c);
                if (std::fabs(pl[0] * c[0] + pl[1] * c[1] + pl[2] * c[2] + pl[3]) >= r * len)
                    continue;
                if (!any) {
                    float cam[3];
                    write_frame(cap_frame_bufs[k].get(), view_proj, cam, k + 1);
                    wgpuRenderPassEncoderSetBindGroup(d.pass, 0, cap_binds[k].get(), 0, nullptr);
                    any = true;
                }
                if (stencil_dirty) {
                    // Clear any unbalanced stencil left outside the previous instance's cap quad so open
                    // or grazing geometry can never leak into a subsequent instance or plane.
                    d.use(MainPipe::CapReset);
                    wgpuRenderPassEncoderDraw(d.pass, 3, 1, 0, 0);
                    d.st.draw_calls++;
                    stencil_dirty = false;
                }
                d.use_geom(g);
                d.use(MainPipe::CapCount);
                wgpuRenderPassEncoderDraw(d.pass, inst->vis_count * kClusterMaxTriangles * 3, 1,
                                          inst->vis_draw_base * kClusterMaxTriangles * 3, 0);
                d.use(MainPipe::CapFill);
                wgpuRenderPassEncoderDraw(d.pass, 6, 1, 0, inst->gpu_index);
                d.st.draw_calls += 2;
                stencil_dirty = true;
            }
        }
    }

    // This frame's order of the instances drawn sorted, as three.js sorts its render lists:
    //   blend_order  transparent instances (not kOnTop, not kUnderlay), triangles and lines together: by
    //                render_order, then back to front by the view depth of their bounds' centre (three.js
    //                takes the geometry's bounding sphere centre too), then by id
    //   top_order    kOnTop instances: by render_order, the opaque before the transparent, these back to
    //                front, then by id
    // Opaque instances need no order: the depth test settles what is in front.
    void sort_draw_order() {
        sort_blend_scratch.clear();
        sort_top_scratch.clear();
        for (Instance *inst : order) {
            const uint32_t f = inst->desc.flags;
            const bool on_top = f & kOnTop, transparent = f & kTransparent;
            if ((f & kHidden) || !(on_top || (transparent && !(f & kUnderlay))))
                continue;
            float c[3];
            world_sphere(*inst, c);
            const float z = view[2] * c[0] + view[6] * c[1] + view[10] * c[2] + view[14];
            (on_top ? sort_top_scratch : sort_blend_scratch).push_back({inst->desc.render_order, z, transparent, inst});
        }
        std::sort(sort_blend_scratch.begin(), sort_blend_scratch.end(), [](const SortItem &a, const SortItem &b) {
            if (a.order != b.order)
                return a.order < b.order;
            if (a.z != b.z)
                return a.z < b.z;
            return a.inst->id < b.inst->id;
        });
        std::sort(sort_top_scratch.begin(), sort_top_scratch.end(), [](const SortItem &a, const SortItem &b) {
            if (a.order != b.order)
                return a.order < b.order;
            if (a.blend != b.blend)
                return b.blend;
            if (a.blend && a.z != b.z)
                return a.z < b.z;
            return a.inst->id < b.inst->id;
        });
        blend_order.clear();
        top_order.clear();
        for (const SortItem &i : sort_blend_scratch)
            blend_order.push_back(i.inst);
        for (const SortItem &i : sort_top_scratch)
            top_order.push_back(i.inst);
    }

    // The camera and the section planes as the sprite and quad shaders read them.
    void write_sprite_frame() {
        if (sprite_frame_written)
            return;
        ensure_sprite_frame();
        float frame[kSpriteFrameBytes / 4] = {};
        std::memcpy(frame, view.data(), 64);
        const Mat4 proj_wgpu = webgpu_proj();
        std::memcpy(frame + 16, proj_wgpu.data(), 64);
        const uint32_t clip_count = uint32_t(clip_planes.size() / 4);
        std::memcpy(frame + 32, &clip_count, 4);
        const uint32_t linear = hdr() ? 1u : 0u; // clip_info.y: write linear light (the HDR target)
        std::memcpy(frame + 33, &linear, 4);
        std::copy(clip_planes.begin(), clip_planes.end(), frame + 36);
        wgpuQueueWriteBuffer(queue, sprite_frame_buf.get(), 0, frame, sizeof(frame));
        sprite_frame_written = true;
    }

    // This frame's quads into `quad_items` and the GPU, sorted as three.js sorts transparent objects (render
    // order, then back to front, then id), the depth-tested ones before the kOnTop ones. Once per frame,
    // before the pass that draws them.
    void prepare_quads() {
        quad_items.clear();
        quad_tested_count = 0;
        if (quads.empty())
            return;
        for (uint32_t id = 0; id < quads.size(); ++id) {
            if (!quads[id] || (quads[id]->flags & kHidden))
                continue;
            const QuadDesc &d = *quads[id];
            if (d.texture != kNoTexture && (d.texture >= textures.size() || !textures[d.texture]))
                continue;
            // View-space z of the square's centre: more negative is farther away.
            const float z = view[2] * d.model[12] + view[6] * d.model[13] + view[10] * d.model[14] + view[14];
            quad_items.push_back({d.render_order, z, id});
            quad_tested_count += (d.flags & kOnTop) ? 0 : 1;
        }
        if (quad_items.empty())
            return;
        std::stable_sort(quad_items.begin(), quad_items.end(), [&](const QuadItem &a, const QuadItem &b) {
            const bool ta = quads[a.id]->flags & kOnTop, tb = quads[b.id]->flags & kOnTop;
            if (ta != tb)
                return tb;
            return a.order != b.order ? a.order < b.order : a.depth < b.depth;
        });

        ensure_sprite_frame();
        constexpr size_t words = kQuadBytes / 4;
        quad_data_scratch.assign(quad_items.size() * words, 0);
        for (size_t i = 0; i < quad_items.size(); ++i) {
            const QuadDesc &d = *quads[quad_items[i].id];
            std::memcpy(quad_data_scratch.data() + i * words, d.model.data(), 64);
            std::memcpy(quad_data_scratch.data() + i * words + 16, d.color.data(), 16);
            quad_data_scratch[i * words + 20] = d.flags;
        }
        if (quad_data_scratch.size() * 4 > quad_cap || !quad_buf) {
            quad_cap = std::max<size_t>(quad_data_scratch.size() * 4 * 2, 1024);
            quad_buf = make_buffer(quad_cap, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst, "adacpp.quads");
            WGPUBindGroupEntry smp = WGPU_BIND_GROUP_ENTRY_INIT;
            smp.sampler = cache->sprite_sampler.get();
            quad_bind =
                make_bind(cache->sprite_frame_layout,
                          {buffer_entry(sprite_frame_buf.get()), buffer_entry(quad_buf.get()), smp}, "adacpp.quads");
            smp.sampler = cache->get_nearest_sampler();
            quad_bind_nearest = make_bind(cache->sprite_frame_layout,
                                          {buffer_entry(sprite_frame_buf.get()), buffer_entry(quad_buf.get()), smp},
                                          "adacpp.quads_nearest");
        }
        wgpuQueueWriteBuffer(queue, quad_buf.get(), 0, quad_data_scratch.data(), quad_data_scratch.size() * 4);
        write_sprite_frame();
    }

    // The depth-tested quads (after the transparent instances) or the kOnTop ones (after the kOnTop
    // instances): one draw each, since each has its own texture. Leaves its own bind groups set.
    bool draw_quads(WGPURenderPassEncoder pass, RenderStats &st, bool on_top) {
        const size_t first = on_top ? quad_tested_count : 0, last = on_top ? quad_items.size() : quad_tested_count;
        if (first == last)
            return false;
        WGPURenderPipeline bound = nullptr;
        WGPUBindGroup bound_group = nullptr;
        const WGPUTextureFormat cf = scene_format();
        for (size_t i = first; i < last; ++i) {
            const QuadDesc &d = *quads[quad_items[i].id];
            const SpritePipe kind = on_top                     ? SpritePipe::QuadUntested
                                    : (d.flags & kDepthOffset) ? SpritePipe::QuadFront
                                                               : SpritePipe::QuadTested;
            WGPURenderPipeline p = cache->get_sprite(kind, cf, depth_format, target_samples);
            if (p != bound) {
                wgpuRenderPassEncoderSetPipeline(pass, p);
                bound = p;
            }
            WGPUBindGroup group = (d.flags & kNearest) ? quad_bind_nearest.get() : quad_bind.get();
            if (group != bound_group) {
                wgpuRenderPassEncoderSetBindGroup(pass, 0, group, 0, nullptr);
                bound_group = group;
            }
            const Texture &t = d.texture == kNoTexture ? white : *textures[d.texture];
            wgpuRenderPassEncoderSetBindGroup(pass, 1, t.bind.get(), 0, nullptr);
            wgpuRenderPassEncoderDraw(pass, 6, 1, 0, uint32_t(i));
            st.draw_calls++;
        }
        return true;
    }

    // The sprites, last in the frame: sorted as three.js sorts transparent objects (render order, then back
    // to front, then id), one draw each since each has its own texture.
    void draw_sprites(WGPURenderPassEncoder pass, RenderStats &st) {
        sprite_items_scratch.clear();
        for (uint32_t id = 0; id < sprites.size(); ++id) {
            if (!sprites[id] || (sprites[id]->flags & kSpriteHidden))
                continue;
            const SpriteDesc &d = *sprites[id];
            if (d.texture != kNoTexture && (d.texture >= textures.size() || !textures[d.texture]))
                continue;
            // View-space z of the anchor: more negative is farther away.
            const float z = view[2] * d.position[0] + view[6] * d.position[1] + view[10] * d.position[2] + view[14];
            sprite_items_scratch.push_back({d.render_order, z, id});
        }
        if (sprite_items_scratch.empty())
            return;
        std::stable_sort(sprite_items_scratch.begin(), sprite_items_scratch.end(),
                         [](const SpriteItem &a, const SpriteItem &b) {
                             return a.order != b.order ? a.order < b.order : a.depth < b.depth;
                         });

        ensure_sprite_frame();
        constexpr size_t words = kSpriteBytes / 4;
        sprite_data_scratch.assign(sprite_items_scratch.size() * words, 0);
        for (size_t i = 0; i < sprite_items_scratch.size(); ++i) {
            const SpriteDesc &d = *sprites[sprite_items_scratch[i].id];
            const float f[12] = {d.position[0], d.position[1], d.position[2], d.rotation, d.scale[0], d.scale[1],
                                 d.center[0],   d.center[1],   d.color[0],    d.color[1], d.color[2], d.color[3]};
            std::memcpy(sprite_data_scratch.data() + i * words, f, sizeof(f));
            sprite_data_scratch[i * words + 12] = d.flags;
        }
        if (sprite_data_scratch.size() * 4 > sprite_cap || !sprite_buf) {
            sprite_cap = std::max<size_t>(sprite_data_scratch.size() * 4 * 2, 1024);
            sprite_buf = make_buffer(sprite_cap, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst, "adacpp.sprites");
            WGPUBindGroupEntry smp = WGPU_BIND_GROUP_ENTRY_INIT;
            smp.sampler = cache->sprite_sampler.get();
            sprite_bind = make_bind(cache->sprite_frame_layout,
                                    {buffer_entry(sprite_frame_buf.get()), buffer_entry(sprite_buf.get()), smp},
                                    "adacpp.sprites");
        }
        wgpuQueueWriteBuffer(queue, sprite_buf.get(), 0, sprite_data_scratch.data(), sprite_data_scratch.size() * 4);
        write_sprite_frame();

        wgpuRenderPassEncoderSetBindGroup(pass, 0, sprite_bind.get(), 0, nullptr);
        WGPURenderPipeline bound = nullptr;
        const WGPUTextureFormat cf = scene_format();
        for (uint32_t i = 0; i < sprite_items_scratch.size(); ++i) {
            const SpriteDesc &d = *sprites[sprite_items_scratch[i].id];
            WGPURenderPipeline p =
                cache->get_sprite((d.flags & kSpriteDepthTest) ? SpritePipe::SpriteTested : SpritePipe::SpriteUntested,
                                  cf, depth_format, target_samples);
            if (p != bound) {
                wgpuRenderPassEncoderSetPipeline(pass, p);
                bound = p;
            }
            const Texture &t = d.texture == kNoTexture ? white : *textures[d.texture];
            wgpuRenderPassEncoderSetBindGroup(pass, 1, t.bind.get(), 0, nullptr);
            wgpuRenderPassEncoderDraw(pass, 6, 1, 0, i);
            st.draw_calls++;
        }
    }

    // GPU culling: the clusters of the instances drawn outside the indirect lists (capped solids, which need
    // every face in view, occluded or not, and kOnTop triangles, which nothing occludes), culled on the CPU
    // into `visible_buf`.
    void cull_direct(const Mat4 &view_proj, const float cam[3]) {
        RenderStats scratch;
        uint32_t vis_cursor = 0;
        for (uint32_t i = 0; i < tri_inst_count; ++i) {
            Instance *inst = order[i];
            inst->vis_count = 0;
            const Geometry &g = geometry(inst->geometry);
            const bool top = (inst->desc.flags & (kHidden | kOnTop)) == kOnTop;
            if (top || cap_source(*inst, g))
                cull(*inst, view_proj, cam, vis_cursor, scratch);
        }
        if (vis_cursor > 0)
            wgpuQueueWriteBuffer(queue, visible_buf.get(), 0, visible.data(), size_t(vis_cursor) * 8);
    }

    static void end_pass(WGPURenderPassEncoder pass) {
        wgpuRenderPassEncoderEnd(pass);
        wgpuRenderPassEncoderRelease(pass);
    }

    void submit(WGPUCommandEncoder enc) {
        WGPUCommandBufferDescriptor cd = WGPU_COMMAND_BUFFER_DESCRIPTOR_INIT;
        WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, &cd);
        wgpuQueueSubmit(queue, 1, &cmd);
        wgpuCommandBufferRelease(cmd);
        wgpuCommandEncoderRelease(enc);
    }

    void render(WGPUTextureView target, uint32_t w, uint32_t h, RenderStats &st) {
        if (w == 0 || h == 0)
            return;
        ensure_targets(w, h);
        if (structure_dirty)
            rebuild_structure();
        const bool moved = pose_floating();
        if (instances_dirty)
            upload_instances();
        else if (moved)
            upload_dirty_instances();
        if (opaque_order_dirty)
            rebuild_opaque_order();
        if (segstate_dirty)
            upload_segstate();
        if (ramps_dirty)
            upload_ramps();
        if (mode && mode->materials_dirty)
            upload_materials();
        if (env.enabled)
            environment->ensure_built();
        fx_variant = effects_in_use();
        WGPUTextureView scene_target = target;
        if (hdr()) {
            if (!post_chain)
                post_chain = std::make_unique<detail::PostChain>(device, queue, color_format);
            post_chain->ensure(w, h);
            scene_target = post_chain->hdr_view();
        }

        sprite_frame_written = false;
        const SteelCut steel_cut(*this);
        const Mat4 view_proj = webgpu_view_proj();
        float cam[3];
        write_frame(frame_buf.get(), view_proj, cam);
        prepare_particles();

        st = RenderStats{};
        st.instances = uint32_t(order.size());
        st.clusters_total = tri_item_count;
        st.line_chunks_total = item_count - tri_item_count;
        st.triangles_total = scene_triangles;
        for (auto &g : geometries)
            st.geometries += g ? 1 : 0;
        sort_draw_order();
        prepare_quads();

        WGPUCommandEncoderDescriptor ed = WGPU_COMMAND_ENCODER_DESCRIPTOR_INIT;
        WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(device, &ed);
        ++frame_serial;
        gpu_timing_begin_frame();
        detail::OceanReflection reflection;
        if (mode)
            reflection = encode_presentation(enc, view_proj, cam);
        if (cull_occlusion && item_count > 0 && scene_triangles >= kOcclusionMinTriangles)
            encode_gpu_culled(enc, scene_target, view_proj, cam, st, reflection);
        else
            encode_cpu_culled(enc, scene_target, view_proj, cam, st, reflection);
        if (hdr())
            post_chain->encode(enc, target, post); // not timed
        PendingTiming *timing = gpu_timing_encode(enc, st.gpu_culled);
        gpu_timing_active = false;
        submit(enc);
        gpu_timing_read(timing);
        gpu_timing_fill(st);
    }

    bool particles_ready = false; // this frame has particles to draw (prepare_particles)

    void prepare_particles() {
        particles_ready = false;
        particle_emitters_scratch.clear();
        for (const auto &e : emitters)
            if (e && detail::Particles::alive(*e, time))
                particle_emitters_scratch.push_back(e.get());
        if (particle_emitters_scratch.empty())
            return;
        if (!particles)
            particles = std::make_unique<detail::Particles>(device, queue);
        particles_ready = particles->prepare(particle_emitters_scratch, view, webgpu_proj(), time, hdr());
    }

    // The particles, after the transparent instances. Leaves their own bind group 0 set; returns whether it did.
    bool draw_particles(WGPURenderPassEncoder pass, RenderStats &st) {
        if (!particles_ready)
            return false;
        st.draw_calls += particles->draw(pass, scene_format(), depth_format, target_samples);
        return true;
    }

    void encode_cpu_culled(WGPUCommandEncoder enc, WGPUTextureView target, const Mat4 &view_proj, const float cam[3],
                           RenderStats &st, const detail::OceanReflection &reflection) {
        auto t0 = std::chrono::steady_clock::now();
        uint32_t vis_cursor = 0;
        for (uint32_t i = 0; i < tri_inst_count; ++i) {
            Instance *inst = order[i];
            inst->vis_count = 0;
            if (!(inst->desc.flags & kHidden))
                cull(*inst, view_proj, cam, vis_cursor, st);
        }
        if (vis_cursor > 0)
            wgpuQueueWriteBuffer(queue, visible_buf.get(), 0, visible.data(), size_t(vis_cursor) * 8);

        // Frustum-cull non-triangle (line/point) instances when frustum culling is active.
        const std::vector<char> *list_in_view = nullptr;
        if (cull_frustum && tri_inst_count < order.size()) {
            const auto world_planes = frustum_planes(view_proj);
            in_view_scratch.assign(order.size(), 1);
            for (size_t i = tri_inst_count; i < order.size(); ++i) {
                Instance *inst = order[i];
                if (!(inst->desc.flags & (kHidden | kOnTop)))
                    in_view_scratch[inst->gpu_index] = instance_in_view(*inst, world_planes) ? 1 : 0;
            }
            list_in_view = &in_view_scratch;
        }
        st.cull_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        const bool ocean = ocean_on();
        if (ocean)
            ensure_scene_copy();
        WGPURenderPassEncoder pass =
            begin_pass(enc, target, true, !ocean, "adacpp.main", ocean ? mode->scene_copy_view.get() : nullptr);
        if (ocean)
            draw_ocean_sky(pass, frame_bind.get());
        wgpuRenderPassEncoderSetBindGroup(pass, 0, frame_bind.get(), 0, nullptr);
        Drawer d{*this, pass, st};
        d.lists(false, true, list_in_view);
        d.tris(false, nullptr, nullptr);
        d.lists(false, false, list_in_view);
        draw_caps(d, view_proj);
        if (ocean) {
            pass = encode_ocean(enc, pass, target, frame_bind.get(), reflection);
            d.pass = pass; // a new pass has nothing bound yet
            d.bound = nullptr;
            d.bound_geom = nullptr;
        }
        wgpuRenderPassEncoderSetBindGroup(pass, 0, frame_bind.get(), 0, nullptr);
        d.blended(nullptr, list_in_view);
        const bool drew_particles = draw_particles(pass, st);
        if (draw_quads(pass, st, false) || drew_particles) {
            d.bound = nullptr;
            d.bound_geom = nullptr;
            wgpuRenderPassEncoderSetBindGroup(pass, 0, frame_bind.get(), 0, nullptr);
        }
        d.on_top();
        draw_quads(pass, st, true);
        draw_sprites(pass, st);
        end_pass(pass);
    }

    // Two-pass occlusion culling, see kCullWGSL. All on the GPU; the CPU only drops whole instances outside
    // the frustum so their (empty) indirect draws are not encoded.
    void encode_gpu_culled(WGPUCommandEncoder enc, WGPUTextureView target, const Mat4 &view_proj, const float cam[3],
                           RenderStats &st, const detail::OceanReflection &reflection) {
        auto t0 = std::chrono::steady_clock::now();
        st.gpu_culled = true;
        ensure_gpu_cull_data();
        ensure_hzb(target_w, target_h);
        if (cull_binds_dirty)
            create_cull_binds();
        const auto planes = frustum_planes(view_proj);
        uint32_t frame[kCullFrameBytes / 4] = {};
        std::memcpy(frame, view_proj.data(), 64);
        for (int p = 0; p < 6; ++p)
            std::memcpy(frame + 16 + p * 4, planes[p].data(), 16);
        const float cam_pos[4] = {cam[0], cam[1], cam[2], ortho ? 0.0f : 1.0f};
        std::memcpy(frame + 40, cam_pos, 16);
        const float size[2] = {float(target_w), float(target_h)};
        std::memcpy(frame + 44, size, 8);
        frame[48] = hzb_levels;
        frame[49] = (cull_frustum ? 1u : 0u) | (cull_cone ? 2u : 0u) | 4u;
        frame[50] = item_count;
        frame[51] = uint32_t(order.size()); // where the far edge chunks' arguments start
        std::memcpy(frame + 46, &edge_far_px, 4);
        std::memcpy(frame + 47, &edge_min_px, 4);
        // Perspective: the projection's scales and where its centre lies in ndc, out of view_proj, for the
        // cull's sphere rectangles (sphere_rect in kCullWGSL).
        float proj[4] = {1.0f, 1.0f, 0.0f, 0.0f};
        const float wx = view_proj[3], wy = view_proj[7], wz = view_proj[11];
        const float wl = std::sqrt(wx * wx + wy * wy + wz * wz);
        if (!ortho && wl > 0.0f) {
            for (int a = 0; a < 2; ++a) {
                const float rx = view_proj[a], ry = view_proj[4 + a], rz = view_proj[8 + a];
                const float along = (rx * wx + ry * wy + rz * wz) / wl; // the part along the view direction
                const float px = rx - along * wx / wl, py = ry - along * wy / wl, pz = rz - along * wz / wl;
                proj[a] = std::sqrt(px * px + py * py + pz * pz) / wl;
                proj[2 + a] = along / wl;
            }
        }
        std::memcpy(frame + 52, proj, 16);
        wgpuQueueWriteBuffer(queue, cull_frame_buf.get(), 0, frame, sizeof(frame));
        write_args_template();
        const uint32_t zeros[kCounters] = {};
        wgpuQueueWriteBuffer(queue, counters_buf.get(), 0, zeros, sizeof(zeros));

        in_view_scratch.assign(order.size(), 0);
        for (Instance *inst : order)
            in_view_scratch[inst->gpu_index] = !cull_frustum || instance_in_view(*inst, planes) ? 1 : 0;
        cull_direct(view_proj, cam);
        st.cull_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        const uint32_t groups = (item_count + 63) / 64;
        const uint32_t groups_x = std::min(groups, 65535u), groups_y = (groups + groups_x - 1) / groups_x;
        WGPUComputePassDescriptor cd = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
        cd.label = sv("adacpp.cull_early");
        cd.timestampWrites = gpu_pass("cull_early");
        WGPUComputePassEncoder cp = wgpuCommandEncoderBeginComputePass(enc, &cd);
        wgpuComputePassEncoderSetPipeline(cp, cache->cull_early.get());
        wgpuComputePassEncoderSetBindGroup(cp, 0, cull_bind_early.get(), 0, nullptr);
        wgpuComputePassEncoderDispatchWorkgroups(cp, groups_x, groups_y, 1);
        wgpuComputePassEncoderEnd(cp);
        wgpuComputePassEncoderRelease(cp);

        const bool ocean = ocean_on();
        WGPURenderPassEncoder pass = begin_pass(enc, target, true, false, "early");
        if (ocean)
            draw_ocean_sky(pass, frame_bind_early.get());
        wgpuRenderPassEncoderSetBindGroup(pass, 0, frame_bind_early.get(), 0, nullptr);
        Drawer early{*this, pass, st};
        early.lists(false, true, &in_view_scratch);
        early.tris(false, args_early_buf.get(), &in_view_scratch);
        end_pass(pass);

        const bool split = gpu_timing_active && gpu_timing_mode >= 2;
        cd.label = sv("adacpp.hzb_cull_late");
        cd.timestampWrites = gpu_pass(split ? "hzb" : "hzb_cull_late");
        cp = wgpuCommandEncoderBeginComputePass(enc, &cd);
        wgpuComputePassEncoderSetPipeline(cp, (target_samples > 1 ? cache->hzb_init : cache->hzb_init_ss).get());
        wgpuComputePassEncoderSetBindGroup(cp, 0, hzb_init_bind.get(), 0, nullptr);
        wgpuComputePassEncoderDispatchWorkgroups(cp, (target_w + 7) / 8, (target_h + 7) / 8, 1);
        wgpuComputePassEncoderSetPipeline(cp, cache->hzb_reduce.get());
        for (uint32_t l = 1; l < hzb_levels; ++l) {
            const uint32_t lw = std::max(1u, target_w >> l), lh = std::max(1u, target_h >> l);
            wgpuComputePassEncoderSetBindGroup(cp, 0, hzb_reduce_binds[l - 1].get(), 0, nullptr);
            wgpuComputePassEncoderDispatchWorkgroups(cp, (lw + 7) / 8, (lh + 7) / 8, 1);
        }
        if (split) {
            wgpuComputePassEncoderEnd(cp);
            wgpuComputePassEncoderRelease(cp);
            cd.timestampWrites = gpu_pass("cull_late");
            cp = wgpuCommandEncoderBeginComputePass(enc, &cd);
        }
        wgpuComputePassEncoderSetPipeline(cp, cache->cull_late.get());
        wgpuComputePassEncoderSetBindGroup(cp, 0, cull_bind_late.get(), 0, nullptr);
        wgpuComputePassEncoderDispatchWorkgroups(cp, groups_x, groups_y, 1);
        wgpuComputePassEncoderEnd(cp);
        wgpuComputePassEncoderRelease(cp);

        if (ocean)
            ensure_scene_copy();
        const WGPUTextureView copy = ocean ? mode->scene_copy_view.get() : nullptr;
        pass = begin_pass(enc, target, false, !split && !ocean, split ? "late_tris" : "late", split ? nullptr : copy);
        wgpuRenderPassEncoderSetBindGroup(pass, 0, frame_bind_late.get(), 0, nullptr);
        Drawer late{*this, pass, st};
        late.tris(false, args_late_buf.get(), &in_view_scratch);
        if (split) {
            // Diagnosis only: the rest (lines and feature edges first) in a pass of its own, timed apart.
            end_pass(pass);
            pass = begin_pass(enc, target, false, !ocean, "late_lines", copy);
            wgpuRenderPassEncoderSetBindGroup(pass, 0, frame_bind_late.get(), 0, nullptr);
            late.pass = pass;
            late.bound = nullptr;
            late.bound_geom = nullptr;
        }
        late.line_args = args_late_buf.get();
        late.lists(false, false, &in_view_scratch);
        late.line_args = nullptr;
        draw_caps(late, view_proj);
        if (ocean) {
            pass = encode_ocean(enc, pass, target, frame_bind_late.get(), reflection);
            late.pass = pass; // a new pass has nothing bound yet
            late.bound = nullptr;
            late.bound_geom = nullptr;
        }
        wgpuRenderPassEncoderSetBindGroup(pass, 0, frame_bind_late.get(), 0, nullptr);
        late.blended(args_late_buf.get(), &in_view_scratch);
        if (draw_particles(pass, st)) {
            late.bound = nullptr;
            late.bound_geom = nullptr;
        }
        if (draw_quads(pass, st, false)) {
            late.bound = nullptr;
            late.bound_geom = nullptr;
        }
        wgpuRenderPassEncoderSetBindGroup(pass, 0, frame_bind.get(), 0, nullptr);
        late.on_top();
        draw_quads(pass, st, true);
        draw_sprites(pass, st);
        end_pass(pass);
    }

    struct PendingStats {
        Impl *impl = nullptr;
        std::shared_ptr<bool> alive;
        BufferRef readback;
        RenderStats stats;
        std::function<void(const RenderStats &)> done;
    };

    void read_cull_stats(const RenderStats &last, std::function<void(const RenderStats &)> done) {
        if (!last.gpu_culled || !counters_buf) {
            done(last);
            return;
        }
        auto *pending = new PendingStats();
        pending->impl = this;
        pending->alive = alive;
        pending->stats = last;
        pending->done = std::move(done);
        if (!stats_readback_pool.empty()) {
            pending->readback = std::move(stats_readback_pool.back());
            stats_readback_pool.pop_back();
        } else {
            pending->readback =
                make_buffer(kCounters * 4, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead, "adacpp.cull_readback");
        }
        WGPUCommandEncoderDescriptor ed = WGPU_COMMAND_ENCODER_DESCRIPTOR_INIT;
        WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(device, &ed);
        wgpuCommandEncoderCopyBufferToBuffer(enc, counters_buf.get(), 0, pending->readback.get(), 0, kCounters * 4);
        submit(enc);
        WGPUBufferMapCallbackInfo cb = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
#ifdef __EMSCRIPTEN__
        cb.mode = WGPUCallbackMode_AllowSpontaneous;
#else
        cb.mode = WGPUCallbackMode_AllowProcessEvents;
#endif
        cb.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void *ud1, void *) {
            std::unique_ptr<PendingStats> p(static_cast<PendingStats *>(ud1));
            if (status == WGPUMapAsyncStatus_Success) {
                uint32_t c[kCounters];
                std::memcpy(c, wgpuBufferGetConstMappedRange(p->readback.get(), 0, sizeof(c)), sizeof(c));
                wgpuBufferUnmap(p->readback.get());
                p->stats.clusters_drawn = uint64_t(c[0]) + c[2];
                p->stats.triangles_drawn = uint64_t(c[1]) + c[3];
                p->stats.clusters_occluded = c[4];
                p->stats.line_chunks_drawn = c[5];
                p->stats.line_chunks_far = c[6];
                p->stats.line_vertices_drawn = c[7];
                if (*p->alive && p->impl->stats_readback_pool.size() < 4)
                    p->impl->stats_readback_pool.push_back(std::move(p->readback));
            }
            p->done(p->stats);
        };
        cb.userdata1 = pending;
        wgpuBufferMapAsync(pending->readback.get(), WGPUMapMode_Read, 0, kCounters * 4, cb);
    }
};

Renderer::Renderer(WGPUDevice device, WGPUTextureFormat color_format)
    : impl_(std::make_unique<Impl>(device, color_format)) {}
Renderer::~Renderer() = default;

uint32_t Renderer::add_geometry(const GeometryDesc &desc) {
    return impl_->add_geometry(desc);
}

void Renderer::prepare_geometry(const GeometryDesc &desc, std::vector<uint8_t> &out) {
    Impl::prepare_bytes(desc, out);
}

uint32_t Renderer::add_prepared_geometry(const uint8_t *bytes, size_t size, size_t *used) {
    return impl_->add_prepared(bytes, size, used);
}

void Renderer::update_colors(uint32_t geometry, const uint32_t *colors, size_t count) {
    auto &g = impl_->geometry(geometry);
    if (count < g.vertex_count)
        throw std::invalid_argument("adacpp.render: update_colors needs one colour per vertex");
    if (!g.has_colors) {
        g.colors = impl_->upload(colors, size_t(g.vertex_count) * 4, "adacpp.colors");
        g.has_colors = true;
        impl_->bind_geometry(g);
        impl_->instances_dirty = true; // the vertex-colour flag is masked by has_colors
        impl_->instances_all_dirty = true;
    } else {
        wgpuQueueWriteBuffer(impl_->queue, g.colors.get(), 0, colors, size_t(g.vertex_count) * 4);
    }
}

void Renderer::update_morph(uint32_t geometry, const float *morph, size_t vertex_count) {
    auto &g = impl_->geometry(geometry);
    if (vertex_count < g.vertex_count)
        throw std::invalid_argument("adacpp.render: update_morph needs one displacement per vertex");
    float ext = 0.0f;
    for (size_t v = 0; v < g.vertex_count; ++v) {
        float d2 =
            morph[v * 3] * morph[v * 3] + morph[v * 3 + 1] * morph[v * 3 + 1] + morph[v * 3 + 2] * morph[v * 3 + 2];
        ext = std::max(ext, d2);
    }
    // Per-cluster extents would need the cluster vertex lists on the CPU; bound every cluster by the
    // geometry-wide maximum instead (conservative: never culls a visible cluster).
    g.morph_extent = std::sqrt(ext);
    for (auto &c : g.clusters)
        c.morph_extent = g.morph_extent;
    if (!g.line_chunks.empty()) {
        // The chunks' items are only written again for an instance whose place changed: say so.
        for (auto &c : g.line_chunks)
            c.morph_extent = g.morph_extent;
        for (auto *inst : impl_->order)
            if (inst->geometry == geometry)
                inst->items_base = kNoItems;
        impl_->line_items_dirty = true;
    }
    if (!g.has_morph) {
        g.morph = impl_->upload(morph, size_t(g.vertex_count) * 12, "adacpp.morph");
        g.has_morph = true;
        impl_->bind_geometry(g);
    } else {
        wgpuQueueWriteBuffer(impl_->queue, g.morph.get(), 0, morph, size_t(g.vertex_count) * 12);
    }
    impl_->instances_dirty = true;
    impl_->instances_all_dirty = true;
    if (g.topology == Topology::Triangles)
        impl_->gpu_cull_dirty = true;
}

void Renderer::remove_geometry(uint32_t geometry) {
    const bool is_tri = impl_->geometry(geometry).topology == Topology::Triangles;
    for (auto &inst : impl_->instances)
        if (inst && inst->geometry == geometry) {
            impl_->paint.erase(inst->id); // the id is given out again
            inst.reset();
        }
    impl_->geometries[geometry].reset();
    impl_->structure_dirty = true;
    if (is_tri)
        impl_->tri_structure_dirty = true;
    impl_->bounds_dirty = true;
}

uint32_t Renderer::segment_count(uint32_t geometry) const {
    return uint32_t(impl_->geometry(geometry).segments.size());
}

uint32_t Renderer::add_instance(uint32_t geometry) {
    auto &g = impl_->geometry(geometry);
    auto inst = std::make_unique<Impl::Instance>();
    inst->geometry = geometry;
    inst->segstate.assign(g.segments.size() * 2, 0);
    impl_->structure_dirty = true;
    if (g.topology == Topology::Triangles)
        impl_->tri_structure_dirty = true;
    impl_->bounds_dirty = true;
    auto &list = impl_->instances;
    for (uint32_t id = 0; id < list.size(); ++id) {
        if (!list[id]) {
            inst->id = id;
            list[id] = std::move(inst);
            return id;
        }
    }
    const uint32_t id = uint32_t(list.size());
    inst->id = id;
    list.push_back(std::move(inst));
    return id;
}

void Renderer::set_instance(uint32_t instance, const InstanceDesc &desc) {
    auto &inst = impl_->instance(instance);
    if (inst.desc.flags != desc.flags)
        impl_->opaque_order_dirty = true;
    inst.desc = desc;
    inst.inst_dirty = true;
    impl_->instances_dirty = true;
    impl_->bounds_dirty = true;
}

void Renderer::set_instance_model(uint32_t instance, const float model[16]) {
    auto &inst = impl_->instance(instance);
    std::copy(model, model + 16, inst.desc.model.begin());
    inst.inst_dirty = true;
    impl_->instances_dirty = true;
    impl_->bounds_dirty = true;
}

void Renderer::set_instance_floating(uint32_t instance, uint32_t group) {
    auto &inst = impl_->instance(instance);
    group = std::min(group, kMaxFloatingGroups);
    if (inst.floating == group)
        return;
    inst.floating = uint8_t(group);
    inst.inst_dirty = true;
    impl_->instances_dirty = true;
    impl_->bounds_dirty = true;
}

const InstanceDesc &Renderer::instance_desc(uint32_t instance) const {
    return impl_->instance(instance).desc;
}

void Renderer::set_segment_states(uint32_t instance, const uint32_t *packed, size_t segment_count) {
    auto &inst = impl_->instance(instance);
    const size_t n = std::min(segment_count * 2, inst.segstate.size());
    std::copy(packed, packed + n, inst.segstate.begin());
    bool any_h = false;
    for (size_t s = 0; 2 * s + 1 < inst.segstate.size(); ++s) {
        if (inst.segstate[2 * s + 1] & kSegmentHidden) {
            any_h = true;
            break;
        }
    }
    if (any_h != inst.any_seg_hidden) {
        inst.any_seg_hidden = any_h;
        inst.inst_dirty = true;
        impl_->instances_dirty = true;
    }
    if (any_h) {
        inst.cluster_hidden_dirty = true;
    } else {
        inst.cluster_hidden.clear();
        inst.cluster_hidden_dirty = false;
    }
    inst.seg_dirty = true;
    impl_->segstate_dirty = true;
}

void Renderer::remove_instance(uint32_t instance) {
    const bool is_tri = impl_->geometry(impl_->instance(instance).geometry).topology == Topology::Triangles;
    impl_->instances[instance].reset();
    impl_->paint.erase(instance); // the id is given out again
    impl_->structure_dirty = true;
    if (is_tri)
        impl_->tri_structure_dirty = true;
    impl_->bounds_dirty = true;
}

uint32_t Renderer::add_texture(const uint8_t *rgba, uint32_t width, uint32_t height, bool mipmaps) {
    auto t = std::make_unique<Impl::Texture>();
    t->mipmaps = mipmaps;
    impl_->set_texture(*t, rgba, width, height);
    auto &list = impl_->textures;
    for (uint32_t id = 0; id < list.size(); ++id) {
        if (!list[id]) {
            list[id] = std::move(t);
            return id;
        }
    }
    list.push_back(std::move(t));
    return uint32_t(list.size() - 1);
}

void Renderer::update_texture(uint32_t texture, const uint8_t *rgba, uint32_t width, uint32_t height) {
    if (texture >= impl_->textures.size() || !impl_->textures[texture])
        throw std::out_of_range("adacpp.render: unknown texture " + std::to_string(texture));
    impl_->set_texture(*impl_->textures[texture], rgba, width, height);
}

void Renderer::remove_texture(uint32_t texture) {
    if (texture >= impl_->textures.size() || !impl_->textures[texture])
        throw std::out_of_range("adacpp.render: unknown texture " + std::to_string(texture));
    impl_->textures[texture].reset();
}

uint32_t Renderer::add_sprite() {
    auto &list = impl_->sprites;
    for (uint32_t id = 0; id < list.size(); ++id) {
        if (!list[id]) {
            list[id] = std::make_unique<SpriteDesc>();
            return id;
        }
    }
    list.push_back(std::make_unique<SpriteDesc>());
    return uint32_t(list.size() - 1);
}

void Renderer::set_sprite(uint32_t sprite, const SpriteDesc &desc) {
    if (sprite >= impl_->sprites.size() || !impl_->sprites[sprite])
        throw std::out_of_range("adacpp.render: unknown sprite " + std::to_string(sprite));
    *impl_->sprites[sprite] = desc;
}

void Renderer::remove_sprite(uint32_t sprite) {
    if (sprite >= impl_->sprites.size() || !impl_->sprites[sprite])
        throw std::out_of_range("adacpp.render: unknown sprite " + std::to_string(sprite));
    impl_->sprites[sprite].reset();
}

uint32_t Renderer::add_quad() {
    impl_->bounds_dirty = true;
    auto &list = impl_->quads;
    for (uint32_t id = 0; id < list.size(); ++id)
        if (!list[id]) {
            list[id] = std::make_unique<QuadDesc>();
            return id;
        }
    list.push_back(std::make_unique<QuadDesc>());
    return uint32_t(list.size() - 1);
}

void Renderer::set_quad(uint32_t quad, const QuadDesc &desc) {
    if (quad >= impl_->quads.size() || !impl_->quads[quad])
        throw std::out_of_range("adacpp.render: unknown quad " + std::to_string(quad));
    *impl_->quads[quad] = desc;
    impl_->bounds_dirty = true;
}

void Renderer::remove_quad(uint32_t quad) {
    if (quad >= impl_->quads.size() || !impl_->quads[quad])
        throw std::out_of_range("adacpp.render: unknown quad " + std::to_string(quad));
    impl_->quads[quad].reset();
    impl_->bounds_dirty = true;
}

void Renderer::clear() {
    impl_->instances.clear();
    impl_->paint.clear();
    impl_->geometries.clear();
    impl_->sprites.clear();
    impl_->quads.clear();
    impl_->textures.clear();
    impl_->lights.clear();
    impl_->ramps.clear();
    impl_->emitters.clear();
    impl_->ramps_dirty = true;
    impl_->structure_dirty = true;
    impl_->tri_structure_dirty = true;
    impl_->bounds_dirty = true;
}

namespace {
// A free slot of `list` (or a new one at its end), holding a default-made T.
template <typename T> uint32_t add_slot(std::vector<std::unique_ptr<T>> &list, size_t limit, const char *what) {
    for (uint32_t id = 0; id < list.size(); ++id)
        if (!list[id]) {
            list[id] = std::make_unique<T>();
            return id;
        }
    if (list.size() >= limit)
        throw std::length_error(std::string("adacpp.render: too many ") + what);
    list.push_back(std::make_unique<T>());
    return uint32_t(list.size() - 1);
}
template <typename T> T &slot(std::vector<std::unique_ptr<T>> &list, uint32_t id, const char *what) {
    if (id >= list.size() || !list[id])
        throw std::out_of_range(std::string("adacpp.render: unknown ") + what + " " + std::to_string(id));
    return *list[id];
}
} // namespace

void Renderer::set_post(const PostSettings &post) {
    const bool was = impl_->post.hdr;
    impl_->post = post;
    if (was != post.hdr)
        impl_->msaa_tex.reset(); // pipelines are looked up lazily per scene_format()
}

const PostSettings &Renderer::post() const {
    return impl_->post;
}

void Renderer::set_environment(const EnvironmentDesc &env) {
    const bool had_one = impl_->host_has_environment();
    impl_->env = env;
    impl_->host_env_on = env.enabled;
    if (!impl_->mode)
        return;
    auto &r = impl_->mode->replaced;
    const bool sky = std::exchange(r.env, false); // it stays when the ocean goes off
    if (!impl_->ocean_on() || impl_->host_has_environment())
        return;
    if (sky && !had_one) { // the ocean's sky is in place, and only what it gives back is another
        r.env = true;
        r.env_desc = env;
        impl_->env.enabled = true;
    } else {
        impl_->take_over_sky();
    }
}

const EnvironmentDesc &Renderer::environment() const {
    return impl_->env;
}

void Renderer::set_environment_map(const float *rgb, uint32_t width, uint32_t height) {
    if (!rgb || width == 0 || height == 0)
        throw std::invalid_argument("adacpp.render: environment map without pixels");
    fx::EnvImage img;
    img.width = width;
    img.height = height;
    img.rgb.assign(rgb, rgb + size_t(width) * height * 3);
    impl_->host_environment().set_image(std::move(img));
    impl_->host_env_image = true;
}

void Renderer::set_environment_hdr(const uint8_t *bytes, size_t size) {
    fx::EnvImage img = fx::decode_hdr(bytes, size); // throws before anything has changed
    impl_->host_environment().set_image(std::move(img));
    impl_->host_env_image = true;
}

void Renderer::reset_environment_map() {
    impl_->host_environment().set_image(fx::EnvImage{});
    impl_->host_env_image = false;
    if (impl_->ocean_on())
        impl_->take_over_sky();
}

void Renderer::set_presentation_mode(bool on) {
    impl_->set_mode(on);
}

bool Renderer::presentation_mode() const {
    return bool(impl_->mode);
}

// While the ocean is on and the host has no environment of its own (see host_has_environment), it supplies
// the environment's image (a procedural sky: fx::ocean_sky_environment) and a representative background colour
// sampled from it, and switches the environment on so the ocean (and the model's own surfaces) pick up its IBL.
// Turning the ocean, or the mode, off puts back what it replaced, each thing on its own: what the host has set
// meanwhile stays. The host has an environment of its own while the one it set is enabled, and while it has an image
// set (set_environment_map, set_environment_hdr): the ocean then draws against that, untouched. When the host switches
// it off, or resets the image, the ocean's sky is in its place again. set_background() alone does NOT count -- hosts
// call it routinely just to mirror a scene's own background colour.
void Renderer::set_ocean(const OceanDesc &desc) {
    impl_->ocean_desc = sanitize_ocean(desc);
    impl_->apply_ocean();
}

const OceanDesc &Renderer::ocean() const {
    return impl_->ocean_desc;
}

void Renderer::set_appearance(const AppearanceDesc &appearance) {
    const AppearanceDesc before = std::exchange(impl_->appearance, sanitize_appearance(appearance));
    const AppearanceDesc &now = impl_->appearance;
    if (now.sun_elevation != before.sun_elevation || now.sun_azimuth != before.sun_azimuth ||
        now.overcast != before.overcast)
        impl_->refresh_ocean_sky(); // costs a new environment image: only when the sky does change
}

const AppearanceDesc &Renderer::appearance() const {
    return impl_->appearance;
}

void Renderer::set_time(double seconds) {
    impl_->time = seconds;
}

double Renderer::time() const {
    return impl_->time;
}

uint32_t Renderer::add_point_light() {
    return add_slot(impl_->lights, 1u << 20, "point lights");
}

void Renderer::set_point_light(uint32_t light, const PointLightDesc &desc) {
    slot(impl_->lights, light, "point light") = desc;
}

void Renderer::remove_point_light(uint32_t light) {
    slot(impl_->lights, light, "point light");
    impl_->lights[light].reset();
}

uint32_t Renderer::add_emissive_ramp() {
    const uint32_t id = add_slot(impl_->ramps, kMaxEmissiveRamps, "emissive ramps");
    impl_->ramps_dirty = true;
    impl_->instances_dirty = true; // instances naming it by id now find it
    impl_->instances_all_dirty = true;
    impl_->segstate_dirty = true;
    impl_->segstate_all_dirty = true;
    return id;
}

void Renderer::set_emissive_ramp(uint32_t ramp, const EmissiveRampDesc &desc) {
    slot(impl_->ramps, ramp, "emissive ramp") = desc;
    impl_->ramps_dirty = true;
}

void Renderer::remove_emissive_ramp(uint32_t ramp) {
    slot(impl_->ramps, ramp, "emissive ramp");
    impl_->ramps[ramp].reset();
    // Forget it everywhere, so a ramp added later in the same slot lights nothing it did not ask for.
    for (auto &inst : impl_->instances) {
        if (!inst)
            continue;
        if (inst->desc.emissive_ramp == ramp)
            inst->desc.emissive_ramp = kNoRamp;
        for (uint8_t &s : inst->seg_ramp)
            if (s == ramp + 1)
                s = 0;
    }
    impl_->ramps_dirty = true;
    impl_->instances_dirty = true;
    impl_->instances_all_dirty = true;
    impl_->segstate_dirty = true;
    impl_->segstate_all_dirty = true;
}

void Renderer::set_segment_emissive(uint32_t instance, const uint32_t *segments, size_t count, uint32_t ramp) {
    auto &inst = impl_->instance(instance);
    const size_t n = inst.segstate.size() / 2;
    if (inst.seg_ramp.size() != n)
        inst.seg_ramp.assign(n, 0);
    const uint8_t s = ramp == kNoRamp || ramp >= kMaxEmissiveRamps ? 0 : uint8_t(ramp + 1);
    for (size_t i = 0; i < count; ++i)
        if (segments[i] < n)
            inst.seg_ramp[segments[i]] = s;
    inst.seg_dirty = true;
    impl_->segstate_dirty = true;
}

// One value a segment into `list` (`count` segments of the instance's `n`), and the shader's copy of them when the
// presentation mode is on: off, nothing of it is drawn or uploaded, and switching it on uploads all of it.
void Renderer::paint_segments(uint32_t instance, const uint32_t *segments, size_t count, bool finish, uint8_t value) {
    auto &inst = impl_->instance(instance);
    const size_t n = inst.segstate.size() / 2;
    auto &paint = impl_->paint[instance];
    auto &list = finish ? paint.finish : paint.material;
    list.resize(n, 0);
    for (size_t i = 0; i < count; ++i)
        if (segments[i] < n)
            list[segments[i]] = value;
    if (impl_->mode)
        inst.seg_dirty = impl_->segstate_dirty = true;
}

void Renderer::set_segment_finish(uint32_t instance, const uint32_t *segments, size_t count, float roughness) {
    const uint8_t s = !(roughness >= 0.0f) ? 0 : uint8_t(std::min(roughness * 255.0f, 254.0f)) + 1;
    paint_segments(instance, segments, count, true, s);
}

void Renderer::set_segment_material(uint32_t instance, const uint32_t *segments, size_t count, int32_t material_index) {
    const bool valid = material_index >= 0 && uint32_t(material_index) < kMaxSteelMaterials;
    paint_segments(instance, segments, count, false, valid ? uint8_t(material_index + 1) : 0);
}

void Renderer::set_steel_materials(const SteelMaterial *materials, size_t count) {
    count = std::min(count, size_t(kMaxSteelMaterials));
    const bool resized = count != impl_->materials.size();
    impl_->materials.clear();
    for (size_t i = 0; i < count; ++i)
        impl_->materials.push_back(sanitize_steel_material(materials[i]));
    if (!impl_->mode)
        return;
    impl_->mode->materials_dirty = true;
    if (resized) // an index may now be past the end, or no longer (append_paint)
        impl_->segstate_dirty = impl_->segstate_all_dirty = true;
}

uint32_t Renderer::add_emitter() {
    return add_slot(impl_->emitters, 1u << 16, "emitters");
}

void Renderer::set_emitter(uint32_t emitter, const EmitterDesc &desc) {
    slot(impl_->emitters, emitter, "emitter") = desc;
}

void Renderer::remove_emitter(uint32_t emitter) {
    slot(impl_->emitters, emitter, "emitter");
    impl_->emitters[emitter].reset();
}

bool Renderer::animating() const {
    return impl_->animating();
}

void Renderer::set_camera(const float view[16], const float proj_gl[16], bool orthographic) {
    std::copy(view, view + 16, impl_->view.begin());
    impl_->set_camera_gl(proj_gl);
    impl_->ortho = orthographic;
}

void Renderer::set_background(float r, float g, float b, float a) {
    impl_->clear[0] = r;
    impl_->clear[1] = g;
    impl_->clear[2] = b;
    impl_->clear[3] = a;
    if (impl_->mode) {
        impl_->mode->replaced.background = false; // it stays when the ocean goes off
        impl_->mode->replaced.background_set = impl_->ocean_on();
    }
}

void Renderer::set_clip_planes(const float *planes, size_t count) {
    count = std::min(count, kMaxClipPlanes);
    impl_->clip_planes.assign(planes, planes + count * 4);
}

void Renderer::set_section_caps(bool enabled) {
    impl_->caps_wanted = enabled;
    impl_->update_caps();
}

void Renderer::set_section_cap_color(float r, float g, float b, float a) {
    impl_->cap_color[0] = r;
    impl_->cap_color[1] = g;
    impl_->cap_color[2] = b;
    impl_->cap_color[3] = a;
}

void Renderer::set_lighting(float ambient, float diffuse) {
    impl_->ambient = ambient;
    impl_->diffuse = diffuse;
}

void Renderer::set_culling(bool frustum, bool cone, bool occlusion) {
    impl_->cull_frustum = frustum;
    impl_->cull_cone = cone;
    impl_->cull_occlusion = occlusion;
}

void Renderer::set_edge_min_face(float min_face_px) {
    impl_->edge_min_px = min_face_px > 0.0f ? min_face_px : 0.0f; // NaN: off
}

void Renderer::set_edge_lod(float far_radius_px) {
    impl_->edge_far_px = std::max(far_radius_px, 0.0f);
}

void Renderer::set_sample_count(uint32_t samples) {
    impl_->samples = samples <= 1 ? 1u : kSampleCount; // ensure_targets() remakes the targets on a change
}

uint32_t Renderer::sample_count() const {
    return impl_->samples;
}

void Renderer::set_gpu_timing(int mode) {
    impl_->gpu_timing_mode = std::clamp(mode, 0, 2);
}

void Renderer::read_cull_stats(std::function<void(const RenderStats &)> done) {
    impl_->read_cull_stats(stats_, std::move(done));
}

// The controller's matrices for a width x height target, as set_camera() would have been given them.
void Renderer::apply_controlled_camera(uint32_t width, uint32_t height) {
    camera_.set_viewport(width, height);
    // Near and far follow what is in the scene now, helpers and all: nothing drawn falls outside them.
    camera_.set_scene_bounds(bounds());
    camera_.set_open_foreground(impl_->ocean_on());
    impl_->view = camera_.view();
    impl_->proj = camera_.projection_reversed_z(camera_.aspect());
    impl_->ortho = camera_.orthographic();
}

void Renderer::render(WGPUTextureView target, uint32_t width, uint32_t height) {
    if (camera_controlled_)
        apply_controlled_camera(width, height);
    impl_->render(target, width, height, stats_);
}

void Renderer::pick(uint32_t x, uint32_t y, uint32_t width, uint32_t height,
                    std::function<void(const PickResult &)> done, bool snap) {
    if (camera_controlled_)
        apply_controlled_camera(width, height);
    impl_->pick(x, y, width, height, std::move(done), snap);
}

std::array<float, 6> Renderer::bounds() const {
    return impl_->scene_bounds();
}

} // namespace adacpp::render
