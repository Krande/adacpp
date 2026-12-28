// Counts what the renderer draws and how much memory it holds on the GPU, from outside: the draw calls, by the label of
// the pipeline they are made with, and the bytes of the buffers and textures alive. Like wgpu_calls.h it wraps the
// calls at link time (the linker's --wrap, see render_frame.cmake), but it only counts, with no text and no look at the
// data, so that it can stay in while frames are timed; what an indirect draw
// was given is left for the caller to read. Include it in one source file only, and not beside wgpu_calls.h.
// Without ADACPP_TEST_WGPU_WORK (a linker that cannot wrap) it counts nothing: see kCounted.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <webgpu.h>

namespace wgpu_work {

struct Work {
    uint32_t draws = 0;         // of every kind
    uint32_t line_draws = 0;    // of them, the feature edges'
    uint64_t line_vertices = 0; // of the feature edges drawn directly; an indirect draw's are in `line_args`
};

inline Work now;                                        // since the caller last cleared it
inline int64_t live_bytes = 0;                          // buffers and textures, by their descriptors
inline std::unordered_map<const void *, int64_t> bytes; // of each of them
inline std::unordered_map<const void *, bool> edges;    // the pipelines, and whether they draw feature edges
// While `keep_args` is set: the buffer and the offset of the arguments of each indirect draw of feature edges, for the
// caller to read once the frame is done. The buffers can be copied from: see the wrapped wgpuDeviceCreateBuffer.
inline bool keep_args = false;
inline std::vector<std::pair<WGPUBuffer, uint64_t>> line_args;
inline bool drawing_edges = false; // the pipeline set last does

inline void add(const void *handle, int64_t size) {
    bytes[handle] = size;
    live_bytes += size;
}
// The renderer never adds a reference to a buffer or a texture, so a release is the end of it.
inline void remove(const void *handle) {
    if (const auto it = bytes.find(handle); it != bytes.end()) {
        live_bytes -= it->second;
        bytes.erase(it);
    }
}
inline void drew(uint64_t direct_vertices) {
    ++now.draws;
    if (drawing_edges) {
        ++now.line_draws;
        now.line_vertices += direct_vertices;
    }
}
inline int64_t texture_bytes(const WGPUTextureDescriptor &d) {
    int64_t texel = 4;
    if (d.format == WGPUTextureFormat_RGBA32Float || d.format == WGPUTextureFormat_RGBA32Uint)
        texel = 16;
    else if (d.format == WGPUTextureFormat_RGBA16Float || d.format == WGPUTextureFormat_RG32Float ||
             d.format == WGPUTextureFormat_Depth32FloatStencil8)
        texel = 8;
    int64_t size = 0;
    for (uint32_t level = 0; level < d.mipLevelCount; ++level)
        size += int64_t(std::max(1u, d.size.width >> level)) * std::max(1u, d.size.height >> level) *
                d.size.depthOrArrayLayers * d.sampleCount * texel;
    return size;
}

#ifdef ADACPP_TEST_WGPU_WORK
constexpr bool kCounted = true;
#else
constexpr bool kCounted = false;
#endif

} // namespace wgpu_work

#ifdef ADACPP_TEST_WGPU_WORK
// NOLINTBEGIN(bugprone-reserved-identifier): the linker's --wrap gives these names
extern "C" {
WGPUBuffer __real_wgpuDeviceCreateBuffer(WGPUDevice device, const WGPUBufferDescriptor *d);
WGPUBuffer __wrap_wgpuDeviceCreateBuffer(WGPUDevice device, const WGPUBufferDescriptor *d) {
    WGPUBufferDescriptor readable = *d;
    if (d->usage & WGPUBufferUsage_Indirect)
        readable.usage |= WGPUBufferUsage_CopySrc;
    const WGPUBuffer buffer = __real_wgpuDeviceCreateBuffer(device, &readable);
    wgpu_work::add(buffer, int64_t(d->size));
    return buffer;
}
void __real_wgpuBufferRelease(WGPUBuffer buffer);
void __wrap_wgpuBufferRelease(WGPUBuffer buffer) {
    wgpu_work::remove(buffer);
    __real_wgpuBufferRelease(buffer);
}
WGPUTexture __real_wgpuDeviceCreateTexture(WGPUDevice device, const WGPUTextureDescriptor *d);
WGPUTexture __wrap_wgpuDeviceCreateTexture(WGPUDevice device, const WGPUTextureDescriptor *d) {
    const WGPUTexture texture = __real_wgpuDeviceCreateTexture(device, d);
    wgpu_work::add(texture, wgpu_work::texture_bytes(*d));
    return texture;
}
void __real_wgpuTextureRelease(WGPUTexture texture);
void __wrap_wgpuTextureRelease(WGPUTexture texture) {
    wgpu_work::remove(texture);
    __real_wgpuTextureRelease(texture);
}
WGPURenderPipeline __real_wgpuDeviceCreateRenderPipeline(WGPUDevice device, const WGPURenderPipelineDescriptor *d);
WGPURenderPipeline __wrap_wgpuDeviceCreateRenderPipeline(WGPUDevice device, const WGPURenderPipelineDescriptor *d) {
    const WGPURenderPipeline pipeline = __real_wgpuDeviceCreateRenderPipeline(device, d);
    // An address may come back for another pipeline: the last one made there counts.
    const WGPUStringView label = d->label;
    wgpu_work::edges[pipeline] =
        label.data &&
        (label.length == WGPU_STRLEN ? std::string_view(label.data) : std::string_view(label.data, label.length))
            .starts_with("adacpp.edge");
    return pipeline;
}
void __real_wgpuRenderPassEncoderSetPipeline(WGPURenderPassEncoder pass, WGPURenderPipeline pipeline);
void __wrap_wgpuRenderPassEncoderSetPipeline(WGPURenderPassEncoder pass, WGPURenderPipeline pipeline) {
    const auto it = wgpu_work::edges.find(pipeline);
    wgpu_work::drawing_edges = it != wgpu_work::edges.end() && it->second;
    __real_wgpuRenderPassEncoderSetPipeline(pass, pipeline);
}
void __real_wgpuRenderPassEncoderDraw(WGPURenderPassEncoder pass, uint32_t vertices, uint32_t instances, uint32_t first,
                                      uint32_t first_instance);
void __wrap_wgpuRenderPassEncoderDraw(WGPURenderPassEncoder pass, uint32_t vertices, uint32_t instances, uint32_t first,
                                      uint32_t first_instance) {
    wgpu_work::drew(uint64_t(vertices) * instances);
    __real_wgpuRenderPassEncoderDraw(pass, vertices, instances, first, first_instance);
}
void __real_wgpuRenderPassEncoderDrawIndexed(WGPURenderPassEncoder pass, uint32_t indices, uint32_t instances,
                                             uint32_t first, int32_t base, uint32_t first_instance);
void __wrap_wgpuRenderPassEncoderDrawIndexed(WGPURenderPassEncoder pass, uint32_t indices, uint32_t instances,
                                             uint32_t first, int32_t base, uint32_t first_instance) {
    wgpu_work::drew(uint64_t(indices) * instances);
    __real_wgpuRenderPassEncoderDrawIndexed(pass, indices, instances, first, base, first_instance);
}
void __real_wgpuRenderPassEncoderDrawIndirect(WGPURenderPassEncoder pass, WGPUBuffer args, uint64_t at);
void __wrap_wgpuRenderPassEncoderDrawIndirect(WGPURenderPassEncoder pass, WGPUBuffer args, uint64_t at) {
    wgpu_work::drew(0);
    if (wgpu_work::keep_args && wgpu_work::drawing_edges)
        wgpu_work::line_args.emplace_back(args, at);
    __real_wgpuRenderPassEncoderDrawIndirect(pass, args, at);
}
}
// NOLINTEND(bugprone-reserved-identifier)
#endif
