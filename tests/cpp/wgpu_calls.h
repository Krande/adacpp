// Counts and records the WebGPU calls the renderer makes, for tests of what it does rather than of what it draws. The
// calls are wrapped at link time (the linker's --wrap, see ADACPP_RENDER_WRAPPED_CALLS in src/render/CMakeLists.txt),
// so the renderer itself is the one that ships: nothing in it knows of this. Include it in one source file only.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

#include <webgpu.h>

namespace wgpu_calls {

enum Kind {
    Buffers,
    Textures,
    Views,
    Samplers,
    BindGroups,
    Layouts, // of bind groups
    PipelineLayouts,
    Shaders,
    RenderPipelines,
    ComputePipelines,
    Kinds
};

struct Counts {
    uint64_t made[Kinds] = {};
    int64_t live[Kinds] = {};
    int64_t live_bytes = 0; // buffers and textures, by their descriptors
    uint64_t written = 0;   // bytes, by queue writes
    bool operator==(const Counts &) const = default;
};

struct Object {
    Kind kind = Kinds;
    int64_t bytes = 0;
    int refs = 0;
    std::string label;
};

inline Counts now;
inline std::vector<std::string> trace;   // every call, with what it was given; no addresses
inline std::vector<std::string> shaders; // the text of every module made
inline std::unordered_map<const void *, Object> objects;

inline std::string text(WGPUStringView s) {
    return s.data ? std::string(s.data, s.length == WGPU_STRLEN ? std::char_traits<char>::length(s.data) : s.length)
                  : std::string();
}

inline uint64_t hash(const void *data, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i)
        h = (h ^ static_cast<const uint8_t *>(data)[i]) * 1099511628211ull;
    return h;
}

template <typename... T> void note(const char *format, T... values) {
    char line[400];
    std::snprintf(line, sizeof(line), format, values...);
    trace.emplace_back(line);
}

template <typename H> H made(H handle, Kind kind, const std::string &label, int64_t bytes = 0) {
    now.made[kind]++;
    now.live[kind]++;
    now.live_bytes += bytes;
    objects[handle] = {kind, bytes, 1, label};
    return handle;
}

inline void released(const void *handle) {
    const auto it = objects.find(handle);
    if (it == objects.end() || --it->second.refs > 0)
        return;
    now.live[it->second.kind]--;
    now.live_bytes -= it->second.bytes;
    objects.erase(it);
}

inline std::string name(const void *handle) {
    const auto it = objects.find(handle);
    return it == objects.end() ? "?" : it->second.label;
}

inline int64_t texel_bytes(WGPUTextureFormat format) {
    switch (format) {
    case WGPUTextureFormat_RGBA32Float:
    case WGPUTextureFormat_RGBA32Uint:
        return 16;
    case WGPUTextureFormat_RGBA16Float:
    case WGPUTextureFormat_RG32Float:
    case WGPUTextureFormat_Depth32FloatStencil8:
        return 8;
    default:
        return 4;
    }
}

} // namespace wgpu_calls

// NOLINTBEGIN(bugprone-reserved-identifier): the linker's --wrap gives these names
extern "C" {
using namespace wgpu_calls;

#define ADACPP_WRAP_RELEASE(Type)                                                                                      \
    void __real_wgpu##Type##Release(WGPU##Type h);                                                                     \
    void __wrap_wgpu##Type##Release(WGPU##Type h) {                                                                    \
        released(h);                                                                                                   \
        __real_wgpu##Type##Release(h);                                                                                 \
    }
ADACPP_WRAP_RELEASE(Buffer)
ADACPP_WRAP_RELEASE(Texture)
ADACPP_WRAP_RELEASE(TextureView)
ADACPP_WRAP_RELEASE(Sampler)
ADACPP_WRAP_RELEASE(BindGroup)
ADACPP_WRAP_RELEASE(BindGroupLayout)
ADACPP_WRAP_RELEASE(PipelineLayout)
ADACPP_WRAP_RELEASE(ShaderModule)
ADACPP_WRAP_RELEASE(RenderPipeline)
ADACPP_WRAP_RELEASE(ComputePipeline)
#undef ADACPP_WRAP_RELEASE

void __real_wgpuBindGroupLayoutAddRef(WGPUBindGroupLayout h);
void __wrap_wgpuBindGroupLayoutAddRef(WGPUBindGroupLayout h) {
    if (const auto it = objects.find(h); it != objects.end())
        it->second.refs++;
    __real_wgpuBindGroupLayoutAddRef(h);
}

WGPUBuffer __real_wgpuDeviceCreateBuffer(WGPUDevice device, const WGPUBufferDescriptor *d);
WGPUBuffer __wrap_wgpuDeviceCreateBuffer(WGPUDevice device, const WGPUBufferDescriptor *d) {
    note("buffer %s %llu bytes usage %llx", text(d->label).c_str(), (unsigned long long) d->size,
         (unsigned long long) d->usage);
    return made(__real_wgpuDeviceCreateBuffer(device, d), Buffers, text(d->label), int64_t(d->size));
}

WGPUTexture __real_wgpuDeviceCreateTexture(WGPUDevice device, const WGPUTextureDescriptor *d);
WGPUTexture __wrap_wgpuDeviceCreateTexture(WGPUDevice device, const WGPUTextureDescriptor *d) {
    note("texture %s %u x %u x %u format %x mips %u samples %u usage %llx", text(d->label).c_str(), d->size.width,
         d->size.height, d->size.depthOrArrayLayers, unsigned(d->format), d->mipLevelCount, d->sampleCount,
         (unsigned long long) d->usage);
    int64_t bytes = 0;
    for (uint32_t l = 0; l < d->mipLevelCount; ++l)
        bytes += int64_t((d->size.width >> l) ? (d->size.width >> l) : 1) *
                 int64_t((d->size.height >> l) ? (d->size.height >> l) : 1) * d->size.depthOrArrayLayers *
                 d->sampleCount * texel_bytes(d->format);
    return made(__real_wgpuDeviceCreateTexture(device, d), Textures, text(d->label), bytes);
}

WGPUTextureView __real_wgpuTextureCreateView(WGPUTexture texture, const WGPUTextureViewDescriptor *d);
WGPUTextureView __wrap_wgpuTextureCreateView(WGPUTexture texture, const WGPUTextureViewDescriptor *d) {
    note("view of %s aspect %x mip %u", name(texture).c_str(), d ? unsigned(d->aspect) : 0u, d ? d->baseMipLevel : 0u);
    return made(__real_wgpuTextureCreateView(texture, d), Views, name(texture));
}

WGPUSampler __real_wgpuDeviceCreateSampler(WGPUDevice device, const WGPUSamplerDescriptor *d);
WGPUSampler __wrap_wgpuDeviceCreateSampler(WGPUDevice device, const WGPUSamplerDescriptor *d) {
    const std::string label = d ? text(d->label) : std::string();
    note("sampler %s", label.c_str());
    return made(__real_wgpuDeviceCreateSampler(device, d), Samplers, label);
}

WGPUBindGroup __real_wgpuDeviceCreateBindGroup(WGPUDevice device, const WGPUBindGroupDescriptor *d);
WGPUBindGroup __wrap_wgpuDeviceCreateBindGroup(WGPUDevice device, const WGPUBindGroupDescriptor *d) {
    std::string held;
    for (size_t i = 0; i < d->entryCount; ++i) {
        const WGPUBindGroupEntry &e = d->entries[i];
        held += " " + (e.buffer ? name(e.buffer) : e.textureView ? name(e.textureView) : name(e.sampler));
    }
    note("bind group %s:%s", text(d->label).c_str(), held.c_str());
    return made(__real_wgpuDeviceCreateBindGroup(device, d), BindGroups, text(d->label));
}

WGPUBindGroupLayout __real_wgpuDeviceCreateBindGroupLayout(WGPUDevice device, const WGPUBindGroupLayoutDescriptor *d);
WGPUBindGroupLayout __wrap_wgpuDeviceCreateBindGroupLayout(WGPUDevice device, const WGPUBindGroupLayoutDescriptor *d) {
    note("bind group layout %s %zu entries", text(d->label).c_str(), d->entryCount);
    return made(__real_wgpuDeviceCreateBindGroupLayout(device, d), Layouts, text(d->label));
}

WGPUBindGroupLayout __real_wgpuComputePipelineGetBindGroupLayout(WGPUComputePipeline pipe, uint32_t group);
WGPUBindGroupLayout __wrap_wgpuComputePipelineGetBindGroupLayout(WGPUComputePipeline pipe, uint32_t group) {
    note("bind group layout %u of %s", group, name(pipe).c_str());
    return made(__real_wgpuComputePipelineGetBindGroupLayout(pipe, group), Layouts, name(pipe));
}

WGPUPipelineLayout __real_wgpuDeviceCreatePipelineLayout(WGPUDevice device, const WGPUPipelineLayoutDescriptor *d);
WGPUPipelineLayout __wrap_wgpuDeviceCreatePipelineLayout(WGPUDevice device, const WGPUPipelineLayoutDescriptor *d) {
    note("pipeline layout %s %zu groups", text(d->label).c_str(), d->bindGroupLayoutCount);
    return made(__real_wgpuDeviceCreatePipelineLayout(device, d), PipelineLayouts, text(d->label));
}

WGPUShaderModule __real_wgpuDeviceCreateShaderModule(WGPUDevice device, const WGPUShaderModuleDescriptor *d);
WGPUShaderModule __wrap_wgpuDeviceCreateShaderModule(WGPUDevice device, const WGPUShaderModuleDescriptor *d) {
    // The renderer hands over WGSL alone.
    const std::string code = text(reinterpret_cast<const WGPUShaderSourceWGSL *>(d->nextInChain)->code);
    note("shader %s %zu bytes %016llx", text(d->label).c_str(), code.size(),
         (unsigned long long) hash(code.data(), code.size()));
    shaders.push_back(code);
    return made(__real_wgpuDeviceCreateShaderModule(device, d), Shaders, text(d->label));
}

WGPURenderPipeline __real_wgpuDeviceCreateRenderPipeline(WGPUDevice device, const WGPURenderPipelineDescriptor *d);
WGPURenderPipeline __wrap_wgpuDeviceCreateRenderPipeline(WGPUDevice device, const WGPURenderPipelineDescriptor *d) {
    note("render pipeline %s: %s of %s, %s, layout %s", text(d->label).c_str(), text(d->vertex.entryPoint).c_str(),
         name(d->vertex.module).c_str(), d->fragment ? text(d->fragment->entryPoint).c_str() : "-",
         name(d->layout).c_str());
    return made(__real_wgpuDeviceCreateRenderPipeline(device, d), RenderPipelines, text(d->label));
}

WGPUComputePipeline __real_wgpuDeviceCreateComputePipeline(WGPUDevice device, const WGPUComputePipelineDescriptor *d);
WGPUComputePipeline __wrap_wgpuDeviceCreateComputePipeline(WGPUDevice device, const WGPUComputePipelineDescriptor *d) {
    note("compute pipeline %s: %s", text(d->label).c_str(), text(d->compute.entryPoint).c_str());
    return made(__real_wgpuDeviceCreateComputePipeline(device, d), ComputePipelines, text(d->label));
}

void __real_wgpuQueueWriteBuffer(WGPUQueue queue, WGPUBuffer buffer, uint64_t at, const void *data, size_t size);
void __wrap_wgpuQueueWriteBuffer(WGPUQueue queue, WGPUBuffer buffer, uint64_t at, const void *data, size_t size) {
    note("write %s at %llu %zu bytes %016llx", name(buffer).c_str(), (unsigned long long) at, size,
         (unsigned long long) hash(data, size));
    now.written += size;
    __real_wgpuQueueWriteBuffer(queue, buffer, at, data, size);
}

void __real_wgpuQueueWriteTexture(WGPUQueue queue, const WGPUTexelCopyTextureInfo *to, const void *data, size_t size,
                                  const WGPUTexelCopyBufferLayout *layout, const WGPUExtent3D *extent);
void __wrap_wgpuQueueWriteTexture(WGPUQueue queue, const WGPUTexelCopyTextureInfo *to, const void *data, size_t size,
                                  const WGPUTexelCopyBufferLayout *layout, const WGPUExtent3D *extent) {
    note("write %s mip %u %zu bytes %016llx", name(to->texture).c_str(), to->mipLevel, size,
         (unsigned long long) hash(data, size));
    now.written += size;
    __real_wgpuQueueWriteTexture(queue, to, data, size, layout, extent);
}

void __real_wgpuQueueSubmit(WGPUQueue queue, size_t count, const WGPUCommandBuffer *commands);
void __wrap_wgpuQueueSubmit(WGPUQueue queue, size_t count, const WGPUCommandBuffer *commands) {
    note("submit %zu", count);
    __real_wgpuQueueSubmit(queue, count, commands);
}

WGPURenderPassEncoder __real_wgpuCommandEncoderBeginRenderPass(WGPUCommandEncoder enc,
                                                               const WGPURenderPassDescriptor *d);
WGPURenderPassEncoder __wrap_wgpuCommandEncoderBeginRenderPass(WGPUCommandEncoder enc,
                                                               const WGPURenderPassDescriptor *d) {
    std::string to;
    for (size_t i = 0; i < d->colorAttachmentCount; ++i) {
        const WGPURenderPassColorAttachment &c = d->colorAttachments[i];
        char ops[160];
        std::snprintf(ops, sizeof(ops), " (load %d store %d clear %g %g %g %g%s)", int(c.loadOp), int(c.storeOp),
                      c.clearValue.r, c.clearValue.g, c.clearValue.b, c.clearValue.a,
                      c.resolveTarget ? " resolved" : "");
        to += " " + name(c.view) + ops;
    }
    note("render pass %s:%s depth %s", text(d->label).c_str(), to.c_str(),
         d->depthStencilAttachment ? name(d->depthStencilAttachment->view).c_str() : "-");
    return __real_wgpuCommandEncoderBeginRenderPass(enc, d);
}

WGPUComputePassEncoder __real_wgpuCommandEncoderBeginComputePass(WGPUCommandEncoder enc,
                                                                 const WGPUComputePassDescriptor *d);
WGPUComputePassEncoder __wrap_wgpuCommandEncoderBeginComputePass(WGPUCommandEncoder enc,
                                                                 const WGPUComputePassDescriptor *d) {
    note("compute pass %s", d ? text(d->label).c_str() : "");
    return __real_wgpuCommandEncoderBeginComputePass(enc, d);
}

void __real_wgpuRenderPassEncoderSetBindGroup(WGPURenderPassEncoder pass, uint32_t index, WGPUBindGroup group,
                                              size_t count, const uint32_t *offsets);
void __wrap_wgpuRenderPassEncoderSetBindGroup(WGPURenderPassEncoder pass, uint32_t index, WGPUBindGroup group,
                                              size_t count, const uint32_t *offsets) {
    note("  group %u %s", index, name(group).c_str());
    __real_wgpuRenderPassEncoderSetBindGroup(pass, index, group, count, offsets);
}

void __real_wgpuRenderPassEncoderSetPipeline(WGPURenderPassEncoder pass, WGPURenderPipeline pipe);
void __wrap_wgpuRenderPassEncoderSetPipeline(WGPURenderPassEncoder pass, WGPURenderPipeline pipe) {
    note("  pipeline %s", name(pipe).c_str());
    __real_wgpuRenderPassEncoderSetPipeline(pass, pipe);
}

void __real_wgpuRenderPassEncoderDraw(WGPURenderPassEncoder pass, uint32_t vertices, uint32_t instances, uint32_t first,
                                      uint32_t first_instance);
void __wrap_wgpuRenderPassEncoderDraw(WGPURenderPassEncoder pass, uint32_t vertices, uint32_t instances, uint32_t first,
                                      uint32_t first_instance) {
    note("  draw %u x %u from %u, %u", vertices, instances, first, first_instance);
    __real_wgpuRenderPassEncoderDraw(pass, vertices, instances, first, first_instance);
}

void __real_wgpuRenderPassEncoderDrawIndirect(WGPURenderPassEncoder pass, WGPUBuffer args, uint64_t at);
void __wrap_wgpuRenderPassEncoderDrawIndirect(WGPURenderPassEncoder pass, WGPUBuffer args, uint64_t at) {
    note("  draw from %s at %llu", name(args).c_str(), (unsigned long long) at);
    __real_wgpuRenderPassEncoderDrawIndirect(pass, args, at);
}

} // extern "C"
// NOLINTEND(bugprone-reserved-identifier)
