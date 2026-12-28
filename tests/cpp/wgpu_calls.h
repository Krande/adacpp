// Counts and records the WebGPU calls the renderer makes: everything it makes, writes, copies, dispatches and draws,
// for tests of what it does rather than of what it draws. The calls are wrapped at link time (the linker's --wrap, see
// ADACPP_RENDER_WRAPPED_CALLS in src/render/CMakeLists.txt), so the renderer itself is the one that ships: nothing in
// it knows of this. Include it in one source file only.
//
// A program that wants more of a call than the text here defines ADACPP_WGPU_CALL(name, ...) before it includes this
// (wgpu_frame_record.h does): it is given every call after it was made, by its name without the "wgpu", with what the
// call returned, if anything, and its arguments.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

#include <webgpu.h>

#ifndef ADACPP_WGPU_CALL
#define ADACPP_WGPU_CALL(...) ((void) 0)
#endif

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
inline WGPUTextureUsage added_texture_usage = 0; // given to every texture made, besides its own; not in the trace
inline WGPUBufferUsage added_storage_usage = 0;  // the same for every storage buffer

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
    char line[800];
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

// A number for what a descriptor says, taken field by field (a struct's padding is not part of it).
struct Digest {
    uint64_t h = 1469598103934665603ull;
    template <typename... T> Digest &add(T... values) {
        ((h = (h ^ hash(&values, sizeof(values))) * 1099511628211ull), ...);
        return *this;
    }
    Digest &add_text(WGPUStringView s) {
        const std::string t = text(s);
        return add(hash(t.data(), t.size()));
    }
};

inline uint64_t digest(const WGPURenderPipelineDescriptor &d) {
    Digest out;
    const auto &p = d.primitive;
    out.add(p.topology, p.stripIndexFormat, p.frontFace, p.cullMode, p.unclippedDepth);
    out.add(d.multisample.count, d.multisample.mask, d.multisample.alphaToCoverageEnabled);
    out.add(d.vertex.constantCount, d.vertex.bufferCount);
    for (size_t i = 0; i < d.vertex.bufferCount; ++i) {
        const WGPUVertexBufferLayout &b = d.vertex.buffers[i];
        out.add(b.stepMode, b.arrayStride, b.attributeCount);
        for (size_t k = 0; k < b.attributeCount; ++k)
            out.add(b.attributes[k].format, b.attributes[k].offset, b.attributes[k].shaderLocation);
    }
    if (const WGPUDepthStencilState *z = d.depthStencil) {
        out.add(z->format, z->depthWriteEnabled, z->depthCompare, z->stencilReadMask, z->stencilWriteMask, z->depthBias,
                z->depthBiasSlopeScale, z->depthBiasClamp);
        for (const WGPUStencilFaceState &f : {z->stencilFront, z->stencilBack})
            out.add(f.compare, f.failOp, f.depthFailOp, f.passOp);
    }
    if (d.fragment) {
        out.add(d.fragment->constantCount, d.fragment->targetCount);
        for (size_t i = 0; i < d.fragment->targetCount; ++i) {
            const WGPUColorTargetState &c = d.fragment->targets[i];
            out.add(c.format, c.writeMask, c.blend != nullptr);
            if (c.blend)
                for (const WGPUBlendComponent &b : {c.blend->color, c.blend->alpha})
                    out.add(b.operation, b.srcFactor, b.dstFactor);
        }
    }
    return out.h;
}

inline uint64_t digest(const WGPUBindGroupLayoutDescriptor &d) {
    Digest out;
    for (size_t i = 0; i < d.entryCount; ++i) {
        const WGPUBindGroupLayoutEntry &e = d.entries[i];
        out.add(e.binding, e.visibility, e.buffer.type, e.buffer.hasDynamicOffset, e.buffer.minBindingSize,
                e.sampler.type, e.texture.sampleType, e.texture.viewDimension, e.texture.multisampled,
                e.storageTexture.access, e.storageTexture.format, e.storageTexture.viewDimension);
    }
    return out.h;
}

inline uint64_t digest(const WGPUSamplerDescriptor &d) {
    return Digest()
        .add(d.addressModeU, d.addressModeV, d.addressModeW, d.magFilter, d.minFilter, d.mipmapFilter, d.lodMinClamp,
             d.lodMaxClamp, d.compare, d.maxAnisotropy)
        .h;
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
    ADACPP_WGPU_CALL(BindGroupLayoutAddRef, h);
}

WGPUBuffer __real_wgpuDeviceCreateBuffer(WGPUDevice device, const WGPUBufferDescriptor *d);
WGPUBuffer __wrap_wgpuDeviceCreateBuffer(WGPUDevice device, const WGPUBufferDescriptor *d) {
    note("buffer %s %llu bytes usage %llx", text(d->label).c_str(), (unsigned long long) d->size,
         (unsigned long long) d->usage);
    WGPUBufferDescriptor as = *d;
    if (as.usage & WGPUBufferUsage_Storage)
        as.usage |= added_storage_usage;
    const WGPUBuffer result =
        made(__real_wgpuDeviceCreateBuffer(device, &as), Buffers, text(d->label), int64_t(d->size));
    ADACPP_WGPU_CALL(DeviceCreateBuffer, result, device, d);
    return result;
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
    WGPUTextureDescriptor as = *d;
    as.usage |= added_texture_usage;
    const WGPUTexture result = made(__real_wgpuDeviceCreateTexture(device, &as), Textures, text(d->label), bytes);
    ADACPP_WGPU_CALL(DeviceCreateTexture, result, device, d);
    return result;
}

WGPUTextureView __real_wgpuTextureCreateView(WGPUTexture texture, const WGPUTextureViewDescriptor *d);
WGPUTextureView __wrap_wgpuTextureCreateView(WGPUTexture texture, const WGPUTextureViewDescriptor *d) {
    note("view of %s aspect %x mip %u", name(texture).c_str(), d ? unsigned(d->aspect) : 0u, d ? d->baseMipLevel : 0u);
    const WGPUTextureView result = made(__real_wgpuTextureCreateView(texture, d), Views, name(texture));
    ADACPP_WGPU_CALL(TextureCreateView, result, texture, d);
    return result;
}

WGPUSampler __real_wgpuDeviceCreateSampler(WGPUDevice device, const WGPUSamplerDescriptor *d);
WGPUSampler __wrap_wgpuDeviceCreateSampler(WGPUDevice device, const WGPUSamplerDescriptor *d) {
    const std::string label = d ? text(d->label) : std::string();
    note("sampler %s %016llx", label.c_str(), (unsigned long long) (d ? digest(*d) : 0));
    const WGPUSampler result = made(__real_wgpuDeviceCreateSampler(device, d), Samplers, label);
    ADACPP_WGPU_CALL(DeviceCreateSampler, result, device, d);
    return result;
}

WGPUBindGroup __real_wgpuDeviceCreateBindGroup(WGPUDevice device, const WGPUBindGroupDescriptor *d);
WGPUBindGroup __wrap_wgpuDeviceCreateBindGroup(WGPUDevice device, const WGPUBindGroupDescriptor *d) {
    std::string held;
    for (size_t i = 0; i < d->entryCount; ++i) {
        const WGPUBindGroupEntry &e = d->entries[i];
        held += " " + std::to_string(e.binding) + "=" +
                (e.buffer        ? name(e.buffer) + "+" + std::to_string(e.offset) + ":" + std::to_string(e.size)
                 : e.textureView ? name(e.textureView)
                                 : name(e.sampler));
    }
    note("bind group %s:%s", text(d->label).c_str(), held.c_str());
    const WGPUBindGroup result = made(__real_wgpuDeviceCreateBindGroup(device, d), BindGroups, text(d->label));
    ADACPP_WGPU_CALL(DeviceCreateBindGroup, result, device, d);
    return result;
}

WGPUBindGroupLayout __real_wgpuDeviceCreateBindGroupLayout(WGPUDevice device, const WGPUBindGroupLayoutDescriptor *d);
WGPUBindGroupLayout __wrap_wgpuDeviceCreateBindGroupLayout(WGPUDevice device, const WGPUBindGroupLayoutDescriptor *d) {
    note("bind group layout %s %zu entries %016llx", text(d->label).c_str(), d->entryCount,
         (unsigned long long) digest(*d));
    const WGPUBindGroupLayout result = made(__real_wgpuDeviceCreateBindGroupLayout(device, d), Layouts, text(d->label));
    ADACPP_WGPU_CALL(DeviceCreateBindGroupLayout, result, device, d);
    return result;
}

WGPUBindGroupLayout __real_wgpuComputePipelineGetBindGroupLayout(WGPUComputePipeline pipe, uint32_t group);
WGPUBindGroupLayout __wrap_wgpuComputePipelineGetBindGroupLayout(WGPUComputePipeline pipe, uint32_t group) {
    note("bind group layout %u of %s", group, name(pipe).c_str());
    const WGPUBindGroupLayout result =
        made(__real_wgpuComputePipelineGetBindGroupLayout(pipe, group), Layouts, name(pipe));
    ADACPP_WGPU_CALL(ComputePipelineGetBindGroupLayout, result, pipe, group);
    return result;
}

WGPUPipelineLayout __real_wgpuDeviceCreatePipelineLayout(WGPUDevice device, const WGPUPipelineLayoutDescriptor *d);
WGPUPipelineLayout __wrap_wgpuDeviceCreatePipelineLayout(WGPUDevice device, const WGPUPipelineLayoutDescriptor *d) {
    note("pipeline layout %s %zu groups", text(d->label).c_str(), d->bindGroupLayoutCount);
    const WGPUPipelineLayout result =
        made(__real_wgpuDeviceCreatePipelineLayout(device, d), PipelineLayouts, text(d->label));
    ADACPP_WGPU_CALL(DeviceCreatePipelineLayout, result, device, d);
    return result;
}

WGPUShaderModule __real_wgpuDeviceCreateShaderModule(WGPUDevice device, const WGPUShaderModuleDescriptor *d);
WGPUShaderModule __wrap_wgpuDeviceCreateShaderModule(WGPUDevice device, const WGPUShaderModuleDescriptor *d) {
    // The renderer hands over WGSL alone.
    const std::string code = text(reinterpret_cast<const WGPUShaderSourceWGSL *>(d->nextInChain)->code);
    note("shader %s %zu bytes %016llx", text(d->label).c_str(), code.size(),
         (unsigned long long) hash(code.data(), code.size()));
    shaders.push_back(code);
    const WGPUShaderModule result = made(__real_wgpuDeviceCreateShaderModule(device, d), Shaders, text(d->label));
    ADACPP_WGPU_CALL(DeviceCreateShaderModule, result, device, d);
    return result;
}

WGPURenderPipeline __real_wgpuDeviceCreateRenderPipeline(WGPUDevice device, const WGPURenderPipelineDescriptor *d);
WGPURenderPipeline __wrap_wgpuDeviceCreateRenderPipeline(WGPUDevice device, const WGPURenderPipelineDescriptor *d) {
    note("render pipeline %s: %s of %s, %s, layout %s, %016llx", text(d->label).c_str(),
         text(d->vertex.entryPoint).c_str(), name(d->vertex.module).c_str(),
         d->fragment ? text(d->fragment->entryPoint).c_str() : "-", name(d->layout).c_str(),
         (unsigned long long) digest(*d));
    const WGPURenderPipeline result =
        made(__real_wgpuDeviceCreateRenderPipeline(device, d), RenderPipelines, text(d->label));
    ADACPP_WGPU_CALL(DeviceCreateRenderPipeline, result, device, d);
    return result;
}

WGPUComputePipeline __real_wgpuDeviceCreateComputePipeline(WGPUDevice device, const WGPUComputePipelineDescriptor *d);
WGPUComputePipeline __wrap_wgpuDeviceCreateComputePipeline(WGPUDevice device, const WGPUComputePipelineDescriptor *d) {
    note("compute pipeline %s: %s of %s, layout %s", text(d->label).c_str(), text(d->compute.entryPoint).c_str(),
         name(d->compute.module).c_str(), name(d->layout).c_str());
    const WGPUComputePipeline result =
        made(__real_wgpuDeviceCreateComputePipeline(device, d), ComputePipelines, text(d->label));
    ADACPP_WGPU_CALL(DeviceCreateComputePipeline, result, device, d);
    return result;
}

void __real_wgpuQueueWriteBuffer(WGPUQueue queue, WGPUBuffer buffer, uint64_t at, const void *data, size_t size);
void __wrap_wgpuQueueWriteBuffer(WGPUQueue queue, WGPUBuffer buffer, uint64_t at, const void *data, size_t size) {
    note("write %s at %llu %zu bytes %016llx", name(buffer).c_str(), (unsigned long long) at, size,
         (unsigned long long) hash(data, size));
    now.written += size;
    __real_wgpuQueueWriteBuffer(queue, buffer, at, data, size);
    ADACPP_WGPU_CALL(QueueWriteBuffer, queue, buffer, at, data, size);
}

void __real_wgpuQueueWriteTexture(WGPUQueue queue, const WGPUTexelCopyTextureInfo *to, const void *data, size_t size,
                                  const WGPUTexelCopyBufferLayout *layout, const WGPUExtent3D *extent);
void __wrap_wgpuQueueWriteTexture(WGPUQueue queue, const WGPUTexelCopyTextureInfo *to, const void *data, size_t size,
                                  const WGPUTexelCopyBufferLayout *layout, const WGPUExtent3D *extent) {
    note("write %s mip %u %zu bytes %016llx", name(to->texture).c_str(), to->mipLevel, size,
         (unsigned long long) hash(data, size));
    now.written += size;
    __real_wgpuQueueWriteTexture(queue, to, data, size, layout, extent);
    ADACPP_WGPU_CALL(QueueWriteTexture, queue, to, data, size, layout, extent);
}

void __real_wgpuQueueSubmit(WGPUQueue queue, size_t count, const WGPUCommandBuffer *commands);
void __wrap_wgpuQueueSubmit(WGPUQueue queue, size_t count, const WGPUCommandBuffer *commands) {
    note("submit %zu", count);
    __real_wgpuQueueSubmit(queue, count, commands);
    ADACPP_WGPU_CALL(QueueSubmit, queue, count, commands);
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
    Digest depth;
    if (const WGPURenderPassDepthStencilAttachment *z = d->depthStencilAttachment)
        depth.add(z->depthLoadOp, z->depthStoreOp, z->depthClearValue, z->depthReadOnly, z->stencilLoadOp,
                  z->stencilStoreOp, z->stencilClearValue, z->stencilReadOnly);
    note("render pass %s:%s depth %s %016llx%s", text(d->label).c_str(), to.c_str(),
         d->depthStencilAttachment ? name(d->depthStencilAttachment->view).c_str() : "-", (unsigned long long) depth.h,
         d->timestampWrites ? " timed" : "");
    const WGPURenderPassEncoder result = __real_wgpuCommandEncoderBeginRenderPass(enc, d);
    ADACPP_WGPU_CALL(CommandEncoderBeginRenderPass, result, enc, d);
    return result;
}

WGPUComputePassEncoder __real_wgpuCommandEncoderBeginComputePass(WGPUCommandEncoder enc,
                                                                 const WGPUComputePassDescriptor *d);
WGPUComputePassEncoder __wrap_wgpuCommandEncoderBeginComputePass(WGPUCommandEncoder enc,
                                                                 const WGPUComputePassDescriptor *d) {
    note("compute pass %s", d ? text(d->label).c_str() : "");
    const WGPUComputePassEncoder result = __real_wgpuCommandEncoderBeginComputePass(enc, d);
    ADACPP_WGPU_CALL(CommandEncoderBeginComputePass, result, enc, d);
    return result;
}

void __real_wgpuRenderPassEncoderSetBindGroup(WGPURenderPassEncoder pass, uint32_t index, WGPUBindGroup group,
                                              size_t count, const uint32_t *offsets);
void __wrap_wgpuRenderPassEncoderSetBindGroup(WGPURenderPassEncoder pass, uint32_t index, WGPUBindGroup group,
                                              size_t count, const uint32_t *offsets) {
    note("  group %u %s offsets %016llx", index, name(group).c_str(),
         (unsigned long long) hash(offsets, count * sizeof(*offsets)));
    __real_wgpuRenderPassEncoderSetBindGroup(pass, index, group, count, offsets);
    ADACPP_WGPU_CALL(RenderPassEncoderSetBindGroup, pass, index, group, count, offsets);
}

void __real_wgpuRenderPassEncoderSetPipeline(WGPURenderPassEncoder pass, WGPURenderPipeline pipe);
void __wrap_wgpuRenderPassEncoderSetPipeline(WGPURenderPassEncoder pass, WGPURenderPipeline pipe) {
    note("  pipeline %s", name(pipe).c_str());
    __real_wgpuRenderPassEncoderSetPipeline(pass, pipe);
    ADACPP_WGPU_CALL(RenderPassEncoderSetPipeline, pass, pipe);
}

void __real_wgpuRenderPassEncoderDraw(WGPURenderPassEncoder pass, uint32_t vertices, uint32_t instances, uint32_t first,
                                      uint32_t first_instance);
void __wrap_wgpuRenderPassEncoderDraw(WGPURenderPassEncoder pass, uint32_t vertices, uint32_t instances, uint32_t first,
                                      uint32_t first_instance) {
    note("  draw %u x %u from %u, %u", vertices, instances, first, first_instance);
    __real_wgpuRenderPassEncoderDraw(pass, vertices, instances, first, first_instance);
    ADACPP_WGPU_CALL(RenderPassEncoderDraw, pass, vertices, instances, first, first_instance);
}

void __real_wgpuRenderPassEncoderDrawIndirect(WGPURenderPassEncoder pass, WGPUBuffer args, uint64_t at);
void __wrap_wgpuRenderPassEncoderDrawIndirect(WGPURenderPassEncoder pass, WGPUBuffer args, uint64_t at) {
    note("  draw from %s at %llu", name(args).c_str(), (unsigned long long) at);
    __real_wgpuRenderPassEncoderDrawIndirect(pass, args, at);
    ADACPP_WGPU_CALL(RenderPassEncoderDrawIndirect, pass, args, at);
}

void __real_wgpuRenderPassEncoderDrawIndexed(WGPURenderPassEncoder pass, uint32_t indices, uint32_t instances,
                                             uint32_t first, int32_t base, uint32_t first_instance);
void __wrap_wgpuRenderPassEncoderDrawIndexed(WGPURenderPassEncoder pass, uint32_t indices, uint32_t instances,
                                             uint32_t first, int32_t base, uint32_t first_instance) {
    note("  draw indexed %u x %u from %u, %d, %u", indices, instances, first, base, first_instance);
    __real_wgpuRenderPassEncoderDrawIndexed(pass, indices, instances, first, base, first_instance);
    ADACPP_WGPU_CALL(RenderPassEncoderDrawIndexed, pass, indices, instances, first, base, first_instance);
}

void __real_wgpuRenderPassEncoderSetVertexBuffer(WGPURenderPassEncoder pass, uint32_t slot, WGPUBuffer buffer,
                                                 uint64_t at, uint64_t size);
void __wrap_wgpuRenderPassEncoderSetVertexBuffer(WGPURenderPassEncoder pass, uint32_t slot, WGPUBuffer buffer,
                                                 uint64_t at, uint64_t size) {
    note("  vertices %u %s at %llu, %llu", slot, name(buffer).c_str(), (unsigned long long) at,
         (unsigned long long) size);
    __real_wgpuRenderPassEncoderSetVertexBuffer(pass, slot, buffer, at, size);
    ADACPP_WGPU_CALL(RenderPassEncoderSetVertexBuffer, pass, slot, buffer, at, size);
}

void __real_wgpuRenderPassEncoderSetIndexBuffer(WGPURenderPassEncoder pass, WGPUBuffer buffer, WGPUIndexFormat format,
                                                uint64_t at, uint64_t size);
void __wrap_wgpuRenderPassEncoderSetIndexBuffer(WGPURenderPassEncoder pass, WGPUBuffer buffer, WGPUIndexFormat format,
                                                uint64_t at, uint64_t size) {
    note("  indices %s format %d at %llu, %llu", name(buffer).c_str(), int(format), (unsigned long long) at,
         (unsigned long long) size);
    __real_wgpuRenderPassEncoderSetIndexBuffer(pass, buffer, format, at, size);
    ADACPP_WGPU_CALL(RenderPassEncoderSetIndexBuffer, pass, buffer, format, at, size);
}

void __real_wgpuComputePassEncoderSetPipeline(WGPUComputePassEncoder pass, WGPUComputePipeline pipe);
void __wrap_wgpuComputePassEncoderSetPipeline(WGPUComputePassEncoder pass, WGPUComputePipeline pipe) {
    note("  pipeline %s", name(pipe).c_str());
    __real_wgpuComputePassEncoderSetPipeline(pass, pipe);
    ADACPP_WGPU_CALL(ComputePassEncoderSetPipeline, pass, pipe);
}

void __real_wgpuComputePassEncoderSetBindGroup(WGPUComputePassEncoder pass, uint32_t index, WGPUBindGroup group,
                                               size_t count, const uint32_t *offsets);
void __wrap_wgpuComputePassEncoderSetBindGroup(WGPUComputePassEncoder pass, uint32_t index, WGPUBindGroup group,
                                               size_t count, const uint32_t *offsets) {
    note("  group %u %s offsets %016llx", index, name(group).c_str(),
         (unsigned long long) hash(offsets, count * sizeof(*offsets)));
    __real_wgpuComputePassEncoderSetBindGroup(pass, index, group, count, offsets);
    ADACPP_WGPU_CALL(ComputePassEncoderSetBindGroup, pass, index, group, count, offsets);
}

void __real_wgpuComputePassEncoderDispatchWorkgroups(WGPUComputePassEncoder pass, uint32_t x, uint32_t y, uint32_t z);
void __wrap_wgpuComputePassEncoderDispatchWorkgroups(WGPUComputePassEncoder pass, uint32_t x, uint32_t y, uint32_t z) {
    note("  dispatch %u x %u x %u", x, y, z);
    __real_wgpuComputePassEncoderDispatchWorkgroups(pass, x, y, z);
    ADACPP_WGPU_CALL(ComputePassEncoderDispatchWorkgroups, pass, x, y, z);
}

void __real_wgpuCommandEncoderCopyBufferToBuffer(WGPUCommandEncoder enc, WGPUBuffer from, uint64_t from_at,
                                                 WGPUBuffer to, uint64_t to_at, uint64_t size);
void __wrap_wgpuCommandEncoderCopyBufferToBuffer(WGPUCommandEncoder enc, WGPUBuffer from, uint64_t from_at,
                                                 WGPUBuffer to, uint64_t to_at, uint64_t size) {
    note("copy %s at %llu to %s at %llu, %llu bytes", name(from).c_str(), (unsigned long long) from_at,
         name(to).c_str(), (unsigned long long) to_at, (unsigned long long) size);
    __real_wgpuCommandEncoderCopyBufferToBuffer(enc, from, from_at, to, to_at, size);
    ADACPP_WGPU_CALL(CommandEncoderCopyBufferToBuffer, enc, from, from_at, to, to_at, size);
}

void __real_wgpuCommandEncoderCopyTextureToBuffer(WGPUCommandEncoder enc, const WGPUTexelCopyTextureInfo *from,
                                                  const WGPUTexelCopyBufferInfo *to, const WGPUExtent3D *extent);
void __wrap_wgpuCommandEncoderCopyTextureToBuffer(WGPUCommandEncoder enc, const WGPUTexelCopyTextureInfo *from,
                                                  const WGPUTexelCopyBufferInfo *to, const WGPUExtent3D *extent) {
    note("copy %s mip %u to %s, %u x %u", name(from->texture).c_str(), from->mipLevel, name(to->buffer).c_str(),
         extent->width, extent->height);
    __real_wgpuCommandEncoderCopyTextureToBuffer(enc, from, to, extent);
    ADACPP_WGPU_CALL(CommandEncoderCopyTextureToBuffer, enc, from, to, extent);
}

void __real_wgpuCommandEncoderResolveQuerySet(WGPUCommandEncoder enc, WGPUQuerySet set, uint32_t first, uint32_t count,
                                              WGPUBuffer to, uint64_t at);
void __wrap_wgpuCommandEncoderResolveQuerySet(WGPUCommandEncoder enc, WGPUQuerySet set, uint32_t first, uint32_t count,
                                              WGPUBuffer to, uint64_t at) {
    note("resolve %u queries from %u to %s at %llu", count, first, name(to).c_str(), (unsigned long long) at);
    __real_wgpuCommandEncoderResolveQuerySet(enc, set, first, count, to, at);
    ADACPP_WGPU_CALL(CommandEncoderResolveQuerySet, enc, set, first, count, to, at);
}

WGPUQuerySet __real_wgpuDeviceCreateQuerySet(WGPUDevice device, const WGPUQuerySetDescriptor *d);
WGPUQuerySet __wrap_wgpuDeviceCreateQuerySet(WGPUDevice device, const WGPUQuerySetDescriptor *d) {
    note("query set %s type %d, %u", text(d->label).c_str(), int(d->type), d->count);
    const WGPUQuerySet result = __real_wgpuDeviceCreateQuerySet(device, d);
    ADACPP_WGPU_CALL(DeviceCreateQuerySet, result, device, d);
    return result;
}

WGPUFuture __real_wgpuBufferMapAsync(WGPUBuffer buffer, WGPUMapMode mode, size_t at, size_t size,
                                     WGPUBufferMapCallbackInfo callback);
WGPUFuture __wrap_wgpuBufferMapAsync(WGPUBuffer buffer, WGPUMapMode mode, size_t at, size_t size,
                                     WGPUBufferMapCallbackInfo callback) {
    note("map %s mode %llx at %zu, %zu", name(buffer).c_str(), (unsigned long long) mode, at, size);
    const WGPUFuture result = __real_wgpuBufferMapAsync(buffer, mode, at, size, callback);
    ADACPP_WGPU_CALL(BufferMapAsync, result, buffer, mode, at, size, callback);
    return result;
}

WGPUFuture __real_wgpuAdapterRequestDevice(WGPUAdapter adapter, const WGPUDeviceDescriptor *d,
                                           WGPURequestDeviceCallbackInfo callback);
WGPUFuture __wrap_wgpuAdapterRequestDevice(WGPUAdapter adapter, const WGPUDeviceDescriptor *d,
                                           WGPURequestDeviceCallbackInfo callback) {
    std::string features;
    for (size_t i = 0; i < d->requiredFeatureCount; ++i)
        features += " " + std::to_string(int(d->requiredFeatures[i]));
    Digest limits;
    if (const WGPULimits *l = d->requiredLimits)
        limits.add(l->maxStorageBufferBindingSize, l->maxBufferSize, l->maxUniformBufferBindingSize, l->maxBindGroups,
                   l->maxStorageBuffersPerShaderStage, l->maxTextureDimension2D, l->maxColorAttachments,
                   l->maxComputeWorkgroupStorageSize, l->maxComputeInvocationsPerWorkgroup, l->maxVertexAttributes);
    note("device %s: features%s, limits %016llx", text(d->label).c_str(), features.c_str(),
         (unsigned long long) limits.h);
    const WGPUFuture result = __real_wgpuAdapterRequestDevice(adapter, d, callback);
    ADACPP_WGPU_CALL(AdapterRequestDevice, result, adapter, d, callback);
    return result;
}

} // extern "C"
// NOLINTEND(bugprone-reserved-identifier)
