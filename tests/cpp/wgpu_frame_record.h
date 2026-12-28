// Records the WebGPU calls of a frame with all they were given, as JSON: descriptors in full, every object by a number
// of its own (labels repeat), and the functions of the renderer that made the call. After each render pass it also
// takes a picture of what the pass stored, and after the frame it reads the buffers that the frame's shaders could
// write. Built on wgpu_calls.h, whose wrappers hand over each call; include it
// instead of that one, in one source file only. The program needs debug info, for the functions.
//
// recorder.start(device), whatever is made before the frame, recorder.begin_frame(), the frame,
// recorder.end_frame(), recorder.write(path).
#pragma once

#define ADACPP_WGPU_CALL(name, ...) wgpu_record::name(__VA_ARGS__)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <dlfcn.h>
#include <execinfo.h>
#include <json.hpp>
#include <webgpu.h>
#include <wgpu.h>

#include "wgpu_enum_names.h" // name_of(), generated from webgpu.h (render_frame.cmake)

namespace wgpu_record {

using Json = nlohmann::ordered_json;

inline std::string text(WGPUStringView s) {
    return s.data ? std::string(s.data, s.length == WGPU_STRLEN ? std::strlen(s.data) : s.length) : std::string();
}

inline Json flags(uint64_t value, std::initializer_list<const char *> names) {
    Json out = Json::array();
    uint64_t bit = 1;
    for (const char *name : names) {
        if (value & bit)
            out.push_back(name);
        bit <<= 1;
    }
    if (value >= bit)
        throw std::runtime_error("a flag without a name");
    return out;
}
inline Json buffer_usage(WGPUBufferUsage u) {
    return flags(u, {"MapRead", "MapWrite", "CopySrc", "CopyDst", "Index", "Vertex", "Uniform", "Storage", "Indirect",
                     "QueryResolve"});
}
inline Json texture_usage(WGPUTextureUsage u) {
    return flags(u,
                 {"CopySrc", "CopyDst", "TextureBinding", "StorageBinding", "RenderAttachment", "TransientAttachment"});
}
inline Json stages(WGPUShaderStage s) {
    return flags(s, {"Vertex", "Fragment", "Compute"});
}

// What a pass stored, drawn into a texture of our own and read back when the frame is done.
struct Picture {
    size_t pass; // the index of the call that began the pass
    std::string of;
    int texture;
    uint32_t width, height, row;
    bool depth, linear;
    bool reversed; // depth: near is great, and 0 is where nothing was drawn; else near is small, and that is 1
    WGPUBuffer buffer;

    uint32_t channels() const {
        return depth || of == "stencil" ? 1 : 3;
    }
    // Pixels a side that become one: of a depth picture larger than 512.
    uint32_t block() const {
        uint32_t b = 1;
        while (depth && std::max(width, height) / b > 512)
            b *= 2;
        return b;
    }
};

class Recorder {
public:
    // From here on every call is recorded, as made before the frame.
    void start(WGPUDevice device);
    void begin_frame() {
        now_ = &frame_;
    }
    void end_frame() {
        now_ = nullptr;
        for (const Json &o : objects_)
            if (o["made"] == "frame" && o["kind"] != "commandEncoder" && o["kind"] != "commandBuffer")
                throw std::runtime_error("the frame still makes objects: " + o["kind"].get<std::string>());
        for (const Picture &p : taken_)
            pictures_.push_back(described(p, read(p)));
        taken_.clear();
        out_["written"] = written();
        out_["steps"] = steps();
        out_["before"] = std::move(before_);
        out_["frame"] = std::move(frame_);
        out_["objects"] = std::move(objects_);
        out_["pictures"] = std::move(pictures_);
    }
    // The last picture has to be what the program got: rows of 8 bit rgba, of the size of the frame.
    void check_last_picture(const std::vector<uint8_t> &rgba) const;
    // More to say of the recording (the scene, the adapter).
    Json &about() {
        return out_["about"];
    }
    void write(const std::string &path) {
        name_places();
        std::ofstream file(path);
        file << out_.dump(1) << "\n";
        if (!file.flush())
            throw std::runtime_error("cannot write " + path);
    }

    bool on() const {
        return now_ != nullptr;
    }
    // The number of an object made earlier; null for none. An object nobody saw being made is an error.
    Json id(const void *handle) const {
        if (!handle)
            return nullptr;
        const auto it = ids_.find(handle);
        if (it == ids_.end())
            throw std::runtime_error("an object whose making was not recorded");
        return it->second;
    }
    Json &made(const void *handle, const char *kind, const Json &what) {
        const int number = int(objects_.size());
        ids_[handle] = number;
        Json o{{"id", number}, {"kind", kind}, {"made", now_ == &frame_ ? "frame" : "before"}, {"place", place()}};
        o.update(what);
        objects_.push_back(std::move(o));
        return objects_.back();
    }
    size_t call(const char *name, const Json &what) {
        Json c{{"call", name}, {"place", place()}};
        c.update(what);
        now_->push_back(std::move(c));
        return now_->size() - 1;
    }
    void in_pass(const void *pass, const char *name, Json what) {
        what["pass"] = passes_.at(pass).begin;
        call(name, what);
    }
    void began(const void *pass, WGPUCommandEncoder enc, size_t index) {
        passes_[pass] = {index, enc};
    }
    void ended(const void *pass);
    const Json &object(const void *handle) const {
        return objects_.at(id(handle).get<size_t>());
    }

private:
    struct Pass {
        size_t begin;
        WGPUCommandEncoder enc;
    };

    // Where the call came from: a number that name_places() gives its functions.
    int place() {
        void *stack[48];
        const int n = backtrace(stack, 48);
        std::vector<uintptr_t> at;
        for (int i = 0; i < n; ++i) {
            Dl_info info;
            if (dladdr(stack[i], &info) && info.dli_fbase == program())
                at.push_back(uintptr_t(stack[i]) - uintptr_t(info.dli_fbase) - 1); // the call, not what follows it
        }
        const auto [it, fresh] = places_.try_emplace(at, int(places_.size()));
        return it->second;
    }
    static void *program() {
        static void *const base = [] {
            Dl_info info;
            dladdr(reinterpret_cast<void *>(&Recorder::program), &info);
            return info.dli_fbase;
        }();
        return base;
    }
    void name_places();
    Picture picture(WGPUCommandEncoder enc, size_t pass, const std::string &of, const Json &view, bool reversed = true);
    std::vector<float> read(const Picture &p);
    static Json described(const Picture &p, const std::vector<float> &values);
    static std::vector<uint8_t> shown(const Picture &p, const std::vector<float> &values, float lo, float hi);
    // wgpu_frame_steps.h: the picture after each draw.
    struct Replay;
    Json steps();
    Json written();
    const char *mapped(WGPUBuffer buffer, size_t size);
    // The object of a number.
    template <typename H> H handle(const Json &id) const {
        const auto it = std::ranges::find_if(ids_, [&](const auto &e) { return e.second == id; });
        if (it == ids_.end())
            throw std::runtime_error("an object that is gone");
        // NOLINTNEXTLINE(bugprone-casting-through-void): it came from an H, and the map has every kind of handle
        return static_cast<H>(const_cast<void *>(it->first));
    }
    WGPURenderPipeline drawer(const std::string &type, bool multisampled, bool depth);

    WGPUDevice device_ = nullptr;
    Json *now_ = nullptr;
    Json before_ = Json::array(), frame_ = Json::array(), objects_ = Json::array(), pictures_ = Json::array(), out_;
    std::unordered_map<const void *, int> ids_;
    std::unordered_map<const void *, Pass> passes_;
    std::map<std::vector<uintptr_t>, int> places_;
    std::map<std::string, WGPURenderPipeline> drawers_;
    std::vector<Picture> taken_;
};

// NOLINTNEXTLINE(bugprone-throwing-static-initialization): a program that cannot make empty lists has to end
inline Recorder recorder;

// Calls of the recorder's own are not part of the recording.
struct Unseen {
    Json *held;
    Json *&now;
    explicit Unseen(Json *&n) : held(n), now(n) {
        now = nullptr;
    }
    ~Unseen() {
        now = held;
    }
    Unseen(const Unseen &) = delete;
    Unseen &operator=(const Unseen &) = delete;
};

// ---- what each call was given ------------------------------------------------------------------------------------

inline Json color(const WGPUColor &c) {
    return Json::array({c.r, c.g, c.b, c.a});
}
inline Json constants(size_t n, const WGPUConstantEntry *c) {
    Json out = Json::object();
    for (size_t i = 0; i < n; ++i)
        out[text(c[i].key)] = c[i].value;
    return out;
}
inline Json copied(const WGPUTexelCopyTextureInfo *t) {
    return {{"texture", recorder.id(t->texture)},
            {"mip", t->mipLevel},
            {"origin", {t->origin.x, t->origin.y, t->origin.z}},
            {"aspect", name_of(t->aspect)}};
}
inline Json size_of(const WGPUExtent3D *e) {
    return Json::array({e->width, e->height, e->depthOrArrayLayers});
}

// Objects

inline void DeviceCreateBuffer(WGPUBuffer h, WGPUDevice, const WGPUBufferDescriptor *d) {
    if (recorder.on())
        recorder.made(h, "buffer", {{"label", text(d->label)}, {"size", d->size}, {"usage", buffer_usage(d->usage)}});
}
inline void DeviceCreateTexture(WGPUTexture h, WGPUDevice, const WGPUTextureDescriptor *d) {
    if (recorder.on())
        recorder.made(h, "texture",
                      {{"label", text(d->label)},
                       {"size", size_of(&d->size)},
                       {"format", name_of(d->format)},
                       {"dimension", name_of(d->dimension)},
                       {"mips", d->mipLevelCount},
                       {"samples", d->sampleCount},
                       {"usage", texture_usage(d->usage)}});
}
inline void TextureCreateView(WGPUTextureView h, WGPUTexture texture, const WGPUTextureViewDescriptor *d) {
    if (!recorder.on())
        return;
    const WGPUTextureViewDescriptor all = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
    const WGPUTextureViewDescriptor &v = d ? *d : all;
    const auto count = [](uint32_t n, uint32_t rest) { return n == rest ? Json("all") : Json(n); };
    recorder.made(h, "view",
                  {{"label", text(v.label)},
                   {"texture", recorder.id(texture)},
                   {"format", name_of(v.format)},
                   {"dimension", name_of(v.dimension)},
                   {"aspect", name_of(v.aspect)},
                   {"mip", v.baseMipLevel},
                   {"mips", count(v.mipLevelCount, WGPU_MIP_LEVEL_COUNT_UNDEFINED)},
                   {"layer", v.baseArrayLayer},
                   {"layers", count(v.arrayLayerCount, WGPU_ARRAY_LAYER_COUNT_UNDEFINED)}});
}
inline void DeviceCreateSampler(WGPUSampler h, WGPUDevice, const WGPUSamplerDescriptor *d) {
    if (!recorder.on())
        return;
    const WGPUSamplerDescriptor plain = WGPU_SAMPLER_DESCRIPTOR_INIT;
    const WGPUSamplerDescriptor &s = d ? *d : plain;
    recorder.made(h, "sampler",
                  {{"label", text(s.label)},
                   {"address", {name_of(s.addressModeU), name_of(s.addressModeV), name_of(s.addressModeW)}},
                   {"mag", name_of(s.magFilter)},
                   {"min", name_of(s.minFilter)},
                   {"mip", name_of(s.mipmapFilter)},
                   {"compare", name_of(s.compare)}});
}
inline void DeviceCreateBindGroup(WGPUBindGroup h, WGPUDevice, const WGPUBindGroupDescriptor *d) {
    if (!recorder.on())
        return;
    Json entries = Json::array();
    for (size_t i = 0; i < d->entryCount; ++i) {
        const WGPUBindGroupEntry &e = d->entries[i];
        Json o{{"binding", e.binding}};
        if (e.buffer)
            o.update({{"buffer", recorder.id(e.buffer)}, {"offset", e.offset}, {"size", e.size}});
        else if (e.textureView)
            o["view"] = recorder.id(e.textureView);
        else
            o["sampler"] = recorder.id(e.sampler);
        entries.push_back(std::move(o));
    }
    recorder.made(h, "bindGroup",
                  {{"label", text(d->label)}, {"layout", recorder.id(d->layout)}, {"entries", std::move(entries)}});
}
inline void DeviceCreateBindGroupLayout(WGPUBindGroupLayout h, WGPUDevice, const WGPUBindGroupLayoutDescriptor *d) {
    if (!recorder.on())
        return;
    Json entries = Json::array();
    for (size_t i = 0; i < d->entryCount; ++i) {
        const WGPUBindGroupLayoutEntry &e = d->entries[i];
        Json o{{"binding", e.binding}, {"visibility", stages(e.visibility)}};
        if (e.buffer.type != WGPUBufferBindingType_BindingNotUsed)
            o.update({{"buffer", name_of(e.buffer.type)}, {"dynamicOffset", bool(e.buffer.hasDynamicOffset)}});
        else if (e.sampler.type != WGPUSamplerBindingType_BindingNotUsed)
            o["sampler"] = name_of(e.sampler.type);
        else if (e.texture.sampleType != WGPUTextureSampleType_BindingNotUsed)
            o.update({{"texture", name_of(e.texture.sampleType)},
                      {"dimension", name_of(e.texture.viewDimension)},
                      {"multisampled", bool(e.texture.multisampled)}});
        else
            o.update({{"storageTexture", name_of(e.storageTexture.access)},
                      {"format", name_of(e.storageTexture.format)},
                      {"dimension", name_of(e.storageTexture.viewDimension)}});
        entries.push_back(std::move(o));
    }
    recorder.made(h, "bindGroupLayout", {{"label", text(d->label)}, {"entries", std::move(entries)}});
}
inline void ComputePipelineGetBindGroupLayout(WGPUBindGroupLayout h, WGPUComputePipeline pipe, uint32_t group) {
    if (recorder.on())
        recorder.made(h, "bindGroupLayout", {{"label", ""}, {"ofPipeline", recorder.id(pipe)}, {"group", group}});
}
inline void DeviceCreatePipelineLayout(WGPUPipelineLayout h, WGPUDevice, const WGPUPipelineLayoutDescriptor *d) {
    if (!recorder.on())
        return;
    Json groups = Json::array();
    for (size_t i = 0; i < d->bindGroupLayoutCount; ++i)
        groups.push_back(recorder.id(d->bindGroupLayouts[i]));
    recorder.made(h, "pipelineLayout", {{"label", text(d->label)}, {"groups", std::move(groups)}});
}
inline void DeviceCreateShaderModule(WGPUShaderModule h, WGPUDevice, const WGPUShaderModuleDescriptor *d) {
    if (recorder.on()) // the renderer hands over WGSL alone
        recorder.made(h, "shader",
                      {{"label", text(d->label)},
                       {"wgsl", text(reinterpret_cast<const WGPUShaderSourceWGSL *>(d->nextInChain)->code)}});
}
inline void DeviceCreateQuerySet(WGPUQuerySet h, WGPUDevice, const WGPUQuerySetDescriptor *d) {
    if (recorder.on())
        recorder.made(h, "querySet", {{"label", text(d->label)}, {"type", name_of(d->type)}, {"count", d->count}});
}
inline void DeviceCreateComputePipeline(WGPUComputePipeline h, WGPUDevice, const WGPUComputePipelineDescriptor *d) {
    if (recorder.on())
        recorder.made(h, "computePipeline",
                      {{"label", text(d->label)},
                       {"layout", recorder.id(d->layout)}, // none: made from the shader
                       {"compute",
                        {{"shader", recorder.id(d->compute.module)},
                         {"entry", text(d->compute.entryPoint)},
                         {"constants", constants(d->compute.constantCount, d->compute.constants)}}}});
}
inline void DeviceCreateRenderPipeline(WGPURenderPipeline h, WGPUDevice, const WGPURenderPipelineDescriptor *d) {
    if (!recorder.on())
        return;
    Json buffers = Json::array();
    for (size_t i = 0; i < d->vertex.bufferCount; ++i) {
        const WGPUVertexBufferLayout &b = d->vertex.buffers[i];
        Json attributes = Json::array();
        for (size_t k = 0; k < b.attributeCount; ++k)
            attributes.push_back({{"location", b.attributes[k].shaderLocation},
                                  {"format", name_of(b.attributes[k].format)},
                                  {"offset", b.attributes[k].offset}});
        buffers.push_back(
            {{"stride", b.arrayStride}, {"step", name_of(b.stepMode)}, {"attributes", std::move(attributes)}});
    }
    Json p{{"label", text(d->label)},
           {"layout", recorder.id(d->layout)},
           {"vertex",
            {{"shader", recorder.id(d->vertex.module)},
             {"entry", text(d->vertex.entryPoint)},
             {"constants", constants(d->vertex.constantCount, d->vertex.constants)},
             {"buffers", std::move(buffers)}}},
           {"topology", name_of(d->primitive.topology)},
           {"frontFace", name_of(d->primitive.frontFace)},
           {"cull", name_of(d->primitive.cullMode)},
           {"samples", d->multisample.count},
           {"sampleMask", d->multisample.mask},
           {"alphaToCoverage", bool(d->multisample.alphaToCoverageEnabled)}};
    if (const WGPUDepthStencilState *z = d->depthStencil) {
        const auto face = [](const WGPUStencilFaceState &f) {
            return Json{{"compare", name_of(f.compare)},
                        {"fail", name_of(f.failOp)},
                        {"depthFail", name_of(f.depthFailOp)},
                        {"pass", name_of(f.passOp)}};
        };
        p["depthStencil"] = {
            {"format", name_of(z->format)},          {"write", z->depthWriteEnabled == WGPUOptionalBool_True},
            {"compare", name_of(z->depthCompare)},   {"bias", z->depthBias},
            {"biasSlope", z->depthBiasSlopeScale},   {"biasClamp", z->depthBiasClamp},
            {"stencilFront", face(z->stencilFront)}, {"stencilBack", face(z->stencilBack)},
            {"stencilReadMask", z->stencilReadMask}, {"stencilWriteMask", z->stencilWriteMask}};
    }
    if (d->fragment) {
        Json targets = Json::array();
        for (size_t i = 0; i < d->fragment->targetCount; ++i) {
            const WGPUColorTargetState &t = d->fragment->targets[i];
            Json o{{"format", name_of(t.format)},
                   {"write", flags(t.writeMask, {"Red", "Green", "Blue", "Alpha"})},
                   {"blend", nullptr}};
            if (t.blend) {
                const auto part = [](const WGPUBlendComponent &b) {
                    return Json{{"operation", name_of(b.operation)},
                                {"src", name_of(b.srcFactor)},
                                {"dst", name_of(b.dstFactor)}};
                };
                o["blend"] = {{"color", part(t.blend->color)}, {"alpha", part(t.blend->alpha)}};
            }
            targets.push_back(std::move(o));
        }
        p["fragment"] = {{"shader", recorder.id(d->fragment->module)},
                         {"entry", text(d->fragment->entryPoint)},
                         {"constants", constants(d->fragment->constantCount, d->fragment->constants)},
                         {"targets", std::move(targets)}};
    }
    recorder.made(h, "renderPipeline", p);
}
inline void DeviceCreateCommandEncoder(WGPUCommandEncoder h, WGPUDevice, const WGPUCommandEncoderDescriptor *) {
    if (recorder.on()) {
        recorder.made(h, "commandEncoder", Json::object());
        recorder.call("createCommandEncoder", {{"encoder", recorder.id(h)}});
    }
}
inline void CommandEncoderFinish(WGPUCommandBuffer h, WGPUCommandEncoder enc, const WGPUCommandBufferDescriptor *) {
    if (recorder.on()) {
        recorder.made(h, "commandBuffer", {{"encoder", recorder.id(enc)}});
        recorder.call("finish", {{"encoder", recorder.id(enc)}, {"commandBuffer", recorder.id(h)}});
    }
}
inline void BindGroupLayoutAddRef(WGPUBindGroupLayout) {}
inline void AdapterRequestDevice(WGPUFuture, WGPUAdapter, const WGPUDeviceDescriptor *, WGPURequestDeviceCallbackInfo) {
}

// The queue

inline void QueueWriteBuffer(WGPUQueue, WGPUBuffer buffer, uint64_t at, const void *, size_t size) {
    if (recorder.on())
        recorder.call("writeBuffer", {{"buffer", recorder.id(buffer)}, {"offset", at}, {"size", size}});
}
inline void QueueWriteTexture(WGPUQueue, const WGPUTexelCopyTextureInfo *to, const void *, size_t size,
                              const WGPUTexelCopyBufferLayout *layout, const WGPUExtent3D *extent) {
    if (recorder.on())
        recorder.call(
            "writeTexture",
            {{"to", copied(to)}, {"size", size}, {"bytesPerRow", layout->bytesPerRow}, {"extent", size_of(extent)}});
}
inline void QueueSubmit(WGPUQueue, size_t count, const WGPUCommandBuffer *commands) {
    if (!recorder.on())
        return;
    Json all = Json::array();
    for (size_t i = 0; i < count; ++i)
        all.push_back(recorder.id(commands[i]));
    recorder.call("submit", {{"commandBuffers", std::move(all)}});
}
inline void BufferMapAsync(WGPUFuture, WGPUBuffer buffer, WGPUMapMode mode, size_t at, size_t size,
                           WGPUBufferMapCallbackInfo) {
    if (recorder.on())
        recorder.call("mapAsync", {{"buffer", recorder.id(buffer)},
                                   {"mode", flags(mode, {"Read", "Write"})},
                                   {"offset", at},
                                   {"size", size}});
}

// Passes

inline void CommandEncoderBeginRenderPass(WGPURenderPassEncoder pass, WGPUCommandEncoder enc,
                                          const WGPURenderPassDescriptor *d) {
    if (!recorder.on())
        return;
    Json colors = Json::array();
    for (size_t i = 0; i < d->colorAttachmentCount; ++i) {
        const WGPURenderPassColorAttachment &c = d->colorAttachments[i];
        colors.push_back({{"view", recorder.id(c.view)},
                          {"resolve", recorder.id(c.resolveTarget)},
                          {"load", name_of(c.loadOp)},
                          {"store", name_of(c.storeOp)},
                          {"clear", color(c.clearValue)}});
    }
    Json p{{"label", text(d->label)},
           {"encoder", recorder.id(enc)},
           {"colors", std::move(colors)},
           {"depthStencil", nullptr},
           {"timed", d->timestampWrites != nullptr}};
    if (const WGPURenderPassDepthStencilAttachment *z = d->depthStencilAttachment)
        p["depthStencil"] = {{"view", recorder.id(z->view)},
                             {"load", name_of(z->depthLoadOp)},
                             {"store", name_of(z->depthStoreOp)},
                             {"clear", z->depthClearValue},
                             {"readOnly", bool(z->depthReadOnly)},
                             {"stencilLoad", name_of(z->stencilLoadOp)},
                             {"stencilStore", name_of(z->stencilStoreOp)},
                             {"stencilClear", z->stencilClearValue},
                             {"stencilReadOnly", bool(z->stencilReadOnly)}};
    recorder.began(pass, enc, recorder.call("beginRenderPass", p));
}
inline void CommandEncoderBeginComputePass(WGPUComputePassEncoder pass, WGPUCommandEncoder enc,
                                           const WGPUComputePassDescriptor *d) {
    if (recorder.on())
        recorder.began(pass, enc,
                       recorder.call("beginComputePass", {{"label", d ? text(d->label) : std::string()},
                                                          {"encoder", recorder.id(enc)},
                                                          {"timed", d && d->timestampWrites}}));
}
inline void RenderPassEncoderEnd(WGPURenderPassEncoder pass) {
    if (recorder.on()) {
        recorder.in_pass(pass, "end", Json::object());
        recorder.ended(pass);
    }
}
inline void ComputePassEncoderEnd(WGPUComputePassEncoder pass) {
    if (recorder.on())
        recorder.in_pass(pass, "end", Json::object());
}

template <typename Pass>
void set_bind_group(Pass pass, uint32_t index, WGPUBindGroup group, size_t count, const uint32_t *offsets) {
    if (recorder.on())
        recorder.in_pass(pass, "setBindGroup",
                         {{"index", index},
                          {"group", recorder.id(group)},
                          {"dynamicOffsets", std::vector<uint32_t>(offsets, offsets + count)}});
}
inline void RenderPassEncoderSetBindGroup(WGPURenderPassEncoder pass, uint32_t index, WGPUBindGroup group, size_t count,
                                          const uint32_t *offsets) {
    set_bind_group(pass, index, group, count, offsets);
}
inline void ComputePassEncoderSetBindGroup(WGPUComputePassEncoder pass, uint32_t index, WGPUBindGroup group,
                                           size_t count, const uint32_t *offsets) {
    set_bind_group(pass, index, group, count, offsets);
}
inline void RenderPassEncoderSetPipeline(WGPURenderPassEncoder pass, WGPURenderPipeline pipe) {
    if (recorder.on())
        recorder.in_pass(pass, "setPipeline", {{"pipeline", recorder.id(pipe)}});
}
inline void ComputePassEncoderSetPipeline(WGPUComputePassEncoder pass, WGPUComputePipeline pipe) {
    if (recorder.on())
        recorder.in_pass(pass, "setPipeline", {{"pipeline", recorder.id(pipe)}});
}
inline Json bytes(uint64_t size) {
    return size == WGPU_WHOLE_SIZE ? Json("rest") : Json(size);
}
inline void RenderPassEncoderSetVertexBuffer(WGPURenderPassEncoder pass, uint32_t slot, WGPUBuffer buffer, uint64_t at,
                                             uint64_t size) {
    if (recorder.on())
        recorder.in_pass(pass, "setVertexBuffer",
                         {{"slot", slot}, {"buffer", recorder.id(buffer)}, {"offset", at}, {"size", bytes(size)}});
}
inline void RenderPassEncoderSetIndexBuffer(WGPURenderPassEncoder pass, WGPUBuffer buffer, WGPUIndexFormat format,
                                            uint64_t at, uint64_t size) {
    if (recorder.on())
        recorder.in_pass(
            pass, "setIndexBuffer",
            {{"buffer", recorder.id(buffer)}, {"format", name_of(format)}, {"offset", at}, {"size", bytes(size)}});
}
inline void RenderPassEncoderDraw(WGPURenderPassEncoder pass, uint32_t vertices, uint32_t instances, uint32_t first,
                                  uint32_t first_instance) {
    if (recorder.on())
        recorder.in_pass(pass, "draw",
                         {{"vertices", vertices},
                          {"instances", instances},
                          {"firstVertex", first},
                          {"firstInstance", first_instance}});
}
inline void RenderPassEncoderDrawIndirect(WGPURenderPassEncoder pass, WGPUBuffer args, uint64_t at) {
    if (recorder.on())
        recorder.in_pass(pass, "drawIndirect", {{"buffer", recorder.id(args)}, {"offset", at}});
}
inline void RenderPassEncoderDrawIndexed(WGPURenderPassEncoder pass, uint32_t indices, uint32_t instances,
                                         uint32_t first, int32_t base, uint32_t first_instance) {
    if (recorder.on())
        recorder.in_pass(pass, "drawIndexed",
                         {{"indices", indices},
                          {"instances", instances},
                          {"firstIndex", first},
                          {"baseVertex", base},
                          {"firstInstance", first_instance}});
}
inline void ComputePassEncoderDispatchWorkgroups(WGPUComputePassEncoder pass, uint32_t x, uint32_t y, uint32_t z) {
    if (recorder.on())
        recorder.in_pass(pass, "dispatch", {{"groups", {x, y, z}}});
}

// Copies

inline void CommandEncoderCopyBufferToBuffer(WGPUCommandEncoder enc, WGPUBuffer from, uint64_t from_at, WGPUBuffer to,
                                             uint64_t to_at, uint64_t size) {
    if (recorder.on())
        recorder.call("copyBufferToBuffer", {{"encoder", recorder.id(enc)},
                                             {"from", recorder.id(from)},
                                             {"fromOffset", from_at},
                                             {"to", recorder.id(to)},
                                             {"toOffset", to_at},
                                             {"size", size}});
}
inline void CommandEncoderCopyTextureToBuffer(WGPUCommandEncoder enc, const WGPUTexelCopyTextureInfo *from,
                                              const WGPUTexelCopyBufferInfo *to, const WGPUExtent3D *extent) {
    if (recorder.on())
        recorder.call("copyTextureToBuffer", {{"encoder", recorder.id(enc)},
                                              {"from", copied(from)},
                                              {"to", recorder.id(to->buffer)},
                                              {"offset", to->layout.offset},
                                              {"extent", size_of(extent)}});
}
inline void CommandEncoderResolveQuerySet(WGPUCommandEncoder enc, WGPUQuerySet set, uint32_t first, uint32_t count,
                                          WGPUBuffer to, uint64_t at) {
    if (recorder.on())
        recorder.call("resolveQuerySet", {{"encoder", recorder.id(enc)},
                                          {"querySet", recorder.id(set)},
                                          {"first", first},
                                          {"count", count},
                                          {"to", recorder.id(to)},
                                          {"offset", at}});
}

} // namespace wgpu_record

#include "wgpu_calls.h"

// The calls that wgpu_calls.h has no text for. NOLINTBEGIN(bugprone-reserved-identifier): the linker's names
extern "C" {
WGPUCommandEncoder __real_wgpuDeviceCreateCommandEncoder(WGPUDevice device, const WGPUCommandEncoderDescriptor *d);
WGPUCommandEncoder __wrap_wgpuDeviceCreateCommandEncoder(WGPUDevice device, const WGPUCommandEncoderDescriptor *d) {
    const WGPUCommandEncoder result = __real_wgpuDeviceCreateCommandEncoder(device, d);
    ADACPP_WGPU_CALL(DeviceCreateCommandEncoder, result, device, d);
    return result;
}
WGPUCommandBuffer __real_wgpuCommandEncoderFinish(WGPUCommandEncoder enc, const WGPUCommandBufferDescriptor *d);
WGPUCommandBuffer __wrap_wgpuCommandEncoderFinish(WGPUCommandEncoder enc, const WGPUCommandBufferDescriptor *d) {
    const WGPUCommandBuffer result = __real_wgpuCommandEncoderFinish(enc, d);
    ADACPP_WGPU_CALL(CommandEncoderFinish, result, enc, d);
    return result;
}
void __real_wgpuRenderPassEncoderEnd(WGPURenderPassEncoder pass);
void __wrap_wgpuRenderPassEncoderEnd(WGPURenderPassEncoder pass) {
    __real_wgpuRenderPassEncoderEnd(pass);
    ADACPP_WGPU_CALL(RenderPassEncoderEnd, pass);
}
void __real_wgpuComputePassEncoderEnd(WGPUComputePassEncoder pass);
void __wrap_wgpuComputePassEncoderEnd(WGPUComputePassEncoder pass) {
    __real_wgpuComputePassEncoderEnd(pass);
    ADACPP_WGPU_CALL(ComputePassEncoderEnd, pass);
}
}
// NOLINTEND(bugprone-reserved-identifier)

namespace wgpu_record {

inline void Recorder::start(WGPUDevice device) {
    device_ = device;
    wgpu_calls::added_texture_usage = WGPUTextureUsage_TextureBinding; // for the pictures
    wgpu_calls::added_storage_usage = WGPUBufferUsage_CopySrc;         // for written()
    now_ = &before_;
}

// ---- pictures ----------------------------------------------------------------------------------------------------

inline void Recorder::ended(const void *pass) {
    if (now_ != &frame_)
        return;
    const Pass p = passes_.at(pass);
    const Json begin = frame_.at(p.begin);
    const Unseen quiet(now_);
    for (const Json &c : begin["colors"]) {
        if (c["store"] == "Store")
            taken_.push_back(picture(p.enc, p.begin, "color", c["view"]));
        if (!c["resolve"].is_null())
            taken_.push_back(picture(p.enc, p.begin, "resolved", c["resolve"]));
    }
    if (const Json &z = begin["depthStencil"]; !z.is_null() && z["store"] == "Store")
        taken_.push_back(picture(p.enc, p.begin, "depth", z["view"], z["clear"] == 0.0));
}

// A pipeline that draws a texture as it is into an rgba32float one: the mean of a pixel's samples, which is what a
// resolve gives; of depth the nearest (the greatest: where the renderer has more than one, its depth is reversed); of
// the stencil the share of samples where it is not zero.
inline WGPURenderPipeline Recorder::drawer(const std::string &type, bool multisampled, bool depth) {
    WGPURenderPipeline &made = drawers_[type];
    if (made)
        return made;
    std::string code = "@group(0) @binding(0) var t: " + type + ";\n" + R"(
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(at.xy);
    var sum = vec4<f32>(0.0);
)";
    if (type.ends_with("<u32>"))
        code += "    for (var s = 0; s < 4; s = s + 1) { sum = sum + vec4<f32>(f32(textureLoad(t, p, s).r != 0u) / "
                "4.0); }\n";
    else if (depth && multisampled)
        code += "    for (var s = 0; s < 4; s = s + 1) { sum = max(sum, vec4<f32>(textureLoad(t, p, s))); }\n";
    else if (multisampled)
        code += "    for (var s = 0; s < 4; s = s + 1) { sum = sum + textureLoad(t, p, s) / 4.0; }\n";
    else
        code += "    sum = sum + textureLoad(t, p, 0);\n";
    code += "    return sum;\n}\n";
    WGPUShaderSourceWGSL src = WGPU_SHADER_SOURCE_WGSL_INIT;
    src.code = {code.data(), code.size()};
    WGPUShaderModuleDescriptor sd = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
    sd.nextInChain = &src.chain;
    WGPUShaderModule shader = wgpuDeviceCreateShaderModule(device_, &sd);
    WGPUColorTargetState target = WGPU_COLOR_TARGET_STATE_INIT;
    target.format = WGPUTextureFormat_RGBA32Float;
    WGPUFragmentState fs = WGPU_FRAGMENT_STATE_INIT;
    fs.module = shader;
    fs.entryPoint = {"fs", 2};
    fs.targetCount = 1;
    fs.targets = &target;
    WGPURenderPipelineDescriptor d = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
    d.vertex.module = shader;
    d.vertex.entryPoint = {"vs", 2};
    d.fragment = &fs;
    made = wgpuDeviceCreateRenderPipeline(device_, &d);
    return made;
}

inline Picture Recorder::picture(WGPUCommandEncoder enc, size_t pass, const std::string &of, const Json &view_id,
                                 bool reversed) {
    const Json &view = objects_.at(view_id.get<size_t>());
    const Json &texture = objects_.at(view["texture"].get<size_t>());
    const uint32_t mip = view["mip"];
    const uint32_t w = std::max(1u, texture["size"][0].get<uint32_t>() >> mip),
                   h = std::max(1u, texture["size"][1].get<uint32_t>() >> mip);
    const bool depth = of == "depth", stencil = of == "stencil", multisampled = texture["samples"] > 1;
    if (stencil && !multisampled)
        throw std::runtime_error("a stencil with one sample a pixel");
    const std::string type = stencil        ? "texture_multisampled_2d<u32>"
                             : depth        ? (multisampled ? "texture_depth_multisampled_2d" : "texture_depth_2d")
                             : multisampled ? "texture_multisampled_2d<f32>"
                                            : "texture_2d<f32>";

    WGPUTextureViewDescriptor vd = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
    vd.baseMipLevel = mip;
    vd.mipLevelCount = 1;
    vd.aspect = depth ? WGPUTextureAspect_DepthOnly : stencil ? WGPUTextureAspect_StencilOnly : WGPUTextureAspect_All;
    WGPUBindGroupEntry entry = WGPU_BIND_GROUP_ENTRY_INIT;
    entry.textureView = wgpuTextureCreateView(handle<WGPUTexture>(texture["id"]), &vd);
    const WGPURenderPipeline pipe = drawer(type, multisampled, depth);
    WGPUBindGroupDescriptor bd = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    bd.layout = wgpuRenderPipelineGetBindGroupLayout(pipe, 0);
    bd.entryCount = 1;
    bd.entries = &entry;

    WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
    td.size = {w, h, 1};
    td.format = WGPUTextureFormat_RGBA32Float;
    td.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc;
    const WGPUTexture copy = wgpuDeviceCreateTexture(device_, &td);
    WGPURenderPassColorAttachment to = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
    to.view = wgpuTextureCreateView(copy, nullptr);
    to.loadOp = WGPULoadOp_Clear;
    to.storeOp = WGPUStoreOp_Store;
    WGPURenderPassDescriptor rd = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
    rd.colorAttachmentCount = 1;
    rd.colorAttachments = &to;
    const WGPURenderPassEncoder own = wgpuCommandEncoderBeginRenderPass(enc, &rd);
    wgpuRenderPassEncoderSetPipeline(own, pipe);
    const WGPUBindGroup group = wgpuDeviceCreateBindGroup(device_, &bd);
    wgpuRenderPassEncoderSetBindGroup(own, 0, group, 0, nullptr);
    wgpuRenderPassEncoderDraw(own, 3, 1, 0, 0);
    wgpuRenderPassEncoderEnd(own);
    wgpuRenderPassEncoderRelease(own);

    const uint32_t row = (w * 16 + 255) & ~255u; // bytesPerRow must be a multiple of 256
    WGPUBufferDescriptor od = WGPU_BUFFER_DESCRIPTOR_INIT;
    od.size = uint64_t(row) * h;
    od.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead;
    WGPUTexelCopyTextureInfo from = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
    from.texture = copy;
    WGPUTexelCopyBufferInfo into = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
    into.buffer = wgpuDeviceCreateBuffer(device_, &od);
    into.layout.bytesPerRow = row;
    into.layout.rowsPerImage = h;
    wgpuCommandEncoderCopyTextureToBuffer(enc, &from, &into, &td.size);
    wgpuBindGroupRelease(group);
    wgpuBindGroupLayoutRelease(bd.layout);
    wgpuTextureViewRelease(entry.textureView);
    wgpuTextureViewRelease(to.view);
    wgpuTextureRelease(copy);
    const std::string format = texture["format"];
    return {pass, of, texture["id"], w, h, row, depth, format.ends_with("Float"), reversed, into.buffer};
}

// What a buffer that is being read back holds, once it has got there.
inline const char *Recorder::mapped(WGPUBuffer buffer, size_t size) {
    bool done = false;
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange): the mode is set below
    WGPUBufferMapCallbackInfo cb = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
    cb.mode = WGPUCallbackMode_AllowProcessEvents;
    cb.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void *ud, void *) {
        *static_cast<bool *>(ud) = status == WGPUMapAsyncStatus_Success;
    };
    cb.userdata1 = &done;
    wgpuBufferMapAsync(buffer, WGPUMapMode_Read, 0, size, cb);
    wgpuDevicePoll(device_, true, nullptr);
    if (!done)
        throw std::runtime_error("a buffer cannot be read back");
    return static_cast<const char *>(wgpuBufferGetConstMappedRange(buffer, 0, size));
}

// The buffers that the frame's shaders could write, as they are after it, as numbers of 32 bits. Not those of a bind
// group layout that WebGPU made from the shader itself: it does not say which they are. Of those, the counts of an
// indirect draw are here all the same.
inline Json Recorder::written() {
    std::set<int> found;
    for (const Json &c : frame_)
        if (c["call"] == "setBindGroup") {
            const Json &group = objects_.at(c["group"].get<size_t>());
            const Json &rules = objects_.at(group["layout"].get<size_t>());
            for (const Json &e : group["entries"])
                for (const Json &rule : rules.value("entries", Json::array()))
                    if (rule["binding"] == e["binding"] && rule.value("buffer", "") == "Storage")
                        found.insert(e["buffer"].get<int>());
        } else if (c["call"] == "drawIndirect") {
            found.insert(c["buffer"].get<int>());
        }
    Json out = Json::array();
    for (const int number : found) {
        WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
        d.size = objects_.at(size_t(number))["size"];
        d.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead;
        const WGPUBuffer copy = wgpuDeviceCreateBuffer(device_, &d);
        const WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(device_, nullptr);
        wgpuCommandEncoderCopyBufferToBuffer(enc, handle<WGPUBuffer>(number), 0, copy, 0, d.size);
        const WGPUCommandBuffer commands = wgpuCommandEncoderFinish(enc, nullptr);
        wgpuQueueSubmit(wgpuDeviceGetQueue(device_), 1, &commands);
        std::vector<uint32_t> words(d.size / 4);
        std::memcpy(words.data(), mapped(copy, d.size), words.size() * 4);
        wgpuBufferUnmap(copy);
        out.push_back({{"buffer", number}, {"words", std::move(words)}});
    }
    return out;
}

// The values of a picture, rows of rgb, or of depth alone. A depth picture larger than 512 is made smaller, its values
// then the nearest of a block. Lets go of the buffer they were in.
inline std::vector<float> Recorder::read(const Picture &p) {
    const char *data = mapped(p.buffer, size_t(p.row) * p.height); // rows of rgba, as floats
    const uint32_t block = p.block(), channels = p.channels();
    std::vector<float> out;
    out.reserve(size_t(p.width / block) * (p.height / block) * channels);
    for (uint32_t y = 0; y + block <= p.height; y += block)
        for (uint32_t x = 0; x + block <= p.width; x += block)
            for (uint32_t c = 0; c < channels; ++c) {
                float v = 0.0f;
                for (uint32_t k = 0; k < block * block; ++k) {
                    float w;
                    const char *at = data + size_t(y + k / block) * p.row + size_t(x + k % block) * 16;
                    std::memcpy(&w, at + size_t(c) * 4, 4);
                    v = k == 0 ? w : p.reversed ? std::max(v, w) : std::min(v, w);
                }
                out.push_back(v);
            }
    wgpuBufferUnmap(p.buffer);
    wgpuBufferRelease(p.buffer);
    return out;
}

// The nearest and the farthest depth of what was drawn, the lesser number first; {1, 0} for nothing.
inline std::array<float, 2> depth_range(const Picture &p, const std::vector<float> &values) {
    std::array<float, 2> range{1.0f, 0.0f};
    for (const float z : values)
        if (z != (p.reversed ? 0.0f : 1.0f))
            range = {std::min(range[0], z), std::max(range[1], z)};
    return range;
}

// 8 bits a channel, top row first: a unorm format as it is; a float one, linear light, clamped and sRGB-encoded; depth
// as grey, from the farthest thing drawn (darkest) to the nearest, on a scale of distance: of 1 / depth where it is
// reversed, which is how a perspective view has it. There, all that is over eight times as far as the nearest thing is
// as dark, or a view to the horizon would show nothing else. `lo` and `hi`: the range of depths.
inline std::vector<uint8_t> Recorder::shown(const Picture &p, const std::vector<float> &values, float lo, float hi) {
    const auto distance = [&](float z) { return p.reversed ? 1 / z : z; };
    const float near = distance(p.reversed ? hi : lo);
    const float far = p.reversed ? std::min(distance(lo), 8 * near) : hi;
    std::vector<uint8_t> out;
    out.reserve(values.size());
    for (float v : values) {
        if (p.depth)
            v = v == (p.reversed ? 0.0f : 1.0f) ? 0.0f
                : far <= near                   ? 1.0f
                                                : 0.25f + 0.75f * std::max(far - distance(v), 0.0f) / (far - near);
        else if (p.linear)
            v = v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1 / 2.4f) - 0.055f;
        out.push_back(uint8_t(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f)));
    }
    return out;
}

inline std::string hex(const std::vector<uint8_t> &bytes) {
    constexpr const char *digits = "0123456789abcdef";
    std::string out;
    out.reserve(bytes.size() * 2);
    for (const uint8_t b : bytes) {
        out += digits[b >> 4];
        out += digits[b & 15];
    }
    return out;
}

inline Json Recorder::described(const Picture &p, const std::vector<float> &values) {
    const auto [lo, hi] = p.depth ? depth_range(p, values) : std::array<float, 2>{};
    Json out{{"pass", p.pass},
             {"of", p.of},
             {"texture", p.texture},
             {"width", p.width / p.block()},
             {"height", p.height / p.block()},
             {"channels", p.channels()},
             {"linear", p.linear && !p.depth}};
    if (p.depth)
        out["depth"] = {lo, hi};
    out["exact"] = wgpu_calls::hash(values.data(), values.size() * sizeof(float)); // of the values, not of the 8 bits
    out["hex"] = hex(shown(p, values, lo, hi));
    return out;
}

inline void Recorder::check_last_picture(const std::vector<uint8_t> &rgba) const {
    const Json *last = nullptr;
    for (const Json &p : out_["pictures"])
        if (p["of"] != "depth")
            last = &p;
    if (!last)
        throw std::runtime_error("no picture of the frame");
    std::vector<uint8_t> rgb;
    for (size_t i = 0; i < rgba.size(); ++i)
        if (i % 4 != 3)
            rgb.push_back(rgba[i]);
    if ((*last)["hex"] != hex(rgb))
        throw std::runtime_error("the last picture is not the frame");
}

// ---- functions ---------------------------------------------------------------------------------------------------

// The renderer's functions of every place, the innermost first, inlined ones too: [function, file, line].
inline void Recorder::name_places() {
    std::vector<uintptr_t> all;
    for (const auto &[stack, number] : places_)
        all.insert(all.end(), stack.begin(), stack.end());
    std::sort(all.begin(), all.end());
    all.erase(std::unique(all.begin(), all.end()), all.end());

    std::map<uintptr_t, Json> functions;
    constexpr size_t some = 200; // addresses a command line
    for (size_t first = 0; first < all.size(); first += some) {
        std::ostringstream command;
        command << ADACPP_ADDR2LINE << " -a -f -i -C -e /proc/" << getpid() << "/exe" << std::hex;
        for (size_t i = first; i < std::min(all.size(), first + some); ++i)
            command << " 0x" << all[i];
        // NOLINTNEXTLINE(cert-env33-c,bugprone-command-processor): the build's own addr2line, with numbers only
        FILE *pipe = popen(command.str().c_str(), "r");
        if (!pipe)
            throw std::runtime_error("cannot run " ADACPP_ADDR2LINE);
        std::string output;
        char part[4096];
        for (size_t n; (n = fread(part, 1, sizeof(part), pipe)) > 0;)
            output.append(part, n);
        if (pclose(pipe) != 0)
            throw std::runtime_error(ADACPP_ADDR2LINE " failed");
        // An address, then two lines a function: its name, and file:line.
        std::istringstream lines(output);
        uintptr_t address = 0;
        for (std::string line, where; std::getline(lines, line);) {
            if (line.starts_with("0x")) {
                address = std::stoull(line, nullptr, 16);
                functions[address] = Json::array();
                continue;
            }
            std::getline(lines, where);
            const size_t in = where.rfind("/src/render/"), colon = where.rfind(':');
            if (in != std::string::npos)
                functions[address].push_back(
                    {line, where.substr(in + 1, colon - in - 1), std::strtol(where.c_str() + colon + 1, nullptr, 10)});
        }
    }
    Json places = Json::array();
    for (size_t i = 0; i < places_.size(); ++i)
        places.push_back(Json::array());
    for (const auto &[stack, number] : places_)
        for (const uintptr_t at : stack)
            for (const Json &f : functions[at])
                places[size_t(number)].push_back(f);
    out_["places"] = std::move(places);
}

} // namespace wgpu_record
