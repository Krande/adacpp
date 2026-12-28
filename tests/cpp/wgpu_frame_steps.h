// The picture after each draw of a recorded frame, the part of wgpu_frame_record.h that is Recorder::steps(). Each
// render pass is recorded a second time from the calls, but ends after every draw, with all it holds stored, and begins
// again with that loaded. The renderer has no part in it. By then every buffer holds what the draws read: uploads are
// done before the frame's list of commands runs, and what shaders wrote for a draw stays. That the pictures are right
// is checked: after the last draw of a pass they have to be, value for value, those of the frame itself.
#pragma once

#include "wgpu_frame_record.h"

namespace wgpu_record {

// One render pass, recorded again.
struct Recorder::Replay {
    Recorder &r;
    const Json &begin;
    bool begun = false;
    // What was set since the pass began.
    Json pipeline;
    std::map<uint32_t, Json> groups, vertices;
    Json indices;

    void set(const Json &c) {
        const std::string name = c["call"];
        if (name == "setPipeline")
            pipeline = c["pipeline"];
        else if (name == "setBindGroup")
            groups[c["index"]] = c;
        else if (name == "setVertexBuffer")
            vertices[c["slot"]] = c;
        else if (name == "setIndexBuffer")
            indices = c;
        else
            throw std::runtime_error("a call that cannot be made again: " + name);
    }

    static uint64_t bytes(const Json &size) {
        return size.is_string() ? WGPU_WHOLE_SIZE : size.get<uint64_t>();
    }

    // The pass from its beginning, or on from where it was, with one draw or with none.
    void encode(WGPUCommandEncoder enc, const Json *draw, WGPUQuerySet queries) {
        const auto load = [&](const Json &op) { return begun || op == "Load" ? WGPULoadOp_Load : WGPULoadOp_Clear; };
        std::vector<WGPURenderPassColorAttachment> colors;
        for (const Json &c : begin["colors"]) {
            WGPURenderPassColorAttachment a = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
            a.view = r.handle<WGPUTextureView>(c["view"]);
            if (!c["resolve"].is_null())
                a.resolveTarget = r.handle<WGPUTextureView>(c["resolve"]);
            a.loadOp = load(c["load"]);
            a.storeOp = WGPUStoreOp_Store;
            a.clearValue = {c["clear"][0], c["clear"][1], c["clear"][2], c["clear"][3]};
            colors.push_back(a);
        }
        WGPURenderPassDepthStencilAttachment depth = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
        WGPURenderPassDescriptor d = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
        d.colorAttachmentCount = colors.size();
        d.colorAttachments = colors.data();
        d.occlusionQuerySet = queries;
        if (const Json &z = begin["depthStencil"]; !z.is_null()) {
            depth.view = r.handle<WGPUTextureView>(z["view"]);
            depth.depthReadOnly = z["readOnly"];
            depth.stencilReadOnly = z["stencilReadOnly"];
            depth.depthClearValue = z["clear"];
            if (!z["readOnly"]) {
                depth.depthLoadOp = load(z["load"]);
                depth.depthStoreOp = WGPUStoreOp_Store;
            }
            if (z["stencilLoad"] != "Undefined") {
                depth.stencilLoadOp = load(z["stencilLoad"]);
                depth.stencilStoreOp = WGPUStoreOp_Store;
                depth.stencilClearValue = z["stencilClear"];
            }
            d.depthStencilAttachment = &depth;
        }
        begun = true;
        const WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(enc, &d);
        if (draw) {
            wgpuRenderPassEncoderSetPipeline(pass, r.handle<WGPURenderPipeline>(pipeline));
            for (const auto &[at, c] : groups) {
                const std::vector<uint32_t> offsets = c["dynamicOffsets"];
                wgpuRenderPassEncoderSetBindGroup(pass, at, r.handle<WGPUBindGroup>(c["group"]), offsets.size(),
                                                  offsets.data());
            }
            for (const auto &[at, c] : vertices)
                wgpuRenderPassEncoderSetVertexBuffer(pass, at, r.handle<WGPUBuffer>(c["buffer"]), c["offset"],
                                                     bytes(c["size"]));
            if (!indices.is_null())
                wgpuRenderPassEncoderSetIndexBuffer(pass, r.handle<WGPUBuffer>(indices["buffer"]),
                                                    indices["format"] == "Uint32" ? WGPUIndexFormat_Uint32
                                                                                  : WGPUIndexFormat_Uint16,
                                                    indices["offset"], bytes(indices["size"]));
            wgpuRenderPassEncoderBeginOcclusionQuery(pass, 0);
            const Json &c = *draw;
            if (c["call"] == "draw")
                wgpuRenderPassEncoderDraw(pass, c["vertices"], c["instances"], c["firstVertex"], c["firstInstance"]);
            else if (c["call"] == "drawIndirect")
                wgpuRenderPassEncoderDrawIndirect(pass, r.handle<WGPUBuffer>(c["buffer"]), c["offset"]);
            else
                wgpuRenderPassEncoderDrawIndexed(pass, c["indices"], c["instances"], c["firstIndex"], c["baseVertex"],
                                                 c["firstInstance"]);
            wgpuRenderPassEncoderEndOcclusionQuery(pass);
        }
        wgpuRenderPassEncoderEnd(pass);
        wgpuRenderPassEncoderRelease(pass);
    }
};

// For each pass a first entry, its picture before any draw, then one for each draw: whether any sample got through the
// tests, how many pixels of the picture, of the depth and of the stencil it changed, and the box that holds the changed
// part of the picture. The picture is the one that is there at the end of the pass: the resolved one, or else the
// colour, or else the depth.
inline Json Recorder::steps() {
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange): the type is set below
    WGPUQuerySetDescriptor qd = WGPU_QUERY_SET_DESCRIPTOR_INIT;
    qd.type = WGPUQueryType_Occlusion;
    qd.count = 1;
    const WGPUQuerySet queries = wgpuDeviceCreateQuerySet(device_, &qd);
    WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
    bd.size = 8;
    bd.usage = WGPUBufferUsage_QueryResolve | WGPUBufferUsage_CopySrc;
    const WGPUBuffer resolved = wgpuDeviceCreateBuffer(device_, &bd);
    bd.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead;
    const WGPUBuffer counted = wgpuDeviceCreateBuffer(device_, &bd);

    Json out = Json::array();
    for (size_t first = 0; first < frame_.size(); ++first) {
        if (frame_[first]["call"] != "beginRenderPass")
            continue;
        Replay replay{*this, frame_[first], false, nullptr, {}, {}, nullptr};
        const Json &begin = replay.begin, &z = begin["depthStencil"];
        const bool reversed = z.is_null() || z["clear"] == 0.0;
        std::string main = "depth";
        if (!begin["colors"].empty())
            main = begin["colors"][0]["resolve"].is_null() ? "color" : "resolved";
        const auto view = [&](const std::string &of) -> const Json & {
            return of == "color"      ? begin["colors"][0]["view"]
                   : of == "resolved" ? begin["colors"][0]["resolve"]
                                      : z["view"];
        };
        std::map<std::string, Json> right; // the frame's own pictures of this pass
        for (const Json &p : pictures_)
            if (p["pass"] == first)
                right[p["of"]] = p;
        std::array<float, 2> range{};
        if (main == "depth")
            range = right.at("depth")["depth"];

        std::vector<uint8_t> before;
        std::map<std::string, std::vector<float>> values; // of each kind of picture, as last read
        const auto step = [&](const Json *draw, size_t call) {
            std::set<std::string> kinds{main};
            if (!z.is_null())
                kinds.insert("depth");
            if (!z.is_null() && z["stencilLoad"] != "Undefined")
                kinds.insert("stencil");
            for (const auto &[of, p] : right)
                kinds.insert(of);
            const WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(device_, nullptr);
            replay.encode(enc, draw, queries);
            if (draw) {
                wgpuCommandEncoderResolveQuerySet(enc, queries, 0, 1, resolved, 0);
                wgpuCommandEncoderCopyBufferToBuffer(enc, resolved, 0, counted, 0, 8);
            }
            std::vector<Picture> taken;
            taken.reserve(kinds.size());
            for (const std::string &of : kinds)
                taken.push_back(picture(enc, first, of, view(of), reversed));
            const WGPUCommandBuffer commands = wgpuCommandEncoderFinish(enc, nullptr);
            wgpuQueueSubmit(wgpuDeviceGetQueue(device_), 1, &commands);
            wgpuCommandBufferRelease(commands);
            wgpuCommandEncoderRelease(enc);

            Json s{{"pass", first}, {"draw", nullptr}, {"of", main}};
            if (draw) {
                uint64_t samples;
                std::memcpy(&samples, mapped(counted, 8), 8);
                wgpuBufferUnmap(counted);
                s["draw"] = call;
                s["passed"] = samples != 0;
            }
            for (const Picture &p : taken) {
                std::vector<float> now = read(p);
                if (p.of == "depth" || p.of == "stencil") {
                    std::vector<float> &old = values[p.of];
                    size_t changed = 0;
                    for (size_t i = 0; i < old.size(); ++i)
                        changed += old[i] != now[i];
                    s[p.of] = changed;
                }
                if (p.of == main) {
                    const uint32_t w = p.width / p.block(), h = p.height / p.block(), n = p.channels();
                    std::vector<uint8_t> bytes = shown(p, now, range[0], range[1]);
                    uint32_t x0 = w, y0 = h, x1 = 0, y1 = 0, changed = 0;
                    for (uint32_t i = 0; i < w * h; ++i)
                        if (before.empty() ||
                            !std::equal(&bytes[size_t(i) * n], &bytes[size_t(i) * n] + n, &before[size_t(i) * n])) {
                            ++changed;
                            x0 = std::min(x0, i % w), x1 = std::max(x1, i % w + 1);
                            y0 = std::min(y0, i / w), y1 = std::max(y1, i / w + 1);
                        }
                    std::vector<uint8_t> part;
                    for (uint32_t y = y0; y < y1; ++y)
                        part.insert(part.end(), bytes.begin() + ptrdiff_t(size_t(y) * w + x0) * n,
                                    bytes.begin() + ptrdiff_t(size_t(y) * w + x1) * n);
                    s.update({{"width", w}, {"height", h}, {"channels", n}, {"changed", changed}});
                    s["box"] = changed ? Json({x0, y0, x1 - x0, y1 - y0}) : Json();
                    s["hex"] = hex(part);
                    before = std::move(bytes);
                }
                if (p.of == "stencil" && draw && s["stencil"] != 0)
                    s["stencilHex"] = hex(shown(p, now, 0, 0));
                values[p.of] = std::move(now);
            }
            out.push_back(std::move(s));
        };

        step(nullptr, first);
        for (size_t i = first + 1; frame_[i]["call"] != "end"; ++i) {
            const Json &c = frame_[i];
            if (c["call"] == "writeBuffer")
                continue; // done already
            if (c["call"].get<std::string>().starts_with("draw"))
                step(&c, i);
            else
                replay.set(c);
        }
        for (const auto &[of, p] : right) {
            const std::vector<float> &v = values.at(of);
            if (p["exact"] != wgpu_calls::hash(v.data(), v.size() * sizeof(float)))
                throw std::runtime_error("drawn one by one, the pass " + begin["label"].get<std::string>() +
                                         " ends with another picture (" + of + ")");
        }
    }
    return out;
}

} // namespace wgpu_record
