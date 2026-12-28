// Headless native WebGPU device (wgpu-native) and an offscreen colour target with PNG-ready readback.
#pragma once

#ifndef __EMSCRIPTEN__

#include <cstdint>
#include <string>
#include <vector>

#include "gpu.h"

namespace adacpp::render {

struct AdapterInfo {
    std::string vendor, architecture, device, description, backend;
    WGPUAdapterType type = WGPUAdapterType_Unknown; // WGPUAdapterType_CPU: a software adapter
};

class NativeDevice {
public:
    // `backend`: "auto", "vulkan", "gl", "metal", "dx12". Falls back to whatever adapter is available.
    // `float_depth_stencil`: ask for depth32float-stencil8 where the adapter has it (section caps keep the
    // float depth); off, the device goes without, as a browser device that was not asked for it does.
    explicit NativeDevice(const std::string &backend = "auto", bool float_depth_stencil = true);
    ~NativeDevice();
    NativeDevice(const NativeDevice &) = delete;
    NativeDevice &operator=(const NativeDevice &) = delete;

    WGPUDevice device() const {
        return device_;
    }
    const AdapterInfo &info() const {
        return info_;
    }
    // Block until all submitted GPU work has finished.
    void wait_idle();
    // Run pending AllowProcessEvents callbacks (async readbacks such as Renderer::pick).
    void process_events();

private:
    WGPUInstance instance_ = nullptr;
    WGPUAdapter adapter_ = nullptr;
    WGPUDevice device_ = nullptr;
    AdapterInfo info_;
};

// The texels of `layer` of a texture (made with CopySrc), tightly packed, top row first.
std::vector<uint8_t> read_texels(NativeDevice &dev, WGPUTexture texture, uint32_t width, uint32_t height,
                                 uint32_t bytes_per_texel, uint32_t layer = 0);

class OffscreenTarget {
public:
    static constexpr WGPUTextureFormat kFormat = WGPUTextureFormat_RGBA8Unorm;
    OffscreenTarget(NativeDevice &dev, uint32_t width, uint32_t height);
    WGPUTextureView view() const {
        return view_.get();
    }
    uint32_t width() const {
        return width_;
    }
    uint32_t height() const {
        return height_;
    }
    // Tightly packed RGBA8 rows, top row first.
    std::vector<uint8_t> read_rgba();

private:
    NativeDevice &dev_;
    uint32_t width_, height_;
    TextureRef texture_;
    TextureViewRef view_;
};

} // namespace adacpp::render

#endif
