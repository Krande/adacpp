#include "ocean_gpu.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "ocean_shaders.h"

namespace adacpp::render::detail {

namespace {

BufferRef make_buffer(WGPUDevice device, size_t size, WGPUBufferUsage usage, const char *label) {
    WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
    d.label = sv(label);
    d.size = std::max<size_t>(16, (size + 15) & ~size_t(15));
    d.usage = usage;
    return BufferRef(wgpuDeviceCreateBuffer(device, &d));
}

ShaderModuleRef make_shader(WGPUDevice device, const std::string &code, const char *label) {
    WGPUShaderSourceWGSL src = WGPU_SHADER_SOURCE_WGSL_INIT;
    src.code = sv(code);
    WGPUShaderModuleDescriptor sd = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
    sd.nextInChain = &src.chain;
    sd.label = sv(label);
    return ShaderModuleRef(wgpuDeviceCreateShaderModule(device, &sd));
}

TextureRef make_texture(WGPUDevice device, uint32_t w, uint32_t h, uint32_t layers, WGPUTextureFormat format,
                        WGPUTextureUsage usage, const char *label, uint32_t levels = 1) {
    WGPUTextureDescriptor d = WGPU_TEXTURE_DESCRIPTOR_INIT;
    d.mipLevelCount = levels;
    d.label = sv(label);
    d.size = {w, h, layers};
    d.format = format;
    d.usage = usage;
    return TextureRef(wgpuDeviceCreateTexture(device, &d));
}

WGPUBindGroupEntry buffer_entry(uint32_t binding, WGPUBuffer b) {
    WGPUBindGroupEntry e = WGPU_BIND_GROUP_ENTRY_INIT;
    e.binding = binding;
    e.buffer = b;
    e.size = wgpuBufferGetSize(b);
    return e;
}
WGPUBindGroupEntry view_entry(uint32_t binding, WGPUTextureView v) {
    WGPUBindGroupEntry e = WGPU_BIND_GROUP_ENTRY_INIT;
    e.binding = binding;
    e.textureView = v;
    return e;
}
WGPUBindGroupEntry sampler_entry(uint32_t binding, WGPUSampler s) {
    WGPUBindGroupEntry e = WGPU_BIND_GROUP_ENTRY_INIT;
    e.binding = binding;
    e.sampler = s;
    return e;
}

BindGroupRef make_bind(WGPUDevice device, WGPUBindGroupLayout layout, const std::vector<WGPUBindGroupEntry> &e,
                       const char *label) {
    WGPUBindGroupDescriptor d = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    d.label = sv(label);
    d.layout = layout;
    d.entryCount = e.size();
    d.entries = e.data();
    return BindGroupRef(wgpuDeviceCreateBindGroup(device, &d));
}

void submit(WGPUQueue queue, WGPUCommandEncoder enc) {
    WGPUCommandBufferDescriptor cd = WGPU_COMMAND_BUFFER_DESCRIPTOR_INIT;
    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, &cd);
    wgpuQueueSubmit(queue, 1, &cmd);
    wgpuCommandBufferRelease(cmd);
    wgpuCommandEncoderRelease(enc);
}

void replace_all(std::string &s, const std::string &from, const std::string &to) {
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

// Substitutes the FFT resolution placeholders a WGSL string from ocean_shaders.h was written with.
std::string expand(const char *tmpl, uint32_t n, uint32_t cascades) {
    std::string s(tmpl);
    uint32_t log_n = 0;
    while ((1u << log_n) < n)
        ++log_n;
    replace_all(s, "{{N_HALF}}", std::to_string(n / 2));
    replace_all(s, "{{LOGN}}", std::to_string(log_n));
    replace_all(s, "{{N}}", std::to_string(n));
    replace_all(s, "{{CASCADES}}", std::to_string(cascades));
    return s;
}

// OceanQuality::Low: cheap enough for an integrated GPU. High: web-ocean's own 6 x 256^2.
struct Tier {
    uint32_t n = 128;
    uint32_t cascades = 3;
    uint32_t spokes = 256; // the drawn grid (see grid_mesh())
    uint32_t rings = 200;
};

Tier tier_for(OceanQuality q) {
    if (q == OceanQuality::High)
        return Tier{256, 6, 384, 320};
    return Tier{128, 3, 256, 200};
}

struct Mesh {
    BufferRef vbuf;
    BufferRef ibuf;
    uint32_t index_count = 0;
};

// A single polar grid around the point of the still water below the camera: a continuous, seamless stand-in
// for web-ocean's CDLOD quadtree (see ocean_shaders.h's top comment). A vertex is a direction and u = 0..1 along it;
// the shader puts it at H sinh(k u), H the camera's height over the water, which makes the cells the same size on the
// screen near and far. A few rings more go from there to the horizon, u = 1..2. The outermost ring comes first,
// so the surface is drawn back to front (it writes no depth). The FFT cascades repeat (see effects.h's
// OceanDesc::patch_size) well inside the grid.
constexpr uint32_t kHorizonRings = 8;
Mesh grid_mesh(WGPUDevice device, WGPUQueue queue, uint32_t spokes, uint32_t rings) {
    const uint32_t around = spokes + 1;
    std::vector<float> verts;
    const uint32_t all = rings + kHorizonRings;
    verts.reserve(size_t(around) * (all + 1) * 3);
    for (uint32_t j = 0; j <= all; ++j) {
        const float u = j <= rings ? float(j) / float(rings) : 1.0f + float(j - rings) / float(kHorizonRings);
        for (uint32_t i = 0; i < around; ++i) {
            const float a = 2.0f * 3.14159265f * float(i % spokes) / float(spokes);
            verts.insert(verts.end(), {std::cos(a), std::sin(a), u});
        }
    }
    std::vector<uint32_t> idx;
    idx.reserve(size_t(spokes) * all * 6);
    for (uint32_t j = all; j-- > 0;) {
        for (uint32_t i = 0; i < spokes; ++i) {
            const uint32_t a = j * around + i, b = a + 1, c = a + around, d = c + 1; // counter-clockwise from above
            idx.insert(idx.end(), {a, c, b, b, c, d});
        }
    }
    Mesh m;
    m.vbuf = make_buffer(device, verts.size() * 4, WGPUBufferUsage_Vertex | WGPUBufferUsage_CopyDst, "adacpp.ocean_vb");
    wgpuQueueWriteBuffer(queue, m.vbuf.get(), 0, verts.data(), verts.size() * 4);
    m.ibuf = make_buffer(device, idx.size() * 4, WGPUBufferUsage_Index | WGPUBufferUsage_CopyDst, "adacpp.ocean_ib");
    wgpuQueueWriteBuffer(queue, m.ibuf.get(), 0, idx.data(), idx.size() * 4);
    m.index_count = uint32_t(idx.size());
    return m;
}

constexpr uint32_t kFoamSize = 512;
constexpr uint32_t kFoamLevels = 8; // the last is 4 texels wide
constexpr uint32_t kFootMaskSize = 256;
constexpr uint32_t kWaterlineMaskSize = 512;
constexpr uint32_t kOceanBytes = 480;    // OceanU
constexpr uint32_t kCloudBytes = 128;    // CloudU
constexpr float kCloudArea = 24000.0f;   // metres across, the square of the sea the clouds shade
constexpr float kEarthRadius = 6.371e6f; // metres; EARTH in ocean_shaders.h
constexpr float kGridRadius = 3000.0f;   // metres, at least; independent of OceanDesc::patch_size (which only
                                         // sets the simulated tile's repeat distance, not how far it is drawn)

} // namespace

struct Ocean::Impl {
    WGPUDevice device;
    WGPUQueue queue;
    OceanDesc desc;
    bool have_desc = false;
    // AppearanceDesc's own sun, passed in fresh every simulate() call (cheap: write_ocean_uniform already
    // runs every frame the ocean is on) -- see ocean_gpu.h's own comment on why the ocean's sun and the
    // sky/model's must always agree.
    OceanSky sky;
    OceanQuality built_quality = OceanQuality::Low;
    bool sim_built = false;
    bool spectrum_dirty = true;
    std::vector<fx::OceanWave> waves;

    // Compute pipelines (rebuilt only when the tier's N changes, since N/CASCADES are baked into the WGSL).
    ShaderModuleRef init_sh, evolve_sh, rows_sh, cols_sh, foam_sh;
    ComputePipelineRef init_pl, evolve_pl, rows_pl, cols_pl, foam_pl;

    BufferRef sim_uniform;
    BufferRef h0_buf, specA_buf, specB_buf, rowA_buf, rowB_buf;
    BindGroupRef init_bind, evolve_bind, rows_bind, cols_bind;
    TextureRef disp_tex, deriv_tex, mom_tex;
    TextureViewRef disp_view, deriv_view, mom_view, disp_sampled, deriv_sampled, mom_sampled;

    TextureRef foam_tex;
    TextureViewRef foam_store_view, foam_sampled_view;
    BindGroupRef foam_bind;
    SamplerRef sim_sampler; // linear + repeat, for the surface shader's cascade / foam lookups

    Mesh mesh;

    BindGroupLayoutRef ocean_layout;
    PipelineLayoutRef pipeline_layout;
    RenderPipelineRef render_pipeline;
    WGPUTextureFormat built_color_format = WGPUTextureFormat_Undefined;
    WGPUTextureFormat built_depth_format = WGPUTextureFormat_Undefined;
    uint32_t built_samples = 0;
    uint32_t built_cascades = 0;

    BufferRef ocean_uniform;
    BindGroupRef ocean_bind;
    OceanView view;

    // The water behind the cutaway's face or around the camera, drawn after the surface with the same layout;
    // and the seabed, which goes with the opaque model and so has no group 3.
    RenderPipelineRef volume_pipeline;
    PipelineLayoutRef seabed_pipeline_layout;
    RenderPipelineRef seabed_pipeline;

    // A slice of the model and the mask made of it: the footprint on the seabed (encode_footprint()) and the
    // waterline (encode_waterline()).
    struct Slice {
        TextureRef depth_tex, mask_tex;
        TextureViewRef depth_view, mask_view;
        BufferRef uniform;
        ComputePipelineRef pipeline;
        BindGroupRef bind;
        uint32_t depth_size = 0, mask_size = 0;
        float min[2] = {0, 0};
        float size = 0.0f; // metres; 0: nothing there
        std::array<float, 4> place(float strength) const {
            if (!(size > 0.0f))
                return {0, 0, 0, 0};
            return {min[0], min[1], 1.0f / size, strength};
        }
    } foot, line;
    // The slice at the water's level with its hollows filled (kOceanSolidWGSL).
    static constexpr uint32_t kSolidSize = 256;
    TextureRef solid_tex;
    TextureViewRef solid_view;
    ComputePipelineRef solid_pl;
    BindGroupRef solid_bind;
    static constexpr size_t kFootUniforms = 48, kLineUniforms = 112; // their places in OceanU, in floats
    TextureRef shadow_tex; // the sun's view of the model (Ocean::shadow_target)
    TextureViewRef shadow_view;
    SamplerRef shadow_sampler;

    // The sea state as one number and one direction: the wind's own waves and the swell, by their energy.
    float wind_hs() const {
        return 0.022f * desc.wind_speed * desc.wind_speed;
    }
    float wave_height() const {
        return std::hypot(wind_hs(), desc.swell_hs);
    }
    std::array<float, 2> wave_direction() const {
        const float a = wind_hs() * wind_hs(), b = desc.swell_hs * desc.swell_hs;
        const float x = a * std::cos(desc.wind_direction) + b * std::cos(desc.swell_direction);
        const float y = a * std::sin(desc.wind_direction) + b * std::sin(desc.swell_direction);
        const float l = std::hypot(x, y);
        return l > 1e-6f ? std::array<float, 2>{x / l, y / l} : std::array<float, 2>{1.0f, 0.0f};
    }
    float wash() const {
        return desc.structure_foam * (1.0f - std::exp(-wave_height() / 1.6f));
    }

    // The clouds (kOceanCloudWGSL): what the sky and the two images are drawn from, and those images.
    BufferRef cloud_uniform;
    ComputePipelineRef dome_pl, shade_pl;
    TextureRef dome_tex, shade_tex;
    TextureViewRef dome_view, shade_view;
    BindGroupRef dome_bind, shade_bind;
    uint32_t cloud_size = 256;        // texels across, both of them
    std::array<float, 2> cloud_min{}; // of kCloudArea, world xy
    bool clouds() const {
        return sky.cloud_cover > 0.0f || sky.cloud_cover_high > 0.0f;
    }

    // The scene the water reflects and looks through (group 3, the ocean's own -- see ocean_gpu.h's
    // OceanReflection / OceanScene and the draw() doc comment). For the reflection `scene_bind` holds the
    // real colour and depth once Renderer::Impl has them, or 1x1 stand-ins (built once) while it is off or not
    // ready, so the pipeline always has something valid there; the shader takes a 1x1 depth for "off" and
    // falls back to the sky/IBL term. Rebuilt only when a bound view changes (resize, or the
    // reflection switching on/off).
    BindGroupLayoutRef scene_layout;
    SamplerRef clamp_sampler; // clamp-to-edge: no wrap bleed at the targets' screen edges
    TextureRef reflect_dummy_tex, reflect_dummy_depth_tex;
    TextureViewRef reflect_dummy_view, reflect_dummy_depth_view;
    BindGroupRef scene_bind;
    WGPUTextureView reflect_bound_view = nullptr;
    uint64_t scene_bound_generation = 0;

    // The sky background (perspective only; see draw_sky's comment).
    BindGroupLayoutRef sky_layout;
    PipelineLayoutRef sky_pipeline_layout;
    RenderPipelineRef sky_pipeline;
    WGPUTextureFormat sky_built_color_format = WGPUTextureFormat_Undefined;
    WGPUTextureFormat sky_built_depth_format = WGPUTextureFormat_Undefined;
    uint32_t sky_built_samples = 0;
    BufferRef sky_uniform;
    BindGroupRef sky_bind;

    WGPUBindGroupLayout frame_layout; // borrowed: owned by the renderer (Renderer::Impl::cache)
    WGPUBindGroupLayout env_layout;   // borrowed: detail::Environment (the renderer's own group 2)

    Impl(WGPUDevice d, WGPUQueue q, WGPUBindGroupLayout fl, WGPUBindGroupLayout el)
        : device(d), queue(q), frame_layout(fl), env_layout(el) {}

    // What every quality tier shares. Made when the ocean is first switched on: a renderer that never has one pays
    // nothing for it, neither the compute pipelines to compile nor the textures (some 20 MB).
    bool built = false;
    void build() {
        if (built)
            return;
        built = true;
        WGPUSamplerDescriptor sd = WGPU_SAMPLER_DESCRIPTOR_INIT;
        sd.label = sv("adacpp.ocean_sampler");
        sd.addressModeU = WGPUAddressMode_Repeat;
        sd.addressModeV = WGPUAddressMode_Repeat;
        sd.addressModeW = WGPUAddressMode_Repeat;
        sd.magFilter = WGPUFilterMode_Linear;
        sd.minFilter = WGPUFilterMode_Linear;
        sd.mipmapFilter = WGPUMipmapFilterMode_Linear;
        sim_sampler.reset(wgpuDeviceCreateSampler(device, &sd));
        build_foam();
        build_slice(foot, kFootprintSize, kFootMaskSize, kOceanFootprintWGSL,
                    {"adacpp.ocean_foot_slice", "adacpp.ocean_foot", "adacpp.ocean_foot_u", "adacpp.ocean_foot_shader",
                     "adacpp.ocean_foot_pipeline", "adacpp.ocean_foot_bind"});
        build_slice(line, kWaterlineSize, kWaterlineMaskSize, kOceanWaterlineWGSL,
                    {"adacpp.ocean_line_slice", "adacpp.ocean_line", "adacpp.ocean_line_u", "adacpp.ocean_line_shader",
                     "adacpp.ocean_line_pipeline", "adacpp.ocean_line_bind"});
        build_clouds();
        build_wet();
        build_spray();
        build_scene_layout(); // before build_ocean_layout(): the ocean pipeline's layout references it
        build_ocean_layout();
        build_sky_layout();
    }

    void build_scene_layout() {
        WGPUSamplerDescriptor sd = WGPU_SAMPLER_DESCRIPTOR_INIT;
        sd.label = sv("adacpp.ocean_scene_sampler");
        sd.addressModeU = WGPUAddressMode_ClampToEdge;
        sd.addressModeV = WGPUAddressMode_ClampToEdge;
        sd.magFilter = WGPUFilterMode_Linear;
        sd.minFilter = WGPUFilterMode_Linear;
        clamp_sampler.reset(wgpuDeviceCreateSampler(device, &sd));

        reflect_dummy_tex =
            make_texture(device, 1, 1, 1, WGPUTextureFormat_RGBA8Unorm,
                         WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst, "adacpp.ocean_reflect_dummy");
        reflect_dummy_view.reset(wgpuTextureCreateView(reflect_dummy_tex.get(), nullptr));
        const uint8_t zero[4] = {0, 0, 0, 0}; // alpha 0: the shader's silhouette test falls back to sky/IBL
        WGPUTexelCopyTextureInfo dst = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
        dst.texture = reflect_dummy_tex.get();
        WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
        layout.bytesPerRow = 4;
        layout.rowsPerImage = 1;
        WGPUExtent3D size = {1, 1, 1};
        wgpuQueueWriteTexture(queue, &dst, zero, sizeof(zero), &layout, &size);

        WGPUTextureDescriptor dd = WGPU_TEXTURE_DESCRIPTOR_INIT; // never written: all 0, nothing there
        dd.label = sv("adacpp.ocean_reflect_dummy_depth");
        dd.size = {1, 1, 1};
        dd.format = WGPUTextureFormat_Depth32Float;
        dd.sampleCount = 4;
        dd.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding;
        reflect_dummy_depth_tex.reset(wgpuDeviceCreateTexture(device, &dd));
        reflect_dummy_depth_view.reset(wgpuTextureCreateView(reflect_dummy_depth_tex.get(), nullptr));

        WGPUBindGroupLayoutEntry e[5] = {};
        for (auto &x : e)
            x = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
        e[0].binding = 0;
        e[0].visibility = WGPUShaderStage_Fragment;
        e[0].texture.sampleType = WGPUTextureSampleType_Depth;
        e[0].texture.viewDimension = WGPUTextureViewDimension_2D;
        e[0].texture.multisampled = true;
        e[1].binding = 1;
        e[1].visibility = WGPUShaderStage_Fragment;
        e[1].texture.sampleType = WGPUTextureSampleType_Float;
        e[1].texture.viewDimension = WGPUTextureViewDimension_2D;
        e[2].binding = 2;
        e[2].visibility = WGPUShaderStage_Fragment;
        e[2].sampler.type = WGPUSamplerBindingType_Filtering;
        e[3].binding = 3;
        e[3].visibility = WGPUShaderStage_Fragment;
        e[3].texture.sampleType = WGPUTextureSampleType_Float;
        e[3].texture.viewDimension = WGPUTextureViewDimension_2D;
        e[4].binding = 4;
        e[4].visibility = WGPUShaderStage_Fragment;
        e[4].texture.sampleType = WGPUTextureSampleType_Depth;
        e[4].texture.viewDimension = WGPUTextureViewDimension_2D;
        e[4].texture.multisampled = true;
        WGPUBindGroupLayoutDescriptor ld = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
        ld.label = sv("adacpp.ocean_scene_layout");
        ld.entryCount = 5;
        ld.entries = e;
        scene_layout.reset(wgpuDeviceCreateBindGroupLayout(device, &ld));
    }

    void write_scene(const OceanScene &scene, const OceanReflection &reflection) {
        const bool reflect = desc.reflections && reflection.color != nullptr && reflection.depth != nullptr;
        WGPUTextureView view = reflect ? reflection.color : reflect_dummy_view.get();
        if (scene_bind && view == reflect_bound_view && scene.generation == scene_bound_generation)
            return;
        scene_bind =
            make_bind(device, scene_layout.get(),
                      {view_entry(0, reflect ? reflection.depth : reflect_dummy_depth_view.get()), view_entry(1, view),
                       sampler_entry(2, clamp_sampler.get()), view_entry(3, scene.color), view_entry(4, scene.depth)},
                      "adacpp.ocean_scene_bind");
        reflect_bound_view = view;
        scene_bound_generation = scene.generation;
    }

    void build_foam() {
        foam_sh = make_shader(device, std::string(kOceanNoiseWGSL) + kOceanFoamTexWGSL, "adacpp.ocean_foam_shader");

        foam_tex = make_texture(device, kFoamSize, kFoamSize, 1, WGPUTextureFormat_RGBA8Unorm,
                                WGPUTextureUsage_StorageBinding | WGPUTextureUsage_TextureBinding,
                                "adacpp.ocean_foam_tex", kFoamLevels);
        auto level = [&](uint32_t i) {
            WGPUTextureViewDescriptor vd = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
            vd.baseMipLevel = i;
            vd.mipLevelCount = 1;
            return TextureViewRef(wgpuTextureCreateView(foam_tex.get(), &vd));
        };
        foam_store_view = level(0);
        foam_sampled_view.reset(wgpuTextureCreateView(foam_tex.get(), nullptr));

        WGPUBindGroupLayoutEntry e = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
        e.binding = 0;
        e.visibility = WGPUShaderStage_Compute;
        e.storageTexture.access = WGPUStorageTextureAccess_WriteOnly;
        e.storageTexture.format = WGPUTextureFormat_RGBA8Unorm;
        e.storageTexture.viewDimension = WGPUTextureViewDimension_2D;
        WGPUBindGroupLayoutDescriptor ld = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
        ld.label = sv("adacpp.ocean_foam_layout");
        ld.entryCount = 1;
        ld.entries = &e;
        BindGroupLayoutRef foam_layout(wgpuDeviceCreateBindGroupLayout(device, &ld));
        foam_bind = make_bind(device, foam_layout.get(), {view_entry(0, foam_store_view.get())}, "adacpp.ocean_foam");

        WGPUPipelineLayoutDescriptor pld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
        WGPUBindGroupLayout layouts[1] = {foam_layout.get()};
        pld.bindGroupLayoutCount = 1;
        pld.bindGroupLayouts = layouts;
        PipelineLayoutRef foam_pipeline_layout(wgpuDeviceCreatePipelineLayout(device, &pld));
        WGPUComputePipelineDescriptor pd = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
        pd.label = sv("adacpp.ocean_foam_pipeline");
        pd.layout = foam_pipeline_layout.get();
        pd.compute.module = foam_sh.get();
        pd.compute.entryPoint = sv("main");
        foam_pl.reset(wgpuDeviceCreateComputePipeline(device, &pd));

        WGPUCommandEncoderDescriptor ed = WGPU_COMMAND_ENCODER_DESCRIPTOR_INIT;
        WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(device, &ed);
        WGPUComputePassDescriptor cd = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
        WGPUComputePassEncoder cp = wgpuCommandEncoderBeginComputePass(enc, &cd);
        wgpuComputePassEncoderSetPipeline(cp, foam_pl.get());
        wgpuComputePassEncoderSetBindGroup(cp, 0, foam_bind.get(), 0, nullptr);
        wgpuComputePassEncoderDispatchWorkgroups(cp, kFoamSize / 8, kFoamSize / 8, 1);
        wgpuComputePassEncoderEnd(cp);
        wgpuComputePassEncoderRelease(cp);

        const ShaderModuleRef mip_sh = make_shader(device, kOceanFoamMipWGSL, "adacpp.ocean_foam_mip_shader");
        pd.label = sv("adacpp.ocean_foam_mip_pipeline");
        pd.layout = nullptr;
        pd.compute.module = mip_sh.get();
        const ComputePipelineRef mip_pl(wgpuDeviceCreateComputePipeline(device, &pd));
        const BindGroupLayoutRef mip_layout(wgpuComputePipelineGetBindGroupLayout(mip_pl.get(), 0));
        for (uint32_t i = 1; i < kFoamLevels; ++i) {
            const TextureViewRef larger = level(i - 1), half = level(i);
            const BindGroupRef bind =
                make_bind(device, mip_layout.get(), {view_entry(0, larger.get()), view_entry(1, half.get())},
                          "adacpp.ocean_foam_mip");
            const uint32_t groups = std::max((kFoamSize >> i) / 8, 1u);
            encode_compute(enc, mip_pl.get(), bind.get(), groups, groups, "adacpp.ocean_foam_mip");
        }
        submit(queue, enc);
    }

    struct SliceLabels {
        const char *depth, *mask, *uniform, *shader, *pipeline, *bind;
    };
    void build_slice(Slice &s, uint32_t depth_size, uint32_t mask_size, const char *code, const SliceLabels &labels) {
        s.depth_size = depth_size;
        s.mask_size = mask_size;
        s.depth_tex = make_texture(device, depth_size, depth_size, 1, WGPUTextureFormat_Depth32Float,
                                   WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding, labels.depth);
        s.depth_view.reset(wgpuTextureCreateView(s.depth_tex.get(), nullptr));
        s.mask_tex = make_texture(device, mask_size, mask_size, 1, WGPUTextureFormat_RGBA16Float,
                                  WGPUTextureUsage_StorageBinding | WGPUTextureUsage_TextureBinding, labels.mask);
        s.mask_view.reset(wgpuTextureCreateView(s.mask_tex.get(), nullptr));
        s.uniform = make_buffer(device, 16, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst, labels.uniform);

        auto pipeline = [&](const std::string &text, const char *shader_label, const char *label) {
            ShaderModuleRef shader = make_shader(device, kOceanSliceWGSL + text, shader_label);
            WGPUComputePipelineDescriptor pd = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
            pd.label = sv(label);
            pd.layout = nullptr;
            pd.compute.module = shader.get();
            pd.compute.entryPoint = sv("main");
            return ComputePipelineRef(wgpuDeviceCreateComputePipeline(device, &pd));
        };
        std::vector<WGPUBindGroupEntry> entries = {view_entry(0, s.depth_view.get()), view_entry(1, s.mask_view.get()),
                                                   buffer_entry(2, s.uniform.get())};
        std::string text = code;
        if (&s == &line) {
            solid_tex =
                make_texture(device, kSolidSize, kSolidSize, 1, WGPUTextureFormat_RGBA16Float,
                             WGPUTextureUsage_StorageBinding | WGPUTextureUsage_TextureBinding, "adacpp.ocean_solid");
            solid_view.reset(wgpuTextureCreateView(solid_tex.get(), nullptr));
            solid_pl = pipeline(kOceanSolidWGSL, "adacpp.ocean_solid_shader", "adacpp.ocean_solid_pipeline");
            BindGroupLayoutRef layout(wgpuComputePipelineGetBindGroupLayout(solid_pl.get(), 0));
            solid_bind =
                make_bind(device, layout.get(), {view_entry(0, s.depth_view.get()), view_entry(1, solid_view.get())},
                          "adacpp.ocean_solid");
            entries.push_back(view_entry(4, solid_view.get()));
            text = kOceanFilledWGSL + text;
        }
        s.pipeline = pipeline(text, labels.shader, labels.pipeline);
        BindGroupLayoutRef layout(wgpuComputePipelineGetBindGroupLayout(s.pipeline.get(), 0));
        s.bind = make_bind(device, layout.get(), entries, labels.bind);
    }

    void write_slice(WGPUBuffer uniform, float texel, float height) {
        const auto to = wave_direction();
        const float u[4] = {texel, to[0], to[1], height};
        wgpuQueueWriteBuffer(queue, uniform, 0, u, sizeof(u));
    }

    // `uniforms`: the slice's place in OceanU, which simulate() has already written for this frame.
    void encode_slice(WGPUCommandEncoder enc, Slice &s, size_t uniforms, float strength, float min_x, float min_y,
                      float size, const char *label) {
        s.min[0] = min_x;
        s.min[1] = min_y;
        s.size = size;
        const auto place = s.place(strength);
        wgpuQueueWriteBuffer(queue, ocean_uniform.get(), uniforms * 4, place.data(), sizeof(place));
        if (!(size > 0.0f))
            return;
        write_slice(s.uniform.get(), size / float(s.depth_size), wave_height());
        WGPUComputePassDescriptor cd = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
        cd.label = sv(label);
        WGPUComputePassEncoder cp = wgpuCommandEncoderBeginComputePass(enc, &cd);
        if (&s == &line) {
            wgpuComputePassEncoderSetPipeline(cp, solid_pl.get());
            wgpuComputePassEncoderSetBindGroup(cp, 0, solid_bind.get(), 0, nullptr);
            wgpuComputePassEncoderDispatchWorkgroups(cp, kSolidSize / 8, kSolidSize / 8, 1);
        }
        wgpuComputePassEncoderSetPipeline(cp, s.pipeline.get());
        wgpuComputePassEncoderSetBindGroup(cp, 0, s.bind.get(), 0, nullptr);
        wgpuComputePassEncoderDispatchWorkgroups(cp, s.mask_size / 8, s.mask_size / 8, 1);
        wgpuComputePassEncoderEnd(cp);
        wgpuComputePassEncoderRelease(cp);
    }

    void build_clouds() {
        cloud_uniform =
            make_buffer(device, kCloudBytes, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst, "adacpp.ocean_cloud_u");
        ShaderModuleRef shader = make_shader(
            device, std::string(kOceanNoiseWGSL) + kOceanCloudWGSL + kOceanCloudPassWGSL, "adacpp.ocean_cloud_shader");
        auto pipeline = [&](const char *entry) {
            WGPUComputePipelineDescriptor pd = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
            pd.label = sv("adacpp.ocean_cloud_pipeline");
            pd.layout = nullptr;
            pd.compute.module = shader.get();
            pd.compute.entryPoint = sv(entry);
            return ComputePipelineRef(wgpuDeviceCreateComputePipeline(device, &pd));
        };
        dome_pl = pipeline("dome");
        shade_pl = pipeline("shade");
    }

    // Their images, as fine as the quality tier (from build_sim()).
    void build_cloud_images() {
        const uint32_t size = cloud_size = desc.quality == OceanQuality::High ? 512 : 256;
        auto image = [&](TextureRef &tex, TextureViewRef &view, BindGroupRef &bind, WGPUComputePipeline pl,
                         const char *label) {
            tex = make_texture(device, size, size, 1, WGPUTextureFormat_RGBA16Float,
                               WGPUTextureUsage_StorageBinding | WGPUTextureUsage_TextureBinding, label);
            view.reset(wgpuTextureCreateView(tex.get(), nullptr));
            BindGroupLayoutRef layout(wgpuComputePipelineGetBindGroupLayout(pl, 0));
            bind = make_bind(device, layout.get(), {buffer_entry(0, cloud_uniform.get()), view_entry(1, view.get())},
                             label);
        };
        image(dome_tex, dome_view, dome_bind, dome_pl.get(), "adacpp.ocean_cloud_dome");
        image(shade_tex, shade_view, shade_bind, shade_pl.get(), "adacpp.ocean_cloud_shade");
    }

    // How wet the steel is (kOceanWetWGSL).
    static constexpr uint32_t kWetWaves = 96;
    static constexpr double kFilmStep = 0.5, kDampStep = 2.5; // seconds from one sample to the next
    struct WetWave {
        float kx, ky, amp, now, film, damp, film_turn[2], damp_turn[2], pad[2];
    };
    struct WetUniform {
        float info[4];
        float line[4];
        float boxes[Ocean::kWetParts][4];
        float drops[OceanWetPart::kSamples][4];
        float planes[Ocean::kWetParts][OceanWetPart::kSamples][4];
        WetWave waves[kWetWaves];
    };
    BufferRef wet_buf;
    ComputePipelineRef wet_pl;
    TextureRef wet_tex;
    TextureViewRef wet_view;
    BindGroupRef wet_bind;

    // The spray (kOceanSprayFindWGSL, kOceanSprayFlyWGSL): where the waves hit the model, and what flies of it.
    static constexpr uint32_t kSprayPoints = 256, kSprayBursts = 192, kSprayLooks = 34, kSprayWaves = 96;
    static constexpr double kSprayLook = 0.25;    // seconds
    static constexpr float kSprayMinWaves = 1.2f; // metres, significant: none in a sea that is lower
    struct SprayUniform {
        float past[4], place[4], sea[4], wind[4];
        float waves[kSprayWaves][8];
    };
    BufferRef spray_points, spray_uniform, spray_bursts, spray_args;
    TextureRef spray_noise;
    TextureViewRef spray_noise_view;
    BindGroupLayoutRef spray_layout;
    PipelineLayoutRef spray_pipeline_layout;
    BindGroupRef spray_bind;
    ComputePipelineRef spray_find_pl, spray_fly_pl;
    BufferRef spray_slices[Ocean::kCrests]; // as Slice::uniform, w: how high it is above the still water
    BindGroupRef spray_find_binds[Ocean::kCrests], spray_fly_bind;
    RenderPipelineRef spray_pipeline;
    float spray_min[2] = {0, 0}, spray_size = 0.0f; // the slice they are found in; 0: nothing there
    bool spraying = false;                          // there is spray in this frame

    void build_spray() {
        spray_points = make_buffer(device, 16 + kSprayPoints * 32, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst,
                                   "adacpp.ocean_spray_points");
        spray_uniform = make_buffer(device, sizeof(SprayUniform), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst,
                                    "adacpp.ocean_spray_u");
        spray_bursts = make_buffer(device, kSprayBursts * 64, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst,
                                   "adacpp.ocean_spray_bursts");
        spray_args =
            make_buffer(device, 16, WGPUBufferUsage_Storage | WGPUBufferUsage_Indirect | WGPUBufferUsage_CopyDst,
                        "adacpp.ocean_spray_args");
        auto pipeline = [&](std::string code, const char *label) {
            replace_all(code, "{{POINTS}}", std::to_string(kSprayPoints));
            replace_all(code, "{{BURSTS}}", std::to_string(kSprayBursts));
            replace_all(code, "{{LOOKS}}", std::to_string(kSprayLooks));
            replace_all(code, "{{WAVES}}", std::to_string(kSprayWaves));
            ShaderModuleRef shader = make_shader(device, code, label);
            WGPUComputePipelineDescriptor pd = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
            pd.label = sv(label);
            pd.layout = nullptr;
            pd.compute.module = shader.get();
            pd.compute.entryPoint = sv("main");
            return ComputePipelineRef(wgpuDeviceCreateComputePipeline(device, &pd));
        };
        spray_find_pl = pipeline(std::string(kOceanSliceWGSL) + kOceanFilledWGSL + kOceanSprayFindWGSL,
                                 "adacpp.ocean_spray_find_pipeline");
        spray_fly_pl = pipeline(std::string(kOceanNoiseWGSL) + kOceanSprayFlyWGSL, "adacpp.ocean_spray_fly_pipeline");
        BindGroupLayoutRef find(wgpuComputePipelineGetBindGroupLayout(spray_find_pl.get(), 0));
        for (uint32_t i = 0; i < Ocean::kCrests; ++i) {
            spray_slices[i] =
                make_buffer(device, 16, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst, "adacpp.ocean_crest_u");
            spray_find_binds[i] =
                make_bind(device, find.get(),
                          {view_entry(0, line.depth_view.get()), buffer_entry(2, spray_slices[i].get()),
                           buffer_entry(3, spray_points.get()), view_entry(4, solid_view.get())},
                          "adacpp.ocean_spray_find");
        }
        BindGroupLayoutRef fly(wgpuComputePipelineGetBindGroupLayout(spray_fly_pl.get(), 0));
        spray_fly_bind = make_bind(device, fly.get(),
                                   {buffer_entry(0, spray_uniform.get()), buffer_entry(1, spray_points.get()),
                                    buffer_entry(2, spray_bursts.get()), buffer_entry(3, spray_args.get())},
                                   "adacpp.ocean_spray_fly");

        WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
        td.label = sv("adacpp.ocean_spray_noise");
        td.dimension = WGPUTextureDimension_3D;
        td.size = {kOceanSprayNoiseSize, kOceanSprayNoiseSize, kOceanSprayNoiseSize};
        td.format = WGPUTextureFormat_RGBA8Unorm;
        td.usage = WGPUTextureUsage_StorageBinding | WGPUTextureUsage_TextureBinding;
        spray_noise.reset(wgpuDeviceCreateTexture(device, &td));
        spray_noise_view.reset(wgpuTextureCreateView(spray_noise.get(), nullptr));
        const ComputePipelineRef make =
            pipeline(std::string(kOceanNoiseWGSL) + kOceanSprayNoiseWGSL, "adacpp.ocean_spray_noise_pipeline");
        BindGroupLayoutRef made(wgpuComputePipelineGetBindGroupLayout(make.get(), 0));
        const BindGroupRef into =
            make_bind(device, made.get(), {view_entry(0, spray_noise_view.get())}, "adacpp.ocean_spray_noise");
        WGPUCommandEncoderDescriptor ed = WGPU_COMMAND_ENCODER_DESCRIPTOR_INIT;
        WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(device, &ed);
        constexpr uint32_t groups = kOceanSprayNoiseSize / 4;
        encode_compute(enc, make.get(), into.get(), groups, groups, "adacpp.ocean_spray_noise", groups);
        submit(queue, enc);
    }

    void encode_compute(WGPUCommandEncoder enc, WGPUComputePipeline pl, WGPUBindGroup bind, uint32_t gx, uint32_t gy,
                        const char *label, uint32_t gz = 1) {
        WGPUComputePassDescriptor cd = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
        cd.label = sv(label);
        WGPUComputePassEncoder cp = wgpuCommandEncoderBeginComputePass(enc, &cd);
        wgpuComputePassEncoderSetPipeline(cp, pl);
        wgpuComputePassEncoderSetBindGroup(cp, 0, bind, 0, nullptr);
        wgpuComputePassEncoderDispatchWorkgroups(cp, gx, gy, gz);
        wgpuComputePassEncoderEnd(cp);
        wgpuComputePassEncoderRelease(cp);
    }

    // How high above the still water the crests' slices are.
    float crest_height(uint32_t i) const {
        return (0.15f + 0.25f * float(i)) * wave_height();
    }

    // The points spray comes from in one of the crests' slices, once that is there. It has the waterline's textures:
    // the mask of that one is made by now.
    void find_spray(WGPUCommandEncoder enc, uint32_t slice, float min_x, float min_y, float size) {
        if (slice == 0) {
            spray_size = 0.0f;
            const uint32_t none[4] = {0, 0, 0, 0};
            wgpuQueueWriteBuffer(queue, spray_points.get(), 0, none, sizeof(none));
        }
        if (!(size > 0.0f))
            return;
        spray_min[0] = min_x; // all of them cover the same square
        spray_min[1] = min_y;
        spray_size = size;
        write_slice(spray_slices[slice].get(), size / float(line.depth_size), crest_height(slice));
        encode_compute(enc, solid_pl.get(), solid_bind.get(), kSolidSize / 8, kSolidSize / 8, "adacpp.ocean_crest");
        encode_compute(enc, spray_find_pl.get(), spray_find_binds[slice].get(), 8, 8, "adacpp.ocean_spray_find");
    }

    void fly_spray(WGPUCommandEncoder enc, double time) {
        spraying = desc.structure_foam > 0.0f && spray_size > 0.0f && wave_height() > kSprayMinWaves;
        if (!spraying)
            return;
        SprayUniform u{};
        const double looks = time / kSprayLook, number = std::floor(looks);
        const size_t count = std::min<size_t>(waves.size(), kSprayWaves);
        u.past[0] = float(kSprayLook);
        u.past[1] = float((looks - number) * kSprayLook);
        u.past[2] = float(number - 65536.0 * std::floor(number / 65536.0));
        u.past[3] = float(count);
        u.place[0] = spray_min[0];
        u.place[1] = spray_min[1];
        u.place[2] = desc.level_z;
        u.place[3] = std::min(desc.structure_foam, 1.0f);
        const auto to = wave_direction();
        u.sea[0] = to[0];
        u.sea[1] = to[1];
        u.sea[2] = wave_height();
        u.sea[3] = crest_height(1) - crest_height(0);
        u.wind[0] = desc.wind_speed * std::cos(desc.wind_direction);
        u.wind[1] = desc.wind_speed * std::sin(desc.wind_direction);
        for (size_t i = 0; i < count; ++i) {
            const fx::OceanWave &w = waves[i];
            const float v[5] = {w.kx, w.ky, w.amp,
                                float(std::remainder(w.phase - w.omega * time, 2.0 * 3.14159265358979)), w.omega};
            std::copy(v, v + 5, u.waves[i]);
        }
        wgpuQueueWriteBuffer(queue, spray_uniform.get(), 0, &u, sizeof(u));
        const uint32_t args[4] = {6, 0, 0, 0};
        wgpuQueueWriteBuffer(queue, spray_args.get(), 0, args, sizeof(args));
        const std::array<float, size_t(kSprayBursts) * 16> gone{};
        wgpuQueueWriteBuffer(queue, spray_bursts.get(), 0, gone.data(), sizeof(gone));
        encode_compute(enc, spray_fly_pl.get(), spray_fly_bind.get(), kSprayPoints / 8, 1, "adacpp.ocean_spray_fly");
    }

    void build_wet() {
        wet_buf = make_buffer(device, sizeof(WetUniform), WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst,
                              "adacpp.ocean_wet_u");
        wet_tex =
            make_texture(device, Ocean::kWetSize, Ocean::kWetSize, Ocean::kWetParts, WGPUTextureFormat_RGBA16Float,
                         WGPUTextureUsage_StorageBinding | WGPUTextureUsage_TextureBinding, "adacpp.ocean_wet");
        wet_view.reset(wgpuTextureCreateView(wet_tex.get(), nullptr));
        std::string code = kOceanWetWGSL;
        replace_all(code, "{{WAVES}}", std::to_string(kWetWaves));
        replace_all(code, "{{FILM}}", std::to_string(OceanWetPart::kFilm));
        replace_all(code, "{{SAMPLES}}", std::to_string(OceanWetPart::kSamples));
        ShaderModuleRef shader = make_shader(device, code, "adacpp.ocean_wet_shader");
        WGPUComputePipelineDescriptor pd = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
        pd.label = sv("adacpp.ocean_wet_pipeline");
        pd.layout = nullptr;
        pd.compute.module = shader.get();
        pd.compute.entryPoint = sv("wet");
        wet_pl.reset(wgpuDeviceCreateComputePipeline(device, &pd));
        BindGroupLayoutRef layout(wgpuComputePipelineGetBindGroupLayout(wet_pl.get(), 0));
        wet_bind = make_bind(
            device, layout.get(),
            {buffer_entry(0, wet_buf.get()), view_entry(1, wet_view.get()), view_entry(2, line.mask_view.get())},
            "adacpp.ocean_wet");
    }

    void write_wet(double time, const std::array<OceanWetPart, Ocean::kWetParts> &parts) {
        WetUniform u{};
        const auto times = Ocean::wet_times(time);
        const size_t count = std::min<size_t>(waves.size(), kWetWaves);
        double energy = 0.0;
        for (size_t i = 0; i < count; ++i) {
            const fx::OceanWave &w = waves[i];
            const auto phase = [&](double t) {
                return float(std::remainder(w.phase - w.omega * t, 2.0 * 3.14159265358979));
            };
            const float film = float(w.omega * kFilmStep), damp = float(w.omega * kDampStep);
            u.waves[i] = {w.kx,
                          w.ky,
                          w.amp,
                          phase(time),
                          phase(times[1]),
                          phase(times[OceanWetPart::kFilm]),
                          {std::cos(film), std::sin(film)},
                          {std::cos(damp), std::sin(damp)},
                          {}};
            energy += 0.5 * double(w.amp) * w.amp;
        }
        u.info[0] = float(count);
        u.info[1] = float(0.3 * std::sqrt(energy)); // of the significant wave height, some 8 %
        u.info[2] = wave_height();
        const auto on_water = line.place(std::min(wash(), 1.0f));
        std::copy(on_water.begin(), on_water.end(), u.line);
        for (uint32_t s = 0; s < OceanWetPart::kSamples; ++s) {
            const float age = float(time - times[s]);
            u.drops[s][0] = 0.2f * age + 0.05f * age * age;
            u.drops[s][1] = 0.012f * age + 0.0006f * age * age;
            for (uint32_t p = 0; p < Ocean::kWetParts; ++p)
                std::copy(parts[p].planes[s].begin(), parts[p].planes[s].end(), u.planes[p][s]);
        }
        for (uint32_t p = 0; p < Ocean::kWetParts; ++p)
            std::copy(parts[p].box.begin(), parts[p].box.end(), u.boxes[p]);
        wgpuQueueWriteBuffer(queue, wet_buf.get(), 0, &u, sizeof(u));
    }

    void write_cloud_uniform(double time) {
        const float size = float(cloud_size);
        const float texel = kCloudArea / size;
        // The square follows the camera in whole texels, so the shadows' edges do not crawl.
        for (int k = 0; k < 2; ++k) {
            const float middle = view.ortho ? view.middle[k] : view.eye[k];
            cloud_min[k] = std::floor((middle - 0.5f * kCloudArea) / texel) * texel;
        }
        float f[kCloudBytes / 4] = {};
        // The noise fills half the sky well before the middle of its own scale, seen from below at a slant.
        f[0] = sky.cloud_cover > 0.0f ? 0.1f + 0.75f * sky.cloud_cover : 0.0f;
        f[1] = sky.cloud_cover_high;
        f[2] = 2.4f;
        f[3] = 0.8f;
        const auto sun = fx::ocean_sun_direction(sky.sun_elevation, sky.sun_azimuth);
        std::copy(sun.begin(), sun.end(), f + 4);
        f[7] = 0.3f; // the haze ocean_sky_environment() draws the sky with
        const fx::CloudLight light = fx::cloud_light(sky.sun_elevation, sky.sun_color, sky.overcast);
        std::copy(light.sun.begin(), light.sun.end(), f + 8);
        const double t = std::fmod(time, 21600.0); // the noise they are made of has no room for days
        f[11] = float(t);
        std::copy(light.horizon.begin(), light.horizon.end(), f + 12);
        f[15] = 3.0f / size;
        std::copy(light.zenith.begin(), light.zenith.end(), f + 16);
        const double speed = std::max(1.4 * desc.wind_speed, 4.0) * 0.001; // km/s: more wind up there
        const double way[2] = {std::cos(desc.wind_direction) * speed * t, std::sin(desc.wind_direction) * speed * t};
        for (int k = 0; k < 2; ++k) {
            f[20 + k] = float(way[k]);
            f[22 + k] = float(way[k] * 1.6);
            f[24 + k] = view.eye[k] * 0.001f;
            f[28 + k] = cloud_min[k] * 0.001f;
        }
        f[26] = std::max(view.eye[2] - desc.level_z, 0.0f) * 0.001f;
        f[30] = kCloudArea * 0.001f;
        wgpuQueueWriteBuffer(queue, cloud_uniform.get(), 0, f, sizeof(f));
    }

    void build_shadow() {
        shadow_tex =
            make_texture(device, Ocean::kShadowSize, Ocean::kShadowSize, 1, WGPUTextureFormat_Depth32Float,
                         WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding, "adacpp.ocean_shadow");
        shadow_view.reset(wgpuTextureCreateView(shadow_tex.get(), nullptr));
        WGPUSamplerDescriptor sd = WGPU_SAMPLER_DESCRIPTOR_INIT;
        sd.label = sv("adacpp.ocean_shadow_sampler");
        sd.addressModeU = WGPUAddressMode_ClampToEdge;
        sd.addressModeV = WGPUAddressMode_ClampToEdge;
        sd.magFilter = WGPUFilterMode_Linear;
        sd.minFilter = WGPUFilterMode_Linear;
        sd.compare = WGPUCompareFunction_LessEqual;
        shadow_sampler.reset(wgpuDeviceCreateSampler(device, &sd));
    }

    void build_ocean_layout() {
        WGPUBindGroupLayoutEntry e[12] = {};
        for (auto &x : e)
            x = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
        e[0].binding = 0;
        e[0].visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
        e[0].buffer.type = WGPUBufferBindingType_Uniform;
        for (uint32_t i = 1; i <= 3; ++i) {
            e[i].binding = i;
            e[i].visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
            e[i].texture.sampleType = WGPUTextureSampleType_Float;
            e[i].texture.viewDimension = WGPUTextureViewDimension_2DArray;
        }
        e[4].binding = 4;
        e[4].visibility = WGPUShaderStage_Fragment;
        e[4].texture.sampleType = WGPUTextureSampleType_Float;
        e[4].texture.viewDimension = WGPUTextureViewDimension_2D;
        e[5].binding = 5;
        e[5].visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
        e[5].sampler.type = WGPUSamplerBindingType_Filtering;
        e[6].binding = 6;
        e[6].visibility = WGPUShaderStage_Fragment;
        e[6].texture.sampleType = WGPUTextureSampleType_Float;
        e[6].texture.viewDimension = WGPUTextureViewDimension_2D;
        e[7].binding = 7;
        e[7].visibility = WGPUShaderStage_Fragment;
        e[7].texture.sampleType = WGPUTextureSampleType_Depth;
        e[7].texture.viewDimension = WGPUTextureViewDimension_2D;
        e[8].binding = 8;
        e[8].visibility = WGPUShaderStage_Fragment;
        e[8].sampler.type = WGPUSamplerBindingType_Comparison;
        for (uint32_t i = 9; i <= 11; ++i) {
            e[i].binding = i;
            e[i].visibility = WGPUShaderStage_Fragment;
            e[i].texture.sampleType = WGPUTextureSampleType_Float;
            e[i].texture.viewDimension = WGPUTextureViewDimension_2D;
        }
        e[11].visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
        WGPUBindGroupLayoutDescriptor ld = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
        ld.label = sv("adacpp.ocean_layout");
        ld.entryCount = 12;
        ld.entries = e;
        ocean_layout.reset(wgpuDeviceCreateBindGroupLayout(device, &ld));

        // The spray's own: what it needs of the above under the same numbers, its bursts and its noise. (All of the
        // above and one more texture would be over the 16 a shader may have.)
        std::vector<WGPUBindGroupLayoutEntry> own = {e[0], e[1], e[5], e[7], e[8], e[10], e[11]};
        own.resize(9, WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT);
        own[7].binding = 12;
        own[7].visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
        own[7].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
        own[8].binding = 13;
        own[8].visibility = WGPUShaderStage_Fragment;
        own[8].texture.sampleType = WGPUTextureSampleType_Float;
        own[8].texture.viewDimension = WGPUTextureViewDimension_3D;
        ld.label = sv("adacpp.ocean_spray_layout");
        ld.entryCount = own.size();
        ld.entries = own.data();
        spray_layout.reset(wgpuDeviceCreateBindGroupLayout(device, &ld));

        WGPUPipelineLayoutDescriptor pld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
        // group 1 = the ocean's own data, group 2 = environment (the SAME slot number the main pipeline
        // uses for it, and the SAME bind group object -- see ocean_gpu.h's constructor comment for why),
        // group 3 = the drawn scene (ocean_gpu.h's OceanReflection / OceanScene) -- the ocean's own.
        WGPUBindGroupLayout layouts[4] = {frame_layout, ocean_layout.get(), env_layout, scene_layout.get()};
        pld.bindGroupLayoutCount = 4;
        pld.bindGroupLayouts = layouts;
        pld.label = sv("adacpp.ocean_pipeline_layout");
        pipeline_layout.reset(wgpuDeviceCreatePipelineLayout(device, &pld));
        layouts[1] = spray_layout.get();
        pld.label = sv("adacpp.ocean_spray_pipeline_layout");
        spray_pipeline_layout.reset(wgpuDeviceCreatePipelineLayout(device, &pld));
        layouts[1] = ocean_layout.get();
        pld.bindGroupLayoutCount = 3;
        pld.label = sv("adacpp.ocean_seabed_pipeline_layout");
        seabed_pipeline_layout.reset(wgpuDeviceCreatePipelineLayout(device, &pld));

        ocean_uniform =
            make_buffer(device, kOceanBytes, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst, "adacpp.ocean_u");
    }

    void build_sky_layout() {
        WGPUBindGroupLayoutEntry e[2] = {};
        for (uint32_t i = 0; i < 2; ++i) {
            e[i] = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
            e[i].binding = i;
            e[i].visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
            e[i].buffer.type = WGPUBufferBindingType_Uniform;
        }
        WGPUBindGroupLayoutDescriptor ld = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
        ld.label = sv("adacpp.ocean_sky_layout");
        ld.entryCount = 2;
        ld.entries = e;
        sky_layout.reset(wgpuDeviceCreateBindGroupLayout(device, &ld));

        WGPUPipelineLayoutDescriptor pld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
        WGPUBindGroupLayout layouts[3] = {frame_layout, sky_layout.get(), env_layout};
        pld.bindGroupLayoutCount = 3;
        pld.bindGroupLayouts = layouts;
        pld.label = sv("adacpp.ocean_sky_pipeline_layout");
        sky_pipeline_layout.reset(wgpuDeviceCreatePipelineLayout(device, &pld));

        sky_uniform = make_buffer(device, 48, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst, "adacpp.ocean_sky_u");
        sky_bind = make_bind(device, sky_layout.get(),
                             {buffer_entry(0, sky_uniform.get()), buffer_entry(1, cloud_uniform.get())},
                             "adacpp.ocean_sky_bind");
    }

    void ensure_sky_pipeline(WGPUTextureFormat color_format, WGPUTextureFormat depth_format, uint32_t samples) {
        if (sky_pipeline && sky_built_color_format == color_format && sky_built_depth_format == depth_format &&
            sky_built_samples == samples)
            return;
        ShaderModuleRef shader =
            make_shader(device, std::string(kOceanNoiseWGSL) + kOceanCloudWGSL + kOceanSkyBgWGSL, "adacpp.ocean_sky");

        WGPUColorTargetState ct = WGPU_COLOR_TARGET_STATE_INIT;
        ct.format = color_format;
        ct.writeMask = WGPUColorWriteMask_All;

        WGPUFragmentState fs = WGPU_FRAGMENT_STATE_INIT;
        fs.module = shader.get();
        fs.entryPoint = sv("fs");
        fs.targetCount = 1;
        fs.targets = &ct;

        // No depth write, always passes: drawn first, over the whole screen, naturally overdrawn by the
        // opaque model (and everything after it) wherever there is one. A depth-stencil state is still
        // required to match the pass's attachment (the main depth/stencil target), even though nothing
        // here reads or writes it beyond the compare that always lets it through.
        WGPUDepthStencilState ds = WGPU_DEPTH_STENCIL_STATE_INIT;
        ds.format = depth_format;
        ds.depthWriteEnabled = WGPUOptionalBool_False;
        ds.depthCompare = WGPUCompareFunction_Always;
        ds.stencilFront.compare = WGPUCompareFunction_Always;
        ds.stencilBack.compare = WGPUCompareFunction_Always;

        WGPURenderPipelineDescriptor pd = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
        pd.label = sv("adacpp.ocean_sky_pipeline");
        pd.layout = sky_pipeline_layout.get();
        pd.vertex.module = shader.get();
        pd.vertex.entryPoint = sv("vs");
        pd.primitive.topology = WGPUPrimitiveTopology_TriangleList;
        pd.primitive.cullMode = WGPUCullMode_None;
        pd.depthStencil = &ds;
        pd.multisample.count = samples;
        pd.multisample.mask = 0xFFFFFFFFu;
        pd.fragment = &fs;
        sky_pipeline.reset(wgpuDeviceCreateRenderPipeline(device, &pd));
        sky_built_color_format = color_format;
        sky_built_depth_format = depth_format;
        sky_built_samples = samples;
    }

    // See Ocean::draw_sky's comment for the derivation: camRight/camUp/camFwd from the renderer's own
    // view matrix (its rows are the camera's world-space axes: right, up, -forward), scaled by
    // 1/proj[0] = tan(fovX/2) and 1/proj[5] = tan(fovY/2) (a skewed/off-centre frustum, which this
    // renderer's camera does not produce, is not accounted for).
    void write_sky_uniform(const std::array<float, 16> &view, const std::array<float, 16> &proj_gl) {
        const float right[3] = {view[0], view[4], view[8]};
        const float up[3] = {view[1], view[5], view[9]};
        const float fwd[3] = {-view[2], -view[6], -view[10]};
        const float inv_x = proj_gl[0] != 0.0f ? 1.0f / proj_gl[0] : 1.0f;
        const float inv_y = proj_gl[5] != 0.0f ? 1.0f / proj_gl[5] : 1.0f;
        float f[12] = {};
        for (int k = 0; k < 3; ++k) {
            f[k] = right[k] * inv_x;
            f[4 + k] = up[k] * inv_y;
            f[8 + k] = fwd[k];
        }
        f[3] = 2.0f * inv_y / std::max(this->view.pixels, 1.0f);
        const float eye_z = -(view[8] * view[12] + view[9] * view[13] + view[10] * view[14]);
        f[11] = !desc.cutaway && eye_z > desc.level_z ? 1.0f : 0.0f;
        wgpuQueueWriteBuffer(queue, sky_uniform.get(), 0, f, sizeof(f));
    }

    void build_sim(const Tier &tier) {
        const uint32_t n = tier.n, cascades = tier.cascades;
        const std::string consts = expand(kOceanSimConstsWGSL, n, cascades);
        init_sh = make_shader(device,
                              consts + kOceanSimUniformWGSL + kOceanNoiseWGSL + expand(kOceanSimInitWGSL, n, cascades),
                              "adacpp.ocean_sim_init");
        evolve_sh = make_shader(device, consts + kOceanSimUniformWGSL + expand(kOceanSimEvolveWGSL, n, cascades),
                                "adacpp.ocean_sim_evolve");
        const std::string fft_core = consts + expand(kOceanFftCoreWGSL, n, cascades);
        rows_sh = make_shader(device, fft_core + expand(kOceanFftRowsWGSL, n, cascades), "adacpp.ocean_fft_rows");
        cols_sh = make_shader(device, fft_core + expand(kOceanFftColsWGSL, n, cascades), "adacpp.ocean_fft_cols");

        auto compute_pl = [&](WGPUShaderModule sh, const char *label) {
            WGPUComputePipelineDescriptor pd = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
            pd.label = sv(label);
            pd.layout = nullptr; // auto layout: each entry point binds what its own WGSL declares
            pd.compute.module = sh;
            pd.compute.entryPoint = sv("main");
            return ComputePipelineRef(wgpuDeviceCreateComputePipeline(device, &pd));
        };
        init_pl = compute_pl(init_sh.get(), "adacpp.ocean_init_pipeline");
        evolve_pl = compute_pl(evolve_sh.get(), "adacpp.ocean_evolve_pipeline");
        rows_pl = compute_pl(rows_sh.get(), "adacpp.ocean_rows_pipeline");
        cols_pl = compute_pl(cols_sh.get(), "adacpp.ocean_cols_pipeline");

        const size_t complex_bytes = size_t(cascades) * n * n * 16; // vec4<f32> per sample
        sim_uniform = make_buffer(device, 160, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst, "adacpp.ocean_sim_u");
        h0_buf =
            make_buffer(device, complex_bytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst, "adacpp.ocean_h0");
        specA_buf = make_buffer(device, complex_bytes, WGPUBufferUsage_Storage, "adacpp.ocean_specA");
        specB_buf = make_buffer(device, complex_bytes, WGPUBufferUsage_Storage, "adacpp.ocean_specB");
        rowA_buf = make_buffer(device, complex_bytes, WGPUBufferUsage_Storage, "adacpp.ocean_rowA");
        rowB_buf = make_buffer(device, complex_bytes, WGPUBufferUsage_Storage, "adacpp.ocean_rowB");

        const auto tex_usage = WGPUTextureUsage_StorageBinding | WGPUTextureUsage_TextureBinding;
        disp_tex = make_texture(device, n, n, cascades, WGPUTextureFormat_RGBA16Float,
                                tex_usage | WGPUTextureUsage_CopySrc, "adacpp.ocean_disp");
        deriv_tex =
            make_texture(device, n, n, cascades, WGPUTextureFormat_RGBA16Float, tex_usage, "adacpp.ocean_deriv");
        mom_tex = make_texture(device, n, n, cascades, WGPUTextureFormat_RGBA16Float, tex_usage, "adacpp.ocean_mom");
        WGPUTextureViewDescriptor array_view = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
        array_view.dimension = WGPUTextureViewDimension_2DArray;
        disp_view.reset(wgpuTextureCreateView(disp_tex.get(), &array_view));
        deriv_view.reset(wgpuTextureCreateView(deriv_tex.get(), &array_view));
        mom_view.reset(wgpuTextureCreateView(mom_tex.get(), &array_view));
        disp_sampled.reset(wgpuTextureCreateView(disp_tex.get(), &array_view));
        deriv_sampled.reset(wgpuTextureCreateView(deriv_tex.get(), &array_view));
        mom_sampled.reset(wgpuTextureCreateView(mom_tex.get(), &array_view));

        auto bind_for = [&](WGPUComputePipeline pl, const std::vector<WGPUBindGroupEntry> &entries, const char *label) {
            WGPUBindGroupLayout l = wgpuComputePipelineGetBindGroupLayout(pl, 0);
            BindGroupRef bg = make_bind(device, l, entries, label);
            wgpuBindGroupLayoutRelease(l);
            return bg;
        };
        init_bind = bind_for(init_pl.get(), {buffer_entry(0, sim_uniform.get()), buffer_entry(1, h0_buf.get())},
                             "adacpp.ocean_init_bind");
        evolve_bind = bind_for(evolve_pl.get(),
                               {buffer_entry(0, sim_uniform.get()), buffer_entry(1, h0_buf.get()),
                                buffer_entry(2, specA_buf.get()), buffer_entry(3, specB_buf.get())},
                               "adacpp.ocean_evolve_bind");
        rows_bind = bind_for(rows_pl.get(),
                             {buffer_entry(0, specA_buf.get()), buffer_entry(1, specB_buf.get()),
                              buffer_entry(2, rowA_buf.get()), buffer_entry(3, rowB_buf.get())},
                             "adacpp.ocean_rows_bind");
        cols_bind =
            bind_for(cols_pl.get(),
                     {buffer_entry(0, rowA_buf.get()), buffer_entry(1, rowB_buf.get()), view_entry(2, disp_view.get()),
                      view_entry(3, deriv_view.get()), view_entry(4, mom_view.get())},
                     "adacpp.ocean_cols_bind");

        mesh = grid_mesh(device, queue, tier.spokes, tier.rings);
        if (!shadow_tex)
            build_shadow();
        build_cloud_images();

        ocean_bind = make_bind(device, ocean_layout.get(),
                               {buffer_entry(0, ocean_uniform.get()), view_entry(1, disp_sampled.get()),
                                view_entry(2, deriv_sampled.get()), view_entry(3, mom_sampled.get()),
                                view_entry(4, foam_sampled_view.get()), sampler_entry(5, sim_sampler.get()),
                                view_entry(6, foot.mask_view.get()), view_entry(7, shadow_view.get()),
                                sampler_entry(8, shadow_sampler.get()), view_entry(9, dome_view.get()),
                                view_entry(10, shade_view.get()), view_entry(11, line.mask_view.get())},
                               "adacpp.ocean_bind");
        spray_bind = make_bind(device, spray_layout.get(),
                               {buffer_entry(0, ocean_uniform.get()), view_entry(1, disp_sampled.get()),
                                sampler_entry(5, sim_sampler.get()), view_entry(7, shadow_view.get()),
                                sampler_entry(8, shadow_sampler.get()), view_entry(10, shade_view.get()),
                                view_entry(11, line.mask_view.get()), buffer_entry(12, spray_bursts.get()),
                                view_entry(13, spray_noise_view.get())},
                               "adacpp.ocean_spray_bind");

        built_quality = desc.quality;
        sim_built = true;
        spectrum_dirty = true;
    }

    // L_c = patch_size / 2^c (c = 0 the largest, coarsest cascade); band-limited so consecutive cascades
    // do not duplicate the same low frequencies (kMin_c = kMax_{c-1}).
    void write_sim_uniform(const Tier &tier, double time) {
        std::vector<float> L(tier.cascades), kmax(tier.cascades), kmin(tier.cascades, 0.0f);
        for (uint32_t c = 0; c < tier.cascades; ++c) {
            L[c] = desc.patch_size / float(1u << c);
            kmax[c] = 3.14159265f * float(tier.n) / L[c];
        }
        for (uint32_t c = 1; c < tier.cascades; ++c)
            kmin[c] = kmax[c - 1];
        float f[40] = {};
        for (uint32_t c = 0; c < tier.cascades; ++c) {
            f[c] = L[c];
            f[8 + c] = kmin[c];
            f[16 + c] = kmax[c];
        }
        f[24] = desc.wind_speed;
        f[25] = desc.wind_direction;
        f[26] = desc.fetch;
        f[27] = 3.3f; // standard JONSWAP peak-enhancement factor (see fx::ocean_spectrum)
        f[28] = desc.swell_hs;
        f[29] = desc.swell_direction;
        f[30] = 2.0f * 3.14159265f / std::max(desc.swell_period, 0.1f);
        f[31] = 10.0f;
        f[32] = 1.0f;   // choppiness (horizontal displacement strength)
        f[33] = 0.02f;  // short-wave cutoff (m)
        f[34] = 200.0f; // loop period (s): long enough not to be seen repeating
        f[35] = 1.0f;   // seed
        f[36] = float(std::fmod(time, double(f[34])));
        f[37] = 0.0f; // dt: unused (every effect here is a pure function of time, not accumulated)
        f[38] = 0.0f; // foam gain: unused (SIM_INIT / SIM_EVOLVE do not touch foam; see write_ocean_uniform)
        f[39] = 1.0f; // spectrum gain (SIM_INIT's amplitude()): 0 here would silently zero every wave
        wgpuQueueWriteBuffer(queue, sim_uniform.get(), 0, f, sizeof(f));
    }

    // The camera is in the water, or low enough over it for a wave to reach it.
    bool near_water() const {
        return !view.ortho && view.eye[2] < desc.level_z + 15.0f;
    }

    bool seabed_drawn() const {
        if (!desc.seabed)
            return false;
        if (desc.cutaway || near_water())
            return true;
        if (!desc.transparent)
            return false;
        const auto ext = fx::ocean_extinction(desc);
        const float weakest = std::min({ext[0], ext[1], ext[2]});
        return weakest * (desc.level_z - view.seabed_z) < 6.0f;
    }

    void write_ocean_uniform(const Tier &tier, double time) {
        // The grid stands under the camera; where an orthographic view looks at the water instead, its "camera"
        // being anywhere along its axis. It moves with the camera freely: its vertices only carry the waves
        // their spacing can (ocean_shaders.h's surface_disp), so they do not visibly swim over the sea.
        float cx = view.eye[0], cy = view.eye[1];
        float h = std::max(std::fabs(view.eye[2] - desc.level_z), 1.0f);
        if (view.ortho) {
            h = std::max({view.half_height, view.half_width, 1.0f});
            cx = view.middle[0];
            cy = view.middle[1];
            if (std::fabs(view.forward[2]) > 0.1f) {
                const float t = (desc.level_z - view.eye[2]) / view.forward[2];
                cx = view.eye[0] + view.forward[0] * t;
                cy = view.eye[1] + view.forward[1] * t;
            }
        }
        // Where the line of sight only just touches the curved sea; the grid's own cells end before that.
        const float horizon = view.ortho || desc.cutaway ? 0.0f : std::sqrt(2.0f * kEarthRadius * h);
        const float radius = std::max(kGridRadius, horizon > 0.0f ? std::min(20.0f * h, horizon) : 20.0f * h);
        const float k = std::asinh(radius / h);
        std::vector<float> L(tier.cascades), invL(tier.cascades);
        for (uint32_t c = 0; c < tier.cascades; ++c) {
            L[c] = desc.patch_size / float(1u << c);
            invL[c] = 1.0f / L[c];
        }
        float f[kOceanBytes / 4] = {};
        f[0] = cx;
        f[1] = cy;
        f[2] = desc.level_z;
        f[3] = float(time);
        f[4] = std::cos(desc.wind_direction);
        f[5] = std::sin(desc.wind_direction);
        f[6] = std::cos(desc.swell_direction);
        f[7] = std::sin(desc.swell_direction);
        f[8] = desc.water_color[0];
        f[9] = desc.water_color[1];
        f[10] = desc.water_color[2];
        f[11] = desc.opacity;
        for (uint32_t c = 0; c < tier.cascades; ++c) {
            f[12 + c] = L[c];
            f[20 + c] = invL[c];
        }
        f[28] = float(tier.cascades);
        f[29] = radius;
        f[30] = 0.0015f; // unresolved capillary roughness added to the slope covariance
        f[31] = 1.0f;    // foam gain
        const auto sun = fx::ocean_sun_direction(sky.sun_elevation, sky.sun_azimuth);
        f[32] = sun[0];
        f[33] = sun[1];
        f[34] = sun[2];
        f[35] = std::max(horizon / radius, 1.0f);
        auto ext = fx::ocean_extinction(desc);
        for (float &c : ext)
            c *= 1.0f + 0.35f * std::max(wave_height() - 1.0f, 0.0f); // the bubbles that rough water is full of
        std::copy(ext.begin(), ext.end(), f + 36);
        f[39] = desc.transparent ? 1.0f : 0.0f;
        if (desc.cutaway) {
            f[40] = view.cut[0];
            f[41] = view.cut[1];
            f[42] = view.cut[0] * view.eye[0] + view.cut[1] * view.eye[1] + view.cut[3];
            f[43] = 1.0f;
        }
        f[44] = desc.seabed ? view.seabed_z : -1e6f; // none: the water goes on down
        const auto on_bed = foot.place(1.0f), on_water = line.place(wash());
        std::copy(on_bed.begin(), on_bed.end(), f + kFootUniforms);
        std::copy(on_water.begin(), on_water.end(), f + kLineUniforms);
        f[116] = wave_height();
        // More of them break in a strong wind, which tears their tops off.
        f[117] = 0.55f + 0.31f * std::clamp((desc.wind_speed - 10.0f) / 18.0f, 0.0f, 1.0f);
        // The share of the sea that is white goes with about the cube of the wind; a storm also fills the air.
        f[118] = std::pow(std::clamp((desc.wind_speed - 5.0f) / 23.0f, 0.0f, 1.0f), 1.6f);
        f[119] = 30000.0f * std::exp(-0.14f * std::max(desc.wind_speed - 12.0f, 0.0f));
        f[52] = h;
        f[53] = k;
        f[54] = k / float(tier.rings);
        f[55] = 2.0f * 3.14159265f / float(tier.spokes);
        f[view.ortho ? 57 : 56] = 2.0f * view.half_height / std::max(view.pixels, 1.0f);
        std::copy(view.forward.begin(), view.forward.end(), f + 60);
        f[63] = view.ortho ? 1.0f : 0.0f;
        std::copy(view.clip_to_rel.begin(), view.clip_to_rel.end(), f + 64);
        std::copy(view.shadow_vp.begin(), view.shadow_vp.end(), f + 80);
        f[96] = view.shadow ? 1.0f : 0.0f;
        f[97] = view.shadow_strength;
        f[98] = 1.0f / view.shadow_size;
        f[99] = 1.0f / view.shadow_depth;
        std::copy(view.box.begin(), view.box.begin() + 3, f + 100);
        std::copy(view.box.begin() + 3, view.box.end(), f + 104);
        f[108] = cloud_min[0];
        f[109] = cloud_min[1];
        f[110] = 1.0f / kCloudArea;
        f[111] = clouds() ? 1.0f : 0.0f;
        wgpuQueueWriteBuffer(queue, ocean_uniform.get(), 0, f, sizeof(f));
    }

    void ensure_pipelines(const Tier &tier, WGPUTextureFormat color_format, WGPUTextureFormat depth_format,
                          uint32_t samples) {
        if (render_pipeline && built_color_format == color_format && built_depth_format == depth_format &&
            built_samples == samples && built_cascades == tier.cascades)
            return;
        // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange): webgpu.h's own initializer
        WGPUVertexAttribute attr = WGPU_VERTEX_ATTRIBUTE_INIT;
        attr.format = WGPUVertexFormat_Float32x3;
        attr.offset = 0;
        attr.shaderLocation = 0;
        WGPUVertexBufferLayout vbl = WGPU_VERTEX_BUFFER_LAYOUT_INIT;
        vbl.arrayStride = 12;
        vbl.attributeCount = 1;
        vbl.attributes = &attr;

        WGPUBlendState bs = WGPU_BLEND_STATE_INIT;
        bs.color.srcFactor = WGPUBlendFactor_SrcAlpha;
        bs.color.dstFactor = WGPUBlendFactor_OneMinusSrcAlpha;
        bs.color.operation = WGPUBlendOperation_Add;
        bs.alpha.srcFactor = WGPUBlendFactor_One;
        bs.alpha.dstFactor = WGPUBlendFactor_OneMinusSrcAlpha;
        bs.alpha.operation = WGPUBlendOperation_Add;

        const std::string common = expand(kOceanCommonWGSL, tier.n, tier.cascades);
        // `mesh`: the surface's grid, else a fullscreen triangle. `solid`: drawn with the opaque model.
        auto pipeline = [&](const char *code, WGPUPipelineLayout layout, bool mesh, bool solid, const char *label) {
            ShaderModuleRef shader = make_shader(device, common + expand(code, tier.n, tier.cascades), label);
            WGPUColorTargetState ct = WGPU_COLOR_TARGET_STATE_INIT;
            ct.format = color_format;
            ct.blend = solid ? nullptr : &bs;
            ct.writeMask = WGPUColorWriteMask_All;

            WGPUFragmentState fs = WGPU_FRAGMENT_STATE_INIT;
            fs.module = shader.get();
            fs.entryPoint = sv("fs");
            fs.targetCount = 1;
            fs.targets = &ct;

            WGPUDepthStencilState ds = WGPU_DEPTH_STENCIL_STATE_INIT;
            ds.format = depth_format;
            ds.depthWriteEnabled = solid ? WGPUOptionalBool_True : WGPUOptionalBool_False;
            ds.depthCompare = WGPUCompareFunction_GreaterEqual; // reversed-Z, same convention as renderer.cpp
            ds.stencilFront.compare = WGPUCompareFunction_Always;
            ds.stencilBack.compare = WGPUCompareFunction_Always;

            WGPURenderPipelineDescriptor pd = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
            pd.label = sv(label);
            pd.layout = layout;
            pd.vertex.module = shader.get();
            pd.vertex.entryPoint = sv("vs");
            pd.vertex.bufferCount = mesh ? 1 : 0;
            pd.vertex.buffers = mesh ? &vbl : nullptr;
            pd.primitive.topology = WGPUPrimitiveTopology_TriangleList;
            pd.primitive.cullMode = WGPUCullMode_None;
            pd.depthStencil = &ds;
            pd.multisample.count = samples;
            pd.multisample.mask = 0xFFFFFFFFu;
            pd.fragment = &fs;
            return RenderPipelineRef(wgpuDeviceCreateRenderPipeline(device, &pd));
        };
        render_pipeline = pipeline(kOceanSurfaceWGSL, pipeline_layout.get(), true, false, "adacpp.ocean_surface");
        volume_pipeline = pipeline(kOceanVolumeWGSL, pipeline_layout.get(), false, false, "adacpp.ocean_volume");
        spray_pipeline = pipeline(kOceanSprayWGSL, spray_pipeline_layout.get(), false, false, "adacpp.ocean_spray");
        seabed_pipeline = pipeline(kOceanSeabedWGSL, seabed_pipeline_layout.get(), false, true, "adacpp.ocean_seabed");
        built_color_format = color_format;
        built_depth_format = depth_format;
        built_samples = samples;
        built_cascades = tier.cascades;
    }
};

Ocean::Ocean(WGPUDevice device, WGPUQueue queue, WGPUBindGroupLayout frame_layout, WGPUBindGroupLayout env_layout)
    : impl_(std::make_unique<Impl>(device, queue, frame_layout, env_layout)) {}
Ocean::~Ocean() = default;

void Ocean::set_desc(const OceanDesc &desc) {
    auto &im = *impl_;
    const bool spectrum_changed =
        !im.have_desc || desc.wind_speed != im.desc.wind_speed || desc.wind_direction != im.desc.wind_direction ||
        desc.fetch != im.desc.fetch || desc.swell_hs != im.desc.swell_hs ||
        desc.swell_direction != im.desc.swell_direction || desc.swell_period != im.desc.swell_period ||
        desc.patch_size != im.desc.patch_size || desc.quality != im.desc.quality;
    im.desc = desc;
    im.have_desc = true;
    if (desc.enabled)
        im.build();
    if (desc.enabled && (!im.sim_built || desc.quality != im.built_quality))
        im.build_sim(tier_for(desc.quality));
    if (spectrum_changed)
        im.spectrum_dirty = true;
    if (desc.enabled && (im.spectrum_dirty || im.waves.empty()))
        im.waves = fx::ocean_waves(desc, tier_for(desc.quality).n, desc.quality == OceanQuality::High ? 192 : 96);
}

const OceanDesc &Ocean::desc() const {
    return impl_->desc;
}

bool Ocean::enabled() const {
    return impl_->have_desc && impl_->desc.enabled;
}

const std::vector<fx::OceanWave> &Ocean::waves() const {
    return impl_->waves;
}

WGPUTexture Ocean::displacement() const {
    return impl_->disp_tex.get();
}

void Ocean::simulate(WGPUCommandEncoder enc, double time, const OceanView &view, const OceanSky &sky) {
    auto &im = *impl_;
    im.view = view;
    im.sky = sky;
    if (!enabled() || !im.sim_built)
        return;
    const Tier tier = tier_for(im.desc.quality);
    im.write_sim_uniform(tier, time);
    im.write_cloud_uniform(time);
    im.write_ocean_uniform(tier, time);
    auto dispatch = [&](WGPUComputePipeline pl, WGPUBindGroup bind, uint32_t gx, uint32_t gy, uint32_t gz,
                        const char *label) {
        WGPUComputePassDescriptor cd = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
        cd.label = sv(label);
        WGPUComputePassEncoder cp = wgpuCommandEncoderBeginComputePass(enc, &cd);
        wgpuComputePassEncoderSetPipeline(cp, pl);
        wgpuComputePassEncoderSetBindGroup(cp, 0, bind, 0, nullptr);
        wgpuComputePassEncoderDispatchWorkgroups(cp, gx, gy, gz);
        wgpuComputePassEncoderEnd(cp);
        wgpuComputePassEncoderRelease(cp);
    };
    if (im.spectrum_dirty) {
        dispatch(im.init_pl.get(), im.init_bind.get(), (tier.n + 15) / 16, (tier.n + 15) / 16, tier.cascades,
                 "adacpp.ocean_init");
        im.spectrum_dirty = false;
    }
    dispatch(im.evolve_pl.get(), im.evolve_bind.get(), (tier.n + 15) / 16, (tier.n + 15) / 16, tier.cascades,
             "adacpp.ocean_evolve");
    dispatch(im.rows_pl.get(), im.rows_bind.get(), tier.n, 1, tier.cascades, "adacpp.ocean_fft_rows");
    dispatch(im.cols_pl.get(), im.cols_bind.get(), tier.n, 1, tier.cascades, "adacpp.ocean_fft_cols");
    if (im.clouds()) {
        const uint32_t groups = im.cloud_size / 8;
        dispatch(im.dome_pl.get(), im.dome_bind.get(), groups, groups, 1, "adacpp.ocean_cloud_dome");
        dispatch(im.shade_pl.get(), im.shade_bind.get(), groups, groups, 1, "adacpp.ocean_cloud_shade");
    }
}

WGPUTextureView Ocean::footprint_target() const {
    return impl_->foot.depth_view.get();
}

WGPUTextureView Ocean::waterline_target() const {
    return impl_->line.depth_view.get();
}

// The present, the last 8 s and the last minute. All but the first are whole multiples of their step, and so the same
// moments from frame to frame: the height of a wave that has passed does not pulse with the frames.
std::array<double, OceanWetPart::kSamples> Ocean::wet_times(double time) {
    std::array<double, OceanWetPart::kSamples> t{};
    t[0] = time;
    for (uint32_t s = 1; s < OceanWetPart::kFilm; ++s)
        t[s] = (std::floor(time / Impl::kFilmStep) - (s - 1.0)) * Impl::kFilmStep;
    for (uint32_t s = OceanWetPart::kFilm; s < OceanWetPart::kSamples; ++s)
        t[s] = (std::floor(time / Impl::kDampStep) - (s - double(OceanWetPart::kFilm))) * Impl::kDampStep;
    return t;
}

void Ocean::encode_wet(WGPUCommandEncoder enc, double time, const std::array<OceanWetPart, kWetParts> &parts) {
    auto &im = *impl_;
    if (!enabled() || !im.sim_built)
        return;
    im.write_wet(time, parts);
    WGPUComputePassDescriptor cd = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
    cd.label = sv("adacpp.ocean_wet");
    WGPUComputePassEncoder cp = wgpuCommandEncoderBeginComputePass(enc, &cd);
    wgpuComputePassEncoderSetPipeline(cp, im.wet_pl.get());
    wgpuComputePassEncoderSetBindGroup(cp, 0, im.wet_bind.get(), 0, nullptr);
    wgpuComputePassEncoderDispatchWorkgroups(cp, kWetSize / 8, kWetSize / 8, kWetParts);
    wgpuComputePassEncoderEnd(cp);
    wgpuComputePassEncoderRelease(cp);
}

WGPUTextureView Ocean::wet_view() const {
    return impl_->wet_view.get();
}

WGPUTextureView Ocean::shadow_target() const {
    return impl_->shadow_view.get();
}

void Ocean::encode_footprint(WGPUCommandEncoder enc, float min_x, float min_y, float size) {
    impl_->encode_slice(enc, impl_->foot, Impl::kFootUniforms, 1.0f, min_x, min_y, size, "adacpp.ocean_foot");
}

void Ocean::encode_waterline(WGPUCommandEncoder enc, float min_x, float min_y, float size) {
    impl_->encode_slice(enc, impl_->line, Impl::kLineUniforms, impl_->wash(), min_x, min_y, size, "adacpp.ocean_line");
}

float Ocean::crest_level(uint32_t i) const {
    return impl_->desc.level_z + impl_->crest_height(i);
}

void Ocean::encode_crest(WGPUCommandEncoder enc, uint32_t i, float min_x, float min_y, float size) {
    impl_->find_spray(enc, i, min_x, min_y, size);
}

void Ocean::encode_spray(WGPUCommandEncoder enc, double time) {
    if (enabled() && impl_->sim_built)
        impl_->fly_spray(enc, time);
}

bool Ocean::seabed_drawn() const {
    return enabled() && impl_->sim_built && impl_->seabed_drawn();
}

void Ocean::draw_seabed(WGPURenderPassEncoder pass, WGPUBindGroup frame_bind, WGPUBindGroup env_bind,
                        WGPUTextureFormat color_format, WGPUTextureFormat depth_format, uint32_t sample_count) {
    auto &im = *impl_;
    if (!seabed_drawn())
        return;
    im.ensure_pipelines(tier_for(im.desc.quality), color_format, depth_format, sample_count);
    wgpuRenderPassEncoderSetPipeline(pass, im.seabed_pipeline.get());
    wgpuRenderPassEncoderSetBindGroup(pass, 0, frame_bind, 0, nullptr);
    wgpuRenderPassEncoderSetBindGroup(pass, 1, im.ocean_bind.get(), 0, nullptr);
    wgpuRenderPassEncoderSetBindGroup(pass, 2, env_bind, 0, nullptr);
    wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
}

void Ocean::draw(WGPURenderPassEncoder pass, WGPUBindGroup frame_bind, WGPUBindGroup env_bind,
                 WGPUTextureFormat color_format, WGPUTextureFormat depth_format, uint32_t sample_count,
                 const OceanScene &scene, const OceanReflection &reflection) {
    auto &im = *impl_;
    if (!enabled() || !im.sim_built)
        return;
    im.ensure_pipelines(tier_for(im.desc.quality), color_format, depth_format, sample_count);
    im.write_scene(scene, reflection);
    wgpuRenderPassEncoderSetPipeline(pass, im.render_pipeline.get());
    wgpuRenderPassEncoderSetBindGroup(pass, 0, frame_bind, 0, nullptr);
    wgpuRenderPassEncoderSetBindGroup(pass, 1, im.ocean_bind.get(), 0, nullptr);
    // Group 2 is the SAME environment bind group the main pipeline reads at its own group 2, set once for
    // the whole frame and never re-set per draw: leave it exactly as it was, or the next opaque/
    // transparent draw after the ocean finds it wrong (see ocean_gpu.h's constructor comment).
    wgpuRenderPassEncoderSetBindGroup(pass, 2, env_bind, 0, nullptr);
    wgpuRenderPassEncoderSetBindGroup(pass, 3, im.scene_bind.get(), 0, nullptr);
    wgpuRenderPassEncoderSetVertexBuffer(pass, 0, im.mesh.vbuf.get(), 0, wgpuBufferGetSize(im.mesh.vbuf.get()));
    wgpuRenderPassEncoderSetIndexBuffer(pass, im.mesh.ibuf.get(), WGPUIndexFormat_Uint32, 0,
                                        wgpuBufferGetSize(im.mesh.ibuf.get()));
    wgpuRenderPassEncoderDrawIndexed(pass, im.mesh.index_count, 1, 0, 0, 0);
    if (im.desc.cutaway || im.near_water()) { // the shader decides whether the camera is in the water
        wgpuRenderPassEncoderSetPipeline(pass, im.volume_pipeline.get());
        wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
    }
    if (im.spraying) {
        wgpuRenderPassEncoderSetPipeline(pass, im.spray_pipeline.get());
        wgpuRenderPassEncoderSetBindGroup(pass, 1, im.spray_bind.get(), 0, nullptr);
        wgpuRenderPassEncoderDrawIndirect(pass, im.spray_args.get(), 0);
    }
}

void Ocean::draw_sky(WGPURenderPassEncoder pass, WGPUBindGroup frame_bind, WGPUBindGroup env_bind,
                     WGPUTextureFormat color_format, WGPUTextureFormat depth_format, uint32_t sample_count,
                     const std::array<float, 16> &view, const std::array<float, 16> &proj_gl, bool ortho) {
    auto &im = *impl_;
    if (!enabled() || ortho)
        return;
    im.write_sky_uniform(view, proj_gl);
    im.ensure_sky_pipeline(color_format, depth_format, sample_count);
    wgpuRenderPassEncoderSetPipeline(pass, im.sky_pipeline.get());
    wgpuRenderPassEncoderSetBindGroup(pass, 0, frame_bind, 0, nullptr);
    wgpuRenderPassEncoderSetBindGroup(pass, 1, im.sky_bind.get(), 0, nullptr);
    wgpuRenderPassEncoderSetBindGroup(pass, 2, env_bind, 0, nullptr);
    wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
}

} // namespace adacpp::render::detail
