// Writes the recording of one frame of a scene as JSON, for tools/render_frame/pages.py:
//   adacpp_render_frame <scene> <out.json>
// Ends with 77 where there is no adapter to draw with.
// The frame is one that a host drawing all the time would see: enough frames go before it that nothing is being made
// any more, which is checked.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "wgpu_frame_steps.h"

#include "native_device.h"
#include "render_frame_scenes.h"
#include "renderer.h"

using namespace adacpp::render;

namespace {

constexpr uint32_t kWidth = 640, kHeight = 400;

void run(NativeDevice &dev, const std::string &scene, const std::string &out) {
    const auto found = std::ranges::find(render_frame::kScenes, scene, &render_frame::Scene::name);
    if (found == std::end(render_frame::kScenes))
        throw std::runtime_error("no scene " + scene);
    using wgpu_record::Json, wgpu_record::recorder;
    recorder.start(dev.device());
    OffscreenTarget target(dev, kWidth, kHeight);
    Renderer r(dev.device(), OffscreenTarget::kFormat);
    const render_frame::Step step = found->make(r);
    constexpr int kBefore = 4;
    for (int i = 0; i < kBefore; ++i) {
        if (step)
            step(i);
        r.render(target.view(), kWidth, kHeight);
    }
    dev.wait_idle();
    recorder.begin_frame();
    if (step)
        step(kBefore);
    r.render(target.view(), kWidth, kHeight);
    const RenderStats &st = r.stats();
    recorder.about() = {{"scene", scene},
                        {"width", kWidth},
                        {"height", kHeight},
                        {"adapter", {{"device", dev.info().device}, {"backend", dev.info().backend}}},
                        {"stats",
                         {{"instances", st.instances},
                          {"clusters", st.clusters_total},
                          {"clustersDrawn", st.clusters_drawn},
                          {"triangles", st.triangles_total},
                          {"trianglesDrawn", st.triangles_drawn},
                          {"drawCalls", st.draw_calls},
                          {"gpuCulled", st.gpu_culled}}}};
    recorder.end_frame();
    recorder.check_last_picture(target.read_rgba());
    recorder.write(out);
}

} // namespace

int main(int argc, char **argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <scene> <out.json>\n", argv[0]);
        return 2;
    }
    std::unique_ptr<NativeDevice> dev;
    try {
        dev = std::make_unique<NativeDevice>();
    } catch (const std::exception &e) {
        std::fprintf(stderr, "SKIPPED: no adapter to draw with (%s)\n", e.what());
        return 77;
    }
    try {
        run(*dev, argv[1], argv[2]);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
