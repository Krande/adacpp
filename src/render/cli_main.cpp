// adacpp_render: headless GLB -> PNG through the same WebGPU renderer the browser uses.
//
//   adacpp_render <in.glb> <out.png> [--size WxH] [--view iso|front|back|left|right|top|bottom]
//                 [--backend auto|vulkan|gl] [--y-up] [--no-cull] [--cpu-cull] [--stats]
//                 [--pick X,Y] [--bench N] [--camera ex,ey,ez,tx,ty,tz] [--line-width PX] [--point-size PX]
//                 [--edges DEG]   (feature edges: boundaries and folds over DEG degrees, as the viewer draws)
//                 [--prepare THREADS] [--edge-lod PX]   (Renderer::set_edge_lod; 0: exact depth far away too)
//                 [--edge-min-face PX]   (Renderer::set_edge_min_face; 0: every feature edge is drawn)
//                 [--also more.glb]...   (further models loaded into the same scene)
//                 [--gizmo] [--overlay spec.json]   (orientation gizmo / colour legend, see overlay_json.h)
//                 [--effects spec.json] [--time T] [--hdr] [--tonemap none|neutral|aces] [--exposure E]
//                 [--bloom] [--env studio|file.hdr] [--lighting AMBIENT,HEADLIGHT]   (realistic visuals, see
//                 docs/render_effects.md; the GLB's own "ada_effects" scene extras are applied too)
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include "glb_effects.h"
#include "glb_scene.h"
#include "native_device.h"
#include "overlay_json.h"
#include "renderer.h"

using namespace adacpp::render;

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: %s <in.glb> <out.png> [--size WxH] [--view iso|front|back|left|right|top|bottom] "
                     "[--backend auto|vulkan|gl] [--y-up] [--no-cull] [--cpu-cull] [--stats] [--pick X,Y] [--bench N] "
                     "[--camera ex,ey,ez,tx,ty,tz] [--line-width PX] [--point-size PX] [--gizmo] [--overlay spec.json] "
                     "[--effects spec.json] [--time T] [--hdr] [--tonemap none|neutral|aces] [--exposure E] [--bloom] "
                     "[--env studio|file.hdr] [--lighting AMBIENT,HEADLIGHT]\n",
                     argv[0]);
        return 2;
    }
    std::string in = argv[1], out = argv[2], view = "iso", backend = "auto";
    uint32_t w = 1280, h = 960;
    bool cull = true, gpu_cull = true, print_stats = false, y_up = false;
    int pick_x = -1, pick_y = -1, bench = 0, prepare = 0;
    float cam_eye[3], cam_target[3], line_width = 1.0f, point_size = 1.0f, edges_deg = 0.0f, edge_lod = -1.0f;
    float edge_min_face = -1.0f;
    bool cam_set = false, gizmo = false;
    std::string overlay_path, effects_path, tonemap, env_name;
    std::vector<std::string> also;
    double time = 0.0;
    bool hdr = false, bloom = false;
    float exposure = -1.0f, lighting[2] = {0, 0};
    bool lighting_set = false;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--size" && i + 1 < argc)
            std::sscanf(argv[++i], "%ux%u", &w, &h);
        else if (a == "--view" && i + 1 < argc)
            view = argv[++i];
        else if (a == "--backend" && i + 1 < argc)
            backend = argv[++i];
        else if (a == "--pick" && i + 1 < argc)
            std::sscanf(argv[++i], "%d,%d", &pick_x, &pick_y);
        else if (a == "--camera" && i + 1 < argc)
            cam_set = std::sscanf(argv[++i], "%f,%f,%f,%f,%f,%f", &cam_eye[0], &cam_eye[1], &cam_eye[2], &cam_target[0],
                                  &cam_target[1], &cam_target[2]) == 6;
        else if (a == "--bench" && i + 1 < argc)
            bench = std::atoi(argv[++i]);
        else if (a == "--line-width" && i + 1 < argc)
            line_width = std::strtof(argv[++i], nullptr);
        else if (a == "--prepare" && i + 1 < argc)
            prepare = int(std::strtol(argv[++i], nullptr, 10));
        else if (a == "--also" && i + 1 < argc)
            also.push_back(argv[++i]);
        else if (a == "--edge-lod" && i + 1 < argc)
            edge_lod = std::strtof(argv[++i], nullptr);
        else if (a == "--edge-min-face" && i + 1 < argc)
            edge_min_face = std::strtof(argv[++i], nullptr);
        else if (a == "--edges" && i + 1 < argc)
            edges_deg = std::strtof(argv[++i], nullptr);
        else if (a == "--point-size" && i + 1 < argc)
            point_size = std::strtof(argv[++i], nullptr);
        else if (a == "--gizmo")
            gizmo = true;
        else if (a == "--overlay" && i + 1 < argc)
            overlay_path = argv[++i];
        else if (a == "--effects" && i + 1 < argc)
            effects_path = argv[++i];
        else if (a == "--time" && i + 1 < argc)
            time = std::strtod(argv[++i], nullptr);
        else if (a == "--tonemap" && i + 1 < argc)
            tonemap = argv[++i];
        else if (a == "--exposure" && i + 1 < argc)
            exposure = std::strtof(argv[++i], nullptr);
        else if (a == "--env" && i + 1 < argc)
            env_name = argv[++i];
        else if (a == "--lighting" && i + 1 < argc)
            lighting_set = std::sscanf(argv[++i], "%f,%f", &lighting[0], &lighting[1]) == 2;
        else if (a == "--hdr")
            hdr = true;
        else if (a == "--bloom")
            bloom = true;
        else if (a == "--y-up")
            y_up = true;
        else if (a == "--no-cull")
            cull = false;
        else if (a == "--cpu-cull")
            gpu_cull = false;
        else if (a == "--stats")
            print_stats = true;
    }
    // z-up world, matching the viewer's camera presets.
    const std::map<std::string, std::array<float, 3>> views = {
        {"iso", {-1, -1, 1}}, {"front", {0, -1, 0}},   {"back", {0, 1, 0}},        {"left", {-1, 0, 0}},
        {"right", {1, 0, 0}}, {"top", {0, 0.001f, 1}}, {"bottom", {0, 0.001f, -1}}};
    auto vit = views.find(view);
    if (vit == views.end()) {
        std::fprintf(stderr, "unknown view '%s'\n", view.c_str());
        return 2;
    }
    try {
        NativeDevice dev(backend);
        const auto &info = dev.info();
        std::fprintf(stderr, "adapter: %s (%s, %s)\n", info.device.c_str(), info.backend.c_str(),
                     info.description.c_str());
        Renderer renderer(dev.device(), OffscreenTarget::kFormat);
        renderer.set_culling(cull, cull, cull && gpu_cull);
        if (edge_lod >= 0.0f)
            renderer.set_edge_lod(edge_lod);
        if (edge_min_face >= 0.0f)
            renderer.set_edge_min_face(edge_min_face);
        const auto load_t0 = std::chrono::steady_clock::now();
        GlbOptions opts;
        opts.y_up_to_z_up = y_up;
        opts.line_width = opts.member_width = line_width;
        opts.point_size = point_size;
        opts.feature_edge_angle_deg = edges_deg;
        // --prepare N: every model prepared on N threads (prepare_glb_span), then added one after the other, as a
        // page does with workers. What the thread that draws is then busy for is the "add" time.
        std::vector<std::vector<unsigned char>> prepared(1 + also.size());
        if (prepare > 0) {
            std::atomic<size_t> next{0};
            std::mutex failed_lock;
            std::exception_ptr failed;
            std::vector<std::thread> pool;
            pool.reserve(size_t(prepare));
            for (int t = 0; t < prepare; ++t)
                pool.emplace_back([&] {
                    for (size_t i = next++; i < prepared.size(); i = next++) {
                        try {
                            const std::string &path = i ? also[i - 1] : in;
                            std::ifstream f(path, std::ios::binary);
                            if (!f)
                                throw std::runtime_error("adacpp.render: cannot open " + path);
                            const std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(f)),
                                                                   std::istreambuf_iterator<char>());
                            prepared[i] = prepare_glb_span(bytes.data(), bytes.size(), opts, path);
                        } catch (...) {
                            const std::lock_guard<std::mutex> hold(failed_lock);
                            failed = std::current_exception();
                        }
                    }
                });
            for (std::thread &t : pool)
                t.join();
            if (failed)
                std::rethrow_exception(failed);
        }
        const auto add_t0 = std::chrono::steady_clock::now();
        const auto load = [&](size_t i) {
            std::vector<unsigned char> blob = std::move(prepared[i]);
            return blob.empty() ? load_glb(renderer, i ? also[i - 1] : in, opts)
                                : load_prepared_glb(renderer, blob.data(), blob.size());
        };
        auto res = load(0);
        for (size_t i = 1; i <= also.size(); ++i) { // more models into the same scene: their counts add up
            const auto more = load(i);
            res.geometries += more.geometries;
            res.instances += more.instances;
            res.vertices += more.vertices;
            res.triangles += more.triangles;
            res.segments += more.segments;
            res.feature_edges += more.feature_edges;
        }
        if (prepare > 0) {
            const auto now = std::chrono::steady_clock::now();
            std::fprintf(stderr, "prepared on %d threads in %.0f ms, added in %.0f ms\n", prepare,
                         std::chrono::duration<double, std::milli>(add_t0 - load_t0).count(),
                         std::chrono::duration<double, std::milli>(now - add_t0).count());
        }
        apply_glb_effects(renderer, res, opts, true);
        if (!effects_path.empty()) {
            std::ifstream f(effects_path);
            if (!f)
                throw std::runtime_error("cannot open " + effects_path);
            std::stringstream text;
            text << f.rdbuf();
            apply_effects(renderer, text.str(), &res.objects, glb_effects_transform(opts), true);
        }
        PostSettings post = renderer.post();
        post.hdr = post.hdr || hdr || bloom;
        post.bloom = post.bloom || bloom;
        if (!tonemap.empty())
            post.tone_mapping = tonemap == "none"      ? ToneMapping::None
                                : tonemap == "neutral" ? ToneMapping::Neutral
                                                       : ToneMapping::Aces;
        if (exposure >= 0.0f)
            post.exposure = exposure;
        renderer.set_post(post);
        if (!env_name.empty()) {
            if (env_name != "studio") {
                std::ifstream f(env_name, std::ios::binary);
                if (!f)
                    throw std::runtime_error("cannot open " + env_name);
                const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
                renderer.set_environment_hdr(bytes.data(), bytes.size());
            }
            EnvironmentDesc env = renderer.environment();
            env.enabled = true;
            renderer.set_environment(env);
        }
        renderer.set_time(time);
        if (lighting_set)
            renderer.set_lighting(lighting[0], lighting[1]);
        const double load_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - load_t0).count();
        Camera cam = frame_bounds(renderer.bounds(), vit->second, {0, 0, 1}, 60.0f, float(w) / float(h));
        if (cam_set)
            cam = look_at(cam_eye, cam_target, {0, 0, 1}, 60.0f, float(w) / float(h), renderer.bounds());
        renderer.set_camera(cam.view.data(), cam.proj.data(), false);
        OffscreenTarget target(dev, w, h);
        renderer.render(target.view(), w, h);
        // --bench N: N more frames, each waited for, so the time includes the GPU.
        double bench_ms = 0.0;
        if (bench > 0) {
            dev.wait_idle();
            const auto t0 = std::chrono::steady_clock::now();
            for (int f = 0; f < bench; ++f) {
                renderer.render(target.view(), w, h);
                dev.wait_idle();
            }
            bench_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / bench;
        }
        auto rgba = target.read_rgba();
        if (gizmo || !overlay_path.empty()) {
            Overlay overlay;
            if (!overlay_path.empty()) {
                std::ifstream f(overlay_path);
                if (!f)
                    throw std::runtime_error("cannot open " + overlay_path);
                std::stringstream text;
                text << f.rdbuf();
                overlay = overlay_from_json(text.str());
            }
            overlay.gizmo.show |= gizmo;
            draw_overlay(rgba.data(), w, h, cam.view.data(), overlay);
        }
        if (!stbi_write_png(out.c_str(), int(w), int(h), 4, rgba.data(), int(w * 4))) {
            std::fprintf(stderr, "failed to write %s\n", out.c_str());
            return 1;
        }
        if (pick_x >= 0 && pick_y >= 0) {
            bool done = false;
            PickResult hit;
            renderer.pick(uint32_t(pick_x), uint32_t(pick_y), w, h, [&](const PickResult &r) {
                hit = r;
                done = true;
            });
            while (!done)
                dev.process_events();
            std::printf("{\"pick\":{\"hit\":%s,\"instance\":%u,\"segment\":%u,\"triangle\":%u,\"topology\":%u,"
                        "\"world\":[%.4f,%.4f,%.4f]}}\n",
                        hit.hit ? "true" : "false", hit.instance, hit.segment, hit.triangle, hit.topology, hit.world[0],
                        hit.world[1], hit.world[2]);
        }
        if (print_stats) {
            RenderStats st;
            bool have = false;
            renderer.read_cull_stats([&](const RenderStats &s) {
                st = s;
                have = true;
            });
            while (!have)
                dev.process_events();
            std::printf("{\"geometries\":%u,\"instances\":%u,\"vertices\":%llu,\"triangles\":%llu,"
                        "\"clusters_total\":%llu,\"clusters_drawn\":%llu,\"triangles_drawn\":%llu,"
                        "\"clusters_occluded\":%llu,\"line_chunks_total\":%llu,\"line_chunks_drawn\":%llu,\"line_"
                        "chunks_far\":%llu,\"line_vertices_drawn\":%llu,\"feature_"
                        "edges\":%llu,\"gpu_cull\":%s,\"draw_calls\":%u,\"cull_ms\":%.3f,\"segments\":%"
                        "llu,\"frame_ms\":%.3f,\"load_ms\":%.0f,"
                        "\"backend\":\"%s\"}\n",
                        res.geometries, res.instances, (unsigned long long) res.vertices,
                        (unsigned long long) res.triangles, (unsigned long long) st.clusters_total,
                        (unsigned long long) st.clusters_drawn, (unsigned long long) st.triangles_drawn,
                        (unsigned long long) st.clusters_occluded, (unsigned long long) st.line_chunks_total,
                        (unsigned long long) st.line_chunks_drawn, (unsigned long long) st.line_chunks_far,
                        (unsigned long long) st.line_vertices_drawn, (unsigned long long) res.feature_edges,
                        st.gpu_culled ? "true" : "false", st.draw_calls, st.cull_ms, (unsigned long long) res.segments,
                        bench_ms, load_ms, info.backend.c_str());
        }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "adacpp_render: %s\n", e.what());
        return 1;
    }
    return 0;
}
