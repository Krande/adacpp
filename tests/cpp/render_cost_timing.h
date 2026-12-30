// The scenes of render_cost_scenes.h in test_render_scene.cpp: what a frame of each may cost at most, counted, always;
// and with ADACPP_TEST_COST_FRAMES set, how long it takes. Included by that file alone, inside its namespace and below
// what this prints and waits with (print_frames, CostScene, TimedDevice).

// What a frame drew: counted by the renderer, by the GPU's culling, and from outside (wgpu_work.h).
struct SceneCounts {
    bool gpu_culled = false;
    uint32_t draws = 0, line_draws = 0;
    uint64_t triangles = 0, triangles_total = 0;
    uint64_t chunks = 0, chunks_far = 0, chunks_total = 0; // of 64 lines each
    uint64_t line_vertices = 0;

    uint64_t edges(uint64_t of_model) const { // drawn: a chunk is drawn whole
        return chunks ? chunks * 64 : line_draws ? of_model : 0;
    }
};

// The most a frame may draw. A renderer that needs more fails test_cost_scenes; one that needs less should lower it.
struct SceneBounds {
    uint32_t draws;
    uint64_t chunks;
    uint32_t vertices_an_edge;
};

struct SceneView {
    int scene;
    uint32_t width, height;
    bool moving; // along camera_at()'s path at one sample a pixel, as hosts draw while the camera turns; or at rest
    SceneBounds most = {}; // checked in every run of the test, where it is given
};

// Each scene at rest and moving. The two whose cost lies in how many pixels and samples their lines and faces cover, or
// in how much is hidden, at rest at a larger size too: at rest has four times the samples, so there size tells most.
// The one close up has few faces and lines however large the picture is, and the mixed one is bound by its vertices.
// The mixed scene is under the GPU culling's threshold. The CPU culls its edges in chunks too, to draw them as lines of
// 2 vertices; it has 4098 chunks. (Strips of 12 vertices an edge were drawn whole, as no chunk at all.)
const std::array<SceneView, 12> kSceneViews{{
    {0, 1920, 1080, false, {8, 5000, 2}},
    {0, 1920, 1080, true},
    {1, 1920, 1080, false, {8, 21400, 2}},
    {1, 1920, 1080, true},
    {1, 2736, 1824, false},
    {2, 1920, 1080, false, {8, 9500, 2}},
    {2, 1920, 1080, true},
    {2, 2736, 1824, false},
    {3, 1920, 1080, false, {6, 4300, 2}},
    {3, 1920, 1080, true},
    {4, 1920, 1080, false, {8, 27700, 2}},
    {4, 1920, 1080, true},
}};

std::string name_of(const cost_scenes::Scene &scene, const SceneView &view) {
    return std::string(scene.name) + ", " + std::to_string(view.width) + " x " + std::to_string(view.height) + ", " +
           (view.moving ? "moving" : "at rest");
}

// Whether ADACPP_TEST_ONLY_SCENES leaves the scene in.
bool is_wanted(const cost_scenes::Scene &scene) {
    const std::string only = env_text("ADACPP_TEST_ONLY_SCENES", "all");
    return only == "all" || std::string(scene.name).find(only) != std::string::npos;
}

// A colour target of any size on any device.
struct SceneTarget {
    TextureRef texture;
    TextureViewRef view;
    SceneTarget(WGPUDevice device, uint32_t width, uint32_t height) {
        WGPUTextureDescriptor d = WGPU_TEXTURE_DESCRIPTOR_INIT;
        d.size = {width, height, 1};
        d.format = OffscreenTarget::kFormat;
        d.usage = WGPUTextureUsage_RenderAttachment;
        texture.reset(wgpuDeviceCreateTexture(device, &d));
        view.reset(wgpuTextureCreateView(texture.get(), nullptr));
    }
};

// A renderer with one of the scenes loaded.
struct LoadedScene {
    const cost_scenes::Scene &scene;
    CostScene on;                           // the device's wait and callbacks
    int64_t before = wgpu_work::live_bytes; // held on the GPU when this was made
    Renderer r;
    GlbLoadResult loaded;

    LoadedScene(const cost_scenes::Scene &s, const CostScene &device)
        : scene(s), on(device), r(device.device, OffscreenTarget::kFormat) {
        r.set_background(10 / 255.0f, 20 / 255.0f, 30 / 255.0f);
    }
    void load(const Bytes &glb) {
        loaded = load_glb_span(r, glb.data(), glb.size(), cost_options());
    }
    void show_edges(bool shown) {
        for (const GlbGeometry &g : loaded.loaded)
            if (g.feature_edges) {
                InstanceDesc desc = r.instance_desc(g.instance);
                desc.flags = shown ? desc.flags & ~uint32_t(kHidden) : desc.flags | kHidden;
                r.set_instance(g.instance, desc);
            }
    }
    void draw(const SceneView &view, WGPUTextureView target, int step) {
        const cost_scenes::Camera from = view.moving ? cost_scenes::camera_at(scene, step) : scene.at_rest;
        const Camera camera = look_at(from.eye.data(), from.target.data(), {0, 0, 1}, from.fov_y_deg,
                                      float(view.width) / float(view.height), loaded.bounds);
        r.set_camera(camera.view.data(), camera.proj.data(), false);
        r.render(target, view.width, view.height);
        ++on.drawn;
    }
    // The vertices of the indirect draws wgpu_work::line_args holds, from the arguments the GPU drew them with.
    uint64_t indirect_vertices() {
        const std::vector<std::pair<WGPUBuffer, uint64_t>> draws = std::move(wgpu_work::line_args);
        wgpu_work::line_args.clear();
        if (draws.empty())
            return 0;
        WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
        d.size = draws.size() * 16;
        d.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead;
        const BufferRef copy(wgpuDeviceCreateBuffer(on.device, &d));
        const WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(on.device, nullptr);
        for (size_t i = 0; i < draws.size(); ++i)
            wgpuCommandEncoderCopyBufferToBuffer(encoder, draws[i].first, draws[i].second, copy.get(), i * 16, 16);
        const WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
        const WGPUQueue queue = wgpuDeviceGetQueue(on.device);
        wgpuQueueSubmit(queue, 1, &commands);
        wgpuQueueRelease(queue);
        wgpuCommandBufferRelease(commands);
        wgpuCommandEncoderRelease(encoder);
        int mapped = 0; // 1: it can be read, -1: it failed
        // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange): the mode is set below
        WGPUBufferMapCallbackInfo cb = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
        cb.mode = WGPUCallbackMode_AllowProcessEvents;
        cb.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void *out, void *) {
            *static_cast<int *>(out) = status == WGPUMapAsyncStatus_Success ? 1 : -1;
        };
        cb.userdata1 = &mapped;
        wgpuBufferMapAsync(copy.get(), WGPUMapMode_Read, 0, d.size, cb);
        while (!mapped)
            on.events();
        CHECK(mapped == 1);
        if (mapped != 1)
            return 0;
        uint64_t vertices = 0;
        const auto *args = static_cast<const uint32_t *>(wgpuBufferGetConstMappedRange(copy.get(), 0, d.size));
        for (size_t i = 0; i < draws.size(); ++i) // vertices, instances, the first of both
            vertices += uint64_t(args[i * 4]) * args[i * 4 + 1];
        wgpuBufferUnmap(copy.get());
        return vertices;
    }
    // Draws the view from `step` of its path and counts what that took.
    SceneCounts count(const SceneView &view, WGPUTextureView target, int step) {
        r.set_sample_count(view.moving ? 1 : Renderer::kSampleCount);
        wgpu_work::now = {};
        wgpu_work::line_args.clear();
        wgpu_work::keep_args = true;
        draw(view, target, step);
        wgpu_work::keep_args = false;
        const wgpu_work::Work work = wgpu_work::now;
        const uint64_t indirect = indirect_vertices();
        SceneCounts n;
        bool done = false;
        r.read_cull_stats([&](const RenderStats &st) {
            n.gpu_culled = st.gpu_culled;
            n.draws = st.draw_calls;
            n.triangles = st.triangles_drawn;
            n.triangles_total = st.triangles_total;
            n.chunks = st.line_chunks_drawn;
            n.chunks_far = st.line_chunks_far;
            n.chunks_total = st.line_chunks_total;
            n.line_vertices = st.line_vertices_drawn;
            done = true;
        });
        while (!done)
            on.events();
        n.line_draws = work.line_draws;
        if (wgpu_work::kCounted) {
            CHECK(work.draws == n.draws); // the renderer counts all it draws
            // What the edges were drawn with, not what the renderer says of it: it keeps that count apart.
            CHECK(!n.gpu_culled || n.line_vertices == indirect + work.line_vertices);
            n.line_vertices = indirect + work.line_vertices;
        }
        return n;
    }
};

void print_counts(const char *before, const std::string &name, const LoadedScene &s, const SceneCounts &n) {
    say("%s%s: %u draws", before, name.c_str(), n.draws);
    if (n.gpu_culled || wgpu_work::kCounted)
        say(", %llu line vertices for %llu of %llu edges", (unsigned long long) n.line_vertices,
            (unsigned long long) n.edges(s.loaded.feature_edges), (unsigned long long) s.loaded.feature_edges);
    say(", %llu of %llu line chunks (%llu far), %llu of %llu triangles, culled on the %s",
        (unsigned long long) n.chunks, (unsigned long long) n.chunks_total, (unsigned long long) n.chunks_far,
        (unsigned long long) n.triangles, (unsigned long long) n.triangles_total, n.gpu_culled ? "GPU" : "CPU");
    if (wgpu_work::kCounted)
        say(", %.1f MiB in buffers and textures", double(wgpu_work::live_bytes - s.before) / 1048576.0);
    say("\n");
}

// What of a frame is over its bounds, in words; empty: nothing.
std::string over(const SceneCounts &n, const SceneBounds &most, uint64_t edges_of_model) {
    std::string what;
    auto add = [&](const char *name, uint64_t got, uint64_t bound) {
        if (got > bound)
            what += std::string(what.empty() ? "" : ", ") + std::to_string(got) + " " + name + " (at most " +
                    std::to_string(bound) + ")";
    };
    add("draws", n.draws, most.draws);
    add("line chunks", n.chunks, most.chunks);
    if (n.gpu_culled || wgpu_work::kCounted)
        add("line vertices", n.line_vertices, n.edges(edges_of_model) * most.vertices_an_edge);
    return what;
}

// ---- The times, on request.

double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}

void print_each(const char *what, const std::vector<double> &values) {
    say("cost:   %s:", what);
    for (const double v : values)
        say(" %.3f", v);
    say("\n");
}

// Times that are few and each stand for much: in the words a start's times are printed with.
void print_runs(const std::string &name, const char *kind, const char *each, const std::vector<double> &ms) {
    if (ms.empty())
        return;
    say("cost: %s, %s: %d runs, median %.3f, lowest %.3f, highest %.3f ms\n", name.c_str(), kind, int(ms.size()),
        median_of(ms), *std::min_element(ms.begin(), ms.end()), *std::max_element(ms.begin(), ms.end()));
    print_each(each, ms);
}

// How much of each scene is measured, by its index: here is where to cut when it takes too long. In each of the two
// passes a view draws about rounds x (3 x frames + 8) + frames frames.
struct SceneRuns {
    int rounds; // at most, of each view
    int frames; // in a round, of each kind of measurement: 8 or 16, the first of the camera's path
    int loads;  // in the second pass, each a first frame timed; the first pass loads once
};
constexpr std::array<SceneRuns, cost_scenes::kScenes> kSceneRuns{{
    {8, 16, 3}, // short edges close up
    {8, 16, 3}, // dense lines far away
    {8, 16, 3}, // hidden lines behind plates
    {8, 16, 3}, // mixed parts
    {4, 16, 1}, // small parts far away
}};

// The times of the scenes in short, printed before all others: a report that holds only so much has every scene then.
// A row for each number, in the words of a frame's times, and with short names: what compares two builds pairs the
// rows by their names. The most telling come first: whole frames, then how long a model takes to show, then the edges'
// share. Over both times round.
struct Summary {
    struct View {
        std::string scene;
        const char *state = "";
        std::vector<FrameCost> whole, edges;
    };
    struct Load {
        std::string scene;
        std::vector<FrameCost> loading, first_frame; // the second includes the first, which does not wait for the GPU
    };
    std::array<View, std::size(kSceneViews)> views;
    std::array<Load, cost_scenes::kScenes> loads;

    void print() const {
        auto row = [](const std::string &scene, const std::string &what, const std::vector<FrameCost> &costs) {
            if (!costs.empty())
                print_times(scene.c_str(), what.c_str(), costs);
        };
        for (const View &v : views)
            row(v.scene, v.state, v.whole);
        for (const Load &l : loads) {
            row(l.scene, "first frame", l.first_frame);
        }
        // ONLY FOR MEASURING, to be taken back: without "loading" and "at rest, edges" (HeldLines::leave_out_times).
        for (const View &v : views)
            if (std::string(v.state) == "moving")
                row(v.scene, std::string(v.state) + ", edges", v.edges);
    }
};

// The first word of a scene's name.
std::string short_name(const cost_scenes::Scene &scene) {
    const std::string name = scene.name;
    return name.substr(0, name.find(' '));
}

void append(std::vector<FrameCost> &to, const std::vector<FrameCost> &more) {
    to.insert(to.end(), more.begin(), more.end());
}

// One view, in rounds, each of which runs the first `steps` of the camera's path through once for every kind of
// measurement, so that all kinds, and the edges shown and hidden, meet the same positions and the same state of the
// GPU:
//  - 8 frames submitted before each wait: a frame's share of the time;
//  - 4 submitted before each wait, the last one's passes timed on the GPU, which the three before it keep busy: with
//    the edges shown and hidden, in turns. Their difference is what the edges take, as they have no pass of their own.
void measure_view(LoadedScene &s, const SceneView &view, const std::string &name, int steps, int rounds, bool passes,
                  Summary::View &sum) {
    using Clock = std::chrono::steady_clock;
    const SceneTarget target(s.on.device, view.width, view.height);
    std::vector<FrameCost> untimed, timed[2]; // the edges hidden, shown
    uint64_t waiting = 0;                     // the frame, of those of the renderer's life, whose passes are awaited
    FrameCost *awaited = nullptr;
    for (std::vector<FrameCost> *v : {&untimed, &timed[0], &timed[1]})
        v->reserve(size_t(rounds) * steps); // `awaited` points into them

    // Frames `first` to `first + batch` of the path, waited for together.
    auto draw = [&](int first, int batch, bool time_last) {
        FrameCost cost;
        made = Made{};
        const auto t0 = Clock::now();
        for (int i = 0; i < batch; ++i) {
            if (time_last && i == batch - 1)
                s.r.set_gpu_timing(1);
            s.draw(view, target.view.get(), first + i);
        }
        const double rendered = ms_since(t0);
        s.on.wait();
        cost.ms = ms_since(t0);
        s.r.set_gpu_timing(0);
        cost.made = made;
        cost.submit_ms = made.submit_ms / batch;
        cost.encode_ms = (rendered - made.submit_ms) / batch;
        cost.wait_ms = (cost.ms - rendered) / batch;
        cost.ms /= batch;
        cost.draws = s.r.stats().draw_calls;
        // The passes timed in a batch come with the stats of the next.
        if (const RenderStats &st = s.r.stats(); awaited && st.gpu_timing_frame == waiting) {
            awaited->gpu_span_ms = st.gpu_span_ms;
            for (uint32_t p = 0; p < st.gpu_pass_count; ++p)
                awaited->passes.emplace_back(st.gpu_pass_names[p], st.gpu_pass_ms[p]);
        }
        awaited = nullptr;
        s.on.events();
        return cost;
    };

    s.r.set_sample_count(view.moving ? 1 : Renderer::kSampleCount);
    for (int i = 0; i < steps; i += 8)
        draw(i, 8, false);
    for (int round = 0; round < rounds; ++round) {
        for (int i = 0; i < steps; i += 8)
            untimed.push_back(draw(i, 8, false));
        for (const bool shown : {round % 2 == 0, round % 2 != 0}) {
            if (!passes)
                break;
            s.show_edges(shown);
            for (int i = 0; i < steps; i += 4) {
                timed[shown].push_back(draw(i, 4, true));
                awaited = &timed[shown].back();
                waiting = s.on.drawn;
            }
        }
        s.show_edges(true);
        // Not counted: the first frames after a change, up to the path's start; or one, for the last passes timed.
        const int settle = round + 1 < rounds ? 8 : 1;
        draw(steps - settle, settle, false);
    }

    auto print = [&](const std::string &what, const char *how, const std::vector<FrameCost> &costs) {
        print_frames(what.c_str(), how, costs);
        std::vector<double> medians;
        const size_t n = costs.size() / size_t(rounds);
        for (size_t at = 0; at < costs.size(); at += n) {
            std::vector<double> ms;
            for (size_t i = at; i < at + n; ++i)
                ms.push_back(costs[i].ms);
            medians.push_back(median_of(ms));
        }
        print_each("each round", medians);
    };
    print(name, "8 submitted before each wait", untimed);
    print_counts("cost:   a frame of ", name, s, s.count(view, target.view.get(), 0));
    append(sum.whole, passes ? timed[1] : untimed);
    if (!passes)
        return;
    const char *kind = "4 submitted before each wait, passes timed";
    print(name, kind, timed[1]);
    print(name + ", edges hidden", kind, timed[0]);
    std::vector<double> each[2], alone;
    std::vector<FrameCost> pairs; // a frame with the edges less the one without at the same place of the path
    for (int round = 0; round < rounds; ++round) {
        std::vector<double> ms[2], less;
        for (size_t i = size_t(round) * (steps / 4); i < size_t(round + 1) * (steps / 4); ++i) {
            const FrameCost &with = timed[1][i], &without = timed[0][i];
            if (with.passes.empty() || without.passes.empty())
                continue;
            ms[1].push_back(with.gpu_span_ms);
            ms[0].push_back(without.gpu_span_ms);
            less.push_back(with.gpu_span_ms - without.gpu_span_ms);
            pairs.emplace_back().ms = less.back();
        }
        if (less.empty())
            continue;
        each[0].push_back(median_of(ms[0]));
        each[1].push_back(median_of(ms[1]));
        alone.push_back(median_of(less));
    }
    append(sum.edges, pairs);
    print_each("on the GPU, each round", each[1]);
    print_each("on the GPU, edges hidden, each round", each[0]);
    if (!pairs.empty())
        print_spread(name.c_str(), "edges alone",
                     pairs); // in the words of a frame's times: each is a pair's difference
    print_each("edges alone on the GPU, each round", alone);
}

void measure_scenes(NativeDevice &dev, int frames) {
    held_lines.holding = true;
    Summary summary;
    const TimedDevice timed(backend_of(dev));
    const bool passes = timed.device != nullptr;
    if (!passes)
        say("cost: this adapter does not time passes\n");
    const CostScene device = passes ? CostScene{timed.device, timed.instance, nullptr, nullptr}
                                    : CostScene{dev.device(), nullptr, &dev, nullptr};
    {
        const Renderer pipelines(device.device, OffscreenTarget::kFormat); // keeps those made between the loads
        std::array<std::vector<double>, cost_scenes::kScenes> first;       // ms, of each load that is counted
        // All of it twice, one after the other: a GPU that warms up or changes its clock shows between the two.
        for (const char *again : {"", ", later"})
            for (int index = 0; index < cost_scenes::kScenes; ++index) {
                const auto begun = std::chrono::steady_clock::now();
                const cost_scenes::Scene scene = cost_scenes::make(index);
                if (!is_wanted(scene))
                    continue;
                // Says how far it got if it is killed. To stderr, and without a number: it is not one of the rows.
                std::fprintf(stderr, "progress: measuring %s%s\n", scene.name, again);
                const Bytes glb = cost_scenes::glb(scene);
                std::unique_ptr<LoadedScene> s;
                const bool later = *again != 0;
                // At most what kSceneRuns says, however many frames are asked for. Fewer asked for, as a software
                // adapter needs it: fewer rounds; under 16 frames, rounds of 8.
                const SceneRuns &runs = kSceneRuns[size_t(index)];
                const int steps = frames < 16 ? 8 : runs.frames;
                const int rounds = std::clamp(frames / steps, 1, runs.rounds);
                for (size_t at = 0; at < kSceneViews.size(); ++at) {
                    const SceneView &view = kSceneViews[at];
                    if (view.scene != index)
                        continue;
                    const std::string name = name_of(scene, view);
                    if (!s) {
                        // From the model handed over to its first frame drawn. The first time round counts only where
                        // a scene is loaded once each time: earlier scenes have made the pipelines by then.
                        const bool counts = later || runs.loads == 1;
                        const SceneTarget target(device.device, view.width, view.height);
                        for (int run = 0; run < (later ? runs.loads : 1); ++run) {
                            s.reset();
                            device.wait();
                            s = std::make_unique<LoadedScene>(scene, device);
                            const auto t0 = std::chrono::steady_clock::now();
                            s->load(glb);
                            const double loaded = ms_since(t0);
                            s->draw(view, target.view.get(), 0);
                            device.wait();
                            if (!counts)
                                continue;
                            first[index].push_back(ms_since(t0));
                            Summary::Load &load = summary.loads[size_t(index)];
                            load.scene = short_name(scene);
                            load.first_frame.emplace_back().ms = first[index].back();
                            load.loading.emplace_back().ms = loaded;
                        }
                        if (later)
                            print_runs(name, "first frame", "first frame, each run", first[index]);
                    }
                    Summary::View &sum = summary.views[at];
                    sum.scene = short_name(scene) + (view.height == 1080 ? "" : " " + std::to_string(view.height));
                    sum.state = view.moving ? "moving" : "at rest";
                    measure_view(*s, view, name + again, steps, rounds, passes, sum);
                }
                say("cost: %s%s: measured in %.1f s\n", scene.name, again, ms_since(begun) / 1000);
            }
    }
    device.wait();
    held_lines.holding = false;
    summary.print();
    held_lines.leave_out_times();
    held_lines.release();
}

// What a frame of each scene draws stays within its bounds; with the edges hidden, nothing of them is drawn. Counts
// alone, so it holds on any adapter. `frames` above 0: the scenes are timed too.
void test_cost_scenes(NativeDevice &dev, int frames) {
    int run = 0;
    for (int index = 0; index < cost_scenes::kScenes; ++index) {
        const cost_scenes::Scene scene = cost_scenes::make(index);
        if (!is_wanted(scene))
            continue;
        ++run;
        LoadedScene s(scene, CostScene{dev.device(), nullptr, &dev, nullptr});
        const Bytes glb = cost_scenes::glb(scene);
        // What a load holds at once, the file aside. The search for the edges needs several times what it finds, so
        // that has to be gone again before the triangles are copied for the GPU.
        const size_t before = heap_peak::now;
        heap_peak::restart();
        s.load(glb);
        const double heap = double(heap_peak::most - before) / double(glb.size());
        say("counted: %s: loading %.1f MiB took %.1f times that on the heap\n", scene.name,
            double(glb.size()) / (1 << 20), heap);
        CHECK(heap < 17.0); // 25 with them still there, in the scene that needs the most
        CHECK(s.loaded.triangles == scene.triangles());
        for (const SceneView &view : kSceneViews) {
            if (view.scene != index || view.most.draws == 0)
                continue;
            const std::string name = name_of(scene, view);
            const SceneTarget target(dev.device(), view.width, view.height);
            // The first frame, which finds what is hidden, has no edges; the second leaves that out.
            s.show_edges(false);
            const SceneCounts hidden = s.count(view, target.view.get(), 0);
            CHECK(hidden.line_vertices == 0 && hidden.line_draws == 0 && hidden.chunks == 0);
            s.show_edges(true);
            const SceneCounts n = s.count(view, target.view.get(), 0);
            print_counts("counted: ", name, s, n);
            CHECK(hidden.draws < n.draws);
            auto within = [&](const SceneCounts &counts) {
                const std::string what = over(counts, view.most, s.loaded.feature_edges);
                if (!what.empty())
                    std::fprintf(stderr, "  %s: %s\n", name.c_str(), what.c_str());
                return what.empty();
            };
            CHECK(within(n));
            CHECK(n.gpu_culled == (index != 3)); // both ways of culling are measured
            CHECK(!n.gpu_culled || n.chunks > 0);
            CHECK(!wgpu_work::kCounted || n.line_draws > 0);
            // The bounds are close: a draw, or a vertex for the edges drawn, more than allowed is seen.
            SceneCounts more = n;
            more.draws = view.most.draws + 1;
            CHECK(!over(more, view.most, s.loaded.feature_edges).empty());
            if (n.gpu_culled || wgpu_work::kCounted) {
                more = n;
                ++more.line_vertices;
                CHECK(!over(more, view.most, s.loaded.feature_edges).empty());
            }
        }
    }
    CHECK(run > 0); // a name that no scene has measures nothing
    if (frames > 0)
        measure_scenes(dev, frames);
}

// Which chunks of feature edges take the cheaper depth goes with the view, not with the picture's size: those left with
// the dearer one, worked out in every sample, were 7 times as many at 2736 x 1824 as at 1920 x 1080 while the limit was
// a fixed number of pixels. In pictures up to 1080 high it is.
void test_edge_lod_size(NativeDevice &dev) {
    const cost_scenes::Scene scene = cost_scenes::make(1);
    LoadedScene s(scene, CostScene{dev.device(), nullptr, &dev, nullptr});
    s.load(cost_scenes::glb(scene));
    auto count = [&](uint32_t width, uint32_t height) {
        const SceneView view{1, width, height, false};
        const SceneTarget target(dev.device(), width, height);
        s.count(view, target.view.get(), 0); // finds what is hidden
        return s.count(view, target.view.get(), 0);
    };
    auto near_chunks = [](const SceneCounts &n) { return n.chunks - n.chunks_far; };
    const SceneCounts small = count(960, 540), usual = count(1920, 1080), large = count(2736, 1824);
    std::printf("edge lod: %llu of %llu chunks near at 540 high, %llu of %llu at 1080, %llu of %llu at 1824\n",
                (unsigned long long) near_chunks(small), (unsigned long long) small.chunks,
                (unsigned long long) near_chunks(usual), (unsigned long long) usual.chunks,
                (unsigned long long) near_chunks(large), (unsigned long long) large.chunks);
    CHECK(small.gpu_culled && usual.gpu_culled && large.gpu_culled);
    CHECK(near_chunks(usual) > 100 && usual.chunks_far > 0);
    CHECK(near_chunks(large) <= near_chunks(usual) * 105 / 100);
    CHECK(near_chunks(small) < near_chunks(usual) / 2);
    // The two ends of the setting mean the same at any height: no chunk takes the cheaper depth, or all do but the few
    // whose sphere reaches the camera.
    for (const uint32_t height : {1080u, 1824u}) {
        s.r.set_edge_lod(0);
        const SceneCounts none = count(400, height);
        CHECK(none.chunks > 0 && none.chunks_far == 0);
        s.r.set_edge_lod(INFINITY);
        const SceneCounts all = count(400, height);
        CHECK(all.chunks > 1000 && near_chunks(all) <= all.chunks / 1000);
    }
}
