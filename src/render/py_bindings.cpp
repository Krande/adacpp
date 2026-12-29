// adacpp._render: the WebGPU renderer for Python, headless (wgpu-native). adapy wraps it
// (ada.visit.rendering.adacpp_offscreen) with camera presets and the GLB -> image entry points.
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include "glb_effects.h"
#include "glb_scene.h"
#include "native_device.h"
#include "overlay_json.h"
#include "renderer.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace adacpp::render {
namespace {

template <class T> using Array = nb::ndarray<const T, nb::c_contig, nb::device::cpu>;

// A numpy array that owns `data`; `columns` above 1 makes it (N, columns).
template <class T> nb::object owned_array(std::vector<T> data, size_t columns = 1) {
    auto *held = new std::vector<T>(std::move(data));
    nb::capsule owner(held, [](void *p) noexcept { delete static_cast<std::vector<T> *>(p); });
    if (columns > 1)
        return nb::cast(nb::ndarray<nb::numpy, T>(held->data(), {held->size() / columns, columns}, owner));
    return nb::cast(nb::ndarray<nb::numpy, T>(held->data(), {held->size()}, owner));
}

// One device, renderer and colour target: render() draws the scene and reads it back.
class OffscreenRenderer {
public:
    OffscreenRenderer(uint32_t width, uint32_t height, const std::string &backend)
        : device_(backend), renderer_(device_.device(), OffscreenTarget::kFormat),
          target_(std::make_unique<OffscreenTarget>(device_, width, height)) {
        renderer_.camera().set_viewport(width, height);
    }

    nb::dict adapter() const {
        const auto &i = device_.info();
        nb::dict d;
        d["vendor"] = i.vendor;
        d["architecture"] = i.architecture;
        d["device"] = i.device;
        d["description"] = i.description;
        d["backend"] = i.backend;
        return d;
    }

    void resize(uint32_t width, uint32_t height) {
        if (width != target_->width() || height != target_->height())
            target_ = std::make_unique<OffscreenTarget>(device_, width, height);
        renderer_.camera().set_viewport(width, height);
    }
    std::array<uint32_t, 2> size() const {
        return {target_->width(), target_->height()};
    }

    nb::dict load_glb(const std::string &path, bool y_up, float line_width, float member_width, float point_size,
                      std::optional<std::array<float, 4>> line_color, bool double_sided, float feature_edge_angle_deg,
                      bool section_caps, bool animations, std::array<double, 3> offset, bool effects,
                      bool effects_look) {
        GlbOptions o;
        o.y_up_to_z_up = y_up;
        o.line_width = line_width;
        o.member_width = member_width;
        o.point_size = point_size;
        if (line_color)
            o.line_color = *line_color;
        o.double_sided = double_sided;
        o.feature_edge_angle_deg = feature_edge_angle_deg;
        o.section_caps = section_caps;
        o.animations = animations;
        o.offset = offset;
        GlbLoadResult r;
        {
            nb::gil_scoped_release release;
            r = adacpp::render::load_glb(renderer_, path, o);
        }
        nb::dict d;
        // The GLB's "ada_effects" scene extras, with effects=True (and their post / environment with effects_look).
        if (effects)
            d["effects"] = effect_set(apply_glb_effects(renderer_, r, o, effects_look));
        last_objects_ = r.objects;
        d["geometries"] = r.geometries;
        d["instances"] = r.instances;
        d["vertices"] = r.vertices;
        d["triangles"] = r.triangles;
        d["segments"] = r.segments;
        d["feature_edges"] = r.feature_edges;
        d["bounds"] = r.bounds;
        // What was added, and the model's objects (GlbLoadResult::objects) as tables, row i being object i:
        // a pick's (instance, segment) names an object through that instance's "segment_objects".
        nb::list loaded;
        for (GlbGeometry &g : r.loaded) {
            nb::dict e;
            e["geometry"] = g.geometry;
            e["instance"] = g.instance;
            e["topology"] = uint32_t(g.topology);
            e["vertex_count"] = g.vertex_count;
            e["vertex_colors"] = g.vertex_colors;
            e["feature_edges"] = g.feature_edges;
            e["node"] = g.node; // the glTF node that places it when it is animated, else -1
            e["segment_objects"] = owned_array(std::move(g.segment_objects));
            loaded.append(e);
        }
        d["loaded"] = loaded;
        const size_t n = r.objects.size();
        std::vector<std::string> ids(n), names(n);
        std::vector<int32_t> parents(n);
        std::vector<float> bounds(n * 6);
        std::vector<uint32_t> triangles(n), offsets(n + 1, 0), segments;
        for (size_t i = 0; i < n; ++i) {
            GlbObject &o = r.objects[i];
            ids[i] = std::move(o.id);
            names[i] = std::move(o.name);
            parents[i] = o.parent;
            std::copy(o.bounds.begin(), o.bounds.end(), bounds.begin() + i * 6);
            triangles[i] = o.triangles;
            for (const auto &pair : o.segments)
                segments.insert(segments.end(), pair.begin(), pair.end());
            offsets[i + 1] = uint32_t(segments.size() / 2);
        }
        nb::dict objects;
        objects["ids"] = ids;
        objects["names"] = names;
        objects["parents"] = owned_array(std::move(parents));
        objects["bounds"] = owned_array(std::move(bounds), 6);
        objects["triangles"] = owned_array(std::move(triangles));
        objects["segment_offsets"] = owned_array(std::move(offsets));
        objects["segments"] = owned_array(std::move(segments), 2);
        d["objects"] = objects;
        d["node_objects"] = r.node_objects;
        d["extras"] = r.extras;
        d["ada_ext_data"] = r.ada_ext_data;
        // With animations=True: the GLB's animations, played with set_animation_time(animation_set, ...).
        nb::list clips;
        for (size_t i = 0; i < r.animations.count(); ++i) {
            nb::dict c;
            c["name"] = r.animations.name(i);
            c["duration"] = r.animations.duration(i);
            clips.append(c);
        }
        d["animations"] = clips;
        d["animated_nodes"] = owned_array(std::vector<int32_t>(r.animations.nodes()));
        if (r.animations.count() > 0) {
            d["animation_set"] = animation_sets_.size();
            animation_sets_.push_back(r.animations);
        } else {
            d["animation_set"] = nb::none();
        }
        return d;
    }

    const GlbAnimations &animation_set(size_t set) const {
        if (set >= animation_sets_.size())
            throw std::out_of_range("unknown animation set " + std::to_string(set));
        return animation_sets_[set];
    }
    // Pose what a load_glb(animations=True) kept apart: `animation` None = the rest pose.
    void set_animation_time(size_t set, std::optional<int> animation, float time) {
        animation_set(set).apply(renderer_, animation.value_or(-1), time);
    }
    // (N, 16): the world matrix (column-major) of each of the load's "animated_nodes" as last posed.
    nb::object animation_node_matrices(size_t set) const {
        const GlbAnimations &a = animation_set(set);
        std::vector<float> out;
        for (size_t i = 0; i < a.nodes().size(); ++i) {
            const auto m = a.node_matrix(i);
            out.insert(out.end(), m.begin(), m.end());
        }
        return owned_array(std::move(out), 16);
    }

    // One geometry + one instance of it; returns the instance id. `colors`: linear RGBA8 per vertex.
    // `depth_offset`: triangles drawn in front of coplanar faces (an overlay on a surface).
    // Lines: `distances` along the line per vertex, drawn dashed with `dash` / `gap` (same units) when dash > 0.
    uint32_t add_mesh(Array<float> positions, std::optional<Array<uint32_t>> indices,
                      std::optional<Array<float>> normals, std::optional<Array<uint8_t>> colors,
                      std::optional<Array<float>> morph, std::optional<Array<uint32_t>> segments,
                      const std::string &topology, std::array<float, 4> color, float metalness, float roughness,
                      bool specular, bool double_sided, bool unlit, float line_width, float morph_influence,
                      bool morph_relative, std::optional<Array<float>> model, bool depth_offset,
                      std::optional<Array<float>> distances, float dash, float gap, bool capped, bool on_top) {
        const size_t nv = positions.size() / 3;
        if (positions.size() % 3 != 0 || nv == 0)
            throw std::invalid_argument("positions: expected (N, 3) floats");
        auto check = [&](size_t got, size_t want, const char *what) {
            if (got != want)
                throw std::invalid_argument(std::string(what) + ": expected " + std::to_string(want) + " values, got " +
                                            std::to_string(got));
        };
        GeometryDesc gd;
        if (topology == "triangles")
            gd.topology = Topology::Triangles;
        else if (topology == "lines")
            gd.topology = Topology::Lines;
        else if (topology == "points")
            gd.topology = Topology::Points;
        else
            throw std::invalid_argument("topology must be 'triangles', 'lines' or 'points'");
        gd.positions = positions.data();
        gd.vertex_count = nv;
        if (normals) {
            check(normals->size(), nv * 3, "normals");
            gd.normals = normals->data();
        }
        if (colors) {
            check(colors->size(), nv * 4, "colors");
            gd.colors = reinterpret_cast<const uint32_t *>(colors->data()); // RGBA bytes = packed little-endian
        }
        if (morph) {
            check(morph->size(), nv * 3, "morph");
            gd.morph = morph->data();
        }
        if (indices) {
            gd.indices = indices->data();
            gd.index_count = indices->size();
        }
        if (segments) {
            if (segments->size() % 2 != 0)
                throw std::invalid_argument("segments: expected (S, 2) [start, count] pairs");
            gd.segments = segments->data();
            gd.segment_count = segments->size() / 2;
        }
        if (distances) {
            check(distances->size(), nv, "distances");
            gd.distances = distances->data();
        }
        uint32_t geom, inst;
        InstanceDesc d;
        {
            nb::gil_scoped_release release;
            geom = renderer_.add_geometry(gd);
            inst = renderer_.add_instance(geom);
        }
        geometry_of_[inst] = geom;
        d.color = color;
        d.metalness = metalness;
        d.roughness = roughness;
        d.specular = specular;
        d.line_width = line_width;
        d.dash = dash;
        d.gap = gap;
        d.morph_influence = morph_influence;
        d.flags |= kClipped; // cut by set_clip_planes, when any are set
        if (depth_offset)
            d.flags |= kDepthOffset;
        if (on_top)
            d.flags |= kOnTop; // drawn over the model, with no depth test
        if (capped)
            d.flags |= kCapped; // a closed solid: its cut is filled, with set_section_caps(True)
        if (gd.colors)
            d.flags |= kVertexColors;
        if (double_sided)
            d.flags |= kDoubleSided;
        if (unlit)
            d.flags |= kUnlit;
        if (morph_relative)
            d.flags |= kMorphRelative;
        if (color[3] < 1.0f)
            d.flags |= kTransparent;
        if (model) {
            check(model->size(), 16, "model");
            std::memcpy(d.model.data(), model->data(), 64);
        }
        renderer_.set_instance(inst, d);
        descs_[inst] = d;
        return inst;
    }

    void set_morph_influence(uint32_t instance, float influence) {
        InstanceDesc &d = desc(instance);
        d.morph_influence = influence;
        renderer_.set_instance(instance, d);
    }
    void set_visible(uint32_t instance, bool visible) {
        InstanceDesc &d = desc(instance);
        d.flags = visible ? (d.flags & ~uint32_t(kHidden)) : (d.flags | kHidden);
        renderer_.set_instance(instance, d);
    }
    void update_colors(uint32_t instance, Array<uint8_t> colors) {
        renderer_.update_colors(geometry(instance), reinterpret_cast<const uint32_t *>(colors.data()),
                                colors.size() / 4);
    }
    void update_morph(uint32_t instance, Array<float> morph) {
        renderer_.update_morph(geometry(instance), morph.data(), morph.size() / 3);
    }
    void remove(uint32_t instance) {
        const uint32_t geom = geometry(instance);
        renderer_.remove_instance(instance);
        renderer_.remove_geometry(geom);
        geometry_of_.erase(instance);
        descs_.erase(instance);
    }
    void clear() {
        renderer_.clear();
        geometry_of_.clear();
        descs_.clear();
        animation_sets_.clear();
        effect_sets_.clear();
        last_objects_.clear();
    }

    // Column-major 4x4s; `proj` in the OpenGL convention (clip z in [-1, 1]), as three.js builds it.
    void set_camera(Array<float> view, Array<float> proj, bool orthographic) {
        if (view.size() != 16 || proj.size() != 16)
            throw std::invalid_argument("view / proj: expected 16 floats each (column-major 4x4)");
        renderer_.set_camera(view.data(), proj.data(), orthographic);
        std::memcpy(view_, view.data(), sizeof(view_));
    }
    // The renderer's own camera; with set_camera_controlled(True) render() and pick() draw from it.
    CameraController &camera() {
        return renderer_.camera();
    }
    void set_camera_controlled(bool controlled) {
        renderer_.set_camera_controlled(controlled);
    }
    // The gizmo / legend drawn over every render (overlay_json.h for the spec); None removes it.
    void set_overlay(std::optional<std::string> spec_json) {
        overlay_.reset();
        if (spec_json)
            overlay_ = std::make_unique<Overlay>(overlay_from_json(*spec_json));
    }
    void set_background(float r, float g, float b, float a) {
        renderer_.set_background(r, g, b, a);
    }
    void set_lighting(float ambient, float headlight) {
        renderer_.set_lighting(ambient, headlight);
    }

    // Realistic visuals (effects.h): the keys of docs/render_effects.md, as JSON text.
    nb::dict apply_effects(const std::string &spec_json, bool apply_look) {
        static const std::array<double, 16> identity{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
        return effect_set(adacpp::render::apply_effects(
            renderer_, spec_json, last_objects_.empty() ? nullptr : &last_objects_, identity, apply_look));
    }
    void remove_effects(uint32_t set) {
        if (set >= effect_sets_.size())
            throw std::out_of_range("adacpp.render: unknown effect set " + std::to_string(set));
        adacpp::render::remove_effects(renderer_, effect_sets_[set]);
        effect_sets_[set] = EffectHandles{};
    }
    void set_post(const std::string &json) {
        renderer_.set_post(post_from_json(json));
    }
    void set_environment(const std::string &json) {
        renderer_.set_environment(environment_from_json(json));
    }
    void set_environment_hdr(const std::string &path) {
        std::ifstream f(path, std::ios::binary);
        if (!f)
            throw std::runtime_error("cannot open " + path);
        const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        renderer_.set_environment_hdr(bytes.data(), bytes.size());
    }
    void reset_environment_map() {
        renderer_.reset_environment_map();
    }
    void set_time(double seconds) {
        renderer_.set_time(seconds);
    }
    bool animating() const {
        return renderer_.animating();
    }
    void set_culling(bool frustum, bool cone, bool occlusion) {
        renderer_.set_culling(frustum, cone, occlusion);
    }
    void set_edge_lod(float far_radius_px) {
        renderer_.set_edge_lod(far_radius_px);
    }
    void set_edge_min_face(float min_face_px) {
        renderer_.set_edge_min_face(min_face_px);
    }
    // Section planes as (nx, ny, nz, constant) rows, three.js' Plane; they cut instances added with clipped=True.
    void set_clip_planes(Array<float> planes) {
        if (planes.size() % 4 != 0)
            throw std::invalid_argument("planes: expected (n, 4) floats");
        renderer_.set_clip_planes(planes.data(), planes.size() / 4);
    }
    void set_section_caps(bool enabled) {
        renderer_.set_section_caps(enabled);
    }
    void set_section_cap_color(float r, float g, float b, float a) {
        renderer_.set_section_cap_color(r, g, b, a);
    }
    // A texture (for sprites and quads) from (H, W, 4) uint8: sRGB-encoded, straight alpha, top row first.
    // `mipmaps` False: one level, for an image that is replaced often.
    using Pixels = nb::ndarray<const uint8_t, nb::shape<-1, -1, 4>, nb::c_contig, nb::device::cpu>;
    uint32_t add_texture(Pixels rgba, bool mipmaps) {
        return renderer_.add_texture(rgba.data(), uint32_t(rgba.shape(1)), uint32_t(rgba.shape(0)), mipmaps);
    }
    // New pixels for a texture: written in place when the size is the one it has.
    void update_texture(uint32_t texture, Pixels rgba) {
        renderer_.update_texture(texture, rgba.data(), uint32_t(rgba.shape(1)), uint32_t(rgba.shape(0)));
    }
    void remove_texture(uint32_t texture) {
        renderer_.remove_texture(texture);
    }
    // A textured quad in the world (Renderer QuadDesc): the unit square (x, y in [-0.5, 0.5], z = 0) placed
    // by `model` (16 floats, column-major), the texture's top row at y = +0.5. Returns the quad id.
    static QuadDesc quad_desc(std::optional<uint32_t> texture, std::optional<Array<float>> model,
                              std::array<float, 4> color, bool depth_test, bool clipped, bool nearest,
                              bool depth_offset, bool visible, float render_order) {
        QuadDesc d;
        d.texture = texture.value_or(kNoTexture);
        if (model) {
            if (model->size() != 16)
                throw std::invalid_argument("model: expected 16 floats (column-major 4x4)");
            std::memcpy(d.model.data(), model->data(), 64);
        }
        d.color = color;
        d.flags = (depth_test ? 0u : uint32_t(kOnTop)) | (clipped ? uint32_t(kClipped) : 0u) |
                  (nearest ? uint32_t(kNearest) : 0u) | (depth_offset ? uint32_t(kDepthOffset) : 0u) |
                  (visible ? 0u : uint32_t(kHidden));
        d.render_order = render_order;
        return d;
    }
    uint32_t add_quad(std::optional<uint32_t> texture, std::optional<Array<float>> model, std::array<float, 4> color,
                      bool depth_test, bool clipped, bool nearest, bool depth_offset, bool visible,
                      float render_order) {
        const QuadDesc d =
            quad_desc(texture, model, color, depth_test, clipped, nearest, depth_offset, visible, render_order);
        const uint32_t id = renderer_.add_quad();
        renderer_.set_quad(id, d);
        return id;
    }
    void set_quad(uint32_t quad, std::optional<uint32_t> texture, std::optional<Array<float>> model,
                  std::array<float, 4> color, bool depth_test, bool clipped, bool nearest, bool depth_offset,
                  bool visible, float render_order) {
        renderer_.set_quad(
            quad, quad_desc(texture, model, color, depth_test, clipped, nearest, depth_offset, visible, render_order));
    }
    void remove_quad(uint32_t quad) {
        renderer_.remove_quad(quad);
    }
    // A camera-facing quad (three.js' Sprite); `texture` None draws the plain tint. Returns the sprite id.
    uint32_t add_sprite(std::optional<uint32_t> texture, std::array<float, 3> position, std::array<float, 2> scale,
                        std::array<float, 2> center, float rotation, std::array<float, 4> color, bool size_attenuation,
                        bool depth_test, bool clipped, float render_order) {
        SpriteDesc d;
        d.texture = texture.value_or(kNoTexture);
        d.position = position;
        d.scale = scale;
        d.center = center;
        d.rotation = rotation;
        d.color = color;
        d.flags = (size_attenuation ? kSpriteSizeAttenuation : 0u) | (depth_test ? kSpriteDepthTest : 0u) |
                  (clipped ? kSpriteClipped : 0u);
        d.render_order = render_order;
        const uint32_t id = renderer_.add_sprite();
        renderer_.set_sprite(id, d);
        return id;
    }
    void remove_sprite(uint32_t sprite) {
        renderer_.remove_sprite(sprite);
    }
    std::array<float, 6> bounds() const {
        return renderer_.bounds();
    }

    // (H, W, 4) uint8, top row first.
    nb::ndarray<nb::numpy, uint8_t, nb::shape<-1, -1, 4>> render() {
        std::vector<uint8_t> rgba;
        {
            nb::gil_scoped_release release;
            renderer_.render(target_->view(), target_->width(), target_->height());
            if (renderer_.camera_controlled()) // the gizmo turns with the camera that drew the frame
                std::memcpy(view_, renderer_.camera().view().data(), sizeof(view_));
            rgba = target_->read_rgba();
            if (overlay_)
                draw_overlay(rgba.data(), target_->width(), target_->height(), view_, *overlay_);
        }
        auto *data = new std::vector<uint8_t>(std::move(rgba));
        nb::capsule owner(data, [](void *p) noexcept { delete static_cast<std::vector<uint8_t> *>(p); });
        return nb::ndarray<nb::numpy, uint8_t, nb::shape<-1, -1, 4>>(data->data(),
                                                                     {target_->height(), target_->width(), 4}, owner);
    }

    nb::bytes render_png() {
        std::string png;
        {
            nb::gil_scoped_release release;
            renderer_.render(target_->view(), target_->width(), target_->height());
            if (renderer_.camera_controlled()) // the gizmo turns with the camera that drew the frame
                std::memcpy(view_, renderer_.camera().view().data(), sizeof(view_));
            auto rgba = target_->read_rgba();
            if (overlay_)
                draw_overlay(rgba.data(), target_->width(), target_->height(), view_, *overlay_);
            stbi_write_png_to_func(
                [](void *ctx, void *data, int n) {
                    static_cast<std::string *>(ctx)->append(static_cast<const char *>(data), size_t(n));
                },
                &png, int(target_->width()), int(target_->height()), 4, rgba.data(), int(target_->width() * 4));
        }
        return nb::bytes(png.data(), png.size());
    }

    nb::dict pick(uint32_t x, uint32_t y) {
        PickResult hit;
        {
            nb::gil_scoped_release release;
            bool done = false;
            renderer_.pick(x, y, target_->width(), target_->height(), [&](const PickResult &r) {
                hit = r;
                done = true;
            });
            while (!done)
                device_.process_events();
        }
        nb::dict d;
        d["hit"] = hit.hit;
        d["instance"] = hit.instance;
        d["segment"] = hit.segment;
        d["triangle"] = hit.triangle;
        d["topology"] = hit.topology; // 0 a triangle, 2 a point (its index is in "triangle")
        d["world"] = std::array<float, 3>{hit.world[0], hit.world[1], hit.world[2]};
        // The hit triangle's corner and the point on its sides nearest to "world" (a point: the point itself).
        d["vertex"] = std::array<float, 3>{hit.vertex[0], hit.vertex[1], hit.vertex[2]};
        d["edge"] = std::array<float, 3>{hit.edge[0], hit.edge[1], hit.edge[2]};
        return d;
    }

    // The last frame's stats, with the GPU culling counts read back.
    nb::dict stats() {
        RenderStats s;
        {
            nb::gil_scoped_release release;
            bool done = false;
            renderer_.read_cull_stats([&](const RenderStats &r) {
                s = r;
                done = true;
            });
            while (!done)
                device_.process_events();
        }
        nb::dict d;
        d["geometries"] = s.geometries;
        d["instances"] = s.instances;
        d["clusters_total"] = s.clusters_total;
        d["clusters_drawn"] = s.clusters_drawn;
        d["clusters_occluded"] = s.clusters_occluded;
        d["line_chunks_total"] = s.line_chunks_total;
        d["line_chunks_drawn"] = s.line_chunks_drawn;
        d["line_chunks_far"] = s.line_chunks_far;
        d["line_vertices_drawn"] = s.line_vertices_drawn;
        d["triangles_total"] = s.triangles_total;
        d["triangles_drawn"] = s.triangles_drawn;
        d["draw_calls"] = s.draw_calls;
        d["gpu_culled"] = s.gpu_culled;
        return d;
    }

private:
    uint32_t geometry(uint32_t instance) const {
        auto it = geometry_of_.find(instance);
        if (it == geometry_of_.end())
            throw std::out_of_range("unknown instance " + std::to_string(instance) + " (not added with add_mesh)");
        return it->second;
    }
    InstanceDesc &desc(uint32_t instance) {
        auto it = descs_.find(instance);
        if (it == descs_.end())
            throw std::out_of_range("unknown instance " + std::to_string(instance) + " (not added with add_mesh)");
        return it->second;
    }

    nb::dict effect_set(EffectHandles h) {
        uint32_t set = uint32_t(effect_sets_.size());
        for (uint32_t i = 0; i < effect_sets_.size(); ++i)
            if (effect_sets_[i].lights.empty() && effect_sets_[i].emitters.empty() && effect_sets_[i].ramps.empty()) {
                set = i;
                break;
            }
        if (set == effect_sets_.size())
            effect_sets_.emplace_back();
        nb::dict d;
        d["set"] = set;
        d["lights"] = h.lights;
        d["emitters"] = h.emitters;
        d["ramps"] = h.ramps;
        d["unresolved"] = h.unresolved;
        effect_sets_[set] = std::move(h);
        return d;
    }

    NativeDevice device_;
    Renderer renderer_;
    std::vector<EffectHandles> effect_sets_;
    std::vector<GlbObject> last_objects_; // what apply_effects' emissive targets name
    std::unique_ptr<OffscreenTarget> target_;
    std::map<uint32_t, uint32_t> geometry_of_;
    std::map<uint32_t, InstanceDesc> descs_;
    std::vector<GlbAnimations> animation_sets_; // one per load_glb that found animations
    float view_[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    std::unique_ptr<Overlay> overlay_;
};

// A recursive mutex that serves threads in the order they came. With std::recursive_mutex a loop of long calls takes
// it again before a waiting thread has woken up, and that thread can wait for seconds.
class CallMutex {
public:
    bool try_lock() {
        const std::lock_guard state(state_);
        if (owner_ != std::this_thread::get_id()) {
            if (next_ != serving_)
                return false;
            ++next_;
            owner_ = std::this_thread::get_id();
        }
        ++depth_;
        return true;
    }
    void lock() {
        std::unique_lock state(state_);
        if (owner_ != std::this_thread::get_id()) {
            const uint64_t ticket = next_++;
            turn_.wait(state, [&] { return ticket == serving_; });
            owner_ = std::this_thread::get_id();
        }
        ++depth_;
    }
    void unlock() {
        const std::lock_guard state(state_);
        if (--depth_ > 0)
            return;
        owner_ = std::thread::id();
        if (++serving_ != next_)
            turn_.notify_all();
    }

private:
    std::mutex state_; // of the members below; held for a few instructions only, never while waiting
    std::condition_variable turn_;
    uint64_t next_ = 0, serving_ = 0; // tickets: equal when nobody holds or waits for the mutex
    std::thread::id owner_;
    uint32_t depth_ = 0;
};

// Holds the mutex of one call from Python (none: no lock). Several methods release the GIL while they hold it, so
// a thread must never wait for it with the GIL: the holder needs the GIL to finish. Recursive, because Python code
// that runs inside a call (a finalizer, when the garbage collector starts there) may call the same renderer.
class CallGuard {
public:
    explicit CallGuard(CallMutex *mutex) {
        if (!mutex)
            return;
        lock_ = std::unique_lock(*mutex, std::try_to_lock);
        if (!lock_.owns_lock()) {
            nb::gil_scoped_release release;
            lock_.lock();
        }
    }

private:
    std::unique_lock<CallMutex> lock_;
};

// What Python holds: the object with the mutex its calls take. The classes are bound to these and not to the objects
// themselves, so a method bound without guarded() does not compile, and a function that takes the object refuses it.
struct CameraHost {
    CameraHost() : own(std::make_unique<CameraController>()), object(*own) {}
    CameraHost(CameraController &camera, CallMutex &renderer_mutex) : object(camera), mutex(&renderer_mutex) {}

    std::unique_ptr<CameraController> own; // null for a renderer's camera
    CameraController &object;
    CallMutex *mutex = nullptr; // none for a camera of its own: its methods keep the GIL
};
struct RendererHost {
    RendererHost(uint32_t width, uint32_t height, const std::string &backend)
        : object(width, height, backend), camera(object.camera(), call_mutex) {}

    CallMutex call_mutex;
    OffscreenRenderer object;
    CallMutex *mutex = &call_mutex;
    CameraHost camera;
};
template <class T>
using HostOf = std::conditional_t<std::is_same_v<std::remove_const_t<T>, CameraController>, CameraHost, RendererHost>;

// The method (or a function that takes the object first) as Python calls it: under the object's mutex from start to
// end. The result is a copy, never a reference to what the mutex protects.
template <class T, class R, class... Args, class F> auto guarded_call(F f) {
    return [f](HostOf<T> &host, Args... args) -> std::decay_t<R> {
        const CallGuard guard(host.mutex);
        return std::invoke(f, host.object, std::forward<Args>(args)...);
    };
}
template <class T, class R, class... Args> auto guarded(R (T::*f)(Args...)) {
    return guarded_call<T, R, Args...>(f);
}
template <class T, class R, class... Args> auto guarded(R (T::*f)(Args...) const) {
    return guarded_call<T, R, Args...>(f);
}
template <class T, class R, class... Args> auto guarded(R (*f)(T &, Args...)) {
    return guarded_call<T, R, Args...>(f);
}

} // namespace
} // namespace adacpp::render

NB_MODULE(_render, m) {
    using adacpp::render::CameraController;
    using adacpp::render::CameraHost;
    using adacpp::render::CameraPose;
    using adacpp::render::guarded;
    using adacpp::render::OffscreenRenderer;
    using adacpp::render::RendererHost;
    using adacpp::render::UpAxis;
    m.doc() = "adacpp WebGPU renderer, headless (wgpu-native)";
    m.def(
        "glb_bounds",
        [](nb::bytes glb, bool y_up) {
            const auto *p = static_cast<const unsigned char *>(glb.data());
            return adacpp::render::glb_bounds_bytes(std::vector<unsigned char>(p, p + glb.size()), y_up);
        },
        "glb"_a, "y_up"_a = false,
        "World box (min xyz, max xyz) of a GLB's bytes, in double, as load_glb places it with no offset, "
        "without loading it; min > max when nothing is drawable.");
    // camera_controller.h, method for method: angles in degrees, pixels x right / y down from the top-left.
    nb::class_<CameraHost>(m, "CameraController")
        .def(nb::init<>())
        .def("set_viewport", guarded(&CameraController::set_viewport), "width"_a, "height"_a)
        .def_prop_ro("aspect", guarded(&CameraController::aspect))
        .def_prop_rw("up_axis",
                     guarded(+[](const CameraController &c) { return c.up_axis() == UpAxis::Y ? "y" : "z"; }),
                     guarded(+[](CameraController &c, const std::string &axis) {
                         if (axis != "z" && axis != "y")
                             throw std::invalid_argument("up_axis must be 'z' or 'y'");
                         c.set_up_axis(axis == "y" ? UpAxis::Y : UpAxis::Z);
                     }))
        .def_prop_rw("fov", guarded(&CameraController::fov), guarded(&CameraController::set_fov))
        .def_prop_rw("orthographic", guarded(&CameraController::orthographic),
                     guarded(&CameraController::set_orthographic))
        .def("set_scene_bounds", guarded(&CameraController::set_scene_bounds), "bounds"_a)
        .def("set_clip_range", guarded(&CameraController::set_clip_range), "near"_a, "far"_a,
             "Near and far planes for the projection to use as they are; (0, 0) = the automatic ones (the default).")
        .def_prop_ro("clip_range", guarded(&CameraController::clip_range), "(near, far) the projection uses now.")
        .def("orbit", guarded(&CameraController::orbit), "dx"_a, "dy"_a)
        .def("pan", guarded(&CameraController::pan), "dx"_a, "dy"_a)
        .def("zoom", guarded(&CameraController::zoom), "factor"_a, "Below 1 moves in, above 1 moves out.")
        .def("zoom_at", guarded(&CameraController::zoom_at), "factor"_a, "x"_a, "y"_a)
        .def("roll", guarded(&CameraController::roll), "angle_deg"_a)
        .def("fit",
             guarded(+[](CameraController &c, const std::array<float, 6> &bounds, double margin, double seconds,
                         std::optional<double> aspect) {
                 if (aspect)
                     c.fit_aspect(bounds, *aspect, margin, seconds);
                 else
                     c.fit(bounds, margin, seconds);
             }),
             "bounds"_a, "margin"_a = CameraController::kDefaultFitMargin, "seconds"_a = 0.0, "aspect"_a = nb::none(),
             "Frame the box (min xyz, max xyz) for the viewport's aspect, or the one given.")
        .def("set_view", guarded(&CameraController::set_view), "name"_a, "seconds"_a = 0.0,
             "'top', 'bottom', 'front', 'back', 'left', 'right' or 'iso'; False for any other name.")
        .def("set_orientation", guarded(&CameraController::set_orientation), "azimuth_deg"_a, "elevation_deg"_a,
             "roll_deg"_a = 0.0, "seconds"_a = 0.0)
        .def("set_pose",
             guarded(+[](CameraController &c, std::array<double, 3> eye, std::array<double, 3> target,
                         std::array<double, 3> up, double fov_deg, bool orthographic, double ortho_height,
                         double seconds) {
                 c.set_pose(CameraPose{eye, target, up, fov_deg, orthographic, ortho_height}, seconds);
             }),
             "eye"_a, "target"_a, "up"_a = std::array<double, 3>{0, 0, 1}, "fov_deg"_a = 45.0, "orthographic"_a = false,
             "ortho_height"_a = 0.0, "seconds"_a = 0.0)
        .def("pose", guarded(+[](const CameraController &c) {
                 const CameraPose p = c.pose();
                 nb::dict d;
                 d["eye"] = p.eye;
                 d["target"] = p.target;
                 d["up"] = p.up;
                 d["fov_deg"] = p.fov_deg;
                 d["orthographic"] = p.orthographic;
                 d["ortho_height"] = p.ortho_height;
                 return d;
             }))
        .def("set_orbit_pivot", guarded(&CameraController::set_orbit_pivot), "point"_a)
        .def("clear_orbit_pivot", guarded(&CameraController::clear_orbit_pivot))
        .def("set_damping", guarded(&CameraController::set_damping), "inertia"_a)
        .def("update", guarded(&CameraController::update), "dt"_a,
             "Advance a transition and the damping by dt seconds; True while the camera is still moving.")
        .def_prop_ro("moving", guarded(&CameraController::moving))
        .def("view", guarded(&CameraController::view), "Column-major 4x4 as 16 floats.")
        .def("projection", guarded(&CameraController::projection), "aspect"_a,
             "Column-major 4x4 as 16 floats, OpenGL clip space (what set_camera takes).")
        .def_prop_ro("target", guarded(&CameraController::target))
        .def_prop_ro("azimuth", guarded(&CameraController::azimuth))
        .def_prop_ro("elevation", guarded(&CameraController::elevation))
        .def_prop_ro("roll_angle", guarded(&CameraController::roll_angle))
        .def_prop_ro("distance", guarded(&CameraController::distance))
        .def_prop_ro("ortho_height", guarded(&CameraController::ortho_height));
    nb::class_<RendererHost>(
        m, "OffscreenRenderer",
        "Draws a scene into an image, headless. Several threads may use one renderer: its calls, and those "
        "on its `camera`, run one after another. A sequence of calls is not one step: another "
        "thread's calls can come between them. Different renderers draw at the same time.")
        .def(nb::init<uint32_t, uint32_t, const std::string &>(), "width"_a, "height"_a, "backend"_a = "auto")
        .def_prop_ro("adapter", guarded(&OffscreenRenderer::adapter))
        .def_prop_ro("size", guarded(&OffscreenRenderer::size))
        .def("resize", guarded(&OffscreenRenderer::resize), "width"_a, "height"_a)
        .def("load_glb", guarded(&OffscreenRenderer::load_glb), "path"_a, "y_up"_a = false, "line_width"_a = 1.0f,
             "member_width"_a = 1.0f, "point_size"_a = 1.0f, "line_color"_a = nb::none(), "double_sided"_a = false,
             "feature_edge_angle_deg"_a = 0.0f, "section_caps"_a = false, "animations"_a = false,
             "offset"_a = std::array<double, 3>{0, 0, 0}, "effects"_a = false, "effects_look"_a = false,
             "offset: added to every world position in double before it is a float (after y_up, so z-up); "
             "bounds, positions and matrices include it. effects: add the GLB's \"ada_effects\" scene extras "
             "(point lights, emitters, emissive ramps; see apply_effects), effects_look: and its post / environment.")
        .def("apply_effects", guarded(&OffscreenRenderer::apply_effects), "spec_json"_a, "apply_look"_a = true,
             "Add an effects description (JSON text: lights, emitters, emissive ramps on the last GLB's object ids, "
             "post, environment). Returns {set, lights, emitters, ramps, unresolved}; remove_effects(set) undoes it.")
        .def("remove_effects", guarded(&OffscreenRenderer::remove_effects), "set"_a)
        .def("set_post", guarded(&OffscreenRenderer::set_post), "settings_json"_a,
             "HDR target, tone mapping, exposure and bloom: {hdr, toneMapping, exposure, bloom, bloomThreshold, "
             "bloomKnee, bloomStrength, bloomRadius}; {} is everything off.")
        .def("set_environment", guarded(&OffscreenRenderer::set_environment), "settings_json"_a,
             "Image-based lighting: {enabled, intensity, rotation, up}.")
        .def("set_environment_hdr", guarded(&OffscreenRenderer::set_environment_hdr), "path"_a,
             "An equirectangular Radiance .hdr image to light with (else the procedural studio).")
        .def("reset_environment_map", guarded(&OffscreenRenderer::reset_environment_map))
        .def("set_time", guarded(&OffscreenRenderer::set_time), "seconds"_a,
             "The clock of flicker, emissive ramps and particles.")
        .def("animating", guarded(&OffscreenRenderer::animating))
        .def("set_animation_time", guarded(&OffscreenRenderer::set_animation_time), "animation_set"_a,
             "animation"_a.none(), "time"_a,
             "Pose what load_glb(animations=True) kept apart: animation index (None = the rest pose) at time "
             "seconds, held at the first / last keyframe outside the animation. `animation_set` is the load's.")
        .def("animation_node_matrices", guarded(&OffscreenRenderer::animation_node_matrices), "animation_set"_a,
             "(N, 16) world matrices (column-major) of the load's animated_nodes, as last posed.")
        .def("add_mesh", guarded(&OffscreenRenderer::add_mesh), "positions"_a, "indices"_a = nb::none(),
             "normals"_a = nb::none(), "colors"_a = nb::none(), "morph"_a = nb::none(), "segments"_a = nb::none(),
             "topology"_a = "triangles", "color"_a = std::array<float, 4>{1, 1, 1, 1}, "metalness"_a = 0.0f,
             "roughness"_a = 1.0f, "specular"_a = true, "double_sided"_a = false, "unlit"_a = false,
             "line_width"_a = 1.0f, "morph_influence"_a = 0.0f, "morph_relative"_a = true, "model"_a = nb::none(),
             "depth_offset"_a = false, "distances"_a = nb::none(), "dash"_a = 0.0f, "gap"_a = 0.0f, "capped"_a = false,
             "on_top"_a = false)
        .def("set_morph_influence", guarded(&OffscreenRenderer::set_morph_influence), "instance"_a, "influence"_a)
        .def("set_visible", guarded(&OffscreenRenderer::set_visible), "instance"_a, "visible"_a)
        .def("update_colors", guarded(&OffscreenRenderer::update_colors), "instance"_a, "colors"_a)
        .def("update_morph", guarded(&OffscreenRenderer::update_morph), "instance"_a, "morph"_a)
        .def("remove", guarded(&OffscreenRenderer::remove), "instance"_a)
        .def("clear", guarded(&OffscreenRenderer::clear))
        .def("set_camera", guarded(&OffscreenRenderer::set_camera), "view"_a, "proj"_a, "orthographic"_a = false)
        .def_prop_ro(
            "camera", [](RendererHost &r) -> CameraHost & { return r.camera; }, nb::rv_policy::reference_internal,
            "The renderer's own CameraController.")
        .def("set_camera_controlled", guarded(&OffscreenRenderer::set_camera_controlled), "controlled"_a,
             "Draw and pick from `camera` instead of set_camera()'s matrices.")
        .def("set_overlay", guarded(&OffscreenRenderer::set_overlay), "spec_json"_a.none(),
             "Gizmo / colour legend drawn over every render: a JSON spec (see adacpp src/render/overlay_json.h), "
             "or None.")
        .def("set_background", guarded(&OffscreenRenderer::set_background), "r"_a, "g"_a, "b"_a, "a"_a = 1.0f)
        .def("set_lighting", guarded(&OffscreenRenderer::set_lighting), "ambient"_a, "headlight"_a)
        .def("set_culling", guarded(&OffscreenRenderer::set_culling), "frustum"_a = true, "cone"_a = true,
             "occlusion"_a = true)
        .def(
            "set_edge_lod", guarded(&OffscreenRenderer::set_edge_lod), "far_radius_px"_a,
            "Where the GPU culls, feature edges in chunks under this radius in pixels take a cheaper depth (0: never). "
            "In pictures over 1080 pixels high the radius grows with the height.")
        .def("set_edge_min_face", guarded(&OffscreenRenderer::set_edge_min_face), "min_face_px"_a,
             "Feature edges whose smooth faces are under this many pixels wide are left out, and those of faces up to "
             "5 times as wide fade; those of a part that stands clear of the next fade only where the two all but "
             "touch on screen (0: all are drawn whole).")
        .def("set_clip_planes", guarded(&OffscreenRenderer::set_clip_planes), "planes"_a)
        .def("set_section_caps", guarded(&OffscreenRenderer::set_section_caps), "enabled"_a,
             "Fill the cut through meshes added with capped=True (closed solids) on every clip plane.")
        .def("set_section_cap_color", guarded(&OffscreenRenderer::set_section_cap_color), "r"_a, "g"_a, "b"_a,
             "a"_a = 1.0f, "One linear RGB colour for every cap; a = 0 gives each cap its mesh's base colour.")
        .def("add_texture", guarded(&OffscreenRenderer::add_texture), "rgba"_a, "mipmaps"_a = true,
             "A texture for sprites and quads from (H, W, 4) uint8: sRGB-encoded, straight alpha, top row first. "
             "mipmaps=False keeps one level: for an image that is replaced often.")
        .def("update_texture", guarded(&OffscreenRenderer::update_texture), "texture"_a, "rgba"_a,
             "New pixels for a texture; written in place when the size is unchanged.")
        .def("remove_texture", guarded(&OffscreenRenderer::remove_texture), "texture"_a)
        .def("add_quad", guarded(&OffscreenRenderer::add_quad), "texture"_a = nb::none(), "model"_a = nb::none(),
             "color"_a = std::array<float, 4>{1, 1, 1, 1}, "depth_test"_a = true, "clipped"_a = false,
             "nearest"_a = false, "depth_offset"_a = false, "visible"_a = true, "render_order"_a = 0.0f,
             "A textured quad in the world, unlit and never picked: the unit square (x, y in [-0.5, 0.5], z = 0) "
             "placed by `model` (16 floats, column-major), the texture's top row at y = +0.5. `color` tints it "
             "(linear rgb, alpha = opacity); depth_test=False draws it over the model. Returns the quad id.")
        .def("set_quad", guarded(&OffscreenRenderer::set_quad), "quad"_a, "texture"_a = nb::none(),
             "model"_a = nb::none(), "color"_a = std::array<float, 4>{1, 1, 1, 1}, "depth_test"_a = true,
             "clipped"_a = false, "nearest"_a = false, "depth_offset"_a = false, "visible"_a = true,
             "render_order"_a = 0.0f)
        .def("remove_quad", guarded(&OffscreenRenderer::remove_quad), "quad"_a)
        .def("add_sprite", guarded(&OffscreenRenderer::add_sprite), "texture"_a = nb::none(),
             "position"_a = std::array<float, 3>{0, 0, 0}, "scale"_a = std::array<float, 2>{1, 1},
             "center"_a = std::array<float, 2>{0.5f, 0.5f}, "rotation"_a = 0.0f,
             "color"_a = std::array<float, 4>{1, 1, 1, 1}, "size_attenuation"_a = true, "depth_test"_a = true,
             "clipped"_a = false, "render_order"_a = 0.0f)
        .def("remove_sprite", guarded(&OffscreenRenderer::remove_sprite), "sprite"_a)
        .def("bounds", guarded(&OffscreenRenderer::bounds))
        .def("render", guarded(&OffscreenRenderer::render))
        .def("render_png", guarded(&OffscreenRenderer::render_png))
        .def("pick", guarded(&OffscreenRenderer::pick), "x"_a, "y"_a)
        .def("stats", guarded(&OffscreenRenderer::stats));
}
