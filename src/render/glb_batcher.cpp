#include "glb_batcher.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <exception>
#include <string>
#include <system_error>
#ifndef __EMSCRIPTEN__
#include <thread>
#endif
#include <utility>

#include "glb_parse.h"

namespace adacpp::render {

namespace detail {

namespace {

uint32_t pack_rgba8(const float *c) {
    auto q = [](float v) { return uint32_t(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f)); };
    return q(c[0]) | (q(c[1]) << 8) | (q(c[2]) << 16) | (q(c[3]) << 24);
}

InstanceDesc material_desc(const tinygltf::Model &model, int material, bool vertex_colors) {
    InstanceDesc idesc;
    idesc.flags |= kClipped; // a loaded model is cut by the section planes, when any are set
    // Faces sit just behind the GLB's own edge lines, so those draw cleanly on them (triangles only).
    idesc.flags |= kDepthBack;
    if (vertex_colors)
        idesc.flags |= kVertexColors;
    // No material: glTF's default material, as three.js' GLTFLoader builds it (metallic 1, roughness 1).
    idesc.metalness = 1.0f;
    idesc.roughness = 1.0f;
    if (material >= 0) {
        const auto &mat = model.materials.at(material);
        const auto &f = mat.pbrMetallicRoughness.baseColorFactor;
        for (int i = 0; i < 4 && i < int(f.size()); ++i)
            idesc.color[i] = float(f[i]);
        // glTF defaults (metallic 1, roughness 1) are what three.js' GLTFLoader uses too.
        idesc.metalness = float(mat.pbrMetallicRoughness.metallicFactor);
        idesc.roughness = float(mat.pbrMetallicRoughness.roughnessFactor);
        if (mat.doubleSided)
            idesc.flags |= kDoubleSided;
        if (mat.alphaMode == "BLEND" && idesc.color[3] < 1.0f)
            idesc.flags |= kTransparent;
        if (mat.extensions.count("KHR_materials_unlit"))
            idesc.flags |= kUnlit;
    }
    return idesc;
}

// Puts `more` behind what is in `to`, and is `to` where that is nothing.
template <typename T> void append(std::vector<T> &to, std::vector<T> &&more) {
    if (to.empty())
        to = std::move(more);
    else
        to.insert(to.end(), more.begin(), more.end());
}

// What finishes the sizes of a batch's edges, beside the thread that made it where there are parts enough to be worth
// one: the search for the parts next to each takes 0.1 to 0.3 s for 100,000 of them, and nothing needs it before the
// batch's faces are clustered and uploaded, which takes longer. That thread touches `sizes` alone, never the renderer.
// `sizes` has to stay until this is destroyed, which waits for the thread whatever has been thrown meanwhile.
class FinishSizes {
public:
    explicit FinishSizes(EdgeSizes &sizes) {
        const auto finish = [&sizes] {
            sizes.finish();
            sizes.part = {};
            sizes.parts = {};
        };
#ifndef __EMSCRIPTEN__
        constexpr size_t kWorthIt = 2000;
        if (sizes.parts.size() >= kWorthIt) {
            try {
                beside_ = std::thread([this, finish] {
                    try {
                        finish();
                    } catch (...) {
                        error_ = std::current_exception();
                    }
                });
                return;
            } catch (const std::system_error &) { // NOLINT(bugprone-empty-catch): no thread to be had, so in line
            }
        }
#endif
        finish();
    }
    ~FinishSizes() {
        wait();
    }
    FinishSizes(const FinishSizes &) = delete;
    FinishSizes &operator=(const FinishSizes &) = delete;
    // Once it is finished; throws what went wrong with it.
    void done() {
        wait();
        if (error_)
            std::rethrow_exception(std::exchange(error_, nullptr));
    }

private:
    void wait() {
#ifndef __EMSCRIPTEN__
        if (beside_.joinable())
            beside_.join();
#endif
    }

    std::exception_ptr error_;
#ifndef __EMSCRIPTEN__
    std::thread beside_;
#endif
};

} // namespace

void Batcher::add(const tinygltf::Primitive &prim, const Mat4 &world, const std::vector<DrawRange> *ranges,
                  int32_t object, int32_t animated) {
    Topology topo;
    if (prim.mode == TINYGLTF_MODE_TRIANGLES || prim.mode == -1)
        topo = Topology::Triangles;
    else if (prim.mode == TINYGLTF_MODE_LINE)
        topo = Topology::Lines;
    else if (prim.mode == TINYGLTF_MODE_POINTS)
        topo = Topology::Points;
    else
        return; // strips/fans/loops: not produced by adapy's writers
    auto pos_it = prim.attributes.find("POSITION");
    if (pos_it == prim.attributes.end())
        return;
    std::vector<float> positions, normals, colors;
    std::vector<uint32_t> indices;
    const bool draco = read_draco(model_, prim, positions, normals, colors, indices);
    if (!draco) {
        positions = read_floats(model_, pos_it->second, 3);
        if (auto it = prim.attributes.find("NORMAL"); it != prim.attributes.end())
            normals = read_floats(model_, it->second, 3);
        if (auto it = prim.attributes.find("COLOR_0"); it != prim.attributes.end())
            colors = read_floats(model_, it->second, 4);
    }
    const size_t nv = positions.size() / 3;
    if (prim.material >= int(model_.materials.size()))
        throw GlbError("material " + std::to_string(prim.material) + " is named, of " +
                       std::to_string(model_.materials.size()));
    // More of them than vertices do no harm; fewer would be read past their end.
    for (const auto &[what, have] : {std::pair{"NORMAL", normals.size() / 3}, std::pair{"COLOR_0", colors.size() / 4}})
        if (have && have < nv)
            throw GlbError(std::string(what) + " has " + std::to_string(have) + " elements for " + std::to_string(nv) +
                           " vertices");
    if (!draco && prim.indices >= 0) {
        indices = read_indices(model_, prim.indices);
    } else if (!draco) {
        indices.resize(nv);
        for (uint32_t i = 0; i < nv; ++i)
            indices[i] = i;
    }
    if (draco || prim.indices >= 0) {
        uint32_t top = 0;
        for (const uint32_t i : indices)
            top = std::max(top, i);
        if (!indices.empty() && top >= nv)
            throw GlbError("an index (" + std::to_string(top) + ") is past the vertex count (" + std::to_string(nv) +
                           ")");
    }

    // Coloured and plain lines draw differently (members vs wireframe): never in one batch.
    const bool colored = !colors.empty() && topo != Topology::Triangles;
    Batch &b = batches_[{animated, int(topo), prim.material, colored}];
    b.topology = topo;
    b.material = prim.material;
    b.animated = animated;
    if (b.vertex_count() + nv > kBatchMaxVertices || b.indices.size() + indices.size() > kBatchMaxIndices)
        flush(b);

    // Normals take the inverse transpose (the cofactor matrix, up to scale); a mirroring transform also
    // flips the winding, as glTF requires.
    // An animated node's vertices stay in its space; only a mirroring rest pose still turns the winding.
    const Mat4 &m = animated >= 0 ? kIdentity : world;
    const double cof[9] = {m[5] * m[10] - m[6] * m[9], m[6] * m[8] - m[4] * m[10], m[4] * m[9] - m[5] * m[8],
                           m[2] * m[9] - m[1] * m[10], m[0] * m[10] - m[2] * m[8], m[1] * m[8] - m[0] * m[9],
                           m[1] * m[6] - m[2] * m[5],  m[2] * m[4] - m[0] * m[6],  m[0] * m[5] - m[1] * m[4]};
    const double det = m[0] * cof[0] + m[4] * cof[1] + m[8] * cof[2];
    const double sign = det < 0.0 ? -1.0 : 1.0;
    const bool mirrored = animated >= 0 ? det3(world) < 0.0 : det < 0.0;
    const uint32_t base = uint32_t(b.vertex_count());
    std::array<float, 3> least = {INFINITY, INFINITY, INFINITY}, most = {-INFINITY, -INFINITY, -INFINITY};
    for (size_t v = 0; v < nv; ++v) {
        float *p = &positions[v * 3];
        const float at[3] = {p[0], p[1], p[2]};
        for (int k = 0; k < 3; ++k) {
            p[k] = float(m[k] * at[0] + m[4 + k] * at[1] + m[8 + k] * at[2] + m[12 + k]);
            least[k] = std::min(least[k], p[k]);
            most[k] = std::max(most[k], p[k]);
        }
    }
    append(b.positions, std::move(positions));
    if (animated < 0) // an animated batch joins the bounds once flushed, over its motion
        for (int k = 0; k < 3; ++k) {
            res_.bounds[k] = std::min(res_.bounds[k], least[k]);
            res_.bounds[3 + k] = std::max(res_.bounds[3 + k], most[k]);
        }
    // Normals and colours only from the first primitive that has them on. Until then, and for one without, what stands
    // for none: a normal of zero, of which the shader makes a flat one, and white.
    if (!normals.empty()) {
        normals.resize(nv * 3);
        for (size_t v = 0; v < nv; ++v) {
            float *n = &normals[v * 3];
            const float s[3] = {n[0], n[1], n[2]};
            for (int k = 0; k < 3; ++k)
                n[k] = float(sign * (cof[k * 3] * s[0] + cof[k * 3 + 1] * s[1] + cof[k * 3 + 2] * s[2]));
            normalize(n);
        }
        b.normals.resize(size_t(base) * 3);
        append(b.normals, std::move(normals));
        b.any_normals = true;
    } else if (b.any_normals) {
        b.normals.resize((base + nv) * 3);
    }
    if (!colors.empty()) {
        b.colors.resize(base + nv, 0xFFFFFFFFu);
        for (size_t v = 0; v < nv; ++v)
            b.colors[base + v] = pack_rgba8(&colors[v * 4]);
        b.any_colors = true;
    } else if (b.any_colors) {
        b.colors.resize(base + nv, 0xFFFFFFFFu);
    }

    const uint32_t first = uint32_t(b.indices.size());
    const size_t listed = indices.size();
    if (base)
        for (uint32_t &i : indices)
            i += base;
    append(b.indices, std::move(indices));
    if (mirrored && topo == Topology::Triangles) // swap each triangle's 2nd and 3rd corner
        for (size_t i = first; i + 2 < b.indices.size(); i += 3)
            std::swap(b.indices[i + 1], b.indices[i + 2]);
    auto segments = topo == Topology::Triangles && ranges ? segments_from_ranges(*ranges, listed, objects_)
                                                          : std::vector<RangeSegment>{};
    if (segments.empty())
        segments = {{0, uint32_t(listed), object}};
    for (const RangeSegment &seg : segments) {
        b.segments.insert(b.segments.end(), {first + seg.start, seg.count});
        b.segment_objects.push_back(seg.object);
    }
    res_.segments += segments.size();
    res_.vertices += nv;
    if (topo == Topology::Triangles)
        res_.triangles += listed / 3;
}

void Batcher::flush(Batch &b) {
    if (b.positions.empty())
        return;
    GeometryDesc gd;
    gd.topology = b.topology;
    gd.positions = b.positions.data();
    gd.vertex_count = b.vertex_count();
    gd.normals = b.any_normals ? b.normals.data() : nullptr;
    gd.colors = b.any_colors ? b.colors.data() : nullptr;
    gd.indices = b.indices.data();
    gd.index_count = b.indices.size();
    gd.segments = b.segments.data();
    gd.segment_count = b.segments.size() / 2;
    std::vector<uint8_t> open;
    Edges edges;
    if (b.topology == Topology::Triangles)
        edges = find_edges(b, open);
    FinishSizes sizes(edges.sizes);
    // A single-sided material says the surface has an inside; a double-sided one says nothing (most writers mark
    // everything so): there the mesh has to be closed.
    const bool says_solid = b.material >= 0 && !model_.materials.at(b.material).doubleSided;
    const bool solid = b.topology == Topology::Triangles && options_.section_caps && !options_.double_sided &&
                       (says_solid || b.material < 0 || std::count(open.begin(), open.end(), uint8_t(0)) > 0);
    if (solid && !says_solid && b.material >= 0)
        gd.open_segments = open.data();
    const uint32_t geom = r_.add_geometry(gd);
    const uint32_t inst = r_.add_instance(geom);
    InstanceDesc desc = material_desc(model_, b.material, b.any_colors);
    if (b.topology == Topology::Lines) {
        desc.line_width = b.any_colors ? options_.member_width : options_.line_width;
        if (!b.any_colors && options_.line_color[3] > 0.0f)
            desc.color = options_.line_color;
    } else if (b.topology == Topology::Points) {
        desc.line_width = options_.point_size;
    } else if (options_.double_sided) {
        desc.flags |= kDoubleSided;
    } else if (solid) {
        desc.flags |= kCapped;
    }
    // The feature edges lie at their faces' own depth: only lines of the GLB's own need the faces pushed back.
    if (!edges.lines.empty() && !own_lines_)
        desc.flags &= ~uint32_t(kDepthBack);
    if (b.animated >= 0) {
        desc.model = to_float(animation_->rest_world(b.animated));
        animation_->add_instance(b.animated, inst);
    }
    r_.set_instance(inst, desc);
    res_.geometries++;
    res_.instances++;
    GlbGeometry rec;
    rec.geometry = geom;
    rec.instance = inst;
    rec.topology = b.topology;
    rec.vertex_count = uint32_t(b.vertex_count());
    rec.vertex_colors = b.any_colors;
    if (b.animated >= 0) {
        rec.node = animation_->gltf_node(b.animated);
        float local[6] = {3.4e38f, 3.4e38f, 3.4e38f, -3.4e38f, -3.4e38f, -3.4e38f};
        for (size_t v = 0; v < b.positions.size(); ++v) {
            local[v % 3] = std::min(local[v % 3], b.positions[v]);
            local[3 + v % 3] = std::max(local[3 + v % 3], b.positions[v]);
        }
        animation_->grow(res_.bounds.data(), b.animated, local);
    }
    // Each object's share of the batch: its segments, and the bounds and triangles they cover.
    for (size_t k = 0; k < b.segment_objects.size(); ++k) {
        if (b.segment_objects[k] < 0)
            continue;
        const uint32_t start = b.segments[k * 2], count = b.segments[k * 2 + 1];
        float bounds[6] = {3.4e38f, 3.4e38f, 3.4e38f, -3.4e38f, -3.4e38f, -3.4e38f};
        // In arrays of their own, which nothing points at: the compiler keeps them in registers.
        std::array<float, 3> least = {bounds[0], bounds[1], bounds[2]}, most = {bounds[3], bounds[4], bounds[5]};
        for (uint32_t i = start; i < start + count; ++i) {
            const float *p = &b.positions[size_t(b.indices[i]) * 3];
            for (int c = 0; c < 3; ++c) {
                least[c] = std::min(least[c], p[c]);
                most[c] = std::max(most[c], p[c]);
            }
        }
        std::copy(least.begin(), least.end(), bounds);
        std::copy(most.begin(), most.end(), bounds + 3);
        if (b.animated >= 0 && count > 0) {
            float moved[6] = {3.4e38f, 3.4e38f, 3.4e38f, -3.4e38f, -3.4e38f, -3.4e38f};
            animation_->grow(moved, b.animated, bounds);
            std::copy(moved, moved + 6, bounds);
        }
        objects_.add_segment(b.segment_objects[k], inst, uint32_t(k), bounds,
                             b.topology == Topology::Triangles ? count / 3 : 0);
    }
    if (options_.keep_positions) { // the batch is done with them
        rec.positions = std::move(b.positions);
        rec.indices = std::move(b.indices);
    }
    rec.segment_objects = std::move(b.segment_objects);
    res_.loaded.push_back(std::move(rec));
    sizes.done();
    if (!edges.lines.empty())
        add_feature_edges(b, std::move(edges));
    const Topology topo = b.topology;
    const int material = b.material;
    const int32_t animated = b.animated;
    b = Batch{};
    b.topology = topo;
    b.material = material;
    b.animated = animated;
}

Batcher::Edges Batcher::find_edges(const Batch &b, std::vector<uint8_t> &open) const {
    Edges e;
    open.assign(b.segment_objects.size(), 1);
    if (options_.feature_edge_angle_deg <= 0.0f && !options_.section_caps)
        return e;
    // Per segment, as the viewer outlines each draw range: an object's edges are a segment of the overlay
    // that names it, so hiding the object hides them too.
    for (size_t k = 0; k < b.segment_objects.size(); ++k) {
        const uint32_t first = uint32_t(e.lines.size() / 3), indices = b.segments[k * 2 + 1];
        if (!indices)
            continue;
        // As long as the edges so far say, instead of growing by doubling: that writes tens of megabytes twice.
        if (const size_t done = b.segments[k * 2]; e.lines.capacity() - e.lines.size() < size_t(indices) * 6 && done) {
            const size_t want = size_t(double(e.lines.size()) * (double(b.indices.size()) / double(done)) * 1.4);
            for (std::vector<float> *v : {&e.lines, &e.faces})
                v->reserve(std::max(want, v->capacity()));
        }
        open[k] = !append_feature_edges(b.positions, &b.indices[b.segments[k * 2]], indices,
                                        options_.feature_edge_angle_deg, e.lines, &e.faces, &e.sizes, &edge_scratch_);
        const uint32_t count = uint32_t(e.lines.size() / 3) - first;
        if (!count)
            continue;
        e.segments.insert(e.segments.end(), {first, count});
        e.segment_objects.push_back(b.segment_objects[k]);
    }
    // The working memory is several times the edges, and what comes next (add_geometry) is where a load needs the most:
    // only small batches, of which a model may have thousands, leave it for the next.
    if (b.indices.size() > 200'000)
        edge_scratch_ = {};
    return e;
}

void Batcher::add_feature_edges(const Batch &b, Edges &&edges) {
    auto &[lines, faces, sizes, segments, segment_objects] = edges;
    GeometryDesc gd;
    gd.topology = Topology::Lines;
    gd.positions = lines.data();
    gd.edge_faces = faces.data();
    gd.edge_sizes = sizes.size.data();
    gd.vertex_count = lines.size() / 3;
    gd.segments = segments.data();
    gd.segment_count = segment_objects.size();
    const uint32_t geom = r_.add_geometry(gd);
    const uint32_t inst = r_.add_instance(geom);
    InstanceDesc desc;
    desc.flags = kClipped | kUnlit;
    desc.color = options_.line_color[3] > 0.0f ? options_.line_color : std::array<float, 4>{0, 0, 0, 1};
    desc.line_width = options_.line_width;
    if (b.animated >= 0) {
        desc.model = to_float(animation_->rest_world(b.animated));
        animation_->add_instance(b.animated, inst);
    }
    r_.set_instance(inst, desc);
    res_.geometries++;
    res_.instances++;
    res_.feature_edges += lines.size() / 6;
    GlbGeometry rec;
    if (b.animated >= 0)
        rec.node = animation_->gltf_node(b.animated);
    rec.geometry = geom;
    rec.instance = inst;
    rec.topology = Topology::Lines;
    rec.vertex_count = uint32_t(lines.size() / 3);
    rec.feature_edges = true;
    rec.segment_objects = std::move(segment_objects);
    res_.loaded.push_back(std::move(rec));
}

namespace {

// The sum of the products of each two eigenvalues of `f`'s covariance.
double pairs(const EdgeScratch::Face &f) {
    const double *q = f.mm;
    return q[0] * q[1] + q[1] * q[2] + q[2] * q[0] - q[3] * q[3] - q[4] * q[4] - q[5] * q[5];
}

// Turns `f`'s second moments into the covariance of its points, and works out Face::across2.
void spread_out(EdgeScratch::Face &f) {
    if (!(f.area > 0) || !(f.border > 0))
        return;
    const double by = 1 / f.area;
    double c[3];
    for (int k = 0; k < 3; ++k)
        c[k] = f.m[k] * by;
    for (int k = 0; k < 3; ++k) {
        f.mm[k] = std::max(f.mm[k] * by - c[k] * c[k], 0.0);
        f.mm[3 + k] = f.mm[3 + k] * by - c[k] * c[(k + 1) % 3];
    }
    const double sum = f.mm[0] + f.mm[1] + f.mm[2];
    const double wide = 4 * f.area / f.border;
    f.across2 = std::min(wide * wide, sum > 0 ? 24 * std::max(pairs(f), 0.0) / sum : 0.0);
}

// Joins the triangles into smooth faces, over the edges `shown` does not name, and sums up each face. One pass over
// the triangles and two over the edges, however many triangles a face has. `id`: the triangles' welded corners.
// Then the faces into parts, over the edges between them, which it adds to `sizes`.
void join_smooth_faces(EdgeScratch &s, const std::vector<float> &positions, size_t nt, EdgeSizes &sizes) {
    const std::vector<uint32_t> &id = s.id;
    std::vector<uint32_t> &of = s.face_of;
    of.resize(nt);
    for (uint32_t t = 0; t < nt; ++t)
        of[t] = t;
    const auto root = [&of](uint32_t t) {
        while (of[t] != t)
            t = of[t] = of[of[t]];
        return t;
    };
    for (const EdgeScratch::Use &u : s.uses)
        if (!u.shown()) {
            const uint32_t a = root(u.first), b = root(u.second);
            of[std::max(a, b)] = std::min(a, b); // a triangle's parent never comes after it
        }
    size_t faces = 0;
    for (uint32_t t = 0; t < nt; ++t)
        faces += of[t] == t;
    s.smooth.clear();
    s.smooth.reserve(faces);
    const float *corner = &positions[size_t(id[0]) * 3];
    const double from[3] = {corner[0], corner[1], corner[2]};
    // Parents first, so by now each parent holds its face's number.
    for (uint32_t t = 0; t < nt; ++t) {
        if (of[t] == t) {
            of[t] = uint32_t(s.smooth.size());
            s.smooth.emplace_back();
        } else {
            of[t] = of[of[t]];
        }
        EdgeScratch::Face &f = s.smooth[of[t]];
        double v[3][3], sum[3];
        for (int c = 0; c < 3; ++c) {
            const float *p = &positions[size_t(id[t * 3 + c]) * 3];
            for (int k = 0; k < 3; ++k)
                v[c][k] = p[k] - from[k];
        }
        for (int k = 0; k < 3; ++k)
            sum[k] = v[0][k] + v[1][k] + v[2][k];
        const double area = s.area[t], share = area / 12;
        f.area += area;
        for (int k = 0; k < 3; ++k) {
            f.m[k] += 4 * share * sum[k];
            f.mm[k] += share * (v[0][k] * v[0][k] + v[1][k] * v[1][k] + v[2][k] * v[2][k] + sum[k] * sum[k]);
        }
        for (int k = 0; k < 3; ++k) {
            const int n = k < 2 ? k + 1 : 0;
            f.mm[3 + k] += share * (v[0][k] * v[0][n] + v[1][k] * v[1][n] + v[2][k] * v[2][n] + sum[k] * sum[n]);
        }
    }
    for (const uint32_t e : s.shown) {
        const EdgeScratch::Use &u = s.uses[e];
        const float *p = &positions[size_t(u.key >> 32) * 3], *q = &positions[size_t(u.key & 0xFFFFFFFFu) * 3];
        double along = 0;
        for (int k = 0; k < 3; ++k) {
            const double d = double(q[k]) - p[k];
            along += d * d;
        }
        const double length = std::sqrt(along);
        s.smooth[of[u.first]].border += length;
        if (u.count > 1)
            s.smooth[of[u.second]].border += length;
    }
    // The parts: which faces they are of, and their moments before the faces' own turn into covariances.
    std::vector<uint32_t> &part = s.part_of;
    part.resize(s.smooth.size());
    for (uint32_t f = 0; f < part.size(); ++f)
        part[f] = f;
    const auto top = [&part](uint32_t f) {
        while (part[f] != f)
            f = part[f] = part[part[f]];
        return f;
    };
    for (const uint32_t e : s.shown) // the others join triangles of one face
        if (const EdgeScratch::Use &u = s.uses[e]; u.count > 1) {
            const uint32_t a = top(of[u.first]), b = top(of[u.second]);
            part[std::max(a, b)] = std::min(a, b);
        }
    const size_t base = sizes.parts.size();
    std::vector<EdgeScratch::Face> &whole = s.parts;
    whole.clear();
    for (uint32_t f = 0; f < part.size(); ++f) {
        if (part[f] == f) {
            part[f] = uint32_t(base + whole.size());
            whole.emplace_back();
        } else {
            part[f] = part[part[f]];
        }
        EdgeScratch::Face &to = whole[part[f] - base];
        const EdgeScratch::Face &from = s.smooth[f];
        to.area += from.area;
        to.border += from.border;
        for (int k = 0; k < 3; ++k)
            to.m[k] += from.m[k];
        for (int k = 0; k < 6; ++k)
            to.mm[k] += from.mm[k];
    }
    sizes.parts.resize(base + whole.size());
    for (uint32_t f = 0; f < part.size(); ++f) {
        spread_out(s.smooth[f]);
        float &most = sizes.parts[part[f]].size;
        most = std::max(most, float(s.smooth[f].across2));
    }
    for (size_t p = 0; p < whole.size(); ++p) {
        EdgeScratch::Face &f = whole[p];
        EdgeSizes::Part &to = sizes.parts[base + p];
        spread_out(f);
        to.size = std::sqrt(to.size); // so far squared
        if (!(f.across2 > 0))
            continue;
        for (int k = 0; k < 3; ++k)
            to.centre[k] = float(f.m[k] / f.area + positions[size_t(id[0]) * 3 + k]);
        to.length = float(std::sqrt(12 * (f.mm[0] + f.mm[1] + f.mm[2])));
        // Its other extent. A part much wider than its faces is a frame or a plate full of holes: its lines (twice
        // half the border, four to a bar) are as far apart as its extent has room for.
        const double wide = 12 * std::sqrt(std::max(pairs(f), 0.0)) / std::max(double(to.length), 1e-30);
        to.most = wide <= 3 * to.size ? INFINITY : float(wide * to.length / (f.border / 8));
    }
}

// How far smooth face `f` goes from its edge p-q: its area by its extent along the edge, which is the way across a
// rectangle from any of its sides, and along a curved plate the way over the curve. The extent is that of a rectangle
// with the face's spread in that direction. No more than Face::across2, so that the ends of a flange or a pipe count
// by its width and not by its length, and a plate full of holes by what is left between them: 4 areas by the border
// (a square's side, twice the width of a strip) and the lesser of the face's two main extents, or up to 1.4 times it.
// Squared. `u`: from p to q, `length2` its length squared, over 0.
double smooth_size2(const EdgeScratch::Face &f, const double u[3], double length2) {
    if (!(f.across2 > 0))
        return 0;
    double spread = 0; // times length2
    for (int k = 0; k < 3; ++k)
        spread += u[k] * u[k] * f.mm[k] + 2 * u[k] * u[(k + 1) % 3] * f.mm[3 + k];
    // f.area / extent along the edge, squared; the extent is no less than the edge.
    return std::min(f.across2, f.area * f.area * length2 / std::max(12 * spread, length2 * length2));
}

// The parts by their kind and their centres, to find a part's nearest ones of its kind (about the same length and
// size). They are in classes by the powers of two of both, each a k-d tree with the parts of a leaf side by side. A
// search looks into its own class and those next to it, so it does not wade through parts of other kinds in the same
// place. The parts of a leaf search together: what is near one of them is near the others.
struct PartTree {
    static constexpr float kAlike = 1.5f; // of a kind: less than this many times as long and as large
    static constexpr size_t kNear = 8;
    static constexpr uint32_t kLeaf = 8;    // the most parts in a leaf
    static constexpr size_t kVisits = 1024; // about the most a leaf's search looks at, whatever the parts are like
    using Values = std::array<float, 5>;    // the centre, length, size
    struct Node {
        Values at;
        uint32_t part;
    };
    struct Range {
        Values least, most;
        uint32_t first, end; // of the nodes
        uint32_t right;      // the range of its second half; that of its first follows it. 0: a leaf
    };
    struct Class {
        std::array<int, 2> powers;
        uint32_t first, end; // of the nodes
        uint32_t range;
    };
    std::vector<Node> nodes;
    std::array<std::vector<float>, 3> centres; // of the nodes, value by value: a leaf's are compared several at once
    std::vector<Range> ranges;
    std::vector<Class> classes; // by their powers

    explicit PartTree(const std::vector<EdgeSizes::Part> &parts) {
        const auto finite = [](float v) { return std::isfinite(v); };
        const auto exponent = [](float v) { return std::bit_cast<uint32_t>(v) >> 23; };
        std::vector<Node> found;
        std::vector<uint16_t> kind; // the exponents of both
        found.reserve(parts.size());
        kind.reserve(parts.size());
        std::vector<uint32_t> at(size_t(UINT16_MAX) + 2, 0);
        for (uint32_t i = 0; i < parts.size(); ++i) {
            const EdgeSizes::Part &p = parts[i];
            if (!(p.size > 0 && p.length > 0 && finite(p.size) && finite(p.length) &&
                  std::all_of(p.centre.begin(), p.centre.end(), finite)))
                continue;
            found.push_back({{p.centre[0], p.centre[1], p.centre[2], p.length, p.size}, i});
            kind.push_back(uint16_t(exponent(p.length) << 8 | exponent(p.size)));
            ++at[size_t(kind.back()) + 1];
        }
        for (size_t k = 0; k <= UINT16_MAX; ++k) {
            if (at[k + 1])
                classes.push_back({{int(k >> 8), int(k & 255)}, at[k], at[k] + at[k + 1], 0});
            at[k + 1] += at[k];
        }
        nodes.resize(found.size());
        for (size_t i = 0; i < found.size(); ++i)
            nodes[at[kind[i]]++] = found[i];
        ranges.reserve(nodes.size() / (kLeaf / 2) + classes.size());
        for (Class &c : classes)
            c.range = build(c.first, c.end);
        for (size_t k = 0; k < 3; ++k) {
            centres[k].resize(nodes.size() + kLeaf); // so that every leaf can be read whole
            for (size_t i = 0; i < nodes.size(); ++i)
                centres[k][i] = nodes[i].at[k];
        }
    }
    uint32_t build(uint32_t a, uint32_t b) {
        const auto me = uint32_t(ranges.size());
        Range r{};
        r.least.fill(INFINITY);
        r.most.fill(-INFINITY);
        r.first = a;
        r.end = b;
        for (uint32_t i = a; i < b; ++i)
            for (size_t k = 0; k < 5; ++k) {
                r.least[k] = std::min(r.least[k], nodes[i].at[k]);
                r.most[k] = std::max(r.most[k], nodes[i].at[k]);
            }
        ranges.push_back(r);
        if (b - a <= kLeaf)
            return me;
        size_t axis = 0;
        for (size_t k = 1; k < 3; ++k)
            if (r.most[k] - r.least[k] > r.most[axis] - r.least[axis])
                axis = k;
        const uint32_t mid = a + ((b - a) / 2 + kLeaf - 1) / kLeaf * kLeaf; // full leaves
        const auto from = nodes.begin();
        std::nth_element(from + ptrdiff_t(a), from + ptrdiff_t(mid), from + ptrdiff_t(b),
                         [axis](const Node &x, const Node &y) {
                             const float p = x.at[axis], q = y.at[axis];
                             return p < q || (p == q && x.part < y.part);
                         });
        build(a, mid);
        const uint32_t right = build(mid, b);
        ranges[me].right = right;
        return me;
    }

    static bool alike(const Values &x, const Values &y) {
        return x[3] < kAlike * y[3] && y[3] < kAlike * x[3] && x[4] < kAlike * y[4] && y[4] < kAlike * x[4];
    }
    // The nearest of a part, the nearest first: each the square of its distance (whose bits sort as it does), then the
    // node, kNone where there is none. Nothing farther than the last counts.
    struct Near {
        static constexpr uint32_t kNone = UINT32_MAX;
        std::array<uint64_t, kNear> at{};
        explicit Near(float most = 0) {
            at.fill(uint64_t(std::bit_cast<uint32_t>(most)) << 32 | kNone);
        }
        // Without a branch: whether something belongs among them, and where, is a toss-up for a processor.
        void add(float d, uint32_t which) {
            const uint64_t one = uint64_t(std::bit_cast<uint32_t>(d)) << 32 | which;
            for (size_t k = kNear - 1; k > 0; --k)
                at[k] = std::min(at[k], std::max(at[k - 1], one));
            at[0] = std::min(at[0], one);
        }
        float apart(size_t k) const {
            return std::bit_cast<float>(uint32_t(at[k] >> 32));
        }
        uint32_t which(size_t k) const {
            return uint32_t(at[k]);
        }
        float reach() const {
            return apart(kNear - 1);
        }
        bool full() const {
            return which(kNear - 1) != kNone;
        }
    };
    // The search of a leaf's parts.
    struct Search {
        uint32_t first = 0, n = 0; // the leaf's nodes
        std::array<Near, kLeaf> near;
        float reach = 0; // the most of theirs
        size_t visits = 0;
        explicit Search(const Range &leaf) : first(leaf.first), n(leaf.end - leaf.first) {}
    };
    void look(Search &s, const Range &of, const Range &leaf) const {
        bool all_alike = true;
        for (size_t k = 3; k < 5; ++k)
            all_alike &= std::max(of.most[k], leaf.most[k]) < kAlike * std::min(of.least[k], leaf.least[k]);
        const uint32_t n = leaf.end - leaf.first;
        const float *x = &centres[0][leaf.first], *y = &centres[1][leaf.first], *z = &centres[2][leaf.first];
        s.reach = 0;
        for (uint32_t m = 0; m < s.n; ++m) {
            const Values &own = nodes[s.first + m].at;
            Near &near = s.near[m];
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init): the loop below fills it
            std::array<float, kLeaf> d;
            for (size_t i = 0; i < kLeaf; ++i) {
                const float u = own[0] - x[i], v = own[1] - y[i], w = own[2] - z[i];
                d[i] = u * u + v * v + w * w;
            }
            // Mostly none is near enough. As integers, which compilers compare several at once: none is below 0.
            const auto most = std::bit_cast<int32_t>(near.reach());
            const auto bits = std::bit_cast<std::array<int32_t, kLeaf>>(d);
            int32_t nearer = 0;
            for (size_t i = 0; i < kLeaf; ++i)
                nearer += bits[i] < most;
            for (uint32_t i = 0; nearer && i < n; ++i)
                if (leaf.first + i != s.first + m && (all_alike || alike(own, nodes[leaf.first + i].at)))
                    near.add(d[i], leaf.first + i);
            s.reach = std::max(s.reach, near.reach());
        }
        s.visits += n;
    }
    // Looks at the leaves of range `in` that may have parts like those of leaf `of` and near enough, the nearest first.
    void find(Search &s, const Range &of, uint32_t in) const {
        const Range &r = ranges[in];
        if (s.visits >= kVisits)
            return;
        for (size_t k = 3; k < 5; ++k)
            if (r.most[k] * kAlike <= of.least[k] || r.least[k] >= of.most[k] * kAlike)
                return;
        if (!r.right) {
            look(s, of, r);
            return;
        }
        const uint32_t left = in + 1, right = r.right;
        const float to_left = between(of, ranges[left]), to_right = between(of, ranges[right]);
        const bool first = to_left <= to_right;
        if (std::min(to_left, to_right) < s.reach)
            find(s, of, first ? left : right);
        if (std::max(to_left, to_right) < s.reach)
            find(s, of, first ? right : left);
    }
    static float between(const Range &x, const Range &y) {
        float d = 0;
        for (size_t k = 0; k < 3; ++k) {
            const float gap = std::max(std::max(x.least[k] - y.most[k], y.least[k] - x.most[k]), 0.0f);
            d += gap * gap;
        }
        return d;
    }
    // The classes with parts that can be like those of class `c`, itself first.
    std::vector<Class> beside(const Class &c) const {
        std::vector<Class> out{c};
        for (const Class &o : classes)
            if (o.powers != c.powers && std::abs(o.powers[0] - c.powers[0]) <= 1 &&
                std::abs(o.powers[1] - c.powers[1]) <= 1)
                out.push_back(o);
        return out;
    }
};

} // namespace

// How far apart the parts of a kind are about each part: the area of the disc its nearest ones lie in by the length
// of them in it, as for lines side by side. Where that is several times what the part measures itself, its edges go
// by it (GeometryDesc::edge_sizes below 0), all alike. Only parts of its kind count, so that parts in a row get the
// same whatever else lies near some of them.
size_t EdgeSizes::finish() {
    constexpr float kMost = 5;   // no farther than this many times its size: thin rods fade, though far apart
    constexpr float kReach = 32; // so nothing farther than this many times its size matters
    const PartTree tree(parts);
    const auto &nodes = tree.nodes;
    std::vector<float> apart(nodes.size());
    std::vector<std::array<uint32_t, PartTree::kNear>> around(nodes.size());
    size_t visits = 0;
    const auto room = [&](uint32_t i, const PartTree::Near &near) {
        const float r = std::sqrt(near.reach());
        float in = std::min(nodes[i].at[3], 2 * r);
        around[i].fill(i);
        for (size_t k = 0; k < PartTree::kNear && near.which(k) != PartTree::Near::kNone; ++k) {
            const float d = near.apart(k);
            const uint32_t which = near.which(k);
            in += std::min(nodes[which].at[3], 2 * std::sqrt(std::max(r * r - d, 0.0f)));
            around[i][k] = which;
        }
        apart[i] = in > 0 ? 3.14159265f * r * r / in : 0.0f;
    };
    for (size_t c = 0; c < tree.classes.size(); ++c) {
        const std::vector<PartTree::Class> beside = tree.beside(tree.classes[c]);
        // The most any part of those kinds measures.
        float longest = 0, largest = 0;
        for (const PartTree::Class &k : beside) {
            longest = std::max(longest, tree.ranges[k.range].most[3]);
            largest = std::max(largest, tree.ranges[k.range].most[4]);
        }
        // The square of how far a part looks for others. With fewer than kNear of its kind nearer than this, even if
        // all of them lie across the disc from end to end, it stands clear by kMost times its size, and theirs.
        const auto farthest = [&](const PartTree::Values &of) {
            const float length = std::min(PartTree::kAlike * of[3], longest);
            const float size = std::min(PartTree::kAlike * of[4], largest);
            return std::min(kReach * kReach * of[4] * of[4],
                            kMost * size * (of[3] + float(PartTree::kNear) * length) / 3.14159265f);
        };
        float guess = INFINITY;
        const size_t end = c + 1 < tree.classes.size() ? tree.classes[c + 1].range : tree.ranges.size();
        for (size_t r = tree.classes[c].range; r < end; ++r) {
            const PartTree::Range &leaf = tree.ranges[r];
            if (leaf.right)
                continue;
            // Mostly the parts lie as densely as those of the last leaf. Where they do not, and too few are within that
            // distance, once more without it.
            for (const float most : {guess, INFINITY}) {
                PartTree::Search search(leaf);
                bool enough = true;
                for (uint32_t i = 0; i < search.n; ++i) {
                    const float far = farthest(nodes[leaf.first + i].at);
                    enough &= far <= most;
                    search.near[i] = PartTree::Near(std::min(far, most));
                    search.reach = std::max(search.reach, search.near[i].reach());
                }
                for (const PartTree::Class &k : beside)
                    tree.find(search, leaf, k.range);
                visits += search.visits * search.n;
                if (!enough && std::any_of(search.near.begin(), search.near.begin() + search.n,
                                           [](const PartTree::Near &near) { return !near.full(); }))
                    continue;
                guess = 0;
                for (uint32_t i = 0; i < search.n; ++i) {
                    room(leaf.first + i, search.near[i]);
                    guess = std::max(guess, 1.1f * search.near[i].reach());
                }
                break;
            }
        }
    }
    // The least of its neighbours': a part at the end of a row has them on one side only.
    std::vector<float> by(parts.size(), 0.0f);
    for (size_t i = 0; i < nodes.size(); ++i) {
        const Part &p = parts[nodes[i].part];
        float least = std::min({apart[i], p.most, kMost * p.size});
        for (const uint32_t k : around[i])
            least = std::min(least, apart[k]);
        // Closer than 1.7 times its own size the parts are a grating, whose edges go by their faces; from 2.3 times on
        // they stand clear. Little by little in between, from where both ways an edge is at half strength at the same
        // distance: two stiffeners a little different must not differ more than that.
        if (least > 1.7f * p.size) {
            const float clear = std::min((least / p.size - 1.7f) / 0.6f, 1.0f);
            by[nodes[i].part] = 0.83f * p.size * (1 - clear) + least * clear;
        }
    }
    for (size_t e = 0; e < size.size(); ++e)
        if (by[part[e]] > 0)
            size[e] = -by[part[e]];
    return visits;
}

namespace {

// std::llround, which is a call into the C library for every coordinate of a model.
int64_t round_away(double v) {
    if (!(std::fabs(v) < 4e18))
        return std::llround(v);
    const auto whole = int64_t(v);
    const double rest = v - double(whole);
    return whole + int64_t(rest >= 0.5) - int64_t(rest <= -0.5);
}

} // namespace

bool append_feature_edges(const std::vector<float> &positions, const uint32_t *indices, size_t index_count,
                          float angle_deg, std::vector<float> &out, std::vector<float> *faces, EdgeSizes *sizes,
                          EdgeScratch *scratch) {
    using Key = EdgeScratch::Key;
    using Use = EdgeScratch::Use;
    constexpr uint32_t kEmpty = UINT32_MAX;
    EdgeScratch local;
    EdgeScratch &s = scratch ? *scratch : local;
    // A table of at least twice `n` slots, a power of two, all empty; the shift that takes a 64 bit hash to a slot.
    auto reset = [](std::vector<uint32_t> &slots, size_t n) {
        int bits = 4;
        while ((size_t(1) << bits) < n * 2)
            ++bits;
        slots.assign(size_t(1) << bits, UINT32_MAX); // kEmpty
        return 64 - bits;
    };
    // Weld by position (a tessellated GLB is a triangle soup), quantised to 1e-4 model units as the viewer
    // does (frontend utils/mesh_select/edgeCore.ts). Only the vertices the triangles use take part.
    // Per index entry, the vertex it is welded to: the first one seen at its position.
    const size_t nv = positions.size() / 3;
    if (s.stamp.size() < nv || s.tick == UINT32_MAX) {
        s.stamp.assign(nv, 0);
        s.welded.resize(nv);
        s.edges_of.resize(nv);
        s.tick = 0;
    }
    const uint32_t tick = ++s.tick;
    s.keys.clear();
    s.first.clear();
    const int weld_shift = reset(s.slots, std::min(index_count, nv));
    const size_t weld_mask = s.slots.size() - 1;
    std::vector<uint32_t> &id = s.id;
    id.resize(index_count);
    for (size_t i = 0; i < index_count; ++i) {
        const uint32_t v = indices[i];
        if (s.stamp[v] == tick) { // a vertex the triangles share: welded already
            id[i] = s.welded[v];
            continue;
        }
        const Key k{round_away(positions[v * 3] * 1e4), round_away(positions[v * 3 + 1] * 1e4),
                    round_away(positions[v * 3 + 2] * 1e4)};
        const uint64_t h = (uint64_t(k.x) * 0x9E3779B97F4A7C15ull) ^ (uint64_t(k.y) * 0xC2B2AE3D27D4EB4Full) ^
                           (uint64_t(k.z) * 0x165667B19E3779F9ull);
        size_t at = size_t((h * 0x9E3779B97F4A7C15ull) >> weld_shift);
        uint32_t to = v;
        while (true) {
            const uint32_t slot = s.slots[at];
            if (slot == kEmpty) {
                s.slots[at] = uint32_t(s.keys.size());
                s.keys.push_back(k);
                s.first.push_back(v);
                s.edges_of[v] = kEmpty;
                break;
            }
            if (s.keys[slot] == k) {
                to = s.first[slot];
                break;
            }
            at = (at + 1) & weld_mask;
        }
        s.stamp[v] = tick;
        s.welded[v] = to;
        id[i] = to;
    }

    const size_t nt = index_count / 3;
    std::vector<float> &normal = s.normal;
    normal.resize(nt * 3);
    s.area.resize(nt);
    for (size_t t = 0; t < nt; ++t) {
        const float *a = &positions[id[t * 3] * 3], *b = &positions[id[t * 3 + 1] * 3],
                    *c = &positions[id[t * 3 + 2] * 3];
        const float u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, w[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
        float n[3] = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
        const float along = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        s.area[t] = 0.5 * double(along);
        for (int k = 0; k < 3; ++k)
            normal[t * 3 + k] = along > 0 ? n[k] / along : n[k];
    }

    // Edge (lo << 32 | hi) -> the first two faces on it, how many faces share it, how many more of them run from
    // lo to hi than back, and (once a second face arrives) whether the two meet at more than the angle.
    // Kept in first-seen order, so the output is deterministic.
    std::vector<Use> &uses = s.uses;
    uses.clear();
    // The edges of a vertex are a list, as triangles side by side share vertices that lie side by side in memory too.
    // Those of a vertex with more than a few, the centre of a disc say, go into a hash table.
    constexpr int kListed = 32;
    int edge_shift = 0;
    s.eslots.clear();
    const auto edge = [&](uint32_t lo, uint32_t hi, uint32_t t) -> Use & {
        const uint64_t key = (uint64_t(lo) << 32) | hi;
        const auto fresh = [&](uint32_t next) -> Use & { return uses.emplace_back(Use{key, t, 0, 0, 0, next, false}); };
        int listed = 0;
        for (uint32_t i = s.edges_of[lo]; i != kEmpty; i = uses[i].next, ++listed)
            if (uses[i].key == key)
                return uses[i];
        if (listed < kListed) {
            const uint32_t next = s.edges_of[lo];
            s.edges_of[lo] = uint32_t(uses.size());
            return fresh(next);
        }
        if (s.eslots.empty())
            edge_shift = reset(s.eslots, nt * 3);
        size_t at = size_t((key * 0x9E3779B97F4A7C15ull) >> edge_shift);
        for (; s.eslots[at] != kEmpty; at = (at + 1) & (s.eslots.size() - 1))
            if (uses[s.eslots[at]].key == key)
                return uses[s.eslots[at]];
        s.eslots[at] = uint32_t(uses.size());
        return fresh(kEmpty);
    };
    const float cos_angle = std::cos(angle_deg * 3.14159265358979f / 180.0f);
    for (size_t t = 0; t < nt; ++t) {
        const uint32_t v[3] = {id[t * 3], id[t * 3 + 1], id[t * 3 + 2]};
        if (v[0] == v[1] || v[1] == v[2] || v[0] == v[2])
            continue; // collapsed by the weld
        for (int e = 0; e < 3; ++e) {
            const uint32_t lo = std::min(v[e], v[(e + 1) % 3]), hi = std::max(v[e], v[(e + 1) % 3]);
            Use &u = edge(lo, hi, uint32_t(t));
            u.count++;
            u.net += v[e] == lo ? 1 : -1;
            if (u.count == 2) {
                u.second = uint32_t(t);
                const float *n1 = &normal[u.first * 3], *n2 = &normal[t * 3];
                u.sharp = n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2] <= cos_angle;
            }
        }
    }
    // From edge p-q (`e`, its length squared) square into triangle t, as far as its third corner, into `in`.
    auto into_face = [&](uint32_t t, uint32_t p, uint32_t q, const double e[3], double ee, float *in) {
        uint32_t r = id[t * 3];
        for (int k = 0; k < 3; ++k)
            if (id[t * 3 + k] != p && id[t * 3 + k] != q)
                r = id[t * 3 + k];
        double d[3], ed = 0;
        for (int k = 0; k < 3; ++k) {
            d[k] = double(positions[r * 3 + k]) - positions[p * 3 + k];
            ed += e[k] * d[k];
        }
        const double by = ee > 0 ? ed / ee : 0;
        for (int k = 0; k < 3 && ee > 0; ++k)
            in[k] = float(d[k] - e[k] * by);
    };
    s.shown.clear();
    bool closed = !uses.empty();
    for (uint32_t i = 0; i < uses.size(); ++i) {
        closed &= uses[i].net == 0;
        if (uses[i].shown())
            s.shown.push_back(i);
    }
    if (angle_deg <= 0.0f || s.shown.empty())
        return closed;
    if (sizes)
        join_smooth_faces(s, positions, nt, *sizes);
    const size_t at = out.size(), to = faces ? faces->size() : 0, one = sizes ? sizes->size.size() : 0;
    out.resize(at + s.shown.size() * 6);
    if (faces)
        faces->resize(to + s.shown.size() * 6);
    if (sizes) {
        sizes->size.resize(one + s.shown.size());
        sizes->part.resize(one + s.shown.size());
    }
    for (size_t i = 0; i < s.shown.size(); ++i) {
        const Use &u = uses[s.shown[i]];
        const auto p = uint32_t(u.key >> 32), q = uint32_t(u.key & 0xFFFFFFFFu);
        const float *a = &positions[size_t(p) * 3], *b = &positions[size_t(q) * 3];
        std::copy(a, a + 3, &out[at + i * 6]);
        std::copy(b, b + 3, &out[at + i * 6 + 3]);
        const double e[3] = {double(b[0]) - a[0], double(b[1]) - a[1], double(b[2]) - a[2]};
        const double length2 = e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
        if (sizes) {
            double most = 0;
            if (length2 > 0) {
                most = smooth_size2(s.smooth[s.face_of[u.first]], e, length2);
                if (u.count > 1)
                    most = std::max(most, smooth_size2(s.smooth[s.face_of[u.second]], e, length2));
            }
            sizes->size[one + i] = float(std::sqrt(most));
            sizes->part[one + i] = s.part_of[s.face_of[u.first]];
        }
        if (!faces)
            continue;
        into_face(u.first, p, q, e, length2, &(*faces)[to + i * 6]);
        if (u.count > 1)
            into_face(u.second, p, q, e, length2, &(*faces)[to + i * 6 + 3]);
    }
    return closed;
}

} // namespace detail

std::vector<float> feature_edges(const std::vector<float> &positions, const std::vector<uint32_t> &indices,
                                 float angle_deg) {
    std::vector<float> out;
    detail::append_feature_edges(positions, indices.data(), indices.size(), angle_deg, out);
    return out;
}

} // namespace adacpp::render
