// Primitives into renderer geometries (internal): the batches a loaded model is drawn as.
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <tuple>
#include <vector>

#include "glb_animation.h"
#include "glb_gltf.h"
#include "glb_math.h"
#include "glb_objects.h"
#include "glb_scene.h"
#include "renderer.h"

namespace adacpp::render::detail {

// The working memory of append_feature_edges, kept between calls: a model is thousands of small segments, and
// tables allocated for each were most of the time the edges took.
struct EdgeScratch {
    struct Key {
        int64_t x, y, z;
        bool operator==(const Key &o) const {
            return x == o.x && y == o.y && z == o.z;
        }
    };
    struct Use {
        uint64_t key;
        uint32_t first, second, count;
        int32_t net;
        uint32_t next; // of the edges listed at the same vertex
        bool sharp;
        // Boundary (1) and non-manifold (>2) edges always; shared ones when the faces meet at the angle.
        bool shown() const {
            return count != 2 || sharp;
        }
    };
    std::vector<uint32_t> stamp, welded; // per vertex: the call that welded it last, and to which vertex
    uint32_t tick = 0;
    std::vector<Key> keys;                      // per welded position, in first-seen order
    std::vector<uint32_t> first, slots, eslots; // its first vertex; the open-addressed tables of both
    std::vector<uint32_t> edges_of;             // per welded vertex: the first of the edges from it to a later vertex
    std::vector<uint32_t> id;
    std::vector<float> normal;
    std::vector<double> area; // per triangle
    std::vector<Use> uses;    // per edge, in first-seen order
    std::vector<uint32_t> shown;
    // The smooth faces (the triangles joined over edges that are not shown): per triangle the one before it in its
    // face, then its face's number; and per face what smooth_size2 needs of it, about the segment's first corner.
    struct Face {
        double area = 0, border = 0;                         // its area, the length of the shown edges around it
        double m[3] = {0, 0, 0}, mm[6] = {0, 0, 0, 0, 0, 0}; // the area's first and second (xx yy zz xy yz zx) moments
        double across2 = 0;                                  // the most smooth_size2 gives, whichever the edge
    };
    std::vector<uint32_t> face_of;
    std::vector<Face> smooth;
    std::vector<Face> parts;       // the faces of each part taken together
    std::vector<uint32_t> part_of; // per smooth face the one before it in its part, then its part (EdgeSizes::parts)
};

// What the edges fade by (GeometryDesc::edge_sizes). An edge outlines something as long as there is room beside it:
// across its smooth face, or between the part it belongs to and the next -- the lines of a stiffener run together
// into one line that still stands clear of the next stiffener's, those of a grating's bars run together into a black
// surface. The second needs the other parts, so finish() works it out when all are there.
struct EdgeSizes {
    // Triangles joined over any edge.
    struct Part {
        std::array<float, 3> centre{};
        float length = 0; // about its longest extent
        float size = 0;   // the most any of its faces measures across
        float most = 0;   // how far apart its own lines are, where it is not just a narrow bar
    };
    std::vector<float> size;    // per edge: of its face, and after finish() GeometryDesc::edge_sizes
    std::vector<uint32_t> part; // per edge
    std::vector<Part> parts;
    size_t finish(); // returns how many parts it looked at in all, no more than a fixed number for each
};

// Where a load's geometries go: into a renderer, or into the bytes of a prepared load (prepare_glb_span), where
// the ids are the load's own until load_prepared_glb gives them the renderer's.
struct GeometrySink {
    virtual ~GeometrySink() = default;
    virtual uint32_t add_geometry(const GeometryDesc &desc) = 0;
    virtual uint32_t add_instance(uint32_t geometry) = 0;
    virtual void set_instance(uint32_t instance, const InstanceDesc &desc) = 0;
};

// Every primitive of one material and topology, merged into one geometry in world space, as the viewer
// batches a model (CustomBatchedMesh): a model of 15k objects is then a handful of draws instead of 15k.
// Each primitive -- or each adapy draw range in it -- stays a segment, so picking still names the object.
// What an animation moves (GlbOptions::animations) is batched per node instead, in the node's own space.
class Batcher {
public:
    Batcher(GeometrySink &r, const tinygltf::Model &model, GlbLoadResult &res, const GlbOptions &options,
            ObjectTable &objects, AnimationBuilder *animation)
        : r_(r), model_(model), res_(res), options_(options), objects_(objects), animation_(animation) {
        for (const auto &mesh : model.meshes)
            for (const auto &prim : mesh.primitives)
                own_lines_ |= prim.mode >= TINYGLTF_MODE_LINE && prim.mode <= TINYGLTF_MODE_LINE_STRIP;
    }

    // `object`: what the primitive is when no draw ranges split it (-1 = nothing). `animated`: the node kept
    // apart (AnimationBuilder) whose instance the primitive joins, -1 to merge it at `world`.
    void add(const tinygltf::Primitive &prim, const Mat4 &world, const std::vector<DrawRange> *ranges, int32_t object,
             int32_t animated = -1);

    void finish() {
        for (auto &[key, b] : batches_)
            flush(b);
    }

private:
    static constexpr size_t kBatchMaxVertices = 2'000'000; // 48 MB of vertex data, well inside 128 MB bindings
    static constexpr size_t kBatchMaxIndices = 12'000'000;

    struct Batch {
        Topology topology = Topology::Triangles;
        int material = -1;
        std::vector<float> positions, normals;
        std::vector<uint32_t> colors, indices, segments;
        std::vector<int32_t> segment_objects; // per segment, its ObjectTable index or -1
        bool any_normals = false, any_colors = false;
        int32_t animated = -1; // the AnimationBuilder node whose space the vertices are in
        size_t vertex_count() const {
            return positions.size() / 3;
        }
    };

    void flush(Batch &b);
    // A batch's feature edges (GlbOptions::feature_edge_angle_deg): one segment per batch segment that has any,
    // naming the same object.
    struct Edges {
        std::vector<float> lines, faces; // GeometryDesc::positions and edge_faces
        EdgeSizes sizes;                 // not finished
        std::vector<uint32_t> segments;
        std::vector<int32_t> segment_objects;
    };
    // Them, and which of the batch's segments are not closed surfaces (GeometryDesc::open_segments).
    Edges find_edges(const Batch &b, std::vector<uint8_t> &open) const;
    // Them as a line overlay, drawn like the GLB's own uncoloured lines but at the depth of their faces.
    void add_feature_edges(const Batch &b, Edges &&edges);

    GeometrySink &r_;
    const tinygltf::Model &model_;
    GlbLoadResult &res_;
    GlbOptions options_;
    ObjectTable &objects_;
    AnimationBuilder *animation_; // null unless GlbOptions::animations found something to animate
    bool own_lines_ = false;      // the GLB has line primitives, which may lie on its faces
    mutable EdgeScratch edge_scratch_;
    // By (animated node or -1, topology, material, coloured lines): the merged batches first.
    std::map<std::tuple<int, int, int, bool>, Batch> batches_;
};

// feature_edges of the triangles indices[0, index_count) over `positions`, appended to `out` (none for an angle
// of 0), and to `faces` and `sizes`, when given, their GeometryDesc::edge_faces and what they measure. Returns whether
// the triangles are a closed surface: along every edge as many faces run one way as the other, so they bound a volume.
bool append_feature_edges(const std::vector<float> &positions, const uint32_t *indices, size_t index_count,
                          float angle_deg, std::vector<float> &out, std::vector<float> *faces = nullptr,
                          EdgeSizes *sizes = nullptr, EdgeScratch *scratch = nullptr);

} // namespace adacpp::render::detail
