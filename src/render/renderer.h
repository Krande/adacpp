// adacpp WebGPU renderer: a retained-mode, cluster ("meshlet") based renderer for CAD and FEA models.
//
// One implementation for every host: the browser (wasm, emdawnwebgpu), the headless CLI and Python
// (native, wgpu-native). The host owns the device and the colour target; this class owns the scene and
// draws it.
//
// Scene model
//   geometry   vertex data + primitives, uploaded once. Triangle geometries are split into spatially
//              compact clusters of at most 255 vertices / 124 triangles (meshoptimizer), which may span
//              several small segments; hidden state and colour are resolved per triangle.
//   segment    a contiguous index range of a geometry, i.e. one CAD object / FEM part inside a batched
//              buffer (adapy's draw ranges). Segments carry the per-object state: hidden, colour override.
//   instance   a geometry placed in the world: model matrix, base colour, flags, morph influence.
//
// Drawing is GPU "vertex pulling": clusters are culled (hidden segment, view frustum, back-facing normal
// cone, occlusion) into a visible-cluster list, and one non-indexed draw per instance expands
// visible_clusters x 124 x 3 vertices in the vertex shader, which looks every vertex up through the
// cluster's local index list. Unused triangle slots of a partial cluster collapse to a degenerate point.
//
// Large scenes (2M+ triangles) are culled on the GPU, in two passes against the previous frame's visible
// set (see kCullWGSL): what was visible last frame is drawn first, a depth pyramid is built from it, and
// every other cluster is tested against that pyramid before the second pass draws the ones still visible.
// Smaller scenes, scenes with occlusion culling switched off, and picking are culled on the CPU (frustum +
// cone).
//
// After the opaque model: section caps (the cut faces of kCapped solids, by stencil counting). Then the
// transparent instances, triangles and lines together, sorted back to front as three.js sorts transparent
// objects; none of them writes depth, so whatever is behind a see-through face (an edge, another face) shows
// through it, and a double-sided one is drawn as three.js draws it: its back faces, then its front faces. After
// the transparent ones: textured quads lying in the world, kOnTop instances (and quads), which ignore depth,
// and last of all sprites, camera-facing textured quads sorted back to front.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "camera_controller.h"
#include "effects.h"
#include "gpu.h"

namespace adacpp::render {

enum class Topology : uint32_t { Triangles = 0, Lines = 1, Points = 2 };

// Instance flags. Keep in step with the WGSL constants in shaders.h and with the TypeScript bridge.
enum InstanceFlags : uint32_t {
    kVertexColors = 1u << 0, // multiply the base colour by the geometry's per-vertex colours
    kUnlit = 1u << 1,        // no lighting (MeshBasicMaterial, lines, points)
    kDoubleSided = 1u << 2,  // no back-face culling (and no cone culling)
    // Alpha-blended, drawn after the opaque pass without depth writes, sorted back to front (render_order
    // first); double-sided unless kCullBack, back faces before front faces.
    kTransparent = 1u << 3,
    kHidden = 1u << 4,        // skip the whole instance
    kMorphRelative = 1u << 5, // morph target holds displacements (else absolute target positions)
    kNoPick = 1u << 8,        // drawn, but never returned by pick() (helpers, overlays, edges)
    kClipped = 1u << 11,      // cut by the section planes (set_clip_planes), as three.js' clippingPlanes
    // Triangles pulled in front of coplanar faces and lines (negative polygonOffset); lines and points pulled
    // two pixels' worth of the world towards the camera, in front of the face they lie on.
    kDepthOffset = 1u << 12,
    kDepthBack = 1u << 14, // triangles pushed behind coplanar lines, so edges on them win (positive polygonOffset)
    kUnderlay = 1u << 15,  // lines / points drawn before the faces (a ground grid): a coplanar face hides them
    kCapped = 1u << 16,    // a closed solid whose cut by the section planes is filled (set_section_caps)
    // Drawn over the model: after the opaque and transparent passes and the section caps, before the sprites,
    // in instance-id order, with no depth test or write (a transform gizmo: three.js' depthTest false).
    kOnTop = 1u << 17,
    // A transparent instance that still culls its back faces (three.js' single-sided transparent material).
    // Without it a transparent instance draws both sides. No effect on opaque instances.
    kCullBack = 1u << 18,
    // Quads (set_quad) only: the texture is sampled at its nearest texel, so the cells of a grid keep hard
    // edges. Clear, it is filtered (trilinear when the texture has a mip chain).
    kNearest = 1u << 19,
    // With kVertexColors: the geometry's per-vertex colours are sRGB-encoded (the numbers a colour map or a
    // legend writes), not linear. They are blended across a primitive as they are and decoded per pixel, so
    // a colour between two vertices is the one a legend's gradient shows there, and 8 bits lose nothing at the
    // dark end. The instance's own colour still multiplies them, in linear light.
    kVertexColorsSrgb = 1u << 20,
};

// Segment state flags (second u32 of a segment's state pair).
enum SegmentFlags : uint32_t {
    kSegmentHidden = 1u << 0,
    // The colour override is a matte surface (metalness 0, roughness 1: three.js' default
    // MeshStandardMaterial, e.g. the selection highlight), not the instance's own material. It also wins over
    // the segment's kSegmentFinish and kSegmentMaterial below.
    kSegmentMatte = 1u << 1,
    // set_segment_finish() gave this segment its own roughness (bits 24..31, 0..255 -> 0..1), whatever
    // its colour, unless that is a kSegmentMatte override: a structure's own paint "finish" (semi-gloss/matte), not a
    // selection highlight. Kept apart from kSegmentMatte (hard-coded fully matte, metalness 0 too) on purpose: a
    // painted finish is a continuous roughness over the structure's OWN colour and metalness, not a flat
    // stand-in material.
    kSegmentFinish = 1u << 3,
    // set_segment_material() gave this segment a SteelMaterial table index (bits 16..23 of the same word):
    // its colour, roughness, orange peel and weathering/rust bias come from that material, over
    // kSegmentFinish and a plain colour override. Only a kSegmentMatte override, the selection highlight, wins over it.
    kSegmentMaterial = 1u << 4,
};

// Sprite flags. Keep in step with the WGSL constants in shaders.h and with the TypeScript bridge.
enum SpriteFlags : uint32_t {
    kSpriteSizeAttenuation = 1u << 0, // three.js' sizeAttenuation; clear, a perspective camera scales it by its depth
    kSpriteDepthTest = 1u << 1,       // hidden behind the model (sprites never write depth)
    kSpriteHidden = 1u << 2,
    kSpriteClipped = 1u << 3, // cut by the section planes
};

// SpriteDesc::texture for an untextured sprite: a quad of the tint colour.
inline constexpr uint32_t kNoTexture = 0xFFFFFFFFu;
// InstanceDesc::emissive_ramp / set_segment_emissive() for no ramp.
inline constexpr uint32_t kNoRamp = 0xFFFFFFFFu;

// A camera-facing textured quad: three.js' Sprite, with SpriteMaterial's parameters.
struct SpriteDesc {
    uint32_t texture = kNoTexture;          // as returned by add_texture()
    std::array<float, 3> position{0, 0, 0}; // world anchor
    // three.js' sprite.scale: width and height in world units. Without kSpriteSizeAttenuation a perspective
    // camera multiplies them by the anchor's view depth (a constant size on screen: the size at depth 1); an
    // orthographic one leaves them as they are. Exactly three.js' sprite vertex shader.
    std::array<float, 2> scale{1, 1};
    std::array<float, 2> center{0.5f,
                                0.5f}; // three.js' sprite.center: where the anchor is in the quad, (0, 0) bottom-left
    float rotation = 0.0f;             // radians, counter-clockwise on screen (SpriteMaterial.rotation)
    std::array<float, 4> color{1, 1, 1, 1}; // tint multiplied into the texture: linear RGB, alpha = opacity
    uint32_t flags = kSpriteSizeAttenuation | kSpriteDepthTest;
    // Draw order follows three.js: by render_order (ascending), then back to front, then by id.
    float render_order = 0.0f;
};

// A textured quad lying in the world: three.js' Mesh of a PlaneGeometry(1, 1) with a MeshBasicMaterial that
// has a map. Unlit, alpha-blended, double-sided, never written to depth and never returned by pick().
struct QuadDesc {
    uint32_t texture = kNoTexture; // as returned by add_texture(); kNoTexture draws the tint alone
    // Places the unit square (x and y in [-0.5, 0.5], z = 0) in the world; column-major. The texture's top
    // row lies along the square's y = +0.5 edge and its left column along x = -0.5 (an image stands upright
    // seen from +z with y up): for a grid whose first row is at the low y edge, give y a negative scale.
    std::array<float, 16> model{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    std::array<float, 4> color{1, 1, 1, 1}; // tint multiplied into the texture: linear RGB, alpha = opacity
    // InstanceFlags, of which a quad reads: kHidden, kClipped (cut by the section planes), kOnTop (drawn
    // over the model with no depth test; clear, the model hides it where it is in front), kDepthOffset
    // (pulled in front of a face it lies on) and kNearest.
    uint32_t flags = 0;
    // Draw order among quads, as three.js: by render_order (ascending), then back to front (by the square's
    // centre), then by id. Depth-tested quads are drawn after the transparent instances, kOnTop quads after
    // the kOnTop instances; sprites come after both.
    float render_order = 0.0f;
};

struct GeometryDesc {
    Topology topology = Topology::Triangles;
    const float *positions = nullptr; // 3 per vertex
    size_t vertex_count = 0;
    const float *normals = nullptr;    // optional, 3 per vertex
    const uint32_t *colors = nullptr;  // optional, packed RGBA8 per vertex, linear
    const float *morph = nullptr;      // optional single morph target, 3 per vertex
    const uint32_t *indices = nullptr; // optional; non-indexed geometry draws 0..vertex_count-1
    size_t index_count = 0;
    const uint32_t *segments = nullptr; // optional [start, count] pairs in index units; default one segment
    size_t segment_count = 0;
    const float *distances = nullptr; // optional, lines: distance along the line at each vertex (for dashes)
    // Optional, lines that are the edges of a surface: 3 per vertex, and no vertex shared between lines. For
    // each of the (one or two) faces meeting at the line, the vector in the face from the line square into it,
    // as long as the face goes: one at the line's first vertex, the other at its second (zero: no face). Such
    // an edge is drawn at the depth of its own faces, which then need no kDepthBack for it to win over them.
    const float *edge_faces = nullptr;
    // Optional, with edge_faces: one per line, how far the larger of the smooth faces meeting at it goes from it. A
    // face of a curved surface goes on over the triangles it is made of, where edge_faces ends with the first one.
    // What an edge fades by as it gets small on screen (Renderer::set_edge_min_face); default: the longer of its
    // two edge_faces. Below 0: it goes by how far apart the parts around it are instead, which is that much.
    const float *edge_sizes = nullptr;
    // Optional, triangles: per segment, non-zero where it is not a closed surface. A section cap (kCapped)
    // leaves those out: with no inside, they would only upset the count for the closed ones.
    const uint8_t *open_segments = nullptr;
};

struct InstanceDesc {
    std::array<float, 16> model{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}; // column-major
    std::array<float, 4> color{1, 1, 1, 1};                                      // linear RGBA
    uint32_t flags = 0;
    float morph_influence = 0.0f;
    // three.js MeshStandardMaterial parameters; `specular` false = Lambert (diffuse only).
    float metalness = 0.0f;
    float roughness = 1.0f;
    bool specular = true;
    // Lines: width in pixels; points: side in pixels (squares, like three.js). Above 1 they are drawn as
    // screen-space quads.
    float line_width = 1.0f;
    // Lines: dash and gap lengths, in the geometry's `distances` units (three.js' dashSize / gapSize); a
    // zero dash draws solid.
    float dash = 0.0f;
    float gap = 0.0f;
    // Draw order among the instances drawn sorted, as three.js' Object3D.renderOrder: the transparent ones
    // (ascending render_order, then back to front by the centre of their bounds, then by id) and the kOnTop
    // ones (ascending render_order, the opaque before the transparent, then by id). Opaque instances are
    // depth-tested and drawn in id order whatever it is.
    float render_order = 0.0f;
    // kDepthOffset triangles: how far, in world units, the overlay comes towards the camera at least. It always
    // comes two pixels' worth (enough for a face it lies on); this is for a modelled gap it should win across at
    // any zoom, such as a box drawn over a model whose plates lie a few centimetres outside it. It is measured along
    // the line of sight: a gap d square to the face, seen at an angle a from square on, takes d / cos(a). 0 = pixels
    // only.
    float depth_reach = 0.0f;
    // Light the surface gives off, added after the lighting: linear RGB times strength, above 1 for a glow
    // (kept by PostSettings::hdr, and bloomed). `emissive_ramp` (add_emissive_ramp; kNoRamp = none) makes it
    // change over time instead, and replaces `emissive`.
    std::array<float, 3> emissive{0, 0, 0};
    uint32_t emissive_ramp = kNoRamp;
};

// What is under a pixel: the nearest pickable triangle or point there.
struct PickResult {
    bool hit = false;
    uint32_t instance = 0; // instance id, as returned by add_instance()
    uint32_t segment = 0;  // segment index within the instance's geometry
    // Triangles: triangle index in the geometry's original index list (index position / 3). Points: the
    // point's position in the index list (its vertex index when the geometry has no indices).
    uint32_t triangle = 0;
    uint32_t topology = 0; // what was hit, as Topology: 0 a triangle, 2 a point
    float world[3] = {0, 0, 0};
    // What to snap to there (a measurement, a port), in the world as drawn (morphed, placed): `vertex` the
    // corner of the hit triangle nearest to `world`, `edge` the nearest point on that triangle's three sides
    // (which include the diagonals a face is triangulated with). For a point both are the point itself.
    float vertex[3] = {0, 0, 0};
    float edge[3] = {0, 0, 0};
};

struct RenderStats {
    uint32_t geometries = 0;
    uint32_t instances = 0;
    uint64_t clusters_total = 0;
    uint64_t clusters_drawn = 0;
    uint64_t triangles_total = 0;
    uint64_t triangles_drawn = 0;
    uint64_t clusters_occluded = 0;
    // Line instances drawn in chunks of consecutive segments (a model's feature edges; where the CPU culls, only
    // those up to a pixel wide): how many chunks there are, and how many were in view and, where the GPU culls,
    // not hidden behind the faces.
    uint64_t line_chunks_total = 0;
    uint64_t line_chunks_drawn = 0;
    // Of those drawn, the chunks of feature edges small enough on screen for the cheaper depth (set_edge_lod).
    uint64_t line_chunks_far = 0;
    // The vertices those chunks were drawn with: what the lines cost a frame, whichever way they are drawn. A
    // feature edge is 12 as a strip and 2 as a line, so a model seen whole should stay near 2 an edge.
    uint64_t line_vertices_drawn = 0;
    uint32_t draw_calls = 0;
    double cull_ms = 0.0;
    // GPU culling: the drawn / occluded counts live on the GPU and are only filled in by read_cull_stats().
    bool gpu_culled = false;
    // GPU timing (set_gpu_timing, needs the device's timestamp-query feature): the passes of an earlier frame
    // (`gpu_timing_frame`, a serial; 0: none yet), read back a few frames late without waiting for the GPU.
    // With GPU culling, that frame's drawn counts come along (`gpu_counts_frame`) and fill the fields above
    // that read_cull_stats() would otherwise be needed for, a few frames late.
    static constexpr uint32_t kMaxGpuPasses = 8;
    uint64_t gpu_timing_frame = 0;
    uint64_t gpu_counts_frame = 0;
    uint32_t gpu_pass_count = 0;
    const char *gpu_pass_names[kMaxGpuPasses] = {};
    double gpu_pass_ms[kMaxGpuPasses] = {};
    // From the first pass's start to the last pass's end (the passes plus the gaps between them).
    double gpu_span_ms = 0.0;
};

class Renderer {
public:
    // 255 = the most a u8 local index addresses. No mesh-shader limit applies to vertex pulling, and flat-shaded
    // CAD (1.65 vertices per triangle) filled 64-vertex clusters at ~38 of 124 triangles.
    static constexpr uint32_t kClusterMaxVertices = 255;
    static constexpr uint32_t kClusterMaxTriangles = 124;
    static constexpr uint32_t kSampleCount = 4;

    // `color_format` is the format of every target passed to render(). The renderer writes sRGB-encoded
    // values itself, so pass a non-sRGB (unorm) format.
    //
    // Depth is reversed-Z in a 32-bit float buffer (near 1, far 0), for a precision that is near-constant
    // relative to the distance. Section caps also need a stencil: the device should be created with the
    // optional depth32float-stencil8 feature where the adapter has it (WGPUFeatureName_Depth32FloatStencil8,
    // "depth32float-stencil8" in the browser); without it caps fall back to 24-bit depth + stencil.
    Renderer(WGPUDevice device, WGPUTextureFormat color_format);
    ~Renderer();
    Renderer(const Renderer &) = delete;
    Renderer &operator=(const Renderer &) = delete;

    uint32_t add_geometry(const GeometryDesc &desc);
    // add_geometry in two steps, for a host that keeps the work off the thread that draws. prepare_geometry is
    // nearly all of it (clusters, cull records, the buffers' contents) and touches no device: it runs on any
    // thread, or in another instance of the module (a browser worker). It appends one record to `out`, which
    // add_prepared_geometry then only uploads: the same geometry add_geometry(desc) makes. `bytes` must be
    // 4-byte aligned, and of this build (anything else throws); `*used` is how long the record was.
    static void prepare_geometry(const GeometryDesc &desc, std::vector<uint8_t> &out);
    uint32_t add_prepared_geometry(const uint8_t *bytes, size_t size, size_t *used = nullptr);
    void update_colors(uint32_t geometry, const uint32_t *colors, size_t count);
    void update_morph(uint32_t geometry, const float *morph, size_t vertex_count);
    void remove_geometry(uint32_t geometry);
    uint32_t segment_count(uint32_t geometry) const;

    uint32_t add_instance(uint32_t geometry);
    void set_instance(uint32_t instance, const InstanceDesc &desc);
    // The instance's model matrix alone (column-major), everything else as it was last set: what an
    // animation moves each frame.
    void set_instance_model(uint32_t instance, const float model[16]);
    const InstanceDesc &instance_desc(uint32_t instance) const;
    // Two u32 per segment: RGBA8 colour override (alpha 0 = no override) and SegmentFlags.
    void set_segment_states(uint32_t instance, const uint32_t *packed, size_t segment_count);
    void remove_instance(uint32_t instance);
    // Every geometry, instance, sprite, quad and texture, and every point light, emissive ramp and emitter
    // (the post-processing and the environment stay).
    void clear();

    // `proj_gl` is an OpenGL-convention projection (clip z in [-1, 1], e.g. three.js); it is remapped to
    // WebGPU's [0, 1] here, reversed (near 1, far 0). Matrices are column-major.
    void set_camera(const float view[16], const float proj_gl[16], bool orthographic);
    // The renderer's own camera (camera_controller.h): the host maps its input to orbit / pan / zoom / fit
    // and the matrices follow. Off by default, when set_camera() is the camera. Switched on, render() and
    // pick() take the view and the projection from the controller instead, for the aspect of the target
    // they are given, with near and far around bounds(); set_camera() is then ignored until it is switched
    // off again. The controller can be driven either way, e.g. framed before it is switched on.
    CameraController &camera() {
        return camera_;
    }
    const CameraController &camera() const {
        return camera_;
    }
    void set_camera_controlled(bool controlled) {
        camera_controlled_ = controlled;
    }
    bool camera_controlled() const {
        return camera_controlled_;
    }
    void set_background(float r, float g, float b, float a = 1.0f); // sRGB-encoded, as written to the target
    // Ambient irradiance and headlight intensity, in three.js units (AmbientLight / DirectionalLight).
    void set_lighting(float ambient, float headlight);
    // `occlusion` allows GPU culling with two-pass occlusion culling (used from 2M triangles); off, the CPU
    // culls (frustum, cone).
    void set_culling(bool frustum, bool cone, bool occlusion = true);
    // Feature edges (GeometryDesc::edge_faces) up to a pixel wide are plain lines, 2 vertices an edge (wider ones:
    // strips, 12). They follow their faces' depth sample by sample. Where the GPU culls, a chunk of 64 of them whose
    // bounding sphere is under `far_radius_px` pixels on screen takes the lines' own depth instead, a little towards
    // the camera, which costs less. The number holds for pictures up to 1080 pixels high; in higher ones it grows with
    // the height, so that the same view takes the same chunks for far ones. 0: none does. Infinity: all do that lie
    // wholly in front of the camera. Default 48.
    void set_edge_lod(float far_radius_px);
    // Samples per pixel of the scene targets: 4 (multisampled, the default) or 1 (no antialiasing, drawn
    // straight into the target). A host may drop to 1 while the camera moves and go back to 4 once still.
    void set_sample_count(uint32_t samples);
    uint32_t sample_count() const;
    // GPU pass timing by timestamp queries, where the device has the timestamp-query feature (else ignored):
    // 0 off (the default), 1 each pass of the frame timed as it is, 2 also the last
    // render pass split into its triangles and the rest (lines and feature edges, caps, the transparent),
    // and the HZB build split from the late cull. 2 adds a pass and its target load / store: a diagnosis.
    void set_gpu_timing(int mode);
    // Feature edges (GeometryDesc::edge_faces) run together where they are dense (a grating far away) and paint the
    // surface over in the line colour, so there they fade. By GeometryDesc::edge_sizes: an edge neither of whose
    // smooth faces is `min_face_px` pixels wide on screen is left out, and is whole at EDGE_WHOLE times that
    // (shaders.h); one of a part that stands clear of the next is left out where the two are less than 2 times
    // `min_face_px` apart, and is whole at 3 times. 0: every edge is drawn. Default 1.5.
    void set_edge_min_face(float min_face_px);
    // Section planes: `count` (at most kMaxClipPlanes) planes as (nx, ny, nz, constant), three.js' Plane. A
    // point p of a kClipped instance is cut away where dot(n, p) + constant < 0 for any plane.
    static constexpr size_t kMaxClipPlanes = 6;
    void set_clip_planes(const float *planes, size_t count);
    // Section caps (default off): the cut through every opaque kCapped | kClipped instance is filled with a
    // lit face on each section plane, as three.js' stencil capping does. The instance must be closed solids
    // (but for its GeometryDesc::open_segments): back faces minus front faces on the kept side of a plane
    // count the solid's interior there.
    void set_section_caps(bool enabled);
    // One colour for every cap (linear RGB); alpha 0 (the default) gives each cap its instance's base colour.
    void set_section_cap_color(float r, float g, float b, float a = 1.0f);

    // Textures for sprites and quads: width x height RGBA8 texels, top row first, sRGB-encoded with straight
    // alpha (canvas pixels). `mipmaps` builds the mip chain a label needs to stay sharp when drawn small; off,
    // the texture is the one level, which is what an image replaced often wants (nothing is filtered on the
    // CPU). update_texture() with the size the texture has writes into it in place -- no allocation, and for
    // a texture without mipmaps a single upload, cheap enough for every frame -- and with another size makes
    // the texture again; the id, and whether it has mipmaps, stay.
    uint32_t add_texture(const uint8_t *rgba, uint32_t width, uint32_t height, bool mipmaps = true);
    void update_texture(uint32_t texture, const uint8_t *rgba, uint32_t width, uint32_t height);
    void remove_texture(uint32_t texture); // sprites and quads still using it are not drawn

    // Sprites are drawn after everything else, alpha-blended and sorted; pick() never returns them.
    uint32_t add_sprite();
    void set_sprite(uint32_t sprite, const SpriteDesc &desc);
    void remove_sprite(uint32_t sprite);

    // Textured quads in the world (QuadDesc): a map, a grid of values or an image laid on a plane.
    uint32_t add_quad();
    void set_quad(uint32_t quad, const QuadDesc &desc);
    void remove_quad(uint32_t quad);

    // Realistic visuals (effects.h). Nothing here costs anything until it is used: the defaults draw exactly
    // as before.
    //
    // Post-processing: HDR target, tone mapping, exposure, bloom.
    void set_post(const PostSettings &post);
    const PostSettings &post() const;
    // The presentation mode: the sea, the sun with its shadows, weathering and paint, the steel materials and segment
    // finishes. Off by default, and only this call switches it: set_ocean(), set_appearance(), set_steel_materials(),
    // set_segment_material() and set_segment_finish() keep what they are given, but while the mode is off nothing of
    // it is compiled, put on the GPU or drawn; the picture, animating() and the cost of a frame are those of a
    // renderer that never got the calls. Switched on, what they were given last takes effect, and OceanDesc::enabled
    // and AppearanceDesc::realistic say which of it is drawn. The mode has shaders, pipelines and frame data of its
    // own, made here and in the next frames: the first of those takes longer. Switching it off lets go of all of
    // that, puts back the background, environment, section caps and near plane the ocean had taken over (see
    // set_ocean()), and keeps the settings for the next time. The renderers of a device share the mode's shaders and
    // pipelines: those go when the last one switches it off. Not per frame: each switch makes GPU objects anew.
    void set_presentation_mode(bool on);
    bool presentation_mode() const;
    // Image-based lighting.
    void set_environment(const EnvironmentDesc &env);
    const EnvironmentDesc &environment() const;
    // "Realistic" shading mode (effects.h AppearanceDesc): a world-space sun instead of the camera
    // headlight, per-instance jitter, and waterline/underside weathering. Sanitized first (fx::
    // sanitize_appearance). Off by default. Drawn in the presentation mode alone (set_presentation_mode): while that
    // is off, the settings are only kept.
    void set_appearance(const AppearanceDesc &appearance);
    const AppearanceDesc &appearance() const;
    // The environment image: `width` x `height` linear RGB floats (3 per texel), equirectangular, row 0 at the
    // zenith. Resampled to the renderer's own size. reset_environment_map() goes back to the procedural studio.
    void set_environment_map(const float *rgb, uint32_t width, uint32_t height);
    // The same from the bytes of a Radiance .hdr file; throws std::runtime_error when it cannot be read.
    void set_environment_hdr(const uint8_t *bytes, size_t size);
    void reset_environment_map();
    // A wind-driven FFT ocean (effects.h OceanDesc), drawn after the opaque model and section caps, before
    // the transparent instances, against the renderer's own depth buffer. Sanitized first (fx::sanitize_
    // ocean): invalid fields fall back to a safe default rather than breaking the simulation. While it is
    // enabled and no custom environment map is set (set_environment_map / set_environment_hdr), it also
    // supplies the environment's image: a procedural sky (fx::ocean_sky_environment), replacing the
    // procedural studio as the IBL source the ocean (and the model's own PBR surfaces) reflect, and sets
    // set_background() to that sky's own horizon colour (a flat stand-in for a full per-pixel sky render,
    // which needs a screen-space ray reconstruction). Switching the ocean off puts back the environment and the
    // background there were before it, except what the host has set itself meanwhile: that stays. animating() is true
    // while it is on. All of this in the presentation mode alone (set_presentation_mode): while that is off, `desc` is
    // only kept, and the sea is off whatever OceanDesc::enabled says.
    void set_ocean(const OceanDesc &desc);
    const OceanDesc &ocean() const;
    // The clock every time-dependent effect reads (flicker, emissive ramps, particles), in seconds.
    void set_time(double seconds);
    double time() const;
    // Point lights: at most kMaxPointLights are lit at once (the first ones, by id, that are on).
    static constexpr size_t kMaxPointLights = 16;
    uint32_t add_point_light();
    void set_point_light(uint32_t light, const PointLightDesc &desc);
    void remove_point_light(uint32_t light);
    // Emissive ramps, shared by the instances and segments that use them: at most kMaxEmissiveRamps.
    static constexpr size_t kMaxEmissiveRamps = 255;
    uint32_t add_emissive_ramp();
    void set_emissive_ramp(uint32_t ramp, const EmissiveRampDesc &desc);
    void remove_emissive_ramp(uint32_t ramp); // what used it glows no more
    // Segments `segments[0 .. count)` of an instance glow with `ramp` (kNoRamp: as the instance does), over
    // InstanceDesc::emissive: one object of a batched geometry. Kept apart from set_segment_states().
    void set_segment_emissive(uint32_t instance, const uint32_t *segments, size_t count, uint32_t ramp);
    // Segments `segments[0 .. count)` of an instance get their OWN roughness (clamped 0..1), over
    // InstanceDesc::roughness -- a structure's own paint "finish" (semi-gloss vs matte), one object of a
    // batched geometry, kept apart from set_segment_states() the same way set_segment_emissive is.
    // `roughness < 0` (or NaN) clears the override: the segment reads the instance's own roughness again. Drawn in the
    // presentation mode alone (set_presentation_mode): while that is off, the values are only kept.
    void set_segment_finish(uint32_t instance, const uint32_t *segments, size_t count, float roughness);
    // The SteelMaterial table (effects.h): at most kMaxSteelMaterials entries, shared by every instance and
    // segment that points at one by index (set_segment_material) -- replaces this call's own previous
    // contents, not merged with it. `count` past kMaxSteelMaterials is clamped (the extra materials are
    // dropped, not an error). Drawn in the presentation mode alone (set_presentation_mode): while that is off, the
    // table is only kept.
    void set_steel_materials(const SteelMaterial *materials, size_t count);
    // Segments `segments[0 .. count)` of an instance take their colour, roughness, orange-peel strength and
    // weathering/rust bias from `materials[material_index]` (set_steel_materials) instead of their own
    // vertex/segment colour and InstanceDesc::roughness / set_segment_finish. Only a colour override with
    // kSegmentMatte (set_segment_states), the selection highlight, wins over a material. `material_index < 0`
    // (or >= kMaxSteelMaterials) clears the material: the segment is shaded exactly as it would be without this
    // call. So it is while the table has no such entry; the index is kept, and counts once the table has one. Drawn in
    // the presentation mode alone (set_presentation_mode): while that is off, the indices are only kept.
    void set_segment_material(uint32_t instance, const uint32_t *segments, size_t count, int32_t material_index);
    // Particle emitters (EmitterDesc); each draws at most kMaxParticlesPerEmitter at once.
    static constexpr uint32_t kMaxParticlesPerEmitter = 4096;
    uint32_t add_emitter();
    void set_emitter(uint32_t emitter, const EmitterDesc &desc);
    void remove_emitter(uint32_t emitter);
    // Whether a frame drawn now could differ from one drawn a moment later at a later time(): a flickering
    // light, a running ramp or live particles. A host drawing on demand keeps drawing while this is true.
    bool animating() const;

    void render(WGPUTextureView target, uint32_t width, uint32_t height);

    // GPU picking at pixel (x, y) of a width x height target (origin top-left), with the camera of the
    // last set_camera() (or the controller's, see camera()). Renders only that pixel (a pick matrix narrows the
    // frustum, so cluster culling drops nearly everything), reads it back asynchronously and calls `done` -- from the
    // browser's event loop on the web; natively once the device is polled. Points are found as squares of their drawn
    // size, at least kPickPointPixels across, unless a triangle is in front; lines are not pickable.
    static constexpr uint32_t kPickPointPixels = 6;
    void pick(uint32_t x, uint32_t y, uint32_t width, uint32_t height, std::function<void(const PickResult &)> done,
              bool snap = true);
    const RenderStats &stats() const {
        return stats_;
    }
    // The last frame's stats with the GPU culling counts read back (drawn clusters / triangles, occluded
    // clusters). Asynchronous like pick(); with CPU culling it calls back with stats() as they are.
    void read_cull_stats(std::function<void(const RenderStats &)> done);

    // World-space bounds of all visible instances and quads: min xyz, max xyz. Empty scene -> all zeros.
    std::array<float, 6> bounds() const;

private:
    struct Impl;
    void apply_controlled_camera(uint32_t width, uint32_t height);
    void paint_segments(uint32_t instance, const uint32_t *segments, size_t count, bool finish, uint8_t value);

    std::unique_ptr<Impl> impl_;
    RenderStats stats_;
    CameraController camera_;
    bool camera_controlled_ = false;
};

} // namespace adacpp::render
