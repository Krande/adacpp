#pragma once
// The one GLB reader the diff and the clash check share: locate the chunks, parse the JSON, and hand
// out bounds-checked views of a node's primitive. Every index and byte range taken from the file is
// checked before it is used; a failed check throws std::runtime_error saying which one. Nothing here
// returns an empty result for input it could not read.
//
// Portable (nlohmann json + meshoptimizer only), so the wasm targets use it on a fetched buffer and
// the native ones on an mmap. EXT_/KHR_meshopt_compression bufferViews are decoded per view.

#include <array>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef __EMSCRIPTEN__
#include "../cad/posix_compat.h"
#endif

#include <json.hpp>
#include "glb_checks.h"
#include <meshoptimizer.h> // raw decode-into-buffer (decode straight into a disk-backed mmap)

namespace adacpp {
namespace gdiff {

// Only spill a meshopt-decoded bufferView to disk when it exceeds this — small/common nodes decode in
// RAM (fast); a larger (>512 MiB) material chunk goes disk-backed so it can't blow RSS. Tuned so the
// disk path's msync+page-fault overhead is only paid when RAM decode would actually be dangerous.
constexpr size_t kDiskDecodeThreshold = 512ull << 20; // 512 MiB

// A readable byte source + element stride. ``owner`` keeps the backing alive: a disk-backed mmap
// (DiskBuf) or a RAM vector for a meshopt-decoded bufferView, or null when ``ptr`` points straight
// into the input mmap (raw bufferView).
struct ByteView {
    const unsigned char *ptr = nullptr;
    size_t stride = 0;
    std::shared_ptr<void> owner;
};

#ifndef __EMSCRIPTEN__
// A decoded bufferView living in an unlinked temp file, mmap'd. The decode writes the whole buffer,
// but it's FILE-backed so the kernel writes dirty pages back to disk (RSS stays bounded by the dirty
// limit, not the buffer size) — this is what lets a single >2 GB material node be summarised without
// holding it in RAM. Reads during folding page-fault from disk; pages are reclaimable under pressure.
struct DiskBuf {
    void *m = nullptr;
    size_t size = 0;
    int fd = -1;
    DiskBuf() = default;
    // Owns the mapping and the descriptor: a copy would unmap and close them twice. Held only
    // through a shared_ptr, so it is never moved either.
    DiskBuf(const DiskBuf &) = delete;
    DiskBuf &operator=(const DiskBuf &) = delete;
    DiskBuf(DiskBuf &&) = delete;
    DiskBuf &operator=(DiskBuf &&) = delete;
    ~DiskBuf() {
        if (m && m != MAP_FAILED)
            ::munmap(m, size);
        if (fd >= 0)
            ::close(fd);
    }
};

inline std::shared_ptr<DiskBuf> decode_to_disk(const unsigned char *enc, size_t enc_size, size_t count, size_t stride,
                                               int mode) { // 0 ATTRIBUTES, 1 TRIANGLES, 2 INDICES
    size_t dsize = count * stride;
    if (dsize == 0)
        return nullptr;
    std::string tmpl = adacpp::temp_template("adacpp_diffdec");
    int fd = ::mkstemp(tmpl.data());
    if (fd < 0)
        return nullptr;
    ::unlink(tmpl.c_str()); // disk space freed on close; no path left behind
    auto db = std::make_shared<DiskBuf>();
    db->fd = fd;
    if (::ftruncate(fd, (off_t) dsize) != 0)
        return nullptr;
    void *m = ::mmap(nullptr, dsize, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED)
        return nullptr;
    db->m = m;
    db->size = dsize;
    int rc = mode == 2   ? ::meshopt_decodeIndexSequence(m, count, stride, enc, enc_size)
             : mode == 1 ? ::meshopt_decodeIndexBuffer(m, count, stride, enc, enc_size)
                         : ::meshopt_decodeVertexBuffer(m, count, stride, enc, enc_size);
    if (rc != 0)
        return nullptr;
    ::msync(m, dsize, MS_SYNC);         // force decoded bytes out to the temp file
    ::madvise(m, dsize, MADV_DONTNEED); // drop them from RSS; folding re-faults what it touches
    return db;
}
#endif

// The chunks of a GLB. ``bin`` is null (size 0) when the file has no BIN chunk.
struct GlbChunks {
    const unsigned char *json = nullptr;
    size_t json_size = 0;
    const unsigned char *bin = nullptr;
    size_t bin_size = 0;
};

// Locate the JSON and BIN chunks, checking the header against the buffer. Throws std::runtime_error
// saying which check failed.
inline GlbChunks glb_chunks(const unsigned char *data, size_t size) {
    if (size < 20)
        throw std::runtime_error("not a GLB: " + std::to_string(size) + " bytes is too short for the 20-byte header");
    if (std::memcmp(data, "glTF", 4) != 0)
        throw std::runtime_error("not a GLB: bad magic (expected 'glTF')");
    uint32_t json_len;
    std::memcpy(&json_len, data + 12, 4);
    if (std::memcmp(data + 16, "JSON", 4) != 0)
        throw std::runtime_error("malformed GLB: the first chunk is not JSON");
    if ((uint64_t) 20 + json_len > size)
        throw std::runtime_error("truncated GLB: the JSON chunk (" + std::to_string(json_len) +
                                 " bytes) runs past the end of the data");
    GlbChunks c;
    c.json = data + 20;
    c.json_size = json_len;
    const uint64_t bin_hdr = (uint64_t) 20 + json_len;
    if (bin_hdr + 8 <= size) {
        uint32_t bin_len;
        std::memcpy(&bin_len, data + bin_hdr, 4);
        if (std::memcmp(data + bin_hdr + 4, "BIN\0", 4) != 0)
            throw std::runtime_error("malformed GLB: the second chunk is not BIN");
        if (bin_hdr + 8 + bin_len > size)
            throw std::runtime_error("truncated GLB: the BIN chunk (" + std::to_string(bin_len) +
                                     " bytes) runs past the end of the data");
        c.bin = data + bin_hdr + 8;
        c.bin_size = bin_len;
    } else if (bin_hdr < size && json_len % 4 == 0) {
        // Bytes after an aligned JSON chunk start a chunk header; fewer than 8 is a cut-off one.
        throw std::runtime_error("truncated GLB: the BIN chunk header is cut off");
    }
    return c;
}

// Resolve an accessor to a ByteView. meshopt bufferViews are decoded — disk-backed when ``disk`` (so
// a huge node never sits in RAM), else into a RAM vector (small models / wasm). Raw bufferViews point
// straight into the mmap'd BIN. Every index and byte range is checked against the BIN chunk
// (``bin_size`` bytes) in O(1); throws std::runtime_error naming the failed check.
inline ByteView resolve_accessor(const njson &acc, const njson &bvs, const unsigned char *bin, size_t bin_size,
                                 size_t elem, bool disk) {
    if (!acc.is_object())
        throw std::runtime_error("malformed GLB: accessor is not an object");
    if (!acc.contains("bufferView") || !acc["bufferView"].is_number_integer())
        throw std::runtime_error("malformed GLB: accessor has no bufferView (sparse/zero accessors are unsupported)");
    const njson &bv = glb_at(bvs, acc["bufferView"].get<int64_t>(), "bufferView");
    if (!bv.is_object())
        throw std::runtime_error("malformed GLB: bufferView is not an object");
    if (acc.contains("sparse"))
        throw std::runtime_error("unsupported GLB: sparse accessors are not implemented");
    const uint64_t acc_off = glb_uint(acc, "byteOffset", "accessor", false);
    const uint64_t count = glb_uint(acc, "count", "accessor", true);

    // KHR_meshopt_compression is the ratified name of the same format as EXT_meshopt_compression.
    const njson *e = nullptr;
    auto ext = bv.find("extensions");
    if (ext != bv.end() && ext->is_object()) {
        if (ext->contains("EXT_meshopt_compression"))
            e = &(*ext)["EXT_meshopt_compression"];
        else if (ext->contains("KHR_meshopt_compression"))
            e = &(*ext)["KHR_meshopt_compression"];
    }
    if (e) {
        const MeshoptView m = meshopt_view(*e, bin_size);
        if (m.filter != MeshoptFilter::None)
            throw std::runtime_error(std::string("unsupported GLB: meshopt filter '") + kMeshoptFilters[int(m.filter)] +
                                     "' is not implemented");
        const uint64_t bo = m.offset, bl = m.length, cnt = m.count, stride = m.stride, dsize = m.decoded;
        const int mode = m.mode;
        // The accessor must lie inside the decoded view (stride is the decoded element size).
        if (elem > stride || acc_off > dsize || span_bytes(count, elem, stride, "accessor") > dsize - acc_off)
            throw std::runtime_error("malformed GLB: accessor runs past its decoded bufferView");
        const unsigned char *enc = bin + bo;
#ifndef __EMSCRIPTEN__
        // Disk-spill only the huge nodes; everything else decodes in RAM (no msync/page-fault cost).
        if (disk && dsize > kDiskDecodeThreshold) {
            if (auto db = decode_to_disk(enc, bl, cnt, stride, mode))
                return {(const unsigned char *) db->m + acc_off, (size_t) stride, db};
            // decode_to_disk failed (no /tmp, or corrupt data) -> fall through to RAM, which reports it
        }
#endif
        auto vec = std::make_shared<std::vector<unsigned char>>(dsize);
        int rc = mode == 0   ? ::meshopt_decodeVertexBuffer(vec->data(), cnt, stride, enc, bl)
                 : mode == 1 ? ::meshopt_decodeIndexBuffer(vec->data(), cnt, stride, enc, bl)
                             : ::meshopt_decodeIndexSequence(vec->data(), cnt, stride, enc, bl);
        if (rc != 0 && dsize > 0)
            // NOLINTNEXTLINE(clang-analyzer-security.ArrayBound): meshopt_view found the mode in this very table
            throw std::runtime_error(std::string("corrupt GLB: meshopt ") + kMeshoptModes[mode] +
                                     " bufferView failed to decode");
        return {vec->data() + acc_off, (size_t) stride, vec};
    }

    // (A compressed bufferView names its fallback buffer in "buffer"; only the raw path reads that one.)
    if (bv.contains("buffer") && glb_uint(bv, "buffer", "bufferView", false) != 0)
        throw std::runtime_error("unsupported GLB: only buffer 0 (the BIN chunk) is supported");
    const uint64_t view_off = glb_uint(bv, "byteOffset", "bufferView", false);
    const uint64_t view_len = glb_uint(bv, "byteLength", "bufferView", true);
    check_view(view_off, view_len, bin_size, "BIN chunk", "BIN");
    const uint64_t stride = glb_uint(bv, "byteStride", "bufferView", false, elem);
    check_elements(acc_off, count, elem, stride, view_len);
    return {bin + view_off + acc_off, (size_t) stride, nullptr};
}

// Bytes per index for an index accessor's componentType (5121 u8, 5123 u16, 5125 u32).
inline size_t index_size(const njson &iacc) {
    const int64_t ct = iacc.is_object() ? iacc.value("componentType", (int64_t) 5125) : 0;
    if (ct == 5125)
        return 4;
    if (ct == 5123)
        return 2;
    if (ct == 5121)
        return 1;
    throw std::runtime_error("malformed GLB: index componentType " + std::to_string(ct) + " is not 5121, 5123 or 5125");
}

// ---- the GLB as a document ---------------------------------------------------------------------

// A parsed GLB: its JSON and its BIN chunk (null, size 0, when it has none). ``bin`` points into the
// caller's buffer, which must outlive the GlbDoc.
struct GlbDoc {
    njson json;
    const unsigned char *bin = nullptr;
    size_t bin_size = 0;
};

// Check the container and parse the JSON chunk. Throws std::runtime_error with the reason.
inline GlbDoc glb_parse(const unsigned char *data, size_t size) {
    const GlbChunks chunks = glb_chunks(data, size);
    GlbDoc doc;
    doc.bin = chunks.bin;
    doc.bin_size = chunks.bin_size;
    try {
        const char *jbeg = (const char *) chunks.json;
        doc.json = njson::parse(jbeg, jbeg + chunks.json_size);
    } catch (const std::exception &e) {
        throw std::runtime_error(std::string("malformed GLB: the JSON chunk does not parse: ") + e.what());
    }
    if (!doc.json.is_object())
        throw std::runtime_error("malformed GLB: the JSON chunk is not an object");
    return doc;
}

// The tables a viewer GLB's elements are read from. A viewer GLB is merged by material: one mesh node
// per material, and in the scene extras a ``draw_ranges_<node name>`` table mapping an element id to
// its [start, count) slice of that node's indices, with ``id_hierarchy[id] = [name, parent]``.
struct ViewerGlb {
    const njson *scene = nullptr; // the default scene
    const njson *extras = nullptr;
    const njson *nodes = nullptr;
    const njson *meshes = nullptr;
    const njson *accessors = nullptr;
    const njson *bufferViews = nullptr;
};

// Fill ``t`` from the JSON. False for a valid GLB that draws nothing (no meshes): no elements, not an
// error. Throws when it has meshes but not the tables that say what they are.
inline bool viewer_tables(const njson &j, ViewerGlb &t) {
    const bool has_meshes = j.contains("meshes") && j["meshes"].is_array() && !j["meshes"].empty();
    if (!has_meshes)
        return false;
    for (const char *key : {"scenes", "bufferViews", "accessors", "nodes"})
        if (!j.contains(key) || !j[key].is_array())
            throw std::runtime_error(std::string("malformed GLB: it has meshes but no '") + key + "' array");
    const njson &scene0 = glb_at(j["scenes"], (int64_t) glb_uint(j, "scene", "the GLB", false), "scene");
    if (!scene0.is_object() || !scene0.contains("extras") || !scene0["extras"].is_object())
        throw std::runtime_error("not a viewer GLB: the scene has no 'extras' element table");
    t.scene = &scene0;
    t.extras = &scene0["extras"];
    t.nodes = &j["nodes"];
    t.meshes = &j["meshes"];
    t.accessors = &j["accessors"];
    t.bufferViews = &j["bufferViews"];
    return true;
}

// Calls ``fn(id, name)`` for each element that id_hierarchy[id] = [name, parent] names; both strings are the
// JSON's own, and live as long as it does.
template <typename Fn> inline void each_element_name(const njson &extras, Fn &&fn) {
    auto h = extras.find("id_hierarchy");
    if (h != extras.end() && h->is_object())
        for (auto it = h->begin(); it != h->end(); ++it)
            if (it.value().is_array() && !it.value().empty() && it.value()[0].is_string())
                fn(it.key(), it.value()[0].template get_ref<const std::string &>());
}

// element id -> name.
inline std::unordered_map<std::string, std::string> element_names(const njson &extras) {
    std::unordered_map<std::string, std::string> name_of;
    each_element_name(extras, [&](const std::string &id, const std::string &name) { name_of[id] = name; });
    return name_of;
}

// node name -> node index, to resolve draw_ranges_<node name>.
inline std::unordered_map<std::string, int> node_indices(const njson &nodes) {
    std::unordered_map<std::string, int> node_idx;
    for (size_t i = 0; i < nodes.size(); ++i)
        if (nodes[i].is_object() && nodes[i].contains("name") && nodes[i]["name"].is_string())
            node_idx[nodes[i]["name"].get<std::string>()] = (int) i;
    return node_idx;
}

// ---- the placement of nodes ----------------------------------------------------------------------

using Mat4 = std::array<double, 16>; // column-major, as glTF writes it

inline Mat4 identity() {
    return {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
}

inline Mat4 mul(const Mat4 &a, const Mat4 &b) {
    Mat4 r{};
    for (int c = 0; c < 4; ++c)
        for (int row = 0; row < 4; ++row) {
            double s = 0;
            for (int k = 0; k < 4; ++k)
                s += a[k * 4 + row] * b[c * 4 + k];
            r[c * 4 + row] = s;
        }
    return r;
}

inline Mat4 local_matrix(const njson &node) {
    // .at(): a matrix / TRS array shorter than its type throws instead of reading past its end.
    if (node.contains("matrix")) {
        Mat4 m{};
        for (int k = 0; k < 16; ++k)
            m[k] = node["matrix"].at(k).get<double>();
        return m;
    }
    // T * R * S
    double t[3] = {0, 0, 0}, q[4] = {0, 0, 0, 1}, s[3] = {1, 1, 1};
    if (node.contains("translation"))
        for (int k = 0; k < 3; ++k)
            t[k] = node["translation"].at(k).get<double>();
    if (node.contains("rotation"))
        for (int k = 0; k < 4; ++k)
            q[k] = node["rotation"].at(k).get<double>();
    if (node.contains("scale"))
        for (int k = 0; k < 3; ++k)
            s[k] = node["scale"].at(k).get<double>();
    const double x = q[0], y = q[1], z = q[2], w = q[3];
    const double r[9] = {1 - 2 * (y * y + z * z), 2 * (x * y + z * w),     2 * (x * z - y * w),
                         2 * (x * y - z * w),     1 - 2 * (x * x + z * z), 2 * (y * z + x * w),
                         2 * (x * z + y * w),     2 * (y * z - x * w),     1 - 2 * (x * x + y * y)};
    Mat4 m{};
    for (int c = 0; c < 3; ++c)
        for (int row = 0; row < 3; ++row)
            m[c * 4 + row] = r[c * 3 + row] * s[c];
    m[12] = t[0];
    m[13] = t[1];
    m[14] = t[2];
    m[15] = 1;
    return m;
}

inline bool is_identity(const Mat4 &m) {
    const Mat4 i = identity();
    for (int k = 0; k < 16; ++k)
        if (m[k] != i[k])
            return false;
    return true;
}

// A stored point where its node's matrix places it.
inline void place(const Mat4 &m, const float f[3], double p[3]) {
    for (int k = 0; k < 3; ++k)
        p[k] = m[k] * f[0] + m[4 + k] * f[1] + m[8 + k] * f[2] + m[12 + k];
}

// Whether the matrix turns triangles over, so that they are seen from behind (its determinant is negative).
inline bool is_mirrored(const Mat4 &m) {
    return m[0] * (m[5] * m[10] - m[6] * m[9]) - m[4] * (m[1] * m[10] - m[2] * m[9]) +
               m[8] * (m[1] * m[6] - m[2] * m[5]) <
           0;
}

// The world matrix of every node, down from the scene's roots. A node that the scene doesn't reach has no
// place in it: it keeps the identity, so its points stay as they are stored, and the walk never gets to it.
// glTF's node graph is a strict tree: a node reached twice (it is its own descendant, has two parents or is
// twice in the scene) is malformed, and is refused, as a walk over a loop would not end.
inline std::vector<Mat4> world_matrices(const njson &scene, const njson &nodes) {
    std::vector<Mat4> world(nodes.size(), identity());
    std::vector<char> seen(nodes.size(), 0);
    std::vector<size_t> stack; // reached, children not yet looked at
    auto push = [&](const njson &ref, const Mat4 &parent) {
        if (!ref.is_number_integer() || ref.get<int64_t>() < 0 || uint64_t(ref.get<int64_t>()) >= nodes.size())
            throw std::runtime_error("malformed GLB: a scene or node refers to a node that is out of range");
        const size_t n = size_t(ref.get<int64_t>());
        if (seen[n])
            throw std::runtime_error("malformed GLB: node " + std::to_string(n) +
                                     " is reached twice (the node graph is not a tree)");
        seen[n] = 1;
        if (!nodes[n].is_object())
            throw std::runtime_error("malformed GLB: node " + std::to_string(n) + " is not an object");
        world[n] = mul(parent, local_matrix(nodes[n]));
        stack.push_back(n);
    };
    if (scene.contains("nodes"))
        for (const njson &r : scene["nodes"])
            push(r, identity());
    while (!stack.empty()) {
        const size_t n = stack.back();
        stack.pop_back();
        if (nodes[n].contains("children"))
            for (const njson &c : nodes[n]["children"])
                push(c, world[n]);
    }
    return world;
}

// A node's primitive, ready to read: every index it hands out has been checked against the index
// count by the caller's draw range (see draw_range) and every position against the position count.
struct PrimitiveView {
    ByteView pos, idx;         // idx.ptr is null for a non-indexed primitive (index i is vertex i)
    size_t index_bytes = 0;    // 1, 2 or 4
    size_t index_count = 0;    // indices, or vertices when not indexed
    size_t position_count = 0; // vertices
    bool triangles = true;     // false: points or lines, whose indices are not triangle triples

    // The i-th index; i < index_count (a draw range accepted by draw_range).
    uint32_t index(size_t i) const {
        if (!idx.ptr)
            return (uint32_t) i;
        const unsigned char *p = idx.ptr + i * idx.stride;
        if (index_bytes == 4) {
            uint32_t v;
            std::memcpy(&v, p, 4);
            return v;
        }
        if (index_bytes == 2) {
            uint16_t v;
            std::memcpy(&v, p, 2);
            return v;
        }
        return *p;
    }
    // Position of vertex ``vi``; throws when the index is past the position count.
    void position(uint32_t vi, float o[3]) const {
        if (vi >= position_count)
            throw std::runtime_error("malformed GLB: an index (" + std::to_string(vi) +
                                     ") is past the position count (" + std::to_string(position_count) + ")");
        std::memcpy(o, pos.ptr + (size_t) vi * pos.stride, 12);
    }
};

// The primitive of ``node`` (the first of its mesh: a viewer GLB has one per material node). False
// when the node draws nothing (no mesh, no primitive, no POSITION). Throws for a primitive that cannot
// be read as it is declared: an out-of-range index, a byte range past the BIN chunk, quantized
// positions, a triangle strip or fan, Draco.
inline bool node_primitive(const njson &node, const ViewerGlb &t, const unsigned char *bin, size_t bin_size, bool disk,
                           PrimitiveView &out) {
    if (!node.is_object() || !node.contains("mesh"))
        return false;
    const njson &mesh = glb_at(*t.meshes, (int64_t) glb_uint(node, "mesh", "node", true), "mesh");
    if (!mesh.is_object() || !mesh.contains("primitives"))
        return false;
    if (!mesh["primitives"].is_array() || mesh["primitives"].empty())
        return false;
    const njson &prim = mesh["primitives"][0];
    if (!prim.is_object() || !prim.contains("attributes") || !prim["attributes"].is_object() ||
        !prim["attributes"].contains("POSITION"))
        return false;
    auto pext = prim.find("extensions");
    if (pext != prim.end() && pext->is_object() && pext->contains("KHR_draco_mesh_compression"))
        throw std::runtime_error("unsupported GLB: KHR_draco_mesh_compression is not implemented");
    // 0 POINTS, 1 LINES, 2 LINE_LOOP, 3 LINE_STRIP, 4 TRIANGLES (the default), 5 TRIANGLE_STRIP, 6 TRIANGLE_FAN
    const uint64_t mode = glb_uint(prim, "mode", "primitive", false, 4);
    if (mode == 5 || mode == 6)
        throw std::runtime_error("unsupported GLB: primitive mode " + std::to_string(mode) +
                                 " (triangle strip / fan) is not implemented");
    if (mode > 6)
        throw std::runtime_error("malformed GLB: unknown primitive mode " + std::to_string(mode));
    out = PrimitiveView{};
    out.triangles = mode == 4;

    const njson &pacc = glb_at(*t.accessors, (int64_t) glb_uint(prim["attributes"], "POSITION", "primitive", true),
                               "position accessor");
    if (!pacc.is_object())
        throw std::runtime_error("malformed GLB: position accessor is not an object");
    if (pacc.value("componentType", (int64_t) 5126) != 5126 || pacc.value("normalized", false) ||
        pacc.value("type", std::string("VEC3")) != "VEC3")
        throw std::runtime_error("unsupported GLB: positions are not float32 VEC3 (quantized meshes)");
    out.pos = resolve_accessor(pacc, *t.bufferViews, bin, bin_size, 12, disk);
    out.position_count = (size_t) glb_uint(pacc, "count", "position accessor", true);

    if (!prim.contains("indices")) { // not indexed: index i is vertex i
        out.index_count = out.position_count;
        return true;
    }
    const njson &iacc = glb_at(*t.accessors, (int64_t) glb_uint(prim, "indices", "primitive", true), "index accessor");
    out.index_bytes = index_size(iacc);
    if (iacc.value("type", std::string("SCALAR")) != "SCALAR")
        throw std::runtime_error("malformed GLB: index accessor is not SCALAR");
    out.idx = resolve_accessor(iacc, *t.bufferViews, bin, bin_size, out.index_bytes, disk);
    out.index_count = (size_t) glb_uint(iacc, "count", "index accessor", true);
    return true;
}

// One entry of a draw_ranges table, [start, count], checked against the primitive. False for an empty
// range (nothing to read); throws when it is not two non-negative integers or runs past the indices:
// dropping the element instead would be a wrong answer nobody sees.
inline bool draw_range(const njson &rng, const std::string &id, size_t index_count, size_t &start, size_t &count) {
    auto bad = [&](const std::string &why) {
        return std::runtime_error("malformed GLB: the draw range of element " + id + " " + why);
    };
    if (!rng.is_array() || rng.size() < 2)
        throw bad("is not [start, count]");
    for (int k = 0; k < 2; ++k)
        if (!rng[k].is_number_integer() || (!rng[k].is_number_unsigned() && rng[k].get<int64_t>() < 0))
            throw bad("is not two non-negative integers");
    const uint64_t s = rng[0].get<uint64_t>(), c = rng[1].get<uint64_t>();
    if (s > index_count || c > index_count - s)
        throw bad("(start " + std::to_string(s) + ", count " + std::to_string(c) + ") runs past the " +
                  std::to_string(index_count) + " indices of its node");
    start = (size_t) s;
    count = (size_t) c;
    return c != 0;
}

} // namespace gdiff
} // namespace adacpp
