#pragma once
// Streaming GLB summariser for the diff core. NO tinygltf, NO whole-model load: parse only the small
// glTF JSON (nlohmann), mmap the BIN chunk (file-backed — the multi-GB GLB never enters RSS), and
// decode ONE mesh node at a time (the native GLB is merged-by-material → one node per material), so
// peak RSS is the largest single material chunk + the KB-scale summary table, independent of file
// size. EXT_meshopt_compression is decoded per-bufferView. The buffer-pointer core
// (`summarize_glb_buf`) is portable (nlohmann + meshopt only) so the wasm target reuses it with a
// fetched/streamed buffer instead of an mmap.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <system_error>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifndef __EMSCRIPTEN__
#include "../cad/posix_compat.h"
#endif

#include <json.hpp>
#include <meshoptimizer.h> // raw decode-into-buffer (decode straight into a disk-backed mmap)

#include "../geom/neutral/ngeom_meshopt.h" // EXT_meshopt_compression decode (RAM fallback / wasm)
#include "glb_diff.h"

namespace adacpp {
namespace gdiff {

using njson = nlohmann::json;

// Only spill a meshopt-decoded bufferView to disk when it exceeds this — small/common nodes decode in
// RAM (fast); a larger (>512 MiB) material chunk goes disk-backed so it can't blow RSS. Tuned so the
// disk path's msync+page-fault overhead is only paid when RAM decode would actually be dangerous.
constexpr size_t kDiskDecodeThreshold = 512ull << 20; // 512 MiB

inline uint32_t pad4(uint32_t n) {
    return (4 - (n & 3u)) & 3u;
}

// hash of {type, section.name, material.name, thickness} for the MODIFIED test.
inline uint64_t meta_signature(const njson &m) {
    if (!m.is_object())
        return 0;
    std::string s;
    auto add = [&](const char *k, const njson &v) {
        s += k;
        s += '=';
        if (v.is_string())
            s += v.get<std::string>();
        else if (v.is_number())
            s += std::to_string(v.get<double>());
        else if (v.is_object() && v.contains("name") && v["name"].is_string())
            s += v["name"].get<std::string>();
        s += ';';
    };
    for (const char *k : {"type", "section", "material", "thickness"})
        if (m.contains(k))
            add(k, m[k]);
    return std::hash<std::string>{}(s);
}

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
    }
    return c;
}

// arr[i] for a JSON array and an index taken from the file: throws instead of reading out of range.
inline const njson &glb_at(const njson &arr, int64_t i, const char *what) {
    if (!arr.is_array() || i < 0 || (uint64_t) i >= arr.size())
        throw std::runtime_error(std::string("malformed GLB: ") + what + " index " + std::to_string(i) +
                                 " is out of range");
    return arr[(size_t) i];
}

// A non-negative integer field of a JSON object (``dflt`` when absent and ``required`` is false).
inline uint64_t glb_uint(const njson &o, const char *key, const char *what, bool required, uint64_t dflt = 0) {
    auto it = o.find(key);
    if (it == o.end() || it->is_null()) {
        if (required)
            throw std::runtime_error(std::string("malformed GLB: ") + what + " has no '" + key + "'");
        return dflt;
    }
    if (!it->is_number_integer() || (!it->is_number_unsigned() && it->get<int64_t>() < 0))
        throw std::runtime_error(std::string("malformed GLB: ") + what + " '" + key +
                                 "' is not a non-negative integer");
    return it->get<uint64_t>();
}

// a*b without wrapping: false when it would overflow.
inline bool mul_ok(uint64_t a, uint64_t b, uint64_t &r) {
    if (a != 0 && b > UINT64_MAX / a)
        return false;
    r = a * b;
    return true;
}

// Bytes an accessor of ``count`` elements of ``elem`` bytes at ``stride`` spans, from its first byte.
inline uint64_t span_bytes(uint64_t count, uint64_t elem, uint64_t stride, const char *what) {
    if (count == 0)
        return 0;
    uint64_t gaps;
    if (!mul_ok(count - 1, stride, gaps) || gaps > UINT64_MAX - elem)
        throw std::runtime_error(std::string("malformed GLB: ") + what + " size overflows");
    return gaps + elem;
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
        if (!e->is_object())
            throw std::runtime_error("malformed GLB: meshopt extension is not an object");
        if (e->contains("buffer") && glb_uint(*e, "buffer", "meshopt extension", false) != 0)
            throw std::runtime_error("unsupported GLB: only buffer 0 (the BIN chunk) is supported");
        const uint64_t bo = glb_uint(*e, "byteOffset", "meshopt extension", false);
        const uint64_t bl = glb_uint(*e, "byteLength", "meshopt extension", true);
        const uint64_t cnt = glb_uint(*e, "count", "meshopt extension", true);
        const uint64_t stride = glb_uint(*e, "byteStride", "meshopt extension", true);
        if (bo > bin_size || bl > bin_size - bo)
            throw std::runtime_error("malformed GLB: compressed bufferView runs past the end of the BIN chunk");
        std::string mode_s = "ATTRIBUTES";
        if (e->contains("mode")) {
            if (!(*e)["mode"].is_string())
                throw std::runtime_error("malformed GLB: meshopt mode is not a string");
            mode_s = (*e)["mode"].get<std::string>();
        }
        if (e->contains("filter") && (*e)["filter"].is_string() && (*e)["filter"].get<std::string>() != "NONE")
            throw std::runtime_error("unsupported GLB: meshopt filter '" + (*e)["filter"].get<std::string>() +
                                     "' is not implemented");
        int mode;
        if (mode_s == "ATTRIBUTES")
            mode = 0;
        else if (mode_s == "TRIANGLES")
            mode = 1;
        else if (mode_s == "INDICES")
            mode = 2;
        else
            throw std::runtime_error("malformed GLB: unknown meshopt mode '" + mode_s + "'");
        if (mode == 0 ? (stride == 0 || stride > 256 || stride % 4 != 0) : (stride != 2 && stride != 4))
            throw std::runtime_error("malformed GLB: meshopt byteStride " + std::to_string(stride) +
                                     " is not valid for mode " + mode_s);
        if (mode == 1 && cnt % 3 != 0)
            throw std::runtime_error("malformed GLB: meshopt TRIANGLES count is not a multiple of 3");
        uint64_t dsize;
        if (!mul_ok(cnt, stride, dsize) || dsize > SIZE_MAX / 2)
            throw std::runtime_error("malformed GLB: meshopt decoded size overflows");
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
            throw std::runtime_error("corrupt GLB: meshopt " + mode_s + " bufferView failed to decode");
        return {vec->data() + acc_off, (size_t) stride, vec};
    }

    // (A compressed bufferView names its fallback buffer in "buffer"; only the raw path reads that one.)
    if (bv.contains("buffer") && glb_uint(bv, "buffer", "bufferView", false) != 0)
        throw std::runtime_error("unsupported GLB: only buffer 0 (the BIN chunk) is supported");
    const uint64_t view_off = glb_uint(bv, "byteOffset", "bufferView", false);
    const uint64_t view_len = glb_uint(bv, "byteLength", "bufferView", true);
    if (view_off > bin_size || view_len > bin_size - view_off)
        throw std::runtime_error("malformed GLB: bufferView runs past the end of the BIN chunk (offset " +
                                 std::to_string(view_off) + ", length " + std::to_string(view_len) + ", BIN " +
                                 std::to_string(bin_size) + " bytes)");
    uint64_t stride = glb_uint(bv, "byteStride", "bufferView", false, elem);
    if (stride < elem)
        throw std::runtime_error("malformed GLB: bufferView byteStride is smaller than the element");
    if (acc_off > view_len || span_bytes(count, elem, stride, "accessor") > view_len - acc_off)
        throw std::runtime_error("malformed GLB: accessor runs past its bufferView");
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

// Summarise a GLB from an in-memory buffer (portable: native mmap or wasm fetched bytes). Folds one
// ElementSummary per draw-range; if ``keep`` is set, also gathers world-tris for those node_ids.
inline std::vector<ElementSummary> summarize_glb_json(const njson &j, const unsigned char *bin, size_t bin_size,
                                                      const std::unordered_set<std::string> *keep,
                                                      std::vector<float> *keep_tris, bool disk,
                                                      const unsigned char *data, size_t size) {
    std::vector<ElementSummary> out;
    const bool has_meshes = j.contains("meshes") && j["meshes"].is_array() && !j["meshes"].empty();
    if (!has_meshes)
        return out; // valid, but nothing to summarise
    for (const char *key : {"scenes", "bufferViews", "accessors", "nodes"})
        if (!j.contains(key) || !j[key].is_array())
            throw std::runtime_error(std::string("malformed GLB: it has meshes but no '") + key + "' array");
    const njson &scene0 = glb_at(j["scenes"], j.value("scene", (int64_t) 0), "scene");
    if (!scene0.is_object() || !scene0.contains("extras") || !scene0["extras"].is_object())
        throw std::runtime_error("not a viewer GLB: the scene has no 'extras' element table");
    const njson &accessors = j["accessors"];
    const njson &bufferViews = j["bufferViews"];
    const njson &nodes = j["nodes"];
    const njson &meshes = j["meshes"];
    const njson &extras = scene0["extras"];

    // name_of from id_hierarchy[node_id] = [name, parent]
    std::unordered_map<std::string, std::string> name_of;
    if (extras.contains("id_hierarchy"))
        for (auto it = extras["id_hierarchy"].begin(); it != extras["id_hierarchy"].end(); ++it)
            if (it.value().is_array() && !it.value().empty() && it.value()[0].is_string())
                name_of[it.key()] = it.value()[0].get<std::string>();

    // guid / etype / meta from extensions.ADA_EXT_data.{design,simulation}_objects
    std::unordered_map<std::string, std::string> guid_of, etype_of;
    std::unordered_map<std::string, uint64_t> meta_of;
    if (j.contains("extensions") && j["extensions"].contains("ADA_EXT_data")) {
        const njson &ext = j["extensions"]["ADA_EXT_data"];
        for (const char *key : {"design_objects", "simulation_objects"}) {
            if (!ext.contains(key))
                continue;
            for (const njson &obj : ext[key]) {
                if (obj.contains("object_guids"))
                    for (auto it = obj["object_guids"].begin(); it != obj["object_guids"].end(); ++it)
                        if (it.value().is_string())
                            guid_of[it.key()] = it.value().get<std::string>();
                if (obj.contains("object_metadata"))
                    for (auto it = obj["object_metadata"].begin(); it != obj["object_metadata"].end(); ++it) {
                        meta_of[it.key()] = meta_signature(it.value());
                        if (it.value().is_object() && it.value().contains("type") && it.value()["type"].is_string())
                            etype_of[it.key()] = it.value()["type"].get<std::string>();
                    }
            }
        }
    }

    // node name -> index, to resolve draw_ranges_<nodeName>
    std::unordered_map<std::string, int> node_idx;
    for (size_t i = 0; i < nodes.size(); ++i)
        if (nodes[i].contains("name") && nodes[i]["name"].is_string())
            node_idx[nodes[i]["name"].get<std::string>()] = (int) i;

    // One node (= one material chunk) decoded at a time, folded, then freed.
    for (auto kit = extras.begin(); kit != extras.end(); ++kit) {
        const std::string &key = kit.key();
        if (key.rfind("draw_ranges_", 0) != 0)
            continue;
        auto nit = node_idx.find(key.substr(std::string("draw_ranges_").size()));
        if (nit == node_idx.end())
            continue;
        const njson &node = nodes[nit->second];
        if (!node.contains("mesh"))
            continue;
        const njson &mesh = glb_at(meshes, node["mesh"].get<int64_t>(), "mesh");
        if (!mesh.contains("primitives"))
            continue;
        const njson &prim = glb_at(mesh["primitives"], 0, "primitive");
        if (!prim.contains("indices") || !prim.contains("attributes") || !prim["attributes"].contains("POSITION"))
            continue;

        const njson &iacc = glb_at(accessors, prim["indices"].get<int64_t>(), "index accessor");
        const njson &pacc = glb_at(accessors, prim["attributes"]["POSITION"].get<int64_t>(), "position accessor");
        const size_t isz = index_size(iacc);
        if (pacc.value("componentType", (int64_t) 5126) != 5126 || pacc.value("normalized", false) ||
            pacc.value("type", std::string("VEC3")) != "VEC3")
            throw std::runtime_error("unsupported GLB: positions are not float32 VEC3 (quantized meshes)");
        ByteView posv = resolve_accessor(pacc, bufferViews, bin, bin_size, 12, disk);
        ByteView idxv = resolve_accessor(iacc, bufferViews, bin, bin_size, isz, disk);
        const size_t idx_count = (size_t) glb_uint(iacc, "count", "index accessor", true);
        const size_t pos_count = (size_t) glb_uint(pacc, "count", "position accessor", true);

        auto read_idx = [&](size_t i) -> uint32_t {
            const unsigned char *p = idxv.ptr + i * idxv.stride;
            if (isz == 4) {
                uint32_t v;
                std::memcpy(&v, p, 4);
                return v;
            }
            if (isz == 2) {
                uint16_t v;
                std::memcpy(&v, p, 2);
                return v;
            }
            return *p;
        };
        auto read_pos = [&](uint32_t vi, float o[3]) {
            if (vi >= pos_count)
                throw std::runtime_error("malformed GLB: an index (" + std::to_string(vi) +
                                         ") is past the position count (" + std::to_string(pos_count) + ")");
            std::memcpy(o, posv.ptr + (size_t) vi * posv.stride, 12);
        };

        for (auto rit = kit.value().begin(); rit != kit.value().end(); ++rit) {
            const njson &rng = rit.value();
            if (!rng.is_array() || rng.size() < 2)
                continue;
            size_t start = rng[0].get<size_t>(), count = rng[1].get<size_t>();
            if (count == 0 || start > idx_count || count > idx_count - start)
                continue;

            ElementSummary s;
            s.node_id = rit.key();
            auto nameit = name_of.find(s.node_id);
            s.name = (nameit != name_of.end()) ? nameit->second : s.node_id;
            auto g = guid_of.find(s.name);
            if (g != guid_of.end())
                s.guid = g->second;
            auto e = etype_of.find(s.name);
            if (e != etype_of.end())
                s.etype = e->second;
            auto mt = meta_of.find(s.name);
            if (mt != meta_of.end())
                s.meta_sig = mt->second;

            const size_t ntri = count / 3;
            s.tri_count = (uint32_t) ntri;
            double cx = 0, cy = 0, cz = 0, area = 0;
            std::array<double, 3> mn{1e300, 1e300, 1e300}, mx{-1e300, -1e300, -1e300};
            const bool want = keep && keep_tris && keep->count(s.node_id);
            for (size_t t = 0; t < ntri; ++t) {
                float v[3][3];
                for (int k = 0; k < 3; ++k)
                    read_pos(read_idx(start + 3 * t + k), v[k]);
                for (int k = 0; k < 3; ++k) {
                    cx += v[k][0];
                    cy += v[k][1];
                    cz += v[k][2];
                    for (int d = 0; d < 3; ++d) {
                        mn[d] = std::min(mn[d], (double) v[k][d]);
                        mx[d] = std::max(mx[d], (double) v[k][d]);
                    }
                    if (want) {
                        keep_tris->push_back(v[k][0]);
                        keep_tris->push_back(v[k][1]);
                        keep_tris->push_back(v[k][2]);
                    }
                }
                double ux = v[1][0] - v[0][0], uy = v[1][1] - v[0][1], uz = v[1][2] - v[0][2];
                double wx = v[2][0] - v[0][0], wy = v[2][1] - v[0][1], wz = v[2][2] - v[0][2];
                double nx = uy * wz - uz * wy, ny = uz * wx - ux * wz, nz = ux * wy - uy * wx;
                area += 0.5 * std::sqrt(nx * nx + ny * ny + nz * nz);
            }
            if (ntri) {
                const double nv = (double) (ntri * 3);
                s.centroid = {cx / nv, cy / nv, cz / nv};
                s.bbox_min = mn;
                s.bbox_max = mx;
                s.area = area;
            }
            out.push_back(std::move(s));
        }
        // Drop the BIN pages touched for this node from RSS before the next one, so resident memory
        // stays bounded by the LARGEST single node — not the (multi-GB) file. Decoded temps free as
        // pos_owned/idx_owned leave scope. (no-op on wasm, where ``data`` is a JS buffer not an mmap)
#ifndef __EMSCRIPTEN__
        ::madvise(const_cast<unsigned char *>(data), size, MADV_DONTNEED);
#endif
    }
    return out;
}

// Summarise a GLB from an in-memory buffer (portable: native mmap or wasm fetched bytes).
inline std::vector<ElementSummary> summarize_glb_buf(const unsigned char *data, size_t size,
                                                     const std::unordered_set<std::string> *keep = nullptr,
                                                     std::vector<float> *keep_tris = nullptr, bool disk = false) {
    // Unreadable input throws std::runtime_error saying why; a valid GLB with no elements gives {}.
    const GlbChunks chunks = glb_chunks(data, size);
    const unsigned char *bin = chunks.bin;
    const size_t bin_size = chunks.bin_size;

    njson j;
    try {
        const char *jbeg = (const char *) chunks.json;
        j = njson::parse(jbeg, jbeg + chunks.json_size);
    } catch (const std::exception &e) {
        throw std::runtime_error(std::string("malformed GLB: the JSON chunk does not parse: ") + e.what());
    }
    if (!j.is_object())
        throw std::runtime_error("malformed GLB: the JSON chunk is not an object");
    try {
        return summarize_glb_json(j, bin, bin_size, keep, keep_tris, disk, data, size);
    } catch (const njson::exception &e) {
        throw std::runtime_error(std::string("malformed GLB: unexpected JSON structure: ") + e.what());
    }
}

#ifndef __EMSCRIPTEN__
// Native wrapper: mmap the GLB so the file stays page-cache/file-backed (out of the RSS the worker
// cap measures) and the encoded bytes are dropped after the scan.
inline std::vector<ElementSummary> summarize_glb_file(const std::string &path,
                                                      const std::unordered_set<std::string> *keep = nullptr,
                                                      std::vector<float> *keep_tris = nullptr) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0)
        throw std::runtime_error("cannot open GLB '" + path +
                                 "': " + std::error_code(errno, std::generic_category()).message());
    struct stat st;
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        throw std::runtime_error("cannot read GLB '" + path + "': the file is empty or not a regular file");
    }
    size_t sz = (size_t) st.st_size;
    void *m = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (m == MAP_FAILED)
        throw std::runtime_error("cannot map GLB '" + path +
                                 "': " + std::error_code(errno, std::generic_category()).message());
    ::madvise(m, sz, MADV_SEQUENTIAL);
    try {
        auto out = summarize_glb_buf((const unsigned char *) m, sz, keep, keep_tris, /*disk=*/true);
        ::madvise(m, sz, MADV_DONTNEED);
        ::munmap(m, sz);
        return out;
    } catch (const std::exception &e) {
        ::munmap(m, sz);
        throw std::runtime_error(path + ": " + e.what()); // name the file: diff reads two
    }
}
#endif // __EMSCRIPTEN__

// Minimal single-colour GLB from a flat triangle-soup (9 floats per tri, unshared verts). For the
// removed overlay. rgba packed 0xRRGGBBAA.
inline std::string write_overlay_glb(const std::vector<float> &pos, uint32_t rgba) {
    const uint32_t nverts = (uint32_t) (pos.size() / 3);
    std::vector<uint32_t> idx(nverts);
    for (uint32_t i = 0; i < nverts; ++i)
        idx[i] = i;

    float mn[3] = {1e30f, 1e30f, 1e30f}, mx[3] = {-1e30f, -1e30f, -1e30f};
    for (uint32_t i = 0; i < nverts; ++i)
        for (int k = 0; k < 3; ++k) {
            mn[k] = std::min(mn[k], pos[3 * i + k]);
            mx[k] = std::max(mx[k], pos[3 * i + k]);
        }
    if (nverts == 0) {
        mn[0] = mn[1] = mn[2] = mx[0] = mx[1] = mx[2] = 0;
    }

    const size_t pos_bytes = pos.size() * 4, idx_bytes = idx.size() * 4;
    const size_t idx_off = pos_bytes; // bin layout: positions then indices
    const double r = ((rgba >> 24) & 0xff) / 255.0, g = ((rgba >> 16) & 0xff) / 255.0;
    const double b = ((rgba >> 8) & 0xff) / 255.0, a = (rgba & 0xff) / 255.0;

    std::ostringstream js;
    js << "{\"asset\":{\"version\":\"2.0\"},\"scene\":0,\"scenes\":[{\"nodes\":[0]}],"
       << "\"nodes\":[{\"mesh\":0}],"
       << "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0},\"indices\":1,\"material\":0}]}],"
       << "\"materials\":[{\"pbrMetallicRoughness\":{\"baseColorFactor\":[" << r << "," << g << "," << b << "," << a
       << "],\"metallicFactor\":0.1,\"roughnessFactor\":0.8}}],"
       << "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":" << nverts
       << ",\"type\":\"VEC3\",\"min\":[" << mn[0] << "," << mn[1] << "," << mn[2] << "],\"max\":[" << mx[0] << ","
       << mx[1] << "," << mx[2] << "]},{\"bufferView\":1,\"componentType\":5125,\"count\":" << idx.size()
       << ",\"type\":\"SCALAR\"}],"
       << "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":" << pos_bytes
       << ",\"target\":34962},{\"buffer\":0,\"byteOffset\":" << idx_off << ",\"byteLength\":" << idx_bytes
       << ",\"target\":34963}],"
       << "\"buffers\":[{\"byteLength\":" << (pos_bytes + idx_bytes) << "}]}";
    std::string json = js.str();
    json.append(pad4((uint32_t) json.size()), ' ');

    const uint32_t bin_len = (uint32_t) (pos_bytes + idx_bytes);
    const uint32_t total = 12 + 8 + (uint32_t) json.size() + 8 + bin_len;
    std::string out;
    out.reserve(total);
    auto u32 = [&](uint32_t v) { out.append((const char *) &v, 4); };
    out.append("glTF", 4);
    u32(2);
    u32(total);
    u32((uint32_t) json.size());
    u32(0x4E4F534Au); // "JSON"
    out.append(json);
    u32(bin_len);
    u32(0x004E4942u); // "BIN\0"
    if (!pos.empty())
        out.append((const char *) pos.data(), pos_bytes);
    if (!idx.empty())
        out.append((const char *) idx.data(), idx_bytes);
    return out;
}

} // namespace gdiff
} // namespace adacpp
