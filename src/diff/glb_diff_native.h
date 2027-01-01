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
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "glb_diff.h"
#include "glb_reader.h" // the bounds-checked GLB reader (shared with the clash check)

namespace adacpp {
namespace gdiff {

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

// What is added up over the points of an element, as its parts are read: its centre and its box.
struct PointSum {
    std::array<double, 3> sum{0, 0, 0};
    std::array<double, 3> lo{1e300, 1e300, 1e300}, hi{-1e300, -1e300, -1e300};
    uint64_t count = 0;

    template <typename Real> void add(const Real v[3]) {
        for (int d = 0; d < 3; ++d) {
            sum[d] += v[d];
            lo[d] = std::min(lo[d], (double) v[d]);
            hi[d] = std::max(hi[d], (double) v[d]);
        }
        ++count;
    }
};

// Add one draw range of ``prim`` to its element: ``total`` (its points), its area and its triangles, and the
// triangles themselves to ``tris`` unless it is null. ``point(i, v)`` gives the i-th point where its node
// places it: floats where the points are taken as they are stored, doubles where they are moved. ``turn``
// swaps two corners of each kept triangle, which a mirrored node has turned over.
template <typename Real, typename Point>
inline void add_part(const PrimitiveView &prim, size_t start, size_t count, const Point &point, bool turn,
                     ElementSummary &s, PointSum &total, std::vector<float> *tris) {
    PointSum sum = total; // a local one: the compiler can keep it in registers
    if (!prim.triangles) {
        // Points or lines: the part is its vertices (centre and box), with no triangles and no area.
        // Reading its indices as triangle triples would invent geometry.
        for (size_t i = start; i < start + count; ++i) {
            Real v[3];
            point(i, v);
            sum.add(v);
        }
        total = sum;
        return;
    }
    const size_t ntri = count / 3;
    double area = 0;
    for (size_t t = 0; t < ntri; ++t) {
        Real v[3][3];
        for (int k = 0; k < 3; ++k) {
            point(start + 3 * t + k, v[k]);
            sum.add(v[k]);
        }
        if (tris)
            for (int k : {0, turn ? 2 : 1, turn ? 1 : 2})
                for (int d = 0; d < 3; ++d)
                    tris->push_back((float) v[k][d]);
        double ux = v[1][0] - v[0][0], uy = v[1][1] - v[0][1], uz = v[1][2] - v[0][2];
        double wx = v[2][0] - v[0][0], wy = v[2][1] - v[0][1], wz = v[2][2] - v[0][2];
        double nx = uy * wz - uz * wy, ny = uz * wx - ux * wz, nz = ux * wy - uy * wx;
        area += 0.5 * std::sqrt(nx * nx + ny * ny + nz * nz);
    }
    total = sum;
    s.tri_count += (uint32_t) ntri;
    s.area += area;
}

// Summarise a parsed GLB: one ElementSummary per element id, in the order of first appearance. An element
// drawn in several materials is in the draw ranges of several nodes under the same id; its parts are added
// up. Points are taken where the placement of their node puts them (see world_matrices, also for nodes
// that the scene doesn't reach). If ``keep`` is set, also gathers the placed triangles of those node_ids.
// ``data``/``size`` is the whole input; ``disk`` says that it is a mapped file, whose pages can be dropped
// and read again.
inline std::vector<ElementSummary> summarize_glb_doc(const GlbDoc &doc, const std::unordered_set<std::string> *keep,
                                                     std::vector<float> *keep_tris, bool disk,
                                                     const unsigned char *data, size_t size) {
    std::vector<ElementSummary> out;
    const njson &j = doc.json;
    ViewerGlb tables;
    if (!viewer_tables(j, tables))
        return out; // valid, but nothing to summarise
    const njson &nodes = *tables.nodes;
    const njson &extras = *tables.extras;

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

    const std::unordered_map<std::string, int> node_idx = node_indices(nodes);
    const std::vector<Mat4> world = world_matrices(*tables.scene, nodes);

    // Element id -> its name and its entry in ``out`` (none until a part of it is read). One table for both, as
    // there is one look-up for each draw range; the strings are the JSON's own.
    struct Element {
        const std::string *name = nullptr;
        size_t entry = SIZE_MAX;
    };
    std::unordered_map<std::string_view, Element> elements;
    if (const auto h = extras.find("id_hierarchy"); h != extras.end())
        elements.reserve(h->size());
    each_element_name(extras, [&](const std::string &id, const std::string &name) { elements[id].name = &name; });
    std::vector<PointSum> totals; // one for each of ``out``

    // One node (= one material chunk) decoded at a time, folded, then freed.
    for (auto kit = extras.begin(); kit != extras.end(); ++kit) {
        const std::string &key = kit.key();
        if (key.rfind("draw_ranges_", 0) != 0 || !kit.value().is_object())
            continue;
        auto nit = node_idx.find(key.substr(std::string("draw_ranges_").size()));
        if (nit == node_idx.end())
            continue;
        PrimitiveView prim;
        if (!node_primitive(nodes[nit->second], tables, doc.bin, doc.bin_size, disk, prim))
            continue;
        const Mat4 &m = world[nit->second];
        const bool placed = !is_identity(m), turn = placed && is_mirrored(m);

        for (auto rit = kit.value().begin(); rit != kit.value().end(); ++rit) {
            size_t start, count;
            if (!draw_range(rit.value(), rit.key(), prim.index_count, start, count))
                continue;

            Element &element = elements[rit.key()];
            if (element.entry == SIZE_MAX) {
                element.entry = out.size();
                ElementSummary s;
                s.node_id = rit.key();
                s.name = element.name ? *element.name : s.node_id;
                auto g = guid_of.find(s.name);
                if (g != guid_of.end())
                    s.guid = g->second;
                auto e = etype_of.find(s.name);
                if (e != etype_of.end())
                    s.etype = e->second;
                auto mt = meta_of.find(s.name);
                if (mt != meta_of.end())
                    s.meta_sig = mt->second;
                out.push_back(std::move(s));
                totals.emplace_back();
            }
            ElementSummary &s = out[element.entry];
            PointSum &total = totals[element.entry];
            std::vector<float> *tris = keep && keep_tris && keep->count(s.node_id) ? keep_tris : nullptr;
            if (placed)
                add_part<double>(
                    prim, start, count,
                    [&](size_t i, double v[3]) {
                        float f[3];
                        prim.position(prim.index(i), f);
                        place(m, f, v);
                    },
                    turn, s, total, tris);
            else
                add_part<float>(
                    prim, start, count, [&](size_t i, float v[3]) { prim.position(prim.index(i), v); }, false, s, total,
                    tris);
        }
        // Drop the BIN pages touched for this node from RSS before the next one, so resident memory
        // stays bounded by the LARGEST single node, not the (multi-GB) file. Decoded temps free as
        // pos_owned/idx_owned leave scope. Only for a mapped file: its pages are read again when they are
        // needed, where those of ordinary memory would come back as zeros, in the caller's own buffer.
#ifndef __EMSCRIPTEN__
        if (disk)
            ::madvise(const_cast<unsigned char *>(data), size, MADV_DONTNEED);
#endif
    }
    for (size_t i = 0; i < out.size(); ++i) {
        const PointSum &t = totals[i];
        if (t.count == 0)
            continue;
        const double n = (double) t.count;
        out[i].centroid = {t.sum[0] / n, t.sum[1] / n, t.sum[2] / n};
        out[i].bbox_min = t.lo;
        out[i].bbox_max = t.hi;
    }
    return out;
}

// Summarise a GLB from an in-memory buffer (portable: native mmap or wasm fetched bytes), which is only
// read. ``disk``: ``data`` is a read-only mapping of a file, never ordinary memory (its pages are dropped).
inline std::vector<ElementSummary> summarize_glb_buf(const unsigned char *data, size_t size,
                                                     const std::unordered_set<std::string> *keep = nullptr,
                                                     std::vector<float> *keep_tris = nullptr, bool disk = false) {
    // Unreadable input throws std::runtime_error saying why; a valid GLB with no elements gives {}.
    const GlbDoc doc = glb_parse(data, size);
    try {
        return summarize_glb_doc(doc, keep, keep_tris, disk, data, size);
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
