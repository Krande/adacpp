// ada.topo@1: the topology of a partitioned solid -- locator resolution and the topology GLB.
//
// The input is a backend's `cells_topology` output (cells with per-face triangle soups, faces,
// edges with polylines, vertices), the same structure adapy's reference writer
// (ada.cadit.topo_glb) and the viewer's topo/ref.ts take. Header-only and OCC-free, so the worker
// and the wasm build resolve locators and write the GLB with the same code.
//
// locate(kind, point, tol, normal?) follows the reference exactly:
//  * cell:   the cells whose closed triangle soup contains the point (ray parity along a skewed
//            direction, so the ray misses the edges of axis-aligned meshes);
//  * face:   the faces with a triangle within tol of the point and, when a normal is given, a
//            planar normal within ~2.5 degrees of it, either sign (|dot| >= 0.999);
//  * edge:   the edges whose polyline passes within tol of the point;
//  * vertex: the vertices within tol.
// One hit is "ok"; more than one is "ambiguous" and is NEVER resolved to the nearest; none is
// "none". Every formula is the reference's, evaluated in double in the same order.
//
// write_topo_glb() writes the ada.topo@1 GLB: root `partition` -> `node0` (one material,
// TRIANGLES, every cell's faces wound outward for that cell) and `edges` (one LINES primitive),
// with scenes[0].extras id_hierarchy / draw_ranges_node0 / face_ranges_node0 / edge_ranges and the
// caller's topology table under ADA_topology.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace adacpp::topo {

using V3 = std::array<double, 3>;

struct TopoCell {
    V3 point{}, centroid{};
    double volume = 0;
    std::vector<std::pair<long, std::vector<double>>> faces; // (face id, flat triangle soup xyz)
};
struct TopoFace {
    long id = 0;
    std::vector<long> cells, edges;
    std::optional<V3> normal; // planar faces only
};
struct TopoEdge {
    long id = 0;
    std::vector<long> faces;
    std::vector<double> polyline; // flat xyz
};
struct TopoVertex {
    long id = 0;
    V3 p{};
};
struct Topo {
    std::vector<TopoCell> cells;
    std::vector<TopoFace> faces;
    std::vector<TopoEdge> edges;
    std::vector<TopoVertex> vertices;
};

struct LocateResult {
    std::string status; // "ok" | "ambiguous" | "none"
    long id = -1;       // valid when status == "ok"
    std::vector<long> candidates;
};

namespace detail {
inline V3 sub(const V3 &a, const V3 &b) {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
inline double dot(const V3 &a, const V3 &b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
inline V3 cross(const V3 &a, const V3 &b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
inline double norm(const V3 &a) {
    return std::sqrt(dot(a, a));
}
inline V3 unit(const V3 &a) {
    double n = norm(a);
    return n > 0 ? V3{a[0] / n, a[1] / n, a[2] / n} : a;
}
inline V3 at(const std::vector<double> &f, size_t i) {
    return {f[3 * i], f[3 * i + 1], f[3 * i + 2]};
}
// The reference's ray direction: unit(0.5773, 0.5774, 0.5775 + 1e-3).
inline const V3 &ray_dir() {
    static const V3 d = unit({0.5773, 0.5774, 0.5775 + 1e-3});
    return d;
}
// Ray parity of one triangle soup (the reference's _inside).
inline bool inside(const std::vector<double> &soup, const V3 &p) {
    const V3 &d = ray_dir();
    size_t hits = 0;
    for (size_t t = 0; t + 9 <= soup.size(); t += 9) {
        V3 v0{soup[t], soup[t + 1], soup[t + 2]}, v1{soup[t + 3], soup[t + 4], soup[t + 5]},
            v2{soup[t + 6], soup[t + 7], soup[t + 8]};
        V3 e1 = sub(v1, v0), e2 = sub(v2, v0);
        V3 h = cross(d, e2);
        double a = dot(e1, h);
        if (!(std::abs(a) > 1e-14))
            continue;
        double f = 1.0 / a;
        V3 s = sub(p, v0);
        double u = f * dot(s, h);
        V3 q = cross(s, e1);
        double v = f * dot(q, d);
        double tt = f * dot(e2, q);
        if (u >= 0 && u <= 1 && v >= 0 && u + v <= 1 && tt > 1e-12)
            ++hits;
    }
    return hits % 2 == 1;
}
// Distance from p to a polyline (the reference's _dist_to_polyline).
inline double dist_to_polyline(const std::vector<V3> &poly, const V3 &p) {
    double best = INFINITY;
    for (size_t i = 0; i + 1 < poly.size(); ++i) {
        V3 a = poly[i], ab = sub(poly[i + 1], a);
        double den = dot(ab, ab);
        double t = dot(sub(p, a), ab) / (den > 0 ? den : 1.0);
        t = std::min(1.0, std::max(0.0, t));
        V3 c{a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t};
        best = std::min(best, norm(sub(c, p)));
    }
    return best;
}
// Distance from p to the nearest triangle of a soup (the reference's _dist_to_tris).
inline double dist_to_tris(const std::vector<double> &soup, const V3 &p) {
    double best = INFINITY;
    for (size_t t = 0; t + 9 <= soup.size(); t += 9) {
        V3 a = at(soup, t / 3), b = at(soup, t / 3 + 1), c = at(soup, t / 3 + 2);
        V3 n = cross(sub(b, a), sub(c, a));
        double nn = norm(n);
        if (nn == 0)
            continue;
        n = {n[0] / nn, n[1] / nn, n[2] / nn};
        double dist = dot(sub(p, a), n);
        V3 proj{p[0] - dist * n[0], p[1] - dist * n[1], p[2] - dist * n[2]};
        V3 v0 = sub(b, a), v1 = sub(c, a), v2 = sub(proj, a);
        double d00 = dot(v0, v0), d01 = dot(v0, v1), d11 = dot(v1, v1), d20 = dot(v2, v0), d21 = dot(v2, v1);
        double den = d00 * d11 - d01 * d01;
        if (den != 0) {
            double v = (d11 * d20 - d01 * d21) / den, w = (d00 * d21 - d01 * d20) / den;
            if (v >= -1e-9 && w >= -1e-9 && v + w <= 1 + 1e-9) {
                best = std::min(best, std::abs(dist));
                continue;
            }
        }
        best = std::min(best, dist_to_polyline({a, b, c, a}, p));
    }
    return best;
}
} // namespace detail

// Locator resolution over one topology. Builds its per-cell soups once; queries are const.
class TopoIndex {
public:
    explicit TopoIndex(Topo topo) : t_(std::move(topo)) {
        soups_.reserve(t_.cells.size());
        for (const TopoCell &c : t_.cells) {
            std::vector<double> s;
            for (const auto &f : c.faces)
                s.insert(s.end(), f.second.begin(), f.second.end());
            soups_.push_back(std::move(s));
            for (const auto &f : c.faces) // the first cell's drawing of a face (reference: setdefault)
                if (!face_tris_.count(f.first))
                    face_tris_[f.first] = &f.second;
        }
    }
    const Topo &topo() const {
        return t_;
    }

    LocateResult locate(const std::string &kind, const V3 &p, double tol,
                        const std::optional<V3> &normal = std::nullopt) const {
        using namespace detail;
        std::vector<long> hits;
        if (kind == "cell") {
            for (size_t i = 0; i < soups_.size(); ++i)
                if (!soups_[i].empty() && inside(soups_[i], p))
                    hits.push_back((long) i);
        } else if (kind == "face") {
            std::optional<V3> nrm;
            if (normal)
                nrm = unit(*normal);
            for (const TopoFace &f : t_.faces) {
                auto it = face_tris_.find(f.id);
                if (it == face_tris_.end() || it->second->empty())
                    continue;
                if (dist_to_tris(*it->second, p) > tol)
                    continue;
                if (nrm && f.normal && std::abs(dot(unit(*f.normal), *nrm)) < 0.999)
                    continue;
                hits.push_back(f.id);
            }
        } else if (kind == "edge") {
            for (const TopoEdge &e : t_.edges) {
                size_t n = e.polyline.size() / 3;
                if (n < 2)
                    continue;
                std::vector<V3> poly(n);
                for (size_t i = 0; i < n; ++i)
                    poly[i] = at(e.polyline, i);
                if (dist_to_polyline(poly, p) <= tol)
                    hits.push_back(e.id);
            }
        } else if (kind == "vertex") {
            for (const TopoVertex &v : t_.vertices)
                if (norm(sub(v.p, p)) <= tol)
                    hits.push_back(v.id);
        } else {
            throw std::invalid_argument("unknown locator kind '" + kind + "'");
        }
        LocateResult r;
        r.candidates = hits;
        if (hits.size() == 1) {
            r.status = "ok";
            r.id = hits[0];
        } else {
            r.status = hits.empty() ? "none" : "ambiguous";
        }
        return r;
    }

private:
    Topo t_;
    std::vector<std::vector<double>> soups_;
    std::map<long, const std::vector<double> *> face_tris_;
};

// The reference's default tolerance: 1e-4 of the extent of the cell centroids and vertices (>= 1e-7).
inline double model_tolerance(const Topo &t) {
    if (t.cells.empty() && t.vertices.empty())
        return 1e-6;
    V3 lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
    auto grow = [&](const V3 &p) {
        for (int k = 0; k < 3; ++k) {
            lo[k] = std::min(lo[k], p[k]);
            hi[k] = std::max(hi[k], p[k]);
        }
    };
    for (const TopoCell &c : t.cells)
        grow(c.centroid);
    for (const TopoVertex &v : t.vertices)
        grow(v.p);
    return std::max(detail::norm(detail::sub(hi, lo)) * 1e-4, 1e-7);
}

// ---- the topology GLB ----------------------------------------------------------------------

struct TopoGlbStats {
    long cells = 0, triangles = 0, face_ranges = 0, edges = 0, line_segments = 0;
};

namespace detail {
inline std::string jnum(double v) {
    if (!std::isfinite(v))
        return "null";
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.17g", v);
    return buf;
}
inline void pad4(std::string &s, char c) {
    while (s.size() % 4)
        s.push_back(c);
}
} // namespace detail

// Write the ada.topo@1 GLB of `t` to `out_path`. `table_json` is the topology table (ada.topo@1
// JSON object, e.g. from the reference build_topo_table) placed verbatim under ADA_topology.
inline TopoGlbStats write_topo_glb(const Topo &t, const std::string &out_path, const std::string &table_json) {
    using detail::jnum;
    TopoGlbStats st;
    st.cells = (long) t.cells.size();
    std::vector<float> pos;
    std::vector<uint32_t> idx;
    std::ostringstream hier, draw, franges, eranges;
    hier << "{\"0\":[\"partition\",\"*\"]";
    draw << "{";
    franges << "{";
    bool first_draw = true;
    long seq = 0;
    for (size_t ci = 0; ci < t.cells.size(); ++ci) {
        const long nid = (long) ci + 1;
        hier << ",\"" << nid << "\":[\"cell:" << ci << "\",\"0\"]";
        const uint32_t start = (uint32_t) idx.size();
        std::ostringstream sub;
        bool any = false;
        uint32_t offset = 0;
        for (const auto &f : t.cells[ci].faces) {
            const size_t n = f.second.size() / 3;
            if (!n)
                continue;
            for (double v : f.second)
                pos.push_back((float) v);
            for (size_t k = 0; k < n; ++k)
                idx.push_back((uint32_t) (idx.size()));
            sub << (any ? "," : "") << "[" << offset << "," << n << "," << f.first << "," << seq << "]";
            offset += (uint32_t) n;
            ++seq;
            ++st.face_ranges;
            any = true;
        }
        if (!any)
            continue;
        draw << (first_draw ? "" : ",") << "\"" << nid << "\":[" << start << "," << (idx.size() - start) << "]";
        franges << (first_draw ? "" : ",") << "\"" << nid << "\":[" << sub.str() << "]";
        first_draw = false;
    }
    hier << "}";
    draw << "}";
    franges << "}";
    st.triangles = (long) idx.size() / 3;

    // LINES: each edge's polyline once, under the lowest cell id among its faces' cells
    std::map<long, const TopoFace *> face_by_id;
    for (const TopoFace &f : t.faces)
        face_by_id[f.id] = &f;
    std::vector<float> lpos;
    std::vector<uint32_t> lidx;
    std::map<long, std::vector<std::array<long, 3>>> er;
    for (const TopoEdge &e : t.edges) {
        const size_t k = e.polyline.size() / 3;
        if (k < 2)
            continue;
        std::set<long> owners;
        for (long fid : e.faces) {
            auto it = face_by_id.find(fid);
            if (it != face_by_id.end())
                owners.insert(it->second->cells.begin(), it->second->cells.end());
        }
        if (owners.empty())
            continue;
        const long nid = *owners.begin() + 1;
        const uint32_t base = (uint32_t) (lpos.size() / 3), start = (uint32_t) lidx.size();
        for (double v : e.polyline)
            lpos.push_back((float) v);
        for (size_t i = 0; i + 1 < k; ++i) {
            lidx.push_back(base + (uint32_t) i);
            lidx.push_back(base + (uint32_t) i + 1);
        }
        er[nid].push_back({(long) start, (long) (lidx.size() - start), e.id});
        ++st.edges;
    }
    st.line_segments = (long) lidx.size() / 2;
    eranges << "{";
    bool fe = true;
    for (const auto &kv : er) {
        eranges << (fe ? "" : ",") << "\"" << kv.first << "\":[";
        for (size_t i = 0; i < kv.second.size(); ++i)
            eranges << (i ? "," : "") << "[" << kv.second[i][0] << "," << kv.second[i][1] << "," << kv.second[i][2]
                    << "]";
        eranges << "]";
        fe = false;
    }
    eranges << "}";

    // binary chunk + accessors
    std::string bin;
    std::ostringstream views, accs;
    int nview = 0;
    auto add_view = [&](const void *data, size_t bytes, int target) {
        size_t off = bin.size();
        bin.append((const char *) data, bytes);
        detail::pad4(bin, '\0');
        views << (nview ? "," : "") << "{\"buffer\":0,\"byteOffset\":" << off << ",\"byteLength\":" << bytes
              << ",\"target\":" << target << "}";
        return nview++;
    };
    int nacc = 0;
    auto add_indices = [&](const std::vector<uint32_t> &v) {
        int bv = add_view(v.data(), v.size() * 4, 34963);
        uint32_t mx = 0;
        for (uint32_t x : v)
            mx = std::max(mx, x);
        accs << (nacc ? "," : "") << "{\"bufferView\":" << bv << ",\"componentType\":5125,\"count\":" << v.size()
             << ",\"type\":\"SCALAR\",\"min\":[0],\"max\":[" << mx << "]}";
        return nacc++;
    };
    auto add_positions = [&](const std::vector<float> &v) {
        int bv = add_view(v.data(), v.size() * 4, 34962);
        float lo[3] = {INFINITY, INFINITY, INFINITY}, hi[3] = {-INFINITY, -INFINITY, -INFINITY};
        for (size_t i = 0; i < v.size(); ++i) {
            lo[i % 3] = std::min(lo[i % 3], v[i]);
            hi[i % 3] = std::max(hi[i % 3], v[i]);
        }
        accs << (nacc ? "," : "") << "{\"bufferView\":" << bv << ",\"componentType\":5126,\"count\":" << v.size() / 3
             << ",\"type\":\"VEC3\",\"min\":[" << jnum(lo[0]) << "," << jnum(lo[1]) << "," << jnum(lo[2])
             << "],\"max\":[" << jnum(hi[0]) << "," << jnum(hi[1]) << "," << jnum(hi[2]) << "]}";
        return nacc++;
    };
    std::ostringstream meshes, nodes;
    std::vector<int> children;
    int nmesh = 0, nnode = 1;
    if (!idx.empty()) {
        int ia = add_indices(idx), pa = add_positions(pos);
        meshes << "{\"name\":\"node0\",\"primitives\":[{\"attributes\":{\"POSITION\":" << pa << "},\"indices\":" << ia
               << ",\"mode\":4,\"material\":0}]}";
        nodes << ",{\"name\":\"node0\",\"mesh\":" << nmesh++ << "}";
        children.push_back(nnode++);
    }
    if (!lidx.empty()) {
        int ia = add_indices(lidx), pa = add_positions(lpos);
        meshes << (nmesh ? "," : "") << "{\"name\":\"edges\",\"primitives\":[{\"attributes\":{\"POSITION\":" << pa
               << "},\"indices\":" << ia << ",\"mode\":1}]}";
        nodes << ",{\"name\":\"edges\",\"mesh\":" << nmesh++ << "}";
        children.push_back(nnode++);
    }
    std::ostringstream js;
    js << "{\"asset\":{\"version\":\"2.0\",\"generator\":\"adacpp ngeom_topo\"},\"scene\":0,\"scenes\":[{\"nodes\":[0],"
       << "\"extras\":{\"id_hierarchy\":" << hier.str() << ",\"draw_ranges_node0\":" << draw.str()
       << ",\"face_ranges_node0\":" << franges.str() << ",\"edge_ranges\":" << eranges.str()
       << ",\"ADA_topology\":" << (table_json.empty() ? "null" : table_json) << "}}],";
    js << "\"nodes\":[{\"name\":\"partition\"";
    if (!children.empty()) {
        js << ",\"children\":[";
        for (size_t i = 0; i < children.size(); ++i)
            js << (i ? "," : "") << children[i];
        js << "]";
    }
    js << "}" << nodes.str() << "],";
    js << "\"meshes\":[" << meshes.str() << "],";
    js << "\"materials\":[{\"name\":\"mat0\",\"pbrMetallicRoughness\":{\"baseColorFactor\":[" << jnum(158.0 / 255.0)
       << "," << jnum(163.0 / 255.0) << "," << jnum(168.0 / 255.0)
       << ",1.0],\"metallicFactor\":0.1,\"roughnessFactor\":0.7},\"doubleSided\":true}],";
    js << "\"accessors\":[" << accs.str() << "],\"bufferViews\":[" << views.str() << "],";
    js << "\"buffers\":[{\"byteLength\":" << bin.size() << "}],";
    js << "\"extensionsUsed\":[\"ADA_EXT_data\"],\"extensions\":{\"ADA_EXT_data\":{\"simulation_objects\":[],"
          "\"design_objects\":[],\"version\":\"1.2.0\",\"assembly_guid\":null}}}";
    std::string json = js.str();
    detail::pad4(json, ' ');

    FILE *fh = std::fopen(out_path.c_str(), "wb");
    if (!fh)
        throw std::runtime_error("cannot write " + out_path);
    auto u32 = [&](uint32_t v) { std::fwrite(&v, 4, 1, fh); };
    u32(0x46546C67);
    u32(2);
    u32((uint32_t) (12 + 8 + json.size() + (bin.empty() ? 0 : 8 + bin.size())));
    u32((uint32_t) json.size());
    u32(0x4E4F534A);
    std::fwrite(json.data(), 1, json.size(), fh);
    if (!bin.empty()) {
        u32((uint32_t) bin.size());
        u32(0x004E4942);
        std::fwrite(bin.data(), 1, bin.size(), fh);
    }
    std::fclose(fh);
    return st;
}

} // namespace adacpp::topo
