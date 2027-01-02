// Standalone test for the GLB diff core shared by the Python and wasm drivers: hand-built GLBs
// through summarize_glb_buf + diff_summaries, and the match-mode parser. The malformed GLBs go through
// the clash check's glb_members too: both read with the one reader in glb_reader.h, so both must
// refuse the same files for the same reason. See tests/diff/run.sh.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include <meshoptimizer.h>

#include "../clash/glb_contacts.h"
#include "glb_diff_native.h"

using namespace adacpp::gdiff;

static int g_fail = 0;
#define CHECK(cond, msg)                                                                                               \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            std::printf("FAIL: %s  (%s:%d)\n", msg, __FILE__, __LINE__);                                               \
            ++g_fail;                                                                                                  \
        }                                                                                                              \
    } while (0)

struct Elem {
    std::string id, name;
    float x; // the element is one triangle at this x offset
};

// Knobs for building a valid GLB, and the ways to break it.
struct Opts {
    bool u8_indices = false;       // 1-byte index accessor (componentType 5121)
    bool u16_indices = false;      // 2-byte index accessor (componentType 5123)
    int meshopt = 0;               // 1: positions ATTRIBUTES + indices TRIANGLES; 2: the same, KHR name;
                                   // 3: indices as an INDICES sequence
    bool corrupt_meshopt = false;  // overwrite the compressed bytes with junk
    int pos_view = 0;              // bufferView of the position accessor
    size_t pos_count_delta = 0;    // positions declared fewer than there are
    size_t idx_view_len_extra = 0; // index bufferView longer than the BIN
    size_t idx_acc_slot = 1;       // accessor index the primitive uses for indices
};

static void put(std::vector<unsigned char> &out, const void *p, size_t n) {
    const unsigned char *c = (const unsigned char *) p;
    out.insert(out.end(), c, c + n);
}

// Wrap a JSON text and BIN payload in a GLB container (chunk lengths are honest).
static std::vector<unsigned char> assemble(std::string json, const std::vector<unsigned char> &bin) {
    json.append(pad4((uint32_t) json.size()), ' ');
    std::vector<unsigned char> out;
    auto u32 = [&](uint32_t v) { put(out, &v, 4); };
    put(out, "glTF", 4);
    u32(2);
    u32(uint32_t(12 + 8 + json.size() + 8 + bin.size()));
    u32(uint32_t(json.size()));
    put(out, "JSON", 4);
    put(out, json.data(), json.size());
    u32(uint32_t(bin.size()));
    put(out, "BIN\0", 4);
    put(out, bin.data(), bin.size());
    return out;
}

// One mesh node "n0" whose draw ranges hold one triangle per element.
static std::vector<unsigned char> make_glb(const std::vector<Elem> &elems, const Opts &o = {}) {
    std::vector<float> pos;
    std::vector<uint32_t> idx;
    for (const Elem &e : elems) {
        const float v[9] = {e.x, 0, 0, e.x + 1, 0, 0, e.x, 1, 0};
        pos.insert(pos.end(), v, v + 9);
        for (uint32_t k = 0; k < 3; ++k)
            idx.push_back(uint32_t(idx.size()));
    }
    std::ostringstream hier, ranges;
    for (size_t i = 0; i < elems.size(); ++i) {
        hier << (i ? "," : "") << "\"" << elems[i].id << "\":[\"" << elems[i].name << "\",null]";
        ranges << (i ? "," : "") << "\"" << elems[i].id << "\":[" << 3 * i << ",3]";
    }
    const size_t nverts = pos.size() / 3;
    std::vector<unsigned char> bin;
    std::ostringstream views;
    const size_t isz = o.u8_indices ? 1 : o.u16_indices ? 2 : 4;
    size_t pos_bytes = pos.size() * 4, idx_bytes = idx.size() * isz;
    if (o.meshopt) {
        const char *ext = o.meshopt == 2 ? "KHR_meshopt_compression" : "EXT_meshopt_compression";
        std::vector<unsigned char> ep(meshopt_encodeVertexBufferBound(nverts, 12));
        ep.resize(meshopt_encodeVertexBuffer(ep.data(), ep.size(), pos.data(), nverts, 12));
        std::vector<unsigned char> ei(o.meshopt == 3 ? meshopt_encodeIndexSequenceBound(idx.size(), nverts)
                                                     : meshopt_encodeIndexBufferBound(idx.size(), nverts));
        ei.resize(o.meshopt == 3 ? meshopt_encodeIndexSequence(ei.data(), ei.size(), idx.data(), idx.size())
                                 : meshopt_encodeIndexBuffer(ei.data(), ei.size(), idx.data(), idx.size()));
        if (o.corrupt_meshopt) {
            std::fill(ep.begin(), ep.end(), 0xFF);
            std::fill(ei.begin(), ei.end(), 0xFF);
        }
        const size_t po = 0, io = (ep.size() + 3) & ~size_t(3);
        bin.resize(io, 0);
        std::copy(ep.begin(), ep.end(), bin.begin());
        put(bin, ei.data(), ei.size());
        views << "{\"buffer\":0,\"byteOffset\":" << po << ",\"byteLength\":" << pos_bytes << ",\"extensions\":{\""
              << ext << "\":{\"buffer\":0,\"byteOffset\":" << po << ",\"byteLength\":" << ep.size()
              << ",\"byteStride\":12,\"mode\":\"ATTRIBUTES\",\"count\":" << nverts
              << "}}},{\"buffer\":0,\"byteOffset\":" << io << ",\"byteLength\":" << idx_bytes << ",\"extensions\":{\""
              << ext << "\":{\"buffer\":0,\"byteOffset\":" << io << ",\"byteLength\":" << ei.size()
              << ",\"byteStride\":4,\"mode\":\"" << (o.meshopt == 3 ? "INDICES" : "TRIANGLES")
              << "\",\"count\":" << idx.size() << "}}}";
    } else {
        put(bin, pos.data(), pos_bytes);
        if (o.u8_indices) {
            for (uint32_t v : idx) {
                unsigned char c = (unsigned char) v;
                put(bin, &c, 1);
            }
            bin.resize((bin.size() + 3) & ~size_t(3), 0);
        } else if (o.u16_indices) {
            for (uint32_t v : idx) {
                uint16_t c = (uint16_t) v;
                put(bin, &c, 2);
            }
            bin.resize((bin.size() + 3) & ~size_t(3), 0);
        } else {
            put(bin, idx.data(), idx_bytes);
        }
        views << "{\"buffer\":0,\"byteOffset\":0,\"byteLength\":" << pos_bytes
              << "},{\"buffer\":0,\"byteOffset\":" << pos_bytes
              << ",\"byteLength\":" << idx_bytes + o.idx_view_len_extra << "}";
    }
    std::ostringstream js;
    js << "{\"asset\":{\"version\":\"2.0\"},\"scene\":0,\"scenes\":[{\"nodes\":[0],\"extras\":{\"id_hierarchy\":{"
       << hier.str() << "},\"draw_ranges_n0\":{" << ranges.str() << "}}}],"
       << "\"nodes\":[{\"name\":\"n0\",\"mesh\":0}],"
       << "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0},\"indices\":" << o.idx_acc_slot << "}]}],"
       << "\"accessors\":[{\"bufferView\":" << o.pos_view
       << ",\"componentType\":5126,\"count\":" << nverts - o.pos_count_delta
       << ",\"type\":\"VEC3\"},{\"bufferView\":1,\"componentType\":"
       << (o.u8_indices    ? 5121
           : o.u16_indices ? 5123
                           : 5125)
       << ",\"count\":" << idx.size() << ",\"type\":\"SCALAR\"}],"
       << "\"bufferViews\":[" << views.str() << "],\"buffers\":[{\"byteLength\":" << bin.size() << "}]}";
    return assemble(js.str(), bin);
}

// The same GLB with its JSON chunk edited (chunk lengths stay honest).
template <typename F> static std::vector<unsigned char> edit(const std::vector<unsigned char> &glb, F &&fn) {
    uint32_t jlen;
    std::memcpy(&jlen, glb.data() + 12, 4);
    njson j = njson::parse(glb.begin() + 20, glb.begin() + 20 + jlen);
    fn(j);
    return assemble(j.dump(), {glb.begin() + 20 + jlen + 8, glb.end()});
}

// ---- GLBs of several nodes: elements of more than one material, and nodes with a placement ----------

using Tris = std::vector<float>; // 9 floats a triangle, no shared vertices

// The 12 triangles of the box from (x, y, z) to (x + dx, y + dy, z + dz), seen from outside.
static Tris box(float x, float y, float z, float dx = 1, float dy = 1, float dz = 1) {
    static const int quads[6][4] = {{0, 2, 3, 1}, {4, 5, 7, 6}, {0, 1, 5, 4}, {2, 6, 7, 3}, {0, 4, 6, 2}, {1, 3, 7, 5}};
    Tris t;
    for (const auto &q : quads)
        for (int c : {q[0], q[1], q[2], q[0], q[2], q[3]}) {
            t.push_back(x + ((c & 1) ? dx : 0));
            t.push_back(y + ((c & 2) ? dy : 0));
            t.push_back(z + ((c & 4) ? dz : 0));
        }
    return t;
}
static Tris part(const Tris &t, size_t first, size_t count) {
    return {t.begin() + 9 * first, t.begin() + 9 * (first + count)};
}

// One node with a mesh of its own: its elements, and what else the node says (a placement, children).
struct Node {
    std::vector<std::pair<std::string, Tris>> elems;
    njson extra = njson::object();
    bool lines = false;
};

// Nodes "n0", "n1", ... with a draw range table each; an element is called "name <id>". ``roots`` are the
// scene's nodes, all of them by default. ``more`` are nodes without a mesh, which come after the others.
static std::vector<unsigned char> nodes_glb(const std::vector<Node> &nodes, const njson &roots = nullptr,
                                            const std::vector<njson> &more = {}) {
    njson j = {{"asset", {{"version", "2.0"}}}, {"scene", 0}};
    njson extras = {{"id_hierarchy", njson::object()}}, all = njson::array();
    std::vector<unsigned char> bin;
    for (size_t n = 0; n < nodes.size(); ++n) {
        const std::string name = "n" + std::to_string(n);
        njson ranges = njson::object();
        size_t verts = 0;
        const size_t begin = bin.size();
        for (const auto &[id, t] : nodes[n].elems) {
            ranges[id] = {verts, t.size() / 3};
            extras["id_hierarchy"][id] = {"name " + id, nullptr};
            put(bin, t.data(), t.size() * 4);
            verts += t.size() / 3;
        }
        extras["draw_ranges_" + name] = ranges;
        njson node = nodes[n].extra;
        node["name"] = name;
        node["mesh"] = n;
        j["nodes"].push_back(node);
        all.push_back(n);
        j["meshes"].push_back(
            {{"primitives", {{{"attributes", {{"POSITION", n}}}, {"mode", nodes[n].lines ? 1 : 4}}}}});
        j["accessors"].push_back({{"bufferView", n}, {"componentType", 5126}, {"count", verts}, {"type", "VEC3"}});
        j["bufferViews"].push_back({{"buffer", 0}, {"byteOffset", begin}, {"byteLength", bin.size() - begin}});
    }
    for (const njson &m : more)
        j["nodes"].push_back(m);
    j["scenes"] = {{{"nodes", roots.is_null() ? all : roots}, {"extras", extras}}};
    j["buffers"] = {{{"byteLength", bin.size()}}};
    return assemble(j.dump(), bin);
}

static std::vector<ElementSummary> summary(const std::vector<unsigned char> &g) {
    return summarize_glb_buf(g.data(), g.size());
}
static DiffResult diff_glbs(const std::vector<unsigned char> &scene, const std::vector<unsigned char> &ref, Mode mode) {
    return diff_summaries(summary(scene), summary(ref), mode, 1e-3);
}
static std::vector<float> overlay_tris(const std::vector<unsigned char> &g, const std::string &id) {
    const std::unordered_set<std::string> keep = {id};
    std::vector<float> tris;
    summarize_glb_buf(g.data(), g.size(), &keep, &tris);
    return tris;
}
static bool near(const std::array<double, 3> &a, double x, double y, double z) {
    return std::abs(a[0] - x) < 1e-5 && std::abs(a[1] - y) < 1e-5 && std::abs(a[2] - z) < 1e-5;
}
// The volume inside closed triangles: negative when they are seen from inside.
static double signed_volume(const std::vector<float> &t) {
    double v = 0;
    for (size_t i = 0; i + 9 <= t.size(); i += 9) {
        const float *a = &t[i], *b = a + 3, *c = a + 6;
        v += a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) +
             a[2] * (b[0] * c[1] - b[1] * c[0]);
    }
    return v / 6;
}

// An element drawn in several materials is in several nodes under one id: it is one element.
static void test_several_materials() {
    const Tris b = box(0, 0, 0), other = box(5, 0, 0);
    const auto one = nodes_glb({{{{"1", b}, {"2", other}}}});
    const auto two = nodes_glb({{{{"1", part(b, 0, 5)}, {"2", other}}}, {{{"1", part(b, 5, 7)}}}});
    const auto s1 = summary(one), s2 = summary(two);
    CHECK(s1.size() == 2 && s2.size() == 2, "one entry for each element id");
    CHECK(s2[0].node_id == "1" && s2[0].name == "name 1" && s2[1].node_id == "2", "in the order of first appearance");
    CHECK(s2[0].tri_count == 12 && std::abs(s2[0].area - 6) < 1e-9, "triangles and area of all parts");
    CHECK(near(s2[0].centroid, 0.5, 0.5, 0.5) && near(s1[0].centroid, 0.5, 0.5, 0.5), "centre of all parts");
    CHECK(near(s2[0].bbox_min, 0, 0, 0) && near(s2[0].bbox_max, 1, 1, 1), "box of all parts");
    for (Mode mode : {Mode::ByName, Mode::ByGuid, Mode::ByCentroid, Mode::ByProperty, Mode::NameThenCentroid})
        for (const auto &[scene, ref] : {std::pair{&one, &two}, {&two, &one}, {&two, &two}}) {
            const DiffResult d = diff_glbs(*scene, *ref, mode);
            CHECK(d.n_unchanged == 2 && d.n_added == 0 && d.n_removed == 0 && d.ops.size() == 2,
                  "the materials of an element don't change the count of elements");
        }
    const auto without = nodes_glb({{{{"2", other}}}});
    const DiffResult gone = diff_glbs(without, two, Mode::ByName);
    CHECK(gone.n_removed == 1 && gone.removed_node_ids == std::vector<std::string>{"1"}, "removed once");
    const auto tris = overlay_tris(two, "1");
    CHECK(tris.size() == 12 * 9 && std::abs(signed_volume(tris) - 1) < 1e-6, "the overlay has all parts");
    CHECK(diff_glbs(two, without, Mode::ByName).added_node_ids == std::vector<std::string>{"1"}, "added once");

    // A part drawn as lines counts with its vertices, and has no triangles or area.
    const auto mixed = summary(nodes_glb({{{{"1", b}}}, {{{"1", {0, 0, 0, 0, 0, 9}}}, njson::object(), true}}));
    CHECK(mixed.size() == 1 && mixed[0].tri_count == 12 && std::abs(mixed[0].area - 6) < 1e-9 &&
              near(mixed[0].bbox_max, 1, 1, 9) && near(mixed[0].centroid, 18.0 / 38, 18.0 / 38, (18.0 + 9) / 38),
          "triangles and lines under one id are one element");
}

// Points go through the placement of their node, down from the scene.
static void test_placements() {
    const Tris b = box(0, 0, 0, 1, 2, 3);
    const auto at_origin = nodes_glb({{{{"1", b}}}});
    const auto baked = nodes_glb({{{{"1", box(50, 6, 7, 1, 2, 3)}}}});
    auto same_as_baked = [&](const std::vector<unsigned char> &g, const char *what) {
        const auto s = summary(g), w = summary(baked);
        CHECK(s.size() == 1 && near(s[0].centroid, w[0].centroid[0], w[0].centroid[1], w[0].centroid[2]) &&
                  near(s[0].bbox_min, 50, 6, 7) && near(s[0].bbox_max, 51, 8, 10) && std::abs(s[0].area - 22) < 1e-5,
              what);
        CHECK(diff_glbs(g, baked, Mode::ByCentroid).n_unchanged == 1, what);
        const DiffResult d = diff_glbs(g, at_origin, Mode::ByCentroid);
        CHECK(d.n_added == 1 && d.n_removed == 1, what);
        const auto o = overlay_tris(g, "1");
        CHECK(o.size() == 12 * 9 && std::abs(signed_volume(o) - 6) < 1e-3, what);
        std::array<double, 3> mn{1e9, 1e9, 1e9};
        for (size_t i = 0; i < o.size(); ++i)
            mn[i % 3] = std::min(mn[i % 3], (double) o[i]);
        CHECK(near(mn, 50, 6, 7), what);
    };
    same_as_baked(nodes_glb({{{{"1", b}}, {{"translation", {50, 6, 7}}}}}), "translation");
    same_as_baked(nodes_glb({{{{"1", b}}, {{"matrix", {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 50, 6, 7, 1}}}}}), "matrix");
    // A quarter turn about z above a translation: (x, y) -> (-y, x). The stored box is turned back.
    const double h = std::sqrt(0.5);
    same_as_baked(nodes_glb({{{{"1", box(0, 0, 0, 2, 1, 3)}}, {{"translation", {6, -51, 0}}}}}, {1},
                            {{{"children", {0}}, {"rotation", {0, 0, h, h}}, {"translation", {0, 0, 7}}}}),
                  "a node under a turned parent");
    same_as_baked(nodes_glb({{{{"1", box(0, 0, 0)}}, {{"translation", {50, 6, 7}}, {"scale", {1, 2, 3}}}}}),
                  "an uneven scale: the area is that of the placed points");
    same_as_baked(nodes_glb({{{{"1", b}}, {{"translation", {51, 6, 7}}, {"scale", {-1, 1, 1}}}}}),
                  "a mirrored node: the overlay is still seen from outside");
    // Two parts of one element, each under a placement of its own.
    same_as_baked(nodes_glb({{{{"1", part(b, 0, 5)}}, {{"translation", {50, 6, 7}}}},
                             {{{"1", part(box(50, 6, 7, 1, 2, 3), 5, 7)}}}}),
                  "parts with placements of their own");
}

// A node that the scene doesn't reach has no placement in it: its elements are compared as they are stored.
static void test_nodes_outside_the_scene() {
    const Tris b = box(0, 0, 0);
    const njson moved = {{"translation", {50, 0, 0}}};
    const auto s = summary(nodes_glb({{{{"1", b}}}, {{{"2", b}}, moved}}, {0}));
    CHECK(s.size() == 2 && near(s[1].bbox_min, 0, 0, 0), "a node outside the scene is compared as it is stored");
    // A loop that the scene doesn't reach is never walked.
    const auto loop = summary(nodes_glb({{{{"1", b}}}, {{{"2", b}}, {{"children", {1}}}}}, {0}));
    CHECK(loop.size() == 2, "a loop of nodes outside the scene");
}

// The input belongs to the caller: comparing it must leave it as it was, also where whole memory pages
// could be given back. Aligned to 64 KiB, a multiple of every page size in use.
static void test_input_is_not_changed() {
    constexpr size_t page = 65536;
    Tris many;
    for (int i = 0; i < 1000; ++i) {
        const Tris b = box(float(i), 0, 0);
        many.insert(many.end(), b.begin(), b.end());
    }
    const auto glb = nodes_glb({{{{"1", many}}}, {{{"2", many}}}});
    const size_t room = (glb.size() / page + 1) * page;
    unsigned char *data = static_cast<unsigned char *>(::operator new(room, std::align_val_t{page}));
    std::fill(data, data + room, (unsigned char) 0xA5); // what follows the GLB on its last page is the caller's too
    std::copy(glb.begin(), glb.end(), data);
    const auto s = summarize_glb_buf(data, glb.size());
    CHECK(s.size() == 2 && s[1].tri_count == 12000 && s[0].area == s[1].area, "both nodes are read");
    CHECK(std::equal(glb.begin(), glb.end(), data), "the GLB in memory is as it was");
    CHECK(std::all_of(data + glb.size(), data + room, [](unsigned char c) { return c == 0xA5; }),
          "the memory after the GLB is as it was");
    ::operator delete(data, std::align_val_t{page});
}

static DiffResult diff(const std::vector<Elem> &scene, const std::vector<Elem> &ref, Mode mode) {
    const auto s = make_glb(scene), r = make_glb(ref);
    auto ss = summarize_glb_buf(s.data(), s.size());
    auto rs = summarize_glb_buf(r.data(), r.size());
    CHECK(ss.size() == scene.size() && rs.size() == ref.size(), "every element is summarised");
    return diff_summaries(ss, rs, mode, 1e-3);
}

// ── matching by centre, on summaries ─────────────────────────────────────────────────────────────

static ElementSummary at(const std::string &id, const std::string &name, double x, double y = 0, double z = 0) {
    ElementSummary e;
    e.node_id = id;
    e.name = name;
    e.centroid = {x, y, z};
    return e;
}

static std::vector<std::string> sorted(std::vector<std::string> v) {
    std::sort(v.begin(), v.end());
    return v;
}

// What a result says, whatever the order it says it in.
static std::string verdict(const DiffResult &r) {
    std::string s;
    std::vector<std::string> ops;
    for (const DiffOp &o : r.ops)
        ops.push_back(o.node_id + "=" + std::to_string((int) o.status));
    for (const std::string &o : sorted(ops))
        s += o + " ";
    s += "removed:";
    for (const std::string &id : sorted(r.removed_node_ids))
        s += " " + id;
    return s;
}

static void check_verdict(const DiffResult &r, const std::string &want, const char *what) {
    const std::string got = verdict(r);
    if (got != want)
        std::printf("  %s: got '%s', expected '%s'\n", what, got.c_str(), want.c_str());
    CHECK(got == want, what);
}

static void test_centre_matching() {
    const double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
    using Elements = std::vector<ElementSummary>;

    for (Mode mode : {Mode::ByCentroid, Mode::NameThenCentroid}) {
        // The distance decides, wherever the two centres lie.
        check_verdict(diff_summaries({at("s", "a", 0.005001)}, {at("r", "b", 0.004999)}, mode, 0.01),
                      "s=0 removed:", "2e-6 apart across a multiple of half the tolerance");
        check_verdict(
            diff_summaries({at("s", "a", -0.004, 0.006, 0.014)}, {at("r", "b", 0.001, 0.001, 0.0139)}, mode, 0.01),
            "s=0 removed:", "within the tolerance along several axes");
        check_verdict(
            diff_summaries({at("s", "a", 0.004, 0.004, 0.004)}, {at("r", "b", -0.004, -0.004, -0.004)}, mode, 0.01),
            "s=1 removed: r", "1.4 tolerances apart");
        check_verdict(diff_summaries({at("s", "a", 2)}, {at("r", "b", 0)}, mode, 2),
                      "s=0 removed:", "exactly the tolerance apart");
        // The nearest one, not the first one.
        check_verdict(
            diff_summaries({at("s", "a", 0)}, {at("r1", "b", 0.3), at("r2", "c", 0.1), at("r3", "d", -0.2)}, mode, 1),
            "s=0 removed: r1 r3", "the nearest of three");
        // The closest pair goes first: s1 would take r2 from s2 if it were asked first.
        check_verdict(
            diff_summaries({at("s1", "a", 0), at("s2", "b", 0.5)}, {at("r1", "c", -0.9), at("r2", "d", 0.4)}, mode, 1),
            "s1=0 s2=0 removed:", "the closest pair first");
        // Equal distances: the lower centre, then the lower name, then the lower id.
        check_verdict(diff_summaries({at("s", "a", 0)}, {at("r1", "b", 1), at("r2", "c", -1)}, mode, 1),
                      "s=0 removed: r1", "two at the same distance");
        check_verdict(diff_summaries({at("s", "a", 0)}, {at("r1", "c", 0), at("r2", "b", 0)}, mode, 1),
                      "s=0 removed: r1", "two names in one place");
        check_verdict(diff_summaries({at("s", "a", 0)}, {at("r2", "b", 0), at("r1", "b", 0)}, mode, 1),
                      "s=0 removed: r2", "one name twice in one place");
        // A centre that isn't finite is no place to match.
        for (double bad : {nan, inf, -inf})
            check_verdict(
                diff_summaries({at("s", "a", bad), at("t", "c", 1)}, {at("r", "b", bad), at("u", "d", 1)}, mode, 1),
                "s=1 t=0 removed: r", "centres that aren't finite");
        // Zero and negative tolerances stand for 1e-6.
        for (double tol : {0.0, -5.0}) {
            check_verdict(diff_summaries({at("s", "a", 1)}, {at("r", "b", 1 + 2e-7)}, mode, tol),
                          "s=0 removed:", "2e-7 apart without a tolerance");
            check_verdict(diff_summaries({at("s", "a", 1)}, {at("r", "b", 1 + 2e-6)}, mode, tol), "s=1 removed: r",
                          "2e-6 apart without a tolerance");
        }
        // Centre divided by tolerance is past any integer, and its square past any number.
        check_verdict(diff_summaries({at("s", "a", 3e38)}, {at("r", "b", -3e38)}, mode, 1e-3), "s=1 removed: r",
                      "far apart at the end of the 32-bit range");
        check_verdict(diff_summaries({at("s", "a", 3e38)}, {at("r", "b", 3e38)}, mode, 1e-300),
                      "s=0 removed:", "one place, and a tolerance whose square is zero");
        check_verdict(diff_summaries({at("s", "a", 5)}, {at("r", "b", -5)}, mode, 1e300),
                      "s=0 removed:", "a tolerance whose square is no number");
        CHECK(diff_summaries({}, {at("r", "b", 0)}, mode, 1).n_removed == 1, "no scene elements");
        CHECK(diff_summaries({at("s", "a", 0)}, {}, mode, 1).n_added == 1, "no reference elements");
    }
    // By centre only, those in one place pair up by name first.
    check_verdict(diff_summaries({at("s", "b", 0)}, {at("r1", "a", 0), at("r2", "b", 0)}, Mode::ByCentroid, 1),
                  "s=0 removed: r1", "the same name in the same place");

    // A name that is there more often in one file than in the other: the one in the same place is the same one.
    for (bool swap : {false, true}) {
        Elements ref = {at("r1", "a", 0), at("r2", "a", 10)};
        if (swap)
            std::swap(ref[0], ref[1]);
        check_verdict(diff_summaries({at("s1", "a", 0), at("s2", "b", 10)}, ref, Mode::NameThenCentroid, 0.01),
                      "s1=0 s2=0 removed:", "a name twice in the reference, one of them renamed");
        check_verdict(diff_summaries({at("s1", "a", 10)}, ref, Mode::NameThenCentroid, 0.01), "s1=0 removed: r1",
                      "a name twice in the reference, one of them gone");
        check_verdict(diff_summaries({at("s1", "a", nan)}, ref, Mode::NameThenCentroid, 0.01), "s1=0 removed: r2",
                      "a name matches whatever the centre");
    }

    // A tolerance that isn't a finite number is refused in every mode.
    for (Mode mode : {Mode::ByName, Mode::ByGuid, Mode::ByCentroid, Mode::ByProperty, Mode::NameThenCentroid})
        for (double bad : {nan, inf, -inf}) {
            bool threw = false;
            try {
                diff_summaries({at("s", "a", 0)}, {at("r", "a", 70)}, mode, bad);
            } catch (const std::invalid_argument &e) {
                threw = std::string(e.what()).find("tolerance") != std::string::npos;
            }
            CHECK(threw, "a tolerance that isn't finite is an error that says so");
        }

    // Against the rule written out: all pairs within the tolerance, the closest first, equal ones by place. Centres on
    // a coarse lattice give many equal distances and shared places, the others few. And in any order of both files.
    std::mt19937 rng(7);
    for (int round = 0; round < 400; ++round) {
        const bool lattice = round % 2;
        auto some = [&](const char *prefix) {
            Elements v;
            const size_t n = rng() % 40;
            for (size_t i = 0; i < n; ++i) {
                double c[3];
                for (double &x : c)
                    x = lattice ? (double) (rng() % 4) : (double) (rng() % 100000) * 4e-5;
                v.push_back(at(prefix + std::to_string(i), std::string(1, char('a' + rng() % 6)), c[0], c[1], c[2]));
            }
            return v;
        };
        Elements scene = some("s"), ref = some("r");
        const double tol = lattice ? 1.0 + (double) (rng() % 2) : 0.2 + 0.001 * (double) (rng() % 1500);

        struct Pair {
            double d2;
            std::array<double, 3> s, r;
            size_t si, ri;
        };
        std::vector<Pair> pairs;
        for (size_t si = 0; si < scene.size(); ++si)
            for (size_t ri = 0; ri < ref.size(); ++ri) {
                double d2 = 0;
                for (int k = 0; k < 3; ++k)
                    d2 += (scene[si].centroid[k] - ref[ri].centroid[k]) * (scene[si].centroid[k] - ref[ri].centroid[k]);
                if (d2 <= tol * tol)
                    pairs.push_back({d2, scene[si].centroid, ref[ri].centroid, si, ri});
            }
        std::sort(pairs.begin(), pairs.end(),
                  [](const Pair &a, const Pair &b) { return std::tie(a.d2, a.s, a.r) < std::tie(b.d2, b.s, b.r); });
        std::vector<char> s_used(scene.size()), r_used(ref.size());
        uint32_t want = 0;
        for (const Pair &p : pairs)
            if (!s_used[p.si] && !r_used[p.ri]) {
                s_used[p.si] = r_used[p.ri] = 1;
                ++want;
            }
        // Which places keep how many elements; which of those in one place is up to their names.
        auto left = [](const Elements &all, auto is_left) {
            std::vector<std::array<double, 3>> v;
            for (size_t i = 0; i < all.size(); ++i)
                if (is_left(i))
                    v.push_back(all[i].centroid);
            std::sort(v.begin(), v.end());
            return v;
        };
        auto among = [](const std::vector<std::string> &ids, const Elements &all) {
            return [&ids, &all](size_t i) { return std::find(ids.begin(), ids.end(), all[i].node_id) != ids.end(); };
        };
        const DiffResult r = diff_summaries(scene, ref, Mode::ByCentroid, tol);
        CHECK(r.n_unchanged == want && r.n_added == scene.size() - want && r.n_removed == ref.size() - want,
              "as many pairs as the rule gives");
        CHECK(left(scene, among(r.added_node_ids, scene)) == left(scene, [&](size_t i) { return !s_used[i]; }),
              "the added elements are those of the rule");
        CHECK(left(ref, among(r.removed_node_ids, ref)) == left(ref, [&](size_t i) { return !r_used[i]; }),
              "the removed elements are those of the rule");

        const DiffResult by_name = diff_summaries(scene, ref, Mode::NameThenCentroid, tol);
        for (int k = 0; k < 3; ++k) {
            std::shuffle(scene.begin(), scene.end(), rng);
            std::shuffle(ref.begin(), ref.end(), rng);
            CHECK(verdict(diff_summaries(scene, ref, Mode::ByCentroid, tol)) == verdict(r),
                  "byCentroid in another order of the elements");
            CHECK(verdict(diff_summaries(scene, ref, Mode::NameThenCentroid, tol)) == verdict(by_name),
                  "nameThenCentroid in another order of the elements");
        }
    }

    // All within the tolerance of each other: work that grows with the number of pairs would take minutes here.
    const size_t n = 50000;
    std::uniform_real_distribution<double> jitter(-1e-5, 1e-5);
    Elements one_place, around, again;
    for (size_t i = 0; i < n; ++i) {
        const std::string k = std::to_string(i);
        one_place.push_back(at("o" + k, "o" + k, 1, 2, 3));
        around.push_back(at("a" + k, "a" + k, 1 + jitter(rng), 2 + jitter(rng), 3 + jitter(rng)));
        again.push_back(at("b" + k, "b" + k, 1 + jitter(rng), 2 + jitter(rng), 3 + jitter(rng)));
    }
    CHECK(diff_summaries(one_place, one_place, Mode::ByCentroid, 1e-3).n_unchanged == n, "all in one place");
    CHECK(diff_summaries(one_place, around, Mode::ByCentroid, 1e-3).n_unchanged == n, "one place against many");
    CHECK(diff_summaries(around, again, Mode::NameThenCentroid, 1e-3).n_unchanged == n, "many places close together");
}

// A triangle mesh with a draw range of one or two indices has an element that draws nothing. It has no centre, so it is
// not at the origin either.
static void test_elements_without_a_point() {
    const Tris around_origin = box(-0.5f, -0.5f, -0.5f);
    const auto real = nodes_glb({{{{"1", around_origin}}}});
    const auto nothing = edit(real, [](njson &j) {
        for (auto &[key, ranges] : j["scenes"][0]["extras"].items())
            if (key.rfind("draw_ranges_", 0) == 0)
                ranges["1"] = {0, 2};
    });
    CHECK(near(summary(real)[0].centroid, 0, 0, 0) && summary(nothing).size() == 1, "one element each");
    for (const auto &[scene, ref] : {std::pair{&nothing, &nothing}, {&nothing, &real}, {&real, &nothing}}) {
        const DiffResult r = diff_glbs(*scene, *ref, Mode::ByCentroid);
        CHECK(r.n_unchanged == 0 && r.n_added == 1 && r.n_removed == 1, "no centre matches nothing by centre");
        CHECK(diff_glbs(*scene, *ref, Mode::NameThenCentroid).n_unchanged == 1, "it still matches by name");
    }
}

int main() {
    test_elements_without_a_point();
    test_centre_matching();
    const std::vector<Elem> base = {{"1", "a", 0}, {"2", "b", 10}, {"3", "c", 20}};

    {
        DiffResult d = diff(base, base, Mode::ByName);
        CHECK(d.n_unchanged == 3 && d.n_added == 0 && d.n_removed == 0 && d.n_modified == 0, "identical: unchanged");
        CHECK(d.removed_node_ids.empty() && d.added_node_ids.empty(), "identical: nothing added or removed");
    }
    {
        std::vector<Elem> scene = base;
        scene.push_back({"4", "d", 30});
        DiffResult d = diff(scene, base, Mode::ByName);
        CHECK(d.n_added == 1 && d.n_removed == 0 && d.n_unchanged == 3, "one added: counts");
        CHECK(d.added_node_ids.size() == 1 && d.added_node_ids[0] == "4", "one added: id");
    }
    {
        std::vector<Elem> scene = {base[0], base[1]};
        DiffResult d = diff(scene, base, Mode::ByName);
        CHECK(d.n_removed == 1 && d.n_added == 0 && d.n_unchanged == 2, "one removed: counts");
        CHECK(d.removed_node_ids.size() == 1 && d.removed_node_ids[0] == "3", "one removed: id");
    }
    {
        // Same geometry under a new name: byName sees add + remove, nameThenCentroid pairs them by position.
        std::vector<Elem> scene = {base[0], base[1], {"3", "renamed", 20}};
        CHECK(diff(scene, base, Mode::ByName).n_added == 1, "renamed: byName adds");
        DiffResult d = diff(scene, base, Mode::NameThenCentroid);
        CHECK(d.n_added == 0 && d.n_removed == 0, "renamed: nameThenCentroid pairs by centroid");
    }

    // Valid variants give the same answer as the plain GLB.
    {
        const auto r = make_glb(base);
        const auto a2 = summarize_glb_buf(r.data(), r.size());
        const auto m2 = adacpp::clash::glb_members(r.data(), r.size());
        CHECK(m2.size() == 3 && m2[1].vertices.size() == 9 && m2[1].triangles.size() == 3, "clash reads the members");
        // Every other valid encoding of the same mesh reads the same, through both readers.
        auto same = [&](const std::vector<unsigned char> &g, const char *what) {
            const auto a1 = summarize_glb_buf(g.data(), g.size());
            bool ok = a1.size() == a2.size();
            for (size_t i = 0; ok && i < a1.size(); ++i)
                ok = a1[i].node_id == a2[i].node_id && a1[i].centroid == a2[i].centroid && a1[i].area == a2[i].area &&
                     a1[i].tri_count == a2[i].tri_count && a1[i].bbox_min == a2[i].bbox_min;
            CHECK(ok, what);
            const auto m1 = adacpp::clash::glb_members(g.data(), g.size());
            ok = m1.size() == m2.size();
            for (size_t i = 0; ok && i < m1.size(); ++i)
                ok = m1[i].id == m2[i].id && m1[i].vertices == m2[i].vertices && m1[i].triangles == m2[i].triangles;
            CHECK(ok, what);
        };
        Opts o;
        o.u8_indices = true;
        same(make_glb(base, o), "1-byte indices");
        o = {};
        o.u16_indices = true;
        same(make_glb(base, o), "2-byte indices");
        for (int mo : {1, 2, 3}) {
            o = {};
            o.meshopt = mo;
            same(make_glb(base, o), "meshopt (TRIANGLES under both extension names, INDICES)");
        }
        same(edit(r, [](njson &j) { j["meshes"][0]["primitives"][0].erase("indices"); }),
             "a primitive without indices draws its vertices in order");
        same(edit(r, [](njson &j) { j["meshes"][0]["primitives"][0]["mode"] = 4; }), "explicit TRIANGLES mode");

        // Lines are not triangles: the element keeps its vertices, with no triangles and no area.
        const auto lines = edit(r, [](njson &j) { j["meshes"][0]["primitives"][0]["mode"] = 1; });
        const auto ls = summarize_glb_buf(lines.data(), lines.size());
        CHECK(ls.size() == 3 && ls[1].tri_count == 0 && ls[1].area == 0 && ls[1].centroid == a2[1].centroid &&
                  ls[1].bbox_max == a2[1].bbox_max,
              "a LINES element is summarised by its vertices");
        std::unordered_set<std::string> keep = {"2"};
        std::vector<float> tris;
        summarize_glb_buf(lines.data(), lines.size(), &keep, &tris);
        CHECK(tris.empty(), "a LINES element gives the overlay no triangles");
        const auto lm = adacpp::clash::glb_members(lines.data(), lines.size());
        CHECK(lm.size() == 3 && lm[1].vertices == m2[1].vertices && lm[1].triangles.empty(),
              "a LINES member has vertices and no triangles");
    }

    // Unreadable input is an error with a reason (never a crash, never a silent empty result), from
    // the diff's reader and the clash check's alike.
    auto expect_error = [](const std::vector<unsigned char> &glb, const char *needle, const char *what) {
        for (int reader = 0; reader < 2; ++reader) {
            const char *who = reader ? "clash" : "diff";
            try {
                if (reader)
                    adacpp::clash::glb_members(glb.data(), glb.size());
                else
                    summarize_glb_buf(glb.data(), glb.size());
            } catch (const std::exception &e) { // runtime_error from the diff, invalid_argument from clash
                const bool ok = std::string(e.what()).find(needle) != std::string::npos;
                if (!ok)
                    std::printf("  %s (%s): got '%s'\n", what, who, e.what());
                CHECK(ok, what);
                continue;
            }
            std::printf("  %s (%s): no error\n", what, who);
            CHECK(false, what);
        }
    };
    {
        const auto good = make_glb(base);
        auto bad_magic = good;
        bad_magic[0] = 'X';
        expect_error(bad_magic, "bad magic", "bad magic");
        expect_error({good.begin(), good.begin() + 10}, "too short", "truncated header");
        expect_error({}, "too short", "empty buffer");
        expect_error({good.begin(), good.end() - 10}, "BIN chunk", "truncated BIN");
        expect_error({good.begin(), good.begin() + 30}, "JSON chunk", "truncated JSON");
        uint32_t jlen, blen;
        std::memcpy(&jlen, good.data() + 12, 4);
        std::memcpy(&blen, good.data() + 20 + jlen, 4);
        expect_error({good.begin(), good.end() - blen - 4}, "header is cut off",
                     "file cut inside the BIN chunk header");
        expect_error({good.begin(), good.end() - blen - 8}, "BIN 0 bytes", "file cut before the BIN chunk");
        auto not_bin = good;
        not_bin[20 + jlen + 4] = 'X';
        expect_error(not_bin, "second chunk is not BIN", "second chunk with another tag");
        expect_error(assemble("[1,2]", {}), "not an object", "JSON that is not an object");
        expect_error(assemble("{not json", {}), "does not parse", "JSON that does not parse");
        Opts o;
        o.idx_acc_slot = 7;
        expect_error(make_glb(base, o), "index accessor index 7", "accessor index out of range");
        o = {};
        o.pos_view = 9;
        expect_error(make_glb(base, o), "bufferView index 9", "bufferView index out of range");
        o = {};
        o.idx_view_len_extra = 1000;
        expect_error(make_glb(base, o), "past the end of the BIN", "bufferView past the BIN end");
        o = {};
        o.pos_count_delta = 4;
        expect_error(make_glb(base, o), "past the position count", "index beyond the vertex count");
        o.u8_indices = true;
        expect_error(make_glb(base, o), "past the position count", "1-byte index beyond the vertex count");

        // meshopt: corrupt, cut short, or declared in a way this reader does not decode.
        o = {};
        o.meshopt = 1;
        o.corrupt_meshopt = true;
        expect_error(make_glb(base, o), "failed to decode", "corrupt meshopt data");
        o.corrupt_meshopt = false;
        const auto mo = make_glb(base, o);
        auto mext = [](njson &j, int view) -> njson & {
            return j["bufferViews"][view]["extensions"]["EXT_meshopt_compression"];
        };
        expect_error(edit(mo, [&](njson &j) { mext(j, 0)["byteLength"] = mext(j, 0)["byteLength"].get<int>() / 2; }),
                     "failed to decode", "meshopt data cut short");
        expect_error(edit(mo, [&](njson &j) { mext(j, 1)["mode"] = "INDICES"; }), "failed to decode",
                     "meshopt TRIANGLES data declared as INDICES");
        expect_error(edit(mo, [&](njson &j) { mext(j, 1)["mode"] = "QUADS"; }), "unknown meshopt mode 'QUADS'",
                     "unknown meshopt mode");
        expect_error(edit(mo, [&](njson &j) { mext(j, 0)["filter"] = "OCTAHEDRAL"; }), "filter 'OCTAHEDRAL'",
                     "unsupported meshopt filter");
        expect_error(edit(mo, [&](njson &j) { mext(j, 0)["byteLength"] = 1 << 20; }), "past the end of the BIN",
                     "compressed bytes past the BIN end");
        expect_error(edit(mo, [&](njson &j) { mext(j, 0)["count"] = 2; }), "past its decoded bufferView",
                     "accessor longer than the decoded view");
        expect_error(edit(mo, [&](njson &j) { mext(j, 1)["byteStride"] = 3; }), "byteStride 3",
                     "meshopt index stride that is not 2 or 4");

        // Encodings and modes this reader does not implement are named, not misread.
        auto prim = [](njson &j) -> njson & { return j["meshes"][0]["primitives"][0]; };
        expect_error(edit(good, [&](njson &j) { prim(j)["mode"] = 5; }), "primitive mode 5", "triangle strip");
        expect_error(edit(good, [&](njson &j) { prim(j)["mode"] = 9; }), "unknown primitive mode 9", "unknown mode");
        expect_error(
            edit(good, [&](njson &j) { prim(j)["extensions"]["KHR_draco_mesh_compression"] = njson::object(); }),
            "KHR_draco_mesh_compression", "Draco primitive");
        expect_error(edit(good, [](njson &j) { j["accessors"][0]["sparse"] = njson::object(); }), "sparse",
                     "sparse accessor");
        expect_error(edit(good, [](njson &j) { j["accessors"][0]["componentType"] = 5123; }), "not float32 VEC3",
                     "quantized positions");
        expect_error(edit(good, [](njson &j) { j["accessors"][1]["componentType"] = 5126; }), "componentType 5126",
                     "float indices");
        expect_error(edit(good, [](njson &j) { j["bufferViews"][0]["buffer"] = 1; }), "only buffer 0",
                     "a second buffer");

        // The element table itself.
        auto ranges = [](njson &j) -> njson & { return j["scenes"][0]["extras"]["draw_ranges_n0"]; };
        expect_error(edit(good, [&](njson &j) { ranges(j)["3"] = {6, 30}; }), "draw range of element 3",
                     "draw range past the indices");
        expect_error(edit(good, [&](njson &j) { ranges(j)["2"] = {-3, 3}; }), "non-negative", "negative draw range");
        expect_error(edit(good, [&](njson &j) { ranges(j)["2"] = 3; }), "not [start, count]", "draw range not a pair");
        expect_error(edit(good, [](njson &j) { j["scene"] = 3; }), "scene index 3", "scene index out of range");
        expect_error(edit(good, [](njson &j) { j["nodes"][0]["mesh"] = 4; }), "mesh index 4",
                     "mesh index out of range");
        expect_error(edit(good, [](njson &j) { j["scenes"][0].erase("extras"); }), "not a viewer GLB",
                     "meshes without the element table");
        // A scene-less GLB with meshes is not a viewer GLB.
        expect_error(assemble("{\"asset\":{\"version\":\"2.0\"},\"meshes\":[{}]}", {}), "no 'scenes'",
                     "meshes without scenes");
        // A valid GLB with no elements is an empty result, not an error.
        const auto empty = assemble("{\"asset\":{\"version\":\"2.0\"}}", {});
        CHECK(summarize_glb_buf(empty.data(), empty.size()).empty(), "valid empty GLB gives an empty summary");
        CHECK(adacpp::clash::glb_members(empty.data(), empty.size()).empty(), "valid empty GLB has no members");
        // An empty draw range is an element with nothing drawn, not an error.
        const auto empty_range = edit(good, [&](njson &j) { ranges(j)["2"] = {3, 0}; });
        CHECK(summarize_glb_buf(empty_range.data(), empty_range.size()).size() == 2, "empty draw range is skipped");
        bool threw = false;
        try {
            summarize_glb_file("/nonexistent/dir/missing.glb");
        } catch (const std::runtime_error &e) {
            threw = std::string(e.what()).find("cannot open") != std::string::npos;
        }
        CHECK(threw, "missing file is an error");

        // The node graph, walked for the placements.
        expect_error(edit(good, [](njson &j) { j["nodes"][0]["children"] = {0}; }), "reached twice",
                     "a node that is its own descendant");
        expect_error(edit(good, [](njson &j) { j["scenes"][0]["nodes"] = {0, 0}; }), "reached twice",
                     "a node twice in the scene");
        expect_error(edit(good,
                          [](njson &j) {
                              j["nodes"].push_back({{"children", {0}}});
                              j["nodes"].push_back({{"children", {0}}});
                              j["scenes"][0]["nodes"] = {1, 2};
                          }),
                     "reached twice", "a node with two parents");
        expect_error(edit(good, [](njson &j) { j["scenes"][0]["nodes"] = {5}; }), "out of range",
                     "scene root out of range");
        expect_error(edit(good, [](njson &j) { j["nodes"][0]["translation"] = {1.0}; }), "structure",
                     "translation with one component");
        expect_error(edit(good, [](njson &j) { j["nodes"][0]["matrix"] = {1.0, 0.0}; }), "structure",
                     "matrix with two components");
    }

    test_several_materials();
    test_placements();
    test_nodes_outside_the_scene();
    test_input_is_not_changed();

    CHECK(parse_mode("byName") == Mode::ByName, "parse byName");
    CHECK(parse_mode("byGuid") == Mode::ByGuid, "parse byGuid");
    CHECK(parse_mode("byCentroid") == Mode::ByCentroid, "parse byCentroid");
    CHECK(parse_mode("byProperty") == Mode::ByProperty, "parse byProperty");
    CHECK(parse_mode("nameThenCentroid") == Mode::NameThenCentroid, "parse nameThenCentroid");
    for (const char *bad : {"", "byname", "bad", "NameThenCentroid"}) {
        bool threw = false;
        try {
            parse_mode(bad);
        } catch (const std::invalid_argument &e) {
            threw = std::string(e.what()).find("byName") != std::string::npos; // names the valid modes
        }
        CHECK(threw, "unknown mode throws invalid_argument naming the valid modes");
    }

    if (g_fail == 0)
        std::printf("test_glb_diff: OK\n");
    return g_fail ? 1 : 0;
}
