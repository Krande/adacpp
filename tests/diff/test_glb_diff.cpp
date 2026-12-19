// Standalone test for the GLB diff core shared by the Python and wasm drivers: hand-built GLBs
// through summarize_glb_buf + diff_summaries, and the match-mode parser. The malformed GLBs go through
// the clash check's glb_members too: both read with the one reader in glb_reader.h, so both must
// refuse the same files for the same reason. See tests/diff/run.sh.
#include <cstdio>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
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

static DiffResult diff(const std::vector<Elem> &scene, const std::vector<Elem> &ref, Mode mode) {
    const auto s = make_glb(scene), r = make_glb(ref);
    auto ss = summarize_glb_buf(s.data(), s.size());
    auto rs = summarize_glb_buf(r.data(), r.size());
    CHECK(ss.size() == scene.size() && rs.size() == ref.size(), "every element is summarised");
    return diff_summaries(ss, rs, mode, 1e-3);
}

int main() {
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

        // The node graph, which only the clash check walks (for the world transforms).
        auto clash_error = [](const std::vector<unsigned char> &glb, const char *needle, const char *what) {
            try {
                adacpp::clash::glb_members(glb.data(), glb.size());
            } catch (const std::invalid_argument &e) {
                const bool ok = std::string(e.what()).find(needle) != std::string::npos;
                if (!ok)
                    std::printf("  %s: got '%s'\n", what, e.what());
                CHECK(ok, what);
                return;
            }
            std::printf("  %s: no error\n", what);
            CHECK(false, what);
        };
        clash_error(edit(good, [](njson &j) { j["nodes"][0]["children"] = {0}; }), "reached twice", "node cycle");
        clash_error(edit(good, [](njson &j) { j["scenes"][0]["nodes"] = {5}; }), "out of range",
                    "scene root out of range");
        clash_error(edit(good, [](njson &j) { j["nodes"][0]["translation"] = {1.0}; }), "expected structure",
                    "translation with one component");
        clash_error(edit(good, [](njson &j) { j["nodes"][0]["matrix"] = {1.0, 0.0}; }), "expected structure",
                    "matrix with two components");
    }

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
