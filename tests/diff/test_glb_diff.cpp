// Standalone test for the GLB diff core shared by the Python and wasm drivers: hand-built GLBs
// through summarize_glb_buf + diff_summaries, and the match-mode parser. See tests/diff/run.sh.
#include <cstdio>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <meshoptimizer.h>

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
    int meshopt = 0;               // 1: positions ATTRIBUTES + indices TRIANGLES; 2: the same, KHR name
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
    size_t pos_bytes = pos.size() * 4, idx_bytes = idx.size() * (o.u8_indices ? 1 : 4);
    if (o.meshopt) {
        const char *ext = o.meshopt == 2 ? "KHR_meshopt_compression" : "EXT_meshopt_compression";
        std::vector<unsigned char> ep(meshopt_encodeVertexBufferBound(nverts, 12));
        ep.resize(meshopt_encodeVertexBuffer(ep.data(), ep.size(), pos.data(), nverts, 12));
        std::vector<unsigned char> ei(meshopt_encodeIndexBufferBound(idx.size(), nverts));
        ei.resize(meshopt_encodeIndexBuffer(ei.data(), ei.size(), idx.data(), idx.size()));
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
              << ",\"byteStride\":4,\"mode\":\"TRIANGLES\",\"count\":" << idx.size() << "}}}";
    } else {
        put(bin, pos.data(), pos_bytes);
        if (o.u8_indices) {
            for (uint32_t v : idx) {
                unsigned char c = (unsigned char) v;
                put(bin, &c, 1);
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
       << ",\"type\":\"VEC3\"},{\"bufferView\":1,\"componentType\":" << (o.u8_indices ? 5121 : 5125)
       << ",\"count\":" << idx.size() << ",\"type\":\"SCALAR\"}],"
       << "\"bufferViews\":[" << views.str() << "],\"buffers\":[{\"byteLength\":" << bin.size() << "}]}";
    return assemble(js.str(), bin);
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
        Opts u8;
        u8.u8_indices = true;
        DiffResult d = diff(base, base, Mode::ByName);
        const auto g = make_glb(base, u8), r = make_glb(base);
        auto a1 = summarize_glb_buf(g.data(), g.size()), a2 = summarize_glb_buf(r.data(), r.size());
        CHECK(a1.size() == 3 && a1.size() == a2.size() && a1[2].centroid == a2[2].centroid && a1[2].area == a2[2].area,
              "1-byte indices read as 1-byte");
        CHECK(d.n_unchanged == 3, "plain: unchanged");
        for (int mo : {1, 2}) {
            Opts m;
            m.meshopt = mo;
            const auto mg = make_glb(base, m);
            auto s1 = summarize_glb_buf(mg.data(), mg.size());
            CHECK(s1.size() == 3 && s1[1].centroid == a2[1].centroid && s1[1].area == a2[1].area,
                  "meshopt (ATTRIBUTES + TRIANGLES, EXT and KHR names) matches the raw GLB");
        }
    }

    // Unreadable input is an error with a reason (never a crash, never a silent empty summary).
    auto expect_error = [](const std::vector<unsigned char> &glb, const char *needle, const char *what) {
        try {
            summarize_glb_buf(glb.data(), glb.size());
        } catch (const std::runtime_error &e) {
            const bool ok = std::string(e.what()).find(needle) != std::string::npos;
            if (!ok)
                std::printf("  %s: got '%s'\n", what, e.what());
            CHECK(ok, what);
            return;
        }
        std::printf("  %s: no error\n", what);
        CHECK(false, what);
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
        o = {};
        o.meshopt = 1;
        o.corrupt_meshopt = true;
        expect_error(make_glb(base, o), "failed to decode", "corrupt meshopt data");
        // A scene-less GLB with meshes is not a viewer GLB.
        expect_error(assemble("{\"asset\":{\"version\":\"2.0\"},\"meshes\":[{}]}", {}), "no 'scenes'",
                     "meshes without scenes");
        // A valid GLB with no elements is an empty summary, not an error.
        const auto empty = assemble("{\"asset\":{\"version\":\"2.0\"}}", {});
        CHECK(summarize_glb_buf(empty.data(), empty.size()).empty(), "valid empty GLB gives an empty summary");
        bool threw = false;
        try {
            summarize_glb_file("/nonexistent/dir/missing.glb");
        } catch (const std::runtime_error &e) {
            threw = std::string(e.what()).find("cannot open") != std::string::npos;
        }
        CHECK(threw, "missing file is an error");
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
