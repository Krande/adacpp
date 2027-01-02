// Native run of the sharded STEP/IFC -> GLB protocol (step_glb_shard.h / ifc_glb_shard.h): the same
// verbs the browser workers call through embind, here N shard objects in one process sharing a real
// directory. Pins that the sharded conversion writes what the single-worker path writes (triangles for
// STEP, products for IFC), that a missing or corrupt index opens as root_count() == -1, and gives the
// sanitizer builds (ASan/LSan) the whole protocol to check -- including the huge-root face split, which
// the generated model (tests/fixtures/gen_faceted_fixtures.py) takes.
//
// usage: test_glb_shards <model.stp|model.ifc> <work_dir> [N]

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "../../src/cad/ifc_glb_shard.h"
#include "../../src/cad/step_glb_shard.h"

namespace fs = std::filesystem;

namespace {

int failures = 0;
void check(const char *name, bool ok, long a = 0, long b = 0) {
    std::printf("  %s %s (%ld, %ld)\n", ok ? "ok  " : "FAIL", name, a, b);
    if (!ok)
        ++failures;
}

std::string text_of(const fs::path &path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}

// What `work` says on stderr, which is a file from then on. Shown on stdout, for a sanitizer's report.
template <class Work> std::string said_by(const fs::path &file, Work work) {
    std::fflush(stderr);
    if (!std::freopen(file.string().c_str(), "w", stderr))
        check("stderr to a file", false);
    work();
    std::fflush(stderr);
    const std::string said = text_of(file);
    std::printf("%s", said.c_str());
    return said;
}

// The sums of the numbers that the lines on turned loops and on lost faces have, by name.
std::map<std::string, long> counts_in(const std::string &said) {
    std::map<std::string, long> out;
    const auto number = [&](size_t at) { return std::atol(said.c_str() + at); };
    for (const std::string name : {"shell:loop-turned", "shell:loop-unclear"})
        for (size_t at = said.find(name); at != std::string::npos; at = said.find(name, at + 1))
            out[name] += number(said.find_last_of(" ", at - 2) + 1); // "2 shell:loop-turned"
    for (const std::string name : {"\"dropped_faces\":", "\"suspect_faces\":"})
        for (size_t at = said.find(name); at != std::string::npos; at = said.find(name, at + 1))
            out[name] += number(at + name.size());
    const std::string kinds = "\"drop_by_surface\":{";
    for (size_t at = said.find(kinds); at != std::string::npos; at = said.find(kinds, at + 1))
        for (size_t from = at + kinds.size(); said[from] == '"' || said[from] == ',';) {
            from += said[from] == ',';
            const size_t colon = said.find("\":", from);
            out[said.substr(from, colon + 1 - from)] += number(colon + 2);
            from = said.find_first_of(",}", colon);
        }
    for (auto it = out.begin(); it != out.end();)
        it = it->second ? std::next(it) : out.erase(it);
    return out;
}

template <class Shard, class Single> int run(const std::string &model, const fs::path &dir, int n, Single single) {
    const fs::path lanes = dir / "lanes", parts = dir / "parts", spill = dir / "spill";
    for (const fs::path &d : {lanes, parts, spill})
        fs::create_directories(d);
    const std::string idx = (dir / "model.idx").string();

    const fs::path said = dir / "said.txt";
    long want = 0;
    const auto convert = [&] { want = single((dir / "single.glb").string(), spill.string()); };
    const std::map<std::string, long> counts = counts_in(said_by(said, convert));
    check("a second conversion counts from 0", counts_in(said_by(said, convert)) == counts);
    check("single-worker conversion", want > 0, want);

    const long nroots = Shard::prepare(model, idx, n);
    check("prepare", nroots >= 0, nroots);
    std::vector<std::unique_ptr<Shard>> sh;
    for (int k = 0; k < n; ++k)
        sh.push_back(std::make_unique<Shard>(model, idx, 2.0, 20.0));
    check("every shard opens the index", sh.back()->root_count() == nroots, sh.back()->root_count(), nroots);
    // not a cut: a slice would cut a part of the solid
    const bool cut = text_of(model).find("=IFCBOOLEANRESULT(") != std::string::npos;
    check(cut ? "a cut isn't split by faces" : "the big root takes the face split",
          (sh[0]->huge_count() > 0) == (!cut && n > 1), sh[0]->huge_count());

    long got = 0;
    const auto shards = [&] {
        for (long h = 0; h < sh[0]->huge_count(); ++h) {
            const long nf = sh[0]->huge_faces(h), chunk = std::max(64L, (nf + 4L * n - 1) / (4L * n));
            long k = 0;
            for (long f0 = 0; f0 < nf; f0 += chunk, ++k)
                check("process_huge",
                      sh[(size_t) (k % n)]->process_huge(h, f0, std::min(nf, f0 + chunk), parts.string()) >= 0);
            const long r = sh[0]->assemble_huge(h, chunk, parts.string(), lanes.string(), 0);
            check("assemble_huge", r >= 0, r);
            got += r;
        }
        const std::vector<long> ends = sh[0]->plan_batches(32L * n);
        for (size_t b = 0, begin = 0; b < ends.size(); begin = (size_t) ends[b], ++b)
            got += sh[b % (size_t) n]->process((long) begin, ends[b], lanes.string(), (int) (b % (size_t) n));
        for (auto &s : sh)
            s->persist();
    };
    const std::map<std::string, long> told = counts_in(said_by(said, shards));
    for (const auto &[name, count] : counts)
        check(name.c_str(), told.count(name) && told.at(name) == count, told.count(name) ? told.at(name) : 0, count);
    check("the shards tell nothing else", told.size() == counts.size());
    if (model.find("faceted_mixed") != std::string::npos)
        check("loops and lost faces", counts.count("shell:loop-turned") && counts.count("\"dropped_faces\":"));
    check("told once", counts_in(said_by(said, [&] {
                           for (auto &s : sh)
                               s->persist();
                       })).empty());
    sh.clear();
    const fs::path out = dir / "sharded.glb";
    const long merged = Shard::merge_lanes(lanes.string(), n, out.string());
    check("merge", merged > 0 && fs::file_size(out) > 100, merged);
    check("sharded == single-worker", got == want, got, want);

    // corrupt indexes open as -1 (never trap, never allocate from a garbage length)
    Shard missing(model, (dir / "missing.idx").string(), 2.0, 20.0);
    check("missing index", missing.root_count() == -1);
    const std::string bad = (dir / "bad.idx").string();
    {
        std::ifstream in(idx, std::ios::binary);
        std::string bytes((std::istreambuf_iterator<char>(in)), {});
        std::ofstream(bad, std::ios::binary).write(bytes.data(), (std::streamsize) (bytes.size() / 2));
    }
    Shard truncated(model, bad, 2.0, 20.0);
    check("truncated index", truncated.root_count() == -1);
    {
        std::ifstream in(idx, std::ios::binary);
        std::string head(8, '\0');
        in.read(head.data(), 8);
        std::string junk(4096, '\xff');
        junk.replace(0, 8, head); // the right magic, then huge lengths
        std::ofstream(bad, std::ios::binary).write(junk.data(), (std::streamsize) junk.size());
    }
    Shard garbage(model, bad, 2.0, 20.0);
    check("garbage index", garbage.root_count() == -1);
    {
        std::ifstream in(idx, std::ios::binary);
        std::string bytes((std::istreambuf_iterator<char>(in)), {});
        bytes[7] = '2'; // the mark of the layout before this one, which has a list less
        std::ofstream(bad, std::ios::binary).write(bytes.data(), (std::streamsize) bytes.size());
    }
    Shard older(model, bad, 2.0, 20.0);
    check("index of an older layout", older.root_count() == -1);
    return failures;
}

// The model with a circle under the surface of some faces of its big root, by their place in the shell. The k-th of
// `faces` gets the curve #9000010 + 10 * k, which names itself.
std::string with_circles(std::string text, const std::vector<long> &faces) {
    const size_t shell = text.find("=CLOSED_SHELL('',(") + 18;
    std::vector<std::string> ids; // "#12"
    for (size_t at = shell, end; text[at - 1] != ')'; at = end + 1) {
        end = text.find_first_of(",)", at);
        ids.push_back(text.substr(at, end - at));
    }
    std::string more = "#9000001=DIRECTION('',(0.,0.,1.));\n#9000002=VECTOR('',#9000001,1.);\n";
    for (size_t k = 0; k < faces.size(); ++k) {
        const std::string curve = "#" + std::to_string(9000010 + 10 * k),
                          surface = "#" + std::to_string(9000011 + 10 * k);
        more += curve + "=SURFACE_CURVE(''," + curve + ",(),.CURVE_3D.);\n" + surface +
                "=SURFACE_OF_LINEAR_EXTRUSION(''," + curve + ",#9000002);\n";
        const size_t face = text.find("\n" + ids[(size_t) faces[k]] + "=FACE_SURFACE("),
                     at = text.find("),#", face) + 2;
        text.replace(at, text.find(',', at) - at, surface);
    }
    return text.insert(text.rfind("ENDSEC;"), more);
}

// A big STEP root that refers to itself in the ranges of some shards only. Every shard has a directory of its own, and
// the one that joins the parts gets the files of the ranges and no other, as in the browser, where a worker sees the
// files that it opens by name.
void run_circles(const std::string &model, const fs::path &dir, int n, const std::vector<long> &faces) {
    std::printf(" the big root refers to itself in %zu face(s)\n", faces.size());
    const std::string bad = (dir / "circle.stp").string(), idx = (dir / "circle.idx").string();
    {
        std::ofstream out(bad, std::ios::binary);
        out << with_circles(text_of(model), faces);
    }
    const fs::path lanes = dir / "circle_lanes", spill = dir / "circle_spill", joined = dir / "circle_joined";
    for (const fs::path &d : {lanes, spill, joined})
        fs::create_directories(d);
    const fs::path said = dir / "stderr.txt";
    const long want =
        adacpp::step_to_glb_single(bad, (dir / "circle_single.glb").string(), spill.string(), 2.0, 20.0, false);
    check("the small solids are left", want == 72, want, 72);
    adacpp::StepGlbShard::prepare(bad, idx, n);
    std::vector<std::unique_ptr<adacpp::StepGlbShard>> sh;
    for (int k = 0; k < n; ++k)
        sh.push_back(std::make_unique<adacpp::StepGlbShard>(bad, idx, 2.0, 20.0));
    check("it takes the face split", sh[0]->huge_count() == 1, sh[0]->huge_count());
    const long nf = sh[0]->huge_faces(0), chunk = (nf + 4L * n - 1) / (4L * n);
    long parts = 0, files = 0;
    for (int k = 0; k < n; ++k)
        fs::create_directories(dir / ("circle_parts" + std::to_string(k)));
    for (long f0 = 0; f0 < nf; f0 += chunk, ++parts) {
        const long k = parts % n;
        const fs::path own = dir / ("circle_parts" + std::to_string(k));
        check("process_huge", sh[(size_t) k]->process_huge(0, f0, std::min(nf, f0 + chunk), own.string()) >= 0);
        const std::string name = "huge0_" + std::to_string(f0) + ".part";
        fs::copy_file(own / name, joined / name);
    }
    for (int k = 0; k < n; ++k)
        files += std::distance(fs::directory_iterator(dir / ("circle_parts" + std::to_string(k))), {});
    check("a file for each range and no other", files == parts, files, parts);

    std::fflush(stderr);
    if (!std::freopen(said.string().c_str(), "w", stderr))
        check("stderr to a file", false);
    long got = sh[(size_t) n - 1]->assemble_huge(0, chunk, joined.string(), lanes.string(), n - 1);
    std::fflush(stderr);
    const std::string named = text_of(said);
    std::printf("  %s", named.c_str());
    check("nothing of it is baked", got == 0, got);
    const size_t first = named.find("[STEP-DROPPED]");
    check("it is named once",
          first != std::string::npos && named.find("[STEP-DROPPED]", first + 1) == std::string::npos);
    check("with the circle of its first range",
          named.find("(circular-reference:SURFACE_CURVE (#9000010))") != std::string::npos);
    check("the parts are removed", fs::is_empty(joined));

    long begin = 0, k = 0;
    for (const long end : sh[0]->plan_batches(32L * n)) {
        got += sh[(size_t) (k % n)]->process(begin, end, lanes.string(), (int) (k % n));
        begin = end;
        ++k;
    }
    for (auto &s : sh)
        s->persist();
    sh.clear();
    const fs::path out = dir / "circle.glb";
    check("merge", adacpp::merge_step_glb_lanes(lanes.string(), n, out.string(), false) > 0);
    check("the rest is as with a single worker", got == want, got, want);
    const long size = (long) fs::file_size(out), single = (long) fs::file_size(dir / "circle_single.glb");
    check("and the GLB as large", size == single, size, single);
    for (const fs::path &d : {lanes, spill, joined})
        fs::remove_all(d);
    for (int i = 0; i < n; ++i)
        fs::remove_all(dir / ("circle_parts" + std::to_string(i)));
}

struct StepShard : adacpp::StepGlbShard {
    using adacpp::StepGlbShard::StepGlbShard;
    static long merge_lanes(const std::string &dir, int n, const std::string &out) {
        return adacpp::merge_step_glb_lanes(dir, n, out, false);
    }
};
struct IfcShard : adacpp::IfcGlbShard {
    using adacpp::IfcGlbShard::IfcGlbShard;
    static long merge_lanes(const std::string &dir, int n, const std::string &out) {
        return adacpp::merge_ifc_glb_lanes(dir, n, out, false);
    }
};

} // namespace

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: test_glb_shards <model.stp|model.ifc> <work_dir> [N]\n");
        return 2;
    }
    const std::string model = argv[1];
    const fs::path dir = argv[2];
    const int n = argc > 3 ? std::atoi(argv[3]) : 3;
    fs::remove_all(dir);
    fs::create_directories(dir);
    const bool ifc =
        model.size() > 4 && (model.substr(model.size() - 4) == ".ifc" || model.substr(model.size() - 4) == ".IFC");
    std::printf("GLB shards (native): %s N=%d\n", model.c_str(), n);
    int f = ifc ? run<IfcShard>(model, dir, n,
                                [&](const std::string &out, const std::string &spill) {
                                    return adacpp::stream_ifc_to_glb(model, out, 2.0, 20.0, false, spill, 0.0, 1);
                                })
                : run<StepShard>(model, dir, n, [&](const std::string &out, const std::string &spill) {
                      return adacpp::step_to_glb_single(model, out, spill, 2.0, 20.0, false);
                  });
    if (!ifc && n > 1 && model.find("faceted_mixed") == std::string::npos) {
        run_circles(model, dir, n, {1000});
        run_circles(model, dir, n, {700, 2500}); // in two ranges, of two shards
    }
    f = failures;
    std::fclose(stderr); // it may be a file in `dir`
    fs::remove_all(dir);
    return f ? 1 : 0;
}
