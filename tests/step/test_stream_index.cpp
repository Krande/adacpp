// The reader's index of a file: a saved one is opened only if what it holds can be right, and compressed text is
// inflated in parts, up to a limit, or not at all. Built by tests/step/run.sh under the address sanitizer: an entry
// that points outside a list often reads something and doesn't stop.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "step_reader.h"

using adacpp::step::StreamIndex;
namespace binio = adacpp::step::binio;

static int g_fail = 0;
static void check(bool cond, const std::string &what) {
    if (!cond) {
        std::printf("FAIL: %s\n", what.c_str());
        ++g_fail;
    }
}

static const std::filesystem::path dir =
    std::filesystem::temp_directory_path() / ("adacpp_stream_index_" + std::to_string(::getpid()));

static std::string write(const char *name, const std::string &data) {
    const std::string path = (dir / name).string();
    std::ofstream(path, std::ios::binary) << data;
    return path;
}

// What StreamIndex::save() writes, field by field.
struct Saved {
    uint64_t fsize = 0;
    std::vector<long> ids;
    std::vector<size_t> offs;
    std::vector<uint16_t> types;
    std::vector<std::string> names;

    explicit Saved(const StreamIndex &idx, uint64_t size)
        : fsize(size), ids(idx.ids), offs(idx.offs), types(idx.types), names(idx.type_names) {}

    StreamIndex open(const std::string &file) const {
        const std::string path = (dir / "index").string();
        {
            binio::Out o(path);
            o.u64(fsize);
            o.vec(ids);
            o.vec(offs);
            for (int k = 0; k < 9; ++k) // the lists by type
                o.vec(std::vector<long>());
            o.vec(types);
            o.vec(names);
        }
        binio::In in(path);
        return StreamIndex::from_saved(file, in);
    }
};

static void test_saved_index() {
    const std::string text = "#1=A(1);\n#2=B(2);\n#3=A(3);\n";
    const std::string file = write("three.stp", text);
    const Saved good(StreamIndex::from_file(file), text.size());
    const StreamIndex opened = good.open(file);
    check(opened.ok() && opened.type_name(2) == "B", "a right index opens");
    check(opened.type_counts() == std::map<std::string, long>{{"A", 2}, {"B", 1}}, "its types are counted");

    const std::vector<std::pair<const char *, std::function<void(Saved &)>>> damages = {
        {"a type beyond the names", [](Saved &s) { s.types[1] = (uint16_t) s.names.size(); }},
        {"the largest type", [](Saved &s) { s.types[2] = 0xFFFF; }},
        {"types without names", [](Saved &s) { s.names.clear(); }},
        {"an offset at the end of the file", [](Saved &s) { s.offs[2] = s.fsize; }},
        {"an offset far beyond the file", [](Saved &s) { s.offs[0] = (size_t) -1; }},
        {"record numbers that fall", [](Saved &s) { std::swap(s.ids[0], s.ids[1]); }},
        {"a falling record number at the end", [](Saved &s) { s.ids[2] = 0; }},
        {"one record twice at the same place", [](Saved &s) { s.ids[1] = s.ids[0], s.offs[1] = s.offs[0]; }},
        {"one record twice, the later place first",
         [](Saved &s) { s.ids[1] = s.ids[0], std::swap(s.offs[0], s.offs[1]); }},
    };
    for (const auto &[what, damage] : damages) {
        Saved bad = good;
        damage(bad);
        const StreamIndex idx = bad.open(file);
        check(!idx.ok(), std::string("refused: ") + what);
        if (idx.ok()) { // what the readers would do with it
            std::string scratch;
            for (const long id : idx.ids) {
                check(idx.type_name(id).size() < 100, "a type name");
                check(idx.statement_prefix(id, 64, scratch).size() <= 64, "a statement");
            }
        }
    }
}

// A list is checked block by block as it is read: a wrong value counts wherever it is, between two blocks too.
static void test_a_long_index() {
    std::string text;
    const size_t n = 70000;
    for (size_t i = 1; i <= n; ++i)
        text += "#" + std::to_string(i) + "=A();\n";
    const std::string file = write("long.stp", text);
    const Saved good(StreamIndex::from_file(file), text.size());
    check(good.open(file).ok(), "a long index opens");
    std::vector<size_t> places = {0, 1, n / 3, n - 1};
    for (size_t k = 4096; k < n; k *= 2)
        places.insert(places.end(), {k - 1, k});
    for (const size_t i : places) {
        Saved ids = good, offs = good, types = good;
        ids.ids[i] = i > 0 ? ids.ids[i - 1] - 1 : ids.ids[1] + 1;
        offs.offs[i] = text.size();
        types.types[i] = 2;
        check(!ids.open(file).ok() && !offs.open(file).ok() && !types.open(file).ok(),
              "refused: a wrong value at " + std::to_string(i));
    }
}

// Files whose records are in no order, or there twice, are read, so their index has to open too.
static void test_index_of_an_unordered_file() {
    const std::pair<const char *, const char *> texts[] = {{"falling", "#3=A(3);\n#2=B(2);\n#1=A(1);\n"},
                                                           {"twice", "#2=A(3);\n#1=B(2);\n#2=C(1);\n"},
                                                           {"no records", "DATA;\nENDSEC;\n"},
                                                           {"without types", "#1=(A()B());\n#2=(C()D());\n"}};
    for (const auto &[what, text] : texts) {
        const std::string file = write("unordered.stp", text);
        const StreamIndex scanned = StreamIndex::from_file(file);
        const std::string saved = (dir / "saved").string();
        {
            binio::Out o(saved);
            check(scanned.save(o), "an index is saved");
        }
        binio::In in(saved);
        const StreamIndex opened = StreamIndex::from_saved(file, in);
        check(opened.ok() && opened.ids == scanned.ids && opened.offs == scanned.offs &&
                  opened.type_names == scanned.type_names,
              std::string("the index of a file opens: ") + what);
    }
}

#ifdef ADACPP_HAVE_ZLIB
static std::string gzip(const std::string &text) {
    z_stream zs{};
    deflateInit2(&zs, 6, Z_DEFLATED, 15 + 16, 8, Z_DEFAULT_STRATEGY);
    std::string out(deflateBound(&zs, (uLong) text.size()) + 32, '\0');
    zs.next_in = (Bytef *) text.data();
    zs.avail_in = (uInt) text.size();
    zs.next_out = (Bytef *) out.data();
    zs.avail_out = (uInt) out.size();
    deflate(&zs, Z_FINISH);
    out.resize(zs.total_out);
    deflateEnd(&zs);
    return out;
}

static std::string error_of(const std::function<void()> &call) {
    try {
        call();
    } catch (const std::runtime_error &e) {
        return e.what();
    }
    return "";
}
static bool has(const std::string &s, const char *part) {
    return s.find(part) != std::string::npos;
}

// Members one after the other are one file, wherever the parts that it comes in begin; the limit is for all of them.
static void test_members(const std::string &text, const std::string &zipped) {
    using adacpp::step::gunzip;
    using adacpp::step::parts_of;
    const std::string one = "#1=A('", two = "x');\n#2=B();\n#3", three = "=C();\n", all = one + two + three;
    const std::string a = gzip(one), b = gzip(two), c = gzip(three), none = gzip(""), zeros(700, '\0');
    const std::string members = a + none + b + c + none;
    const auto read = [](const std::string &data, size_t part) { return gunzip(parts_of(data, part), "it"); };
    for (size_t part = 1; part <= members.size(); ++part) // among them every border and every split header
        check(read(members, part) == all && read(a + zeros + b + c + zeros, part) == all,
              "members in parts of " + std::to_string(part));
    check(read(none, 3).empty() && read(none + zipped, 1000) == text, "an empty member");
    check(read(zipped + gzip(one), zipped.size()) == text + one, "a member that begins with a part");
    check(read(zipped + gzip(one), zipped.size() + 1) == text + one, "a header split between two parts");

    for (const std::string tail : {"tail", "\x1f and more", "\x8b"})
        for (const size_t part : {(size_t) 1, (size_t) 2, a.size(), a.size() + 1, (size_t) 1000})
            check(read(a + tail, part) == one && read(a + zeros + tail, part) == one, "other bytes behind: " + tail);

    for (const size_t part : {(size_t) 1, (size_t) 5, a.size(), a.size() + 1, (size_t) 1000}) {
        for (size_t left = 1; left < b.size(); ++left) {
            const std::string why = error_of([&] { read(a + b.substr(0, left), part); });
            check(has(why, "cut off") && has(why, std::to_string(a.size() + left).c_str()),
                  "a second member of " + std::to_string(left) + " bytes: " + why);
        }
        std::string damaged = a + b;
        damaged[damaged.size() - 6] ^= 1;
        check(has(error_of([&] { read(damaged, part); }), "damaged, at byte"), "a second member that is damaged");
        damaged = a + b;
        damaged[a.size() + 2] = 1;
        check(has(error_of([&] { read(damaged, part); }), "damaged, at byte"), "a second header that is damaged");
        check(gunzip(parts_of(members, part), "it", all.size()) == all, "as much as the limit allows, in members");
        check(has(error_of([&] { gunzip(parts_of(members, part), "it", all.size() - 1); }), "inflating stopped at"),
              "the limit is for all members");
    }
    for (const char *kind : {"stp", "ifc"}) {
        const std::string plain = write("plain", all), path = write((std::string("members.") + kind).c_str(), members);
        const StreamIndex want = StreamIndex::from_file(plain), i = StreamIndex::from_file(path),
                          j = StreamIndex::from_file_pread(path), k(members);
        for (const StreamIndex *idx : {&i, &j, &k})
            check(want.ids.size() == 3 && idx->ids == want.ids && idx->offs == want.offs, "the index of members");
    }
}

static void test_gunzip() {
    using adacpp::step::gunzip;
    using adacpp::step::parts_of;
    std::string text;
    for (int i = 1; i <= 20000; ++i)
        text += "#" + std::to_string(i) + "=CARTESIAN_POINT('',(" + std::to_string(i * 7919 % 10007) + ".,0.,0.));\n";
    const std::string zipped = gzip(text);

    // An input of 4 GiB and more comes in parts, as zlib counts in 32 bits. The parts can have any size.
    for (const size_t part :
         {(size_t) 1, (size_t) 7, (size_t) 4096, zipped.size() - 1, zipped.size(), (size_t) 1 << 30})
        check(gunzip(parts_of(zipped, part), "it") == text, "inflated in parts of " + std::to_string(part));

    for (const size_t cut : {(size_t) 2, (size_t) 10, zipped.size() / 2, zipped.size() - 8, zipped.size() - 1})
        for (const size_t part : {(size_t) 5, (size_t) 1 << 30}) {
            const std::string why = error_of([&] { gunzip(parts_of({zipped.data(), cut}, part), "it"); });
            check(has(why, "it is gzip-compressed and cut off") && has(why, std::to_string(cut).c_str()),
                  "cut off after " + std::to_string(cut) + ": " + why);
        }
    std::string damaged = zipped;
    damaged[damaged.size() - 6] ^= 1; // the checksum
    check(has(error_of([&] { gunzip(parts_of(damaged), "it"); }), "damaged, at byte"), "a wrong checksum");
    damaged = zipped;
    damaged[2] = 1; // the method
    check(has(error_of([&] { gunzip(parts_of(damaged), "it"); }), "damaged, at byte"), "an unknown method");

    check(gunzip(parts_of(zipped), "it", text.size()) == text, "as much as the limit allows");
    const std::string why = error_of([&] { gunzip(parts_of(zipped), "it", text.size() - 1); });
    check(has(why, "inflating stopped at") && has(why, std::to_string(text.size() - 1).c_str()), "the limit: " + why);

    test_members(text, zipped);

    // Every way to open a compressed file gives the same, and says what is wrong with a cut-off one.
    const std::string good = write("good.gz", zipped), cut = write("cut.gz", zipped.substr(0, zipped.size() / 2));
    const StreamIndex a = StreamIndex::from_file(good), b = StreamIndex::from_file_pread(good), c(zipped);
    check(a.ids.size() == 20000 && a.ids == b.ids && a.offs == b.offs && a.ids == c.ids && a.offs == c.offs,
          "the same index each way");
    std::string s1, s2;
    check(a.statement_bytes(777, s1) == b.statement_bytes(777, s2) && !a.statement_bytes(777, s1).empty(),
          "the same statement");
    for (const auto &why_cut :
         {error_of([&] { StreamIndex::from_file(cut); }), error_of([&] { StreamIndex::from_file_pread(cut); })})
        check(has(why_cut, cut.c_str()) && has(why_cut, "cut off"), "names the file: " + why_cut);
    check(has(error_of([&] { StreamIndex(std::string_view(zipped).substr(0, 50)); }), "cut off"), "in memory");
}
#else
static void test_gunzip() {
    std::printf("built without zlib: gzip is not tested\n");
}
#endif

int main() {
    std::filesystem::create_directories(dir);
    test_saved_index();
    test_a_long_index();
    test_index_of_an_unordered_file();
    test_gunzip();
    std::filesystem::remove_all(dir);
    std::printf(g_fail ? "%d checks failed\n" : "stream index: ok\n", g_fail);
    return g_fail ? 1 : 0;
}
