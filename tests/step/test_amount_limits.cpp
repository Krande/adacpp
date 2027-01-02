// The limits of what a file may ask for (amount_limits.h, file_places.h), by themselves: at the amounts where 32 bits
// are not enough, and for the ways in which a file can say that something is placed.
//
// Build + run through tests/step/run.sh. The first part says more where size_t has 32 bits:
//   CXX=em++ RUNNER=node bash tests/step/run.sh

#include "amount_limits.h"
#include "file_places.h"
#include "ngeom_shell_sense.h"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

using namespace adacpp;

static int failures = 0;
static void check(bool ok, const std::string &what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    failures += !ok;
}

// -- amounts
// -----------------------------------------------------------------------------------------------------------

// A face of `n` contours with `corners` points each. Those from `again` on have the loop of the first.
static bool compared_too_often(size_t n, size_t corners, size_t again) {
    ngeom::FaceSurfaceN face;
    std::vector<ngeom::shell_sense::Contour> contours(n);
    for (size_t k = 0; k < n; ++k) {
        ngeom::FaceBoundN bound;
        bound.loop = std::make_shared<ngeom::LoopN>();
        bound.loop->src_id = k < again ? long(k + 1) : 1;
        face.bounds.push_back(bound);
        contours[k].bound = k;
        contours[k].points.resize(corners);
    }
    return ngeom::shell_sense::too_many_again(face, contours);
}

static void comparisons() {
    check(!compared_too_often(3, 4, 1), "a few contours again are compared");
    check(compared_too_often(3000, 4, 1), "3,000 contours again are not");
    check(compared_too_often(32768, 4, 1), "32,768 contours of 4 points, 2^32 comparisons, are not");
    check(compared_too_often(65537, 1, 1), "65,537 contours of a point are not");
    check(!compared_too_often(32768, 4, 32768), "as many that are all different are compared");
}

static void corners() {
    using limits::Corners;
    constexpr uint32_t OVER = UINT32_MAX;
    Corners alone;
    alone.over(7);
    check(alone.too_many(8, 1) && alone.too_much() == 7, "a record that is too much by itself is named");
    Corners after;
    const Corners::Count face[] = {{1, 4, 1}, {2, 4, 0}};
    check(!after.too_many(face, 2), "a face is not too much");
    after.over(7);
    check(after.too_many(8, 1) && after.too_much() == 7, "one that is, after a face of 4 corners, is named");
    Corners loop;
    const Corners::Count large[] = {{3, 4, 1}, {4, OVER, 0}};
    check(loop.too_many(large, 2) && loop.too_much() == 3, "a loop that is too much makes its face too much");
    Corners whole;
    bool over = false;
    for (long k = 0; k < 10; ++k) // 2^32 corners and some more, of faces that are all different
        over = over || whole.too_many(100 + k, size_t(1) << 29);
    check(!over, "different faces are never too much");
    for (int k = 0; k < 9; ++k)
        over = whole.too_many(100, size_t(1) << 29);
    check(over && whole.too_much() == 100, "one of them again and again is");
    Corners parts;
    const Corners::Log log{{1, 4, 0}, {7, OVER, 0}};
    check(parts.too_many(log) && parts.too_much() == 7, "what a log says is too much is named");
}

static void lists() {
    limits::Again again;
    again.read(1, limits::MAX_REPEATED_PIECES);
    again.read(2, 0);
    check(!again.too_many(1) && again.too_many(2), "what is named again counts by its pieces, and one that has none");
    limits::Again large;
    large.read(1, SIZE_MAX);
    check(!large.too_many(3) && large.too_many(1) && large.too_many(3), "and stays too many");
}

// -- places
// ------------------------------------------------------------------------------------------------------------

using Edit = std::function<std::string(std::string)>;

struct File {
    std::string data;
    int next = 1;

    int add(const std::string &body) {
        data += "#" + std::to_string(next) + "=" + body + ";\n";
        return next++;
    }
    static std::string ref(int id) {
        return "#" + std::to_string(id);
    }
    int shape(const std::string &items, const std::string &kind = "SHAPE_REPRESENTATION") {
        return add(kind + "('',(" + items + "),$)");
    }
    int relation(int a, int b) {
        return add("SHAPE_REPRESENTATION_RELATIONSHIP('',''," + ref(a) + "," + ref(b) + ")");
    }
    // The product definition of a product with this shape.
    int product(int shape) {
        const int of = add("PRODUCT_DEFINITION('','',$,$)");
        const int is = add("PRODUCT_DEFINITION_SHAPE('',''," + ref(of) + ")");
        add("SHAPE_DEFINITION_REPRESENTATION(" + ref(is) + "," + ref(shape) + ")");
        return of;
    }
    // `n` assemblies that each have the one before twice. The relation that gives a use its place counts no more.
    int assemblies(int n, int part, int shape) {
        for (int k = 0; k < n; ++k) {
            const int its = this->shape(""), whole = product(its);
            for (int twice = 0; twice < 2; ++twice) {
                const int use = add("NEXT_ASSEMBLY_USAGE_OCCURRENCE('u','',''," + ref(whole) + "," + ref(part) + ",$)");
                const int is = add("PRODUCT_DEFINITION_SHAPE('',''," + ref(use) + ")");
                add("CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(" + ref(relation(shape, its)) + "," + ref(is) + ")");
            }
            part = whole;
            shape = its;
        }
        return part;
    }
    // `n` shapes that each have the one before twice as a mapped item.
    int maps(int n, int shape) {
        for (int k = 0; k < n; ++k) {
            const int map = add("REPRESENTATION_MAP(#8000099," + ref(shape) + ")");
            const int a = add("MAPPED_ITEM(''," + ref(map) + ",#8000099)"),
                      b = add("MAPPED_ITEM(''," + ref(map) + ",#8000099)");
            shape = this->shape(ref(a) + "," + ref(b));
        }
        return shape;
    }
    int solid() {
        return shape("#8000098", "ADVANCED_BREP_SHAPE_REPRESENTATION");
    }
    std::string text() const {
        return "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('AP242'));\nENDSEC;\nDATA;\n" + data +
               "ENDSEC;\nEND-ISO-10303-21;\n";
    }
};

static std::string assemblies(int n) {
    File f;
    const int shape = f.solid();
    f.assemblies(n, f.product(shape), shape);
    return f.text();
}
static std::string maps(int n) {
    File f;
    f.product(f.maps(n, f.solid()));
    return f.text();
}
// Assemblies of a part whose shape has, by a relation that places nothing, one that is mapped. With a product of its
// own, or by way of more shapes: each names the one before, or is named by it.
static std::string related(int n, bool turned, bool own, int between) {
    File f;
    int shape = f.maps(n, f.solid());
    if (own)
        f.product(shape);
    for (int k = 0; k <= between; ++k) {
        const int next = f.shape("");
        turned ? f.relation(shape, next) : f.relation(next, shape);
        shape = next;
    }
    f.assemblies(n, f.product(shape), shape);
    return f.text();
}
// Mapped shapes that have the solid by a relation, twice at each level: the map's own level, and no assembly.
static std::string relations(int n, bool turned) {
    File f;
    int shape = f.solid();
    for (int k = 0; k < n; ++k) {
        const int next = f.shape("");
        for (int twice = 0; twice < 2; ++twice)
            turned ? f.relation(shape, next) : f.relation(next, shape);
        shape = next;
    }
    f.product(shape);
    return f.text();
}

static std::string with_all(std::string text, const std::string &what, const std::string &by) {
    for (size_t at = 0; (at = text.find(what, at)) != text.npos; at += by.size())
        text.replace(at, what.size(), by);
    return text;
}
// Each record `NAME(a,b,...)`, as `edit` gives it.
static std::string each_record(std::string text, const std::string &name, const Edit &edit) {
    for (size_t at = 0; (at = text.find("=" + name + "(", at)) != text.npos;) {
        const size_t from = at + name.size() + 2, to = text.find(");", from);
        const std::string by = "=(" + edit(text.substr(from, to - from)) + ")";
        text.replace(at, to + 1 - at, by);
        at += by.size();
    }
    return text;
}
static std::string complex_items(const std::string &text) {
    return each_record(text, "MAPPED_ITEM", [](const std::string &args) {
        return "GEOMETRIC_REPRESENTATION_ITEM() MAPPED_ITEM(" + args.substr(3) + ")\nREPRESENTATION_ITEM('a)b')";
    });
}
static std::string complex_uses(const std::string &text) {
    return each_record(text, "NEXT_ASSEMBLY_USAGE_OCCURRENCE", [](const std::string &args) {
        return "ASSEMBLY_COMPONENT_USAGE($)NEXT_ASSEMBLY_USAGE_OCCURRENCE()PRODUCT_DEFINITION_RELATIONSHIP(" +
               args.substr(0, args.rfind(',')) + ")PRODUCT_DEFINITION_USAGE()";
    });
}
static std::string complex_shapes(const std::string &text) {
    return each_record(each_record(each_record(text, "SHAPE_REPRESENTATION_RELATIONSHIP",
                                               [](const std::string &args) {
                                                   return "REPRESENTATION_RELATIONSHIP(" + args +
                                                          ")SHAPE_REPRESENTATION_RELATIONSHIP()";
                                               }),
                                   "PRODUCT_DEFINITION_SHAPE",
                                   [](const std::string &args) {
                                       return "PRODUCT_DEFINITION_SHAPE()PROPERTY_DEFINITION(" + args + ")";
                                   }),
                       "SHAPE_REPRESENTATION",
                       [](const std::string &args) { return "REPRESENTATION(" + args + ")SHAPE_REPRESENTATION()"; });
}
static std::string lower(std::string text) {
    for (size_t at = text.find("DATA;"); at < text.size(); ++at)
        text[at] = text[at] >= 'A' && text[at] <= 'Z' ? char(text[at] - 'A' + 'a') : text[at];
    return text;
}
static std::string mixed(std::string text) {
    for (size_t at = text.find("DATA;"); at < text.size(); at += 2)
        text[at] = text[at] >= 'A' && text[at] <= 'Z' ? char(text[at] - 'A' + 'a') : text[at];
    return text;
}

// A file of 30 levels is refused, and one of 3 isn't.
static void both_ways(const std::string &what, const std::function<std::string(int)> &file, int many = 30) {
    check(step::too_many_places(file(3)).empty(), what + ": 3 levels are read");
    const std::string why = step::too_many_places(file(many));
    check(why.find("more than 1000000 times (#") != why.npos, what + ": too many are refused");
}

static void ways_to_place() {
    both_ways("assemblies", assemblies);
    both_ways("mapped items", maps);
    for (const bool turned : {false, true}) {
        const std::string order = turned ? " named by it" : " that names it";
        for (const bool own : {false, true})
            both_ways(
                "assemblies of a shape" + order + " with maps" + (own ? " and a product" : ""),
                [&](int n) { return related(n, turned, own, 0); }, 15);
        both_ways(
            "assemblies of one" + order + " by way of two others", [&](int n) { return related(n, turned, false, 2); },
            15);
        both_ways("shapes" + order + " twice", [&](int n) { return relations(n, turned); });
    }
    const std::pair<const char *, Edit> ways[] = {
        {"of several names, the items", complex_items},
        {"of several names, the uses", complex_uses},
        {"of several names, the shapes", complex_shapes},
        {"all of several names", [](const std::string &t) { return complex_shapes(complex_uses(complex_items(t))); }},
        {"small letters", lower},
        {"mixed letters", mixed},
        {"in a scope", [](const std::string &t) { return with_all(t, "DATA;\n", "DATA;\n#1000000=&SCOPE\n"); }},
        {"an odd quote in the header", [](const std::string &t) { return with_all(t, "('AP242')", "('it's AP242')"); }},
        {"two sections",
         [](const std::string &t) { return with_all(t, "\n#60=", "\nENDSEC;\nDATA('b',('x'));\n#60="); }},
        {"comments", [](const std::string &t) { return with_all(with_all(t, "=", "/*;'*/ =/*'*/\n"), "(", "/*(*/("); }},
        {"quotes", [](const std::string &t) { return with_all(t, "'',", "'it''s; /* ''',"); }},
    };
    for (const auto &[name, edit] : ways) {
        both_ways(std::string(name) + ", assemblies", [&](int n) { return edit(assemblies(n)); });
        both_ways(std::string(name) + ", mapped items", [&](int n) { return edit(maps(n)); });
        both_ways(std::string(name) + ", both", [&](int n) { return edit(related(n, false, false, 0)); }, 15);
    }
}

static void not_places() {
    // Text that looks like such records: in a description, and in a comment.
    std::string records;
    for (int k = 1; k <= 30; ++k)
        for (int twice = 0; twice < 2; ++twice)
            records += "#" + std::to_string(1000 + 2 * k + twice) +
                       "=NEXT_ASSEMBLY_USAGE_OCCURRENCE(''u'','''','''',#" + std::to_string(k) + ",#" +
                       std::to_string(k + 1) + ",$);\n";
    File quoted;
    quoted.add("PRODUCT('p','" + records + "','',())");
    quoted.product(quoted.solid());
    check(step::too_many_places(quoted.text()).empty(), "records in quoted text place nothing");
    File comment;
    comment.data += "/* " + with_all(records, "''", "'") + " */\n";
    comment.product(comment.solid());
    check(step::too_many_places(comment.text()).empty(), "nor do records in a comment");

    // Most products have their solid in a shape of its own: 399 assemblies are as deep as they may be all the same.
    File deep;
    const int axes = deep.shape("#8000098");
    deep.relation(axes, deep.solid());
    int part = deep.product(axes);
    for (int k = 0; k < 399; ++k) {
        const int whole = deep.product(deep.shape(""));
        deep.add("NEXT_ASSEMBLY_USAGE_OCCURRENCE('u','',''," + File::ref(whole) + "," + File::ref(part) + ",$)");
        part = whole;
    }
    check(step::too_many_places(deep.text()).empty(), "a solid beside the axes of its product adds no level");
    // Relations that no record gives to a use, beside assemblies that have the same parts.
    File beside;
    int shape = beside.solid();
    part = beside.product(shape);
    for (int k = 0; k < 12; ++k) {
        const int its = beside.shape(""), whole = beside.product(its);
        for (int twice = 0; twice < 2; ++twice) {
            beside.add("NEXT_ASSEMBLY_USAGE_OCCURRENCE('u','',''," + File::ref(whole) + "," + File::ref(part) + ",$)");
            beside.relation(shape, its);
        }
        part = whole;
        shape = its;
    }
    check(step::too_many_places(beside.text()).empty(), "relations between the shapes of products place nothing");
}

static void circles() {
    for (const int from : {0, 29}) { // the part, or the whole
        File f;
        const int shape = f.solid();
        std::vector<int> all{f.product(shape)};
        for (int k = 0; k < 30; ++k)
            all.push_back(f.assemblies(1, all.back(), shape));
        const std::string id = File::ref(all[size_t(from)]);
        f.add("NEXT_ASSEMBLY_USAGE_OCCURRENCE('u','',''," + id + "," + id + ",$)");
        check(!step::too_many_places(f.text()).empty(), "assemblies of which one is in itself are refused");
    }
    File alone;
    const std::string id = File::ref(alone.product(alone.solid()));
    alone.add("NEXT_ASSEMBLY_USAGE_OCCURRENCE('u','',''," + id + "," + id + ",$)");
    check(step::too_many_places(alone.text()).empty(), "one that is in itself alone is not too much");
}

static void cut_off() {
    bool ended = true;
    const std::string text = with_all(related(2, false, false, 0), "'',", "'a''b',/*c*/");
    for (size_t size = 0; size <= text.size(); ++size) { // each in a block of its own, for the address sanitizer
        const std::vector<char> part(text.begin(), text.begin() + long(size));
        ended = ended && step::too_many_places({part.data(), part.size()}).empty();
    }
    check(ended, "a file that is cut off anywhere is gone through");
}

int main() {
    comparisons();
    corners();
    lists();
    ways_to_place();
    not_places();
    circles();
    cut_off();
    std::printf("%s\n", failures ? "FAILED" : "passed");
    return failures != 0;
}
