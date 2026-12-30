// Cuts whose operands have so many faces that the reader drops the records it has parsed while it reads them
// (Resolver::enable_parse_cache_bounding): the solids are the same as without that bound, and nothing is taken from
// a record that is gone. Built by tests/step/run.sh under the address sanitizer, which stops at the first such read.
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

#include "ngeom_encode.h"
#include "step_reader.h"

static int g_fail = 0;
#define CHECK(cond, msg)                                                                                               \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            std::printf("FAIL: %s: %s  (%s:%d)\n", name, msg, __FILE__, __LINE__);                                     \
            ++g_fail;                                                                                                  \
        }                                                                                                              \
    } while (0)

constexpr int MANY = 1100; // more than the 1024 faces after which the records are dropped

struct File {
    std::string data;
    int last = 0;

    std::string add(const std::string &statement) {
        data += "#" + std::to_string(++last) + "=" + statement + ";\n";
        return "#" + std::to_string(last);
    }
    // A shell that lists one triangle `faces` times.
    std::string shell(int faces) {
        const std::string a = add("CARTESIAN_POINT('',(0.,0.,0.))"), b = add("CARTESIAN_POINT('',(1.,0.,0.))"),
                          c = add("CARTESIAN_POINT('',(0.,1.,0.))");
        const std::string loop = add("POLY_LOOP('',(" + a + "," + b + "," + c + "))");
        const std::string plane = add("PLANE(''," + add("AXIS2_PLACEMENT_3D(''," + a + ",$,$)") + ")");
        const std::string face =
            add("ADVANCED_FACE('',(" + add("FACE_OUTER_BOUND(''," + loop + ",.T.)") + ")," + plane + ",.T.)");
        std::string list = face;
        for (int k = 1; k < faces; ++k)
            list += "," + face;
        return add("CLOSED_SHELL('',(" + list + "))");
    }
    std::string brep(int faces) {
        return add("MANIFOLD_SOLID_BREP(''," + shell(faces) + ")");
    }
    // Two cavities, each of them a shell behind an ORIENTED_CLOSED_SHELL.
    std::string brep_with_voids(int faces) {
        const std::string outer = shell(faces);
        const std::string one = add("ORIENTED_CLOSED_SHELL('',*," + shell(faces) + ",.T.)");
        const std::string two = add("ORIENTED_CLOSED_SHELL('',*," + shell(faces) + ",.T.)");
        return add("BREP_WITH_VOIDS(''," + outer + ",(" + one + "," + two + "))");
    }
    std::string sphere(const std::string &radius) {
        return add("SPHERE(''," + radius + "," + add("CARTESIAN_POINT('',(0.,0.,0.))") + ")");
    }
    std::string boolean(const std::string &op, const std::string &a, const std::string &b) {
        return add("BOOLEAN_RESULT('',." + op + ".," + a + "," + b + ")");
    }
    std::string text(const std::string &item) {
        const std::string unit = add("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT($,.METRE.))");
        const std::string context = add("(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNIT_ASSIGNED_CONTEXT((" + unit +
                                        "))REPRESENTATION_CONTEXT('',''))");
        add("SHAPE_REPRESENTATION('',(" + item + ")," + context + ")");
        return "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('AP242'));\nENDSEC;\nDATA;\n" + data +
               "ENDSEC;\nEND-ISO-10303-21;\n";
    }
};

static std::vector<uint8_t> read(const std::string &text, bool bounded) {
    const adacpp::step::StreamIndex idx{std::string_view(text)};
    adacpp::step::Resolver r(idx);
    r.build_metadata(idx.lists);
    if (bounded)
        r.enable_parse_cache_bounding();
    adacpp::ngeom::NgeomDoc doc;
    for (const long id : idx.lists.roots) {
        doc.roots.push_back(r.resolve_root(id));
        r.clear_geom_cache();
    }
    return adacpp::ngeom::encode(doc);
}

// What a solid consists of: "(a-b)", a number of faces, or a sphere's radius after an "o".
static std::string outline(const adacpp::ngeom::SolidItemN &it) {
    if (it.boolean)
        return "(" + outline(it.boolean->a) + "-+&"[it.boolean->op] + outline(it.boolean->b) + ")";
    if (it.sphere)
        return "o" + std::to_string((int) it.sphere->radius);
    return std::to_string(it.faces.size());
}

static void check(const char *name, const std::string &text, const std::string &want) {
    const std::vector<uint8_t> free = read(text, false), bounded = read(text, true);
    CHECK(free == bounded, "the same records with and without the bound");
    const adacpp::step::StreamIndex idx{std::string_view(text)};
    adacpp::step::Resolver r(idx);
    r.build_metadata(idx.lists);
    r.enable_parse_cache_bounding();
    CHECK(idx.lists.roots.size() == 1, "one solid");
    adacpp::ngeom::SolidItemN it;
    const adacpp::ngeom::NgeomRoot root = r.resolve_root(idx.lists.roots.at(0));
    it.boolean = root.boolean;
    it.faces = root.faces;
    const std::string got = outline(it);
    std::printf("%s: %s\n", name, got.c_str());
    CHECK(got == want, want.c_str());
}

int main() {
    const std::string n = std::to_string(MANY), n3 = std::to_string(3 * MANY);
    {
        File f;
        const std::string a = f.brep(MANY), b = f.sphere("2.");
        check("cut", f.text(f.boolean("DIFFERENCE", a, b)), "(" + n + "-o2)");
    }
    { // the large body innermost, and each level with an operator and a second operand of its own
        File f;
        const std::string inner = f.boolean("DIFFERENCE", f.brep(MANY), f.sphere("2."));
        const std::string middle = f.boolean("UNION", inner, f.sphere("3."));
        check("nested", f.text(f.boolean("INTERSECTION", middle, f.sphere("4."))), "(((" + n + "-o2)+o3)&o4)");
    }
    { // large bodies on both sides, at two levels
        File f;
        const std::string first = f.boolean("DIFFERENCE", f.brep(MANY), f.brep(MANY));
        const std::string second = f.boolean("UNION", f.brep(MANY), f.sphere("3."));
        check("both", f.text(f.boolean("DIFFERENCE", first, second)), "((" + n + "-" + n + ")-(" + n + "+o3))");
    }
    { // behind a CSG_SOLID, a body of three large shells
        File f;
        const std::string cut = f.boolean("DIFFERENCE", f.brep_with_voids(MANY), f.sphere("2."));
        check("cavities", f.text(f.add("CSG_SOLID(''," + cut + ")")), "(" + n3 + "-o2)");
    }
    { // the same body without a cut
        File f;
        check("no cut", f.text(f.brep_with_voids(MANY)), n3);
    }
    if (g_fail == 0)
        std::printf("large cuts: ALL PASS\n");
    return g_fail == 0 ? 0 : 1;
}
