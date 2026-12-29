// What the STEP and IFC readers' per-solid caches cost to clear, counted in buckets and not in time: clearing one
// visits every bucket it has, so after a solid they may have as many as that solid needs, however large the model
// is and however large another solid was. Built by tests/ngeom/run.sh under the address sanitizer.
#include <cstdio>
#include <string>
#include <vector>

#include "../../src/cad/ifc_reader.h"
#include "step_reader.h"

static int g_fail = 0;
#define CHECK(cond, msg)                                                                                               \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            std::printf("FAIL: %s  (%s:%d)\n", msg, __FILE__, __LINE__);                                               \
            ++g_fail;                                                                                                  \
        }                                                                                                              \
    } while (0)

struct File {
    bool step;
    std::string data;
    long last = 0;

    std::string add(const std::string &statement) {
        data += "#" + std::to_string(++last) + "=" + statement + ";\n";
        return "#" + std::to_string(last);
    }
    std::string add(const std::string &step_statement, const std::string &ifc_statement) {
        return add(step ? step_statement : ifc_statement);
    }
    std::string text() const {
        return std::string("ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('") + (step ? "AP242" : "IFC4") +
               "'));\nENDSEC;\nDATA;\n" + data + "ENDSEC;\nEND-ISO-10303-21;\n";
    }
    // A shell of `faces` triangles, each with points and a plane of its own.
    std::string shell(int faces) {
        std::string list;
        for (int k = 0; k < faces; ++k) {
            std::string corners;
            for (const char *xy : {"0.,0.", "1.,0.", "0.,1."}) {
                const std::string p = "(" + std::string(xy) + "," + std::to_string(k) + ".)";
                corners +=
                    (corners.empty() ? "" : ",") + add("CARTESIAN_POINT(''," + p + ")", "IFCCARTESIANPOINT(" + p + ")");
            }
            const std::string loop = add("POLY_LOOP('',(" + corners + "))", "IFCPOLYLOOP((" + corners + "))");
            const std::string bound =
                add("FACE_OUTER_BOUND(''," + loop + ",.T.)", "IFCFACEOUTERBOUND(" + loop + ",.T.)");
            const std::string o = "(0.,0.," + std::to_string(k) + ".)";
            const std::string at = add("CARTESIAN_POINT(''," + o + ")", "IFCCARTESIANPOINT(" + o + ")");
            const std::string axes =
                add("AXIS2_PLACEMENT_3D(''," + at + ",$,$)", "IFCAXIS2PLACEMENT3D(" + at + ",$,$)");
            const std::string plane = add("PLANE(''," + axes + ")", "IFCPLANE(" + axes + ")");
            list += (k ? "," : "") + add("ADVANCED_FACE('',(" + bound + ")," + plane + ",.T.)",
                                         "IFCADVANCEDFACE((" + bound + ")," + plane + ",.T.)");
        }
        return add("CLOSED_SHELL('',(" + list + "))", "IFCCLOSEDSHELL((" + list + "))");
    }
    // A solid with a colour of its own: what the reader looks through before the first solid.
    void solid(int faces) {
        const std::string shell_id = shell(faces);
        const std::string body = add("MANIFOLD_SOLID_BREP('S'," + shell_id + ")", "IFCADVANCEDBREP(" + shell_id + ")");
        if (step) {
            const std::string colour = add("COLOUR_RGB('',0.2,0.4,0.6)");
            const std::string fill =
                add("FILL_AREA_STYLE('',(" + add("FILL_AREA_STYLE_COLOUR(''," + colour + ")") + "))");
            const std::string side =
                add("SURFACE_SIDE_STYLE('',(" + add("SURFACE_STYLE_FILL_AREA(" + fill + ")") + "))");
            const std::string style =
                add("PRESENTATION_STYLE_ASSIGNMENT((" + add("SURFACE_STYLE_USAGE(.BOTH.," + side + ")") + "))");
            add("STYLED_ITEM('',(" + style + ")," + body + ")");
        } else {
            const std::string shading = add("IFCSURFACESTYLESHADING(" + add("IFCCOLOURRGB($,0.2,0.4,0.6)") + ",0.)");
            add("IFCSTYLEDITEM(" + body + ",(" + add("IFCSURFACESTYLE($,.BOTH.,(" + shading + "))") + "),$)");
            const std::string rep = add("IFCSHAPEREPRESENTATION($,'Body','AdvancedBrep',(" + body + "))");
            add("IFCBUILDINGELEMENTPROXY('g',$,'P',$,$,$," + add("IFCPRODUCTDEFINITIONSHAPE($,$,(" + rep + "))") +
                ",$,$)");
        }
    }
};

struct Run {
    std::vector<size_t> faces, buckets; // of each solid, and after its caches were cleared
};

static Run read(const std::vector<int> &solids, bool step) {
    File file{step, {}};
    for (const int faces : solids)
        file.solid(faces);
    const std::string text = file.text();
    const adacpp::step::StreamIndex idx{std::string_view(text)};
    Run run;
    const auto note = [&](const adacpp::ngeom::NgeomRoot &root, size_t buckets) {
        CHECK(root.has_color, "the solid has its colour");
        run.faces.push_back(root.faces.size());
        run.buckets.push_back(buckets);
    };
    if (step) {
        adacpp::step::Resolver r(idx);
        r.build_metadata(idx.lists);
        for (const long id : idx.lists.roots) {
            const auto root = r.resolve_root(id);
            r.clear_geom_cache();
            note(root, r.geom_cache_buckets());
        }
    } else {
        adacpp::ifc_read::IfcResolver r(idx);
        for (const long id : r.proxy_roots()) {
            const auto root = r.resolve_product_partial(id);
            r.clear_cache();
            note(root, r.cache_buckets());
        }
    }
    CHECK(run.faces == std::vector<size_t>(solids.begin(), solids.end()), "every face of every solid is read");
    return run;
}

// The first solids still hold what the metadata needed; from the third one on nothing of it may be left.
constexpr size_t SETTLED = 2;

static void test_model_size(bool step) {
    const Run small = read(std::vector<int>(10, 4), step), large = read(std::vector<int>(3000, 4), step);
    std::printf("%s: %zu buckets to clear in a model of 10 solids, %zu in one of 3000\n", step ? "STEP" : "IFC",
                small.buckets.back(), large.buckets.back());
    for (size_t i = SETTLED; i < large.buckets.size(); ++i)
        if (large.buckets[i] > 2048) {
            CHECK(false, "a small solid's caches stay small in a large model");
            break;
        }
}

static void test_large_solid(bool step) {
    std::vector<int> solids(40, 4);
    solids[10] = 5000;
    const Run run = read(solids, step);
    std::printf("%s: %zu buckets after a solid of 5000 faces, %zu two solids later\n", step ? "STEP" : "IFC",
                run.buckets[10], run.buckets[12]);
    for (size_t i = 10 + SETTLED; i < run.buckets.size(); ++i)
        if (run.buckets[i] > 2048) {
            CHECK(false, "a large solid leaves no large caches to the later ones");
            break;
        }
}

int main() {
    for (const bool step : {true, false}) {
        test_model_size(step);
        test_large_solid(step);
    }
    if (g_fail == 0)
        std::printf("reader caches: ALL PASS\n");
    return g_fail == 0 ? 0 : 1;
}
