// B-splines as STEP and IFC files hold them, through both readers and the tessellator: valid ones keep
// their shape, and one whose numbers don't fit together is refused before anything is indexed by them.
// Built by tests/ngeom/run.sh under the address and undefined-behaviour sanitizers. With a case's name
// as its argument it runs that case alone; --list prints the names.
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "../../src/cad/ifc_reader.h"
#include "ngeom_bspline.h"
#include "ngeom_tessellate.h"
#include "step_reader.h"

using namespace adacpp::ngeom;

static int g_fail = 0;
static std::string g_case;
#define CHECK(cond, msg)                                                                                               \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            std::printf("FAIL: %s: %s  (%s:%d)\n", g_case.c_str(), msg, __FILE__, __LINE__);                           \
            ++g_fail;                                                                                                  \
        }                                                                                                              \
    } while (0)

enum class Format { Step, Ifc };

// The statements of one file: numbered as they are added, in the names and arguments of its format.
struct File {
    Format format;
    std::string data;
    long last = 0;

    bool step() const {
        return format == Format::Step;
    }
    std::string add(const std::string &statement) {
        data += "#" + std::to_string(++last) + "=" + statement + ";\n";
        return "#" + std::to_string(last);
    }
    // A simple entity: STEP's have a name before the other arguments.
    std::string add(const std::string &step_type, const std::string &ifc_type, const std::string &args) {
        return add(step() ? step_type + "(''," + args + ")" : ifc_type + "(" + args + ")");
    }
    std::string point(const Vec3 &p) {
        char s[128];
        std::snprintf(s, sizeof s, "(%.17f,%.17f,%.17f)", p.x, p.y, p.z);
        return add("CARTESIAN_POINT", "IFCCARTESIANPOINT", s);
    }
    std::string text() const {
        return std::string("ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('") + (step() ? "AP242" : "IFC4") +
               "'));\nENDSEC;\nDATA;\n" + data + "ENDSEC;\nEND-ISO-10303-21;\n";
    }
};

static std::string list(const std::vector<std::string> &v) {
    std::string s = "(";
    for (size_t i = 0; i < v.size(); ++i)
        s += (i ? "," : "") + v[i];
    return s + ")";
}

// The arguments of a B-spline surface as the file has them, so that a case can damage any of them.
struct SurfaceArgs {
    std::string u_degree, v_degree;
    std::vector<std::vector<Vec3>> grid;
    std::string u_mults, v_mults, u_knots, v_knots;
    std::string weights; // empty: not rational
    std::string u_closed = ".F.", v_closed = ".F.";
};

static std::string write_surface(File &f, const SurfaceArgs &s) {
    std::vector<std::string> rows;
    for (const auto &row : s.grid) {
        std::vector<std::string> points;
        for (const Vec3 &p : row)
            points.push_back(f.point(p));
        rows.push_back(list(points));
    }
    const std::string base =
        s.u_degree + "," + s.v_degree + "," + list(rows) + ",.UNSPECIFIED.," + s.u_closed + "," + s.v_closed + ",.F.";
    const std::string knots = s.u_mults + "," + s.v_mults + "," + s.u_knots + "," + s.v_knots + ",.UNSPECIFIED.";
    if (s.weights.empty())
        return f.add("B_SPLINE_SURFACE_WITH_KNOTS", "IFCBSPLINESURFACEWITHKNOTS", base + "," + knots);
    if (!f.step())
        return f.add("IFCRATIONALBSPLINESURFACEWITHKNOTS(" + base + "," + knots + "," + s.weights + ")");
    return f.add("(BOUNDED_SURFACE()B_SPLINE_SURFACE(" + base + ")B_SPLINE_SURFACE_WITH_KNOTS(" + knots +
                 ")GEOMETRIC_REPRESENTATION_ITEM()RATIONAL_B_SPLINE_SURFACE(" + s.weights +
                 ")REPRESENTATION_ITEM('')SURFACE())");
}

// An edge from a to b, on the line between them unless a curve is given.
static std::string write_edge(File &f, const Vec3 &a, const Vec3 &b, std::string curve = {}) {
    const std::string pa = f.point(a), pb = f.point(b);
    if (curve.empty()) {
        char s[128];
        const Vec3 d = (b - a).normalized();
        std::snprintf(s, sizeof s, "(%.17f,%.17f,%.17f)", d.x, d.y, d.z);
        const std::string dir = f.add("DIRECTION", "IFCDIRECTION", s);
        curve = f.add("LINE", "IFCLINE", pa + "," + f.add("VECTOR", "IFCVECTOR", dir + ",1."));
    }
    const std::string va = f.add("VERTEX_POINT", "IFCVERTEXPOINT", pa),
                      vb = f.add("VERTEX_POINT", "IFCVERTEXPOINT", pb);
    const std::string edge = f.add("EDGE_CURVE", "IFCEDGECURVE", va + "," + vb + "," + curve + ",.T.");
    return f.add("ORIENTED_EDGE", "IFCORIENTEDEDGE", "*,*," + edge + ",.T.");
}

// A solid of the one face, and in IFC the product that has it as its body.
static void write_solid(File &f, const std::string &surface, const std::vector<std::string> &edges) {
    const std::string loop = f.add("EDGE_LOOP", "IFCEDGELOOP", list(edges));
    const std::string bound = f.add("FACE_OUTER_BOUND", "IFCFACEOUTERBOUND", loop + ",.T.");
    const std::string face = f.add("ADVANCED_FACE", "IFCADVANCEDFACE", "(" + bound + ")," + surface + ",.T.");
    const std::string shell = f.add("CLOSED_SHELL", "IFCCLOSEDSHELL", "(" + face + ")");
    const std::string solid = f.add("MANIFOLD_SOLID_BREP", "IFCADVANCEDBREP", shell);
    if (f.step())
        return;
    const std::string rep = f.add("IFCSHAPEREPRESENTATION($,'Body','AdvancedBrep',(" + solid + "))");
    const std::string shape = f.add("IFCPRODUCTDEFINITIONSHAPE($,$,(" + rep + "))");
    f.add("IFCMEMBER('0member00000000000000',$,'member',$,$,$," + shape + ",$,$)");
}

// What a reader made of the one solid of a file, and its triangles.
struct Read {
    NgeomRoot root;
    size_t lost = 0; // faces the reader left out, or that have no triangles
    double area = 0;
    Vec3 vector_area{0, 0, 0};
    TessMesh mesh;
    std::map<std::string, long> straight; // edges, by why they are

    const FaceSurfaceN *face() const {
        return root.faces.empty() ? nullptr : root.faces[0].get();
    }
    const BSplineSurface *surface() const {
        return face() ? dynamic_cast<const BSplineSurface *>(face()->surface.get()) : nullptr;
    }
};

static Read read(const File &f) {
    const std::string text = f.text();
    adacpp::step::StreamIndex idx{std::string_view(text)};
    Read r;
    if (f.step()) {
        adacpp::step::Resolver resolver(idx);
        resolver.build_metadata(idx.lists);
        for (const long id : idx.lists.roots)
            r.root = resolver.resolve_root(id);
        r.straight = resolver.straight_edges().counts();
    } else {
        adacpp::ifc_read::IfcResolver resolver(idx);
        for (long id : resolver.proxy_roots())
            r.root = resolver.resolve_product_partial(id);
        r.straight = resolver.straight_edges().counts();
        r.lost = resolver.loss().empty() ? 0 : 1;
    }
    reset_tess_face_stats();
    NgeomDoc doc;
    doc.roots.push_back(r.root);
    r.mesh = tessellate_doc(doc, TessParams{});
    const TessMesh &m = r.mesh;
    r.lost += tess_dropped_faces();
    for (size_t i = 0; i + 2 < m.indices.size(); i += 3) {
        Vec3 p[3];
        for (int k = 0; k < 3; ++k) {
            const float *q = &m.positions[3 * (size_t) m.indices[i + k]];
            p[k] = {q[0], q[1], q[2]};
        }
        const Vec3 a = (p[1] - p[0]).cross(p[2] - p[0]) * 0.5;
        r.area += a.norm();
        r.vector_area = r.vector_area + a;
    }
    return r;
}

// A quarter of a cylinder of radius 1 and height 2: quadratic in u with the weights of a circle.
static SurfaceArgs quarter_cylinder() {
    SurfaceArgs s;
    s.u_degree = "2";
    s.v_degree = "1";
    s.grid = {{{1, 0, 0}, {1, 0, 2}}, {{1, 1, 0}, {1, 1, 2}}, {{0, 1, 0}, {0, 1, 2}}};
    s.u_mults = "(3,3)";
    s.v_mults = "(2,2)";
    s.u_knots = s.v_knots = "(0.,1.)";
    s.weights = "((1.,1.),(0.70710678118654752,0.70710678118654752),(1.,1.))";
    return s;
}

static void test_rational_surface(Format format) {
    File f{format, {}};
    const std::string surface = write_surface(f, quarter_cylinder());
    write_solid(f, surface,
                {write_edge(f, {1, 0, 0}, {0, 1, 0}), write_edge(f, {0, 1, 0}, {0, 1, 2}),
                 write_edge(f, {0, 1, 2}, {1, 0, 2}), write_edge(f, {1, 0, 2}, {1, 0, 0})});
    const Read r = read(f);
    CHECK(r.surface() != nullptr, "the face has its B-spline surface");
    if (!r.surface())
        return;
    double off = 0;
    for (int i = 0; i <= 8; ++i) {
        const Vec3 p = r.surface()->point(i / 8.0, 0.5);
        off = std::max(off, std::abs(std::hypot(p.x, p.y) - 1.0));
    }
    CHECK(off < 1e-12, "the points of a rational quarter cylinder are on its radius");
}

// A bicubic patch over the unit square, raised to 0.15 in the middle and straight along its four sides.
static SurfaceArgs patch() {
    SurfaceArgs s;
    s.u_degree = s.v_degree = "3";
    for (int iu = 0; iu < 4; ++iu) {
        s.grid.emplace_back();
        for (int iv = 0; iv < 4; ++iv)
            s.grid.back().push_back({iu / 3.0, iv / 3.0, (iu % 3) && (iv % 3) ? 0.4 : 0.0});
    }
    s.u_mults = s.v_mults = "(4,4)";
    s.u_knots = s.v_knots = "(0.,1.)";
    return s;
}
static const char *const kOnes = "((1.,1.,1.,1.),(1.,1.,1.,1.),(1.,1.,1.,1.),(1.,1.,1.,1.))";

static Read read_patch(Format format, const SurfaceArgs &args) {
    File f{format, {}};
    const std::string surface = write_surface(f, args);
    write_solid(f, surface,
                {write_edge(f, {0, 0, 0}, {1, 0, 0}), write_edge(f, {1, 0, 0}, {1, 1, 0}),
                 write_edge(f, {1, 1, 0}, {0, 1, 0}), write_edge(f, {0, 1, 0}, {0, 0, 0})});
    return read(f);
}
static void kept_patch(Format format, const SurfaceArgs &args) {
    const Read r = read_patch(format, args);
    CHECK(r.lost == 0 && r.surface() != nullptr, "the face has its B-spline surface");
    if (!r.surface())
        return;
    double off = 0;
    for (int i = 0; i <= 8; ++i)
        for (int j = 0; j <= 8; ++j) {
            const double u = i / 8.0, v = j / 8.0;
            off = std::max(off, (r.surface()->point(u, v) - Vec3{u, v, 3.6 * u * (1 - u) * v * (1 - v)}).norm());
        }
    CHECK(off < 1e-12, "the points of the patch");
    CHECK(r.area > 1.1 && (r.vector_area - Vec3{0, 0, 1}).norm() < 1e-6, "its triangles cover the square once");
}
static void lost_patch(Format format, const SurfaceArgs &args) {
    const Read r = read_patch(format, args);
    CHECK(r.lost == 1, "the face is counted as lost");
    CHECK(r.surface() == nullptr && r.area == 0, "nothing stands in for its surface");
}

// The largest distance between the corners of two meshes; infinite when their triangles differ.
static double mesh_distance(const TessMesh &a, const TessMesh &b) {
    if (a.indices.empty() || a.indices != b.indices || a.positions.size() != b.positions.size())
        return INFINITY;
    double d = 0;
    for (size_t i = 0; i < a.positions.size(); ++i)
        d = std::max(d, std::abs((double) a.positions[i] - b.positions[i]));
    return d;
}

// A surface that departs from the format has the shape of the one without the fault: the same mesh, or for
// knots that aren't quite the same (`tolerance` above 0) the same points.
static void same_patch(Format format, const SurfaceArgs &args, const SurfaceArgs &whole, double tolerance) {
    const Read r = read_patch(format, args), w = read_patch(format, whole);
    CHECK(r.lost == 0 && w.lost == 0 && r.surface() && w.surface(), "the face has its B-spline surface");
    if (!r.surface() || !w.surface())
        return;
    double off = 0;
    for (int i = 0; i <= 64; ++i)
        for (int j = 0; j <= 64; ++j)
            off =
                std::max(off, (r.surface()->point(i / 64.0, j / 64.0) - w.surface()->point(i / 64.0, j / 64.0)).norm());
    CHECK(off <= tolerance, "the points of the surface without the fault");
    if (tolerance == 0)
        CHECK(mesh_distance(r.mesh, w.mesh) == 0, "the mesh of the surface without the fault");
    CHECK(std::abs(r.area - w.area) < 1e-3 && (r.vector_area - w.vector_area).norm() < 1e-6,
          "the area of the surface without the fault");
}

// The arguments of a B-spline curve as the file has them.
struct CurveArgs {
    std::string degree;
    std::vector<Vec3> points;
    std::string mults, knots;
    std::string weights; // empty: not rational
};

static std::string write_curve(File &f, const CurveArgs &c) {
    std::vector<std::string> points;
    for (const Vec3 &p : c.points)
        points.push_back(f.point(p));
    const std::string base = c.degree + "," + list(points) + ",.UNSPECIFIED.,.F.,.F.";
    const std::string knots = c.mults + "," + c.knots + ",.UNSPECIFIED.";
    if (c.weights.empty())
        return f.add("B_SPLINE_CURVE_WITH_KNOTS", "IFCBSPLINECURVEWITHKNOTS", base + "," + knots);
    if (!f.step())
        return f.add("IFCRATIONALBSPLINECURVEWITHKNOTS(" + base + "," + knots + "," + c.weights + ")");
    return f.add("(BOUNDED_CURVE()B_SPLINE_CURVE(" + base + ")B_SPLINE_CURVE_WITH_KNOTS(" + knots +
                 ")CURVE()GEOMETRIC_REPRESENTATION_ITEM()RATIONAL_B_SPLINE_CURVE(" + c.weights +
                 ")REPRESENTATION_ITEM(''))");
}
static std::string write_plane(File &f) {
    const std::string origin = f.point({0, 0, 0});
    const std::string z = f.add("DIRECTION", "IFCDIRECTION", "(0.,0.,1.)");
    const std::string x = f.add("DIRECTION", "IFCDIRECTION", "(1.,0.,0.)");
    return f.add("PLANE", "IFCPLANE", f.add("AXIS2_PLACEMENT_3D", "IFCAXIS2PLACEMENT3D", origin + "," + z + "," + x));
}

// A unit square in a plane whose side along y = 0 is a cubic that bulges out to y = -0.6.
static CurveArgs bulge() {
    return {"3", {{0, 0, 0}, {0, -0.8, 0}, {1, -0.8, 0}, {1, 0, 0}}, "(4,4)", "(0.,1.)", {}};
}
static Read read_bulge(Format format, const CurveArgs &args) {
    File f{format, {}};
    const std::string plane = write_plane(f), curve = write_curve(f, args);
    write_solid(f, plane,
                {write_edge(f, {0, 0, 0}, {1, 0, 0}, curve), write_edge(f, {1, 0, 0}, {1, 1, 0}),
                 write_edge(f, {1, 1, 0}, {0, 1, 0}), write_edge(f, {0, 1, 0}, {0, 0, 0})});
    return read(f);
}
static const Curve *edge_curve(const Read &r) {
    const FaceSurfaceN *face = r.face();
    if (!face || face->bounds.empty() || !face->bounds[0].loop || face->bounds[0].loop->edges.empty())
        return nullptr;
    return face->bounds[0].loop->edges[0].geometry.get();
}
static void kept_curve(Format format, const CurveArgs &args, double area) {
    const Read r = read_bulge(format, args);
    CHECK(r.lost == 0 && dynamic_cast<const BSplineCurve *>(edge_curve(r)) != nullptr, "the edge has its B-spline");
    CHECK(r.straight.empty(), "no edge is counted as straight");
    CHECK(std::abs(r.area - area) < 0.01, "the area inside the curve");
}
// As same_patch.
static void same_curve(Format format, const CurveArgs &args, const CurveArgs &whole, double tolerance) {
    const Read r = read_bulge(format, args), w = read_bulge(format, whole);
    const Curve *rc = edge_curve(r), *wc = edge_curve(w);
    CHECK(r.lost == 0 && w.lost == 0 && rc && wc, "the edge has its B-spline");
    if (!rc || !wc)
        return;
    double off = 0;
    for (int i = 0; i <= 64; ++i)
        off = std::max(off, (rc->point(i / 64.0) - wc->point(i / 64.0)).norm());
    CHECK(off <= tolerance, "the points of the curve without the fault");
    CHECK(mesh_distance(r.mesh, w.mesh) <= tolerance, "the mesh of the curve without the fault");
}
// An edge whose curve can't be read runs straight, whatever the curve is.
static void lost_curve(Format format, const CurveArgs &args) {
    const Read r = read_bulge(format, args);
    CHECK(r.face() != nullptr && edge_curve(r) == nullptr, "the edge has no curve");
    CHECK(std::abs(r.area - 1.0) < 1e-6, "the area inside the straight edge");
    CHECK(r.straight == (std::map<std::string, long>{{"curve:damaged", 1}}), "which is counted");
}

// The unit square again, on the surface that sweeps a B-spline of the given arguments along y.
static void lost_swept_surface(Format format, const CurveArgs &args) {
    File f{format, {}};
    std::string curve = write_curve(f, args);
    const std::string y = f.add("DIRECTION", "IFCDIRECTION", "(0.,1.,0.)");
    std::string surface;
    if (f.step()) {
        // through the wrapper a curve on two surfaces has
        curve = f.add("SURFACE_CURVE(''," + curve + ",(),.CURVE_3D.)");
        surface = f.add("SURFACE_OF_LINEAR_EXTRUSION(''," + curve + "," + f.add("VECTOR(''," + y + ",1.)") + ")");
    } else {
        const std::string profile = f.add("IFCARBITRARYOPENPROFILEDEF(.CURVE.,$," + curve + ")");
        surface = f.add("IFCSURFACEOFLINEAREXTRUSION(" + profile + ",$," + y + ",1.)");
    }
    write_solid(f, surface,
                {write_edge(f, {0, 0, 0}, {1, 0, 0}), write_edge(f, {1, 0, 0}, {1, 1, 0}),
                 write_edge(f, {1, 1, 0}, {0, 1, 0}), write_edge(f, {0, 1, 0}, {0, 0, 0})});
    const Read r = read(f);
    CHECK(r.lost == 1 && r.area == 0, "the face is counted as lost");
}

struct Case {
    std::string name;
    std::function<void(Format)> run;
    bool step_only = false; // of something IFC doesn't have
};

template <class Args, class Change>
static Case changed(const std::string &name, void (*check)(Format, const Args &), Args args, Change change) {
    change(args);
    return {name, [=](Format format) { check(format, args); }, false};
}

static std::string repeated(const std::string &entry, size_t n) {
    return list(std::vector<std::string>(n, entry));
}

// Six control points a direction, with a double knot in the middle; x and y are the parameters.
static const double kSplit[6] = {0, 1 / 6.0, 1 / 3.0, 2 / 3.0, 5 / 6.0, 1};
static SurfaceArgs split_patch(const std::string &knots) {
    SurfaceArgs s = patch();
    s.grid.assign(6, {});
    for (int iu = 0; iu < 6; ++iu)
        for (int iv = 0; iv < 6; ++iv)
            s.grid[iu].push_back({kSplit[iu], kSplit[iv], (iu % 5) && (iv % 5) ? 0.1 * (1 + (iu + 2 * iv) % 3) : 0.0});
    s.u_knots = s.v_knots = knots;
    s.u_mults = s.v_mults = "(4,1,1,4)";
    return s;
}
static CurveArgs split_bulge(const std::string &knots) {
    CurveArgs c = bulge();
    c.points.clear();
    for (int i = 0; i < 6; ++i)
        c.points.push_back({kSplit[i], (i % 5) ? -0.2 * (1 + i % 3) : 0.0, 0});
    c.knots = knots;
    c.mults = "(4,1,1,4)";
    return c;
}
// More than rounding: 1.1e-9 of the domain.
static const std::vector<std::pair<std::string, std::string>> kDecreases = {
    {"a knot decreasing just above the limit", "(0.,0.5,0.4999999989,1.)"},
    {"a knot decreasing by a tenth", "(0.,0.5,0.4,1.)"},
};

static std::vector<Case> all_cases() {
    using S = SurfaceArgs;
    using C = CurveArgs;
    std::vector<Case> cases = {{"rational surface", test_rational_surface}};
    auto surface_lost = [&](const std::string &name, auto change) {
        cases.push_back(changed("surface, " + name, lost_patch, patch(), change));
    };
    auto surface_kept = [&](const std::string &name, auto change) {
        cases.push_back(changed("surface, " + name, kept_patch, patch(), change));
    };
    auto curve_lost = [&](const std::string &name, auto change) {
        cases.push_back(changed("curve, " + name, lost_curve, bulge(), change));
    };
    auto curve_kept = [&](const std::string &name, double area, auto change) {
        C args = bulge();
        change(args);
        cases.push_back({"curve, " + name, [=](Format format) { kept_curve(format, args, area); }});
    };

    // --- damaged ---
    surface_lost("no knots", [](S &s) { s.u_knots = s.u_mults = "()"; });
    surface_lost("no knots in v", [](S &s) { s.v_knots = s.v_mults = "()"; });
    surface_lost("knots unset", [](S &s) { s.u_knots = "$"; });
    surface_lost("degree 3000000", [](S &s) { s.u_degree = "3000000"; });
    surface_lost("degree 3000000 in v", [](S &s) { s.v_degree = "3000000"; });
    surface_lost("degree of the number of points", [](S &s) {
        s.u_degree = "4";
        s.u_mults = "(5,5)";
    });
    surface_lost("degree 0", [](S &s) { s.u_degree = "0"; });
    surface_lost("degree below 0", [](S &s) { s.v_degree = "-3"; });
    surface_lost("degree of 33 bits", [](S &s) { s.u_degree = "4294967299"; });
    surface_lost("multiplicity 2000000000", [](S &s) { s.u_mults = "(4,2000000000)"; });
    surface_lost("multiplicity of 64 bits", [](S &s) { s.u_mults = "(4,9223372036854775807)"; });
    surface_lost("multiplicity below 0", [](S &s) { s.v_mults = "(4,-4)"; });
    surface_lost("multiplicity 0 and too few knots", [](S &s) {
        s.u_mults = "(4,0,2)";
        s.u_knots = "(0.,0.5,1.)";
    });
    surface_lost("multiplicities too low", [](S &s) { s.u_mults = s.v_mults = "(1,1)"; });
    surface_lost("too few multiplicities", [](S &s) { s.u_mults = "(4)"; });
    surface_lost("two knots short", [](S &s) { s.u_mults = "(4,2)"; });
    surface_lost("decreasing knots", [](S &s) { s.u_knots = "(1.,0.)"; });
    for (const auto &[name, knots] : kDecreases) {
        surface_lost(name, [k = knots](S &s) { s = split_patch(k); });
        curve_lost(name, [k = knots](C &c) { c = split_bulge(k); });
    }
    surface_lost("a knot that isn't a number", [](S &s) { s.u_knots = "(0.,nan)"; });
    surface_lost("an infinite knot", [](S &s) { s.v_knots = "(0.,inf)"; });
    surface_lost("knots too far apart", [](S &s) { s.u_knots = "(-1.E300,1.E300)"; });
    surface_lost("closed, a knot of 1.E300", [](S &s) {
        s.v_knots = "(0.,1.E300)";
        s.v_closed = ".T.";
    });
    surface_lost("no control points", [](S &s) { s.grid.clear(); });
    surface_lost("empty rows", [](S &s) { s.grid.assign(4, {}); });
    surface_lost("a short row", [](S &s) { s.grid[2].pop_back(); });
    surface_lost("a short first row", [](S &s) { s.grid[0].pop_back(); });
    surface_lost("a long row", [](S &s) { s.grid[3].push_back({1, 2, 0}); });
    surface_lost("a missing row", [](S &s) { s.grid.pop_back(); });
    // 30000 x 30000 points, by the first row and the number of rows
    surface_lost("one long row before empty ones", [](S &s) {
        s.grid.assign(30000, {});
        s.grid[0].assign(30000, {0, 0, 0});
        s.u_mults = s.v_mults = "(4,29996,4)";
        s.u_knots = s.v_knots = "(0.,0.5,1.)";
    });
    surface_lost("no weights", [](S &s) { s.weights = "()"; });
    surface_lost("weights unset", [](S &s) { s.weights = "$"; });
    surface_lost("a missing row of weights", [](S &s) { s.weights = "((1.,1.,1.,1.),(1.,1.,1.,1.),(1.,1.,1.,1.))"; });
    surface_lost("a short row of weights",
                 [](S &s) { s.weights = "((1.,1.,1.,1.),(1.,1.,1.,1.),(1.,1.,1.,1.),(1.,1.,1.))"; });
    for (const char *w : {"0.", "-1.", "nan", "inf"})
        surface_lost(std::string("weight ") + w, [w](S &s) {
            s.weights = std::string("((1.,1.,1.,1.),(1.,") + w + ",1.,1.),(1.,1.,1.,1.),(1.,1.,1.,1.))";
        });

    curve_lost("no knots", [](C &c) { c.knots = c.mults = "()"; });
    curve_lost("knots unset", [](C &c) { c.knots = "$"; });
    curve_lost("degree 3000000", [](C &c) { c.degree = "3000000"; });
    curve_lost("degree 3000000 with as many knots", [](C &c) {
        c.degree = "3000000";
        c.mults = "(3000001,3000001)";
    });
    curve_lost("degree 0", [](C &c) { c.degree = "0"; });
    curve_lost("degree below 0", [](C &c) { c.degree = "-3"; });
    curve_lost("degree of 33 bits", [](C &c) { c.degree = "4294967299"; });
    curve_lost("degree above the knots", [](C &c) { c.degree = "9"; });
    curve_lost("multiplicity 2000000000", [](C &c) { c.mults = "(4,2000000000)"; });
    curve_lost("multiplicity of 64 bits", [](C &c) { c.mults = "(4,9223372036854775807)"; });
    curve_lost("multiplicity below 0", [](C &c) { c.mults = "(4,-4)"; });
    curve_lost("multiplicities too low", [](C &c) { c.mults = "(1,1)"; });
    curve_lost("too few multiplicities", [](C &c) { c.mults = "(4)"; });
    curve_lost("two knots short", [](C &c) { c.mults = "(4,2)"; });
    curve_lost("decreasing knots", [](C &c) { c.knots = "(1.,0.)"; });
    curve_lost("a knot that isn't a number", [](C &c) { c.knots = "(0.,nan)"; });
    curve_lost("no control points", [](C &c) { c.points.clear(); });
    curve_lost("no weights", [](C &c) { c.weights = "()"; });
    curve_lost("weights unset", [](C &c) { c.weights = "$"; });
    curve_lost("too few weights", [](C &c) { c.weights = "(1.)"; });
    curve_lost("weight 0", [](C &c) { c.weights = "(1.,0.,1.,1.)"; });
    // Each step is below the limit, and together they aren't.
    curve_lost("small decreases that add up", [](C &c) {
        c = split_bulge("(0.,0.5,0.4999999994,0.4999999988,1.)");
        c.points.insert(c.points.begin() + 3, {0.5, -0.4, 0});
        c.mults = "(4,1,1,1,4)";
    });
    curve_lost("a decrease before a surplus knot far away", [](C &c) {
        c.knots = "(0.,1.,0.5,1.E70)";
        c.mults = "(4,1,3,1)";
    });
    cases.push_back(
        changed("swept surface, no knots", lost_swept_surface, bulge(), [](C &c) { c.knots = c.mults = "()"; }));

    // --- valid, or read although the format forbids it ---
    auto surface_same = [&](const std::string &name, const S &whole, double tolerance, auto change) {
        S args = whole;
        change(args);
        cases.push_back({"surface, " + name, [=](Format format) { same_patch(format, args, whole, tolerance); }});
    };
    auto curve_same = [&](const std::string &name, const C &whole, double tolerance, auto change) {
        C args = whole;
        change(args);
        cases.push_back({"curve, " + name, [=](Format format) { same_curve(format, args, whole, tolerance); }});
    };
    // The value of a knot that isn't there says nothing, not even where it would be out of order.
    for (const char *knot : {"0.5", "7.", "-7.", "1.E300", "nan"}) {
        const std::string knots = std::string("(0.,") + knot + ",1.)";
        surface_same(std::string("multiplicity 0 of knot ") + knot, patch(), 0, [&](S &s) {
            s.u_knots = s.v_knots = knots;
            s.u_mults = s.v_mults = "(4,0,4)";
        });
        curve_same(std::string("multiplicity 0 of knot ") + knot, bulge(), 0, [&](C &c) {
            c.knots = knots;
            c.mults = "(4,0,4)";
        });
    }
    for (const char *surplus : {"4", "0", "-4", "2000000000", "9223372036854775807"}) {
        const std::string mults = std::string("(4,4,") + surplus + ")";
        surface_same(std::string("a further multiplicity ") + surplus, patch(), 0,
                     [&](S &s) { s.u_mults = s.v_mults = mults; });
        curve_same(std::string("a further multiplicity ") + surplus, bulge(), 0, [&](C &c) { c.mults = mults; });
    }
    for (const char *knots : {"(0.,0.5,0.4999999999999999,1.)", "(0.,0.5,0.4999999991,1.)"}) {
        surface_same(std::string("knots decreasing by rounding ") + knots, split_patch("(0.,0.5,0.5,1.)"), 1e-7,
                     [&](S &s) { s = split_patch(knots); });
        curve_same(std::string("knots decreasing by rounding ") + knots, split_bulge("(0.,0.5,0.5,1.)"), 1e-7,
                   [&](C &c) { c = split_bulge(knots); });
    }
    // The end of the domain lies below the knot before it.
    surface_same("last knots decreasing by rounding", patch(), 1e-7, [](S &s) {
        s.u_knots = s.v_knots = "(0.,1.,0.9999999995)";
        s.u_mults = s.v_mults = "(4,1,3)";
    });
    curve_same("last knots decreasing by rounding", bulge(), 1e-7, [](C &c) {
        c.knots = "(0.,1.,0.9999999995)";
        c.mults = "(4,1,3)";
    });
    C weighted = bulge();
    weighted.weights = "(1.,2.,0.5,1.)";
    curve_same("weights beyond the points", weighted, 0, [](C &c) { c.weights = "(1.,2.,0.5,1.,3.,0.)"; });
    // STEP's weights were always taken by row and column. IFC's have no earlier reading to keep.
    S rational = patch();
    rational.weights = "((1.,1.,1.,1.),(1.,2.,0.5,1.),(1.,3.,1.,1.),(1.,1.,1.,1.))";
    for (const char *w : {"((1.,1.,1.,1.),(1.,2.,0.5,1.,9.),(1.,3.,1.,1.),(1.,1.,1.,1.))",
                          "((1.,1.,1.,1.),(1.,2.,0.5,1.),(1.,3.,1.,1.),(1.,1.,1.,1.),(9.,0.,9.,9.))"}) {
        S surplus = rational;
        surplus.weights = w;
        cases.push_back({std::string("surface, weights beyond the points ") + w, [=](Format format) {
                             if (format == Format::Step)
                                 same_patch(format, surplus, rational, 0);
                             else
                                 lost_patch(format, surplus);
                         }});
    }
    surface_kept("as made", [](S &) {});
    surface_kept("weights of 1", [](S &s) { s.weights = kOnes; });
    surface_kept("each knot by itself", [](S &s) {
        s.u_knots = "(0.,0.,0.,0.,1.,1.,1.,1.)";
        s.u_mults = repeated("1", 8);
    });
    surface_kept("one knot short", [](S &s) { s.u_mults = s.v_mults = "(4,3)"; });
    surface_kept("more knots than needed", [](S &s) { s.u_mults = s.v_mults = "(4,6)"; });
    surface_kept("a further knot", [](S &s) {
        s.u_knots = "(0.,1.,2.)";
        s.u_mults = "(4,4,1)";
    });
    // The same cubic in uniform knots: its control points are those blossom values at the knots around it.
    surface_kept("unclamped knots", [](S &s) {
        std::vector<std::vector<Vec3>> bezier = s.grid;
        for (int iv = 0; iv < 4; ++iv) {
            const Vec3 a = bezier[0][iv], b = bezier[1][iv], c = bezier[2][iv], d = bezier[3][iv];
            // the blossom of the cubic at three parameters
            auto blossom = [&](double r, double t, double w) {
                auto mix = [](const Vec3 &p, const Vec3 &q, double x) { return p * (1 - x) + q * x; };
                const Vec3 ab = mix(a, b, r), bc = mix(b, c, r), cd = mix(c, d, r);
                return mix(mix(ab, bc, t), mix(bc, cd, t), w);
            };
            for (int iu = 0; iu < 4; ++iu)
                s.grid[iu][iv] = blossom(iu - 2, iu - 1, iu);
        }
        s.u_knots = "(-3.,-2.,-1.,0.,1.,2.,3.,4.)";
        s.u_mults = repeated("1", 8);
    });

    curve_kept("as made", 1.48, [](C &) {});
    curve_kept("weights of 1", 1.48, [](C &c) { c.weights = "(1.,1.,1.,1.)"; });
    curve_kept("one knot short", 1.48, [](C &c) { c.mults = "(4,3)"; });
    curve_kept("more knots than needed", 1.48, [](C &c) { c.mults = "(4,6)"; });
    // The curve evaluator lowers a degree the points can't carry; between two points that is the line.
    curve_kept("cubic of two points", 1.0, [](C &c) { c.points = {{0, 0, 0}, {1, 0, 0}}; });
    curve_kept("degree of the number of points", 1.0, [](C &c) {
        c.degree = "2";
        c.points = {{0, 0, 0}, {1, 0, 0}};
        c.mults = "(3,3)";
    });
    // Above the degree the evaluator has a stack for: the points on a line, so that the curve is that line.
    curve_kept("degree 30", 1.0, [](C &c) {
        c.degree = "30";
        c.points.clear();
        for (int i = 0; i <= 30; ++i)
            c.points.push_back({i / 30.0, 0, 0});
        c.mults = "(31,31)";
    });
    return cases;
}

// A closed curve in unclamped uniform knots, its first three points repeated at the end, as the whole
// outline of a face: a ring of points on a circle of radius 1, which the cubic runs inside of.
static void test_periodic_curve(Format format) {
    CurveArgs c;
    c.degree = "3";
    const int n = 12;
    for (int i = 0; i < n + 3; ++i)
        c.points.push_back({std::cos(2 * PI * i / n), std::sin(2 * PI * i / n), 0});
    std::vector<std::string> knots;
    for (int i = 0; i < n + 7; ++i)
        knots.push_back(std::to_string(i - 3) + ".");
    c.knots = list(knots);
    c.mults = repeated("1", knots.size());
    const double r = (4 + 2 * std::cos(2 * PI / n)) / 6; // of the points at the knots
    const Vec3 start{r * std::cos(2 * PI / n), r * std::sin(2 * PI / n), 0};
    File f{format, {}};
    const std::string plane = write_plane(f), curve = write_curve(f, c);
    write_solid(f, plane, {write_edge(f, start, start, curve)});
    const Read got = read(f);
    CHECK(got.lost == 0 && edge_curve(got) != nullptr, "the edge has its B-spline");
    CHECK(std::abs(got.area - PI * r * r) < 0.02 * PI * r * r, "the area inside the curve");
}

// --- STEP's B-splines that leave their knots to their type ---

struct Implied {
    std::string type; // UNIFORM_, QUASI_UNIFORM_ or BEZIER_
    int degree;
    int points;
    std::string mults, knots; // what ISO 10303-42 has for them
};
static const std::vector<Implied> kImplied = {
    {"UNIFORM_", 3, 4, "(1,1,1,1,1,1,1,1)", "(-3.,-2.,-1.,0.,1.,2.,3.,4.)"},
    {"UNIFORM_", 2, 5, "(1,1,1,1,1,1,1,1)", "(-2.,-1.,0.,1.,2.,3.,4.,5.)"},
    {"UNIFORM_", 1, 3, "(1,1,1,1,1)", "(-1.,0.,1.,2.,3.)"},
    {"QUASI_UNIFORM_", 3, 4, "(4,4)", "(0.,1.)"},
    {"QUASI_UNIFORM_", 3, 7, "(4,1,1,1,4)", "(0.,1.,2.,3.,4.)"},
    {"QUASI_UNIFORM_", 1, 3, "(2,1,2)", "(0.,1.,2.)"},
    {"BEZIER_", 3, 4, "(4,4)", "(0.,1.)"},
    {"BEZIER_", 3, 10, "(4,3,3,4)", "(0.,1.,2.,3.)"},
    {"BEZIER_", 2, 5, "(3,2,3)", "(0.,1.,2.)"},
    {"BEZIER_", 1, 3, "(2,1,2)", "(0.,1.,2.)"},
};
static std::string name_of(const Implied &k) {
    return k.type + " degree " + std::to_string(k.degree) + " points " + std::to_string(k.points);
}

// The same solid with the knots in the file and without them has the same mesh, corner by corner.
static void same_mesh(const File &implied, const File &written) {
    const Read i = read(implied), w = read(written);
    CHECK(i.lost == 0 && w.lost == 0 && i.area > 0, "all faces are there");
    CHECK(mesh_distance(i.mesh, w.mesh) == 0, "the mesh of the same solid with its knots in the file");
}

static void test_implied_curve(const Implied &k, bool rational) {
    CurveArgs c;
    c.degree = std::to_string(k.degree);
    c.mults = k.mults;
    c.knots = k.knots;
    std::vector<std::string> weights;
    for (int i = 0; i < k.points; ++i) {
        const double x = i / (k.points - 1.0);
        c.points.push_back({x, (i % (k.points - 1)) ? -0.2 * (1 + i % 3) : 0.0, 0});
        weights.push_back(i % 2 ? "2." : "1.");
    }
    if (rational)
        c.weights = list(weights);
    const auto model = [&](bool written) {
        File f{Format::Step, {}};
        const std::string plane = write_plane(f);
        std::string curve;
        if (written) {
            curve = write_curve(f, c);
        } else {
            std::vector<std::string> points;
            for (const Vec3 &p : c.points)
                points.push_back(f.point(p));
            const std::string args = c.degree + "," + list(points) + ",.UNSPECIFIED.,.F.,.F.";
            curve = rational ? f.add("(RATIONAL_B_SPLINE_CURVE(" + c.weights + ")" + k.type +
                                     "CURVE()BOUNDED_CURVE()B_SPLINE_CURVE(" + args + ")CURVE())")
                             : f.add(k.type + "CURVE(''," + args + ")");
        }
        write_solid(f, plane,
                    {write_edge(f, {0, 0, 0}, {1, 0, 0}, curve), write_edge(f, {1, 0, 0}, {1, 1, 0}),
                     write_edge(f, {1, 1, 0}, {0, 1, 0}), write_edge(f, {0, 1, 0}, {0, 0, 0})});
        return f;
    };
    same_mesh(model(false), model(true));
    const Read r = read(model(false));
    const auto *curve = dynamic_cast<const BSplineCurve *>(edge_curve(r));
    CHECK(curve && curve->U.size() == (size_t) (k.points + k.degree + 1), "the edge has its B-spline");
}

// The given knots along u and those of two linear segments of the same type along v, so that both directions
// are told apart.
static std::string implied_surface(File &f, const std::string &type, const SurfaceArgs &s) {
    std::vector<std::string> rows;
    for (const auto &row : s.grid) {
        std::vector<std::string> points;
        for (const Vec3 &p : row)
            points.push_back(f.point(p));
        rows.push_back(list(points));
    }
    const std::string args =
        s.u_degree + "," + s.v_degree + "," + list(rows) + ",.UNSPECIFIED.," + s.u_closed + "," + s.v_closed + ",.F.";
    if (s.weights.empty())
        return f.add(type + "SURFACE(''," + args + ")");
    return f.add("(RATIONAL_B_SPLINE_SURFACE(" + s.weights + ")" + type + "SURFACE()B_SPLINE_SURFACE(" + args +
                 ")SURFACE())");
}

static void test_implied_surface(const Implied &k, bool rational) {
    SurfaceArgs s;
    s.u_degree = std::to_string(k.degree);
    s.v_degree = "1";
    s.u_mults = k.mults;
    s.u_knots = k.knots;
    const bool uniform = k.type == "UNIFORM_";
    s.v_mults = uniform ? "(1,1,1,1,1)" : "(2,1,2)";
    s.v_knots = uniform ? "(-1.,0.,1.,2.,3.)" : "(0.,1.,2.)";
    std::vector<std::string> weights;
    for (int iu = 0; iu < k.points; ++iu) {
        const double x = iu / (k.points - 1.0), z = (iu % (k.points - 1)) ? 0.1 * (1 + iu % 3) : 0.0;
        s.grid.push_back({{x, 0, z}, {x, 0.4, z + 0.1}, {x, 1, z}});
        weights.push_back(iu % 2 ? "(2.,1.,2.)" : "(1.,1.,1.)");
    }
    if (rational)
        s.weights = list(weights);
    // The outline is the surface's own, as the ends of one that isn't clamped are none of its control points.
    File probe{Format::Step, {}};
    const std::string at = write_surface(probe, s);
    write_solid(probe, at, {write_edge(probe, {0, 0, 0}, {1, 0, 0}), write_edge(probe, {1, 0, 0}, {0, 0, 0})});
    const Read known = read(probe);
    CHECK(known.surface() != nullptr, "the surface with its knots in the file");
    if (!known.surface())
        return;
    double u0, u1, v0, v1;
    known.surface()->domain(u0, u1, v0, v1);
    std::vector<Vec3> outline;
    for (int side = 0; side < 4; ++side)
        for (int i = 0; i < 12; ++i) {
            const double t = i / 12.0, r = side < 2 ? t : 1 - t;
            outline.push_back(side % 2 == 0 ? known.surface()->point(u0 + (u1 - u0) * r, side ? v1 : v0)
                                            : known.surface()->point(side == 1 ? u1 : u0, v0 + (v1 - v0) * r));
        }
    const auto model = [&](bool written) {
        File f{Format::Step, {}};
        const std::string surface = written ? write_surface(f, s) : implied_surface(f, k.type, s);
        std::vector<std::string> edges;
        for (size_t i = 0; i < outline.size(); ++i)
            edges.push_back(write_edge(f, outline[i], outline[(i + 1) % outline.size()]));
        write_solid(f, surface, edges);
        return f;
    };
    same_mesh(model(false), model(true));
}

// A tube in unclamped uniform knots, its first three rows of points repeated at the end. The surface is closed
// along u, and the face runs once round it.
static void test_implied_periodic_surface(Format) {
    const int n = 12;
    SurfaceArgs s;
    s.u_degree = "3";
    s.v_degree = "1";
    s.u_closed = ".T.";
    std::vector<std::string> knots;
    for (int i = 0; i < n + 7; ++i)
        knots.push_back(std::to_string(i - 3) + ".");
    s.u_knots = list(knots);
    s.u_mults = repeated("1", knots.size());
    s.v_knots = "(-1.,0.,1.,2.)";
    s.v_mults = "(1,1,1,1)";
    for (int i = 0; i < n + 3; ++i) {
        const double a = 2 * PI * i / n;
        s.grid.push_back({{std::cos(a), std::sin(a), 0}, {std::cos(a), std::sin(a), 2}});
    }
    const double r = (4 + 2 * std::cos(2 * PI / n)) / 6; // of the points at the knots
    const auto model = [&](bool written) {
        File f{Format::Step, {}};
        const std::string surface = written ? write_surface(f, s) : implied_surface(f, "UNIFORM_", s);
        std::vector<std::string> loop;
        const auto rim = [&](int i, double z) {
            const double a = 2 * PI * (i % n) / n;
            return Vec3{r * std::cos(a), r * std::sin(a), z};
        };
        for (int i = 0; i < n; ++i)
            loop.push_back(write_edge(f, rim(i, 0), rim(i + 1, 0)));
        loop.push_back(write_edge(f, rim(0, 0), rim(0, 2)));
        for (int i = n; i > 0; --i)
            loop.push_back(write_edge(f, rim(i, 2), rim(i - 1, 2)));
        loop.push_back(write_edge(f, rim(0, 2), rim(0, 0)));
        write_solid(f, surface, loop);
        return f;
    };
    same_mesh(model(false), model(true));
    const Read got = read(model(false));
    CHECK(got.surface() != nullptr, "the face has its B-spline surface");
    if (!got.surface())
        return;
    bool up, vp;
    double u_period, v_period;
    got.surface()->periods(up, u_period, vp, v_period);
    CHECK(up && !vp && u_period == n, "the surface keeps its period");
    CHECK(std::abs(got.area - 2 * PI * r * 2) < 0.03 * 2 * PI * r * 2, "the area of the tube");
}

// Records whose knots can't be worked out, as the edge of the unit square and as its surface.
static void lost_implied_curve(const std::string &record) {
    File f{Format::Step, {}};
    const std::string plane = write_plane(f);
    for (const Vec3 &p : bulge().points)
        f.point(p);
    const std::string curve = f.add(record);
    write_solid(f, plane,
                {write_edge(f, {0, 0, 0}, {1, 0, 0}, curve), write_edge(f, {1, 0, 0}, {1, 1, 0}),
                 write_edge(f, {1, 1, 0}, {0, 1, 0}), write_edge(f, {0, 1, 0}, {0, 0, 0})});
    const Read r = read(f);
    CHECK(r.face() != nullptr && edge_curve(r) == nullptr, "the edge has no curve");
    CHECK(std::abs(r.area - 1.0) < 1e-6, "the area inside the straight edge");
    CHECK(r.straight == (std::map<std::string, long>{{"curve:damaged", 1}}), "which is counted");
    // A surface swept from it has no profile, and is lost as one is whose profile is damaged.
    File g{Format::Step, {}};
    write_plane(g);
    for (const Vec3 &p : bulge().points)
        g.point(p);
    const std::string profile = g.add(record);
    const std::string along = g.add("VECTOR(''," + g.add("DIRECTION('',(0.,1.,0.))") + ",1.)");
    write_solid(g, g.add("SURFACE_OF_LINEAR_EXTRUSION(''," + profile + "," + along + ")"),
                {write_edge(g, {0, 0, 0}, {1, 0, 0}), write_edge(g, {1, 0, 0}, {1, 1, 0}),
                 write_edge(g, {1, 1, 0}, {0, 1, 0}), write_edge(g, {0, 1, 0}, {0, 0, 0})});
    const Read swept = read(g);
    CHECK(swept.lost == 1 && swept.area == 0, "a face on a surface swept from it is counted as lost");
}
static void lost_implied_surface(const std::string &record) {
    File f{Format::Step, {}};
    for (const auto &row : patch().grid)
        for (const Vec3 &p : row)
            f.point(p);
    const std::string surface = f.add(record);
    write_solid(f, surface,
                {write_edge(f, {0, 0, 0}, {1, 0, 0}), write_edge(f, {1, 0, 0}, {1, 1, 0}),
                 write_edge(f, {1, 1, 0}, {0, 1, 0}), write_edge(f, {0, 1, 0}, {0, 0, 0})});
    const Read r = read(f);
    CHECK(r.lost == 1 && r.surface() == nullptr && r.area == 0, "the face is counted as lost");
}

// The unit square with the record as its surface, or as its first edge: the same mesh as with the other record.
static void written_knots_count(bool as_surface, const std::string &record, const std::string &plain) {
    const auto model = [&](const std::string &r) {
        File f{Format::Step, {}};
        std::string surface, curve;
        if (as_surface) {
            for (const auto &row : patch().grid)
                for (const Vec3 &p : row)
                    f.point(p);
            surface = f.add(r);
        } else {
            surface = write_plane(f);
            for (const Vec3 &p : bulge().points)
                f.point(p);
            curve = f.add(r);
        }
        write_solid(f, surface,
                    {write_edge(f, {0, 0, 0}, {1, 0, 0}, curve), write_edge(f, {1, 0, 0}, {1, 1, 0}),
                     write_edge(f, {1, 1, 0}, {0, 1, 0}), write_edge(f, {0, 1, 0}, {0, 0, 0})});
        return f;
    };
    same_mesh(model(record), model(plain));
    const Read r = read(model(record));
    CHECK(as_surface ? r.surface() != nullptr : edge_curve(r) != nullptr, "the B-spline is there");
    CHECK(r.area > 1.1, "its shape is that of the written knots"); // flat or straight: 1
}

static void add_implied_cases(std::vector<Case> &cases) {
    for (const Implied &k : kImplied)
        for (const bool rational : {false, true}) {
            const std::string name = name_of(k) + (rational ? " with weights" : "");
            cases.push_back({"implied, curve, " + name, [=](Format) { test_implied_curve(k, rational); }, true});
            cases.push_back({"implied, surface, " + name, [=](Format) { test_implied_surface(k, rational); }, true});
        }
    cases.push_back({"implied, periodic surface", test_implied_periodic_surface, true});
    // write_plane() takes #1 to #5, so the points of an edge are #6 to #9, and of a surface #1 to #16.
    const std::string points = "(#6,#7,#8,#9)", flags = ",.UNSPECIFIED.,.F.,.F.";
    const std::string grid = "((#1,#2,#3,#4),(#5,#6,#7,#8),(#9,#10,#11,#12),(#13,#14,#15,#16))";
    const auto lost = [&](const std::string &name, const std::string &curve, const std::string &surface) {
        cases.push_back({"implied, lost curve, " + name, [=](Format) { lost_implied_curve(curve); }, true});
        cases.push_back({"implied, lost surface, " + name, [=](Format) { lost_implied_surface(surface); }, true});
    };
    for (const std::string type : {"UNIFORM_", "QUASI_UNIFORM_", "BEZIER_"})
        for (const std::string degree :
             {"0", "-1", "4", "30", "2147483648", "9223372036854775807", "-9223372036854775808", "3.", "$"}) {
            const std::string name = type + " degree " + degree;
            lost(name, type + "CURVE(''," + degree + "," + points + flags + ")",
                 type + "SURFACE('',3," + degree + "," + grid + flags + ",.F.)");
        }
    lost("no whole Bezier segments", "BEZIER_CURVE('',2," + points + flags + ")",
         "BEZIER_SURFACE('',2,3," + grid + flags + ",.F.)");
    lost("cut short", "BEZIER_CURVE('',3)", "BEZIER_SURFACE('',3,3)");
    lost("written knots cut short", "B_SPLINE_CURVE_WITH_KNOTS('',3," + points + flags + ")",
         "B_SPLINE_SURFACE_WITH_KNOTS('',3,3," + grid + flags + ",.F.)");
    lost("no type with knots", "B_SPLINE_CURVE('',3," + points + flags + ")",
         "B_SPLINE_SURFACE('',3,3," + grid + flags + ",.F.)");
    lost("no type with knots, complex", "(BOUNDED_CURVE()B_SPLINE_CURVE(3," + points + flags + ")CURVE())",
         "(BOUNDED_SURFACE()B_SPLINE_SURFACE(3,3," + grid + flags + ",.F.)SURFACE())");
    lost("a type the format doesn't have", "PIECEWISE_BEZIER_CURVE('',3," + points + flags + ")",
         "PIECEWISE_BEZIER_SURFACE('',3,3," + grid + flags + ",.F.)");
    lost("two types", "(UNIFORM_CURVE()QUASI_UNIFORM_CURVE()B_SPLINE_CURVE(3," + points + flags + "))",
         "(BEZIER_SURFACE()UNIFORM_SURFACE()B_SPLINE_SURFACE(3,3," + grid + flags + ",.F.))");
    lost("a weight short",
         "(BEZIER_CURVE()B_SPLINE_CURVE(3," + points + flags + ")RATIONAL_B_SPLINE_CURVE((1.,1.,1.)))",
         "(BEZIER_SURFACE()B_SPLINE_SURFACE(3,3," + grid + flags +
             ",.F.)RATIONAL_B_SPLINE_SURFACE(((1.,1.,1.,1.),(1.,1.,1.),(1.,1.,1.,1.),(1.,1.,1.,1.))))");
    // Weights that aren't there are no weights of 1.
    const std::string curve = "B_SPLINE_CURVE(3," + points + flags + ")";
    const std::string surface = "B_SPLINE_SURFACE(3,3," + grid + flags + ",.F.)";
    const std::string curve_knots = "B_SPLINE_CURVE_WITH_KNOTS((4,4),(0.,1.),.UNSPECIFIED.)";
    const std::string surface_knots = "B_SPLINE_SURFACE_WITH_KNOTS((4,4),(4,4),(0.,1.),(0.,1.),.UNSPECIFIED.)";
    for (const std::string weights : {"", "$"}) {
        const std::string name = weights.empty() ? "no argument for the weights" : "$ for the weights";
        const std::string rational_curve = "RATIONAL_B_SPLINE_CURVE(" + weights + ")";
        const std::string rational_surface = "RATIONAL_B_SPLINE_SURFACE(" + weights + ")";
        lost(name + ", implied knots", "(BEZIER_CURVE()" + curve + rational_curve + ")",
             "(BEZIER_SURFACE()" + surface + rational_surface + ")");
        lost(name + ", written knots", "(" + curve + curve_knots + rational_curve + ")",
             "(" + surface + surface_knots + rational_surface + ")");
    }
    // Knots in the file count, whatever a type beside them would imply.
    cases.push_back({"written knots beside UNIFORM_CURVE",
                     [=](Format) {
                         written_knots_count(false, "(" + curve + curve_knots + "UNIFORM_CURVE())",
                                             "(" + curve + curve_knots + ")");
                     },
                     true});
    cases.push_back({"written knots beside UNIFORM_SURFACE",
                     [=](Format) {
                         written_knots_count(true, "(" + surface + surface_knots + "UNIFORM_SURFACE())",
                                             "(" + surface + surface_knots + ")");
                     },
                     true});
}

int main(int argc, char **argv) {
    std::vector<Case> cases = all_cases();
    cases.push_back({"curve, periodic", test_periodic_curve});
    add_implied_cases(cases);
    if (argc > 1 && std::string(argv[1]) == "--list") {
        for (const Case &c : cases)
            std::printf(c.step_only ? "STEP %s\n" : "STEP %s\nIFC %s\n", c.name.c_str(), c.name.c_str());
        return 0;
    }
    size_t ran = 0;
    for (const Case &c : cases)
        for (const Format format : {Format::Step, Format::Ifc}) {
            g_case = (format == Format::Step ? "STEP " : "IFC ") + c.name;
            if ((c.step_only && format != Format::Step) || (argc > 1 && g_case != argv[1]))
                continue;
            ++ran;
            c.run(format);
        }
    if (g_fail == 0 && ran)
        std::printf("bspline files: ALL PASS (%zu)\n", ran);
    return g_fail == 0 && ran ? 0 : 1;
}
