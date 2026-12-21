// Face decomposition: a plane face and a B-spline face, each split by one straight curve with a
// General Fuse (as imprint_advanced_faces does), decompose into sub-faces whose surface type, edge
// count, curve types and parameter ranges are right, and whose 3D curves, evaluated from the
// returned data alone at t_start / t_end, land on the edge's end points.

#include "face_decompose.h"

#include <BOPAlgo_Builder.hxx>
#include <BRepBuilderAPI_MakeEdge.hxx>
#include <BRepBuilderAPI_MakeFace.hxx>
#include <BRepPrimAPI_MakeCylinder.hxx>
#include <BRepPrimAPI_MakeSphere.hxx>
#include <Geom_BSplineCurve.hxx>
#include <Geom2d_BSplineCurve.hxx>
#include <Geom_BSplineSurface.hxx>
#include <NCollection_Array1.hxx>
#include <NCollection_Array2.hxx>
#include <NCollection_List.hxx>
#include <gp_Pln.hxx>

#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace fd = adacpp::face_decompose;

static int g_fail = 0;
#define CHECK(cond)                                                                                                    \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                       \
            ++g_fail;                                                                                                  \
        }                                                                                                              \
    } while (0)

static double dist(const fd::Vec3 &a, const fd::Vec3 &b) {
    return std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]));
}

// Evaluate a curve from its data alone.
static fd::Vec3 eval(const fd::Curve3dData &c, double t) {
    if (c.type == "line")
        return {c.location[0] + t * c.direction[0], c.location[1] + t * c.direction[1],
                c.location[2] + t * c.direction[2]};
    if (c.type == "circle" || c.type == "ellipse") {
        const double a = c.type == "circle" ? c.radius : c.major_radius;
        const double b = c.type == "circle" ? c.radius : c.minor_radius;
        fd::Vec3 p;
        for (int k = 0; k < 3; ++k)
            p[k] = c.location[k] + a * std::cos(t) * c.x_direction[k] + b * std::sin(t) * c.y_direction[k];
        return p;
    }
    if (c.type == "bspline") {
        const int np = static_cast<int>(c.poles.size()), nk = static_cast<int>(c.knots.size());
        NCollection_Array1<gp_Pnt> poles(1, np);
        for (int i = 0; i < np; ++i)
            poles(i + 1) = gp_Pnt(c.poles[i][0], c.poles[i][1], c.poles[i][2]);
        NCollection_Array1<double> knots(1, nk);
        NCollection_Array1<int> mults(1, nk);
        for (int i = 0; i < nk; ++i) {
            knots(i + 1) = c.knots[i];
            mults(i + 1) = c.multiplicities[i];
        }
        Handle(Geom_BSplineCurve) b;
        if (c.weights.empty()) {
            b = new Geom_BSplineCurve(poles, knots, mults, c.degree, c.periodic);
        } else {
            NCollection_Array1<double> w(1, np);
            for (int i = 0; i < np; ++i)
                w(i + 1) = c.weights[i];
            b = new Geom_BSplineCurve(poles, w, knots, mults, c.degree, c.periodic);
        }
        return fd::v3(b->Value(t).XYZ());
    }
    return {NAN, NAN, NAN};
}

// Evaluate a pcurve from its data alone.
static gp_Pnt2d eval2d(const fd::Pcurve2dData &c, double t) {
    const int np = static_cast<int>(c.poles.size()), nk = static_cast<int>(c.knots.size());
    NCollection_Array1<gp_Pnt2d> poles(1, np);
    for (int i = 0; i < np; ++i)
        poles(i + 1) = gp_Pnt2d(c.poles[i][0], c.poles[i][1]);
    NCollection_Array1<double> knots(1, nk);
    NCollection_Array1<int> mults(1, nk);
    for (int i = 0; i < nk; ++i) {
        knots(i + 1) = c.knots[i];
        mults(i + 1) = c.multiplicities[i];
    }
    Handle(Geom2d_BSplineCurve) b;
    if (c.weights.empty()) {
        b = new Geom2d_BSplineCurve(poles, knots, mults, c.degree, c.periodic);
    } else {
        NCollection_Array1<double> w(1, np);
        for (int i = 0; i < np; ++i)
            w(i + 1) = c.weights[i];
        b = new Geom2d_BSplineCurve(poles, w, knots, mults, c.degree, c.periodic);
    }
    return b->Value(t);
}

// Evaluate a surface from its data alone, for the kinds these tests build.
static fd::Vec3 eval_surface(const fd::SurfaceData &s, double u, double v) {
    fd::Vec3 p{};
    if (s.type == "plane") {
        for (int k = 0; k < 3; ++k)
            p[k] = s.location[k] + u * s.x_direction[k] + v * s.y_direction[k];
    } else if (s.type == "cylinder") {
        for (int k = 0; k < 3; ++k)
            p[k] = s.location[k] + s.radius * (std::cos(u) * s.x_direction[k] + std::sin(u) * s.y_direction[k]) +
                   v * s.axis[k];
    } else if (s.type == "sphere") {
        for (int k = 0; k < 3; ++k)
            p[k] = s.location[k] +
                   s.radius * (std::cos(v) * (std::cos(u) * s.x_direction[k] + std::sin(u) * s.y_direction[k]) +
                               std::sin(v) * s.axis[k]);
    } else if (s.type == "bspline") {
        const int nu = static_cast<int>(s.poles.size()), nv = static_cast<int>(s.poles[0].size());
        NCollection_Array2<gp_Pnt> poles(1, nu, 1, nv);
        for (int i = 0; i < nu; ++i)
            for (int j = 0; j < nv; ++j)
                poles(i + 1, j + 1) = gp_Pnt(s.poles[i][j][0], s.poles[i][j][1], s.poles[i][j][2]);
        auto arr = [](const auto &vals, auto zero) {
            NCollection_Array1<decltype(zero)> a(1, static_cast<int>(vals.size()));
            for (int i = 0; i < static_cast<int>(vals.size()); ++i)
                a(i + 1) = vals[i];
            return a;
        };
        Handle(Geom_BSplineSurface) b =
            new Geom_BSplineSurface(poles, arr(s.u_knots, 0.0), arr(s.v_knots, 0.0), arr(s.u_multiplicities, 0),
                                    arr(s.v_multiplicities, 0), s.u_degree, s.v_degree, s.u_periodic, s.v_periodic);
        p = fd::v3(b->Value(u, v).XYZ());
    } else {
        p = {NAN, NAN, NAN};
    }
    return p;
}

// The checks every decomposed face must pass: closed wires in traversal order, and each edge's
// curve evaluated at (t_start, t_end) landing on (start, end).
static void check_round_trip(const fd::DecomposedFace &df, double tol) {
    CHECK(!df.wires.empty());
    for (const auto &wire : df.wires) {
        for (std::size_t k = 0; k < wire.size(); ++k) {
            const auto &e = wire[k];
            const auto &next = wire[(k + 1) % wire.size()];
            CHECK(dist(e.end, next.start) < tol);
            if (e.degenerated)
                continue;
            CHECK(dist(eval(e.curve, e.t_start), e.start) < tol);
            CHECK(dist(eval(e.curve, e.t_end), e.end) < tol);
            CHECK(e.same_sense == (e.t_start < e.t_end));
            CHECK(e.has_pcurve);
        }
    }
    // Each pcurve, lifted onto the surface at (pcurve_t_start, pcurve_t_end), lands on (start, end):
    // this pins both the pcurve's range and its sense relative to the 3D curve.
    for (const auto &wire : df.wires) {
        for (const auto &e : wire) {
            if (!e.has_pcurve)
                continue;
            const gp_Pnt2d a = eval2d(e.pcurve, e.pcurve_t_start), b = eval2d(e.pcurve, e.pcurve_t_end);
            CHECK(dist(eval_surface(df.surface, a.X(), a.Y()), e.start) < tol);
            CHECK(dist(eval_surface(df.surface, b.X(), b.Y()), e.end) < tol);
            if (!e.degenerated)
                CHECK(e.pcurve_same_sense == (e.same_sense == (e.pcurve_t_start < e.pcurve_t_end)));
        }
    }
}

// Split `face` with one straight edge, the way imprint_advanced_faces does.
static std::vector<TopoDS_Face> split(const TopoDS_Face &face, const gp_Pnt &a, const gp_Pnt &b) {
    NCollection_List<TopoDS_Shape> args;
    args.Append(face);
    args.Append(BRepBuilderAPI_MakeEdge(a, b).Edge());
    BOPAlgo_Builder builder;
    builder.SetArguments(args);
    builder.Perform();
    std::vector<TopoDS_Face> out;
    if (builder.HasErrors())
        return out;
    for (NCollection_List<TopoDS_Shape>::Iterator it(builder.Modified(face)); it.More(); it.Next())
        out.push_back(TopoDS::Face(it.Value()));
    return out;
}

static std::map<std::string, int> curve_types(const fd::DecomposedFace &df) {
    std::map<std::string, int> n;
    for (const auto &w : df.wires)
        for (const auto &e : w)
            ++n[e.curve.type];
    return n;
}

static void test_plane_face_split_by_a_line() {
    const TopoDS_Face face = BRepBuilderAPI_MakeFace(gp_Pln(gp::Origin(), gp::DZ()), 0.0, 2.0, 0.0, 1.0).Face();
    const auto subs = split(face, gp_Pnt(1.0, -0.5, 0.0), gp_Pnt(1.0, 1.5, 0.0));
    CHECK(subs.size() == 2);
    for (const TopoDS_Face &sf : subs) {
        const fd::DecomposedFace df = fd::decompose_face(sf);
        CHECK(df.surface.type == "plane");
        CHECK(std::abs(std::abs(df.surface.axis[2]) - 1.0) < 1e-12);
        CHECK(df.wires.size() == 1);
        CHECK(df.wires[0].size() == 4);
        CHECK(curve_types(df)["line"] == 4);
        for (const auto &e : df.wires[0]) {
            // Every piece is a 1 x 1 square: each edge spans a parameter length of 1 on its line.
            CHECK(std::abs(std::abs(e.t_end - e.t_start) - 1.0) < 1e-9);
            // The cut edge lies on x = 1.
            if (std::abs(e.start[0] - 1.0) < 1e-9 && std::abs(e.end[0] - 1.0) < 1e-9)
                CHECK(std::abs(e.curve.direction[1]) > 1.0 - 1e-12);
        }
        check_round_trip(df, 1e-7);
    }
}

// Degree 2 in u (a bump in z along x), degree 1 in v (straight along y): the line x = 0.5 at
// z = 0.2 lies on it, so a straight cutter imprints it exactly.
static TopoDS_Face bspline_face() {
    NCollection_Array2<gp_Pnt> poles(1, 3, 1, 2);
    const double xs[3] = {0.0, 0.5, 1.0}, zs[3] = {0.0, 0.4, 0.0};
    for (int i = 0; i < 3; ++i) {
        poles(i + 1, 1) = gp_Pnt(xs[i], 0.0, zs[i]);
        poles(i + 1, 2) = gp_Pnt(xs[i], 1.0, zs[i]);
    }
    NCollection_Array1<double> uk(1, 2), vk(1, 2);
    uk(1) = vk(1) = 0.0;
    uk(2) = vk(2) = 1.0;
    NCollection_Array1<int> um(1, 2), vm(1, 2);
    um(1) = um(2) = 3;
    vm(1) = vm(2) = 2;
    Handle(Geom_BSplineSurface) s = new Geom_BSplineSurface(poles, uk, vk, um, vm, 2, 1);
    return BRepBuilderAPI_MakeFace(s, 1e-7).Face();
}

static void test_bspline_face_split_by_a_line() {
    const TopoDS_Face face = bspline_face();
    {
        const fd::DecomposedFace whole = fd::decompose_face(face);
        CHECK(whole.surface.type == "bspline");
        CHECK(whole.surface.u_degree == 2 && whole.surface.v_degree == 1);
        CHECK(whole.surface.poles.size() == 3 && whole.surface.poles[0].size() == 2);
        check_round_trip(whole, 1e-7);
    }
    const auto subs = split(face, gp_Pnt(0.5, -0.5, 0.2), gp_Pnt(0.5, 1.5, 0.2));
    CHECK(subs.size() == 2);
    for (const TopoDS_Face &sf : subs) {
        const fd::DecomposedFace df = fd::decompose_face(sf);
        CHECK(df.surface.type == "bspline");
        CHECK(df.wires.size() == 1);
        CHECK(df.wires[0].size() == 4);
        auto n = curve_types(df);
        // Two curved boundary pieces along x, the cut along y, and one straight-in-space side.
        CHECK(n["line"] >= 1);
        CHECK(n["bspline"] >= 2);
        CHECK(n["line"] + n["bspline"] == 4);
        bool found_cut = false;
        for (const auto &e : df.wires[0]) {
            if (e.curve.type == "line" && std::abs(e.start[0] - 0.5) < 1e-7 && std::abs(e.end[0] - 0.5) < 1e-7) {
                found_cut = true;
                // The cut runs the full width of the surface, y in [0, 1].
                CHECK(std::abs(std::abs(e.t_end - e.t_start) - 1.0) < 1e-7);
            }
        }
        CHECK(found_cut);
        check_round_trip(df, 1e-7);
    }
}

static void test_cylinder_and_sphere_faces() {
    const TopoDS_Shape cyl = BRepPrimAPI_MakeCylinder(1.0, 2.0).Shape();
    const TopoDS_Shape sph = BRepPrimAPI_MakeSphere(1.0).Shape();
    int n_cyl = 0, n_sph = 0;
    for (TopExp_Explorer ex(cyl, TopAbs_FACE); ex.More(); ex.Next()) {
        const fd::DecomposedFace df = fd::decompose_face(ex.Current());
        if (df.surface.type == "cylinder") {
            ++n_cyl;
            CHECK(std::abs(df.surface.radius - 1.0) < 1e-12);
            int seams = 0, circles = 0;
            for (const auto &e : df.wires[0]) {
                seams += e.seam;
                circles += e.curve.type == "circle";
            }
            CHECK(seams == 2); // the seam is walked twice, once per pcurve
            CHECK(circles == 2);
        }
        check_round_trip(df, 1e-7);
    }
    for (TopExp_Explorer ex(sph, TopAbs_FACE); ex.More(); ex.Next()) {
        const fd::DecomposedFace df = fd::decompose_face(ex.Current());
        CHECK(df.surface.type == "sphere");
        ++n_sph;
        int degenerated = 0;
        for (const auto &e : df.wires[0])
            degenerated += e.degenerated;
        CHECK(degenerated == 2); // the two poles
        check_round_trip(df, 1e-7);
    }
    CHECK(n_cyl == 1 && n_sph == 1);
}

static void test_no_face_throws() {
    bool threw = false;
    try {
        fd::decompose_face(BRepBuilderAPI_MakeEdge(gp::Origin(), gp_Pnt(1, 0, 0)).Edge());
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    CHECK(threw);
}

int main() {
    test_plane_face_split_by_a_line();
    test_bspline_face_split_by_a_line();
    test_cylinder_and_sphere_faces();
    test_no_face_throws();
    if (g_fail) {
        std::fprintf(stderr, "%d check(s) failed\n", g_fail);
        return 1;
    }
    std::puts("face_decompose: all checks passed");
    return 0;
}
