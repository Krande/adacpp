// Standalone test for the NGEOM libtess2 tessellator (no OCC). Compiles against the
// vendored libtess2 C sources directly (compile the .c with gcc — C — then link with g++).
// See tests/ngeom/run.sh for the exact build commands.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "ngeom_bspline.h"
#include "ngeom_sweep.h"
#include "ngeom_tessellate.h"

using namespace adacpp::ngeom;

static int g_fail = 0;
#define CHECK(cond, msg)                                                                                               \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            std::printf("FAIL: %s  (%s:%d)\n", msg, __FILE__, __LINE__);                                               \
            ++g_fail;                                                                                                  \
        }                                                                                                              \
    } while (0)
static bool close(double a, double b, double tol) {
    return std::abs(a - b) <= tol;
}

static double total_area(const TessMesh &m) {
    double area = 0;
    for (size_t i = 0; i + 2 < m.indices.size(); i += 3) {
        auto V = [&](uint32_t k) { return Vec3{m.positions[k * 3], m.positions[k * 3 + 1], m.positions[k * 3 + 2]}; };
        Vec3 a = V(m.indices[i]), b = V(m.indices[i + 1]), c = V(m.indices[i + 2]);
        area += 0.5 * (b - a).cross(c - a).norm();
    }
    return area;
}

static std::shared_ptr<LoopN> poly(const std::vector<Vec3> &pts) {
    auto l = std::make_shared<LoopN>();
    l->is_poly = true;
    l->polygon = pts;
    return l;
}

static void test_plane_square_with_hole() {
    auto plane = std::make_shared<PlaneSurface>(Frame::from_axis_ref({0, 0, 0}, {0, 0, 1}, {1, 0, 0}));
    FaceSurfaceN f;
    f.surface = plane;
    f.same_sense = true;
    f.bounds.push_back({poly({{0, 0, 0}, {10, 0, 0}, {10, 10, 0}, {0, 10, 0}}), true});
    f.bounds.push_back({poly({{4, 4, 0}, {6, 4, 0}, {6, 6, 0}, {4, 6, 0}}), true});

    TessMesh m;
    TessParams tp;
    CHECK(tessellate_face(f, tp, m), "plane+hole tessellates");
    CHECK(close(total_area(m), 96.0, 1e-4), "plane+hole area = 100 - 4");
    // all verts on z=0, normals +z
    bool flat = true, nrm = true;
    for (size_t i = 0; i < m.positions.size(); i += 3)
        if (!close(m.positions[i + 2], 0.0, 1e-6))
            flat = false;
    for (size_t i = 0; i < m.normals.size(); i += 3)
        if (!close(m.normals[i + 2], 1.0, 1e-6))
            nrm = false;
    CHECK(flat, "plane verts on z=0");
    CHECK(nrm, "plane normals +z");
}

static void test_plane_same_sense_false_flips_normal() {
    auto plane = std::make_shared<PlaneSurface>(Frame::from_axis_ref({0, 0, 0}, {0, 0, 1}, {1, 0, 0}));
    FaceSurfaceN f;
    f.surface = plane;
    f.same_sense = false;
    f.bounds.push_back({poly({{0, 0, 0}, {4, 0, 0}, {4, 4, 0}, {0, 4, 0}}), true});
    TessMesh m;
    TessParams tp;
    CHECK(tessellate_face(f, tp, m), "flipped plane tessellates");
    bool down = true;
    for (size_t i = 0; i < m.normals.size(); i += 3)
        if (!close(m.normals[i + 2], -1.0, 1e-6))
            down = false;
    CHECK(down, "same_sense=false flips normal to -z");
}

static void test_cylinder_patch() {
    auto cyl = std::make_shared<CylinderSurface>(Frame::from_axis_ref({0, 0, 0}, {0, 0, 1}, {1, 0, 0}), 5.0);
    // boundary of a u in [0,1] rad, v in [0,8] patch, sampled on the surface
    std::vector<Vec3> bnd;
    const int N = 16;
    for (int i = 0; i <= N; ++i)
        bnd.push_back(cyl->point(1.0 * i / N, 0.0)); // bottom arc
    for (int j = 1; j <= N; ++j)
        bnd.push_back(cyl->point(1.0, 8.0 * j / N)); // right edge
    for (int i = N - 1; i >= 0; --i)
        bnd.push_back(cyl->point(1.0 * i / N, 8.0)); // top arc
    for (int j = N - 1; j >= 1; --j)
        bnd.push_back(cyl->point(0.0, 8.0 * j / N)); // left edge
    FaceSurfaceN f;
    f.surface = cyl;
    f.same_sense = true;
    f.bounds.push_back({poly(bnd), true});

    TessMesh m;
    TessParams tp;
    CHECK(tessellate_face(f, tp, m), "cylinder patch tessellates");
    bool on = true;
    for (size_t i = 0; i < m.positions.size(); i += 3) {
        double rho = std::sqrt(m.positions[i] * m.positions[i] + m.positions[i + 1] * m.positions[i + 1]);
        if (!close(rho, 5.0, 1e-3))
            on = false;
    }
    CHECK(on, "cylinder patch verts on radius 5");
    double analytic = 5.0 * 1.0 * 8.0; // r * du(rad) * dv
    CHECK(total_area(m) > 0.9 * analytic && total_area(m) < 1.02 * analytic, "cylinder patch area ~ analytic");
}

static size_t tri_count(const TessMesh &m) {
    return m.indices.size() / 3;
}

static void test_refinement_smooths_curved_face() {
    auto cyl = std::make_shared<CylinderSurface>(Frame::from_axis_ref({0, 0, 0}, {0, 0, 1}, {1, 0, 0}), 5.0);
    // a COARSE boundary so the interior triangulation has long edges for refinement to split
    std::vector<Vec3> bnd;
    const int N = 3;
    for (int i = 0; i <= N; ++i)
        bnd.push_back(cyl->point(1.0 * i / N, 0.0));
    for (int j = 1; j <= N; ++j)
        bnd.push_back(cyl->point(1.0, 8.0 * j / N));
    for (int i = N - 1; i >= 0; --i)
        bnd.push_back(cyl->point(1.0 * i / N, 8.0));
    for (int j = N - 1; j >= 1; --j)
        bnd.push_back(cyl->point(0.0, 8.0 * j / N));
    FaceSurfaceN f;
    f.surface = cyl;
    f.same_sense = true;
    f.bounds.push_back({poly(bnd), true});
    double analytic = 5.0 * 1.0 * 8.0;

    // step2glb-faithful refine_uv always honours the parametric u_step cap + the chord-sag test
    // on a curved surface, so "refinement" is driven by the deflection: a large deflection leaves
    // a coarse mesh, a small one densifies it. (deflection=0 is the degenerate "auto" sentinel —
    // the sag test dev>0 then fires on every curved edge and explodes to the budget, so it is not
    // a meaningful "no refinement" baseline.)
    TessMesh coarse;
    TessParams cp;
    cp.deflection = 5.0; // very loose chord sag -> few triangles
    tessellate_face(f, cp, coarse);

    TessMesh fine;
    TessParams fp;
    fp.deflection = 0.02; // tight chord sag -> densified
    tessellate_face(f, fp, fine);

    CHECK(tri_count(fine) > tri_count(coarse), "refinement adds triangles on a curved face");
    CHECK(total_area(fine) > total_area(coarse), "refinement increases area toward analytic");
    CHECK(total_area(fine) > 0.99 * analytic && total_area(fine) < 1.001 * analytic,
          "refined cylinder area ~ analytic (faceting slightly under)");
    bool on = true;
    for (size_t i = 0; i < fine.positions.size(); i += 3) {
        double rho = std::sqrt(fine.positions[i] * fine.positions[i] + fine.positions[i + 1] * fine.positions[i + 1]);
        if (!close(rho, 5.0, 1e-3))
            on = false;
    }
    CHECK(on, "refined verts still on radius");
}

static std::shared_ptr<LoopN> circle_loop(const CylinderSurface &c, double v, int n) {
    std::vector<Vec3> pts;
    for (int i = 0; i < n; ++i)
        pts.push_back(c.point(TWO_PI * i / n, v));
    return poly(pts);
}

static void test_full_cylinder_gridded() {
    auto cyl = std::make_shared<CylinderSurface>(Frame::from_axis_ref({0, 0, 0}, {0, 0, 1}, {1, 0, 0}), 5.0);
    FaceSurfaceN f;
    f.surface = cyl;
    f.same_sense = true;
    // two full-circle bounds (bottom v=0, top v=8): zero UV area -> gridded path (1c)
    f.bounds.push_back({circle_loop(*cyl, 0.0, 48), true});
    f.bounds.push_back({circle_loop(*cyl, 8.0, 48), true});
    TessMesh m;
    TessParams tp;
    tp.deflection = 0.02;
    CHECK(tessellate_face(f, tp, m), "full cylinder tessellates (gridded)");
    double analytic = TWO_PI * 5.0 * 8.0;
    CHECK(total_area(m) > 0.99 * analytic && total_area(m) < 1.001 * analytic, "full cylinder lateral area ~ 2*pi*r*h");
    bool on = true;
    for (size_t i = 0; i < m.positions.size(); i += 3) {
        double rho = std::sqrt(m.positions[i] * m.positions[i] + m.positions[i + 1] * m.positions[i + 1]);
        if (!close(rho, 5.0, 1e-3))
            on = false;
    }
    CHECK(on, "full cylinder verts on radius");
}

static void test_full_sphere_gridded() {
    auto sph = std::make_shared<SphereSurface>(Frame::from_axis_ref({0, 0, 0}, {0, 0, 1}, {1, 0, 0}), 5.0);
    // seam meridian loop (u=0): out-and-back -> zero UV area -> gridded path
    std::vector<Vec3> seam;
    const int N = 24;
    for (int i = 0; i <= N; ++i)
        seam.push_back(sph->point(0.0, -PI / 2 + PI * i / N));
    for (int i = N - 1; i >= 1; --i)
        seam.push_back(sph->point(0.0, -PI / 2 + PI * i / N));
    FaceSurfaceN f;
    f.surface = sph;
    f.same_sense = true;
    f.bounds.push_back({poly(seam), true});
    TessMesh m;
    TessParams tp;
    tp.deflection = 0.02;
    CHECK(tessellate_face(f, tp, m), "full sphere tessellates (gridded)");
    double analytic = 4.0 * PI * 25.0;
    CHECK(total_area(m) > 0.98 * analytic && total_area(m) < 1.001 * analytic, "full sphere area ~ 4*pi*r^2");
    bool on = true;
    for (size_t i = 0; i < m.positions.size(); i += 3) {
        double rr = std::sqrt(m.positions[i] * m.positions[i] + m.positions[i + 1] * m.positions[i + 1] +
                              m.positions[i + 2] * m.positions[i + 2]);
        if (!close(rr, 5.0, 2e-2))
            on = false;
    }
    CHECK(on, "full sphere verts on radius");
}

static void test_doc_grouping() {
    NgeomDoc doc;
    auto plane = std::make_shared<PlaneSurface>(Frame::from_axis_ref({0, 0, 0}, {0, 0, 1}, {1, 0, 0}));
    for (int k = 0; k < 2; ++k) {
        auto fs = std::make_shared<FaceSurfaceN>();
        fs->surface = plane;
        fs->same_sense = true;
        fs->bounds.push_back({poly({{0, 0, 0}, {2, 0, 0}, {2, 2, 0}, {0, 2, 0}}), true});
        NgeomRoot root;
        root.id = (k == 0) ? "a" : "b";
        root.faces.push_back(fs);
        doc.roots.push_back(root);
    }
    TessMesh m = tessellate_doc(doc, TessParams{});
    CHECK(m.groups.size() == 2 && m.groups[0].id == "a" && m.groups[1].id == "b", "doc groups per root");
    CHECK(m.groups[0].index_count == 6 && m.groups[1].index_count == 6, "each square = 2 tris");
}

static std::shared_ptr<LoopN> cone_circle_loop(const ConeSurface &c, double v, int n) {
    std::vector<Vec3> pts;
    for (int i = 0; i < n; ++i)
        pts.push_back(c.point(TWO_PI * i / n, v));
    return poly(pts);
}

// Guards the cone AXIAL-v parameterization (step2glb geom.rs): point(u,v).z == v,
// radius_at(v) == r0 + v*tan(a), apex == -r0/tan(a). The previous SLANT-v parameterization
// (z = v*cos(a), radius = r0 + v*sin(a), apex = -r0/sin(a)) over-sampled cones; the cone SHAPE
// is identical under both, so we assert the parameterization directly, plus a faithful frustum.
static void test_cone_axial_v_parameterization() {
    const double a = PI / 6.0; // 30 deg
    const double tan_a = std::tan(a), r0 = 5.0;
    auto cone = std::make_shared<ConeSurface>(Frame::from_axis_ref({0, 0, 0}, {0, 0, 1}, {1, 0, 0}), r0, a);

    Vec3 p = cone->point(0.0, 8.0);
    CHECK(close(p.z, 8.0, 1e-9), "cone point(u,v).z == v (axial-v, not v*cos(a))");
    CHECK(close(std::sqrt(p.x * p.x + p.y * p.y), r0 + 8.0 * tan_a, 1e-9), "cone radius_at(v) == r0 + v*tan(a)");
    auto caps = cone->v_caps();
    CHECK(caps && close(caps->first, -r0 / tan_a, 1e-6), "cone apex == -r0/tan(a)");

    // and a full frustum (z in [0,8]) tessellates faithfully to the analytic lateral area
    FaceSurfaceN f;
    f.surface = cone;
    f.same_sense = true;
    f.bounds.push_back({cone_circle_loop(*cone, 0.0, 48), true});
    f.bounds.push_back({cone_circle_loop(*cone, 8.0, 48), true});
    TessMesh m;
    TessParams tp;
    tp.deflection = 0.02;
    CHECK(tessellate_face(f, tp, m), "cone frustum tessellates");
    const double r1 = r0 + 8.0 * tan_a;
    const double slant = std::sqrt((r1 - r0) * (r1 - r0) + 8.0 * 8.0);
    const double analytic = PI * (r0 + r1) * slant; // frustum lateral area
    CHECK(total_area(m) > 0.99 * analytic && total_area(m) < 1.01 * analytic,
          "cone frustum lateral area ~ pi*(r0+r1)*slant");
    bool on = true;
    for (size_t i = 0; i < m.positions.size(); i += 3) {
        double z = m.positions[i + 2];
        double rho = std::sqrt(m.positions[i] * m.positions[i] + m.positions[i + 1] * m.positions[i + 1]);
        if (!close(rho, r0 + z * tan_a, 2e-2))
            on = false;
    }
    CHECK(on, "cone verts satisfy axial-v radius = r0 + z*tan(a)");
}

// Guards the apex-terminated cone: a cone bounded by a SINGLE full-circle loop at constant v, closing
// to its apex on the far side (r0 == 0). The loop has zero v-extent, which the periodic-winding path
// used to reject (vmax-vmin > 0), silently DROPPING the whole cone to zero triangles. It must now
// close the winding to the finite v-cap (the apex) and mesh the full cone. This is the trimmed-conical
// drop class the native path was losing (hundreds of faces per conical-head model).
static void test_cone_apex_single_loop() {
    const double a = PI / 6.0;                  // 30 deg
    const double tan_a = std::tan(a), r0 = 0.0; // apex at v = 0
    const double vtop = 8.0;
    auto cone = std::make_shared<ConeSurface>(Frame::from_axis_ref({0, 0, 0}, {0, 0, 1}, {1, 0, 0}), r0, a);
    // Both orientations that route to the winding path (interior "above" the flat loop) used to drop.
    for (bool same_sense : {true, false})
        for (bool ccw : {true, false}) {
            std::vector<Vec3> pts;
            const int N = 240; // fine like a real deflection-sampled circle edge
            for (int i = 0; i < N; ++i) {
                double u = TWO_PI * i / N;
                pts.push_back(cone->point(ccw ? u : -u, vtop));
            }
            FaceSurfaceN f;
            f.surface = cone;
            f.same_sense = same_sense;
            f.bounds.push_back({poly(pts), true});
            reset_tess_face_stats();
            TessMesh m;
            TessParams tp;
            tp.deflection = 0.02;
            CHECK(tessellate_face(f, tp, m), "apex cone tessellates");
            CHECK(tess_dropped_faces() == 0, "apex cone not dropped");
            CHECK(m.indices.size() > 0, "apex cone produced triangles");
            const double r1 = r0 + vtop * tan_a;
            const double slant = std::sqrt(r1 * r1 + vtop * vtop);
            const double analytic = PI * r1 * slant; // full cone lateral area
            CHECK(total_area(m) > 0.97 * analytic && total_area(m) < 1.03 * analytic,
                  "apex cone lateral area ~ pi*r*slant");
        }
    // per-surface-type drop breakdown: a genuinely un-meshable face (a collapsed loop on a plane, which
    // has no v-cap to recover to) increments the "plane" bucket, and the sum matches tess_dropped_faces.
    {
        reset_tess_face_stats();
        auto plane = std::make_shared<PlaneSurface>(Frame::from_axis_ref({0, 0, 0}, {0, 0, 1}, {1, 0, 0}));
        FaceSurfaceN f;
        f.surface = plane;
        f.same_sense = true;
        f.bounds.push_back({poly({{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}), true}); // degenerate loop
        TessMesh m;
        TessParams tp;
        tessellate_face(f, tp, m);
        auto by = tess_dropped_by_surface();
        std::uint64_t sum = 0;
        for (auto &kv : by)
            sum += kv.second;
        CHECK(sum == tess_dropped_faces(), "drop_by_surface sums to dropped_faces");
    }
}

// Guards the B-spline edge boundary fix: an edge whose geometry is a B-spline and which carries
// NO trim params must be sampled over the curve's FULL natural domain (then aligned to the edge
// vertices), NOT collapsed to a 2-point straight chord. (The collapse was the dominant ~2x density
// gap vs step2glb.)
static void test_bspline_edge_samples_natural_domain() {
    // degree-3 clamped B-spline, 5 control points (curvy) -> unique knots [0,0.5,1] mults [4,1,4]
    std::vector<Vec3> cps = {{0, 0, 0}, {2, 4, 0}, {5, 4, 0}, {8, -2, 0}, {10, 1, 0}};
    auto bsp = std::make_shared<BSplineCurve>(3, cps, std::vector<double>{0.0, 0.5, 1.0}, std::vector<int>{4, 1, 4},
                                              std::vector<double>{}, false);
    double lo, hi, per;
    bool periodic;
    bsp->range(lo, hi, periodic, per);

    OrientedEdgeN e;
    e.geometry = bsp;
    e.has_params = false; // exporters often omit trim params; the fix must NOT bail to a chord
    e.same_sense = true;
    e.orientation = true;
    e.start = e.e_start = bsp->point(lo);
    e.end = e.e_end = bsp->point(hi);

    auto pts = e.discretize(0.05, 0.349);
    CHECK(pts.size() > 8, "B-spline edge sampled over its natural domain (dense, not a 2-pt chord)");
    CHECK((pts.front() - e.start).norm() < 1e-6 && (pts.back() - e.end).norm() < 1e-6,
          "B-spline edge endpoints snapped to the topological vertices");
    // the polyline follows the curve, so it is materially longer than the straight start->end chord
    double plen = 0.0;
    for (size_t i = 1; i < pts.size(); ++i)
        plen += (pts[i] - pts[i - 1]).norm();
    CHECK(plen > 1.2 * (e.end - e.start).norm(), "B-spline edge polyline follows the curve, not a chord");
}

// A CLOSED B-spline edge (full NURBS circle, start vertex == end vertex) carries its direction
// ONLY in same_sense/orientation — the endpoint-distance orientation test is a tie there. Regression
// for the audit fe84a414 dropped-face family: a closed NURBS tube (9-pt rational circle x linear v)
// bounded by seam + two full-circle edges, the top one ORIENTED_EDGE .F., silently kept the natural
// direction, the single loop unwound to |w| = 2 and the whole face was dropped
// (tessellate_periodic_winding requires |w| == 1).
static void test_closed_bspline_edge_reversal_and_tube() {
    const double r = 15.0, h = 3.0, w = std::sqrt(2.0) / 2.0;
    auto circle_cps = [&](double z) {
        return std::vector<Vec3>{{r, 0, z},   {r, r, z},  {0, r, z},  {-r, r, z}, {-r, 0, z},
                                 {-r, -r, z}, {0, -r, z}, {r, -r, z}, {r, 0, z}};
    };
    const std::vector<double> cknots = {0, 0.25, 0.5, 0.75, 1.0};
    const std::vector<int> cmults = {3, 2, 2, 2, 3};
    const std::vector<double> cweights = {1, w, 1, w, 1, w, 1, w, 1};

    // 1) Unit: a reversed (.F.) closed edge must discretize with the OPPOSITE winding.
    auto c0 = std::make_shared<BSplineCurve>(2, circle_cps(0.0), cknots, cmults, cweights, true);
    OrientedEdgeN fwd;
    fwd.geometry = c0;
    fwd.has_params = false;
    fwd.same_sense = true;
    fwd.orientation = true;
    fwd.start = fwd.end = fwd.e_start = fwd.e_end = Vec3{r, 0, 0};
    OrientedEdgeN rev = fwd;
    rev.orientation = false;
    auto signed_area_z = [](const std::vector<Vec3> &p) {
        double a = 0;
        for (size_t i = 0; i + 1 < p.size(); ++i)
            a += p[i].x * p[i + 1].y - p[i + 1].x * p[i].y;
        return 0.5 * a;
    };
    auto pf = fwd.discretize(0.5, 0.349);
    auto pr = rev.discretize(0.5, 0.349);
    CHECK(pf.size() >= 8 && pr.size() >= 8, "closed B-spline edge discretizes densely");
    CHECK(signed_area_z(pf) > 0.5 * 3.14159 * r * r,
          "forward closed B-spline edge winds the curve's natural (CCW) way");
    CHECK(signed_area_z(pr) < -0.5 * 3.14159 * r * r,
          "ORIENTED_EDGE .F. reverses a closed B-spline edge (direction from flags, not endpoints)");

    // 2) Face: the full tube (seam .F. + circle@0 .T. + seam .T. + circle@h .F. — the P400/Arestor
    //    topology) must tessellate with ~the analytic lateral area, not drop.
    auto surf = std::make_shared<BSplineSurface>();
    surf->u_degree = 2;
    surf->v_degree = 1;
    surf->nu = 9;
    surf->nv = 2;
    surf->u_closed = true;
    for (const Vec3 &p : circle_cps(0.0)) {
        surf->ctrl.push_back(p);             // iv=0
        surf->ctrl.push_back({p.x, p.y, h}); // iv=1
    }
    for (double wi : cweights) {
        surf->weights.push_back(wi);
        surf->weights.push_back(wi);
    }
    surf->Uu = {0, 0, 0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1, 1, 1};
    surf->Uv = {0, 0, 1, 1};

    auto ch = std::make_shared<BSplineCurve>(2, circle_cps(h), cknots, cmults, cweights, true);
    OrientedEdgeN seam; // LINE -> null geometry: straight through the endpoints
    seam.geometry = nullptr;
    seam.same_sense = true;
    seam.orientation = true;
    seam.e_start = Vec3{r, 0, 0};
    seam.e_end = Vec3{r, 0, h};
    seam.start = seam.e_start;
    seam.end = seam.e_end;
    OrientedEdgeN seam_rev = seam;
    seam_rev.orientation = false;
    seam_rev.start = seam.e_end;
    seam_rev.end = seam.e_start;
    OrientedEdgeN circ0 = fwd; // closed circle at z=0, forward
    OrientedEdgeN circh;       // closed circle at z=h, REVERSED
    circh.geometry = ch;
    circh.has_params = false;
    circh.same_sense = true;
    circh.orientation = false;
    circh.start = circh.end = circh.e_start = circh.e_end = Vec3{r, 0, h};

    auto lp = std::make_shared<LoopN>();
    lp->edges = {seam_rev, circ0, seam, circh};
    FaceSurfaceN face;
    face.surface = surf;
    face.same_sense = true;
    face.bounds.push_back({lp, true});

    TessParams tp;
    tp.deflection = 0.5;
    tp.max_angle = 0.175;
    TessMesh m;
    bool ok = tessellate_face(face, tp, m);
    CHECK(ok && m.indices.size() >= 3, "closed NURBS tube face tessellates (was dropped at |w|=2)");
    double area = total_area(m);
    double expect = 2.0 * 3.14159265358979 * r * h;
    CHECK(close(area, expect, 0.05 * expect), "closed NURBS tube area ~ 2*pi*r*h");
}

// triangulate_polygon_cdt: exact input vertex set, CCW triangles, area preserved, fail-soft errors.
static void test_polygon_cdt() {
    using P = std::vector<std::array<double, 2>>;
    auto area_ccw = [](const CdtPolyTriangulation &r, bool &all_ccw) {
        double a = 0;
        all_ccw = true;
        for (const auto &t : r.tris) {
            const auto &p = r.verts[t[0]], &q = r.verts[t[1]], &s = r.verts[t[2]];
            double c = 0.5 * ((q[0] - p[0]) * (s[1] - p[1]) - (q[1] - p[1]) * (s[0] - p[0]));
            all_ccw = all_ccw && c > 0;
            a += c;
        }
        return a;
    };
    // L-shape, wound CW, with an explicit closing point
    P l = {{0, 3}, {1, 3}, {1, 1}, {4, 1}, {4, 0}, {0, 0}, {0, 3}};
    auto r = triangulate_polygon_cdt({l});
    bool ccw = false;
    CHECK(r.ok, "cdt L-shape ok");
    CHECK(r.verts.size() == 6 && r.tris.size() == 4, "cdt L-shape: 6 verts (closing dropped), 4 tris");
    for (size_t i = 0; i < r.verts.size() && i < 6; ++i)
        CHECK(r.verts[i] == l[i], "cdt L-shape: verts in input order");
    CHECK(close(area_ccw(r, ccw), 6.0, 1e-12) && ccw, "cdt L-shape: area 6, all CCW");

    P outer = {{0, 0}, {10, 0}, {10, 10}, {0, 10}};
    P hole = {{4, 4}, {6, 4}, {6, 6}, {4, 6}};
    r = triangulate_polygon_cdt({outer, hole});
    CHECK(r.ok && r.verts.size() == 8 && r.tris.size() == 8, "cdt square+hole: 8 verts, 8 tris");
    CHECK(close(area_ccw(r, ccw), 96.0, 1e-12) && ccw, "cdt square+hole: area 96, all CCW");

    CHECK(!triangulate_polygon_cdt({P{{0, 0}, {1, 0}}}).ok, "cdt: <3 points fails");
    CHECK(!triangulate_polygon_cdt({P{{0, 0}, {1, 0}, {2, 0}}}).ok, "cdt: collinear fails");
    auto bow = triangulate_polygon_cdt({P{{0, 0}, {1, 1}, {1, 0}, {0, 1}}});
    CHECK(!bow.ok && !bow.error.empty(), "cdt: self-intersecting fails with a message");
}

// ---- swept and revolved solids: closed, outward and with a wall round every hole -------------

using Ring = std::vector<Vec3>;

static Ring rect_ring(double cx, double cy, double w, double h, bool ccw = true) {
    Ring r = {{cx - w / 2, cy - h / 2, 0},
              {cx + w / 2, cy - h / 2, 0},
              {cx + w / 2, cy + h / 2, 0},
              {cx - w / 2, cy + h / 2, 0}};
    if (!ccw)
        std::reverse(r.begin(), r.end());
    return r;
}

static double ring_area_abs(const Ring &r) {
    double a = 0;
    for (size_t i = 0; i < r.size(); ++i) {
        const Vec3 &p = r[i], &q = r[(i + 1) % r.size()];
        a += p.x * q.y - q.x * p.y;
    }
    return std::abs(a) * 0.5;
}

// A profile face of the rings as they are given: nothing puts the outline first or turns a hole.
static std::shared_ptr<FaceSurfaceN> raw_profile(const std::vector<Ring> &rings) {
    auto f = std::make_shared<FaceSurfaceN>();
    f->surface = std::make_shared<PlaneSurface>(Frame{});
    f->same_sense = true;
    for (const Ring &r : rings)
        f->bounds.push_back({poly(r), true});
    return f;
}

struct SolidCheck {
    double volume = 0; // signed: negative when the triangles face inward
    size_t open = 0;   // edges whose two directions are not used equally often
};

// Volume about the first vertex, and the edges matched by POSITION (vertices within `tol` are one).
static SolidCheck check_mesh(const TessMesh &m, double tol = 1e-4) {
    SolidCheck out;
    auto V = [&](uint32_t k) { return Vec3{m.positions[k * 3], m.positions[k * 3 + 1], m.positions[k * 3 + 2]}; };
    std::vector<Vec3> pts;
    std::vector<size_t> id(m.positions.size() / 3);
    for (size_t k = 0; k < id.size(); ++k) {
        const Vec3 p = V((uint32_t) k);
        size_t j = 0;
        while (j < pts.size() && (pts[j] - p).norm() > tol)
            ++j;
        if (j == pts.size())
            pts.push_back(p);
        id[k] = j;
    }
    std::map<std::pair<size_t, size_t>, int> edges; // +1 one way, -1 the other
    for (size_t i = 0; i + 2 < m.indices.size(); i += 3) {
        const uint32_t *t = &m.indices[i];
        const Vec3 o = pts[0], a = V(t[0]) - o, b = V(t[1]) - o, c = V(t[2]) - o;
        out.volume += a.dot(b.cross(c)) / 6.0;
        for (int e = 0; e < 3; ++e) {
            const size_t u = id[t[e]], v = id[t[(e + 1) % 3]];
            if (u != v)
                edges[{std::min(u, v), std::max(u, v)}] += u < v ? 1 : -1;
        }
    }
    for (const auto &kv : edges)
        out.open += std::abs(kv.second);
    return out;
}

static TessMesh mesh_sweep(const std::shared_ptr<SweepN> &sw) {
    NgeomDoc doc;
    NgeomRoot root;
    root.id = "s";
    root.sweep = sw;
    doc.roots.push_back(root);
    return tessellate_doc(doc, TessParams{});
}

static TessMesh mesh_revolve(const std::vector<Ring> &rings, double angle, double deflection = 0.001) {
    NgeomDoc doc;
    NgeomRoot root;
    root.id = "r";
    root.revolve = std::make_shared<RevolveN>();
    root.revolve->profile = raw_profile(rings);
    root.revolve->axis_dir = {0, 1, 0};
    root.revolve->angle = angle;
    doc.roots.push_back(root);
    TessParams tp;
    tp.deflection = deflection;
    return tessellate_doc(doc, tp);
}

// The rings swept `len` along z from `at`. A left-handed station frame (dir_x x dir_y against the
// path) turns the solid inside out just as a clockwise outline does.
static std::shared_ptr<SweepN> straight_sweep(const std::vector<Ring> &rings, double len, bool left_handed = false,
                                              Vec3 at = {0, 0, 0}) {
    auto sw = std::make_shared<SweepN>();
    sw->profile = raw_profile(rings);
    sw->origin = {at, at + Vec3{0, 0, len}};
    sw->dir_x = {{1, 0, 0}, {1, 0, 0}};
    const Vec3 y{0, left_handed ? -1.0 : 1.0, 0};
    sw->dir_y = {y, y};
    return sw;
}

static void expect_solid(const TessMesh &m, double volume, double rel, const std::string &what) {
    const SolidCheck c = check_mesh(m);
    if (!close(c.volume, volume, rel * volume) || c.open != 0) {
        std::printf("FAIL: %s: volume %.4f (expected %.4f), %zu open edges\n", what.c_str(), c.volume, volume, c.open);
        ++g_fail;
    }
}

static void test_swept_annulus_has_an_inner_wall() {
    const double ro = 0.5, ri = 0.2;
    const TessMesh m = mesh_sweep(make_swept_disk({{0, 0, 0}, {0, 0, 1}}, ro, ri));
    expect_solid(m, ring_area_abs(sweep_circle_poly(ro)) - ring_area_abs(sweep_circle_poly(ri)), 1e-5, "swept annulus");
    // the wall round the hole is there and its triangles face the axis, the outer ones face away
    double inner = 0, outer = 0;
    bool facing = true;
    for (size_t i = 0; i + 2 < m.indices.size(); i += 3) {
        auto V = [&](uint32_t k) { return Vec3{m.positions[k * 3], m.positions[k * 3 + 1], m.positions[k * 3 + 2]}; };
        const Vec3 a = V(m.indices[i]), b = V(m.indices[i + 1]), c = V(m.indices[i + 2]);
        const Vec3 n = (b - a).cross(c - a);
        if (std::abs(n.z) > 1e-6 * n.norm())
            continue; // an end cap
        const bool hole = std::hypot(a.x, a.y) < 0.5 * (ro + ri);
        (hole ? inner : outer) += 0.5 * n.norm();
        facing = facing && (n.x * a.x + n.y * a.y > 0.0) != hole;
    }
    CHECK(close(inner, TWO_PI * ri, 0.02 * TWO_PI * ri), "swept annulus: inner wall area ~ 2*pi*ri*l");
    CHECK(close(outer, TWO_PI * ro, 0.02 * TWO_PI * ro), "swept annulus: outer wall area ~ 2*pi*ro*l");
    CHECK(facing, "swept annulus: the inner wall faces the axis, the outer one away from it");
}

static void test_swept_annulus_on_a_bent_path() {
    std::vector<Vec3> path = {{1, 0, 0}};
    for (int k = 0; k <= 8; ++k)
        path.push_back({2 - std::cos(PI / 16 * k), 0, 3 + std::sin(PI / 16 * k)});
    path.push_back({5, 0, 4});
    const double full = check_mesh(mesh_sweep(make_swept_disk(path, 0.1, 0.0))).volume;
    const double bore = check_mesh(mesh_sweep(make_swept_disk(path, 0.06, 0.0))).volume;
    expect_solid(mesh_sweep(make_swept_disk(path, 0.1, 0.06)), full - bore, 1e-4, "annulus swept along a bend");
}

// Either direction of the outline, of each hole and of the station frames, the outline first or last.
static void test_hollow_sections_whichever_way_the_loops_run() {
    const double R = 1.5;
    for (int bits = 0; bits < 32; ++bits) {
        const bool first = bits & 8, left = bits & 16;
        const std::vector<Ring> one = {rect_ring(R, 0, 1, 1, bits & 1), rect_ring(R, 0, 0.5, 0.5, bits & 2)};
        std::vector<Ring> two = {rect_ring(R, 0, 1, 1, bits & 1), rect_ring(R - 0.25, 0, 0.2, 0.6, bits & 2),
                                 rect_ring(R + 0.2, 0.1, 0.3, 0.4, bits & 4)};
        if (first)
            std::rotate(two.begin(), two.begin() + 1, two.end()); // a hole stands first
        const std::string tag = " (directions " + std::to_string(bits) + ")";
        if (!(bits & 12))
            expect_solid(mesh_sweep(straight_sweep(one, 1.0, left)), 0.75, 1e-5, "swept square with a hole" + tag);
        expect_solid(mesh_sweep(straight_sweep(two, 1.0, left)), 1.0 - 0.12 - 0.12, 1e-5, "swept, two holes" + tag);
        if (left)
            continue;
        const double two_moment = R - 0.12 * (R - 0.25) - 0.12 * (R + 0.2); // area times centroid radius
        for (double ang : {PI, 2 * PI}) {
            const std::string turn = ang > 4 ? ", full turn" : ", half turn";
            if (!(bits & 12))
                expect_solid(mesh_revolve(one, ang), 0.75 * R * ang, 5e-3, "revolved square with a hole" + turn + tag);
            expect_solid(mesh_revolve(two, ang), two_moment * ang, 5e-3, "revolved, two holes" + turn + tag);
        }
    }
}

static void test_sweep_is_turned_outward() {
    for (bool ccw : {true, false})
        for (bool left : {true, false}) {
            const std::vector<Ring> sq = {rect_ring(0, 0, 1, 1, ccw)};
            expect_solid(mesh_sweep(straight_sweep(sq, 1.0, left)), 1.0, 1e-6,
                         ccw ? "swept square, ccw" : "swept square, cw");
        }
}

// The mesher takes its normals from the profile's direction, so a curve that runs backwards in a chain has to give the
// direction at its own place, not at the one as far from the other end. (Welding would work them out again.)
static void test_normals_of_a_chained_profile() {
    const auto circle = std::make_shared<CircleCurve>(Frame{}, 1.0);
    const auto arc = std::make_shared<TrimmedCurve>(circle, 0.0, PI / 2, true);
    std::vector<Vec3> low, wall;
    for (int i = 0; i <= 12; ++i)
        low.push_back(circle->point(PI / 2 * i / 12));
    wall = low;
    for (int i = 12; i >= 0; --i)
        wall.push_back(low[i] + Vec3{0, 0, 2});
    for (const auto &seg : {CompositeCurveN::Seg{circle, true}, {arc, true}, {arc, false}}) {
        FaceSurfaceN f;
        const auto chain = std::make_shared<CompositeCurveN>(std::vector<CompositeCurveN::Seg>{seg});
        f.surface = std::make_shared<LinearExtrusionSurface>(chain, Vec3{0, 0, 1}, 2.0);
        f.same_sense = seg.same_sense;
        f.bounds.push_back({poly(wall), true});
        TessMesh m;
        CHECK(tessellate_face(f, TessParams{}, m), "a chained profile tessellates");
        CHECK(close(total_area(m), PI, 0.02), "the area of a quarter of a cylinder wall");
        double least = 1;
        for (size_t i = 0; i + 2 < m.positions.size(); i += 3)
            least = std::min<double>(least, m.positions[i] * m.normals[i] + m.positions[i + 1] * m.normals[i + 1]);
        CHECK(least > 0.99, "its normals point away from the axis");
    }
}

// A straight piece of a profile that counts how often it is worked out.
struct CountedLine : LineCurve {
    long &count;
    CountedLine(const Vec3 &p, const Vec3 &d, long &c) : LineCurve(p, d), count(c) {}
    Vec3 point(double t) const override {
        ++count;
        return LineCurve::point(t);
    }
};

// How often the curves of a pushed zigzag of `n` lines are worked out for one face, for each of them. Of its outline
// the points from `first` on (as a part of all) lie beside the surface.
static double work_per_curve(int n, double first) {
    long count = 0;
    std::vector<CompositeCurveN::Seg> segs;
    std::vector<Vec3> wall;
    for (int i = 0; i <= n; ++i)
        wall.push_back({(double) i, 0.5 * (i % 2), 0});
    for (int i = 0; i < n; ++i)
        segs.push_back({std::make_shared<CountedLine>(wall[i], wall[i + 1] - wall[i], count), true});
    for (int i = n; i >= 0; --i)
        wall.push_back(wall[i] + Vec3{0, 0, 2});
    for (size_t i = (size_t) (first * (double) wall.size()); i < wall.size(); ++i)
        wall[i].y += 7;
    FaceSurfaceN f;
    f.surface = std::make_shared<LinearExtrusionSurface>(std::make_shared<CompositeCurveN>(std::move(segs)),
                                                         Vec3{0, 0, 1}, 2.0);
    f.bounds.push_back({poly(wall), true});
    TessMesh m;
    TessParams tp;
    tp.deflection = 0.01;
    tessellate_face(f, tp, m);
    CHECK(m.indices.empty(), "an outline off the surface gives no triangles");
    return (double) count / n;
}

// Points that have no place on a long chain must not cost a look at all of it each.
static void test_an_outline_off_a_long_chain_takes_time_by_its_length() {
    for (const double first : {0.0, 0.5}) {
        const double some = work_per_curve(200, first), many = work_per_curve(1600, first);
        if (many > 1.5 * some)
            std::printf("  a curve is worked out %.0f times in 200, %.0f times in 1600\n", some, many);
        CHECK(many <= 1.5 * some, "the work for a curve doesn't grow with their number");
    }
}

int main() {
    test_an_outline_off_a_long_chain_takes_time_by_its_length();
    test_normals_of_a_chained_profile();
    test_polygon_cdt();
    test_closed_bspline_edge_reversal_and_tube();
    test_plane_square_with_hole();
    test_plane_same_sense_false_flips_normal();
    test_cylinder_patch();
    test_refinement_smooths_curved_face();
    test_full_cylinder_gridded();
    test_full_sphere_gridded();
    test_cone_axial_v_parameterization();
    test_cone_apex_single_loop();
    test_bspline_edge_samples_natural_domain();
    test_doc_grouping();
    test_swept_annulus_has_an_inner_wall();
    test_swept_annulus_on_a_bent_path();
    test_hollow_sections_whichever_way_the_loops_run();
    test_sweep_is_turned_outward();
    if (g_fail == 0)
        std::printf("ngeom tessellate: ALL PASS\n");
    else
        std::printf("ngeom tessellate: %d FAILURES\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
