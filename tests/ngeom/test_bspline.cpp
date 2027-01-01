// Standalone unit test for NGEOM B-spline + swept surface evaluation (no OCC).
// Build: g++ -std=c++20 -I src/geom/neutral tests/ngeom/test_bspline.cpp -o /tmp/ngeom_bs
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>

#include "ngeom_bspline.h"

using namespace adacpp::ngeom;

static int g_fail = 0;
#define CHECK(cond, msg)                                                                                               \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            std::printf("FAIL: %s  (%s:%d)\n", msg, __FILE__, __LINE__);                                               \
            ++g_fail;                                                                                                  \
        }                                                                                                              \
    } while (0)

static bool close(double a, double b, double tol = 1e-7) {
    return std::abs(a - b) <= tol;
}
static bool vclose(const Vec3 &a, const Vec3 &b, double tol = 1e-6) {
    return (a - b).norm() <= tol;
}

static void test_linear_bspline_curve_is_polyline() {
    // degree 1 -> the curve IS its control polygon
    std::vector<Vec3> cp{{0, 0, 0}, {1, 0, 0}, {2, 1, 0}};
    BSplineCurve c(1, cp, {0, 1, 2}, {2, 1, 2}, {}, false);
    CHECK(vclose(c.point(0.0), cp[0]), "lin bspline t=0 -> cp0");
    CHECK(vclose(c.point(2.0), cp[2]), "lin bspline t=2 -> cp2");
    CHECK(vclose(c.point(0.5), Vec3{0.5, 0, 0}), "lin bspline midpoint");
    CHECK(vclose(c.point(1.5), Vec3{1.5, 0.5, 0}), "lin bspline mid 2nd span");
}

static void test_rational_quarter_circle() {
    // standard NURBS unit quarter circle: deg 2, weights {1, 1/sqrt2, 1}, knots [0,0,0,1,1,1]
    std::vector<Vec3> cp{{1, 0, 0}, {1, 1, 0}, {0, 1, 0}};
    double w = std::sqrt(0.5);
    BSplineCurve c(2, cp, {0, 1}, {3, 3}, {1, w, 1}, false);
    CHECK(vclose(c.point(0.0), Vec3{1, 0, 0}), "qcirc t=0");
    CHECK(vclose(c.point(1.0), Vec3{0, 1, 0}), "qcirc t=1");
    bool on = true;
    for (int i = 0; i <= 10; ++i) {
        double t = i / 10.0;
        if (!close(c.point(t).norm(), 1.0, 1e-9))
            on = false;
    }
    CHECK(on, "qcirc points on unit circle (rational de Boor)");
    CHECK(vclose(c.point(0.5), Vec3{std::sqrt(0.5), std::sqrt(0.5), 0}, 1e-9), "qcirc midpoint = 45deg");
}

static BSplineSurface make_bilinear() {
    BSplineSurface s;
    s.u_degree = s.v_degree = 1;
    s.nu = s.nv = 2;
    // row-major iu*nv+iv: (u0v0)(u0v1)(u1v0)(u1v1); raise one corner -> non-planar bilinear
    s.ctrl = {{0, 0, 0}, {0, 1, 0}, {1, 0, 0}, {1, 1, 1}};
    s.Uu = bspline_detail::expand_knots({0, 1}, {2, 2});
    s.Uv = bspline_detail::expand_knots({0, 1}, {2, 2});
    return s;
}

static void test_bilinear_surface() {
    BSplineSurface s = make_bilinear();
    CHECK(vclose(s.point(0, 0), Vec3{0, 0, 0}), "bilinear corner 00");
    CHECK(vclose(s.point(1, 0), Vec3{1, 0, 0}), "bilinear corner 10");
    CHECK(vclose(s.point(1, 1), Vec3{1, 1, 1}), "bilinear corner 11");
    CHECK(vclose(s.point(0.5, 0.5), Vec3{0.5, 0.5, 0.25}), "bilinear center");
    // uv roundtrip via Newton
    Vec3 p = s.point(0.3, 0.7);
    double u, v;
    CHECK(s.uv(p, std::nan(""), std::nan(""), u, v) && close(u, 0.3, 1e-5) && close(v, 0.7, 1e-5),
          "bilinear uv roundtrip (newton + grid seed)");
}

static void test_rational_bspline_surface_is_cylinder() {
    // sweep the rational quarter circle (in xy) along z -> a quarter cylinder; check radius.
    // build a 3x2 rational surface: u = circle (deg2, 3 ctrl), v = line (deg1, 2 ctrl, z 0..5)
    BSplineSurface s;
    s.u_degree = 2;
    s.v_degree = 1;
    s.nu = 3;
    s.nv = 2;
    double w = std::sqrt(0.5);
    // ctrl[iu*nv+iv]
    Vec3 base[3] = {{1, 0, 0}, {1, 1, 0}, {0, 1, 0}};
    s.ctrl = {base[0], base[0] + Vec3{0, 0, 5}, base[1], base[1] + Vec3{0, 0, 5}, base[2], base[2] + Vec3{0, 0, 5}};
    s.weights = {1, 1, w, w, 1, 1};
    s.Uu = bspline_detail::expand_knots({0, 1}, {3, 3});
    s.Uv = bspline_detail::expand_knots({0, 1}, {2, 2});
    bool on = true;
    for (int i = 0; i <= 6; ++i)
        for (int j = 0; j <= 4; ++j) {
            Vec3 p = s.point(i / 6.0, j / 4.0);
            double rho = std::sqrt(p.x * p.x + p.y * p.y);
            if (!close(rho, 1.0, 1e-9))
                on = false;
        }
    CHECK(on, "rational bspline surface quarter-cylinder radius (homogeneous tensor product)");
}

static void test_linear_extrusion() {
    auto line = std::make_shared<LineCurve>(Vec3{2, 0, 0}, Vec3{0, 1, 0}); // x=2, along +y
    LinearExtrusionSurface s(line, Vec3{0, 0, 1}, 10.0);
    CHECK(vclose(s.point(0, 0), Vec3{2, 0, 0}), "extrude base");
    CHECK(vclose(s.point(3, 4), Vec3{2, 3, 4}), "extrude point");
    Vec3 n = s.normal(1, 1);
    CHECK(close(n.norm(), 1.0) && close(n.z, 0.0, 1e-9), "extrude normal perp to dir");
    double u, v;
    Vec3 p = s.point(0.4, 6.0); // u in the profile's [0,1] range, v in [0,depth]
    CHECK(s.uv(p, std::nan(""), std::nan(""), u, v) && close(u, 0.4, 1e-5) && close(v, 6.0, 1e-5),
          "extrude uv roundtrip");
}

static void test_revolution_makes_cylinder() {
    // revolve a vertical line at radius 3 about the z axis -> cylinder of radius 3
    auto line = std::make_shared<LineCurve>(Vec3{3, 0, 0}, Vec3{0, 0, 1}); // param v = height
    RevolutionSurface s(line, Vec3{0, 0, 0}, Vec3{0, 0, 1});
    bool on = true;
    for (int i = 0; i <= 8; ++i)
        for (int j = 0; j <= 4; ++j) {
            Vec3 p = s.point(TWO_PI * i / 8.0, (double) j);
            double rho = std::sqrt(p.x * p.x + p.y * p.y);
            if (!close(rho, 3.0, 1e-9) || !close(p.z, (double) j, 1e-9))
                on = false;
        }
    CHECK(on, "revolution of offset line = cylinder");
    double u, v;
    Vec3 p = s.point(1.0, 0.5); // v in the profile's [0,1] range
    CHECK(s.uv(p, std::nan(""), std::nan(""), u, v) && close(u, 1.0, 1e-4) && close(v, 0.5, 1e-4),
          "revolution uv roundtrip");
}

static void test_chain_runs_through_each_curve() {
    const auto circle = std::make_shared<CircleCurve>(Frame{}, 1.0);
    // a straight line over knots that are far from 0 and 1
    const auto line = make_bspline_curve(1, {{1, 0, 0}, {5, 0, 0}}, {30, 70}, std::vector<long>{2, 2}, nullptr, false);
    const CompositeCurveN chain({{circle, true}, {line, true}, {line, false}, {circle, false}});
    CHECK(vclose(chain.point(0.0625), {0, 1, 0}) && vclose(chain.tangent(0.0625), {-1, 0, 0}), "circle, a quarter in");
    CHECK(vclose(chain.point(0.3125), {2, 0, 0}) && vclose(chain.tangent(0.3125), {1, 0, 0}), "B-spline");
    CHECK(vclose(chain.point(0.5625), {4, 0, 0}) && vclose(chain.tangent(0.5625), {-1, 0, 0}), "B-spline backwards");
    CHECK(vclose(chain.point(0.8125), {0, -1, 0}) && vclose(chain.tangent(0.8125), {-1, 0, 0}), "circle backwards");
}

static void test_places_that_are_no_index() {
    const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
    const auto line = std::make_shared<PolylineCurve>(std::vector<Vec3>{{0, 0, 0}, {1, 0, 0}, {1, 2, 0}});
    const CompositeCurveN chain({{line, true}}), empty({});
    for (const Curve *c : {(const Curve *) line.get(), (const Curve *) &chain}) {
        CHECK(std::isnan(c->point(nan).x) && std::isnan(c->tangent(nan).x), "no point at NaN");
        CHECK(vclose(c->point(-inf), {0, 0, 0}) && vclose(c->point(inf), {1, 2, 0}), "the ends at infinity");
        CHECK(vclose(c->tangent(-inf), {1, 0, 0}) && vclose(c->tangent(inf), {0, 1, 0}), "their directions");
    }
    for (const double t : {0.0, 0.5, 1.0, nan})
        CHECK(vclose(empty.point(t), {0, 0, 0}) && vclose(empty.tangent(t), {1, 0, 0}), "an empty chain");
}

static void test_no_place_on_a_profile_too_large() {
    for (const double bad : {1e200, 1e300}) {
        const auto line = std::make_shared<PolylineCurve>(std::vector<Vec3>{{1, 0, 0}, {bad, 1, 0}, {0, 2, 0}});
        const LinearExtrusionSurface pushed(line, {0, 0, 1}, 2.0);
        const RevolutionSurface turned(line, {0, 0, 0}, {0, 0, 1});
        for (const Surface *s : {(const Surface *) &pushed, (const Surface *) &turned}) {
            double u = 0, v = 0;
            CHECK(!s->uv({1, 1, 0}, std::nan(""), std::nan(""), u, v), "no place on it");
        }
    }
}

// `n` curves side by side: half circles, up and down in turn.
static std::shared_ptr<CompositeCurveN> half_circles(int n) {
    std::vector<CompositeCurveN::Seg> segs;
    for (int i = 0; i < n; ++i) {
        const auto circle =
            std::make_shared<CircleCurve>(Frame::from_axis_ref({2.0 * i + 1, 0, 0}, {0, 0, 1}, {1, 0, 0}), 1.0);
        const bool up = i % 2 == 0;
        segs.push_back({std::make_shared<TrimmedCurve>(circle, up ? 0 : PI, up ? PI : TWO_PI, true), !up});
    }
    return std::make_shared<CompositeCurveN>(std::move(segs));
}

static void test_closer_search_finds_every_place() {
    for (const Vec3 dir : {Vec3{0, 0, 1}, Vec3{0.3, -0.2, 1}}) {
        const auto chain = half_circles(300);
        const LinearExtrusionSurface s(chain, dir, 2.0);
        const auto search = s.closer_search();
        CHECK(search != nullptr, "a long chain has a closer search");
        int wrong = 0;
        for (int i = 0; i <= 3000; ++i) {
            const double at = i / 3000.0;
            double u = 0, v = 0;
            if (!search || !search->uv(s.point(at, 1.5), u, v) || !close(u, at, 1e-6) || !close(v, 1.5, 1e-5))
                ++wrong;
        }
        CHECK(wrong == 0, "each point is found at its own place");
        double u = 7, v = 8;
        CHECK(search && !search->uv({300, 9, 0}, u, v) && u == 7 && v == 8, "a point off the surface has none");
    }
    const auto line = std::make_shared<PolylineCurve>(std::vector<Vec3>{{0, 0, 0}, {1, 1, 0}, {2, 0, 0}});
    CHECK(!LinearExtrusionSurface(line, {0, 0, 1}, 1.0).closer_search(), "a plain profile needs none");
}

// From the middle of a circle every place is as far, so none can be left out, and with a long line in the chain the
// distance says little: only the limit ends the search.
static void test_closer_search_keeps_to_its_limit() {
    const auto circle = std::make_shared<CircleCurve>(Frame{}, 1.0);
    std::vector<CompositeCurveN::Seg> segs;
    for (int i = 0; i < 2000; ++i)
        segs.push_back(
            {std::make_shared<TrimmedCurve>(circle, TWO_PI * i / 2000, TWO_PI * (i + 1) / 2000, true), true});
    segs.push_back({std::make_shared<LineCurve>(Vec3{1, 0, 0}, Vec3{100, 0, 0}), true});
    const LinearExtrusionSurface s(std::make_shared<CompositeCurveN>(std::move(segs)), {0, 0, 1}, 2.0);
    CloserOnProfile search(s);
    double u = 0, v = 0;
    for (int i = 0; i < 100; ++i)
        CHECK(!search.uv({0, 0, 1}, u, v), "the middle is not on the wall");
    CHECK(search.looks() == 100 * CloserOnProfile::MOST_LOOKS, "as many places as the limit allows");
}

int main() {
    test_closer_search_finds_every_place();
    test_closer_search_keeps_to_its_limit();
    test_chain_runs_through_each_curve();
    test_places_that_are_no_index();
    test_no_place_on_a_profile_too_large();
    test_linear_bspline_curve_is_polyline();
    test_rational_quarter_circle();
    test_bilinear_surface();
    test_rational_bspline_surface_is_cylinder();
    test_linear_extrusion();
    test_revolution_makes_cylinder();
    if (g_fail == 0)
        std::printf("ngeom bspline/swept: ALL PASS\n");
    else
        std::printf("ngeom bspline/swept: %d FAILURES\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
