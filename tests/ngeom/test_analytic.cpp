// Standalone unit test for the NGEOM analytic geometry core (no OCC, no nanobind).
// Build: g++ -std=c++20 -I src/geom/neutral tests/ngeom/test_analytic.cpp -o /tmp/ngeom_test
#include <cstdio>
#include <cmath>

#include "ngeom_bspline.h"
#include "ngeom_surfaces.h"
#include "ngeom_topology.h"

using namespace adacpp::ngeom;

static int g_fail = 0;
#define CHECK(cond, msg)                                                                                               \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            std::printf("FAIL: %s  (%s:%d)\n", msg, __FILE__, __LINE__);                                               \
            ++g_fail;                                                                                                  \
        }                                                                                                              \
    } while (0)

static bool close(double a, double b, double tol = 1e-9) {
    return std::abs(a - b) <= tol;
}
static bool vclose(const Vec3 &a, const Vec3 &b, double tol = 1e-7) {
    return (a - b).norm() <= tol;
}

// A non-axis-aligned frame to catch frame bugs.
static Frame tilted() {
    return Frame::from_axis_ref(Vec3{1, 2, 3}, Vec3{1, 1, 1}, Vec3{1, 0, 0});
}

static void test_frame_orthonormal() {
    Frame f = tilted();
    CHECK(close(f.x.norm(), 1.0) && close(f.y.norm(), 1.0) && close(f.z.norm(), 1.0), "frame unit");
    CHECK(close(f.x.dot(f.y), 0.0) && close(f.x.dot(f.z), 0.0) && close(f.y.dot(f.z), 0.0), "frame ortho");
    CHECK(vclose(f.x.cross(f.y), f.z), "frame right-handed");
}

static void test_plane() {
    PlaneSurface s(tilted());
    Vec3 p = s.point(2.5, -1.3);
    double u, v;
    CHECK(s.uv(p, 0, 0, u, v) && close(u, 2.5) && close(v, -1.3), "plane uv roundtrip");
    CHECK(vclose(s.normal(0, 0), tilted().z), "plane normal = z");
}

static void test_cylinder() {
    Frame f = tilted();
    CylinderSurface s(f, 3.0);
    double u0 = 0.7, v0 = 4.2;
    Vec3 p = s.point(u0, v0);
    CHECK(close((p - f.o - f.z * f.z.dot(p - f.o)).norm(), 3.0, 1e-7), "cyl point on radius");
    double u, v;
    CHECK(s.uv(p, 0, 0, u, v) && close(u, u0, 1e-7) && close(v, v0, 1e-7), "cyl uv roundtrip");
    // normal is radial, unit, perpendicular to axis
    Vec3 n = s.normal(u0, v0);
    CHECK(close(n.norm(), 1.0) && close(n.dot(f.z), 0.0, 1e-9), "cyl normal radial unit");
    // normal points outward from the axis through the point
    Vec3 radial = (p - f.o) - f.z * f.z.dot(p - f.o);
    CHECK(n.dot(radial) > 0, "cyl normal outward");
}

static void test_cone() {
    Frame f = tilted();
    ConeSurface s(f, 2.0, 0.4);
    double u0 = 1.1, v0 = 1.5;
    Vec3 p = s.point(u0, v0);
    double u, v;
    CHECK(s.uv(p, 0, 0, u, v) && close(u, u0, 1e-7) && close(v, v0, 1e-7), "cone uv roundtrip");
    Vec3 n = s.normal(u0, v0);
    CHECK(close(n.norm(), 1.0), "cone normal unit");
    // normal perpendicular to both surface tangents (finite-diff cross check)
    CHECK(vclose(n, s.fd_normal(u0, v0), 1e-4) || vclose(n * -1.0, s.fd_normal(u0, v0), 1e-4),
          "cone normal matches FD");
}

static void test_sphere() {
    Frame f = tilted();
    SphereSurface s(f, 5.0);
    double u0 = 2.0, v0 = 0.6;
    Vec3 p = s.point(u0, v0);
    CHECK(close((p - f.o).norm(), 5.0, 1e-7), "sphere point on radius");
    double u, v;
    CHECK(s.uv(p, 0, 0, u, v) && close(u, u0, 1e-7) && close(v, v0, 1e-7), "sphere uv roundtrip");
    Vec3 n = s.normal(u0, v0);
    CHECK(vclose(n, (p - f.o).normalized(), 1e-7), "sphere normal = radial");
}

static void test_torus() {
    Frame f = tilted();
    TorusSurface s(f, 10.0, 2.0);
    double u0 = 1.3, v0 = 2.4;
    Vec3 p = s.point(u0, v0);
    double u, v;
    CHECK(s.uv(p, 0, 0, u, v) && close(u, u0, 1e-6) && close(v, v0, 1e-6), "torus uv roundtrip");
    Vec3 n = s.normal(u0, v0);
    CHECK(close(n.norm(), 1.0), "torus normal unit");
    CHECK(vclose(n, s.fd_normal(u0, v0), 1e-4) || vclose(n * -1.0, s.fd_normal(u0, v0), 1e-4),
          "torus normal matches FD");
}

static void test_circle_discretize() {
    Frame f = tilted();
    CircleCurve c(f, 4.0);
    auto coarse = c.discretize(0.0, TWO_PI, 1.0, 1.0);
    auto fine = c.discretize(0.0, TWO_PI, 0.01, 0.1);
    CHECK(fine.size() > coarse.size(), "finer deflection -> more points");
    // all points on the circle radius
    bool on = true;
    for (auto &p : fine) {
        double rr = ((p - f.o) - f.z * f.z.dot(p - f.o)).norm();
        if (!close(rr, 4.0, 1e-6))
            on = false;
    }
    CHECK(on, "circle points on radius");
}

// The stretch of a polyline that an edge has, and which way it runs.
static void test_part_of_a_polyline() {
    const std::vector<Vec3> open{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {3, 1, 0}},
        closed{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 0, 0}};
    const auto same = [](const std::vector<Vec3> &a, const std::vector<Vec3> &b) {
        if (a.size() != b.size())
            return false;
        for (size_t i = 0; i < a.size(); ++i)
            if ((a[i] - b[i]).norm() > 1e-12)
                return false;
        return true;
    };
    CHECK(same(stretch_of_polyline(open, {0, 0, 0}, {3, 1, 0}), open), "all of it");
    CHECK(same(stretch_of_polyline(open, {0.5, 0, 0}, {2, 1, 0}), {{0.5, 0, 0}, {1, 0, 0}, {1, 1, 0}, {2, 1, 0}}),
          "a part");
    CHECK(same(stretch_of_polyline(open, {2, 1, 0}, {0.5, 0, 0}), {{2, 1, 0}, {1, 1, 0}, {1, 0, 0}, {0.5, 0, 0}}),
          "a part, backwards");
    CHECK(same(stretch_of_polyline(open, {0.2, 0, 0}, {0.5, 0, 0}), {{0.2, 0, 0}, {0.5, 0, 0}}), "within one segment");
    CHECK(same(stretch_of_polyline(open, {1, 0, 0}, {1, 1, 0}), {{1, 0, 0}, {1, 1, 0}}), "from corner to corner");
    CHECK(same(stretch_of_polyline(closed, {1, 0.5, 0}, {0.5, 0, 0}), {{1, 0.5, 0}, {1, 1, 0}, {0, 0, 0}, {0.5, 0, 0}}),
          "through the start of a closed one");
    CHECK(same(stretch_of_polyline(closed, {1, 0, 0}, {1, 0, 0}), {{1, 0, 0}, {1, 1, 0}, {0, 0, 0}, {1, 0, 0}}),
          "all of a closed one from another corner");
    CHECK(same(stretch_of_polyline(open, {0, 5, 0}, {3, 1, 0}), open), "an end that isn't on it");
}

// A hyperbola and a parabola as splines: every point of these is on the curve, between the ends.
static void test_conics_as_splines() {
    const Frame f = Frame::from_axis_ref({1, 2, 3}, {1, 1, 0}, {0, 0, 1});
    const HyperbolaCurve h(f, 2, 0.5);
    const ParabolaCurve p(f, 0.7);
    for (const auto &[from, to] : std::vector<std::pair<double, double>>{{-1.5, 2}, {2, -1.5}, {0.5, 0.6}, {-6, 5}}) {
        const auto of_h = conic_as_spline(&h, h.point(from), h.point(to));
        const auto of_p = conic_as_spline(&p, p.point(from), p.point(to));
        CHECK(of_h && of_p, "both are splines");
        if (!of_h || !of_p)
            return;
        for (int i = 0; i <= 16; ++i) {
            const Vec3 a = of_h->point(of_h->U.back() * i / 16.0), b = of_p->point(i / 16.0);
            CHECK((h.point(h.param(a)) - a).norm() < 1e-10 && (p.point(p.param(b)) - b).norm() < 1e-12, "on the curve");
            CHECK(std::abs(h.param(a) - (from + (to - from) * i / 16.0)) < 0.05, "even steps go evenly along it");
        }
        CHECK((of_h->point(0) - h.point(from)).norm() < 1e-10 && (of_p->point(1) - p.point(to)).norm() < 1e-12,
              "its ends");
    }
    const CircleCurve circle(f, 1);
    CHECK(!conic_as_spline(&circle, circle.point(0), circle.point(1)), "no other curve");
    CHECK(!conic_as_spline(&p, p.point(1), p.point(1)), "nor one without a length");
}

int main() {
    test_part_of_a_polyline();
    test_conics_as_splines();
    test_frame_orthonormal();
    test_plane();
    test_cylinder();
    test_cone();
    test_sphere();
    test_torus();
    test_circle_discretize();
    if (g_fail == 0)
        std::printf("ngeom analytic: ALL PASS\n");
    else
        std::printf("ngeom analytic: %d FAILURES\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
