// The B-rep of a swept profile (src/cad/sweep_brep.h): closed, every edge on both its surfaces, and the form
// each path gets. No OCCT; the solids themselves are read back in tests/py/test_step_sweep_emit.py.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "sweep_brep.h"

using namespace adacpp::ngeom;
using adacpp::brep_emit::sweep_brep;
using adacpp::brep_emit::SweepBrep;
using Outline = std::vector<Vec3>;

static int g_fail = 0;
static void check(bool ok, const char *test, const char *what) {
    if (!ok) {
        std::printf("FAIL: %s: %s\n", test, what);
        ++g_fail;
    }
}

static const Outline BAR = {{-0.01, -0.1, 0}, {0.01, -0.1, 0}, {0.01, 0.1, 0}, {-0.01, 0.1, 0}};
static const Outline TEE = {{-0.005, -0.1, 0}, {0.005, -0.1, 0}, {0.005, 0.08, 0}, {0.05, 0.08, 0},
                            {0.05, 0.1, 0},    {-0.05, 0.1, 0},  {-0.05, 0.08, 0}, {-0.005, 0.08, 0}};
static const Outline WEDGE = {{-0.05, -0.05, 0}, {0.05, -0.05, 0}, {0, 0.06, 0}};

// Stations along `path`, tangents estimated from the neighbouring points, the profile's y along `up`.
static SweepN sweep_along(const std::vector<Vec3> &path, const Vec3 &up, bool backwards = false) {
    SweepN sw;
    const size_t n = path.size();
    for (size_t i = 0; i < n; ++i) {
        const Vec3 t = (path[i + 1 < n ? i + 1 : i] - path[i ? i - 1 : i]).normalized();
        const Vec3 x = t.cross(up).normalized();
        sw.origin.push_back(path[i]);
        sw.dir_x.push_back(backwards ? x : x * -1.0);
        sw.dir_y.push_back(x.cross(t));
    }
    return sw;
}
static std::vector<Vec3> sample(int n, const std::function<Vec3(double)> &f) {
    std::vector<Vec3> p;
    for (int i = 0; i < n; ++i)
        p.push_back(f(static_cast<double>(i) / (n - 1)));
    return p;
}
static std::vector<Vec3> arc(double r, double angle, int n) {
    return sample(n, [=](double t) { return Vec3{r * std::cos(angle * t), r * std::sin(angle * t), 0}; });
}

static BSplineCurve curve_of(const SweepBrep &s, int row) {
    const SweepBrep::Basis &b = s.bases[s.rows[row].basis];
    BSplineCurve c(b.degree, s.rows[row].ctrl, {}, {}, {}, false);
    c.U = b.knots;
    return c;
}
static double turn_of(const SweepBrep::Edge &e, const Vec3 &p) {
    const Vec3 q = e.f.to_local(p);
    return std::atan2(q.y / (e.r2 > 0 ? e.r2 : e.r), q.x / e.r);
}
static Vec3 edge_point(const SweepBrep &s, const SweepBrep::Edge &e, double t) {
    const Vec3 a = s.vertices[e.v0], b = s.vertices[e.v1];
    if (e.kind == SweepBrep::EdgeKind::Line)
        return a + (b - a) * t;
    if (e.kind == SweepBrep::EdgeKind::Spline) {
        const BSplineCurve c = curve_of(s, e.row);
        return c.point(c.U.front() + (c.U.back() - c.U.front()) * t);
    }
    if (e.kind == SweepBrep::EdgeKind::Curve) {
        const BSplineCurve &c = s.curves[e.curve];
        const double t0 = adacpp::brep_emit::outline_detail::nearest(c, a),
                     t1 = adacpp::brep_emit::outline_detail::nearest(c, b);
        return c.point(t0 + (t1 - t0) * t);
    }
    const double t0 = turn_of(e, a), sweep = wrap_2pi(turn_of(e, b) - t0);
    const double r2 = e.kind == SweepBrep::EdgeKind::Ellipse ? e.r2 : e.r;
    return e.f.to_world(e.r * std::cos(t0 + sweep * t), r2 * std::sin(t0 + sweep * t), 0);
}
static double off_surface(const SweepBrep &s, const SweepBrep::Face &f, const Vec3 &p) {
    const Vec3 q = f.f.to_local(p);
    const double r = std::hypot(q.x, q.y);
    switch (f.kind) {
    case SweepBrep::FaceKind::Plane:
        return std::abs(q.z);
    case SweepBrep::FaceKind::Cylinder:
        return std::abs(r - f.r);
    case SweepBrep::FaceKind::Cone:
        return std::abs(r - f.r - q.z * std::tan(f.semi_angle));
    case SweepBrep::FaceKind::Extruded: { // the nearest point of the edge, moved along
        const Vec3 u = f.along.normalized();
        auto off = [&](double t) {
            const Vec3 d = edge_point(s, s.edges[f.swept], t) - p;
            return (d - u * u.dot(d)).norm();
        };
        int nearest_step = 0;
        for (int i = 1; i <= 32; ++i)
            nearest_step = off(i / 32.0) < off(nearest_step / 32.0) ? i : nearest_step;
        double a = std::max(0, nearest_step - 1) / 32.0, b = std::min(32, nearest_step + 1) / 32.0;
        for (int i = 0; i < 50; ++i) {
            const double m = a + (b - a) / 3, n = b - (b - a) / 3;
            if (off(m) < off(n))
                b = n;
            else
                a = m;
        }
        return off(0.5 * (a + b));
    }
    default: { // the nearest of the ruling lines
        const BSplineCurve a = curve_of(s, f.row_a), b = curve_of(s, f.row_b);
        double best = 1e300;
        for (int i = 0; i <= 2000; ++i) {
            const double t = a.U.front() + (a.U.back() - a.U.front()) * i / 2000;
            const Vec3 o = a.point(t), d = b.point(t) - o;
            const double k = clampd((p - o).dot(d) / d.dot(d), 0, 1);
            best = std::min(best, (o + d * k - p).norm());
        }
        return best;
    }
    }
}

static void check_closed(const SweepBrep &s, const char *test) {
    check(!s.faces.empty(), test, s.reason ? s.reason : "no faces");
    std::vector<int> forward(s.edges.size(), 0), backward(s.edges.size(), 0);
    for (const SweepBrep::Face &f : s.faces)
        for (const auto &loop : f.loops)
            for (size_t i = 0; i < loop.size(); ++i) {
                const auto &[e, along] = loop[i];
                const auto &[g, along2] = loop[(i + 1) % loop.size()];
                ++(along ? forward : backward)[e];
                check((along ? s.edges[e].v1 : s.edges[e].v0) == (along2 ? s.edges[g].v0 : s.edges[g].v1), test,
                      "a loop's edges follow one another");
                const double slack = f.kind == SweepBrep::FaceKind::Ruled ? 1e-5 : 2e-7;
                for (const double t : {0.0, 0.3, 0.5, 1.0})
                    check(off_surface(s, f, edge_point(s, s.edges[e], t)) < slack, test, "an edge lies on its face");
            }
    for (size_t e = 0; e < s.edges.size(); ++e)
        check(forward[e] == 1 && backward[e] == 1, test, "every edge is used once each way");
    for (const SweepBrep::Edge &e : s.edges)
        check((edge_point(s, e, 0) - s.vertices[e.v0]).norm() < 1e-9 &&
                  (edge_point(s, e, 1) - s.vertices[e.v1]).norm() < 1e-9,
              test, "an edge's curve runs between its vertices");
}
static int count(const SweepBrep &s, SweepBrep::FaceKind k) {
    int n = 0;
    for (const SweepBrep::Face &f : s.faces)
        n += f.kind == k;
    return n;
}

// -- outlines with curves -------------------------------------------------------------------------------------------

using adacpp::brep_emit::exact_outline;
using adacpp::brep_emit::outline_fault;
using adacpp::brep_emit::OutlineSide;
using Sides = adacpp::brep_emit::Outline;

static OrientedEdgeN edge_of(std::shared_ptr<Curve> c, const Vec3 &a, const Vec3 &b, bool same = true) {
    OrientedEdgeN e;
    e.geometry = std::move(c);
    e.start = e.e_start = a;
    e.end = e.e_end = b;
    e.same_sense = same;
    return e;
}
static LoopN ellipse_loop(double rx, double ry, const Vec3 &at = {}) {
    Frame f;
    f.o = at;
    const Vec3 start = f.to_world(rx, 0, 0);
    LoopN l;
    l.edges = {edge_of(std::make_shared<EllipseCurve>(f, rx, ry), start, start)};
    return l;
}
static Sides turned_circle(double r, double degrees) {
    const double t = degrees * PI / 180;
    Frame f;
    f.x = {std::cos(t), std::sin(t), 0};
    f.y = {-std::sin(t), std::cos(t), 0};
    LoopN l;
    l.edges = {edge_of(std::make_shared<CircleCurve>(f, r), f.x * r, f.x * r)};
    return exact_outline(l).outline;
}
static SweepN step_along(const Vec3 &step) {
    SweepN sw;
    sw.origin = {{0, 0, 0}, step};
    sw.dir_x.assign(2, {1, 0, 0});
    sw.dir_y.assign(2, {0, 1, 0});
    return sw;
}

static void extrusions() {
    using K = SweepBrep::FaceKind;
    const Sides ring = exact_outline(ellipse_loop(0.3, 0.3)).outline,
                bore = exact_outline(ellipse_loop(0.28, 0.28)).outline;
    const Sides oval = exact_outline(ellipse_loop(0.3, 0.2)).outline;
    const double shear[16] = {1, 0.5, 0, 3, 0, 1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1};
    const double mirror[16] = {-2, 0, 0, 3, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1};
    for (const double z : {3.0, -3.0}) {
        const SweepBrep t = sweep_brep(step_along({0, 0, z}), nullptr, std::vector<Sides>{ring, bore});
        check_closed(t, "tube");
        check(t.faces.size() == 6 && count(t, K::Cylinder) == 4, "tube", "two halves inside and outside, and the ends");
        const SweepBrep m = sweep_brep(step_along({0, 0, z}), mirror, std::vector<Sides>{ring, bore});
        check_closed(m, "mirrored tube");
        check(count(m, K::Cylinder) == 4, "mirrored tube", "still cylinders");
        const SweepBrep k = sweep_brep(step_along({1, 0, z}), nullptr, std::vector<Sides>{ring});
        check_closed(k, "skew bar");
        check(count(k, K::Extruded) == 2, "skew bar", "no cylinder is cut in a circle askew");
        for (const Sides &o : {ring, oval}) {
            const SweepBrep s = sweep_brep(step_along({0, 0, z}), shear, std::vector<Sides>{o});
            check_closed(s, "sheared bar");
            check(count(s, K::Extruded) == 2, "sheared bar", "a circle becomes an ellipse");
        }
    }
    check(sweep_brep(sweep_along(arc(2, 1.2, 24), Vec3{0, 0, 1}), nullptr, std::vector<Sides>{ring}).reason != nullptr,
          "bent bar", "curved sides need a straight step");

    LoopN d; // a half circle and its chord, the chord first and the arc given against its circle
    d.edges = {edge_of(nullptr, {0, -1, 0}, {0, 1, 0}),
               edge_of(std::make_shared<CircleCurve>(Frame{}, 1.0), {0, 1, 0}, {0, -1, 0}, false)};
    const auto half = exact_outline(d);
    check(half.outline.size() == 2, "half disk", "two sides");
    const SweepBrep h = sweep_brep(step_along({0, 0, 1}), nullptr, std::vector<Sides>{half.outline});
    check_closed(h, "half disk");
    check(h.faces.size() == 4, "half disk", "four faces");

    LoopN rounded; // the same with corners rounded to a micrometre or so
    rounded.edges = {edge_of(nullptr, {3e-6, -1, 0}, {0, 1.000004, 0}),
                     edge_of(std::make_shared<CircleCurve>(Frame{}, 1.0), {0, 1, 0}, {-2e-6, -1, 0}, false)};
    const Sides joined = exact_outline(rounded).outline;
    check(joined.size() == 2 && !outline_fault({joined}).reason, "rounded corners", "two sides");
    if (joined.size() == 2)
        check((joined[1].curve->along(0) - joined[1].from).norm() < 1e-12 &&
                  (joined[1].curve->along(1) - joined[0].from).norm() < 1e-12,
              "rounded corners", "the arc runs between the corners");
    check_closed(sweep_brep(step_along({0, 0, 1}), nullptr, std::vector<Sides>{joined}), "rounded corners");
    rounded.edges[1].e_start = rounded.edges[1].start = {0, 1.01, 0};
    check(exact_outline(rounded).outline.size() != 2, "rounded corners", "a gap is no rounding");

    LoopN s; // a cubic and its chord
    auto cubic =
        std::make_shared<BSplineCurve>(3, std::vector<Vec3>{{0, 0, 0}, {0, 1, 0}, {2, 1, 0}, {2, 0, 0}},
                                       std::vector<double>{0, 1}, std::vector<int>{4, 4}, std::vector<double>{}, false);
    s.edges = {edge_of(nullptr, {0, 0, 0}, {2, 0, 0}), edge_of(cubic, {0, 0, 0}, {2, 0, 0})};
    const SweepBrep c = sweep_brep(step_along({0, 0, 1}), nullptr, std::vector<Sides>{exact_outline(s).outline});
    check_closed(c, "spline side");
    check(count(c, K::Extruded) == 1 && c.faces.size() == 4, "spline side", "one swept spline");

    auto fault = [](std::vector<Sides> l) {
        const auto f = outline_fault(l);
        return std::string(f.reason ? f.reason : "") + (f.area ? "" : "!");
    };
    auto straight = [](const Outline &o) { return adacpp::brep_emit::straight_outline(o); };
    check(fault({ring, bore}).empty(), "faults", "a tube has none");
    check(fault({ring, exact_outline(ellipse_loop(0.29999, 0.29999)).outline}).empty(), "faults", "nor a thin one");
    check(fault({oval, exact_outline(ellipse_loop(0.2999, 0.1999)).outline}).empty(), "faults", "nor a thin oval");
    check(fault({straight(TEE)}).empty(), "faults", "nor a T");
    check(fault({ring, exact_outline(ellipse_loop(0.1, 0.1, {0.2, 0, 0})).outline}) == "outlines-touch", "faults",
          "a hole that touches the outline from inside");
    check(fault({ring, straight({{0, 0, 0}, {0, 0.3, 0}, {0, 0.1, 0}})}) == "outlines-cross!", "faults",
          "a corner inside a curved side");
    check(fault({straight({{0, 0, 0}, {1, 1, 0}, {1, 0, 0}, {0, 1, 0}})}) == "outlines-cross!", "faults", "a bow tie");
    check(fault({ring, exact_outline(ellipse_loop(0.1, 0.1, {2, 0, 0})).outline}) == "hole-outside!", "faults",
          "a hole elsewhere");
    for (const double at : {0.9, 0.6})
        check(fault({straight({{0, 0, 0}, {1, 0, 0}, {1, 0.3, 0}, {0.3, 0.3, 0}, {0.3, 1, 0}, {0, 1, 0}}),
                     exact_outline(ellipse_loop(0.1, 0.1, {0.15, 0.6 * at, 0})).outline})
                  .empty(),
              "faults", "a hole in the leg of an L");
    check(fault({straight({{0, 0, 0}, {1, 0, 0}, {1, 0.3, 0}, {0.3, 0.3, 0}, {0.3, 1, 0}, {0, 1, 0}}),
                 exact_outline(ellipse_loop(0.1, 0.1, {0.6, 0.6, 0})).outline}) == "hole-outside!",
          "faults", "a hole in the notch of an L");
    check(fault({straight({{0, 0, 0}, {1, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 0}})}).empty(), "faults",
          "a repeated point is none");
    check(fault({straight({{0, 0, 0}, {4, 0, 0}, {4, 4, 0}, {2, 0, 0}, {0, 4, 0}})}) == "outlines-touch", "faults",
          "a corner on a side");
    check(fault({straight({{0, 0, 0},
                           {4, 0, 0},
                           {4, 4, 0},
                           {0, 4, 0},
                           {0, 2, 0},
                           {1, 2, 0},
                           {1, 3, 0},
                           {3, 3, 0},
                           {3, 1, 0},
                           {1, 1, 0},
                           {1, 2, 0},
                           {0, 2, 0}})}) == "outlines-touch",
          "faults", "a slit to a hole");
    for (const double turn : {0.3, 1.1, PI, 4.0}) { // a full circle at the end of a slit keeps its sense
        Frame f;
        f.x = {std::cos(turn), std::sin(turn), 0};
        f.y = {-std::sin(turn), std::cos(turn), 0};
        const Vec3 at = f.x;
        LoopN slit;
        slit.edges = {edge_of(nullptr, {-3, -3, 0}, {3, -3, 0}),
                      edge_of(nullptr, {3, -3, 0}, {0, 3, 0}),
                      edge_of(nullptr, {0, 3, 0}, {-3, -3, 0}),
                      edge_of(nullptr, {-3, -3, 0}, at),
                      edge_of(std::make_shared<CircleCurve>(f, 1.0), at, at, false),
                      edge_of(nullptr, at, {-3, -3, 0})};
        const Sides o = exact_outline(slit).outline;
        double area2 = 0;
        for (size_t i = 0; i < o.size(); ++i)
            area2 += o[i].from.cross(o[(i + 1) % o.size()].from).z + (o[i].curve ? o[i].curve->area2() : 0);
        check(std::abs(area2 - 36 + 2 * PI) < 1e-9, "slit", "the circle is taken out");
    }
    for (const double turn : {0.0, 3.0, 11.25, 22.5, 40.0}) // of the outer circle's frame, in degrees
        for (const double bore_r : {0.2, 0.295, 0.2998, 0.29999})
            check(fault({turned_circle(0.3, turn), exact_outline(ellipse_loop(bore_r, bore_r)).outline}).empty(),
                  "faults", "a tube has none however its circles are turned");
    for (const bool weights : {false, true}) { // two parts of a wavy outline of splines, the inner one scaled by k
        auto wavy = [&](double k) {
            Sides o;
            const int sides = 6, last = 6; // of the control points
            for (int i = 0; i < sides; ++i) {
                std::vector<Vec3> p;
                std::vector<double> w;
                for (int j = 0; j <= last; ++j) {
                    const double t = TWO_PI * (i + static_cast<double>(j) / last) / sides;
                    p.push_back(Vec3{std::cos(t), std::sin(t), 0} * (k * (1 + 0.05 * std::sin(sides * t))));
                    w.push_back(1 + 0.5 * (j % 2));
                }
                adacpp::brep_emit::OutlineCurve c;
                c.spline = std::make_shared<BSplineCurve>(3, p, std::vector<double>{0, 1, 2, 3, 4},
                                                          std::vector<int>{4, 1, 1, 1, 4},
                                                          weights ? w : std::vector<double>{}, false);
                c.t1 = 4;
                o.push_back({p[0], c});
            }
            return o;
        };
        for (const double gap : {0.1, 1e-3, 1e-5})
            check(fault({wavy(1), wavy(1 - gap)}).empty(), "faults", "nor a thin wall between splines");
        check(fault({wavy(1), wavy(1 + 1e-3)}) == "hole-outside!", "faults", "a hole round the outline");
        check(fault({wavy(1), exact_outline(ellipse_loop(0.97, 0.97)).outline}) == "outlines-cross!", "faults",
              "a circle through the waves");
        check(fault({exact_outline(ellipse_loop(1.1, 1.1)).outline, wavy(1)}).empty(), "faults", "but not round them");
    }
    LoopN hyperbola;
    hyperbola.edges = {edge_of(std::make_shared<HyperbolaCurve>(Frame{}, 1.0, 1.0), {1, 0, 0}, {2, 1, 0})};
    check(exact_outline(hyperbola).outline.empty(), "faults", "another curve is refused");
}

int main() {
    using K = SweepBrep::FaceKind;
    const Vec3 Z{0, 0, 1};
    for (const bool backwards : {false, true}) {
        const SweepBrep s = sweep_brep(sweep_along(arc(2, 1.2, 24), Z, backwards), nullptr, {TEE});
        check_closed(s, "arc");
        check(s.faces.size() == 10 && count(s, K::Cylinder) == 4 && count(s, K::Plane) == 6, "arc",
              "a T on an arc is four cylinders and six planes");
        check(!s.by_chords, "arc", "nothing by chords");
    }
    {
        SweepN sw = sweep_along(arc(2, 1.2, 24), Z);
        for (size_t i = 0; i < sw.origin.size(); ++i) { // exact tangents: only a square section cuts a cone in a line
            const Vec3 radial = sw.origin[i].normalized();
            sw.dir_x[i] = radial * (sw.dir_x[i].dot(radial) < 0 ? -1.0 : 1.0);
        }
        const SweepBrep s = sweep_brep(sw, nullptr, {WEDGE});
        check_closed(s, "cone");
        check(count(s, K::Cone) == 2, "cone", "the sloping sides are cones");
        const SweepBrep l = sweep_brep(sweep_along(arc(2, 1.2, 9), Z), nullptr, {WEDGE});
        check_closed(l, "leaning cone");
        check(count(l, K::Cone) == 0 && count(l, K::Ruled) == 2, "leaning cone", "a leaning end needs splines");
    }
    {
        const SweepBrep s = sweep_brep(sweep_along(arc(2, 1.2, 24), Z), nullptr,
                                       {{{-0.1, -0.1, 0}, {0.1, -0.1, 0}, {0.1, 0.1, 0}, {-0.1, 0.1, 0}}, BAR});
        check_closed(s, "hollow");
        check(s.faces.size() == 10 && s.faces.back().loops.size() == 2, "hollow", "the caps have the hole");
    }
    const auto wave = sample(30, [](double t) { return Vec3{3 * t, std::sin(2 * t), 0.4 * t * t}; });
    {
        const SweepBrep s = sweep_brep(sweep_along(wave, Z), nullptr, {TEE});
        check_closed(s, "spline");
        check(count(s, K::Ruled) == 8 && s.rows.size() == 8 && !s.by_chords, "spline",
              "one ruled face per profile edge");
        const double shear[16] = {1, 0.5, 0, 3, 0, 1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1};
        check_closed(sweep_brep(sweep_along(wave, Z), shear, {TEE}), "sheared spline");
        check_closed(sweep_brep(sweep_along(arc(2, 1.2, 24), Z), shear, {BAR}), "sheared arc");
        const double mirror[16] = {-1, 0, 0, 3, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
        const SweepBrep m = sweep_brep(sweep_along(arc(2, 1.2, 24), Z), mirror, {BAR});
        check_closed(m, "mirrored arc");
        check(count(m, K::Cylinder) == 2, "mirrored arc", "still an arc");
    }
    {
        const SweepBrep s = sweep_brep(sweep_along(arc(2, TWO_PI, 49), Z), nullptr, {BAR});
        check_closed(s, "ring");
        check(s.faces.size() == 8 && count(s, K::Cylinder) == 4, "ring", "two halves and no caps");
        const auto oval = sample(61, [](double t) {
            return Vec3{3 * std::cos(TWO_PI * t), 2 * std::sin(TWO_PI * t), 0.3 * std::sin(2 * TWO_PI * t)};
        });
        const SweepBrep o = sweep_brep(sweep_along(oval, Z), nullptr, {BAR});
        check_closed(o, "closed spline");
        check(o.faces.size() == 8, "closed spline", "two halves and no caps");
    }
    {
        const SweepBrep s =
            sweep_brep(sweep_along(sample(25, [](double t) { return Vec3{4 * t, 0, 0}; }), Z), nullptr, {BAR});
        check_closed(s, "straight");
        check(s.faces.size() == 6, "straight", "a box however many stations");
        for (const double sag : {1e-7, 1e-4}) {
            const auto bowed = sample(25, [=](double t) { return Vec3{4 * t, 4 * sag * t * (1 - t), 0}; });
            const SweepBrep c = sweep_brep(sweep_along(bowed, Z), nullptr, {BAR});
            check_closed(c, "nearly straight");
            check(c.faces.size() == 6, "nearly straight", "one face per profile edge");
        }
    }
    {
        std::vector<Vec3> path = {{0, -1, 0}}; // a run, an arc, a run, a corner, a run
        for (const Vec3 &p : arc(0.5, PI / 2, 10))
            path.push_back(p - Vec3{0.5, 0, 0});
        path.push_back({-1.5, 0.5, 0});
        path.push_back({-1.5, 0.5, 1});
        SweepN sw = sweep_along(path, Vec3{0, 1, 1});
        const SweepBrep s = sweep_brep(sw, nullptr, {BAR});
        check_closed(s, "mixed path");
    }
    {
        SweepN sw = sweep_along(sample(9, [](double t) { return Vec3{2 * t, 0, 0}; }), Z);
        for (size_t i = 0; i < sw.origin.size(); ++i) { // 25 degrees of twist from one station to the next
            const double a = 25 * PI / 180 * static_cast<double>(i);
            const Vec3 x = sw.dir_x[i], y = sw.dir_y[i];
            sw.dir_x[i] = x * std::cos(a) + y * std::sin(a);
            sw.dir_y[i] = y * std::cos(a) - x * std::sin(a);
        }
        const SweepBrep s = sweep_brep(sw, nullptr, {BAR});
        check_closed(s, "twisted");
        check(s.by_chords && s.faces.size() == 4 * 8 + 2, "twisted", "station by station");
    }
    {
        auto reason = [](const SweepN &sw, const Outline &o) {
            const SweepBrep s = sweep_brep(sw, nullptr, {o});
            return std::string(s.faces.empty() && s.reason ? s.reason : "");
        };
        const SweepN good = sweep_along(arc(2, 1.2, 24), Z);
        SweepN nan = good, one = good, still = good, flat = good;
        nan.origin[3].x = std::nan("");
        one.origin.resize(1);
        one.dir_x.resize(1);
        one.dir_y.resize(1);
        still.origin.assign(still.origin.size(), Vec3{1, 1, 1});
        flat.dir_y = flat.dir_x;
        check(reason(nan, BAR) == "sweep:non-finite", "degenerate", "nan");
        check(reason(one, BAR) == "sweep:too-few-stations", "degenerate", "one station");
        check(reason(still, BAR) == "sweep:zero-length-path", "degenerate", "no length");
        check(reason(flat, BAR) == "sweep:zero-volume", "degenerate", "flat section");
        check(reason(good, {{0, 0, 0}, {1, 0, 0}, {2, 0, 0}}) == "sweep:degenerate-profile", "degenerate", "a line");
        check(reason(good, {}) == "sweep:degenerate-profile", "degenerate", "no profile");
    }
    extrusions();
    std::printf(g_fail ? "sweep_brep: %d failures\n" : "sweep_brep: all passed\n", g_fail);
    return g_fail != 0;
}
