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
static Vec3 edge_point(const SweepBrep &s, const SweepBrep::Edge &e, double t) {
    const Vec3 a = s.vertices[e.v0], b = s.vertices[e.v1];
    if (e.kind == SweepBrep::EdgeKind::Line)
        return a + (b - a) * t;
    if (e.kind == SweepBrep::EdgeKind::Spline) {
        const BSplineCurve c = curve_of(s, e.row);
        return c.point(c.U.front() + (c.U.back() - c.U.front()) * t);
    }
    const Vec3 u = e.f.to_local(a), v = e.f.to_local(b);
    const double t0 = std::atan2(u.y, u.x), sweep = wrap_2pi(std::atan2(v.y, v.x) - t0);
    return e.f.to_world(e.r * std::cos(t0 + sweep * t), e.r * std::sin(t0 + sweep * t), 0);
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
    std::printf(g_fail ? "sweep_brep: %d failures\n" : "sweep_brep: all passed\n", g_fail);
    return g_fail != 0;
}
