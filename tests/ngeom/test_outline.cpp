// An outline of straight sides and arcs (ngeom_outline.h), and what a matrix makes of its loop (solid_transform.h).
#include <cmath>
#include <cstdio>

#include "ngeom_outline.h"
#include "solid_transform.h"

using namespace adacpp::ngeom;

static int g_fail = 0;
#define CHECK(cond, msg)                                                                                               \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            std::printf("FAIL: %s  (%s:%d)\n", msg, __FILE__, __LINE__);                                               \
            ++g_fail;                                                                                                  \
        }                                                                                                              \
    } while (0)

static bool close(double a, double b, double tol = 1e-12) {
    return std::abs(a - b) <= tol;
}
// Of the polygon a loop is divided into, by 2 degrees, the finest there is: 2e-4 less than a circle's.
static double area(const LoopN &loop) {
    const std::vector<Vec3> p = loop.discretize(0.0, PI / 90);
    double a = 0;
    for (size_t i = 0; i < p.size(); ++i)
        a += 0.5 * p[i].cross(p[(i + 1) % p.size()]).z;
    return a;
}
static ArcOutline slab(double r, bool &fits) { // 2 x 1
    return ArcOutline::rounded({{{0, 0, 0}, r}, {{2, 0, 0}, r}, {{2, 1, 0}, 0}, {{0, 1, 0}, r}}, fits);
}
static const double CUT = 1 - PI / 4; // what an arc of radius 1 takes off a right angle

static void test_rounded() {
    bool fits = true;
    ArcOutline o = slab(0.25, fits);
    const double expected = 2 - 3 * CUT * 0.0625;
    CHECK(fits && o.arcs.size() == 3 && o.points.size() == 7, "three arcs, and their ends");
    CHECK(close(0.5 * o.area2(), expected), "area");
    ArcOutline back = o;
    back.reverse_closed();
    CHECK(close(0.5 * back.area2(), -expected), "the other way round");
    const auto loop = std::move(o).loop(), turned = std::move(back).loop();
    CHECK(!loop->is_poly && loop->edges.size() == 7, "edges");
    CHECK(close(area(*loop), expected, 5e-5) && close(area(*turned), -expected, 5e-5), "divided");
    for (const LoopN *l : {loop.get(), turned.get()})
        for (size_t i = 0; i < l->edges.size(); ++i)
            CHECK((l->edges[i].end - l->edges[(i + 1) % l->edges.size()].start).norm() == 0, "each starts at an end");
    ArcOutline sharp = slab(0, fits);
    CHECK(sharp.straight() && std::move(sharp).loop()->is_poly, "without radii it is a polygon");
}

static void test_too_large() {
    bool fits = true;
    slab(0.5, fits);
    CHECK(fits, "arcs that meet in the middle of a side fit");
    const ArcOutline o = slab(0.75, fits); // the side of 1 has 0.75 twice
    CHECK(!fits, "no room");
    CHECK(close(0.5 * o.area2(), 2 - CUT * (0.25 + 0.25 + 0.5625), 1e-9), "as large as there is room for");
}

static void test_circle() {
    ArcOutline o = ArcOutline::circle({3, 4, 0}, 2);
    CHECK(o.bounds() && close(0.5 * o.area2(), 4 * PI), "area");
    o.place(0, 1, {10, 0, 0}); // a quarter turn takes 3, 4 to -4, 3
    CHECK((o.arcs[0].centre - Vec3{6, 3, 0}).norm() < 1e-12, "placed");
    o.reverse_closed();
    CHECK(close(0.5 * o.area2(), -4 * PI), "the other way round");
    bool fits = true;
    ArcOutline mirrored = slab(0.25, fits);
    const double a = mirrored.area2();
    mirrored.place(0, 1, {10, 0, 0}, true); // x becomes y and y becomes x: no turn does that
    CHECK(close(mirrored.area2(), -a) && (mirrored.arcs[0].centre - Vec3{10.25, 0.25, 0}).norm() < 1e-12, "mirrored");
    const auto loop = std::move(o).loop();
    CHECK(loop->edges.size() == 1 && close(area(*loop), -4 * PI, 3e-3), "one edge");
}

static void test_stretches() {
    ArcOutline half; // over the x axis, from right to left
    half.arc_to({}, 1, true, {1, 0, 0}, {-1, 0, 0});
    ArcOutline o;
    o.line_to({-1, 0, 0});
    o.line_to({1, 0, 0});
    o.append(half);
    o.close();
    CHECK(o.points.size() == 2 && o.arcs.size() == 1 && close(0.5 * o.area2(), PI / 2), "joined");
    half.reverse();
    ArcOutline under;
    under.line_to({1, 0, 0});
    under.append(half); // a straight side leads to its start
    under.close();
    CHECK(close(0.5 * under.area2(), -PI / 2), "backwards");
    ArcOutline tiny;
    tiny.arc_to({}, 1000, true, {1000, 0, 0}, {1000, 1e-7, 0});
    CHECK(tiny.arcs.empty(), "ends that an edge takes for one don't make a whole circle");
}

static void test_mapped() {
    using adacpp::solid_transform::map_loop;
    bool fits = true;
    const auto loop = slab(0.25, fits).loop();
    const double a = area(*loop);
    auto kinds = [](const LoopN &l) {
        int circles = 0, ellipses = 0;
        for (const OrientedEdgeN &e : l.edges) {
            circles += dynamic_cast<const CircleCurve *>(e.geometry.get()) != nullptr;
            ellipses += dynamic_cast<const EllipseCurve *>(e.geometry.get()) != nullptr;
        }
        return 10 * circles + ellipses;
    };
    const auto turned = map_loop(*loop, {0, 3, 0}, {-3, 0, 0}, {5, 5, 0});
    CHECK(kinds(*turned) == 30 && close(area(*turned), 9 * a, 1e-9), "turned and scaled");
    const auto mirrored = map_loop(*loop, {-1, 0, 0}, {0, 1, 0}, {});
    CHECK(kinds(*mirrored) == 30 && close(area(*mirrored), -a, 1e-9), "mirrored");
    const auto noisy = map_loop(*loop, {1, 1e-7, 0}, {0, 1 + 1e-7, 0}, {});
    CHECK(kinds(*noisy) == 30, "round but for the rounding of single precision");
    for (const Vec3 &y : {Vec3{0, 2, 0}, Vec3{0.5, 1, 0}, Vec3{0.5, -2, 0}}) {
        const auto uneven = map_loop(*loop, {1, 0, 0}, y, {1, 2, 0});
        CHECK(kinds(*uneven) == 3 && close(area(*uneven), y.y * a, 1e-4), "stretched, sheared");
        for (const OrientedEdgeN &e : uneven->edges)
            if (const auto *c = dynamic_cast<const EllipseCurve *>(e.geometry.get()))
                for (const Vec3 &p : {e.start, e.end}) {
                    const Vec3 q = c->f.to_local(p);
                    CHECK(close(std::hypot(q.x / c->a1, q.y / c->a2), 1, 1e-9), "its ends are on it");
                }
    }
}

static void test_holes() {
    auto box = [](double h, bool ccw) {
        ArcOutline o = ArcOutline::polygon({{-h, -h, 0}, {h, -h, 0}, {h, h, 0}, {-h, h, 0}});
        if (!ccw)
            o.reverse_closed();
        return o;
    };
    auto disk = [](bool ccw) {
        ArcOutline o = ArcOutline::circle({}, 1);
        if (!ccw)
            o.reverse_closed();
        return o;
    };
    for (const bool out : {true, false})
        for (const bool in : {true, false}) {
            const auto p = profile_of(box(2, out), {box(1, in), disk(in)});
            const double way = out ? 1 : -1;
            CHECK(p->bounds.size() == 3 && p->bounds[0].loop->is_poly && p->bounds[1].loop->is_poly, "bounds");
            CHECK(close(area(*p->bounds[0].loop), 16 * way), "the outer outline stays as it is");
            CHECK(close(area(*p->bounds[1].loop), -4 * way), "a straight hole runs against it");
            CHECK(close(area(*p->bounds[2].loop), -PI * way, 1e-3), "and so does a round one");
        }
}

static void test_curved() {
    const auto line = std::make_shared<LineCurve>(Vec3{}, Vec3{1, 0, 0});
    const auto circle = std::make_shared<CircleCurve>(Frame{}, 1.0);
    CHECK(!is_curved(nullptr) && !is_curved(line.get()), "straight");
    CHECK(is_curved(circle.get()), "a circle");
    const TrimmedCurve side(line, 0, 1, true), arc(circle, 0, 1, true);
    CHECK(!is_curved(&side) && is_curved(&arc), "by what they are cut from");
    const CompositeCurveN straight({{line, true}, {line, false}}), mixed({{line, true}, {circle, true}});
    CHECK(!is_curved(&straight) && is_curved(&mixed), "by any part");
    auto parabola = [](const Vec3 &middle) {
        return BSplineCurve(2, {{0, 0, 0}, middle, {2, 2, 0}}, {0, 1}, {3, 3}, {}, false);
    };
    const BSplineCurve level = parabola({1, 1, 0}), bent = parabola({1, 0, 0});
    CHECK(!is_curved(&level) && is_curved(&bent), "by its control points");
}

int main() {
    test_rounded();
    test_too_large();
    test_circle();
    test_stretches();
    test_mapped();
    test_holes();
    test_curved();
    if (g_fail) {
        std::printf("%d checks failed\n", g_fail);
        return 1;
    }
    std::printf("outline: all checks passed\n");
    return 0;
}
