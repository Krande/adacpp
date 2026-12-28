// Known-answer tests for the geom2d polygon core (src/geom2d/geom2d.h). Every expected value is worked
// out by hand in the comment beside it; nothing is compared against another library.
//
//   bash tests/geom2d/run.sh            # native
//   bash tests/geom2d/run.sh --wasm     # the same tests compiled with em++, run under node
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <stdexcept>
#include <string>

#include "geom2d.h"

using namespace adacpp::geom2d;

static int g_fail = 0;
static int g_checks = 0;
#define CHECK(cond, msg)                                                                                               \
    do {                                                                                                               \
        ++g_checks;                                                                                                    \
        if (!(cond)) {                                                                                                 \
            std::printf("FAIL: %s  (%s:%d)\n", std::string(msg).c_str(), __FILE__, __LINE__);                          \
            ++g_fail;                                                                                                  \
        }                                                                                                              \
    } while (0)

static bool near(double a, double b, double tol = 1e-9) {
    return std::fabs(a - b) <= tol;
}

static Ring rect(double x0, double y0, double x1, double y1) {
    return {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
}
static Polygon box(double x0, double y0, double x1, double y1) {
    return {rect(x0, y0, x1, y1)};
}

static std::string dump(const Polygons &ps) {
    std::string s = "[";
    for (const Polygon &p : ps) {
        s += "[";
        for (const Ring &r : p) {
            s += "(";
            for (const Point &q : r)
                s += std::to_string(q[0]) + "," + std::to_string(q[1]) + " ";
            s += ")";
        }
        s += "]";
    }
    return s + "]";
}

// Exact structural match (same polygons, rings and vertex order) to within tol per coordinate.
static bool same(const Polygons &got, const Polygons &want, double tol = 1e-9) {
    if (got.size() != want.size())
        return false;
    for (size_t i = 0; i < got.size(); ++i) {
        if (got[i].size() != want[i].size())
            return false;
        for (size_t r = 0; r < got[i].size(); ++r) {
            if (got[i][r].size() != want[i][r].size())
                return false;
            for (size_t k = 0; k < got[i][r].size(); ++k)
                if (!near(got[i][r][k][0], want[i][r][k][0], tol) || !near(got[i][r][k][1], want[i][r][k][1], tol))
                    return false;
        }
    }
    return true;
}

#define CHECK_SAME(got, want, msg)                                                                                     \
    do {                                                                                                               \
        const Polygons g_ = (got);                                                                                     \
        CHECK(same(g_, (want)), std::string(msg) + " got " + dump(g_));                                                \
    } while (0)

static double total_area(const Polygons &ps) {
    double a = 0;
    for (const Polygon &p : ps)
        a += area(p);
    return a;
}

template <typename F> static bool throws(F f) {
    try {
        f();
    } catch (const std::invalid_argument &) {
        return true;
    }
    return false;
}

// ---- booleans ------------------------------------------------------------------------------------

static void test_overlapping_squares() {
    // A = [0,2]^2, B = [1,3]^2: they overlap in [1,2]^2.
    const Polygons a{box(0, 0, 2, 2)}, b{box(1, 1, 3, 3)};
    // Union: 4 + 4 - 1 = 7, an 8-vertex outline, CCW from (0,0).
    CHECK_SAME(boolean_op(BoolOp::Union, a, b),
               (Polygons{{{{0, 0}, {2, 0}, {2, 1}, {3, 1}, {3, 3}, {1, 3}, {1, 2}, {0, 2}}}}), "union of squares");
    CHECK(near(total_area(boolean_op(BoolOp::Union, a, b)), 7), "union area 7");
    CHECK_SAME(boolean_op(BoolOp::Intersection, a, b), (Polygons{box(1, 1, 2, 2)}), "intersection of squares");
    // A - B: the L of area 3.
    CHECK_SAME(boolean_op(BoolOp::Difference, a, b), (Polygons{{{{0, 0}, {2, 0}, {2, 1}, {1, 1}, {1, 2}, {0, 2}}}}),
               "difference of squares");
    // A xor B: the two Ls, each of area 3, touching at (2,1) and (1,2). Sorted by start vertex: A - B
    // starts at (0,0), B - A at (1,2) (its lowest x is 1, at y 2 and 3).
    const Polygons x = boolean_op(BoolOp::Xor, a, b);
    CHECK(near(total_area(x), 6), "xor area 6 got " + dump(x));
    CHECK_SAME(x,
               (Polygons{{{{0, 0}, {2, 0}, {2, 1}, {1, 1}, {1, 2}, {0, 2}}},
                         {{{1, 2}, {2, 2}, {2, 1}, {3, 1}, {3, 3}, {1, 3}}}}),
               "xor of squares");
    // xor with itself is empty
    CHECK(boolean_op(BoolOp::Xor, a, a).empty(), "a xor a is empty");
}

static void test_l_shape() {
    // L = [0,2]x[0,1] + [0,1]x[0,2] as one ring; area 3.
    const Polygon l{{{0, 0}, {2, 0}, {2, 1}, {1, 1}, {1, 2}, {0, 2}}};
    CHECK(near(area(l), 3), "L area 3");
    // L - [0.5,1.5]^2 removes [0.5,1.5]x[0.5,1] + [0.5,1]x[1,1.5] = 0.5 + 0.25 -> 2.25.
    const Polygons d = boolean_op(BoolOp::Difference, {l}, {box(0.5, 0.5, 1.5, 1.5)});
    CHECK(near(total_area(d), 2.25), "L minus square area 2.25 got " + dump(d));
    CHECK_SAME(
        d,
        (Polygons{{{{0, 0}, {2, 0}, {2, 1}, {1.5, 1}, {1.5, 0.5}, {0.5, 0.5}, {0.5, 1.5}, {1, 1.5}, {1, 2}, {0, 2}}}}),
        "L minus square");
    // L union its missing corner [1,2]^2 is the 2x2 square.
    CHECK_SAME(boolean_op(BoolOp::Union, {l}, {box(1, 1, 2, 2)}), (Polygons{box(0, 0, 2, 2)}), "L + corner = square");
}

static void test_touching_and_disjoint() {
    const Polygons a{box(0, 0, 1, 1)};
    // Shared edge x = 1: the union is one rectangle (the shared edge and its end vertices dissolve).
    CHECK_SAME(boolean_op(BoolOp::Union, a, {box(1, 0, 2, 1)}), (Polygons{box(0, 0, 2, 1)}), "edge-touching union");
    CHECK(boolean_op(BoolOp::Intersection, a, {box(1, 0, 2, 1)}).empty(), "edge-touching intersection is empty");
    CHECK_SAME(boolean_op(BoolOp::Difference, a, {box(1, 0, 2, 1)}), a, "edge-touching difference leaves a");
    // Corner-touching at (1,1): two polygons.
    CHECK_SAME(boolean_op(BoolOp::Union, a, {box(1, 1, 2, 2)}), (Polygons{box(0, 0, 1, 1), box(1, 1, 2, 2)}),
               "corner-touching union");
    CHECK(boolean_op(BoolOp::Intersection, a, {box(1, 1, 2, 2)}).empty(), "corner-touching intersection is empty");
    // Disjoint: union is both, sorted by start vertex whatever the input order.
    CHECK_SAME(boolean_op(BoolOp::Union, {box(5, 0, 6, 1)}, a), (Polygons{box(0, 0, 1, 1), box(5, 0, 6, 1)}),
               "disjoint union, sorted");
    CHECK(boolean_op(BoolOp::Intersection, a, {box(5, 0, 6, 1)}).empty(), "disjoint intersection is empty");
    CHECK_SAME(boolean_op(BoolOp::Difference, a, {box(5, 0, 6, 1)}), a, "disjoint difference leaves a");
    // Empty operands
    CHECK_SAME(boolean_op(BoolOp::Union, a, {}), a, "union with nothing");
    CHECK(boolean_op(BoolOp::Intersection, a, {}).empty(), "intersection with nothing");
}

static void test_collinear_overlap() {
    // [0,2]x[0,1] and [1,3]x[0,1] share the lines y=0 and y=1 over x in [1,2].
    const Polygons a{box(0, 0, 2, 1)}, b{box(1, 0, 3, 1)};
    CHECK_SAME(boolean_op(BoolOp::Union, a, b), (Polygons{box(0, 0, 3, 1)}), "collinear union");
    CHECK_SAME(boolean_op(BoolOp::Intersection, a, b), (Polygons{box(1, 0, 2, 1)}), "collinear intersection");
    CHECK_SAME(boolean_op(BoolOp::Difference, a, b), (Polygons{box(0, 0, 1, 1)}), "collinear difference");
    CHECK_SAME(boolean_op(BoolOp::Xor, a, b), (Polygons{box(0, 0, 1, 1), box(2, 0, 3, 1)}), "collinear xor");
    // Only the bottom edge collinear: [0,2]x[0,1] + [1,3]x[0,2] -> area 2 + 4 - 1 = 5, no vertex at
    // (1,0) or (2,0).
    CHECK_SAME(boolean_op(BoolOp::Union, a, {box(1, 0, 3, 2)}),
               (Polygons{{{{0, 0}, {3, 0}, {3, 2}, {1, 2}, {1, 1}, {0, 1}}}}), "partly collinear union");
    // A collinear vertex in the input is dropped.
    CHECK_SAME(union_all({{{{0, 0}, {0.5, 0}, {1, 0}, {1, 1}, {0, 1}}}}), (Polygons{box(0, 0, 1, 1)}),
               "collinear input vertex dropped");
}

static void test_hole() {
    // P = [0,4]^2 with hole [1,3]^2: area 16 - 4 = 12. The hole is given CCW, like the outer; its role
    // comes from its position. The closing vertex is repeated on purpose.
    const Polygon p{rect(0, 0, 4, 4), {{1, 1}, {3, 1}, {3, 3}, {1, 3}, {1, 1}}};
    const Polygon p_canon{rect(0, 0, 4, 4), {{1, 1}, {1, 3}, {3, 3}, {3, 1}}}; // hole CW from (1,1)
    CHECK(near(area(p), 12), "area with hole 12");
    CHECK_SAME(union_all({p}), (Polygons{p_canon}), "union_all canonicalises a holed polygon");
    // An island inside the hole stays a polygon of its own.
    CHECK_SAME(boolean_op(BoolOp::Union, {p}, {box(1.5, 1.5, 2.5, 2.5)}), (Polygons{p_canon, box(1.5, 1.5, 2.5, 2.5)}),
               "island in hole");
    // P n [2,5]^2 = [2,4]^2 - [2,3]^2: an L of area 3, CCW from (2,3).
    CHECK_SAME(boolean_op(BoolOp::Intersection, {p}, {box(2, 2, 5, 5)}),
               (Polygons{{{{2, 3}, {3, 3}, {3, 2}, {4, 2}, {4, 4}, {2, 4}}}}), "hole intersection");
    // P - band [-1,5]x[1.5,2.5]: the band takes 4*1 - 2*1 = 2 off P, leaving two U shapes of 5 each.
    const Polygons cut = boolean_op(BoolOp::Difference, {p}, {box(-1, 1.5, 5, 2.5)});
    CHECK(cut.size() == 2 && near(area(cut[0]), 5) && near(area(cut[1]), 5), "band cut: two U shapes got " + dump(cut));
    CHECK_SAME(cut,
               (Polygons{{{{0, 0}, {4, 0}, {4, 1.5}, {3, 1.5}, {3, 1}, {1, 1}, {1, 1.5}, {0, 1.5}}},
                         {{{0, 2.5}, {1, 2.5}, {1, 3}, {3, 3}, {3, 2.5}, {4, 2.5}, {4, 4}, {0, 4}}}}),
               "band cut");
    // Filling the hole gives the plain square.
    CHECK_SAME(boolean_op(BoolOp::Union, {p}, {box(1, 1, 3, 3)}), (Polygons{box(0, 0, 4, 4)}), "hole filled");
    // Two holes, sorted by start vertex.
    const Polygon p2{rect(0, 0, 10, 4), rect(6, 1, 8, 3), rect(1, 1, 3, 3)};
    CHECK_SAME(union_all({p2}),
               (Polygons{{rect(0, 0, 10, 4), {{1, 1}, {1, 3}, {3, 3}, {3, 1}}, {{6, 1}, {6, 3}, {8, 3}, {8, 1}}}}),
               "holes sorted");
}

static void test_operand_overlaps() {
    // Overlaps inside one operand are unioned first: (A1 u A2) n B.
    const Polygons a{box(0, 0, 2, 2), box(1, 0, 3, 2)};
    CHECK_SAME(union_all(a), (Polygons{box(0, 0, 3, 2)}), "union_all of overlapping squares");
    CHECK_SAME(boolean_op(BoolOp::Intersection, a, {box(1, 1, 4, 4)}), (Polygons{box(1, 1, 3, 2)}),
               "operand overlaps unioned");
    // Inputs in any winding and start vertex give the same canonical answer.
    const Polygons cw{{{{2, 2}, {2, 0}, {0, 0}, {0, 2}}}, {{{3, 0}, {1, 0}, {1, 2}, {3, 2}}}};
    CHECK(same(union_all(cw), union_all(a)), "winding / start vertex independent");
}

static void test_sliver_and_precision() {
    // A = [0,1]^2 minus B = [0,1]x[1e-10,1] leaves a 1e-10-high strip.
    const Polygons a{box(0, 0, 1, 1)}, b{box(0, 1e-10, 1, 1)};
    // Default precision 8: 1e-10 snaps to 0, B == A, nothing is left.
    CHECK(boolean_op(BoolOp::Difference, a, b).empty(), "sliver below the grid vanishes");
    // Precision 12: the strip survives, area 1e-10.
    const Polygons s = boolean_op(BoolOp::Difference, a, b, 12);
    CHECK(s.size() == 1 && near(total_area(s), 1e-10, 1e-16), "sliver kept at precision 12 got " + dump(s));
    CHECK_SAME(s, (Polygons{box(0, 0, 1, 1e-10)}), "sliver shape");
    // A near-degenerate triangle 1e-7 high (ten grid steps) on the square's top edge survives at
    // precision 8: area 1 + 0.5 * 1 * 1e-7. One 1e-9 high (below the grid) snaps flat and vanishes.
    const Polygons t = boolean_op(BoolOp::Union, a, {{{{0, 1}, {1, 1}, {0.5, 1 + 1e-7}}}});
    CHECK_SAME(t, (Polygons{{{{0, 0}, {1, 0}, {1, 1}, {0.5, 1 + 1e-7}, {0, 1}}}}), "thin triangle kept");
    CHECK(near(total_area(t), 1 + 0.5e-7, 1e-15), "thin triangle area");
    CHECK_SAME(boolean_op(BoolOp::Union, a, {{{{0, 1}, {1, 1}, {0.5, 1 + 1e-9}}}}), a, "sub-grid triangle vanishes");
    // Snapping: precision 3 rounds 0.12345 -> 0.123 and 0.9996 -> 1.0.
    CHECK_SAME(union_all({box(0.12345, 0, 0.9996, 1)}, 3), (Polygons{box(0.123, 0, 1, 1)}), "precision 3 snaps");
    // Negative precision: a grid of 100.
    CHECK_SAME(union_all({box(140, 0, 360, 260)}, -2), (Polygons{box(100, 0, 400, 300)}), "precision -2 snaps");
    // Range and argument checks.
    CHECK(throws([] { union_all({box(0, 0, 1e11, 1)}); }), "coordinate out of range at precision 8 throws");
    CHECK(!throws([] { union_all({box(0, 0, 1e11, 1)}, 6); }), "the same coordinate fits at precision 6");
    CHECK(throws([] { union_all({box(0, 0, NAN, 1)}); }), "NaN throws");
    CHECK(throws([] { union_all({box(0, 0, 1, 1)}, 16); }), "precision 16 throws");
}

// ---- offset --------------------------------------------------------------------------------------

static void test_offset() {
    const Polygons sq{box(0, 0, 1, 1)};
    const double d = 0.25;
    // Miter (limit 2 > sqrt 2): the square grows to [-d, 1+d]^2, area 1.5^2 = 2.25.
    CHECK_SAME(offset(sq, d, Join::Miter), (Polygons{box(-d, -d, 1 + d, 1 + d)}), "miter offset");
    // Bevel: each corner cut by the chord between the two offset edge ends, a right triangle with legs
    // d: 2.25 - 4 * d^2 / 2 = 2.125.
    CHECK_SAME(offset(sq, d, Join::Bevel),
               (Polygons{{{{-d, 0}, {0, -d}, {1, -d}, {1 + d, 0}, {1 + d, 1}, {1, 1 + d}, {0, 1 + d}, {-d, 1}}}}),
               "bevel offset");
    // Square: the corner is cut perpendicular to the bisector at distance d from the vertex. The cut
    // line x + y = -d sqrt2 meets x = -d at y = -d (sqrt2 - 1); each corner loses a right isosceles
    // triangle of height d (sqrt2 - 1), area d^2 (sqrt2 - 1)^2: 2.25 - 4 d^2 (3 - 2 sqrt2).
    const double c = d * (std::numbers::sqrt2 - 1);
    const Polygons sqo = offset(sq, d, Join::Square);
    CHECK(near(total_area(sqo), 2.25 - 4 * d * d * (3 - 2 * std::numbers::sqrt2), 1e-7), "square-join area");
    CHECK(sqo.size() == 1 && sqo[0][0].size() == 8, "square join: 8 vertices got " + dump(sqo));
    if (sqo.size() == 1 && sqo[0][0].size() == 8) {
        CHECK(near(sqo[0][0][0][0], -d, 2e-8) && near(sqo[0][0][0][1], -c, 2e-8), "square join first vertex");
        CHECK(near(sqo[0][0][1][0], -c, 2e-8) && near(sqo[0][0][1][1], -d, 2e-8), "square join second vertex");
    }
    // Round: every corner is an arc of radius d about the original vertex, 16 chords per quarter (64
    // per circle, the default arc tolerance). Area: the 1 + 4d sides plus a regular 64-gon inscribed
    // in the circle, 32 d^2 sin(pi/32).
    const Polygons ro = offset(sq, d, Join::Round);
    const double want_round = 1 + 4 * d + 32 * d * d * std::sin(std::numbers::pi / 32);
    CHECK(near(total_area(ro), want_round, 1e-6), "round-join area got " + std::to_string(total_area(ro)));
    bool on_arc = ro.size() == 1;
    for (const Point &q : ro.empty() ? Ring{} : ro[0][0]) {
        // distance from the unit square: on the arc (corner regions) or on the offset sides, both d
        const double dx = std::max({0.0 - q[0], 0.0, q[0] - 1}), dy = std::max({0.0 - q[1], 0.0, q[1] - 1});
        on_arc = on_arc && near(std::hypot(dx, dy), d, 2e-8);
    }
    CHECK(on_arc, "round join: every vertex at distance d from the square");
    CHECK(!ro.empty() && ro[0][0].size() == 4 * 17,
          "round join: 17 vertices per corner got " + std::to_string(ro.empty() ? 0 : ro[0][0].size()));
    // A coarser arc tolerance gives fewer vertices.
    const Polygons coarse = offset(sq, d, Join::Round, 2.0, 0.01);
    CHECK(!coarse.empty() && coarse[0][0].size() < ro[0][0].size(), "coarser arc tolerance, fewer vertices");
    // Shrinking: corners of a convex polygon stay sharp whatever the join; [d, 1-d]^2.
    for (Join j : {Join::Round, Join::Miter, Join::Square, Join::Bevel})
        CHECK_SAME(offset(sq, -d, j), (Polygons{box(d, d, 1 - d, 1 - d)}), "negative offset");
    CHECK(offset(sq, -0.6).empty(), "shrinking past half the width leaves nothing");
    // A miter limit below sqrt2 squares the corners off instead of mitring them.
    CHECK(offset(sq, d, Join::Miter, 1.2)[0][0].size() == 8, "miter limit 1.2 cuts the corners");
    // Holed: P = [0,4]^2 with hole [1,3]^2 grown by 0.25 (miter): outer [-0.25,4.25]^2, hole
    // [1.25,2.75]^2, area 4.5^2 - 1.5^2 = 18.
    const Polygon p{rect(0, 0, 4, 4), rect(1, 1, 3, 3)};
    CHECK_SAME(offset({p}, d, Join::Miter),
               (Polygons{{rect(-d, -d, 4 + d, 4 + d), {{1.25, 1.25}, {1.25, 2.75}, {2.75, 2.75}, {2.75, 1.25}}}}),
               "holed offset");
    // Growing by 1 closes the hole (the hole edges move 1 inwards from each side of a 2-wide hole).
    CHECK_SAME(offset({p}, 1.0, Join::Miter), (Polygons{box(-1, -1, 5, 5)}), "offset closes the hole");
    // Zero delta is a canonicalising union.
    CHECK_SAME(offset({p}, 0.0), union_all({p}), "zero offset");
    CHECK(throws([] { parse_join("pointy"); }), "unknown join throws");
    CHECK(parse_join("mitre") == Join::Miter, "mitre spelling");
}

// The offset is that of the region the polygons cover, however the region is cut into polygons.
static void test_offset_of_several_polygons() {
    const double d = 0.1;
    const Polygons edge{box(0, 0, 1, 1), box(1, 0, 2, 1)};         // they share the edge x = 1
    const Polygons overlap{box(0, 0, 1.1, 1), box(1, 0, 2, 1)};    // they overlap by d, less than 2 d
    const Polygons corner{box(0, 0, 1, 1), box(1, 1, 2, 2)};       // they share the point (1,1)
    const Polygons separate{box(0, 0, 1, 1), box(1.5, 0, 2.5, 1)}; // 0.5 apart, more than 2 d
    const Polygons nested{box(0, 0, 2, 2), box(0, 0.5, 1, 1)};     // the second lies in the first, on its edge
    // [0,3]^2 with the hole [1,2]^2, and polygons that fill the hole or its left half.
    const Polygon frame{rect(0, 0, 3, 3), rect(1, 1, 2, 2)};
    const Polygons filled{frame, box(1, 1, 2, 2)}, half_filled{frame, box(1, 1, 1.5, 2)};
    const Polygon half_hole{rect(0, 0, 3, 3), {{1.5, 1}, {1.5, 2}, {2, 2}, {2, 1}}};

    // Inwards. The corners of a rectangle stay sharp whatever the join.
    for (Join j : {Join::Round, Join::Miter, Join::Square, Join::Bevel}) {
        CHECK_SAME(offset(edge, -d, j), (Polygons{box(0.1, 0.1, 1.9, 0.9)}), "shared edge, inwards");
        CHECK(near(total_area(offset(edge, -d, j)), 1.44), "shared edge, inwards: area 1.8 * 0.8");
        CHECK_SAME(offset(overlap, -d, j), (Polygons{box(0.1, 0.1, 1.9, 0.9)}), "overlap, inwards");
        CHECK_SAME(offset({edge[1], edge[0]}, -d, j), offset(edge, -d, j), "the order does not matter");
        CHECK_SAME(offset(corner, -d, j), (Polygons{box(0.1, 0.1, 0.9, 0.9), box(1.1, 1.1, 1.9, 1.9)}),
                   "shared point, inwards: two pieces");
        CHECK_SAME(offset(separate, -d, j), (Polygons{box(0.1, 0.1, 0.9, 0.9), box(1.6, 0.1, 2.4, 0.9)}),
                   "separate, inwards");
        CHECK_SAME(offset(nested, -d, j), (Polygons{box(0.1, 0.1, 1.9, 1.9)}), "nested, inwards");
        CHECK_SAME(offset(filled, -d, j), (Polygons{box(0.1, 0.1, 2.9, 2.9)}), "filled hole, inwards");
        // The same outline as one polygon gives the same vertices, round joins included.
        CHECK(offset(half_filled, -d, j) == offset({half_hole}, -d, j), "half filled hole, inwards");
    }
    // The hole that is left, [1.5,2]x[1,2], grows to [1.4,2.1]x[0.9,2.1].
    CHECK_SAME(offset(half_filled, -d, Join::Miter),
               (Polygons{{rect(0.1, 0.1, 2.9, 2.9), {{1.4, 0.9}, {1.4, 2.1}, {2.1, 2.1}, {2.1, 0.9}}}}),
               "half filled hole, inwards, miter");
    // An L of two boxes, [0,2]x[0,1] and [0,1]x[1,2]: every edge moves in by d.
    CHECK_SAME(offset({box(0, 0, 2, 1), box(0, 1, 1, 2)}, -d, Join::Miter),
               (Polygons{{{{0.1, 0.1}, {1.9, 0.1}, {1.9, 0.9}, {0.9, 0.9}, {0.9, 1.9}, {0.1, 1.9}}}}),
               "part of an edge shared, inwards");

    // Outwards, with mitred corners.
    CHECK_SAME(offset(edge, d, Join::Miter), (Polygons{box(-0.1, -0.1, 2.1, 1.1)}), "shared edge, outwards");
    CHECK(near(total_area(offset(edge, d, Join::Miter)), 2.64), "shared edge, outwards: area 2.2 * 1.2");
    CHECK_SAME(offset(overlap, d, Join::Miter), (Polygons{box(-0.1, -0.1, 2.1, 1.1)}), "overlap, outwards");
    CHECK_SAME(
        offset(corner, d, Join::Miter),
        (Polygons{
            {{{-0.1, -0.1}, {1.1, -0.1}, {1.1, 0.9}, {2.1, 0.9}, {2.1, 2.1}, {0.9, 2.1}, {0.9, 1.1}, {-0.1, 1.1}}}}),
        "shared point, outwards: one piece");
    CHECK_SAME(offset(separate, d, Join::Miter), (Polygons{box(-0.1, -0.1, 1.1, 1.1), box(1.4, -0.1, 2.6, 1.1)}),
               "separate, outwards");
    CHECK_SAME(offset(nested, d, Join::Miter), (Polygons{box(-0.1, -0.1, 2.1, 2.1)}), "nested, outwards");
    CHECK_SAME(offset(filled, d, Join::Miter), (Polygons{box(-0.1, -0.1, 3.1, 3.1)}), "filled hole, outwards");
}

// ---- simplify, area, orient, hull, point location ------------------------------------------------

static void test_simplify() {
    // A unit square with a 1e-4 dent in the bottom edge: area 1 - 0.5 * 1 * 1e-4.
    const Polygon dent{{{0, 0}, {0.5, 1e-4}, {1, 0}, {1, 1}, {0, 1}}};
    CHECK(near(area(dent), 1 - 0.5e-4, 1e-12), "dent area");
    CHECK_SAME(simplify({dent}, 1e-3), (Polygons{box(0, 0, 1, 1)}), "simplify removes the dent");
    const Polygons kept = simplify({dent}, 1e-5);
    CHECK(kept.size() == 1 && kept[0][0].size() == 5, "simplify keeps a dent deeper than epsilon");
    // A hole that collapses below epsilon disappears.
    const Polygon thin_hole{rect(0, 0, 4, 4), rect(1, 1, 3, 1 + 1e-6)};
    CHECK_SAME(simplify({thin_hole}, 1e-3), (Polygons{box(0, 0, 4, 4)}), "collapsed hole dropped");
}

static void test_area_orient() {
    const Ring ccw = rect(0, 0, 4, 4), cw{{0, 0}, {0, 4}, {4, 4}, {4, 0}};
    CHECK(near(ring_area(ccw), 16) && near(ring_area(cw), -16), "signed ring area");
    // Unsigned: |outer| - |hole| for any windings.
    for (const Ring &o : {ccw, cw})
        for (const Ring &h : {rect(1, 1, 3, 3), Ring{{1, 1}, {1, 3}, {3, 3}, {3, 1}}})
            CHECK(near(area(Polygon{o, h}), 12), "unsigned area 12");
    // Signed: the sum as given. Correct orientation -> 12; fully reversed -> -12; both CCW -> 20.
    const Ring hole_cw{{1, 1}, {1, 3}, {3, 3}, {3, 1}}, hole_ccw = rect(1, 1, 3, 3);
    CHECK(near(area(Polygon{ccw, hole_cw}, true), 12), "signed area, oriented");
    CHECK(near(area(Polygon{cw, hole_ccw}, true), -12), "signed area, reversed");
    CHECK(near(area(Polygon{ccw, hole_ccw}, true), 20), "signed area, as given");
    // orient: outer CCW, holes CW; an already-right ring is untouched, a reversed one keeps its first vertex.
    const Polygon o = orient(Polygon{cw, hole_ccw});
    CHECK(o[0] == (Ring{{0, 0}, {4, 0}, {4, 4}, {0, 4}}), "orient outer");
    CHECK(o[1] == (Ring{{1, 1}, {1, 3}, {3, 3}, {3, 1}}), "orient hole");
    CHECK(orient(Polygon{ccw, hole_cw}) == (Polygon{ccw, hole_cw}), "orient leaves a right polygon alone");
    const Polygon r = orient(Polygon{ccw, hole_cw}, false);
    CHECK(near(area(r, true), -12) && r[0][0] == ccw[0], "orient ccw=false");
}

static void test_convex_hull() {
    // Square corners, an interior point, points on the edges and a duplicate.
    const std::vector<Point> pts{{1, 1}, {2, 0}, {0, 0}, {2, 2}, {1, 0}, {0, 2}, {0, 1}, {2, 2}, {0.5, 1.5}};
    CHECK(convex_hull(pts) == (Ring{{0, 0}, {2, 0}, {2, 2}, {0, 2}}), "hull of a square with extras");
    CHECK(convex_hull({{0, 0}, {1, 1}, {2, 2}}) == (Ring{{0, 0}, {2, 2}}), "collinear hull: the extremes");
    CHECK(convex_hull({{3, 3}}) == (Ring{{3, 3}}), "single-point hull");
    CHECK(convex_hull({}).empty(), "empty hull");
    // A triangle given clockwise comes back CCW from its lowest-x point.
    CHECK(convex_hull({{1, 3}, {2, 0}, {0, 1}}) == (Ring{{0, 1}, {2, 0}, {1, 3}}), "triangle hull CCW");
}

static void test_locate() {
    const Polygon p{rect(0, 0, 4, 4), rect(1, 1, 3, 3)};
    const std::vector<Point> pts{{0.5, 0.5}, {2, 2},   {5, 5},  {0, 2},   {1, 2},
                                 {4, 4},     {3.5, 2}, {-1, 2}, {2, 0.5}, {1.0000001, 2}};
    // inside, in the hole, outside, outer edge, hole edge, outer vertex, inside, outside, inside, in hole
    const std::vector<int8_t> want{1, -1, -1, 0, 0, 0, 1, -1, 1, -1};
    CHECK(locate_points(p, pts) == want, "locate_points");
    // tol: 1e-7 from the hole edge now counts as boundary.
    CHECK(locate_points(p, {{1.0000001, 2}}, 1e-6) == std::vector<int8_t>{0}, "locate_points tol");
    // Closing vertex repeated, CW winding: same answers.
    const Polygon q{{{0, 0}, {0, 4}, {4, 4}, {4, 0}, {0, 0}}, {{1, 1}, {3, 1}, {3, 3}, {1, 3}, {1, 1}}};
    CHECK(locate_points(q, pts) == want, "locate_points, any winding");
    CHECK(near(boundary_distance(p, {0.5, 2}), 0.5), "boundary distance");
}

// ---- pole of inaccessibility --------------------------------------------------------------------

static void test_pole() {
    // Square [0,2]^2: the centre, radius 1.
    Pole s = pole_of_inaccessibility(box(0, 0, 2, 2), 1e-9);
    CHECK(s.converged, "square pole converged");
    CHECK(near(s.centre[0], 1) && near(s.centre[1], 1) && near(s.radius, 1), "square pole");
    // Rectangle [0,4]x[0,2]: radius 1, anywhere on the midline segment x in [1,3]; the centroid seed
    // gives the middle, (2,1).
    // The maximisers form a ridge of length 2, which costs ~2 / tolerance cells, so a tolerance this
    // fine hits the cell budget: converged is false, but the radius is already exact.
    Pole r = pole_of_inaccessibility(box(0, 0, 4, 2), 1e-4);
    CHECK(r.converged, "rectangle pole converged at 1e-4");
    CHECK(near(r.radius, 1) && near(r.centre[1], 1) && r.centre[0] >= 1 && r.centre[0] <= 3, "rectangle pole");
    CHECK(near(r.centre[0], 2), "rectangle pole at the centroid");
    Pole rb = pole_of_inaccessibility(box(0, 0, 4, 2), 1e-12, 10000);
    CHECK(!rb.converged && near(rb.radius, 1), "rectangle pole at 1e-12 stops at the cell budget, radius exact");
    // A long thin strip 1000 x 1e-3: radius 5e-4, found without seeding a million cells.
    Pole th = pole_of_inaccessibility(box(0, 0, 1000, 1e-3), 1e-6);
    CHECK(near(th.radius, 5e-4, 1e-6), "thin strip pole radius " + std::to_string(th.radius));
    // L (0,0) (2,0) (2,1) (1,1) (1,2) (0,2): the circle tangent to x=0 and y=0, centre (c,c), through
    // the reflex vertex (1,1): sqrt2 (1 - c) = c -> c = 2 - sqrt2 = 0.5858 (the arms allow only 0.5).
    const Polygon l{{{0, 0}, {2, 0}, {2, 1}, {1, 1}, {1, 2}, {0, 2}}};
    const double c = 2 - std::numbers::sqrt2;
    const double tol = 1e-7;
    Pole lp = pole_of_inaccessibility(l, tol);
    CHECK(lp.radius <= c + 1e-12 && lp.radius >= c - tol, "L pole radius " + std::to_string(lp.radius));
    CHECK(near(lp.centre[0], c, 1e-3) && near(lp.centre[1], c, 1e-3), "L pole centre");
    // The same L reversed: same answer.
    const Polygon lr{{{0, 2}, {1, 2}, {1, 1}, {2, 1}, {2, 0}, {0, 0}}};
    Pole lrp = pole_of_inaccessibility(lr, tol);
    CHECK(near(lrp.radius, lp.radius, 1e-12), "L pole, reversed winding");
    // Holed square [0,4]^2 - [1,3]^2: each corner of the frame is such an L (c = 2 - sqrt2 > 0.5).
    Pole h = pole_of_inaccessibility(Polygon{rect(0, 0, 4, 4), rect(1, 1, 3, 3)}, tol);
    CHECK(h.radius >= c - tol && h.radius <= c + 1e-12, "holed pole radius");
    bool at_corner = false;
    for (Point corner : {Point{c, c}, Point{4 - c, c}, Point{c, 4 - c}, Point{4 - c, 4 - c}})
        at_corner = at_corner || (near(h.centre[0], corner[0], 1e-3) && near(h.centre[1], corner[1], 1e-3));
    CHECK(at_corner, "holed pole in a frame corner");
    // Degenerate: no area -> the first vertex, radius 0.
    Pole z = pole_of_inaccessibility(Polygon{{{0, 0}, {1, 1}, {2, 2}}}, 1e-6);
    CHECK(z.radius == 0 && z.centre == (Point{0, 0}), "zero-area pole");
    CHECK(throws([] { pole_of_inaccessibility(box(0, 0, 1, 1), 0); }), "tolerance 0 throws");
    // Points that are not finite, in the outline or in a hole, are named as this function's.
    const auto message = [](const Polygon &p) {
        try {
            pole_of_inaccessibility(p, 1e-3);
        } catch (const std::invalid_argument &e) {
            return std::string(e.what());
        }
        return std::string("nothing thrown");
    };
    const std::string want = "geom2d: pole_of_inaccessibility point is not finite";
    // (An infinite outline is tested in tests/py, in a process with a memory limit.)
    CHECK(message(box(0, 0, NAN, 1)) == want, "pole, NaN in the outline: " + message(box(0, 0, NAN, 1)));
    for (double bad : {double(NAN), double(INFINITY), -double(INFINITY)}) {
        const Polygon p{rect(0, 0, 4, 4), {{1, 1}, {2, 1}, {2, bad}}};
        CHECK(message(p) == want, "pole, a hole's point not finite: " + message(p));
    }
}

int main() {
    test_overlapping_squares();
    test_l_shape();
    test_touching_and_disjoint();
    test_collinear_overlap();
    test_hole();
    test_operand_overlaps();
    test_sliver_and_precision();
    test_offset();
    test_offset_of_several_polygons();
    test_simplify();
    test_area_orient();
    test_convex_hull();
    test_locate();
    test_pole();
    if (g_fail) {
        std::printf("geom2d: %d of %d checks FAILED\n", g_fail, g_checks);
        return 1;
    }
    std::printf("geom2d: all %d checks passed\n", g_checks);
    return 0;
}
