// embind entry point for the 2D polygon core (geom2d.h): the same C++ as adacpp.geom2d in Python.
//
// A standalone module, independent of Pyodide: Clipper2 and the standard library, nothing else.
//
// JS (ES module):
//     import createAdacppGeom2d from "./adacpp_geom2d.js";
//     const g = await createAdacppGeom2d();
//     // A ring is a Float64Array (or number array) of x, y pairs, implicitly closed; a polygon is an
//     // array of rings (ring 0 outer, then holes, any winding); an operand is an array of polygons.
//     const u = g.union([[sq1]], [[sq2]], 8);         // -> array of polygons of Float64Array rings
//     g.unionAll(polys, 8); g.difference(a, b, 8); g.intersection(a, b, 8); g.xor(a, b, 8);
//     g.offset(polys, delta, "round" | "miter" | "square" | "bevel", miterLimit, arcTolerance, 8);
//     g.simplify(polys, epsilon, 8);
//     g.area(poly, signed); g.orient(poly, ccw); g.convexHull(points);
//     g.locatePoints(poly, points, tol);              // Int8Array: 1 inside, 0 boundary, -1 outside
//     g.poleOfInaccessibility(poly, tolerance, maxCells); // {x, y, radius, converged}
//     g.defaultPrecision();                           // 8
// Every argument is required (embind has no defaults): pass 0 for arcTolerance to get the default.
// Results are canonical as in geom2d.h. Bad input throws a JS Error carrying the message.
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <emscripten/bind.h>
#include <emscripten/val.h>

#include "geom2d.h"

namespace g2 = adacpp::geom2d;
using emscripten::val;

namespace {

g2::Ring to_ring(const val &v) {
    const std::vector<double> xy = emscripten::convertJSArrayToNumberVector<double>(v);
    if (xy.size() % 2)
        throw std::invalid_argument("geom2d: a ring must hold x, y pairs (even length)");
    g2::Ring r(xy.size() / 2);
    for (size_t i = 0; i < r.size(); ++i)
        r[i] = {xy[2 * i], xy[2 * i + 1]};
    return r;
}

g2::Polygon to_polygon(const val &v) {
    g2::Polygon p;
    const unsigned n = v["length"].as<unsigned>();
    for (unsigned i = 0; i < n; ++i)
        p.push_back(to_ring(v[i]));
    return p;
}

g2::Polygons to_polygons(const val &v) {
    g2::Polygons ps;
    const unsigned n = v["length"].as<unsigned>();
    for (unsigned i = 0; i < n; ++i)
        ps.push_back(to_polygon(v[i]));
    return ps;
}

val from_ring(const g2::Ring &r) {
    std::vector<double> xy;
    xy.reserve(2 * r.size());
    for (const g2::Point &p : r)
        xy.push_back(p[0]), xy.push_back(p[1]);
    // .slice(): copy out of the heap view before xy goes away.
    return val::global("Float64Array").new_(emscripten::typed_memory_view(xy.size(), xy.data())).call<val>("slice");
}

val from_polygon(const g2::Polygon &p) {
    val a = val::array();
    for (const g2::Ring &r : p)
        a.call<void>("push", from_ring(r));
    return a;
}

val from_polygons(const g2::Polygons &ps) {
    val a = val::array();
    for (const g2::Polygon &p : ps)
        a.call<void>("push", from_polygon(p));
    return a;
}

template <typename F> val guarded(F f) {
    try {
        return f();
    } catch (const std::exception &e) {
        val::global("Error").new_(std::string(e.what())).throw_();
    }
    return val::undefined();
}

val bool_op(g2::BoolOp op, val a, val b, int precision) {
    return guarded([&] { return from_polygons(g2::boolean_op(op, to_polygons(a), to_polygons(b), precision)); });
}

val union_js(val a, val b, int precision) {
    return bool_op(g2::BoolOp::Union, a, b, precision);
}
val difference_js(val a, val b, int precision) {
    return bool_op(g2::BoolOp::Difference, a, b, precision);
}
val intersection_js(val a, val b, int precision) {
    return bool_op(g2::BoolOp::Intersection, a, b, precision);
}
val xor_js(val a, val b, int precision) {
    return bool_op(g2::BoolOp::Xor, a, b, precision);
}

val union_all_js(val polys, int precision) {
    return guarded([&] { return from_polygons(g2::union_all(to_polygons(polys), precision)); });
}

val offset_js(val polys, double delta, std::string join, double miter_limit, double arc_tolerance, int precision) {
    return guarded([&] {
        return from_polygons(
            g2::offset(to_polygons(polys), delta, g2::parse_join(join), miter_limit, arc_tolerance, precision));
    });
}

val simplify_js(val polys, double epsilon, int precision) {
    return guarded([&] { return from_polygons(g2::simplify(to_polygons(polys), epsilon, precision)); });
}

val area_js(val poly, bool signed_area) {
    return guarded([&] { return val(g2::area(to_polygon(poly), signed_area)); });
}

val orient_js(val poly, bool ccw) {
    return guarded([&] { return from_polygon(g2::orient(to_polygon(poly), ccw)); });
}

val convex_hull_js(val points) {
    return guarded([&] { return from_ring(g2::convex_hull(to_ring(points))); });
}

val locate_points_js(val poly, val points, double tol) {
    return guarded([&] {
        const std::vector<int8_t> c = g2::locate_points(to_polygon(poly), to_ring(points), tol);
        return val::global("Int8Array").new_(emscripten::typed_memory_view(c.size(), c.data())).call<val>("slice");
    });
}

val pole_js(val poly, double tolerance, double max_cells) {
    return guarded([&] {
        const g2::Pole p = g2::pole_of_inaccessibility(to_polygon(poly), tolerance, static_cast<size_t>(max_cells));
        val o = val::object();
        o.set("x", p.centre[0]);
        o.set("y", p.centre[1]);
        o.set("radius", p.radius);
        o.set("converged", p.converged);
        return o;
    });
}

int default_precision() {
    return g2::kDefaultPrecision;
}

} // namespace

EMSCRIPTEN_BINDINGS(adacpp_geom2d) {
    emscripten::function("union", &union_js);
    emscripten::function("unionAll", &union_all_js);
    emscripten::function("difference", &difference_js);
    emscripten::function("intersection", &intersection_js);
    emscripten::function("xor", &xor_js);
    emscripten::function("offset", &offset_js);
    emscripten::function("simplify", &simplify_js);
    emscripten::function("area", &area_js);
    emscripten::function("orient", &orient_js);
    emscripten::function("convexHull", &convex_hull_js);
    emscripten::function("locatePoints", &locate_points_js);
    emscripten::function("poleOfInaccessibility", &pole_js);
    emscripten::function("defaultPrecision", &default_precision);
}
