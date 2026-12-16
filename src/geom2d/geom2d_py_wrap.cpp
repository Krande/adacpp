// Python binding for the 2D polygon core (geom2d.h). Low level: it takes polygons already normalised
// by the adacpp.geom2d facade (lists of C-contiguous (n, 2) float64 arrays) and returns them the same
// way. OCC-free, so it is in every build, Pyodide included.
#include "geom2d_py_wrap.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nanobind/stl/pair.h>
#include <nanobind/stl/tuple.h>

#include "geom2d.h"

namespace g2 = adacpp::geom2d;

namespace {

using Arr2 = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using PyPolygon = std::vector<Arr2>;
using PyPolygons = std::vector<PyPolygon>;

g2::Ring to_ring(const Arr2 &a) {
    if (a.shape(0) > 0 && a.shape(1) != 2)
        throw std::invalid_argument("geom2d: a ring must be an (n, 2) array");
    g2::Ring r(a.shape(0));
    const double *d = a.data();
    for (size_t i = 0; i < r.size(); ++i)
        r[i] = {d[2 * i], d[2 * i + 1]};
    return r;
}

g2::Polygon to_polygon(const PyPolygon &p) {
    g2::Polygon out;
    out.reserve(p.size());
    for (const Arr2 &a : p)
        out.push_back(to_ring(a));
    return out;
}

g2::Polygons to_polygons(const PyPolygons &ps) {
    g2::Polygons out;
    out.reserve(ps.size());
    for (const PyPolygon &p : ps)
        out.push_back(to_polygon(p));
    return out;
}

nb::ndarray<nb::numpy, double, nb::ndim<2>> from_ring(const g2::Ring &r) {
    // The (n, 2) array owns a vector the capsule frees. Filled by push_back, so the element count and
    // the shape both come from the ring itself, with no index arithmetic to get wrong.
    const size_t n = r.size();
    auto *xy = new std::vector<double>();
    // An empty ring still gets a non-null data pointer: a (0, 2) array over reserved storage.
    xy->reserve(n == 0 ? 2 : 2 * n);
    for (const g2::Point &p : r) {
        xy->push_back(p[0]);
        xy->push_back(p[1]);
    }
    nb::capsule owner(xy, [](void *p) noexcept { delete static_cast<std::vector<double> *>(p); });
    return nb::ndarray<nb::numpy, double, nb::ndim<2>>(xy->data(), {n, 2}, owner);
}

nb::list from_polygon(const g2::Polygon &p) {
    nb::list l;
    for (const g2::Ring &r : p)
        l.append(from_ring(r));
    return l;
}

nb::list from_polygons(const g2::Polygons &ps) {
    nb::list l;
    for (const g2::Polygon &p : ps)
        l.append(from_polygon(p));
    return l;
}

g2::BoolOp parse_op(const std::string &op) {
    if (op == "union")
        return g2::BoolOp::Union;
    if (op == "difference")
        return g2::BoolOp::Difference;
    if (op == "intersection")
        return g2::BoolOp::Intersection;
    if (op == "xor")
        return g2::BoolOp::Xor;
    throw std::invalid_argument("geom2d: op must be union, difference, intersection or xor, got '" + op + "'");
}

} // namespace

void geom2d_module(nb::module_ &m) {
    m.attr("DEFAULT_PRECISION") = g2::kDefaultPrecision;
    m.attr("MIN_PRECISION") = g2::kMinPrecision;
    m.attr("MAX_PRECISION") = g2::kMaxPrecision;
    m.attr("DEFAULT_MAX_CELLS") = g2::kDefaultMaxCells;

    m.def(
        "boolean_op",
        [](const std::string &op, const PyPolygons &a, const PyPolygons &b, int precision) {
            const g2::Polygons pa = to_polygons(a), pb = to_polygons(b);
            g2::Polygons r;
            {
                nb::gil_scoped_release nogil;
                r = g2::boolean_op(parse_op(op), pa, pb, precision);
            }
            return from_polygons(r);
        },
        "op"_a, "a"_a, "b"_a, "precision"_a = g2::kDefaultPrecision,
        "a OP b (op: union|difference|intersection|xor) on lists of polygons; see adacpp.geom2d.");
    m.def(
        "union_all",
        [](const PyPolygons &polys, int precision) {
            const g2::Polygons p = to_polygons(polys);
            g2::Polygons r;
            {
                nb::gil_scoped_release nogil;
                r = g2::union_all(p, precision);
            }
            return from_polygons(r);
        },
        "polys"_a, "precision"_a = g2::kDefaultPrecision, "Union of a list of polygons; see adacpp.geom2d.");
    m.def(
        "offset",
        [](const PyPolygons &polys, double delta, const std::string &join, double miter_limit, double arc_tolerance,
           int precision) {
            const g2::Polygons p = to_polygons(polys);
            const g2::Join j = g2::parse_join(join);
            g2::Polygons r;
            {
                nb::gil_scoped_release nogil;
                r = g2::offset(p, delta, j, miter_limit, arc_tolerance, precision);
            }
            return from_polygons(r);
        },
        "polys"_a, "delta"_a, "join"_a = "round", "miter_limit"_a = 2.0, "arc_tolerance"_a = 0.0,
        "precision"_a = g2::kDefaultPrecision, "Offset (buffer) a list of polygons; see adacpp.geom2d.");
    m.def(
        "simplify",
        [](const PyPolygons &polys, double epsilon, int precision) {
            return from_polygons(g2::simplify(to_polygons(polys), epsilon, precision));
        },
        "polys"_a, "epsilon"_a, "precision"_a = g2::kDefaultPrecision,
        "Simplify a list of polygons; see adacpp.geom2d.");
    m.def(
        "area", [](const PyPolygon &poly, bool signed_area) { return g2::area(to_polygon(poly), signed_area); },
        "poly"_a, "signed"_a = false, "Area of one polygon; see adacpp.geom2d.");
    m.def(
        "orient", [](const PyPolygon &poly, bool ccw) { return from_polygon(g2::orient(to_polygon(poly), ccw)); },
        "poly"_a, "ccw"_a = true, "Orient one polygon; see adacpp.geom2d.");
    m.def(
        "convex_hull", [](const Arr2 &points) { return from_ring(g2::convex_hull(to_ring(points))); }, "points"_a,
        "Convex hull of an (n, 2) array; see adacpp.geom2d.");
    m.def(
        "locate_points",
        [](const PyPolygon &poly, const Arr2 &pts, double tol) {
            auto *codes = new std::vector<int8_t>(g2::locate_points(to_polygon(poly), to_ring(pts), tol));
            nb::capsule owner(codes, [](void *p) noexcept { delete static_cast<std::vector<int8_t> *>(p); });
            return nb::ndarray<nb::numpy, int8_t, nb::ndim<1>>(codes->data(), {codes->size()}, owner);
        },
        "poly"_a, "pts"_a, "tol"_a = 0.0, "1 inside, 0 on the boundary, -1 outside, per point; see adacpp.geom2d.");
    m.def(
        "pole_of_inaccessibility",
        [](const PyPolygon &poly, double tolerance, size_t max_cells) {
            const g2::Pole p = g2::pole_of_inaccessibility(to_polygon(poly), tolerance, max_cells);
            return nb::make_tuple(p.centre[0], p.centre[1], p.radius, p.converged);
        },
        "poly"_a, "tolerance"_a, "max_cells"_a = g2::kDefaultMaxCells,
        "(x, y, radius, converged) of the largest inscribed circle; see adacpp.geom2d.");
}
