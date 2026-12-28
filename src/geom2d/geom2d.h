// 2D polygon operations on polygons with holes: booleans, offsetting and simplification on Clipper2
// (the copy manifold's cross-section brings in), plus area, orientation, convex hull, point location
// and the pole of inaccessibility in plain double arithmetic.
//
// Data model. A Ring is one closed loop of (x, y) vertices, implicitly closed (a repeated first vertex
// at the end is dropped on input). A Polygon is a list of rings: ring 0 the outer boundary, the rest
// holes. Input rings may have any winding: each ring's role comes from its position, not its sign.
//
// Results of union / difference / intersection / xor / offset / simplify are canonical, so callers
// can pin them in tests without depending on Clipper2's internals:
//   - outer rings counter-clockwise (positive area), holes clockwise;
//   - each ring starts at its lowest-x vertex (lowest y among those);
//   - collinear and repeated vertices are removed;
//   - holes within a polygon, and the polygons themselves, are sorted by that start vertex (x, then y);
//   - an island inside a hole is a polygon of its own;
//   - zero-area pieces are dropped: an empty result is an empty list.
//
// Precision. The Clipper2-backed operations run on 64-bit integers: every coordinate is multiplied by
// 10^precision and rounded to the nearest integer, and results are divided back. So every input vertex
// is snapped to a grid of spacing 10^-precision first, and every output vertex (intersection points
// included) lies on that grid. Features thinner than the grid can vanish. This is what
// shapely.set_precision(geom, 10^-precision) does to a result. kDefaultPrecision is 8 (grid 1e-8),
// which keeps coordinates up to about 2e10 in range; a coordinate whose scaled value exceeds Clipper2's
// range (about 2.3e18) throws std::invalid_argument, as does a NaN or infinite coordinate.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace adacpp::geom2d {

using Point = std::array<double, 2>;
using Ring = std::vector<Point>;
using Polygon = std::vector<Ring>; // [0] outer, [1..] holes
using Polygons = std::vector<Polygon>;

constexpr int kDefaultPrecision = 8;
constexpr int kMinPrecision = -9;
constexpr int kMaxPrecision = 15;

enum class BoolOp { Union, Difference, Intersection, Xor };
enum class Join { Round, Miter, Square, Bevel };

// Parses "round" | "miter" (also "mitre") | "square" | "bevel"; anything else throws std::invalid_argument.
Join parse_join(const std::string &name);

// a OP b, with each operand the union of its polygons (overlaps within one operand are allowed).
Polygons boolean_op(BoolOp op, const Polygons &a, const Polygons &b, int precision = kDefaultPrecision);
// The union of all the polygons in `polys`.
Polygons union_all(const Polygons &polys, int precision = kDefaultPrecision);

// Offset of the region `polys` covers by `delta` (negative shrinks), with the given corner join.
// Shrinking joins the polygons first, so no gap opens along an edge two of them share. They join on the grid:
// where a vertex of one lies on a slanted edge of another and rounds off it, the gap that leaves (less
// than a grid step wide) is a boundary, and shrinking opens it. A vertex at that place in both avoids it.
// miter_limit is a multiple of |delta| (as Clipper2 and shapely's mitre_limit). arc_tolerance is the
// greatest distance a round join's chord may stray from the true arc; <= 0 means the default,
// |delta| * (1 - cos(pi / 64)): 64 segments per full circle, as many as shapely's default buffer
// (quad_segs=16) gives.
Polygons offset(const Polygons &polys, double delta, Join join = Join::Round, double miter_limit = 2.0,
                double arc_tolerance = 0.0, int precision = kDefaultPrecision);
double default_arc_tolerance(double delta);

// Ramer-Douglas-Peucker-style vertex removal per ring (Clipper2's SimplifyPaths): a vertex closer than
// epsilon to the line through its neighbours goes. The rings are then re-unioned, so a result is
// valid and canonical; rings that collapse are dropped.
Polygons simplify(const Polygons &polys, double epsilon, int precision = kDefaultPrecision);

// Signed shoelace area of one ring: positive when counter-clockwise.
double ring_area(const Ring &ring);
// Area of a polygon. Unsigned: |outer| - sum |hole|, whatever the windings. Signed: the sum of the
// signed ring areas as given, so a correctly oriented polygon (outer CCW, holes CW) gives the same
// value as unsigned, and a fully reversed one its negative.
double area(const Polygon &poly, bool signed_area = false);

// The polygon with its outer ring counter-clockwise and holes clockwise (ccw = true), or the reverse.
// A ring already in the wanted direction is returned unchanged; a reversed ring keeps its first vertex.
// Coordinates are not snapped.
Polygon orient(const Polygon &poly, bool ccw = true);

// Convex hull (Andrew's monotone chain, exact double predicates): counter-clockwise, starting at the
// lowest-x (then lowest-y) point, collinear points dropped. Fewer than 3 non-collinear points give
// the distinct extreme points (0, 1 or 2 of them).
Ring convex_hull(const std::vector<Point> &points);

// Location of each point relative to the polygon (holes included): 1 strictly inside, 0 on the
// boundary (an outer or a hole edge), -1 outside. A point is on the boundary if it lies exactly on
// an edge, or within `tol` of one.
std::vector<int8_t> locate_points(const Polygon &poly, const std::vector<Point> &pts, double tol = 0.0);

// Distance from p to the nearest edge of the polygon (any ring).
double boundary_distance(const Polygon &poly, const Point &p);

// The interior point farthest from the boundary (the centre of the largest inscribed circle) and that
// distance, found by the polylabel grid search to within `tolerance` of the optimal radius.
// The search is bounded: it evaluates at most `max_cells` cells. A shape whose best points form a
// ridge rather than a peak (a rectangle's midline, a constant-width strip) needs about
// ridge_length / tolerance cells, so a tolerance far below the shape's size can hit the budget; the
// search then stops with converged = false, and the radius is still the best found (within the
// largest bound left unexplored). A polygon with no area returns its first vertex and radius 0.
// A point that is not finite, in any ring, throws std::invalid_argument.
struct Pole {
    Point centre;
    double radius;
    bool converged;
};
constexpr size_t kDefaultMaxCells = size_t{1} << 20;
Pole pole_of_inaccessibility(const Polygon &poly, double tolerance, size_t max_cells = kDefaultMaxCells);

} // namespace adacpp::geom2d
