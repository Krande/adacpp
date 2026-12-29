// See geom2d.h for the data model, the canonical result form and the precision contract.
#include "geom2d.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <numbers>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>

#include <clipper2/clipper.h>

namespace adacpp::geom2d {

namespace {

using Clipper2Lib::Path64;
using Clipper2Lib::Paths64;
using Clipper2Lib::Point64;
using Clipper2Lib::PolyPath64;
using Clipper2Lib::PolyTree64;

// ---- integer grid --------------------------------------------------------------------------------

struct Grid {
    double scale;
    double inv;
};

Grid make_grid(int precision) {
    if (precision < kMinPrecision || precision > kMaxPrecision)
        throw std::invalid_argument("geom2d: precision must be between " + std::to_string(kMinPrecision) + " and " +
                                    std::to_string(kMaxPrecision) + ", got " + std::to_string(precision));
    // 10^p is exact in a double for 0 <= p <= 22; for p < 0 divide, so 10^-p stays exact too.
    const double s = precision >= 0 ? std::pow(10.0, precision) : 1.0 / std::pow(10.0, -precision);
    return {s, 1.0 / s};
}

int64_t to_int(double v, const Grid &g) {
    static const double lim = static_cast<double>(Clipper2Lib::MAX_COORD);
    if (!std::isfinite(v))
        throw std::invalid_argument("geom2d: coordinate is not finite");
    const double s = std::nearbyint(v * g.scale);
    if (std::fabs(s) > lim)
        throw std::invalid_argument("geom2d: coordinate " + std::to_string(v) +
                                    " is out of range for the precision (|x| * 10^precision must stay below " +
                                    std::to_string(lim) + ")");
    return static_cast<int64_t>(s);
}

// Snap one ring to the grid: drop a closing duplicate, repeated and collinear vertices.
Path64 snap_ring(const Ring &ring, const Grid &g) {
    Path64 p;
    p.reserve(ring.size());
    for (const Point &pt : ring) {
        Point64 q(to_int(pt[0], g), to_int(pt[1], g));
        if (p.empty() || !(p.back() == q))
            p.push_back(q);
    }
    while (p.size() > 1 && p.front() == p.back())
        p.pop_back();
    return p;
}

// Remove repeated and collinear vertices in place (exact, on integers), cyclically.
void strip_collinear(Path64 &p) {
    bool changed = true;
    while (changed && p.size() >= 3) {
        changed = false;
        Path64 out;
        out.reserve(p.size());
        const size_t n = p.size();
        for (size_t i = 0; i < n; ++i) {
            const Point64 &prev = out.empty() ? p[(i + n - 1) % n] : out.back();
            const Point64 &cur = p[i];
            const Point64 &next = p[(i + 1) % n];
            if (cur == prev || cur == next || Clipper2Lib::IsCollinear(prev, cur, next)) {
                changed = true;
                continue;
            }
            out.push_back(cur);
        }
        p.swap(out);
    }
    if (p.size() < 3)
        p.clear();
}

// Every ring of every polygon, snapped, with outers positive (CCW) and holes negative (CW). A polygon
// whose outer ring has no area contributes nothing, holes included.
Paths64 to_paths(const Polygons &polys, const Grid &g) {
    Paths64 out;
    for (const Polygon &poly : polys) {
        for (size_t r = 0; r < poly.size(); ++r) {
            Path64 p = snap_ring(poly[r], g);
            strip_collinear(p);
            const double a = p.empty() ? 0.0 : Clipper2Lib::Area(p);
            if (a == 0.0) {
                if (r == 0)
                    break;
                continue;
            }
            const bool want_positive = r == 0;
            if ((a > 0) != want_positive)
                std::reverse(p.begin(), p.end());
            out.push_back(std::move(p));
        }
    }
    return out;
}

// ---- canonical results ---------------------------------------------------------------------------

bool less_pt(const Point64 &a, const Point64 &b) {
    return a.x != b.x ? a.x < b.x : a.y < b.y;
}

// Orientation (outer CCW / hole CW) and the start at the lowest-x-then-lowest-y vertex.
void canonical_ring(Path64 &p, bool outer) {
    strip_collinear(p);
    if (p.empty())
        return;
    if ((Clipper2Lib::Area(p) > 0) != outer)
        std::reverse(p.begin(), p.end());
    auto it = std::min_element(p.begin(), p.end(), less_pt);
    std::rotate(p.begin(), it, p.end());
}

bool less_ring(const Path64 &a, const Path64 &b) {
    return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end(), less_pt);
}

bool less_poly(const Paths64 &a, const Paths64 &b) {
    return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end(), less_ring);
}

// Walk a PolyTree: each outer node becomes a polygon with its child holes; an island inside a hole
// is a polygon of its own.
void collect(const PolyPath64 &node, std::vector<Paths64> &out) {
    for (const auto &outer : node) {
        Paths64 poly;
        Path64 o = outer->Polygon();
        canonical_ring(o, true);
        if (o.empty())
            continue;
        poly.push_back(std::move(o));
        Paths64 holes;
        for (const auto &hole : *outer) {
            Path64 h = hole->Polygon();
            canonical_ring(h, false);
            if (!h.empty())
                holes.push_back(std::move(h));
            collect(*hole, out);
        }
        std::sort(holes.begin(), holes.end(), less_ring);
        for (auto &h : holes)
            poly.push_back(std::move(h));
        out.push_back(std::move(poly));
    }
}

Polygons to_polygons(const std::vector<Paths64> &polys, const Grid &g) {
    Polygons out;
    out.reserve(polys.size());
    for (const Paths64 &poly : polys) {
        Polygon dp;
        dp.reserve(poly.size());
        for (const Path64 &ring : poly) {
            Ring r;
            r.reserve(ring.size());
            for (const Point64 &q : ring)
                r.push_back({static_cast<double>(q.x) * g.inv, static_cast<double>(q.y) * g.inv});
            dp.push_back(std::move(r));
        }
        out.push_back(std::move(dp));
    }
    return out;
}

Clipper2Lib::ClipType clip_type(BoolOp op) {
    switch (op) {
    case BoolOp::Union:
        return Clipper2Lib::ClipType::Union;
    case BoolOp::Difference:
        return Clipper2Lib::ClipType::Difference;
    case BoolOp::Intersection:
        return Clipper2Lib::ClipType::Intersection;
    case BoolOp::Xor:
        return Clipper2Lib::ClipType::Xor;
    }
    throw std::invalid_argument("geom2d: unknown boolean op");
}

// The canonical polygons of a boolean, still on the grid.
std::vector<Paths64> run_on_grid(Clipper2Lib::ClipType ct, const Paths64 &a, const Paths64 *b) {
    Clipper2Lib::Clipper64 c;
    c.AddSubject(a);
    if (b)
        c.AddClip(*b);
    PolyTree64 tree;
    // Positive: with outers CCW and holes CW, a point is inside an operand when more outers than
    // holes wind round it -- the union of the operand's polygons, whatever their overlaps.
    if (!c.Execute(ct, Clipper2Lib::FillRule::Positive, tree))
        throw std::runtime_error("geom2d: Clipper2 failed");
    std::vector<Paths64> polys;
    collect(tree, polys);
    std::sort(polys.begin(), polys.end(), less_poly);
    return polys;
}

Polygons run(Clipper2Lib::ClipType ct, const Paths64 &a, const Paths64 *b, const Grid &g) {
    return to_polygons(run_on_grid(ct, a, b), g);
}

// The rings of the region the paths cover: no two of them overlap or share an edge. An outer ring comes
// before its holes, which Clipper2's offset relies on: it takes the orientation of all the rings from
// the lowest one, the first of them when two touch there.
Paths64 joined(const Paths64 &paths) {
    Paths64 out;
    for (Paths64 &poly : run_on_grid(Clipper2Lib::ClipType::Union, paths, nullptr))
        std::move(poly.begin(), poly.end(), std::back_inserter(out));
    return out;
}

// ---- double-precision helpers --------------------------------------------------------------------

void require_finite(const std::vector<Point> &points, const char *function) {
    for (const Point &p : points)
        if (!std::isfinite(p[0]) || !std::isfinite(p[1]))
            throw std::invalid_argument(std::string("geom2d: ") + function + " point is not finite");
}

// The ring without a repeated closing vertex.
size_t ring_size(const Ring &r) {
    size_t n = r.size();
    while (n > 1 && r[n - 1] == r[0])
        --n;
    return n;
}

double seg_dist2(const Point &p, const Point &a, const Point &b) {
    const double dx = b[0] - a[0], dy = b[1] - a[1];
    const double len2 = dx * dx + dy * dy;
    double t = 0.0;
    if (len2 > 0.0)
        t = std::clamp(((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2, 0.0, 1.0);
    const double ex = a[0] + t * dx - p[0], ey = a[1] + t * dy - p[1];
    return ex * ex + ey * ey;
}

bool on_segment(const Point &p, const Point &a, const Point &b) {
    const double cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
    return cross == 0.0 && p[0] >= std::min(a[0], b[0]) && p[0] <= std::max(a[0], b[0]) &&
           p[1] >= std::min(a[1], b[1]) && p[1] <= std::max(a[1], b[1]);
}

// Even-odd over every ring (holes included), so the windings do not matter.
bool inside_even_odd(const Polygon &poly, const Point &p) {
    bool in = false;
    for (const Ring &r : poly) {
        const size_t n = ring_size(r);
        for (size_t i = 0, j = n - 1; i < n; j = i++) {
            const Point &a = r[i], &b = r[j];
            if ((a[1] > p[1]) != (b[1] > p[1])) {
                const double x = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
                if (p[0] < x)
                    in = !in;
            }
        }
    }
    return in;
}

double cross3(const Point &o, const Point &a, const Point &b) {
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
}

} // namespace

// ---- public API ----------------------------------------------------------------------------------

Join parse_join(const std::string &name) {
    if (name == "round")
        return Join::Round;
    if (name == "miter" || name == "mitre")
        return Join::Miter;
    if (name == "square")
        return Join::Square;
    if (name == "bevel")
        return Join::Bevel;
    throw std::invalid_argument("geom2d: join must be round, miter, square or bevel, got '" + name + "'");
}

Polygons boolean_op(BoolOp op, const Polygons &a, const Polygons &b, int precision) {
    const Grid g = make_grid(precision);
    const Paths64 pa = to_paths(a, g), pb = to_paths(b, g);
    return run(clip_type(op), pa, &pb, g);
}

Polygons union_all(const Polygons &polys, int precision) {
    const Grid g = make_grid(precision);
    return run(Clipper2Lib::ClipType::Union, to_paths(polys, g), nullptr, g);
}

double default_arc_tolerance(double delta) {
    return std::fabs(delta) * (1.0 - std::cos(std::numbers::pi / 64.0));
}

Polygons offset(const Polygons &polys, double delta, Join join, double miter_limit, double arc_tolerance,
                int precision) {
    const Grid g = make_grid(precision);
    if (!std::isfinite(delta))
        throw std::invalid_argument("geom2d: offset delta is not finite");
    Paths64 paths = to_paths(polys, g);
    if (delta == 0.0)
        return run(Clipper2Lib::ClipType::Union, paths, nullptr, g);
    // Clipper2 moves every ring by itself. Growing rings still cover the grown region, but shrinking ones
    // would open a gap along each edge two polygons share, so shrink the rings of the joined region.
    if (delta < 0.0)
        paths = joined(paths);
    if (arc_tolerance <= 0.0)
        arc_tolerance = default_arc_tolerance(delta);
    Clipper2Lib::JoinType jt = Clipper2Lib::JoinType::Round;
    switch (join) {
    case Join::Round:
        jt = Clipper2Lib::JoinType::Round;
        break;
    case Join::Miter:
        jt = Clipper2Lib::JoinType::Miter;
        break;
    case Join::Square:
        jt = Clipper2Lib::JoinType::Square;
        break;
    case Join::Bevel:
        jt = Clipper2Lib::JoinType::Bevel;
        break;
    }
    Clipper2Lib::ClipperOffset co(miter_limit, arc_tolerance * g.scale);
    co.AddPaths(paths, jt, Clipper2Lib::EndType::Polygon);
    Paths64 out;
    co.Execute(delta * g.scale, out);
    if (co.ErrorCode())
        throw std::runtime_error("geom2d: Clipper2 offset failed (error " + std::to_string(co.ErrorCode()) + ")");
    // Re-union the offset rings for the outer / hole nesting (and the canonical form).
    for (Path64 &p : out)
        strip_collinear(p);
    std::erase_if(out, [](const Path64 &p) { return p.empty(); });
    return run(Clipper2Lib::ClipType::Union, out, nullptr, g);
}

Polygons simplify(const Polygons &polys, double epsilon, int precision) {
    const Grid g = make_grid(precision);
    if (!(epsilon >= 0.0))
        throw std::invalid_argument("geom2d: simplify epsilon must be >= 0");
    Paths64 paths = Clipper2Lib::SimplifyPaths(to_paths(polys, g), epsilon * g.scale, true);
    for (Path64 &p : paths)
        strip_collinear(p);
    std::erase_if(paths, [](const Path64 &p) { return p.empty(); });
    return run(Clipper2Lib::ClipType::Union, paths, nullptr, g);
}

double ring_area(const Ring &ring) {
    const size_t n = ring_size(ring);
    if (n < 3)
        return 0.0;
    // Shoelace about the first vertex, which keeps the products small for far-from-origin rings.
    const Point &o = ring[0];
    double a = 0.0;
    for (size_t i = 1; i + 1 < n; ++i)
        a += cross3(o, ring[i], ring[i + 1]);
    return 0.5 * a;
}

double area(const Polygon &poly, bool signed_area) {
    double a = 0.0;
    for (size_t r = 0; r < poly.size(); ++r) {
        const double ra = ring_area(poly[r]);
        if (signed_area)
            a += ra;
        else
            a += r == 0 ? std::fabs(ra) : -std::fabs(ra);
    }
    return a;
}

Polygon orient(const Polygon &poly, bool ccw) {
    Polygon out = poly;
    for (size_t r = 0; r < out.size(); ++r) {
        const double a = ring_area(out[r]);
        const bool want_positive = (r == 0) == ccw;
        if (a != 0.0 && (a > 0) != want_positive && out[r].size() > 1)
            std::reverse(out[r].begin() + 1, out[r].end());
    }
    return out;
}

Ring convex_hull(const std::vector<Point> &points) {
    require_finite(points, "convex_hull");
    std::vector<Point> pts = points;
    std::sort(pts.begin(), pts.end());
    pts.erase(std::unique(pts.begin(), pts.end()), pts.end());
    if (pts.size() < 3)
        return pts;
    Ring h(2 * pts.size());
    size_t k = 0;
    for (size_t i = 0; i < pts.size(); ++i) { // lower hull
        while (k >= 2 && cross3(h[k - 2], h[k - 1], pts[i]) <= 0)
            --k;
        h[k++] = pts[i];
    }
    for (size_t i = pts.size() - 1, t = k + 1; i-- > 0;) { // upper hull
        while (k >= t && cross3(h[k - 2], h[k - 1], pts[i]) <= 0)
            --k;
        h[k++] = pts[i];
    }
    h.resize(k - 1);  // the last point repeats the first
    if (h.size() < 3) // all collinear: the two extremes
        h = {pts.front(), pts.back()};
    return h;
}

std::vector<int8_t> locate_points(const Polygon &poly, const std::vector<Point> &pts, double tol) {
    std::vector<int8_t> out(pts.size(), -1);
    const double tol2 = tol > 0.0 ? tol * tol : -1.0;
    for (size_t k = 0; k < pts.size(); ++k) {
        const Point &p = pts[k];
        bool boundary = false;
        for (const Ring &r : poly) {
            const size_t n = ring_size(r);
            for (size_t i = 0, j = n - 1; i < n && !boundary; j = i++)
                boundary = on_segment(p, r[j], r[i]) || (tol2 >= 0.0 && seg_dist2(p, r[j], r[i]) <= tol2);
            if (boundary)
                break;
        }
        if (boundary)
            out[k] = 0;
        else if (!poly.empty() && inside_even_odd(poly, p))
            out[k] = 1;
    }
    return out;
}

double boundary_distance(const Polygon &poly, const Point &p) {
    double d2 = std::numeric_limits<double>::infinity();
    for (const Ring &r : poly) {
        const size_t n = ring_size(r);
        for (size_t i = 0, j = n - 1; i < n; j = i++)
            d2 = std::min(d2, seg_dist2(p, r[j], r[i]));
    }
    return std::sqrt(d2);
}

Pole pole_of_inaccessibility(const Polygon &poly, double tolerance, size_t max_cells) {
    if (!(tolerance > 0.0))
        throw std::invalid_argument("geom2d: pole_of_inaccessibility tolerance must be > 0");
    if (poly.empty() || poly[0].empty())
        throw std::invalid_argument("geom2d: pole_of_inaccessibility of an empty polygon");
    for (const Ring &r : poly)
        require_finite(r, "pole_of_inaccessibility");
    const Polygon p = orient(poly, true);
    if (area(p) <= 0.0)
        return {p[0][0], 0.0, true};

    double minx = p[0][0][0], maxx = minx, miny = p[0][0][1], maxy = miny;
    for (const Point &q : p[0]) {
        minx = std::min(minx, q[0]), maxx = std::max(maxx, q[0]);
        miny = std::min(miny, q[1]), maxy = std::max(maxy, q[1]);
    }
    // Square cells of the shorter bbox side, but never more than 256 along the longer one, so a long
    // thin shape does not seed millions of cells (the bound d + h sqrt2 holds for any cell size).
    const double cell_size = std::max(std::min(maxx - minx, maxy - miny), std::max(maxx - minx, maxy - miny) / 256);

    // polylabel (Agafonkin): cells ordered by the best distance any point inside them could have.
    struct Cell {
        double x, y, h, d, max;
    };
    auto make = [&](double x, double y, double h) {
        const Point c{x, y};
        const double dist = boundary_distance(p, c);
        const double d = inside_even_odd(p, c) ? dist : -dist;
        return Cell{x, y, h, d, d + h * std::numbers::sqrt2};
    };
    auto cmp = [](const Cell &a, const Cell &b) { return a.max < b.max; };
    std::priority_queue<Cell, std::vector<Cell>, decltype(cmp)> queue(cmp);

    // Cover the bbox with whole cells, counted rather than stepped, so no rounding accumulates.
    const double h0 = cell_size / 2;
    const auto nx = std::max<size_t>(1, static_cast<size_t>(std::ceil((maxx - minx) / cell_size)));
    const auto ny = std::max<size_t>(1, static_cast<size_t>(std::ceil((maxy - miny) / cell_size)));
    for (size_t i = 0; i < nx; ++i)
        for (size_t j = 0; j < ny; ++j)
            queue.push(make(minx + (static_cast<double>(i) * cell_size) + h0,
                            miny + (static_cast<double>(j) * cell_size) + h0, h0));

    // Seed with the area centroid (the usual answer for convex shapes), then the bbox centre.
    double cx = 0, cy = 0, a6 = 0;
    for (const Ring &r : p) {
        const size_t n = ring_size(r);
        for (size_t i = 0, j = n - 1; i < n; j = i++) {
            const double f = r[j][0] * r[i][1] - r[i][0] * r[j][1];
            cx += (r[j][0] + r[i][0]) * f;
            cy += (r[j][1] + r[i][1]) * f;
            a6 += 3 * f;
        }
    }
    Cell best = a6 != 0.0 ? make(cx / a6, cy / a6, 0) : make(p[0][0][0], p[0][0][1], 0);
    const Cell bbox = make(minx + (maxx - minx) / 2, miny + (maxy - miny) / 2, 0);
    if (bbox.d > best.d)
        best = bbox;

    size_t cells = queue.size() + 2;
    bool converged = true;
    while (!queue.empty()) {
        if (cells >= max_cells) {
            converged = false;
            break;
        }
        const Cell c = queue.top();
        queue.pop();
        if (c.d > best.d)
            best = c;
        if (c.max - best.d <= tolerance)
            continue;
        const double h = c.h / 2;
        queue.push(make(c.x - h, c.y - h, h));
        queue.push(make(c.x + h, c.y - h, h));
        queue.push(make(c.x - h, c.y + h, h));
        queue.push(make(c.x + h, c.y + h, h));
        cells += 4;
    }
    return {{best.x, best.y}, std::max(best.d, 0.0), converged};
}

} // namespace adacpp::geom2d
