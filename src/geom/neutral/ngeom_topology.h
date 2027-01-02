// NGEOM neutral topology — edges, loops, face-surfaces (spec §6). The decoded form the
// tessellator consumes. A loop knows how to discretize itself into an ordered 3D polyline.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "ngeom_curves.h"
#include "ngeom_math.h"
#include "ngeom_surfaces.h"

namespace adacpp::ngeom {

// Parameter t of the point on the ellipse (rx cos t, ry sin t) nearest to the in-plane point (x, y):
// the orthogonal projection, not just the eccentric-anomaly guess atan2(y/ry, x/rx).
//
// The two agree only for a circle or for a point exactly on the ellipse. A STEP vertex sits on its
// edge curve only to within the file's tolerance, and dividing by the radii stretches the
// off-curve (normal) error by rx/ry relative to the along-curve offset. On an eccentric ellipse the
// guess can then put two vertices a few microns apart in the WRONG order: the arc from a to b, which
// should be tiny, wraps the other way into nearly the full ellipse. (Seen on a vendor robot STEP: a
// 165.8 x 3.86 ellipse edge 0.004 long came out ~330 long; the cone face it bounded then wrapped
// round the near-cylinder to its apex 4 m away.) Newton on the squared distance, started from the
// guess, keeps only steps that bring the point closer.
inline double ellipse_param(double rx, double ry, double x, double y) {
    double t = std::atan2(y / ry, x / rx);
    if (std::abs(std::abs(rx) - std::abs(ry)) <= 1e-12 * std::max(std::abs(rx), std::abs(ry)))
        return t; // circle: the guess is already the projection
    auto dist2 = [&](double s) {
        double ex = rx * std::cos(s) - x, ey = ry * std::sin(s) - y;
        return ex * ex + ey * ey;
    };
    double best = dist2(t);
    for (int it = 0; it < 32; ++it) {
        double c = std::cos(t), s = std::sin(t);
        double ex = rx * c - x, ey = ry * s - y;
        double g = -rx * s * ex + ry * c * ey;                                    // (1/2) d/dt |P(t)-q|^2
        double h = rx * rx * s * s + ry * ry * c * c - rx * c * ex - ry * s * ey; // (1/2) d2/dt2
        if (!(h > 0.0))
            break; // not locally convex: keep the current (closer) estimate
        double step = std::clamp(g / h, -0.5, 0.5);
        double tn = t - step, dn = dist2(tn);
        if (dn > best)
            break;
        t = tn;
        best = dn;
        if (std::abs(step) < 1e-15)
            break;
    }
    return t;
}

// Discretize a circular/elliptical arc between two 3D endpoints by projecting them onto the
// curve to recover the angular parameter range — a port of model.rs curve_polyline's
// CIRCLE/ELLIPSE arm. The reference never trusts stored edge parameters; it always rebuilds the arc
// from (frame, radii, vertex_a, vertex_b), handling the closed (a==b → full 2pi) case. We mirror
// that so a closed-circle edge whose `has_params` was dropped upstream doesn't collapse to a
// single point (and drop its whole face).
inline std::vector<Vec3> discretize_arc(const Frame &f, double rx, double ry, const Vec3 &a, const Vec3 &b,
                                        double deflection, double max_angle) {
    auto ang = [&](const Vec3 &pt) {
        Vec3 d = f.to_local(pt);
        return ellipse_param(rx, ry, d.x, d.y);
    };
    double t0 = ang(a);
    double t1 = ang(b);
    bool full = (a - b).norm() < 1e-9 * (1.0 + std::abs(rx));
    if (full) {
        t1 = t0 + TWO_PI;
    } else {
        while (t1 <= t0 + 1e-12)
            t1 += TWO_PI;
    }
    double step = angle_step(std::max(std::abs(rx), std::abs(ry)), deflection, max_angle);
    int nseg = std::max(2, (int) std::ceil((t1 - t0) / step));
    std::vector<Vec3> pts;
    pts.reserve(nseg + 1);
    for (int i = 0; i <= nseg; ++i) {
        double t = t0 + (t1 - t0) * i / nseg;
        pts.push_back(f.to_world(rx * std::cos(t), ry * std::sin(t), 0.0));
    }
    pts.front() = a; // snap exactly to the topological vertices
    pts.back() = b;
    return pts;
}

// Faithful port of model.rs align_polyline_to_vertices: a basis curve is sampled over its
// FULL natural domain, but the edge trims it to an interior stretch between vertices a,b. Exporters
// close closed edges at a vertex away from the curve's own seam, so blindly snapping the curve's
// natural endpoints onto a,b would fold the polyline through long false chords. Instead: if the
// sampled endpoints already sit on a,b keep it; if the basis curve is closed, walk the ring forward
// from nearest(a) to nearest(b); else trim the open curve to [nearest(a), nearest(b)].
inline std::vector<Vec3> align_polyline_to_vertices(const std::vector<Vec3> &pts, const Vec3 &a, const Vec3 &b) {
    const size_t n = pts.size();
    if (n < 3)
        return pts;
    double step = 0.0, len = 0.0;
    for (size_t i = 1; i < n; ++i) {
        double d = (pts[i] - pts[i - 1]).norm();
        step = std::max(step, d);
        len += d;
    }
    const double tol = std::max(step, 1e-12);
    if ((pts[0] - a).norm() <= tol && (pts[n - 1] - b).norm() <= tol)
        return pts; // common case
    auto nearest = [](const Vec3 &q, const std::vector<Vec3> &ring) {
        size_t bi = 0;
        double bd = std::numeric_limits<double>::max();
        for (size_t i = 0; i < ring.size(); ++i) {
            double d = (ring[i] - q).norm();
            if (d < bd) {
                bd = d;
                bi = i;
            }
        }
        return bi;
    };
    if ((pts[0] - pts[n - 1]).norm() <= 1e-6 * std::max(len, 1e-9)) {
        // closed basis curve: walk the ring forward from a to b through the curve's seam
        std::vector<Vec3> ring(pts.begin(), pts.end() - 1);
        const size_t m = ring.size();
        const size_t ia = nearest(a, ring);
        size_t span;
        if ((a - b).norm() <= tol) {
            span = m; // closed edge: the full ring, re-seamed at the vertex
        } else {
            const size_t ib = nearest(b, ring);
            if (ia == ib)
                return pts; // degenerate trim: keep the old behaviour
            span = (ib + m - ia) % m;
        }
        std::vector<Vec3> out;
        out.reserve(span + 1);
        for (size_t k = 0; k <= span; ++k)
            out.push_back(ring[(ia + k) % m]);
        return out;
    }
    // open curve trimmed to an interior stretch
    const size_t ia = nearest(a, pts), ib = nearest(b, pts);
    if (ia < ib)
        return std::vector<Vec3>(pts.begin() + ia, pts.begin() + ib + 1);
    if (ia > ib) {
        // Edge runs against the basis curve's sample direction: take the interior stretch
        // [ib, ia] and reverse it so the result still goes a -> b. Returning the FULL polyline
        // here made a trimmed straight B-spline edge (e.g. an ACIS intcurve boundary of a flat
        // plate) zig-zag back across its own domain -> a self-intersecting face boundary that
        // tess2 collapsed to a single triangle.
        std::vector<Vec3> sub(pts.begin() + ib, pts.begin() + ia + 1);
        std::reverse(sub.begin(), sub.end());
        return sub;
    }
    return std::vector<Vec3>{a, b}; // ia == ib: sub-range within one sample interval
}

// The stretch of a polyline from a to b, if these aren't its ends: an edge may use a part of it. A closed one is
// followed through its start.
inline std::vector<Vec3> stretch_of_polyline(const std::vector<Vec3> &pts, const Vec3 &a, const Vec3 &b) {
    const size_t n = pts.size();
    if (n < 2)
        return pts;
    double size = 0;
    for (const Vec3 &p : pts)
        size = std::max(size, (p - pts[0]).norm());
    const double tol = 1e-6 * size;
    const bool closed = (pts[0] - pts[n - 1]).norm() <= tol;
    if (((pts[0] - a).norm() <= tol && (pts[n - 1] - b).norm() <= tol) || (closed && n < 4))
        return pts;
    const auto place = [&](const Vec3 &q) { // in segments from the start
        double best = std::numeric_limits<double>::max(), at = 0;
        for (size_t i = 0; i + 1 < n; ++i) {
            const Vec3 d = pts[i + 1] - pts[i];
            const double l2 = d.dot(d), t = l2 > 0 ? clampd((q - pts[i]).dot(d) / l2, 0.0, 1.0) : 0.0;
            if (const double off = (pts[i] + d * t - q).norm(); off < best) {
                best = off;
                at = static_cast<double>(i) + t;
            }
        }
        return std::pair(at, best);
    };
    const auto [from, off_a] = place(a);
    const auto [to, off_b] = place(b);
    if (!(off_a <= 1e-3 * size) || !(off_b <= 1e-3 * size))
        return pts; // its ends aren't on it: nothing tells which part is meant
    const double whole = static_cast<double>(n - 1);
    std::vector<Vec3> out{a};
    const auto add = [&](double lo, double hi) { // the corners between two places
        for (long k = static_cast<long>(std::floor(lo)) + 1; static_cast<double>(k) < hi; ++k)
            out.push_back(pts[static_cast<size_t>(k)]);
    };
    if (closed && to <= from) {
        add(from, whole);
        add(-1, to);
    } else if (to < from) {
        add(to, from);
        std::reverse(out.begin() + 1, out.end());
    } else {
        add(from, to);
    }
    out.push_back(b);
    return out;
}

// Chord-deflection simplification of a sampled polyline (Douglas-Peucker). The uniform B-spline
// edge sampler (uniform_edge_segments) emits a fixed cps*4 points REGARDLESS of tolerance, so a
// coarse `deflection` never coarsens a B-spline boundary — the dominant source of native's
// over-tessellation on freeform faces (a face's boundary alone can carry thousands of points, each
// forcing a CDT triangle the interior refinement then multiplies). Decimating the sampled polyline
// down to the chord tolerance makes the boundary honour `deflection` like OCC's edge discretization.
//
// Douglas-Peucker is used (not a greedy forward walk) because it is DIRECTION-SYMMETRIC: the two
// faces sharing a manifold edge discretize it in opposite orders, and DP keeps the same point SET
// either way (the recursive max-deviation split does not depend on traversal direction), so the
// shared edge stays watertight. Endpoints are always kept. tol<=0 disables (keeps every sample).
inline std::vector<Vec3> simplify_polyline_dp(const std::vector<Vec3> &p, double tol, double max_angle) {
    const size_t n = p.size();
    if (n <= 2 || tol <= 0.0)
        return p;
    const double cos_ang = (max_angle > 0.0) ? std::cos(max_angle) : -2.0; // -2 => angle test off
    std::vector<char> keep(n, 0);
    keep[0] = keep[n - 1] = 1;
    // explicit stack of [i,j] ranges whose chord approximates the interior within tol or gets split
    std::vector<std::pair<size_t, size_t>> stk;
    stk.emplace_back(0, n - 1);
    while (!stk.empty()) {
        auto [i, j] = stk.back();
        stk.pop_back();
        if (j <= i + 1)
            continue;
        const Vec3 A = p[i], B = p[j];
        const Vec3 ab = B - A;
        const double abl2 = ab.dot(ab);
        double dmax = -1.0;
        size_t im = i;
        for (size_t k = i + 1; k < j; ++k) {
            const Vec3 d = p[k] - A;
            double sag;
            if (abl2 < 1e-24)
                sag = d.norm(); // degenerate chord (closed edge): distance to the shared endpoint
            else {
                const double t = d.dot(ab) / abl2; // UNCLAMPED perpendicular distance (standard DP)
                sag = (d - ab * t).norm();
            }
            if (sag > dmax) {
                dmax = sag;
                im = k;
            }
        }
        // Angular criterion (keeps curved boundaries — e.g. a tube's end ring — ROUND rather than
        // letting a within-sag chord octagonalize them, matching OCC's edge angular deflection). The
        // turn across the chord is measured from the ORIGINAL segments at each end, so it is
        // reversal-symmetric; the split point (max perpendicular deviation) is symmetric too, so the
        // decimated point SET is identical whichever direction the two adjacent faces walk the edge.
        bool angle_split = false;
        if (cos_ang > -1.5) {
            const Vec3 d0 = p[i + 1] - p[i];
            const Vec3 d1 = p[j] - p[j - 1];
            const double l0 = d0.norm(), l1 = d1.norm();
            if (l0 > 1e-12 && l1 > 1e-12 && d0.dot(d1) / (l0 * l1) < cos_ang)
                angle_split = true;
        }
        if ((dmax > tol || angle_split) && im > i) {
            keep[im] = 1;
            stk.emplace_back(i, im);
            stk.emplace_back(im, j);
        }
    }
    std::vector<Vec3> out;
    out.reserve(n);
    for (size_t k = 0; k < n; ++k)
        if (keep[k])
            out.push_back(p[k]);
    return out;
}

// One oriented edge of a loop. `start`/`end` are the EDGE_CURVE endpoints with the ORIENTED_EDGE
// orientation already applied (decode). `e_start`/`e_end` are the raw EDGE_CURVE endpoints and
// `same_sense`/`orientation` the flags — needed because a *closed* circle/ellipse edge (start==end)
// cannot recover its traversal direction from endpoints. `geometry` is the basis curve (null =>
// straight segment).
struct OrientedEdgeN {
    Vec3 start, end;
    Vec3 e_start, e_end; // raw EDGE_CURVE endpoints (pre-orientation)
    std::shared_ptr<Curve> geometry;
    bool has_params = false;
    bool same_sense = true;  // EDGE_CURVE.same_sense
    bool orientation = true; // ORIENTED_EDGE.orientation
    double t_start = 0, t_end = 0;
    // Source EDGE_CURVE slot ref (ORIENTED_EDGE.edge_element), -1 when unknown. The two faces
    // sharing a manifold edge carry the SAME edge_id with opposite `orientation` — an exact
    // integer identity for the shared edge, without quantizing endpoints.
    int edge_id = -1;
    // The same where edge_id is left at -1 and the readers alone may go by it (IFC): two copies of a shell in one body
    // have the same records there, and whoever takes edge_id for one edge of the whole body would join them.
    int record_id = -1;
    int shell_edge() const {
        return edge_id >= 0 ? edge_id : record_id;
    }

    // Ordered points start->end along the edge (endpoints included). Circle/ellipse edges are a
    // faithful port of model.rs edge_polyline+curve_polyline: rebuild the arc CCW from
    // (a,b) = same_sense?(e_start,e_end):(e_end,e_start), then reverse for !same_sense and for
    // !orientation. This is the analog of STEP->geometry layer (NOT tessellate.rs); the
    // ported tessellator stays untouched. Other curves keep the stored-param + endpoint-snap path.
    std::vector<Vec3> discretize(double deflection, double max_angle) const {
        const Curve *g = geometry.get();
        // Curve types that rebuild from the endpoint vertices + edge flags (edge_polyline/
        // curve_polyline): an arc/conic derives its parameter range by projecting the endpoints;
        // a polyline/composite carries its own point chain. All then honour same_sense + orientation.
        Vec3 a = same_sense ? e_start : e_end;
        Vec3 b = same_sense ? e_end : e_start;
        std::vector<Vec3> pts;
        bool handled = true;
        if (const auto *cc = dynamic_cast<const CircleCurve *>(g)) {
            pts = discretize_arc(cc->f, cc->r, cc->r, a, b, deflection, max_angle);
        } else if (const auto *ec = dynamic_cast<const EllipseCurve *>(g)) {
            pts = discretize_arc(ec->f, ec->a1, ec->a2, a, b, deflection, max_angle);
        } else if (const auto *hc = dynamic_cast<const HyperbolaCurve *>(g)) {
            pts = hc->discretize(hc->param(a), hc->param(b), deflection, max_angle);
            if (!pts.empty()) {
                pts.front() = a;
                pts.back() = b;
            }
        } else if (const auto *pc = dynamic_cast<const ParabolaCurve *>(g)) {
            pts = pc->discretize(pc->param(a), pc->param(b), deflection, max_angle);
            if (!pts.empty()) {
                pts.front() = a;
                pts.back() = b;
            }
        } else if (const auto *pl = dynamic_cast<const PolylineCurve *>(g)) {
            pts = stretch_of_polyline(pl->pts, a, b);
        } else if (const auto *co = dynamic_cast<const CompositeCurveN *>(g)) {
            pts = co->chain(deflection, max_angle);
        } else if (g && g->uniform_edge_segments() > 0) {
            // sample_bspline_to_polyline: sample the basis curve over its FULL natural
            // parametric domain (edges are trimmed to interior stretches, so the trim params do NOT
            // bound the sampling — using them collapses untrimmed-param edges to a 2-point chord),
            // then align to the edge's vertices a,b (same_sense-adjusted, exactly as
            // curve_polyline(a,b)); the unified same_sense + orientation reversals below then match
            // edge_polyline's post-reversals. (Aligning to the orientation-applied
            // start/end instead trims against the wrong vertices and over-samples some edges.)
            int useg = g->uniform_edge_segments();
            double lo, hi, period;
            bool periodic;
            g->range(lo, hi, periodic, period);
            std::vector<Vec3> full;
            full.reserve(useg + 1);
            for (int i = 0; i <= useg; ++i)
                full.push_back(g->point(lo + (hi - lo) * i / useg));
            pts = align_polyline_to_vertices(full, a, b);
            // Loop assembly needs each edge to run start->end (the oriented topological
            // endpoints). The a/b alignment + the common same_sense/orientation reversals below
            // mis-ordered a trimmed intcurve boundary edge (an ACIS flat plate's B-spline side ran
            // end->start), scrambling the face boundary into a self-intersecting loop that tess2
            // collapsed to one triangle. Emit start->end directly and return, bypassing those
            // reversals (the align clip above already dropped the out-of-trim interior samples).
            if (pts.size() < 2)
                return {start, end};
            // CLOSED edge (start vertex == end vertex, e.g. the full B-spline circle rim of a
            // closed NURBS tube): the endpoint-distance test below is a tie (front == back ==
            // start), so a reversed (.F.) closed edge silently kept the curve's NATURAL direction.
            // Both rim circles of such a tube then wound the SAME way in u, the face's single loop
            // unwound to |w| = 2, and tessellate_periodic_winding (which requires |w| == 1) dropped
            // the whole face (audit fe84a414: every STEP dropped-face bucket was this). Direction
            // cannot come from the endpoints of a closed edge — apply the edge flags exactly as the
            // circle/ellipse arc path does: reverse iff same_sense XOR orientation (align emitted
            // the ring a->b, i.e. already same_sense-adjusted, so only the NET flag parity remains).
            // "Closed" = the edge's own vertices coincide (usually the SAME VERTEX_POINT, so the
            // distance is exactly 0; 1e-7 x edge length tolerates exporters that write two equal
            // vertices). A nearly-closed OPEN edge (C-slit) keeps the endpoint-distance test.
            double _len = 0.0;
            for (size_t i = 1; i < pts.size(); ++i)
                _len += (pts[i] - pts[i - 1]).norm();
            if ((e_start - e_end).norm() <= std::max(1e-7 * _len, 1e-12)) {
                if (same_sense != orientation)
                    std::reverse(pts.begin(), pts.end());
            } else if ((pts.front() - start).norm() > (pts.back() - start).norm()) {
                std::reverse(pts.begin(), pts.end());
            }
            pts.front() = start;
            pts.back() = end;
            // Decimate the fixed-density B-spline sample to the chord tolerance (see
            // simplify_polyline_dp): this is what makes a B-spline boundary respond to `deflection`.
            pts = simplify_polyline_dp(pts, deflection, max_angle);
            return pts;
        } else {
            handled = false;
        }
        if (handled) {
            if (pts.size() < 2)
                return {start, end};
            if (!same_sense)
                std::reverse(pts.begin(), pts.end());
            if (!orientation)
                std::reverse(pts.begin(), pts.end());
            return pts;
        }
        // generic parametric curve with explicit trim params (no uniform sampler)
        if (!geometry || !has_params)
            return {start, end};
        pts = geometry->discretize(t_start, t_end, deflection, max_angle);
        if (pts.size() < 2)
            return {start, end};
        pts.front() = start; // snap to the topological vertices
        pts.back() = end;
        // orient to go from `start` to `end`
        if ((pts.front() - start).norm() > (pts.back() - start).norm())
            std::reverse(pts.begin(), pts.end());
        return pts;
    }
};

// A boundary loop: either an edge loop (curved/line edges) or a literal polygon.
struct LoopN {
    bool is_poly = false;
    std::vector<OrientedEdgeN> edges; // when !is_poly
    std::vector<Vec3> polygon;        // when is_poly

    // Ordered closed polyline of the whole loop (shared vertices de-duplicated).
    std::vector<Vec3> discretize(double deflection, double max_angle) const {
        if (is_poly)
            return polygon;
        // Discretize each edge, then re-chain them end-to-end by nearest endpoint (flipping an edge
        // when its tail, not its head, meets the running chain). Concatenating in stored order
        // assumes every edge already runs head-to-tail, but ACIS loops of mixed Line / trimmed-
        // intcurve edges can arrive with inconsistent per-edge direction (and order) — blind
        // concatenation then self-intersects and tess2 collapses the face to a single triangle.
        // For an already-consistent loop each next edge's head is the chain tail, so this reproduces
        // the old plain concatenation (no reorder, no flip).
        std::vector<std::vector<Vec3>> segs;
        segs.reserve(edges.size());
        for (const auto &e : edges) {
            std::vector<Vec3> ep = e.discretize(deflection, max_angle);
            if (ep.size() >= 2)
                segs.push_back(std::move(ep));
        }
        if (segs.empty())
            return {};

        auto append = [](std::vector<Vec3> &out, const std::vector<Vec3> &s) {
            for (const Vec3 &p : s)
                if (out.empty() || (p - out.back()).norm() > 1e-9)
                    out.push_back(p);
        };

        std::vector<char> used(segs.size(), 0);
        std::vector<Vec3> out = segs[0];
        used[0] = 1;
        for (size_t placed = 1; placed < segs.size(); ++placed) {
            const Vec3 tail = out.back();
            size_t best = segs.size();
            bool flip = false;
            double bd = std::numeric_limits<double>::max();
            for (size_t i = 0; i < segs.size(); ++i) {
                if (used[i])
                    continue;
                double df = (segs[i].front() - tail).norm();
                double db = (segs[i].back() - tail).norm();
                if (df < bd) {
                    bd = df;
                    best = i;
                    flip = false;
                }
                if (db < bd) {
                    bd = db;
                    best = i;
                    flip = true;
                }
            }
            if (best == segs.size())
                break;
            used[best] = 1;
            if (flip) {
                std::vector<Vec3> rev(segs[best].rbegin(), segs[best].rend());
                append(out, rev);
            } else {
                append(out, segs[best]);
            }
        }
        // drop a closing duplicate of the first vertex
        if (out.size() > 1 && (out.front() - out.back()).norm() <= 1e-9)
            out.pop_back();
        return out;
    }
};

// The plane of a closed polygon: through the mean of its corners, its normal (Newell) on the side from
// which the corners run counter-clockwise. Null for fewer than three corners or no area. Every corner
// counts, so neither corners on one line nor a concave outline mislead it, and a bent polygon gets the
// plane it is seen largest from. The sums are taken about a corner: about the origin, the products of
// large coordinates would round away the area of a small face.
inline std::shared_ptr<PlaneSurface> plane_of_polygon(const std::vector<Vec3> &pts) {
    if (pts.size() < 3)
        return nullptr;
    const Vec3 o = pts[0];
    Vec3 n{0, 0, 0}, c{0, 0, 0};
    for (size_t i = 0; i < pts.size(); ++i) {
        const Vec3 a = pts[i] - o, b = pts[i + 1 < pts.size() ? i + 1 : 0] - o;
        n = n + a.cross(b);
        c = c + a;
    }
    if (!(n.norm() >= 1e-12))
        return nullptr;
    return std::make_shared<PlaneSurface>(Frame::from_axis_ref(o + c * (1.0 / pts.size()), n, Vec3{1, 0, 0}));
}

struct FaceBoundN {
    std::shared_ptr<LoopN> loop;
    bool orientation = true; // false => reverse the loop's winding relative to the face
};

// Why a reader left a face without a surface, e.g. "surface:OFFSET_SURFACE", as a small number in the face: a model has
// millions of them. The reasons are kept for the life of the process, up to a limit.
class LeftOutReasons {
public:
    static constexpr int COUNT = 256;
    static int32_t of(const std::string &why) {
        const std::lock_guard<std::mutex> lock(mutex());
        std::deque<std::string> &all = texts();
        for (size_t i = 0; i < all.size(); ++i)
            if (all[i] == why)
                return static_cast<int32_t>(i);
        if (all.size() >= COUNT)
            return 1;
        all.push_back(why);
        return static_cast<int32_t>(all.size() - 1);
    }
    static std::string text(int32_t reason) {
        const std::lock_guard<std::mutex> lock(mutex());
        return texts().at(static_cast<size_t>(reason));
    }

private:
    static std::mutex &mutex() {
        static std::mutex m;
        return m;
    }
    static std::deque<std::string> &texts() {
        static std::deque<std::string> t{"surface:null", "surface:other"};
        return t;
    }
};

struct FaceSurfaceN {
    std::shared_ptr<Surface> surface;
    bool same_sense = true;         // false => face normal is the surface normal flipped
    std::vector<FaceBoundN> bounds; // bounds[0] outer, rest holes
    // Source entity id (STEP ADVANCED_FACE / IFC IfcFace #id), 0 when unknown. Only used when the
    // caller requests per-face clickable regions (TessParams.capture_face_ranges) — lets the viewer
    // report the exact source id of a clicked face. Costs nothing otherwise.
    int64_t src_id = 0;
    // Per-face presentation colour (STEP OVER_RIDING_STYLED_ITEM -> COLOUR_RGB, keyed on this face's
    // ADVANCED_FACE #id). Mirrors NgeomRoot's per-solid colour. has_color=false => the face inherits the
    // owning solid's base colour. Populated by the native STEP reader (step_reader.h face()); the neutral
    // decoder / IFC path leave it unset.
    bool has_color = false;
    float cr = 0.5f, cg = 0.5f, cb = 0.5f, ca = 1.0f; // rgba in 0..1 when has_color
    int32_t left_out = 0;                             // why it has no surface, see LeftOutReasons; 0: not known
};

struct ConnectedFaceSetN {
    std::vector<std::shared_ptr<FaceSurfaceN>> faces;
};

// An extruded-area solid: a planar profile face swept along `direction` by
// `depth`, then placed by `frame`. Mapped to ifcopenshell taxonomy::extrusion.
struct ExtrusionN {
    std::shared_ptr<FaceSurfaceN> profile; // planar profile face (local XY, z=0)
    Frame frame;                           // placement of the swept solid
    Vec3 direction{0, 0, 1};               // local extrusion direction, of unit length (pointing_along)
    double depth = 0;                      // the length of the solid along it
};
// The direction of an extrusion, as every reader sets it. STEP, IFC and the NGEOM records only say where it points, at
// any length, while the depth is how far the solid goes. One of unit length keeps its very numbers, and one of no
// length stays that, which is an extrusion without a solid.
inline Vec3 pointing_along(const Vec3 &d) {
    const double length = d.norm();
    return length > 0 && std::abs(length - 1) > 1e-9 ? d * (1 / length) : d;
}

// A revolved-area solid: a planar profile face revolved about (axis_origin,
// axis_dir) by `angle`, then placed by `frame`. Meshed via OCC MakeRevol
// (ifcopenshell's revolve convert derefs a null schema instance -> segfault).
struct RevolveN {
    std::shared_ptr<FaceSurfaceN> profile;
    Frame frame; // placement of the swept solid
    Vec3 axis_origin{0, 0, 0};
    Vec3 axis_dir{0, 0, 1};
    double angle = 0; // 0 => full revolution
};

// A fixed-reference swept-area solid (IfcFixedReferenceSweptAreaSolid over an alignment directrix):
// a planar profile face swept along a precomputed field of per-station frames. A profile point
// (u, v) at station j maps to the local point `origin[j] + u*dir_x[j] + v*dir_y[j]`, then placed by
// `frame`. The analytic directrix (line/clothoid/arc + vertical gradient) is evaluated producer-side
// (adapy) into these frames, so the kernel only rings + caps them (no OCC, no Frenet roll here).
struct SweepN {
    std::shared_ptr<FaceSurfaceN> profile; // planar profile face (local UV, z=0)
    Frame frame;                           // placement of the swept solid
    std::vector<Vec3> origin;              // per-station directrix point (local)
    std::vector<Vec3> dir_x;               // per-station profile local-x axis in 3D (fixed-ref "up")
    std::vector<Vec3> dir_y;               // per-station profile local-y axis in 3D (lateral)
    // Set when the section is a disk (inner 0) or an annulus of these radii about the path, read from a file. The
    // profile then has the circles, or polygons that stand for them.
    // Which writers use them: swept_disk (solid_form.h).
    double disk_radius = 0, disk_inner = 0;
    // The profile's polygons stand for outlines with curves, which are known no more.
    bool curves_as_polygons = false;
};

struct BooleanN; // fwd (recursive)
struct SphereN;

// One shell of a body: the faces [first, first + count) of its faces.
struct ShellN {
    // What the body is that the shell belongs to.
    enum class Kind {
        Outer,  // what bounds a solid from the outside
        Cavity, // what bounds a hollow in that solid, its faces turned into the hollow
        Sheet,  // of a surface model: no solid, even if it is closed
    };
    // What the source calls the shell itself, whether or not its faces do close.
    enum class Called {
        Closed,
        Open,
        Neither, // it doesn't say: the edges of the faces tell whether they close
    };
    Kind kind = Kind::Outer;
    size_t first = 0, count = 0;
    Called called = Called::Closed;
    // With a face window (set_face_window of the readers): which shell of the body it is, and the records of its faces.
    unsigned number = 0;
    std::vector<int64_t> records;
};

// Loops on tori that run the wrong way round or contradict the faces beside them (ngeom_shell_sense.h).
struct TurnedLoops {
    long turned = 0;  // repaired
    long unclear = 0; // left as they are: nothing tells which face is wrong, or it is the other one
    void add(const TurnedLoops &o) {
        turned += o.turned;
        unclear += o.unclear;
    }
};

// One operand of a boolean (or a root): any of the supported solids.
struct SolidItemN {
    std::shared_ptr<ExtrusionN> extrusion;
    std::shared_ptr<RevolveN> revolve;
    std::shared_ptr<SweepN> sweep;
    std::shared_ptr<BooleanN> boolean;
    std::shared_ptr<SphereN> sphere;
    std::vector<std::shared_ptr<FaceSurfaceN>> faces; // shell operand
    std::vector<ShellN> shells;                       // as in NgeomRoot; an operand is a solid whatever they say
};

// A CSG boolean: op(a, b). op 0=difference (cut), 1=union (fuse), 2=intersection (common).
struct BooleanN {
    int op = 0;
    SolidItemN a, b;

    BooleanN() = default;
    BooleanN(const BooleanN &) = default;
    BooleanN &operator=(const BooleanN &) = default;
    // Frees the operands one after another: by themselves they would take stack for each level.
    ~BooleanN() {
        std::vector<std::shared_ptr<BooleanN>> open;
        const auto take = [&](BooleanN &of) {
            for (std::shared_ptr<BooleanN> *part : {&of.a.boolean, &of.b.boolean})
                if (*part)
                    open.push_back(std::move(*part));
        };
        take(*this);
        while (!open.empty()) {
            const std::shared_ptr<BooleanN> part = std::move(open.back());
            open.pop_back();
            if (part.use_count() == 1)
                take(*part);
        }
    }
};

// Works a tree of booleans out from its ends: leaf(item) for each operand that is no boolean, and join(boolean, a, b)
// with what its two operands gave, in the order in which a function that calls itself would do it. A plate with a
// thousand openings is a thousand levels deep, and a call for each is more than the stack of some threads holds.
template <class Leaf, class Join> auto fold_boolean(const BooleanN &root, Leaf leaf, Join join) {
    using Result = std::decay_t<decltype(leaf(root.a))>;
    struct Open {
        const BooleanN *boolean = nullptr;
        bool has_first = false;
        Result first{};
    };
    std::vector<Open> open;
    open.push_back({&root});
    const SolidItemN *item = &root.a;
    for (;;) {
        while (item->boolean) {
            open.push_back({item->boolean.get()});
            item = &open.back().boolean->a;
        }
        Result result = leaf(*item);
        while (open.back().has_first) {
            result = join(*open.back().boolean, std::move(open.back().first), std::move(result));
            open.pop_back();
            if (open.empty())
                return result;
        }
        open.back().first = std::move(result);
        open.back().has_first = true;
        item = &open.back().boolean->b;
    }
}

// A sphere primitive (centre = frame.o, radius). Taxonomy has no sphere solid, so it's
// meshed analytically (libtess2) / via BRepPrimAPI_MakeSphere (occ/cgal).
struct SphereN {
    Frame frame;
    double radius = 0;
};

// A body that is already triangles (NGEOM TRI_MESH): positions + 0-based triangle corners.
struct TriMeshN {
    std::vector<Vec3> positions;
    std::vector<int> indices;
};

// One top-level streamed Geometry instance + its stable id (for Mesh grouping).
struct NgeomRoot {
    std::string id;
    std::vector<std::shared_ptr<FaceSurfaceN>> faces; // flattened (a CFS expands to its faces)
    // Which of the faces form a shell together, in the order of the faces. Set by the STEP and IFC readers, and in no
    // record. Of a face that is in none it isn't known, and the writers take it for one of a closed shell.
    std::vector<ShellN> shells;
    TurnedLoops loops;                        // of its shells and its operands'; not where a face window is set
    std::shared_ptr<ExtrusionN> extrusion;    // set if this root is an extruded solid
    std::shared_ptr<RevolveN> revolve;        // set if this root is a revolved solid
    std::shared_ptr<SweepN> sweep;            // set if this root is a fixed-ref swept solid
    std::shared_ptr<BooleanN> boolean;        // set if this root is a boolean result
    std::shared_ptr<SphereN> sphere;          // set if this root is a sphere primitive
    std::vector<std::vector<Vec3>> polylines; // set if this root is a curve-only body (GL_LINES)
    std::shared_ptr<TriMeshN> trimesh;        // set if this root is a pre-triangulated body
    // The product's representation WAS recognized but resolved to no drawable geometry because it is
    // degenerate (e.g. a zero-length DISCONTINUOUS IfcCurveSegment — a topological end-marker the
    // reference kernel also refuses). Distinguishes "intentionally empty" from "unsupported": the
    // stream must NOT count these as products_skipped (they'd else drive a pointless OCC fallback).
    bool recognized_empty = false;
    // Why the reader made no solid of the record, e.g. "extrusion:area-not-flat"; empty if it gave no reason.
    std::string unread;
    // Presentation colour (STYLED_ITEM -> COLOUR_RGB), populated by the native STEP reader; the
    // NGEOM byte decoder leaves has_color=false (colour travels out-of-band on that path).
    bool has_color = false;
    float cr = 0.5f, cg = 0.5f, cb = 0.5f, ca = 1.0f; // rgba in 0..1 when has_color
    // Per-instance world placement matrices (column-major, glTF order), from the assembly
    // transform graph. Empty => a single identity instance (flat/baked files). N entries => the
    // solid is placed N times. Populated by the native STEP reader only.
    std::vector<std::array<float, 16>> transforms;
    // Per-instance assembly path: root-first (rep_id, product_name) levels (last level = the
    // solid's own product), parallel to transforms. Empty => the solid sits directly under the
    // assembly root. Populated by the native STEP reader for the from_step part hierarchy.
    std::vector<std::vector<std::pair<int, std::string>>> instance_paths;
};

struct NgeomDoc {
    std::vector<NgeomRoot> roots;
    double unit_scale = 1.0; // file length unit -> metres (e.g. mm -> 0.001), from LENGTH_UNIT
};

} // namespace adacpp::ngeom
