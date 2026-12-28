// A profile's outline as its corners and the exact curves between them: straight lines, stretches of a circle or an
// ellipse, and of a B-spline. It comes from a loop's own edges, not from points sampled along them. Also whether a
// profile's outlines bound an area: none may cross or touch itself or another one. Plain geometry, no file syntax.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "../geom/neutral/ngeom_bspline.h"
#include "../geom/neutral/ngeom_curves.h"
#include "../geom/neutral/ngeom_topology.h"

namespace adacpp::brep_emit {

// A curved side, run through from t0 to t1, which is the smaller one if the side runs against its curve: a B-spline if
// there is one, else the conic centre + p cos t + q sin t. p and q are any two conjugate semi-axes, so that every
// affine placement of the side is of the same form.
struct OutlineCurve {
    ngeom::Vec3 centre, p, q;
    std::shared_ptr<const ngeom::BSplineCurve> spline;
    double t0 = 0, t1 = 0;

    ngeom::Vec3 at(double t) const {
        return spline ? spline->point(t) : centre + p * std::cos(t) + q * std::sin(t);
    }
    ngeom::Vec3 along(double s) const { // from its start, 0, to its end, 1
        return at(t0 + (t1 - t0) * s);
    }
    // Twice the area that a line from the side's start to a point running along the side sweeps over.
    double area2() const {
        const ngeom::Vec3 a = at(t0);
        if (!spline)
            return p.cross(q).z * (t1 - t0) + (centre - a).cross(at(t1) - a).z;
        const int n = 16 * static_cast<int>(spline->ctrl.size());
        double sum = 0;
        ngeom::Vec3 last;
        for (int i = 1; i <= n; ++i) {
            const ngeom::Vec3 d = along(static_cast<double>(i) / n) - a;
            sum += last.cross(d).z;
            last = d;
        }
        return sum;
    }
    OutlineCurve reversed() const {
        OutlineCurve r = *this;
        std::swap(r.t0, r.t1);
        return r;
    }
};
struct OutlineSide {
    ngeom::Vec3 from;                  // a corner; the side runs to the next one's
    std::optional<OutlineCurve> curve; // none: straight
};
using Outline = std::vector<OutlineSide>; // closed, without a repeated corner

inline Outline straight_outline(const std::vector<ngeom::Vec3> &points) {
    Outline out;
    out.reserve(points.size());
    for (const ngeom::Vec3 &p : points)
        out.push_back({p, std::nullopt});
    return out;
}

namespace outline_detail {

using ngeom::Vec3;

struct Stretch { // of an outline
    Vec3 a, b;
    std::optional<OutlineCurve> curve;
};
using Run = std::vector<Stretch>;

inline Vec3 flat(const Vec3 &p) { // a profile lies in the plane of its x and y
    return {p.x, p.y, 0};
}
inline void reverse(Run &run) {
    Run back;
    back.reserve(run.size());
    for (auto s = run.rbegin(); s != run.rend(); ++s) {
        back.push_back({s->b, s->a, std::nullopt});
        if (s->curve)
            back.back().curve.emplace(s->curve->reversed());
    }
    run = std::move(back);
}
inline void add_curve(Run &run, OutlineCurve c, double t0, double t1) {
    c.t0 = t0;
    c.t1 = t1;
    run.push_back({c.at(t0), c.at(t1), c});
}

// The conic between two of its parameters. A full turn becomes two halves, so that no side ends where it starts.
// A side round both ends of an ellipse's long axis is cut there: the parameters of the surface that it sweeps start at
// one of them, and a face across that is one that readers get wrong.
inline void add_conic(Run &run, const ngeom::Frame &f, double rx, double ry, double t0, double t1) {
    OutlineCurve c;
    c.centre = flat(f.o);
    c.p = flat(f.x * rx);
    c.q = flat(f.y * ry);
    const bool circle = std::abs(rx - ry) <= 1e-9 * std::abs(rx);
    const bool full = std::abs(t1 - t0) >= ngeom::TWO_PI - 1e-9;
    const double way = t1 < t0 ? -1.0 : 1.0;
    if (full && !circle)
        t0 = std::abs(rx) > std::abs(ry) ? 0.0 : 0.5 * ngeom::PI;
    if (full) {
        add_curve(run, c, t0, t0 + way * ngeom::PI);
        add_curve(run, c, t0 + way * ngeom::PI, t0 + way * ngeom::TWO_PI);
        return;
    }
    if (!circle && std::abs(t1 - t0) > ngeom::PI) {
        const double end = std::abs(rx) > std::abs(ry) ? 0.0 : 0.5 * ngeom::PI;
        const double turns = (t0 - end) / ngeom::PI;
        const double cut = end + ngeom::PI * (way > 0 ? std::floor(turns + 1e-9) + 1 : std::ceil(turns - 1e-9) - 1);
        if (std::abs(cut - t0) < std::abs(t1 - t0) - 1e-9) {
            add_curve(run, c, t0, cut);
            t0 = cut;
        }
    }
    add_curve(run, c, t0, t1);
}

// The stretch of `g` between two of its parameters, in that direction. False: not one of the curves above.
inline bool add_stretch(Run &run, const ngeom::Curve *g, double t0, double t1, int depth = 0) {
    using namespace ngeom;
    if (depth > 16)
        return false;
    if (const auto *l = dynamic_cast<const LineCurve *>(g)) {
        run.push_back({flat(l->point(t0)), flat(l->point(t1)), std::nullopt});
        return true;
    }
    if (const auto *c = dynamic_cast<const CircleCurve *>(g)) {
        add_conic(run, c->f, c->r, c->r, t0, t1);
        return true;
    }
    if (const auto *e = dynamic_cast<const EllipseCurve *>(g)) {
        add_conic(run, e->f, e->a1, e->a2, t0, t1);
        return true;
    }
    if (const auto *t = dynamic_cast<const TrimmedCurve *>(g))
        return add_stretch(run, t->basis.get(), t->map(t0), t->map(t1), depth + 1);
    if (const auto *b = dynamic_cast<const BSplineCurve *>(g)) {
        if (b->degree < 1 || static_cast<int>(b->ctrl.size()) <= b->degree)
            return false;
        auto in_plane = std::make_shared<BSplineCurve>(*b);
        for (Vec3 &p : in_plane->ctrl)
            p = flat(p);
        in_plane->U = complete_knots(std::move(in_plane->U), b->ctrl.size(), b->degree);
        OutlineCurve c;
        c.spline = in_plane;
        const double mid = 0.5 * (t0 + t1); // two halves of a closed one
        if ((c.at(t0) - c.at(t1)).norm() <= 1e-6 * (c.at(mid) - c.at(t0)).norm()) {
            add_curve(run, c, t0, mid);
            t0 = mid;
        }
        add_curve(run, c, t0, t1);
        return true;
    }
    const bool whole = std::min(t0, t1) <= 1e-9 && std::max(t0, t1) >= 1 - 1e-9;
    if (!whole)
        return false;
    Run own;
    if (const auto *p = dynamic_cast<const PolylineCurve *>(g)) {
        for (size_t i = 0; i + 1 < p->pts.size(); ++i)
            own.push_back({flat(p->pts[i]), flat(p->pts[i + 1]), std::nullopt});
    } else if (const auto *co = dynamic_cast<const CompositeCurveN *>(g)) {
        for (const CompositeCurveN::Seg &s : co->segs) {
            if (!s.parent)
                return false;
            double lo, hi, period;
            bool periodic;
            s.parent->range(lo, hi, periodic, period);
            if (!add_stretch(own, s.parent.get(), s.same_sense ? lo : hi, s.same_sense ? hi : lo, depth + 1))
                return false;
        }
    } else {
        return false;
    }
    if (t1 < t0)
        reverse(own);
    run.insert(run.end(), own.begin(), own.end());
    return true;
}

// The parameter of the point of `b` next to `p`.
inline double nearest(const ngeom::BSplineCurve &b, const Vec3 &p) {
    double lo, hi, period;
    bool periodic;
    b.range(lo, hi, periodic, period);
    const int n = 4 * b.uniform_edge_segments();
    int best = 0;
    double least = 1e300;
    for (int i = 0; i <= n; ++i)
        if (const double d = (b.point(lo + (hi - lo) * i / n) - p).norm(); d < least) {
            least = d;
            best = i;
        }
    double a = lo + (hi - lo) * std::max(0, best - 1) / n, c = lo + (hi - lo) * std::min(n, best + 1) / n;
    for (int i = 0; i < 80; ++i) { // the distance has one minimum between the neighbours
        const double u = a + (c - a) / 3, v = c - (c - a) / 3;
        if ((b.point(u) - p).norm() < (b.point(v) - p).norm())
            c = v;
        else
            a = u;
    }
    const double t = 0.5 * (a + c), end = (b.point(t) - p).norm() * (1 + 1e-9);
    return (b.point(lo) - p).norm() <= end ? lo : (b.point(hi) - p).norm() <= end ? hi : t;
}

// An edge from its start to its end, by the same rules as OrientedEdgeN::discretize. False: not by one of the curves
// above.
inline bool add_edge(Run &out, const ngeom::OrientedEdgeN &e) {
    using namespace ngeom;
    const Curve *g = e.geometry.get();
    Run run;
    const Vec3 a = e.same_sense ? e.e_start : e.e_end, b = e.same_sense ? e.e_end : e.e_start;
    const bool closed = (e.e_start - e.e_end).norm() < 1e-9;
    bool against = e.same_sense != e.orientation; // the curve's own direction, for an edge that ends where it starts
    auto conic = [&](const Frame &f, double rx, double ry) {
        auto param = [&](const Vec3 &p) {
            const Vec3 d = f.to_local(p);
            return ellipse_param(rx, ry, d.x, d.y);
        };
        const double t0 = param(a);
        double t1 = param(b);
        if ((a - b).norm() < 1e-9 * (1.0 + std::abs(rx)))
            t1 = t0 + TWO_PI;
        while (t1 <= t0 + 1e-12)
            t1 += TWO_PI;
        add_conic(run, f, rx, ry, t0, t1);
    };
    if (!g || dynamic_cast<const LineCurve *>(g)) {
        out.push_back({flat(e.start), flat(e.end), std::nullopt});
        return true;
    }
    if (const auto *c = dynamic_cast<const CircleCurve *>(g)) {
        conic(c->f, c->r, c->r);
    } else if (const auto *el = dynamic_cast<const EllipseCurve *>(g)) {
        conic(el->f, el->a1, el->a2);
    } else {
        double lo, hi, period;
        bool periodic;
        g->range(lo, hi, periodic, period);
        const auto *s = dynamic_cast<const BSplineCurve *>(g);
        if (s && s->degree >= 1 && !closed) {
            lo = nearest(*s, a);
            hi = nearest(*s, b);
            if (periodic && hi < lo) // across the seam
                return false;
        } else if (dynamic_cast<const TrimmedCurve *>(g) && e.has_params) {
            lo = e.t_start;
            hi = e.t_end;
        }
        if (!add_stretch(run, g, lo, hi) || run.empty())
            return false;
        if (!closed)
            against = (run.front().a - flat(e.start)).norm() > (run.back().b - flat(e.start)).norm();
    }
    if (against)
        reverse(run);
    if (!closed) { // the edge's own ends; the caller compares the curve with them
        run.front().a = flat(e.start);
        run.back().b = flat(e.end);
    }
    out.insert(out.end(), run.begin(), run.end());
    return true;
}

// Move a circle's arc onto the corners `a` and `b` that it nearly runs between, with its radius unless they are further
// apart than that allows. False if it is no circle.
inline bool fit_circle(OutlineCurve &side, const Vec3 &a, const Vec3 &b) {
    OutlineCurve c = side;
    const double r = c.p.norm();
    if (c.spline || std::abs(r - c.q.norm()) > 1e-9 * r || std::abs(c.p.dot(c.q)) > 1e-9 * r * r)
        return false;
    const Vec3 half = (b - a) * 0.5, mid = a + half, to_centre = c.centre - mid;
    const double h = half.norm(), hand = c.p.cross(c.q).z < 0 ? -1.0 : 1.0, sweep = c.t1 - c.t0;
    if (!(h > 0))
        return false;
    Vec3 across = Vec3{0.0 - half.y, half.x, 0} * (1 / h);
    if (across.dot(to_centre) < 0)
        across = across * -1.0;
    const double fitted = std::max(r, h);
    c.centre = mid + across * std::sqrt(std::max(0.0, fitted * fitted - h * h));
    c.p = {fitted, 0, 0};
    c.q = {0, hand * fitted, 0};
    auto turn = [&](const Vec3 &v) { return std::atan2(hand * (v - c.centre).y, (v - c.centre).x); };
    const double way = sweep < 0 ? -1.0 : 1.0;
    c.t0 = turn(a);
    c.t1 = c.t0 + way * ngeom::wrap_2pi(way * (turn(b) - c.t0));
    if (std::abs(c.t1 - c.t0 - sweep) > 0.1)
        return false;
    side = std::move(c);
    return true;
}

} // namespace outline_detail

struct ExactOutline {
    Outline outline;              // empty if there is none
    const char *reason = nullptr; // then why
};

// The outline that `loop` describes. Its edges are put in a row as LoopN::discretize does, and a gap between two is
// closed by a straight side. Ends within 1e-5 of the outline's size are one corner, for coordinates that were rounded;
// arcs are moved onto the corners then.
inline ExactOutline exact_outline(const ngeom::LoopN &loop) {
    using namespace outline_detail;
    if (loop.is_poly)
        return {straight_outline(loop.polygon), loop.polygon.empty() ? "degenerate-profile" : nullptr};
    std::vector<Run> runs;
    double size = 0;
    for (const ngeom::OrientedEdgeN &e : loop.edges) {
        Run run;
        if (!add_edge(run, e))
            return {{}, "outline-of-another-curve"};
        for (const Stretch &s : run) {
            size = std::max(size, (s.b - s.a).norm());
            if (s.curve)
                size = std::max(size, (s.curve->along(0.5) - s.a).norm());
        }
        runs.push_back(std::move(run));
    }
    if (runs.empty())
        return {{}, "degenerate-profile"};
    const double tol = 1e-5 * size;
    Outline out;
    Vec3 tail = runs[0].front().a;
    std::vector<char> used(runs.size(), 0);
    for (size_t placed = 0; placed < runs.size(); ++placed) {
        size_t best = 0;
        bool flip = false;
        double least = 1e300;
        for (size_t i = 0; i < runs.size() && (placed || i == 0); ++i) {
            if (used[i])
                continue;
            const double head = (runs[i].front().a - tail).norm(), end = (runs[i].back().b - tail).norm();
            if (std::min(head, end) < least) {
                least = std::min(head, end);
                best = i;
                flip = end < head - tol; // not one that ends where it starts
            }
        }
        used[best] = 1;
        if (flip)
            reverse(runs[best]);
        if (placed && least > tol)
            out.push_back({tail, std::nullopt});
        for (const Stretch &s : runs[best]) {
            out.push_back({s.a, s.curve});
        }
        tail = runs[best].back().b;
    }
    if ((tail - out.front().from).norm() > tol)
        out.push_back({tail, std::nullopt});
    for (size_t i = 0; i < out.size(); ++i) {
        std::optional<OutlineCurve> &c = out[i].curve;
        const Vec3 &a = out[i].from, &b = out[(i + 1) % out.size()].from;
        if (!c)
            continue;
        const double off = std::max((c->along(0) - a).norm(), (c->along(1) - b).norm());
        if (off > tol || (off > 1e-10 * size && !fit_circle(*c, a, b) && off > 0.1 * tol))
            return {{}, "outline-off-its-corners"};
    }
    return {std::move(out), nullptr};
}

namespace outline_detail {

struct Span { // a side, or a part of one
    using HPoint = ngeom::bspline_detail::HPoint;
    const OutlineCurve *curve;
    Vec3 a, b;
    double t0, t1;
    std::vector<HPoint> net;       // of a B-spline: this part's own control points, as a Bezier curve
    double lo[2] = {}, hi[2] = {}; // the box round it

    Span(const OutlineCurve *c, const Vec3 &from, const Vec3 &to, double s0, double s1, std::vector<HPoint> own = {})
        : curve(c), a(from), b(to), t0(s0), t1(s1), net(std::move(own)) {
        reach({1, 0, 0}, lo[0], hi[0]);
        reach({0, 1, 0}, lo[1], hi[1]);
    }
    // How far it goes along `n`: exact for a conic, and as far as the control points for a B-spline, whose weights are
    // positive. Both shrink towards the chord as the part does.
    void reach(const Vec3 &n, double &least, double &most) const {
        least = std::min(a.dot(n), b.dot(n));
        most = std::max(a.dot(n), b.dot(n));
        for (const HPoint &h : net) {
            const double d = ngeom::bspline_detail::project(h).dot(n);
            least = std::min(least, d);
            most = std::max(most, d);
        }
        if (!curve || curve->spline)
            return;
        const double u = curve->p.dot(n), v = curve->q.dot(n), amplitude = std::hypot(u, v), at = std::atan2(v, u);
        const double first = std::ceil((std::min(t0, t1) - at) / ngeom::PI);
        for (int i = 0; i < 3; ++i) { // no more within a full turn
            const double k = first + i;
            if (!(at + k * ngeom::PI <= std::max(t0, t1)))
                break;
            const double d = curve->centre.dot(n) + (std::fmod(k, 2) == 0 ? amplitude : -amplitude);
            least = std::min(least, d);
            most = std::max(most, d);
        }
    }
    bool apart(const Span &o, double tol) const {
        if (lo[0] > o.hi[0] + tol || o.lo[0] > hi[0] + tol || lo[1] > o.hi[1] + tol || o.lo[1] > hi[1] + tol)
            return true;
        if (!curve && !o.curve)
            return false;
        for (const Span *s : {this, &o}) { // across a chord, which tells curves that run along each other
            const Vec3 across = Vec3{s->a.y - s->b.y, s->b.x - s->a.x, 0}.normalized();
            double l0, h0, l1, h1;
            reach(across, l0, h0);
            o.reach(across, l1, h1);
            if (l0 > h1 + tol || l1 > h0 + tol)
                return true;
        }
        return false;
    }
    double extent() const {
        return std::max(hi[0] - lo[0], hi[1] - lo[1]);
    }
    std::pair<Span, Span> halves() const {
        const double mid = 0.5 * (t0 + t1);
        std::vector<HPoint> head, tail = net; // de Casteljau
        for (size_t left = net.size(); left > 0; --left) {
            head.push_back(tail[0]);
            for (size_t i = 0; i + 1 < left; ++i)
                tail[i] = ngeom::bspline_detail::mix(tail[i], tail[i + 1], 0.5);
        }
        const Vec3 m = !net.empty() ? ngeom::bspline_detail::project(head.back())
                       : curve      ? curve->at(mid)
                                    : (a + b) * 0.5;
        return {Span(curve, a, m, t0, mid, std::move(head)), Span(curve, m, b, mid, t1, std::move(tail))};
    }
};
// A side as spans: one, or one for each stretch of a B-spline between two knots.
inline std::vector<Span> spans_of(const OutlineCurve *c, const Vec3 &from, const Vec3 &to) {
    if (!c || !c->spline)
        return {Span(c, from, to, c ? c->t0 : 0, c ? c->t1 : 1)};
    const ngeom::BSplineCurve &s = *c->spline;
    std::vector<double> stops{std::min(c->t0, c->t1)};
    for (const double u : s.U)
        if (u > stops.back() && u < std::max(c->t0, c->t1))
            stops.push_back(u);
    stops.push_back(std::max(c->t0, c->t1));
    if (c->t1 < c->t0)
        std::reverse(stops.begin(), stops.end());
    std::vector<Span> out;
    out.reserve(stops.size() - 1);
    const int p = s.degree;
    for (size_t i = 0; i + 1 < stops.size(); ++i) {
        const double u = stops[i], v = stops[i + 1];
        const int k = ngeom::bspline_detail::find_span(static_cast<int>(s.ctrl.size()) - 1, p, 0.5 * (u + v), s.U);
        std::vector<Span::HPoint> net;
        for (int ends = 0; ends <= p; ++ends) { // the blossom at u, ..., u, v, ..., v with `ends` times v
            std::vector<Span::HPoint> d;
            for (int j = k - p; j <= k; ++j)
                d.push_back(ngeom::bspline_detail::homog(s.ctrl[j], s.weights.empty() ? 1.0 : s.weights[j]));
            for (int r = 1; r <= p; ++r)
                for (int j = p; j >= r; --j) {
                    const double low = s.U[k - p + j], wide = s.U[k + 1 + j - r] - low;
                    const double part = wide > 1e-300 ? ((r <= ends ? v : u) - low) / wide : 0.0;
                    d[j] = ngeom::bspline_detail::mix(d[j - 1], d[j], part);
                }
            net.push_back(d[p]);
        }
        const Vec3 a = i ? out.back().b : from;
        const Vec3 b = i + 2 < stops.size() ? ngeom::bspline_detail::project(net.back()) : to;
        out.emplace_back(c, a, b, u, v, std::move(net));
    }
    return out;
}
inline double distance(const Vec3 &p, const Vec3 &a, const Vec3 &b) { // from a point to a line's stretch
    const Vec3 d = b - a;
    const double n = d.dot(d);
    return (p - a - d * (n > 0 ? ngeom::clampd((p - a).dot(d) / n, 0, 1) : 0)).norm();
}
// Whether the ellipse that `b` is on lies all inside or all around the one of `a`, as the two of a thin wall do.
inline bool around(const Span &a, const Span &b, double tol) {
    if (!a.curve || !b.curve || a.curve->spline || b.curve->spline)
        return false;
    const Vec3 &p = a.curve->p, &q = a.curve->q;
    const double det = p.cross(q).z, short_axis = std::abs(det) / std::hypot(p.norm(), q.norm());
    if (!(short_axis > tol))
        return false;
    auto unit = [&](const Vec3 &v) { return Vec3{v.cross(q).z / det, p.cross(v).z / det, 0}; }; // a's is a unit circle
    const Vec3 u = unit(b.curve->p), v = unit(b.curve->q);
    const double sum = 0.5 * (u.dot(u) + v.dot(v)), far2 = sum + std::hypot(0.5 * (u.dot(u) - v.dot(v)), u.dot(v));
    const double most = std::sqrt(far2), least = most > 0 ? std::abs(u.cross(v).z) / most : 0; // b's semi-axes
    const double off = unit(b.curve->centre - a.curve->centre).norm(), slack = tol / short_axis;
    return most + off < 1 - slack || least - off > 1 + slack;
}
// Whether two straight sides cross, each with its ends clearly on both sides of the other.
inline bool cross(const Span &a, const Span &b, double tol) {
    auto either_side = [&](const Span &s, const Span &o) {
        const Vec3 d = s.b - s.a;
        const double n = d.norm(), u = d.cross(o.a - s.a).z, v = d.cross(o.b - s.a).z;
        return std::min(u, v) < -tol * n && std::max(u, v) > tol * n;
    };
    return either_side(a, b) && either_side(b, a);
}
// Whether two sides come within `tol` of each other. Boxes round ever smaller parts tell; `steps` bounds the work, and
// what is undecided then runs along each other so closely that it counts as touching.
inline bool meet(const Span &a, const Span &b, double tol, int &steps) {
    if (a.apart(b, tol))
        return false;
    if (!a.curve && !b.curve) {
        const Vec3 u = a.b - a.a, v = b.b - b.a;
        const double s0 = u.cross(b.a - a.a).z, s1 = u.cross(b.b - a.a).z, r0 = v.cross(a.a - b.a).z,
                     r1 = v.cross(a.b - b.a).z;
        return (s0 * s1 < 0 && r0 * r1 < 0) || distance(a.a, b.a, b.b) <= tol || distance(a.b, b.a, b.b) <= tol ||
               distance(b.a, a.a, a.b) <= tol || distance(b.b, a.a, a.b) <= tol;
    }
    if (around(a, b, tol) || around(b, a, tol))
        return false;
    if (std::max(a.extent(), b.extent()) <= tol || --steps < 0)
        return true;
    const bool first = a.extent() >= b.extent();
    const auto [head, tail] = (first ? a : b).halves();
    const Span &o = first ? b : a;
    return meet(head, o, tol, steps) || meet(tail, o, tol, steps);
}
// Adds the angle that `s` is seen under from `p`, which is its chord's as soon as `p` is outside its box. False if `p`
// is on it.
inline bool add_angle(const Span &s, const Vec3 &p, double tol, int &steps, double &angle) {
    const bool outside = p.x < s.lo[0] - tol || p.x > s.hi[0] + tol || p.y < s.lo[1] - tol || p.y > s.hi[1] + tol;
    if (!s.curve && distance(p, s.a, s.b) <= tol)
        return false;
    if (!s.curve || outside) {
        const Vec3 u = s.a - p, v = s.b - p;
        angle += std::atan2(u.cross(v).z, u.dot(v));
        return true;
    }
    if (s.extent() <= tol || --steps < 0)
        return false;
    const auto [head, tail] = s.halves();
    return add_angle(head, p, tol, steps, angle) && add_angle(tail, p, tol, steps, angle);
}

} // namespace outline_detail

struct OutlineFault {
    const char *reason = nullptr; // null: nothing speaks against the outlines
    bool area = true;             // they bound the right area all the same
};
// The size of the outlines, measured from the first corner; not a number if a point isn't finite.
inline double outline_size(const std::vector<Outline> &loops) {
    double size = 0;
    for (const Outline &l : loops)
        for (const OutlineSide &s : l) {
            const OutlineCurve *curve = s.curve ? &*s.curve : nullptr;
            for (int k = 0; k < (curve ? 8 : 1); ++k) {
                const double d = ((k ? curve->along(k / 8.0) : s.from) - loops[0][0].from).norm();
                if (!std::isfinite(d))
                    return NAN;
                size = std::max(size, d);
            }
        }
    return size;
}
// The outline in its plane, without the sides that end within `same` of where they start.
inline Outline without_repeats(const Outline &outline, double same) {
    auto short_side = [&](const OutlineSide &s, const ngeom::Vec3 &to) {
        return (to - s.from).norm() <= same && (!s.curve || (s.curve->along(0.5) - s.from).norm() <= same);
    };
    Outline r;
    for (const OutlineSide &s : outline) {
        if (!r.empty() && short_side(r.back(), s.from))
            r.back().curve = s.curve;
        else
            r.push_back({{s.from.x, s.from.y, 0}, s.curve});
    }
    while (r.size() > 1 && short_side(r.back(), r.front().from))
        r.pop_back();
    return r;
}
// What counts as the same point in outlines of this size.
inline double repeat_tolerance(double size) {
    return 1e-6 * size;
}

// What keeps the outlines, the outer one first, from bounding one area without a doubt. Straight sides may touch each
// other, as those of a slit that leads to a hole do: the faces are right, but not every reader calls the solid valid.
// Sides that cross, a curve that touches another side anywhere but in a corner of both (`meet` doesn't tell this from
// crossing), and a hole that isn't in the outer outline bound none.
inline OutlineFault outline_fault(const std::vector<Outline> &outlines) {
    using namespace outline_detail;
    struct Side {
        Span span;
        Vec3 from, to; // the corners of the side that the span is of
        int loop, index, count;
    };
    std::vector<Outline> loops;
    const double same = repeat_tolerance(outline_size(outlines));
    loops.reserve(outlines.size());
    for (const Outline &o : outlines)
        loops.push_back(without_repeats(o, same));
    std::vector<Side> sides;
    double lo[2] = {1e300, 1e300}, hi[2] = {-1e300, -1e300}; // of the outer one
    for (size_t l = 0; l < loops.size(); ++l) {
        const Outline &o = loops[l];
        const int n = static_cast<int>(o.size());
        for (int i = 0; i < n; ++i) {
            const std::optional<OutlineCurve> &curve = o[i].curve;
            const Vec3 &from = o[i].from, &to = o[(i + 1) % n].from;
            for (Span &s : spans_of(curve ? &*curve : nullptr, from, to)) {
                for (int k = 0; k < 2 && l == 0; ++k) {
                    lo[k] = std::min(lo[k], s.lo[k]);
                    hi[k] = std::max(hi[k], s.hi[k]);
                }
                sides.push_back({std::move(s), from, to, static_cast<int>(l), i, n});
            }
        }
    }
    OutlineFault fault;
    const double tol = 1e-7 * std::max(hi[0] - lo[0], hi[1] - lo[1]);
    if (!(tol > 0))
        return fault;
    std::sort(sides.begin(), sides.end(), [](const Side &a, const Side &b) { return a.span.lo[0] < b.span.lo[0]; });
    for (size_t i = 0; i < sides.size(); ++i)
        for (size_t j = i + 1; j < sides.size() && sides[j].span.lo[0] <= sides[i].span.hi[0] + tol; ++j) {
            const Side &a = sides[i], &b = sides[j];
            const int step = std::abs(a.index - b.index);
            if (a.loop == b.loop && (step <= 1 || step == a.count - 1))
                continue; // neighbours share a corner
            auto corner = [&](const Vec3 &p) { return (p - b.from).norm() <= tol || (p - b.to).norm() <= tol; };
            const bool straight = !a.span.curve && !b.span.curve, share = corner(a.from) || corner(a.to);
            int steps = 20000;
            if (!share && !meet(a.span, b.span, tol, steps))
                continue;
            if (!share && (!straight || cross(a.span, b.span, tol)))
                return {"outlines-cross", false};
            fault.reason = "outlines-touch";
        }
    // Outlines that don't cross lie in or beside each other, so one point of a hole tells which, if it isn't on the
    // outer outline. None is if the hole runs along it all the way.
    auto inside = [&](const Vec3 &p) -> std::optional<bool> {
        double angle = 0;
        int steps = 20000;
        for (const Side &s : sides)
            if (s.loop == 0 && !add_angle(s.span, p, tol, steps, angle))
                return std::nullopt;
        return std::abs(angle) > ngeom::PI;
    };
    for (size_t l = 1; l < loops.size(); ++l) {
        std::optional<bool> in;
        for (size_t i = 0; i < loops[l].size() && !in; ++i) {
            const OutlineSide &s = loops[l][i];
            in = inside(s.from);
            if (!in)
                in = inside(s.curve ? s.curve->along(0.5) : (s.from + loops[l][(i + 1) % loops[l].size()].from) * 0.5);
        }
        if (in && !*in)
            return {"hole-outside", false};
    }
    return fault;
}

} // namespace adacpp::brep_emit
