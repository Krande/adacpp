// Which of a solid's closed shells lies inside which: a shell inside another one is a cavity of it, a shell
// inside a cavity is a solid of its own again, and so on inwards. Decided by the shapes alone, as a shell's
// faces don't reliably say which side of them is material (a file may keep that in a flag of the shell).
//
// A point of one shell is inside another if that one goes round it: if the solid angles of its faces, seen from
// the point, add up to a full sphere and not to nothing. Those two cases are so far apart that a coarse form of
// the faces is enough: a plane face as a fan over each of its loops, a curved one as strips over its surface, cut
// off where the outline crosses them. A fan also covers the holes and the hollows of its face, but once in each
// direction, which adds up to nothing. The point asked about is one deep in the space that the shell encloses, and
// not one on the shell, which can be closer to the other shell than the coarse form is to the exact one: a thin
// wall. Only shells whose boxes contain each other are looked at.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <iterator>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "../geom/neutral/ngeom_bspline.h"
#include "../geom/neutral/ngeom_surfaces.h"
#include "../geom/neutral/ngeom_topology.h"
#include "shell_topology.h"

namespace adacpp::brep_emit {

// Whether the surface closes on itself all round, so that a face without any edge is all of it.
inline bool closed_surface(const ngeom::Surface *s) {
    using namespace ngeom;
    if (dynamic_cast<const SphereSurface *>(s) || dynamic_cast<const TorusSurface *>(s))
        return true;
    const auto *b = dynamic_cast<const BSplineSurface *>(s);
    return b && b->u_closed && b->v_closed;
}

namespace nesting_detail {

using ngeom::Vec3;
using Triangle = std::array<Vec3, 3>;

// A curved face as strips along v, one for each step in u.
class Strips {
public:
    Strips(const ngeom::FaceSurfaceN &face, std::vector<Triangle> &out)
        : s_(*face.surface), sense_(face.same_sense ? 1.0 : -1.0), out_(out) {
        s_.periods(u_periodic_, pu_, v_periodic_, pv_);
        for (const ngeom::FaceBoundN &b : face.bounds)
            if (b.loop)
                add_outline(*b.loop, b.orientation);
        find_range();
        if (!(u1_ > u0_) || !(v1_ > v0_))
            return;
        // An outline has what it bounds to its left, seen against the face's normal. In the (u, v) plane that is the
        // right side where the parameters run the other way about the surface's normal, or the face has the opposite
        // one.
        const double u = 0.5 * (u0_ + u1_), v = v0_ + 0.37 * (v1_ - v0_), du = 1e-4 * (u1_ - u0_),
                     dv = 1e-4 * (v1_ - v0_);
        const Vec3 cross = (s_.point(u + du, v) - s_.point(u - du, v)).cross(s_.point(u, v + dv) - s_.point(u, v - dv));
        turn_ = cross.dot(s_.normal(u, v)) < 0.0 ? -1.0 : 1.0;
        for (int i = 0; i < COLUMNS; ++i)
            column(i);
    }

private:
    static constexpr int COLUMNS = 24, ROWS = 8;
    struct Uv {
        double u, v;
    };
    struct Crossing {
        double at;
        bool above; // the face is on the side of the larger parameter
    };
    const ngeom::Surface &s_;
    double sense_, turn_ = 1.0;
    std::vector<Triangle> &out_;
    bool u_periodic_ = false, v_periodic_ = false;
    double pu_ = 0, pv_ = 0;
    double u0_ = 0, u1_ = 0, v0_ = 0, v1_ = 0;
    std::vector<std::pair<Uv, Uv>> outline_;

    static double closest(double x, double hint, double period) {
        return x + period * std::round((hint - x) / period);
    }
    void add_outline(const ngeom::LoopN &loop, bool along) {
        std::vector<Vec3> p = loop.discretize(0.0, 0.35);
        if (p.size() < 2)
            return;
        if (!along)
            std::reverse(p.begin(), p.end());
        Uv last{NAN, NAN};
        for (size_t i = 0; i <= p.size(); ++i) {
            Uv q{0, 0};
            if (!s_.uv(p[i % p.size()], last.u, last.v, q.u, q.v))
                continue;
            if (s_.degenerate_at(q.u, q.v) && i > 0) // a pole has any u
                q.u = last.u;
            if (!std::isnan(last.u)) {
                if (u_periodic_)
                    q.u = closest(q.u, last.u, pu_);
                if (v_periodic_)
                    q.v = closest(q.v, last.v, pv_);
                outline_.push_back({last, q});
            }
            last = q;
        }
    }
    void find_range() {
        u0_ = v0_ = std::numeric_limits<double>::max();
        u1_ = v1_ = std::numeric_limits<double>::lowest();
        for (const auto &[a, b] : outline_) {
            u0_ = std::min({u0_, a.u, b.u});
            u1_ = std::max({u1_, a.u, b.u});
            v0_ = std::min({v0_, a.v, b.v});
            v1_ = std::max({v1_, a.v, b.v});
        }
        if (outline_.empty()) {
            u0_ = v0_ = 0.0;
            if (const auto *b = dynamic_cast<const ngeom::BSplineSurface *>(&s_))
                b->domain(u0_, u1_, v0_, v1_);
        }
        if (u_periodic_)
            u1_ = u0_ + pu_;
        if (v_periodic_)
            v1_ = v0_ + pv_;
        if (const auto caps = s_.v_caps()) {
            if (std::isfinite(caps->first))
                v0_ = caps->first;
            if (std::isfinite(caps->second))
                v1_ = caps->second;
        }
    }
    // Where the outline crosses the line u = at (or v = at, for `rows`), in order.
    std::vector<Crossing> crossings(double at, bool rows) const {
        std::vector<Crossing> c;
        const bool wraps = rows ? v_periodic_ : u_periodic_, folds = rows ? u_periodic_ : v_periodic_;
        const double period = rows ? pv_ : pu_, fold = rows ? pu_ : pv_, from = rows ? u0_ : v0_;
        for (const auto &[p, q] : outline_) {
            const double a = rows ? p.v : p.u, b = rows ? q.v : q.u, ya = rows ? p.u : p.v, yb = rows ? q.u : q.v;
            const double lo = std::min(a, b), hi = std::max(a, b);
            // a step is at most half a period long (add_outline), so it crosses the line once or not at all
            const double x = wraps ? at + period * std::ceil((lo - at) / period) : at;
            if (!(x >= lo && x < hi))
                continue;
            double y = ya + (yb - ya) * (x - a) / (b - a);
            if (folds)
                y -= fold * std::floor((y - from) / fold);
            c.push_back({y, ((b > a) != rows) == (turn_ * sense_ > 0)});
        }
        std::sort(c.begin(), c.end(), [](const Crossing &x, const Crossing &y) { return x.at < y.at; });
        return c;
    }
    static bool inside(const std::vector<Crossing> &c, double at) {
        for (const Crossing &x : c)
            if (x.at > at)
                return !x.above;
        return c.back().above;
    }
    // Whether the face covers the line u = at, which its outline doesn't cross.
    bool covers(double at) const {
        const double v = 0.5 * (v0_ + v1_);
        if (outline_.empty())
            return true;
        if (const auto row = crossings(v, true); !row.empty())
            return inside(row, at);
        const auto &widest = *std::max_element(outline_.begin(), outline_.end(), [](const auto &x, const auto &y) {
            return std::abs(x.second.u - x.first.u) < std::abs(y.second.u - y.first.u);
        });
        const auto other = crossings(0.5 * (widest.first.u + widest.second.u), false);
        return !other.empty() && inside(other, v);
    }
    void column(int i) {
        const double a = u0_ + (u1_ - u0_) * i / COLUMNS, b = u0_ + (u1_ - u0_) * (i + 1) / COLUMNS;
        const auto c = crossings(0.5 * (a + b), false);
        if (c.empty()) {
            if (covers(0.5 * (a + b)))
                strip(a, b, v0_, v1_);
            return;
        }
        double from = v0_;
        for (const Crossing &x : c) {
            if (!x.above)
                strip(a, b, from, x.at);
            from = x.at;
        }
        if (c.back().above)
            strip(a, b, from, v1_);
    }
    void strip(double ua, double ub, double va, double vb) {
        if (!(vb > va))
            return;
        for (int j = 0; j < ROWS; ++j) {
            const double v = va + (vb - va) * j / ROWS, w = va + (vb - va) * (j + 1) / ROWS;
            const Vec3 p = s_.point(ua, v), q = s_.point(ub, v), r = s_.point(ub, w), t = s_.point(ua, w);
            if (sense_ * turn_ > 0) {
                out_.push_back({p, q, r});
                out_.push_back({p, r, t});
            } else {
                out_.push_back({p, r, q});
                out_.push_back({p, t, r});
            }
        }
    }
};

inline void add_triangles(const ngeom::FaceSurfaceN &f, bool turned, std::vector<Triangle> &out) {
    const size_t begin = out.size();
    if (!f.fit_plane_from_loop && !dynamic_cast<const ngeom::PlaneSurface *>(f.surface.get())) {
        Strips(f, out);
        if (turned)
            for (size_t i = begin; i < out.size(); ++i)
                std::swap(out[i][1], out[i][2]);
        return;
    }
    for (const ngeom::FaceBoundN &b : f.bounds) {
        if (!b.loop)
            continue;
        const std::vector<Vec3> p = b.loop->discretize(0.0, 0.35);
        for (size_t i = 1; i + 1 < p.size(); ++i)
            out.push_back(b.orientation != turned ? Triangle{p[0], p[i], p[i + 1]} : Triangle{p[0], p[i + 1], p[i]});
    }
}

// How often the triangles go round the point: about 1 or -1 inside a closed surface, about 0 outside.
inline double winding(const std::vector<Triangle> &triangles, const Vec3 &at) {
    double angle = 0;
    for (const Triangle &t : triangles) {
        const Vec3 a = t[0] - at, b = t[1] - at, c = t[2] - at;
        const double la = a.norm(), lb = b.norm(), lc = c.norm(), l = la * lb * lc, side = a.dot(b.cross(c));
        if (std::abs(side) <= 1e-9 * l) // level with the triangle, where rounding would pick the side
            continue;
        angle += std::atan2(side, l + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb);
    }
    return angle / ngeom::TWO_PI;
}

struct Within {
    Vec3 at;
    double depth;
};
// The middle of the longest stretch inside the shell on the line through triangle `i`, square to it. A crossing goes
// in or out by the way that its triangle faces, so where a fan covers more than its face, the crossings cancel.
inline std::optional<Within> middle_of_line(const std::vector<Triangle> &triangles, size_t i,
                                            std::vector<std::pair<double, int>> &crossings) {
    const Triangle &t = triangles[i];
    const Vec3 dir = (t[1] - t[0]).cross(t[2] - t[0]).normalized(), from = (t[0] + t[1] + t[2]) * (1.0 / 3.0);
    crossings.clear();
    for (const Triangle &other : triangles) {
        const Vec3 a = other[0], u = other[1] - a, v = other[2] - a, p = dir.cross(v);
        const double det = u.dot(p);
        if (det == 0.0)
            continue;
        const Vec3 w = from - a, q = w.cross(u);
        const double x = w.dot(p) / det, y = dir.dot(q) / det;
        if (x >= 0.0 && y >= 0.0 && x + y <= 1.0)
            crossings.push_back({v.dot(q) / det, det > 0.0 ? 1 : -1});
    }
    std::sort(crossings.begin(), crossings.end());
    std::optional<Within> best;
    int around = 0;
    for (size_t k = 0; k + 1 < crossings.size(); ++k) {
        around += crossings[k].second;
        const double length = crossings[k + 1].first - crossings[k].first;
        if (around != 0 && length > (best ? best->depth : 0.0))
            best = Within{from + dir * (crossings[k].first + 0.5 * length), length};
    }
    return best;
}

// A point in the space that the triangles enclose, not too close to them: the deepest one that a few lines find.
// None if no line gives one that the triangles go round.
inline std::optional<Vec3> point_within(const std::vector<Triangle> &triangles) {
    constexpr size_t FEW = 8, MOST = 256; // lines
    std::vector<std::pair<double, int>> crossings;
    std::vector<Within> found;
    size_t lines = 0;
    // a few triangles from all over the shell, then the ones half way between them, and so on
    for (size_t step = std::bit_floor(std::max<size_t>(1, triangles.size() / FEW)), first = 0;; first = step /= 2) {
        found.clear();
        for (size_t i = first; i < triangles.size() && lines < MOST; i += first ? 2 * step : step, ++lines)
            if (const auto p = middle_of_line(triangles, i, crossings))
                found.push_back(*p);
        std::sort(found.begin(), found.end(), [](const Within &a, const Within &b) { return a.depth > b.depth; });
        for (const Within &p : found)
            if (std::abs(winding(triangles, p.at)) > 0.5)
                return p.at;
        if (step == 1 || lines >= MOST)
            return std::nullopt;
    }
}

} // namespace nesting_detail

struct Nesting {
    int cavity_of = -1;   // the shell that this one is a cavity of; -1: a solid of its own
    bool outwards = true; // the faces look away from the space that the shell encloses
};

// `shells`: ones that close, of `faces`.
inline std::vector<Nesting> nest(const ShellTopology::Faces &faces,
                                 const std::vector<const ShellTopology::Shell *> &shells) {
    using namespace nesting_detail;
    const size_t n = shells.size();
    std::vector<Nesting> out(n);
    std::vector<std::vector<Triangle>> triangles(n);
    std::vector<Box> box(n), reach(n); // reach: the box and what the coarse form can fall short of it
    std::vector<double> volume(n, 0.0);
    std::vector<size_t> by_box, by_reach;
    for (size_t s = 0; s < n; ++s) {
        for (size_t i = 0; i < shells[s]->faces.size(); ++i)
            add_triangles(*faces[shells[s]->faces[i]], shells[s]->turned[i], triangles[s]);
        if (triangles[s].empty())
            continue;
        const Vec3 o = triangles[s][0][0];
        for (const Triangle &t : triangles[s]) {
            for (const Vec3 &p : t)
                box[s].add(p);
            volume[s] += (t[0] - o).dot((t[1] - o).cross(t[2] - o));
        }
        out[s].outwards = volume[s] >= 0;
        const double margin = 0.01 * box[s].diagonal();
        reach[s] = box[s];
        reach[s].add(box[s].lo - Vec3{margin, margin, margin});
        reach[s].add(box[s].hi + Vec3{margin, margin, margin});
        by_box.push_back(s);
    }
    by_reach = by_box;
    std::sort(by_box.begin(), by_box.end(), [&](size_t a, size_t b) { return box[a].lo.x < box[b].lo.x; });
    std::sort(by_reach.begin(), by_reach.end(), [&](size_t a, size_t b) { return reach[a].lo.x < reach[b].lo.x; });
    std::vector<std::vector<size_t>> around(n);
    std::vector<size_t> passing; // the shells along x whose boxes may contain this one's
    size_t next = 0;
    for (const size_t s : by_box) {
        for (; next < by_reach.size() && reach[by_reach[next]].lo.x <= box[s].lo.x; ++next)
            passing.push_back(by_reach[next]);
        passing.erase(
            std::remove_if(passing.begin(), passing.end(), [&](size_t b) { return reach[b].hi.x < box[s].lo.x; }),
            passing.end());
        std::vector<size_t> &a = around[s];
        std::copy_if(passing.begin(), passing.end(), std::back_inserter(a),
                     [&](size_t b) { return std::abs(volume[b]) > std::abs(volume[s]) && reach[b].contains(box[s]); });
        if (a.empty())
            continue;
        // Without a point nothing says that it is a cavity, and it stays a solid of its own: a solid too many can be
        // seen, a cavity that is none takes material away.
        const auto p = point_within(triangles[s]);
        a.erase(std::remove_if(a.begin(), a.end(),
                               [&](size_t b) { return !p || std::abs(winding(triangles[b], *p)) < 0.5; }),
                a.end());
    }
    for (size_t s = 0; s < n; ++s)
        if (around[s].size() % 2)
            out[s].cavity_of =
                static_cast<int>(*std::max_element(around[s].begin(), around[s].end(), [&](size_t a, size_t b) {
                    return around[a].size() < around[b].size();
                }));
    return out;
}

} // namespace adacpp::brep_emit
