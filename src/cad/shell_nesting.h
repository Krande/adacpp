// Which of a solid's closed shells lies inside which: a shell inside another one is a cavity of it, a shell
// inside a cavity is a solid of its own again, and so on inwards. Decided by the shapes alone, as a shell's
// faces don't reliably say which side of them is material (a file may keep that in a flag of the shell).
//
// A point of one shell is inside another if that one goes round it: if the solid angles of its faces, seen from
// the point, add up to a full sphere and not to nothing. Those two cases are so far apart that a coarse form of
// the faces is enough: a plane face as a fan over each of its loops, a curved one as strips over its surface, cut
// off where the outline crosses them. An edge that a face uses once in each direction is a seam, where the surface
// meets itself: it bounds nothing, and a face with no other edges is all of its surface. A fan also covers the holes
// and the hollows of its face, but once in each direction, which adds up to nothing. The point asked about is one deep
// in the space that the shell encloses, and not one on the shell, which can be closer to the other shell than the
// coarse form is to the exact one: a thin wall. Only shells whose boxes contain each other are looked at.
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

// The parameters of a surface, with a period also where it closes on itself without saying so, as a closed curve does
// that is swept or revolved.
class Parameters {
public:
    struct Direction {
        double lo = 0, hi = 0; // of the surface; the same if it has no end or doesn't tell
        double period = 0;     // 0: open
        bool wrap = false;     // the surface can't be asked beyond its ends

        double inside(double x) const {
            return wrap && std::isfinite(x) ? x - period * std::floor((x - lo) / period) : x;
        }
    };
    Direction u, v;

    explicit Parameters(const ngeom::Surface &s) : s_(s) {
        bool u_periodic, v_periodic;
        s.periods(u_periodic, u.period, v_periodic, v.period);
        if (!u_periodic)
            u.period = 0;
        if (!v_periodic)
            v.period = 0;
        if (const auto *b = dynamic_cast<const ngeom::BSplineSurface *>(&s)) {
            b->domain(u.lo, u.hi, v.lo, v.hi);
        } else if (const auto *r = dynamic_cast<const ngeom::RevolutionSurface *>(&s)) {
            r->domain(u.lo, u.hi, v.lo, v.hi);
        } else if (const auto *e = dynamic_cast<const ngeom::LinearExtrusionSurface *>(&s)) {
            e->domain(u.lo, u.hi, v.lo, v.hi);
            v = {}; // goes on beyond its depth
        }
        const auto closes = [&](Direction &d, const Direction &other, auto point) {
            if (d.period > 0 || !(d.hi > d.lo) || !std::isfinite(d.hi - d.lo))
                return;
            const Vec3 middle = point(0.5 * (d.lo + d.hi), other.lo);
            for (const double t : {0.0, 0.37, 0.71}) {
                const double at = other.lo + t * (other.hi - other.lo);
                const Vec3 p = point(d.lo, at);
                if ((p - point(d.hi, at)).norm() > 1e-6 * (p - middle).norm())
                    return;
            }
            d.period = d.hi - d.lo;
            d.wrap = true;
        };
        closes(u, v, [&](double a, double b) { return s_.point(a, b); });
        closes(v, u, [&](double a, double b) { return s_.point(b, a); });
    }
    Vec3 point(double a, double b) const {
        return s_.point(u.inside(a), v.inside(b));
    }
    Vec3 normal(double a, double b) const {
        return s_.normal(u.inside(a), v.inside(b));
    }
    bool of(const Vec3 &p, double u_near, double v_near, double &a, double &b) const {
        return s_.uv(p, u.inside(u_near), v.inside(v_near), a, b);
    }

private:
    const ngeom::Surface &s_;
};

// A curved face, the one with index `f` in the topology, as strips along v, one for each step in u.
class Strips {
public:
    Strips(const ngeom::FaceSurfaceN &face, size_t f, const ShellTopology &topology, std::vector<Triangle> &out)
        : s_(*face.surface), at_(s_), sense_(face.same_sense ? 1.0 : -1.0), out_(out) {
        std::vector<std::pair<int, bool>> uses; // edge, along it
        for (size_t b = 0; b < face.bounds.size(); ++b)
            for (auto [use, end] = topology.loop(f, b); use != end; ++use)
                uses.push_back({use->edge, use->forward == face.bounds[b].orientation});
        std::sort(uses.begin(), uses.end());
        for (size_t b = 0; b < face.bounds.size(); ++b)
            add_outline(topology, topology.loop(f, b), face.bounds[b].orientation, uses);
        find_range();
        if (lost_ || !(u1_ > u0_) || !(v1_ > v0_))
            return;
        // An outline has what it bounds to its left, seen against the face's normal. In the (u, v) plane that is the
        // right side where the parameters run the other way about the surface's normal, or the face has the opposite
        // one.
        const double u = 0.5 * (u0_ + u1_), v = v0_ + 0.37 * (v1_ - v0_), du = 1e-4 * (u1_ - u0_),
                     dv = 1e-4 * (v1_ - v0_);
        const Vec3 cross =
            (at_.point(u + du, v) - at_.point(u - du, v)).cross(at_.point(u, v + dv) - at_.point(u, v - dv));
        turn_ = cross.dot(at_.normal(u, v)) < 0.0 ? -1.0 : 1.0;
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
    const Parameters at_;
    double sense_, turn_ = 1.0;
    std::vector<Triangle> &out_;
    double u0_ = std::numeric_limits<double>::max(), u1_ = std::numeric_limits<double>::lowest();
    double v0_ = std::numeric_limits<double>::max(), v1_ = std::numeric_limits<double>::lowest();
    bool lost_ = false; // an edge isn't on the surface
    std::vector<std::pair<Uv, Uv>> outline_;

    static double closest(double x, double hint, double period) {
        return x + period * std::round((hint - x) / period);
    }
    // `uses`: all of the face's, sorted.
    void add_outline(const ShellTopology &topology,
                     std::pair<const ShellTopology::Use *, const ShellTopology::Use *> loop, bool along,
                     const std::vector<std::pair<int, bool>> &uses) {
        const auto n = loop.second - loop.first;
        Uv last{NAN, NAN};
        for (auto k = 0 * n; k < n; ++k) {
            const ShellTopology::Use &use = along ? loop.first[k] : loop.first[n - 1 - k];
            const bool forward = use.forward == along;
            const auto times = [&](bool way) {
                const auto [from, to] = std::equal_range(uses.begin(), uses.end(), std::pair{use.edge, way});
                return to - from;
            };
            const bool seam = times(true) == 1 && times(false) == 1;
            const size_t before = outline_.size();
            bool first = true;
            for (const Vec3 &p : topology.points(use.edge, forward)) {
                Uv q{0, 0};
                if (!at_.of(p, last.u, last.v, q.u, q.v))
                    continue;
                if (!std::isnan(last.u)) {
                    if (s_.degenerate_at(q.u, q.v)) // a pole has any u
                        q.u = last.u;
                    if (at_.u.period > 0)
                        q.u = closest(q.u, last.u, at_.u.period);
                    if (at_.v.period > 0)
                        q.v = closest(q.v, last.v, at_.v.period);
                }
                u0_ = std::min(u0_, q.u);
                u1_ = std::max(u1_, q.u);
                v0_ = std::min(v0_, q.v);
                v1_ = std::max(v1_, q.v);
                if (!first && !seam)
                    outline_.push_back({last, q});
                first = false;
                last = q;
            }
            lost_ |= !seam && outline_.size() == before;
        }
    }
    void find_range() {
        const auto range = [&](double &lo, double &hi, const Parameters::Direction &d) {
            // the seams reach the ends of the surface at the most, and an outline may leave a pole out
            if (d.hi > d.lo && (outline_.empty() || !(hi - lo > 1e-9 * (d.hi - d.lo)))) {
                lo = d.lo;
                hi = d.hi;
            }
            if (lo > hi)
                lo = hi = 0.0;
            if (d.period > 0)
                hi = lo + d.period;
        };
        range(u0_, u1_, at_.u);
        range(v0_, v1_, at_.v);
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
        const double period = rows ? at_.v.period : at_.u.period, fold = rows ? at_.u.period : at_.v.period,
                     from = rows ? u0_ : v0_;
        for (const auto &[p, q] : outline_) {
            const double a = rows ? p.v : p.u, b = rows ? q.v : q.u, ya = rows ? p.u : p.v, yb = rows ? q.u : q.v;
            const double lo = std::min(a, b), hi = std::max(a, b);
            // a step is at most half a period long (add_outline), so it crosses the line once or not at all
            const double x = period > 0 ? at + period * std::ceil((lo - at) / period) : at;
            if (!(x >= lo && x < hi))
                continue;
            double y = ya + (yb - ya) * (x - a) / (b - a);
            if (fold > 0)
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
            const Vec3 p = at_.point(ua, v), q = at_.point(ub, v), r = at_.point(ub, w), t = at_.point(ua, w);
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

// False if a curved face gives none.
inline bool add_triangles(const ngeom::FaceSurfaceN &f, size_t index, const ShellTopology &topology, bool turned,
                          std::vector<Triangle> &out) {
    const size_t begin = out.size();
    if (!dynamic_cast<const ngeom::PlaneSurface *>(f.surface.get())) {
        Strips(f, index, topology, out);
        if (turned)
            for (size_t i = begin; i < out.size(); ++i)
                std::swap(out[i][1], out[i][2]);
        return out.size() > begin;
    }
    for (const ngeom::FaceBoundN &b : f.bounds) {
        if (!b.loop)
            continue;
        const std::vector<Vec3> p = b.loop->discretize(0.0, 0.35);
        for (size_t i = 1; i + 1 < p.size(); ++i)
            out.push_back(b.orientation != turned ? Triangle{p[0], p[i], p[i + 1]} : Triangle{p[0], p[i + 1], p[i]});
    }
    return true;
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
    bool unknown = false; // another shell is close enough to matter, and the faces don't tell which one is inside
};

// `shells`: ones that close, of `faces`, whose topology it is.
inline std::vector<Nesting> nest(const ShellTopology::Faces &faces, const ShellTopology &topology,
                                 const std::vector<const ShellTopology::Shell *> &shells) {
    using namespace nesting_detail;
    const size_t n = shells.size();
    std::vector<Nesting> out(n);
    std::vector<std::vector<Triangle>> triangles(n);
    std::vector<Box> box(n), reach(n); // reach: the box and what the coarse form can fall short of it
    std::vector<double> volume(n, 0.0);
    std::vector<size_t> by_box, by_reach, incomplete;
    for (size_t s = 0; s < n; ++s) {
        bool complete = true;
        for (size_t i = 0; i < shells[s]->faces.size(); ++i) {
            const int f = shells[s]->faces[i];
            complete &= add_triangles(*faces[f], f, topology, shells[s]->turned[i], triangles[s]);
        }
        if (!complete) {
            incomplete.push_back(s);
            for (const int f : shells[s]->faces)
                for (size_t b = 0; b < faces[f]->bounds.size(); ++b)
                    for (auto [use, end] = topology.loop(f, b); use != end; ++use)
                        box[s].add(topology.vertices()[topology.edges()[use->edge].v0]);
        }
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
        out[s].unknown = !p;
        a.erase(std::remove_if(a.begin(), a.end(),
                               [&](size_t b) {
                                   const double w = p ? std::abs(winding(triangles[b], *p)) : 0.0;
                                   out[s].unknown |= w > 0.25 && w < 0.75;
                                   return w < 0.5;
                               }),
                a.end());
    }
    for (const size_t s : incomplete)
        for (size_t b = 0; b < n; ++b)
            out[s].unknown |= b != s && box[s].meets(box[b]);
    for (size_t s = 0; s < n; ++s)
        if (around[s].size() % 2)
            out[s].cavity_of =
                static_cast<int>(*std::max_element(around[s].begin(), around[s].end(), [&](size_t a, size_t b) {
                    return around[a].size() < around[b].size();
                }));
    return out;
}

} // namespace adacpp::brep_emit
