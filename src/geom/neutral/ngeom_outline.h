// An outline of straight sides and arcs of circles in the plane z = 0, while a reader puts it together: point by point
// and arc by arc, or as a polygon whose corners are rounded. It becomes a loop: a polygon if every side is straight,
// else edges, of which the arcs lie on circles, for the mesher to divide and the writers to write as they are.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

#include "ngeom_bspline.h"
#include "ngeom_curves.h"
#include "ngeom_math.h"
#include "ngeom_surfaces.h"
#include "ngeom_topology.h"

namespace adacpp::ngeom {

struct ArcOutline {
    struct Arc {
        size_t from; // the side from points[from] to the point after it
        Vec3 centre;
        double r;
        bool ccw;
    };
    struct Corner {
        Vec3 at;
        double r = 0; // of the arc that touches both sides; 0: sharp
    };
    static constexpr double SAME = 1e-9; // points closer than this are one

    std::vector<Vec3> points;
    std::vector<Arc> arcs; // in the order of `from`; the one from the last point runs to the first

    static ArcOutline polygon(std::vector<Vec3> corners) {
        ArcOutline o;
        o.points = std::move(corners);
        return o;
    }
    static ArcOutline circle(const Vec3 &centre, double r) {
        ArcOutline o;
        o.points = {centre + Vec3{r, 0, 0}};
        o.arcs = {{0, centre, r, true}};
        return o;
    }
    // The closed polygon with its corners rounded. Where two arcs need more than the side between them has, both get
    // smaller in the same proportion, and `fits` becomes false.
    static ArcOutline rounded(const std::vector<Corner> &corners, bool &fits) {
        const size_t n = corners.size();
        ArcOutline o;
        o.points.reserve(2 * n);
        if (std::none_of(corners.begin(), corners.end(), [](const Corner &c) { return c.r > SAME; })) {
            for (const Corner &c : corners)
                o.points.push_back(c.at);
            return o;
        }
        std::vector<Vec3> along(n);              // the direction of the side after each corner
        std::vector<double> length(n), reach(n); // of that side; how far the arc at a corner goes along both its sides
        for (size_t i = 0; i < n; ++i) {
            const Vec3 d = corners[(i + 1) % n].at - corners[i].at;
            length[i] = d.norm();
            along[i] = d.normalized();
        }
        auto turn = [&](size_t i) {
            const Vec3 &in = along[(i + n - 1) % n], &out = along[i];
            return std::atan2(in.cross(out).z, in.dot(out));
        };
        for (size_t i = 0; i < n; ++i)
            reach[i] = corners[i].r > SAME ? corners[i].r * std::abs(std::tan(0.5 * turn(i))) : 0.0;
        std::vector<double> part(n, 1.0);
        for (size_t i = 0; i < n; ++i) {
            const size_t j = (i + 1) % n;
            const double both = reach[i] + reach[j];
            if (both <= length[i] * (1 + 1e-9))
                continue;
            fits = false;
            part[i] = std::min(part[i], length[i] / both);
            part[j] = std::min(part[j], length[i] / both);
        }
        for (size_t i = 0; i < n; ++i) {
            const double r = corners[i].r * part[i], t = reach[i] * part[i], a = turn(i);
            if (!(r > SAME) || std::abs(a) < 1e-9) {
                o.line_to(corners[i].at);
                continue;
            }
            const Vec3 &in = along[(i + n - 1) % n];
            const Vec3 start = corners[i].at - in * t, left{-in.y, in.x, 0};
            o.arc_to(start + left * (a > 0 ? r : -r), r, a > 0, start, corners[i].at + along[i] * t);
        }
        o.close();
        return o;
    }

    bool straight() const {
        return arcs.empty();
    }
    // Whether it can bound an area.
    bool bounds() const {
        return arcs.empty() ? points.size() >= 3 : points.size() >= 2 || arcs[0].r > 0;
    }

    void line_to(const Vec3 &p) {
        if (points.empty() || (points.back() - p).norm() > SAME)
            points.push_back(p);
    }
    // On to `start`, and from there round `centre` to `end`: all the way round if that is the same point.
    void arc_to(const Vec3 &centre, double r, bool ccw, const Vec3 &start, const Vec3 &end) {
        line_to(start);
        const double chord = (end - start).norm();
        // An edge takes ends this close for one point, and so would go all the way round.
        if (!(r > SAME) || (chord > 0 && chord <= 2 * SAME * (1 + r))) {
            line_to(end);
            return;
        }
        arcs.push_back({points.size() - 1, centre, r, ccw});
        points.push_back(chord > 0 ? end : points.back());
    }
    // Go on with a stretch that isn't closed.
    void append(const ArcOutline &o) {
        size_t k = 0;
        for (size_t i = 0; i < o.points.size(); ++i)
            if (i && k < o.arcs.size() && o.arcs[k].from == i - 1) {
                arcs.push_back(o.arcs[k++]);
                arcs.back().from = points.size() - 1;
                points.push_back(o.points[i]);
            } else {
                line_to(o.points[i]);
            }
    }
    // The other way round, of a stretch that isn't closed.
    void reverse() {
        std::reverse(points.begin(), points.end());
        std::reverse(arcs.begin(), arcs.end());
        for (Arc &a : arcs) {
            a.from = points.size() - 2 - a.from;
            a.ccw = !a.ccw;
        }
    }
    // Leave out the last point if it is the first one again: the outline is closed anyway.
    void close() {
        if (points.size() > 1 && (points.front() - points.back()).norm() < SAME)
            points.pop_back();
    }
    // The other way round, of a closed one.
    void reverse_closed() {
        const size_t n = points.size();
        std::reverse(points.begin(), points.end());
        for (Arc &a : arcs) {
            a.from = n - 1 - (a.from + 1) % n;
            a.ccw = !a.ccw;
        }
        std::sort(arcs.begin(), arcs.end(), [](const Arc &a, const Arc &b) { return a.from < b.from; });
    }

    // Twice the area inside a closed one, negative if it runs clockwise.
    double area2() const {
        double sum = 0;
        const size_t n = points.size();
        for (size_t i = 0; i < n; ++i)
            sum += (points[i] - points[0]).cross(points[(i + 1) % n] - points[0]).z;
        for (const Arc &a : arcs) {
            const double way = a.ccw ? 1.0 : -1.0, s = sweep(a);
            sum += way * a.r * a.r * (s - std::sin(s));
        }
        return sum;
    }

    // Turn by the angle whose cosine and sine are given, then move. `mirrored`: with y the other way first.
    void place(double c, double s, const Vec3 &move, bool mirrored = false) {
        const double hand = mirrored ? -1 : 1;
        auto at = [&](const Vec3 &p) {
            const double y = hand * p.y;
            return Vec3{move.x + c * p.x - s * y, move.y + s * p.x + c * y, 0};
        };
        for (Vec3 &p : points)
            p = at(p);
        for (Arc &a : arcs) {
            a.centre = at(a.centre);
            a.ccw = a.ccw != mirrored;
        }
    }

    // The loop of a closed one, which is used up.
    std::shared_ptr<LoopN> loop() && {
        auto lp = std::make_shared<LoopN>();
        if (arcs.empty()) {
            lp->is_poly = true;
            lp->polygon = std::move(points);
            return lp;
        }
        const size_t n = points.size();
        double size = 0;
        for (const Arc &a : arcs)
            size = std::max(size, a.r);
        for (const Vec3 &p : points)
            size = std::max(size, (p - points[0]).norm());
        lp->edges.reserve(n);
        size_t k = 0;
        for (size_t i = 0; i < n; ++i) {
            OrientedEdgeN e;
            e.start = e.e_start = points[i];
            e.end = e.e_end = points[(i + 1) % n];
            if (k < arcs.size() && arcs[k].from == i) {
                const Arc &a = arcs[k++];
                Frame f;
                f.o = a.centre;
                e.geometry = std::make_shared<CircleCurve>(f, a.r);
                e.same_sense = a.ccw;
            } else if ((e.end - e.start).norm() <= 1e-6 * size) {
                continue; // a gap that rounded coordinates leave beside an arc, and no side
            }
            lp->edges.push_back(std::move(e));
        }
        return lp;
    }

private:
    double sweep(const Arc &a) const { // from 0 to a full turn, whichever way it goes
        const Vec3 p = points[a.from] - a.centre, q = points[(a.from + 1) % points.size()] - a.centre;
        if ((p - q).norm() < SAME * (1 + a.r))
            return TWO_PI;
        const double s = std::atan2(p.cross(q).z, p.dot(q));
        return wrap_2pi(a.ccw ? s : -s);
    }
};

// The flat face that a profile's outlines bound, the outer one first. Null if that one bounds nothing; a hole that
// doesn't is left out. The holes run the other way than the outer outline, for the side walls to face outwards;
// one that is given running the same way is turned round.
inline std::shared_ptr<FaceSurfaceN> profile_of(ArcOutline outer, std::vector<ArcOutline> holes = {}) {
    if (!outer.bounds())
        return nullptr;
    auto prof = std::make_shared<FaceSurfaceN>();
    prof->surface = std::make_shared<PlaneSurface>(Frame{});
    prof->same_sense = true;
    prof->bounds.reserve(1 + holes.size());
    const bool turned = !holes.empty() && outer.area2() < 0;
    auto add = [&](ArcOutline o) {
        FaceBoundN fb;
        fb.loop = std::move(o).loop();
        fb.orientation = true;
        prof->bounds.push_back(std::move(fb));
    };
    add(std::move(outer));
    for (ArcOutline &h : holes) {
        if (!h.bounds())
            continue;
        if ((h.area2() < 0) == turned)
            h.reverse_closed();
        add(std::move(h));
    }
    return prof;
}

// Whether a curve leaves the straight lines between its points.
inline bool is_curved(const Curve *g) {
    if (!g || dynamic_cast<const LineCurve *>(g) || dynamic_cast<const PolylineCurve *>(g))
        return false;
    if (const auto *t = dynamic_cast<const TrimmedCurve *>(g))
        return is_curved(t->basis.get());
    if (const auto *c = dynamic_cast<const CompositeCurveN *>(g))
        return std::any_of(c->segs.begin(), c->segs.end(),
                           [](const CompositeCurveN::Seg &s) { return is_curved(s.parent.get()); });
    if (const auto *b = dynamic_cast<const BSplineCurve *>(g)) {
        if (b->degree < 2 || b->ctrl.size() < 2)
            return false;
        const Vec3 along = b->ctrl.back() - b->ctrl.front();
        const double length = along.norm();
        return !(length > 0) || std::any_of(b->ctrl.begin(), b->ctrl.end(), [&](const Vec3 &p) {
            return (p - b->ctrl.front()).cross(along).norm() > 1e-9 * length * length;
        });
    }
    return true;
}
// Whether any side of the profile's outlines is curved.
inline bool has_arcs(const FaceSurfaceN &profile) {
    for (const FaceBoundN &b : profile.bounds)
        if (b.loop && !b.loop->is_poly)
            for (const OrientedEdgeN &e : b.loop->edges)
                if (is_curved(e.geometry.get()))
                    return true;
    return false;
}

} // namespace adacpp::ngeom
