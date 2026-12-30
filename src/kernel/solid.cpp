#include "solid.h"

#include <algorithm>
#include <cmath>
#include <map>

#include "../geom/neutral/ngeom_bspline.h"

namespace adacpp::kernel {

using namespace ngeom;

size_t open_edges(const Solid &s) {
    std::map<int, int> balance; // edge id -> uses along the edge less uses against it
    size_t open = 0;
    for_each_face(s, [&](const auto &face) {
        for (const FaceBoundN &b : face->bounds) {
            open += b.loop->polygon.size();
            for (const OrientedEdgeN &e : b.loop->edges) {
                if (e.edge_id < 0)
                    ++open;
                else
                    balance[e.edge_id] += e.orientation == b.orientation ? 1 : -1;
            }
        }
    });
    for (const auto &[id, uses] : balance)
        open += uses != 0;
    return open;
}

namespace {

// Twice what a path spans with `about`, and its length.
struct Span {
    Vec3 about, area;
    double length = 0;

    void line(const Vec3 &p, const Vec3 &q) {
        area = area + (p - about).cross(q - about);
        length += (q - p).norm();
    }
    // The piece of an ellipse between its chord and the edge, which goes round `f.z` from the one end of the edge to
    // the other, all round if they are one point.
    void ellipse(const OrientedEdgeN &e, const Frame &f, double a, double b) {
        const auto angle = [&](const Vec3 &p) {
            const Vec3 q = f.to_local(p);
            return ellipse_param(a, b, q.x, q.y);
        };
        const Vec3 &from = e.same_sense ? e.e_start : e.e_end, &to = e.same_sense ? e.e_end : e.e_start;
        double turn = TWO_PI;
        if ((from - to).norm() >= 1e-9 * (1 + std::abs(a))) {
            turn = angle(to) - angle(from);
            while (turn <= 1e-12)
                turn += TWO_PI;
        }
        line(e.start, e.end);
        area = area + f.z * (a * b * (turn - std::sin(turn)) * (e.same_sense == e.orientation ? 1 : -1));
        length += turn * std::max(std::abs(a), std::abs(b));
    }
    void edge(const OrientedEdgeN &e) {
        const Curve *c = e.geometry.get();
        if (!c || dynamic_cast<const LineCurve *>(c)) {
            line(e.start, e.end);
        } else if (const auto *k = dynamic_cast<const CircleCurve *>(c)) {
            ellipse(e, k->f, k->r, k->r);
        } else if (const auto *l = dynamic_cast<const EllipseCurve *>(c)) {
            ellipse(e, l->f, l->a1, l->a2);
        } else {
            const std::vector<Vec3> points = e.discretize(1e-3 * (e.end - e.start).norm(), 0.1);
            for (size_t i = 0; i + 1 < points.size(); ++i)
                line(points[i], points[i + 1]);
        }
    }
    void loop(const LoopN &l) {
        for (size_t i = 0; i < l.polygon.size(); ++i)
            line(l.polygon[i], l.polygon[(i + 1) % l.polygon.size()]);
        for (const OrientedEdgeN &e : l.edges)
            edge(e);
    }
};

bool runs_against_its_normal(const FaceSurfaceN &face, const PlaneSurface &plane) {
    double outer = 0; // the largest, which needn't be the first
    bool wrong_hole = false;
    for (const FaceBoundN &b : face.bounds) {
        if (!b.loop)
            continue;
        Span s;
        s.about = !b.loop->edges.empty()     ? b.loop->edges[0].start
                  : !b.loop->polygon.empty() ? b.loop->polygon[0]
                                             : Vec3{};
        s.loop(*b.loop);
        const double area = s.area.dot(plane.f.z) * (b.orientation == face.same_sense ? 1 : -1);
        if (!(std::abs(area) > 1e-9 * s.length * s.length))
            continue;
        if (std::abs(area) > std::abs(outer)) {
            wrong_hole = wrong_hole || outer > 0; // what was the outer one is a hole
            outer = area;
        } else
            wrong_hole = wrong_hole || area > 0;
    }
    return outer < 0 || wrong_hole;
}

} // namespace

const FaceSurfaceN *turned_plane(const Shell &s) {
    for (const auto &face : s)
        if (const auto *plane = dynamic_cast<const PlaneSurface *>(face->surface.get());
            plane && runs_against_its_normal(*face, *plane))
            return face.get();
    return nullptr;
}

namespace {

// A copy of `from` with `change` applied, if it is a T.
template <class T, class Base, class F>
bool copy_as(const std::shared_ptr<Base> &from, std::shared_ptr<Base> &to, F change) {
    const T *t = dynamic_cast<const T *>(from.get());
    if (!t)
        return false;
    auto copy = std::make_shared<T>(*t);
    change(*copy);
    to = copy;
    return true;
}

struct Mover {
    Vec3 by;

    void move(Vec3 &p) const {
        p = p + by;
    }
    void move(std::vector<Vec3> &points) const {
        for (Vec3 &p : points)
            move(p);
    }
    void move(std::shared_ptr<Curve> &c) const {
        const auto framed = [&](auto &x) { move(x.f.o); };
        const std::shared_ptr<Curve> from = c;
        copy_as<LineCurve>(from, c, [&](LineCurve &x) { move(x.pnt); }) || copy_as<CircleCurve>(from, c, framed) ||
            copy_as<EllipseCurve>(from, c, framed) || copy_as<HyperbolaCurve>(from, c, framed) ||
            copy_as<ParabolaCurve>(from, c, framed) ||
            copy_as<PolylineCurve>(from, c, [&](PolylineCurve &x) { move(x.pts); }) ||
            copy_as<BSplineCurve>(from, c, [&](BSplineCurve &x) { move(x.ctrl); }) ||
            copy_as<TrimmedCurve>(from, c, [&](TrimmedCurve &x) { move(x.basis); }) ||
            copy_as<CompositeCurveN>(from, c, [&](CompositeCurveN &x) {
                for (auto &seg : x.segs)
                    move(seg.parent);
            });
    }
    void move(std::shared_ptr<Surface> &s) const {
        const auto framed = [&](auto &x) { move(x.f.o); };
        const std::shared_ptr<Surface> from = s;
        copy_as<PlaneSurface>(from, s, framed) || copy_as<CylinderSurface>(from, s, framed) ||
            copy_as<ConeSurface>(from, s, framed) || copy_as<SphereSurface>(from, s, framed) ||
            copy_as<TorusSurface>(from, s, framed) ||
            copy_as<BSplineSurface>(from, s, [&](BSplineSurface &x) { move(x.ctrl); }) ||
            copy_as<LinearExtrusionSurface>(from, s, [&](LinearExtrusionSurface &x) { move(x.profile); }) ||
            copy_as<RevolutionSurface>(from, s, [&](RevolutionSurface &x) {
                move(x.profile);
                move(x.axis_loc);
            });
    }
    void move(Shell &shell) const {
        for (auto &face : shell) {
            face = std::make_shared<FaceSurfaceN>(*face);
            move(face->surface);
            for (FaceBoundN &b : face->bounds) {
                b.loop = std::make_shared<LoopN>(*b.loop);
                move(b.loop->polygon);
                for (OrientedEdgeN &e : b.loop->edges) {
                    for (Vec3 *p : {&e.start, &e.end, &e.e_start, &e.e_end})
                        move(*p);
                    move(e.geometry);
                }
            }
        }
    }
};

} // namespace

Solid moved(const Solid &s, const Vec3 &by) {
    Solid out = s;
    const Mover m{by};
    for (Piece &p : out.pieces) {
        m.move(p.outer);
        for (Shell &c : p.cavities)
            m.move(c);
    }
    return out;
}

void Box::add(const Vec3 &p) {
    low = {std::min(low.x, p.x), std::min(low.y, p.y), std::min(low.z, p.z)};
    high = {std::max(high.x, p.x), std::max(high.y, p.y), std::max(high.z, p.z)};
}
void Box::add(const Box &b) {
    low = {std::min(low.x, b.low.x), std::min(low.y, b.low.y), std::min(low.z, b.low.z)};
    high = {std::max(high.x, b.high.x), std::max(high.y, b.high.y), std::max(high.z, b.high.z)};
}
double Box::size() const {
    return low.x > high.x ? 0 : (high - low).norm();
}
Vec3 Box::middle() const {
    return (low + high) * 0.5;
}
bool Box::apart(const Box &b, double by) const {
    return b.low.x - high.x > by || b.low.y - high.y > by || b.low.z - high.z > by || low.x - b.high.x > by ||
           low.y - b.high.y > by || low.z - b.high.z > by;
}

namespace {

struct Boxer {
    Box box;

    void endless() {
        box.add({-Box::ENDLESS, -Box::ENDLESS, -Box::ENDLESS});
        box.add({Box::ENDLESS, Box::ENDLESS, Box::ENDLESS});
    }
    void around(const Vec3 &o, const Vec3 &d) {
        box.add(o - d);
        box.add(o + d);
    }
    void ellipse(const Frame &f, double a, double b) {
        around(f.o,
               {std::hypot(a * f.x.x, b * f.y.x), std::hypot(a * f.x.y, b * f.y.y), std::hypot(a * f.x.z, b * f.y.z)});
    }
    void points(const std::vector<Vec3> &p) {
        for (const Vec3 &q : p)
            box.add(q);
    }
    void curve(const Curve &c) {
        if (const auto *k = dynamic_cast<const CircleCurve *>(&c))
            ellipse(k->f, k->r, k->r);
        else if (const auto *e = dynamic_cast<const EllipseCurve *>(&c))
            ellipse(e->f, e->a1, e->a2);
        else if (const auto *p = dynamic_cast<const PolylineCurve *>(&c))
            points(p->pts);
        else if (const auto *b = dynamic_cast<const BSplineCurve *>(&c))
            points(b->ctrl);
        else if (const auto *t = dynamic_cast<const TrimmedCurve *>(&c)) {
            if (dynamic_cast<const LineCurve *>(t->basis.get()))
                points({t->point(0), t->point(1)});
            else
                curve(*t->basis);
        } else if (const auto *all = dynamic_cast<const CompositeCurveN *>(&c))
            for (const auto &seg : all->segs)
                curve(*seg.parent);
        else // a line that nothing ends, a parabola, a hyperbola
            endless();
    }
    void boundary(const FaceSurfaceN &face) {
        for (const FaceBoundN &b : face.bounds) {
            points(b.loop->polygon);
            for (const OrientedEdgeN &e : b.loop->edges) {
                points({e.start, e.end});
                if (e.geometry && !dynamic_cast<const LineCurve *>(e.geometry.get()))
                    curve(*e.geometry);
            }
        }
    }
    // A cone's face with a seam ends where its edges do; without one its tip may lie in it.
    static bool has_seam(const FaceSurfaceN &face) {
        for (const FaceBoundN &b : face.bounds)
            for (const OrientedEdgeN &e : b.loop->edges)
                for (const OrientedEdgeN &o : b.loop->edges)
                    if (&e != &o && (e.start - o.end).norm() == 0 && (e.end - o.start).norm() == 0 &&
                        (e.start - e.end).norm() > 0)
                        return true;
        return false;
    }
    void face(const FaceSurfaceN &f) {
        const Surface *on = f.surface.get();
        boundary(f);
        // Every point of a face that is straight in one direction lies between two of its boundary.
        if (dynamic_cast<const PlaneSurface *>(on) || dynamic_cast<const CylinderSurface *>(on))
            return;
        if (const auto *c = dynamic_cast<const ConeSurface *>(on)) {
            if (!has_seam(f))
                box.add(c->f.o + c->f.z * (-c->r0 / std::tan(c->semi_angle)));
        } else if (const auto *s = dynamic_cast<const SphereSurface *>(on))
            around(s->f.o, {s->r, s->r, s->r});
        else if (const auto *t = dynamic_cast<const TorusSurface *>(on)) {
            const auto wide = [&](double n) { return t->R * std::sqrt(std::max(0.0, 1 - n * n)) + t->r; };
            around(t->f.o, {wide(t->f.z.x), wide(t->f.z.y), wide(t->f.z.z)});
        } else if (const auto *b = dynamic_cast<const BSplineSurface *>(on))
            points(b->ctrl);
        else
            endless();
    }
};

} // namespace

Box box_of(const Solid &s) {
    Boxer b;
    for_each_face(s, [&](const auto &f) { b.face(*f); });
    return b.box;
}

} // namespace adacpp::kernel
