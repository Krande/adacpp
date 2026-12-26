#include "solid.h"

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

} // namespace adacpp::kernel
