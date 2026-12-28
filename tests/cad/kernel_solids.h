// Made-up solids for the tests of src/kernel, in the project's own terms.
#pragma once

#include <cmath>
#include <functional>
#include <memory>
#include <vector>

#include "../../src/geom/neutral/ngeom_bspline.h"
#include "../../src/kernel/solid.h"

namespace solids {

using namespace adacpp::ngeom;
using adacpp::kernel::Piece;
using adacpp::kernel::Shell;
using adacpp::kernel::Solid;

inline OrientedEdgeN edge(const Vec3 &from, const Vec3 &to, std::shared_ptr<Curve> curve = nullptr, bool along = true) {
    OrientedEdgeN e; // `along`: the curve runs from `from` to `to`
    e.start = from;
    e.end = to;
    e.e_start = along ? from : to;
    e.e_end = along ? to : from;
    e.geometry = std::move(curve);
    e.orientation = along;
    return e;
}
inline FaceBoundN bound(std::vector<OrientedEdgeN> edges) {
    auto loop = std::make_shared<LoopN>();
    loop->edges = std::move(edges);
    return {loop, true};
}
inline FaceBoundN polygon(const std::vector<Vec3> &p) {
    std::vector<OrientedEdgeN> edges;
    edges.reserve(p.size());
    for (size_t i = 0; i < p.size(); ++i)
        edges.push_back(edge(p[i], p[(i + 1) % p.size()]));
    return bound(std::move(edges));
}
inline std::shared_ptr<FaceSurfaceN> face(std::shared_ptr<Surface> s, std::vector<FaceBoundN> bounds,
                                          bool same_sense = true) {
    auto f = std::make_shared<FaceSurfaceN>();
    f->surface = std::move(s);
    f->bounds = std::move(bounds);
    f->same_sense = same_sense;
    return f;
}
// The polygon goes round the outward normal.
inline std::shared_ptr<FaceSurfaceN> flat(const std::vector<Vec3> &p) {
    Vec3 n;
    for (size_t i = 1; i + 1 < p.size(); ++i)
        n = n + (p[i] - p[0]).cross(p[i + 1] - p[0]);
    return face(std::make_shared<PlaneSurface>(Frame::from_axis_ref(p[0], n, p[1] - p[0])), {polygon(p)});
}
inline Solid one(Shell outer) {
    return Solid{{Piece{std::move(outer), {}}}};
}

// The outline, counter-clockwise about `h`, extruded by `h`.
inline Solid prism(const std::vector<Vec3> &p, const Vec3 &h) {
    Shell s;
    std::vector<Vec3> top, bottom(p.rbegin(), p.rend());
    for (size_t i = 0; i < p.size(); ++i) {
        const Vec3 &a = p[i], &b = p[(i + 1) % p.size()];
        top.push_back(a + h);
        s.push_back(flat({a, b, b + h, a + h}));
    }
    s.push_back(flat(top));
    s.push_back(flat(bottom));
    return one(s);
}
inline Solid box(const Vec3 &o, const Vec3 &d) {
    return prism({o, o + Vec3{d.x, 0, 0}, o + Vec3{d.x, d.y, 0}, o + Vec3{0, d.y, 0}}, {0, 0, d.z});
}

// Between circles of radius r0 at `o` and r1 at o + axis: a cylinder, or a cone's frustum. The side has a seam.
inline Solid round(const Vec3 &o, const Vec3 &axis, double r0, double r1) {
    const double h = axis.norm();
    const Frame f0 = Frame::from_axis_ref(o, axis, {1, 0.1, 0.2});
    Frame f1 = f0;
    f1.o = o + axis;
    const auto c0 = std::make_shared<CircleCurve>(f0, r0), c1 = std::make_shared<CircleCurve>(f1, r1);
    const Vec3 p0 = f0.to_world(r0, 0, 0), p1 = f1.to_world(r1, 0, 0);
    std::shared_ptr<Surface> side;
    if (r0 == r1)
        side = std::make_shared<CylinderSurface>(f0, r0);
    else
        side = std::make_shared<ConeSurface>(f0, r0, std::atan((r1 - r0) / h));
    Frame down = f0;
    down.z = f0.z * -1.0;
    down.y = f0.y * -1.0;
    return one({face(side, {bound({edge(p0, p0, c0), edge(p0, p1), edge(p1, p1, c1, false), edge(p1, p0)})}),
                face(std::make_shared<PlaneSurface>(f1), {bound({edge(p1, p1, c1)})}),
                face(std::make_shared<PlaneSurface>(down), {bound({edge(p0, p0, c0, false)})})});
}
inline Solid cylinder(const Vec3 &o, const Vec3 &axis, double r) {
    return round(o, axis, r, r);
}

inline Solid tube(const Vec3 &o, const Vec3 &axis, double outer, double inner) {
    Solid s = cylinder(o, axis, outer);
    const Shell hole = cylinder(o, axis, inner).pieces[0].outer;
    for (const auto &f : hole)
        f->bounds[0].orientation = false;
    hole[0]->same_sense = false;
    s.pieces[0].outer.push_back(hole[0]);
    for (const int cap : {1, 2})
        s.pieces[0].outer[cap]->bounds.push_back(hole[cap]->bounds[0]);
    return s;
}

inline std::shared_ptr<FaceSurfaceN> whole(std::shared_ptr<Surface> s, bool outward = true) {
    return face(std::move(s), {}, outward);
}
inline Solid sphere(const Vec3 &o, double r) {
    return one({whole(std::make_shared<SphereSurface>(Frame::from_axis_ref(o, {0, 0, 1}, {1, 0, 0}), r))});
}
inline Solid torus(const Vec3 &o, double major, double minor) {
    return one({whole(std::make_shared<TorusSurface>(Frame::from_axis_ref(o, {0, 0, 1}, {1, 0, 0}), major, minor))});
}
// A pipe's bend, solid: a torus from the angle `u` on by `turn`, its side in two halves that meet at `v` and opposite.
inline Solid bend(double major, double minor, double u, double turn, double v) {
    const Vec3 up{0, 0, 1};
    const auto out = [](double a) { return Vec3{std::cos(a), std::sin(a), 0}; };
    const auto on = [&](double a, double b) {
        return out(a) * (major + minor * std::cos(b)) + up * (minor * std::sin(b));
    };
    const auto along = [&](double b) {
        return std::make_shared<CircleCurve>(Frame::from_axis_ref(up * (minor * std::sin(b)), up, {1, 0, 0}),
                                             major + minor * std::cos(b));
    };
    const auto across = [&](double a) {
        return std::make_shared<CircleCurve>(Frame::from_axis_ref(out(a) * major, out(a).cross(up), out(a)), minor);
    };
    const double u1 = u + turn, w = v + PI;
    const auto side = [&](double b0, double b1) {
        return face(
            std::make_shared<TorusSurface>(Frame::from_axis_ref({0, 0, 0}, up, {1, 0, 0}), major, minor),
            {bound({edge(on(u, b0), on(u1, b0), along(b0)), edge(on(u1, b0), on(u1, b1), across(u1)),
                    edge(on(u1, b1), on(u, b1), along(b1), false), edge(on(u, b1), on(u, b0), across(u), false)})});
    };
    const auto cap = [&](double a, bool first) {
        const auto s = std::make_shared<PlaneSurface>(
            Frame::from_axis_ref(out(a) * major, out(a).cross(up) * (first ? 1.0 : -1.0), out(a)));
        const Vec3 p = on(a, v), q = on(a, w);
        return face(s, {bound(first ? std::vector{edge(p, q, across(a)), edge(q, p, across(a))}
                                    : std::vector{edge(p, q, across(a), false), edge(q, p, across(a), false)})});
    };
    return one({side(v, w), side(w, v + 2 * PI), cap(u, true), cap(u1, false)});
}
inline Solid with_round_cavity(Solid s, const Vec3 &o, double r) {
    s.pieces[0].cavities.push_back(
        {whole(std::make_shared<SphereSurface>(Frame::from_axis_ref(o, {0, 0, 1}, {1, 0, 0}), r), false)});
    return s;
}

// A box of the size `d` at the origin whose top is a cubic patch over straight sides, its four inner control
// points raised by `rise`: the volume is d.x * d.y * (d.z + rise / 4).
inline Solid pillow(const Vec3 &d, double rise) {
    Solid s = box({0, 0, 0}, d);
    auto top = std::make_shared<BSplineSurface>();
    top->u_degree = top->v_degree = 3;
    top->nu = top->nv = 4;
    top->Uu = top->Uv = {0, 0, 0, 0, 1, 1, 1, 1};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            top->ctrl.push_back({d.x * i / 3, d.y * j / 3, d.z + (i % 3 && j % 3 ? rise : 0)});
    s.pieces[0].outer[4]->surface = top;
    return s;
}

// The solid with every point sent through x -> -x.
inline Solid mirrored(const Solid &s) {
    Solid out = moved(s, {0, 0, 0});
    const auto flip = [](const Vec3 &p) { return Vec3{-p.x, p.y, p.z}; };
    const auto flip_frame = [&](Frame &f, double z = 1) { // right-handed again
        f = Frame::from_axis_ref(flip(f.o), flip(f.z) * z, flip(f.x));
    };
    for_each_face(out, [&](const auto &f) {
        if (auto *p = dynamic_cast<PlaneSurface *>(f->surface.get()))
            flip_frame(p->f);
        else if (auto *c = dynamic_cast<CylinderSurface *>(f->surface.get()))
            flip_frame(c->f);
        else if (auto *b = dynamic_cast<SphereSurface *>(f->surface.get()))
            flip_frame(b->f);
        for (FaceBoundN &b : f->bounds) {
            b.orientation = !b.orientation; // the loop now goes round the other way
            for (OrientedEdgeN &e : b.loop->edges) {
                for (Vec3 *p : {&e.start, &e.end, &e.e_start, &e.e_end})
                    *p = flip(*p);
                if (auto *c = dynamic_cast<CircleCurve *>(e.geometry.get()))
                    flip_frame(c->f, -1); // and so does the circle
            }
        }
    });
    return out;
}

} // namespace solids
