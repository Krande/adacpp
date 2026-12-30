// A solid under a 4x4 matrix, the matrix worked into the solid's own definition: its placement stays a right-handed
// rotation and a move, and a scale or a mirror goes into the profile, the depth, the axis or the path. A solid keeps
// its kind where the matrix lets it (an extrusion always, a revolved solid under one equal scale); a revolved solid
// under any other matrix becomes the sweep of its profile round the axis.
//
// Matrices are column-major with the bottom row 0 0 0 1 (ifc_transform.h). No CAD kernel.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

#include "../geom/neutral/ngeom_math.h"
#include "../geom/neutral/ngeom_outline.h" // has_arcs
#include "../geom/neutral/ngeom_topology.h"
#include "ifc_transform.h"
#include "solid_form.h" // revolve_angle

namespace adacpp::solid_transform {

using ifc_transform::Mat4;
using ngeom::Frame;
using ngeom::Vec3;

inline Vec3 linear(const Mat4 &m, const Vec3 &v) {
    return {m[0] * v.x + m[4] * v.y + m[8] * v.z, m[1] * v.x + m[5] * v.y + m[9] * v.z,
            m[2] * v.x + m[6] * v.y + m[10] * v.z};
}
inline Vec3 point(const Mat4 &m, const Vec3 &p) {
    const Vec3 r = linear(m, p);
    return {r.x + m[12], r.y + m[13], r.z + m[14]};
}
inline Mat4 multiply(const Mat4 &a, const Mat4 &b) {
    Mat4 r{};
    for (int c = 0; c < 4; ++c)
        for (int k = 0; k < 4; ++k)
            for (int i = 0; i < 4; ++i)
                r[c * 4 + i] += a[k * 4 + i] * b[c * 4 + k];
    return r;
}
template <class T> Mat4 widen(const std::array<T, 16> &m) {
    Mat4 r{};
    for (int k = 0; k < 16; ++k)
        r[k] = m[k];
    return r;
}
// The inverse of a matrix that split() doesn't call degenerate.
inline Mat4 inverse(const Mat4 &m) {
    const Vec3 x{m[0], m[1], m[2]}, y{m[4], m[5], m[6]}, z{m[8], m[9], m[10]};
    const double det = x.cross(y).dot(z);
    const Vec3 r0 = y.cross(z) * (1 / det), r1 = z.cross(x) * (1 / det), r2 = x.cross(y) * (1 / det);
    const Vec3 t{m[12], m[13], m[14]};
    return {r0.x, r1.x, r2.x, 0, r0.y, r1.y, r2.y, 0, r0.z, r1.z, r2.z, 0, -r0.dot(t), -r1.dot(t), -r2.dot(t), 1};
}

// An edge on a circle or an ellipse in a profile's plane where `linear` and the move `o` take it: on a circle again if
// they keep it round, else on an ellipse. Null for any other curve.
inline std::shared_ptr<ngeom::Curve> map_conic(const ngeom::Curve *g, const Vec3 &x, const Vec3 &y, const Vec3 &o) {
    auto turn = [&](const Vec3 &v) { return Vec3{x.x * v.x + y.x * v.y, x.y * v.x + y.y * v.y, 0}; };
    const auto *c = dynamic_cast<const ngeom::CircleCurve *>(g);
    const auto *e = dynamic_cast<const ngeom::EllipseCurve *>(g);
    if (!c && !e)
        return nullptr;
    const Frame &f = c ? c->f : e->f;
    if (std::abs(std::abs(f.z.z) - 1) > 1e-9) // not in the profile's plane
        return nullptr;
    Vec3 p = turn(f.x * (c ? c->r : e->a1)), q = turn(f.y * (c ? c->r : e->a2)); // conjugate semi-axes
    const double pp = p.dot(p), qq = q.dot(q), pq = p.dot(q);
    Frame to;
    to.o = turn(f.o) + o;
    to.z = {0, 0, p.cross(q).z < 0 ? -1.0 : 1.0};
    const bool round = std::abs(std::sqrt(pp / qq) - 1) <= ifc_transform::TOLERANCE &&
                       std::abs(pq) <= ifc_transform::TOLERANCE * std::sqrt(pp * qq);
    if (!round) { // the semi-axes that are square to each other: p cos t + q sin t is longest or shortest there
        const double t = 0.5 * std::atan2(2 * pq, pp - qq);
        const Vec3 a = p * std::cos(t) + q * std::sin(t), b = q * std::cos(t) - p * std::sin(t);
        p = a;
        q = b;
    }
    to.x = p.normalized();
    to.y = to.z.cross(to.x);
    if (round)
        return std::make_shared<ngeom::CircleCurve>(to, std::sqrt(std::abs(p.cross(q).z)));
    return std::make_shared<ngeom::EllipseCurve>(to, p.norm(), q.norm());
}
// `loop` with every point p at p.x * x + p.y * y + o, in the profile's plane. Lines, circles and ellipses stay curves;
// a loop with any other curve becomes a polygon.
inline std::shared_ptr<ngeom::LoopN> map_loop(const ngeom::LoopN &loop, const Vec3 &x, const Vec3 &y, const Vec3 &o) {
    auto at = [&](const Vec3 &p) { return Vec3{x.x * p.x + y.x * p.y + o.x, x.y * p.x + y.y * p.y + o.y, 0}; };
    auto out = std::make_shared<ngeom::LoopN>();
    for (const ngeom::OrientedEdgeN &e : loop.edges) {
        if (loop.is_poly)
            break;
        ngeom::OrientedEdgeN r;
        r.start = at(e.start);
        r.end = at(e.end);
        r.e_start = at(e.e_start);
        r.e_end = at(e.e_end);
        r.same_sense = e.same_sense;
        r.orientation = e.orientation;
        r.edge_id = e.edge_id;
        if (e.geometry && !dynamic_cast<const ngeom::LineCurve *>(e.geometry.get())) {
            r.geometry = map_conic(e.geometry.get(), x, y, o);
            if (!r.geometry) {
                out->edges.clear();
                break;
            }
        }
        out->edges.push_back(std::move(r));
    }
    if (out->edges.empty()) {
        out->is_poly = true;
        out->polygon = loop.discretize(0.0, ngeom::PI / 32);
        for (Vec3 &p : out->polygon)
            p = at(p);
    }
    return out;
}
inline void map_loops(ngeom::FaceSurfaceN &profile, const Vec3 &x, const Vec3 &y, const Vec3 &o = {}) {
    for (ngeom::FaceBoundN &b : profile.bounds)
        if (b.loop)
            b.loop = map_loop(*b.loop, x, y, o);
}
inline std::shared_ptr<ngeom::FaceSurfaceN> map_profile(const ngeom::FaceSurfaceN &profile, const Vec3 &x,
                                                        const Vec3 &y) {
    auto out = std::make_shared<ngeom::FaceSurfaceN>(profile);
    map_loops(*out, x, y);
    return out;
}

// The solid a profile bounds on its way round an axis, as a sweep. Its stations are at most `max_step` radians apart.
// Null without a profile, or with all of it on the axis.
inline std::shared_ptr<ngeom::SweepN> revolve_as_sweep(const ngeom::RevolveN &rv, double max_step = ngeom::PI / 32) {
    if (!rv.profile)
        return nullptr;
    const Vec3 k = rv.axis_dir.norm() > 1e-12 ? rv.axis_dir.normalized() : Vec3{0, 0, 1};
    auto off_axis = [&](const Vec3 &p) {
        const Vec3 d = p - rv.axis_origin;
        return d - k * k.dot(d);
    };
    // The path is that of the profile's outermost point: the profile's own origin may be on the axis.
    Vec3 lead;
    double reach = 0;
    for (const ngeom::FaceBoundN &b : rv.profile->bounds)
        if (b.loop)
            for (const Vec3 &p : b.loop->discretize(0.0, max_step))
                if (off_axis(p).norm() > reach) {
                    reach = off_axis(p).norm();
                    lead = p;
                }
    if (!(reach > 0))
        return nullptr;
    const double full = ngeom::TWO_PI;
    const double stated = brep_emit::revolve_angle(rv);
    const double angle = std::abs(stated) < full - 1e-6 ? stated : full;
    const int n = std::max(4, static_cast<int>(std::ceil(std::abs(angle) / max_step - 1e-9)));
    auto turned = [&](const Vec3 &v, double a) { // about an axis through 0
        return v * std::cos(a) + k.cross(v) * std::sin(a) + k * (k.dot(v) * (1 - std::cos(a)));
    };
    auto sw = std::make_shared<ngeom::SweepN>();
    sw->frame = rv.frame;
    sw->curves_as_polygons = ngeom::has_arcs(*rv.profile);
    auto profile = std::make_shared<ngeom::FaceSurfaceN>(*rv.profile);
    for (ngeom::FaceBoundN &b : profile->bounds)
        if (b.loop) { // a polygon: no writer takes a curved section round a bend
            auto loop = std::make_shared<ngeom::LoopN>();
            loop->is_poly = true;
            loop->polygon = b.loop->discretize(0.0, ngeom::PI / 32);
            for (Vec3 &p : loop->polygon)
                p = {p.x - lead.x, p.y - lead.y, 0};
            b.loop = std::move(loop);
        }
    sw->profile = std::move(profile);
    for (int j = 0; j <= n; ++j) {
        const double a = angle == full && j == n ? 0.0 : angle * j / n; // a full turn ends where it began, exactly
        sw->origin.push_back(rv.axis_origin + turned(lead - rv.axis_origin, a));
        sw->dir_x.push_back(turned({1, 0, 0}, a));
        sw->dir_y.push_back(turned({0, 1, 0}, a));
    }
    return sw;
}

// A solid that is no boolean, see transform.
inline bool transform_one(const ngeom::SolidItemN &it, const Mat4 &m, ngeom::SolidItemN &out) {
    const ifc_transform::Split s = ifc_transform::split(m);
    if (s.fit == ifc_transform::Fit::Degenerate)
        return false;
    // One equal scale, mirrored or not: k > 0, and `hand` is -1 for a mirror.
    const double k = std::sqrt(ifc_transform::column_dot(m, 0, 0));
    bool similar = s.holds_body();
    for (int c = 1; c < 3; ++c)
        similar &= std::abs(std::sqrt(ifc_transform::column_dot(m, c, c)) / k - 1) <= ifc_transform::TOLERANCE;
    const double hand = s.fit == ifc_transform::Fit::Scaled && s.rest[5] < 0 ? -1.0 : 1.0;
    // The image of a placement keeps x and y; under a mirror its z is the other way, so what is along it turns round.
    auto image = [&](const Frame &f) {
        Frame r;
        r.o = point(m, f.o);
        r.x = linear(m, f.x).normalized();
        r.z = r.x.cross(linear(m, f.y)).normalized();
        r.y = r.z.cross(r.x);
        return r;
    };
    auto along = [&](const Vec3 &v) { return Vec3{v.x, v.y, v.z * hand}; };

    out = {};
    if (it.extrusion && it.extrusion->profile) {
        const ngeom::ExtrusionN &e = *it.extrusion;
        const Frame &f = e.frame;
        const Vec3 d = e.direction * e.depth;
        const Vec3 x = linear(m, f.x), y = linear(m, f.y), step = linear(m, f.x * d.x + f.y * d.y + f.z * d.z);
        auto r = std::make_shared<ngeom::ExtrusionN>();
        r->frame = image(f);
        if (step.dot(r->frame.z) < 0) { // up the new z, as extrusions are stated
            r->frame.z = r->frame.z * -1.0;
            r->frame.y = r->frame.y * -1.0;
        }
        auto local = [&](const Vec3 &v) { return Vec3{v.dot(r->frame.x), v.dot(r->frame.y), v.dot(r->frame.z)}; };
        r->profile = map_profile(*e.profile, local(x), local(y));
        r->depth = step.norm();
        r->direction = local(step).normalized();
        out.extrusion = std::move(r);
        return true;
    }
    if (it.revolve && it.revolve->profile && similar) {
        auto r = std::make_shared<ngeom::RevolveN>(*it.revolve);
        r->frame = image(it.revolve->frame);
        r->profile = map_profile(*it.revolve->profile, {k, 0, 0}, {0, k, 0});
        r->axis_origin = along(it.revolve->axis_origin) * k;
        r->axis_dir = along(it.revolve->axis_dir) * hand; // a mirror turns the sense of a rotation
        out.revolve = std::move(r);
        return true;
    }
    if (it.revolve || it.sweep) {
        const std::shared_ptr<ngeom::SweepN> sw = it.sweep ? it.sweep : revolve_as_sweep(*it.revolve);
        if (!sw || !sw->profile)
            return false;
        auto r = std::make_shared<ngeom::SweepN>(*sw);
        r->curves_as_polygons = sw->curves_as_polygons || (!similar && sw->disk_radius > 0);
        r->disk_radius *= similar ? k : 0; // no disk any more
        r->disk_inner *= similar ? k : 0;
        const Frame &f = sw->frame;
        auto turn = [&](const Vec3 &v) { return f.x * v.x + f.y * v.y + f.z * v.z; };
        if (similar) { // the section keeps its shape
            r->frame = image(f);
            r->profile = map_profile(*sw->profile, {k, 0, 0}, {0, k, 0});
        } else {
            r->frame = Frame{};
        }
        for (size_t j = 0; j < sw->origin.size(); ++j) {
            r->origin[j] = similar ? along(sw->origin[j]) * k : point(m, f.o + turn(sw->origin[j]));
            r->dir_x[j] = similar ? along(sw->dir_x[j]) : linear(m, turn(sw->dir_x[j]));
            r->dir_y[j] = similar ? along(sw->dir_y[j]) : linear(m, turn(sw->dir_y[j]));
        }
        out.sweep = std::move(r);
        return true;
    }
    return false;
}

// `it` under `m`, in `out`; the solids of `it` stay as they are. False for a body made of faces and for a matrix that
// flattens.
inline bool transform(const ngeom::SolidItemN &it, const Mat4 &m, ngeom::SolidItemN &out) {
    if (!it.boolean)
        return transform_one(it, m, out);
    bool whole = true;
    out = ngeom::fold_boolean(
        *it.boolean,
        [&](const ngeom::SolidItemN &part) {
            ngeom::SolidItemN placed;
            whole = whole && transform_one(part, m, placed);
            return placed;
        },
        [](const ngeom::BooleanN &of, ngeom::SolidItemN a, ngeom::SolidItemN b) {
            ngeom::SolidItemN joined;
            joined.boolean = std::make_shared<ngeom::BooleanN>();
            joined.boolean->op = of.op;
            joined.boolean->a = std::move(a);
            joined.boolean->b = std::move(b);
            return joined;
        });
    if (!whole)
        out = {};
    return whole;
}

} // namespace adacpp::solid_transform
