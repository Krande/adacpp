// What a neutral solid record means to a file writer, in one place for all of them (ifc_emit.h, step_emit.h):
// the angle of a revolution, whether a sweep is a round bar or pipe, which kind of solid a boolean's operand
// is, and why a solid came out empty. No file syntax.
#pragma once

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <vector>

#include "../geom/neutral/ngeom_bspline.h"
#include "../geom/neutral/ngeom_curves.h"
#include "../geom/neutral/ngeom_topology.h"

namespace adacpp::brep_emit {

// The angle a revolution turns through: 0 in the record is a full turn, a negative one turns backwards.
inline double revolve_angle(const ngeom::RevolveN &rv) {
    return std::abs(rv.angle) > 1e-9 ? rv.angle : ngeom::TWO_PI;
}

struct Disk {
    double radius = 0;
    double inner = 0; // 0: no bore
};

namespace solid_form_detail {

using ngeom::Vec3;

inline double circle_tol(double r) {
    return 1e-6 * std::max(1.0, r);
}
// Whether `g` runs along the circle of radius `r` about the profile's origin. The curve itself decides, not
// the points an edge is sampled at: a polygon's corners are on a circle too. No curve is a straight edge.
inline bool on_circle(const ngeom::Curve *g, double r) {
    using namespace ngeom;
    const double tol = circle_tol(r);
    auto about_origin = [&](const Frame &f, double radius) {
        return f.o.norm() <= tol && std::abs(radius - r) <= tol && std::hypot(f.z.x, f.z.y) * r <= tol;
    };
    if (const auto *c = dynamic_cast<const CircleCurve *>(g))
        return about_origin(c->f, c->r);
    if (const auto *e = dynamic_cast<const EllipseCurve *>(g))
        return about_origin(e->f, e->a1) && about_origin(e->f, e->a2);
    if (const auto *t = dynamic_cast<const TrimmedCurve *>(g))
        return on_circle(t->basis.get(), r);
    if (const auto *c = dynamic_cast<const CompositeCurveN *>(g))
        return !c->segs.empty() && std::all_of(c->segs.begin(), c->segs.end(), [&](const CompositeCurveN::Seg &s) {
            return on_circle(s.parent.get(), r);
        });
    if (const auto *b = dynamic_cast<const BSplineCurve *>(g)) { // a circle's rational form, or one close to it
        if (b->degree < 2)
            return false;
        for (size_t i = 0; i + 1 < b->U.size(); ++i)
            for (int k = 1; k < 4 && b->U[i + 1] > b->U[i]; ++k)
                if (std::abs(b->point(b->U[i] + (b->U[i + 1] - b->U[i]) * k / 4.0).norm() - r) > tol)
                    return false;
        return true;
    }
    return false;
}
// The radius of the circle about the profile's origin that `loop` goes round, -1 if it is no such circle.
inline double circle_radius(const ngeom::LoopN *loop, double deflection, double angular) {
    if (!loop || loop->is_poly)
        return -1.0;
    const std::vector<Vec3> ring = loop->discretize(deflection, angular);
    if (ring.size() < 3)
        return -1.0;
    const double r = ring[0].norm();
    if (r <= 1e-9)
        return -1.0;
    for (size_t i = 0; i < ring.size(); ++i) { // all the way round: no gap over 45 degrees
        const Vec3 &a = ring[i], &b = ring[(i + 1) % ring.size()];
        if (std::abs(a.norm() - r) > circle_tol(r) ||
            a.dot(b) / (a.norm() * b.norm()) < std::cos(ngeom::PI / 4.0) - 1e-12)
            return -1.0;
    }
    for (const ngeom::OrientedEdgeN &e : loop->edges)
        if (!on_circle(e.geometry.get(), r))
            return -1.0;
    return r;
}

} // namespace solid_form_detail

// The disk or concentric annulus that `sw` sweeps, centred on its path; none for any other section. A record
// says so by its section's edges being arcs of that circle: a polygon is a polygon, however many sides it has.
// A disk read from a file has its radii beside its section (SweepN::disk_radius), which may be a polygon to mesh.
// `noted_radii`: whether those make it a disk. They do for IFC, which gets the swept disk back; not for STEP, whose
// SWEPT_DISK_SOLID OCCT opens as an empty shape: there it is written as the B-rep of a polygon, and only a section
// without them is a disk by its edges. Stations that stretch the section make it an ellipse, and no disk.
inline std::optional<Disk> swept_disk(const ngeom::SweepN &sw, double deflection, double angular, bool noted_radii) {
    if (sw.disk_radius > 0)
        return noted_radii && sw.disk_inner < sw.disk_radius ? std::optional<Disk>({sw.disk_radius, sw.disk_inner})
                                                             : std::nullopt;
    for (size_t i = 0; i < std::min(sw.dir_x.size(), sw.dir_y.size()); ++i) {
        const ngeom::Vec3 &x = sw.dir_x[i], &y = sw.dir_y[i];
        if (std::abs(x.norm() - 1) > 1e-4 || std::abs(y.norm() - 1) > 1e-4 || std::abs(x.dot(y)) > 1e-4)
            return std::nullopt;
    }
    if (!sw.profile || sw.profile->bounds.empty() || sw.profile->bounds.size() > 2)
        return std::nullopt;
    Disk d;
    d.radius = solid_form_detail::circle_radius(sw.profile->bounds[0].loop.get(), deflection, angular);
    if (d.radius <= 0)
        return std::nullopt;
    if (sw.profile->bounds.size() == 2) {
        d.inner = solid_form_detail::circle_radius(sw.profile->bounds[1].loop.get(), deflection, angular);
        if (d.inner <= 0 || d.inner >= d.radius)
            return std::nullopt;
    }
    return d;
}

// Writes a boolean's operand as the solid it is; 0, with a reason counted, for one that can't be written.
// Every kind here is a boolean operand by the schema in both formats: IfcBooleanOperand and boolean_operand
// (AP242) take a solid model, a CSG primitive or a boolean result as it is.
template <class Emitter> long emit_operand(Emitter &em, std::string &out, const ngeom::SolidItemN &it) {
    const long reasons = em.stats_.reasons;
    long id = 0;
    if (it.extrusion)
        id = em.emit_extrusion(out, *it.extrusion);
    else if (it.revolve)
        id = em.emit_revolve(out, *it.revolve);
    else if (it.sweep)
        id = em.emit_sweep(out, *it.sweep);
    else if (it.boolean)
        id = em.emit_boolean(out, *it.boolean);
    else if (it.sphere)
        id = em.emit_sphere_primitive(out, *it.sphere);
    else if (!it.faces.empty())
        id = em.emit_faces_brep(out, it.faces);
    if (!id && em.stats_.reasons == reasons)
        em.stats_.skip("boolean:operand-not-written");
    return id;
}

// Why nothing was written for `root`, where its emitter gave no reason of its own.
inline std::string skip_reason(const ngeom::NgeomRoot &root) {
    if (root.extrusion)
        return "extrusion:degenerate-profile";
    if (root.revolve)
        return "revolve:degenerate-profile";
    if (root.sweep)
        return "sweep:degenerate-profile";
    if (root.boolean)
        return "boolean:operand-not-written";
    if (!root.faces.empty())
        return "brep:no-faces-written";
    if (root.trimesh)
        return "trimesh:no-step-form";
    if (!root.polylines.empty())
        return "curves:not-a-solid";
    return root.unread.empty() ? "root:no-geometry" : root.unread;
}

} // namespace adacpp::brep_emit
