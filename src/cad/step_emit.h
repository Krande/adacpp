// Native AP242 STEP (ISO-10303-21) advanced-B-rep emitter — the STEP-syntax sibling of ifc_emit.h.
// Emits one solid's MANIFOLD_SOLID_BREP SPF lines from the C++ neutral form (ng::NgeomRoot) into a
// string buffer, ids from a running counter. Same B-rep traversal as the IFC emitter; STEP entity
// syntax + structural differences ported from adapy's ap242_stream.py: native CONICAL_SURFACE (IFC
// has none), the rational B-spline complex-instance (AIM) form, '' name prefixes, and
// SURFACE_OF_*_EXTRUSION/REVOLUTION taking a bare swept CURVE (not a profile def). Dep-free
// (stdlib + ng:: headers); reuses the dialect-neutral ifc_real / compact_knots from ifc_emit.h.
#pragma once

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include "../geom/neutral/ngeom_bspline.h"
#include "../geom/neutral/ngeom_curves.h"
#include "../geom/neutral/ngeom_surfaces.h"
#include "../geom/neutral/ngeom_topology.h"
#include "ifc_emit.h" // ifc_real, ifc_bool, compact_knots, EmitStats
#include "sweep_brep.h"
#include "vertex_key.h"

namespace adacpp::step_emit {

using namespace adacpp::ngeom;
using adacpp::ifc_emit::compact_knots;
using adacpp::ifc_emit::EmitStats;
using adacpp::ifc_emit::ifc_bool; // STEP .T./.F. is identical
using adacpp::ifc_emit::ifc_real; // STEP real format is identical

class StepBrepEmitter {
public:
    // `tf` = optional row-major 4x4 baked into every point/dir (instance world placement); null =
    // identity. STEP v1 bakes per-instance geometry (vs IFC's MAPPED_ITEM) — simplest lossless form.
    explicit StepBrepEmitter(long start_id, const double *tf = nullptr, double deflection = 2.0,
                             double angular_deg = 20.0)
        : nid_(start_id), tf_(tf), deflection_(deflection), angular_(angular_deg * PI / 180.0),
          placement_(placement_of(tf)) {}

    long current_id() const {
        return nid_;
    }
    const EmitStats &stats() const {
        return stats_;
    }
    // A solid came out empty: count `why`, unless its emitter already counted a reason.
    void solid_skipped(const std::string &why) {
        if (stats_.drop_reasons.empty())
            stats_.skip(why);
    }
    long emit_entity(std::string &out, const std::string &body) {
        return emit(out, body);
    }
    long alloc_id() {
        return ++nid_;
    }

    // Emit the root's faces as one CLOSED_SHELL -> MANIFOLD_SOLID_BREP; return the brep id (0 if no
    // emittable face). `name` is the SPF name of the brep.
    long emit_manifold_brep(std::string &out, const NgeomRoot &root, const std::string &name) {
        vcache_.clear();
        if (!placement_.similar)
            for (const auto &fc : root.faces)
                if (fc->surface && !surface_keeps_kind(fc->surface.get())) {
                    stats_.skip("brep:non-uniform-placement");
                    return 0;
                }
        std::vector<long> face_ids;
        face_ids.reserve(root.faces.size());
        for (const auto &fc : root.faces) {
            long fid = face(out, *fc);
            if (fid)
                face_ids.push_back(fid);
        }
        if (face_ids.empty())
            return 0;
        long shell = emit(out, "CLOSED_SHELL(''," + refs(face_ids) + ")");
        return emit(out, "MANIFOLD_SOLID_BREP('" + name + "',#" + std::to_string(shell) + ")");
    }

    // Emit an extruded-area solid -> EXTRUDED_AREA_SOLID id (0 on failure). The instance transform is
    // baked into the Position (world frame = tf_ o ex.frame); the 2D profile points + the local extrude
    // direction are emitted relative to Position, matching the ng:: extrusion tessellation. A mirror or a
    // scale, which no Position carries, goes into the definition; any other placement gives a B-rep.
    long emit_extrusion(std::string &out, const ExtrusionN &ex, const std::string &name = "") {
        if (!placement_.similar)
            return emit_extrusion_swept(out, ex, name);
        const long prof = area_profile(out, ex.profile.get());
        if (!prof)
            return 0;
        const long pos = position(out, ex.frame);
        long ed = dir_raw(out, local_dir(ex.direction)); // local to Position
        return emit(out, "EXTRUDED_AREA_SOLID('" + name + "',#" + std::to_string(prof) + ",#" + std::to_string(pos) +
                             ",#" + std::to_string(ed) + "," + ifc_real(ex.depth * placement_.scale) + ")");
    }

    // Emit a revolved-area solid -> REVOLVED_AREA_SOLID id (0 on failure). Instance transform baked into
    // Position, a mirror or a scale into the 2D profile + the revolution Axis, which are local to it. Under
    // any other placement the solid is no solid of revolution: skipped, with the reason counted.
    long emit_revolve(std::string &out, const RevolveN &rv, const std::string &name = "") {
        if (!placement_.similar) {
            stats_.skip("revolve:non-uniform-placement");
            return 0;
        }
        const long prof = area_profile(out, rv.profile.get());
        if (!prof)
            return 0;
        const long pos = position(out, rv.frame);
        // A mirror turns the sense of a rotation, which an axis pointing the other way turns back.
        const Vec3 axis = placement_.mirrored ? opposite(local_dir(rv.axis_dir)) : rv.axis_dir;
        long ax = emit(out, "AXIS1_PLACEMENT('',#" + std::to_string(pt_raw(out, local_pt(rv.axis_origin))) + ",#" +
                                std::to_string(dir_raw(out, axis)) + ")"); // local to Position
        return emit(out, "REVOLVED_AREA_SOLID('" + name + "',#" + std::to_string(prof) + ",#" + std::to_string(pos) +
                             ",#" + std::to_string(ax) + "," + ifc_real(rv.angle) + ")");
    }

    // A disk/annulus swept along a directrix -> SWEPT_DISK_SOLID (radius recovered from the circular
    // profile; directrix = origin[] baked to world via frame o tf). Matches the ng:: swept-disk.
    long emit_swept_disk(std::string &out, const SweepN &sw, const std::string &name = "") {
        if (sw.origin.size() < 2 || !sw.profile || sw.profile->bounds.empty() || !sw.profile->bounds[0].loop)
            return 0;
        if (!placement_.similar) // a disk no more: the caller's B-rep takes any placement
            return 0;
        const LoopN &lp = *sw.profile->bounds[0].loop;
        std::vector<Vec3> ring = lp.is_poly ? lp.polygon : lp.discretize(deflection_, angular_);
        if (ring.size() < 3)
            return 0;
        const Vec3 c{0, 0, 0}; // a swept disk is centred on its directrix
        // Only a disk / concentric annulus IS a swept disk. Any other section (a flat bar swept on a
        // bent path) returns 0 and the caller falls back to the exact BREP, instead of writing a round
        // bar of the section's corner radius.
        // On one circle AND sampled densely (no gap over 45 degrees): a centred rectangle's corners are
        // on a circle too. A polygon outline is never a disk.
        auto on_circle = [](const std::vector<Vec3> &pts, const Vec3 &ctr) {
            if (pts.size() < 3)
                return -1.0;
            double r0 = (pts[0] - ctr).norm();
            if (r0 <= 1e-12)
                return -1.0;
            for (size_t i = 0; i < pts.size(); ++i) {
                const Vec3 a = pts[i] - ctr, b = pts[(i + 1) % pts.size()] - ctr;
                if (std::abs(a.norm() - r0) > 1e-6 * std::max(1.0, r0))
                    return -1.0;
                if (a.dot(b) / (a.norm() * b.norm()) < std::cos(PI / 4.0) - 1e-12)
                    return -1.0;
            }
            return r0;
        };
        if (lp.is_poly)
            return 0;
        double radius = on_circle(ring, c);
        if (radius <= 1e-9)
            return 0;
        double inner = 0.0;
        if (sw.profile->bounds.size() > 1) {
            if (sw.profile->bounds.size() > 2 || !sw.profile->bounds[1].loop)
                return 0;
            const LoopN &ih = *sw.profile->bounds[1].loop;
            std::vector<Vec3> il = ih.is_poly ? ih.polygon : ih.discretize(deflection_, angular_);
            inner = on_circle(il, c);
            if (inner <= 1e-9 || inner >= radius)
                return 0;
        }
        std::vector<long> dids;
        dids.reserve(sw.origin.size());
        for (const Vec3 &o : sw.origin)
            dids.push_back(pt_raw(out, tp(sw.frame.to_world(o.x, o.y, o.z))));
        long directrix = emit(out, "POLYLINE(''," + refs(dids) + ")");
        std::string inner_s = inner > 1e-9 ? ifc_real(inner * placement_.scale) : "$";
        return emit(out, "SWEPT_DISK_SOLID('" + name + "',#" + std::to_string(directrix) + "," +
                             ifc_real(radius * placement_.scale) + "," + inner_s + ",$,$)");
    }
    // A profile swept along a path: a disk or annulus as SWEPT_DISK_SOLID, any other section as a
    // MANIFOLD_SOLID_BREP (sweep_brep.h) whose faces share their edges and vertices. 0, with the reason
    // counted, when the sweep bounds no solid. `brep_out` tells the two forms apart.
    long emit_sweep(std::string &out, const SweepN &sw, const std::string &name = "", bool *brep_out = nullptr) {
        if (long disk = emit_swept_disk(out, sw, name))
            return disk;
        std::vector<std::vector<Vec3>> loops;
        if (sw.profile)
            for (const FaceBoundN &b : sw.profile->bounds)
                if (b.loop)
                    loops.push_back(b.loop->discretize(deflection_, angular_));
        const brep_emit::SweepBrep s = brep_emit::sweep_brep(sw, tf_, std::move(loops));
        if (s.faces.empty()) {
            stats_.skip(s.reason ? s.reason : "sweep:no-faces");
            return 0;
        }
        stats_.sweeps_faceted += s.by_chords;
        if (brep_out)
            *brep_out = true;
        return emit_sweep_brep(out, s, name);
    }

    // A sphere -> CSG_SOLID over a SPHERE primitive (centre baked to world).
    long emit_sphere(std::string &out, const SphereN &sp, const std::string &name = "") {
        if (!placement_.similar) { // an ellipsoid
            stats_.skip("sphere:non-uniform-placement");
            return 0;
        }
        long ctr = pt_raw(out, tp(sp.frame.o));
        long sph = emit(out, "SPHERE(''," + ifc_real(sp.radius * placement_.scale) + ",#" + std::to_string(ctr) + ")");
        return emit(out, "CSG_SOLID('" + name + "',#" + std::to_string(sph) + ")");
    }

    // Emit a boolean-operand solid -> its STEP id (0 if unrepresentable). Recursive for nested booleans.
    long emit_solid_item(std::string &out, const SolidItemN &it) {
        if (it.extrusion)
            return emit_extrusion(out, *it.extrusion);
        if (it.revolve)
            return emit_revolve(out, *it.revolve);
        if (it.sweep)
            return emit_sweep(out, *it.sweep);
        if (it.boolean)
            return emit_boolean(out, *it.boolean);
        return 0; // brep-faces operands not emitted here (rare in CSG) -> caller drops to OCC
    }
    // ng::BooleanN -> BOOLEAN_RESULT('',op,#first,#second). Operands keep their analytic STEP form (the
    // CSG tree is preserved, not evaluated); a kernel-equipped consumer evaluates it.
    long emit_boolean(std::string &out, const BooleanN &bn) {
        long a = emit_solid_item(out, bn.a);
        long b = emit_solid_item(out, bn.b);
        if (!a || !b)
            return 0;
        const char *op = bn.op == 1 ? "UNION" : bn.op == 2 ? "INTERSECTION" : "DIFFERENCE";
        return emit(out, "BOOLEAN_RESULT('',." + std::string(op) + ".,#" + std::to_string(a) + ",#" +
                             std::to_string(b) + ")");
    }

    // True if the baked transform is a rotation and a move (orthonormal axes, right-handed), which is all an
    // AXIS2_PLACEMENT_3D carries. The same test as instance_tf_rigid (brep_file_convert.h).
    bool tf_rigid() const {
        return placement_.similar && !placement_.mirrored && placement_.scale == 1.0;
    }

    // Bake an extrusion to a MANIFOLD_SOLID_BREP of planar faces (two end caps + a side quad per profile
    // edge), in the solid's frame-local world; pt() then bakes the full instance affine. Handles hollow
    // profiles (the outer loop + inner void loops -> annular caps + side bands per loop). A placement that
    // mirrors the faces, or tilts them away from their normals, goes through emit_extrusion_swept instead.
    // Returns the brep id (0 on failure).
    long emit_extrusion_baked(std::string &out, const ExtrusionN &ex, const std::string &name) {
        const std::vector<std::vector<Vec3>> rings = profile_rings(ex.profile.get());
        if (rings.empty())
            return 0;
        const Frame &F = ex.frame;
        Vec3 d = ex.direction * ex.depth;
        if (placement_.mirrored || !normals_follow(F, d, rings))
            return emit_extrusion_swept(out, ex, name);
        std::vector<std::vector<Vec3>> bot_rings, top_rings; // [0] outer, rest voids
        for (const std::vector<Vec3> &ring : rings) {
            std::vector<Vec3> bot, top;
            for (const Vec3 &p : ring) {
                bot.push_back(F.to_world(p.x, p.y, 0));
                top.push_back(F.to_world(p.x + d.x, p.y + d.y, d.z));
            }
            bot_rings.push_back(std::move(bot));
            top_rings.push_back(std::move(top));
        }
        vcache_.clear();
        std::vector<long> fids;
        std::vector<std::vector<Vec3>> botr; // bottom cap: reverse the outer for outward normal
        for (size_t r = 0; r < bot_rings.size(); ++r)
            botr.push_back(std::vector<Vec3>(bot_rings[r].rbegin(), bot_rings[r].rend()));
        if (long f = emit_plane_face_multi(out, botr))
            fids.push_back(f);
        if (long f = emit_plane_face_multi(out, top_rings))
            fids.push_back(f);
        for (size_t r = 0; r < bot_rings.size(); ++r) { // side band per loop (outer + each void)
            const auto &bot = bot_rings[r];
            const auto &top = top_rings[r];
            size_t n = bot.size();
            for (size_t i = 0; i < n; ++i) {
                std::vector<Vec3> quad = {bot[i], bot[(i + 1) % n], top[(i + 1) % n], top[i]};
                if (long f = emit_plane_face(out, quad))
                    fids.push_back(f);
            }
        }
        if (fids.size() < 4)
            return 0;
        long shell = emit(out, "CLOSED_SHELL(''," + refs(fids) + ")");
        return emit(out, "MANIFOLD_SOLID_BREP('" + name + "',#" + std::to_string(shell) + ")");
    }

private:
    // What the instance transform does to a definition written in a placement of its own. The placement
    // records of the format hold a right-handed rotation and a move, nothing more.
    struct Placement {
        bool similar = true;   // square axes of one length: angles and proportions stay
        bool mirrored = false; // left-handed axes
        double scale = 1.0;    // the axes' length if similar, exactly 1 within the tolerance
    };

    long nid_;
    const double *tf_;
    double deflection_, angular_;
    Placement placement_;
    EmitStats stats_;
    brep_emit::VertexIds vcache_;

    long emit(std::string &out, const std::string &body) {
        ++nid_;
        out += "#";
        out += std::to_string(nid_);
        out += "=";
        out += body;
        out += ";\n";
        return nid_;
    }
    Vec3 tp(const Vec3 &p) const {
        if (!tf_)
            return p;
        const double *m = tf_;
        return Vec3{m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3], m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7],
                    m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11]};
    }
    Vec3 linear(const Vec3 &v) const { // the instance transform without its move
        if (!tf_)
            return v;
        const double *m = tf_;
        return Vec3{m[0] * v.x + m[1] * v.y + m[2] * v.z, m[4] * v.x + m[5] * v.y + m[6] * v.z,
                    m[8] * v.x + m[9] * v.y + m[10] * v.z};
    }
    Vec3 td(const Vec3 &v) const {
        if (!tf_)
            return v;
        const Vec3 r = linear(v);
        double n = r.norm();
        return n ? Vec3{r.x / n, r.y / n, r.z / n} : v;
    }
    static Placement placement_of(const double *m) {
        Placement p;
        if (!m)
            return p;
        const Vec3 x{m[0], m[4], m[8]}, y{m[1], m[5], m[9]}, z{m[2], m[6], m[10]};
        const double lx = x.norm(), ly = y.norm(), lz = z.norm(), tol = 1e-4;
        p.mirrored = x.cross(y).dot(z) < 0.0;
        const bool square = std::abs(x.dot(y)) <= tol * lx * ly && std::abs(y.dot(z)) <= tol * ly * lz &&
                            std::abs(x.dot(z)) <= tol * lx * lz;
        if (std::abs(lx - 1) < tol && std::abs(ly - 1) < tol && std::abs(lz - 1) < tol) {
            p.similar = square;
            return p;
        }
        p.scale = (lx + ly + lz) / 3.0;
        p.similar = square && p.scale > 0.0 && std::abs(lx - p.scale) < tol * p.scale &&
                    std::abs(ly - p.scale) < tol * p.scale && std::abs(lz - p.scale) < tol * p.scale;
        return p;
    }

    // -- definitions in a placement of their own ----------------------------------------------------------
    // The AXIS2_PLACEMENT_3D takes the images of the frame's origin, z and x; its y is z cross x, opposite
    // to the image of the frame's y under a mirror. So the definition's own y turns round instead.
    static Vec3 opposite(const Vec3 &v) { // without a minus on a zero
        return {0.0 - v.x, 0.0 - v.y, 0.0 - v.z};
    }
    Vec3 local_dir(const Vec3 &v) const {
        return placement_.mirrored ? Vec3{v.x, 0.0 - v.y, v.z} : v;
    }
    Vec3 local_pt(const Vec3 &p) const {
        return local_dir(p) * placement_.scale;
    }
    long position(std::string &out, const Frame &f) {
        const Vec3 wo = tp(f.o), wz = td(f.z), wx = td(f.x);
        return emit(out, "AXIS2_PLACEMENT_3D('',#" + std::to_string(pt_raw(out, wo)) + ",#" +
                             std::to_string(dir_raw(out, wz)) + ",#" + std::to_string(dir_raw(out, wx)) + ")");
    }
    // A profile's outlines as polygons, the outer one first. Empty if the outer one has no area to bound, or
    // if a void has no polygon: the solid would come out without that hole, so that is a reason to skip it.
    std::vector<std::vector<Vec3>> profile_rings(const FaceSurfaceN *profile) {
        std::vector<std::vector<Vec3>> rings;
        for (size_t i = 0; profile && i < profile->bounds.size(); ++i) {
            const LoopN *lp = profile->bounds[i].loop.get();
            std::vector<Vec3> ring;
            if (lp)
                ring = lp->is_poly ? lp->polygon : lp->discretize(deflection_, angular_);
            if (ring.size() > 1 && (ring.front() - ring.back()).norm() < 1e-12)
                ring.pop_back();
            if (ring.size() < 3) {
                if (i > 0)
                    stats_.skip("profile:void-not-written");
                return {};
            }
            rings.push_back(std::move(ring));
        }
        return rings;
    }
    // ARBITRARY_CLOSED_PROFILE_DEF, or ARBITRARY_PROFILE_DEF_WITH_VOIDS for a hollow profile; 0 if there is none.
    long area_profile(std::string &out, const FaceSurfaceN *profile) {
        std::vector<std::vector<Vec3>> rings = profile_rings(profile);
        std::vector<long> curves;
        for (std::vector<Vec3> &ring : rings) {
            if (placement_.mirrored) // keep the outline's sense
                std::reverse(ring.begin(), ring.end());
            std::vector<long> pids;
            pids.reserve(ring.size() + 1);
            for (const Vec3 &p : ring) {
                const Vec3 q = local_pt(p);
                pids.push_back(pt2d_raw(out, q.x, q.y));
            }
            pids.push_back(pids.front()); // close the profile polyline
            curves.push_back(emit(out, "POLYLINE(''," + refs(pids) + ")"));
        }
        if (curves.empty())
            return 0;
        const std::string outer = "(.AREA.,'',#" + std::to_string(curves[0]);
        if (curves.size() == 1)
            return emit(out, "ARBITRARY_CLOSED_PROFILE_DEF" + outer + ")");
        curves.erase(curves.begin());
        return emit(out, "ARBITRARY_PROFILE_DEF_WITH_VOIDS" + outer + "," + refs(curves) + ")");
    }
    // An extrusion under any placement, as the B-rep of a sweep along its one straight step: the faces come
    // from the placed points, and face outwards whatever the placement's hand (sweep_brep.h).
    long emit_extrusion_swept(std::string &out, const ExtrusionN &ex, const std::string &name) {
        std::vector<std::vector<Vec3>> rings = profile_rings(ex.profile.get());
        if (rings.empty())
            return 0;
        SweepN sw;
        sw.frame = ex.frame;
        sw.origin = {Vec3{0, 0, 0}, ex.direction * ex.depth};
        sw.dir_x.assign(2, Vec3{1, 0, 0});
        sw.dir_y.assign(2, Vec3{0, 1, 0});
        const brep_emit::SweepBrep s = brep_emit::sweep_brep(sw, tf_, std::move(rings));
        if (s.faces.empty()) {
            const std::string why = s.reason ? s.reason : "sweep:no-faces";
            stats_.skip("extrusion" + why.substr(why.find(':')));
            return 0;
        }
        return emit_sweep_brep(out, s, name);
    }
    // Whether the normals of an extrusion's faces, sent through the placement as directions, are still square
    // to the faces: always for a similar placement, else it depends on how the solid lies in it.
    bool normals_follow(const Frame &f, const Vec3 &d, const std::vector<std::vector<Vec3>> &rings) const {
        if (placement_.similar)
            return true;
        auto follows = [&](const Vec3 &n, const Vec3 &a, const Vec3 &b) {
            return std::abs(td(n).dot(td(a))) < 1e-6 && std::abs(td(n).dot(td(b))) < 1e-6;
        };
        if (!follows(f.z, f.x, f.y))
            return false;
        const Vec3 along = f.x * d.x + f.y * d.y + f.z * d.z;
        for (const std::vector<Vec3> &ring : rings)
            for (size_t i = 0; i < ring.size(); ++i) {
                const Vec3 e = ring[(i + 1) % ring.size()] - ring[i], side = f.x * e.x + f.y * e.y;
                const Vec3 n = side.cross(along);
                if (n.norm() > 0.0 && !follows(n, side, along))
                    return false;
            }
        return true;
    }

    // -- analytic surfaces and curves under the placement -------------------------------------------------
    // The factor on lengths across a frame's z, if the placement keeps circles about z round and z square
    // to them; else 0.
    double radial_scale(const Frame &f) const {
        if (placement_.similar)
            return placement_.scale;
        const Vec3 x = linear(f.x), y = linear(f.y), z = linear(f.z);
        const double lx = x.norm(), ly = y.norm(), lz = z.norm(), tol = 1e-4;
        const bool round = std::abs(lx - ly) <= tol * lx && std::abs(x.dot(y)) <= tol * lx * ly &&
                           std::abs(x.dot(z)) <= tol * lx * lz && std::abs(y.dot(z)) <= tol * ly * lz;
        return round ? 0.5 * (lx + ly) : 0.0;
    }
    // Whether surface() can write `s` under a placement that isn't similar.
    bool surface_keeps_kind(const Surface *s) const {
        const Vec3 x = linear({1, 0, 0}), y = linear({0, 1, 0}), z = linear({0, 0, 1});
        if (std::abs(x.cross(y).dot(z)) <= 1e-9 * x.norm() * y.norm() * z.norm())
            return false; // flattened: no solid is left
        if (const auto *cy = dynamic_cast<const CylinderSurface *>(s))
            return radial_scale(cy->f) > 0.0;
        if (const auto *co = dynamic_cast<const ConeSurface *>(s))
            return radial_scale(co->f) > 0.0;
        if (const auto *rv = dynamic_cast<const RevolutionSurface *>(s))
            return radial_scale(Frame::from_axis_ref(rv->axis_loc, rv->axis_dir, {1, 0, 0})) > 0.0;
        return !dynamic_cast<const SphereSurface *>(s) && !dynamic_cast<const TorusSurface *>(s);
    }
    // Whether a mirror turns the surface's own normal to the other side of the material. The quadrics' and a
    // surface of revolution's normals are mirrored with them; one that is the cross product of the two
    // parameter directions is not.
    static bool mirror_turns_normal(const Surface *s) {
        return dynamic_cast<const BSplineSurface *>(s) || dynamic_cast<const LinearExtrusionSurface *>(s);
    }
    // A plane's placement: its normal stays square to it.
    long plane_axis2(std::string &out, const Frame &f) {
        if (placement_.similar)
            return axis2(out, f);
        const Vec3 n = linear(f.x).cross(linear(f.y)).normalized();
        const long loc = pt(out, f.o), ax = dir_raw(out, placement_.mirrored ? opposite(n) : n), rf = dir(out, f.x);
        return emit(out, "AXIS2_PLACEMENT_3D('',#" + std::to_string(loc) + ",#" + std::to_string(ax) + ",#" +
                             std::to_string(rf) + ")");
    }
    // A circle or an ellipse, run through in the same sense. Under a mirror that takes the opposite axis;
    // under a placement that isn't similar the two semi-axes become conjugate, and the image's own are found.
    long conic(std::string &out, const Frame &f, double rx, double ry, bool circle) {
        if (placement_.similar) {
            Frame g = f;
            if (placement_.mirrored)
                g.z = opposite(f.z);
            const std::string at = "('',#" + std::to_string(axis2(out, g)) + "," + ifc_real(rx * placement_.scale);
            return emit(out,
                        circle ? "CIRCLE" + at + ")" : "ELLIPSE" + at + "," + ifc_real(ry * placement_.scale) + ")");
        }
        const Vec3 p = linear(f.x) * rx, q = linear(f.y) * ry;
        const double t = 0.5 * std::atan2(2.0 * p.dot(q), p.dot(p) - q.dot(q));
        const Vec3 a = p * std::cos(t) + q * std::sin(t), b = q * std::cos(t) - p * std::sin(t);
        const long loc = pt(out, f.o), ax = dir_raw(out, a.cross(b).normalized()), rf = dir_raw(out, a.normalized());
        const long at = emit(out, "AXIS2_PLACEMENT_3D('',#" + std::to_string(loc) + ",#" + std::to_string(ax) + ",#" +
                                      std::to_string(rf) + ")");
        return emit(out,
                    "ELLIPSE('',#" + std::to_string(at) + "," + ifc_real(a.norm()) + "," + ifc_real(b.norm()) + ")");
    }
    // The placement is already in the points of `s`, so nothing here goes through tf_.
    long emit_sweep_brep(std::string &out, const brep_emit::SweepBrep &s, const std::string &name) {
        using brep_emit::SweepBrep;
        auto ref = [](long id) { return "#" + std::to_string(id); };
        auto axis2_raw = [&](const Frame &f) {
            const long o = pt_raw(out, f.o), z = dir_raw(out, f.z), x = dir_raw(out, f.x);
            return emit(out, "AXIS2_PLACEMENT_3D(''," + ref(o) + "," + ref(z) + "," + ref(x) + ")");
        };
        std::vector<long> points, vertices, edges, faces;
        for (const Vec3 &p : s.vertices) {
            points.push_back(pt_raw(out, p));
            vertices.push_back(emit(out, "VERTEX_POINT(''," + ref(points.back()) + ")"));
        }
        // One list of control points for each spline: its edge and the faces on both sides refer to it.
        std::vector<std::string> nets;
        for (const SweepBrep::Row &r : s.rows) {
            std::vector<long> ids{points[r.v0]};
            for (size_t i = 1; i + 1 < r.ctrl.size(); ++i)
                ids.push_back(pt_raw(out, r.ctrl[i]));
            ids.push_back(points[r.v1]);
            nets.push_back(refs(ids));
        }
        std::vector<std::pair<std::string, std::string>> knots; // multiplicities, values
        for (const SweepBrep::Basis &b : s.bases) {
            std::vector<double> values;
            std::vector<int> mults;
            compact_knots(b.knots, values, mults);
            knots.emplace_back(ilist(mults), rlist(values));
        }
        for (const SweepBrep::Edge &e : s.edges) {
            long curve = 0;
            if (e.kind == SweepBrep::EdgeKind::Circle) {
                curve = emit(out, "CIRCLE(''," + ref(axis2_raw(e.f)) + "," + ifc_real(e.r) + ")");
            } else if (e.kind == SweepBrep::EdgeKind::Spline) {
                const int basis = s.rows[e.row].basis;
                curve = emit(out, "B_SPLINE_CURVE_WITH_KNOTS(''," + std::to_string(s.bases[basis].degree) + "," +
                                      nets[e.row] + ",.UNSPECIFIED.,.F.,.F.," + knots[basis].first + "," +
                                      knots[basis].second + ",.UNSPECIFIED.)");
            } else {
                const long d = dir_raw(out, (s.vertices[e.v1] - s.vertices[e.v0]).normalized());
                const long v = emit(out, "VECTOR(''," + ref(d) + ",1.)");
                curve = emit(out, "LINE(''," + ref(points[e.v0]) + "," + ref(v) + ")");
            }
            edges.push_back(emit(out, "EDGE_CURVE(''," + ref(vertices[e.v0]) + "," + ref(vertices[e.v1]) + "," +
                                          ref(curve) + ",.T.)"));
            ++stats_.edges_analytic;
        }
        for (const SweepBrep::Face &f : s.faces) {
            ++stats_.faces_in;
            long surface = 0;
            if (f.kind == SweepBrep::FaceKind::Ruled) {
                const SweepBrep::Row &a = s.rows[f.row_a];
                surface =
                    emit(out, "B_SPLINE_SURFACE_WITH_KNOTS('',1," + std::to_string(s.bases[a.basis].degree) + ",(" +
                                  nets[f.row_a] + "," + nets[f.row_b] + "),.UNSPECIFIED.,.F.,.F.,.F.,(2,2)," +
                                  knots[a.basis].first + ",(0.,1.)," + knots[a.basis].second + ",.UNSPECIFIED.)");
            } else {
                const std::string at = "(''," + ref(axis2_raw(f.f));
                if (f.kind == SweepBrep::FaceKind::Plane)
                    surface = emit(out, "PLANE" + at + ")");
                else if (f.kind == SweepBrep::FaceKind::Cylinder)
                    surface = emit(out, "CYLINDRICAL_SURFACE" + at + "," + ifc_real(f.r) + ")");
                else
                    surface =
                        emit(out, "CONICAL_SURFACE" + at + "," + ifc_real(f.r) + "," + ifc_real(f.semi_angle) + ")");
            }
            std::vector<long> bounds;
            for (const auto &loop : f.loops) {
                std::vector<long> oriented;
                oriented.reserve(loop.size());
                for (const auto &[edge, forward] : loop)
                    oriented.push_back(
                        emit(out, "ORIENTED_EDGE('',*,*," + ref(edges[edge]) + "," + ifc_bool(forward) + ")"));
                const long id = emit(out, "EDGE_LOOP(''," + refs(oriented) + ")");
                bounds.push_back(
                    emit(out, (bounds.empty() ? "FACE_OUTER_BOUND(''," : "FACE_BOUND('',") + ref(id) + ",.T.)"));
            }
            faces.push_back(emit(out, "ADVANCED_FACE(''," + refs(bounds) + "," + ref(surface) + "," +
                                          ifc_bool(f.same_sense) + ")"));
            ++stats_.faces_out;
        }
        const long shell = emit(out, "CLOSED_SHELL(''," + refs(faces) + ")");
        return emit(out, "MANIFOLD_SOLID_BREP('" + name + "'," + ref(shell) + ")");
    }
    static std::string p3(const Vec3 &p) {
        return "(" + ifc_real(p.x) + "," + ifc_real(p.y) + "," + ifc_real(p.z) + ")";
    }
    long pt(std::string &out, const Vec3 &p) {
        return emit(out, "CARTESIAN_POINT(''," + p3(tp(p)) + ")");
    }
    long dir(std::string &out, const Vec3 &v) {
        return emit(out, "DIRECTION(''," + p3(td(v)) + ")");
    }
    long pt_raw(std::string &out, const Vec3 &p) { // already-world point, no tf_
        return emit(out, "CARTESIAN_POINT(''," + p3(p) + ")");
    }
    long dir_raw(std::string &out, const Vec3 &v) {
        return emit(out, "DIRECTION(''," + p3(v) + ")");
    }
    long pt2d_raw(std::string &out, double x, double y) { // 2D profile point
        return emit(out, "CARTESIAN_POINT('',(" + ifc_real(x) + "," + ifc_real(y) + "))");
    }
    // ADVANCED_FACE(PLANE, POLY_LOOP) for a planar polygon (points baked via pt()); frame from the
    // polygon's normal. Used by emit_extrusion_baked.
    long emit_plane_face(std::string &out, const std::vector<Vec3> &poly) {
        if (poly.size() < 3)
            return 0;
        Vec3 e1 = poly[1] - poly[0], nrm{0, 0, 1};
        for (size_t i = 2; i < poly.size(); ++i) {
            Vec3 c = e1.cross(poly[i] - poly[0]);
            if (c.norm() > 1e-9) {
                nrm = c;
                break;
            }
        }
        double nn = nrm.norm();
        if (nn)
            nrm = {nrm.x / nn, nrm.y / nn, nrm.z / nn};
        double e1n = e1.norm();
        Vec3 xa = e1n ? Vec3{e1.x / e1n, e1.y / e1n, e1.z / e1n} : Vec3{1, 0, 0};
        Frame f;
        f.o = poly[0];
        f.z = nrm;
        f.x = xa;
        f.y = nrm.cross(xa);
        long plane = emit(out, "PLANE('',#" + std::to_string(axis2(out, f)) + ")");
        std::vector<long> pids;
        pids.reserve(poly.size());
        for (const Vec3 &p : poly)
            pids.push_back(pt(out, p));
        long loop = emit(out, "POLY_LOOP(''," + refs(pids) + ")");
        long bound = emit(out, "FACE_OUTER_BOUND('',#" + std::to_string(loop) + ",.T.)");
        return emit(out, "ADVANCED_FACE('',(#" + std::to_string(bound) + "),#" + std::to_string(plane) + ",.T.)");
    }
    // Planar ADVANCED_FACE with rings[0] = outer bound + rings[1..] = void bounds (annular cap). Plane
    // frame from the outer ring.
    long emit_plane_face_multi(std::string &out, const std::vector<std::vector<Vec3>> &rings) {
        if (rings.empty() || rings[0].size() < 3)
            return 0;
        if (rings.size() == 1)
            return emit_plane_face(out, rings[0]);
        const auto &outer = rings[0];
        Vec3 e1 = outer[1] - outer[0], nrm{0, 0, 1};
        for (size_t i = 2; i < outer.size(); ++i) {
            Vec3 c = e1.cross(outer[i] - outer[0]);
            if (c.norm() > 1e-9) {
                nrm = c;
                break;
            }
        }
        double nn = nrm.norm();
        if (nn)
            nrm = {nrm.x / nn, nrm.y / nn, nrm.z / nn};
        double e1n = e1.norm();
        Frame f;
        f.o = outer[0];
        f.z = nrm;
        f.x = e1n ? Vec3{e1.x / e1n, e1.y / e1n, e1.z / e1n} : Vec3{1, 0, 0};
        f.y = nrm.cross(f.x);
        long plane = emit(out, "PLANE('',#" + std::to_string(axis2(out, f)) + ")");
        std::vector<long> bounds;
        for (size_t r = 0; r < rings.size(); ++r) {
            if (rings[r].size() < 3)
                continue;
            std::vector<long> pids;
            for (const Vec3 &p : rings[r])
                pids.push_back(pt(out, p));
            long loop = emit(out, "POLY_LOOP(''," + refs(pids) + ")");
            const char *kw = (r == 0) ? "FACE_OUTER_BOUND" : "FACE_BOUND";
            bounds.push_back(emit(out, std::string(kw) + "('',#" + std::to_string(loop) + ",.T.)"));
        }
        return emit(out, "ADVANCED_FACE(''," + refs(bounds) + ",#" + std::to_string(plane) + ",.T.)");
    }
    long vertex(std::string &out, const Vec3 &p) {
        const brep_emit::VertexKey key(tp(p));
        auto it = vcache_.find(key);
        if (it != vcache_.end())
            return it->second;
        long vid = emit(out, "VERTEX_POINT('',#" + std::to_string(pt(out, p)) + ")");
        vcache_.emplace(key, vid);
        return vid;
    }
    long axis2(std::string &out, const Frame &f) {
        long loc = pt(out, f.o), ax = dir(out, f.z), rf = dir(out, f.x);
        return emit(out, "AXIS2_PLACEMENT_3D('',#" + std::to_string(loc) + ",#" + std::to_string(ax) + ",#" +
                             std::to_string(rf) + ")");
    }
    long axis1(std::string &out, const Vec3 &loc, const Vec3 &axis) {
        return emit(out, "AXIS1_PLACEMENT('',#" + std::to_string(pt(out, loc)) + ",#" + std::to_string(dir(out, axis)) +
                             ")");
    }
    static std::string refs(const std::vector<long> &ids) {
        std::string s = "(";
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i)
                s += ",";
            s += "#" + std::to_string(ids[i]);
        }
        return s + ")";
    }
    static std::string ilist(const std::vector<int> &v) {
        std::string s = "(";
        for (size_t i = 0; i < v.size(); ++i) {
            if (i)
                s += ",";
            s += std::to_string(v[i]);
        }
        return s + ")";
    }
    static std::string rlist(const std::vector<double> &v) {
        std::string s = "(";
        for (size_t i = 0; i < v.size(); ++i) {
            if (i)
                s += ",";
            s += ifc_real(v[i]);
        }
        return s + ")";
    }

    // -- curves --------------------------------------------------------------
    long bspline_curve(std::string &out, const BSplineCurve &c) {
        std::vector<long> cps;
        cps.reserve(c.ctrl.size());
        for (const auto &p : c.ctrl)
            cps.push_back(pt(out, p));
        std::vector<double> knots;
        std::vector<int> mults;
        compact_knots(c.U, knots, mults);
        std::string cpr = refs(cps);
        if (!c.weights.empty()) {
            // AIM rational complex-instance form (sub-records carry no '' name).
            std::string body = "BOUNDED_CURVE()B_SPLINE_CURVE(" + std::to_string(c.degree) + "," + cpr +
                               ",.UNSPECIFIED.," + ifc_bool(c.closed) + ",.F.)B_SPLINE_CURVE_WITH_KNOTS(" +
                               ilist(mults) + "," + rlist(knots) +
                               ",.UNSPECIFIED.)CURVE()GEOMETRIC_REPRESENTATION_ITEM()RATIONAL_B_SPLINE_CURVE(" +
                               rlist(c.weights) + ")REPRESENTATION_ITEM('')";
            ++nid_;
            out += "#" + std::to_string(nid_) + "=(" + body + ");\n";
            return nid_;
        }
        return emit(out, "B_SPLINE_CURVE_WITH_KNOTS(''," + std::to_string(c.degree) + "," + cpr + ",.UNSPECIFIED.," +
                             ifc_bool(c.closed) + ",.F.," + ilist(mults) + "," + rlist(knots) + ",.UNSPECIFIED.)");
    }
    long curve(std::string &out, const Curve *g) {
        if (const auto *l = dynamic_cast<const LineCurve *>(g)) {
            long v = emit(out, "VECTOR('',#" + std::to_string(dir(out, l->dir)) + ",1.)");
            return emit(out, "LINE('',#" + std::to_string(pt(out, l->pnt)) + ",#" + std::to_string(v) + ")");
        }
        if (const auto *c = dynamic_cast<const CircleCurve *>(g))
            return conic(out, c->f, c->r, c->r, true);
        if (const auto *e = dynamic_cast<const EllipseCurve *>(g))
            return conic(out, e->f, e->a1, e->a2, false);
        if (const auto *b = dynamic_cast<const BSplineCurve *>(g))
            return bspline_curve(out, *b);
        if (const auto *p = dynamic_cast<const PolylineCurve *>(g))
            return polyline(out, p->pts);
        return 0;
    }
    long polyline(std::string &out, const std::vector<Vec3> &pts) {
        std::vector<long> ids;
        ids.reserve(pts.size());
        for (const auto &p : pts)
            ids.push_back(pt(out, p));
        return emit(out, "POLYLINE(''," + refs(ids) + ")");
    }
    static bool analytic_curve(const Curve *g) {
        return !g || dynamic_cast<const LineCurve *>(g) || dynamic_cast<const CircleCurve *>(g) ||
               dynamic_cast<const EllipseCurve *>(g) || dynamic_cast<const BSplineCurve *>(g) ||
               dynamic_cast<const PolylineCurve *>(g);
    }
    long curve_or_polyline(std::string &out, const Curve *g) {
        if (analytic_curve(g)) {
            long c = g ? curve(out, g) : 0;
            if (c)
                return c;
        }
        if (!g)
            return 0;
        double lo, hi, period;
        bool periodic;
        g->range(lo, hi, periodic, period);
        int n = std::max(2, g->discretize_spans(lo, hi));
        std::vector<Vec3> pts;
        pts.reserve(n + 1);
        for (int i = 0; i <= n; ++i)
            pts.push_back(g->point(lo + (hi - lo) * i / n));
        return polyline(out, pts);
    }
    long oriented_edge(std::string &out, const OrientedEdgeN &oe) {
        const Curve *g = oe.geometry.get();
        long ec;
        if (analytic_curve(g)) {
            long crv = g ? curve(out, g) : 0;
            if (!crv) {
                Vec3 d = oe.e_end - oe.e_start;
                double n = d.norm();
                Vec3 u = n ? Vec3{d.x / n, d.y / n, d.z / n} : Vec3{0, 0, 1};
                long v = emit(out, "VECTOR('',#" + std::to_string(dir(out, u)) + ",1.)");
                crv = emit(out, "LINE('',#" + std::to_string(pt(out, oe.e_start)) + ",#" + std::to_string(v) + ")");
            }
            long v0 = vertex(out, oe.e_start), v1 = vertex(out, oe.e_end);
            ec = emit(out, "EDGE_CURVE('',#" + std::to_string(v0) + ",#" + std::to_string(v1) + ",#" +
                               std::to_string(crv) + "," + ifc_bool(oe.same_sense) + ")");
            ++stats_.edges_analytic;
            return emit(out, "ORIENTED_EDGE('',*,*,#" + std::to_string(ec) + "," + ifc_bool(oe.orientation) + ")");
        }
        std::vector<Vec3> pts = oe.discretize(deflection_, angular_);
        if (pts.size() < 2) {
            pts = {oe.start, oe.end};
            ++stats_.edges_degenerate;
        } else {
            ++stats_.edges_polyline_approx;
        }
        long poly = polyline(out, pts);
        long v0 = vertex(out, oe.start), v1 = vertex(out, oe.end);
        ec = emit(out, "EDGE_CURVE('',#" + std::to_string(v0) + ",#" + std::to_string(v1) + ",#" +
                           std::to_string(poly) + ",.T.)");
        return emit(out, "ORIENTED_EDGE('',*,*,#" + std::to_string(ec) + ",.T.)");
    }
    long loop(std::string &out, const LoopN &lp) {
        if (lp.is_poly) {
            std::vector<long> pts;
            pts.reserve(lp.polygon.size());
            for (const auto &p : lp.polygon)
                pts.push_back(pt(out, p));
            if (pts.empty())
                return 0;
            return emit(out, "POLY_LOOP(''," + refs(pts) + ")");
        }
        std::vector<long> oe;
        oe.reserve(lp.edges.size());
        for (const auto &e : lp.edges)
            oe.push_back(oriented_edge(out, e));
        if (oe.empty())
            return 0;
        return emit(out, "EDGE_LOOP(''," + refs(oe) + ")");
    }

    // -- surfaces ------------------------------------------------------------
    long bspline_surface(std::string &out, const BSplineSurface &s) {
        std::string grid = "(";
        for (int iu = 0; iu < s.nu; ++iu) {
            if (iu)
                grid += ",";
            std::vector<long> row;
            row.reserve(s.nv);
            for (int iv = 0; iv < s.nv; ++iv)
                row.push_back(pt(out, s.ctrl[iu * s.nv + iv]));
            grid += refs(row);
        }
        grid += ")";
        std::vector<double> uk, vk;
        std::vector<int> um, vm;
        compact_knots(s.Uu, uk, um);
        compact_knots(s.Uv, vk, vm);
        std::string deg = std::to_string(s.u_degree) + "," + std::to_string(s.v_degree);
        std::string flags = ".UNSPECIFIED.," + std::string(ifc_bool(s.u_closed)) + "," + ifc_bool(s.v_closed) + ",.F.";
        std::string knots = ilist(um) + "," + ilist(vm) + "," + rlist(uk) + "," + rlist(vk) + ",.UNSPECIFIED.";
        if (!s.weights.empty()) {
            std::string wgrid = "(";
            for (int iu = 0; iu < s.nu; ++iu) {
                if (iu)
                    wgrid += ",";
                std::vector<double> row(s.weights.begin() + iu * s.nv, s.weights.begin() + (iu + 1) * s.nv);
                wgrid += rlist(row);
            }
            wgrid += ")";
            std::string body = "BOUNDED_SURFACE()B_SPLINE_SURFACE(" + deg + "," + grid + "," + flags +
                               ")B_SPLINE_SURFACE_WITH_KNOTS(" + knots +
                               ")GEOMETRIC_REPRESENTATION_ITEM()RATIONAL_B_SPLINE_SURFACE(" + wgrid +
                               ")REPRESENTATION_ITEM('')SURFACE()";
            ++nid_;
            out += "#" + std::to_string(nid_) + "=(" + body + ");\n";
            return nid_;
        }
        return emit(out, "B_SPLINE_SURFACE_WITH_KNOTS(''," + deg + "," + grid + "," + flags + "," + knots + ")");
    }
    long surface(std::string &out, const Surface *s) {
        if (const auto *bs = dynamic_cast<const BSplineSurface *>(s))
            return bspline_surface(out, *bs);
        if (const auto *pl = dynamic_cast<const PlaneSurface *>(s))
            return emit(out, "PLANE('',#" + std::to_string(plane_axis2(out, pl->f)) + ")");
        if (const auto *cy = dynamic_cast<const CylinderSurface *>(s))
            return emit(out, "CYLINDRICAL_SURFACE('',#" + std::to_string(axis2(out, cy->f)) + "," +
                                 ifc_real(cy->r * radial_scale(cy->f)) + ")");
        if (const auto *co = dynamic_cast<const ConeSurface *>(s)) { // STEP has a native conical surface
            const double k = radial_scale(co->f);
            const double semi_angle =
                placement_.similar ? co->semi_angle : std::atan(std::tan(co->semi_angle) * k / linear(co->f.z).norm());
            return emit(out, "CONICAL_SURFACE('',#" + std::to_string(axis2(out, co->f)) + "," + ifc_real(co->r0 * k) +
                                 "," + ifc_real(semi_angle) + ")");
        }
        if (const auto *sp = dynamic_cast<const SphereSurface *>(s))
            return emit(out, "SPHERICAL_SURFACE('',#" + std::to_string(axis2(out, sp->f)) + "," +
                                 ifc_real(sp->r * placement_.scale) + ")");
        if (const auto *to = dynamic_cast<const TorusSurface *>(s))
            return emit(out, "TOROIDAL_SURFACE('',#" + std::to_string(axis2(out, to->f)) + "," +
                                 ifc_real(to->R * placement_.scale) + "," + ifc_real(to->r * placement_.scale) + ")");
        if (const auto *ex = dynamic_cast<const LinearExtrusionSurface *>(s)) {
            long crv = curve_or_polyline(out, ex->profile.get());
            if (!crv)
                return 0;
            // the extrusion axis is a VECTOR; its magnitude only scales the parameter
            const double length = ex->depth != 0.0 ? std::abs(ex->depth) : 1.0;
            const double k = placement_.similar ? placement_.scale : linear(ex->dir).norm();
            const long axis = dir(out, ex->dir);
            const long v = emit(out, "VECTOR('',#" + std::to_string(axis) + "," + ifc_real(length * k) + ")");
            return emit(out, "SURFACE_OF_LINEAR_EXTRUSION('',#" + std::to_string(crv) + ",#" + std::to_string(v) + ")");
        }
        if (const auto *rv = dynamic_cast<const RevolutionSurface *>(s)) {
            long crv = curve_or_polyline(out, rv->profile.get());
            if (!crv)
                return 0;
            return emit(out, "SURFACE_OF_REVOLUTION('',#" + std::to_string(crv) + ",#" +
                                 std::to_string(axis1(out, rv->axis_loc, rv->axis_dir)) + ")");
        }
        return 0;
    }
    long face(std::string &out, const FaceSurfaceN &fc) {
        ++stats_.faces_in;
        long surf = fc.surface ? surface(out, fc.surface.get()) : 0;
        if (!surf) {
            stats_.drop(fc.surface ? "surface:unrepresentable" : "surface:null");
            return 0;
        }
        std::vector<long> bounds;
        for (size_t i = 0; i < fc.bounds.size(); ++i) {
            // A null/empty INNER (hole) bound must not sink the whole face: a 0-edge hole loop
            // bounds nothing, so skip it and keep the face's real (outer) geometry. Only a
            // missing/empty OUTER bound (i == 0) leaves the face with no boundary at all.
            if (!fc.bounds[i].loop) {
                if (i == 0) {
                    stats_.drop("loop:null");
                    return 0;
                }
                continue;
            }
            long lp = loop(out, *fc.bounds[i].loop);
            if (!lp) {
                if (i == 0) {
                    stats_.drop("loop:empty");
                    return 0;
                }
                continue;
            }
            // a mirror turns every loop the other way about its face's normal
            const char *kw = (i == 0) ? "FACE_OUTER_BOUND" : "FACE_BOUND";
            bounds.push_back(emit(out, std::string(kw) + "('',#" + std::to_string(lp) + "," +
                                           ifc_bool(fc.bounds[i].orientation != placement_.mirrored) + ")"));
        }
        if (bounds.empty()) {
            stats_.drop("face:no-bounds");
            return 0;
        }
        ++stats_.faces_out;
        const bool turned = placement_.mirrored && mirror_turns_normal(fc.surface.get());
        return emit(out, "ADVANCED_FACE(''," + refs(bounds) + ",#" + std::to_string(surf) + "," +
                             ifc_bool(fc.same_sense != turned) + ")");
    }
};

} // namespace adacpp::step_emit
