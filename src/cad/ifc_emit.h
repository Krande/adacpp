// Native IFC4 advanced-B-rep emitter (Phase 1 of the native streaming STEP->IFC writer;
// see dap plan/v3/spec_native_streaming_ifc.md). Emits the SPF lines for ONE solid's geometry
// from the C++ neutral form (ng::NgeomRoot) into a string buffer, allocating entity ids from a
// running counter starting at `start_id`. Children-before-parents, IFC4 positional schema order â€”
// a port of adapy's ada/cadit/step/write/stream_step_to_ifc.py `_IfcBrepEmitter`, but consuming
// ng:: (not ada.geom), so it is the SAME geometry the mesh/glb streamers already read.
//
// ng:: is tessellation-oriented and lossy for IFC metadata (flat knot vectors, dropped
// curve_form/self_intersect/knot_spec) â€” so this re-compacts U->(knots,mults) and defaults the
// dropped enums. Geometrically faithful (IfcOpenShell loads + tessellates from degree+ctrl+U+w),
// NOT byte-identical to the STEP-derived Python output. See the spec's "Phase 1 finding".
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "turned_loops_report.h"
#include "../cadit/step/spf_text.h"
#include "../cadit/step/straight_edges.h"
#include "../geom/neutral/ngeom_bspline.h"
#include "../geom/neutral/ngeom_curves.h"
#include "../geom/neutral/ngeom_surfaces.h"
#include "../geom/neutral/ngeom_topology.h"
#include "profile_outline.h"
#include "solid_form.h"
#include "vertex_key.h"

namespace adacpp::ifc_emit {

using namespace adacpp::ngeom;

// IFC SPF real: %.12g, uppercase E exponent, always a decimal point (mirrors stream_step_to_ifc._r).
inline std::string ifc_real(double x) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.12g", x);
    std::string s(buf);
    auto epos = s.find_first_of("eE");
    if (epos != std::string::npos) {
        std::string mant = s.substr(0, epos), exp = s.substr(epos + 1);
        if (mant.find('.') == std::string::npos)
            mant += ".";
        return mant + "E" + exp;
    }
    if (s.find('.') == std::string::npos)
        s += ".";
    return s;
}

inline const char *ifc_bool(bool v) {
    return v ? ".T." : ".F.";
}

// Re-compact an expanded flat knot vector into IFC's (distinct knots, multiplicities).
inline void compact_knots(const std::vector<double> &U, std::vector<double> &knots, std::vector<int> &mults) {
    for (size_t i = 0; i < U.size();) {
        size_t j = i;
        while (j < U.size() && U[j] == U[i])
            ++j;
        knots.push_back(U[i]);
        mults.push_back((int) (j - i));
        i = j;
    }
}

// Coverage accounting so "no geometry left behind" is VISIBLE, never silent: every face that fails
// to emit, and every curve that had to be approximated (no analytic IFC entity), is counted with a
// reason. A clean run is faces_in == faces_out, faces_dropped == 0.
struct EmitStats {
    long faces_in = 0, faces_out = 0, faces_dropped = 0;
    long edges_analytic = 0, edges_polyline_approx = 0, edges_degenerate = 0;
    // sweeps written from station to station: IFC, one with no fixed reference (an IfcFacetedBrep); STEP,
    // one with a stretch that is no line, arc or spline (sweep_brep.h)
    long sweeps_faceted = 0;
    // What is missing from the file, by reason, e.g. "surface:unknown", "loop:empty"; `reasons` is their sum.
    // Callers take any entry for geometry left behind, so nothing that is written belongs here.
    long reasons = 0;
    std::unordered_map<std::string, long> drop_reasons;
    // STEP: face sets that are written but whose shells don't close, by what is wrong: "shell:open",
    // "shell:edge-of-more-than-two-faces", "shell:faces-turned-against-each-other". Each one counts once, under
    // the worst of them. No loss by itself: a face that is missing is in drop_reasons. And "shell:nesting-unknown",
    // once for a solid with a shell that may be a cavity of it, but is written as a solid of its own.
    // STEP and IFC: "shell:loop-turned" and "shell:loop-unclear", loops as the source has them (see note_loops).
    std::unordered_map<std::string, long> shell_notes;
    void note_loops(const TurnedLoops &loops) {
        note_turned_loops(loops, [&](const char *what, long n) { shell_notes[what] += n; });
    }
    TurnedLoops loops() const {
        const auto n = [&](const char *what) {
            const auto at = shell_notes.find(what);
            return at == shell_notes.end() ? 0L : at->second;
        };
        return {n("shell:loop-turned"), n("shell:loop-unclear")};
    }
    void drop(const std::string &why) {
        ++faces_dropped;
        ++reasons;
        ++drop_reasons[why];
    }
    void skip(const std::string &why) { // a whole solid that isn't written, or lacks something
        ++reasons;
        ++drop_reasons[why];
    }
    // Of a solid that isn't written: one reason for all of it, the most frequent, however many of its faces or
    // operands have one, so that the solids that are left out can be counted by these.
    EmitStats of_one_left_out() const {
        EmitStats o = *this;
        std::string why;
        long most = 0;
        for (const auto &[reason, n] : drop_reasons)
            if (n > most || (n == most && reason < why)) {
                why = reason;
                most = n;
            }
        o.drop_reasons.clear();
        o.reasons = 0;
        if (most)
            o.count(why, 1);
        return o;
    }
    void count(const std::string &why, long n) {
        reasons += n;
        drop_reasons[why] += n;
    }
    void add(const EmitStats &o) {
        faces_in += o.faces_in;
        faces_out += o.faces_out;
        faces_dropped += o.faces_dropped;
        edges_analytic += o.edges_analytic;
        edges_polyline_approx += o.edges_polyline_approx;
        edges_degenerate += o.edges_degenerate;
        sweeps_faceted += o.sweeps_faceted;
        reasons += o.reasons;
        for (const auto &[why, n] : o.drop_reasons)
            drop_reasons[why] += n;
        for (const auto &[what, n] : o.shell_notes)
            shell_notes[what] += n;
    }
};

class BrepEmitter {
public:
    // `tf` = optional row-major 4x4 baked into every point/dir (instance world placement); null =
    // identity. deflection/angular drive the discretize->IfcPolyline fallback for curves with no
    // analytic IFC entity (hyperbola/parabola/composite/trimmed) â€” faithful to tolerance, never a
    // wrong straight chord.
    explicit BrepEmitter(long start_id, const double *tf = nullptr, double deflection = 2.0, double angular_deg = 20.0)
        : nid_(start_id), tf_(tf), deflection_(deflection), angular_(angular_deg * PI / 180.0) {}

    long current_id() const {
        return nid_;
    }
    const EmitStats &stats() const {
        return stats_;
    }
    // Public emit for the file writer's wrapper entities (shape rep / proxy / containment).
    long emit_entity(std::string &out, const std::string &body) {
        return emit(out, body);
    }
    // Allocate a fresh entity id WITHOUT emitting (the spatial-tree builder writes its own SPF lines).
    long alloc_id() {
        return ++nid_;
    }

    // Emit a NgeomRoot as its native IFC solid â€” advanced-brep for face sets, else the ANALYTIC form
    // (IfcExtrudedAreaSolid / IfcRevolvedAreaSolid / IfcSweptDiskSolid / IfcCsgSolid(sphere) /
    // IfcBooleanResult) â€” the inverse of the IFC reader, so a native round-trip keeps the CSG analytic
    // (never tessellated). Sets `rep_type` to the matching IfcShapeRepresentation.RepresentationType.
    // Returns the solid item id, or 0 if unrepresentable, with the reason counted.
    // A root whose source calls faces of it an open shell is for emit_bodies.
    long emit_solid(std::string &out, const NgeomRoot &root, std::string &rep_type) {
        const long reasons = stats_.reasons;
        const long id = emit_root(out, root, rep_type);
        if (!id && stats_.reasons == reasons)
            stats_.skip(root.trimesh ? "trimesh:empty" : brep_emit::skip_reason(root));
        return id;
    }

    // What was written of a root; 0 for what it doesn't have. Each is an item of one representation.
    struct Bodies {
        long solid = 0;
        long surface = 0; // an IfcShellBasedSurfaceModel
    };
    // The same, but the faces that the source calls an open shell are an IfcOpenShell, all of a root's in one
    // IfcShellBasedSurfaceModel. Faces that aren't called anything are part of the solid.
    Bodies emit_bodies(std::string &out, const NgeomRoot &root, std::string &rep_type) {
        Bodies b;
        const auto open = [](const ShellN &s) { return s.called == ShellN::Called::Open; };
        if (std::none_of(root.shells.begin(), root.shells.end(), open)) {
            b.solid = emit_solid(out, root, rep_type);
            return b;
        }
        const long reasons = stats_.reasons;
        vcache_.clear();
        std::vector<std::shared_ptr<FaceSurfaceN>> closed;
        size_t at = 0;
        for (const ShellN &s : root.shells)
            if (open(s)) {
                closed.insert(closed.end(), root.faces.begin() + at, root.faces.begin() + s.first);
                at = s.first + s.count;
            }
        closed.insert(closed.end(), root.faces.begin() + at, root.faces.end());
        b.solid = emit_faces_brep(out, closed);
        std::vector<long> shells;
        for (const ShellN &s : root.shells) {
            std::vector<long> faces;
            for (size_t f = s.first; open(s) && f < s.first + s.count; ++f)
                if (const long id = root.faces[f] ? face(out, *root.faces[f]) : 0)
                    faces.push_back(id);
            if (!faces.empty())
                shells.push_back(emit(out, "IfcOpenShell(" + refs(faces) + ")"));
        }
        if (!shells.empty())
            b.surface = emit(out, "IfcShellBasedSurfaceModel(" + refs(shells) + ")");
        rep_type = !b.surface ? "AdvancedBrep" : b.solid ? "SurfaceOrSolidModel" : "SurfaceModel";
        if (!b.solid && !b.surface && stats_.reasons == reasons)
            stats_.skip(brep_emit::skip_reason(root));
        return b;
    }

    // The schema point lists are written for: IFC4X3 adds IfcCartesianPointList.TagList.
    void set_ifc4x3(bool v) {
        ifc4x3_ = v;
    }

    // A pre-triangulated body (TRI_MESH) -> IfcTriangulatedFaceSet, as the triangles are; 0 if empty.
    long emit_trimesh(std::string &out, const TriMeshN &tm) {
        if (tm.positions.size() < 3 || tm.indices.size() < 3)
            return 0;
        std::string pts = "IfcCartesianPointList3D((";
        for (size_t i = 0; i < tm.positions.size(); ++i) {
            const Vec3 p = tp(tm.positions[i]);
            pts += (i ? ",(" : "(") + ifc_real(p.x) + "," + ifc_real(p.y) + "," + ifc_real(p.z) + ")";
        }
        pts += ifc4x3_ ? "),$)" : "))";
        long pl = emit(out, pts);
        std::string tris = "(";
        for (size_t t = 0; t + 2 < tm.indices.size(); t += 3)
            tris += (t ? ",(" : "(") + std::to_string(tm.indices[t] + 1) + "," + std::to_string(tm.indices[t + 1] + 1) +
                    "," + std::to_string(tm.indices[t + 2] + 1) + ")";
        tris += ")";
        ++stats_.faces_out;
        return emit(out, "IfcTriangulatedFaceSet(#" + std::to_string(pl) + ",$,$," + tris + ",$)");
    }

private:
    template <class Emitter> friend long brep_emit::emit_operand(Emitter &, std::string &, const ngeom::SolidItemN &);

    bool ifc4x3_ = true;
    long nid_;
    const double *tf_;
    double deflection_, angular_;
    EmitStats stats_;
    brep_emit::VertexIds vcache_;

    long emit_root(std::string &out, const NgeomRoot &root, std::string &rep_type) {
        vcache_.clear();
        if (!root.faces.empty()) {
            rep_type = "AdvancedBrep";
            return emit_faces_brep(out, root.faces);
        }
        if (root.extrusion) {
            rep_type = "SweptSolid";
            return emit_extrusion(out, *root.extrusion);
        }
        if (root.revolve) {
            rep_type = "SweptSolid";
            return emit_revolve(out, *root.revolve);
        }
        if (root.sphere) {
            rep_type = "CSG";
            return emit_sphere(out, *root.sphere);
        }
        if (root.boolean) {
            rep_type = "CSG";
            return emit_boolean(out, *root.boolean);
        }
        if (root.sweep) {
            rep_type = "AdvancedSweptSolid";
            return emit_sweep(out, *root.sweep, &rep_type);
        }
        if (root.trimesh) {
            rep_type = "Tessellation";
            return emit_trimesh(out, *root.trimesh);
        }
        return 0;
    }

    // faces -> IfcClosedShell -> IfcAdvancedBrep (shared by root faces + boolean shell operands).
    long emit_faces_brep(std::string &out, const std::vector<std::shared_ptr<FaceSurfaceN>> &faces) {
        std::vector<long> face_ids;
        face_ids.reserve(faces.size());
        for (const auto &fc : faces) {
            long fid = fc ? face(out, *fc) : 0;
            if (fid)
                face_ids.push_back(fid); // dropped faces counted in stats_; never sink the whole solid
        }
        if (face_ids.empty())
            return 0;
        long shell = emit(out, "IfcClosedShell(" + refs(face_ids) + ")");
        return emit(out, "IfcAdvancedBrep(#" + std::to_string(shell) + ")");
    }

    // -- analytic solids (inverse of the IFC reader) -------------------------
    long pt2d(std::string &out, const Vec3 &p) { // profile points are LOCAL (z=0), never baked by tf_
        return emit(out, "IfcCartesianPoint((" + ifc_real(p.x) + "," + ifc_real(p.y) + "))");
    }
    // Closed 2D polyline of a loop's outline (first point repeated per IFC profile rule).
    long polyline2d(std::string &out, const std::vector<Vec3> &pts) {
        std::vector<long> ids;
        ids.reserve(pts.size() + 1);
        for (const Vec3 &p : pts)
            ids.push_back(pt2d(out, p));
        if (pts.size() >= 2 && (pts.front() - pts.back()).norm() > 1e-9)
            ids.push_back(ids.front());
        return emit(out, "IfcPolyline(" + refs(ids) + ")");
    }
    long polyline3d(std::string &out, const std::vector<Vec3> &pts) {
        std::vector<long> ids;
        ids.reserve(pts.size());
        for (const Vec3 &p : pts)
            ids.push_back(pt(out, p));
        return emit(out, "IfcPolyline(" + refs(ids) + ")");
    }
    // One of a profile's outlines as a closed curve: a whole circle as IfcCircle, straight sides and arcs of circles as
    // IfcIndexedPolyCurve, anything else as a polyline. 0 if it bounds nothing.
    long outline2d(std::string &out, const LoopN &loop, bool rot90) {
        auto turned = [rot90](const Vec3 &p) { return rot90 ? Vec3{p.y, -p.x, p.z} : p; };
        if (const long id = round_outline2d(out, loop, turned))
            return id;
        std::vector<Vec3> pts = loop.discretize(deflection_, angular_);
        for (Vec3 &p : pts)
            p = turned(p);
        return pts.size() < 3 ? 0 : polyline2d(out, pts);
    }
    template <class Turned> long round_outline2d(std::string &out, const LoopN &loop, const Turned &turned) {
        if (loop.is_poly)
            return 0;
        const brep_emit::Outline sides = brep_emit::exact_outline(loop).outline;
        bool curved = false;
        for (const brep_emit::OutlineSide &s : sides)
            if (s.curve) {
                const double r = s.curve->p.norm();
                if (s.curve->spline || std::abs(s.curve->q.norm() - r) > 1e-9 * r ||
                    std::abs(s.curve->p.dot(s.curve->q)) > 1e-9 * r * r)
                    return 0;
                curved = true;
            }
        if (!curved)
            return 0;
        if (sides.size() == 2) {
            const auto &a = sides[0].curve, &b = sides[1].curve;
            if (a && b && (a->centre - b->centre).norm() <= 1e-9 * a->p.norm() &&
                std::abs(a->t1 + b->t1 - a->t0 - b->t0) > 6.28) {
                const long at =
                    emit(out, "IfcAxis2Placement2D(#" + std::to_string(pt2d(out, turned(a->centre))) + ",$)");
                return emit(out, "IfcCircle(#" + std::to_string(at) + "," + ifc_real(a->p.norm()) + ")");
            }
        }
        std::string points, segments;
        size_t n = 0;
        auto add = [&](const Vec3 &p) {
            const Vec3 q = turned(p);
            points += (n++ ? ",(" : "(") + ifc_real(q.x) + "," + ifc_real(q.y) + ")";
        };
        for (const brep_emit::OutlineSide &s : sides) {
            const bool last = &s == &sides.back();
            add(s.from);
            const size_t from = n;
            if (s.curve)
                add(s.curve->along(0.5));
            segments += (segments.empty() ? "" : ",") + std::string(s.curve ? "IfcArcIndex((" : "IfcLineIndex((") +
                        std::to_string(from) + (s.curve ? "," + std::to_string(n) : "") + "," +
                        std::to_string(last ? 1 : n + 1) + "))";
        }
        const long list = emit(out, "IfcCartesianPointList2D((" + points + (ifc4x3_ ? "),$)" : "))"));
        return emit(out, "IfcIndexedPolyCurve(#" + std::to_string(list) + ",(" + segments + "),.F.)");
    }
    // planar profile face -> IfcArbitraryClosedProfileDef (+ voids). 0 if no usable outer loop.
    // `rot90`: the outline turned a quarter (u, v) -> (v, -u), for a sweep whose fixed reference is
    // the profile's local y rather than its x (see emit_sweep).
    long profile_def(std::string &out, const FaceSurfaceN &pf, bool rot90 = false) {
        if (pf.bounds.empty() || !pf.bounds[0].loop)
            return 0;
        const long curve = outline2d(out, *pf.bounds[0].loop, rot90);
        if (!curve)
            return 0;
        std::vector<long> holes;
        for (size_t i = 1; i < pf.bounds.size(); ++i) {
            if (!pf.bounds[i].loop)
                continue;
            if (const long h = outline2d(out, *pf.bounds[i].loop, rot90))
                holes.push_back(h);
            else
                stats_.skip("profile:void-not-written");
        }
        if (!holes.empty())
            return emit(out,
                        "IfcArbitraryProfileDefWithVoids(.AREA.,$,#" + std::to_string(curve) + "," + refs(holes) + ")");
        return emit(out, "IfcArbitraryClosedProfileDef(.AREA.,$,#" + std::to_string(curve) + ")");
    }
    long emit_extrusion(std::string &out, const ExtrusionN &ex) {
        if (!ex.profile)
            return 0;
        long prof = profile_def(out, *ex.profile);
        if (!prof)
            return 0;
        long pos = axis2(out, ex.frame), edir = dir(out, ex.direction);
        return emit(out, "IfcExtrudedAreaSolid(#" + std::to_string(prof) + ",#" + std::to_string(pos) + ",#" +
                             std::to_string(edir) + "," + ifc_real(ex.depth) + ")");
    }
    long emit_revolve(std::string &out, const RevolveN &rv) {
        if (!rv.profile)
            return 0;
        long prof = profile_def(out, *rv.profile);
        if (!prof)
            return 0;
        long pos = axis2(out, rv.frame), ax = axis1(out, rv.axis_origin, rv.axis_dir);
        return emit(out, "IfcRevolvedAreaSolid(#" + std::to_string(prof) + ",#" + std::to_string(pos) + ",#" +
                             std::to_string(ax) + "," + ifc_real(brep_emit::revolve_angle(rv)) + ")");
    }
    long emit_sphere(std::string &out, const SphereN &sp) {
        return emit(out, "IfcCsgSolid(#" + std::to_string(emit_sphere_primitive(out, sp)) + ")");
    }
    long emit_sphere_primitive(std::string &out, const SphereN &sp) {
        long pos = axis2(out, sp.frame);
        return emit(out, "IfcSphere(#" + std::to_string(pos) + "," + ifc_real(sp.radius) + ")");
    }
    // A profile swept along a directrix. Two IFC forms, each read back by IfcResolver to the same
    // SweepN, so the round trip is exact:
    //  * a disk / concentric annulus -> IfcSweptDiskSolid(Directrix, Radius, InnerRadius);
    //  * any other profile whose stations follow ONE fixed reference direction (the profile's local x,
    //    or its local y: then the outline is written turned a quarter) ->
    //    IfcFixedReferenceSweptAreaSolid(SweptArea, $, Directrix, $, $, FixedReference).
    // A sweep that fits neither (its section frame twists off any fixed reference) is written as an
    // IfcFacetedBrep of its stations (rep_type "Brep", counted in stats().sweeps_faceted), never
    // dropped and never a disk of the wrong section (a 40 x 420 flat bar used to come out as a 211 mm
    // round bar).
    long emit_sweep(std::string &out, const SweepN &sw, std::string *rep_type = nullptr) {
        if (sw.origin.size() < 2) {
            stats_.skip("sweep:too-few-stations");
            return 0;
        }
        if (!sw.profile || sw.profile->bounds.empty() || !sw.profile->bounds[0].loop)
            return 0;
        std::vector<Vec3> ring = sw.profile->bounds[0].loop->discretize(deflection_, angular_);
        if (ring.size() < 3)
            return 0;
        std::vector<Vec3> dpts;
        dpts.reserve(sw.origin.size());
        for (const Vec3 &o : sw.origin)
            dpts.push_back(sw.frame.to_world(o.x, o.y, o.z));

        const auto disk = brep_emit::swept_disk(sw, deflection_, angular_, true);
        if (disk) {
            long directrix = polyline3d(out, dpts);
            std::string inner_s = disk->inner > 1e-9 ? ("," + ifc_real(disk->inner)) : ",$";
            return emit(out, "IfcSweptDiskSolid(#" + std::to_string(directrix) + "," + ifc_real(disk->radius) +
                                 inner_s + ",$,$)");
        }

        const size_t n = sw.origin.size();
        if (sw.dir_x.size() != n || sw.dir_y.size() != n)
            return 0;
        auto rot = [&](const Vec3 &v) { return sw.frame.x * v.x + sw.frame.y * v.y + sw.frame.z * v.z; };
        auto angle = [](const Vec3 &u, const Vec3 &v) { return std::atan2(u.cross(v).norm(), u.dot(v)); };
        // unit chord directions of the directrix (a zero-length chord borrows its neighbour's)
        std::vector<Vec3> chord(n - 1);
        for (size_t i = 0; i + 1 < n; ++i) {
            Vec3 d = dpts[i + 1] - dpts[i];
            chord[i] = d.norm() > 1e-12 ? d.normalized() : (i ? chord[i - 1] : Vec3{0, 0, 0});
        }
        // Each station's own tangent is its section normal x cross y (the producer's exact path tangent,
        // or the reader's central difference: either is fine). It must point along the path: inside
        // the corner between the chords into and out of the station, or at an end within the next
        // chord's turn of its one chord. A tangent ESTIMATE is never compared with an exact one, so
        // a straight run meeting an arc (exact tangent != central difference there) is no failure.
        const double tol = 1e-4;
        auto along_path = [&](size_t i, const Vec3 &t) {
            if (n == 2)
                return angle(t, chord[0]) <= tol;
            if (i == 0)
                return angle(t, chord[0]) <= angle(chord[0], chord[1]) + tol;
            if (i == n - 1)
                return angle(t, chord[n - 2]) <= angle(chord[n - 3], chord[n - 2]) + tol;
            const Vec3 &din = chord[i - 1], &dout = chord[i];
            return angle(t, din) + angle(t, dout) <= angle(din, dout) + tol;
        };
        // Is every station's (a, b) axis pair the fixed reference projected off the station's tangent
        // (and t x that)? A planar path with the reference along its plane normal always is: the
        // projection is the normal itself, whatever the in-plane tangent.
        auto fixed_ref = [&](const std::vector<Vec3> &a, const std::vector<Vec3> &b, double sb, Vec3 &fr) {
            fr = rot(a[0]).normalized();
            for (size_t i = 0; i < n; ++i) {
                const Vec3 A = rot(a[i]).normalized(), B = rot(b[i]).normalized() * sb;
                Vec3 t = A.cross(B);
                if (std::abs(t.norm() - 1.0) > tol || !along_path(i, t.normalized()))
                    return false;
                t = t.normalized();
                Vec3 dx = fr - t * t.dot(fr);
                if (dx.norm() < 1e-9)
                    return false;
                dx = dx.normalized();
                if ((dx - A).norm() > tol || (t.cross(dx) - B).norm() > tol)
                    return false;
            }
            return true;
        };
        Vec3 fr;
        bool rot90 = false;
        if (!fixed_ref(sw.dir_x, sw.dir_y, 1.0, fr)) {
            // x' = y, y' = t x y = -x: the same solid with the outline turned (u, v) -> (v, -u)
            if (!fixed_ref(sw.dir_y, sw.dir_x, -1.0, fr)) {
                // no fixed reference (the section twists about the path): keep the solid, faceted
                ++stats_.sweeps_faceted;
                if (rep_type)
                    *rep_type = "Brep";
                return emit_sweep_faceted(out, sw, dpts);
            }
            rot90 = true;
        }
        long prof = profile_def(out, *sw.profile, rot90);
        if (!prof)
            return 0;
        long directrix = polyline3d(out, dpts);
        return emit(out, "IfcFixedReferenceSweptAreaSolid(#" + std::to_string(prof) + ",$,#" +
                             std::to_string(directrix) + ",$,$,#" + std::to_string(dir(out, fr)) + ")");
    }
    // A sweep with no fixed reference, as the solid its stations bound: each profile loop placed at
    // every station (origin + u dir_x + v dir_y), consecutive rings joined by triangles (a twisted
    // quad is not planar), the end sections as polygon faces with their holes. Every face's normal
    // points out of the material (into a hole for a hole's walls).
    long emit_sweep_faceted(std::string &out, const SweepN &sw, const std::vector<Vec3> &dpts) {
        const size_t ns = dpts.size();
        std::vector<std::vector<Vec3>> loops;
        for (const FaceBoundN &b : sw.profile->bounds) {
            if (!b.loop)
                continue;
            std::vector<Vec3> r = b.loop->discretize(deflection_, angular_);
            if (r.size() > 1 && (r.front() - r.back()).norm() < 1e-12)
                r.pop_back();
            if (r.size() < 3) {
                stats_.skip("profile:void-not-written");
                continue;
            }
            double area2 = 0.0;
            for (size_t i = 0; i < r.size(); ++i)
                area2 += r[i].x * r[(i + 1) % r.size()].y - r[(i + 1) % r.size()].x * r[i].y;
            if (area2 < 0.0) // every ring CCW: a hole's faces are wound the other way below
                std::reverse(r.begin(), r.end());
            loops.push_back(std::move(r));
        }
        if (loops.empty())
            return 0;
        auto rot = [&](const Vec3 &v) { return sw.frame.x * v.x + sw.frame.y * v.y + sw.frame.z * v.z; };
        // point ids per loop, station, ring index
        std::vector<std::vector<std::vector<long>>> ids(loops.size(), std::vector<std::vector<long>>(ns));
        for (size_t l = 0; l < loops.size(); ++l)
            for (size_t j = 0; j < ns; ++j) {
                const Vec3 ax = rot(sw.dir_x[j]), ay = rot(sw.dir_y[j]);
                for (const Vec3 &q : loops[l])
                    ids[l][j].push_back(pt(out, dpts[j] + ax * q.x + ay * q.y));
            }
        auto ref = [](long id) { return "#" + std::to_string(id); };
        auto poly = [&](const std::vector<long> &p) { return emit(out, "IfcPolyLoop(" + refs(p) + ")"); };
        std::vector<long> faces;
        auto tri = [&](long a, long b, long c) {
            long ob = emit(out, "IfcFaceOuterBound(" + ref(poly({a, b, c})) + ",.T.)");
            faces.push_back(emit(out, "IfcFace((" + ref(ob) + "))"));
        };
        for (size_t l = 0; l < loops.size(); ++l) {
            const size_t m = loops[l].size();
            for (size_t j = 0; j + 1 < ns; ++j)
                for (size_t i = 0; i < m; ++i) {
                    // the mesh tessellator's diagonals (a twisted quad's volume depends on them)
                    const size_t i2 = (i + 1) % m;
                    const long a = ids[l][j][i], b = ids[l][j][i2], c = ids[l][j + 1][i2], d = ids[l][j + 1][i];
                    if (l) { // a hole's walls face into the hole
                        tri(a, c, b);
                        tri(a, d, c);
                    } else {
                        tri(a, b, c);
                        tri(a, c, d);
                    }
                }
        }
        for (size_t end = 0; end < 2; ++end) { // start section faces back along the path, the end forward
            const size_t j = end ? ns - 1 : 0;
            std::vector<long> bounds;
            for (size_t l = 0; l < loops.size(); ++l) {
                std::vector<long> p = ids[l][j];
                if ((end == 0) != (l > 0)) // outer CCW at the end, holes CW; all reversed at the start
                    std::reverse(p.begin(), p.end());
                const char *kind = l ? "IfcFaceBound(" : "IfcFaceOuterBound(";
                bounds.push_back(emit(out, kind + ref(poly(p)) + ",.T.)"));
            }
            faces.push_back(emit(out, "IfcFace(" + refs(bounds) + ")"));
        }
        long shell = emit(out, "IfcClosedShell(" + refs(faces) + ")");
        return emit(out, "IfcFacetedBrep(" + ref(shell) + ")");
    }
    long emit_boolean(std::string &out, const BooleanN &b) {
        return ngeom::fold_boolean(
            b, [&](const ngeom::SolidItemN &it) { return brep_emit::emit_operand(*this, out, it); },
            [&](const BooleanN &of, long first, long second) -> long {
                if (!first || !second)
                    return 0;
                const char *op = of.op == 1 ? ".UNION." : (of.op == 2 ? ".INTERSECTION." : ".DIFFERENCE.");
                return emit(out, std::string("IfcBooleanResult(") + op + ",#" + std::to_string(first) + ",#" +
                                     std::to_string(second) + ")");
            });
    }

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
    Vec3 td(const Vec3 &v) const {
        if (!tf_)
            return v;
        const double *m = tf_;
        Vec3 r{m[0] * v.x + m[1] * v.y + m[2] * v.z, m[4] * v.x + m[5] * v.y + m[6] * v.z,
               m[8] * v.x + m[9] * v.y + m[10] * v.z};
        double n = r.norm();
        return n ? Vec3{r.x / n, r.y / n, r.z / n} : v;
    }

    std::string p3(const Vec3 &p) const {
        return "(" + ifc_real(p.x) + "," + ifc_real(p.y) + "," + ifc_real(p.z) + ")";
    }
    long pt(std::string &out, const Vec3 &p) {
        return emit(out, "IfcCartesianPoint(" + p3(tp(p)) + ")");
    }
    long dir(std::string &out, const Vec3 &v) {
        return emit(out, "IfcDirection(" + p3(td(v)) + ")");
    }
    long vec(std::string &out, const Vec3 &v) {
        return emit(out, "IfcVector(#" + std::to_string(dir(out, v)) + ",1.)");
    }
    long vertex(std::string &out, const Vec3 &p) {
        Vec3 w = tp(p);
        const brep_emit::VertexKey key(w);
        auto it = vcache_.find(key);
        if (it != vcache_.end())
            return it->second;
        // emit the point WITHOUT re-baking (already world); use a raw point emit
        ++nid_;
        long pid = nid_;
        // IfcCartesianPoint takes ONE attribute (the coordinate LIST) -> double parens:
        // outer = argument list, inner (from p3) = the coordinates. (already-world: no re-bake)
        out += "#" + std::to_string(pid) + "=IfcCartesianPoint(" + p3(w) + ");\n";
        long vid = emit(out, "IfcVertexPoint(#" + std::to_string(pid) + ")");
        vcache_.emplace(key, vid);
        return vid;
    }
    long axis2(std::string &out, const Frame &f) {
        long loc = pt(out, f.o), ax = dir(out, f.z), rf = dir(out, f.x);
        return emit(out, "IfcAxis2Placement3D(#" + std::to_string(loc) + ",#" + std::to_string(ax) + ",#" +
                             std::to_string(rf) + ")");
    }
    long axis1(std::string &out, const Vec3 &loc, const Vec3 &axis) {
        return emit(out,
                    "IfcAxis1Placement(#" + std::to_string(pt(out, loc)) + ",#" + std::to_string(dir(out, axis)) + ")");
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

    // -- curves --------------------------------------------------------------
    long bspline_curve(std::string &out, const BSplineCurve &c) {
        std::vector<long> cps;
        cps.reserve(c.ctrl.size());
        for (const auto &p : c.ctrl)
            cps.push_back(pt(out, p));
        std::vector<double> knots;
        std::vector<int> mults;
        compact_knots(ngeom::complete_knots(c.U, c.ctrl.size(), c.degree), knots, mults);
        std::string common = std::to_string(c.degree) + "," + refs(cps) + ",.UNSPECIFIED.," + ifc_bool(c.closed) +
                             ",.F.," + ilist(mults) + "," + rlist(knots) + ",.UNSPECIFIED.";
        if (!c.weights.empty())
            return emit(out, "IfcRationalBSplineCurveWithKnots(" + common + "," + rlist(c.weights) + ")");
        return emit(out, "IfcBSplineCurveWithKnots(" + common + ")");
    }

    // A bare 3D geometric curve, or 0 if not representable here.
    long curve(std::string &out, const Curve *g) {
        if (const auto *l = dynamic_cast<const LineCurve *>(g))
            return emit(out,
                        "IfcLine(#" + std::to_string(pt(out, l->pnt)) + ",#" + std::to_string(vec(out, l->dir)) + ")");
        if (const auto *c = dynamic_cast<const CircleCurve *>(g))
            return emit(out, "IfcCircle(#" + std::to_string(axis2(out, c->f)) + "," + ifc_real(c->r) + ")");
        if (const auto *e = dynamic_cast<const EllipseCurve *>(g))
            return emit(out, "IfcEllipse(#" + std::to_string(axis2(out, e->f)) + "," + ifc_real(e->a1) + "," +
                                 ifc_real(e->a2) + ")");
        if (const auto *b = dynamic_cast<const BSplineCurve *>(g))
            return bspline_curve(out, *b);
        if (const auto *p = dynamic_cast<const PolylineCurve *>(g))
            return polyline(out, p->pts);
        return 0; // no analytic IFC entity (hyperbola/parabola/composite/trimmed): see oriented_edge
    }

    long polyline(std::string &out, const std::vector<Vec3> &pts) {
        std::vector<long> ids;
        ids.reserve(pts.size());
        for (const auto &p : pts)
            ids.push_back(pt(out, p));
        return emit(out, "IfcPolyline(" + refs(ids) + ")");
    }

    // True for curve types with a faithful analytic IFC entity (so no approximation needed).
    static bool analytic_curve(const Curve *g) {
        return !g || dynamic_cast<const LineCurve *>(g) || dynamic_cast<const CircleCurve *>(g) ||
               dynamic_cast<const EllipseCurve *>(g) || dynamic_cast<const BSplineCurve *>(g) ||
               dynamic_cast<const PolylineCurve *>(g);
    }

    long oriented_edge(std::string &out, const OrientedEdgeN &oe) {
        const Curve *g = oe.geometry.get();
        long ec;
        if (analytic_curve(g)) {
            // analytic edge: emit the basis curve in its raw EDGE_CURVE sense; orientation stays on
            // the IfcOrientedEdge. (null/Line -> IfcLine through the raw endpoints.)
            long crv = g ? curve(out, g) : 0;
            if (!crv) {
                Vec3 d = oe.e_end - oe.e_start;
                double n = d.norm();
                Vec3 u = n ? Vec3{d.x / n, d.y / n, d.z / n} : Vec3{0, 0, 1};
                crv = emit(out, "IfcLine(#" + std::to_string(pt(out, oe.e_start)) + ",#" + std::to_string(vec(out, u)) +
                                    ")");
            }
            long v0 = vertex(out, oe.e_start), v1 = vertex(out, oe.e_end);
            ec = emit(out, "IfcEdgeCurve(#" + std::to_string(v0) + ",#" + std::to_string(v1) + ",#" +
                               std::to_string(crv) + "," + ifc_bool(oe.same_sense) + ")");
            ++stats_.edges_analytic;
            return emit(out, "IfcOrientedEdge(*,*,#" + std::to_string(ec) + "," + ifc_bool(oe.orientation) + ")");
        }
        // IFC has neither a hyperbola nor a parabola, but a spline of degree 2 is the very same curve.
        if (const std::optional<BSplineCurve> exact = ngeom::conic_as_spline(g, oe.e_start, oe.e_end)) {
            const long crv = bspline_curve(out, *exact);
            const long v0 = vertex(out, oe.e_start), v1 = vertex(out, oe.e_end);
            ec = emit(out, "IfcEdgeCurve(#" + std::to_string(v0) + ",#" + std::to_string(v1) + ",#" +
                               std::to_string(crv) + ",.T.)");
            ++stats_.edges_analytic;
            return emit(out, "IfcOrientedEdge(*,*,#" + std::to_string(ec) + "," + ifc_bool(oe.orientation) + ")");
        }
        // No analytic IFC entity (composite/trimmed/...): discretize the edge to a
        // faithful IfcPolyline (tolerance-bounded) with orientation BAKED IN â€” never a wrong straight
        // chord, never silently dropped. NOTHING LEFT BEHIND. The oriented endpoints + .T./.T. then
        // match the baked traversal.
        std::vector<Vec3> pts = oe.discretize(deflection_, angular_);
        if (pts.size() < 2) {
            pts = {oe.start, oe.end};
            ++stats_.edges_degenerate;
        } else {
            ++stats_.edges_polyline_approx;
        }
        long poly = polyline(out, pts);
        long v0 = vertex(out, oe.start), v1 = vertex(out, oe.end);
        ec = emit(out, "IfcEdgeCurve(#" + std::to_string(v0) + ",#" + std::to_string(v1) + ",#" + std::to_string(poly) +
                           ",.T.)");
        return emit(out, "IfcOrientedEdge(*,*,#" + std::to_string(ec) + ",.T.)");
    }

    long loop(std::string &out, const LoopN &lp) {
        if (lp.is_poly) {
            std::vector<long> pts;
            pts.reserve(lp.polygon.size());
            for (const auto &p : lp.polygon)
                pts.push_back(pt(out, p));
            if (pts.empty())
                return 0;
            return emit(out, "IfcPolyLoop(" + refs(pts) + ")");
        }
        std::vector<long> oe;
        oe.reserve(lp.edges.size());
        for (const auto &e : lp.edges)
            oe.push_back(oriented_edge(out, e));
        if (oe.empty())
            return 0;
        return emit(out, "IfcEdgeLoop(" + refs(oe) + ")");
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
        compact_knots(ngeom::complete_knots(s.Uu, s.nu, s.u_degree), uk, um);
        compact_knots(ngeom::complete_knots(s.Uv, s.nv, s.v_degree), vk, vm);
        std::string common = std::to_string(s.u_degree) + "," + std::to_string(s.v_degree) + "," + grid +
                             ",.UNSPECIFIED.," + ifc_bool(s.u_closed) + "," + ifc_bool(s.v_closed) + ",.F.," +
                             ilist(um) + "," + ilist(vm) + "," + rlist(uk) + "," + rlist(vk) + ",.UNSPECIFIED.";
        if (!s.weights.empty()) {
            std::string wgrid = "(";
            for (int iu = 0; iu < s.nu; ++iu) {
                if (iu)
                    wgrid += ",";
                std::vector<double> row(s.weights.begin() + iu * s.nv, s.weights.begin() + (iu + 1) * s.nv);
                wgrid += rlist(row);
            }
            wgrid += ")";
            return emit(out, "IfcRationalBSplineSurfaceWithKnots(" + common + "," + wgrid + ")");
        }
        return emit(out, "IfcBSplineSurfaceWithKnots(" + common + ")");
    }

    // A bare profile/basis curve as an IfcCurve: analytic when possible, else sampled to IfcPolyline
    // over its natural range (faithful, never dropped).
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

    // `fpts`: the ends of the face's edges; `between`: points of its curved edges, see points_between_ends.
    long surface(std::string &out, const Surface *s, const std::vector<Vec3> &fpts = {},
                 const std::vector<Vec3> &between = {}) {
        if (const auto *bs = dynamic_cast<const BSplineSurface *>(s))
            return bspline_surface(out, *bs);
        if (const auto *ex = dynamic_cast<const LinearExtrusionSurface *>(s)) {
            long crv = curve_or_polyline(out, ex->profile.get());
            if (!crv)
                return 0;
            long prof = emit(out, "IfcArbitraryOpenProfileDef(.CURVE.,$,#" + std::to_string(crv) + ")");
            long ed = dir(out, ex->dir);
            return emit(out, "IfcSurfaceOfLinearExtrusion(#" + std::to_string(prof) + ",$,#" + std::to_string(ed) +
                                 "," + ifc_real(ex->depth ? ex->depth : 1.0) + ")");
        }
        if (const auto *rv = dynamic_cast<const RevolutionSurface *>(s)) {
            long crv = curve_or_polyline(out, rv->profile.get());
            if (!crv)
                return 0;
            long prof = emit(out, "IfcArbitraryOpenProfileDef(.CURVE.,$,#" + std::to_string(crv) + ")");
            long ax = axis1(out, rv->axis_loc, rv->axis_dir);
            return emit(out, "IfcSurfaceOfRevolution(#" + std::to_string(prof) + ",$,#" + std::to_string(ax) + ")");
        }
        if (const auto *pl = dynamic_cast<const PlaneSurface *>(s))
            return emit(out, "IfcPlane(#" + std::to_string(axis2(out, pl->f)) + ")");
        if (const auto *cy = dynamic_cast<const CylinderSurface *>(s))
            return emit(out,
                        "IfcCylindricalSurface(#" + std::to_string(axis2(out, cy->f)) + "," + ifc_real(cy->r) + ")");
        if (const auto *co = dynamic_cast<const ConeSurface *>(s)) {
            // IFC4/IFC4X3 have NO conical-surface entity -> represent the cone losslessly as an
            // IfcSurfaceOfRevolution of its straight slant generator about the cone axis. The
            // generator must be a BOUNDED curve (IfcArbitraryOpenProfileDef.Curve is IfcBoundedCurve),
            // and the ng:: cone is unbounded â€” so size the slant segment to the face's axial extent
            // (project the face vertices onto the axis), with a margin. Generator local: along v,
            // radius r0 + v*tan(semi_angle), point (rr,0,v); axis = (f.o, f.z).
            double ta = std::tan(co->semi_angle);
            double vmin = -1.0, vmax = 1.0;
            if (!fpts.empty()) {
                vmin = 1e300;
                vmax = -1e300;
                for (const Vec3 &p : fpts) {
                    double v = co->f.z.dot(p - co->f.o); // axial coordinate
                    vmin = std::min(vmin, v);
                    vmax = std::max(vmax, v);
                }
                double pad = 0.05 * (vmax - vmin) + 1e-6;
                vmin -= pad;
                vmax += pad;
                // A cut's edge can rise far above its ends: the segment has to reach that far too, but not past the
                // tip.
                double low = vmin, high = vmax;
                for (const Vec3 &p : between) {
                    const double v = co->f.z.dot(p - co->f.o);
                    low = std::min(low, v);
                    high = std::max(high, v);
                }
                if (low < vmin || high > vmax) {
                    const double more = 0.05 * (high - low), tip = ta != 0.0 ? -co->r0 / ta : 0.0;
                    const bool above = ta != 0.0 && low >= tip, below = ta != 0.0 && high <= tip;
                    if (low < vmin)
                        vmin = above ? std::max(low - more, tip) : low - more;
                    if (high > vmax)
                        vmax = below ? std::min(high + more, tip) : high + more;
                }
            }
            Vec3 a = co->f.to_world(co->r0 + vmin * ta, 0.0, vmin);
            Vec3 b = co->f.to_world(co->r0 + vmax * ta, 0.0, vmax);
            long gen = polyline(out, {a, b}); // 2-pt bounded slant segment
            long prof = emit(out, "IfcArbitraryOpenProfileDef(.CURVE.,$,#" + std::to_string(gen) + ")");
            long ax = axis1(out, co->f.o, co->f.z);
            return emit(out, "IfcSurfaceOfRevolution(#" + std::to_string(prof) + ",$,#" + std::to_string(ax) + ")");
        }
        if (const auto *sp = dynamic_cast<const SphereSurface *>(s))
            return emit(out, "IfcSphericalSurface(#" + std::to_string(axis2(out, sp->f)) + "," + ifc_real(sp->r) + ")");
        if (const auto *to = dynamic_cast<const TorusSurface *>(s))
            return emit(out, "IfcToroidalSurface(#" + std::to_string(axis2(out, to->f)) + "," + ifc_real(to->R) + "," +
                                 ifc_real(to->r) + ")");
        return 0;
    }

    // Gather a face's boundary vertices (world, pre-instance-transform) â€” used to size unbounded
    // surfaces' generators (the cone-of-revolution) to the actual face extent.
    static void gather_loop_pts(const LoopN &lp, std::vector<Vec3> &out) {
        if (lp.is_poly) {
            out.insert(out.end(), lp.polygon.begin(), lp.polygon.end());
        } else {
            for (const auto &e : lp.edges) {
                out.push_back(e.e_start);
                out.push_back(e.e_end);
            }
        }
    }

    // Points between the ends of a cone's edges. A line lies between its ends, and a circle on a cone is level.
    std::vector<Vec3> points_between_ends(const FaceSurfaceN &fc) const {
        std::vector<Vec3> out;
        if (!dynamic_cast<const ConeSurface *>(fc.surface.get()))
            return out;
        for (const auto &b : fc.bounds) {
            if (!b.loop || b.loop->is_poly)
                continue;
            for (const auto &e : b.loop->edges) {
                const Curve *g = e.geometry.get();
                if (!g || dynamic_cast<const LineCurve *>(g) || dynamic_cast<const CircleCurve *>(g))
                    continue;
                const std::vector<Vec3> pts = e.discretize(0.0, 10.0 * PI / 180.0);
                out.insert(out.end(), pts.begin(), pts.end());
            }
        }
        return out;
    }

    long face(std::string &out, const FaceSurfaceN &fc) {
        ++stats_.faces_in;
        std::vector<Vec3> fpts;
        for (const auto &b : fc.bounds)
            if (b.loop)
                gather_loop_pts(*b.loop, fpts);
        long surf = fc.surface ? surface(out, fc.surface.get(), fpts, points_between_ends(fc)) : 0;
        if (!surf) {
            stats_.drop(fc.surface ? "surface:unrepresentable" : ngeom::LeftOutReasons::text(fc.left_out));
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
            const char *kw = (i == 0) ? "IfcFaceOuterBound" : "IfcFaceBound";
            bounds.push_back(emit(out, std::string(kw) + "(#" + std::to_string(lp) + "," +
                                           ifc_bool(fc.bounds[i].orientation) + ")"));
        }
        if (bounds.empty()) {
            stats_.drop("face:no-bounds");
            return 0;
        }
        ++stats_.faces_out;
        return emit(out, "IfcAdvancedFace(" + refs(bounds) + ",#" + std::to_string(surf) + "," +
                             ifc_bool(fc.same_sense) + ")");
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
};

// A valid 22-char IfcGloballyUniqueId (IFC base64 alphabet), deterministic from n. Distinct per n.
inline std::string ifc_guid(uint64_t n) {
    static const char *B = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$";
    uint64_t x = n * 0x9E3779B97F4A7C15ull + 0xD1B54A32D192ED03ull;
    std::string s;
    s.reserve(22);
    for (int i = 0; i < 22; ++i) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        // 22 base64 chars encode a 128-bit number: the FIRST char carries only 2 bits (must be 0..3),
        // the remaining 21 carry 6 bits each (21*6 + 2 = 128).
        s += B[(x >> 58) & (i == 0 ? 3u : 63u)];
    }
    return s;
}

// The number `ifc_guid` makes the k-th id of a solid from (its placements, a member's openings). Ids of one
// kind have the range [base, end): 1000 numbers for each solid, and what doesn't fit there (k >= 1000, or a
// solid whose numbers would pass `end`) is numbered from bit 63 on, which no other id reaches. Distinct for
// solid < 2^30 and k < 2^32, whichever thread asks.
inline constexpr uint64_t GUID_SOLIDS_END = 0xC0000000ull;   // the solids' and openings' own ids start at 0
inline constexpr uint64_t GUID_OPENING_RELS = 0xC0000000ull; // IfcRelVoidsElement
inline constexpr uint64_t GUID_MEMBER_RELS = 0xD0000000ull;  // MemberWriter's; the spatial tree's: 0xE0000000
inline uint64_t guid_number(uint64_t solid, uint64_t k, uint64_t base = 0, uint64_t end = GUID_SOLIDS_END) {
    const uint64_t n = base + solid * 1000u + k;
    if (k < 1000u && n < end)
        return n;
    return (1ull << 63) | (base ? 1ull << 62 : 0) | (solid << 32) | k;
}

// The bodies of a source that something was written of, by what it is.
struct BodyCounts {
    long solids_out = 0;    // with a solid
    long surfaces_out = 0;  // with an open surface, beside a solid too
    long surfaces_only = 0; // ... and without one: not in solids_out
    void count_body(bool solid, bool surface) {
        solids_out += solid;
        surfaces_out += surface;
        surfaces_only += surface && !solid;
    }
    void add_bodies(const BodyCounts &o) {
        solids_out += o.solids_out;
        surfaces_out += o.surfaces_out;
        surfaces_only += o.surfaces_only;
    }
    long bodies_out() const {
        return solids_out + surfaces_only;
    }
};

struct FileStats : BodyCounts {
    // The bodies of the source, less those that are written as surfaces and nothing else once the file is done: what
    // solids_out lacks of it is missing.
    long solids_in = 0;
    // Placed occurrences written (baked parts + mapped-instance references). Reported by the
    // STEP->STEP writer so shared-prototype instancing keeps the audit's placed-instance
    // semantics even though geometry is serialised once per prototype; 0 elsewhere.
    long instances_out = 0;
    double unit_scale = 1.0; // metres per file length-unit (declared in the IFC header)
    // IFC->STEP coverage: roots seen vs roots that yielded no resolvable B-rep (non-advanced-brep
    // geometry â€” extrusion/CSG/tessellated â€” which the analytic reader can't represent). Non-zero
    // skipped => the native path is INCOMPLETE; the caller falls back to OCC to avoid silent loss.
    long products_total = 0, products_skipped = 0;
    EmitStats geom;
    // The edges that are written as straight lines because their curves can't be read from the source, by why:
    // "curve:<type>", or "curve:damaged". No drop reasons: nothing is missing there.
    adacpp::step::StraightEdges edges_straightened;
};

} // namespace adacpp::ifc_emit
