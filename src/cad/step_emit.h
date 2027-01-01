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
#include <cstring>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../geom/neutral/ngeom_bspline.h"
#include "../geom/neutral/ngeom_curves.h"
#include "../geom/neutral/ngeom_outline.h" // has_arcs
#include "../geom/neutral/ngeom_surfaces.h"
#include "../geom/neutral/ngeom_topology.h"
#include "ifc_emit.h" // ifc_real, ifc_bool, compact_knots, EmitStats
#include "shell_nesting.h"
#include "shell_topology.h"
#include "solid_form.h"
#include "solid_transform.h" // revolve_as_sweep
#include "sweep_brep.h"

namespace adacpp::step_emit {

using namespace adacpp::ngeom;
using adacpp::ifc_emit::compact_knots;
using adacpp::ifc_emit::EmitStats;
using adacpp::ifc_emit::ifc_bool; // STEP .T./.F. is identical
using adacpp::ifc_emit::ifc_real; // STEP real format is identical

// Records are written in the order of the calls that write them, so no two of those stand in one expression: compilers
// evaluate its operands in different orders, and would number the records differently.
class StepBrepEmitter {
public:
    using Faces = std::vector<std::shared_ptr<FaceSurfaceN>>;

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
        stats_.shell_notes.clear(); // of a boolean's other operand, which isn't written either
        if (stats_.drop_reasons.empty())
            stats_.skip(why);
    }
    // The faces written by emit_faces_breps that have a colour of their own: their ids in the file.
    const std::vector<std::pair<long, const FaceSurfaceN *>> &styled_faces() const {
        return styled_faces_;
    }
    long emit_entity(std::string &out, const std::string &body) {
        return emit(out, body);
    }
    long alloc_id() {
        return ++nid_;
    }

    // Emit faces as B-reps whose faces share their edges (shell_topology.h), and return their ids; none if no face
    // can be written. Each closed shell is a MANIFOLD_SOLID_BREP, or a BREP_WITH_VOIDS if there are others in it.
    // Shells that don't close go into one MANIFOLD_SOLID_BREP together, counted in EmitStats::shell_notes, as is a
    // solid whose cavities can't be told from separate pieces. `name` is the SPF name of the breps.
    // `open_shells`: for faces that nobody calls closed. Every shell with a boundary is an OPEN_SHELL then, whose id
    // goes there, and no part of a solid.
    std::vector<long> emit_faces_breps(std::string &out, const Faces &faces, const std::string &name = "",
                                       std::vector<long> *open_shells = nullptr) {
        using brep_emit::ShellTopology;
        using Shell = ShellTopology::Shell;
        if (!placement_holds(faces))
            return {};
        const ShellTopology topology(faces);
        const auto [ids, kept] = write_faces(out, faces, topology);
        const std::vector<Shell> shells = topology.shells(kept);
        std::vector<const Shell *> closed;
        std::vector<const Shell *> bounded; // with a boundary, for `open_shells`
        std::vector<int> open_faces;
        std::optional<Shell::State> worst; // counted once for a solid
        for (const Shell &s : shells) {
            if (open_shells && s.ends) {
                bounded.push_back(&s);
                worst = std::max(worst, fault_of_open(s));
                continue;
            }
            if (s.closes())
                closed.push_back(&s);
            else
                open_faces.insert(open_faces.end(), s.faces.begin(), s.faces.end());
            if (s.state != Shell::State::Closed && (!worst || s.state > *worst))
                worst = s.state;
        }
        note(worst);
        const bool some_open = !open_faces.empty();
        std::vector<brep_emit::Nesting> nesting(closed.size());
        if (shells.size() > 1)
            nesting = brep_emit::nest(faces, topology, closed);
        if (std::any_of(nesting.begin(), nesting.end(), [](const auto &s) { return s.unknown; }))
            ++stats_.shell_notes["shell:nesting-unknown"]; // it may be a cavity, and is written as a solid
        std::vector<std::vector<size_t>> cavities(closed.size());
        for (size_t s = 0; s < closed.size(); ++s)
            if (nesting[s].cavity_of >= 0)
                cavities[nesting[s].cavity_of].push_back(s);
        auto shell = [&, &ids = ids](const std::vector<int> &of, const char *kw = "CLOSED_SHELL") {
            std::vector<long> fids;
            fids.reserve(of.size());
            for (const int f : of)
                fids.push_back(ids[f]);
            return emit(out, std::string(kw) + "(''," + refs(fids) + ")");
        };
        std::vector<long> breps;
        for (size_t s = 0; s < closed.size(); ++s) {
            if (nesting[s].cavity_of >= 0)
                continue;
            if (some_open && !nesting[s].outwards) { // a cavity of what doesn't close
                open_faces.insert(open_faces.end(), closed[s]->faces.begin(), closed[s]->faces.end());
                for (const size_t c : cavities[s])
                    open_faces.insert(open_faces.end(), closed[c]->faces.begin(), closed[c]->faces.end());
                continue;
            }
            const std::string outer = "('" + name + "',#" + std::to_string(shell(closed[s]->faces));
            if (cavities[s].empty()) {
                breps.push_back(emit(out, "MANIFOLD_SOLID_BREP" + outer + ")"));
                continue;
            }
            std::vector<long> voids;
            for (const size_t c : cavities[s]) // the oriented shell looks into the cavity
                voids.push_back(emit(out, "ORIENTED_CLOSED_SHELL('',*,#" + std::to_string(shell(closed[c]->faces)) +
                                              "," + ifc_bool(!nesting[c].outwards) + ")"));
            breps.push_back(emit(out, "BREP_WITH_VOIDS" + outer + "," + refs(voids) + ")"));
        }
        if (!open_faces.empty()) {
            std::sort(open_faces.begin(), open_faces.end());
            breps.push_back(
                emit(out, "MANIFOLD_SOLID_BREP('" + name + "',#" + std::to_string(shell(open_faces)) + ")"));
        }
        if (open_shells)
            for (const Shell *s : bounded)
                open_shells->push_back(shell(s->faces, "OPEN_SHELL"));
        return breps;
    }
    // What was written of a body of faces.
    struct Bodies {
        std::vector<long> solids;
        long surface = 0; // the SHELL_BASED_SURFACE_MODEL of all its open shells
    };
    // The faces of a root. Those that its source calls closed are B-reps, as emit_faces_breps writes them, whether or
    // not they close. Of the others each open shell is an OPEN_SHELL, with the faces it has in the source, and faces
    // that aren't called anything are solids where they close, and open shells where they don't.
    Bodies emit_bodies(std::string &out, const Faces &faces, const std::vector<ShellN> &source_shells,
                       const std::string &name) {
        Bodies b;
        const auto closed = [](const ShellN &s) { return s.called == ShellN::Called::Closed; };
        if (std::all_of(source_shells.begin(), source_shells.end(), closed)) {
            b.solids = emit_faces_breps(out, faces, name);
            return b;
        }
        if (!placement_holds(faces))
            return b;
        Faces rest, called_closed, unnamed, open;
        std::vector<size_t> ends; // of each open shell in `open`
        auto add = [&](Faces &to, size_t from, size_t end) {
            to.insert(to.end(), faces.begin() + from, faces.begin() + end);
        };
        size_t at = 0;
        for (const ShellN &s : source_shells) {
            if (closed(s) || !s.count)
                continue;
            const size_t end = s.first + s.count;
            add(called_closed, at, s.first);
            add(rest, at, s.first);
            const bool is_open = s.called == ShellN::Called::Open;
            add(is_open ? open : unnamed, s.first, end);
            if (is_open)
                ends.push_back(open.size());
            else
                add(rest, s.first, end);
            at = end;
        }
        add(called_closed, at, faces.size());
        add(rest, at, faces.size());
        std::vector<long> shells;
        if (unnamed.empty() || called_closed.empty() || all_closes(rest)) { // one may be a cavity of the other
            if (!rest.empty())
                b.solids = emit_faces_breps(out, rest, name, called_closed.empty() ? &shells : nullptr);
        } else {
            b.solids = emit_faces_breps(out, called_closed, name);
            for (const long id : emit_faces_breps(out, unnamed, name, &shells))
                b.solids.push_back(id);
        }
        if (!open.empty())
            emit_open_shells(out, open, ends, shells);
        if (!shells.empty())
            b.surface = emit(out, "SHELL_BASED_SURFACE_MODEL('" + name + "'," + refs(shells) + ")");
        return b;
    }
    // The same as one item, for a boolean's operand: the union of the B-reps if there are several. 0 if none.
    long emit_faces_brep(std::string &out, const std::vector<std::shared_ptr<FaceSurfaceN>> &faces) {
        const std::vector<long> breps = emit_faces_breps(out, faces);
        long all = breps.empty() ? 0 : breps[0];
        for (size_t i = 1; i < breps.size(); ++i)
            all =
                emit(out, "BOOLEAN_RESULT('',.UNION.,#" + std::to_string(all) + ",#" + std::to_string(breps[i]) + ")");
        return all;
    }

    // Emit an extruded-area solid as its definition -> EXTRUDED_AREA_SOLID id (0 on failure). The instance
    // transform is baked into the Position (world frame = tf_ o ex.frame); the 2D profile points + the local extrude
    // direction are emitted relative to Position, matching the ng:: extrusion tessellation. A mirror or a
    // scale, which no Position carries, goes into the definition; any other placement gives a B-rep. The profile is
    // the form IFC has, which few readers of STEP know: emit_extrusion_brep writes what all of them read. A curved
    // outline becomes a polygon here.
    long emit_extrusion(std::string &out, const ExtrusionN &ex, const std::string &name = "") {
        if (!placement_.similar) {
            const char *why = nullptr;
            const long brep = emit_extrusion_brep(out, ex, name, why);
            return why && !brep ? emit_extrusion_swept(out, ex, name) : brep;
        }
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
    // any other placement the solid is no solid of revolution, and gives the B-rep of its profile's sweep round
    // the axis. `brep_out` as in emit_sweep.
    long emit_revolve(std::string &out, const RevolveN &rv, const std::string &name = "", bool *brep_out = nullptr) {
        if (!placement_.similar) {
            const std::shared_ptr<SweepN> sw = solid_transform::revolve_as_sweep(rv);
            return sw ? emit_sweep(out, *sw, name, brep_out) : 0;
        }
        const long prof = area_profile(out, rv.profile.get());
        if (!prof)
            return 0;
        const long pos = position(out, rv.frame);
        // A mirror turns the sense of a rotation, which an axis pointing the other way turns back.
        const Vec3 axis = placement_.mirrored ? opposite(local_dir(rv.axis_dir)) : rv.axis_dir;
        const long along = dir_raw(out, axis), from = pt_raw(out, local_pt(rv.axis_origin)); // local to Position
        const long ax = emit(out, "AXIS1_PLACEMENT('',#" + std::to_string(from) + ",#" + std::to_string(along) + ")");
        return emit(out, "REVOLVED_AREA_SOLID('" + name + "',#" + std::to_string(prof) + ",#" + std::to_string(pos) +
                             ",#" + std::to_string(ax) + "," + ifc_real(brep_emit::revolve_angle(rv)) + ")");
    }

    // A disk/annulus swept along a directrix -> SWEPT_DISK_SOLID (radius recovered from the arcs
    // of the profile; directrix = origin[] baked to world via frame o tf). Matches the ng:: swept-disk.
    long emit_swept_disk(std::string &out, const SweepN &sw, const std::string &name = "") {
        if (sw.origin.size() < 2 || !sw.profile || sw.profile->bounds.empty() || !sw.profile->bounds[0].loop)
            return 0;
        if (!placement_.similar) // a disk no more: the caller's B-rep takes any placement
            return 0;
        // Any other section returns 0, and the caller falls back to the exact B-rep.
        const auto disk = brep_emit::swept_disk(sw, deflection_, angular_, false);
        if (!disk)
            return 0;
        std::vector<long> dids;
        dids.reserve(sw.origin.size());
        for (const Vec3 &o : sw.origin)
            dids.push_back(pt_raw(out, tp(sw.frame.to_world(o.x, o.y, o.z))));
        long directrix = emit(out, "POLYLINE(''," + refs(dids) + ")");
        // The start and end parameters are mandatory here, unlike in IFC: a polyline of n points runs from 0 to n - 1.
        std::string inner_s = disk->inner > 1e-9 ? ifc_real(disk->inner * placement_.scale) : "$";
        return emit(out, "SWEPT_DISK_SOLID('" + name + "',#" + std::to_string(directrix) + "," +
                             ifc_real(disk->radius * placement_.scale) + "," + inner_s + ",0.," +
                             ifc_real(static_cast<double>(dids.size() - 1)) + ")");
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
        if (sw.curves_as_polygons || sw.disk_radius > 0 || ngeom::has_arcs(*sw.profile))
            curves_as_polygons_ = true;
        stats_.sweeps_faceted += s.by_chords;
        if (brep_out)
            *brep_out = true;
        return emit_sweep_brep(out, s, name);
    }

    // A sphere -> CSG_SOLID over a SPHERE primitive (centre baked to world).
    long emit_sphere(std::string &out, const SphereN &sp, const std::string &name = "") {
        const long sph = emit_sphere_primitive(out, sp);
        return sph ? emit(out, "CSG_SOLID('" + name + "',#" + std::to_string(sph) + ")") : 0;
    }
    long emit_sphere_primitive(std::string &out, const SphereN &sp) {
        if (!placement_.similar) { // an ellipsoid
            stats_.skip("sphere:non-uniform-placement");
            return 0;
        }
        long ctr = pt_raw(out, tp(sp.frame.o));
        return emit(out, "SPHERE(''," + ifc_real(sp.radius * placement_.scale) + ",#" + std::to_string(ctr) + ")");
    }

    // ng::BooleanN -> BOOLEAN_RESULT('',op,#first,#second). Operands keep their analytic STEP form (the
    // CSG tree is preserved, not evaluated); a kernel-equipped consumer evaluates it.
    long emit_boolean(std::string &out, const BooleanN &bn) {
        return ngeom::fold_boolean(
            bn, [&](const ngeom::SolidItemN &it) { return brep_emit::emit_operand(*this, out, it); },
            [&](const BooleanN &of, long a, long b) -> long {
                if (!a || !b)
                    return 0;
                const char *op = of.op == 1 ? "UNION" : of.op == 2 ? "INTERSECTION" : "DIFFERENCE";
                return emit(out, "BOOLEAN_RESULT('',." + std::string(op) + ".,#" + std::to_string(a) + ",#" +
                                     std::to_string(b) + ")");
            });
    }

    // True if the baked transform is a rotation and a move (orthonormal axes, right-handed), which is all an
    // AXIS2_PLACEMENT_3D carries. The same test as instance_tf_rigid (brep_file_convert.h).
    bool tf_rigid() const {
        return placement_.similar && !placement_.mirrored && placement_.scale == 1.0;
    }

    // An extrusion under any placement, as the closed B-rep of a sweep along its one straight step: the faces come
    // from the placed outlines, and face outwards whatever the placement's hand (sweep_brep.h). They are exact: planes,
    // and cylinders or surfaces of linear extrusion where an outline is curved. 0, with the reason in `why` and nothing
    // written, if the outlines have another kind of curve or bound no area; the caller counts it. With a reason as well
    // as an id, the outlines touch themselves: the faces are exact, but the solid may not pass as valid. A void without
    // an outline is counted here as in area_profile, and `why` stays null.
    long emit_extrusion_brep(std::string &out, const ExtrusionN &ex, const std::string &name, const char *&why) {
        why = nullptr;
        std::vector<brep_emit::Outline> outlines;
        for (size_t i = 0; ex.profile && i < ex.profile->bounds.size(); ++i) {
            const LoopN *loop = ex.profile->bounds[i].loop.get();
            brep_emit::ExactOutline o = loop ? brep_emit::exact_outline(*loop) : brep_emit::ExactOutline{};
            if (o.outline.empty()) {
                if (o.reason && std::string(o.reason) != "degenerate-profile") {
                    why = o.reason;
                    return 0;
                }
                if (i == 0)
                    break;
                stats_.skip("profile:void-not-written");
                return 0;
            }
            outlines.push_back(std::move(o.outline));
        }
        if (outlines.empty()) {
            why = "degenerate-profile";
            return 0;
        }
        const brep_emit::OutlineFault fault = brep_emit::outline_fault(outlines);
        why = fault.reason;
        if (!fault.area)
            return 0;
        SweepN sw;
        sw.frame = ex.frame;
        sw.origin = {Vec3{0, 0, 0}, ex.direction * ex.depth};
        sw.dir_x.assign(2, Vec3{1, 0, 0});
        sw.dir_y.assign(2, Vec3{0, 1, 0});
        const brep_emit::SweepBrep s = brep_emit::sweep_brep(sw, tf_, std::move(outlines));
        if (s.faces.empty()) {
            why = s.reason ? s.reason : "sweep:no-faces";
            if (const char *colon = std::strchr(why, ':'))
                why = colon + 1;
            return 0;
        }
        return emit_sweep_brep(out, s, name);
    }
    // The same for what emit_extrusion_brep refuses: its outlines as polygons, whatever they bound.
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

    // Whether anything written since the last call, an operand of a boolean too, has a polygon for an outline that is
    // curved in the source.
    bool take_curves_as_polygons() {
        return std::exchange(curves_as_polygons_, false);
    }

    // Whether emit_extrusion writes a definition under this placement.
    bool places_definitions() const {
        return placement_.similar;
    }

private:
    template <class Emitter> friend long brep_emit::emit_operand(Emitter &, std::string &, const ngeom::SolidItemN &);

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
    bool curves_as_polygons_ = false; // see take_curves_as_polygons
    EmitStats stats_;
    std::vector<std::pair<long, const FaceSurfaceN *>> styled_faces_;

    // The ids of what one solid's faces share, by its index in the ShellTopology; 0: not written yet.
    struct Written {
        std::vector<long> points, vertices, edges;
    };

    // Whether every surface stays of its kind under the placement; if not, that is counted.
    bool placement_holds(const Faces &faces) {
        if (!placement_.similar)
            for (const auto &fc : faces)
                if (fc && fc->surface && !surface_keeps_kind(fc->surface.get())) {
                    stats_.skip("brep:non-uniform-placement");
                    return false;
                }
        return true;
    }
    // The faces of `topology`: the id of each, 0 for one that can't be written, and which of them are.
    std::pair<std::vector<long>, std::vector<char>> write_faces(std::string &out, const Faces &faces,
                                                                const brep_emit::ShellTopology &topology) {
        Written written;
        written.points.assign(topology.vertices().size(), 0);
        written.vertices.assign(topology.vertices().size(), 0);
        written.edges.assign(topology.edges().size(), 0);
        std::vector<long> ids(faces.size(), 0);
        std::vector<char> kept(faces.size(), 0);
        for (size_t f = 0; f < faces.size(); ++f) {
            ids[f] = faces[f] ? face(out, *faces[f], f, topology, written) : 0;
            kept[f] = ids[f] != 0;
            if (kept[f] && faces[f]->has_color)
                styled_faces_.emplace_back(ids[f], faces[f].get());
        }
        return {std::move(ids), std::move(kept)};
    }
    using ShellState = brep_emit::ShellTopology::Shell::State;
    void note(const std::optional<ShellState> &fault) {
        if (fault)
            ++stats_.shell_notes[*fault == ShellState::Overused ? "shell:edge-of-more-than-two-faces"
                                 : *fault == ShellState::Open   ? "shell:open"
                                                                : "shell:faces-turned-against-each-other"];
    }
    // What is wrong with a shell that may be open: not that it is.
    static std::optional<ShellState> fault_of_open(const brep_emit::ShellTopology::Shell &s) {
        if (s.state == ShellState::Overused)
            return s.state;
        const bool turned = std::any_of(s.turned.begin(), s.turned.end(), [](char t) { return t != 0; });
        return turned ? std::optional(ShellState::Turned) : std::nullopt;
    }
    static std::optional<ShellState> worst_fault(const std::vector<brep_emit::ShellTopology::Shell> &shells) {
        std::optional<ShellState> worst;
        for (const auto &s : shells)
            worst = std::max(worst, fault_of_open(s));
        return worst;
    }
    static bool all_closes(const Faces &faces) {
        std::vector<char> there(faces.size());
        std::transform(faces.begin(), faces.end(), there.begin(), [](const auto &f) { return f != nullptr; });
        const auto shells = brep_emit::ShellTopology(faces).shells(there);
        return std::all_of(shells.begin(), shells.end(), [](const auto &s) { return s.closes(); });
    }
    // The open shells of a source, one after the other in `faces`, up to `ends`. They share the edges they meet in.
    void emit_open_shells(std::string &out, const Faces &faces, const std::vector<size_t> &ends,
                          std::vector<long> &shells) {
        const brep_emit::ShellTopology topology(faces);
        const auto [ids, kept] = write_faces(out, faces, topology);
        std::optional<ShellState> fault = worst_fault(topology.shells(kept));
        if (fault && ends.size() > 1) { // an edge where shells meet is no fault of any of them
            fault.reset();
            size_t from = 0;
            for (const size_t end : ends) {
                const Faces own(faces.begin() + from, faces.begin() + end);
                const std::vector<char> own_kept(kept.begin() + from, kept.begin() + end);
                fault = std::max(fault, worst_fault(brep_emit::ShellTopology(own).shells(own_kept)));
                from = end;
            }
        }
        note(fault);
        size_t f = 0;
        for (const size_t end : ends) {
            std::vector<long> of;
            for (; f < end; ++f)
                if (ids[f])
                    of.push_back(ids[f]);
            if (!of.empty())
                shells.push_back(emit(out, "OPEN_SHELL(''," + refs(of) + ")"));
        }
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
        const long x = dir_raw(out, wx), z = dir_raw(out, wz), o = pt_raw(out, wo);
        return emit(out, "AXIS2_PLACEMENT_3D('',#" + std::to_string(o) + ",#" + std::to_string(z) + ",#" +
                             std::to_string(x) + ")");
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
        if (profile && ngeom::has_arcs(*profile))
            curves_as_polygons_ = true;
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
    // The same of a hyperbola. Its point at u is the centre + p cosh u + q sinh u; the image has its vertex where that
    // is square to the curve.
    long hyperbola(std::string &out, const HyperbolaCurve &h) {
        Vec3 p = linear(h.f.x) * h.sa, q = linear(h.f.y) * h.si;
        if (!placement_.similar) {
            const double u = 0.5 * std::atanh(-2.0 * p.dot(q) / (p.dot(p) + q.dot(q)));
            const Vec3 a = p * std::cosh(u) + q * std::sinh(u), b = p * std::sinh(u) + q * std::cosh(u);
            p = a;
            q = b;
        }
        return emit(out, "HYPERBOLA('',#" + std::to_string(axis2_along(out, tp(h.f.o), p, q)) + "," +
                             ifc_real(p.norm()) + "," + ifc_real(q.norm()) + ")");
    }
    // And of a parabola, whose point at u is the vertex + p u^2 + q u.
    long parabola(std::string &out, const ParabolaCurve &c) {
        const Vec3 p = linear(c.f.x) * c.fd;
        Vec3 q = linear(c.f.y) * (2.0 * c.fd), vertex = tp(c.f.o);
        if (!placement_.similar) {
            const double u = -0.5 * p.dot(q) / p.dot(p);
            vertex = vertex + p * (u * u) + q * u;
            q = q + p * (2.0 * u);
        }
        return emit(out, "PARABOLA('',#" + std::to_string(axis2_along(out, vertex, p, q)) + "," +
                             ifc_real(0.25 * q.dot(q) / p.norm()) + ")");
    }
    // A placement with its x along p and its y along q, which is square to it. All of them are in the file's space.
    long axis2_along(std::string &out, const Vec3 &at, const Vec3 &p, const Vec3 &q) {
        const long o = pt_raw(out, at), z = dir_raw(out, p.cross(q).normalized()), x = dir_raw(out, p.normalized());
        return emit(out, "AXIS2_PLACEMENT_3D('',#" + std::to_string(o) + ",#" + std::to_string(z) + ",#" +
                             std::to_string(x) + ")");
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
        std::vector<long> curves; // of the edges
        for (const SweepBrep::Edge &e : s.edges) {
            long curve = 0;
            if (e.kind == SweepBrep::EdgeKind::Circle) {
                curve = emit(out, "CIRCLE(''," + ref(axis2_raw(e.f)) + "," + ifc_real(e.r) + ")");
            } else if (e.kind == SweepBrep::EdgeKind::Ellipse) {
                curve =
                    emit(out, "ELLIPSE(''," + ref(axis2_raw(e.f)) + "," + ifc_real(e.r) + "," + ifc_real(e.r2) + ")");
            } else if (e.kind == SweepBrep::EdgeKind::Curve) {
                curve = bspline_curve(out, s.curves[e.curve], true);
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
            curves.push_back(curve);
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
            } else if (f.kind == SweepBrep::FaceKind::Extruded) {
                const long d = dir_raw(out, f.along.normalized());
                const long v = emit(out, "VECTOR(''," + ref(d) + "," + ifc_real(f.along.norm()) + ")");
                surface = emit(out, "SURFACE_OF_LINEAR_EXTRUSION(''," + ref(curves[f.swept]) + "," + ref(v) + ")");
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
                    oriented.push_back(oriented_edge(out, edges[edge], forward));
                const long id = emit(out, "EDGE_LOOP(''," + refs(oriented) + ")");
                bounds.push_back(
                    emit(out, (bounds.empty() ? "FACE_OUTER_BOUND(''," : "FACE_BOUND('',") + ref(id) + ",.T.)"));
            }
            faces.push_back(emit(out, "ADVANCED_FACE(''," + refs(bounds) + "," + ref(surface) + "," +
                                          ifc_bool(f.same_sense) + ")"));
            ++stats_.faces_out;
        }
        // A path that closes has no ends to join the section's outlines: each hole is a cavity, whose faces look
        // into it. The outer outline comes first.
        const std::vector<std::vector<int>> shells = brep_emit::connected_faces(s);
        std::vector<long> ids;
        for (const std::vector<int> &of : shells) {
            std::vector<long> fids;
            fids.reserve(of.size());
            for (const int f : of)
                fids.push_back(faces[f]);
            ids.push_back(emit(out, "CLOSED_SHELL(''," + refs(fids) + ")"));
        }
        const std::string outer = "('" + name + "'," + ref(ids[0]);
        if (ids.size() == 1)
            return emit(out, "MANIFOLD_SOLID_BREP" + outer + ")");
        for (size_t i = 1; i < ids.size(); ++i)
            ids[i] = emit(out, "ORIENTED_CLOSED_SHELL('',*," + ref(ids[i]) + ",.T.)");
        ids.erase(ids.begin());
        return emit(out, "BREP_WITH_VOIDS" + outer + "," + refs(ids) + ")");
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
    long vertex(std::string &out, int v, const brep_emit::ShellTopology &topology, Written &written) {
        long &id = written.vertices[v];
        if (!id) {
            written.points[v] = pt(out, topology.vertices()[v]);
            id = emit(out, "VERTEX_POINT('',#" + std::to_string(written.points[v]) + ")");
        }
        return id;
    }
    long axis2(std::string &out, const Frame &f) {
        long loc = pt(out, f.o), ax = dir(out, f.z), rf = dir(out, f.x);
        return emit(out, "AXIS2_PLACEMENT_3D('',#" + std::to_string(loc) + ",#" + std::to_string(ax) + ",#" +
                             std::to_string(rf) + ")");
    }
    long axis1(std::string &out, const Vec3 &loc, const Vec3 &axis) {
        const long z = dir(out, axis), o = pt(out, loc);
        return emit(out, "AXIS1_PLACEMENT('',#" + std::to_string(o) + ",#" + std::to_string(z) + ")");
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
    long bspline_curve(std::string &out, const BSplineCurve &c, bool placed = false) { // `placed`: tf_ is in its points
        std::vector<long> cps;
        cps.reserve(c.ctrl.size());
        for (const auto &p : c.ctrl)
            cps.push_back(placed ? pt_raw(out, p) : pt(out, p));
        std::vector<double> knots;
        std::vector<int> mults;
        compact_knots(ngeom::complete_knots(c.U, c.ctrl.size(), c.degree), knots, mults);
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
        if (const auto *h = dynamic_cast<const HyperbolaCurve *>(g))
            return hyperbola(out, *h);
        if (const auto *p = dynamic_cast<const ParabolaCurve *>(g))
            return parabola(out, *p);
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
               dynamic_cast<const PolylineCurve *>(g) || dynamic_cast<const HyperbolaCurve *>(g) ||
               dynamic_cast<const ParabolaCurve *>(g);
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
    long line(std::string &out, long at, const Vec3 &along) { // `at`: the id of a point on it
        const long d = dir(out, along);
        const long v = emit(out, "VECTOR('',#" + std::to_string(d) + ",1.)");
        return emit(out, "LINE('',#" + std::to_string(at) + ",#" + std::to_string(v) + ")");
    }
    // The one EDGE_CURVE of an edge, for every face that uses it.
    long edge_curve(std::string &out, int e, const brep_emit::ShellTopology &topology, Written &written) {
        long &id = written.edges[e];
        if (id)
            return id;
        const brep_emit::ShellTopology::Edge &edge = topology.edges()[e];
        const OrientedEdgeN *oe = edge.source;
        const Curve *g = oe ? oe->geometry.get() : nullptr;
        const long v0 = vertex(out, edge.v0, topology, written), v1 = vertex(out, edge.v1, topology, written);
        long crv = 0;
        bool same_sense = true;
        if (!g) {
            crv = line(out, written.points[edge.v0],
                       (topology.vertices()[edge.v1] - topology.vertices()[edge.v0]).normalized());
            ++stats_.edges_analytic;
        } else if (analytic_curve(g)) {
            crv = curve(out, g);
            same_sense = oe->same_sense;
            ++stats_.edges_analytic;
        } else { // from e_start to e_end, whichever way the first face runs along it
            OrientedEdgeN along = *oe;
            along.orientation = true;
            along.start = oe->e_start;
            along.end = oe->e_end;
            std::vector<Vec3> pts = along.discretize(deflection_, angular_);
            if (pts.size() < 2) {
                pts = {oe->e_start, oe->e_end};
                ++stats_.edges_degenerate;
            } else {
                ++stats_.edges_polyline_approx;
            }
            crv = polyline(out, pts);
        }
        id = emit(out, "EDGE_CURVE('',#" + std::to_string(v0) + ",#" + std::to_string(v1) + ",#" + std::to_string(crv) +
                           "," + ifc_bool(same_sense) + ")");
        return id;
    }
    long oriented_edge(std::string &out, long edge, bool forward) {
        return emit(out, "ORIENTED_EDGE('',*,*,#" + std::to_string(edge) + "," + ifc_bool(forward) + ")");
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
    // The face `f` of `topology`; 0, with the reason counted, if it can't be written.
    long face(std::string &out, const FaceSurfaceN &fc, size_t f, const brep_emit::ShellTopology &topology,
              Written &written) {
        ++stats_.faces_in;
        const long surf = fc.surface ? surface(out, fc.surface.get()) : 0;
        if (!surf) {
            stats_.drop(fc.surface ? "surface:unrepresentable" : ngeom::LeftOutReasons::text(fc.left_out));
            return 0;
        }
        const bool closed = brep_emit::closed_surface(fc.surface.get());
        std::vector<long> bounds;
        for (size_t i = 0; i < fc.bounds.size(); ++i) {
            // A null/empty INNER (hole) bound must not sink the whole face: a 0-edge hole loop
            // bounds nothing, so skip it and keep the face's real (outer) geometry. Only a
            // missing/empty OUTER bound (i == 0) leaves the face with no boundary at all, which only a
            // closed surface can do without.
            const auto [begin, end] = topology.loop(f, i);
            if (begin == end) {
                if (i == 0 && !closed) {
                    stats_.drop(fc.bounds[i].loop ? "loop:empty" : "loop:null");
                    return 0;
                }
                continue;
            }
            std::vector<long> oe;
            oe.reserve(end - begin);
            for (auto u = begin; u != end; ++u)
                oe.push_back(oriented_edge(out, edge_curve(out, u->edge, topology, written), u->forward));
            const long lp = emit(out, "EDGE_LOOP(''," + refs(oe) + ")");
            // a mirror turns every loop the other way about its face's normal
            const char *kw = (i == 0) ? "FACE_OUTER_BOUND" : "FACE_BOUND";
            bounds.push_back(emit(out, std::string(kw) + "('',#" + std::to_string(lp) + "," +
                                           ifc_bool(fc.bounds[i].orientation != placement_.mirrored) + ")"));
        }
        if (bounds.empty() && closed) { // all of the surface: bounded by a vertex on it
            const long p = pt(out, fc.surface->point(0.0, dynamic_cast<const SphereSurface *>(fc.surface.get())
                                                              ? -0.5 * PI // where the parameters have their pole
                                                              : 0.0));
            const long v = emit(out, "VERTEX_POINT('',#" + std::to_string(p) + ")");
            const long lp = emit(out, "VERTEX_LOOP('',#" + std::to_string(v) + ")");
            bounds.push_back(emit(out, "FACE_BOUND('',#" + std::to_string(lp) + ",.T.)"));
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
