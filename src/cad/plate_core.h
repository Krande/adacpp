// In-memory partition state of one plate for the hex-sweep partitioner: the plate's cells as OCC
// solids under stable integer ids, with a face -> cells table for the face neighbours. There is no
// global model and no tag map: an operation touches one cell and its face neighbours only, so its
// cost does not grow with the number of cells in the plate.
//
//   - split_cell: a cell is split by section faces (a plane clipped to the cell, or a bounded
//     rectangle), together with its face neighbours, which take the imprint of the new edges. The
//     general fuse is checked before it is adopted: the volume is kept (relative tolerance), no
//     piece is empty or inverted, the cell really falls apart, and no piece is a sliver;
//   - general_fuse: the plain general fuse of shapes, with the images of each argument, for
//     callers that keep their own bookkeeping (the imprint of neighbour cells);
//   - replace: adopt the images of a general fuse. A cell whose image is one shape keeps its id;
//     the pieces of a split cell get new ids, from the highest id left, in the order of the
//     arguments: the ids follow the same rule as a modelling kernel that preserves the numbering of
//     unsplit entities, so a caller that visits cells in id order visits them in the same order.
#pragma once

#include "sweep_cut.h"

#include <BRepAlgoAPI_BuilderAlgo.hxx>
#include <BRepLib.hxx>
#include <BRep_TEdge.hxx>
#include <BRep_TFace.hxx>
#include <BRep_TVertex.hxx>
#include <BRepBuilderAPI_MakeFace.hxx>
#include <BRepBuilderAPI_MakePolygon.hxx>
#include <BRepBuilderAPI_MakeVertex.hxx>
#include <NCollection_DataMap.hxx>
#include <TopTools_ShapeMapHasher.hxx>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <string>
#include <vector>

namespace adacpp::platecore {

using sweepcut::read_brep;
using sweepcut::volume_of;
using sweepcut::write_brep;

// Bounding box (xmin, ymin, zmin, xmax, ymax, zmax), with the shape tolerances, no triangulation.
inline std::array<double, 6> bbox_of(const TopoDS_Shape &s) {
    Bnd_Box b;
    BRepBndLib::Add(s, b, Standard_False);
    std::array<double, 6> o{0, 0, 0, 0, 0, 0};
    if (!b.IsVoid())
        b.Get(o[0], o[1], o[2], o[3], o[4], o[5]);
    return o;
}

inline std::array<double, 3> centroid_of(const TopoDS_Shape &s) {
    GProp_GProps p;
    if (s.ShapeType() == TopAbs_FACE)
        BRepGProp::SurfaceProperties(s, p);
    else
        BRepGProp::VolumeProperties(s, p);
    gp_Pnt c = p.CentreOfMass();
    return {c.X(), c.Y(), c.Z()};
}

inline double area_of(const TopoDS_Shape &s) {
    GProp_GProps p;
    BRepGProp::SurfaceProperties(s, p);
    return p.Mass();
}

// A cheap validity test of a cell: every edge used an even number of times by its boundary faces (each use in a
// face's wires counts: a seam twice). An edge used an odd number of times is a free edge of the shell: a general
// fuse can return pieces with open shells whose volume still looks right, and every later boolean on such a piece
// loses volume or inverts. Degenerate faces and edges used four times occur in healthy bodies and are allowed.
inline bool shell_closed(const TopoDS_Shape &s) {
    NCollection_DataMap<TopoDS_Shape, int, TopTools_ShapeMapHasher> uses, fuse;
    TopTools_IndexedMapOfShape fm;
    TopExp::MapShapes(s, TopAbs_FACE, fm);
    // (the combined boundary: a face the solid uses twice - an inner face, both sides - is not on it)
    for (TopExp_Explorer x(s, TopAbs_FACE); x.More(); x.Next()) {
        // (an INTERNAL face, one use, is not on it either)
        const int k =
            (x.Current().Orientation() == TopAbs_INTERNAL || x.Current().Orientation() == TopAbs_EXTERNAL) ? 2 : 1;
        int *c = fuse.ChangeSeek(x.Current());
        if (c)
            *c += k;
        else
            fuse.Bind(x.Current(), k);
    }
    for (int i = 1; i <= fm.Extent(); ++i) {
        if (fuse.Find(fm(i)) % 2 == 0)
            continue;
        for (TopExp_Explorer x(fm(i), TopAbs_EDGE); x.More(); x.Next()) { // (a seam counts twice)
            if (x.Current().Orientation() == TopAbs_INTERNAL || x.Current().Orientation() == TopAbs_EXTERNAL)
                continue; // (an edge inside the face bounds nothing)
            int *c = uses.ChangeSeek(x.Current());
            if (c)
                ++*c;
            else
                uses.Bind(x.Current(), 1);
        }
    }
    for (NCollection_DataMap<TopoDS_Shape, int, TopTools_ShapeMapHasher>::Iterator it(uses); it.More(); it.Next())
        if (it.Value() % 2)
            return false;
    return true;
}

// The largest tolerance of a vertex, edge or face of the shape. Booleans with a fuzzy value leave tolerances
// behind that are far larger than the geometry needs; a later boolean treats everything within such a tolerance
// as coincident and loses or misplaces pieces without reporting an error.
inline double max_tolerance(const TopoDS_Shape &s) {
    double t = 0.0;
    for (TopExp_Explorer x(s, TopAbs_VERTEX); x.More(); x.Next())
        t = std::max(t, BRep_Tool::Tolerance(TopoDS::Vertex(x.Current())));
    for (TopExp_Explorer x(s, TopAbs_EDGE); x.More(); x.Next())
        t = std::max(t, BRep_Tool::Tolerance(TopoDS::Edge(x.Current())));
    for (TopExp_Explorer x(s, TopAbs_FACE); x.More(); x.Next())
        t = std::max(t, BRep_Tool::Tolerance(TopoDS::Face(x.Current())));
    return t;
}

// A copy of the shape with its tolerances recomputed from the geometry: every tolerance is set to `tmin`, then
// the edges get what their curves need (SameParameter) and the vertices and faces what covers their edges
// (UpdateTolerances). `valid` tells whether the copy passes BRepCheck; the caller keeps the original otherwise.
inline TopoDS_Shape tighten_tolerance(const TopoDS_Shape &s, double tmin, bool &valid) {
    TopoDS_Shape r = BRepBuilderAPI_Copy(s).Shape();
    ShapeFix_ShapeTolerance().SetTolerance(r, tmin);
    BRepLib::SameParameter(r, tmin, Standard_True);
    BRepLib::UpdateTolerances(r, Standard_True);
    valid = BRepCheck_Analyzer(r).IsValid();
    return r;
}

// The general fuse of `args` (objects first, then tools: the order matters for the images' order).
// images[i]: the solids argument i became (itself when unchanged; empty when deleted or not a solid).
// result: the solids of the result, in the builder's order (argument order, then image order).
struct GFResult {
    bool ok = false;
    std::string error;
    std::vector<std::vector<TopoDS_Shape>> images;
    std::vector<TopoDS_Shape> result;
};

// Destructive (the default): sub-shapes whose tolerance grows are updated in place, so a face the
// arguments share with cells outside the operation stays shared (non-destructive mode would copy it,
// and the cell next door would keep the old face: the partition would no longer be conformal there).
// Callers that may drop the result restore the tolerances (ToleranceSnapshot) or work on copies.
// simplify: same-domain faces and edges of the result unified (SimplifyResult; off: the splits were checked to
// match the reference kernel's results without it). Inverted solids are always checked.
inline GFResult general_fuse(const std::vector<TopoDS_Shape> &args, double fuzzy, bool non_destructive = false,
                             bool simplify = false) {
    GFResult r;
    r.images.resize(args.size());
    try {
        BRepAlgoAPI_BuilderAlgo op;
        TopTools_ListOfShape L;
        for (const auto &a : args)
            L.Append(a);
        op.SetArguments(L);
        op.SetRunParallel(Standard_False);
        op.SetNonDestructive(non_destructive ? Standard_True : Standard_False);
        op.SetCheckInverted(Standard_True);
        if (fuzzy > 0.0)
            op.SetFuzzyValue(fuzzy);
        op.Build();
        if (!op.IsDone() || op.HasErrors()) {
            r.error = "general fuse failed";
            return r;
        }
        if (simplify)
            op.SimplifyResult();
        TopTools_IndexedMapOfShape inres;
        TopExp::MapShapes(op.Shape(), TopAbs_SOLID, inres);
        for (int i = 1; i <= inres.Extent(); ++i)
            r.result.push_back(inres(i));
        for (size_t i = 0; i < args.size(); ++i) {
            const TopoDS_Shape &a = args[i];
            if (a.ShapeType() != TopAbs_SOLID || op.IsDeleted(a))
                continue;
            const TopTools_ListOfShape &m = op.Modified(a);
            if (m.IsEmpty()) {
                if (inres.Contains(a))
                    r.images[i].push_back(a);
            } else {
                for (const auto &x : m)
                    if (x.ShapeType() == TopAbs_SOLID)
                        r.images[i].push_back(x);
            }
        }
        r.ok = true;
    } catch (const Standard_Failure &e) {
        r.error = std::string("general fuse: ") + e.GetMessageString();
    } catch (const std::exception &e) {
        r.error = std::string("general fuse: ") + e.what();
    }
    return r;
}

// The tolerances of every vertex, edge and face of some shapes, to put back after a destructive general
// fuse whose result is not used (the shapes are then as they were, as after a trial on copies).
class ToleranceSnapshot {
public:
    explicit ToleranceSnapshot(const std::vector<TopoDS_Shape> &shapes) {
        TopTools_IndexedMapOfShape vm, em, fm;
        for (const auto &s : shapes) {
            TopExp::MapShapes(s, TopAbs_VERTEX, vm);
            TopExp::MapShapes(s, TopAbs_EDGE, em);
            TopExp::MapShapes(s, TopAbs_FACE, fm);
        }
        for (int i = 1; i <= vm.Extent(); ++i) {
            Handle(BRep_TVertex) t = Handle(BRep_TVertex)::DownCast(vm(i).TShape());
            if (!t.IsNull())
                v_.emplace_back(t, t->Tolerance());
        }
        for (int i = 1; i <= em.Extent(); ++i) {
            Handle(BRep_TEdge) t = Handle(BRep_TEdge)::DownCast(em(i).TShape());
            if (!t.IsNull())
                e_.emplace_back(t, t->Tolerance());
        }
        for (int i = 1; i <= fm.Extent(); ++i) {
            Handle(BRep_TFace) t = Handle(BRep_TFace)::DownCast(fm(i).TShape());
            if (!t.IsNull())
                f_.emplace_back(t, t->Tolerance());
        }
    }
    void restore() const {
        for (const auto &x : v_)
            x.first->Tolerance(x.second);
        for (const auto &x : e_)
            x.first->Tolerance(x.second);
        for (const auto &x : f_)
            x.first->Tolerance(x.second);
    }

private:
    std::vector<std::pair<Handle(BRep_TVertex), double>> v_;
    std::vector<std::pair<Handle(BRep_TEdge), double>> e_;
    std::vector<std::pair<Handle(BRep_TFace), double>> f_;
};

inline std::vector<TopoDS_Shape> faces_of_result(const TopoDS_Shape &s) {
    std::vector<TopoDS_Shape> out;
    if (s.IsNull())
        return out;
    TopTools_IndexedMapOfShape fm;
    TopExp::MapShapes(s, TopAbs_FACE, fm);
    for (int i = 1; i <= fm.Extent(); ++i)
        out.push_back(fm(i));
    return out;
}

// The common of a face and a solid: the face pieces inside the solid (empty when they miss).
inline std::vector<TopoDS_Shape> clip_face(const TopoDS_Shape &face, const TopoDS_Shape &solid,
                                           bool copy_solid = true) {
    try {
        BRepAlgoAPI_Common op;
        TopTools_ListOfShape a, t;
        a.Append(face);
        // (on a copy of the solid, as a kernel that intersects a copy of the cell: the cell's own
        // sub-shapes are not touched, and the result does not depend on their tolerances' history)
        t.Append(copy_solid ? BRepBuilderAPI_Copy(solid).Shape() : solid);
        op.SetArguments(a);
        op.SetTools(t);
        op.SetRunParallel(Standard_False);
        op.SetNonDestructive(Standard_True);
        op.SetCheckInverted(Standard_True);
        op.Build();
        if (!op.IsDone() || op.HasErrors())
            return {};
        return faces_of_result(op.Shape());
    } catch (const Standard_Failure &) {
        return {};
    }
}

// A square plane face through p0 with normal n covering the solid's box (centred on the box centre
// projected onto the plane, half size 2 x the box diagonal + 1e-3).
inline TopoDS_Shape plane_cover(const std::array<double, 6> &bb, const gp_Pnt &p0, gp_Dir n) {
    const double dx = bb[3] - bb[0], dy = bb[4] - bb[1], dz = bb[5] - bb[2];
    const double size = 2.0 * std::sqrt(dx * dx + dy * dy + dz * dz) + 1e-3;
    gp_XYZ c(0.5 * (bb[0] + bb[3]), 0.5 * (bb[1] + bb[4]), 0.5 * (bb[2] + bb[5]));
    const gp_XYZ nn = n.XYZ();
    c = c - ((c - p0.XYZ()).Dot(nn)) * nn;
    int k = 0;
    double am = std::abs(nn.X());
    if (std::abs(nn.Y()) < am) {
        k = 1;
        am = std::abs(nn.Y());
    }
    if (std::abs(nn.Z()) < am)
        k = 2;
    gp_XYZ e(k == 0 ? 1 : 0, k == 1 ? 1 : 0, k == 2 ? 1 : 0);
    gp_XYZ u = nn.Crossed(e);
    u.Normalize();
    gp_XYZ w = nn.Crossed(u);
    BRepBuilderAPI_MakePolygon poly;
    const int ab[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
    for (auto &q : ab)
        poly.Add(gp_Pnt(c + size * (q[0] * u + q[1] * w)));
    poly.Close();
    return BRepBuilderAPI_MakeFace(poly.Wire(), Standard_True).Face();
}

// The face swept by segment [a, b] along v (a bounded rectangle tool).
inline TopoDS_Shape prism_face(const gp_Pnt &a, const gp_Pnt &b, const gp_Vec &v) {
    TopoDS_Edge e = BRepBuilderAPI_MakeEdge(a, b).Edge();
    BRepPrimAPI_MakePrism pr(e, v);
    for (TopExp_Explorer x(pr.Shape(), TopAbs_FACE); x.More(); x.Next())
        return x.Current();
    throw std::runtime_error("prism_face: no face");
}

struct SplitOut {
    std::string status;      // "ok" | "nosec" | "refused" | "nopieces"
    std::vector<int> pieces; // the cell's pieces (new ids)
    std::string why;         // why a split was refused
    int sections = 0;        // section faces used
    double volume_lost = 0.0;
    bool lost = false;                            // the adopted fragment changed the volume beyond the tolerance
    std::array<double, 3> section_point{0, 0, 0}; // centre of the largest section face
    std::vector<int> touched;                     // ids replaced or created (caches to drop)
};

class PlateState {
public:
    PlateState() = default;

    bool closed_check = true; // split trials also refuse pieces with an open shell (shell_closed)
    bool exact_trial = true;  // split trials leave the cells untouched (one more fuse per adopted split)

    static PlateState from_brep(const std::string &text) {
        PlateState st;
        TopoDS_Shape s = read_brep(text);
        for (TopExp_Explorer x(s, TopAbs_SOLID); x.More(); x.Next())
            st.add(x.Current());
        return st;
    }

    // BREP text of a compound of the given cells, in that order (all cells in id order when empty).
    std::string to_brep(const std::vector<int> &order) const {
        BRep_Builder b;
        TopoDS_Compound c;
        b.MakeCompound(c);
        if (order.empty()) {
            for (const auto &kv : cells_)
                b.Add(c, kv.second);
        } else {
            for (int id : order)
                b.Add(c, get(id));
        }
        return write_brep(c);
    }

    // A new cell, numbered after the highest id present.
    int add(const TopoDS_Shape &s) {
        const int id = cells_.empty() ? 1 : cells_.rbegin()->first + 1;
        cells_[id] = s;
        index(id, s);
        return id;
    }

    // Total area of the distinct faces of the given cells (all cells when empty): a face two cells share
    // counts once.
    double face_area(const std::vector<int> &which) const {
        TopTools_IndexedMapOfShape fm;
        if (which.empty()) {
            for (const auto &kv : cells_)
                TopExp::MapShapes(kv.second, TopAbs_FACE, fm);
        } else {
            for (int id : which)
                TopExp::MapShapes(get(id), TopAbs_FACE, fm);
        }
        double a = 0.0;
        for (int i = 1; i <= fm.Extent(); ++i)
            a += area_of(fm(i));
        return a;
    }

    // Per face neighbour of `id`: the area of the faces they share.
    std::map<int, double> shared_face_area(int id) const {
        std::map<int, double> o;
        TopTools_IndexedMapOfShape fm;
        TopExp::MapShapes(get(id), TopAbs_FACE, fm);
        for (int i = 1; i <= fm.Extent(); ++i) {
            const std::vector<int> *cs = face_cells_.Seek(fm(i));
            if (!cs)
                continue;
            double a = -1.0;
            for (int c : *cs) {
                if (c == id)
                    continue;
                if (a < 0.0)
                    a = area_of(fm(i));
                o[c] += a;
            }
        }
        return o;
    }

    void remove(int id) {
        auto it = cells_.find(id);
        if (it == cells_.end())
            return;
        unindex(id, it->second);
        cells_.erase(it);
        vol_.erase(id);
    }

    const TopoDS_Shape &get(int id) const {
        auto it = cells_.find(id);
        if (it == cells_.end())
            throw std::out_of_range("PlateState: no cell " + std::to_string(id));
        return it->second;
    }

    bool has(int id) const {
        return cells_.count(id) > 0;
    }

    std::vector<int> ids() const {
        std::vector<int> o;
        o.reserve(cells_.size());
        for (const auto &kv : cells_)
            o.push_back(kv.first);
        return o;
    }

    size_t size() const {
        return cells_.size();
    }

    double volume(int id) {
        auto it = vol_.find(id);
        if (it != vol_.end())
            return it->second;
        const double v = volume_of(get(id));
        vol_[id] = v;
        return v;
    }

    // The cells sharing a face with `id`, sorted.
    std::vector<int> face_neighbours(int id) const {
        std::vector<int> o;
        for (TopExp_Explorer x(get(id), TopAbs_FACE); x.More(); x.Next()) {
            const std::vector<int> *cs = face_cells_.Seek(x.Current());
            if (!cs)
                continue;
            for (int c : *cs)
                if (c != id)
                    o.push_back(c);
        }
        std::sort(o.begin(), o.end());
        o.erase(std::unique(o.begin(), o.end()), o.end());
        return o;
    }

    // Distinct faces of the given cells (all cells when empty).
    int face_count(const std::vector<int> &which) const {
        TopTools_IndexedMapOfShape fm;
        if (which.empty()) {
            for (const auto &kv : cells_)
                TopExp::MapShapes(kv.second, TopAbs_FACE, fm);
        } else {
            for (int id : which)
                TopExp::MapShapes(get(id), TopAbs_FACE, fm);
        }
        return fm.Extent();
    }

    // Adopt the images of a general fuse: `olds[i]` became `images[i]`. An old cell with one image that
    // no other old cell shares keeps its id; the other images get new ids in order of first appearance.
    // Returns the ids of each old cell's images.
    std::vector<std::vector<int>> replace(const std::vector<int> &olds,
                                          const std::vector<std::vector<TopoDS_Shape>> &images) {
        if (olds.size() != images.size())
            throw std::invalid_argument("PlateState.replace: one image list per cell");
        NCollection_DataMap<TopoDS_Shape, int, TopTools_ShapeMapHasher> count;
        for (const auto &im : images)
            for (const auto &x : im) {
                int *c = count.ChangeSeek(x);
                if (c)
                    ++*c;
                else
                    count.Bind(x, 1);
            }
        for (int id : olds)
            remove(id);
        NCollection_DataMap<TopoDS_Shape, int, TopTools_ShapeMapHasher> idof;
        std::vector<std::vector<int>> out(olds.size());
        for (size_t i = 0; i < olds.size(); ++i)
            if (images[i].size() == 1 && count.Find(images[i][0]) == 1) {
                cells_[olds[i]] = images[i][0];
                index(olds[i], images[i][0]);
                idof.Bind(images[i][0], olds[i]);
            }
        // new ids continue from the highest id left (add(); a split cell that had the highest id hands it
        // on to its first piece), as a kernel numbering from its current maximum does
        for (size_t i = 0; i < olds.size(); ++i)
            for (const auto &x : images[i]) {
                const int *have = idof.Seek(x);
                if (have) {
                    out[i].push_back(*have);
                } else {
                    const int id = add(x);
                    idof.Bind(x, id);
                    out[i].push_back(id);
                }
            }
        return out;
    }

    // Split cell `id` by the section faces `sec`, together with its face neighbours, when the result
    // passes the checks. safe: 1 = the checks on the cell and its neighbours (one general fuse);
    // 2 = a trial of the cell alone first, then the fuse with its neighbours, adopted with the volume
    // only recorded; 0 = no trial. min_rel: no piece smaller than this fraction of the cell.
    SplitOut split_cell(int id, const std::vector<TopoDS_Shape> &sec, double min_rel, double fuzzy, int safe,
                        double rtol) {
        SplitOut o;
        o.sections = static_cast<int>(sec.size());
        if (sec.empty()) {
            o.status = "nosec";
            return o;
        }
        double best = -1.0;
        for (const auto &f : sec) {
            const double a = area_of(f);
            if (a > best) {
                best = a;
                o.section_point = centroid_of(f);
            }
        }
        std::vector<int> objs{id};
        for (int n : face_neighbours(id))
            objs.push_back(n);
        double v0 = 0.0;
        for (int t : objs)
            v0 += volume(t);
        const double vc = volume(id);
        auto run = [&](size_t nobj, bool nd) {
            std::vector<TopoDS_Shape> args;
            for (size_t k = 0; k < nobj; ++k)
                args.push_back(get(objs[k]));
            for (const auto &f : sec)
                args.push_back(f);
            return general_fuse(args, fuzzy, nd);
        };
        // the checks of a trial over its first nobj arguments
        auto check = [&](const GFResult &g, size_t nobj, double vref, std::string &why) {
            double vt = 0.0;
            int neg = 0;
            for (size_t k = 0; k < nobj; ++k)
                for (const auto &x : g.images[k]) {
                    const double v = volume_of(x);
                    vt += v;
                    if (v <= 0.0)
                        ++neg;
                }
            const int npc = static_cast<int>(g.images[0].size());
            bool ok = std::abs(vt - vref) <= rtol * std::max(vref, 1e-12) + 1e-12 && npc >= 2 && neg == 0;
            if (ok && closed_check) { // (no piece with an open shell)
                for (size_t k = 0; k < nobj && ok; ++k)
                    for (const auto &x : g.images[k])
                        if (!shell_closed(x)) {
                            ok = false;
                            break;
                        }
            }
            char buf[200];
            std::snprintf(buf, sizeof(buf), "volume %.6g -> %.6g, pieces %d", v0, vt, npc);
            why = buf;
            if (neg) {
                std::snprintf(buf, sizeof(buf), ", %d inverted", neg);
                why += buf;
            } else if (!ok && npc >= 2) { // (the reference's wording, whatever failed)
                why += ", open shell(s)";
            }
            if (ok && min_rel > 0.0) {
                double mp = 1e300;
                for (const auto &x : g.images[0])
                    mp = std::min(mp, volume_of(x));
                ok = mp >= min_rel * vc;
                std::snprintf(buf, sizeof(buf), ", smallest piece %.2e of the cell", mp / vc);
                why += buf;
            }
            return ok;
        };
        GFResult g;
        if (safe == 1 || safe == 2) {
            const size_t nt = safe == 1 ? objs.size() : 1;
            std::vector<TopoDS_Shape> ts;
            for (size_t k = 0; k < nt; ++k)
                ts.push_back(get(objs[k]));
            // exact_trial: the trial runs non-destructively (the cells are not touched at all, as a trial on copies),
            // then the adopted fuse runs again in place: two fuses, the same results as a kernel that tries on
            // copies. Else one fuse in place, the tolerances put back when it is refused (only pcurves remain).
            ToleranceSnapshot snap(ts);
            GFResult tr = run(nt, exact_trial);
            std::string why;
            const bool ok = tr.ok && check(tr, nt, safe == 1 ? v0 : vc, why);
            if (!exact_trial && (!ok || safe == 2))
                snap.restore();
            if (!ok) {
                o.status = "refused";
                o.why = tr.ok ? why : tr.error.substr(0, 60);
                return o;
            }
            if (safe == 1 && !exact_trial)
                g = std::move(tr);
        }
        if (!g.ok) {
            g = run(objs.size(), false);
            if (!g.ok)
                throw std::runtime_error("split_cell: " + g.error);
        }
        double v1 = 0.0;
        for (size_t k = 0; k < objs.size(); ++k)
            for (const auto &x : g.images[k])
                v1 += volume_of(x);
        if (std::abs(v1 - v0) > rtol * std::max(v0, 1e-12) + 1e-12) {
            o.lost = true;
            o.volume_lost = v0 - v1;
        }
        std::vector<std::vector<TopoDS_Shape>> ims(g.images.begin(), g.images.begin() + objs.size());
        auto got = replace(objs, ims);
        o.pieces = got[0];
        for (const auto &v : got)
            for (int t : v)
                o.touched.push_back(t);
        for (int t : objs)
            o.touched.push_back(t);
        o.status = o.pieces.size() >= 2 ? "ok" : "nopieces";
        return o;
    }

    SplitOut split_plane(int id, std::array<double, 3> p0, std::array<double, 3> n, double min_rel, double fuzzy,
                         int safe, double rtol) {
        const TopoDS_Shape &c = get(id);
        TopoDS_Shape face = plane_cover(bbox_of(c), gp_Pnt(p0[0], p0[1], p0[2]), gp_Dir(n[0], n[1], n[2]));
        return split_cell(id, clip_face(face, c), min_rel, fuzzy, safe, rtol);
    }

    SplitOut split_rect(int id, std::array<double, 3> a, std::array<double, 3> b, std::array<double, 3> v,
                        double min_rel, double fuzzy, int safe, double rtol) {
        const TopoDS_Shape &c = get(id);
        TopoDS_Shape face = prism_face(gp_Pnt(a[0], a[1], a[2]), gp_Pnt(b[0], b[1], b[2]), gp_Vec(v[0], v[1], v[2]));
        return split_cell(id, clip_face(face, c), min_rel, fuzzy, safe, rtol);
    }

private:
    void index(int id, const TopoDS_Shape &s) {
        TopTools_IndexedMapOfShape fm;
        TopExp::MapShapes(s, TopAbs_FACE, fm);
        for (int i = 1; i <= fm.Extent(); ++i) {
            std::vector<int> *cs = face_cells_.ChangeSeek(fm(i));
            if (cs)
                cs->push_back(id);
            else
                face_cells_.Bind(fm(i), std::vector<int>{id});
        }
    }

    void unindex(int id, const TopoDS_Shape &s) {
        TopTools_IndexedMapOfShape fm;
        TopExp::MapShapes(s, TopAbs_FACE, fm);
        for (int i = 1; i <= fm.Extent(); ++i) {
            std::vector<int> *cs = face_cells_.ChangeSeek(fm(i));
            if (!cs)
                continue;
            cs->erase(std::remove(cs->begin(), cs->end(), id), cs->end());
            if (cs->empty())
                face_cells_.UnBind(fm(i));
        }
    }

    std::map<int, TopoDS_Shape> cells_;
    std::map<int, double> vol_;
    NCollection_DataMap<TopoDS_Shape, std::vector<int>, TopTools_ShapeMapHasher> face_cells_;
};

// Point classification against one solid, the classifier set up once (its face boxes and the like are
// built at Load) and then asked many times: for a solid with hundreds of faces a fresh classifier per
// point costs milliseconds, a loaded one a small fraction of that.
class SolidClassifier {
public:
    explicit SolidClassifier(const TopoDS_Shape &s) {
        c_.Load(s);
    }
    // TopAbs_State per point: 0 IN, 1 OUT, 2 ON, 3 UNKNOWN.
    std::vector<int> states(const std::vector<std::array<double, 3>> &pts, double tol) {
        std::vector<int> o;
        o.reserve(pts.size());
        for (const auto &p : pts) {
            c_.Perform(gp_Pnt(p[0], p[1], p[2]), tol);
            o.push_back(static_cast<int>(c_.State()));
        }
        return o;
    }

private:
    BRepClass3d_SolidClassifier c_;
};

// A copy of `a` and `b` fused, with same-domain faces and edges unified (merging a micro cell into
// its neighbour). Null when the fuse fails or does not give one solid.
inline TopoDS_Shape fuse_unify(const TopoDS_Shape &a, const TopoDS_Shape &b) {
    try {
        BRepBuilderAPI_Copy ca(a), cb(b);
        BRepAlgoAPI_Fuse f(ca.Shape(), cb.Shape());
        if (!f.IsDone() || f.HasErrors())
            return {};
        ShapeUpgrade_UnifySameDomain u(f.Shape());
        u.Build();
        TopTools_IndexedMapOfShape sm;
        TopExp::MapShapes(u.Shape(), TopAbs_SOLID, sm);
        if (sm.Extent() != 1)
            return {};
        return sm(1);
    } catch (const Standard_Failure &) {
        return {};
    }
}

} // namespace adacpp::platecore
