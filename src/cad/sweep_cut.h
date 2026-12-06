// Conformal general fuse of solid bodies with planar/cylindrical cut tools, for hex-sweep
// partitioning:
//
//   - without tools: the bodies are fused against each other (BOPAlgo_CellsBuilder); an overlap
//     cell thinner than `absorb` is given to the larger of its owners and merged into it (same
//     material, RemoveInternalBoundaries); other overlaps stay cells owned by all their bodies;
//   - with tools (default): the bodies and all tools in one BOPAlgo_Splitter pass (it splits solids
//     by faces: glue, fuzzy value, non-destructive, inverted-solid check); a thin overlap cell then
//     belongs to its larger owner (body_volume_given records what the other one gave up);
//   - with tools, per_cell: the CellsBuilder fuse above, then each cell split on its own by the
//     tools near it (a split that fails or changes the volume leaves the cell whole), then one
//     general fuse of the pieces to share their faces again; a cell whose pieces lose volume in
//     that glue is put back whole, and if the glue still loses, the pieces come back unglued
//     (`conformal` false) rather than with a hole;
//   - every output cell is traced back to its bodies through the builder history, and each body's
//     volume is compared before and after, so a lost cell cannot go unnoticed.
//
// The cut tools are given as data, not shapes: a straight segment [a, b] or an arc [a, mid, b],
// each swept along a vector v (the plate's thickness) into a face. Building them here keeps the
// interface plain arrays and lets both the native module and the pyodide wheel use it.
#pragma once

#include <BOPAlgo_Builder.hxx>
#include <BOPAlgo_Splitter.hxx>
#include <BOPAlgo_CellsBuilder.hxx>
#include <BOPAlgo_GlueEnum.hxx>
#include <BRepBuilderAPI_Copy.hxx>
#include <BRepBuilderAPI_MakeEdge.hxx>
#include <BRepCheck_Analyzer.hxx>
#include <BRepClass3d_SolidClassifier.hxx>
#include <BRepAdaptor_Surface.hxx>
#include <BRepLProp_SLProps.hxx>
#include <BRepClass_FaceClassifier.hxx>
#include <gp_Pnt2d.hxx>
#include <Bnd_Box.hxx>
#include <BRepBndLib.hxx>
#include <BRepGProp.hxx>
#include <BRepPrimAPI_MakePrism.hxx>
#include <BOPAlgo_ArgumentAnalyzer.hxx>
#include <BRepTools.hxx>
#include <BRep_Tool.hxx>
#include <ShapeFix_Shape.hxx>
#include <ShapeFix_ShapeTolerance.hxx>
#include <ShapeFix_Wireframe.hxx>
#include <ShapeUpgrade_UnifySameDomain.hxx>
#include <TopTools_IndexedMapOfShape.hxx>
#include <TopAbs.hxx>
#include <TopExp.hxx>
#include <BRep_Builder.hxx>
#include <GC_MakeArcOfCircle.hxx>
#include <GProp_GProps.hxx>
#include <Geom_TrimmedCurve.hxx>
#include <TopExp_Explorer.hxx>
#include <TopTools_IndexedMapOfShape.hxx>
#include <TopTools_ListOfShape.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Compound.hxx>
#include <array>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace adacpp::sweepcut {

struct Result {
    std::string brep;                      // compound of the cells (BRepTools text, gmsh-readable)
    std::vector<std::vector<int>> owners;  // per cell, in compound order: indices of its bodies
    std::vector<double> cell_volume;       // per cell
    std::vector<double> body_volume_in;    // per body, before
    std::vector<double> body_volume_out;   // per body: its cells (a shared cell counts for each owner)
    std::vector<double> body_volume_given; // per body: thin overlap volume given to a larger neighbour
    std::vector<int> invalid_bodies;       // bodies failing BRepCheck_Analyzer on input
    std::vector<int> uncut_cells;          // per-cell mode: fused cells the split failed on (kept whole)
    int tools_built = 0;
    int tools_failed = 0;
    int overlaps_absorbed = 0;
    bool result_valid = true;             // BRepCheck_Analyzer on the output compound
    bool conformal = true;                // per-cell mode: false when the pieces could not be glued
    std::string warnings;                 // builder warnings, as text
    std::vector<std::string> heal_report; // per body (heal on): what the healing changed
};

inline double volume_of(const TopoDS_Shape &s) {
    GProp_GProps p;
    BRepGProp::VolumeProperties(s, p);
    return p.Mass();
}

inline double largest_face_area(const TopoDS_Shape &s) {
    double best = 0.0;
    for (TopExp_Explorer e(s, TopAbs_FACE); e.More(); e.Next()) {
        GProp_GProps p;
        BRepGProp::SurfaceProperties(e.Current(), p);
        best = std::max(best, p.Mass());
    }
    return best;
}

// A point strictly inside solid `s`: its centre of mass when that is inside, else a point just
// inside one of its faces (the face centre stepped against the outward normal).
inline bool interior_point(const TopoDS_Shape &s, gp_Pnt &out) {
    GProp_GProps p;
    BRepGProp::VolumeProperties(s, p);
    BRepClass3d_SolidClassifier cls(s, p.CentreOfMass(), 1e-9);
    if (cls.State() == TopAbs_IN) {
        out = p.CentreOfMass();
        return true;
    }
    Bnd_Box bb;
    BRepBndLib::Add(s, bb);
    double eps = 1e-4 * std::sqrt(bb.SquareExtent());
    // a point on a face (a UV sample inside its trimmed domain), stepped inward along the normal
    for (TopExp_Explorer e(s, TopAbs_FACE); e.More(); e.Next()) {
        const TopoDS_Face &f = TopoDS::Face(e.Current());
        BRepAdaptor_Surface sa(f);
        double u0, u1, v0, v1;
        BRepTools::UVBounds(f, u0, u1, v0, v1);
        for (int k : {1, 3, 5, 9}) {
            for (int i = 0; i < k; ++i) {
                for (int j = 0; j < k; ++j) {
                    double u = u0 + (u1 - u0) * (i + 0.5) / k, v = v0 + (v1 - v0) * (j + 0.5) / k;
                    BRepClass_FaceClassifier fc(f, gp_Pnt2d(u, v), 1e-9);
                    if (fc.State() != TopAbs_IN)
                        continue;
                    BRepLProp_SLProps pr(sa, u, v, 1, 1e-9);
                    if (!pr.IsNormalDefined())
                        continue;
                    gp_Dir n = pr.Normal();
                    if (f.Orientation() == TopAbs_REVERSED)
                        n.Reverse();
                    gp_Pnt q = pr.Value().Translated(gp_Vec(n) * -eps);
                    if (BRepClass3d_SolidClassifier(s, q, 1e-9).State() == TopAbs_IN) {
                        out = q;
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

inline TopoDS_Shape read_brep(const std::string &text) {
    TopoDS_Shape shape;
    BRep_Builder bb;
    std::istringstream is(text);
    BRepTools::Read(shape, is, bb);
    if (shape.IsNull())
        throw std::runtime_error("sweep_cut: a body's BREP text does not read");
    return shape;
}

inline std::string write_brep(const TopoDS_Shape &shape) {
    std::ostringstream os;
    BRepTools::Write(shape, os);
    return os.str();
}

// The solids an argument became (its images in the general fuse; itself when it was not split).
template <class Builder> inline TopTools_ListOfShape children_of(Builder &b, const TopoDS_Shape &s) {
    TopTools_ListOfShape out;
    const auto &img = b.Images();
    if (img.IsBound(s)) {
        for (const auto &x : img.Find(s))
            if (x.ShapeType() == TopAbs_SOLID)
                out.Append(x);
    }
    if (out.IsEmpty()) {
        const TopTools_ListOfShape &mod = b.Modified(s);
        for (const auto &x : mod)
            if (x.ShapeType() == TopAbs_SOLID)
                out.Append(x);
        if (out.IsEmpty() && !b.IsDeleted(s))
            out.Append(s);
    }
    return out;
}

inline int count_of(const TopoDS_Shape &s, TopAbs_ShapeEnum t) {
    TopTools_IndexedMapOfShape m;
    TopExp::MapShapes(s, t, m);
    return m.Extent();
}

// Self-interference of one body (BOPAlgo_ArgumentAnalyzer): the faults the general fuse reports
// later as SelfInterfering / AcquiredSelfIntersection.
inline bool self_interferes(const TopoDS_Shape &s, std::string *what = nullptr) {
    BOPAlgo_ArgumentAnalyzer a;
    a.SetShape1(s);
    a.SelfInterMode() = true;
    a.SmallEdgeMode() = false;
    a.Perform();
    if (what && a.HasFaulty()) {
        // which sub-shapes interfere, by type pair, with the gap between them
        std::map<std::string, int> kinds;
        for (const auto &r : a.GetCheckResult()) {
            std::string k = "status" + std::to_string(static_cast<int>(r.GetCheckStatus()));
            for (const auto &x : r.GetFaultyShapes1())
                k += std::string(" ") + TopAbs::ShapeTypeToString(x.ShapeType());
            kinds[k]++;
        }
        std::ostringstream o;
        for (const auto &[k, n] : kinds)
            o << " [" << k << " x" << n << "]";
        *what = o.str();
    }
    return a.HasFaulty();
}

// Heal one body before the fuse: ShapeFix_Shape (wires, faces, shells, solid orientation),
// small edges dropped and wire gaps closed (ShapeFix_Wireframe), then coplanar / co-cylindrical
// faces and collinear edges merged (ShapeUpgrade_UnifySameDomain). The result is kept only if
// it is valid, a solid, and keeps the volume within 1e-4; else the body stays as it was. `note`
// says what changed.
inline TopoDS_Shape heal_body(const TopoDS_Shape &s, double tol, std::string &note) {
    std::ostringstream o;
    const double v0 = volume_of(s);
    const int f0 = count_of(s, TopAbs_FACE), e0 = count_of(s, TopAbs_EDGE);
    const bool ok0 = BRepCheck_Analyzer(s).IsValid();
    std::string faults;
    const bool si0 = self_interferes(s, &faults);
    TopoDS_Shape r = s;
    try {
        ShapeFix_Shape sf(r);
        sf.SetPrecision(tol);
        sf.SetMaxTolerance(std::max(10.0 * tol, 1e-4));
        sf.Perform();
        if (sf.Status(ShapeExtend_DONE)) {
            r = sf.Shape();
            o << " shapefix";
        }
        ShapeFix_Wireframe wf(r);
        wf.SetPrecision(tol);
        wf.ModeDropSmallEdges() = Standard_True;
        bool gaps = wf.FixWireGaps(), small = wf.FixSmallEdges();
        if (gaps || small) {
            r = wf.Shape();
            o << (gaps ? " wire-gaps" : "") << (small ? " small-edges" : "");
        }
        // tolerances grown on import (a vertex whose tolerance sphere reaches a neighbouring
        // edge is what the fuse reports as a vertex/edge self-interference): cap them at `tol`
        double tmax = 0.0;
        for (TopExp_Explorer e(r, TopAbs_VERTEX); e.More(); e.Next())
            tmax = std::max(tmax, BRep_Tool::Tolerance(TopoDS::Vertex(e.Current())));
        if (tmax > tol) {
            BRepBuilderAPI_Copy cp(r);
            r = cp.Shape();
            ShapeFix_ShapeTolerance().LimitTolerance(r, Precision::Confusion(), tol);
            o << " tolerance " << tmax << "->" << tol;
        }
        ShapeUpgrade_UnifySameDomain u(r, Standard_True, Standard_True, Standard_False);
        u.SetLinearTolerance(tol);
        u.Build();
        r = u.Shape();
    } catch (const Standard_Failure &ex) {
        o << " failed (" << ex.GetMessageString() << ")";
        note = o.str();
        return s;
    }
    const int f1 = count_of(r, TopAbs_FACE), e1 = count_of(r, TopAbs_EDGE);
    const bool ok1 = BRepCheck_Analyzer(r).IsValid();
    const double v1 = count_of(r, TopAbs_SOLID) ? volume_of(r) : 0.0;
    if (!ok1 || std::abs(v1 - v0) > 1e-4 * std::max(v0, 1e-12)) {
        o << " rejected (valid " << ok1 << ", volume " << v0 << " -> " << v1 << ")";
        note = o.str();
        return s;
    }
    const bool si1 = self_interferes(r);
    o << " faces " << f0 << "->" << f1 << " edges " << e0 << "->" << e1 << " valid " << ok0 << "->" << ok1
      << " self-interference " << si0 << "->" << si1 << faults;
    note = o.str();
    return r;
}

inline Result sweep_cut(const std::vector<std::string> &bodies,
                        const std::vector<std::array<double, 9>> &lines, // a(3) b(3) v(3)
                        const std::vector<std::array<double, 12>> &arcs, // a(3) mid(3) b(3) v(3)
                        double fuzzy, int glue, double absorb, bool non_destructive, bool check_inverted,
                        bool per_cell = false, double heal = 0.0) {
    Result res;
    const int nb = static_cast<int>(bodies.size());
    // --- inputs: each body's solids, each tagged with its body
    std::vector<TopoDS_Shape> solids;
    std::vector<int> solid_body;
    res.body_volume_in.assign(nb, 0.0);
    res.body_volume_given.assign(nb, 0.0);
    for (int i = 0; i < nb; ++i) {
        TopoDS_Shape s = read_brep(bodies[i]);
        if (!BRepCheck_Analyzer(s).IsValid())
            res.invalid_bodies.push_back(i);
        if (heal > 0.0) { // heal: the tolerance for the healing (0: off)
            std::string note;
            s = heal_body(s, heal, note);
            res.heal_report.push_back(note);
        }
        for (TopExp_Explorer e(s, TopAbs_SOLID); e.More(); e.Next()) {
            solids.push_back(e.Current());
            solid_body.push_back(i);
            res.body_volume_in[i] += volume_of(e.Current());
        }
    }
    if (solids.empty())
        throw std::runtime_error("sweep_cut: no solids in the bodies");

    auto glue_of = [](int g) { return g == 2 ? BOPAlgo_GlueFull : (g == 1 ? BOPAlgo_GlueShift : BOPAlgo_GlueOff); };

    // --- 1. the bodies against each other; thin overlaps go to their larger owner
    std::vector<TopoDS_Shape> cells;       // after stage 1
    std::vector<std::set<int>> cell_owner; // bodies per cell
    const bool cutting = (!lines.empty() || !arcs.empty()) && !per_cell;
    if (cutting) {
        // with cut tools the bodies go straight into the one split (below): a second boolean over
        // the cells of a first one re-processes their new edges and can lose solids
        cells = solids;
        for (int b : solid_body)
            cell_owner.push_back(std::set<int>{b});
    } else if (solids.size() == 1) { // nothing to fuse against (BOPAlgo needs two arguments)
        cells = solids;
        cell_owner = {std::set<int>{solid_body[0]}};
    } else {
        BOPAlgo_CellsBuilder cb;
        TopTools_ListOfShape args;
        for (const auto &s : solids)
            args.Append(s);
        cb.SetArguments(args);
        cb.SetRunParallel(false);
        if (fuzzy > 0.0)
            cb.SetFuzzyValue(fuzzy);
        cb.SetNonDestructive(non_destructive);
        cb.SetCheckInverted(check_inverted);
        cb.SetGlue(glue_of(glue));
        cb.Perform();
        if (cb.HasErrors())
            throw std::runtime_error("sweep_cut: the body fuse (BOPAlgo_CellsBuilder) failed");
        if (cb.HasWarnings()) {
            std::ostringstream w;
            cb.DumpWarnings(w);
            res.warnings += "[body fuse] " + w.str();
        }
        // owners of every split cell, from the history
        std::map<TopoDS_TShape *, std::set<int>> own;
        std::vector<TopoDS_Shape> order;
        for (size_t k = 0; k < solids.size(); ++k) {
            for (const auto &c : children_of(cb, solids[k])) {
                auto key = c.TShape().get();
                if (own.find(key) == own.end())
                    order.push_back(c);
                own[key].insert(solid_body[k]);
            }
        }
        // group by owner set: material per group (a thin overlap takes its larger owner's)
        std::map<std::set<int>, int> material;
        int next_unique = nb + 1;
        for (const auto &c : order) {
            const auto &o = own[c.TShape().get()];
            if (material.count(o))
                continue;
            if (o.size() == 1) {
                material[o] = *o.begin() + 1;
                continue;
            }
            double v = volume_of(c), a = largest_face_area(c);
            if (absorb > 0.0 && a > 0.0 && v / a < absorb) {
                int big = *o.begin();
                for (int b : o)
                    if (res.body_volume_in[b] > res.body_volume_in[big])
                        big = b;
                material[o] = big + 1;
                for (int b : o)
                    if (b != big)
                        res.body_volume_given[b] += v;
                res.overlaps_absorbed++;
            } else {
                material[o] = next_unique++;
            }
        }
        for (const auto &[o, mat] : material) {
            TopTools_ListOfShape take, avoid;
            for (size_t k = 0; k < solids.size(); ++k)
                (o.count(solid_body[k]) ? take : avoid).Append(solids[k]);
            cb.AddToResult(take, avoid, mat);
        }
        cb.RemoveInternalBoundaries();
        // owners of the merged cells: through the history again (a merged cell is a Modified()
        // child of each input solid it holds a part of)
        std::map<TopoDS_TShape *, std::set<int>> own2;
        for (size_t k = 0; k < solids.size(); ++k)
            for (const auto &c : children_of(cb, solids[k]))
                own2[c.TShape().get()].insert(solid_body[k]);
        for (TopExp_Explorer e(cb.Shape(), TopAbs_SOLID); e.More(); e.Next()) {
            cells.push_back(e.Current());
            auto it = own2.find(e.Current().TShape().get());
            std::set<int> o = it != own2.end() ? it->second : std::set<int>{};
            if (o.empty()) { // a merged cell (absorbed overlap): the bodies its interior lies in
                gp_Pnt q;
                if (interior_point(e.Current(), q))
                    for (size_t k = 0; k < solids.size(); ++k)
                        if (BRepClass3d_SolidClassifier(solids[k], q, 1e-9).State() == TopAbs_IN)
                            o.insert(solid_body[k]);
            }
            cell_owner.push_back(o);
        }
        // a thin overlap merged into its larger owner is still a child of the other body's solid
        // (it holds a part of it): such a cell belongs to the body whose material it carries
        for (auto &o : cell_owner) {
            if (o.size() < 2)
                continue;
            auto it = material.find(o);
            if (it != material.end() && it->second <= nb)
                o = std::set<int>{it->second - 1};
        }
    }

    // --- 2. the cut tools as faces
    std::vector<TopoDS_Shape> tools;
    auto add_prism = [&](const TopoDS_Edge &edge, const gp_Vec &v) {
        BRepPrimAPI_MakePrism mp(edge, v);
        if (!mp.IsDone()) {
            res.tools_failed++;
            return;
        }
        tools.push_back(mp.Shape());
        res.tools_built++;
    };
    for (const auto &t : lines) {
        gp_Pnt a(t[0], t[1], t[2]), b(t[3], t[4], t[5]);
        if (a.Distance(b) <= Precision::Confusion()) {
            res.tools_failed++;
            continue;
        }
        BRepBuilderAPI_MakeEdge me(a, b);
        if (!me.IsDone()) {
            res.tools_failed++;
            continue;
        }
        add_prism(me.Edge(), gp_Vec(t[6], t[7], t[8]));
    }
    for (const auto &t : arcs) {
        gp_Pnt a(t[0], t[1], t[2]), m(t[3], t[4], t[5]), b(t[6], t[7], t[8]);
        GC_MakeArcOfCircle arc(a, m, b);
        if (!arc.IsDone()) {
            res.tools_failed++;
            continue;
        }
        BRepBuilderAPI_MakeEdge me(arc.Value());
        if (!me.IsDone()) {
            res.tools_failed++;
            continue;
        }
        add_prism(me.Edge(), gp_Vec(t[9], t[10], t[11]));
    }

    // --- 3. one general fuse of the cells and the tools
    std::vector<TopoDS_Shape> out_cells;
    std::vector<std::set<int>> out_owner;
    if (tools.empty()) {
        out_cells = cells;
        out_owner = cell_owner;
    } else if (per_cell) {
        // each fused cell is split on its own by the tools near it (a failure or a volume loss
        // leaves that cell uncut, reported), then one general fuse of all pieces makes the faces
        // shared again (conformal)
        std::vector<Bnd_Box> tbox(tools.size());
        for (size_t t = 0; t < tools.size(); ++t)
            BRepBndLib::Add(tools[t], tbox[t]);
        std::vector<TopoDS_Shape> pieces;
        std::vector<std::set<int>> piece_owner;
        std::vector<int> piece_cell;
        for (size_t i = 0; i < cells.size(); ++i) {
            Bnd_Box cbx;
            BRepBndLib::Add(cells[i], cbx);
            cbx.Enlarge(std::max(fuzzy, 1e-7));
            TopTools_ListOfShape args, tls;
            args.Append(cells[i]);
            for (size_t t = 0; t < tools.size(); ++t)
                if (!cbx.IsOut(tbox[t]))
                    tls.Append(tools[t]);
            bool ok = false;
            // the cell is already fused: split it exactly first, with the fuzzy value only if
            // that fails (a fuzzy split moves faces, so its volume check is looser)
            for (double fz : {0.0, fuzzy}) {
                if (ok || tls.IsEmpty())
                    break;
                BOPAlgo_Splitter sp;
                sp.SetArguments(args);
                sp.SetTools(tls);
                sp.SetRunParallel(false);
                if (fz > 0.0)
                    sp.SetFuzzyValue(fz);
                sp.SetNonDestructive(true);
                sp.SetCheckInverted(check_inverted);
                sp.Perform();
                if (sp.HasErrors())
                    continue;
                double v0 = volume_of(cells[i]), v1 = 0.0;
                std::vector<TopoDS_Shape> got;
                for (TopExp_Explorer e(sp.Shape(), TopAbs_SOLID); e.More(); e.Next()) {
                    got.push_back(e.Current());
                    v1 += volume_of(e.Current());
                }
                if (std::abs(v1 - v0) <= (fz > 0.0 ? 1e-3 : 1e-6) * v0 + 1e-12 &&
                    BRepCheck_Analyzer(sp.Shape()).IsValid()) {
                    for (const auto &g : got) {
                        pieces.push_back(g);
                        piece_owner.push_back(cell_owner[i]);
                        piece_cell.push_back(static_cast<int>(i));
                    }
                    ok = true;
                }
                if (fuzzy <= 0.0)
                    break;
            }
            if (!ok && !tls.IsEmpty())
                res.uncut_cells.push_back(static_cast<int>(i));
            if (!ok) {
                pieces.push_back(cells[i]);
                piece_owner.push_back(cell_owner[i]);
                piece_cell.push_back(static_cast<int>(i));
            }
        }
        {
            double vc = 0.0, vp = 0.0;
            for (const auto &x : cells)
                vc += volume_of(x);
            for (const auto &x : pieces)
                vp += volume_of(x);
            std::ostringstream w;
            w << "[per-cell] cells " << cells.size() << " volume " << vc << "; pieces " << pieces.size() << " volume "
              << vp << "\n";
            res.warnings += w.str();
        }
        // the shared faces: one general fuse of all pieces (no fuzzy value: they come from one
        // fuse and exact splits, so they touch exactly). A cell whose pieces lose volume in it is
        // put back whole (reported as uncut) and the glue redone; if that does not help, the
        // pieces are returned unglued (volume kept, reported as not conformal)
        std::set<int> unsplit;
        bool glued = pieces.size() < 2;
        if (glued) {
            out_cells = pieces;
            out_owner = piece_owner;
        }
        for (int round = 0; round < 6 && !glued; ++round) {
            BOPAlgo_Builder gf;
            TopTools_ListOfShape args;
            for (const auto &p : pieces)
                args.Append(p);
            gf.SetArguments(args);
            gf.SetRunParallel(false);
            gf.SetNonDestructive(true);
            gf.SetGlue(glue_of(glue == 0 ? 1 : glue));
            gf.Perform();
            if (gf.HasErrors()) {
                std::ostringstream w;
                gf.DumpErrors(w);
                res.warnings += "[glue round " + std::to_string(round) + " failed] " + w.str();
                break;
            }
            std::vector<TopoDS_Shape> oc;
            std::vector<std::set<int>> oo;
            std::set<int> losing;
            for (size_t i = 0; i < pieces.size(); ++i) {
                double v0 = volume_of(pieces[i]), v1 = 0.0;
                for (const auto &c : children_of(gf, pieces[i])) {
                    oc.push_back(c);
                    oo.push_back(piece_owner[i]);
                    v1 += volume_of(c);
                }
                if (std::abs(v1 - v0) > 1e-6 * v0 + 1e-12)
                    losing.insert(piece_cell[i]);
            }
            if (losing.empty()) {
                out_cells = oc;
                out_owner = oo;
                glued = true;
                break;
            }
            std::ostringstream w;
            w << "[glue round " << round << "] cells losing volume:";
            for (int k : losing)
                w << " " << k;
            w << "\n";
            res.warnings += w.str();
            bool changed = false;
            std::vector<TopoDS_Shape> np;
            std::vector<std::set<int>> no;
            std::vector<int> nc;
            std::set<int> put_back;
            for (size_t i = 0; i < pieces.size(); ++i) {
                int k = piece_cell[i];
                if (losing.count(k) && !unsplit.count(k)) {
                    if (!put_back.count(k)) {
                        np.push_back(cells[k]);
                        no.push_back(cell_owner[k]);
                        nc.push_back(k);
                        put_back.insert(k);
                    }
                    changed = true;
                    continue;
                }
                np.push_back(pieces[i]);
                no.push_back(piece_owner[i]);
                nc.push_back(k);
            }
            for (int k : put_back) {
                unsplit.insert(k);
                res.uncut_cells.push_back(k);
            }
            if (!changed)
                break;
            pieces.swap(np);
            piece_owner.swap(no);
            piece_cell.swap(nc);
        }
        if (!glued) {
            out_cells = pieces;
            out_owner = piece_owner;
            res.conformal = false;
            res.warnings += "[glue] the split cells could not be glued without a loss: returned unglued\n";
        }
    } else {
        // the splitter (not the plain general fuse, which keeps a face inside a solid as an
        // internal face): the cells are split by each other and by the tools, conformally
        BOPAlgo_Splitter gf;
        TopTools_ListOfShape args, tls;
        for (const auto &c : cells)
            args.Append(c);
        for (const auto &t : tools)
            tls.Append(t);
        gf.SetArguments(args);
        gf.SetTools(tls);
        gf.SetRunParallel(false);
        if (fuzzy > 0.0)
            gf.SetFuzzyValue(fuzzy);
        gf.SetNonDestructive(non_destructive);
        gf.SetCheckInverted(check_inverted);
        gf.SetGlue(glue_of(glue));
        gf.Perform();
        if (gf.HasErrors())
            throw std::runtime_error("sweep_cut: the split by the cut tools (BOPAlgo_Splitter) failed");
        std::map<TopoDS_TShape *, std::set<int>> own;
        std::vector<TopoDS_Shape> order;
        for (size_t i = 0; i < cells.size(); ++i) {
            for (const auto &c : children_of(gf, cells[i])) {
                auto key = c.TShape().get();
                if (own.find(key) == own.end())
                    order.push_back(c);
                own[key].insert(cell_owner[i].begin(), cell_owner[i].end());
            }
        }
        for (TopExp_Explorer e(gf.Shape(), TopAbs_SOLID); e.More(); e.Next()) {
            out_cells.push_back(e.Current());
            auto it = own.find(e.Current().TShape().get());
            std::set<int> o = it != own.end() ? it->second : std::set<int>{};
            if (o.empty()) {
                gp_Pnt q;
                if (interior_point(e.Current(), q))
                    for (size_t i = 0; i < cells.size(); ++i)
                        if (BRepClass3d_SolidClassifier(cells[i], q, 1e-9).State() == TopAbs_IN)
                            o.insert(cell_owner[i].begin(), cell_owner[i].end());
            }
            out_owner.push_back(o);
        }
        if (gf.HasWarnings()) {
            std::ostringstream w;
            gf.DumpWarnings(w);
            res.warnings += "[cut] " + w.str();
        }
    }

    // a thin overlap cell of the split belongs to its larger owner (ownership only: with tools the
    // bodies are not fused first, so it is not merged into that owner's cell)
    if (cutting && absorb > 0.0) {
        for (size_t i = 0; i < out_cells.size(); ++i) {
            if (out_owner[i].size() < 2)
                continue;
            double v = volume_of(out_cells[i]), a = largest_face_area(out_cells[i]);
            if (a > 0.0 && v / a < absorb) {
                int big = *out_owner[i].begin();
                for (int b : out_owner[i])
                    if (res.body_volume_in[b] > res.body_volume_in[big])
                        big = b;
                for (int b : out_owner[i])
                    if (b != big)
                        res.body_volume_given[b] += v;
                out_owner[i] = std::set<int>{big};
                res.overlaps_absorbed++;
            }
        }
    }

    // --- 4. the result, its owners and the volume check
    TopoDS_Compound comp;
    BRep_Builder bb;
    bb.MakeCompound(comp);
    res.body_volume_out.assign(nb, 0.0);
    for (size_t i = 0; i < out_cells.size(); ++i) {
        bb.Add(comp, out_cells[i]);
        double v = volume_of(out_cells[i]);
        res.cell_volume.push_back(v);
        res.owners.emplace_back(out_owner[i].begin(), out_owner[i].end());
        for (int b : out_owner[i])
            res.body_volume_out[b] += v;
    }
    res.result_valid = BRepCheck_Analyzer(comp).IsValid();
    res.brep = write_brep(comp);
    return res;
}

} // namespace adacpp::sweepcut
