// replace_face_plane: move planar faces of a solid onto new, exact planes and re-intersect the faces around
// them, curved ones included; and sew_solid: sew a face set into exactly one closed solid, or fail.
//
// Route: a BRepTools_Modification driven by BRepTools_Modifier (the same machinery as
// BRepOffsetAPI_DraftAngle's Draft_Modification). The modifier rebuilds the solid one to one: every face, edge
// and vertex maps to exactly one new sub-shape, so the face count, the face order, the wire structure and the
// orientations are kept by construction, and only the geometry changes:
//   - a moved face takes its new plane (axis aligned with the old plane's axis, so nothing flips);
//   - every other face keeps its surface (plane, cylinder, cone, B-spline, ...);
//   - an edge on a moved face gets the intersection of its two (new or kept) surfaces (GeomAPI_IntSS), the
//     branch nearest the old edge, running the same way. A circle on a tilted plate face becomes an ellipse,
//     or stays a circle when the plane is unchanged. Its pcurves are the projections of the new curve onto
//     each face (kept in the old period on periodic surfaces);
//   - a vertex on a moved face goes to the intersection of an adjacent edge's (new or kept) curve with the
//     surface of another adjacent face (GeomAPI_IntCS), nearest the old point;
//   - edges and vertices away from the moved faces keep their geometry; edges whose vertices moved get new
//     end parameters on their kept curve.
// Unlike a face soup rebuild (face_from_loops + solid_from_faces, sewing or BOPAlgo_MakerVolume) nothing has
// to be re-found: there is no tolerance-driven matching of edges, so curved neighbours and curved edges are
// as easy as planar ones, and the result can never come out as several volumes. BRepOffset_MakeOffset only
// translates faces along their normals (no tilt) and LocOpe/BRepFeat build features on top of a face, so
// neither moves a face onto an arbitrary plane.
//
// Every intersection must land near the old geometry (a few times the largest shift of the moved faces): a
// face tangent to a moved face (a fillet) has no stable intersection and is refused, as is any other case the
// rebuild cannot do. The result is checked natively before it is returned (BRepCheck valid, one solid with
// one closed shell, the same face count, positive volume, the moved faces' vertices on their planes, bounded
// tolerances); a failure raises instead of returning a bad shape.
#pragma once

#include "plate_core.h" // shell_closed

#include <BRepBndLib.hxx>
#include <BRepBuilderAPI_MakeSolid.hxx>
#include <BRepBuilderAPI_Sewing.hxx>
#include <BRepCheck_Analyzer.hxx>
#include <BRepGProp.hxx>
#include <BRepLib.hxx>
#include <BRepTools_Modification.hxx>
#include <BRepTools_Modifier.hxx>
#include <BRep_Tool.hxx>
#include <Bnd_Box.hxx>
#include <GProp_GProps.hxx>
#include <Geom2d_Curve.hxx>
#include <Geom2d_TrimmedCurve.hxx>
#include <GeomAPI_IntCS.hxx>
#include <GeomAPI_IntSS.hxx>
#include <GeomAPI_ProjectPointOnCurve.hxx>
#include <GeomProjLib.hxx>
#include <Geom_Curve.hxx>
#include <Geom_Plane.hxx>
#include <Geom_RectangularTrimmedSurface.hxx>
#include <Geom_Surface.hxx>
#include <Geom_TrimmedCurve.hxx>
#include <NCollection_DataMap.hxx>
#include <Standard_Failure.hxx>
#include <TopExp.hxx>
#include <TopExp_Explorer.hxx>
#include <TopTools_IndexedDataMapOfShapeListOfShape.hxx>
#include <TopTools_ShapeMapHasher.hxx>
#include <TopoDS.hxx>
#include <gp_Ax3.hxx>
#include <gp_Pln.hxx>

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <vector>

namespace adacpp::rfp {

struct FaceMove {
    int face;                     // index in the faces() order of the input shape
    std::array<double, 3> origin; // a point of the new plane
    std::array<double, 3> normal; // its normal (either sense)
};

struct Result {
    TopoDS_Shape shape;
    double volume_before = 0, volume_after = 0;
    double max_vertex_shift = 0;    // largest distance a vertex moved
    double max_plane_deviation = 0; // largest distance of a moved face's vertex from its new plane
    double max_tolerance = 0;       // largest vertex/edge/face tolerance of the result
    int n_faces = 0, n_moved_faces = 0, n_changed_edges = 0, n_moved_vertices = 0;
};

constexpr double kBig = 1e300;

inline double max_tolerance_of(const TopoDS_Shape &s) {
    double t = 0;
    for (TopExp_Explorer x(s, TopAbs_VERTEX); x.More(); x.Next())
        t = std::max(t, BRep_Tool::Tolerance(TopoDS::Vertex(x.Current())));
    for (TopExp_Explorer x(s, TopAbs_EDGE); x.More(); x.Next())
        t = std::max(t, BRep_Tool::Tolerance(TopoDS::Edge(x.Current())));
    for (TopExp_Explorer x(s, TopAbs_FACE); x.More(); x.Next())
        t = std::max(t, BRep_Tool::Tolerance(TopoDS::Face(x.Current())));
    return t;
}

inline double solid_volume(const TopoDS_Shape &s) {
    GProp_GProps p;
    BRepGProp::VolumeProperties(s, p);
    return p.Mass();
}

inline int count_of(const TopoDS_Shape &s, TopAbs_ShapeEnum t) {
    TopTools_IndexedMapOfShape m;
    TopExp::MapShapes(s, t, m);
    return m.Extent();
}

class PlaneReplace : public BRepTools_Modification {
public:
    PlaneReplace(const TopoDS_Shape &solid, const std::vector<std::pair<TopoDS_Face, gp_Pln>> &moves, double tol)
        : tol_(tol) {
        TopExp::MapShapesAndUniqueAncestors(solid, TopAbs_EDGE, TopAbs_FACE, e2f_);
        TopExp::MapShapesAndUniqueAncestors(solid, TopAbs_VERTEX, TopAbs_FACE, v2f_);
        TopExp::MapShapesAndUniqueAncestors(solid, TopAbs_VERTEX, TopAbs_EDGE, v2e_);
        double reach = 0;
        for (const auto &[f, pln] : moves) {
            planes_.Bind(f, new Geom_Plane(pln));
            Bnd_Box b;
            BRepBndLib::Add(f, b);
            double x0, y0, z0, x1, y1, z1;
            b.Get(x0, y0, z0, x1, y1, z1);
            for (int i = 0; i < 8; ++i)
                reach = std::max(reach, pln.Distance(gp_Pnt(i & 1 ? x1 : x0, i & 2 ? y1 : y0, i & 4 ? z1 : z0)));
        }
        // an intersection further than this from the old geometry is not the one we want (tangent neighbour)
        limit_ = 4.0 * reach + 100.0 * tol_;
    }

    std::string error;
    int n_changed_edges = 0;

    bool moved(const TopoDS_Shape &f) const {
        return planes_.IsBound(f);
    }

    bool NewSurface(const TopoDS_Face &F, Handle(Geom_Surface) & S, TopLoc_Location &L, double &Tol, bool &RevWires,
                    bool &RevFace) override {
        if (!moved(F))
            return false;
        S = planes_.Find(F);
        L = TopLoc_Location();
        Tol = BRep_Tool::Tolerance(F);
        RevWires = false;
        RevFace = false;
        return true;
    }

    bool NewCurve(const TopoDS_Edge &E, Handle(Geom_Curve) & C, TopLoc_Location &L, double &Tol) override {
        const EdgeInfo &ei = edge(E);
        if (!ei.changed)
            return false;
        C = ei.curve;
        L = TopLoc_Location();
        Tol = BRep_Tool::Tolerance(E);
        return true;
    }

    bool NewPoint(const TopoDS_Vertex &V, gp_Pnt &P, double &Tol) override {
        const VertexInfo &vi = vertex(V);
        if (!vi.changed)
            return false;
        P = vi.p;
        Tol = BRep_Tool::Tolerance(V);
        return true;
    }

    bool NewCurve2d(const TopoDS_Edge &E, const TopoDS_Face &F, const TopoDS_Edge &, const TopoDS_Face &,
                    Handle(Geom2d_Curve) & C, double &Tol) override {
        const EdgeInfo &ei = edge(E);
        if (!ei.changed)
            return false;
        if (BRep_Tool::IsClosed(E, F)) {
            fail("a seam edge on a moved face cannot be re-intersected");
            return false;
        }
        const Handle(Geom_Surface) S = surface(F);
        double p0, p1;
        end_params(ei, p0, p1);
        double reached = tol_;
        Handle(Geom2d_Curve) c2;
        try {
            c2 = GeomProjLib::Curve2d(ei.curve, p0, p1, S, reached);
        } catch (const Standard_Failure &) {
            c2.Nullify();
        }
        if (c2.IsNull()) {
            fail("no pcurve for a re-intersected edge on its face");
            return false;
        }
        if (auto t = Handle(Geom2d_TrimmedCurve)::DownCast(c2); !t.IsNull())
            c2 = t->BasisCurve();
        // keep the pcurve in the old period of a periodic surface (the seam must still close it)
        double f, l;
        const Handle(Geom2d_Curve) old2 = BRep_Tool::CurveOnSurface(E, F, f, l);
        if (!old2.IsNull() && (S->IsUPeriodic() || S->IsVPeriodic())) {
            const gp_Pnt2d a = old2->Value(0.5 * (f + l)), b = c2->Value(0.5 * (p0 + p1));
            double du = 0, dv = 0;
            if (S->IsUPeriodic())
                du = S->UPeriod() * std::round((a.X() - b.X()) / S->UPeriod());
            if (S->IsVPeriodic())
                dv = S->VPeriod() * std::round((a.Y() - b.Y()) / S->VPeriod());
            if (du != 0 || dv != 0)
                c2->Translate(gp_Vec2d(du, dv));
        }
        C = c2;
        Tol = std::max(BRep_Tool::Tolerance(E), reached);
        return true;
    }

    bool NewParameter(const TopoDS_Vertex &V, const TopoDS_Edge &E, double &P, double &Tol) override {
        const EdgeInfo &ei = edge(E);
        const VertexInfo &vi = vertex(V);
        if (!ei.changed && !vi.changed)
            return false;
        if (ei.curve.IsNull())
            return false; // degenerated edge: no curve to place the vertex on
        bool first;
        if (ei.v0.IsSame(ei.v1))
            first = (V.Orientation() == TopAbs_REVERSED) == (E.Orientation() == TopAbs_REVERSED);
        else
            first = V.IsSame(ei.v0);
        P = param_on(ei, vi.p, first ? ei.ref0 : ei.ref1);
        Tol = BRep_Tool::Tolerance(V);
        return true;
    }

    GeomAbs_Shape Continuity(const TopoDS_Edge &E, const TopoDS_Face &F1, const TopoDS_Face &F2, const TopoDS_Edge &,
                             const TopoDS_Face &, const TopoDS_Face &) override {
        if (edge(E).changed || !BRep_Tool::HasContinuity(E, F1, F2))
            return GeomAbs_C0;
        return BRep_Tool::Continuity(E, F1, F2);
    }

private:
    struct EdgeInfo {
        bool changed = false;
        Handle(Geom_Curve) curve;  // global coordinates
        TopoDS_Vertex v0, v1;      // first / last vertex along the curve
        double ref0 = 0, ref1 = 0; // where the old ends fall on `curve` (the end parameters are picked near them)
    };
    struct VertexInfo {
        bool changed = false;
        gp_Pnt p;
    };

    double tol_, limit_ = 0;
    TopTools_IndexedDataMapOfShapeListOfShape e2f_, v2f_, v2e_;
    NCollection_DataMap<TopoDS_Shape, Handle(Geom_Plane), TopTools_ShapeMapHasher> planes_;
    NCollection_DataMap<TopoDS_Shape, EdgeInfo, TopTools_ShapeMapHasher> edges_;
    NCollection_DataMap<TopoDS_Shape, VertexInfo, TopTools_ShapeMapHasher> vertices_;

    void fail(const std::string &msg) {
        if (error.empty())
            error = msg;
    }

    Handle(Geom_Surface) surface(const TopoDS_Face &F) const {
        if (moved(F))
            return planes_.Find(F);
        return BRep_Tool::Surface(F); // (a copy with the location applied when the face is located)
    }

    const TopTools_ListOfShape &faces_of_edge(const TopoDS_Shape &E) const {
        static const TopTools_ListOfShape none;
        const int i = e2f_.FindIndex(E);
        return i ? e2f_(i) : none;
    }

    static double project(const Handle(Geom_Curve) & c, const gp_Pnt &p, double ref, double *dist = nullptr) {
        GeomAPI_ProjectPointOnCurve pr(p, c);
        double best = ref, bd = kBig, bk = bd;
        for (int i = 1; i <= pr.NbPoints(); ++i) {
            const double d = pr.Distance(i), u = pr.Parameter(i);
            const double k = std::abs(u - ref);
            if (d < bd - 1e-9 || (d < bd + 1e-9 && k < bk)) {
                bd = d;
                bk = k;
                best = u;
            }
        }
        if (dist)
            *dist = bd;
        return best;
    }

    // parameter of p on the edge's curve, in the period nearest `ref`
    double param_on(const EdgeInfo &ei, const gp_Pnt &p, double ref) {
        double d;
        double u = project(ei.curve, p, ref, &d);
        if (d > limit_)
            fail("a vertex does not lie on its re-intersected edge");
        if (ei.curve->IsPeriodic()) {
            const double T = ei.curve->Period();
            u += T * std::round((ref - u) / T);
        }
        return u;
    }

    void end_params(const EdgeInfo &ei, double &p0, double &p1) {
        p0 = param_on(ei, vertex(ei.v0).p, ei.ref0);
        p1 = param_on(ei, vertex(ei.v1).p, ei.ref1);
    }

    const EdgeInfo &edge(const TopoDS_Edge &E) {
        if (const EdgeInfo *hit = edges_.Seek(E))
            return *hit;
        EdgeInfo ei;
        const TopoDS_Edge Ef = TopoDS::Edge(E.Oriented(TopAbs_FORWARD));
        TopExp::Vertices(Ef, ei.v0, ei.v1);
        double f = 0, l = 0;
        const Handle(Geom_Curve) old = BRep_Tool::Degenerated(E) ? Handle(Geom_Curve)() : BRep_Tool::Curve(E, f, l);
        ei.curve = old;
        ei.ref0 = f;
        ei.ref1 = l;
        std::vector<TopoDS_Face> fs;
        bool touches = false;
        for (const TopoDS_Shape &s : faces_of_edge(E)) {
            fs.push_back(TopoDS::Face(s));
            touches = touches || moved(s);
        }
        if (touches) {
            ei.changed = true;
            ++n_changed_edges;
            if (old.IsNull())
                fail("a degenerated edge lies on a moved face");
            else if (fs.size() != 2)
                fail("an edge on a moved face does not have exactly two faces");
            else
                intersect(ei, old, f, l, fs[0], fs[1]);
            if (ei.curve.IsNull())
                ei.curve = old; // (failed: keep something evaluable; the error is reported)
        }
        return *edges_.Bound(E, ei);
    }

    void intersect(EdgeInfo &ei, const Handle(Geom_Curve) & old, double f, double l, const TopoDS_Face &F1,
                   const TopoDS_Face &F2) {
        const Handle(Geom_Surface) S1 = surface(F1), S2 = surface(F2);
        const gp_Pnt pm = old->Value(0.5 * (f + l));
        const gp_Pnt pa = old->Value(f), pb = old->Value(l);
        Handle(Geom_Curve) best;
        double bd = kBig;
        const auto pl1 = Handle(Geom_Plane)::DownCast(S1), pl2 = Handle(Geom_Plane)::DownCast(S2);
        if (!pl1.IsNull() && !pl2.IsNull() &&
            pl1->Pln().Axis().Direction().IsParallel(pl2->Pln().Axis().Direction(), 1e-12)) {
            // two faces on one plane (both moved onto it): the edge is the old one, projected onto the plane
            if (pl1->Pln().Distance(pl2->Pln().Location()) > tol_) {
                fail("an edge joins two parallel, distinct planes");
                return;
            }
            best = GeomProjLib::ProjectOnPlane(old, pl1, pl1->Pln().Axis().Direction(), true);
            bd = 0;
        } else {
            GeomAPI_IntSS ss;
            try {
                ss.Perform(S1, S2, tol_);
            } catch (const Standard_Failure &) {
                fail("surface/surface intersection raised");
                return;
            }
            if (!ss.IsDone() || ss.NbLines() == 0) {
                fail("the surfaces of a moved face and its neighbour do not intersect");
                return;
            }
            for (int i = 1; i <= ss.NbLines(); ++i) {
                const Handle(Geom_Curve) c = ss.Line(i);
                double d = 0, dd;
                for (const gp_Pnt &p : {pm, pa, pb}) {
                    project(c, p, 0.0, &dd);
                    d = std::max(d, dd);
                }
                if (d < bd) {
                    bd = d;
                    best = c;
                }
            }
        }
        if (best.IsNull() || bd > limit_) {
            fail("no intersection of a moved face with its neighbour near the old edge (tangent neighbour?)");
            return;
        }
        if (auto t = Handle(Geom_TrimmedCurve)::DownCast(best); !t.IsNull() && t->BasisCurve()->IsPeriodic())
            best = t->BasisCurve();
        // run the same way as the old curve
        gp_Pnt q;
        gp_Vec t_old, t_new;
        old->D1(0.5 * (f + l), q, t_old);
        best->D1(project(best, pm, 0.0), q, t_new);
        if (t_old.Dot(t_new) < 0)
            best = best->Reversed();
        ei.curve = best;
        ei.ref0 = project(best, pa, 0.0);
        ei.ref1 = project(best, pb, ei.ref0);
        if (best->IsPeriodic()) {
            const double T = best->Period();
            if (ei.v0.IsSame(ei.v1))
                ei.ref1 = ei.ref0 + T; // a closed edge (a hole's circle) goes once round
            else
                while (ei.ref1 <= ei.ref0)
                    ei.ref1 += T;
        }
    }

    const VertexInfo &vertex(const TopoDS_Vertex &V) {
        if (const VertexInfo *hit = vertices_.Seek(V))
            return *hit;
        VertexInfo vi;
        const gp_Pnt p0 = BRep_Tool::Pnt(V);
        vi.p = p0;
        const int iv = v2f_.FindIndex(V);
        std::vector<TopoDS_Face> fs;
        if (iv)
            for (const TopoDS_Shape &s : v2f_(iv)) {
                fs.push_back(TopoDS::Face(s));
                vi.changed = vi.changed || moved(s);
            }
        if (vi.changed) {
            // an adjacent edge's (new or kept) curve meets the surface of another adjacent face
            double bd = kBig;
            gp_Pnt best = p0;
            const int ie = v2e_.FindIndex(V);
            std::vector<TopoDS_Edge> es;
            if (ie)
                for (const TopoDS_Shape &s : v2e_(ie))
                    es.push_back(TopoDS::Edge(s));
            for (const TopoDS_Edge &e : es) {
                const EdgeInfo &ei = edge(e);
                if (ei.curve.IsNull())
                    continue;
                const TopTools_ListOfShape &ef = faces_of_edge(e);
                for (const TopoDS_Face &f : fs) {
                    bool on_edge = false;
                    for (const TopoDS_Shape &s : ef)
                        on_edge = on_edge || s.IsSame(f);
                    if (on_edge)
                        continue;
                    GeomAPI_IntCS cs;
                    try {
                        cs.Perform(ei.curve, surface(f));
                    } catch (const Standard_Failure &) {
                        continue;
                    }
                    if (!cs.IsDone())
                        continue;
                    for (int i = 1; i <= cs.NbPoints(); ++i) {
                        const double d = cs.Point(i).Distance(p0);
                        if (d < bd) {
                            bd = d;
                            best = cs.Point(i);
                        }
                    }
                }
            }
            if (bd == kBig) {
                // only two faces meet here: the vertex slides along a re-intersected edge
                for (const TopoDS_Edge &e : es) {
                    const EdgeInfo &ei = edge(e);
                    if (!ei.changed || ei.curve.IsNull())
                        continue;
                    GeomAPI_ProjectPointOnCurve pr(p0, ei.curve);
                    if (pr.NbPoints() > 0 && pr.LowerDistance() < bd) {
                        bd = pr.LowerDistance();
                        best = pr.NearestPoint();
                    }
                }
            }
            if (bd > limit_)
                fail("no new position for a vertex of a moved face near the old one (tangent neighbour?)");
            else
                vi.p = best;
        }
        return *vertices_.Bound(V, vi);
    }
};

// Move the listed planar faces of the one solid in `shape` onto their planes and re-intersect their
// neighbours. Raises std::out_of_range / std::invalid_argument on bad input and std::runtime_error when the
// rebuild or its checks fail.
inline Result replace_face_planes(const TopoDS_Shape &shape, const std::vector<FaceMove> &moves, double tol,
                                  double max_tol) {
    if (shape.IsNull())
        throw std::invalid_argument("replace_face_plane: null shape");
    if (moves.empty())
        throw std::invalid_argument("replace_face_plane: no faces to move");
    if (tol <= 0)
        tol = 1e-6;
    if (max_tol <= 0)
        max_tol = 1000.0 * tol;
    TopoDS_Shape solid;
    int n_solids = 0;
    for (TopExp_Explorer x(shape, TopAbs_SOLID); x.More(); x.Next(), ++n_solids)
        solid = x.Current();
    if (n_solids != 1)
        throw std::invalid_argument("replace_face_plane: the shape must hold exactly one solid, it holds " +
                                    std::to_string(n_solids));
    std::vector<TopoDS_Face> faces; // the faces() order of the input shape
    for (TopExp_Explorer x(shape, TopAbs_FACE); x.More(); x.Next())
        faces.push_back(TopoDS::Face(x.Current()));

    std::vector<std::pair<TopoDS_Face, gp_Pln>> planes;
    NCollection_DataMap<TopoDS_Shape, int, TopTools_ShapeMapHasher> seen;
    for (const FaceMove &m : moves) {
        if (m.face < 0 || m.face >= (int) faces.size())
            throw std::out_of_range("replace_face_plane: face index " + std::to_string(m.face) + " out of range (" +
                                    std::to_string(faces.size()) + " faces)");
        const TopoDS_Face &F = faces[m.face];
        const std::string tag = "replace_face_plane: face " + std::to_string(m.face);
        if (seen.IsBound(F))
            throw std::invalid_argument(tag + " is listed twice");
        seen.Bind(F, m.face);
        Handle(Geom_Surface) s = BRep_Tool::Surface(F);
        if (auto t = Handle(Geom_RectangularTrimmedSurface)::DownCast(s); !t.IsNull())
            s = t->BasisSurface();
        const auto old = Handle(Geom_Plane)::DownCast(s);
        if (old.IsNull())
            throw std::invalid_argument(tag + " is not planar");
        const gp_Vec nv(m.normal[0], m.normal[1], m.normal[2]);
        if (nv.Magnitude() < 1e-12)
            throw std::invalid_argument(tag + ": zero plane normal");
        gp_Dir n(nv);
        const gp_Ax3 oa = old->Pln().Position();
        const double c = n.Dot(oa.Direction());
        if (std::abs(c) < 0.5)
            throw std::invalid_argument(tag + ": the new plane is more than 60 degrees from the face's plane");
        if (c < 0)
            n.Reverse(); // keep the surface's sense: the face orientation and its wires stay as they are
        const gp_Pln target(gp_Pnt(m.origin[0], m.origin[1], m.origin[2]), n);
        // the old frame carried onto the new plane, so the face's uv stays close to the old one
        const gp_Pnt o = oa.Location().Translated(-target.SignedDistance(oa.Location()) * gp_Vec(n));
        gp_Vec xd(oa.XDirection());
        xd -= xd.Dot(gp_Vec(n)) * gp_Vec(n);
        planes.emplace_back(F, gp_Pln(gp_Ax3(o, n, gp_Dir(xd))));
    }

    Result r;
    r.volume_before = solid_volume(solid);
    r.n_faces = count_of(solid, TopAbs_FACE);
    r.n_moved_faces = (int) planes.size();
    Handle(PlaneReplace) mod = new PlaneReplace(solid, planes, tol);
    TopoDS_Shape res;
    try {
        BRepTools_Modifier md(solid, mod);
        if (!mod->error.empty())
            throw std::runtime_error("replace_face_plane: " + mod->error);
        if (!md.IsDone())
            throw std::runtime_error("replace_face_plane: the rebuild did not complete");
        res = md.ModifiedShape(solid);
        if (res.IsNull())
            throw std::runtime_error("replace_face_plane: the rebuild gave a null shape");
        BRepLib::SameParameter(res, tol, true);
        // vertex shifts and the moved faces' plane deviation, through the modifier's own mapping
        TopTools_IndexedMapOfShape vm;
        TopExp::MapShapes(solid, TopAbs_VERTEX, vm);
        for (int i = 1; i <= vm.Extent(); ++i) {
            const TopoDS_Shape nv = md.ModifiedShape(vm(i));
            const double d = BRep_Tool::Pnt(TopoDS::Vertex(vm(i))).Distance(BRep_Tool::Pnt(TopoDS::Vertex(nv)));
            r.max_vertex_shift = std::max(r.max_vertex_shift, d);
            if (d > 0)
                ++r.n_moved_vertices;
        }
        for (const auto &[F, pln] : planes)
            for (TopExp_Explorer x(md.ModifiedShape(F), TopAbs_VERTEX); x.More(); x.Next())
                r.max_plane_deviation =
                    std::max(r.max_plane_deviation, pln.Distance(BRep_Tool::Pnt(TopoDS::Vertex(x.Current()))));
    } catch (const Standard_Failure &e) {
        const char *msg = e.what();
        throw std::runtime_error(std::string("replace_face_plane: the rebuild raised ") + typeid(e).name() +
                                 (msg && *msg ? std::string(": ") + msg : std::string()));
    }
    r.n_changed_edges = mod->n_changed_edges;

    // native validation: a bad shape is never returned
    const std::string why = "replace_face_plane: the rebuilt solid ";
    if (!BRepCheck_Analyzer(res, true).IsValid())
        throw std::runtime_error(why + "is not valid (BRepCheck)");
    if (count_of(res, TopAbs_SOLID) != 1 || count_of(res, TopAbs_SHELL) != 1)
        throw std::runtime_error(why + "is not one solid with one shell");
    if (!platecore::shell_closed(res))
        throw std::runtime_error(why + "has an open shell");
    if (count_of(res, TopAbs_FACE) != r.n_faces)
        throw std::runtime_error(why + "changed its face count");
    r.volume_after = solid_volume(res);
    if (!(r.volume_after > 0))
        throw std::runtime_error(why + "has no positive volume");
    r.max_tolerance = max_tolerance_of(res);
    if (r.max_tolerance > max_tol)
        throw std::runtime_error(why + "needs a tolerance of " + std::to_string(r.max_tolerance) + " (max_tol " +
                                 std::to_string(max_tol) + ")");
    if (r.max_plane_deviation > std::max(r.max_tolerance, tol) * 10.0)
        throw std::runtime_error(why + "has a moved face's vertex off its plane by " +
                                 std::to_string(r.max_plane_deviation));
    r.shape = res;
    return r;
}

// Sew faces into exactly one closed, valid solid with all the faces, or raise.
inline TopoDS_Shape sew_solid(const std::vector<TopoDS_Shape> &faces, double tol) {
    if (tol <= 0)
        tol = 1e-6;
    BRepBuilderAPI_Sewing sewer(tol);
    int n_in = 0;
    for (const TopoDS_Shape &f : faces) {
        if (f.IsNull())
            continue;
        for (TopExp_Explorer x(f, TopAbs_FACE); x.More(); x.Next(), ++n_in)
            sewer.Add(x.Current());
    }
    if (n_in == 0)
        throw std::invalid_argument("sew_solid: no faces");
    try {
        sewer.Perform();
    } catch (const Standard_Failure &e) {
        throw std::runtime_error(std::string("sew_solid: sewing failed: ") + e.GetMessageString());
    }
    const TopoDS_Shape sewn = sewer.SewedShape();
    if (sewn.IsNull())
        throw std::runtime_error("sew_solid: sewing gave a null shape");
    if (sewer.NbFreeEdges() != 0)
        throw std::runtime_error("sew_solid: " + std::to_string(sewer.NbFreeEdges()) + " free edges (open shell)");
    if (sewer.NbMultipleEdges() != 0)
        throw std::runtime_error("sew_solid: " + std::to_string(sewer.NbMultipleEdges()) +
                                 " edges shared by more than two faces");
    std::vector<TopoDS_Shell> shells;
    for (TopExp_Explorer x(sewn, TopAbs_SHELL); x.More(); x.Next())
        shells.push_back(TopoDS::Shell(x.Current()));
    if (shells.size() != 1)
        throw std::runtime_error("sew_solid: sewing gave " + std::to_string(shells.size()) + " shells, not one");
    if (count_of(sewn, TopAbs_FACE) != n_in || count_of(shells[0], TopAbs_FACE) != n_in)
        throw std::runtime_error("sew_solid: sewing dropped or left out faces");
    BRepBuilderAPI_MakeSolid ms(shells[0]);
    if (!ms.IsDone())
        throw std::runtime_error("sew_solid: no solid from the sewn shell");
    TopoDS_Solid solid = ms.Solid();
    BRepLib::OrientClosedSolid(solid);
    if (!BRepCheck_Analyzer(solid, true).IsValid())
        throw std::runtime_error("sew_solid: the sewn solid is not valid (BRepCheck)");
    if (!platecore::shell_closed(solid))
        throw std::runtime_error("sew_solid: the sewn shell is not closed");
    if (!(solid_volume(solid) > 0))
        throw std::runtime_error("sew_solid: the sewn solid has no positive volume");
    return solid;
}

} // namespace adacpp::rfp
