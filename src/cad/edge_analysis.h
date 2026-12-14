#ifndef ADACPP_CAD_EDGE_ANALYSIS_H
#define ADACPP_CAD_EDGE_ANALYSIS_H

// Per-edge geometric validity analysis of a B-rep, per solid: the measurements a CAD import
// reports as "needs repair" (edge gaps, duplicated edges, back-tracking loops, zero-width
// faces, open shells), in plain C++ data so the bindings expose no OCCT types.
//
// Edge and face indices are 0-based positions in TopExp::MapShapes order of the body.

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <BRepAdaptor_Curve.hxx>
#include <BRepCheck.hxx>
#include <BRepCheck_Analyzer.hxx>
#include <BRepCheck_Result.hxx>
#include <BRepGProp.hxx>
#include <BRepTools_WireExplorer.hxx>
#include <BRep_Tool.hxx>
#include <GCPnts_AbscissaPoint.hxx>
#include <GProp_GProps.hxx>
#include <GeomAPI_ProjectPointOnCurve.hxx>
#include <Geom_Curve.hxx>
#include <ShapeAnalysis_Edge.hxx>
#include <Standard_Failure.hxx>
#include <TopAbs_ShapeEnum.hxx>
#include <TopExp.hxx>
#include <TopExp_Explorer.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Edge.hxx>
#include <TopoDS_Face.hxx>
#include <TopoDS_Iterator.hxx>
#include <TopoDS_Shape.hxx>
#include <TopoDS_Vertex.hxx>
#include <TopoDS_Wire.hxx>
#include <TopTools_IndexedMapOfShape.hxx>
#include <gp_Pnt.hxx>

namespace adacpp::edge_analysis {

struct Options {
    int n_shortest = 5;         // how many of the shortest edges to list
    double short_factor = 10.0; // an edge shorter than short_factor * its tolerance is "short"
    double width_factor = 10.0; // a face narrower than width_factor * its tolerance is "zero-width"
    int samples = 23;           // control points per edge/face pair (ShapeAnalysis / BRepCheck use 23)
};

struct EdgeInfo {
    int index = 0;
    double length = 0.0;
    double tolerance = 0.0;
    double max_deviation = 0.0; // max distance between the 3D curve and its pcurve on each adjacent face
    int n_faces = 0;            // distinct faces using the edge
    int n_uses = 0;             // face uses (a seam counts twice on its one face)
    bool degenerated = false;
    std::array<double, 3> midpoint{0.0, 0.0, 0.0};
};

struct DuplicateEdge {
    int a = 0, b = 0;
    bool shared_vertices = false; // the same vertex objects, not just coincident points
    double max_distance = 0.0;    // max distance of a's samples from b
};

struct Backtrack {
    int face = 0, wire = 0; // wire index within the face
    int edge_a = 0, edge_b = 0;
    bool same_edge = false; // the same edge run forward then backward, else two coincident edges
};

struct FaceWidth {
    int face = 0;
    double area = 0.0, perimeter = 0.0, width = 0.0, tolerance = 0.0;
};

struct BodyReport {
    int index = 0;
    std::string kind; // "solid", "shell" or "shape"
    int n_faces = 0, n_edges = 0, n_vertices = 0;
    bool valid = false;                      // BRepCheck_Analyzer::IsValid
    std::map<std::string, int> check_status; // BRepCheck status name -> count over all sub-shapes
    std::vector<EdgeInfo> edges;
    double max_deviation = 0.0;
    std::vector<int> deviation_over_tolerance; // edges whose max_deviation exceeds their tolerance
    std::vector<int> shortest_edges;           // the n_shortest shortest, shortest first
    std::vector<int> short_edges;              // length < short_factor * tolerance
    std::vector<DuplicateEdge> duplicate_edges;
    std::vector<Backtrack> backtracking_loops;
    std::vector<FaceWidth> zero_width_faces;
    double min_face_width = 0.0;
    int min_width_face = -1;
    std::vector<int> odd_edges; // used an odd number of times: the shell is open there
    bool closed = false;
};

namespace detail {

inline double edge_length(const TopoDS_Edge &e) {
    if (BRep_Tool::Degenerated(e) || !BRep_Tool::IsGeometric(e))
        return 0.0;
    try {
        BRepAdaptor_Curve c(e);
        return GCPnts_AbscissaPoint::Length(c);
    } catch (const Standard_Failure &) {
        return 0.0;
    }
}

inline gp_Pnt edge_point(const TopoDS_Edge &e, double t) { // t in [0, 1] along the edge's range
    BRepAdaptor_Curve c(e);
    return c.Value(c.FirstParameter() + t * (c.LastParameter() - c.FirstParameter()));
}

// Distance from p to the edge's 3D curve within its range (endpoints included).
inline double point_edge_distance(const gp_Pnt &p, const TopoDS_Edge &e) {
    double f = 0.0, l = 0.0;
    const Handle(Geom_Curve) c = BRep_Tool::Curve(e, f, l);
    if (c.IsNull())
        return std::numeric_limits<double>::infinity();
    double d = std::min(p.Distance(c->Value(f)), p.Distance(c->Value(l)));
    try {
        GeomAPI_ProjectPointOnCurve proj(p, c, f, l);
        if (proj.NbPoints() > 0)
            d = std::min(d, proj.LowerDistance());
    } catch (const Standard_Failure &) {}
    return d;
}

inline std::array<double, 3> xyz(const gp_Pnt &p) {
    return {p.X(), p.Y(), p.Z()};
}

inline std::string status_name(BRepCheck_Status s) {
    std::ostringstream os;
    BRepCheck::Print(s, os);
    std::string n = os.str();
    while (!n.empty() && (n.back() == '\n' || n.back() == '\r' || n.back() == ' '))
        n.pop_back();
    return n;
}

inline BodyReport analyze_body(const TopoDS_Shape &body, int index, const char *kind, const Options &opt) {
    BodyReport r;
    r.index = index;
    r.kind = kind;
    TopTools_IndexedMapOfShape fmap, emap, vmap;
    TopExp::MapShapes(body, TopAbs_FACE, fmap);
    TopExp::MapShapes(body, TopAbs_EDGE, emap);
    TopExp::MapShapes(body, TopAbs_VERTEX, vmap);
    r.n_faces = fmap.Extent();
    r.n_edges = emap.Extent();
    r.n_vertices = vmap.Extent();

    // ── BRepCheck summary ────────────────────────────────────────────────
    try {
        BRepCheck_Analyzer ana(body, Standard_True);
        r.valid = ana.IsValid();
        TopTools_IndexedMapOfShape all;
        TopExp::MapShapes(body, all);
        for (int i = 1; i <= all.Extent(); ++i) {
            const Handle(BRepCheck_Result) &res = ana.Result(all(i));
            if (res.IsNull())
                continue;
            for (const BRepCheck_Status s : res->Status())
                if (s != BRepCheck_NoError)
                    ++r.check_status[status_name(s)];
            for (res->InitContextIterator(); res->MoreShapeInContext(); res->NextShapeInContext())
                for (const BRepCheck_Status s : res->StatusOnShape())
                    if (s != BRepCheck_NoError)
                        ++r.check_status[status_name(s)];
        }
    } catch (const Standard_Failure &) {
        r.valid = false;
        ++r.check_status["exception"];
    }

    // ── edge uses per face ───────────────────────────────────────────────
    std::vector<std::vector<int>> edge_faces(r.n_edges);
    std::vector<int> uses(r.n_edges, 0);
    for (int fi = 1; fi <= r.n_faces; ++fi) {
        for (TopExp_Explorer ex(fmap(fi), TopAbs_EDGE); ex.More(); ex.Next()) {
            const int ei = emap.FindIndex(ex.Current()) - 1;
            if (ei < 0)
                continue;
            ++uses[ei];
            auto &fs = edge_faces[ei];
            if (std::find(fs.begin(), fs.end(), fi - 1) == fs.end())
                fs.push_back(fi - 1);
        }
    }

    // ── per-edge length, tolerance and 3D-curve-vs-pcurve deviation ─────
    ShapeAnalysis_Edge sae;
    r.edges.resize(r.n_edges);
    for (int ei = 0; ei < r.n_edges; ++ei) {
        const TopoDS_Edge e = TopoDS::Edge(emap(ei + 1));
        EdgeInfo &info = r.edges[ei];
        info.index = ei;
        info.tolerance = BRep_Tool::Tolerance(e);
        info.degenerated = BRep_Tool::Degenerated(e);
        info.n_faces = static_cast<int>(edge_faces[ei].size());
        info.n_uses = uses[ei];
        info.length = edge_length(e);
        if (info.degenerated)
            continue;
        try {
            info.midpoint = xyz(edge_point(e, 0.5));
        } catch (const Standard_Failure &) {}
        for (const int fi : edge_faces[ei]) {
            double dev = 0.0;
            try {
                sae.CheckSameParameter(e, TopoDS::Face(fmap(fi + 1)), dev, opt.samples);
            } catch (const Standard_Failure &) {
                continue;
            }
            info.max_deviation = std::max(info.max_deviation, dev);
        }
        r.max_deviation = std::max(r.max_deviation, info.max_deviation);
        if (info.max_deviation > info.tolerance)
            r.deviation_over_tolerance.push_back(ei);
        if (info.length < opt.short_factor * info.tolerance)
            r.short_edges.push_back(ei);
        if (info.n_uses % 2 == 1)
            r.odd_edges.push_back(ei);
    }
    r.closed = r.odd_edges.empty() && r.n_faces > 0;

    std::vector<int> order;
    for (const EdgeInfo &e : r.edges)
        if (!e.degenerated)
            order.push_back(e.index);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return r.edges[a].length < r.edges[b].length; });
    order.resize(std::min<std::size_t>(order.size(), static_cast<std::size_t>(std::max(opt.n_shortest, 0))));
    r.shortest_edges = order;

    // ── duplicate edges: two single-use edges along the same curve between the same points ──
    std::vector<int> single;
    for (const EdgeInfo &e : r.edges)
        if (!e.degenerated && e.n_uses == 1)
            single.push_back(e.index);
    for (std::size_t i = 0; i < single.size(); ++i) {
        const TopoDS_Edge ea = TopoDS::Edge(emap(single[i] + 1));
        TopoDS_Vertex a1, a2;
        TopExp::Vertices(ea, a1, a2);
        if (a1.IsNull() || a2.IsNull())
            continue;
        for (std::size_t j = i + 1; j < single.size(); ++j) {
            const TopoDS_Edge eb = TopoDS::Edge(emap(single[j] + 1));
            TopoDS_Vertex b1, b2;
            TopExp::Vertices(eb, b1, b2);
            if (b1.IsNull() || b2.IsNull())
                continue;
            const double tol = std::max({BRep_Tool::Tolerance(ea), BRep_Tool::Tolerance(eb), BRep_Tool::Tolerance(a1),
                                         BRep_Tool::Tolerance(a2), BRep_Tool::Tolerance(b1), BRep_Tool::Tolerance(b2)});
            const gp_Pnt pa1 = BRep_Tool::Pnt(a1), pa2 = BRep_Tool::Pnt(a2);
            const gp_Pnt pb1 = BRep_Tool::Pnt(b1), pb2 = BRep_Tool::Pnt(b2);
            const bool same_dir = pa1.Distance(pb1) <= tol && pa2.Distance(pb2) <= tol;
            const bool opp_dir = pa1.Distance(pb2) <= tol && pa2.Distance(pb1) <= tol;
            if (!same_dir && !opp_dir)
                continue;
            double dmax = 0.0;
            try {
                for (int k = 1; k <= 5 && dmax <= tol; ++k)
                    dmax = std::max(dmax, point_edge_distance(edge_point(ea, k / 6.0), eb));
            } catch (const Standard_Failure &) {
                continue;
            }
            if (dmax > tol)
                continue;
            const bool shared =
                (same_dir && a1.IsSame(b1) && a2.IsSame(b2)) || (opp_dir && a1.IsSame(b2) && a2.IsSame(b1));
            r.duplicate_edges.push_back(DuplicateEdge{single[i], single[j], shared, dmax});
        }
    }

    // ── loops that back-track, and zero-width faces ──────────────────────
    r.min_face_width = std::numeric_limits<double>::infinity();
    for (int fi = 1; fi <= r.n_faces; ++fi) {
        const TopoDS_Face face = TopoDS::Face(fmap(fi));
        int wi = 0;
        for (TopoDS_Iterator it(face); it.More(); it.Next(), ++wi) {
            if (it.Value().ShapeType() != TopAbs_WIRE)
                continue;
            const TopoDS_Wire w = TopoDS::Wire(it.Value());
            std::vector<TopoDS_Edge> seq, raw;
            for (TopoDS_Iterator we(w); we.More(); we.Next())
                if (we.Value().ShapeType() == TopAbs_EDGE)
                    raw.push_back(TopoDS::Edge(we.Value()));
            try {
                for (BRepTools_WireExplorer wex(w, face); wex.More(); wex.Next())
                    seq.push_back(wex.Current());
            } catch (const Standard_Failure &) {
                seq.clear();
            }
            if (seq.size() != raw.size())
                seq = raw; // the explorer drops edges it cannot chain: fall back to stored order
            const std::size_t n = seq.size();
            if (n < 2)
                continue;
            for (std::size_t k = 0; k < n; ++k) {
                const TopoDS_Edge &e0 = seq[k];
                const TopoDS_Edge &e1 = seq[(k + 1) % n];
                if (BRep_Tool::Degenerated(e0) || BRep_Tool::Degenerated(e1))
                    continue;
                if (n == 2 && k == 1)
                    break; // a two-edge loop has one pair, seen from either side
                const int i0 = emap.FindIndex(e0) - 1, i1 = emap.FindIndex(e1) - 1;
                if (e0.IsSame(e1)) {
                    if (e0.Orientation() != e1.Orientation() && !BRep_Tool::IsClosed(e0, face))
                        r.backtracking_loops.push_back(Backtrack{fi - 1, wi, i0, i1, true});
                    continue;
                }
                const TopoDS_Vertex start0 = TopExp::FirstVertex(e0, Standard_True);
                const TopoDS_Vertex end1 = TopExp::LastVertex(e1, Standard_True);
                if (start0.IsNull() || end1.IsNull())
                    continue;
                const double tol = std::max({BRep_Tool::Tolerance(e0), BRep_Tool::Tolerance(e1),
                                             BRep_Tool::Tolerance(start0), BRep_Tool::Tolerance(end1)});
                if (BRep_Tool::Pnt(start0).Distance(BRep_Tool::Pnt(end1)) > tol)
                    continue;
                try {
                    if (point_edge_distance(edge_point(e1, 0.5), e0) <= tol)
                        r.backtracking_loops.push_back(Backtrack{fi - 1, wi, i0, i1, false});
                } catch (const Standard_Failure &) {}
            }
        }

        double perimeter = 0.0;
        for (TopExp_Explorer ex(face, TopAbs_EDGE); ex.More(); ex.Next())
            perimeter += edge_length(TopoDS::Edge(ex.Current()));
        GProp_GProps props;
        double area = 0.0;
        try {
            BRepGProp::SurfaceProperties(face, props);
            area = std::abs(props.Mass());
        } catch (const Standard_Failure &) {}
        const double width = perimeter > 0.0 ? 2.0 * area / perimeter : 0.0;
        const double ftol = BRep_Tool::Tolerance(face);
        if (width < r.min_face_width) {
            r.min_face_width = width;
            r.min_width_face = fi - 1;
        }
        if (width <= opt.width_factor * ftol)
            r.zero_width_faces.push_back(FaceWidth{fi - 1, area, perimeter, width, ftol});
    }
    if (r.n_faces == 0)
        r.min_face_width = 0.0;
    return r;
}

} // namespace detail

// One report per solid of `shape`; when it has no solids, per shell; when it has neither, one
// report for the whole shape.
inline std::vector<BodyReport> analyze(const TopoDS_Shape &shape, const Options &opt = Options()) {
    std::vector<BodyReport> out;
    if (shape.IsNull())
        return out;
    for (const auto &[type, kind] :
         {std::pair<TopAbs_ShapeEnum, const char *>{TopAbs_SOLID, "solid"}, {TopAbs_SHELL, "shell"}}) {
        TopTools_IndexedMapOfShape bodies;
        TopExp::MapShapes(shape, type, bodies);
        if (bodies.IsEmpty())
            continue;
        for (int i = 1; i <= bodies.Extent(); ++i)
            out.push_back(detail::analyze_body(bodies(i), i - 1, kind, opt));
        return out;
    }
    out.push_back(detail::analyze_body(shape, 0, "shape", opt));
    return out;
}

} // namespace adacpp::edge_analysis

#endif // ADACPP_CAD_EDGE_ANALYSIS_H
