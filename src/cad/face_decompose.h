#ifndef ADACPP_CAD_FACE_DECOMPOSE_H
#define ADACPP_CAD_FACE_DECOMPOSE_H

// Face -> plain data, for exporters that author B-rep topology themselves (ACIS SAT, STEP).
//
// For any OCC face this returns the surface with its defining data and each wire in traversal
// order, with every edge's 3D curve (type plus data), the curve parameters at the edge's start and
// end in traversal order, and the edge's pcurve with its sense relative to the 3D curve. That is
// what an OCC-based exporter otherwise reads per edge through BRep_Tool::Curve(first, last),
// BRep_Tool::CurveOnSurface and the edge's TopAbs orientation.
//
// Header-only and OCC-only (no nanobind), so the C++ tests can include it directly.

#include <BRepAdaptor_Curve.hxx>
#include <BRepAdaptor_Surface.hxx>
#include <BRepTools.hxx>
#include <BRepTools_WireExplorer.hxx>
#include <BRep_Tool.hxx>
#include <Geom2dConvert.hxx>
#include <Geom2d_BSplineCurve.hxx>
#include <Geom2d_Curve.hxx>
#include <Geom2d_TrimmedCurve.hxx>
#include <GeomAbs_CurveType.hxx>
#include <GeomAbs_SurfaceType.hxx>
#include <GeomConvert.hxx>
#include <GeomConvert_ApproxCurve.hxx>
#include <GeomConvert_ApproxSurface.hxx>
#include <Geom_BSplineCurve.hxx>
#include <Geom_BSplineSurface.hxx>
#include <Geom_BezierCurve.hxx>
#include <Geom_BezierSurface.hxx>
#include <Geom_RectangularTrimmedSurface.hxx>
#include <Geom_Surface.hxx>
#include <Standard_Failure.hxx>
#include <TopAbs_Orientation.hxx>
#include <TopExp.hxx>
#include <TopExp_Explorer.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Edge.hxx>
#include <TopoDS_Face.hxx>
#include <TopoDS_Shape.hxx>
#include <TopoDS_Vertex.hxx>
#include <TopoDS_Wire.hxx>
#include <gp_Ax3.hxx>
#include <gp_Circ.hxx>
#include <gp_Elips.hxx>
#include <gp_Lin.hxx>
#include <gp_Pnt.hxx>
#include <gp_Pnt2d.hxx>

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace adacpp::face_decompose {

using Vec3 = std::array<double, 3>;

inline Vec3 v3(const gp_XYZ &p) {
    return {p.X(), p.Y(), p.Z()};
}

// A 3D curve. `type` picks which members are filled:
//   "line"     location (a point on it), direction (unit);           C(t) = location + t*direction
//   "circle"   location (centre), axis, x_direction, y_direction, radius;
//              C(t) = location + radius*(cos t * x_direction + sin t * y_direction)
//   "ellipse"  as circle with major_radius (along x_direction) and minor_radius (along y_direction)
//   "bspline"  degree, poles, knots, multiplicities, weights (empty = non-rational), closed, periodic
//   "none"     no 3D curve (a degenerated edge, e.g. a sphere pole): only the edge's points apply
// Hyperbolas, parabolas, Bezier, offset and other curves come back as "bspline" with
// approximated=true (a Bezier converts exactly and keeps approximated=false).
struct Curve3dData {
    std::string type = "none";
    Vec3 location{}, direction{}, axis{}, x_direction{}, y_direction{};
    double radius = 0.0, major_radius = 0.0, minor_radius = 0.0;
    int degree = 0;
    std::vector<Vec3> poles;
    std::vector<double> knots;
    std::vector<int> multiplicities;
    std::vector<double> weights;
    bool closed = false, periodic = false;
    bool approximated = false;
};

// A 2D curve in the face's (u, v) parameter space, always as a B-spline.
struct Pcurve2dData {
    int degree = 0;
    std::vector<std::array<double, 2>> poles;
    std::vector<double> knots;
    std::vector<int> multiplicities;
    std::vector<double> weights; // empty = non-rational
    bool closed = false, periodic = false;
};

// One edge as the wire traverses it.
struct DecomposedEdge {
    // The 3D points the wire passes through at this edge's start and end (oriented vertices).
    Vec3 start{}, end{};
    Curve3dData curve;
    // Parameters on `curve` at `start` and at `end`: t_start > t_end when the edge runs against
    // the curve. Both 0 for a degenerated edge.
    double t_start = 0.0, t_end = 0.0;
    // true: the wire runs this edge along its 3D curve's direction (TopAbs_FORWARD).
    bool same_sense = true;
    bool degenerated = false;
    // A seam edge (closed surface) appears twice in its wire, once per pcurve.
    bool seam = false;

    bool has_pcurve = false;
    Pcurve2dData pcurve;
    // Parameters on `pcurve` at `start` and at `end`, in traversal order like t_start/t_end.
    double pcurve_t_start = 0.0, pcurve_t_end = 0.0;
    // true: the pcurve's parameter increases in the same direction as the 3D curve's.
    bool pcurve_same_sense = true;
};

// A surface. `type` picks which members are filled. The frame is the surface's gp_Ax3:
// location, axis (main direction), x_direction, y_direction (y = axis x x_direction when the frame
// is right-handed; `direct` says whether it is).
//   "plane"    S(u,v) = location + u*x_direction + v*y_direction; normal = axis when direct
//   "cylinder" radius
//   "cone"     radius (at location), semi_angle
//   "sphere"   radius
//   "torus"    major_radius, minor_radius
//   "bspline"  u_degree, v_degree, poles[n_u][n_v], u/v knots and multiplicities,
//              weights[n_u][n_v] (empty = non-rational), u/v closed and periodic
// Other kinds (surface of revolution / extrusion, offset, Bezier) come back as "bspline" with
// converted=true; the pcurves then refer to the original surface's parameters, so a consumer must
// re-project them (a Bezier surface converts exactly and keeps its parameters).
struct SurfaceData {
    std::string type;
    Vec3 location{}, axis{}, x_direction{}, y_direction{};
    bool direct = true;
    double radius = 0.0, semi_angle = 0.0, major_radius = 0.0, minor_radius = 0.0;
    int u_degree = 0, v_degree = 0;
    std::vector<std::vector<Vec3>> poles;
    std::vector<double> u_knots, v_knots;
    std::vector<int> u_multiplicities, v_multiplicities;
    std::vector<std::vector<double>> weights;
    bool u_closed = false, v_closed = false, u_periodic = false, v_periodic = false;
    bool converted = false;
};

struct DecomposedFace {
    SurfaceData surface;
    // true: the face's outward side is the surface's normal side (TopAbs_FORWARD).
    bool same_sense = true;
    // wires[0] is the outer wire, the rest are holes. Each runs in face traversal order: edge k's
    // `end` is edge k+1's `start`.
    std::vector<std::vector<DecomposedEdge>> wires;
};

namespace detail {

inline void fill_frame(SurfaceData &s, const gp_Ax3 &ax) {
    s.location = v3(ax.Location().XYZ());
    s.axis = v3(ax.Direction().XYZ());
    s.x_direction = v3(ax.XDirection().XYZ());
    s.y_direction = v3(ax.YDirection().XYZ());
    s.direct = ax.Direct();
}

inline void fill_bspline_surface(SurfaceData &s, const Handle(Geom_BSplineSurface) & bs) {
    s.type = "bspline";
    s.u_degree = bs->UDegree();
    s.v_degree = bs->VDegree();
    const int nu = bs->NbUPoles(), nv = bs->NbVPoles();
    s.poles.assign(nu, std::vector<Vec3>(nv));
    const bool rational = bs->IsURational() || bs->IsVRational();
    if (rational)
        s.weights.assign(nu, std::vector<double>(nv, 1.0));
    for (int u = 1; u <= nu; ++u)
        for (int v = 1; v <= nv; ++v) {
            s.poles[u - 1][v - 1] = v3(bs->Pole(u, v).XYZ());
            if (rational)
                s.weights[u - 1][v - 1] = bs->Weight(u, v);
        }
    for (int i = 1; i <= bs->NbUKnots(); ++i) {
        s.u_knots.push_back(bs->UKnot(i));
        s.u_multiplicities.push_back(bs->UMultiplicity(i));
    }
    for (int i = 1; i <= bs->NbVKnots(); ++i) {
        s.v_knots.push_back(bs->VKnot(i));
        s.v_multiplicities.push_back(bs->VMultiplicity(i));
    }
    s.u_closed = bs->IsUClosed();
    s.v_closed = bs->IsVClosed();
    s.u_periodic = bs->IsUPeriodic();
    s.v_periodic = bs->IsVPeriodic();
}

inline SurfaceData surface_data(const TopoDS_Face &face) {
    SurfaceData s;
    BRepAdaptor_Surface ad(face, Standard_False); // untrimmed: the whole underlying surface
    switch (ad.GetType()) {
    case GeomAbs_Plane:
        s.type = "plane";
        fill_frame(s, ad.Plane().Position());
        return s;
    case GeomAbs_Cylinder:
        s.type = "cylinder";
        fill_frame(s, ad.Cylinder().Position());
        s.radius = ad.Cylinder().Radius();
        return s;
    case GeomAbs_Cone:
        s.type = "cone";
        fill_frame(s, ad.Cone().Position());
        s.radius = ad.Cone().RefRadius();
        s.semi_angle = ad.Cone().SemiAngle();
        return s;
    case GeomAbs_Sphere:
        s.type = "sphere";
        fill_frame(s, ad.Sphere().Position());
        s.radius = ad.Sphere().Radius();
        return s;
    case GeomAbs_Torus:
        s.type = "torus";
        fill_frame(s, ad.Torus().Position());
        s.major_radius = ad.Torus().MajorRadius();
        s.minor_radius = ad.Torus().MinorRadius();
        return s;
    case GeomAbs_BSplineSurface:
        fill_bspline_surface(s, ad.BSpline());
        return s;
    case GeomAbs_BezierSurface:
        // Exact, and the parameters are kept, so the pcurves still apply.
        fill_bspline_surface(s, GeomConvert::SurfaceToBSplineSurface(ad.Bezier()));
        return s;
    default:
        break;
    }
    // Revolution, extrusion, offset, other: a B-spline over the face's parameter bounds.
    Handle(Geom_Surface) surf = BRep_Tool::Surface(face);
    double u0 = 0.0, u1 = 0.0, v0 = 0.0, v1 = 0.0;
    BRepTools::UVBounds(face, u0, u1, v0, v1);
    Handle(Geom_BSplineSurface) bs;
    try {
        bs = GeomConvert::SurfaceToBSplineSurface(new Geom_RectangularTrimmedSurface(surf, u0, u1, v0, v1));
    } catch (const Standard_Failure &) {
        bs.Nullify();
    }
    if (bs.IsNull()) {
        GeomConvert_ApproxSurface approx(new Geom_RectangularTrimmedSurface(surf, u0, u1, v0, v1), 1e-6, GeomAbs_C1,
                                         GeomAbs_C1, 9, 9, 50, 0);
        if (!approx.HasResult())
            throw std::runtime_error("decompose_face: cannot express the face's surface as a B-spline");
        bs = approx.Surface();
    }
    fill_bspline_surface(s, bs);
    s.converted = true;
    return s;
}

inline void fill_bspline_curve(Curve3dData &c, const Handle(Geom_BSplineCurve) & b) {
    c.type = "bspline";
    c.degree = b->Degree();
    for (int i = 1; i <= b->NbPoles(); ++i)
        c.poles.push_back(v3(b->Pole(i).XYZ()));
    for (int i = 1; i <= b->NbKnots(); ++i) {
        c.knots.push_back(b->Knot(i));
        c.multiplicities.push_back(b->Multiplicity(i));
    }
    if (b->IsRational())
        for (int i = 1; i <= b->NbPoles(); ++i)
            c.weights.push_back(b->Weight(i));
    c.closed = b->IsClosed();
    c.periodic = b->IsPeriodic();
}

// The edge's 3D curve and its (first, last) parameters, in the curve's own direction.
inline Curve3dData curve_data(const TopoDS_Edge &edge, double &first, double &last) {
    Curve3dData c;
    Handle(BRepAdaptor_Curve) ad = new BRepAdaptor_Curve(edge);
    first = ad->FirstParameter();
    last = ad->LastParameter();
    switch (ad->GetType()) {
    case GeomAbs_Line: {
        const gp_Lin l = ad->Line();
        c.type = "line";
        c.location = v3(l.Location().XYZ());
        c.direction = v3(l.Direction().XYZ());
        return c;
    }
    case GeomAbs_Circle: {
        const gp_Circ ci = ad->Circle();
        c.type = "circle";
        c.location = v3(ci.Location().XYZ());
        c.axis = v3(ci.Axis().Direction().XYZ());
        c.x_direction = v3(ci.XAxis().Direction().XYZ());
        c.y_direction = v3(ci.YAxis().Direction().XYZ());
        c.radius = ci.Radius();
        return c;
    }
    case GeomAbs_Ellipse: {
        const gp_Elips el = ad->Ellipse();
        c.type = "ellipse";
        c.location = v3(el.Location().XYZ());
        c.axis = v3(el.Axis().Direction().XYZ());
        c.x_direction = v3(el.XAxis().Direction().XYZ());
        c.y_direction = v3(el.YAxis().Direction().XYZ());
        c.major_radius = el.MajorRadius();
        c.minor_radius = el.MinorRadius();
        return c;
    }
    case GeomAbs_BSplineCurve:
        fill_bspline_curve(c, ad->BSpline());
        return c;
    case GeomAbs_BezierCurve:
        fill_bspline_curve(c, GeomConvert::CurveToBSplineCurve(ad->Bezier()));
        return c;
    default:
        break;
    }
    // Hyperbola, parabola, offset, other: approximated over the edge's range. The approximation
    // keeps that range as its parameter range; read it back regardless.
    GeomConvert_ApproxCurve approx(ad, 1e-7, GeomAbs_C2, 100, 9);
    if (!approx.HasResult())
        throw std::runtime_error("decompose_face: cannot express an edge's 3D curve as a B-spline");
    const Handle(Geom_BSplineCurve) b = approx.Curve();
    fill_bspline_curve(c, b);
    c.approximated = true;
    first = b->FirstParameter();
    last = b->LastParameter();
    return c;
}

inline void fill_pcurve(Pcurve2dData &p, const Handle(Geom2d_BSplineCurve) & b) {
    p.degree = b->Degree();
    for (int i = 1; i <= b->NbPoles(); ++i) {
        const gp_Pnt2d q = b->Pole(i);
        p.poles.push_back({q.X(), q.Y()});
    }
    for (int i = 1; i <= b->NbKnots(); ++i) {
        p.knots.push_back(b->Knot(i));
        p.multiplicities.push_back(b->Multiplicity(i));
    }
    if (b->IsRational())
        for (int i = 1; i <= b->NbPoles(); ++i)
            p.weights.push_back(b->Weight(i));
    p.closed = b->IsClosed();
    p.periodic = b->IsPeriodic();
}

inline DecomposedEdge edge_data(const TopoDS_Edge &edge, const TopoDS_Face &face) {
    DecomposedEdge out;
    const bool forward = edge.Orientation() != TopAbs_REVERSED;
    out.same_sense = forward;
    // Oriented vertices: the points the wire passes through, in traversal order.
    const TopoDS_Vertex vs = TopExp::FirstVertex(edge, Standard_True);
    const TopoDS_Vertex ve = TopExp::LastVertex(edge, Standard_True);
    if (!vs.IsNull())
        out.start = v3(BRep_Tool::Pnt(vs).XYZ());
    if (!ve.IsNull())
        out.end = v3(BRep_Tool::Pnt(ve).XYZ());
    out.degenerated = BRep_Tool::Degenerated(edge);
    out.seam = BRep_Tool::IsClosed(edge, face);

    double f = 0.0, l = 0.0;
    if (!out.degenerated) {
        out.curve = curve_data(edge, f, l);
        out.t_start = forward ? f : l;
        out.t_end = forward ? l : f;
    }

    // The pcurve for this edge's orientation in the face (for a seam, the one this use walks).
    double pf = 0.0, pl = 0.0;
    const Handle(Geom2d_Curve) c2d = BRep_Tool::CurveOnSurface(edge, face, pf, pl);
    if (c2d.IsNull() || !(pl > pf))
        return out;
    Handle(Geom2d_BSplineCurve) b2;
    try {
        b2 = Geom2dConvert::CurveToBSplineCurve(new Geom2d_TrimmedCurve(c2d, pf, pl));
    } catch (const Standard_Failure &) {
        return out;
    }
    if (b2.IsNull())
        return out;
    fill_pcurve(out.pcurve, b2);
    out.has_pcurve = true;
    // The conversion keeps a line's parameters but not, e.g., a circle's: read the B-spline's own.
    const double bf = b2->FirstParameter(), bl = b2->LastParameter();

    // Sense against the 3D curve, measured: the pcurve point a quarter along, lifted onto the
    // surface, lies nearer the 3D curve's quarter point when both run the same way. Quarter
    // points rather than ends so that a closed edge (start = end) still decides.
    bool pc_same = true;
    if (!out.degenerated) {
        BRepAdaptor_Surface surf(face, Standard_False);
        BRepAdaptor_Curve c3(edge);
        const gp_Pnt2d uv = b2->Value(bf + 0.25 * (bl - bf));
        const gp_Pnt on_surf = surf.Value(uv.X(), uv.Y());
        const double d_same = on_surf.Distance(c3.Value(f + 0.25 * (l - f)));
        const double d_opp = on_surf.Distance(c3.Value(f + 0.75 * (l - f)));
        pc_same = d_same <= d_opp;
    }
    out.pcurve_same_sense = pc_same;
    // Traversal order: along the 3D curve for a forward edge, against it for a reversed one; the
    // pcurve follows the 3D curve when same-sensed. A degenerated edge has only its pcurve and
    // the edge orientation says which way it is walked.
    const bool pc_forward = out.degenerated ? forward : (forward == pc_same);
    out.pcurve_t_start = pc_forward ? bf : bl;
    out.pcurve_t_end = pc_forward ? bl : bf;
    return out;
}

} // namespace detail

// Decompose a face (or the first face of a shape). Throws std::invalid_argument when the shape
// holds no face.
inline DecomposedFace decompose_face(const TopoDS_Shape &shape) {
    TopoDS_Face face;
    if (!shape.IsNull() && shape.ShapeType() == TopAbs_FACE) {
        face = TopoDS::Face(shape);
    } else {
        TopExp_Explorer exp;
        if (!shape.IsNull())
            exp.Init(shape, TopAbs_FACE);
        if (shape.IsNull() || !exp.More())
            throw std::invalid_argument("decompose_face: shape has no face");
        face = TopoDS::Face(exp.Current());
    }

    DecomposedFace out;
    out.surface = detail::surface_data(face);
    out.same_sense = face.Orientation() != TopAbs_REVERSED;

    // Outer wire first, then the holes in explorer order.
    const TopoDS_Wire outer = BRepTools::OuterWire(face);
    std::vector<TopoDS_Wire> wires;
    if (!outer.IsNull())
        wires.push_back(outer);
    for (TopExp_Explorer we(face, TopAbs_WIRE); we.More(); we.Next()) {
        const TopoDS_Wire w = TopoDS::Wire(we.Current());
        if (!outer.IsNull() && w.IsSame(outer))
            continue;
        wires.push_back(w);
    }
    for (const TopoDS_Wire &w : wires) {
        std::vector<DecomposedEdge> edges;
        for (BRepTools_WireExplorer ee(w, face); ee.More(); ee.Next())
            edges.push_back(detail::edge_data(ee.Current(), face));
        if (!edges.empty())
            out.wires.push_back(std::move(edges));
    }
    return out;
}

} // namespace adacpp::face_decompose

#endif // ADACPP_CAD_FACE_DECOMPOSE_H
