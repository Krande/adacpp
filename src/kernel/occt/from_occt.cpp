// The solids of an OCCT shape as a Solid.
#include <map>

#include <BRepClass3d.hxx>
#include <BRepTools.hxx>
#include <BRepTools_WireExplorer.hxx>
#include <TopExp.hxx>
#include <TopExp_Explorer.hxx>
#include <TopoDS_Shell.hxx>
#include <TopoDS_Solid.hxx>

#include "../../cad/face_decompose.h"
#include "../../geom/neutral/ngeom_bspline.h"
#include "convert.h"

namespace adacpp::kernel::occt {

using namespace ngeom;
namespace fd = face_decompose;

namespace {

Vec3 vec(const fd::Vec3 &p) {
    return {p[0], p[1], p[2]};
}
std::vector<Vec3> vecs(const std::vector<fd::Vec3> &points) {
    std::vector<Vec3> out;
    out.reserve(points.size());
    for (const fd::Vec3 &p : points)
        out.push_back(vec(p));
    return out;
}

[[noreturn]] void cannot_give(const std::string &what) {
    throw Refusal{{Error::Code::Unsupported, what}};
}

std::shared_ptr<Surface> surface_of(const fd::SurfaceData &s) {
    const Frame f = Frame::from_axis_ref(vec(s.location), vec(s.axis), vec(s.x_direction));
    if (s.type == "plane")
        return std::make_shared<PlaneSurface>(f);
    if (s.type == "cylinder")
        return std::make_shared<CylinderSurface>(f, s.radius);
    if (s.type == "cone")
        return std::make_shared<ConeSurface>(f, s.radius, s.semi_angle);
    if (s.type == "sphere")
        return std::make_shared<SphereSurface>(f, s.radius);
    if (s.type == "torus")
        return std::make_shared<TorusSurface>(f, s.major_radius, s.minor_radius);
    if (s.type != "bspline" || s.u_periodic || s.v_periodic)
        cannot_give("surface: periodic spline");
    auto b = std::make_shared<BSplineSurface>();
    b->u_degree = s.u_degree;
    b->v_degree = s.v_degree;
    b->nu = static_cast<int>(s.poles.size());
    b->nv = static_cast<int>(s.poles[0].size());
    for (const auto &row : s.poles)
        for (const fd::Vec3 &p : row)
            b->ctrl.push_back(vec(p));
    for (const auto &row : s.weights)
        b->weights.insert(b->weights.end(), row.begin(), row.end());
    b->Uu = bspline_detail::expand_knots(s.u_knots, s.u_multiplicities);
    b->Uv = bspline_detail::expand_knots(s.v_knots, s.v_multiplicities);
    b->u_closed = s.u_closed;
    b->v_closed = s.v_closed;
    return b;
}

std::shared_ptr<Curve> curve_of(const TopoDS_Edge &e, double &first, double &last) {
    fd::Curve3dData c;
    const BRepAdaptor_Curve on(e);
    if (on.GetType() == GeomAbs_BSplineCurve) { // only the edge's stretch of it
        const Handle(Geom_BSplineCurve) part = Handle(Geom_BSplineCurve)::DownCast(on.BSpline()->Copy());
        part->Segment(on.FirstParameter(), on.LastParameter());
        first = part->FirstParameter();
        last = part->LastParameter();
        fd::detail::fill_bspline_curve(c, part);
    } else {
        c = fd::detail::curve_data(e, first, last);
    }
    if (c.type == "line")
        return std::make_shared<LineCurve>(vec(c.location), vec(c.direction));
    const Frame f = Frame::from_axis_ref(vec(c.location), vec(c.axis), vec(c.x_direction));
    if (c.type == "circle")
        return std::make_shared<CircleCurve>(f, c.radius);
    if (c.type == "ellipse")
        return std::make_shared<EllipseCurve>(f, c.major_radius, c.minor_radius);
    if (c.periodic)
        cannot_give("curve: periodic spline");
    return std::make_shared<BSplineCurve>(c.degree, vecs(c.poles), c.knots, c.multiplicities, c.weights, c.closed);
}

using EdgeIds = std::map<const TopoDS_TShape *, int>;

FaceBoundN bound_of(const TopoDS_Wire &w, const TopoDS_Face &face, EdgeIds &ids) {
    FaceBoundN b;
    b.loop = std::make_shared<LoopN>();
    for (BRepTools_WireExplorer x(w, face); x.More(); x.Next()) {
        const TopoDS_Edge &edge = x.Current();
        if (BRep_Tool::Degenerated(edge))
            continue; // a pole
        OrientedEdgeN e;
        const auto at = [](const TopoDS_Vertex &v) { return vec(fd::v3(BRep_Tool::Pnt(v).XYZ())); };
        double first = 0, last = 0;
        e.geometry = curve_of(edge, first, last);
        e.orientation = edge.Orientation() != TopAbs_REVERSED;
        e.e_start = at(TopExp::FirstVertex(edge));
        e.e_end = at(TopExp::LastVertex(edge));
        e.start = e.orientation ? e.e_start : e.e_end;
        e.end = e.orientation ? e.e_end : e.e_start;
        e.has_params = true;
        e.t_start = e.orientation ? first : last;
        e.t_end = e.orientation ? last : first;
        e.edge_id = ids.emplace(edge.TShape().get(), static_cast<int>(ids.size())).first->second;
        b.loop->edges.push_back(std::move(e));
    }
    return b;
}

std::shared_ptr<FaceSurfaceN> face_of(const TopoDS_Face &face, EdgeIds &ids) {
    auto f = std::make_shared<FaceSurfaceN>();
    const fd::SurfaceData s = fd::detail::surface_data(face);
    f->surface = surface_of(s);
    // In left-handed axes the surface's normal is the other one.
    f->same_sense = (face.Orientation() != TopAbs_REVERSED) == (s.direct || s.type == "bspline");
    const TopoDS_Wire outer = BRepTools::OuterWire(face);
    for (TopExp_Explorer x(face, TopAbs_WIRE); x.More(); x.Next()) {
        const TopoDS_Wire w = TopoDS::Wire(x.Current()); // turned as the face is
        f->bounds.insert(w.IsSame(outer) ? f->bounds.begin() : f->bounds.end(), bound_of(w, face, ids));
    }
    // A whole sphere or torus has no boundary: what OCCT bounds it with is the seam only.
    const bool closed = s.type == "sphere" || s.type == "torus";
    const Solid alone{{Piece{{f}, {}}}};
    if (closed && f->bounds.size() == 1 && open_edges(alone) == 0)
        f->bounds.clear();
    return f;
}

} // namespace

Solid from_occt(const TopoDS_Shape &s) {
    Solid out;
    if (s.IsNull())
        return out;
    EdgeIds ids;
    for (TopExp_Explorer x(s, TopAbs_SOLID); x.More(); x.Next()) {
        const TopoDS_Solid solid = TopoDS::Solid(x.Current());
        const TopoDS_Shell outer = BRepClass3d::OuterShell(solid);
        Piece p;
        for (TopExp_Explorer sh(solid, TopAbs_SHELL); sh.More(); sh.Next()) {
            Shell faces;
            for (TopExp_Explorer f(sh.Current(), TopAbs_FACE); f.More(); f.Next())
                faces.push_back(face_of(TopoDS::Face(f.Current()), ids));
            if (sh.Current().IsSame(outer))
                p.outer = std::move(faces);
            else
                p.cavities.push_back(std::move(faces));
        }
        out.pieces.push_back(std::move(p));
    }
    return out;
}

} // namespace adacpp::kernel::occt
