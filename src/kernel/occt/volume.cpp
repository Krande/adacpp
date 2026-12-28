// The volume of a shape, and that of one cut again and again without measuring all of it each time.
#include <cmath>

#include <BRepAdaptor_Curve.hxx>
#include <BRepAdaptor_Surface.hxx>
#include <BRepGProp_Domain.hxx>
#include <BRepGProp_Face.hxx>
#include <BRepGProp_Vinert.hxx>
#include <BRep_Tool.hxx>
#include <Geom2dAdaptor_Curve.hxx>
#include <GeomAdaptor_Surface.hxx>
#include <NCollection_DataMap.hxx>
#include <TopExp_Explorer.hxx>
#include <TopTools_ShapeMapHasher.hxx>
#include <TopoDS.hxx>
#include <gp_Circ.hxx>
#include <gp_Cone.hxx>
#include <gp_Cylinder.hxx>

#include "convert.h"

namespace adacpp::kernel::occt {

// What each face spans with one point, turned forward. The sum over a closed shell is its volume.
struct FaceVolumes {
    gp_Pnt about;
    NCollection_DataMap<TopoDS_Shape, double, TopTools_ShapeMapHasher> of;
};

namespace {

gp_Pnt a_point_of(const TopoDS_Shape &s) {
    return BRep_Tool::Pnt(TopoDS::Vertex(TopExp_Explorer(s, TopAbs_VERTEX).Current()));
}

// A plane face between lines and arcs, in closed form. False for any other.
bool spanned_by_plane(const TopoDS_Face &f, const gp_Pnt &about, double &volume) {
    if (BRepAdaptor_Surface(f, false).GetType() != GeomAbs_Plane)
        return false;
    gp_Vec area(0, 0, 0), at(0, 0, 0);
    for (TopExp_Explorer x(f, TopAbs_EDGE); x.More(); x.Next()) {
        const TopoDS_Edge &e = TopoDS::Edge(x.Current());
        if (e.Orientation() != TopAbs_FORWARD && e.Orientation() != TopAbs_REVERSED)
            continue;
        const BRepAdaptor_Curve c(e);
        if (c.GetType() != GeomAbs_Line && c.GetType() != GeomAbs_Circle)
            return false;
        const double t0 = c.FirstParameter(), t1 = c.LastParameter(), way = e.Orientation() == TopAbs_FORWARD ? 1 : -1;
        at = gp_Vec(about, c.Value(t0));
        area += at.Crossed(gp_Vec(about, c.Value(t1))) * way;
        if (c.GetType() == GeomAbs_Circle) {
            const gp_Circ k = c.Circle();
            const gp_Vec axis(k.XAxis().Direction().Crossed(k.YAxis().Direction()));
            area += axis * (way * k.Radius() * k.Radius() * (t1 - t0 - std::sin(t1 - t0)));
        }
    }
    volume = at.Dot(area) / 6;
    return true;
}

// A cylinder's or cone's face between circles and lines along its axis or to its tip, in closed form: by Green's
// theorem over its boundary in (u, v), where these are straight and along u or v. False for any other.
bool spanned_by_cone(const TopoDS_Face &f, const gp_Pnt &about, double &volume) {
    const BRepAdaptor_Surface on(f, false);
    if (on.GetType() != GeomAbs_Cylinder && on.GetType() != GeomAbs_Cone)
        return false;
    const bool cone = on.GetType() == GeomAbs_Cone;
    const gp_Ax3 at = cone ? on.Cone().Position() : on.Cylinder().Position();
    const double r = cone ? on.Cone().RefRadius() : on.Cylinder().Radius(), slope = cone ? on.Cone().SemiAngle() : 0;
    const gp_Vec from(about, at.Location());
    const double x = std::cos(slope) * from.Dot(gp_Vec(at.XDirection())),
                 y = std::cos(slope) * from.Dot(gp_Vec(at.YDirection())),
                 away = std::cos(slope) * r - std::sin(slope) * from.Dot(gp_Vec(at.Direction()));
    double sum = 0;
    gp_Vec2d gap(0, 0); // edges within the tolerance of each other can be left out of a boundary, which then is open
    for (TopExp_Explorer e(f, TopAbs_EDGE); e.More(); e.Next()) {
        const TopAbs_Orientation way = e.Current().Orientation();
        if (way != TopAbs_FORWARD && way != TopAbs_REVERSED)
            continue;
        double t0 = 0, t1 = 0;
        const Handle(Geom2d_Curve) c = BRep_Tool::CurveOnSurface(TopoDS::Edge(e.Current()), f, t0, t1);
        if (c.IsNull() || Geom2dAdaptor_Curve(c).GetType() != GeomAbs_Line)
            return false;
        const gp_Pnt2d p = c->Value(t0), q = c->Value(t1);
        constexpr double STRAIGHT = 1e-9;
        gap += gp_Vec2d(p, q) * (way == TopAbs_FORWARD ? 1 : -1);
        if (std::abs(p.X() - q.X()) <= STRAIGHT)
            continue;
        if (std::abs(p.Y() - q.Y()) > STRAIGHT * r)
            return false;
        const auto to = [&](double u) { return x * std::sin(u) - y * std::cos(u) + away * u; };
        const double v = (p.Y() + q.Y()) / 2, wide = v * (r + v * std::sin(slope) / 2);
        sum -= wide * (to(q.X()) - to(p.X())) * (way == TopAbs_FORWARD ? 1 : -1);
    }
    constexpr double CLOSED = 1e-7;
    if (std::abs(gap.X()) > CLOSED || std::abs(gap.Y()) > CLOSED * r)
        return false;
    volume = (at.Direct() ? sum : -sum) / 3;
    return true;
}

double spanned(const TopoDS_Face &f, const gp_Pnt &about) {
    double v = 0;
    if (spanned_by_plane(f, about, v) || spanned_by_cone(f, about, v))
        return v;
    // Not by BRepGProp::VolumeProperties, which takes the middle of a single face for the point.
    BRepGProp_Face on(f);
    BRepGProp_Vinert p;
    p.SetLocation(about);
    if (on.NaturalRestriction()) {
        p.Perform(on);
    } else {
        BRepGProp_Domain within(f);
        // By steps until it is known to a part of it: between curved edges the plain way can be off by some percent. A
        // spline is known better by its knots, which only the plain way goes by.
        constexpr double PART = 1e-6;
        if (GeomAdaptor_Surface(BRep_Tool::Surface(f)).GetType() < GeomAbs_BezierSurface)
            p.Perform(on, within, PART);
        else
            p.Perform(on, within);
    }
    return p.Mass();
}

} // namespace

Taken measured(const TopoDS_Shape &s, const Taken &before) {
    if (s.IsNull() || !TopExp_Explorer(s, TopAbs_VERTEX).More())
        return {s, 0, nullptr};
    auto now = std::make_shared<FaceVolumes>();
    now->about = before.faces ? before.faces->about : a_point_of(s); // near the shape: digits, far away
    Taken out{s, 0, now};
    for (TopExp_Explorer x(s, TopAbs_FACE); x.More(); x.Next()) {
        const TopAbs_Orientation way = x.Current().Orientation();
        if (way != TopAbs_FORWARD && way != TopAbs_REVERSED)
            continue;
        const double *known = before.faces ? before.faces->of.Seek(x.Current()) : nullptr;
        const double v = known ? *known : spanned(TopoDS::Face(x.Current().Oriented(TopAbs_FORWARD)), now->about);
        now->of.Bind(x.Current(), v);
        out.volume += way == TopAbs_FORWARD ? v : -v;
    }
    return out;
}

double volume_of(const TopoDS_Shape &s) {
    return measured(s, {}).volume;
}

} // namespace adacpp::kernel::occt
