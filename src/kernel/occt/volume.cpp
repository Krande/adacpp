// The volume of a shape, and that of one cut again and again without measuring all of it each time.
#include <algorithm>
#include <cmath>
#include <utility>

#include <BRepAdaptor_Curve.hxx>
#include <BRepAdaptor_Surface.hxx>
#include <BRepBndLib.hxx>
#include <BRepGProp_Domain.hxx>
#include <BRepGProp_Face.hxx>
#include <BRepGProp_Vinert.hxx>
#include <BRep_Tool.hxx>
#include <Bnd_Box.hxx>
#include <Geom2dAdaptor_Curve.hxx>
#include <GeomAdaptor_Surface.hxx>
#include <NCollection_Array1.hxx>
#include <NCollection_DataMap.hxx>
#include <TopExp_Explorer.hxx>
#include <TopTools_ShapeMapHasher.hxx>
#include <TopoDS.hxx>
#include <gp_Circ.hxx>
#include <gp_Cone.hxx>
#include <gp_Cylinder.hxx>
#include <math.hxx>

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

// The parts of `edges`, each in `parts` equal ones, that lie between `from` and `to`; and their Gauss points.
template <class F> double integral(const NCollection_Array1<double> &edges, int parts, double from, double to, F &&f) {
    constexpr int POINTS = 10;
    static const auto GAUSS = [] {
        std::pair<math_Vector, math_Vector> g{math_Vector(1, POINTS), math_Vector(1, POINTS)};
        math::GaussPoints(POINTS, g.first);
        math::GaussWeights(POINTS, g.second);
        return g;
    }();
    if (from > to)
        return -integral(edges, parts, to, from, f);
    double sum = 0;
    const auto over = [&](double low, double high) {
        low = std::max(low, from);
        high = std::min(high, to);
        const double half = (high - low) / (2 * parts);
        if (half > 0)
            for (int k = 0; k < parts; ++k)
                for (int i = 1; i <= POINTS; ++i)
                    sum += half * GAUSS.second(i) * f(low + half * (2 * k + 1 + GAUSS.first(i)));
    };
    over(from, edges.First());
    for (int i = edges.Lower(); i < edges.Upper(); ++i)
        over(edges(i), edges(i + 1));
    over(edges.Last(), to);
    return sum;
}

// As `spanned`, for a free-form face: by Green's theorem over its boundary in (u, v), span by span of the surface and
// the curves, and once more with the spans in halves. OCCT's integration by steps can go on without an end on such
// faces; this one takes a time that is known before, and refuses a face where the two aren't close.
double spanned_closely(const TopoDS_Face &f, const gp_Pnt &about) {
    constexpr double CLOSE = 1e-5; // of what the face spans at its size, a tenth of what a check lets pass
    constexpr double MOST = 4e7;   // points on the surface, some seconds
    const auto refuse = [] { throw Refusal{{Error::Code::Failed, "a face that can't be measured closely"}}; };
    const BRepAdaptor_Surface on(f, true);
    const int spans = on.NbUIntervals(GeomAbs_CN);
    NCollection_Array1<double> across(1, spans + 1);
    on.UIntervals(across, GeomAbs_CN);
    const auto height = [&](double u, double v) {
        gp_Pnt p;
        gp_Vec du, dv;
        on.D1(u, v, p, du, dv);
        return gp_Vec(about, p).Dot(du.Crossed(dv)) / 3;
    };
    double once = 0, twice = 0, work = 0;
    for (TopExp_Explorer e(f, TopAbs_EDGE); e.More(); e.Next()) {
        const TopAbs_Orientation way = e.Current().Orientation();
        if (way != TopAbs_FORWARD && way != TopAbs_REVERSED)
            continue;
        double t0 = 0, t1 = 0;
        const Handle(Geom2d_Curve) c = BRep_Tool::CurveOnSurface(TopoDS::Edge(e.Current()), f, t0, t1);
        if (c.IsNull())
            refuse();
        const Geom2dAdaptor_Curve curve(c, t0, t1);
        const int pieces = curve.NbIntervals(GeomAbs_CN);
        if (work += 500.0 *pieces *spans; work > MOST)
            refuse();
        NCollection_Array1<double> along(1, pieces + 1);
        curve.Intervals(along, GeomAbs_CN);
        const auto by = [&](int parts) {
            return integral(along, parts, t0, t1, [&](double t) {
                gp_Pnt2d q;
                gp_Vec2d d;
                curve.D1(t, q, d);
                return d.Y() == 0 ? 0 : d.Y() * integral(across, parts, across.First(), q.X(), [&](double u) {
                                            return height(u, q.Y());
                                        });
            });
        };
        once += way == TopAbs_FORWARD ? by(1) : -by(1);
        twice += way == TopAbs_FORWARD ? by(2) : -by(2);
    }
    Bnd_Box box;
    BRepBndLib::Add(f, box, false);
    const double size = std::sqrt(box.SquareExtent());
    if (!(std::abs(twice - once) <= CLOSE * size * size * size))
        refuse();
    return twice;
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

double close_volume_of(const std::vector<TopoDS_Shape> &solids) {
    double sum = 0;
    for (const TopoDS_Shape &s : solids) {
        const gp_Pnt about = a_point_of(s); // each about itself: digits, far away
        for (TopExp_Explorer x(s, TopAbs_FACE); x.More(); x.Next()) {
            const TopoDS_Face f = TopoDS::Face(x.Current().Oriented(TopAbs_FORWARD));
            const bool free_form = GeomAdaptor_Surface(BRep_Tool::Surface(f)).GetType() >= GeomAbs_BezierSurface;
            const double v = free_form ? spanned_closely(f, about) : spanned(f, about);
            if (x.Current().Orientation() == TopAbs_FORWARD || x.Current().Orientation() == TopAbs_REVERSED)
                sum += x.Current().Orientation() == TopAbs_FORWARD ? v : -v;
        }
    }
    return sum;
}

double volume_in(const Taken &whole, const TopoDS_Shape &solid) {
    double sum = 0;
    for (TopExp_Explorer x(solid, TopAbs_FACE); x.More(); x.Next())
        if (const double *v = whole.faces ? whole.faces->of.Seek(x.Current()) : nullptr)
            sum += x.Current().Orientation() == TopAbs_REVERSED ? -*v : *v;
    return sum;
}

double volume_of(const TopoDS_Shape &s) {
    return measured(s, {}).volume;
}

} // namespace adacpp::kernel::occt
