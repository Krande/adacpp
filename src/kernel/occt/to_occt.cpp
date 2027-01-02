// A Solid as an OCCT solid. Faces that meet share their edge, found by where it runs: two uses are one edge when
// they join the same two vertices and pass through the same middle.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <map>
#include <optional>
#include <vector>

#include <BRepAlgoAPI_Splitter.hxx>
#include <BRepBuilderAPI_Copy.hxx>
#include <BRepBuilderAPI_MakeFace.hxx>
#include <BRepCheck_Analyzer.hxx>
#include <BRep_Builder.hxx>
#include <BRepLib.hxx>
#include <BRep_Tool.hxx>
#include <Geom_BSplineCurve.hxx>
#include <Geom_BSplineSurface.hxx>
#include <Geom_Circle.hxx>
#include <Geom_ConicalSurface.hxx>
#include <Geom_CylindricalSurface.hxx>
#include <Geom_Ellipse.hxx>
#include <Geom_Hyperbola.hxx>
#include <Geom_Line.hxx>
#include <Geom_Parabola.hxx>
#include <Geom_Plane.hxx>
#include <Geom_SphericalSurface.hxx>
#include <Geom_ToroidalSurface.hxx>
#include <NCollection_Array1.hxx>
#include <NCollection_Array2.hxx>
#include <NCollection_List.hxx>
#include <Precision.hxx>
#include <ShapeAnalysis_Curve.hxx>
#include <ShapeBuild_ReShape.hxx>
#include <ShapeFix_Face.hxx>
#include <ShapeFix_Wire.hxx>
#include <TopExp.hxx>
#include <TopExp_Explorer.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Compound.hxx>
#include <TopoDS_Edge.hxx>
#include <TopoDS_Face.hxx>
#include <TopoDS_Shell.hxx>
#include <TopoDS_Solid.hxx>
#include <TopoDS_Vertex.hxx>
#include <TopoDS_Wire.hxx>
#include <gp_Ax3.hxx>

#include "../../cad/ifc_emit.h" // compact_knots
#include "../../geom/neutral/ngeom_bspline.h"
#include "convert.h"

namespace adacpp::kernel::occt {

using namespace ngeom;
using Code = Error::Code;

namespace {

[[noreturn]] void refuse(Code code, const std::string &why) {
    throw Refusal{{code, why}};
}

gp_Pnt pnt(const Vec3 &p) {
    return {p.x, p.y, p.z};
}
Vec3 vec(const gp_Pnt &p) {
    return {p.X(), p.Y(), p.Z()};
}
gp_Ax3 axes(const Frame &f) {
    return {pnt(f.o), gp_Dir(f.z.x, f.z.y, f.z.z), gp_Dir(f.x.x, f.x.y, f.x.z)};
}

template <class T> NCollection_Array1<T> array(const std::vector<T> &v) {
    NCollection_Array1<T> a(1, static_cast<int>(v.size()));
    for (size_t i = 0; i < v.size(); ++i)
        a.SetValue(static_cast<int>(i) + 1, v[i]);
    return a;
}

struct Knots {
    std::vector<double> values;
    std::vector<int> multiplicities;
    explicit Knots(const std::vector<double> &flat) {
        ifc_emit::compact_knots(flat, values, multiplicities);
    }
};

// Whether a row of poles returns to its start: ends within the tolerance, and something between them that isn't.
template <class Pole> bool returns(int n, double tolerance, Pole &&pole) {
    bool away = false;
    for (int i = 1; i < n; ++i)
        away = away || (pole(i) - pole(0)).norm() > tolerance;
    return away && (pole(n - 1) - pole(0)).norm() <= tolerance;
}

// OCCT takes for closed what is closed up to its own confusion. Ends within the tolerance are moved to their middle:
// given as they are, a closed spline gets a gap at best, and a wrong volume without an error at worst.
Handle(Geom_BSplineCurve) spline(const BSplineCurve &c, double tolerance) {
    const Knots k(c.U);
    std::vector<Vec3> ctrl = c.ctrl;
    if (returns(static_cast<int>(ctrl.size()), tolerance, [&](int i) { return ctrl[i]; }))
        ctrl.front() = ctrl.back() = (ctrl.front() + ctrl.back()) * 0.5;
    std::vector<gp_Pnt> poles;
    poles.reserve(ctrl.size());
    for (const Vec3 &p : ctrl)
        poles.push_back(pnt(p));
    const std::vector<double> weights = c.weights.empty() ? std::vector<double>(poles.size(), 1.0) : c.weights;
    return new Geom_BSplineCurve(array(poles), array(weights), array(k.values), array(k.multiplicities), c.degree);
}

Handle(Geom_BSplineSurface) spline(const BSplineSurface &s, double tolerance) {
    const Knots u(s.Uu), v(s.Uv);
    std::vector<Vec3> ctrl = s.ctrl;
    const auto close = [&](int n, int rows, int step, int row_step) {
        bool all = true, any = false;
        for (int r = 0; r < rows; ++r) {
            const auto pole = [&](int i) { return ctrl.at(static_cast<size_t>(i) * step + r * row_step); };
            any = any || returns(n, tolerance, pole);
            all = all && (pole(n - 1) - pole(0)).norm() <= tolerance; // a pole's row is a point
        }
        for (int r = 0; all && any && r < rows; ++r) {
            Vec3 &p = ctrl[static_cast<size_t>(r) * row_step],
                 &q = ctrl[static_cast<size_t>(n - 1) * step + r * row_step];
            p = q = (p + q) * 0.5;
        }
    };
    close(s.nu, s.nv, s.nv, 1);
    close(s.nv, s.nu, 1, s.nv);
    NCollection_Array2<gp_Pnt> poles(1, s.nu, 1, s.nv);
    NCollection_Array2<double> weights(1, s.nu, 1, s.nv);
    for (int i = 0; i < s.nu; ++i)
        for (int j = 0; j < s.nv; ++j) {
            const size_t at = static_cast<size_t>(i) * s.nv + j;
            poles.SetValue(i + 1, j + 1, pnt(ctrl.at(at)));
            weights.SetValue(i + 1, j + 1, s.weights.empty() ? 1.0 : s.weights.at(at));
        }
    const Handle(Geom_BSplineSurface) out =
        new Geom_BSplineSurface(poles, weights, array(u.values), array(v.values), array(u.multiplicities),
                                array(v.multiplicities), s.u_degree, s.v_degree);
    // The ends of the surface needn't be poles.
    double u0, u1, v0, v1;
    out->Bounds(u0, u1, v0, v1);
    const auto gap = [&](bool in_u) {
        double most = 0;
        for (int i = 0; i <= 8; ++i) {
            const double a = u0 + (u1 - u0) * i / 8, b = v0 + (v1 - v0) * i / 8;
            most = std::max(most, in_u ? out->Value(u0, b).Distance(out->Value(u1, b))
                                       : out->Value(a, v0).Distance(out->Value(a, v1)));
        }
        return most;
    };
    for (const bool in_u : {true, false})
        if (const double g = gap(in_u); g > Precision::Confusion() && g <= tolerance)
            refuse(Code::Unsupported, "surface: spline that closes only within the tolerance");
    return out;
}

Handle(Geom_Surface) surface_of(const Surface &s, double tolerance) {
    if (const auto *p = dynamic_cast<const PlaneSurface *>(&s))
        return new Geom_Plane(axes(p->f));
    if (const auto *c = dynamic_cast<const CylinderSurface *>(&s))
        return new Geom_CylindricalSurface(axes(c->f), c->r);
    if (const auto *c = dynamic_cast<const ConeSurface *>(&s))
        return new Geom_ConicalSurface(axes(c->f), c->semi_angle, c->r0);
    if (const auto *b = dynamic_cast<const SphereSurface *>(&s))
        return new Geom_SphericalSurface(axes(b->f), b->r);
    if (const auto *t = dynamic_cast<const TorusSurface *>(&s))
        return new Geom_ToroidalSurface(axes(t->f), t->R, t->r);
    if (const auto *b = dynamic_cast<const BSplineSurface *>(&s))
        return spline(*b, tolerance);
    refuse(Code::Unsupported, dynamic_cast<const LinearExtrusionSurface *>(&s) ? "surface: linear extrusion"
                              : dynamic_cast<const RevolutionSurface *>(&s)    ? "surface: revolution"
                                                                               : "surface: unknown kind");
}

// A stretch of a curve, from `first` to `last`; `along`: that is the way the loop goes.
struct Stretch {
    Handle(Geom_Curve) curve;
    double first = 0, last = 0;
    bool along = true;

    gp_Pnt at(double part) const { // of the way the loop goes
        return curve->Value(first + (last - first) * (along ? part : 1 - part));
    }
};

Stretch line(const Vec3 &a, const Vec3 &b) {
    const gp_Vec d(pnt(a), pnt(b));
    return {new Geom_Line(pnt(a), gp_Dir(d)), 0, d.Magnitude(), true};
}

// From a to b counter-clockwise, all round if they are one point.
Stretch arc(const Handle(Geom_Conic) & c, const Frame &f, double rx, double ry, const Vec3 &a, const Vec3 &b) {
    const auto angle = [&](const Vec3 &p) {
        const Vec3 q = f.to_local(p);
        const double t = ellipse_param(rx, ry, q.x, q.y);
        return t < 0 ? t + TWO_PI : t; // OCCT shifts an edge that starts below 0, but not its curves in the faces
    };
    const double first = angle(a);
    double last = (a - b).norm() < 1e-9 * (1 + rx) ? first + TWO_PI : angle(b);
    while (last <= first + 1e-12)
        last += TWO_PI;
    return {c, first, last, true};
}

// Of a curve that doesn't close.
Stretch between(const Handle(Geom_Curve) & c, double from, double to) {
    return from <= to ? Stretch{c, from, to, true} : Stretch{c, to, from, false};
}

Stretch spline_stretch(const BSplineCurve &b, const Vec3 &from, const Vec3 &to, double tolerance) {
    const Handle(Geom_BSplineCurve) c = spline(b, tolerance);
    const double lo = c->FirstParameter(), hi = c->LastParameter();
    const auto parameter = [&](const Vec3 &p) {
        gp_Pnt on;
        double t = lo;
        ShapeAnalysis_Curve().Project(c, pnt(p), tolerance, on, t, lo, hi);
        return t;
    };
    const bool closed = c->Value(lo).Distance(c->Value(hi)) <= tolerance;
    double first = parameter(from), last = parameter(to);
    if (!closed)
        return first <= last ? Stretch{c, first, last, true} : Stretch{c, last, first, false};
    if (first >= hi - 1e-9 * (hi - lo))
        first = lo; // the seam is both ends
    if (last <= first + 1e-9 * (hi - lo))
        last += hi - lo;
    if (last > hi) {
        const auto given = Handle(Geom_BSplineCurve)::DownCast(c->Copy());
        if (c->Value(lo).Distance(c->Value(hi)) <= Precision::Confusion())
            c->SetPeriodic(); // which drops the last pole and its weight, whatever they are
        bool same = c->IsPeriodic();
        for (int i = 0, n = 8 * given->NbPoles(); same && i <= n; ++i)
            same = c->Value(lo + (hi - lo) * i / n).Distance(given->Value(lo + (hi - lo) * i / n)) <= tolerance;
        if (!same)
            refuse(Code::Unsupported, "curve: closed spline that can't be made periodic");
    }
    return {c, first, last, true};
}

// The stretches an edge consists of, in the order and direction its loop takes them.
std::vector<Stretch> stretches(const OrientedEdgeN &e, double tolerance) {
    const Curve *g = e.geometry.get();
    if (const auto *p = dynamic_cast<const PolylineCurve *>(g)) {
        std::vector<Vec3> points = p->pts;
        if (e.same_sense != e.orientation)
            std::reverse(points.begin(), points.end());
        std::vector<Stretch> out;
        for (size_t i = 0; i + 1 < points.size(); ++i)
            if ((points[i + 1] - points[i]).norm() > tolerance)
                out.push_back(line(points[i], points[i + 1]));
        return out;
    }
    if (!g || dynamic_cast<const LineCurve *>(g)) {
        if ((e.end - e.start).norm() <= tolerance)
            return {}; // a side that is a point: a pole
        return {line(e.start, e.end)};
    }
    const Vec3 &a = e.same_sense ? e.e_start : e.e_end, &b = e.same_sense ? e.e_end : e.e_start;
    Stretch s;
    if (const auto *c = dynamic_cast<const CircleCurve *>(g)) {
        s = arc(new Geom_Circle(axes(c->f).Ax2(), c->r), c->f, c->r, c->r, a, b);
    } else if (const auto *c = dynamic_cast<const EllipseCurve *>(g)) {
        const bool turned = c->a1 < c->a2; // the major axis comes first
        const Frame f = Frame::from_axis_ref(c->f.o, c->f.z, turned ? c->f.y : c->f.x);
        const double major = std::max(c->a1, c->a2), minor = std::min(c->a1, c->a2);
        s = arc(new Geom_Ellipse(axes(f).Ax2(), major, minor), f, major, minor, a, b);
    } else if (const auto *c = dynamic_cast<const BSplineCurve *>(g)) {
        s = spline_stretch(*c, a, b, tolerance);
    } else if (const auto *c = dynamic_cast<const HyperbolaCurve *>(g)) {
        s = between(new Geom_Hyperbola(axes(c->f).Ax2(), c->sa, c->si), c->param(a), c->param(b));
    } else if (const auto *c = dynamic_cast<const ParabolaCurve *>(g)) { // OCCT's parameter is the y of its point
        s = between(new Geom_Parabola(axes(c->f).Ax2(), c->fd), 2 * c->fd * c->param(a), 2 * c->fd * c->param(b));
    } else {
        refuse(Code::Unsupported, dynamic_cast<const TrimmedCurve *>(g)      ? "curve: trimmed"
                                  : dynamic_cast<const CompositeCurveN *>(g) ? "curve: composite"
                                                                             : "curve: unknown kind");
    }
    s.along = s.along == (e.same_sense == e.orientation);
    return {s};
}

// Vertices by where they were made. A few are looked through one by one; more are in cells eight tolerances wide: what
// is within one tolerance of a point is in its own cell, or in the next one on a side the point is near to.
class Places {
public:
    explicit Places(double tolerance) : tol_(tolerance) {
        made_.reserve(FEW);
    }

    // Of the vertices within the tolerance the one with the smallest x, and the first made of those with the same x:
    // which one a point joins doesn't depend on the cells. Null if there is none.
    TopoDS_Vertex find(const gp_Pnt &p) const {
        int best = NONE;
        if (first_.empty()) {
            for (int i = 0; i < static_cast<int>(made_.size()); ++i)
                compare(i, p, best);
        } else {
            const Cell low = cell(p, -REACH * tol_), high = cell(p, REACH * tol_);
            for (const double x : {low[0], high[0]}) {
                for (const double y : {low[1], high[1]}) {
                    for (const double z : {low[2], high[2]}) {
                        look(bucket({x, y, z}), p, best);
                        if (low[2] == high[2])
                            break;
                    }
                    if (low[1] == high[1])
                        break;
                }
                if (low[0] == high[0])
                    break;
            }
        }
        return best == NONE ? TopoDS_Vertex() : made_[best].vertex;
    }

    void add(const gp_Pnt &p, const TopoDS_Vertex &v) {
        made_.push_back({p, v, NONE});
        if (made_.size() <= std::max(first_.size(), FEW)) {
            if (!first_.empty())
                enter(static_cast<int>(made_.size()) - 1);
            return;
        }
        first_.assign(4 * std::max(first_.size(), FEW), NONE);
        for (size_t i = 0; i < made_.size(); ++i)
            enter(static_cast<int>(i));
    }

private:
    using Cell = std::array<double, 3>; // whole numbers, which may be too large for an integer
    struct Made {
        gp_Pnt at;
        TopoDS_Vertex vertex;
        int next; // in the same bucket
    };
    static constexpr int NONE = -1;
    static constexpr size_t FEW = 16;
    static constexpr double REACH = 1.01; // tolerances: a distance that is rounded down to the tolerance counts as well

    double tol_;
    std::vector<Made> made_;
    std::vector<int> first_; // of each bucket, a power of 2, or none yet; several cells may share one

    Cell cell(const gp_Pnt &p, double beside) const {
        const auto at = [&](double c) { return std::floor((c + beside) / (8 * tol_)) + 0.0; }; // + 0.0: no -0.0
        return {at(p.X()), at(p.Y()), at(p.Z())};
    }

    size_t bucket(const Cell &c) const {
        std::uint64_t h = 0;
        for (const double d : c) {
            // Whole numbers differ in their high bits, a product hands them on upwards only, and the low bits choose.
            h ^= std::bit_cast<std::uint64_t>(d);
            h = (h ^ h >> 32) * 0x9E3779B97F4A7C15ULL;
            h ^= h >> 32;
        }
        return h & (first_.size() - 1);
    }

    void enter(int i) {
        int &first = first_[bucket(cell(made_[i].at, 0))];
        made_[i].next = first;
        first = i;
    }

    void look(size_t in, const gp_Pnt &p, int &best) const {
        for (int i = first_[in]; i != NONE; i = made_[i].next)
            compare(i, p, best);
    }

    void compare(int i, const gp_Pnt &p, int &best) const {
        const gp_Pnt &at = made_[i].at;
        const double x = at.X();
        if (!(x >= p.X() - tol_ && x <= p.X() + tol_) || std::abs(at.Y() - p.Y()) > REACH * tol_ ||
            std::abs(at.Z() - p.Z()) > REACH * tol_)
            return;
        if (best != NONE && (x > made_[best].at.X() || (x == made_[best].at.X() && i > best)))
            return;
        if (BRep_Tool::Pnt(made_[i].vertex).Distance(p) <= tol_)
            best = i;
    }
};

class Builder {
public:
    explicit Builder(double tolerance) : tol_(std::max(tolerance, Precision::Confusion())), vertices_(tol_) {}

    TopoDS_Shell shell(const Shell &faces) {
        TopoDS_Shell s;
        b_.MakeShell(s);
        for (const auto &f : faces)
            for (TopExp_Explorer x(face(*f), TopAbs_FACE); x.More(); x.Next())
                b_.Add(s, x.Current());
        s = TopoDS::Shell(context_->Apply(s)); // edges a later face has split
        check_closed(s);
        s.Closed(true);
        return s;
    }

    size_t edges() const {
        return edges_.size();
    }

private:
    struct Edge {
        TopoDS_Edge edge;
        gp_Pnt quarter, middle;
    };

    double tol_;
    BRep_Builder b_;
    Places vertices_;
    std::multimap<std::pair<int, int>, Edge> edges_;
    std::map<const TopoDS_TShape *, int> vertex_ids_;
    Handle(ShapeBuild_ReShape) context_ = new ShapeBuild_ReShape;

    void near(double distance, const char *what) const {
        if (!(distance <= tol_ * 1.01)) {
            char text[80];
            std::snprintf(text, sizeof text, "%s by %.3g", what, distance);
            refuse(Code::BadInput, text);
        }
    }

    TopoDS_Vertex vertex(const gp_Pnt &p) {
        if (const TopoDS_Vertex known = vertices_.find(p); !known.IsNull()) {
            b_.UpdateVertex(known, BRep_Tool::Pnt(known).Distance(p));
            return known;
        }
        TopoDS_Vertex v;
        b_.MakeVertex(v, p, Precision::Confusion());
        vertices_.add(p, v);
        vertex_ids_.emplace(v.TShape().get(), static_cast<int>(vertex_ids_.size()));
        return v;
    }

    // The edge along `s`, turned the way the loop goes.
    TopoDS_Edge edge(const Stretch &s) {
        const TopoDS_Vertex v0 = vertex(s.curve->Value(s.first)), v1 = vertex(s.curve->Value(s.last));
        const int i = vertex_ids_.at(v0.TShape().get()), j = vertex_ids_.at(v1.TShape().get());
        const std::pair<int, int> key = std::minmax(i, j);
        const gp_Pnt quarter = s.at(0.25), middle = s.at(0.5);
        const auto [begin, end] = edges_.equal_range(key);
        for (auto it = begin; it != end; ++it)
            if (it->second.middle.Distance(middle) <= tol_) {
                const Edge &e = it->second;
                const bool same = e.quarter.Distance(quarter) < e.quarter.Distance(s.at(0.75));
                return TopoDS::Edge(same ? TopoDS_Shape(e.edge) : e.edge.Reversed());
            }
        TopoDS_Edge e;
        b_.MakeEdge(e, s.curve, Precision::Confusion());
        b_.Add(e, v0.Oriented(TopAbs_FORWARD));
        b_.Add(e, v1.Oriented(TopAbs_REVERSED));
        b_.Range(e, s.first, s.last);
        if (!s.along)
            e.Reverse();
        edges_.emplace(key, Edge{e, quarter, middle});
        return e;
    }

    TopoDS_Shape face(const FaceSurfaceN &f) {
        if (!f.surface)
            refuse(Code::BadInput, "a face without a surface");
        const std::shared_ptr<Surface> &on = f.surface;
        const Handle(Geom_Surface) surf = surface_of(*on, tol_);
        TopoDS_Face face;
        b_.MakeFace(face, surf, Precision::Confusion());
        bool bounded = false;
        for (const FaceBoundN &bound : f.bounds)
            if (const auto w = wire(*bound.loop, *on)) {
                // The wire is stored as it goes round the surface's normal, not the face's.
                b_.Add(face, bound.orientation == f.same_sense ? TopoDS_Shape(*w) : w->Reversed());
                bounded = true;
            }
        TopoDS_Shape out = face;
        const bool flat = dynamic_cast<const PlaneSurface *>(on.get()),
                   ball = dynamic_cast<const SphereSurface *>(on.get()),
                   ring = dynamic_cast<const TorusSurface *>(on.get());
        if (ball || (ring && !(bounded && has_its_seams(face))))
            out = on_closed_surface(surf, face);
        else if (!bounded)
            refuse(Code::BadInput, "a face without a boundary");
        else if (const TopoDS_Face round = flat || changed(face) ? TopoDS_Face() : round_face(face); !round.IsNull())
            return f.same_sense ? TopoDS_Shape(round) : round.Reversed();
        else if (!flat)
            out = on_curved_surface(face, !on->is_quadric());
        // Curves on the wrong side of a seam leave a face without an area, or with the rest of the surface.
        if (!flat && !BRepCheck_Analyzer(out).IsValid())
            refuse(Code::Failed, "a face's edges don't bound it in the parameters of its surface");
        return f.same_sense ? out : out.Reversed();
    }

    std::optional<TopoDS_Wire> wire(const LoopN &loop, const Surface &on) {
        std::vector<Stretch> parts;
        if (loop.is_poly) {
            for (size_t i = 0; i < loop.polygon.size(); ++i) {
                const Vec3 &p = loop.polygon[i], &q = loop.polygon[(i + 1) % loop.polygon.size()];
                if ((q - p).norm() > tol_)
                    parts.push_back(line(p, q));
            }
        }
        for (const OrientedEdgeN &e : loop.edges) {
            vertex(pnt(e.start)); // as given, not as computed from the curve
            for (const Stretch &s : stretches(e, tol_))
                parts.push_back(s);
        }
        if (parts.empty())
            return std::nullopt; // a point, such as a cone's apex, or nothing
        TopoDS_Wire w;
        b_.MakeWire(w);
        for (const Stretch &s : parts) {
            if (on.is_quadric() || dynamic_cast<const PlaneSurface *>(&on))
                for (const double part : {0.0, 0.25, 0.5, 0.75})
                    near(on.point_residual(vec(s.at(part))), "an edge is off its surface");
            b_.Add(w, edge(s));
        }
        return w;
    }

    // Whether another face has had to change one of its edges.
    bool changed(const TopoDS_Face &face) const {
        for (TopExp_Explorer x(face, TopAbs_EDGE); x.More(); x.Next())
            if (context_->IsRecorded(x.Current()))
                return true;
        return false;
    }

    // Whether the edges of a torus' face are all it needs, as its seams are among them or none runs through it. Found
    // out on a copy: a face that doesn't come out valid has changed its edges by then.
    bool has_its_seams(const TopoDS_Face &face) const {
        Builder other(tol_);
        const TopoDS_Shape copy = BRepBuilderAPI_Copy(context_->Apply(face)).Shape();
        return BRepCheck_Analyzer(other.on_curved_surface(TopoDS::Face(copy), false)).IsValid();
    }

    // The part of a whole sphere or torus that the face's edges bound. OCCT splits the whole at them, which gets
    // the seam and the poles right wherever they lie, but not a corner that is on the seam: the surface is turned
    // to have it where no corner is to be expected. A torus has a second seam, which can't be turned out of the way:
    // on the outside, where a pipe's bend is often split in halves. So a torus goes this way only if it has to.
    TopoDS_Shape on_closed_surface(const Handle(Geom_Surface) & surf, const TopoDS_Face &given) {
        const TopoDS_Shape face = context_->Apply(given);
        NCollection_List<TopoDS_Shape> on, edges;
        for (TopExp_Explorer x(face, TopAbs_EDGE); x.More(); x.Next())
            if (!edges.Remove(x.Current().Reversed())) // forth and back bounds nothing: the rest of a seam
                edges.Append(x.Current());
        if (edges.IsEmpty())
            return BRepBuilderAPI_MakeFace(surf, Precision::Confusion()).Face();
        const auto turned = Handle(Geom_ElementarySurface)::DownCast(surf);
        gp_Ax3 axes = turned->Position();
        if (turned->IsKind(STANDARD_TYPE(Geom_SphericalSurface)))
            axes.Rotate(axes.Axis().Rotated({axes.Location(), axes.XDirection()}, 1.234), 0.567);
        axes.Rotate(axes.Axis(), 0.789);
        turned->SetPosition(axes);
        on.Append(BRepBuilderAPI_MakeFace(surf, Precision::Confusion()).Face());
        BRepAlgoAPI_Splitter split;
        split.SetArguments(on);
        split.SetTools(edges);
        split.SetNonDestructive(true);
        split.SetFuzzyValue(tol_);
        split.Build();
        if (split.HasErrors())
            refuse(Code::Failed, "a face could not be cut out of its closed surface");
        std::map<const TopoDS_TShape *, TopAbs_Orientation> wanted;
        for (const TopoDS_Shape &e : edges) {
            TopoDS_Compound parts;
            b_.MakeCompound(parts);
            for (const TopoDS_Shape &part : split.Modified(e)) {
                b_.Add(parts, part);
                wanted[part.TShape().get()] = part.Orientation();
            }
            if (split.Modified(e).IsEmpty())
                wanted[e.TShape().get()] = e.Orientation();
            else
                context_->Replace(e, parts);
            for (TopExp_Explorer v(e, TopAbs_VERTEX); v.More(); v.Next())
                for (const TopoDS_Shape &now : split.Modified(v.Current()))
                    context_->Replace(v.Current().Oriented(TopAbs_FORWARD), now.Oriented(TopAbs_FORWARD));
        }
        TopoDS_Compound out;
        b_.MakeCompound(out);
        for (TopExp_Explorer f(split.Shape(), TopAbs_FACE); f.More(); f.Next())
            for (TopExp_Explorer x(f.Current(), TopAbs_EDGE); x.More(); x.Next())
                if (const auto it = wanted.find(x.Current().TShape().get()); it != wanted.end()) {
                    if (it->second == x.Current().Orientation())
                        b_.Add(out, f.Current());
                    break;
                }
        return out;
    }

    // The face with what a curved surface needs besides the edges: their curves in its parameters, the seam
    // where it closes, the poles.
    TopoDS_Shape on_curved_surface(const TopoDS_Face &face, bool on_spline) {
        ShapeFix_Face fix(face);
        fix.SetContext(context_);
        fix.SetPrecision(Precision::Confusion());
        fix.SetMaxTolerance(tol_);
        fix.FixAddNaturalBoundMode() = 0;
        fix.FixSmallAreaWireMode() = 0;
        fix.FixIntersectingWiresMode() = 0;
        fix.FixLoopWiresMode() = 0;
        fix.FixSplitFaceMode() = 0;
        fix.FixWireTool()->FixSelfIntersectionMode() = 0;
        fix.FixWireTool()->FixSmallMode() = 0;
        fix.Perform();
        const TopoDS_Shape out = fix.Result();
        for (TopExp_Explorer x(on_spline ? out : TopoDS_Shape(), TopAbs_EDGE); x.More(); x.Next())
            near(BRep_Tool::Tolerance(TopoDS::Edge(x.Current())), "an edge is off its surface");
        return out;
    }

    // Every edge used as often one way as the other.
    void check_closed(const TopoDS_Shell &s) const {
        std::map<const TopoDS_TShape *, int> balance;
        for (TopExp_Explorer x(s, TopAbs_EDGE); x.More(); x.Next())
            if (!BRep_Tool::Degenerated(TopoDS::Edge(x.Current())))
                balance[x.Current().TShape().get()] += x.Current().Orientation() == TopAbs_FORWARD ? 1 : -1;
        const auto open = std::count_if(balance.begin(), balance.end(), [](const auto &e) { return e.second != 0; });
        if (open)
            refuse(Code::BadInput, "a shell with " + std::to_string(open) + " open edges");
    }
};

} // namespace

Taken to_occt(const Solid &s, double tolerance, bool plane_curves) {
    BRep_Builder b;
    TopoDS_Compound all;
    b.MakeCompound(all);
    Taken out;
    TopoDS_Solid solid;
    for (const Piece &p : s.pieces) {
        b.MakeSolid(solid);
        Builder builder(tolerance);
        const auto add = [&](const Shell &faces, bool cavity) {
            const TopoDS_Shell shell = builder.shell(faces);
            const double v = volume_of(shell);
            if (cavity ? !(v < 0) : !(v > 0))
                refuse(Code::BadInput, cavity ? "a cavity turned inside out" : "a shell turned inside out");
            out.volume += v;
            b.Add(solid, shell);
        };
        add(p.outer, false);
        for (const Shell &c : p.cavities)
            add(c, true);
        out.edges += builder.edges();
        b.Add(all, solid);
    }
    // Plane faces do without their edges' 2D curves, but OCCT then makes them anew in every operation and check.
    for (TopExp_Explorer f(plane_curves ? TopoDS_Shape(all) : TopoDS_Shape(), TopAbs_FACE); f.More(); f.Next())
        for (TopExp_Explorer e(f.Current(), TopAbs_EDGE); e.More(); e.Next())
            BRepLib::BuildPCurveForEdgeOnPlane(TopoDS::Edge(e.Current()), TopoDS::Face(f.Current()));
    out.shape = s.pieces.size() == 1 ? TopoDS_Shape(solid) : TopoDS_Shape(all);
    return out;
}

} // namespace adacpp::kernel::occt
