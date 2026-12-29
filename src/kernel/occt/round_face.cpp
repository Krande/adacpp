// What a cylinder's or cone's face needs besides its edges, where it is a rectangle in (u, v): the edges' curves there,
// and the seam between two whole circles. That is nearly every round face; OCCT's repair tool does any, but it and the
// check of what it did cost more than all else in taking in a solid.
#include <algorithm>
#include <cmath>
#include <vector>

#include <BRep_Builder.hxx>
#include <BRep_Tool.hxx>
#include <ElSLib.hxx>
#include <Geom2d_Line.hxx>
#include <Geom_Circle.hxx>
#include <Geom_ConicalSurface.hxx>
#include <Geom_CylindricalSurface.hxx>
#include <Geom_Line.hxx>
#include <Precision.hxx>
#include <TopExp.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Edge.hxx>
#include <TopoDS_Iterator.hxx>
#include <TopoDS_Vertex.hxx>
#include <TopoDS_Wire.hxx>
#include <gp_Cone.hxx>
#include <gp_Cylinder.hxx>

#include "convert.h"

namespace adacpp::kernel::occt {

namespace {

constexpr double ROUND = 2 * M_PI;

// An edge as its loop goes along it: from `from`, by `by`, which is along u or along v.
struct Side {
    TopoDS_Edge edge;
    gp_Pnt2d from;
    gp_Vec2d by;
    double first = 0, last = 0;

    bool along_u() const {
        return by.Y() == 0;
    }
    gp_Pnt2d to() const {
        return from.Translated(by);
    }
    Handle(Geom2d_Line) curve() const {
        const bool forward = edge.Orientation() == TopAbs_FORWARD;
        const gp_Vec2d way = by / (forward ? last - first : first - last);
        return new Geom2d_Line((forward ? from : to()).Translated(way * -first), gp_Dir2d(way));
    }
};
using Loop = std::vector<Side>;

class RoundFace {
public:
    explicit RoundFace(const TopoDS_Face &f) : face_(f), on_(BRep_Tool::Surface(f)) {
        if (const auto c = Handle(Geom_CylindricalSurface)::DownCast(on_)) {
            at_ = c->Position();
            r_ = c->Radius();
        } else if (const auto k = Handle(Geom_ConicalSurface)::DownCast(on_)) {
            at_ = k->Position();
            r_ = k->RefRadius();
            slope_ = k->SemiAngle();
        }
    }

    // The face with its curves, or a null one, and nothing changed, if it isn't such a rectangle.
    TopoDS_Face made() {
        std::vector<Loop> loops;
        for (TopoDS_Iterator w(face_); w.More(); w.Next()) {
            loops.emplace_back();
            if (r_ <= 0 || loops.size() > 2 || !read(TopoDS::Wire(w.Value()), loops.back()))
                return {};
        }
        if (loops.size() == 2)
            return between_circles(loops[0], loops[1]);
        if (loops.size() != 1 || !rectangle(loops[0]))
            return {};
        write(loops[0], face_);
        return face_;
    }

private:
    TopoDS_Face face_;
    Handle(Geom_Surface) on_;
    gp_Ax3 at_;
    double r_ = 0, slope_ = 0;
    BRep_Builder b_;

    double radius(double v) const {
        return r_ + v * std::sin(slope_);
    }
    gp_Pnt2d parameters(const gp_Pnt &p) const {
        double u = 0, v = 0;
        if (slope_ == 0)
            ElSLib::CylinderParameters(at_, r_, p, u, v);
        else
            ElSLib::ConeParameters(at_, r_, slope_, p, u, v);
        return {u, v};
    }

    bool read(const TopoDS_Wire &wire, Loop &loop) const {
        for (TopoDS_Iterator e(wire); e.More(); e.Next()) {
            Side s;
            s.edge = TopoDS::Edge(e.Value());
            if (!read(s))
                return false;
            loop.push_back(s);
        }
        if (wire.Orientation() == TopAbs_REVERSED)
            std::reverse(loop.begin(), loop.end());
        // Each edge from where the one before it ends.
        for (size_t i = 1; i < loop.size(); ++i) {
            const gp_Pnt2d end = loop[i - 1].to();
            loop[i].from.SetX(loop[i].from.X() + ROUND * std::round((end.X() - loop[i].from.X()) / ROUND));
            if (!same(end, loop[i].from))
                return false;
        }
        return !loop.empty();
    }

    bool same(const gp_Pnt2d &p, const gp_Pnt2d &q) const {
        return std::abs(p.X() - q.X()) * radius(p.Y()) <= Precision::Confusion() &&
               std::abs(p.Y() - q.Y()) <= Precision::Confusion();
    }

    bool read(Side &s) const {
        const Handle(Geom_Curve) c = BRep_Tool::Curve(s.edge, s.first, s.last);
        const bool forward = s.edge.Orientation() == TopAbs_FORWARD;
        s.from = parameters(c->Value(forward ? s.first : s.last));
        const gp_Pnt2d to = parameters(c->Value(forward ? s.last : s.first));
        if (radius(s.from.Y()) <= Precision::Confusion() || radius(to.Y()) <= Precision::Confusion())
            return false; // a cone's tip
        if (const auto circle = Handle(Geom_Circle)::DownCast(c)) {
            const bool up = circle->Position().Direction().Dot(at_.Direction()) > 0;
            s.by = {(s.last - s.first) * (up == forward ? 1 : -1), 0};
        } else if (c->IsKind(STANDARD_TYPE(Geom_Line))) {
            s.by = {0, to.Y() - s.from.Y()};
        } else {
            return false;
        }
        // Two circles, or lines, run at the same pace: as near everywhere as they are at three points, or at the ends.
        for (const double part : {0.0, 1.0 / 3, 2.0 / 3, 1.0}) {
            const gp_Pnt2d p = s.from.Translated(s.by * (forward ? part : 1 - part));
            if (on_->Value(p.X(), p.Y()).Distance(c->Value(s.first + part * (s.last - s.first))) >
                Precision::Confusion())
                return false;
        }
        return true;
    }

    // Whether a loop goes round a rectangle once, counter-clockwise, and meets itself at most in a seam.
    bool rectangle(const Loop &loop) const {
        if (!same(loop.back().to(), loop.front().from))
            return false;
        int turns = 0;
        double wide = 0, high = 0;
        const gp_Vec2d *before = &loop.back().by;
        for (const Side &s : loop) {
            const double turn = before->Crossed(s.by), on = before->Dot(s.by);
            if (turn < 0 || (turn == 0 && on < 0))
                return false;
            turns += turn > 0;
            before = &s.by;
            wide += std::abs(s.by.X()) / 2;
            high += std::abs(s.by.Y()) / 2;
        }
        const double least = 10 * Precision::Confusion(), angle = least / radius(loop[0].from.Y());
        if (turns != 4 || wide * radius(loop[0].from.Y()) < least || high < least || wide > ROUND + angle)
            return false;
        const bool whole = wide > ROUND - angle;
        return std::all_of(loop.begin(), loop.end(), [&](const Side &s) {
            const auto uses =
                std::count_if(loop.begin(), loop.end(), [&](const Side &other) { return other.edge.IsSame(s.edge); });
            return uses == (whole && !s.along_u() ? 2 : 1);
        });
    }

    // Two loops that go all round, joined by a seam between two corners above each other.
    TopoDS_Face between_circles(Loop &a, Loop &b) {
        for (const Loop *l : {&a, &b})
            if (!std::all_of(l->begin(), l->end(), [](const Side &s) { return s.along_u(); }))
                return {};
        for (size_t i = 0; i < a.size(); ++i)
            for (size_t j = 0; j < b.size(); ++j) {
                const gp_Pnt2d p = a[i].from, q = b[j].from;
                const double apart = std::remainder(p.X() - q.X(), ROUND);
                if (std::abs(apart) * std::max(radius(p.Y()), radius(q.Y())) > Precision::Confusion())
                    continue;
                std::rotate(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(i), a.end());
                std::rotate(b.begin(), b.begin() + static_cast<std::ptrdiff_t>(j), b.end());
                return with_seam(a, b);
            }
        return {};
    }

    TopoDS_Face with_seam(const Loop &a, const Loop &b) {
        const TopoDS_Vertex v0 = TopExp::FirstVertex(a[0].edge, true), v1 = TopExp::FirstVertex(b[0].edge, true);
        const gp_Pnt p = BRep_Tool::Pnt(v0), q = BRep_Tool::Pnt(v1);
        const double length = p.Distance(q);
        if (length < 10 * Precision::Confusion())
            return {};
        Side seam;
        seam.last = length;
        b_.MakeEdge(seam.edge, new Geom_Line(p, gp_Dir(gp_Vec(p, q))), Precision::Confusion());
        b_.Add(seam.edge, v0.Oriented(TopAbs_FORWARD));
        b_.Add(seam.edge, v1.Oriented(TopAbs_REVERSED));
        b_.Range(seam.edge, 0, length);
        Loop all = a;
        all.push_back(seam);
        all.insert(all.end(), b.begin(), b.end());
        seam.edge.Reverse();
        all.push_back(seam);
        TopoDS_Wire wire;
        b_.MakeWire(wire);
        for (const Side &s : all)
            b_.Add(wire, s.edge);
        Loop loop;
        if (!read(wire, loop) || !rectangle(loop))
            return {};
        TopoDS_Face out;
        b_.MakeFace(out, on_, Precision::Confusion());
        b_.Add(out, wire);
        write(loop, out);
        return out;
    }

    void write(Loop &loop, const TopoDS_Face &face) {
        double least = loop[0].from.X();
        for (const Side &s : loop)
            least = std::min(least, s.from.X());
        constexpr double ZERO = 1e-9;
        const gp_Vec2d by(-ROUND * std::floor((least + ZERO) / ROUND), 0);
        for (Side &s : loop)
            s.from.Translate(by);
        for (const Side &s : loop) {
            const auto other = std::find_if(loop.begin(), loop.end(),
                                            [&](const Side &o) { return &o != &s && o.edge.IsSame(s.edge); });
            if (other == loop.end()) {
                b_.UpdateEdge(s.edge, s.curve(), face, Precision::Confusion());
            } else if (s.edge.Orientation() == TopAbs_FORWARD) {
                b_.UpdateEdge(s.edge, s.curve(), other->curve(), face, Precision::Confusion());
                b_.Continuity(s.edge, face, face, GeomAbs_CN);
            }
        }
    }
};

} // namespace

TopoDS_Face round_face(const TopoDS_Face &f) {
    return RoundFace(f).made();
}

} // namespace adacpp::kernel::occt
