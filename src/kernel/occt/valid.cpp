#include "check_cut.h"

#include <algorithm>
#include <utility>

#include <BRepAdaptor_Surface.hxx>
#include <BRepBndLib.hxx>
#include <BRepCheck_Analyzer.hxx>
#include <BRepCheck_Shell.hxx>
#include <BRepCheck_Solid.hxx>
#include <BRepTools.hxx>
#include <BRep_Builder.hxx>
#include <Bnd_Box.hxx>
#include <Bnd_OBB.hxx>
#include <TopExp_Explorer.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Iterator.hxx>

namespace adacpp::kernel::occt {

namespace {

constexpr size_t PORTION = 8;

struct Hole {
    TopoDS_Shape wire;
    Bnd_Box box;
    Bnd_OBB turned{}; // along the hole itself, made when it is needed

    void turn() {
        if (turned.IsVoid())
            BRepBndLib::AddOBB(wire, turned, false, false, true);
    }
    bool apart(Hole &o) {
        if (box.IsOut(o.box))
            return true;
        turn();
        o.turn();
        return turned.IsOut(o.turned);
    }
};

bool fine(const Handle(BRepCheck_Result) & r) {
    return r->Status().IsEmpty() || r->Status().First() == BRepCheck_NoError;
}

// Whether a plane face with these holes only is valid.
bool valid_with(const TopoDS_Shape &face, const TopoDS_Shape &outer, const std::vector<TopoDS_Shape> &holes) {
    const BRep_Builder b;
    TopoDS_Shape part = face.EmptyCopied().Oriented(TopAbs_FORWARD);
    b.Add(part, outer);
    for (const TopoDS_Shape &h : holes)
        b.Add(part, h);
    return BRepCheck_Analyzer(part).IsValid();
}

// BRepCheck compares every wire of a face with every other. Holes whose boxes lie apart can't meet, and neither is in
// the other, so it is given the holes in portions, and as pairs those of two portions whose boxes do meet. With many
// such pairs it gets the face as it is.
bool valid_face(const TopoDS_Shape &face) {
    const TopoDS_Shape forward = face.Oriented(TopAbs_FORWARD);
    const TopoDS_Shape outer = BRepTools::OuterWire(TopoDS::Face(forward));
    std::vector<Hole> holes;
    bool plain = !outer.IsNull();
    for (TopoDS_Iterator w(forward); w.More(); w.Next()) {
        plain = plain && w.Value().ShapeType() == TopAbs_WIRE;
        if (plain && !w.Value().IsSame(outer)) {
            holes.push_back({w.Value(), {}, {}});
            BRepBndLib::Add(w.Value(), holes.back().box);
        }
    }
    if (!plain || holes.size() <= PORTION ||
        BRepAdaptor_Surface(TopoDS::Face(forward), false).GetType() != GeomAbs_Plane)
        return BRepCheck_Analyzer(face).IsValid();
    std::vector<std::pair<size_t, size_t>> close;
    for (size_t i = 0; i < holes.size(); ++i)
        for (size_t k = (i / PORTION + 1) * PORTION; k < holes.size(); ++k)
            if (!holes[i].apart(holes[k])) {
                close.emplace_back(i, k);
                if (close.size() > holes.size())
                    return BRepCheck_Analyzer(face).IsValid();
            }
    for (size_t i = 0; i < holes.size(); i += PORTION) {
        std::vector<TopoDS_Shape> some;
        some.reserve(PORTION);
        for (size_t k = i; k < std::min(i + PORTION, holes.size()); ++k)
            some.push_back(holes[k].wire);
        if (!valid_with(forward, outer, some))
            return false;
    }
    for (const auto &[i, k] : close)
        if (!valid_with(forward, outer, {holes[i].wire, holes[k].wire}))
            return false;
    return true;
}

} // namespace

bool valid(const TopoDS_Shape &s) {
    for (TopExp_Explorer f(s, TopAbs_FACE); f.More(); f.Next())
        if (!valid_face(f.Current()))
            return false;
    for (TopExp_Explorer x(s, TopAbs_SHELL); x.More(); x.Next()) {
        const Handle(BRepCheck_Shell) shell = new BRepCheck_Shell(TopoDS::Shell(x.Current()));
        if (!fine(shell) || shell->Closed() != BRepCheck_NoError || shell->Orientation() != BRepCheck_NoError)
            return false;
    }
    for (TopExp_Explorer x(s, TopAbs_SOLID); x.More(); x.Next())
        if (!fine(new BRepCheck_Solid(TopoDS::Solid(x.Current()))))
            return false;
    return true;
}

} // namespace adacpp::kernel::occt
