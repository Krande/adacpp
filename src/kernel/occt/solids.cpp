// What the operands of an operation are, and whether their solids lie apart.
#include <algorithm>

#include <BRepAlgoAPI_Common.hxx>
#include <BRepBndLib.hxx>
#include <BRepBuilderAPI_Copy.hxx>
#include <BRep_Tool.hxx>
#include <Bnd_Box.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Iterator.hxx>

#include "convert.h"

namespace adacpp::kernel::occt {

namespace {

void collect(const TopoDS_Shape &s, std::vector<TopoDS_Shape> &out) {
    const auto refuse = [](const char *why) { throw Refusal{{Error::Code::BadInput, why}}; };
    if (s.IsNull())
        refuse("an operand without a shape");
    if (s.ShapeType() == TopAbs_COMPOUND) {
        for (TopoDS_Iterator part(s); part.More(); part.Next())
            collect(part.Value(), out);
        return;
    }
    if (s.ShapeType() != TopAbs_SOLID)
        refuse("an operand that is not a solid");
    bool shells = false;
    for (TopoDS_Iterator part(s); part.More(); part.Next()) {
        if (part.Value().ShapeType() != TopAbs_SHELL)
            refuse("a solid with loose faces, edges or points inside");
        if (!BRep_Tool::IsClosed(part.Value()))
            refuse("a solid that is not closed");
        shells = true;
    }
    if (!shells)
        refuse("a solid without a face");
    out.push_back(s);
}

} // namespace

std::vector<TopoDS_Shape> closed_solids(const TopoDS_Shape &s) {
    std::vector<TopoDS_Shape> out;
    collect(s, out);
    if (out.empty())
        throw Refusal{{Error::Code::BadInput, "an operand without a solid"}};
    return out;
}

Apart apart(const std::vector<TopoDS_Shape> &solids) {
    constexpr size_t MANY = 50;
    constexpr double TOUCHING = 1e-4; // of the smaller one
    std::vector<Bnd_Box> boxes(solids.size());
    for (size_t i = 0; i < solids.size(); ++i)
        BRepBndLib::Add(solids[i], boxes[i], false);
    size_t close = 0;
    for (size_t i = 0; i < solids.size(); ++i)
        for (size_t k = 0; k < i; ++k) {
            if (boxes[i].IsOut(boxes[k]))
                continue;
            if (++close > MANY)
                return Apart::Unknown;
            const TopoDS_Shape both =
                BRepAlgoAPI_Common(BRepBuilderAPI_Copy(solids[i]).Shape(), BRepBuilderAPI_Copy(solids[k]).Shape())
                    .Shape();
            if (volume_of(both) > TOUCHING * std::min(volume_of(solids[i]), volume_of(solids[k])))
                return Apart::No;
        }
    return Apart::Yes;
}

} // namespace adacpp::kernel::occt
