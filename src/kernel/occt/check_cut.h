// What an operation of OCCT says about itself when it is asked in the right places.
#pragma once

#include <string>
#include <vector>

#include <BRepAlgoAPI_Cut.hxx>

namespace adacpp::kernel::occt {

// Why `cut`, solid less tools, is doubted; empty if it isn't. `smallest` is the volume of the smallest of them.
//
// OCCT can overlook that a tool meets the solid, find where they meet and not use it, or leave a tool's faces
// standing in the material, all without an error, and BRepCheck takes the result for valid. So:
// - a face of the result has the solid on one side, and a tool's face has it on the side away from the tool;
// - a tool that left no face of its own is asked for: no point of its faces may lie in the solid;
// - beside each edge that solid and tool make, the tool's face is there where it goes into the solid, and only there;
// - every edge is used as often one way as the other.
std::string doubt(BRepAlgoAPI_Cut &cut, const TopoDS_Shape &solid, const std::vector<TopoDS_Shape> &tools,
                  double tolerance, double smallest);

// What BRepCheck_Analyzer says of `s`, all solids, in a time that grows with the number of holes in a face and not
// with its square.
bool valid(const TopoDS_Shape &s);

} // namespace adacpp::kernel::occt
