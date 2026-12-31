// Difference, union and intersection of two shapes that a kernel holds already, as the kernel gives them. A result that
// a check refuses still is the result: there is no other way here, and the caller hears what was found.
#pragma once

#include <string>
#include <vector>

#include "kernel.h"

namespace adacpp::kernel {

struct Report {
    enum class Checked {
        None,   // nothing, `unchecked` says why
        Bounds, // the volume lies between the least and the most that the operands allow. For a union or an
                // intersection, and it misses more wrong results than it finds: all that lie between the two.
        Usual,  // for a difference: also what the kernel looks for, as Check::Usual does at each cut (series.h)
        Full,   // also compared with the opposite operation: the volumes have to add up
    };
    Checked checked = Checked::None;
    std::string unchecked; // why it is less than was asked for
    std::string doubt;     // what is wrong with the result; empty if nothing was found
};

struct Combination {
    Shape shape;
    bool gave_up = false; // as Combined::gave_up
    Report report;
};

// a op b. Checked when both operands are closed solids, one or more, turned the right way; any others go through as
// they are. `compare_volumes` asks for Report::Checked::Full, which takes the opposite operation as well, on copies.
// The operands themselves may be changed as CombineOptions::keep_operands says. An Error only where the operation gave
// no result.
Outcome<Combination> combine(const Kernel &kernel, Op op, const Shape &a, const Shape &b, bool compare_volumes = false);

struct CutInTurn {
    Shape shape;
    std::vector<Shape> tool_faces; // those that `shape` has not from the solid, in its order
    std::vector<Report> reports;   // one for each tool
};

// `solid` less each of the tools, one after another in the order given. BadInput where the kernel gives up on one of
// them.
Outcome<CutInTurn> cut_in_turn(const Kernel &kernel, const Shape &solid, const std::vector<Shape> &tools);

} // namespace adacpp::kernel
