#include "combine.h"

#include <algorithm>
#include <cstdio>
#include <vector>

#include "cut_common.h"

namespace adacpp::kernel {

namespace {

using Code = Error::Code;
using Checked = Report::Checked;

// What the result's volume has to lie between, whatever the operands have in common.
Error check_bounds(Op op, double a, double b, double result) {
    const double smaller = std::min(a, b), larger = std::max(a, b);
    double least = 0, most = smaller;
    if (op == Op::Difference) {
        least = std::max(a - b, 0.0);
        most = a;
    } else if (op == Op::Union) {
        least = larger;
        most = a + b;
    }
    const double slack = std::max(EXACT.of_smaller * smaller, EXACT.of_sum * larger);
    if (result >= least - slack && result <= most + slack)
        return {};
    char text[160];
    std::snprintf(text, sizeof text, "its volume is %.6g, and operands of %.6g and %.6g allow %.6g to %.6g", result, a,
                  b, least, most);
    return {Code::CheckFailed, text};
}

using Measure = Outcome<double> (Kernel::*)(const Shape &) const;

// The first of the shapes that can't be measured is the Error.
Outcome<std::vector<double>> volumes(const Kernel &k, Measure how, const std::vector<const Shape *> &shapes) {
    std::vector<double> out;
    for (const Shape *s : shapes) {
        const auto v = (k.*how)(*s);
        if (!v)
            return v.error();
        out.push_back(*v);
    }
    return out;
}

// What `look` finds wrong with the shapes' volumes, and finds still when they are measured closely: that takes long, so
// only a result that is about to be refused is. An Error with the code CheckFailed, or why there are no volumes.
template <class F> Error look_at(const Kernel &k, const std::vector<const Shape *> &shapes, F &&look) {
    const auto v = volumes(k, &Kernel::volume, shapes);
    if (!v)
        return v.error();
    Error found = look(*v);
    if (found.code == Code::None)
        return found;
    const auto close = volumes(k, &Kernel::close_volume, shapes);
    if (close)
        return look(*close);
    found.detail += ". The volumes are known only roughly";
    return found;
}

// Of measured operands and their checked result.
void check_volumes_of(const Kernel &k, Op op, const Shape &a, const Shape &b, bool compare, Combination &r) {
    Report &report = r.report;
    Error e = look_at(k, {&a, &b, &r.shape},
                      [&](const std::vector<double> &v) { return check_bounds(op, v[0], v[1], v[2]); });
    if (e.code != Code::None && e.code != Code::CheckFailed) {
        report.unchecked = e.detail;
        return;
    }
    report.checked = op == Op::Difference ? Checked::Usual : Checked::Bounds;
    report.doubt = e.detail;
    if (!compare || !report.doubt.empty())
        return;
    const auto other = k.combine(partner(op), a, b, {.keep_operands = true});
    if (other)
        e = look_at(k, {&a, &b, &r.shape, &other->shape}, [&](const std::vector<double> &v) {
            double off = 0;
            return check_volumes(op, {v[0], v[1], v[2], v[3]}, EXACT, off);
        });
    if (!other || (e.code != Code::None && e.code != Code::CheckFailed)) {
        report.unchecked = "the volumes were not compared: " + (other ? e : other.error()).detail;
        return;
    }
    report.checked = Checked::Full;
    report.doubt = e.detail;
}

Outcome<Combination> combined(const Kernel &k, Op op, const Shape &a, const Shape &b, bool compare, bool in_turn) {
    const auto solid_a = k.as_solids(a), solid_b = k.as_solids(b);
    const bool check = solid_a && solid_b;
    const Shape &first = solid_a ? *solid_a : a, &second = solid_b ? *solid_b : b;
    const auto made = k.combine(op, first, second, {.twice = in_turn, .check = check, .trace = in_turn});
    if (!made)
        return made.error();
    Combination r{made->shape, made->gave_up, {Checked::None, made->unchecked, made->doubt}};
    if (!check)
        r.report.unchecked = (solid_a ? solid_b : solid_a).error().detail;
    else if (made->gave_up)
        r.report.unchecked = "there is no result";
    else if (made->unchecked.empty() && made->doubt.empty())
        check_volumes_of(k, op, first, second, compare, r);
    if (!made->doubt.empty())
        r.report.checked = Checked::Usual;
    if (r.report.doubt.empty())
        return r;
    bool unknown = false;
    for (const Shape *s : {&first, &second})
        if (const auto apart = k.apart(*s); apart && *apart == Apart::No) {
            r.report = {Checked::None, "an operand's solids overlap", {}};
            return r;
        } else if (apart && *apart == Apart::Unknown) {
            unknown = true;
        }
    if (unknown)
        r.report.doubt += ". Or an operand's solids overlap: there are too many close to each other to look at that";
    return r;
}

} // namespace

Outcome<Combination> combine(const Kernel &kernel, Op op, const Shape &a, const Shape &b, bool compare_volumes) {
    return combined(kernel, op, a, b, compare_volumes, false);
}

Outcome<CutInTurn> cut_in_turn(const Kernel &kernel, const Shape &solid, const std::vector<Shape> &tools) {
    CutInTurn r{solid, {}, {}};
    for (const Shape &tool : tools) {
        const auto cut = combined(kernel, Op::Difference, r.shape, tool, false, true);
        if (!cut)
            return cut.error();
        if (cut->gave_up)
            return Error{Code::BadInput,
                         std::string(kernel.name()) + " can't cut with tool " + std::to_string(r.reports.size())};
        r.shape = cut->shape;
        r.reports.push_back(cut->report);
    }
    if (tools.empty())
        return r;
    const auto faces = kernel.tool_faces(r.shape);
    if (!faces)
        return faces.error();
    r.tool_faces = *faces;
    return r;
}

} // namespace adacpp::kernel
