#include "series.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>

#include "cut_common.h"

namespace adacpp::kernel {

using ngeom::TessMesh;
using ngeom::Vec3;

namespace {

using Code = Error::Code;

struct Tool {
    Solid solid; // one piece
    Box box;
};
using Group = std::vector<Tool>; // apart from each other: one operation takes them all

std::array<double, 6> corners(const Box &b) {
    return {b.low.x, b.low.y, b.low.z, b.high.x, b.high.y, b.high.z};
}

// The pieces within reach of the solid, in as few groups as come from putting each into the first it fits in.
std::vector<Group> grouped(const Solid &solid, const std::vector<Solid> &tools, double tolerance, SeriesResult &r) {
    std::vector<Box> parts;
    parts.reserve(solid.pieces.size());
    for (const Piece &p : solid.pieces)
        parts.push_back(box_of(Solid{{p}}));
    std::vector<Tool> near;
    for (const Solid &t : tools)
        for (const Piece &p : t.pieces) {
            ++r.pieces;
            Tool one{Solid{{p}}, {}};
            one.box = box_of(one.solid);
            if (std::all_of(parts.begin(), parts.end(), [&](const Box &b) { return b.apart(one.box, tolerance); }))
                ++r.out_of_reach;
            else
                near.push_back(std::move(one));
        }
    // By place, so that the caller's order makes no difference.
    std::stable_sort(near.begin(), near.end(),
                     [](const Tool &a, const Tool &b) { return corners(a.box) < corners(b.box); });
    std::vector<Group> groups;
    for (Tool &t : near) {
        const auto fits = [&](const Group &g) {
            return std::all_of(g.begin(), g.end(), [&](const Tool &o) { return o.box.apart(t.box, 2 * tolerance); });
        };
        auto g = std::find_if(groups.begin(), groups.end(), fits);
        if (g == groups.end())
            g = groups.insert(g, Group{});
        g->push_back(std::move(t));
    }
    return groups;
}

struct Operands {
    double solid = 0, tools = 0; // of the operands: the whole, and all the tools together
};

Error cut_exact(const Kernel &k, const Solid &solid, const std::vector<Group> &groups, double tolerance, bool check,
                SeriesResult &r, Operands &before) {
    const Vec3 origin = origin_for(box_of(solid));
    const auto start = k.take_in(brought(solid, origin * -1.0), tolerance);
    if (!start)
        return start.error();
    ++r.taken_in;
    Shape now = *start;
    double volume = std::nan("");
    if (check) {
        const auto v = k.volume(now);
        if (!v)
            return v.error();
        if (!(*v > 0))
            return {Code::BadInput, "a solid without a volume"};
        volume = before.solid = *v;
    }
    for (const Group &g : groups) {
        std::vector<Shape> tools;
        double all = 0, smallest = volume;
        for (const Tool &t : g) {
            const auto one = k.take_in(brought(t.solid, origin * -1.0), tolerance);
            if (!one)
                return one.error();
            ++r.taken_in;
            tools.push_back(*one);
            if (!check)
                continue;
            const auto v = k.volume(*one);
            if (!v)
                return v.error();
            if (!(*v > 0))
                return {Code::BadInput, "a tool without a volume"};
            all += *v;
            smallest = std::min(smallest, *v);
        }
        before.tools += all;
        const auto cut = k.subtract(now, tools, tolerance, check);
        if (!cut)
            return cut.error();
        ++r.operations;
        now = cut->shape;
        if (!check)
            continue;
        if (!cut->doubt.empty())
            return {Code::CheckFailed, cut->doubt};
        const auto v = k.volume(now);
        if (!v)
            return v.error();
        const double limit = std::max(EXACT.of_smaller * smallest, EXACT.of_sum * before.solid);
        if (!(*v <= volume + limit && *v >= volume - all - limit && *v >= -limit)) {
            char text[120];
            std::snprintf(text, sizeof text, "a cut took %.6g away, with tools of %.6g", volume - *v, all);
            return {Code::CheckFailed, text};
        }
        volume = *v;
        if (volume <= limit) // whatever comes next has nothing to cut
            break;
    }
    if (check) {
        const auto whole = k.finish(now);
        if (!whole)
            return whole.error();
        if (!whole->doubt.empty())
            return {Code::CheckFailed, whole->doubt};
        now = whole->shape;
        r.kept_split = whole->kept_split;
    }
    const auto out = k.give_back(now);
    if (!out)
        return out.error();
    ++r.given_back;
    if (check) {
        if (const size_t open = open_edges(*out))
            return {Code::CheckFailed, "the result has " + std::to_string(open) + " open edges"};
        if (out->pieces.empty() && volume > EXACT.of_sum * before.solid)
            return {Code::CheckFailed, "a result with a volume came back without a piece"};
    }
    r.solid = brought(*out, origin);
    r.nothing_left = r.solid.pieces.empty();
    r.volume = r.nothing_left && check ? 0 : volume;
    return {};
}

// The series by mesh, about the middle of the solid's box.
struct ByMesh {
    TessMesh mesh;
    Vec3 origin;
    double solid = 0, tools = 0, volume = 0; // of the operands and the result
    double common = 0; // to the solid and the tools. mesh_boolean widens a cutter a little, but not for this
};

Error cut_by_mesh(const Solid &solid, const std::vector<Group> &groups, const ngeom::TessParams &params, ByMesh &m) {
    const Box box = box_of(solid);
    m.origin = std::isfinite(box.size()) ? box.middle() : point_on(solid);
    Error imprecise{Code::Failed, "the solids are too far apart for their size to be in one mesh of single precision"};
    Error open{Code::Failed, "the meshes can't be cut: not closed, or no mesh boolean in this build"};
    Part start(solid, m.origin, params);
    if (!(start.volume > 0))
        return {Code::BadInput, "a solid without a closed mesh turned outwards"};
    if (!start.precise)
        return imprecise;
    if (!closed(start, m.mesh))
        return open;
    m.solid = m.volume = start.volume;
    for (const Group &g : groups) {
        TessMesh tools; // apart from each other, so together they are one closed mesh
        double all = 0;
        for (const Tool &t : g) {
            const Part p(t.solid, m.origin, params);
            if (!(p.volume > 0))
                return {Code::BadInput, "a tool without a closed mesh turned outwards"};
            if (!p.precise)
                return imprecise;
            const auto first = static_cast<uint32_t>(tools.positions.size() / 3);
            tools.positions.insert(tools.positions.end(), p.mesh.positions.begin(), p.mesh.positions.end());
            tools.normals.insert(tools.normals.end(), p.mesh.normals.begin(), p.mesh.normals.end());
            for (const uint32_t i : p.mesh.indices)
                tools.indices.push_back(first + i);
            all += p.volume;
        }
        m.tools += all;
        TessMesh left, taken;
        const double result = cut_meshes(Op::Difference, m.mesh, tools, left),
                     rest = cut_meshes(Op::Intersection, m.mesh, tools, taken);
        if (result == 0 && rest == 0)
            return open;
        double error = 0;
        const Error e = check_volumes(Op::Difference, {m.volume, all, result, rest}, MESH, error);
        if (e.code != Code::None)
            return e;
        m.mesh = std::move(left);
        m.volume = result;
        m.common += rest;
        if (m.mesh.indices.empty())
            break;
    }
    return {};
}

// Whether the meshes lose as much as the exact solids did; `r.checked` and `r.unchecked` say what came of it.
Error compare(const Solid &solid, const std::vector<Group> &groups, ngeom::TessParams params, const Operands &exact,
              SeriesResult &r) {
    params.max_angle /= 4;
    params.deflection /= 16;
    params.model_scale = 0;
    ByMesh m;
    if (const Error e = cut_by_mesh(solid, groups, params, m); e.code != Code::None) {
        r.unchecked = "not checked by mesh: " + e.detail;
        return {};
    }
    constexpr double LEAST = 1e-4; // of the solid
    const double off = std::abs(exact.solid - r.volume - m.common),
                 own = std::abs(exact.solid - m.solid) + std::abs(exact.tools - m.tools);
    if (off > own + LEAST * exact.solid) {
        char text[120];
        std::snprintf(text, sizeof text, "the meshes lose %.6g, the exact solids %.6g", m.common,
                      exact.solid - r.volume);
        return {Code::CheckFailed, text};
    }
    r.checked = Check::Full;
    return {};
}

} // namespace

SeriesResult cut_all(const Kernel *exact, const Solid &solid, const std::vector<Solid> &tools,
                     const SeriesOptions &options) {
    SeriesResult r;
    const auto refuse = [&](const Error &e) {
        r.not_exact = r.failure = e;
        return r;
    };
    if (const Error e = check_input(solid); e.code != Code::None)
        return refuse(e);
    for (const Solid &t : tools)
        if (const Error e = check_input(t); e.code != Code::None)
            return refuse(e);
    const auto tolerance = tolerance_for(solid, options.tolerance);
    if (!tolerance)
        return refuse(tolerance.error());

    const size_t made = meshes_made();
    std::vector<Group> groups = grouped(solid, tools, *tolerance, r);
    r.tolerance = *tolerance;
    if (groups.empty()) {
        r.way = SeriesResult::Way::Exact;
        r.solid = solid;
        r.volume = std::nan("");
        r.checked = options.check; // there is no operation to doubt
        return r;
    }
    const auto attempt = [&](SeriesResult &to) {
        Operands volumes;
        to.not_exact = cut_exact(*exact, solid, groups, to.tolerance, options.check != Check::None, to, volumes);
        if (to.not_exact.code != Code::None)
            return false;
        to.checked = options.check == Check::None ? Check::None : Check::Usual;
        if (options.check == Check::Full)
            to.not_exact = compare(solid, groups, options.mesh, volumes, to);
        return to.not_exact.code == Code::None;
    };
    // What is left of an attempt that failed: what it took, and nothing that it gave.
    const auto start_again = [&](SeriesResult &from) {
        SeriesResult to;
        to.not_exact = from.not_exact;
        to.at_given_tolerance = from.at_given_tolerance;
        to.tolerance = from.tolerance;
        to.pieces = from.pieces;
        to.out_of_reach = from.out_of_reach;
        to.operations = from.operations;
        to.taken_in = from.taken_in;
        to.given_back = from.given_back;
        to.retries = from.retries;
        from = std::move(to);
    };
    bool done = exact && attempt(r);
    if (!exact) {
        r.not_exact = {Code::NotAvailable, "there is no exact kernel in this build"};
    } else if (!done && r.not_exact.code != Code::NotAvailable && r.not_exact.code != Code::Unsupported) {
        start_again(r);
        // A larger tolerance is where most faults of a kernel come from.
        if (const auto usual = tolerance_for(solid, 0); usual && *usual < *tolerance) {
            r.at_given_tolerance = r.not_exact;
            r.tolerance = *usual;
            r.retries = 1;
            SeriesResult anew;
            groups = grouped(solid, tools, *usual, anew);
            r.out_of_reach = anew.out_of_reach;
            if (groups.empty()) { // then the tools were as near as the given tolerance, and don't touch it
                r.way = SeriesResult::Way::Exact;
                r.solid = solid;
                r.volume = std::nan("");
                r.not_exact = {};
                r.checked = options.check;
                r.meshes = meshes_made() - made;
                return r;
            }
            done = attempt(r);
        }
    }
    if (done) {
        r.way = SeriesResult::Way::Exact;
        r.meshes = meshes_made() - made;
        return r;
    }

    // From the originals again, by mesh.
    start_again(r);
    ByMesh m;
    r.failure = cut_by_mesh(solid, groups, options.mesh, m);
    r.meshes = meshes_made() - made;
    if (r.failure.code == Code::None) {
        r.way = SeriesResult::Way::Mesh;
        r.nothing_left = m.mesh.indices.empty();
        r.volume = r.nothing_left ? 0 : m.volume;
        r.mesh = std::move(m.mesh);
        r.mesh_origin = m.origin;
    }
    return r;
}

SeriesResult cut_all(const Solid &solid, const std::vector<Solid> &tools, const SeriesOptions &options) {
    return cut_all(exact_kernel(), solid, tools, options);
}

} // namespace adacpp::kernel
