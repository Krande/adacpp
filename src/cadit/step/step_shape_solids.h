// A solid of a STEP file for the project's own kernel layer, if it is of the kinds that are known to come out as
// OCCT's reader makes them: faces on planes, cylinders, cones and tori between lines, circles and ellipses, in closed
// shells. Any other is refused with a reason, so that the caller can leave it to that reader. No OCCT in here.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../../kernel/solid.h"
#include "step_reader.h"

namespace adacpp::step {

struct ShapeSolid {
    kernel::Solid solid;
    std::vector<int> edges;  // the numbers of its edges in the file, each once in a shell
    std::vector<long> faces; // those of its faces, in the order of the pieces' shells
    std::string why;         // it was refused; the rest means nothing then
};

// Whether each record that a solid is made of is there, of the kind that belongs there, and complete. The reader leaves
// out what isn't, or takes a value of its own for it, and goes on.
class SolidRecords {
public:
    explicit SolidRecords(Resolver &r) : r_(r) {}

    // Why the solid isn't whole; empty if it is.
    std::string why_not(long id) {
        why_.clear();
        right_.clear();
        solid(id);
        return why_;
    }

private:
    Resolver &r_;
    std::string why_;
    std::unordered_set<long> right_; // the faces, loops and edges found to be: a file may name one any number of times

    bool no(long id, const std::string &why) {
        if (why_.empty())
            why_ = "#" + std::to_string(id) + ": " + why;
        return false;
    }
    // The arguments of the record that `v` refers to; null if it isn't one of these kinds, with so many arguments.
    const std::vector<Value> *record(long by, const Value &v, std::initializer_list<std::string_view> kinds,
                                     size_t count) {
        const Instance *in = v.is_ref() ? r_.inst(v.i) : nullptr;
        if (!in || in->complex || std::find(kinds.begin(), kinds.end(), in->type) == kinds.end()) {
            no(by, "no " + std::string(*kinds.begin()) + " where one belongs");
            return nullptr;
        }
        if (in->args.size() != count) {
            no(v.i, std::string(in->type) + " with more or fewer arguments than it has");
            return nullptr;
        }
        return &in->args;
    }
    bool flag(long id, const Value &v) {
        return (v.kind == Kind::Enum && (v.s == "T" || v.s == "F")) || no(id, "neither .T. nor .F. where one belongs");
    }
    template <class F> bool each(long id, const Value &list, F &&f) {
        if (list.kind != Kind::List || list.items.empty())
            return no(id, "no list where one belongs");
        return std::all_of(list.items.begin(), list.items.end(), f);
    }

    bool solid(long id) {
        const Instance *in = r_.inst(id);
        const bool hollow = in && in->type == "BREP_WITH_VOIDS";
        if (!in || in->complex || (!hollow && in->type != "MANIFOLD_SOLID_BREP") || in->args.size() != (hollow ? 3 : 2))
            return no(id, "not a solid of faces");
        return shell(id, in->args[1]) && (!hollow || each(id, in->args[2], [&](const Value &v) {
                   const auto *a = record(id, v, {"ORIENTED_CLOSED_SHELL"}, 4);
                   return a && flag(v.i, (*a)[3]) && shell(v.i, (*a)[2]);
               }));
    }
    bool shell(long by, const Value &v) {
        return once(v, [&] {
            const auto *a = record(by, v, {"CLOSED_SHELL"}, 2);
            return a && each(v.i, (*a)[1], [&](const Value &f) { return face(v.i, f); });
        });
    }
    // Whether the record is right, by `check` if it is met for the first time. The first that isn't ends it all.
    template <class F> bool once(const Value &v, F &&check) {
        return (v.is_ref() && right_.count(v.i) > 0) || (check() && right_.insert(v.i).second);
    }
    bool face(long by, const Value &v) {
        return once(v, [&] { return read_face(by, v); });
    }
    bool read_face(long by, const Value &v) {
        const auto *a = record(by, v, {"ADVANCED_FACE", "FACE_SURFACE"}, 4);
        return a && flag(v.i, (*a)[3]) && ((*a)[2].is_ref() || no(v.i, "a face without a surface")) &&
               surface((*a)[2]) && each(v.i, (*a)[1], [&](const Value &b) { return bound(v.i, b); });
    }
    bool surface(const Value &v) {
        const Instance *in = r_.inst(v.i);
        if (!in || in->complex)
            return no(v.i, in ? "a face on a surface of a complex record" : "a surface that isn't there");
        const size_t numbers = in->type == "PLANE"                                               ? 0
                               : in->type == "CYLINDRICAL_SURFACE"                               ? 1
                               : in->type == "CONICAL_SURFACE" || in->type == "TOROIDAL_SURFACE" ? 2
                                                                                                 : NONE;
        return numbers == NONE ? no(v.i, "a face on a " + std::string(in->type)) : with_numbers(v.i, *in, 2, numbers);
    }
    bool with_numbers(long id, const Instance &in, size_t from, size_t count) {
        return (in.args.size() == from + count &&
                std::all_of(in.args.begin() + static_cast<std::ptrdiff_t>(from), in.args.end(),
                            [](const Value &n) { return n.kind == Kind::Real || n.kind == Kind::Int; })) ||
               no(id, std::string(in.type) + " without its numbers");
    }
    bool bound(long by, const Value &v) {
        return once(v, [&] { return read_bound(by, v); });
    }
    bool read_bound(long by, const Value &v) {
        const auto *a = record(by, v, {"FACE_OUTER_BOUND", "FACE_BOUND"}, 3);
        if (!a || !flag(v.i, (*a)[2]))
            return false;
        return once((*a)[1], [&] {
            const auto *l = record(v.i, (*a)[1], {"EDGE_LOOP"}, 2);
            return l && each((*a)[1].i, (*l)[1], [&](const Value &e) { return edge((*a)[1].i, e); });
        });
    }
    bool edge(long by, const Value &v) {
        return once(v, [&] { return read_edge(by, v); });
    }
    bool read_edge(long by, const Value &v) {
        const auto *a = record(by, v, {"ORIENTED_EDGE"}, 5);
        if (!a || !flag(v.i, (*a)[4]))
            return false;
        const Value &curve = (*a)[3];
        const auto *c = record(v.i, curve, {"EDGE_CURVE"}, 5);
        if (!c || !flag(curve.i, (*c)[4]))
            return false;
        if (curve.i > std::numeric_limits<int>::max())
            return no(curve.i, "a number too large for an edge");
        return this->curve(curve.i, (*c)[3]);
    }
    // What isn't taken is refused here: the reader follows a curve that names itself without an end.
    bool curve(long by, const Value &v) {
        Value at = v;
        for (int depth = 0; depth < 8; ++depth) {
            const Instance *in = at.is_ref() ? r_.inst(at.i) : nullptr;
            if (!in)
                return no(by, "an edge without a curve");
            if (in->type == "SURFACE_CURVE" || in->type == "SEAM_CURVE" || in->type == "INTERSECTION_CURVE") {
                if (in->args.size() != 4 || in->args[2].kind != Kind::List || in->args[3].kind != Kind::Enum)
                    return no(at.i, "an incomplete " + std::string(in->type));
                at = in->args[1];
                continue;
            }
            if (in->type == "LINE") {
                const auto *way = in->args.size() == 3 ? record(at.i, in->args[2], {"VECTOR"}, 3) : nullptr;
                return way ? with_numbers(in->args[2].i, *r_.inst(in->args[2].i), 2, 1)
                           : no(at.i, "an incomplete line");
            }
            const size_t numbers = in->type == "CIRCLE" ? 1 : in->type == "ELLIPSE" ? 2 : NONE;
            return numbers == NONE ? no(by, "an edge on a curve of another kind") : with_numbers(at.i, *in, 2, numbers);
        }
        return no(by, "an edge on a curve of another kind");
    }
    static constexpr size_t NONE = static_cast<size_t>(-1);
};

namespace shape_solids {

namespace ng = adacpp::ngeom;

// In millimetres: how far a point may be off the surface or curve it is on, and how short an edge may be.
constexpr double OFF = 1e-6, SHORTEST = 1e-2;

inline ng::Frame scaled(ng::Frame f, double by) {
    f.o = f.o * by;
    return f;
}

// The surface of a face in the unit asked for, if `record`, its kind in the file, is one of those taken. The reader
// gives a plane through the outline as well where it knows nothing of the surface. No spheres: the kernel cuts such a
// face out of a whole ball that has its seam elsewhere than the file's.
inline std::shared_ptr<ng::Surface> scaled(const ng::Surface &s, std::string_view record, double by) {
    if (const auto *p = dynamic_cast<const ng::PlaneSurface *>(&s); p && record == "PLANE")
        return std::make_shared<ng::PlaneSurface>(scaled(p->f, by));
    if (const auto *c = dynamic_cast<const ng::CylinderSurface *>(&s); c && record == "CYLINDRICAL_SURFACE")
        return std::make_shared<ng::CylinderSurface>(scaled(c->f, by), c->r * by);
    if (const auto *c = dynamic_cast<const ng::ConeSurface *>(&s); c && record == "CONICAL_SURFACE")
        return std::make_shared<ng::ConeSurface>(scaled(c->f, by), c->r0 * by, c->semi_angle);
    if (const auto *t = dynamic_cast<const ng::TorusSurface *>(&s); t && record == "TOROIDAL_SURFACE")
        return std::make_shared<ng::TorusSurface>(scaled(t->f, by), t->R * by, t->r * by);
    return nullptr;
}

// Why the edge isn't taken; empty if it is. It is moved to the unit asked for.
inline std::string take_edge(Resolver &r, ng::OrientedEdgeN &e, const ng::Surface &on, double mm, double scale) {
    if (!r.has_its_points(e.edge_id))
        return "an edge on a curve of another kind, or without its points";
    // All comparisons are written so that a coordinate that is no number is refused.
    const auto off = [&](const ng::Vec3 &p) { return !(on.point_residual(p) * mm <= OFF); };
    if (off(e.e_start) || off(e.e_end))
        return "an edge off its surface";
    const ng::Vec3 along = e.e_end - e.e_start;
    const bool round = along.norm() == 0;
    if (!round && !(along.norm() * mm >= SHORTEST))
        return "an edge without a length";
    if (!e.geometry) {
        const std::shared_ptr<const ng::LineCurve> line = r.line_of_edge(e.edge_id);
        if (!line)
            return "an edge on a curve of another kind";
        const ng::Vec3 way = line->dir.normalized();
        if (round || (way.dot(along) > 0) != e.same_sense)
            return "an edge against its line";
        for (const ng::Vec3 &p : {e.e_start, e.e_end})
            if (!((p - line->pnt).cross(way).norm() * mm <= OFF))
                return "an edge off its line";
        if (off((e.e_start + e.e_end) * 0.5))
            return "an edge off its surface";
    } else {
        const auto *c = dynamic_cast<const ng::CircleCurve *>(e.geometry.get());
        const auto *l = dynamic_cast<const ng::EllipseCurve *>(e.geometry.get());
        if (!c && !l)
            return "an edge on a curve of another kind";
        const ng::Frame &f = c ? c->f : l->f;
        const double a = c ? c->r : l->a1, b = c ? c->r : l->a2;
        if (!(std::min(a, b) * mm >= SHORTEST))
            return "a circle or ellipse without a radius";
        for (const ng::Vec3 &p : {e.e_start, e.e_end}) {
            const ng::Vec3 q = f.to_local(p);
            const double t = std::atan2(q.y / b, q.x / a);
            if (!((e.geometry->point(t) - p).norm() * mm <= OFF))
                return "an edge off its circle or ellipse";
        }
        for (int i = 0; i < 12; ++i) // it is on the surface all round, or it isn't its section
            if (off(e.geometry->point(i * 0.5 + 0.1)))
                return "an edge off its surface";
        if (c)
            e.geometry = std::make_shared<ng::CircleCurve>(scaled(f, scale), a * scale);
        else
            e.geometry = std::make_shared<ng::EllipseCurve>(scaled(f, scale), a * scale, b * scale);
    }
    for (ng::Vec3 *p : {&e.start, &e.end, &e.e_start, &e.e_end})
        *p = *p * scale;
    return {};
}

// The uses of each edge by the faces of a shell, and which faces hang together by them.
struct Joints {
    std::map<int, std::vector<size_t>> faces; // by edge

    bool closed() const {
        return std::all_of(faces.begin(), faces.end(), [](const auto &e) { return e.second.size() == 2; });
    }
    bool one_piece(size_t count) const {
        std::vector<size_t> over(count);
        std::iota(over.begin(), over.end(), size_t(0));
        const auto top = [&](size_t f) {
            while (over[f] != f)
                f = over[f] = over[over[f]];
            return f;
        };
        for (const auto &[edge, by] : faces)
            for (const size_t f : by)
                if (const size_t a = top(f), b = top(by.front()); a != b) {
                    over[a] = b;
                    --count;
                }
        return count == 1;
    }
};

// How far a corner is from an edge, between the ends of that edge; far for one beyond them.
inline double beside(const ng::OrientedEdgeN &e, const ng::Vec3 &p) {
    constexpr double FAR_OFF = std::numeric_limits<double>::infinity();
    const auto *c = dynamic_cast<const ng::CircleCurve *>(e.geometry.get());
    const auto *l = dynamic_cast<const ng::EllipseCurve *>(e.geometry.get());
    if (!c && !l) {
        const ng::Vec3 way = e.end - e.start, to = p - e.start;
        const double t = to.dot(way) / way.dot(way);
        return t > 0 && t < 1 ? (to - way * t).norm() : FAR_OFF;
    }
    const ng::Frame &f = c ? c->f : l->f;
    const double a = c ? c->r : l->a1, b = c ? c->r : l->a2;
    const auto angle = [&](const ng::Vec3 &q) { return std::atan2(f.to_local(q).y / b, f.to_local(q).x / a); };
    const auto after = [](double from, double to) { return to < from ? to - from + ng::TWO_PI : to - from; };
    const double from = angle(e.same_sense ? e.e_start : e.e_end), to = angle(e.same_sense ? e.e_end : e.e_start);
    const double t = angle(p);
    return from == to || after(from, t) < after(from, to) ? (e.geometry->point(t) - p).norm() : FAR_OFF;
}

// Whether the outline of a face meets itself in a corner, where OCCT's reader makes several faces of it. On a surface
// that closes it may, along a seam.
inline bool touches_itself(const ng::FaceSurfaceN &face, bool plane, double tolerance) {
    for (const ng::FaceBoundN &b : face.bounds)
        for (const ng::OrientedEdgeN &corner : b.loop->edges)
            for (size_t i = 0; plane && i < face.bounds.size(); ++i)
                for (const ng::OrientedEdgeN &e : face.bounds[i].loop->edges) {
                    const ng::Vec3 &p = corner.start;
                    if ((p - e.start).norm() > 0 && (p - e.end).norm() > 0 && beside(e, p) < tolerance)
                        return true;
                }
    std::set<int> edges;
    std::set<std::array<double, 3>> corners;
    bool seam = false, met = false;
    for (const ng::FaceBoundN &b : face.bounds)
        for (const ng::OrientedEdgeN &e : b.loop->edges) {
            seam = !edges.insert(e.edge_id).second || seam;
            met = !corners.insert({e.start.x, e.start.y, e.start.z}).second || met;
        }
    return seam ? plane : met;
}

inline std::string take_loop(Resolver &r, ng::LoopN &loop, const ng::Surface &on, double mm, double scale) {
    if (loop.is_poly || loop.edges.empty())
        return "a loop without edges";
    const bool straight =
        std::all_of(loop.edges.begin(), loop.edges.end(), [](const auto &e) { return e.geometry == nullptr; });
    if (straight && loop.edges.size() < 3)
        return "a loop without an area";
    for (size_t i = 0; i < loop.edges.size(); ++i)
        if (!((loop.edges[i].end - loop.edges[(i + 1) % loop.edges.size()].start).norm() * mm <= OFF))
            return "a loop with a gap";
    for (ng::OrientedEdgeN &e : loop.edges) {
        if (std::string why = take_edge(r, e, on, mm, scale); !why.empty())
            return why;
    }
    return {};
}

} // namespace shape_solids

// The solid with the number `id`. `mm`: the unit of its numbers in millimetres; `scale`: in the unit asked for.
inline ShapeSolid shape_solid(Resolver &r, long id, double mm, double scale) {
    namespace ng = adacpp::ngeom;
    ShapeSolid out;
    const auto refused = [&](const std::string &why) {
        out.why = "#" + std::to_string(id) + ": " + why;
        return out;
    };
    if (out.why = SolidRecords(r).why_not(id); !out.why.empty())
        return out;
    const ng::NgeomRoot root = r.resolve_root(id);
    if (!root.unread.empty() || root.shells.empty() || root.shells.front().kind != ng::ShellN::Kind::Outer)
        return refused("not a solid of faces");
    out.solid.pieces.emplace_back();
    kernel::Piece &piece = out.solid.pieces.back();
    for (const ng::ShellN &s : root.shells) {
        kernel::Shell shell;
        shape_solids::Joints joints;
        for (size_t i = s.first; i < s.first + s.count; ++i) {
            if (!root.faces[i])
                return refused("a face that isn't there");
            auto face = std::make_shared<ng::FaceSurfaceN>(*root.faces[i]);
            const std::shared_ptr<ng::Surface> on = face->surface;
            const std::string_view record = r.surface_type_of_face(face->src_id);
            face->surface = on ? shape_solids::scaled(*on, record, scale) : nullptr;
            if (!face->surface)
                return refused("a face on a " + (record.empty() ? "surface of a complex record" : std::string(record)));
            if (!r.surface_is_placed(static_cast<long>(face->src_id)))
                return refused("a face on a surface without a whole placement");
            for (ng::FaceBoundN &b : face->bounds) {
                if (!b.loop)
                    return refused("a bound without a loop");
                b.loop = std::make_shared<ng::LoopN>(*b.loop); // the reader may use it again
                if (const std::string why = shape_solids::take_loop(r, *b.loop, *on, mm, scale); !why.empty())
                    return refused(why);
                for (const ng::OrientedEdgeN &e : b.loop->edges)
                    joints.faces[e.edge_id].push_back(shell.size());
            }
            if (face->bounds.empty())
                return refused("a face without an outline");
            if (shape_solids::touches_itself(*face, record == "PLANE", shape_solids::SHORTEST / mm * scale))
                return refused("a face whose outline touches itself");
            out.faces.push_back(static_cast<long>(face->src_id));
            shell.push_back(std::move(face));
        }
        if (shell.empty())
            return refused("a shell without faces");
        if (!joints.closed())
            return refused("a shell that isn't closed, or closed more than once at an edge");
        if (kernel::turned_plane(shell))
            return refused("a plane face whose loops run against its normal");
        if (!joints.one_piece(shell.size()))
            return refused("a shell in several pieces");
        for (const auto &[edge, by] : joints.faces)
            out.edges.push_back(edge);
        if (s.kind == ng::ShellN::Kind::Outer)
            piece.outer = std::move(shell);
        else
            piece.cavities.push_back(std::move(shell));
    }
    if (kernel::open_edges(out.solid))
        return refused("a shell with two faces on the same side of an edge");
    return out;
}

} // namespace adacpp::step
