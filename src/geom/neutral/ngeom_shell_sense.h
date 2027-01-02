// Which loops on the tori of a closed shell run the wrong way round, going by the faces beside them.
//
// In a closed shell two faces use an edge, once each way. A loop on a torus bounds two parts of it, and only its sense
// says which of them is the face: with the wrong one the face is nearly nothing instead of nearly all. So a loop that
// uses its edges the same way as the faces beside it may have to be turned, unless it is the neighbour that is wrong.
// What tells, for the loops of tori that hang together by common edges:
//   * the faces beside them that bound one part only, however their loops run: planes, cylinders and cones, and
//     spheres with several loops. Such a face shows which way each of its loops has to run.
//   * a torus with several loops, the same way, and one with a bound of its seams beside the loop.
//   * where a ball is all there is beside a torus: the sides their material is on (ShellSense::ball_tells).
// All that tell have to agree. Otherwise the loops stay as they are, and are counted as unclear. So are those that are
// right beside a face that is wrong: only loops on tori are turned.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include "amount_limits.h"
#include "ngeom_surfaces.h"
#include "ngeom_topology.h"

namespace adacpp::ngeom {

namespace shell_sense {

enum class SurfaceKind : uint8_t { Torus, OnePart, Sphere, Other }; // OnePart: plane, cylinder or cone

inline SurfaceKind kind_of(const FaceSurfaceN &f) {
    const Surface *s = f.surface.get();
    if (dynamic_cast<const TorusSurface *>(s))
        return SurfaceKind::Torus;
    if (dynamic_cast<const SphereSurface *>(s))
        return SurfaceKind::Sphere;
    if (dynamic_cast<const PlaneSurface *>(s) || dynamic_cast<const CylinderSurface *>(s) ||
        dynamic_cast<const ConeSurface *>(s))
        return SurfaceKind::OnePart;
    return SurfaceKind::Other;
}

// A closed line that bounds a face, in the sense of its bound, without the seams.
struct Contour {
    size_t bound = 0;
    std::vector<Vec3> points; // the first isn't repeated
    std::vector<std::array<double, 2>> uv;
    int turns_u = 0, turns_v = 0;
    double area = 0; // in (u, v), if it doesn't go round
};

// The contours of `f`. False if some line of it isn't closed.
inline bool contours_of(const FaceSurfaceN &f, std::vector<Contour> &out, std::vector<int> *edges = nullptr) {
    for (size_t b = 0; b < f.bounds.size(); ++b) {
        const FaceBoundN &bound = f.bounds[b];
        if (edges)
            edges->push_back(0);
        if (!bound.loop)
            continue;
        std::vector<std::vector<Vec3>> lines;
        if (bound.loop->is_poly) {
            lines.push_back(bound.loop->polygon);
            if (!lines[0].empty())
                lines[0].push_back(lines[0][0]);
        }
        const std::vector<OrientedEdgeN> &all = bound.loop->edges;
        std::vector<int> ids;
        ids.reserve(all.size());
        for (const OrientedEdgeN &e : all)
            ids.push_back(e.shell_edge());
        std::sort(ids.begin(), ids.end());
        lines.reserve(all.size());
        for (const OrientedEdgeN &e : all)
            if (const auto [from, to] = std::equal_range(ids.begin(), ids.end(), e.shell_edge());
                *from < 0 || to - from == 1) { // else a seam
                lines.push_back(e.discretize(0.0, 0.35));
                if (edges)
                    ++edges->back();
            }
        double size = 0;
        for (const auto &l : lines)
            for (const Vec3 &p : l)
                size = std::max(size, (p - lines[0][0]).norm());
        const auto meet = [&](const Vec3 &p, const Vec3 &q) { return (p - q).norm() <= 1e-5 * size; };
        std::vector<char> used(lines.size(), 0);
        for (size_t i = 0; i < lines.size(); ++i) {
            if (used[i] || lines[i].size() < 2)
                continue;
            used[i] = 1;
            std::vector<Vec3> chain = std::move(lines[i]);
            for (size_t n = 1, j = i; !(chain.size() > 2 && meet(chain.front(), chain.back()));) {
                j = (j + 1) % lines.size(); // the next one is the likeliest
                if (!used[j] && lines[j].size() > 1 && meet(chain.back(), lines[j].front())) {
                    used[j] = 1;
                    chain.insert(chain.end(), lines[j].begin() + 1, lines[j].end());
                    n = 0;
                }
                if (++n > lines.size())
                    return false;
            }
            chain.pop_back();
            if (chain.size() < 3)
                return false;
            if (!bound.orientation)
                std::reverse(chain.begin(), chain.end());
            out.push_back({b, std::move(chain), {}, 0, 0, 0});
        }
    }
    return true;
}

inline bool into_uv(const Surface &s, Contour &c) {
    constexpr double TURN = 2 * PI;
    const bool round_u = s.u_period().has_value(), round_v = s.v_period().has_value();
    const auto unwrap = [](double x, double to) { return x - TURN * std::round((x - to) / TURN); };
    const auto at = [&](const Vec3 &p, std::array<double, 2> &q) {
        if (!s.uv(p, Surface::NAN_HINT, Surface::NAN_HINT, q[0], q[1]))
            return false;
        if (!c.uv.empty()) {
            if (round_u)
                q[0] = unwrap(q[0], c.uv.back()[0]);
            if (round_v)
                q[1] = unwrap(q[1], c.uv.back()[1]);
        }
        return std::isfinite(q[0]) && std::isfinite(q[1]);
    };
    c.uv.reserve(c.points.size());
    std::array<double, 2> q{};
    for (const Vec3 &p : c.points) {
        if (!at(p, q))
            return false;
        c.uv.push_back(q);
    }
    if (!at(c.points[0], q))
        return false;
    c.turns_u = round_u ? (int) std::lround((q[0] - c.uv[0][0]) / TURN) : 0;
    c.turns_v = round_v ? (int) std::lround((q[1] - c.uv[0][1]) / TURN) : 0;
    for (size_t i = 1; i + 1 < c.uv.size(); ++i)
        c.area += ((c.uv[i][0] - c.uv[0][0]) * (c.uv[i + 1][1] - c.uv[0][1]) -
                   (c.uv[i + 1][0] - c.uv[0][0]) * (c.uv[i][1] - c.uv[0][1])) /
                  2;
    return true;
}

// Whether bound `b` of a torus is made of its seams only and goes round the whole surface: 1 if the face is to its
// left, as it has to be, -1 if it runs the other way, 0 if it is no such bound.
inline int round_by_seams(const FaceSurfaceN &f, size_t b) {
    const auto *torus = dynamic_cast<const TorusSurface *>(f.surface.get());
    const FaceBoundN &bound = f.bounds[b];
    if (!torus || torus->R <= torus->r || !bound.loop || bound.loop->is_poly || bound.loop->edges.size() < 4)
        return 0;
    const std::vector<OrientedEdgeN> &edges = bound.loop->edges;
    const double tol = 1e-6 * torus->R;
    const auto meet = [&](const Vec3 &p, const Vec3 &q) { return (p - q).norm() <= tol; };
    const auto twice = [&](const OrientedEdgeN &e) { // by its ends, as not every file has one record for both uses
        return std::any_of(edges.begin(), edges.end(), [&](const OrientedEdgeN &o) {
            return &o != &e && ((meet(o.e_start, e.e_start) && meet(o.e_end, e.e_end)) ||
                                (meet(o.e_start, e.e_end) && meet(o.e_end, e.e_start)));
        });
    };
    if (!std::all_of(edges.begin(), edges.end(), twice))
        return 0;
    Contour c;
    for (const OrientedEdgeN &e : edges) {
        const std::vector<Vec3> line = e.discretize(0.0, 0.35);
        if (line.size() < 2 || (!c.points.empty() && !meet(c.points.back(), line.front())))
            return 0;
        c.points.insert(c.points.end(), line.begin() + !c.points.empty(), line.end());
    }
    if (!meet(c.points.front(), c.points.back()))
        return 0;
    c.points.pop_back();
    if (!into_uv(*torus, c) || c.turns_u || c.turns_v || std::abs(c.area) < 2 * PI * PI)
        return 0; // the whole surface is 4 pi^2, and a way there and back 0
    return (c.area > 0) == (bound.orientation == f.same_sense) ? 1 : -1;
}

inline bool inside(const Contour &c, const std::array<double, 2> &p) {
    bool in = false;
    for (size_t i = 0, j = c.uv.size() - 1; i < c.uv.size(); j = i++) {
        const auto &a = c.uv[i], &b = c.uv[j];
        if ((a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0])
            in = !in;
    }
    return in;
}
// Whether `c`, which doesn't go round, has the point `p` of the surface in it.
inline bool holds(const Surface &s, const Contour &c, const std::array<double, 2> &p) {
    constexpr double TURN = 2 * PI;
    std::array<double, 2> lo = c.uv[0], hi = lo;
    for (const auto &q : c.uv)
        for (int k : {0, 1}) {
            lo[k] = std::min(lo[k], q[k]);
            hi[k] = std::max(hi[k], q[k]);
        }
    const auto first = [&](int k, bool round) { return round ? p[k] + TURN * std::ceil((lo[k] - p[k]) / TURN) : p[k]; };
    const auto times = [&](int k, bool round) {
        return round ? (int) std::floor((hi[k] - first(k, round)) / TURN) + 1 : 1;
    };
    const bool round_u = s.u_period().has_value(), round_v = s.v_period().has_value();
    for (int i = 0; i < times(0, round_u); ++i)
        for (int j = 0; j < times(1, round_v); ++j)
            if (inside(c, {first(0, round_u) + TURN * i, first(1, round_v) + TURN * j}))
                return true;
    return false;
}
// The lowest v at which `c`, which goes round, passes `u`.
inline double lowest_at(const Contour &c, double u) {
    constexpr double TURN = 2 * PI;
    double low = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < c.uv.size(); ++i) {
        const auto a = c.uv[i];
        auto b = c.uv[(i + 1) % c.uv.size()];
        if (i + 1 == c.uv.size())
            b[0] += TURN * c.turns_u;
        const double lo = std::min(a[0], b[0]), hi = std::max(a[0], b[0]), at = u + TURN * std::ceil((lo - u) / TURN);
        if (at <= hi)
            low = std::min(low, hi > lo ? a[1] + (b[1] - a[1]) * (at - a[0]) / (b[0] - a[0]) : std::min(a[1], b[1]));
    }
    return low;
}

// Whether the face has so many contours again, by a loop that is named again, that comparing them takes too long.
inline bool too_many_again(const FaceSurfaceN &f, const std::vector<Contour> &contours) {
    // In 64 bits also where size_t has 32: 32,768 contours of 4 points each give 2^32.
    uint64_t points = 0, again = 0;
    for (const Contour &c : contours)
        points += c.points.size();
    if (contours.size() * points <= limits::MAX_REPEATED_COMPARISONS)
        return false;
    std::unordered_set<int64_t> met;
    size_t bound = f.bounds.size();
    bool named_again = false;
    for (const Contour &c : contours) { // those of a bound come one after the other
        if (c.bound != bound) {
            bound = c.bound;
            const int64_t loop = f.bounds[bound].loop->src_id;
            named_again = loop && !met.insert(loop).second;
        }
        again += named_again;
    }
    return again * points > limits::MAX_REPEATED_COMPARISONS;
}

// For each contour: 1 if it has to run as it does, -1 if the other way, 0 if the face by itself doesn't tell. The face
// is to the left of its contours, seen against its normal, and all of them bound the same part.
inline std::vector<int> senses_of(const FaceSurfaceN &f, std::vector<Contour> &contours) {
    const Surface &s = *f.surface;
    std::vector<int> out(contours.size(), 0);
    const double side = f.same_sense ? 1 : -1;
    // `others_left(i, j)`: whether contour j is to the left of contour i
    const auto by_others = [&](size_t i, auto &&others_left) {
        int says = 0;
        for (size_t j = 0; j < contours.size(); ++j) {
            if (j == i)
                continue;
            const int one = others_left(i, j) ? 1 : -1;
            if (says && says != one)
                return 0;
            says = one;
        }
        return says;
    };
    if (const auto *ball = dynamic_cast<const SphereSurface *>(&s)) {
        // Seen from a point of j, flat on the other side of the ball: what is left of i has j in it if it is unbounded.
        const auto left = [&](size_t i, size_t j) {
            const Vec3 from = (contours[j].points[0] - ball->f.o).normalized();
            const Vec3 x = std::abs(from.x) < 0.7 ? Vec3{1, 0, 0}.cross(from).normalized()
                                                  : Vec3{0, 1, 0}.cross(from).normalized();
            const Vec3 y = x.cross(from); // x, y and -from are right-handed
            std::vector<std::array<double, 2>> flat;
            for (const Vec3 &p : contours[i].points) {
                const Vec3 d = (p - ball->f.o).normalized();
                const double k = 1 / std::max(1 - d.dot(from), 1e-12);
                flat.push_back({k * d.dot(x), k * d.dot(y)});
            }
            double area = 0;
            for (size_t k = 0; k < flat.size(); ++k) {
                const auto &a = flat[k], &b = flat[(k + 1) % flat.size()];
                area += a[0] * b[1] - b[0] * a[1];
            }
            return area * side < 0;
        };
        for (size_t i = 0; i < contours.size(); ++i)
            out[i] = by_others(i, left);
        return out;
    }
    const auto *torus = dynamic_cast<const TorusSurface *>(&s);
    const auto *cone = dynamic_cast<const ConeSurface *>(&s);
    if (torus && torus->R <= torus->r)
        return out; // it cuts itself
    double flip = side;
    for (Contour &c : contours)
        if (!into_uv(s, c))
            return out;
    if (cone) { // beyond the tip u runs the other way
        int nappe = 0;
        for (const Contour &c : contours)
            for (const auto &q : c.uv) {
                const double r = cone->radius_at(q[1]);
                const int on = std::abs(r) <= 1e-9 * cone->approx_size() ? 0 : r > 0 ? 1 : -1;
                if (!on || (nappe && nappe != on))
                    return out;
                nappe = on;
            }
        flip *= nappe;
    }
    bool around = false;
    for (size_t b = 0; torus && contours.size() == 1 && b < f.bounds.size(); ++b)
        around = around || round_by_seams(f, b);
    std::vector<size_t> round;
    for (size_t i = 0; i < contours.size(); ++i) {
        const Contour &c = contours[i];
        if (c.turns_u || c.turns_v) {
            round.push_back(i);
            continue;
        }
        if (c.area == 0)
            continue;
        const bool left_is_inside = c.area * flip > 0;
        if (contours.size() > 1)
            out[i] = by_others(i, [&](size_t, size_t j) { return holds(s, c, contours[j].uv[0]) == left_is_inside; });
        else if (!torus)
            out[i] = left_is_inside ? 1 : -1;
        else if (around) // the contour is a hole
            out[i] = left_is_inside ? -1 : 1;
    }
    if (torus || round.empty())
        return out;
    const auto once = [&](size_t i) { return std::abs(contours[i].turns_u) == 1; };
    const auto lower = [&](size_t i) { return contours[i].turns_u * flip > 0 ? 1 : -1; }; // the face is above it
    if (round.size() == 2 && once(round[0]) && once(round[1])) {
        const double u = contours[round[0]].uv[0][0];
        const bool first = lowest_at(contours[round[0]], u) < lowest_at(contours[round[1]], u);
        out[round[0]] = first ? lower(round[0]) : -lower(round[0]);
        out[round[1]] = first ? -lower(round[1]) : lower(round[1]);
    } else if (cone && round.size() == 1 && once(round[0])) { // up to the tip
        const double slope = std::tan(cone->semi_angle), v = contours[round[0]].uv[0][1];
        if (slope != 0)
            out[round[0]] = v < -cone->r0 / slope ? lower(round[0]) : -lower(round[0]);
    }
    return out;
}

// One use of an edge by a loop.
struct Use {
    int32_t edge;
    uint32_t shell;
    int64_t face;
    uint32_t bound;
    SurfaceKind kind;
    bool along;
};
// What a face says of one of its loops.
struct Says {
    uint32_t shell, bound;
    int64_t face;
    int8_t sense;    // as senses_of
    int8_t outwards; // its normal against the middle of the torus or ball, 1 or -1, and for a cavity the other way
    bool only;       // the one contour of the face
    bool ball;       // on a sphere
    int32_t edges;   // without seams
    Vec3 centre;
    // Across the loop into the face: the sum over its length, and that of its products with the places from `centre`.
    Vec3 across;
    double across_at, length;
};
struct LoopOf {
    uint32_t shell;
    int64_t face;
    uint32_t bound;
    bool operator<(const LoopOf &o) const {
        return std::tie(shell, face, bound) < std::tie(o.shell, o.face, o.bound);
    }
    bool operator==(const LoopOf &o) const {
        return shell == o.shell && face == o.face && bound == o.bound;
    }
};
using FaceOf = std::pair<uint32_t, int64_t>; // shell and face

inline int8_t outwards(ShellN::Kind kind, bool same_sense) {
    return kind == ShellN::Kind::Sheet ? 0 : (kind == ShellN::Kind::Outer) == same_sense ? 1 : -1;
}

} // namespace shell_sense

// What is known of the edges of closed shells, and what follows from it for their tori. Faces can be added in any order
// and in parts (a part by itself: only_open(), then merge()). Faces aren't kept.
class ShellSense {
public:
    using Use = shell_sense::Use;
    using Says = shell_sense::Says;
    using LoopOf = shell_sense::LoopOf;
    using FaceOf = shell_sense::FaceOf;
    using Kind = shell_sense::SurfaceKind;

    std::vector<Use> uses;
    std::vector<Says> says;

    void add(uint32_t shell, int64_t face, const FaceSurfaceN &f, const std::vector<int> *only = nullptr) {
        const Kind kind = shell_sense::kind_of(f);
        for (size_t b = 0; b < f.bounds.size(); ++b)
            if (f.bounds[b].loop)
                for (const OrientedEdgeN &e : f.bounds[b].loop->edges)
                    if (const int id = e.shell_edge();
                        id >= 0 && (!only || std::binary_search(only->begin(), only->end(), id)))
                        uses.push_back({id, shell, face, (uint32_t) b, kind, e.orientation == f.bounds[b].orientation});
    }
    void merge(const ShellSense &o) {
        uses.insert(uses.end(), o.uses.begin(), o.uses.end());
        says.insert(says.end(), o.says.begin(), o.says.end());
    }
    // Forget the edges that have all their faces here, no torus, and aren't between two faces on balls (ball_tells).
    void only_open() {
        std::vector<Use> kept;
        each_edge([&](const Use *from, const Use *to) {
            const auto is = [](Kind kind) { return [kind](const Use &u) { return u.kind == kind; }; };
            if (to - from == 1 || std::any_of(from, to, is(Kind::Torus)) || std::all_of(from, to, is(Kind::Sphere)))
                kept.insert(kept.end(), from, to);
        });
        uses = std::move(kept);
    }
    // The faces that have to be asked before solve().
    std::vector<FaceOf> wanted() {
        std::vector<FaceOf> out;
        each_pair([&](const Use &a, const Use &b) {
            const bool fits = a.along != b.along;
            for (const Use *u : {&a, &b})
                if (u->kind == Kind::OnePart || (!fits && u->kind != Kind::Other))
                    out.push_back({u->shell, u->face});
        });
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        if (!says.empty()) {
            std::vector<FaceOf> known;
            known.reserve(says.size());
            for (const Says &s : says)
                known.push_back({s.shell, s.face});
            std::sort(known.begin(), known.end());
            out.erase(
                std::remove_if(out.begin(), out.end(),
                               [&](const FaceOf &f) { return std::binary_search(known.begin(), known.end(), f); }),
                out.end());
        }
        return out;
    }
    void ask(uint32_t shell, ShellN::Kind kind, int64_t face, const FaceSurfaceN &f) {
        using namespace shell_sense;
        std::vector<Contour> contours;
        std::vector<int> edges;
        const bool closed = contours_of(f, contours, &edges) && !too_many_again(f, contours);
        edges.resize(f.bounds.size());
        const std::vector<int> sense = closed ? senses_of(f, contours) : std::vector<int>(contours.size(), 0);
        const auto *torus = dynamic_cast<const TorusSurface *>(f.surface.get());
        const auto *ball = dynamic_cast<const SphereSurface *>(f.surface.get());
        size_t c = 0; // the contours are in the order of their bounds
        for (size_t b = 0; b < f.bounds.size(); ++b) {
            Says s{shell,
                   (uint32_t) b,
                   face,
                   0,
                   outwards(kind, f.same_sense),
                   closed && contours.size() == 1,
                   ball != nullptr,
                   edges[b],
                   {},
                   {},
                   0,
                   0};
            bool torn = false;
            if (torus || ball)
                s.centre = torus ? torus->f.o : ball->f.o;
            for (; c < contours.size() && contours[c].bound == b; ++c) {
                torn = torn || (s.sense && sense[c] && s.sense != sense[c]);
                if (sense[c])
                    s.sense = (int8_t) sense[c];
                if (!torus || !s.only)
                    continue;
                const std::vector<Vec3> &p = contours[c].points;
                for (size_t i = 0; i < p.size(); ++i) {
                    const Vec3 along = p[(i + 1) % p.size()] - p[i], at = p[i] + along * 0.5;
                    double u = 0, v = 0;
                    f.surface->uv(at, 0, 0, u, v);
                    const Vec3 in = (f.surface->normal(u, v) * (f.same_sense ? 1.0 : -1.0)).cross(along);
                    s.across = s.across + in;
                    s.across_at += in.dot(at - s.centre);
                    s.length += along.norm();
                }
            }
            if (torn)
                s.sense = 0;
            says.push_back(s);
        }
    }

    struct Solved {
        std::vector<LoopOf> turned; // sorted
        std::vector<LoopOf> open;   // sorted: loops for which an edge has one face only, or those beside them
        TurnedLoops count;
    };
    Solved solve() {
        Solved out;
        std::vector<LoopOf> loops; // on tori
        for (const Use &u : uses)
            if (u.kind == Kind::Torus)
                loops.push_back({u.shell, u.face, u.bound});
        std::sort(loops.begin(), loops.end());
        loops.erase(std::unique(loops.begin(), loops.end()), loops.end());
        const auto loop_of = [&](const Use &u) {
            return (size_t) (std::lower_bound(loops.begin(), loops.end(), LoopOf{u.shell, u.face, u.bound}) -
                             loops.begin());
        };
        std::vector<std::pair<LoopOf, const Says *>> said;
        said.reserve(says.size());
        for (const Says &s : says)
            said.push_back({LoopOf{s.shell, s.face, s.bound}, &s});
        std::stable_sort(said.begin(), said.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
        const auto of = [&](const LoopOf &l) -> const Says * {
            const auto at = std::lower_bound(said.begin(), said.end(), l,
                                             [](const auto &a, const LoopOf &b) { return a.first < b; });
            return at == said.end() || !(at->first == l) ? nullptr : at->second;
        };
        struct Loop {
            std::vector<std::pair<size_t, int>> beside; // tori: 1 if the common edge fits, -1 if not
            bool yes = false, no = false;               // what tells: it is right; it is to be turned
            bool open = false, contrary = false;
            std::vector<std::pair<LoopOf, int>> others; // on other surfaces, for each edge, and whether it fits
        };
        std::vector<Loop> nodes(loops.size());
        const auto node = [&](const Use &u) -> Loop & { return nodes[loop_of(u)]; };
        const auto tell = [](Loop &l, int what) { (what > 0 ? l.yes : l.no) = true; };
        each_edge([&](const Use *from, const Use *to) {
            if (to - from == 1 && from->kind == Kind::Torus)
                node(*from).open = true;
        });
        each_pair([&](const Use &a, const Use &b) {
            const int fits = a.along != b.along ? 1 : -1;
            if (a.kind == Kind::Torus && b.kind == Kind::Torus) {
                const size_t i = loop_of(a), j = loop_of(b);
                nodes[i].beside.push_back({j, fits});
                nodes[j].beside.push_back({i, fits});
                nodes[i].contrary |= fits < 0;
                nodes[j].contrary |= fits < 0;
                return;
            }
            const Use &torus = a.kind == Kind::Torus ? a : b, &other = a.kind == Kind::Torus ? b : a;
            Loop &l = node(torus);
            l.contrary |= fits < 0;
            const LoopOf beside{other.shell, other.face, other.bound};
            const Says *s = other.kind == Kind::OnePart || fits < 0 ? of(beside) : nullptr;
            if (s && s->sense)
                tell(l, fits * s->sense);
            l.others.push_back({beside, fits});
        });
        Joins joins;
        if (std::any_of(nodes.begin(), nodes.end(), [](const Loop &l) { return l.contrary; }))
            each_edge([&](const Use *a, const Use *to) {
                const LoopOf one{a->shell, a->face, a->bound}, other{to[-1].shell, to[-1].face, to[-1].bound};
                if (to - a == 2 && a[0].kind == Kind::Sphere && a[1].kind == Kind::Sphere && !(one == other) &&
                    a[0].along != a[1].along && of(one) && of(other)) {
                    joins[one].push_back(other);
                    joins[other].push_back(one);
                }
            });
        for (size_t i = 0; i < nodes.size(); ++i)
            if (const Says *s = nodes[i].contrary ? of(loops[i]) : nullptr; s && s->sense)
                tell(nodes[i], s->sense);

        std::vector<int> sign(nodes.size(), 0); // against the first loop of the group
        for (size_t first = 0; first < nodes.size(); ++first) {
            if (sign[first])
                continue;
            std::vector<size_t> group{first};
            sign[first] = 1;
            bool torn = false, open = false;
            for (size_t k = 0; k < group.size(); ++k)
                for (const auto &[j, fits] : nodes[group[k]].beside) {
                    if (!sign[j]) {
                        sign[j] = sign[group[k]] * fits;
                        group.push_back(j);
                    }
                    torn = torn || sign[j] != sign[group[k]] * fits;
                }
            bool yes = false, no = false; // the first loop is right; is to be turned
            const auto gather = [&](size_t i, bool is_right, bool is_turned) {
                yes = yes || (sign[i] > 0 ? is_right : is_turned);
                no = no || (sign[i] > 0 ? is_turned : is_right);
            };
            for (const size_t i : group) {
                gather(i, nodes[i].yes, nodes[i].no);
                open = open || nodes[i].open;
            }
            if (!yes && !no)
                for (const size_t i : group)
                    if (const int s = nodes[i].contrary ? ball_tells(of(loops[i]), nodes[i].others, joins, of) : 0)
                        gather(i, s > 0, s < 0);
            torn = torn || (yes && no);
            for (const size_t i : group) {
                const int is = torn || !(yes || no) ? 0 : yes ? sign[i] : -sign[i];
                if (is < 0) {
                    out.turned.push_back(loops[i]);
                    ++out.count.turned;
                }
                const bool still = // if it is the other one that is wrong
                    std::any_of(nodes[i].others.begin(), nodes[i].others.end(),
                                [&](const auto &d) { return d.second * (is < 0 ? -1 : 1) < 0; });
                out.count.unclear += is ? still : nodes[i].contrary || nodes[i].yes || nodes[i].no;
                if (open)
                    out.open.push_back(loops[i]);
            }
        }
        std::sort(out.turned.begin(), out.turned.end());
        std::sort(out.open.begin(), out.open.end());
        return out;
    }

private:
    using Joins = std::map<LoopOf, std::vector<LoopOf>>; // of faces on balls: the loop beyond each edge, if they fit

    // For a torus with one contour, all of it shared with a ball, and nothing else beside either: with the material
    // inside of one and outside of the other, the solid is the first without the second. So a torus that is cut by a
    // ball lies outside of it, and one that cuts a ball inside. The other parts of the two bound something as well, but
    // inside out. With the material on the same side of both nothing tells. The ball can be in several faces, as where
    // the contour goes across its seam, if each is beside the torus.
    template <class Of>
    static int ball_tells(const Says *torus, const std::vector<std::pair<LoopOf, int>> &beside, const Joins &joins,
                          const Of &of) {
        if (!torus || beside.empty() || !torus->only || !torus->outwards || torus->edges != (int) beside.size())
            return 0;
        const Says *ball = of(beside[0].first);
        std::vector<LoopOf> faces;
        for (const auto &[loop, fits] : beside) {
            if (fits > 0)
                return 0;
            faces.push_back(loop);
        }
        std::sort(faces.begin(), faces.end());
        faces.erase(std::unique(faces.begin(), faces.end()), faces.end());
        int edges = 0;
        for (const LoopOf &loop : faces) {
            const Says *s = of(loop);
            if (!s || !ball || !s->ball || !s->only || s->outwards != -torus->outwards ||
                (s->centre - ball->centre).norm() > 1e-6 * torus->length)
                return 0;
            edges += s->edges;
            if (const auto at = joins.find(loop); at != joins.end())
                for (const LoopOf &other : at->second)
                    edges -= std::binary_search(faces.begin(), faces.end(), other);
        }
        if (edges != torus->edges) // something else is beside the ball
            return 0;
        const Vec3 apart = ball->centre - torus->centre;
        const double away = torus->across_at - torus->across.dot(apart); // from the middle of the ball
        if (!(std::abs(away) > 1e-3 * torus->length * (torus->length / (2 * PI))))
            return 0;
        return (away > 0) == (torus->outwards > 0) ? 1 : -1;
    }
    void sort() {
        const auto less = [](const Use &a, const Use &b) {
            return std::tie(a.shell, a.edge, a.face, a.bound, a.along) <
                   std::tie(b.shell, b.edge, b.face, b.bound, b.along);
        };
        if (!std::is_sorted(uses.begin(), uses.end(), less))
            std::sort(uses.begin(), uses.end(), less);
    }
    template <class F> void each_edge(F &&f) {
        sort();
        for (const Use *at = uses.data(), *end = at + uses.size(); at != end;) {
            const Use *to = at + 1;
            while (to != end && to->shell == at->shell && to->edge == at->edge)
                ++to;
            f(at, to);
            at = to;
        }
    }
    // The edges between two loops of which one is on a torus.
    template <class F> void each_pair(F &&f) {
        each_edge([&](const Use *a, const Use *to) {
            if (to - a == 2 && (a[0].kind == Kind::Torus || a[1].kind == Kind::Torus) &&
                !(a[0].face == a[1].face && a[0].bound == a[1].bound))
                f(a[0], a[1]);
        });
    }
};

// Turn the loop of bound `b`. Others may share the face, so it is a copy that changes.
inline void turn_loop(std::shared_ptr<FaceSurfaceN> &f, size_t b) {
    f = std::make_shared<FaceSurfaceN>(*f);
    f->bounds[b].orientation = !f->bounds[b].orientation;
}

// A torus with a hole that touches no seam can have a bound made of its seams only, beside those of its holes. It goes
// round the whole surface, so that the face alone says which way it has to run. Turn it if it runs the other way.
// Returns how many were turned. A whole torus, with no other bound, is meshed right either way and stays as it is.
inline long turn_seam_bounds(std::shared_ptr<FaceSurfaceN> &f) {
    long turned = 0;
    if (f->bounds.size() > 1 && shell_sense::kind_of(*f) == shell_sense::SurfaceKind::Torus)
        for (size_t b = 0; b < f->bounds.size(); ++b)
            if (shell_sense::round_by_seams(*f, b) < 0) {
                turn_loop(f, b);
                ++turned;
            }
    return turned;
}

// Turn what has to be turned in the closed shell that `faces` has from `first` on. A shell without a torus costs a look
// at each face, and one with a torus time that is linear in its edges.
inline TurnedLoops turn_loops_by_neighbours(std::vector<std::shared_ptr<FaceSurfaceN>> &faces, size_t first,
                                            ShellN::Kind kind) {
    using Kind = shell_sense::SurfaceKind;
    std::vector<size_t> tori;
    for (size_t i = first; i < faces.size(); ++i)
        if (faces[i] && dynamic_cast<const TorusSurface *>(faces[i]->surface.get()))
            tori.push_back(i);
    if (tori.empty())
        return {};
    ShellSense sense;
    for (const size_t i : tori)
        sense.add(0, (int64_t) i, *faces[i]);
    std::vector<int> edges;
    edges.reserve(sense.uses.size());
    for (const auto &u : sense.uses)
        edges.push_back(u.edge);
    std::sort(edges.begin(), edges.end());
    for (size_t i = first; i < faces.size(); ++i)
        if (const Kind kind = faces[i] ? shell_sense::kind_of(*faces[i]) : Kind::Torus; kind != Kind::Torus)
            sense.add(0, (int64_t) i, *faces[i], kind == Kind::Sphere ? nullptr : &edges);
    for (const auto &[shell, i] : sense.wanted())
        sense.ask(shell, kind, i, *faces[(size_t) i]);
    const ShellSense::Solved solved = sense.solve();
    for (const auto &l : solved.turned)
        turn_loop(faces[(size_t) l.face], l.bound);
    return solved.count;
}

} // namespace adacpp::ngeom
