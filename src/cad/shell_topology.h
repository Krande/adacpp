// The faces of a B-rep solid as a topology: which vertices and edges they share, which of them hang together
// as a shell, and which shells are closed. Plain geometry and indices, no file syntax.
//
// Two uses of an edge are one edge
//   * if they carry the same edge_id, or else
//   * if they have the same ends and the same curve. The ends alone don't tell: two half circles, or an arc and
//     its chord, run between the same two vertices.
// An id that is used only once says nothing about sharing (a file may write an edge for each face), so such an
// edge is compared like one without an id. Edges that two uses share by their id are left alone: two shells
// that touch along an edge each keep their own.
//
// The tolerance is 1e-7 of the solid's size, whatever unit it is in, or the precision of its coordinates where it
// is far from the origin. A point takes the nearest vertex within it. The ends of the edges that are shorter than the
// tolerance get their vertices first, two for each edge, so such an edge stays an edge whichever face comes first.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../geom/neutral/ngeom_curves.h"
#include "../geom/neutral/ngeom_topology.h"
#include "vertex_key.h"

namespace adacpp::brep_emit {

struct Box {
    ngeom::Vec3 lo{std::numeric_limits<double>::max(), std::numeric_limits<double>::max(),
                   std::numeric_limits<double>::max()};
    ngeom::Vec3 hi{std::numeric_limits<double>::lowest(), std::numeric_limits<double>::lowest(),
                   std::numeric_limits<double>::lowest()};

    void add(const ngeom::Vec3 &p) {
        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
    }
    bool empty() const {
        return lo.x > hi.x;
    }
    double diagonal() const {
        return empty() ? 0.0 : (hi - lo).norm();
    }
    bool meets(const Box &b) const {
        return lo.x <= b.hi.x && lo.y <= b.hi.y && lo.z <= b.hi.z && hi.x >= b.lo.x && hi.y >= b.lo.y && hi.z >= b.lo.z;
    }
    bool contains(const Box &b) const {
        return lo.x <= b.lo.x && lo.y <= b.lo.y && lo.z <= b.lo.z && hi.x >= b.hi.x && hi.y >= b.hi.y && hi.z >= b.hi.z;
    }
};

class ShellTopology {
public:
    using Vec3 = ngeom::Vec3;
    using Faces = std::vector<std::shared_ptr<ngeom::FaceSurfaceN>>;

    struct Edge {
        const ngeom::OrientedEdgeN *source = nullptr; // its curve and sense; null: a straight side of a polygon
        int v0 = 0, v1 = 0;
    };
    struct Use {
        int edge;
        bool forward; // from v0 to v1
    };
    struct Shell {
        enum class State { Closed, Turned, Open, Overused }; // from the best to the worst
        std::vector<int> faces;
        std::vector<char> turned; // of each face: against the first one, going by the edges that they share
        // Turned: every edge has two faces, but some of them run along it in the same direction, so some faces
        // look the other way than the rest. Overused: an edge has more than two faces, or no way of turning the
        // faces makes them agree.
        State state = State::Closed;
        bool ends = false; // some edge has one face only: there is a boundary, whatever else is wrong

        bool closes() const {
            return state == State::Closed || state == State::Turned;
        }
    };

    explicit ShellTopology(const Faces &faces) : faces_(faces) {
        measure();
        find_edges();
    }

    const std::vector<Vec3> &vertices() const {
        return vertices_;
    }
    const std::vector<Edge> &edges() const {
        return edges_;
    }
    // Points along an edge, from v0 to v1 if `forward`.
    std::vector<Vec3> points(int edge, bool forward) const {
        const Edge &e = edges_[edge];
        std::vector<Vec3> p =
            e.source ? along(*e.source).discretize(0.0, 0.35) : std::vector<Vec3>{vertices_[e.v0], vertices_[e.v1]};
        if (!forward)
            std::reverse(p.begin(), p.end());
        return p;
    }
    // The edges of loop `b` of face `f` in order; none if the loop bounds nothing.
    std::pair<const Use *, const Use *> loop(size_t f, size_t b) const {
        const size_t l = face_loops_[f] + b;
        return {uses_.data() + loop_uses_[l], uses_.data() + loop_uses_[l + 1]};
    }

    // The faces that hang together through shared edges, in the order of their first faces. `written`: the faces
    // to count, as one that can't be written leaves a hole.
    std::vector<Shell> shells(const std::vector<char> &written) const {
        std::vector<int> root(faces_.size());
        std::iota(root.begin(), root.end(), 0);
        std::vector<char> turned(faces_.size(), 0); // against the face that `root` names
        auto find = [&](int f) {
            while (root[f] != f) {
                turned[f] ^= turned[root[f]];
                f = root[f] = root[root[f]];
            }
            return f;
        };
        auto turned_against_root = [&](int f) {
            char t = 0;
            for (; root[f] != f; f = root[f])
                t ^= turned[f];
            return t;
        };
        struct Count {
            int face = -1, along = 0, against = 0;
            bool first_along = false, twisted = false;
        };
        std::vector<Count> count(edges_.size());
        for_uses(written, [&](int f, const Use &u, bool backwards) {
            Count &c = count[u.edge];
            const bool along = u.forward != backwards;
            if (c.face < 0) {
                c.face = f;
                c.first_along = along;
            } else {
                const int a = find(c.face), b = find(f);
                const char relative = turned_against_root(c.face) ^ turned_against_root(f) ^ (along == c.first_along);
                if (a != b) {
                    root[std::max(a, b)] = std::min(a, b);
                    turned[std::max(a, b)] = relative;
                } else {
                    c.twisted |= relative != 0;
                }
            }
            ++(along ? c.along : c.against);
        });
        std::vector<Shell> out;
        std::vector<int> shell_of(faces_.size(), -1);
        for (size_t f = 0; f < faces_.size(); ++f) {
            if (!written[f])
                continue;
            int &s = shell_of[find(static_cast<int>(f))];
            if (s < 0) {
                s = static_cast<int>(out.size());
                out.emplace_back();
            }
            out[s].faces.push_back(static_cast<int>(f));
            out[s].turned.push_back(turned_against_root(static_cast<int>(f)));
        }
        for (const Count &c : count) {
            if (c.face < 0 || (c.along == 1 && c.against == 1 && !c.twisted))
                continue;
            Shell &s = out[shell_of[find(c.face)]];
            const int n = c.along + c.against;
            const auto state = n > 2 || c.twisted ? Shell::State::Overused
                               : n < 2            ? Shell::State::Open
                                                  : Shell::State::Turned;
            if (s.closes() || state == Shell::State::Overused)
                s.state = state;
            s.ends |= n < 2;
        }
        return out;
    }

private:
    const Faces &faces_;
    double tol_ = 0, cell_ = 0;
    std::vector<Vec3> vertices_;
    std::vector<int> next_in_cell_;
    std::unordered_map<VertexKey, int, VertexKeyHash> cells_; // -> a vertex, the others by next_in_cell_
    std::vector<Edge> edges_;
    std::vector<int> next_between_;                    // the next edge between the same two vertices
    std::unordered_map<uint64_t, int> between_;        // two vertices -> an edge
    std::unordered_map<int, std::vector<Vec3>> paths_; // of the curved edges that were compared
    std::vector<Use> uses_;
    std::vector<size_t> loop_uses_{0}, face_loops_{0}; // where each loop's uses begin, and each face's loops

    template <class Fn> void for_uses(const std::vector<char> &written, Fn fn) const {
        for (size_t f = 0; f < faces_.size(); ++f)
            for (size_t b = 0; written[f] && b < faces_[f]->bounds.size(); ++b)
                for (auto [u, end] = loop(f, b); u != end; ++u)
                    fn(static_cast<int>(f), *u, !faces_[f]->bounds[b].orientation);
    }

    void measure() {
        Box box;
        for (const auto &f : faces_)
            for (size_t b = 0; f && b < f->bounds.size(); ++b)
                if (const ngeom::LoopN *l = f->bounds[b].loop.get()) {
                    for (const Vec3 &p : l->polygon)
                        box.add(p);
                    for (const ngeom::OrientedEdgeN &e : l->edges) {
                        box.add(e.e_start);
                        box.add(e.e_end);
                        if ((e.e_end - e.e_start).norm() > 1e-9 * (1.0 + e.e_start.norm()))
                            continue;
                        // closed: its one vertex shows nothing of its size
                        if (const auto *c = dynamic_cast<const ngeom::CircleCurve *>(e.geometry.get())) {
                            box.add(c->f.o - Vec3{c->r, c->r, c->r});
                            box.add(c->f.o + Vec3{c->r, c->r, c->r});
                        }
                    }
                }
        if (box.empty())
            return;
        const double reach = std::max({std::abs(box.lo.x), std::abs(box.lo.y), std::abs(box.lo.z), std::abs(box.hi.x),
                                       std::abs(box.hi.y), std::abs(box.hi.z)});
        tol_ = std::max(1e-7 * box.diagonal(), 1e-12 * reach);
        cell_ = 64.0 * tol_; // so that a point's surroundings are nearly always in one cell
    }

    // The nearest vertex within `reach`, at most the tolerance, or a new one.
    int vertex(const Vec3 &p, double reach) {
        if (!(tol_ > 0.0)) { // every point is the same one
            if (vertices_.empty())
                vertices_.push_back(p);
            return 0;
        }
        const Vec3 d{tol_, tol_, tol_};
        const VertexKey at(p, cell_), lo(p - d, cell_), hi(p + d, cell_);
        int best = -1;
        double best_distance = reach;
        auto look = [&](const VertexKey &k) {
            const auto it = cells_.find(k);
            for (int v = it == cells_.end() ? -1 : it->second; v >= 0; v = next_in_cell_[v]) {
                const double dist = (vertices_[v] - p).norm();
                if (dist <= best_distance) {
                    best = v;
                    best_distance = dist;
                }
            }
        };
        if (lo == hi) {
            look(at);
        } else {
            VertexKey k = lo;
            for (k.x = lo.x; k.x <= hi.x; ++k.x)
                for (k.y = lo.y; k.y <= hi.y; ++k.y)
                    for (k.z = lo.z; k.z <= hi.z; ++k.z)
                        look(k);
        }
        if (best >= 0)
            return best;
        const int v = static_cast<int>(vertices_.size());
        vertices_.push_back(p);
        const auto [it, fresh] = cells_.try_emplace(at, v);
        next_in_cell_.push_back(fresh ? -1 : it->second);
        it->second = v;
        return v;
    }

    // Give the ends of the edges shorter than the tolerance their vertices. A hundredth of it is no length.
    void short_edges() {
        struct Short {
            Vec3 p, q;
            int ways; // 1: from p to q, 2: from q to p, 3: either. One way only for the closing side of a polygon
            uint64_t vertices;
        };
        std::vector<Short> edges;
        auto add = [&](const Vec3 &p, const Vec3 &q, int ways) {
            const Vec3 d = q - p;
            const double square = d.dot(d);
            if (square <= tol_ * tol_ && square > 1e-4 * tol_ * tol_)
                edges.push_back({p, q, ways, 0});
        };
        for (const auto &f : faces_)
            for (size_t b = 0; f && b < f->bounds.size(); ++b)
                if (const ngeom::LoopN *l = f->bounds[b].loop.get()) {
                    for (size_t i = 0; l->is_poly && i < l->polygon.size(); ++i)
                        add(l->polygon[i], l->polygon[(i + 1) % l->polygon.size()],
                            i + 1 < l->polygon.size()  ? 3
                            : f->bounds[b].orientation ? 1
                                                       : 2);
                    for (size_t i = 0; !l->is_poly && i < l->edges.size(); ++i)
                        add(l->edges[i].e_start, l->edges[i].e_end, 3);
                }
        // An end is another edge's end if it is nearer to it than to the middle of its own edge.
        auto find_ends = [&] {
            for (Short &e : edges) {
                const double reach = 0.49 * (e.q - e.p).norm();
                const int v0 = vertex(e.p, reach), v1 = vertex(e.q, reach);
                e.vertices = pair_key(v0, v1);
                if (v0 > v1 && e.ways != 3) // counted from the lower one
                    e.ways = 3 - e.ways;
            }
        };
        find_ends();
        std::unordered_map<uint64_t, int> ways;
        for (const Short &e : edges)
            ways[e.vertices] |= e.ways;
        // Two faces run along an edge in opposite directions. Closing sides that all run the same way are none: they
        // come from a first point that is given again at the end, with a rounding error.
        const auto kept =
            std::remove_if(edges.begin(), edges.end(), [&](const Short &e) { return ways[e.vertices] != 3; });
        if (kept == edges.end())
            return;
        edges.erase(kept, edges.end());
        vertices_.clear();
        next_in_cell_.clear();
        cells_.clear();
        find_ends();
    }

    static uint64_t pair_key(int v0, int v1) {
        return (static_cast<uint64_t>(std::min(v0, v1)) << 32) | static_cast<uint32_t>(std::max(v0, v1));
    }

    int add_edge(const ngeom::OrientedEdgeN *source, int v0, int v1) {
        edges_.push_back({source, v0, v1});
        next_between_.push_back(-1);
        return static_cast<int>(edges_.size()) - 1;
    }

    static bool straight(const ngeom::OrientedEdgeN *e) {
        return !e || !e->geometry || dynamic_cast<const ngeom::LineCurve *>(e->geometry.get());
    }
    static ngeom::OrientedEdgeN along(ngeom::OrientedEdgeN e) { // from e_start to e_end
        e.orientation = true;
        e.start = e.e_start;
        e.end = e.e_end;
        return e;
    }
    // Points along the edge from e_start to e_end, a function of its shape alone: the same ones, the other way
    // round, for an edge given in the opposite direction. Just the ends if it is straight.
    std::vector<Vec3> path_of(const ngeom::OrientedEdgeN *source) const {
        if (straight(source))
            return {};
        const ngeom::OrientedEdgeN e = along(*source);
        std::vector<Vec3> p = e.discretize(0.0, 0.35);
        const Vec3 chord = e.e_end - e.e_start;
        if (chord.norm() <= tol_)
            return p;
        if ((p.front() - e.e_start).norm() > (p.back() - e.e_start).norm())
            std::reverse(p.begin(), p.end());
        const Vec3 u = chord.normalized();
        const bool flat = std::all_of(p.begin(), p.end(), [&](const Vec3 &q) {
            const Vec3 d = q - e.e_start;
            return (d - u * u.dot(d)).norm() <= tol_;
        });
        return flat ? std::vector<Vec3>{} : p;
    }
    const std::vector<Vec3> &path(int edge) {
        const auto [it, fresh] = paths_.try_emplace(edge);
        if (fresh)
            it->second = path_of(edges_[edge].source);
        return it->second;
    }
    bool same_points(const std::vector<Vec3> &a, const std::vector<Vec3> &b, bool reversed) const {
        if (a.size() != b.size())
            return false;
        for (size_t i = 1; i + 1 < a.size(); ++i) // the ends are the vertices
            if ((a[i] - b[reversed ? b.size() - 1 - i : i]).norm() > 4.0 * tol_)
                return false;
        return true;
    }

    // The use of an edge from v0 to v1 (or on the closed curve through v0) that no id says is shared.
    Use match(const ngeom::OrientedEdgeN *source, int v0, int v1) {
        const auto [first, fresh] = between_.try_emplace(pair_key(v0, v1), -1);
        if (!fresh) {
            const bool line = straight(source);
            const std::vector<Vec3> own = path_of(source);
            for (int e = first->second; e >= 0; e = next_between_[e]) {
                const bool along = edges_[e].v0 == v0;
                if (line && straight(edges_[e].source))
                    return {e, along};
                const std::vector<Vec3> &other = path(e);
                if (same_points(other, own, !along))
                    return {e, along};
                if (v0 == v1 && same_points(other, own, true))
                    return {e, false};
            }
        }
        const int e = add_edge(source, v0, v1);
        next_between_[e] = first->second;
        first->second = e;
        return {e, true};
    }

    void find_edges() {
        struct Shared {
            int uses = 0, edge = -1;
        };
        std::unordered_map<int, Shared> by_id;
        size_t n = 0;
        for (const auto &f : faces_)
            for (size_t b = 0; f && b < f->bounds.size(); ++b)
                if (const ngeom::LoopN *l = f->bounds[b].loop.get())
                    n += l->is_poly ? l->polygon.size() : l->edges.size();
        cells_.reserve(n / 3); // a corner of three faces is the usual one
        by_id.reserve(n / 2);
        short_edges();
        for (const auto &f : faces_)
            for (size_t b = 0; f && b < f->bounds.size(); ++b)
                if (const ngeom::LoopN *l = f->bounds[b].loop.get()) {
                    for (const ngeom::OrientedEdgeN &e : l->edges)
                        if (e.edge_id >= 0)
                            ++by_id[e.edge_id].uses;
                }
        uses_.reserve(n);
        edges_.reserve(n / 2 + 1);
        next_between_.reserve(n / 2 + 1);
        face_loops_.reserve(faces_.size() + 1);
        for (const auto &f : faces_) {
            for (size_t b = 0; f && b < f->bounds.size(); ++b) {
                if (const ngeom::LoopN *l = f->bounds[b].loop.get()) {
                    if (l->is_poly)
                        polygon(l->polygon);
                    else
                        for (const ngeom::OrientedEdgeN &e : l->edges)
                            edge(e, e.edge_id >= 0 ? &by_id[e.edge_id] : nullptr);
                }
                loop_uses_.push_back(uses_.size());
            }
            face_loops_.push_back(loop_uses_.size() - 1);
        }
    }

    template <class Shared> void edge(const ngeom::OrientedEdgeN &e, Shared *shared) {
        if (shared && shared->edge >= 0) {
            uses_.push_back({shared->edge, e.orientation});
            return;
        }
        const int v0 = vertex(e.e_start, tol_), v1 = vertex(e.e_end, tol_);
        if (v0 == v1 && straight(&e)) // no length: it bounds nothing
            return;
        if (shared && shared->uses > 1) {
            shared->edge = add_edge(&e, v0, v1);
            uses_.push_back({shared->edge, e.orientation});
            return;
        }
        const Use u = match(&e, v0, v1);
        uses_.push_back({u.edge, u.forward == e.orientation});
    }

    void polygon(const std::vector<Vec3> &points) {
        std::vector<int> ring;
        ring.reserve(points.size());
        for (const Vec3 &p : points) {
            const int v = vertex(p, tol_);
            if (ring.empty() || v != ring.back())
                ring.push_back(v);
        }
        while (ring.size() > 1 && ring.front() == ring.back())
            ring.pop_back();
        for (size_t i = 0; ring.size() > 2 && i < ring.size(); ++i)
            uses_.push_back(match(nullptr, ring[i], ring[(i + 1) % ring.size()]));
    }
};

} // namespace adacpp::brep_emit
