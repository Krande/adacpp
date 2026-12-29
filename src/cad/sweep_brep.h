// A swept solid (ngeom::SweepN: a profile and one frame per station) as a closed B-rep whose faces share
// their edges and vertices. Plain geometry and indices, no file syntax: step_emit.h writes it.
//
// The path is cut where it is not smooth (a corner, a jump in station spacing or in the section's
// orientation), and each piece takes the first form that its stations fit:
//   * straight: one flat quad per profile edge;
//   * arc: every station on one circle, the section rigid and square to the circle's plane. The profile's
//     edges sweep planes, cylinders and cones, bounded by circles: exact, and independent of the number of
//     stations;
//   * spline: a cubic through each profile corner's stations, with ruled faces between neighbouring cubics
//     (or planes, where the two are coplanar);
//   * otherwise chord by chord, the ruled loft between neighbouring stations (`by_chords`).
//
// A producer usually has the path's points but estimates its tangents from them, so a station's section can
// lean along the path: by half a step at the ends, where the estimate is one-sided. The arc form keeps the
// end sections in the plane they were given in, and trims the surfaces there.
//
// A profile's side may be a curve (profile_outline.h) where the path is one straight step and the section keeps its
// place in it: an extrusion. An arc square to the path sweeps a cylinder, any other curve a surface of linear
// extrusion, all of them exact. Along other paths the sides have to be straight.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "../geom/neutral/ngeom_bspline.h"
#include "../geom/neutral/ngeom_math.h"
#include "../geom/neutral/ngeom_topology.h"
#include "profile_outline.h"

namespace adacpp::brep_emit {

struct SweepBrep {
    using Vec3 = ngeom::Vec3;
    using Frame = ngeom::Frame;

    enum class EdgeKind { Line, Circle, Spline, Ellipse, Curve };
    enum class FaceKind { Plane, Cylinder, Cone, Ruled, Extruded };

    struct Edge {
        EdgeKind kind = EdgeKind::Line;
        int v0 = 0, v1 = 0;
        Frame f;        // Circle, Ellipse: centre, z = axis; the edge runs counter-clockwise from v0 to v1
        double r = 0;   // Circle; Ellipse: the semi-axis along f.x, the longer one
        double r2 = 0;  // Ellipse: the other one
        int row = -1;   // Spline
        int curve = -1; // Curve: a stretch of curves[curve], in its direction
    };
    // The curve one profile corner follows over one piece: control points, the ends being v0 and v1.
    struct Row {
        int v0 = 0, v1 = 0;
        int basis = 0;
        std::vector<Vec3> ctrl;
    };
    struct Basis {
        int degree = 1;
        std::vector<double> knots; // flat
    };
    struct Face {
        FaceKind kind = FaceKind::Plane;
        Frame f;
        double r = 0, semi_angle = 0;
        int row_a = -1, row_b = -1;                           // Ruled: from row_a to row_b, along the path
        int swept = -1;                                       // Extruded: the edge whose curve is moved ...
        Vec3 along;                                           // ... along this
        bool same_sense = true;                               // the surface normal points out of the solid
        std::vector<std::vector<std::pair<int, bool>>> loops; // (edge, along it); loops[0] is the outer one
    };

    std::vector<Vec3> vertices;
    std::vector<Edge> edges;
    std::vector<Row> rows;
    std::vector<Basis> bases;
    std::vector<ngeom::BSplineCurve> curves;
    std::vector<Face> faces;
    bool by_chords = false;       // some of the path has no smooth form: the loft between its stations
    const char *reason = nullptr; // why there is no solid (faces is empty)
};

// The faces that hang together through their edges, in the order of their first faces.
inline std::vector<std::vector<int>> connected_faces(const SweepBrep &s) {
    std::vector<int> root(s.faces.size()), first(s.edges.size(), -1), shell(s.faces.size(), -1);
    auto find = [&](int f) {
        while (root[f] != f)
            f = root[f] = root[root[f]];
        return f;
    };
    for (int f = 0; f < static_cast<int>(s.faces.size()); ++f) {
        root[f] = f;
        for (const auto &loop : s.faces[f].loops)
            for (const auto &[edge, forward] : loop) {
                if (first[edge] < 0)
                    first[edge] = f;
                const int a = find(first[edge]), b = find(f);
                root[std::max(a, b)] = std::min(a, b);
            }
    }
    std::vector<std::vector<int>> out;
    for (int f = 0; f < static_cast<int>(s.faces.size()); ++f) {
        const int r = find(f);
        if (r == f) {
            shell[f] = static_cast<int>(out.size());
            out.emplace_back();
        }
        out[shell[r]].push_back(f);
    }
    return out;
}

namespace sweep_detail {

using ngeom::Frame;
using ngeom::Vec3;

constexpr double SMOOTH_TURN = 15.0 * ngeom::PI / 180.0; // more between two stations is a corner
constexpr double SMOOTH_SPACING = 2.0;                   // neighbouring steps differing more are two pieces
constexpr double MAX_ARC_RADIUS = 1e4;                   // in path lengths; flatter than this is not an arc

inline double angle(const Vec3 &u, const Vec3 &v) {
    return std::atan2(u.cross(v).norm(), u.dot(v));
}
inline bool finite(const Vec3 &p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
}
inline double line_distance(const Vec3 &p, const Vec3 &a, const Vec3 &b) {
    const Vec3 u = (b - a).normalized();
    const Vec3 d = p - a;
    return (d - u * u.dot(d)).norm();
}
inline Vec3 newell(const std::vector<Vec3> &p) {
    Vec3 n;
    for (size_t i = 0; i < p.size(); ++i)
        n = n + (p[i] - p[0]).cross(p[(i + 1) % p.size()] - p[0]);
    return n;
}

// The control points of the cubic splines through several rows of points at the parameters `t` (four or
// more, increasing), with the not-a-knot end condition: as many control points as points, and no end slope
// to guess. The collocation matrix is banded and totally positive, so it needs no pivoting.
class CubicInterpolation {
public:
    explicit CubicInterpolation(std::vector<double> t) : t_(std::move(t)), n_(static_cast<int>(t_.size())) {
        U_.assign(4, t_.front());
        U_.insert(U_.end(), t_.begin() + 2, t_.end() - 2);
        U_.insert(U_.end(), 4, t_.back());
        lu_.assign(static_cast<size_t>(n_) * W, 0.0);
        for (int k = 0; k < n_; ++k) {
            const int span = ngeom::bspline_detail::find_span(n_ - 1, 3, t_[k], U_);
            double N[4] = {1, 0, 0, 0};
            for (int p = 1; p <= 3; ++p) { // the non-zero basis functions, degree by degree
                double saved = 0.0;
                for (int r = 0; r < p; ++r) {
                    const double right = U_[span + r + 1] - t_[k], left = t_[k] - U_[span + 1 - p + r];
                    const double q = N[r] / (right + left);
                    N[r] = saved + right * q;
                    saved = left * q;
                }
                N[p] = saved;
            }
            for (int i = 0; i < 4; ++i)
                if (N[i] != 0.0)
                    at(k, span - 3 + i) = N[i];
        }
        for (int k = 0; k < n_; ++k)
            for (int i = k + 1; i <= std::min(n_ - 1, k + B); ++i) {
                const double m = at(i, k) / at(k, k);
                at(i, k) = m;
                for (int j = k + 1; j <= std::min(n_ - 1, k + B); ++j)
                    at(i, j) -= m * at(k, j);
            }
    }
    const std::vector<double> &knots() const {
        return U_;
    }
    std::vector<Vec3> control_points(std::vector<Vec3> p) const {
        for (int k = 0; k < n_; ++k)
            for (int i = k + 1; i <= std::min(n_ - 1, k + B); ++i)
                p[i] = p[i] - p[k] * at(i, k);
        for (int k = n_ - 1; k >= 0; --k) {
            for (int j = k + 1; j <= std::min(n_ - 1, k + B); ++j)
                p[k] = p[k] - p[j] * at(k, j);
            p[k] = p[k] * (1.0 / at(k, k));
        }
        return p;
    }

private:
    static constexpr int B = 3, W = 2 * B + 1; // half bandwidth, and the stored width
    std::vector<double> t_, U_, lu_;
    int n_;

    double &at(int row, int col) {
        return lu_[static_cast<size_t>(row) * W + static_cast<size_t>(col - row + B)];
    }
    double at(int row, int col) const {
        return lu_[static_cast<size_t>(row) * W + static_cast<size_t>(col - row + B)];
    }
};

class Builder {
public:
    // `tf`: optional row-major 4x4 placing the solid; `loops`: the profile's outlines, the outer one first.
    Builder(const ngeom::SweepN &sw, const double *tf, std::vector<Outline> loops) : loops_(std::move(loops)) {
        read_stations(sw, tf);
    }

    SweepBrep build() {
        if (!out_.reason)
            prepare();
        if (out_.reason)
            return std::move(out_);
        find_pieces();
        emit_pieces();
        if (!closed_)
            emit_caps();
        return std::move(out_);
    }

private:
    struct Station {
        Vec3 o, x, y;
    };
    enum class Form { Chord, Arc, Spline };
    struct Piece {
        int j0 = 0, j1 = 0;
        Form form = Form::Chord;
        Vec3 centre, axis;        // Arc
        std::vector<double> r, h; // Arc: each profile corner's radius, and its height along the axis
        std::vector<int> rows;    // Spline: each profile corner's row
    };

    std::vector<Outline> loops_;
    std::vector<Vec3> corner_;                       // every loop's points, one after the other
    std::vector<int> next_;                          // the following corner in the same loop
    std::vector<std::optional<OutlineCurve>> curve_; // from a corner to the following one, if that isn't straight
    std::vector<Vec3> reach_;                        // the corners, and points of the curves
    bool curved_ = false;                            // there is a curve
    double area_ = 0;                                // of the profile, without its holes
    std::vector<Station> st_;
    std::vector<std::vector<Vec3>> ring_; // [station][corner]
    std::vector<char> trimmed_;           // the station's ring was moved onto an arc's surfaces
    std::vector<Piece> pieces_;
    std::vector<std::vector<int>> vertex_; // [piece border][corner]
    std::map<std::pair<int, int>, int> line_edges_;
    std::map<std::pair<size_t, int>, std::pair<int, bool>> curve_edges_; // (piece border, corner): (edge, along it)
    double extent_ = 0, tol_ = 0;
    bool closed_ = false;
    SweepBrep out_;

    int corners() const {
        return static_cast<int>(corner_.size());
    }
    int last() const {
        return static_cast<int>(st_.size()) - 1;
    }

    void read_stations(const ngeom::SweepN &sw, const double *tf) {
        const size_t n = sw.origin.size();
        if (n < 2 || sw.dir_x.size() != n || sw.dir_y.size() != n) {
            out_.reason = "sweep:too-few-stations";
            return;
        }
        Vec3 cx{1, 0, 0}, cy{0, 1, 0}, cz{0, 0, 1}, move;
        if (tf) {
            cx = {tf[0], tf[4], tf[8]};
            cy = {tf[1], tf[5], tf[9]};
            cz = {tf[2], tf[6], tf[10]};
            move = {tf[3], tf[7], tf[11]};
            // A placement in single precision is a rotation to 1e-7 only, which leaves a circle of radius r
            // round to 1e-7 r: take the rotation it stands for.
            const double off = std::max({std::abs(cx.norm() - 1), std::abs(cy.norm() - 1), std::abs(cz.norm() - 1),
                                         std::abs(cx.dot(cy)), std::abs(cy.dot(cz)), std::abs(cx.dot(cz))});
            if (off < 1e-5) {
                const double hand = cx.cross(cy).dot(cz) < 0 ? -1.0 : 1.0;
                cx = cx.normalized();
                cy = (cy - cx * cx.dot(cy)).normalized();
                cz = cx.cross(cy) * hand;
            }
            // The same for a scale: a circle stays one only where the axes keep one length.
            else if (const double k = (cx.norm() + cy.norm() + cz.norm()) / 3; k > 0 && curved_profile()) {
                const Vec3 x = cx * (1 / k), y = cy * (1 / k), z = cz * (1 / k);
                const double err = std::max({std::abs(x.norm() - 1), std::abs(y.norm() - 1), std::abs(z.norm() - 1),
                                             std::abs(x.dot(y)), std::abs(y.dot(z)), std::abs(x.dot(z))});
                if (err < 1e-6) {
                    const double hand = x.cross(y).dot(z) < 0 ? -1.0 : 1.0;
                    const Vec3 ex = x.normalized(), ey = (y - ex * ex.dot(y)).normalized();
                    cx = ex * k;
                    cy = ey * k;
                    cz = ex.cross(ey) * (hand * k);
                }
            }
        }
        auto turn = [&](const Vec3 &v) {
            const Vec3 w = sw.frame.x * v.x + sw.frame.y * v.y + sw.frame.z * v.z;
            return cx * w.x + cy * w.y + cz * w.z;
        };
        const Vec3 o = cx * sw.frame.o.x + cy * sw.frame.o.y + cz * sw.frame.o.z + move;
        st_.reserve(n);
        for (size_t j = 0; j < n; ++j) {
            st_.push_back({o + turn(sw.origin[j]), turn(sw.dir_x[j]), turn(sw.dir_y[j])});
            if (!finite(st_[j].o) || !finite(st_[j].x) || !finite(st_[j].y)) {
                out_.reason = "sweep:non-finite";
                return;
            }
        }
    }

    void prepare() {
        read_profile();
        if (out_.reason)
            return;
        drop_repeated_stations();
        if (st_.size() < 2) {
            out_.reason = "sweep:zero-length-path";
            return;
        }
        if (curved_ && !prism()) {
            out_.reason = "sweep:curved-outline-along-a-bent-path";
            return;
        }
        close_path();
        for (const Station &s : st_)
            ring_.push_back(ring_at(s));
        orient();
        trimmed_.assign(st_.size(), 0);
    }

    bool curved_profile() const {
        for (const Outline &l : loops_)
            for (const OutlineSide &s : l)
                if (s.curve)
                    return true;
        return false;
    }
    bool prism() const { // one step, and the same section at both its ends
        const double tol = 1e-12 * (st_[0].x.norm() + st_[0].y.norm());
        return st_.size() == 2 && (st_[0].x - st_[1].x).norm() <= tol && (st_[0].y - st_[1].y).norm() <= tol;
    }

    // The loops without repeated points, the outer one counter-clockwise and the holes clockwise.
    void read_profile() {
        const double size = outline_size(loops_), same = repeat_tolerance(size);
        if (!std::isfinite(size)) {
            out_.reason = "sweep:non-finite";
            return;
        }
        for (size_t l = 0; l < loops_.size(); ++l) {
            Outline r = without_repeats(loops_[l], same);
            std::vector<Vec3> points;
            double bulge2 = 0;
            bool curved = false;
            for (const OutlineSide &s : r) {
                points.push_back(s.from);
                if (s.curve) {
                    bulge2 += s.curve->area2();
                    curved = true;
                }
            }
            const double a = points.size() < (curved ? 2 : 3) ? 0.0 : 0.5 * (newell(points).z + bulge2);
            if (std::abs(a) <= 1e-9 * size * size) {
                if (l == 0)
                    break;
                continue; // an empty hole bounds nothing
            }
            if ((a > 0) != (l == 0))
                reverse(r);
            area_ += (l == 0 ? 1 : -1) * std::abs(a);
            const int first = corners();
            for (size_t i = 0; i < r.size(); ++i) {
                next_.push_back(first + static_cast<int>((i + 1) % r.size()));
                corner_.push_back(r[i].from);
                curve_.push_back(r[i].curve);
                reach_.push_back(r[i].from);
                const std::optional<OutlineCurve> &curve = r[i].curve;
                for (int k = 1; curve && k < 8; ++k)
                    reach_.push_back(curve->along(k / 8.0));
            }
            curved_ = curved_ || curved;
        }
        if (area_ <= 0)
            out_.reason = "sweep:degenerate-profile";
    }
    static void reverse(Outline &o) { // the last corner becomes the first
        const size_t n = o.size();
        Outline r(n);
        for (size_t i = 0; i < n; ++i) {
            r[i].from = o[n - 1 - i].from;
            if (const auto &c = o[(2 * n - 2 - i) % n].curve)
                r[i].curve = c->reversed();
        }
        o = std::move(r);
    }

    std::vector<Vec3> ring_at(const Station &s) const {
        std::vector<Vec3> r;
        r.reserve(corner_.size());
        for (const Vec3 &q : corner_)
            r.push_back(s.o + s.x * q.x + s.y * q.y);
        return r;
    }

    void drop_repeated_stations() {
        double reach = 0; // the largest coordinate: `far` is a macro in the Windows headers
        for (const Station &s : st_) {
            reach = std::max(reach, s.o.norm());
            for (const Vec3 &q : reach_)
                extent_ = std::max(extent_, (s.x * (q.x - corner_[0].x) + s.y * (q.y - corner_[0].y)).norm());
        }
        tol_ = std::max(1e-6 * extent_, 1e-12 * reach);
        std::vector<Station> kept;
        for (const Station &s : st_)
            if (kept.empty() || (s.o - kept.back().o).norm() > tol_)
                kept.push_back(s);
        st_ = std::move(kept);
    }

    // A path that comes back to its start smoothly has no ends. Its first and last sections, each square to
    // its own end chord, lean apart by the turn between the two: both take the plane halfway.
    void close_path() {
        const int n = last();
        if (n < 3 || (st_[0].o - st_[n].o).norm() > tol_)
            return;
        const double seam = angle(st_[n].o - st_[n - 1].o, st_[1].o - st_[0].o);
        const double lean = 1.5 * seam + 1e-6; // climbing, a section held to a reference turns more than the path
        if (seam > SMOOTH_TURN || angle(st_[0].x, st_[n].x) > lean || angle(st_[0].y, st_[n].y) > lean)
            return;
        const double lx = st_[0].x.norm(), ly = st_[0].y.norm();
        const Vec3 x = (st_[0].x + st_[n].x).normalized();
        const Vec3 y = st_[0].y + st_[n].y;
        // keep the axes' own angle (square, unless the placement shears)
        const double c = st_[0].x.dot(st_[0].y) / (lx * ly);
        const Vec3 square = (y - x * x.dot(y)).normalized();
        st_[0].x = x * lx;
        st_[0].y = (x * c + square * std::sqrt(std::max(0.0, 1 - c * c))) * ly;
        st_[n] = st_[0];
        closed_ = true;
    }

    // Reverse the loops if the section's normal points back along the path, so that a face's outward normal
    // is always (along the loop) x (along the path).
    void orient() {
        const Vec3 c = ring_[0][0];
        double vol6 = 0, length = 0;
        auto tet = [&](const Vec3 &p, const Vec3 &q, const Vec3 &r) { vol6 += (p - c).dot((q - c).cross(r - c)); };
        const int n = last();
        for (int j = 0; j < n; ++j) {
            length += (st_[j + 1].o - st_[j].o).norm();
            for (int i = 0; i < corners(); ++i) {
                const int k = next_[i];
                tet(ring_[j][i], ring_[j][k], ring_[j + 1][k]);
                tet(ring_[j][i], ring_[j + 1][k], ring_[j + 1][i]);
            }
        }
        if (!closed_)
            for (int i = 0; i < corners(); ++i) { // fans: signed areas, so any outline and its holes add up
                tet(ring_[0][0], ring_[0][next_[i]], ring_[0][i]);
                tet(ring_[n][0], ring_[n][i], ring_[n][next_[i]]);
            }
        if (curved_)
            vol6 = 6 * area_ * st_[0].x.cross(st_[0].y).dot(st_[1].o - st_[0].o);
        if (std::abs(vol6) <= 1e-9 * extent_ * extent_ * length) {
            out_.reason = "sweep:zero-volume";
            return;
        }
        if (vol6 > 0)
            return;
        std::vector<int> prev(next_.size());
        std::vector<std::optional<OutlineCurve>> back(next_.size());
        for (int i = 0; i < corners(); ++i) {
            prev[next_[i]] = i;
            if (const std::optional<OutlineCurve> &c = curve_[i])
                back[next_[i]] = c->reversed();
        }
        next_ = std::move(prev);
        curve_ = std::move(back);
    }

    // -- pieces ---------------------------------------------------------------------------------------
    double path_turn(int j) const { // between the steps into and out of a station inside the path
        return angle(st_[j].o - st_[j - 1].o, st_[j + 1].o - st_[j].o);
    }
    bool section_jumps(int j) const { // between station j and the next
        return angle(st_[j].x, st_[j + 1].x) > SMOOTH_TURN || angle(st_[j].y, st_[j + 1].y) > SMOOTH_TURN;
    }

    void find_pieces() {
        const int n = last();
        int j0 = 0;
        for (int j = 1; j <= n; ++j) {
            bool cut = j == n;
            if (!cut) {
                const double in = (st_[j].o - st_[j - 1].o).norm(), out = (st_[j + 1].o - st_[j].o).norm();
                cut = path_turn(j) > SMOOTH_TURN || std::max(in, out) > SMOOTH_SPACING * std::min(in, out) ||
                      section_jumps(j - 1) || section_jumps(j);
            }
            if (cut) {
                add_smooth(j0, j);
                j0 = j;
            }
        }
        if (closed_ && pieces_.size() == 1) { // two borders at least, so that no edge starts where it ends
            const Piece p = pieces_[0];
            pieces_.clear();
            add_smooth(p.j0, (p.j0 + p.j1) / 2);
            add_smooth((p.j0 + p.j1) / 2, p.j1);
        }
    }

    void add_smooth(int j0, int j1) {
        if (straight(j0, j1)) {
            add_chord(j0, j1);
            return;
        }
        if (j1 - j0 >= 3) { // three points are on a circle whatever the path is
            Piece p;
            p.j0 = j0;
            p.j1 = j1;
            if (fit_arc(p) || fit_spline(p)) {
                pieces_.push_back(std::move(p));
                return;
            }
            out_.by_chords = true;
        }
        for (int j = j0; j < j1; ++j)
            add_chord(j, j + 1);
    }
    void add_chord(int j0, int j1) {
        if (!pieces_.empty() && pieces_.back().form == Form::Chord && straight(pieces_.back().j0, j1)) {
            pieces_.back().j1 = j1;
            return;
        }
        Piece p;
        p.j0 = j0;
        p.j1 = j1;
        pieces_.push_back(std::move(p));
    }
    bool straight(int j0, int j1) const {
        for (int j = j0 + 1; j < j1; ++j)
            for (int i = 0; i < corners(); ++i)
                if (line_distance(ring_[j][i], ring_[j0][i], ring_[j1][i]) > tol_)
                    return false;
        return true;
    }

    // Every station on one circle, and the section rigid in a plane through the axis' direction. The section
    // may lean along the path by the error of a tangent estimated from the neighbouring stations.
    bool fit_arc(Piece &p) {
        const int n = p.j1 - p.j0;
        const Vec3 a = st_[p.j0].o, b = st_[p.j0 + n / 3].o, c = st_[p.j0 + 2 * n / 3].o;
        const Vec3 ab = b - a, ac = c - a, nrm = ab.cross(ac);
        if (nrm.norm() <= 1e-12 * ab.norm() * ac.norm())
            return false;
        p.axis = nrm.normalized();
        p.centre = a + (nrm.cross(ab) * ac.dot(ac) + ac.cross(nrm) * ab.dot(ab)) * (0.5 / nrm.dot(nrm));
        const double R = (a - p.centre).norm();
        double length = 0, step = 0;
        for (int j = p.j0; j < p.j1; ++j)
            length += (st_[j + 1].o - st_[j].o).norm();
        for (int j = p.j0 + 1; j < p.j1; ++j)
            step = std::max(step, path_turn(j));
        if (R > MAX_ARC_RADIUS * length || length > 1.001 * ngeom::TWO_PI * R)
            return false;

        auto radial = [&](const Vec3 &q) { return (q - p.centre).normalized(); };
        auto across = [&](int j) { // the section plane's direction square to the axis, outwards
            const Vec3 e = p.axis.cross(st_[j].x.cross(st_[j].y)).normalized();
            return e.dot(radial(st_[j].o)) < 0 ? e * -1.0 : e;
        };
        const Station &s = st_[(p.j0 + p.j1) / 2];
        const Vec3 e = across((p.j0 + p.j1) / 2);
        for (int j = p.j0; j <= p.j1; ++j) {
            const Station &q = st_[j];
            const Vec3 d = q.o - p.centre, ej = across(j);
            if (std::abs(d.dot(p.axis)) > tol_ || std::abs(d.norm() - R) > tol_ ||
                angle(ej, radial(q.o)) > 0.75 * step + 1e-6)
                return false;
            for (const Vec3 &k : corner_) {
                const Vec3 u = q.x * k.x + q.y * k.y, v = s.x * k.x + s.y * k.y;
                if (std::abs(u.dot(ej) - v.dot(e)) > tol_ || std::abs(u.dot(p.axis) - v.dot(p.axis)) > tol_)
                    return false;
            }
        }
        for (const Vec3 &k : corner_) {
            const Vec3 v = s.x * k.x + s.y * k.y;
            p.r.push_back(R + v.dot(e));
            p.h.push_back(v.dot(p.axis));
            if (p.r.back() < 1e-3 * extent_) // the section reaches the axis
                return false;
        }
        // The two end sections, moved within their planes onto the swept surfaces.
        std::vector<Vec3> ends[2];
        for (int k = 0; k < 2; ++k) {
            const int j = k ? p.j1 : p.j0;
            const Vec3 q = st_[j].o - p.centre, ej = across(j);
            const double qe = q.dot(ej);
            for (int i = 0; i < corners(); ++i) {
                const double disc = qe * qe - q.dot(q) + p.r[i] * p.r[i];
                if (disc < 0)
                    return false;
                ends[k].push_back(p.centre + q + ej * (std::sqrt(disc) - qe) + p.axis * p.h[i]);
                if (trimmed_[j] && (ends[k][i] - ring_[j][i]).norm() > tol_)
                    return false; // the neighbouring arc needs this section elsewhere
            }
            for (int i = 0; i < corners(); ++i) { // a leaning section cuts a cone in a curve, not a line
                const Vec3 m = (ends[k][i] + ends[k][next_[i]]) * 0.5 - p.centre;
                const bool cone = !flat(p, i) && !upright(p, i);
                if (cone && std::abs((m - p.axis * m.dot(p.axis)).norm() - 0.5 * (p.r[i] + p.r[next_[i]])) > tol_)
                    return false;
            }
        }
        for (int k = 0; k < 2; ++k) {
            const int j = k ? p.j1 : p.j0;
            ring_[j] = std::move(ends[k]);
            trimmed_[j] = 1;
            if (closed_ && (j == 0 || j == last())) {
                ring_[last() - j] = ring_[j];
                trimmed_[last() - j] = 1;
            }
        }
        p.form = Form::Arc;
        return true;
    }
    bool flat(const Piece &p, int i) const { // the profile edge from corner i sweeps a plane
        return std::abs(p.h[i] - p.h[next_[i]]) <= tol_;
    }
    bool upright(const Piece &p, int i) const { // ... a cylinder
        return std::abs(p.r[i] - p.r[next_[i]]) <= tol_;
    }

    // A cubic through the stations of every profile corner. Refused where it leaves the chord between two
    // stations by more than twice what a curve turning as much as the stations around it does.
    bool fit_spline(Piece &p) {
        const int n = p.j1 - p.j0 + 1;
        std::vector<double> t(static_cast<size_t>(n), 0.0);
        for (int k = 1; k < n; ++k)
            t[k] = t[k - 1] + (st_[p.j0 + k].o - st_[p.j0 + k - 1].o).norm();
        const CubicInterpolation cubic(t);
        ngeom::BSplineCurve c(3, {}, {}, {}, {}, false);
        c.U = cubic.knots();
        std::vector<SweepBrep::Row> rows;
        for (int i = 0; i < corners(); ++i) {
            std::vector<Vec3> q;
            q.reserve(static_cast<size_t>(n));
            for (int k = 0; k < n; ++k)
                q.push_back(ring_[p.j0 + k][i]);
            double reach = 0;
            for (const Vec3 &at : q)
                reach = std::max(reach, (at - q[0]).norm());
            if (reach <= tol_) // a corner on the axis of a turn stays where it is: no curve
                return false;
            std::vector<double> turn(static_cast<size_t>(n), 0.0);
            for (int k = 1; k + 1 < n; ++k)
                turn[k] = angle(q[k] - q[k - 1], q[k + 1] - q[k]);
            c.ctrl = cubic.control_points(q);
            for (int k = 0; k + 1 < n; ++k) {
                double around = 0;
                for (int m = std::max(1, k - 1); m <= std::min(n - 2, k + 2); ++m)
                    around = std::max(around, turn[m]);
                const double step = (q[k + 1] - q[k]).norm();
                if ((c.point(0.5 * (t[k] + t[k + 1])) - (q[k] + q[k + 1]) * 0.5).norm() > 0.25 * step * around + tol_)
                    return false;
            }
            SweepBrep::Row r;
            r.basis = static_cast<int>(out_.bases.size());
            r.ctrl = c.ctrl;
            rows.push_back(std::move(r));
        }
        out_.bases.push_back({3, c.U});
        for (SweepBrep::Row &r : rows) {
            p.rows.push_back(static_cast<int>(out_.rows.size()));
            out_.rows.push_back(std::move(r));
        }
        p.form = Form::Spline;
        return true;
    }

    // -- topology -------------------------------------------------------------------------------------
    using Loop = std::vector<std::pair<int, bool>>;

    void add_line(Loop &loop, int v0, int v1) {
        if (v0 == v1)
            return;
        const auto [it, is_new] =
            line_edges_.try_emplace({std::min(v0, v1), std::max(v0, v1)}, static_cast<int>(out_.edges.size()));
        if (is_new) {
            SweepBrep::Edge e;
            e.v0 = v0;
            e.v1 = v1;
            out_.edges.push_back(e);
        }
        loop.emplace_back(it->second, out_.edges[it->second].v0 == v0);
    }

    // The profile's side from corner i, at the border b of the pieces; `along`: from there to the following corner.
    void add_side(Loop &loop, size_t b, int i, bool along) {
        const int v0 = vertex_[b][i], v1 = vertex_[b][next_[i]];
        const std::optional<OutlineCurve> &curve = curve_[i];
        if (!curve) {
            along ? add_line(loop, v0, v1) : add_line(loop, v1, v0);
            return;
        }
        const auto [it, is_new] = curve_edges_.try_emplace({b, i});
        if (is_new)
            it->second = curve_edge(*curve, st_[b ? 1 : 0], v0, v1);
        loop.emplace_back(it->second.first, it->second.second == along);
    }
    // The edge of a curve in the section of a station, and whether it runs from v0 to v1.
    std::pair<int, bool> curve_edge(const OutlineCurve &c, const Station &s, int v0, int v1) {
        auto turn = [&](const Vec3 &v) { return s.x * v.x + s.y * v.y; };
        SweepBrep::Edge e;
        e.v0 = v0;
        e.v1 = v1;
        bool forward = true;
        if (c.spline) {
            forward = c.t0 < c.t1;
            if (!forward)
                std::swap(e.v0, e.v1);
            e.kind = SweepBrep::EdgeKind::Curve;
            e.curve = static_cast<int>(out_.curves.size());
            out_.curves.push_back(*c.spline);
            for (Vec3 &p : out_.curves.back().ctrl)
                p = s.o + turn(p);
        } else {
            const Vec3 centre = s.o + turn(c.centre), p = turn(c.p), q = turn(c.q);
            const Vec3 axis = p.cross(q) * (c.t1 < c.t0 ? -1.0 : 1.0), start = out_.vertices[v0] - centre;
            const double t = 0.5 * std::atan2(2.0 * p.dot(q), p.dot(p) - q.dot(q));
            const Vec3 a = p * std::cos(t) + q * std::sin(t), b = q * std::cos(t) - p * std::sin(t);
            e.r = a.norm();
            e.r2 = b.norm();
            if (e.r - e.r2 <= 1e-9 * e.r) {
                e.kind = SweepBrep::EdgeKind::Circle;
                e.f = Frame::from_axis_ref(centre, axis, start);
                e.r = 0.5 * (e.r + e.r2);
            } else { // its parameters start at one end of the long axis: at the one that the edge doesn't pass
                e.kind = SweepBrep::EdgeKind::Ellipse;
                e.f = Frame::from_axis_ref(centre, axis, a);
                const Vec3 u = e.f.to_local(out_.vertices[v0]);
                const double from = ngeom::wrap_2pi(std::atan2(u.y / e.r2, u.x / e.r) + 1e-9) - 1e-9;
                if (from + std::abs(c.t1 - c.t0) > ngeom::TWO_PI + 1e-9)
                    e.f = Frame::from_axis_ref(centre, axis, a * -1.0);
            }
        }
        out_.edges.push_back(e);
        return {static_cast<int>(out_.edges.size()) - 1, forward};
    }

    // The edge corner i follows over piece k (-1: a straight one, made by add_line).
    int long_edge(const Piece &p, size_t k, int i) {
        if (p.form == Form::Chord)
            return -1;
        SweepBrep::Edge e;
        e.v0 = vertex_[k][i];
        e.v1 = vertex_[k + 1][i];
        if (p.form == Form::Arc) {
            e.kind = SweepBrep::EdgeKind::Circle;
            e.f = Frame::from_axis_ref(p.centre + p.axis * p.h[i], p.axis, st_[p.j0].o - p.centre);
            e.r = p.r[i];
        } else {
            e.kind = SweepBrep::EdgeKind::Spline;
            e.row = p.rows[i];
            SweepBrep::Row &r = out_.rows[e.row];
            r.v0 = e.v0;
            r.v1 = e.v1;
            r.ctrl.front() = out_.vertices[r.v0]; // a neighbouring arc may have trimmed the section
            r.ctrl.back() = out_.vertices[r.v1];
        }
        out_.edges.push_back(e);
        return static_cast<int>(out_.edges.size()) - 1;
    }

    void emit_pieces() {
        for (size_t b = 0; b <= pieces_.size(); ++b) {
            if (closed_ && b == pieces_.size()) {
                vertex_.push_back(vertex_[0]);
                break;
            }
            const int j = b < pieces_.size() ? pieces_[b].j0 : pieces_.back().j1;
            std::vector<int> ids;
            for (int i = 0; i < corners(); ++i) {
                // sections meeting in a corner of the path's inside share it
                if (b && (ring_[j][i] - out_.vertices[vertex_[b - 1][i]]).norm() <= tol_) {
                    ids.push_back(vertex_[b - 1][i]);
                    continue;
                }
                ids.push_back(static_cast<int>(out_.vertices.size()));
                out_.vertices.push_back(ring_[j][i]);
            }
            vertex_.push_back(std::move(ids));
        }
        for (size_t k = 0; k < pieces_.size(); ++k) {
            const Piece &p = pieces_[k];
            std::vector<int> along;
            along.reserve(corner_.size());
            for (int i = 0; i < corners(); ++i)
                along.push_back(long_edge(p, k, i));
            for (int i = 0; i < corners(); ++i) {
                const int i2 = next_[i];
                const std::vector<int> &v = vertex_[k], &w = vertex_[k + 1];
                Loop loop;
                add_side(loop, k, i, true);
                if (along[i2] < 0)
                    add_line(loop, v[i2], w[i2]);
                else
                    loop.emplace_back(along[i2], true);
                add_side(loop, k + 1, i, false);
                if (along[i] < 0)
                    add_line(loop, w[i], v[i]);
                else
                    loop.emplace_back(along[i], false);
                if (loop.size() < 3)
                    continue;
                SweepBrep::Face f = curve_[i] ? curved_side(loop.front()) : side_face(p, i, v, w);
                f.loops.push_back(std::move(loop));
                out_.faces.push_back(std::move(f));
            }
        }
    }

    // What the curve of `edge` sweeps along the one step of an extrusion.
    SweepBrep::Face curved_side(const std::pair<int, bool> &edge) const {
        const SweepBrep::Edge &e = out_.edges[edge.first];
        const Vec3 step = st_[1].o - st_[0].o;
        SweepBrep::Face f;
        if (e.kind == SweepBrep::EdgeKind::Circle && step.cross(e.f.z).norm() <= 1e-3 * tol_) {
            f.kind = SweepBrep::FaceKind::Cylinder;
            f.f = Frame::from_axis_ref(e.f.o, step, e.f.x);
            f.r = e.r;
            f.same_sense = step.dot(e.f.z) > 0;
            return f;
        }
        f.kind = SweepBrep::FaceKind::Extruded; // its normal is (along the curve) x (along the step)
        f.swept = edge.first;
        f.along = step;
        f.same_sense = edge.second;
        return f;
    }

    SweepBrep::Face side_face(const Piece &p, int i, const std::vector<int> &v, const std::vector<int> &w) {
        const int i2 = next_[i];
        SweepBrep::Face f;
        if (p.form == Form::Arc) {
            const Vec3 ref = st_[p.j0].o - p.centre;
            if (flat(p, i)) { // counter-clockwise about the axis: outwards is (radial step) x (tangent)
                f.f = Frame::from_axis_ref(p.centre + p.axis * p.h[i], p.axis * (p.r[i2] > p.r[i] ? 1.0 : -1.0), ref);
                return f;
            }
            // (up the axis) x (tangent) points to the axis
            f.same_sense = p.h[i2] < p.h[i];
            if (upright(p, i)) {
                f.kind = SweepBrep::FaceKind::Cylinder;
                f.f = Frame::from_axis_ref(p.centre + p.axis * p.h[i], p.axis, ref);
                f.r = 0.5 * (p.r[i] + p.r[i2]);
                return f;
            }
            const int narrow = p.r[i] < p.r[i2] ? i : i2, wide = narrow == i ? i2 : i;
            const double up = p.h[wide] - p.h[narrow]; // a STEP cone widens along its axis
            f.kind = SweepBrep::FaceKind::Cone;
            f.f = Frame::from_axis_ref(p.centre + p.axis * p.h[narrow], p.axis * (up > 0 ? 1.0 : -1.0), ref);
            f.r = p.r[narrow];
            f.semi_angle = std::atan2(p.r[wide] - p.r[narrow], std::abs(up));
            return f;
        }
        // the boundary, or the net of a spline face: flat when all of it is in one plane
        std::vector<Vec3> net;
        if (p.form == Form::Spline) {
            const std::vector<Vec3> &a = out_.rows[p.rows[i]].ctrl, &b = out_.rows[p.rows[i2]].ctrl;
            net.assign(b.begin(), b.end());
            net.insert(net.end(), a.rbegin(), a.rend());
        } else {
            net = {out_.vertices[v[i]], out_.vertices[v[i2]], out_.vertices[w[i2]], out_.vertices[w[i]]};
        }
        const Vec3 nrm = newell(net).normalized();
        double off = nrm.norm() < 0.5 ? 1e300 : 0.0;
        for (const Vec3 &q : net)
            off = std::max(off, std::abs((q - net[0]).dot(nrm)));
        if (off <= tol_) {
            f.f = Frame::from_axis_ref(net[0], nrm, net[1] - net[0]);
            return f;
        }
        f.kind = SweepBrep::FaceKind::Ruled;
        if (p.form == Form::Spline) {
            f.row_a = p.rows[i];
            f.row_b = p.rows[i2];
            return f;
        }
        out_.by_chords = true;
        const int basis = static_cast<int>(out_.bases.size());
        out_.bases.push_back({1, {0, 0, 1, 1}});
        f.row_a = static_cast<int>(out_.rows.size());
        f.row_b = f.row_a + 1;
        out_.rows.push_back({v[i], w[i], basis, {out_.vertices[v[i]], out_.vertices[w[i]]}});
        out_.rows.push_back({v[i2], w[i2], basis, {out_.vertices[v[i2]], out_.vertices[w[i2]]}});
        return f;
    }

    void emit_caps() {
        for (const bool end : {false, true}) {
            const size_t border = end ? vertex_.size() - 1 : 0;
            const std::vector<int> &v = vertex_[border];
            SweepBrep::Face f;
            std::vector<char> seen(corner_.size(), 0);
            for (int first = 0; first < corners(); ++first) {
                if (seen[first])
                    continue;
                std::vector<int> side;
                for (int i = first; !seen[i]; i = next_[i]) {
                    seen[i] = 1;
                    side.push_back(i);
                }
                const size_t n = side.size();
                if (!end)
                    std::reverse(side.begin(), side.end());
                if (f.loops.empty()) {
                    std::vector<Vec3> pts;
                    pts.reserve(n);
                    for (const int i : side)
                        pts.push_back(out_.vertices[v[i]]);
                    Vec3 out = curved_ ? st_[0].x.cross(st_[0].y) : newell(pts);
                    if (curved_ && (out.dot(st_[1].o - st_[0].o) > 0) != end)
                        out = out * -1.0;
                    f.f = Frame::from_axis_ref(pts[0], out, pts[1] - pts[0]);
                }
                Loop loop;
                for (size_t i = 0; i < n; ++i) // backwards, a corner is reached by the following one's side
                    add_side(loop, border, end ? side[i] : side[(i + 1) % n], end);
                f.loops.push_back(std::move(loop));
            }
            out_.faces.push_back(std::move(f));
        }
    }
};

} // namespace sweep_detail

// The B-rep of a sweep; `loops` are the profile's outlines (the outer one first), `tf` an optional
// row-major 4x4 placement. A sweep that bounds nothing has no faces, and `reason` says why.
inline SweepBrep sweep_brep(const ngeom::SweepN &sw, const double *tf, std::vector<Outline> loops) {
    const bool curved = !loops.empty() && std::any_of(loops[0].begin(), loops[0].end(),
                                                      [](const OutlineSide &s) { return s.curve.has_value(); });
    if (loops.empty() || loops[0].size() < (curved ? 2 : 3)) {
        SweepBrep none;
        none.reason = "sweep:degenerate-profile";
        return none;
    }
    return sweep_detail::Builder(sw, tf, std::move(loops)).build();
}
// With straight sides between the points of the outlines.
inline SweepBrep sweep_brep(const ngeom::SweepN &sw, const double *tf,
                            const std::vector<std::vector<ngeom::Vec3>> &loops) {
    std::vector<Outline> outlines;
    outlines.reserve(loops.size());
    for (const std::vector<ngeom::Vec3> &l : loops)
        outlines.push_back(straight_outline(l));
    return sweep_brep(sw, tf, std::move(outlines));
}

} // namespace adacpp::brep_emit
