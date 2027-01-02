// NGEOM B-spline curves & surfaces + generic Newton UV inversion (no OCC). Spec §4/§5/§8.
//
// de Boor evaluation works in homogeneous coordinates so the SAME code serves rational
// (NURBS) and non-rational: weights default to 1, the final divide is a no-op. Surfaces
// keep the homogeneous division to the very end (correct for rational tensor products).
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "ngeom_curves.h"
#include "ngeom_math.h"
#include "ngeom_surfaces.h"

namespace adacpp::ngeom {

namespace bspline_detail {

struct HPoint {
    double x = 0, y = 0, z = 0, w = 1;
};
inline HPoint mix(const HPoint &a, const HPoint &b, double t) {
    return {a.x * (1 - t) + b.x * t, a.y * (1 - t) + b.y * t, a.z * (1 - t) + b.z * t, a.w * (1 - t) + b.w * t};
}
inline HPoint homog(const Vec3 &p, double w) {
    return {p.x * w, p.y * w, p.z * w, w};
}
inline Vec3 project(const HPoint &h) {
    double w = std::abs(h.w) > 1e-300 ? h.w : 1.0;
    return {h.x / w, h.y / w, h.z / w};
}

// Expand compact (knots, multiplicities) into a flat knot vector.
inline std::vector<double> expand_knots(const std::vector<double> &knots, const std::vector<int> &mults) {
    std::vector<double> U;
    for (size_t i = 0; i < knots.size(); ++i)
        for (int k = 0; k < mults[i]; ++k)
            U.push_back(knots[i]);
    return U;
}

// Find the knot span index for parameter u. n = #ctrl - 1, p = degree, U = flat knots.
inline int find_span(int n, int p, double u, const std::vector<double> &U) {
    if (u >= U[n + 1])
        return n;
    if (u <= U[p])
        return p;
    int lo = p, hi = n + 1, mid = (lo + hi) / 2;
    while (u < U[mid] || u >= U[mid + 1]) {
        if (u < U[mid])
            hi = mid;
        else
            lo = mid;
        mid = (lo + hi) / 2;
    }
    return mid;
}

// de Boor IN PLACE on a caller-owned buffer d[0..p] = cp[span-p .. span] (homogeneous). Returns
// d[p]. In-place (vs by-value vector) so callers can pass a stack array — no per-evaluation heap
// allocation (point() is called millions of times during tessellation + uv() Newton inversion).
// Max supported degree for the stack path; B-spline degrees are ~3, rarely past 10.
inline constexpr int kDeBoorMaxDeg = 25;
inline HPoint deboor_inplace(int p, int span, double u, const std::vector<double> &U, HPoint *d) {
    for (int r = 1; r <= p; ++r)
        for (int j = p; j >= r; --j) {
            double den = U[span + 1 + j - r] - U[span - p + j];
            double a = den > 1e-300 ? (u - U[span - p + j]) / den : 0.0;
            d[j] = mix(d[j - 1], d[j], a);
        }
    // NOLINTNEXTLINE(clang-analyzer-security.ArrayBound): p is no less than 0, the readers refuse such a degree
    return d[p];
}

} // namespace bspline_detail

// --- What a file may give as a B-spline ---------------------------------------------------
//
// point(), range(), domain() and u_step() index the knots, control points and weights without a check, as
// they run millions of times, and expand_knots() pushes as many copies as it is told to. So the numbers of
// a file are checked here, before anything is expanded: make_bspline_curve() and make_bspline_surface()
// return null for a B-spline the evaluator can't take, and for one that contradicts itself. A few things the
// format forbids too have a plain meaning to the evaluator, and are read: see the list below.

// Finding the parameters of a point divides by a determinant that goes with the fourth power of
// 1 / (range of the knots) and is taken for zero below 1e-300: with a range above this no point is found, and
// nearer to the largest number the loops that bring a parameter into the period of a closed surface don't end.
inline constexpr double kMaxKnot = 1e75;
// How far a knot may lie below one before it, as a part of the domain.
inline constexpr double kMaxKnotDecrease = 1e-9;

// One direction: `n` control points of `degree`, with knots[i] repeated mults[i] times.
//
// Refused:
// - a degree below 1, and one the control points can't carry (degree >= n). The surface evaluator would
//   index before the first control point. The curve evaluator takes the highest degree the points allow
//   instead, so a curve (`lowers_degree`) may state more, up to the degree the evaluator has a stack for;
// - knots that aren't finite, or beyond kMaxKnot;
// - knots that decrease by more than kMaxKnotDecrease of the domain. A smaller decrease comes from rounding,
//   and the values are kept as they are. No order makes the evaluator index elsewhere: find_span() narrows
//   [lo, hi] with U[lo] <= u < U[hi] until they are neighbours, and stays between degree and n - 1, and
//   deboor_inplace() takes 0 for the quotient where a denominator isn't positive. Two values that alternate
//   keep the shape. Three or more within such a decrease can put points far off it, at any size of the
//   decrease: that is read as it always was;
// - fewer multiplicities than knots, or one below 0. A knot of multiplicity 0 isn't there, whatever its
//   value, and multiplicities beyond the knots are never read;
// - too few knots, counted with their multiplicity. The format has n + degree + 1 of them. The last is
//   never looked at, so files without it are read: the highest index is n + p - 1 in de Boor's recursion,
//   with p the degree in use, and `degree` for the start of a curve's range;
// - more than twice what the format has. The evaluator never looks at the surplus, so a longer vector is
//   read, but a multiplicity mustn't decide how much memory is reserved.
inline bool valid_bspline_direction(long degree, size_t n, const std::vector<double> &knots,
                                    const std::vector<long> &mults, bool lowers_degree) {
    if (degree < 1 || n < 1)
        return false;
    const unsigned long long deg = (unsigned long long) degree, count = n;
    if (deg >= count && !(lowers_degree && degree <= bspline_detail::kDeBoorMaxDeg))
        return false;
    if (mults.size() < knots.size())
        return false;
    const unsigned long long p = std::min(deg, count - 1), most = 2 * (count + deg + 1);
    unsigned long long length = 0;
    double start = 0, end = 0; // of the domain: the flat knots p and n
    for (size_t i = 0; i < knots.size(); ++i) {
        if (mults[i] < 0)
            return false;
        if (mults[i] == 0)
            continue;
        if (!(std::abs(knots[i]) <= kMaxKnot))
            return false;
        const unsigned long long first = length;
        length += (unsigned long long) mults[i];
        if (length > most) // before the sum can overflow
            return false;
        if (first <= p && p < length)
            start = knots[i];
        if (first <= count && count < length)
            end = knots[i];
    }
    if (length < std::max(count + p, deg + 1))
        return false;
    // Against the highest knot so far, so that small decreases don't add up, and by the domain, as a surplus
    // knot far away would make any decrease a small one. An empty domain allows none.
    const double decrease = kMaxKnotDecrease * (end - start);
    double highest = -kMaxKnot;
    for (size_t i = 0; i < knots.size(); ++i) {
        if (mults[i] == 0)
            continue;
        if (highest - knots[i] > decrease)
            return false;
        highest = std::max(highest, knots[i]);
    }
    return true;
}

// One weight a control point, finite and positive: a sum of them divides every point.
inline bool valid_bspline_weights(const std::vector<double> &weights, size_t n) {
    if (weights.size() != n)
        return false;
    for (const double w : weights)
        if (!(w > 0.0) || !std::isfinite(w))
            return false;
    return true;
}

// STEP has six types of B-spline that leave their knots to the reader, as the type says what they are.
enum class ImpliedKnots { Uniform, QuasiUniform, Bezier };

struct KnotList {
    std::vector<double> knots;
    std::vector<long> mults; // one a knot
};

// The knots of one direction with `n` control points of `degree`, as ISO 10303-42 describes the types. The
// spacing is always 1:
// - uniform: every knot once, from -degree on, so that the domain starts at 0. It isn't clamped: the ends of
//   the curve aren't its first and last control points;
// - quasi-uniform: from 0 on, once inside and degree + 1 times at both ends;
// - Bezier: as quasi-uniform, but `degree` times inside: one Bezier segment a span, which share their ends.
// Empty when there are none: fewer than degree + 1 control points, or a number of them that doesn't make whole
// Bezier segments. An empty list is one valid_bspline_direction() refuses. As the degree is below n, the lists
// are never longer than 2 n.
inline KnotList implied_knots(ImpliedKnots kind, long degree, size_t n) {
    KnotList k;
    if (degree < 1 || (unsigned long long) degree >= n)
        return k;
    const size_t d = (size_t) degree;
    if (kind == ImpliedKnots::Bezier && (n - 1) % d != 0)
        return k;
    const bool uniform = kind == ImpliedKnots::Uniform;
    const size_t count = uniform ? n + d + 1 : (kind == ImpliedKnots::Bezier ? (n - 1) / d : n - d) + 1;
    k.knots.reserve(count);
    for (size_t i = 0; i < count; ++i)
        k.knots.push_back((double) i - (uniform ? (double) d : 0.0));
    k.mults.assign(count, kind == ImpliedKnots::Bezier ? degree : 1);
    if (!uniform)
        k.mults.front() = k.mults.back() = degree + 1;
    return k;
}

struct BSplineCurve : Curve {
    int degree = 1;
    std::vector<Vec3> ctrl;
    std::vector<double> U;       // flat knot vector
    std::vector<double> weights; // empty => non-rational
    bool closed = false;

    BSplineCurve(int deg, std::vector<Vec3> cp, std::vector<double> knots, std::vector<int> mults,
                 std::vector<double> w, bool closed_)
        : degree(deg), ctrl(std::move(cp)), weights(std::move(w)), closed(closed_) {
        U = bspline_detail::expand_knots(knots, mults);
    }

    Vec3 point(double t) const override {
        using namespace bspline_detail;
        int n = (int) ctrl.size() - 1;
        if (n <= 0)
            return ctrl.empty() ? Vec3{0, 0, 0} : ctrl[0];
        int p = std::min(degree, n); // guard degree>=n_ctrl (Rust geom.rs p=degree.min(n-1)+guards)
        int span = find_span(n, p, t, U);
        if (p <= kDeBoorMaxDeg) {
            HPoint d[kDeBoorMaxDeg + 1];
            for (int j = 0; j <= p; ++j) {
                int i = span - p + j;
                d[j] = homog(ctrl[i], weights.empty() ? 1.0 : weights[i]);
            }
            return project(deboor_inplace(p, span, t, U, d));
        }
        std::vector<HPoint> d(p + 1); // pathological high degree
        for (int j = 0; j <= p; ++j) {
            int i = span - p + j;
            d[j] = homog(ctrl[i], weights.empty() ? 1.0 : weights[i]);
        }
        return project(deboor_inplace(p, span, t, U, d.data()));
    }
    Vec3 tangent(double t) const override {
        double lo, hi, per;
        bool p;
        range(lo, hi, p, per);
        double h = (hi - lo) * 1e-6 + 1e-9;
        double a = t - h < lo ? t : t - h;
        double b = t + h > hi ? t : t + h;
        if (b <= a) {
            a = lo;
            b = hi;
        }
        return (point(b) - point(a)).normalized();
    }
    void range(double &lo, double &hi, bool &per, double &period) const override {
        lo = U[degree];
        hi = U[(int) ctrl.size()]; // U[n+1]
        per = closed;
        period = closed ? (hi - lo) : 0.0;
    }
    // model.rs sample_bspline_to_polyline samples a B-spline EDGE uniformly at this density.
    int uniform_edge_segments() const override {
        int n = std::max((int) ctrl.size(), degree + 1) * 4;
        return n < 8 ? 8 : (n > 512 ? 512 : n);
    }
    int nominal_spans(double a, double b) const override {
        // geom.rs Curve3::BSpline: (flat_knots.len()-(2*deg+1)).max(1)*2, clamped [4,64].
        int spans = std::max((int) U.size() - (2 * degree + 1), 1);
        int n = spans * 2;
        if (n < 4)
            n = 4;
        if (n > 64)
            n = 64;
        double lo, hi, per;
        bool pr;
        range(lo, hi, pr, per);
        double frac = (hi > lo) ? std::abs(b - a) / (hi - lo) : 1.0;
        int m = (int) std::ceil(n * frac);
        return m < 1 ? 1 : m;
    }
};

// The knots of `n` control points as a file has to state them, n + degree + 1. The evaluator looks at fewer, so that a
// curve read without its last knot, or with some more, has the wrong number (see valid_bspline_direction); a CAD kernel
// that is given that many reads another curve. A curve whose degree its points can't carry stays as it is.
inline std::vector<double> complete_knots(std::vector<double> U, size_t n, int degree) {
    if (degree >= 1 && n > static_cast<size_t>(degree) && U.size() >= n + degree)
        U.resize(n + degree + 1, U.back());
    return U;
}

// The curve a file describes, or null when its numbers don't fit together (see valid_bspline_direction).
// `weights` is null for a curve that isn't rational. Those beyond the control points belong to none and are
// left out, so that the writers don't put them into a file again.
inline std::shared_ptr<BSplineCurve> make_bspline_curve(long degree, std::vector<Vec3> ctrl,
                                                        const std::vector<double> &knots,
                                                        const std::vector<long> &mults,
                                                        const std::vector<double> *weights, bool closed) {
    std::vector<double> w;
    if (weights)
        w.assign(weights->begin(), weights->begin() + (std::ptrdiff_t) std::min(weights->size(), ctrl.size()));
    if (!valid_bspline_direction(degree, ctrl.size(), knots, mults, true) ||
        (weights && !valid_bspline_weights(w, ctrl.size())))
        return nullptr;
    return std::make_shared<BSplineCurve>((int) degree, std::move(ctrl), knots,
                                          std::vector<int>(mults.begin(), mults.end()), std::move(w), closed);
}

// Generic seeded-Newton UV inversion for surfaces without a closed form (B-spline, swept).
// Seeds from (useed,vseed) when finite, else a coarse grid scan over the domain. FD Jacobian,
// Gauss-Newton step on the 3x2 system, clamped to the domain. Returns false if it can't converge.
inline bool newton_uv(const Surface &s, const Vec3 &p, double umin, double umax, double vmin, double vmax, double useed,
                      double vseed, double &u, double &v) {
    auto finite = [](double x) { return x == x && std::abs(x) < 1e300; };
    u = useed;
    v = vseed;
    if (!finite(u) || !finite(v) || u < umin || u > umax || v < vmin || v > vmax) {
        // coarse grid seed
        double best = std::numeric_limits<double>::max();
        const int N = 12;
        for (int i = 0; i <= N; ++i)
            for (int j = 0; j <= N; ++j) {
                double uu = umin + (umax - umin) * i / N;
                double vv = vmin + (vmax - vmin) * j / N;
                double d = (s.point(uu, vv) - p).norm();
                if (d < best) {
                    best = d;
                    u = uu;
                    v = vv;
                }
            }
    }
    double hu = (umax - umin) * 1e-6 + 1e-9;
    double hv = (vmax - vmin) * 1e-6 + 1e-9;
    for (int it = 0; it < 40; ++it) {
        Vec3 r = s.point(u, v) - p;
        if (r.norm() < 1e-10)
            return true;
        Vec3 Su = (s.point(u + hu, v) - s.point(u - hu, v)) * (0.5 / hu);
        Vec3 Sv = (s.point(u, v + hv) - s.point(u, v - hv)) * (0.5 / hv);
        // solve [Su Sv] d = -r  (least squares: normal equations 2x2)
        double a = Su.dot(Su), b = Su.dot(Sv), c = Sv.dot(Sv);
        double ru = -Su.dot(r), rv = -Sv.dot(r);
        double det = a * c - b * b;
        if (std::abs(det) < 1e-300)
            break;
        double du = (ru * c - rv * b) / det;
        double dv = (a * rv - b * ru) / det;
        u = clampd(u + du, umin, umax);
        v = clampd(v + dv, vmin, vmax);
        if (std::isnan(u) || std::isnan(v)) // the products have overflowed
            return false;
        if (std::abs(du) < 1e-12 && std::abs(dv) < 1e-12)
            break;
    }
    return (s.point(u, v) - p).norm() < 1e-6;
}

struct BSplineSurface : Surface {
    int u_degree = 1, v_degree = 1;
    int nu = 0, nv = 0;          // #ctrl in u, v
    std::vector<Vec3> ctrl;      // row-major: index = iu*nv + iv
    std::vector<double> Uu, Uv;  // flat knots
    std::vector<double> weights; // empty => non-rational; else size nu*nv
    bool u_closed = false, v_closed = false;

    void domain(double &umin, double &umax, double &vmin, double &vmax) const {
        umin = Uu[u_degree];
        umax = Uu[nu]; // Uu[ (nu-1)+1 ]
        vmin = Uv[v_degree];
        vmax = Uv[nv];
    }

    // Reduce a parameter into the knot domain [lo,hi]. A CLOSED/periodic direction repeats with
    // period (hi-lo), so WRAP (fmod) rather than clamp: this makes evaluation continuous ACROSS the
    // u=umin/umax seam. The periodic tessellation paths (tessellate_periodic_band / _winding) place
    // sample points a little past the seam (u in [seam, seam+period]); clamping would pin every
    // over-the-seam point onto the umax edge and tear the tube, whereas wrapping lands them back on
    // the real periodic geometry (S(umax)==S(umin) for a closed surface). An OPEN direction still
    // clamps, so a stray FD/Newton probe past the end returns the boundary point, not an extrapolation.
    static double reduce_param(double t, double lo, double hi, bool closed) {
        if (closed) {
            double span = hi - lo;
            if (span > 1e-300) {
                double r = std::fmod(t - lo, span);
                if (r < 0.0)
                    r += span;
                return lo + r;
            }
        }
        return clampd(t, lo, hi);
    }

    Vec3 point(double u, double v) const override {
        using namespace bspline_detail;
        // Reduce into the knot domain: wrap a closed/periodic direction (seam-continuous), else clamp.
        u = reduce_param(u, Uu[u_degree], Uu[nu], u_closed);
        v = reduce_param(v, Uv[v_degree], Uv[nv], v_closed);
        int su = find_span(nu - 1, u_degree, u, Uu);
        int sv = find_span(nv - 1, v_degree, v, Uv);
        if (u_degree <= kDeBoorMaxDeg && v_degree <= kDeBoorMaxDeg) {
            HPoint tempV[kDeBoorMaxDeg + 1]; // stack — point() runs millions of times in tessellation
            HPoint du[kDeBoorMaxDeg + 1];
            for (int l = 0; l <= v_degree; ++l) {
                int vcol = sv - v_degree + l;
                for (int k = 0; k <= u_degree; ++k) {
                    int urow = su - u_degree + k;
                    int idx = urow * nv + vcol;
                    du[k] = homog(ctrl[idx], weights.empty() ? 1.0 : weights[idx]);
                }
                tempV[l] = deboor_inplace(u_degree, su, u, Uu, du);
            }
            return project(deboor_inplace(v_degree, sv, v, Uv, tempV));
        }
        std::vector<HPoint> tempV(v_degree + 1); // pathological high degree
        std::vector<HPoint> du(u_degree + 1);
        for (int l = 0; l <= v_degree; ++l) {
            int vcol = sv - v_degree + l;
            for (int k = 0; k <= u_degree; ++k) {
                int urow = su - u_degree + k;
                int idx = urow * nv + vcol;
                du[k] = homog(ctrl[idx], weights.empty() ? 1.0 : weights[idx]);
            }
            tempV[l] = deboor_inplace(u_degree, su, u, Uu, du.data());
        }
        return project(deboor_inplace(v_degree, sv, v, Uv, tempV.data()));
    }
    Vec3 normal(double u, double v) const override {
        return fd_normal(u, v);
    }
    // B-spline UV inversion uses the Greville-seeded, damped, fold-aware inverter (bspline_invert,
    // a port of Rust newton_invert_bspline) — NOT the generic uniform-grid newton_uv, which aliases
    // against folds on coiled/threaded nets and converges onto the wrong fold.
    bool uv(const Vec3 &p, double uhint, double vhint, double &u, double &v) const override;
    void periods(bool &up, double &uper, bool &vp, double &vper) const override {
        double umin, umax, vmin, vmax;
        domain(umin, umax, vmin, vmax);
        up = u_closed;
        vp = v_closed;
        uper = u_closed ? (umax - umin) : 0.0;
        vper = v_closed ? (vmax - vmin) : 0.0;
    }
    // control-net bbox diagonal — characteristic size (BSplineSurface.size)
    double size() const {
        if (ctrl.empty())
            return 1.0;
        Vec3 lo = ctrl[0], hi = ctrl[0];
        for (const Vec3 &p : ctrl) {
            lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
            hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
        }
        return (hi - lo).norm();
    }
    double approx_size() const override {
        return size();
    }
    // loose ≤8-span floor; the perpendicular-sag refinement drives the real density (
    // u_step/v_step BSpline arm — a hard per-knot-span floor explodes on hundreds-of-span coils).
    double u_step(double, double) const override {
        double a = Uu[u_degree], b = Uu[nu];
        int spans = std::min(std::max(nu - u_degree, 1), 8);
        return (b - a) / spans;
    }
    double v_step(double, double) const override {
        double a = Uv[v_degree], b = Uv[nv];
        int spans = std::min(std::max(nv - v_degree, 1), 8);
        return (b - a) / spans;
    }
};

// The surface a file describes, or null when its numbers don't fit together (see valid_bspline_direction) or
// a row of its control points or weights has another length than the first. grid[iu][iv]; `weights` has the
// same shape, and is null for a surface that isn't rational.
inline std::shared_ptr<BSplineSurface>
make_bspline_surface(long u_degree, long v_degree, const std::vector<std::vector<Vec3>> &grid,
                     const std::vector<double> &u_knots, const std::vector<long> &u_mults,
                     const std::vector<double> &v_knots, const std::vector<long> &v_mults,
                     const std::vector<std::vector<double>> *weights, bool u_closed, bool v_closed) {
    const size_t nu = grid.size(), nv = nu ? grid[0].size() : 0;
    if (!valid_bspline_direction(u_degree, nu, u_knots, u_mults, false) ||
        !valid_bspline_direction(v_degree, nv, v_knots, v_mults, false) || (weights && weights->size() != nu))
        return nullptr;
    for (size_t iu = 0; iu < nu; ++iu) // all of them, before nu * nv is taken for their number
        if (grid[iu].size() != nv || (weights && !valid_bspline_weights((*weights)[iu], nv)))
            return nullptr;
    auto s = std::make_shared<BSplineSurface>();
    s->u_degree = (int) u_degree;
    s->v_degree = (int) v_degree;
    s->nu = (int) nu;
    s->nv = (int) nv;
    s->u_closed = u_closed;
    s->v_closed = v_closed;
    s->ctrl.reserve(nu * nv);
    for (const auto &row : grid)
        s->ctrl.insert(s->ctrl.end(), row.begin(), row.end());
    if (weights) {
        s->weights.reserve(nu * nv);
        for (const auto &row : *weights)
            s->weights.insert(s->weights.end(), row.begin(), row.end());
    }
    s->Uu = bspline_detail::expand_knots(u_knots, std::vector<int>(u_mults.begin(), u_mults.end()));
    s->Uv = bspline_detail::expand_knots(v_knots, std::vector<int>(v_mults.begin(), v_mults.end()));
    return s;
}

// One damped Gauss-Newton descent of |S(u,v)-p|^2 from a seed, clamped to the domain.
// Port of Rust geom.rs newton_refine_bspline (30 iters, ±span/4 step clamp, 8-step backtracking
// line search until the residual drops). The damping is what keeps it from ping-ponging across
// tight folds where plain Gauss-Newton overshoots.
inline std::pair<double, double> bspline_refine(const BSplineSurface &b, const Vec3 &p, double su, double sv) {
    double u0, u1, v0, v1;
    b.domain(u0, u1, v0, v1);
    double du_span = std::max(u1 - u0, 1e-12), dv_span = std::max(v1 - v0, 1e-12);
    double u = su, v = sv;
    double hu = du_span * 1e-6, hv = dv_span * 1e-6;
    for (int it = 0; it < 30; ++it) {
        Vec3 f = b.point(u, v) - p;
        Vec3 Su = (b.point(u + hu, v) - b.point(u - hu, v)) * (0.5 / hu);
        Vec3 Sv = (b.point(u, v + hv) - b.point(u, v - hv)) * (0.5 / hv);
        double a11 = Su.dot(Su), a12 = Su.dot(Sv), a22 = Sv.dot(Sv);
        double r1 = -f.dot(Su), r2 = -f.dot(Sv);
        double det = a11 * a22 - a12 * a12;
        if (std::abs(det) < 1e-300)
            break;
        double duu = clampd((r1 * a22 - r2 * a12) / det, -du_span / 4.0, du_span / 4.0);
        double dvv = clampd((a11 * r2 - a12 * r1) / det, -dv_span / 4.0, dv_span / 4.0);
        double d0 = f.dot(f);
        double scale = 1.0, nu_ = u, nv_ = v;
        for (int k = 0; k < 8; ++k) {
            nu_ = clampd(u + duu * scale, u0, u1);
            nv_ = clampd(v + dvv * scale, v0, v1);
            Vec3 d = b.point(nu_, nv_) - p;
            if (d.dot(d) < d0)
                break;
            scale *= 0.5;
        }
        double su_ = nu_ - u, sv_ = nv_ - v;
        u = nu_;
        v = nv_;
        if (std::abs(su_) < 1e-12 * du_span && std::abs(sv_) < 1e-12 * dv_span)
            break;
    }
    return {u, v};
}

// Project p onto a B-spline surface. Port of Rust geom.rs newton_invert_bspline: try the hint first
// (accept only if on-surface within (size*1e-4)^2), else seed at the Greville point of the nearest
// control point + its 12 control-net neighbours (early-out on first on-surface hit), else a
// span-resolution domain scan. Always returns a best-effort (u,v) (true), like Rust.
inline bool bspline_invert(const BSplineSurface &b, const Vec3 &p, double uh, double vh, double &outu, double &outv) {
    auto dist2 = [&](double u, double v) {
        Vec3 d = b.point(u, v) - p;
        return d.dot(d);
    };
    double sz = b.size();
    double tol2 = (sz * 1e-4) * (sz * 1e-4);
    double u0, u1, v0, v1;
    b.domain(u0, u1, v0, v1);

    if (uh == uh && vh == vh) { // finite hint
        auto [ru, rv] = bspline_refine(b, p, uh, vh);
        if (dist2(ru, rv) <= tol2) {
            outu = ru;
            outv = rv;
            return true;
        }
    }
    // nearest control point
    int bi = 0;
    double bd = std::numeric_limits<double>::max();
    for (int i = 0; i < (int) b.ctrl.size(); ++i) {
        Vec3 d = b.ctrl[i] - p;
        double dd = d.dot(d);
        if (dd < bd) {
            bd = dd;
            bi = i;
        }
    }
    long ciu = bi / b.nv, civ = bi % b.nv;
    auto greville = [&](const std::vector<double> &knots, int deg, int i) {
        deg = std::max(deg, 1);
        double s = 0;
        for (int k = i + 1; k <= i + deg; ++k)
            s += knots[k];
        return s / deg;
    };
    static const int OFFS[13][2] = {{0, 0}, {0, 1},   {0, -1}, {1, 0},  {-1, 0}, {0, 2}, {0, -2},
                                    {1, 1}, {-1, -1}, {1, -1}, {-1, 1}, {2, 0},  {-2, 0}};
    double r1u = u0, r1v = v0, best1 = std::numeric_limits<double>::max();
    for (auto &o : OFFS) {
        long iu = std::min(std::max(ciu + o[0], 0L), (long) b.nu - 1);
        long iv = std::min(std::max(civ + o[1], 0L), (long) b.nv - 1);
        double seedu = clampd(greville(b.Uu, b.u_degree, (int) iu), u0, u1);
        double seedv = clampd(greville(b.Uv, b.v_degree, (int) iv), v0, v1);
        auto [ru, rv] = bspline_refine(b, p, seedu, seedv);
        double rd = dist2(ru, rv);
        if (rd < best1) {
            best1 = rd;
            r1u = ru;
            r1v = rv;
        }
        if (best1 <= tol2) {
            outu = r1u;
            outv = r1v;
            return true;
        }
    }
    // span-resolution domain scan (last resort for off-surface rational nets)
    double du_span = std::max(u1 - u0, 1e-12), dv_span = std::max(v1 - v0, 1e-12);
    int nu = std::min(std::max((b.nu - b.u_degree > 0 ? b.nu - b.u_degree : 1) * 2, 4), 128);
    int nv = std::min(std::max((b.nv - b.v_degree > 0 ? b.nv - b.v_degree : 1) * 2, 4), 256);
    double bu = u0, bv = v0, bdd = std::numeric_limits<double>::max();
    for (int i = 0; i <= nu; ++i)
        for (int j = 0; j <= nv; ++j) {
            double uu = u0 + du_span * i / nu, vv = v0 + dv_span * j / nv;
            double d = dist2(uu, vv);
            if (d < bdd) {
                bdd = d;
                bu = uu;
                bv = vv;
            }
        }
    auto [r2u, r2v] = bspline_refine(b, p, bu, bv);
    if (dist2(r2u, r2v) < best1) {
        outu = r2u;
        outv = r2v;
    } else {
        outu = r1u;
        outv = r1v;
    }
    return true;
}

inline bool BSplineSurface::uv(const Vec3 &p, double uhint, double vhint, double &u, double &v) const {
    return bspline_invert(*this, p, uhint, vhint, u, v);
}

// Bounding-box diagonal of a curve sampled over [a,b] (9 points) — Rust geom.rs Curve3::approx_size.
inline double profile_bbox_diag(const Curve &c, double a, double b) {
    Vec3 lo = c.point(a), hi = lo;
    for (int i = 0; i <= 8; ++i) {
        Vec3 p = c.point(a + (b - a) * i / 8.0);
        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
    }
    return (hi - lo).norm();
}

// Surface swept by translating a profile curve along a direction (spec §5 SURF_LIN_EXTRUSION).
// u = the profile curve's own parameter; v = distance along dir in [0, depth].
struct LinearExtrusionSurface : Surface {
    std::shared_ptr<Curve> profile;
    Vec3 dir; // unit
    double depth;
    LinearExtrusionSurface(std::shared_ptr<Curve> c, const Vec3 &d, double dep)
        : profile(c), dir(d.normalized()), depth(dep) {}
    void domain(double &umin, double &umax, double &vmin, double &vmax) const {
        bool per;
        double period;
        profile->range(umin, umax, per, period);
        vmin = 0;
        vmax = depth;
    }
    Vec3 point(double u, double v) const override {
        return profile->point(u) + dir * v;
    }
    Vec3 normal(double u, double v) const override {
        return profile->tangent(u).cross(dir).normalized();
    }
    bool uv(const Vec3 &p, double uhint, double, double &u, double &v) const override {
        double umin, umax, vmin, vmax;
        domain(umin, umax, vmin, vmax);
        // Separable inversion: point(u,v) = profile(u) + dir*v, so for any u the optimal v is the
        // projection dir.(p - profile(u)) and u alone minimizes the residual PERPENDICULAR to dir.
        // Search that 1D problem over the profile's OWN parameter instead of the generic 2D grid
        // (newton_uv): a coarse uniform 12x12 grid aliases against a wiggly B-spline profile domain
        // (e.g. knots ~[45.9,71.3]) and seeds Newton onto the wrong fold -> garbled UV loop -> tess2
        // finds no triangles. A dense profile-parameter seed at the curve's own sampling density,
        // then a 1D Newton on the perpendicular distance, converges to the correct u.
        // v is NOT clamped to [0, depth]: a STEP SURFACE_OF_LINEAR_EXTRUSION is semi-infinite along
        // its axis — the VECTOR magnitude (-> depth) is only a parameter scale, the real extent is set
        // by the trimming face bounds. Clamping to depth pins every boundary point past v=depth onto
        // the v=depth line, collapsing the UV loop (residual == |true_v - depth|) and dropping the face.
        (void) vmin;
        (void) vmax;
        const double tol = 1e-4 * std::max(1.0, approx_size());
        // Coordinates whose squares overflow: no distance can be compared, so there is no place to find.
        u = v = std::numeric_limits<double>::quiet_NaN();
        if (!std::isfinite(tol))
            return false;
        auto accept = [&](double uu) {
            u = uu;
            v = dir.dot(p - profile->point(uu));
            return (point(u, v) - p).norm();
        };
        const double span = umax - umin;
        // Hint first: follow the previous boundary point's branch so consecutive points stay on the
        // same fold of a self-approaching profile. A global rescan per point would let adjacent points
        // snap to different folds, producing a self-intersecting UV loop that tess2 fills BEYOND the
        // true face (triangles extending past its limits). Only rescan when there is no usable hint or
        // the hint doesn't converge (residual > tol), then take the globally-nearest fold.
        if (std::isfinite(uhint) && uhint >= umin && uhint <= umax) {
            if (accept(refine(p, uhint, umin, umax)) < tol)
                return true;
        }
        const int nseed = seed_places(umin, umax);
        double useed = umin, best = perp2(profile->point(umin), p);
        for (int i = 1; i <= nseed; ++i) {
            double uu = umin + span * i / nseed;
            double g = perp2(profile->point(uu), p);
            if (g < best) {
                best = g;
                useed = uu;
            }
        }
        // relative tolerance: the 3D boundary point is chord-discretized off the analytic surface by
        // up to ~deflection, so a strict abs check would spuriously reject good inversions on a curved
        // profile. A truly-off point (wrong fold) misses by O(profile self-approach gap), well above.
        return accept(refine(p, useed, umin, umax)) < tol;
    }
    std::unique_ptr<CloserSearch> closer_search() const override; // for a chain of many curves
    // density floor along the profile (Rust geom.rs Surface::u_step Extrusion arm); v (along dir)
    // is ruled -> INFINITY (base default), matching Rust's `_ => INFINITY` for extrusion v_step.
    double u_step(double, double) const override {
        double umin, umax, vmin, vmax;
        domain(umin, umax, vmin, vmax);
        int spans = std::max(1, profile->discretize_spans(umin, umax));
        return (umax - umin) / spans;
    }
    double approx_size() const override {
        double umin, umax, vmin, vmax;
        domain(umin, umax, vmin, vmax);
        return profile_bbox_diag(*profile, umin, umax) + depth; // Rust curve.approx_size()+dir.len()
    }
    // a circular directrix makes the extrusion u-periodic (Rust u_period = curve.period())
    std::optional<double> u_period() const override {
        double lo, hi;
        bool per;
        double period;
        profile->range(lo, hi, per, period);
        return per ? std::optional<double>(period) : std::nullopt;
    }

private:
    friend class CloserOnProfile;
    // squared distance from p to a point of the profile, PERPENDICULAR to dir
    double perp2(const Vec3 &on_profile, const Vec3 &p) const {
        Vec3 d = on_profile - p;
        double along = dir.dot(d);
        Vec3 perp = d - dir * along;
        return perp.dot(perp);
    }
    // at how many places of the profile uv() looks for the one to start from
    int seed_places(double umin, double umax) const {
        int n = profile->uniform_edge_segments();
        if (n <= 0)
            n = std::max(32, profile->discretize_spans(umin, umax) * 4);
        return n < 32 ? 32 : (n > 2048 ? 2048 : n);
    }
    // damped 1D Newton on perp2 from a seed, clamped to the profile domain
    double refine(const Vec3 &p, double useed, double umin, double umax) const {
        const double span = umax - umin;
        const double h = span * 1e-6 + 1e-12;
        double uu = clampd(useed, umin, umax);
        for (int it = 0; it < 40; ++it) {
            double gm = perp2(profile->point(uu - h), p), gp = perp2(profile->point(uu + h), p),
                   g0 = perp2(profile->point(uu), p);
            double g1 = (gp - gm) * (0.5 / h);          // g'(u)
            double g2 = (gp - 2.0 * g0 + gm) / (h * h); // g''(u)
            if (!(std::abs(g2) > 1e-300))
                break;
            double un = clampd(uu - g1 / g2, umin, umax);
            if (std::isnan(un) || std::abs(un - uu) < span * 1e-12)
                break;
            uu = un;
        }
        return uu;
    }
};

// The place of a point on a pushed chain of many curves, which can have several folds between two of the places where
// LinearExtrusionSurface::uv() looks. This one looks at Curve::search_places() of them. To go through all for each
// point would take a time that grows with the square of the chain's length, so they are in a tree: seen along the
// direction, every node parts the places around it at its own, along the wider side.
class CloserOnProfile : public CloserSearch {
public:
    // How many places a search may look at, on average over the searches so far. Near the profile some ten to forty
    // are enough, but a point as far from all places, such as the middle of a circle, would need every one. Beyond the
    // limit a search finds nothing, and the point is left as uv() left it.
    static constexpr long MOST_LOOKS = 256;

    explicit CloserOnProfile(const LinearExtrusionSurface &surface)
        : s_(surface), tol_(1e-4 * std::max(1.0, surface.approx_size())) {
        double vmin, vmax;
        s_.domain(umin_, umax_, vmin, vmax);
        const Frame f = Frame::from_axis_ref({0, 0, 0}, s_.dir, {1, 0, 0});
        across_[0] = f.x;
        across_[1] = f.y;
        const int n = s_.profile->search_places();
        places_.reserve((size_t) n + 1);
        double step = 0; // the longest from a place to the next
        for (int i = 0; i <= n; ++i) {
            Place at;
            at.u = umin_ + (umax_ - umin_) * i / n;
            at.point = s_.profile->point(at.u);
            at.seen[0] = at.point.dot(across_[0]);
            at.seen[1] = at.point.dot(across_[1]);
            if (!std::isfinite(at.seen[0]) || !std::isfinite(at.seen[1])) // can't be sorted
                continue;
            if (!places_.empty())
                step = std::max(step,
                                std::hypot(at.seen[0] - places_.back().seen[0], at.seen[1] - places_.back().seen[1]));
            places_.push_back(at);
        }
        reach2_ = (2 * step + tol_) * (2 * step + tol_);
        part(0, places_.size());
    }
    bool uv(const Vec3 &p, double &u, double &v) override {
        allowed_ += MOST_LOOKS;
        Nearest found{nullptr, reach2_};
        if (!std::isfinite(p.dot(p)) || !look(0, places_.size(), p, found) || !found.at)
            return false;
        const double uu = s_.refine(p, found.at->u, umin_, umax_);
        const double vv = s_.dir.dot(p - s_.profile->point(uu));
        if (!((s_.point(uu, vv) - p).norm() < tol_))
            return false;
        u = uu;
        v = vv;
        return true;
    }
    long looks() const { // at places, in all searches together
        return looks_;
    }

private:
    struct Place {
        double u = 0;
        Vec3 point;
        double seen[2] = {0, 0};
        int axis = 0; // that its node parts
    };
    struct Nearest {
        const Place *at = nullptr;
        double d2 = 0;
    };
    // The node of [from, to) is its middle, with the smaller places before it and the larger ones after it.
    void part(size_t from, size_t to) {
        if (to - from < 2)
            return;
        double lo[2], hi[2];
        for (int k = 0; k < 2; ++k) {
            lo[k] = hi[k] = places_[from].seen[k];
            for (size_t i = from + 1; i < to; ++i) {
                lo[k] = std::min(lo[k], places_[i].seen[k]);
                hi[k] = std::max(hi[k], places_[i].seen[k]);
            }
        }
        const int axis = hi[1] - lo[1] > hi[0] - lo[0] ? 1 : 0;
        const size_t mid = from + (to - from) / 2;
        const auto at = places_.begin();
        std::nth_element(at + (std::ptrdiff_t) from, at + (std::ptrdiff_t) mid, at + (std::ptrdiff_t) to,
                         [axis](const Place &a, const Place &b) { return a.seen[axis] < b.seen[axis]; });
        places_[mid].axis = axis;
        part(from, mid);
        part(mid + 1, to);
    }
    // The nearest place, and of several the first on the profile. False at the limit.
    bool look(size_t from, size_t to, const Vec3 &p, Nearest &best) {
        if (from >= to)
            return true;
        if (looks_ >= allowed_)
            return false;
        ++looks_;
        const size_t mid = from + (to - from) / 2;
        const Place &at = places_[mid];
        const double d2 = s_.perp2(at.point, p);
        if (d2 < best.d2 || (best.at && d2 == best.d2 && at.u < best.at->u)) {
            best.at = &at;
            best.d2 = d2;
        }
        const double past = p.dot(across_[at.axis]) - at.seen[at.axis];
        const bool before = past < 0;
        if (!(before ? look(from, mid, p, best) : look(mid + 1, to, p, best)))
            return false;
        const double least = std::max(0.0, std::abs(past) - 1e-9 * tol_); // to the other side, less the rounding
        if (least * least > best.d2)
            return true;
        return before ? look(mid + 1, to, p, best) : look(from, mid, p, best);
    }

    const LinearExtrusionSurface &s_;
    double tol_, umin_ = 0, umax_ = 1;
    // A point further than this (squared) from every place is not on the profile: between two places it would have to
    // go four times as far as the longest step. Most points beside the surface end here.
    double reach2_ = 0;
    Vec3 across_[2];
    std::vector<Place> places_;
    long looks_ = 0, allowed_ = 0;
};

inline std::unique_ptr<CloserSearch> LinearExtrusionSurface::closer_search() const {
    double umin, umax, vmin, vmax;
    domain(umin, umax, vmin, vmax);
    if (profile->search_places() <= seed_places(umin, umax) || !std::isfinite(approx_size()))
        return nullptr;
    return std::make_unique<CloserOnProfile>(*this);
}

// Surface swept by revolving a profile curve about an axis (spec §5 SURF_REVOLUTION).
// u = revolution angle [0,2pi) (periodic); v = the profile curve's own parameter.
struct RevolutionSurface : Surface {
    std::shared_ptr<Curve> profile;
    Vec3 axis_loc, axis_dir; // axis_dir unit
    RevolutionSurface(std::shared_ptr<Curve> c, const Vec3 &loc, const Vec3 &dir)
        : profile(c), axis_loc(loc), axis_dir(dir.normalized()) {}
    void domain(double &umin, double &umax, double &vmin, double &vmax) const {
        umin = 0;
        umax = TWO_PI;
        bool per;
        double period;
        profile->range(vmin, vmax, per, period);
    }
    Vec3 rotate(const Vec3 &pt, double ang) const {
        Vec3 rel = pt - axis_loc;
        Vec3 par = axis_dir * axis_dir.dot(rel);
        Vec3 perp = rel - par;
        Vec3 rotated = par + perp * std::cos(ang) + axis_dir.cross(perp) * std::sin(ang);
        return axis_loc + rotated;
    }
    Vec3 point(double u, double v) const override {
        return rotate(profile->point(v), u);
    }
    Vec3 normal(double u, double v) const override {
        return fd_normal(u, v);
    }
    bool uv(const Vec3 &p, double uhint, double vhint, double &u, double &v) const override {
        double umin, umax, vmin, vmax;
        domain(umin, umax, vmin, vmax);
        (void) vhint;
        // Decoupled seed. The point's AXIAL position and RADIUS about the axis are invariant under
        // the revolution, so v depends only on those — recover it by a 1D scan of the profile,
        // independent of u; then u is simply the azimuth of p relative to profile(v) about the axis.
        // The generic newton_uv's uniform 2D grid seed aliases against a wiggly high-degree profile
        // (measured: 91% inversion failures on a degree-5 revolution -> a garbage UV boundary and
        // holes in the tessellated face), so seed this way and only then Newton-refine.
        Vec3 relp = p - axis_loc;
        const double axial_p = axis_dir.dot(relp);
        const Vec3 perp_p = relp - axis_dir * axial_p;
        const double rad_p = perp_p.norm();
        double bestv = vmin, bestd = 1e300;
        const int NV = 128;
        for (int j = 0; j <= NV; ++j) {
            double vv = vmin + (vmax - vmin) * j / NV;
            Vec3 c = profile->point(vv) - axis_loc;
            double ax = axis_dir.dot(c);
            double rd = (c - axis_dir * ax).norm();
            double d = (ax - axial_p) * (ax - axial_p) + (rd - rad_p) * (rd - rad_p);
            if (d < bestd) {
                bestd = d;
                bestv = vv;
            }
        }
        // u is the azimuth of p relative to profile(bestv) about the axis — compute it directly from
        // geometry. Do NOT seed u from the caller's uhint: on a face where earlier points fail to
        // invert, the boundary loop's failure handler pins their u to the predecessor's, so the hint
        // is a poisoned 0 that drags Newton into a v-boundary divergence.
        double useed = 0.0;
        Vec3 pc = profile->point(bestv) - axis_loc;
        Vec3 perp_c = pc - axis_dir * axis_dir.dot(pc);
        if (perp_c.norm() > 1e-9 && rad_p > 1e-9) {
            Vec3 a = perp_c.normalized(), b = perp_p.normalized();
            double ang = std::atan2(axis_dir.dot(a.cross(b)), clampd(a.dot(b), -1.0, 1.0));
            useed = ang < 0 ? ang + TWO_PI : ang;
        } else if (uhint == uhint && uhint >= umin && uhint <= umax) {
            useed = uhint; // p sits on the axis (radius ~0): azimuth is undefined, fall back to the hint
        }
        newton_uv(*this, p, umin, umax, vmin, vmax, useed, bestv, u, v);
        // Accept on a SCALE-RELATIVE residual, not newton_uv's absolute 1e-6 mm (a nanometre tolerance
        // that a geometrically perfect inversion on a ~100 mm surface still "fails"). A finite-difference
        // Jacobian over a wiggly high-degree profile converges to ~1e-5 of the surface radius; a genuine
        // off-surface point is ~1e-1. Rejecting the former made the boundary loop's failure handler
        // collapse ~90% of points onto their predecessor and tore holes in the face.
        const double scale = std::max(relp.norm(), 1.0);
        return (point(u, v) - p).norm() < 1e-3 * scale;
    }
    void periods(bool &up, double &uper, bool &vp, double &vper) const override {
        up = true;
        uper = TWO_PI;
        vp = false;
        vper = 0;
    }
    // Rust geom.rs Surface::u_step/v_step Revolution arms: u density from the largest radius along
    // the profile (angle_step), v density from the profile's own span count.
    double u_step(double defl, double ma) const override {
        double umin, umax, vmin, vmax;
        domain(umin, umax, vmin, vmax);
        double rmax = 1e-9;
        for (int i = 0; i <= 16; ++i) {
            Vec3 c = profile->point(vmin + (vmax - vmin) * i / 16.0) - axis_loc;
            Vec3 perp = c - axis_dir * axis_dir.dot(c);
            rmax = std::max(rmax, perp.norm());
        }
        return angle_step(rmax, defl, ma);
    }
    double v_step(double, double) const override {
        double umin, umax, vmin, vmax;
        domain(umin, umax, vmin, vmax);
        int spans = std::max(1, profile->discretize_spans(vmin, vmax));
        return (vmax - vmin) / spans;
    }
    double approx_size() const override {
        double umin, umax, vmin, vmax;
        domain(umin, umax, vmin, vmax);
        return profile_bbox_diag(*profile, vmin, vmax) * 2.0; // Rust curve.approx_size()*2
    }
};

// The stretch of a hyperbola or a parabola from a to b as a spline of degree 2, which is that very curve. None for
// another curve, or one without a length. Each middle control point is where the tangents at the ends of its piece
// meet. A hyperbola is in several pieces of the same range: in a single long one the weight of the middle is so large
// that nearly all of the parameter is at the tip, and who steps along it evenly misses the sides.
inline std::optional<BSplineCurve> conic_as_spline(const Curve *c, const Vec3 &a, const Vec3 &b) {
    if (!((b - a).norm() > 0))
        return std::nullopt;
    if (const auto *p = dynamic_cast<const ParabolaCurve *>(c)) {
        const double from = p->param(a), to = p->param(b);
        const Vec3 middle = p->f.to_world(p->fd * from * to, p->fd * (from + to), 0.0);
        return BSplineCurve(2, {a, middle, b}, {0, 1}, {3, 3}, {}, false);
    }
    const auto *h = dynamic_cast<const HyperbolaCurve *>(c);
    if (!h)
        return std::nullopt;
    const double from = h->param(a), range = h->param(b) - from;
    if (!std::isfinite(range) || range == 0)
        return std::nullopt;
    const int pieces = static_cast<int>(clampd(std::ceil(std::abs(range)), 1, 64));
    const double weight = std::cosh(0.5 * range / pieces);
    std::vector<Vec3> ctrl{a};
    std::vector<double> knots{0}, weights{1};
    std::vector<int> mults{3};
    for (int i = 0; i < pieces; ++i) {
        const double at = from + range * (i + 0.5) / pieces;
        ctrl.push_back(h->f.to_world(h->sa * std::cosh(at) / weight, h->si * std::sinh(at) / weight, 0.0));
        ctrl.push_back(i + 1 < pieces ? h->point(from + range * (i + 1) / pieces) : b);
        weights.insert(weights.end(), {weight, 1});
        knots.push_back(i + 1);
        mults.push_back(i + 1 < pieces ? 2 : 3);
    }
    return BSplineCurve(2, std::move(ctrl), knots, mults, std::move(weights), false);
}

} // namespace adacpp::ngeom
