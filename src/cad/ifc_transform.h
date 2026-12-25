// A 4x4 matrix as IFC can hold it. An IfcLocalPlacement is a right-handed rotation and a move, nothing else; a
// scale or a mirror goes into the IfcCartesianTransformationOperator3D of an IfcMappedItem. split() takes a matrix
// apart into those two, operator_of() and write_operator() state the second one. Every IFC writer uses these.
//
// Matrices are column-major with the bottom row 0 0 0 1. Dep-free (stdlib only).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <string>

namespace adacpp::ifc_transform {

using Mat4 = std::array<double, 16>;

// How far a column's length may be from 1 (or from another column's), and the cosine between two columns from 0,
// before it counts. Float32 rounding leaves about 1e-7, a product of several such matrices or numbers written with six
// decimals about 1e-6; ten times that is still no scale anyone states. What is ignored moves a point by at most 1e-5 of
// its distance from the origin of the body.
inline constexpr double TOLERANCE = 1e-5;

enum class Fit {
    Rigid,      //!< a rotation and a move, up to TOLERANCE: a placement holds it
    Scaled,     //!< and scales along its own axes, one of them possibly mirrored: an operator holds the rest
    Sheared,    //!< axes that are not square to each other: neither holds it
    Degenerate, //!< a flattened or a not finite matrix
};

struct Split {
    Mat4 rigid; //!< for the IfcLocalPlacement
    Mat4 rest;  //!< rigid * rest = the matrix; the identity when Fit::Rigid
    Fit fit = Fit::Rigid;
    //! Whether a body under the matrix can be written: its rest is nothing, or an operator holds it.
    bool holds_body() const {
        return fit == Fit::Rigid || fit == Fit::Scaled;
    }
};

inline double column_dot(const Mat4 &m, int a, int b) {
    return m[a * 4] * m[b * 4] + m[a * 4 + 1] * m[b * 4 + 1] + m[a * 4 + 2] * m[b * 4 + 2];
}

// The point `p` moved by `m`.
inline std::array<double, 3> apply(const Mat4 &m, const std::array<double, 3> &p) {
    return {m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12], m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
            m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14]};
}

// The rigid part keeps the matrix' z and x, as IfcAxis2Placement3D does (its y is always z cross x). A matrix that is
// rigid up to TOLERANCE is returned as it is.
inline Split split(const Mat4 &m) {
    static constexpr Mat4 I = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    Split s{I, I, Fit::Degenerate};
    for (double v : m)
        if (!std::isfinite(v))
            return s;
    for (int k = 12; k < 15; ++k)
        s.rigid[k] = m[k];
    std::array<double, 3> len{};
    for (int c = 0; c < 3; ++c) {
        len[c] = std::sqrt(column_dot(m, c, c));
        if (!(len[c] > 1e-12))
            return s;
    }
    std::array<double, 3> x{}, z{};
    const double along = column_dot(m, 0, 2) / (len[2] * len[2]);
    for (int k = 0; k < 3; ++k) {
        z[k] = m[8 + k] / len[2];
        x[k] = m[k] - along * m[8 + k];
    }
    const double lx = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
    if (!(lx > 1e-9 * len[0]))
        return s;
    for (double &v : x)
        v /= lx;
    const std::array<double, 3> y{z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]};
    const double height = y[0] * m[4] + y[1] * m[5] + y[2] * m[6]; // of the second column over the x-z plane
    if (!(std::fabs(height) > 1e-9 * len[1]))
        return s;

    auto square = [&](int a, int b) { return std::fabs(column_dot(m, a, b)) <= TOLERANCE * len[a] * len[b]; };
    const bool orthogonal = square(0, 1) && square(1, 2) && square(0, 2);
    auto unit = [](double l) { return std::fabs(l - 1.0) <= TOLERANCE; };
    if (orthogonal && height > 0 && unit(len[0]) && unit(len[1]) && unit(len[2]))
        return {m, I, Fit::Rigid};
    for (int k = 0; k < 3; ++k) {
        s.rigid[k] = x[k];
        s.rigid[4 + k] = y[k];
        s.rigid[8 + k] = z[k];
    }
    if (orthogonal) {
        s.rest[0] = len[0];
        s.rest[5] = height > 0 ? len[1] : -len[1];
        s.rest[10] = len[2];
        s.fit = Fit::Scaled;
        return s;
    }
    for (int c = 0; c < 3; ++c)
        for (int r = 0; r < 3; ++r)
            s.rest[c * 4 + r] = column_dot({s.rigid[r * 4], s.rigid[r * 4 + 1], s.rigid[r * 4 + 2], 0, m[c * 4],
                                            m[c * 4 + 1], m[c * 4 + 2], 0, 0, 0, 0, 0, 0, 0, 0, 1},
                                           0, 1);
    s.fit = Fit::Sheared;
    return s;
}

// Whether the rest of a split changes sizes, and does not only mirror.
inline bool resizes(const Mat4 &rest) {
    for (int c = 0; c < 3; ++c)
        if (std::fabs(std::sqrt(column_dot(rest, c, c)) - 1.0) > TOLERANCE)
            return true;
    return false;
}

// An IfcCartesianTransformationOperator3D: unit axes (left-handed for a mirror), a move, a scale per axis.
template <class T> struct Operator {
    std::array<std::array<T, 3>, 3> axes{};
    std::array<T, 3> origin{}, scales{};
    bool uniform = true; //!< one Scale; else ...3DnonUniform
};

// `m` as an operator; false when none holds it (its axes are not square to each other, one has no length, or a value
// is not finite). `separate`: a scale for each axis, equal or not. T is the type the matrix came in, which the
// written digits depend on.
template <class T> bool operator_of(const std::array<T, 16> &m, Operator<T> &op, bool separate = false) {
    Mat4 d{};
    for (int k = 0; k < 16; ++k)
        d[k] = m[k];
    if (!split(d).holds_body())
        return false;
    for (int c = 0; c < 3; ++c) {
        const T *a = &m[c * 4];
        op.scales[c] = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
        op.origin[c] = m[12 + c];
    }
    auto same = [&](T s) { return std::fabs((double) s / op.scales[0] - 1.0) <= TOLERANCE; };
    op.uniform = !separate && same(op.scales[1]) && same(op.scales[2]);
    for (int c = 0; c < 3; ++c)
        for (int k = 0; k < 3; ++k)
            op.axes[c][k] = m[c * 4 + k] / op.scales[op.uniform ? 0 : c];
    return true;
}

// Writes `op` through `entity` (an entity's text -> its id) with `real` for its numbers; returns its id.
template <class T, class Entity, class Real> long write_operator(Entity &&entity, Real &&real, const Operator<T> &op) {
    auto triple = [&](const char *cls, const std::array<T, 3> &v) {
        return "#" + std::to_string(
                         entity(std::string(cls) + "((" + real(v[0]) + "," + real(v[1]) + "," + real(v[2]) + "))"));
    };
    const std::string x = triple("IfcDirection", op.axes[0]), y = triple("IfcDirection", op.axes[1]),
                      z = triple("IfcDirection", op.axes[2]), o = triple("IfcCartesianPoint", op.origin);
    const std::string args = "(" + x + "," + y + "," + o + "," + real(op.scales[0]) + "," + z;
    if (op.uniform)
        return entity("IfcCartesianTransformationOperator3D" + args + ")");
    return entity("IfcCartesianTransformationOperator3DnonUniform" + args + "," + real(op.scales[1]) + "," +
                  real(op.scales[2]) + ")");
}

} // namespace adacpp::ifc_transform
