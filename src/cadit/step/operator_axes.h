#pragma once
// The axes of a cartesian transformation operator, which STEP and IFC define alike.

#include <array>

#include "../../cad/ifc_transform.h" // TOLERANCE
#include "../../geom/neutral/ngeom_math.h"

namespace adacpp::step {

// base_axis (IfcBaseAxis), with first_proj_axis and second_proj_axis: square unit axes from those an operator gives
// (null: left out). Axis3 is kept, Axis1 made square to it, and Axis2 only says to which side y points. A given axis
// that lies in the others leaves an axis without length, which flattens. The schema leaves a default open that does so:
// y completes a right-handed system then.
inline std::array<ngeom::Vec3, 3> operator_axes(const ngeom::Vec3 *axis1, const ngeom::Vec3 *axis2,
                                                const ngeom::Vec3 *axis3, bool flat) {
    using ngeom::Vec3;
    const auto unit = [](const Vec3 &v, double least = 1e-12) {
        const double n = v.norm();
        return n > least ? Vec3{v.x / n, v.y / n, v.z / n} : Vec3{};
    };
    constexpr double BESIDE = 1e-9; // the sine below which ifc_transform::split() calls two axes one
    const auto across = [](const Vec3 &v, const Vec3 &axis) { return v - axis * axis.dot(v); };
    const Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
    if (flat && !axis1 && axis2) {
        const Vec3 y = unit(across(*axis2, Z));
        return {y.cross(Z), y, Z};
    }
    const Vec3 z = axis3 && !flat ? unit(*axis3) : Z;
    Vec3 x = axis1 ? unit(across(unit(*axis1), z), BESIDE) : unit(across(X, z), ifc_transform::TOLERANCE);
    if (!axis1 && x.norm() == 0)
        x = unit(across(Y, z));
    const Vec3 right = z.cross(x);
    if (flat)
        return {x, axis2 && axis2->dot(right) < 0 ? right * -1.0 : right, z};
    if (axis2)
        return {x, unit(across(across(unit(*axis2), z), x), BESIDE), z};
    const Vec3 y = unit(across(across(Y, z), x), ifc_transform::TOLERANCE);
    return {x, y.norm() > 0 ? y : right, z};
}

} // namespace adacpp::step
