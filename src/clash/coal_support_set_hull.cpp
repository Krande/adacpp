// adacpp's definition of coal::details::computeSupportSetConvexHull -- the 2D convex hull of a support
// set, which coal's contact patch clips the two shapes' support sets with. cmake/deps_coal.cmake
// renames coal v3.0.4's own definition out of the way, so this one is what every coal call links.
//
// WHY. coal's routine is a Graham scan pivoting on the cloud's lowest-y point, the first one found on
// a tie, and sorting the rest by their angle about it with a comparator that calls two points
// "collinear" within 1e-12 and orders those by distance. When three or more support points share the
// lowest y -- extra vertices along a straight edge of a flat face, as a tessellated CAD face often
// has -- the pivot can be one in the MIDDLE of that edge. The edge points on either side of it are
// then at angles 0 and pi, the comparator calls them collinear and interleaves them by distance, and
// the order is no longer a strict weak ordering, so std::stable_sort may return anything. The scan
// then walks a polygon that is not the hull: the contact patch clipped with it comes out too small,
// self-overlapping or empty, and WHICH vertex order gives which wrong patch depends on the input's
// vertex order and on the standard library (MSVC, libstdc++ and libc++ each resolve it their own way).
//
// HOW. Andrew's monotone chain: a lexicographic (x, y) sort is a strict weak ordering for any input,
// no pivot is involved, and a turn is kept only when it is strictly left by coal's own tolerance (the
// 1e-12 its scan used), so collinear and repeated points are dropped exactly as coal meant to. The
// hull is counter-clockwise, as coal's clipping expects.
//
// PARITY. Where coal's scan is right -- its pivot is a corner of the hull -- this returns exactly what
// it returned: the same points (copies, no arithmetic), the same counter-clockwise order, started at
// the same point (coal's pivot). Only where that pivot is not a corner does the answer differ, and
// there it starts at the hull's lowest-y, then lowest-x, corner -- the same for every vertex order.
// Fewer than three points are passed through as coal does.

#include <algorithm>
#include <cstddef>

#include <coal/narrowphase/support_functions.h>

namespace coal {
namespace details {

namespace {

CoalScalar turn(const Vec2s &o, const Vec2s &a, const Vec2s &b) {
    return (a(0) - o(0)) * (b(1) - o(1)) - (a(1) - o(1)) * (b(0) - o(0));
}

} // namespace

void computeSupportSetConvexHull(SupportSet::Polygon &cloud, SupportSet::Polygon &cvx_hull) {
    cvx_hull.clear();
    if (cloud.size() <= 2) {
        // A point or a segment: nothing to order.
        cvx_hull.assign(cloud.begin(), cloud.end());
        return;
    }

    // coal's pivot: the first point with the lowest y.
    std::size_t pivot = 0;
    for (std::size_t i = 1; i < cloud.size(); ++i)
        if (cloud[i](1) < cloud[pivot](1))
            pivot = i;
    const Vec2s start = cloud[pivot];

    std::sort(cloud.begin(), cloud.end(),
              [](const Vec2s &a, const Vec2s &b) { return a(0) < b(0) || (a(0) == b(0) && a(1) < b(1)); });

    // Lower chain left to right, upper chain right to left, popping every turn that is not strictly
    // left (coal's isRightSided threshold): collinear and repeated points never stay.
    const CoalScalar eps = Eigen::NumTraits<CoalScalar>::dummy_precision();
    SupportSet::Polygon hull;
    hull.reserve(2 * cloud.size());
    for (const Vec2s &p : cloud) {
        while (hull.size() >= 2 && turn(hull[hull.size() - 2], hull.back(), p) <= eps)
            hull.pop_back();
        hull.push_back(p);
    }
    const std::size_t lower = hull.size() + 1;
    for (std::size_t i = cloud.size() - 1; i-- > 0;) {
        const Vec2s &p = cloud[i];
        while (hull.size() >= lower && turn(hull[hull.size() - 2], hull.back(), p) <= eps)
            hull.pop_back();
        hull.push_back(p);
    }
    hull.pop_back(); // the first point again

    if (hull.size() < 3) {
        // Collinear: the segment between the extreme points, or one point if they coincide.
        cvx_hull.push_back(cloud.front());
        if ((cloud.back() - cloud.front()).squaredNorm() > Eigen::NumTraits<CoalScalar>::epsilon())
            cvx_hull.push_back(cloud.back());
        return;
    }

    // Start where coal's scan started when its pivot is a corner; otherwise at the lowest-y, then
    // lowest-x, corner.
    std::size_t first = hull.size();
    for (std::size_t i = 0; i < hull.size() && first == hull.size(); ++i)
        if (hull[i] == start)
            first = i;
    if (first == hull.size()) {
        first = 0;
        for (std::size_t i = 1; i < hull.size(); ++i)
            if (hull[i](1) < hull[first](1) || (hull[i](1) == hull[first](1) && hull[i](0) < hull[first](0)))
                first = i;
    }
    cvx_hull.assign(hull.begin() + static_cast<std::ptrdiff_t>(first), hull.end());
    cvx_hull.insert(cvx_hull.end(), hull.begin(), hull.begin() + static_cast<std::ptrdiff_t>(first));
}

} // namespace details
} // namespace coal
