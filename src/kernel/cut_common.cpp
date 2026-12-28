#include "cut_common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

#include "../geom/neutral/ngeom_boolean.h"

namespace adacpp::kernel {

using ngeom::TessMesh;
using ngeom::Vec3;
using Code = Error::Code;

Error check_input(const Solid &s) {
    if (s.pieces.empty())
        return {Code::BadInput, "an operand without a piece"};
    Error e;
    for_each_face(s, [&](const auto &f) {
        if (!f || !f->surface || std::any_of(f->bounds.begin(), f->bounds.end(), [](auto &b) { return !b.loop; }))
            e = {Code::BadInput, "a face without a surface or with an unread boundary"};
    });
    for (const Piece &p : s.pieces)
        if (p.outer.empty())
            e = {Code::BadInput, "a piece without an outer shell"};
    return e;
}

Outcome<double> tolerance_for(const Solid &s, double tolerance) {
    if (tolerance > 0 && std::isfinite(tolerance))
        return tolerance;
    if (tolerance != 0)
        return Error{Code::BadInput, "the tolerance has to be a length above 0"};
    const double size = box_of(s).size();
    if (!(size > 0) || !std::isfinite(size))
        return Error{Code::BadInput, "no tolerance given, and the solid's size isn't known"};
    return 1e-6 * size;
}

Vec3 origin_for(const Box &box) {
    const auto along = [](double low, double high) {
        const double size = high - low;
        // Nearer than this a coordinate can have digits that its distance from the middle has no room for.
        if (!std::isfinite(size) || !(std::min(std::abs(low), std::abs(high)) > size) || low * high < 0)
            return 0.0;
        const double middle = low + size / 2;
        const double step = std::exp2(std::ilogb(std::max(size, std::abs(middle) * 0x1p-20)) - 2);
        return std::round(middle / step) * step;
    };
    return {along(box.low.x, box.high.x), along(box.low.y, box.high.y), along(box.low.z, box.high.z)};
}

Solid brought(const Solid &s, const Vec3 &by) {
    return by.x == 0 && by.y == 0 && by.z == 0 ? s : moved(s, by);
}

Op partner(Op op) {
    return op == Op::Intersection ? Op::Difference : Op::Intersection;
}

Error check_volumes(Op op, const Volumes &v, const Limits &limits, double &error) {
    const double sum = op == Op::Union ? v.a + v.b : v.a, smaller = std::min(v.a, v.b);
    const double off = std::abs(v.result + v.partner - sum);
    error = off / smaller;
    const double limit = std::max(limits.of_smaller * smaller, limits.of_sum * sum);
    if (off <= limit && v.result >= -limit && v.partner >= -limit)
        return {};
    char text[120];
    std::snprintf(text, sizeof text, "the volumes don't add up: off by %.3g of the smaller operand", error);
    return {Code::CheckFailed, text};
}

double mesh_volume(const TessMesh &m) {
    const auto at = [&](size_t i) {
        const float *p = &m.positions[3 * size_t(m.indices[i])];
        return Vec3{p[0], p[1], p[2]};
    };
    double six = 0;
    for (size_t t = 0; t + 2 < m.indices.size(); t += 3)
        six += at(t).dot(at(t + 1).cross(at(t + 2)));
    return six / 6;
}

Vec3 point_on(const Solid &s) {
    for (const ngeom::FaceBoundN &b : s.pieces.front().outer.front()->bounds)
        if (!b.loop->polygon.empty() || !b.loop->edges.empty())
            return b.loop->is_poly ? b.loop->polygon.front() : b.loop->edges.front().start;
    return s.pieces.front().outer.front()->surface->point(0, 0); // a whole sphere or torus
}

namespace {
thread_local size_t made = 0;
}
size_t meshes_made() {
    return made;
}

namespace {
// A face that is straight in one direction needs no points inside: those of its boundary hold it to the angle. The
// mesher would put a square grid there, forty times the triangles on a long cylinder.
bool straight(const ngeom::FaceSurfaceN &f) {
    const ngeom::Surface *on = f.surface.get();
    return dynamic_cast<const ngeom::PlaneSurface *>(on) || dynamic_cast<const ngeom::CylinderSurface *>(on) ||
           dynamic_cast<const ngeom::ConeSurface *>(on);
}
} // namespace

Part::Part(const Solid &s, const Vec3 &about, ngeom::TessParams params) : origin(about) {
    ++made;
    constexpr double SMALL = 1e-4, HALF_DIGIT = 0x1p-24, FAR = std::numeric_limits<double>::infinity();
    params.track = ngeom::TessTrack::Cdt;          // neighbours meet in the same points: a cut needs closed meshes
    ngeom::tls_model_scale() = params.model_scale; // as tessellate_doc sets it
    bool whole = true;
    double furthest = 0, smallest = FAR;
    low = {FAR, FAR, FAR};
    high = low * -1.0;
    const auto widen = [](Vec3 &lo, Vec3 &hi, const Vec3 &p) {
        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
    };
    for (const Piece &piece : moved(s, origin * -1.0).pieces) {
        size_t i = mesh.positions.size();
        for_each_face(Solid{{piece}}, [&](const auto &f) {
            params.cdt.grid_steiner = !straight(*f);
            whole = whole && tessellate_face(*f, params, mesh);
        });
        Vec3 lo{FAR, FAR, FAR}, hi = lo * -1.0;
        for (; i < mesh.positions.size(); i += 3)
            widen(lo, hi, {mesh.positions[i], mesh.positions[i + 1], mesh.positions[i + 2]});
        for (const double x : {lo.x, lo.y, lo.z, hi.x, hi.y, hi.z})
            furthest = std::max(furthest, std::abs(x));
        smallest = std::min(smallest, (hi - lo).norm());
        widen(low, high, lo + origin);
        widen(low, high, hi + origin);
    }
    if (!whole)
        mesh = {};
    volume = mesh_volume(mesh);
    precise = furthest * HALF_DIGIT <= SMALL * smallest;
}

double cut_meshes(Op op, const TessMesh &a, const TessMesh &b, TessMesh &out) {
    const int code = op == Op::Union ? 1 : op == Op::Intersection ? 2 : 0;
    return ngeom::mesh_boolean(code, a, b, out) ? mesh_volume(out) : 0.0;
}

bool closed(const Part &p, TessMesh &same) {
    if (p.mesh.indices.empty())
        return false;
    const float size = static_cast<float>((p.high - p.low).norm()),
                at = static_cast<float>(p.high.x - p.origin.x) + size;
    TessMesh beside;
    beside.positions = {at, 0, 0, at + size, 0, 0, at, size, 0, at, 0, size};
    beside.normals.assign(12, 0.0f);
    beside.indices = {0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3};
    return cut_meshes(Op::Difference, p.mesh, beside, same) > 0;
}

bool may_be_hollow(const Solid &s) {
    bool hollow = false;
    for_each_face(s, [&](const auto &f) {
        const ngeom::Surface *on = f->surface.get();
        const bool round = on->is_quadric() && !dynamic_cast<const ngeom::TorusSurface *>(on);
        hollow = hollow || !(dynamic_cast<const ngeom::PlaneSurface *>(on) || (round && f->same_sense));
    });
    return hollow;
}

} // namespace adacpp::kernel
