#include "cut.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <optional>

#include "../geom/neutral/ngeom_boolean.h"

namespace adacpp::kernel {

using ngeom::TessMesh;
using ngeom::Vec3;

namespace {

using Code = Error::Code;

// The operation whose volume tells what `op` should have.
Op partner(Op op) {
    return op == Op::Intersection ? Op::Difference : Op::Intersection;
}

struct Volumes {
    double a, b, result, partner;
};

// How far the volumes may be from adding up.
struct Limits {
    double of_smaller; // as a part of the smaller operand
    double of_sum;     // or of what they add up to, for a small operand beside a large one
};
constexpr Limits EXACT{1e-4, 1e-7}, MESH{1e-2, 1e-4};

Error check(Op op, const Volumes &v, const Limits &limits, CutResult &r) {
    const double sum = op == Op::Union ? v.a + v.b : v.a, smaller = std::min(v.a, v.b);
    const double off = std::abs(v.result + v.partner - sum);
    r.volume = v.result;
    r.volume_error = off / smaller;
    const double limit = std::max(limits.of_smaller * smaller, limits.of_sum * sum);
    if (off <= limit && v.result >= -limit && v.partner >= -limit)
        return {};
    char text[120];
    std::snprintf(text, sizeof text, "the volumes don't add up: off by %.3g of the smaller operand", r.volume_error);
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

// A solid's triangles about `origin`.
struct Part {
    Vec3 origin;
    TessMesh mesh; // empty if a face gives no triangles, which leaves a hole
    double volume = 0;
    Vec3 low, high;       // its box, in the solid's own place
    bool precise = false; // single precision about `origin` holds each piece to a small part of its size

    Part(const Solid &s, const Vec3 &about, ngeom::TessParams params) : origin(about) {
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
            for_each_face(Solid{{piece}}, [&](const auto &f) { whole = whole && tessellate_face(*f, params, mesh); });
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
};

// The volume, 0 for a result that is empty or could not be made: mesh_boolean doesn't tell them apart.
double cut_meshes(Op op, const TessMesh &a, const TessMesh &b, TessMesh &out) {
    const int code = op == Op::Union ? 1 : op == Op::Intersection ? 2 : 0;
    return ngeom::mesh_boolean(code, a, b, out) ? mesh_volume(out) : 0.0;
}

// Whether the mesh has no gaps, in the only way there is to ask: it can be cut, by something beside it.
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

// Both operands' meshes: about one origin if single precision can hold both there, else each about its own.
struct Meshes {
    Part a, b;
    bool apart;    // by more than the tolerance
    bool together; // `joint_a` and b.mesh are about the same origin, and precise
    std::optional<Part> moved_a;

    Meshes(const Solid &sa, const Solid &sb, const CutOptions &o)
        : a(sa, point_on(sa), o.mesh), b(sb, a.origin, o.mesh) {
        if (!b.precise) { // a small one far from a's origin, or the larger one's: about its own then
            b = Part(sb, point_on(sb), o.mesh);
            moved_a.emplace(sa, b.origin, o.mesh);
        }
        together = joint_a().precise && b.precise;
        const Vec3 gap = b.low - a.high, other = a.low - b.high;
        apart = std::max({gap.x, gap.y, gap.z, other.x, other.y, other.z}) > o.tolerance;
    }
    const Part &joint_a() const {
        return moved_a ? *moved_a : a;
    }
    double cut(Op op, TessMesh &out) const {
        return cut_meshes(op, joint_a().mesh, b.mesh, out);
    }
};

// Whether `volume`, which a kernel says `s` has, is that of its mesh. A mesh with facets of up to 20 degrees is off by
// some 2 % on a cylinder and 4 % on a sphere, a thin shell's by many times that. But a quarter of the angle leaves
// a sixteenth of it, and of a wrong volume all. A mesh with gaps or without the precision can't tell.
bool volume_is(double volume, const Solid &s, const Part &mesh, ngeom::TessParams params) {
    constexpr double LIMIT = 0.05;
    const auto far_from = [&](const Part &p) { return !(std::abs(p.volume - volume) <= LIMIT * p.volume); };
    TessMesh same;
    if (!far_from(mesh) || !mesh.precise || !closed(mesh, same))
        return true;
    params.max_angle /= 4;
    params.deflection /= 16;
    params.model_scale = 0;
    const Part fine(s, mesh.origin, params);
    return !far_from(fine) || !closed(fine, same);
}

// Whether a face may curve into the material. The normals of cylinders, cones and spheres point away from the axis.
bool may_be_hollow(const Solid &s) {
    bool hollow = false;
    for_each_face(s, [&](const auto &f) {
        const ngeom::Surface *on = f->surface.get();
        const bool round = on->is_quadric() && !dynamic_cast<const ngeom::TorusSurface *>(on);
        hollow = hollow || !(dynamic_cast<const ngeom::PlaneSurface *>(on) || (round && f->same_sense));
    });
    return hollow;
}

Error cut_exact(const Kernel &k, Op op, const Solid &a, const Solid &b, const Meshes &m, const CutOptions &options,
                CutResult &r) {
    const auto sa = k.take_in(a, options.tolerance);
    if (!sa)
        return sa.error();
    const auto sb = k.take_in(b, options.tolerance);
    if (!sb)
        return sb.error();
    const auto shapes = k.boolean(*sa, *sb, {op, partner(op)}, options.tolerance);
    if (!shapes)
        return shapes.error();
    if (shapes->size() != 2)
        return {Code::Failed, std::string(k.name()) + " did not give the two shapes asked for"};
    double v[4];
    const Shape *measured[] = {&*sa, &*sb, &(*shapes)[0], &(*shapes)[1]};
    for (int i = 0; i < 4; ++i) {
        const auto volume = k.volume(*measured[i]);
        if (!volume)
            return volume.error();
        v[i] = *volume;
    }
    if (!(v[0] > 0 && v[1] > 0))
        return {Code::BadInput, "an operand without a volume"};
    if (Error e = check(op, {v[0], v[1], v[2], v[3]}, EXACT, r); e.code != Code::None)
        return e;
    if (!volume_is(v[0], a, m.a, options.mesh) || !volume_is(v[1], b, m.b, options.mesh))
        return {Code::CheckFailed, "the kernel's volume of an operand isn't that of its mesh"};
    // A kernel that overlooks something the solids have in common has volumes that add up. Their meshes tell. They lie
    // within the solids but for hollow faces: a pin overlaps the facets of its hole, by about the meshes' error.
    const double smaller = std::min(v[0], v[1]), common = v[op == Op::Intersection ? 2 : 3];
    if (constexpr double LEAST = 1e-3; common < (1 - LEAST) * smaller && !m.apart && m.together) {
        const double error = std::abs(m.a.volume - v[0]) + std::abs(m.b.volume - v[1]);
        TessMesh both;
        if (m.cut(Op::Intersection, both) >
            common + LEAST * smaller + (may_be_hollow(a) || may_be_hollow(b) ? error : 0))
            return {Code::CheckFailed, "the solids' meshes have more in common than was found"};
    }
    const auto solid = k.give_back((*shapes)[0]);
    if (!solid)
        return solid.error();
    if (const size_t open = open_edges(*solid))
        return {Code::CheckFailed, "the result has " + std::to_string(open) + " open edges"};
    if (solid->pieces.empty() && r.volume > EXACT.of_smaller * smaller)
        return {Code::CheckFailed, "a result with a volume came back without a piece"};
    r.solid = *solid;
    r.nothing_left = r.solid.pieces.empty();
    return {};
}

Error cut_by_mesh(Op op, const Meshes &m, CutResult &r) {
    if (!(m.a.volume > 0 && m.b.volume > 0))
        return {Code::BadInput, "an operand without a closed mesh turned outwards"};
    if (m.apart && op != Op::Union) { // nothing to cut
        TessMesh same_a, same_b;
        if (!closed(m.a, same_a) || !closed(m.b, same_b))
            return {Code::Failed, "the meshes can't be cut: not closed, or no mesh boolean in this build"};
        r.nothing_left = op == Op::Intersection;
        if (!r.nothing_left) {
            r.mesh_origin = m.a.origin;
            r.mesh = std::move(same_a);
            r.volume = m.a.volume;
        }
        return {};
    }
    if (!m.together)
        return {Code::Failed, "the solids are too far apart for their size to be in one mesh of single precision"};
    TessMesh other;
    const double result = m.cut(op, r.mesh), rest = m.cut(partner(op), other);
    if (result == 0 && rest == 0)
        return {Code::Failed, "the meshes can't be cut: not closed, or no mesh boolean in this build"};
    r.mesh_origin = m.b.origin;
    r.nothing_left = r.mesh.indices.empty();
    return check(op, {m.a.volume, m.b.volume, result, rest}, MESH, r);
}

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

} // namespace

CutResult cut(const Kernel *exact, Op op, const Solid &a, const Solid &b, const CutOptions &options) {
    CutResult r;
    for (const Solid *s : {&a, &b})
        if (const Error e = check_input(*s); e.code != Code::None) {
            r.not_exact = r.failure = e;
            return r;
        }
    if (!(options.tolerance > 0) || !std::isfinite(options.tolerance)) {
        r.not_exact = r.failure = {Code::BadInput, "the tolerance has to be a length above 0"};
        return r;
    }
    const Meshes meshes(a, b, options);
    r.not_exact = exact ? cut_exact(*exact, op, a, b, meshes, options, r)
                        : Error{Code::NotAvailable, "there is no exact kernel in this build"};
    if (r.not_exact.code == Code::None) {
        r.way = CutResult::Way::Exact;
        return r;
    }
    CutResult m;
    m.not_exact = r.not_exact;
    m.failure = cut_by_mesh(op, meshes, m);
    if (m.failure.code == Code::None) {
        m.way = CutResult::Way::Mesh;
        return m;
    }
    r = CutResult{};
    r.not_exact = m.not_exact;
    r.failure = m.failure;
    return r;
}

CutResult cut(Op op, const Solid &a, const Solid &b, const CutOptions &options) {
    return cut(exact_kernel(), op, a, b, options);
}

} // namespace adacpp::kernel
