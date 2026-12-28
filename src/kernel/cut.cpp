#include "cut.h"

#include <algorithm>
#include <cmath>
#include <optional>

#include "cut_common.h"

namespace adacpp::kernel {

using ngeom::TessMesh;
using ngeom::Vec3;

namespace {

using Code = Error::Code;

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

Error cut_exact(const Kernel &k, Op op, const Solid &a, const Solid &b, const Meshes &m, const CutOptions &options,
                CutResult &r) {
    Box box = box_of(a);
    if (op == Op::Union)
        box.add(box_of(b));
    const Vec3 origin = origin_for(box);
    const auto sa = k.take_in(brought(a, origin * -1.0), options.tolerance);
    if (!sa)
        return sa.error();
    const auto sb = k.take_in(brought(b, origin * -1.0), options.tolerance);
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
    r.volume = v[2];
    if (Error e = check_volumes(op, {v[0], v[1], v[2], v[3]}, EXACT, r.volume_error); e.code != Code::None)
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
    r.solid = brought(*solid, origin);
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
    r.volume = result;
    return check_volumes(op, {m.a.volume, m.b.volume, result, rest}, MESH, r.volume_error);
}

} // namespace

CutResult cut(const Kernel *exact, Op op, const Solid &a, const Solid &b, const CutOptions &given) {
    CutResult r;
    for (const Solid *s : {&a, &b})
        if (const Error e = check_input(*s); e.code != Code::None) {
            r.not_exact = r.failure = e;
            return r;
        }
    CutOptions options = given;
    if (const auto t = tolerance_for(a, given.tolerance))
        options.tolerance = *t;
    else {
        r.not_exact = r.failure = t.error();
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
