// NGEOM buffer decoder: uint8 stream -> neutral records (spec §2-§6). Header-only.
//
// Single-pass: records appear in dependency order so `ref` indices always point at an
// already-decoded earlier record. Every record is framed [tag:i32][nbytes:i32][payload];
// after decoding a record we advance the cursor by nbytes, so unknown tags are skipped and
// minor parse drift cannot desync the stream (spec §2/§7).
//
// Nothing in the buffer is trusted: a record is read within its own nbytes, a count is checked against
// the bytes that are left before memory is taken for it, and every `ref` goes through one check (an
// earlier record of the right kind). What fails throws, naming the record.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "ngeom_bspline.h"
#include "ngeom_topology.h"

namespace adacpp::ngeom {

// The bulk readers (f64s / i32s / vec3s) memcpy whole arrays straight out of the little-endian
// wire buffer. That is byte-identical to the per-element loops only if Vec3 is exactly three
// packed doubles and trivially copyable (so a vector<Vec3> matches the x,y,z,x,y,z... layout).
static_assert(sizeof(Vec3) == 3 * sizeof(double), "Vec3 must be 3 packed doubles for bulk memcpy");
static_assert(std::is_trivially_copyable<Vec3>::value, "Vec3 must be trivially copyable for memcpy");

namespace tag {
enum : int {
    PLACEMENT3 = 1,
    PLACEMENT1 = 2,
    LINE = 10,
    POLYLINE = 11,
    HYPERBOLA = 12,
    PARABOLA = 13,
    COMPOSITE_CURVE = 14,
    CIRCLE = 20,
    ELLIPSE = 21,
    BSPLINE_CURVE = 22,
    TRIMMED_CURVE = 24,
    PCURVE2D = 25,
    PLANE = 40,
    CYLINDER = 41,
    CONE = 42,
    SPHERE = 43,
    TORUS = 44,
    BSPLINE_SURFACE = 45,
    SURF_LIN_EXTRUSION = 46,
    SURF_REVOLUTION = 47,
    EXTRUDED_AREA_SOLID = 50,
    REVOLVED_AREA_SOLID = 51,
    BOOLEAN_RESULT = 52,
    SPHERE_SOLID = 53,
    FIXED_REF_SWEPT_SOLID = 54,
    EDGE_CURVE = 60,
    ORIENTED_EDGE = 61,
    EDGE_LOOP = 62,
    POLY_LOOP = 63,
    FACE_BOUND = 64,
    FACE_SURFACE = 65,
    CONNECTED_FACE_SET = 66,
    CURVE_SET = 67, // a curve-only body: N polylines (GL_LINES). C++-only (not in the Python codec).
    // A pre-triangulated body: [n_pos:i32][n_pos * vec3][n_idx:i32][n_idx * i32] (0-based triangle
    // corners). Meshes that are already triangles (IfcTriangulatedFaceSet / PolygonalFaceSet, FEM
    // shells, a body some other kernel already tessellated) pass straight to the writer.
    TRI_MESH = 68,
};
}

constexpr uint32_t NGEOM_VERSION = 1;

class Reader {
public:
    Reader(const uint8_t *data, size_t n) : p_(data), end_(data + n), buffer_end_(end_) {}
    // Throw with the place being read: the header, a record (number and tag) or a root.
    [[noreturn]] void fail(const std::string &what) const {
        std::string where = part_;
        if (number_ >= 0)
            where += " " + std::to_string(number_);
        if (tag_ >= 0)
            where += " (tag " + std::to_string(tag_) + ")";
        throw std::runtime_error("NGEOM: " + where + ": " + what);
    }
    // Read the head of record `number` and keep every read inside its payload until end_record().
    int begin_record(int number) {
        part_ = "record";
        number_ = number;
        tag_ = -1;
        int t = i32();
        int nbytes = i32();
        tag_ = t;
        if (nbytes < 0 || (size_t) nbytes > left())
            fail("its length is " + std::to_string(nbytes) + " bytes, " + std::to_string(left()) + " are left");
        end_ = p_ + nbytes;
        return t;
    }
    // Go on after the record, however much of it was read.
    void end_record() {
        p_ = end_;
        end_ = buffer_end_;
    }
    void begin_root(int number) {
        part_ = number < 0 ? "root count" : "root";
        number_ = number;
        tag_ = -1;
    }
    size_t left() const {
        return (size_t) (end_ - p_);
    }
    // `n` items of at least `each` bytes, checked against the bytes that are left.
    size_t checked(int64_t n, size_t each) const {
        if (n < 0 || (uint64_t) n > left() / each)
            fail("a count of " + std::to_string(n) + " with " + std::to_string(left()) +
                 " bytes left, for items of at least " + std::to_string(each));
        return (size_t) n;
    }
    int count(size_t each) {
        return (int) checked(i32(), each);
    }
    int32_t i32() {
        return get<int32_t>();
    }
    double f64() {
        return get<double>();
    }
    Vec3 vec3() {
        double x = f64(), y = f64(), z = f64();
        return {x, y, z};
    }
    // Bulk readers: one bounds-check + one memcpy for the whole array (the wire is little-endian,
    // matching the host on every target — x86/arm/wasm). Byte-identical to the per-element loops.
    std::vector<double> f64s(int64_t n) {
        return array<double>(n);
    }
    std::vector<int> i32s(int64_t n) {
        return array<int>(n);
    }
    std::vector<Vec3> vec3s(int64_t n) {
        return array<Vec3>(n);
    }
    std::string str(int n) {
        size_t len = checked(n, 1);
        std::string s((const char *) p_, len);
        p_ += len;
        return s;
    }

private:
    template <class T> T get() {
        T v;
        if (left() < sizeof(T))
            fail("truncated: " + std::to_string(sizeof(T)) + " bytes are needed, " + std::to_string(left()) +
                 " are left");
        std::memcpy(&v, p_, sizeof(T));
        p_ += sizeof(T);
        return v;
    }
    template <class T> std::vector<T> array(int64_t n) {
        std::vector<T> v(checked(n, sizeof(T)));
        if (!v.empty())
            std::memcpy(v.data(), p_, v.size() * sizeof(T));
        p_ += v.size() * sizeof(T);
        return v;
    }
    const uint8_t *p_;
    const uint8_t *end_; // of the record being read, or of the buffer
    const uint8_t *buffer_end_;
    const char *part_ = "header";
    int number_ = -1;
    int tag_ = -1;
};

// Curves nest by reference, and what walks them (the mesher, the writers, their own destructors) calls itself once a
// level, for up to 0.55 KiB of stack on x86-64. So the limit follows the stack: threads have 8 MiB on Linux, of which
// 5000 levels take 2.8, and 1 MiB or less elsewhere. Booleans nest too, but take no stack (fold_boolean).
#ifdef __linux__
constexpr int MAX_NESTING = 5000;
#else
constexpr int MAX_NESTING = 1000;
#endif

namespace decode_detail {

struct Slot {
    int tag = 0;
    int levels = 0; // curves nested in this one, itself included
    int parts = 1;  // records it unfolds to: one named twice counts twice
    bool skipped = false;
    bool is_edge = false;
    bool e_same_sense = true;
    Frame frame; // PLACEMENT3 / PLACEMENT1 (z = axis)
    std::shared_ptr<Curve> curve;
    std::shared_ptr<Surface> surface;
    std::shared_ptr<LoopN> loop;
    std::shared_ptr<FaceBoundN> bound;
    std::shared_ptr<FaceSurfaceN> face;
    std::shared_ptr<ConnectedFaceSetN> cfs;
    std::shared_ptr<ExtrusionN> extrusion;
    std::shared_ptr<RevolveN> revolve;
    std::shared_ptr<SweepN> sweep;
    std::shared_ptr<BooleanN> boolean;
    std::shared_ptr<SphereN> sphere;
    std::vector<std::vector<Vec3>> polylines;
    std::shared_ptr<TriMeshN> trimesh;
    std::shared_ptr<OrientedEdgeN> oedge;
    // EDGE_CURVE intermediate
    Vec3 e_start, e_end;
};

} // namespace decode_detail

// Decode an NGEOM buffer into neutral records + roots. Throws std::runtime_error on a
// malformed header / truncated buffer.
inline NgeomDoc decode(const uint8_t *data, size_t n) {
    using namespace decode_detail;
    Reader r(data, n);
    if (r.str(8) != "ADANGEOM")
        throw std::runtime_error("NGEOM: bad magic");
    uint32_t version = (uint32_t) r.i32();
    if (version > NGEOM_VERSION)
        throw std::runtime_error("NGEOM: unsupported version");
    const int record_count = r.count(8); // a record is its head at least
    std::vector<Slot> S(record_count);
    int decoded = 0; // records a ref may name

    // The one check of a reference: an earlier record, of the kind that is asked for.
    auto ref = [&](int idx, auto is_kind, const char *kind) -> const Slot & {
        if (idx < 0 || idx >= decoded)
            r.fail("refers to record " + std::to_string(idx) + ", not one of the " + std::to_string(decoded) +
                   " before it");
        if (!is_kind(S[idx]))
            r.fail("refers to record " + std::to_string(idx) + " (tag " + std::to_string(S[idx].tag) +
                   "), which is not " + kind);
        return S[idx];
    };
    auto frame_at = [&](int idx) -> const Frame & {
        return ref(
                   idx, [](const Slot &s) { return s.tag == tag::PLACEMENT3 || s.tag == tag::PLACEMENT1; },
                   "a placement")
            .frame;
    };
    auto curve_at = [&](int idx) -> const std::shared_ptr<Curve> & {
        return ref(idx, [](const Slot &s) { return s.curve != nullptr && !s.is_edge; }, "a curve").curve;
    };
    auto surface_at = [&](int idx) -> const std::shared_ptr<Surface> & {
        return ref(idx, [](const Slot &s) { return s.surface != nullptr; }, "a surface").surface;
    };
    auto face_at = [&](int idx) -> const std::shared_ptr<FaceSurfaceN> & {
        return ref(idx, [](const Slot &s) { return s.face != nullptr; }, "a face").face;
    };
    // `slot` is made of `child`: count its nesting. A record can name another twice, so its unfolded
    // size can double with every level; no buffer that spells its records out unfolds to more than it
    // has bytes. Not for booleans: what walks them works a shared one out once (fold_boolean).
    auto nest = [&](Slot &slot, int child) {
        slot.levels = std::max(slot.levels, S[child].levels + 1);
        const int64_t parts = (int64_t) slot.parts + S[child].parts;
        if (slot.levels > MAX_NESTING)
            r.fail("nested " + std::to_string(slot.levels) + " levels deep, the limit is " +
                   std::to_string(MAX_NESTING));
        if (parts > (int64_t) std::min<size_t>(n, INT32_MAX))
            r.fail("unfolds to " + std::to_string(parts) + " records, more than the buffer has bytes");
        slot.parts = (int) parts;
    };
    // A face set or curve set is copied by each root or boolean that names it. Real buffers do so once;
    // the limit keeps the copies in proportion to the buffer.
    size_t copied = 0;
    auto copying = [&](size_t items) {
        copied += items;
        if (copied > n + (size_t(1) << 20))
            r.fail("the same faces or points are named too many times");
    };
    // (knots, multiplicities) of one parameter direction with `nc` control points: enough of them that
    // evaluation stays inside the flat knot vector, and no more than the record has bytes.
    auto check_knots = [&](const std::vector<int> &mults, int64_t nc, int64_t degree, size_t limit) {
        int64_t flat = 0;
        for (int m : mults) {
            if (m < 0)
                r.fail("a knot multiplicity of " + std::to_string(m));
            flat += m;
        }
        const int64_t needed = std::max(nc + std::min(degree, nc - 1), std::max(degree, nc) + 1);
        if (degree < 0 || flat < needed || flat > (int64_t) limit)
            r.fail("a B-spline of degree " + std::to_string(degree) + " with " + std::to_string(nc) +
                   " control points and " + std::to_string(flat) + " knots");
    };
    auto is_solid = [](const Slot &s) {
        return s.extrusion || s.revolve || s.sweep || s.boolean || s.sphere || s.cfs || s.face;
    };
    // Resolve a boolean operand record into a SolidItemN (any supported solid).
    auto solid_item_at = [&](int idx) -> SolidItemN {
        const Slot &s = ref(idx, is_solid, "a solid or a shell");
        SolidItemN it;
        if (s.extrusion)
            it.extrusion = s.extrusion;
        else if (s.revolve)
            it.revolve = s.revolve;
        else if (s.sweep)
            it.sweep = s.sweep;
        else if (s.boolean)
            it.boolean = s.boolean;
        else if (s.sphere)
            it.sphere = s.sphere;
        else if (s.cfs) {
            copying(s.cfs->faces.size());
            it.faces = s.cfs->faces;
        } else if (s.face)
            it.faces = {s.face};
        return it;
    };

    for (int ri = 0; ri < record_count; ++ri) {
        const int t = r.begin_record(ri);
        const size_t nbytes = r.left();
        decoded = ri;
        Slot &slot = S[ri];
        slot.tag = t;
        switch (t) {
        case tag::PLACEMENT3: {
            Vec3 loc = r.vec3(), axis = r.vec3(), ref = r.vec3();
            slot.frame = Frame::from_axis_ref(loc, axis, ref);
            break;
        }
        case tag::PLACEMENT1: {
            Vec3 loc = r.vec3(), axis = r.vec3();
            slot.frame = Frame::from_axis_ref(loc, axis, Vec3{1, 0, 0});
            break;
        }
        case tag::LINE: {
            Vec3 pnt = r.vec3(), dir = r.vec3();
            slot.curve = std::make_shared<LineCurve>(pnt, dir);
            break;
        }
        case tag::POLYLINE: {
            int np = r.i32();
            slot.curve = std::make_shared<PolylineCurve>(r.vec3s(np));
            break;
        }
        case tag::HYPERBOLA: {
            int pl = r.i32();
            double sa = r.f64(), si = r.f64();
            slot.curve = std::make_shared<HyperbolaCurve>(frame_at(pl), sa, si);
            break;
        }
        case tag::PARABOLA: {
            int pl = r.i32();
            double fd = r.f64();
            slot.curve = std::make_shared<ParabolaCurve>(frame_at(pl), fd);
            break;
        }
        case tag::COMPOSITE_CURVE: {
            int ns = r.count(8);
            if (ns == 0)
                r.fail("a composite curve without a segment");
            std::vector<CompositeCurveN::Seg> segs(ns);
            for (int i = 0; i < ns; ++i) {
                int cref = r.i32();
                int ss = r.i32();
                segs[i] = {curve_at(cref), ss != 0};
                nest(slot, cref);
            }
            slot.curve = std::make_shared<CompositeCurveN>(std::move(segs));
            break;
        }
        case tag::CIRCLE: {
            int pl = r.i32();
            double rad = r.f64();
            slot.curve = std::make_shared<CircleCurve>(frame_at(pl), rad);
            break;
        }
        case tag::ELLIPSE: {
            int pl = r.i32();
            double a1 = r.f64(), a2 = r.f64();
            slot.curve = std::make_shared<EllipseCurve>(frame_at(pl), a1, a2);
            break;
        }
        case tag::BSPLINE_CURVE: {
            int deg = r.i32();
            r.i32(); // closed
            r.i32(); // self_intersect
            int nc = r.i32();
            std::vector<Vec3> cp = r.vec3s(nc);
            int nk = r.i32();
            std::vector<double> kn = r.f64s(nk);
            std::vector<int> mu = r.i32s(nk);
            int has_w = r.i32();
            std::vector<double> w = has_w ? r.f64s(nc) : std::vector<double>{};
            check_knots(mu, nc, deg, nbytes);
            bool closed = false; // captured above but unused for eval
            slot.curve =
                std::make_shared<BSplineCurve>(deg, std::move(cp), std::move(kn), std::move(mu), std::move(w), closed);
            break;
        }
        case tag::TRIMMED_CURVE: {
            int basis = r.i32();
            double t1 = r.f64(), t2 = r.f64();
            int sense = r.i32();
            r.i32(); // master representation
            slot.curve = std::make_shared<TrimmedCurve>(curve_at(basis), t1, t2, sense != 0);
            nest(slot, basis);
            break;
        }
        case tag::PLANE: {
            slot.surface = std::make_shared<PlaneSurface>(frame_at(r.i32()));
            break;
        }
        case tag::CYLINDER: {
            int pl = r.i32();
            slot.surface = std::make_shared<CylinderSurface>(frame_at(pl), r.f64());
            break;
        }
        case tag::CONE: {
            int pl = r.i32();
            double rad = r.f64(), a = r.f64();
            slot.surface = std::make_shared<ConeSurface>(frame_at(pl), rad, a);
            break;
        }
        case tag::SPHERE: {
            int pl = r.i32();
            slot.surface = std::make_shared<SphereSurface>(frame_at(pl), r.f64());
            break;
        }
        case tag::TORUS: {
            int pl = r.i32();
            double R = r.f64(), rr = r.f64();
            slot.surface = std::make_shared<TorusSurface>(frame_at(pl), R, rr);
            break;
        }
        case tag::BSPLINE_SURFACE: {
            auto s = std::make_shared<BSplineSurface>();
            s->u_degree = r.i32();
            s->v_degree = r.i32();
            s->u_closed = r.i32() != 0; // periodic in u: honoured for seam-continuous evaluation/tessellation
            s->v_closed = r.i32() != 0; // periodic in v
            r.i32();                    // self_intersect (unused for eval)
            s->nu = r.i32();
            s->nv = r.i32();
            const int64_t ncp = (int64_t) s->nu * s->nv;
            if (s->nu <= s->u_degree || s->nv <= s->v_degree)
                r.fail("a B-spline surface with too few control points for its degrees");
            s->ctrl = r.vec3s(ncp);
            int nuk = r.i32();
            std::vector<double> uk = r.f64s(nuk);
            std::vector<int> um = r.i32s(nuk);
            int nvk = r.i32();
            std::vector<double> vk = r.f64s(nvk);
            std::vector<int> vm = r.i32s(nvk);
            int has_w = r.i32();
            if (has_w)
                s->weights = r.f64s(ncp);
            check_knots(um, s->nu, s->u_degree, nbytes);
            check_knots(vm, s->nv, s->v_degree, nbytes);
            s->Uu = bspline_detail::expand_knots(uk, um);
            s->Uv = bspline_detail::expand_knots(vk, vm);
            slot.surface = s;
            break;
        }
        case tag::SURF_LIN_EXTRUSION: {
            int sc = r.i32();
            r.i32(); // placement (ignored for eval)
            Vec3 dir = r.vec3();
            double depth = r.f64();
            slot.surface = std::make_shared<LinearExtrusionSurface>(curve_at(sc), dir, depth);
            break;
        }
        case tag::SURF_REVOLUTION: {
            int sc = r.i32();
            int ax = r.i32();
            r.i32(); // optional placement ref (or -1)
            Frame af = frame_at(ax);
            slot.surface = std::make_shared<RevolutionSurface>(curve_at(sc), af.o, af.z);
            break;
        }
        case tag::EDGE_CURVE: {
            slot.is_edge = true;
            slot.e_start = r.vec3();
            slot.e_end = r.vec3();
            int g = r.i32();
            slot.e_same_sense = r.i32() != 0; // kept: closed circles need it for direction
            slot.curve = (g >= 0) ? curve_at(g) : nullptr;
            break;
        }
        case tag::ORIENTED_EDGE: {
            int eref = r.i32();
            int orientation = r.i32();
            int has_pc = r.i32();
            if (has_pc)
                r.i32(); // pcurve ref (ignored: tessellator projects 3D->UV)
            int has_params = r.i32();
            double ts = 0, te = 0;
            if (has_params) {
                ts = r.f64();
                te = r.f64();
            }
            const Slot &es = ref(eref, [](const Slot &s) { return s.is_edge; }, "an edge curve");
            auto oe = std::make_shared<OrientedEdgeN>();
            if (orientation) {
                oe->start = es.e_start;
                oe->end = es.e_end;
            } else {
                oe->start = es.e_end;
                oe->end = es.e_start;
            }
            oe->e_start = es.e_start;
            oe->e_end = es.e_end;
            oe->same_sense = es.e_same_sense;
            oe->orientation = orientation != 0;
            oe->edge_id = eref; // shared-edge identity: both adjacent faces reference this slot
            oe->geometry = es.curve;
            oe->has_params = has_params != 0;
            oe->t_start = ts;
            oe->t_end = te;
            slot.oedge = oe;
            break;
        }
        case tag::EDGE_LOOP: {
            auto lp = std::make_shared<LoopN>();
            lp->is_poly = false;
            int ne = r.count(4);
            lp->edges.reserve(ne);
            for (int i = 0; i < ne; ++i)
                lp->edges.push_back(
                    *ref(r.i32(), [](const Slot &s) { return s.oedge != nullptr; }, "an oriented edge").oedge);
            slot.loop = lp;
            break;
        }
        case tag::POLY_LOOP: {
            auto lp = std::make_shared<LoopN>();
            lp->is_poly = true;
            int np = r.i32();
            lp->polygon = r.vec3s(np);
            slot.loop = lp;
            break;
        }
        case tag::FACE_BOUND: {
            auto b = std::make_shared<FaceBoundN>();
            b->loop = ref(r.i32(), [](const Slot &s) { return s.loop != nullptr; }, "a loop").loop;
            b->orientation = r.i32() != 0;
            slot.bound = b;
            break;
        }
        case tag::FACE_SURFACE: {
            auto f = std::make_shared<FaceSurfaceN>();
            f->surface = surface_at(r.i32());
            f->same_sense = r.i32() != 0;
            int nb = r.count(4);
            f->bounds.reserve(nb);
            for (int i = 0; i < nb; ++i)
                f->bounds.push_back(
                    *ref(r.i32(), [](const Slot &s) { return s.bound != nullptr; }, "a face bound").bound);
            slot.face = f;
            break;
        }
        case tag::CONNECTED_FACE_SET: {
            auto c = std::make_shared<ConnectedFaceSetN>();
            int nf = r.count(4);
            c->faces.reserve(nf);
            for (int i = 0; i < nf; ++i)
                c->faces.push_back(face_at(r.i32()));
            slot.cfs = c;
            break;
        }
        case tag::CURVE_SET: {
            int np = r.count(4);
            slot.polylines.reserve(np);
            for (int i = 0; i < np; ++i) {
                int npts = r.i32();
                slot.polylines.push_back(r.vec3s(npts));
            }
            break;
        }
        case tag::TRI_MESH: {
            auto tm = std::make_shared<TriMeshN>();
            int np = r.i32();
            tm->positions = r.vec3s(np);
            int ni = r.i32();
            tm->indices = r.i32s(ni);
            for (int v : tm->indices)
                if (v < 0 || v >= np)
                    r.fail("TRI_MESH index out of range");
            slot.trimesh = tm;
            break;
        }
        case tag::EXTRUDED_AREA_SOLID: {
            auto ex = std::make_shared<ExtrusionN>();
            ex->profile = face_at(r.i32()); // profile FACE_SURFACE
            ex->frame = frame_at(r.i32());  // PLACEMENT3
            ex->direction = pointing_along(r.vec3());
            ex->depth = r.f64();
            slot.extrusion = ex;
            break;
        }
        case tag::REVOLVED_AREA_SOLID: {
            auto rv = std::make_shared<RevolveN>();
            rv->profile = face_at(r.i32()); // profile FACE_SURFACE
            rv->frame = frame_at(r.i32());  // PLACEMENT3 (position)
            Frame ax = frame_at(r.i32());   // PLACEMENT1 (axis: o=loc, z=dir)
            rv->axis_origin = ax.o;
            rv->axis_dir = ax.z;
            rv->angle = r.f64();
            slot.revolve = rv;
            break;
        }
        case tag::BOOLEAN_RESULT: {
            auto bn = std::make_shared<BooleanN>();
            bn->op = r.i32();
            for (SolidItemN *item : {&bn->a, &bn->b}) {
                *item = solid_item_at(r.i32()); // shared where it is named twice
            }
            slot.boolean = bn;
            break;
        }
        case tag::SPHERE_SOLID: {
            auto sp = std::make_shared<SphereN>();
            sp->frame = frame_at(r.i32()); // centre placement
            sp->radius = r.f64();
            slot.sphere = sp;
            break;
        }
        case tag::FIXED_REF_SWEPT_SOLID: {
            auto sw = std::make_shared<SweepN>();
            sw->profile = face_at(r.i32()); // profile FACE_SURFACE
            sw->frame = frame_at(r.i32());  // PLACEMENT3 (position)
            int ns = r.i32();
            sw->origin = r.vec3s(ns);
            sw->dir_x = r.vec3s(ns);
            sw->dir_y = r.vec3s(ns);
            slot.sweep = sw;
            break;
        }
        default:
            slot.skipped = true; // unknown tag
            break;
        }
        r.end_record();
    }
    decoded = record_count;

    // roots trailer
    NgeomDoc doc;
    r.begin_root(-1);
    int root_count = r.count(8);
    doc.roots.reserve(root_count);
    for (int i = 0; i < root_count; ++i) {
        r.begin_root(i);
        int gidx = r.i32();
        int id_len = r.i32();
        std::string id = r.str(id_len);
        NgeomRoot root;
        root.id = std::move(id);
        const Slot &gs = ref(
            gidx,
            [&](const Slot &s) { // a skipped record is a root without geometry
                return is_solid(s) || s.trimesh || s.tag == tag::CURVE_SET || s.skipped;
            },
            "a body");
        if (gs.extrusion) {
            root.extrusion = gs.extrusion;
        } else if (gs.revolve) {
            root.revolve = gs.revolve;
        } else if (gs.sweep) {
            root.sweep = gs.sweep;
        } else if (gs.boolean) {
            root.boolean = gs.boolean;
        } else if (gs.sphere) {
            root.sphere = gs.sphere;
        } else if (!gs.polylines.empty()) {
            for (const auto &line : gs.polylines)
                copying(1 + line.size());
            root.polylines = gs.polylines;
        } else if (gs.trimesh) {
            root.trimesh = gs.trimesh;
        } else if (gs.face) {
            root.faces.push_back(gs.face);
        } else if (gs.cfs) {
            copying(gs.cfs->faces.size());
            root.faces = gs.cfs->faces;
        }
        doc.roots.push_back(std::move(root));
    }
    return doc;
}

} // namespace adacpp::ngeom
