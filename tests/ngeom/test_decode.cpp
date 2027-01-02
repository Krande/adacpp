// Standalone test for the NGEOM decoder (no OCC). Hand-encodes buffers per the spec and
// checks the decoded neutral records. Doubles as a reference for the adapy serializer.
// Build: g++ -std=c++20 -I src/geom/neutral tests/ngeom/test_decode.cpp -o /tmp/ngeom_dec
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

#include "ngeom_decode.h"

using namespace adacpp::ngeom;

static int g_fail = 0;
#define CHECK(cond, msg)                                                                                               \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            std::printf("FAIL: %s  (%s:%d)\n", msg, __FILE__, __LINE__);                                               \
            ++g_fail;                                                                                                  \
        }                                                                                                              \
    } while (0)
static bool close(double a, double b, double tol = 1e-7) {
    return std::abs(a - b) <= tol;
}
static bool vclose(const Vec3 &a, const Vec3 &b, double tol = 1e-6) {
    return (a - b).norm() <= tol;
}

// Minimal NGEOM encoder mirroring the spec (the authoritative encoder is the adapy Python
// serializer; this is for tests + as a worked reference).
struct Enc {
    std::vector<uint8_t> recs;
    int count = 0;
    static void put_i32(std::vector<uint8_t> &b, int32_t v) {
        size_t o = b.size();
        b.resize(o + 4);
        std::memcpy(&b[o], &v, 4);
    }
    static void put_f64(std::vector<uint8_t> &b, double v) {
        size_t o = b.size();
        b.resize(o + 8);
        std::memcpy(&b[o], &v, 8);
    }
    static void put_v3(std::vector<uint8_t> &b, Vec3 p) {
        put_f64(b, p.x);
        put_f64(b, p.y);
        put_f64(b, p.z);
    }
    int record(int tag, const std::vector<uint8_t> &payload) {
        int idx = count++;
        put_i32(recs, tag);
        put_i32(recs, (int) payload.size());
        recs.insert(recs.end(), payload.begin(), payload.end());
        return idx;
    }
    std::vector<uint8_t> finish(const std::vector<std::pair<int, std::string>> &roots) {
        std::vector<uint8_t> out;
        const char *magic = "ADANGEOM";
        out.insert(out.end(), magic, magic + 8);
        put_i32(out, (int) NGEOM_VERSION);
        put_i32(out, count);
        out.insert(out.end(), recs.begin(), recs.end());
        put_i32(out, (int) roots.size());
        for (auto &[gi, id] : roots) {
            put_i32(out, gi);
            put_i32(out, (int) id.size());
            out.insert(out.end(), id.begin(), id.end());
        }
        return out;
    }
};

static void test_planar_triangle() {
    Enc e;
    std::vector<uint8_t> p;
    // PLACEMENT3 (origin, +Z, +X)
    p.clear();
    Enc::put_v3(p, {0, 0, 0});
    Enc::put_v3(p, {0, 0, 1});
    Enc::put_v3(p, {1, 0, 0});
    int pl = e.record(tag::PLACEMENT3, p);
    // PLANE
    p.clear();
    Enc::put_i32(p, pl);
    int plane = e.record(tag::PLANE, p);
    // 3 straight EDGE_CURVE (geometry ref = -1)
    Vec3 A{0, 0, 0}, B{1, 0, 0}, C{0, 1, 0};
    auto edge = [&](Vec3 s, Vec3 t) {
        p.clear();
        Enc::put_v3(p, s);
        Enc::put_v3(p, t);
        Enc::put_i32(p, -1); // null geometry
        Enc::put_i32(p, 1);  // same_sense
        return e.record(tag::EDGE_CURVE, p);
    };
    int eAB = edge(A, B), eBC = edge(B, C), eCA = edge(C, A);
    auto oedge = [&](int er) {
        p.clear();
        Enc::put_i32(p, er);
        Enc::put_i32(p, 1); // orientation
        Enc::put_i32(p, 0); // has_pcurve
        Enc::put_i32(p, 0); // has_params
        return e.record(tag::ORIENTED_EDGE, p);
    };
    int oAB = oedge(eAB), oBC = oedge(eBC), oCA = oedge(eCA);
    // EDGE_LOOP
    p.clear();
    Enc::put_i32(p, 3);
    Enc::put_i32(p, oAB);
    Enc::put_i32(p, oBC);
    Enc::put_i32(p, oCA);
    int loop = e.record(tag::EDGE_LOOP, p);
    // FACE_BOUND
    p.clear();
    Enc::put_i32(p, loop);
    Enc::put_i32(p, 1);
    int fb = e.record(tag::FACE_BOUND, p);
    // FACE_SURFACE
    p.clear();
    Enc::put_i32(p, plane);
    Enc::put_i32(p, 1); // same_sense
    Enc::put_i32(p, 1); // n_bounds
    Enc::put_i32(p, fb);
    int face = e.record(tag::FACE_SURFACE, p);

    auto buf = e.finish({{face, "tri"}});
    NgeomDoc doc = decode(buf.data(), buf.size());
    CHECK(doc.roots.size() == 1 && doc.roots[0].id == "tri", "triangle root id");
    CHECK(doc.roots[0].faces.size() == 1, "triangle one face");
    auto &f = *doc.roots[0].faces[0];
    CHECK(f.same_sense && f.bounds.size() == 1, "triangle face attrs");
    CHECK(vclose(f.surface->normal(0, 0), Vec3{0, 0, 1}), "triangle plane normal");
    auto pts = f.bounds[0].loop->discretize(0.01, 0.1);
    CHECK(pts.size() == 3, "triangle loop -> 3 points");
    if (pts.size() == 3) {
        CHECK(vclose(pts[0], A) && vclose(pts[1], B) && vclose(pts[2], C), "triangle loop verts");
    }
}

static void test_planar_disk_with_circle_edge() {
    Enc e;
    std::vector<uint8_t> p;
    p.clear();
    Enc::put_v3(p, {0, 0, 0});
    Enc::put_v3(p, {0, 0, 1});
    Enc::put_v3(p, {1, 0, 0});
    int pl = e.record(tag::PLACEMENT3, p);
    p.clear();
    Enc::put_i32(p, pl);
    int plane = e.record(tag::PLANE, p);
    // CIRCLE radius 2 in the same placement
    p.clear();
    Enc::put_i32(p, pl);
    Enc::put_f64(p, 2.0);
    int circ = e.record(tag::CIRCLE, p);
    // a full-circle edge: start==end at theta=0, geometry = circle
    p.clear();
    Enc::put_v3(p, {2, 0, 0});
    Enc::put_v3(p, {2, 0, 0});
    Enc::put_i32(p, circ);
    Enc::put_i32(p, 1);
    int ec = e.record(tag::EDGE_CURVE, p);
    // oriented edge with params [0, 2pi]
    p.clear();
    Enc::put_i32(p, ec);
    Enc::put_i32(p, 1); // orientation
    Enc::put_i32(p, 0); // has_pcurve
    Enc::put_i32(p, 1); // has_params
    Enc::put_f64(p, 0.0);
    Enc::put_f64(p, TWO_PI);
    int oe = e.record(tag::ORIENTED_EDGE, p);
    p.clear();
    Enc::put_i32(p, 1);
    Enc::put_i32(p, oe);
    int loop = e.record(tag::EDGE_LOOP, p);
    p.clear();
    Enc::put_i32(p, loop);
    Enc::put_i32(p, 1);
    int fb = e.record(tag::FACE_BOUND, p);
    p.clear();
    Enc::put_i32(p, plane);
    Enc::put_i32(p, 1);
    Enc::put_i32(p, 1);
    Enc::put_i32(p, fb);
    int face = e.record(tag::FACE_SURFACE, p);

    auto buf = e.finish({{face, "disk"}});
    NgeomDoc doc = decode(buf.data(), buf.size());
    CHECK(doc.roots.size() == 1 && doc.roots[0].faces.size() == 1, "disk decoded");
    auto pts = doc.roots[0].faces[0]->bounds[0].loop->discretize(0.001, 0.05);
    CHECK(pts.size() >= 16, "disk circle edge discretized to many points");
    bool on = true;
    for (auto &q : pts)
        if (!close(std::sqrt(q.x * q.x + q.y * q.y), 2.0, 1e-3))
            on = false;
    CHECK(on, "disk loop points on radius 2");
}

static void test_unknown_tag_skipped() {
    // a forward-compat record with an unknown tag must be skipped via nbytes
    Enc e;
    std::vector<uint8_t> p;
    p.clear();
    Enc::put_v3(p, {0, 0, 0});
    Enc::put_v3(p, {0, 0, 1});
    Enc::put_v3(p, {1, 0, 0});
    int pl = e.record(tag::PLACEMENT3, p);
    // unknown tag 9999 with arbitrary payload
    p.clear();
    Enc::put_f64(p, 1.23);
    Enc::put_i32(p, 42);
    e.record(9999, p);
    p.clear();
    Enc::put_i32(p, pl);
    int plane = e.record(tag::PLANE, p);
    // minimal face with no bounds to keep it short
    p.clear();
    Enc::put_i32(p, plane);
    Enc::put_i32(p, 1);
    Enc::put_i32(p, 0);
    int face = e.record(tag::FACE_SURFACE, p);
    auto buf = e.finish({{face, "u"}});
    NgeomDoc doc = decode(buf.data(), buf.size());
    CHECK(doc.roots.size() == 1 && doc.roots[0].faces.size() == 1, "unknown tag skipped, stream intact");
}

// Exercise the bulk readers (vec3s / f64s / i32s) on arrays large enough that the decoder takes
// the memcpy path: a B-spline surface (control grid + weights + knot multiplicities) and a
// many-point POLY_LOOP. Decoded values must match the hand-encoded ones byte-for-byte.
static void test_bulk_arrays_roundtrip() {
    Enc e;
    std::vector<uint8_t> p;

    // a 4x6 = 24-point control grid (row-major) + per-cp weights
    const int nu = 4, nv = 6, ncp = nu * nv;
    std::vector<Vec3> grid(ncp);
    std::vector<double> w(ncp);
    for (int iu = 0; iu < nu; ++iu)
        for (int iv = 0; iv < nv; ++iv) {
            int k = iu * nv + iv;
            grid[k] = {(double) iu, (double) iv, 0.25 * iu * iv};
            w[k] = 1.0 + 0.01 * k;
        }
    // knots + multiplicities (u then v); sum(mult) is the expanded-knot length
    std::vector<double> uk(20), vk(20);
    std::vector<int> um(20, 1), vm(20, 1);
    for (int i = 0; i < 20; ++i) {
        uk[i] = (double) i;
        vk[i] = 0.5 * i;
    }
    int u_sum = 0, v_sum = 0;
    for (int m : um)
        u_sum += m;
    for (int m : vm)
        v_sum += m;

    p.clear();
    Enc::put_i32(p, 3); // u_degree
    Enc::put_i32(p, 3); // v_degree
    Enc::put_i32(p, 0); // u_closed
    Enc::put_i32(p, 0); // v_closed
    Enc::put_i32(p, 0); // self_intersect
    Enc::put_i32(p, nu);
    Enc::put_i32(p, nv);
    for (const Vec3 &g : grid)
        Enc::put_v3(p, g);
    Enc::put_i32(p, (int) uk.size()); // u_knots: f64s (count + data)
    for (double k : uk)
        Enc::put_f64(p, k);
    for (int m : um) // u_multiplicities: raw i32s (count == u_knots count)
        Enc::put_i32(p, m);
    Enc::put_i32(p, (int) vk.size()); // v_knots: f64s
    for (double k : vk)
        Enc::put_f64(p, k);
    for (int m : vm)
        Enc::put_i32(p, m);
    Enc::put_i32(p, 1); // has_weights
    for (double wi : w) // weights: raw ncp f64
        Enc::put_f64(p, wi);
    int bsurf = e.record(tag::BSPLINE_SURFACE, p);
    // wrap as a no-bounds FACE_SURFACE so it is reachable as a root
    p.clear();
    Enc::put_i32(p, bsurf);
    Enc::put_i32(p, 1); // same_sense
    Enc::put_i32(p, 0); // 0 bounds
    int face = e.record(tag::FACE_SURFACE, p);

    auto buf = e.finish({{face, "bs"}});
    NgeomDoc doc = decode(buf.data(), buf.size());
    CHECK(doc.roots.size() == 1 && doc.roots[0].faces.size() == 1, "bspline surface root decoded");
    auto *bs = dynamic_cast<BSplineSurface *>(doc.roots[0].faces[0]->surface.get());
    CHECK(bs != nullptr, "decoded surface is a BSplineSurface");
    if (bs) {
        CHECK(bs->nu == nu && bs->nv == nv, "bspline nu/nv");
        CHECK((int) bs->ctrl.size() == ncp, "bspline ctrl count (vec3s)");
        bool grid_ok = bs->ctrl.size() == grid.size();
        for (size_t i = 0; grid_ok && i < grid.size(); ++i)
            grid_ok = vclose(bs->ctrl[i], grid[i]);
        CHECK(grid_ok, "bspline control grid matches (vec3s bulk read)");
        bool w_ok = bs->weights.size() == w.size();
        for (size_t i = 0; w_ok && i < w.size(); ++i)
            w_ok = close(bs->weights[i], w[i]);
        CHECK(w_ok, "bspline weights match (f64s bulk read)");
        // multiplicities feed expand_knots -> expanded length == sum(mult) (i32s bulk read)
        CHECK((int) bs->Uu.size() == u_sum && (int) bs->Uv.size() == v_sum, "knot multiplicities (i32s bulk read)");
    }

    // a 20-point POLY_LOOP -> exercises vec3s on the polygon path
    Enc e2;
    std::vector<Vec3> poly(20);
    for (int i = 0; i < 20; ++i)
        poly[i] = {std::cos(0.3 * i), std::sin(0.3 * i), 0.1 * i};
    p.clear();
    Enc::put_i32(p, (int) poly.size());
    for (const Vec3 &pt : poly)
        Enc::put_v3(p, pt);
    int loop = e2.record(tag::POLY_LOOP, p);
    p.clear();
    Enc::put_i32(p, loop);
    Enc::put_i32(p, 1);
    int fb = e2.record(tag::FACE_BOUND, p);
    p.clear();
    Enc::put_v3(p, {0, 0, 0});
    Enc::put_v3(p, {0, 0, 1});
    Enc::put_v3(p, {1, 0, 0});
    int pl = e2.record(tag::PLACEMENT3, p);
    p.clear();
    Enc::put_i32(p, pl);
    int plane = e2.record(tag::PLANE, p);
    p.clear();
    Enc::put_i32(p, plane);
    Enc::put_i32(p, 1);
    Enc::put_i32(p, 1); // 1 bound
    Enc::put_i32(p, fb);
    int face2 = e2.record(tag::FACE_SURFACE, p);
    auto buf2 = e2.finish({{face2, "pl"}});
    NgeomDoc doc2 = decode(buf2.data(), buf2.size());
    CHECK(doc2.roots.size() == 1 && doc2.roots[0].faces.size() == 1, "poly-loop face decoded");
    const auto &pg = doc2.roots[0].faces[0]->bounds[0].loop->polygon;
    bool poly_ok = pg.size() == poly.size();
    for (size_t i = 0; poly_ok && i < poly.size(); ++i)
        poly_ok = vclose(pg[i], poly[i]);
    CHECK(poly_ok, "20-pt poly-loop matches (vec3s bulk read)");
}

// --- damaged buffers: each is refused, and the error names the record, its tag and what is wrong ---

// The payload of a record, value by value.
struct Pay {
    std::vector<uint8_t> b;
    Pay &i(std::initializer_list<int32_t> vs) {
        for (int32_t v : vs)
            Enc::put_i32(b, v);
        return *this;
    }
    Pay &f(std::initializer_list<double> vs) {
        for (double v : vs)
            Enc::put_f64(b, v);
        return *this;
    }
};

static void refused(const std::vector<uint8_t> &buf, const std::string &reason) {
    std::string got = "no error";
    try {
        decode(buf.data(), buf.size());
    } catch (const std::exception &e) {
        got = e.what();
    }
    if (got.rfind("NGEOM: ", 0) != 0 || got.find(reason) == std::string::npos) {
        std::printf("FAIL: expected \"%s\", got \"%s\"\n", reason.c_str(), got.c_str());
        ++g_fail;
    }
}
// `payload` as a record behind 0 (placement), 1 (plane), 2 (poly loop), 3 (bound), 4 (face), 5 (line).
static Enc six_records() {
    Enc e;
    e.record(tag::PLACEMENT3, Pay().f({0, 0, 0, 0, 0, 1, 1, 0, 0}).b);
    e.record(tag::PLANE, Pay().i({0}).b);
    e.record(tag::POLY_LOOP, Pay().i({3}).f({0, 0, 0, 1, 0, 0, 0, 1, 0}).b);
    e.record(tag::FACE_BOUND, Pay().i({2, 1}).b);
    e.record(tag::FACE_SURFACE, Pay().i({1, 1, 1, 3}).b);
    e.record(tag::LINE, Pay().f({0, 0, 0, 1, 0, 0}).b);
    return e;
}
static std::vector<uint8_t> behind(int t, const Pay &payload) {
    Enc e = six_records();
    e.record(t, payload.b);
    return e.finish({{4, "r"}});
}

static void test_wrong_references() {
    // every kind of reference, given an earlier record of another kind
    const std::string at = "record 6 (tag ";
    refused(behind(tag::PLANE, Pay().i({5})), at + "40): refers to record 5 (tag 10), which is not a placement");
    refused(behind(tag::CIRCLE, Pay().i({1}).f({1})), at + "20): refers to record 1 (tag 40)");
    refused(behind(tag::TRIMMED_CURVE, Pay().i({4}).f({0, 1}).i({1, 0})), "(tag 65), which is not a curve");
    refused(behind(tag::COMPOSITE_CURVE, Pay().i({1, 0, 1})), "(tag 1), which is not a curve");
    refused(behind(tag::SURF_LIN_EXTRUSION, Pay().i({1, -1}).f({0, 0, 1, 1})), "(tag 40), which is not a curve");
    refused(behind(tag::EDGE_CURVE, Pay().f({0, 0, 0, 1, 0, 0}).i({1, 1})), "(tag 40), which is not a curve");
    refused(behind(tag::ORIENTED_EDGE, Pay().i({5, 1, 0, 0})), "(tag 10), which is not an edge curve");
    refused(behind(tag::EDGE_LOOP, Pay().i({1, 5})), "(tag 10), which is not an oriented edge");
    refused(behind(tag::FACE_BOUND, Pay().i({4, 1})), "(tag 65), which is not a loop");
    refused(behind(tag::FACE_SURFACE, Pay().i({5, 1, 1, 3})), "(tag 10), which is not a surface");
    refused(behind(tag::FACE_SURFACE, Pay().i({1, 1, 1, 2})), "(tag 63), which is not a face bound");
    refused(behind(tag::CONNECTED_FACE_SET, Pay().i({2, 4, 1})), "(tag 40), which is not a face");
    refused(behind(tag::EXTRUDED_AREA_SOLID, Pay().i({3, 0}).f({0, 0, 1, 1})), "(tag 64), which is not a face");
    refused(behind(tag::BOOLEAN_RESULT, Pay().i({0, 4, 1})), "(tag 40), which is not a solid or a shell");
    // a record that isn't read yet: itself, a later one, one past the end; and none where one is needed
    refused(behind(tag::BOOLEAN_RESULT, Pay().i({0, 6, 4})), at + "52): refers to record 6, not one of the 6");
    refused(behind(tag::TRIMMED_CURVE, Pay().i({7}).f({0, 1}).i({1, 0})), "refers to record 7, not one of the 6");
    refused(behind(tag::FACE_SURFACE, Pay().i({-1, 1, 0})), "refers to record -1, not one of the 6");
    Enc e = six_records();
    refused(e.finish({{9, "r"}}), "root 0: refers to record 9, not one of the 6");
    refused(e.finish({{4, "r"}, {0, "s"}}), "root 1: refers to record 0 (tag 1), which is not a body");
}

static void test_edge_without_a_curve_is_allowed() {
    Enc e = six_records();
    e.record(tag::EDGE_CURVE, Pay().f({0, 0, 0, 1, 0, 0}).i({-1, 1}).b);
    e.record(tag::ORIENTED_EDGE, Pay().i({6, 1, 0, 0}).b);
    e.record(tag::EDGE_LOOP, Pay().i({1, 7}).b);
    e.record(tag::FACE_BOUND, Pay().i({8, 1}).b);
    // longer than its kind needs: the rest is ignored
    e.record(tag::FACE_SURFACE, Pay().i({1, 1, 1, 9, 77, 78}).b);
    auto buf = e.finish({{10, "r"}});
    NgeomDoc doc = decode(buf.data(), buf.size());
    CHECK(doc.roots[0].faces[0]->bounds[0].loop->edges[0].geometry == nullptr, "edge without a curve");
}

static void test_counts_and_lengths() {
    for (int t : {tag::POLYLINE, tag::COMPOSITE_CURVE, tag::EDGE_LOOP, tag::POLY_LOOP, tag::CONNECTED_FACE_SET,
                  tag::CURVE_SET, tag::TRI_MESH})
        for (int count : {-1, 1000000000})
            refused(behind(t, Pay().i({count, 0, 0})),
                    "record 6 (tag " + std::to_string(t) + "): a count of " + std::to_string(count));
    refused(behind(tag::CURVE_SET, Pay().i({1, 1000000000})), "a count of 1000000000");
    refused(behind(tag::FACE_SURFACE, Pay().i({1, 1, 1000000000})), "a count of 1000000000");
    refused(behind(tag::FIXED_REF_SWEPT_SOLID, Pay().i({4, 0, 1431655766})), "a count of 1431655766");
    refused(behind(tag::COMPOSITE_CURVE, Pay().i({0})), "without a segment");
    // read past the payload, although the buffer goes on
    refused(behind(tag::CIRCLE, Pay().i({0})), "record 6 (tag 20): truncated");
    // the product of the two counts of a grid, 65536 * 65536, does not fit an int
    refused(behind(tag::BSPLINE_SURFACE, Pay().i({1, 1, 0, 0, 0, 65536, 65536})), "a count of 4294967296");
    // knots: too few to evaluate with, negative, more than the record can stand for
    auto spline = [](int degree, int m0, int m1) {
        Pay p = Pay().i({degree, 0, 0, 3}).f({0, 0, 0, 1, 1, 0, 2, 0, 0}).i({2}).f({0, 1});
        return behind(tag::BSPLINE_CURVE, p.i({m0, m1, 0}));
    };
    auto good = spline(2, 3, 3);
    decode(good.data(), good.size());
    refused(spline(2, 1, 1), "a B-spline of degree 2 with 3 control points and 2 knots");
    refused(spline(-1, 3, 3), "a B-spline of degree -1");
    refused(spline(2, 7, -1), "a knot multiplicity of -1");
    refused(spline(2, 3, 2000000000), "and 2000000003 knots");
    // the header, the head of a record, the trailer
    auto buf = six_records().finish({{4, "r"}});
    auto with = [&](size_t at, int32_t v) {
        auto b = buf;
        std::memcpy(&b[at], &v, 4);
        return b;
    };
    refused(with(12, 1000000), "header: a count of 1000000");
    refused(with(20, -4), "record 0 (tag 1): its length is -4");
    refused(with(20, 1 << 30), "record 0 (tag 1): its length is 1073741824");
    refused(with(buf.size() - 13, 1000000), "root count: a count of 1000000");
    refused(with(buf.size() - 5, -2), "root 0: a count of -2");
    // cut off anywhere
    for (size_t n = 0; n < buf.size(); ++n)
        refused(std::vector<uint8_t>(buf.begin(), buf.begin() + n), "");
}

static void test_nesting() {
    auto chain = [](int t, int levels, bool twice) {
        Enc e = six_records();
        int r = t == tag::BOOLEAN_RESULT ? 4 : 5;
        for (int k = 0; k < levels; ++k) {
            if (t == tag::BOOLEAN_RESULT)
                r = e.record(t, Pay().i({1, r, twice ? r : 4}).b);
            else if (t == tag::TRIMMED_CURVE)
                r = e.record(t, Pay().i({r}).f({0, 1}).i({1, 0}).b);
            else
                r = e.record(t, Pay().i({1, r, 1}).b);
        }
        return e.finish({{twice ? r : 4, "r"}});
    };
    { // booleans take no stack
        auto buf = chain(tag::BOOLEAN_RESULT, 100000, false);
        CHECK(decode(buf.data(), buf.size()).roots.size() == 1, "booleans nested 100000 deep");
    }
    for (int t : {tag::TRIMMED_CURVE, tag::COMPOSITE_CURVE}) {
        auto buf = chain(t, MAX_NESTING, false);
        CHECK(decode(buf.data(), buf.size()).roots.size() == 1, "nested as deep as the limit");
        refused(chain(t, MAX_NESTING + 1, false), "nested " + std::to_string(MAX_NESTING + 1) +
                                                      " levels deep, the limit is " + std::to_string(MAX_NESTING));
    }
    { // each level names the one below twice: 200 records stand for 2^200, and are worked out once each
        const auto buf = chain(tag::BOOLEAN_RESULT, 200, true);
        const auto doc = decode(buf.data(), buf.size());
        CHECK(doc.roots.size() == 1 && doc.roots[0].boolean, "booleans named twice");
        int leaves = 0, joins = 0;
        const size_t size = fold_boolean(
            *doc.roots[0].boolean, [&](const SolidItemN &) { return ++leaves, size_t(1); },
            [&](const BooleanN &, size_t a, size_t b) { return ++joins, a + b + 1; });
        CHECK(joins == 200 && leaves == 2 && size == ~size_t(0), "each boolean is worked out once");
    }
}

static void test_repeated_face_set() {
    // 5000 roots name one set of 5000 faces: 25 million faces from 60 kB
    Enc e = six_records();
    Pay p = Pay().i({5000});
    for (int k = 0; k < 5000; ++k)
        p.i({4});
    int set = e.record(tag::CONNECTED_FACE_SET, p.b);
    refused(e.finish(std::vector<std::pair<int, std::string>>(5000, {set, ""})), "named too many times");
    auto buf = e.finish({{set, "a"}, {set, "b"}});
    CHECK(decode(buf.data(), buf.size()).roots[1].faces.size() == 5000, "a face set named twice");
}

int main() {
    test_planar_triangle();
    test_planar_disk_with_circle_edge();
    test_unknown_tag_skipped();
    test_bulk_arrays_roundtrip();
    test_wrong_references();
    test_edge_without_a_curve_is_allowed();
    test_counts_and_lengths();
    test_nesting();
    test_repeated_face_set();
    if (g_fail == 0)
        std::printf("ngeom decode: ALL PASS\n");
    else
        std::printf("ngeom decode: %d FAILURES\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
