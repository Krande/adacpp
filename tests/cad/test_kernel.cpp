// Cuts through src/kernel: one set of cases, run with every adapter. Built twice, with the exact kernel of the
// native module and with none (registration_occt.cpp, registration_none.cpp); run by tests/cad/run.sh.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>

#include "../../src/cad/ifc_reader.h"
#include "../../src/cadit/step/step_reader.h"
#include "../../src/kernel/cut.h"
#include "kernel_solids.h"

using namespace solids;
using namespace adacpp::kernel;
using Code = Error::Code;
using Way = CutResult::Way;

static int g_fail = 0;
static std::string g_test;
static void check(bool ok, const std::string &what) {
    if (ok)
        return;
    std::printf("FAIL %s: %s\n", g_test.c_str(), what.c_str());
    ++g_fail;
}
static void near(double got, double want, double part, const char *what) {
    char text[160];
    std::snprintf(text, sizeof text, "%s: %.10g, expected %.10g", what, got, want);
    check(std::abs(got - want) <= part * std::max(std::abs(want), 1e-300), text);
}

struct Case {
    std::string name;
    Op op;
    Solid a, b;
    double volume; // 0: nothing is left
    size_t pieces, cavities, faces;
    double size = 1;    // about that of the solids: the tolerance is a millionth of it
    bool meshes = true; // the result: the tessellator leaves gaps in a sphere face cut at a pole or its seam
};

static std::vector<Case> cases() {
    const Op minus = Op::Difference, plus = Op::Union, both = Op::Intersection;
    const Solid plate = box({0, 0, 0}, {4, 3, 2}), away = box({10, 0, 0}, {1, 1, 1});
    const Solid hollow = with_round_cavity(plate, {2, 1.5, 1}, 0.5);
    const auto drill = [](double x, double z, double r) { return cylinder({x, 1.5, z}, {0, 0, 5}, r); };
    const double ball = 4 * PI / 3 * 0.125, d = std::sqrt(8.0);
    std::vector<Case> c = {
        {"a hole", minus, plate, drill(2, -1, 0.5), 24 - PI / 2, 1, 0, 7},
        {"a blind hole", minus, plate, drill(2, 1, 0.5), 24 - PI / 4, 1, 0, 8},
        {"a slanted hole", minus, plate, cylinder({1, 1.5, -1}, {2, 0, 4}, 0.3), 24 - PI * 0.09 * 2 * std::sqrt(1.25),
         1, 0, 7},
        {"cut in two", minus, plate, box({1, -1, -1}, {1, 5, 4}), 18, 2, 0, 12},
        {"a cavity", minus, plate, sphere({2, 1.5, 1}, 0.5), 24 - ball, 1, 1, 7},
        {"beside a cavity", minus, hollow, drill(1, -1, 0.25), 24 - ball - PI / 8, 1, 1, 8},
        {"through a cavity", minus, hollow, drill(2, -1, 0.3), 24 - PI * 0.18 - 4 * PI / 3 * std::pow(0.25 - 0.09, 1.5),
         1, 0, 9},
        {"union of touching boxes", plus, plate, box({4, 0, 0}, {1, 3, 2}), 30, 1, 0, 6},
        {"union of a box and a rod", plus, plate, drill(2, 1, 0.5), 24 + PI, 1, 0, 8},
        {"a pin in its hole", plus, tube({0, 0, 0}, {0, 0, 2}, 1, 0.5), cylinder({0, 0, 0}, {0, 0, 2}, 0.5), 2 * PI, 1,
         0, 3},
        {"common to two boxes", both, plate, box({3, 2, 1}, {5, 5, 5}), 1, 1, 0, 6},
        {"an eighth of a ball", both, sphere({0, 0, 0}, 1), box({0, 0, 0}, {2, 2, 2}), PI / 6, 1, 0, 4, 1, false},
        {"most of a ball", minus, sphere({0, 0, 0}, 1), box({0, 0, 0}, {2, 2, 2}), PI * 7 / 6, 1, 0, 4, 1, false},
        {"a pierced ball", minus, sphere({0, 0, 0}, 1), cylinder({0, -2, 0}, {0, 4, 0}, 0.6),
         4 * PI / 3 * std::pow(0.64, 1.5), 1, 0, 2, 1, false},
        {"a ball less a ball", minus, sphere({4, 2, 4}, 1.5), sphere({2, 2, 2}, 2.5),
         4.5 * PI - PI * std::pow(4 - d, 2) * (8 + 8 * d - 3) / (12 * d), 1, 0, 3, 1, false},
        {"half a ring", minus, torus({0, 0, 0}, 3, 1), box({-9, 0, -9}, {18, 9, 18}), 3 * PI * PI, 1, 0, 3},
        {"a shortened cone", minus, round({0, 0, 0}, {0, 0, 2}, 2, 1), box({-9, -9, 1}, {18, 18, 9}),
         PI / 3 * (4 + 3 + 2.25), 1, 0, 3},
        {"away from it", minus, plate, away, 24, 1, 0, 6},
        {"union of solids apart", plus, plate, away, 25, 2, 0, 12},
        {"common to solids apart", both, plate, away, 0, 0, 0, 0},
        {"nothing left", minus, plate, box({-1, -1, -1}, {9, 9, 9}), 0, 0, 0, 0},
        {"half of a spline face", minus, pillow({4, 4, 2}, 1), box({2, -1, -1}, {9, 9, 9}), 18, 1, 0, 6},
        {"a hole, mirrored", minus, mirrored(hollow), mirrored(drill(1, -1, 0.5)), 24 - ball - PI / 2, 1, 1, 8},
        {"a hole, far away", minus, moved(plate, {4.0e5, 3.0e6, 70.3}), moved(drill(2, -1, 0.5), {4.0e5, 3.0e6, 70.3}),
         24 - PI / 2, 1, 0, 7},
        {"a hole, small", minus, box({0, 0, 0}, {1e-3, 1e-3, 1e-3}), cylinder({5e-4, 5e-4, -1e-3}, {0, 0, 3e-3}, 2e-4),
         1e-9 * (1 - PI * 0.04), 1, 0, 7, 1e-3},
        {"a hole, large", minus, box({0, 0, 0}, {1e5, 1e5, 1e5}), cylinder({5e4, 5e4, -1e4}, {0, 0, 3e5}, 2e4),
         1e15 * (1 - PI * 0.04), 1, 0, 7, 1e5},
    };
    // Two solids as one operand, and a side without a seam: two circles only.
    Solid rods = drill(1, -1, 0.5);
    rods.pieces.push_back(drill(3, -1, 0.5).pieces[0]);
    c.push_back({"two holes at once", minus, plate, rods, 24 - PI, 1, 0, 8});
    Solid plain = drill(2, -1, 0.5);
    std::vector<OrientedEdgeN> &side = plain.pieces[0].outer[0]->bounds[0].loop->edges;
    const FaceBoundN top = bound({side[2]});
    side = {side[0]};
    plain.pieces[0].outer[0]->bounds.push_back(top);
    c.push_back({"a side without a seam", minus, plate, plain, 24 - PI / 2, 1, 0, 7});
    return c;
}

static CutOptions options(double size = 1) {
    CutOptions o;
    o.tolerance = 1e-6 * size;
    o.mesh.max_angle = 0.2;
    return o;
}

// Loops that close and turn round their face, and every edge used twice, once each way.
static void check_shells(const Solid &s, double tolerance) {
    std::map<int, std::vector<const OrientedEdgeN *>> uses;
    bool closed = true;
    for_each_face(s, [&](const auto &f) {
        for (const FaceBoundN &b : f->bounds) {
            const auto &edges = b.loop->edges;
            for (size_t i = 0; i < edges.size(); ++i) {
                closed = closed && (edges[i].end - edges[(i + 1) % edges.size()].start).norm() <= tolerance;
                uses[edges[i].edge_id].push_back(&edges[i]);
            }
        }
    });
    check(closed, "a loop isn't closed");
    for (const auto &[id, u] : uses)
        if (id < 0 || u.size() != 2 || (u[0]->start - u[1]->end).norm() > tolerance ||
            (u[0]->end - u[1]->start).norm() > tolerance || u[0]->orientation == u[1]->orientation)
            return check(false, "edge " + std::to_string(id) + " isn't used once each way");
    check(open_edges(s) == 0, "open edges");
}

static void check_mesh(const TessMesh &m) {
    std::map<std::pair<std::array<float, 3>, std::array<float, 3>>, int> uses;
    const auto at = [&](size_t i) {
        const float *p = &m.positions[3 * size_t(m.indices[i])];
        return std::array<float, 3>{p[0], p[1], p[2]};
    };
    for (size_t t = 0; t < m.indices.size(); t += 3)
        for (size_t k = 0; k < 3; ++k) {
            ++uses[{at(t + k), at(t + (k + 1) % 3)}];
            --uses[{at(t + (k + 1) % 3), at(t + k)}];
        }
    check(std::all_of(uses.begin(), uses.end(), [](const auto &u) { return u.second == 0; }), "the mesh is open");
}

// All cases with `k`; `reason` is why its results are meshes, None for an exact kernel.
static void run_cases(const char *adapter, const Kernel *k, Code reason) {
    for (const Case &c : cases()) {
        g_test = std::string(adapter) + ", " + c.name;
        const CutOptions o = options(c.size);
        const CutResult r = cut(k, c.op, c.a, c.b, o);
        check(r.not_exact.code == reason, "reason: " + r.not_exact.detail);
        check(r.way == (reason == Code::None ? Way::Exact : Way::Mesh), "way; failure: " + r.failure.detail);
        check(r.nothing_left == (c.volume == 0), "nothing left or not");
        near(r.volume, c.volume, reason == Code::None ? 1e-6 : 2e-2, "volume");
        if (r.way == Way::Mesh) {
            check(r.solid.pieces.empty() && !r.not_exact.detail.empty(), "a mesh and a reason only");
            check_mesh(r.mesh);
        }
        if (r.way != Way::Exact || c.volume == 0)
            continue;
        check(r.mesh.indices.empty(), "a solid only");
        size_t cavities = 0, faces = 0;
        for (const Piece &p : r.solid.pieces)
            cavities += p.cavities.size();
        for_each_face(r.solid, [&](const auto &) { ++faces; });
        near(double(r.solid.pieces.size()), double(c.pieces), 0, "pieces");
        near(double(cavities), double(c.cavities), 0, "cavities");
        near(double(faces), double(c.faces), 0, "faces");
        check_shells(r.solid, 10 * o.tolerance);
        // The solid given back is what was measured: taken in again, and meshed without the kernel.
        const auto again = k->take_in(r.solid, 10 * o.tolerance);
        check(bool(again), again ? "" : "taken in again: " + again.error().detail);
        if (again)
            near(*k->volume(*again), c.volume, 1e-6, "volume taken in again");
        const Solid nowhere = moved(box({0, 0, 0}, {c.size, c.size, c.size}), Vec3{-9e6, 0, 0} * c.size);
        if (c.meshes)
            near(cut(nullptr, Op::Difference, r.solid, nowhere, o).volume, c.volume, 2e-2, "volume meshed");
    }
}

// Stand-ins. Every solid has the volume 1.
struct Lacks : Kernel {
    const char *name() const override {
        return "stand-in";
    }
};
struct StandIn : Lacks {
    Outcome<Shape> do_take_in(const Solid &s, double) const override {
        return wrap(s);
    }
    Outcome<Solid> do_give_back(const Shape &s) const override {
        return open<Solid>(s);
    }
    Outcome<double> do_volume(const Shape &s) const override {
        return open<Solid>(s).pieces.empty() ? 0.0 : 1.0;
    }
};
struct Wrong : StandIn { // whatever is asked for is the first operand
    Outcome<std::vector<Shape>> do_boolean(const Shape &a, const Shape &, const std::vector<Op> &ops,
                                           double) const override {
        return std::vector<Shape>(ops.size(), a);
    }
};
struct Boxes : StandIn { // measures boxes
    Outcome<double> do_volume(const Shape &s) const override {
        double v = 0;
        for (const Piece &p : open<Solid>(s).pieces) {
            const Vec3 d = p.outer[2]->bounds[0].loop->edges[0].start - p.outer[0]->bounds[0].loop->edges[0].start;
            v +=
                d.x * d.y * (p.outer[0]->bounds[0].loop->edges[1].end.z - p.outer[0]->bounds[0].loop->edges[1].start.z);
        }
        return v;
    }
};
struct Overlooks : Boxes { // finds nothing in common
    Outcome<std::vector<Shape>> do_boolean(const Shape &a, const Shape &, const std::vector<Op> &ops,
                                           double) const override {
        std::vector<Shape> out;
        for (const Op op : ops)
            out.push_back(op == Op::Intersection ? wrap(Solid{}) : a);
        return out;
    }
};
struct OverlooksOne : Boxes { // of two boxes at the ends of box({0, 0, 0}, {4, 3, 2}), the one at x = 3
    Outcome<std::vector<Shape>> do_boolean(const Shape &, const Shape &, const std::vector<Op> &,
                                           double) const override {
        return std::vector<Shape>{wrap(box({1, 0, 0}, {3, 3, 2})), wrap(box({0, 0, 0}, {1, 3, 2}))};
    }
};
struct Throws : StandIn {
    Outcome<std::vector<Shape>> do_boolean(const Shape &, const Shape &, const std::vector<Op> &,
                                           double) const override {
        throw std::runtime_error("no luck");
    }
};
struct ThrowsAnything : StandIn {
    Outcome<Shape> do_take_in(const Solid &, double) const override {
        throw 1;
    }
};

static void overlooked() {
    g_test = "nothing in common found";
    const Overlooks k;
    const Solid a = box({0, 0, 0}, {4, 3, 2});
    for (const Op op : {Op::Difference, Op::Intersection}) {
        const CutResult r = cut(&k, op, a, box({2, 0, 0}, {4, 3, 2}), options());
        check(r.way == Way::Mesh && r.not_exact.code == Code::CheckFailed, "believed though the solids overlap");
        near(r.volume, 12, 1e-4, "volume");
    }
    Solid ends = box({-1, -1, -1}, {2, 5, 4});
    ends.pieces.push_back(box({3, -1, -1}, {2, 5, 4}).pieces[0]);
    const CutResult one = cut(std::make_unique<OverlooksOne>().get(), Op::Difference, a, ends, options());
    check(one.way == Way::Mesh && one.not_exact.detail.find("in common") != std::string::npos, one.not_exact.detail);
    near(one.volume, 12, 1e-4, "volume");
    // A cylinder that meets a ball and a bar. OCCT 8.0.1 finds the bar and not the ball, and its volumes add up.
    ends = sphere({75, 0, 100}, 50);
    ends.pieces.push_back(box({95, 70, 0}, {10, 10, 30}).pieces[0]);
    CutOptions o = options();
    o.tolerance = 1e-4;
    near(cut(Op::Difference, cylinder({100, 75, 25}, {0, 0, 75}, 37.5), ends, o).volume, 327322.5, 6e-3, "volume");
    const CutResult r = cut(&k, Op::Difference, moved(a, {9, 0, 0}), a, options());
    check(r.not_exact.code != Code::CheckFailed || r.not_exact.detail.find("in common") == std::string::npos,
          "refused though the solids are apart");
}

// The edges numbered by their ends, as a kernel's result has them.
static Solid numbered(const Solid &s) {
    Solid out = moved(s, {});
    std::map<std::pair<std::array<double, 3>, std::array<double, 3>>, int> ids;
    for_each_face(out, [&](const auto &f) {
        for (OrientedEdgeN &e : f->bounds[0].loop->edges) {
            const std::array<double, 3> p{e.start.x, e.start.y, e.start.z}, q{e.end.x, e.end.y, e.end.z};
            e.orientation = p < q;
            e.edge_id = ids.emplace(std::minmax(p, q), int(ids.size())).first->second;
        }
    });
    return out;
}
struct Halves : Boxes { // everything has half its volume, so it adds up; for box({0, 0, 0}, {4, 3, 2}) and its end
    Outcome<double> do_volume(const Shape &s) const override {
        return *Boxes::do_volume(s) / 2;
    }
    Outcome<std::vector<Shape>> do_boolean(const Shape &, const Shape &b, const std::vector<Op> &,
                                           double) const override {
        return std::vector<Shape>{wrap(numbered(box({0, 0, 0}, {3, 3, 2}))), b};
    }
};

static void wrong_volumes() {
    g_test = "a kernel with wrong volumes";
    const CutResult r = cut(std::make_unique<Halves>().get(), Op::Difference, box({0, 0, 0}, {4, 3, 2}),
                            box({3, 0, 0}, {1, 3, 2}), options());
    check(r.way == Way::Mesh && r.not_exact.code == Code::CheckFailed, "believed; " + r.not_exact.detail);
    near(r.volume, 18, 1e-4, "volume");
}

// Solids with coarse meshes that are far off their volume: no reason to refuse the exact result.
static void thin_shells(const Kernel &k) {
    g_test = "thin shells";
    CutOptions o = options();
    o.mesh.max_angle = 0.35;
    const Solid slab = box({-2, -2, 0.5}, {4, 4, 9});
    for (const double wall : {0.1, 0.01, 0.001}) {
        const double inner = 1 - wall;
        CutResult r = cut(&k, Op::Difference, tube({0, 0, 0}, {0, 0, 2}, 1, inner), slab, o);
        check(r.way == Way::Exact, r.not_exact.detail);
        near(r.volume, PI * 0.5 * (1 - inner * inner), 1e-6, "volume of a tube");
        r = cut(&k, Op::Difference, with_round_cavity(sphere({0, 0, 0}, 1), {0, 0, 0}, inner),
                box({5, 5, 5}, {1, 1, 1}), o);
        check(r.way == Way::Exact, r.not_exact.detail);
        near(r.volume, 4 * PI / 3 * (1 - std::pow(inner, 3)), 1e-6, "volume of a hollow ball");
    }
}

// Solids by mesh, so far from each other or so small that single precision can't hold both in one place.
static void far_apart() {
    g_test = "far apart";
    const Solid a = box({0, 0, 0}, {1, 1, 1});
    for (const double at : {3.0, 1e5, 1e6, 2e7})
        for (const bool small : {false, true}) {
            const double d = small ? 0.3 : 1, v = d * d * d;
            const Solid b = box({at, 0.1, 0.1}, {d, d, d});
            const std::string where = " at " + std::to_string(at);
            CutResult r = cut(nullptr, Op::Difference, a, b, options());
            check(r.way == Way::Mesh && !r.nothing_left, "difference" + where + ": " + r.failure.detail);
            near(r.volume, 1, 1e-6, "difference");
            check_mesh(r.mesh);
            r = cut(nullptr, Op::Difference, b, a, options());
            check(r.way == Way::Mesh, "the other difference" + where + ": " + r.failure.detail);
            near(r.volume, v, 1e-6, "the other difference");
            r = cut(nullptr, Op::Intersection, a, b, options());
            check(r.way == Way::Mesh && r.nothing_left, "intersection" + where + ": " + r.failure.detail);
            r = cut(nullptr, Op::Union, a, b, options());
            if (at < 10)
                check(r.way == Way::Mesh, "union" + where + ": " + r.failure.detail);
            else
                check(r.way == Way::None && r.failure.code == Code::Failed &&
                          r.failure.detail.find("too far apart") != std::string::npos,
                      "union" + where + ": " + r.failure.detail + ", volume " + std::to_string(r.volume));
            if (r.way == Way::Mesh)
                near(r.volume, 1 + v, 1e-4, "union");
        }
    // A small one at the far end of a large one meets it.
    const CutResult r =
        cut(nullptr, Op::Difference, box({0, 0, 0}, {1e3, 1, 1}), box({1e3 - 0.3, 0.3, 0.3}, {1, 0.3, 0.3}), options());
    check(r.way == Way::Mesh, r.failure.detail);
    near(r.volume, 1e3 - 0.027, 1e-6, "a small cut far out");
}

// Without a tolerance a millionth of the first solid's size is taken.
static void default_tolerance(const Kernel *k) {
    g_test = "no tolerance given";
    for (const double size : {1e-3, 1.0, 1e5}) {
        const Solid block = box({0, 0, 0}, {size, size, size});
        const auto rest = [&](double gap) { // of the block, less one that leaves `gap` of it on one side
            return cut(k, Op::Difference, block, box({gap * size, -size, -size}, {2 * size, 3 * size, 3 * size}), {});
        };
        const CutResult r = rest(0.25);
        check(r.way == (k ? Way::Exact : Way::Mesh), r.not_exact.detail);
        near(r.volume, 0.25 * size * size * size, 1e-6, "volume");
        if (k)
            near(rest(1e-3).volume, 1e-3 * size * size * size, 1e-2, "a thin rest is kept");
    }
}

static void bad_input(const Kernel *k) {
    g_test = "bad input";
    const Solid good = box({0, 0, 0}, {1, 1, 1});
    const auto refused = [&](const Solid &a, const CutOptions &o, Code code, const char *what) {
        for (const CutResult &r : {cut(k, Op::Difference, a, good, o), cut(k, Op::Union, good, a, o)}) {
            check(r.way == Way::None && r.failure.code != Code::None && !r.nothing_left, what);
            check(!k || r.not_exact.code == code, std::string(what) + ": " + r.not_exact.detail);
        }
    };
    for (const double t : {-1e-6, std::nan(""), std::numeric_limits<double>::infinity()}) {
        CutOptions o = options();
        o.tolerance = t;
        refused(good, o, Code::BadInput, "a tolerance that is no length");
    }
    refused(Solid{}, options(), Code::BadInput, "no piece");
    refused(one({}), options(), Code::BadInput, "no face");
    Solid s = good;
    s.pieces[0].outer.pop_back();
    refused(s, options(), Code::BadInput, "a face missing");
    s = moved(good, {});
    for (auto &f : s.pieces[0].outer) {
        f->same_sense = false;
        f->bounds[0].orientation = false;
    }
    refused(s, options(), Code::BadInput, "inside out");
    s = moved(good, {});
    s.pieces[0].outer[0]->bounds[0].loop = nullptr;
    refused(s, options(), Code::BadInput, "an unread boundary");
    s = moved(good, {});
    s.pieces[0].outer[0]->surface = nullptr;
    refused(s, options(), Code::BadInput, "no surface");
    if (k) {
        const auto in = k->take_in(s, 1e-6);
        check(!in && in.error().code == Code::BadInput, "taken in without a surface");
    }
}

// Plane faces whose loops go round the wrong way: the shell stays closed, and its volume positive.
static void turned_planes(const Kernel *k) {
    g_test = "turned planes";
    const auto same_plane = [](const FaceSurfaceN &f) { return std::dynamic_pointer_cast<PlaneSurface>(f.surface); };
    const auto turn_plane =
        [&](FaceSurfaceN &f) { // the surface alone, as a file has it whose axis points the other way
            auto plane = std::make_shared<PlaneSurface>(*same_plane(f));
            plane->f.z = plane->f.z * -1.0;
            plane->f.y = plane->f.y * -1.0;
            f.surface = plane;
        };
    // Between two half circles and two lines; the same with elliptic ends; and as a spline all round.
    const auto slot = [](double rx) {
        const Vec3 h{0, 0, 1};
        std::vector<OrientedEdgeN> top;
        const auto end = [&](double x, double from) {
            const Frame f = Frame::from_axis_ref({x, 0, 1}, h, {1, 0, 0});
            std::shared_ptr<Curve> c = std::make_shared<EllipseCurve>(f, rx, 1.0);
            if (rx == 1)
                c = std::make_shared<CircleCurve>(f, 1.0);
            top.push_back(edge({x, from, 1}, {x, -from, 1}, c));
        };
        end(3, -1);
        top.push_back(edge({3, 1, 1}, {0, 1, 1}));
        end(0, 1);
        top.push_back(edge({0, -1, 1}, {3, -1, 1}));
        return Shell{face(std::make_shared<PlaneSurface>(Frame::from_axis_ref({0, 0, 1}, h, {1, 0, 0})), {bound(top)})};
    };
    const std::vector<Vec3> ring = {{1, 0, 0}, {1, 1, 0}, {-1, 1, 0}, {-1, -1, 0}, {1, -1, 0}, {1, 0, 0}};
    const auto around = std::make_shared<BSplineCurve>(1, ring, std::vector<double>{0, 1, 2, 3, 4, 5},
                                                       std::vector<int>{2, 1, 1, 1, 1, 2}, std::vector<double>{}, true);
    const Shell spline = {face(std::make_shared<PlaneSurface>(Frame{}), {bound({edge(ring[0], ring[0], around)})})};
    const Shell pipe = tube({1, 2, 3}, {1, 2, 3}, 2, 1.9).pieces[0].outer;
    for (const auto &[what, shell] :
         std::vector<std::pair<std::string, Shell>>{{"a box", box({0, 0, 0}, {4, 3, 2}).pieces[0].outer},
                                                    {"far away", box({1e6, 1e6, 1e6}, {4, 3, 2}).pieces[0].outer},
                                                    {"a cylinder", cylinder({1, 2, 3}, {1, 2, 3}, 1).pieces[0].outer},
                                                    {"a pipe", pipe},
                                                    {"half circles", slot(1)},
                                                    {"half ellipses", slot(2)},
                                                    {"a closed spline", spline}}) {
        check(!turned_plane(shell), what + ": found though right");
        for (const auto &one : shell) {
            if (!same_plane(*one))
                continue;
            FaceSurfaceN f = *one;
            f.same_sense = false; // the face and its plane look different ways
            turn_plane(f);
            check(!turned_plane({std::make_shared<FaceSurfaceN>(f)}), what + ": found though its sense is turned too");
            f.same_sense = true;
            check(turned_plane({std::make_shared<FaceSurfaceN>(f)}), what + ": a turned normal overlooked");
            f = *one;
            f.bounds.back().orientation = !f.bounds.back().orientation;
            check(turned_plane({std::make_shared<FaceSurfaceN>(f)}), what + ": a turned loop overlooked");
            std::reverse(f.bounds.begin(), f.bounds.end());
            check(turned_plane({std::make_shared<FaceSurfaceN>(f)}), what + ": overlooked with the outer loop last");
        }
    }
    const Vec3 a{0, 0, 0}, b{1, 0, 0};
    check(!turned_plane({face(std::make_shared<PlaneSurface>(Frame{}), {bound({edge(a, b), edge(b, a)})})}),
          "a loop without an area");
    Solid s = moved(box({0, 0, 0}, {4, 3, 2}), {});
    turn_plane(*s.pieces[0].outer[2]);
    check(turned_plane(s.pieces[0].outer) == s.pieces[0].outer[2].get(), "another face named");
    if (k) {
        const auto in = k->take_in(s, 1e-6); // it can still be measured, but not cut
        const auto volume = in ? k->volume(*in) : Outcome<double>(in.error());
        check(volume && std::abs(*volume - 24) < 1e-9, "not measured");
        const CutResult r = cut(k, Op::Difference, s, box({-1, -1, -1}, {2, 2, 2}), {});
        check(r.way != Way::Exact, "an exact cut of it");
    }
}

// A face of a solid with flat sides: its loops' corners, the outer loop first, each round the outward normal.
struct Flat {
    std::vector<std::vector<Vec3>> loops;
    Vec3 normal;
};

// An L of the height 2 and the area 12 with a square hole of the area 1 through it, off the axes: a volume of 22.
static std::vector<Flat> bracket() {
    const Frame at = Frame::from_axis_ref({3, -2, 5}, {1, 2, 3}, {1, 0, 0});
    const std::vector<Vec3> outer = {{0, 0, 0}, {5, 0, 0}, {5, 2, 0}, {2, 2, 0}, {2, 3, 0}, {0, 3, 0}};
    const std::vector<Vec3> hole = {{0.5, 1, 0}, {0.5, 2, 0}, {1.5, 2, 0}, {1.5, 1, 0}}; // clockwise
    const auto world = [&](const Vec3 &p, double z) { return at.to_world(p.x, p.y, z); };
    Flat top{{{}, {}}, at.z}, bottom{{{}, {}}, at.z * -1.0};
    std::vector<Flat> faces;
    for (const int l : {0, 1}) {
        const std::vector<Vec3> &p = l ? hole : outer;
        for (size_t i = 0; i < p.size(); ++i) {
            const Vec3 &q = p[(i + 1) % p.size()], out = Vec3{q.y - p[i].y, p[i].x - q.x, 0}.normalized();
            faces.push_back({{{world(p[i], 0), world(q, 0), world(q, 2), world(p[i], 2)}}, world(out, 0) - at.o});
            top.loops[l].push_back(world(p[i], 2));
            bottom.loops[l].insert(bottom.loops[l].begin(), world(p[i], 0));
        }
    }
    faces.push_back(top);
    faces.push_back(bottom);
    return faces;
}

// The text of a file with one solid, its loops stored as polygons. `turned(i)`: loop i is stored the other way round,
// with the orientation false. In STEP, every second plane points into the material.
template <class F> static std::string file_with(const std::vector<Flat> &solid, bool ifc, F turned) {
    std::string text = "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n";
    int id = 20, loops = 0;
    const auto add = [&](const std::string &record) {
        text += "#" + std::to_string(++id) + "=" + record + ";\n";
        return "#" + std::to_string(id);
    };
    const auto triple = [&](const char *step_type, const char *ifc_type, const Vec3 &p) {
        char xyz[100];
        std::snprintf(xyz, sizeof xyz, "(%.15f,%.15f,%.15f)", p.x, p.y, p.z);
        return add(ifc ? std::string(ifc_type) + "(" + xyz + ")" : std::string(step_type) + "(''," + xyz + ")");
    };
    const auto list = [](const std::vector<std::string> &ids) {
        std::string l;
        for (const std::string &i : ids)
            l += (l.empty() ? "(" : ",") + i;
        return l + ")";
    };
    std::vector<std::string> faces;
    for (const Flat &f : solid) {
        std::vector<std::string> bounds;
        for (const std::vector<Vec3> &loop : f.loops) {
            std::vector<std::string> corners;
            for (const Vec3 &p : loop)
                corners.push_back(triple("CARTESIAN_POINT", "IFCCARTESIANPOINT", p));
            const bool turn = turned(loops++);
            if (turn)
                std::reverse(corners.begin(), corners.end());
            const std::string poly = add((ifc ? "IFCPOLYLOOP(" : "POLY_LOOP('',") + list(corners) + ")");
            const std::string kind = bounds.empty() ? (ifc ? "IFCFACEOUTERBOUND(" : "FACE_OUTER_BOUND('',")
                                                    : (ifc ? "IFCFACEBOUND(" : "FACE_BOUND('',");
            bounds.push_back(add(kind + poly + (turn ? ",.F.)" : ",.T.)")));
        }
        if (ifc) {
            faces.push_back(add("IFCFACE(" + list(bounds) + ")"));
            continue;
        }
        const bool inwards = faces.size() % 2;
        const std::string o = triple("CARTESIAN_POINT", "", f.loops[0][0]),
                          z = triple("DIRECTION", "", inwards ? f.normal * -1.0 : f.normal),
                          x = triple("DIRECTION", "", (f.loops[0][1] - f.loops[0][0]).normalized());
        const std::string plane = add("PLANE(''," + add("AXIS2_PLACEMENT_3D(''," + o + "," + z + "," + x + ")") + ")");
        faces.push_back(add("ADVANCED_FACE(''," + list(bounds) + "," + plane + (inwards ? ",.F.)" : ",.T.)")));
    }
    const std::string shell = add((ifc ? "IFCCLOSEDSHELL(" : "CLOSED_SHELL('',") + list(faces) + ")");
    if (ifc)
        text += "#1=IFCBUILDINGELEMENTPROXY('0Pr0000000000000000001',$,'',$,$,$,#2,$,$);\n"
                "#2=IFCPRODUCTDEFINITIONSHAPE($,$,(#3));\n"
                "#3=IFCSHAPEREPRESENTATION($,'Body','Brep',(#4));\n#4=IFCFACETEDBREP(" +
                shell + ");\n";
    else
        text += "#1=MANIFOLD_SOLID_BREP(''," + shell + ");\n";
    return text + "ENDSEC;\nEND-ISO-10303-21;\n";
}

// Faces as the file readers give them: the plane of a flat face lies on the side its loops say, however they are
// stored.
static void read_from_files(const Kernel *k) {
    const std::vector<Flat> faces = bracket();
    for (const bool ifc : {true, false})
        for (const int turned : {0, 1, 2}) {
            g_test = std::string("flat faces from ") + (ifc ? "IFC" : "STEP") + ", their loops " +
                     (turned == 0   ? "as they are"
                      : turned == 1 ? "turned"
                                    : "turned here and there");
            const std::string text =
                file_with(faces, ifc, [&](int i) { return turned == 2 ? i % 3 == 0 : turned == 1; });
            const adacpp::step::StreamIndex index{std::string_view(text)};
            const NgeomRoot root = ifc ? adacpp::ifc_read::IfcResolver(index).resolve_product(1)
                                       : adacpp::step::Resolver(index).resolve_root(1);
            check(root.faces.size() == faces.size(), std::to_string(root.faces.size()) + " faces read");
            if (root.faces.size() != faces.size())
                continue;
            for (size_t i = 0; i < faces.size(); ++i) {
                const auto *plane = dynamic_cast<const PlaneSurface *>(root.faces[i]->surface.get());
                check(plane && plane->f.z.dot(faces[i].normal) * (root.faces[i]->same_sense ? 1 : -1) > 1 - 1e-9,
                      "the normal of face " + std::to_string(i));
            }
            // A slot across the long arm of the L, 1 wide and 1 deep.
            const Frame at = Frame::from_axis_ref({3, -2, 5}, {1, 2, 3}, {1, 0, 0});
            const auto world = [&](double x, double y) { return at.to_world(x, y, 1); };
            const Solid slot = prism({world(3, -1), world(4, -1), world(4, 4), world(3, 4)}, at.z * 2);
            const CutResult r = cut(k, Op::Difference, one(root.faces), slot, options());
            check(r.way == (k ? Way::Exact : Way::Mesh), r.not_exact.detail + "; " + r.failure.detail);
            near(r.volume, 20, k ? 1e-9 : 1e-5, "volume");
        }
}

// What the exact kernel can't take is named, and cut by mesh.
static void unsupported(const Kernel &k) {
    g_test = "unsupported";
    Solid s = moved(box({0, 0, 0}, {1, 1, 1}), {});
    s.pieces[0].outer[0]->surface =
        std::make_shared<LinearExtrusionSurface>(std::make_shared<LineCurve>(Vec3{}, Vec3{1, 0, 0}), Vec3{0, 0, 1}, 1);
    CutResult r = cut(&k, Op::Difference, s, box({0.5, -1, -1}, {3, 3, 3}), options());
    check(r.not_exact.code == Code::Unsupported && r.not_exact.detail == "surface: linear extrusion",
          r.not_exact.detail);
    check(r.way == Way::Mesh, r.failure.detail);
    near(r.volume, 0.5, 1e-3, "volume");
}

// Taken in with the volume it has, and given back closed.
static void taken(const Kernel &k, const Solid &s, double volume, const char *what, double tolerance = 1e-6) {
    const auto in = k.take_in(s, tolerance);
    check(bool(in), std::string(what) + (in ? "" : ": " + in.error().detail));
    if (!in)
        return;
    near(*k.volume(*in), volume, 1e-4, what);
    const auto back = k.give_back(*in);
    check(back && open_edges(*back) == 0, std::string(what) + ": not given back closed");
}

// Faces that are a part of a whole sphere or torus, with their edges made by another face first.
static void parts_of_closed_surfaces(const Kernel &k) {
    g_test = "parts of closed surfaces";
    const auto circle = [](const Vec3 &o, const Vec3 &axis, double r, bool along) {
        const Frame f = Frame::from_axis_ref(o, axis, {1, 0.1, 0.2});
        const Vec3 p = f.to_world(r, 0, 0);
        return bound({edge(p, p, std::make_shared<CircleCurve>(f, r), along)});
    };
    const auto disc = [&](const Vec3 &o, const Vec3 &normal, double r, const Vec3 &axis, bool along) {
        return face(std::make_shared<PlaneSurface>(Frame::from_axis_ref(o, normal, {1, 0.1, 0.2})),
                    {circle(o, axis, r, along)});
    };
    const Vec3 up{0, 0, 1}, down{0, 0, -1};
    const auto ball = std::make_shared<SphereSurface>(Frame::from_axis_ref({0, 0, 0}, up, {1, 0, 0}), 1);
    // The half above z = 0: its circle goes round `up` on the dome, the other way on the cap.
    taken(k, one({disc({}, down, 1, up, false), face(ball, {circle({}, up, 1, true)})}), 2 * PI / 3, "half a ball");
    Solid s = box({-2, -2, -2}, {4, 4, 4});
    s.pieces[0].cavities.push_back({disc({}, up, 1, up, true), face(ball, {circle({}, up, 1, false)}, false)});
    taken(k, s, 64 - 2 * PI / 3, "half a ball as a cavity");
    // A third of a ring, from the angle 0 to 120 degrees.
    const Vec3 end{-0.5, std::sqrt(0.75), 0}, t0{0, 1, 0}, t1{-std::sqrt(0.75), -0.5, 0};
    const auto ring = std::make_shared<TorusSurface>(Frame::from_axis_ref({0, 0, 0}, up, {1, 0, 0}), 3, 1);
    taken(k,
          one({disc({3, 0, 0}, t0 * -1.0, 1, t0, false), disc(end * 3, t1, 1, t1, true),
               face(ring, {circle({3, 0, 0}, t0, 1, true), circle(end * 3, t1, 1, false)})}),
          2 * PI * PI, "a third of a ring");
    // A bend in two halves. Its torus has a seam where they often meet: on the outside, at 0.
    for (const double tolerance : {1e-6, 1e-4})
        for (const double turn : {0.3, PI / 2, 5.0})
            for (const double u : {0.0, 0.789, 3.0})
                for (const double v : {0.0, 0.5, PI / 2, PI, 4.0})
                    taken(k, bend(3, 1, u, turn, v), 3 * PI * turn, "a bend in two halves", tolerance);
}

// Round faces with and without a seam, in parts, seen from inside, to a tip: each valid as it is taken in, and with the
// volume that it has.
static void round_faces(const Kernel &k) {
    g_test = "round faces";
    const auto valid = [&](const Solid &s, double volume, const char *what) {
        taken(k, s, volume, what);
        const auto in = k.take_in(s, 1e-6);
        if (!in)
            return;
        const auto f = k.finish(*in);
        check(f && f->doubt.empty(), std::string(what) + ": not valid");
    };
    for (const Vec3 &axis : {Vec3{0, 0, 2}, Vec3{0, 0, -2}, Vec3{0.5, -1, 1.2}})
        for (const double top : {0.7, 0.4}) {
            const Vec3 o{1, 2, 3};
            const double h = axis.norm(), all = PI * h * (0.7 * 0.7 + 0.7 * top + top * top) / 3;
            const Solid with = round(o, axis, 0.7, top);
            valid(with, all, "with a seam");
            // The side as two circles, without a seam.
            const Solid two = moved(with, {});
            const Shell &f = two.pieces[0].outer;
            const auto &e = f[0]->bounds[0].loop->edges;
            f[0]->bounds = {bound({e[0]}), bound({e[2]})};
            valid(two, all, "two circles");
            const Solid ring = tube(o, axis, 0.9, 0.7);
            valid(ring, PI * h * (0.81 - 0.49), "a ring");
            // In parts: by a plane through the axis, and by one across it.
            for (const bool whole : {true, false}) {
                CutOptions half;
                const Vec3 side = Frame::from_axis_ref(o, axis, {0.3, 1, 0}).x;
                const Vec3 across = axis.cross(side) * (1 / h);
                const Vec3 q = o - axis - across * 5;
                const Solid tool = prism({q, q + side * 5, q + side * 5 + across * 10, q + across * 10}, axis * 3);
                const CutResult r = cut(&k, Op::Difference, whole ? with : ring, tool, half);
                check(r.way == CutResult::Way::Exact, "in halves: " + r.not_exact.detail);
                if (r.way == CutResult::Way::Exact)
                    valid(r.solid, (whole ? all : PI * h * (0.81 - 0.49)) / 2, "a half");
            }
        }
}

static void without_a_boundary(const Kernel &k) {
    g_test = "a face without a boundary";
    Solid s = box({0, 0, 0}, {1, 1, 1});
    s.pieces[0].outer.push_back(face(std::make_shared<PlaneSurface>(Frame{}), {bound({})}));
    const auto in = k.take_in(s, 1e-6);
    check(!in && in.error().code == Code::BadInput && in.error().detail == "a face without a boundary",
          in ? "taken in" : in.error().detail);
    // But a bound beside others may be a point: a cone's apex, or less than the tolerance.
    s = round({0, 0, 0}, {0, 0, 3}, 1, 0.5);
    const Vec3 apex{0, 0, 6};
    s.pieces[0].outer.pop_back();
    s.pieces[0].outer.pop_back();
    auto &side = s.pieces[0].outer[0]->bounds;
    const OrientedEdgeN rim = side[0].loop->edges[0];
    side = {bound({rim}), bound({edge(apex, apex)})};
    s.pieces[0].outer.push_back(
        face(std::make_shared<PlaneSurface>(Frame::from_axis_ref({0, 0, 0}, {0, 0, -1}, {1, 0, 0})),
             {bound({edge(rim.start, rim.start, rim.geometry, false)})}));
    taken(k, s, 2 * PI, "a cone with its apex as a bound");
    s = box({0, 0, 0}, {1, 1, 1});
    const double d = 1e-8;
    s.pieces[0].outer[4]->bounds.push_back(polygon({{0.5, 0.5, 1}, {0.5, 0.5 + d, 1}, {0.5 + d, 0.5, 1}}));
    taken(k, s, 1, "a tiny inner bound");
}

// A closed cubic outline extruded by 1, its edges starting at the parameter `at` and its ends `gap` apart.
static Solid closed_spline(double gap, double at) {
    std::vector<Vec3> low = {{1, 0, 0}, {1, 1, 0}, {-1, 1.5, 0}, {-1.5, -1, 0}, {1, -1, 0}, {1, -gap, 0}}, high = low;
    auto side = std::make_shared<BSplineSurface>();
    side->u_degree = 3;
    side->v_degree = 1;
    side->nu = 6;
    side->nv = 2;
    side->Uu = {0, 0, 0, 0, 1, 2, 3, 3, 3, 3};
    side->Uv = {0, 0, 1, 1};
    side->u_closed = true;
    for (size_t i = 0; i < low.size(); ++i) {
        high[i].z = 1;
        side->ctrl.push_back(low[i]);
        side->ctrl.push_back(high[i]);
    }
    const auto curve = [](const std::vector<Vec3> &p) {
        return std::make_shared<BSplineCurve>(3, p, std::vector<double>{0, 1, 2, 3}, std::vector<int>{4, 1, 1, 4},
                                              std::vector<double>{}, true);
    };
    const auto lo = curve(low), hi = curve(high);
    const Vec3 a = lo->point(at), b = hi->point(at);
    const auto cap = [](const Vec3 &p, double z, const OrientedEdgeN &e) {
        return face(std::make_shared<PlaneSurface>(Frame::from_axis_ref(p, {0, 0, z}, {1, 0, 0})), {bound({e})});
    };
    return one({face(side, {bound({edge(a, a, lo), edge(a, b), edge(b, b, hi, false), edge(b, a)})}),
                cap(b, 1, edge(b, b, hi)), cap(a, -1, edge(a, a, lo, false))});
}

static void closed_splines(const Kernel &k) {
    for (const double gap : {0.0, 1e-8, 2e-7, 1e-5, 9e-5})
        for (const double at : {0.0, 0.5, 1.0, 2.7}) {
            g_test = "a closed spline, its ends " + std::to_string(gap * 1e6) + "e-6 apart, from " + std::to_string(at);
            const auto in = k.take_in(closed_spline(gap, at), 1e-4);
            // Either right or refused. From its own ends on it can't be refused.
            if (in || at == 0)
                taken(k, closed_spline(gap, at), 3.25788, "volume", 1e-4);
            else
                check(in.error().code == Code::Unsupported || in.error().code == Code::BadInput, in.error().detail);
        }
}

static void foreign_shapes(const Kernel &k) {
    g_test = "foreign shapes";
    const StandIn other;
    const Solid s = box({0, 0, 0}, {1, 1, 1});
    const auto mine = k.take_in(s, 1e-6), theirs = other.take_in(s, 1e-6);
    check(k.volume(*theirs).error().code == Code::ForeignShape, "volume");
    check(k.give_back(*theirs).error().code == Code::ForeignShape, "give back");
    check(k.boolean(*mine, *theirs, {Op::Union}, 1e-6).error().code == Code::ForeignShape, "boolean");
    check(other.volume(*mine).error().code == Code::ForeignShape, "the other way round");
}

// The solid's axes given other names, in the same turn: `times` 1 puts x where y was, y where z was and z where x was.
static Vec3 renamed(Vec3 p, int times) {
    for (; times > 0; --times)
        p = {p.z, p.x, p.y};
    return p;
}

// A point within the tolerance of two corners joins the one with the smaller x, and the one made first if they have the
// same x, wherever the solid lies. An hourglass whose waist is 1.6 tolerances wide shows which: its bottom, made last,
// has a point in the middle of the waist instead of one of the two corners, and is closed only if it joins that one.
static void between_two_corners(const Kernel &k, int more) { // `more` corners along one side
    g_test = "between two corners, " + std::to_string(more) + " more";
    const double tolerance = 1e-3, half = 0.8 * tolerance;
    for (int times = 0; times < 3; ++times) // the waist lies along x, y and z
        for (const bool turned : {false, true})
            for (const size_t moved_corner : {2, 5})
                for (int step = 0; step < 24; ++step) {
                    const Vec3 by = Vec3{0.7, 0.9, 1.1} * (step * tolerance);
                    const double side = turned ? -1 : 1; // which of the two corners has the smaller x
                    std::vector<Vec3> p{{-1, -1, 0}, {1, -1, 0}, {half, 0, 0}, {1, 1, 0}, {-1, 1, 0}, {-half, 0, 0}};
                    for (int i = 1; i <= more; ++i)
                        p.push_back(p[5] + (p[0] - p[5]) * (double(i) / (more + 1)));
                    for (Vec3 &q : p)
                        q = renamed({q.x * side, q.y * side, 0}, times) + by;
                    const Vec3 h = renamed({0, 0, 1}, times), middle = (p[2] + p[5]) * 0.5;
                    Solid s = prism(p, h);
                    for (OrientedEdgeN &e : s.pieces[0].outer.back()->bounds[0].loop->edges)
                        for (Vec3 *q : {&e.start, &e.end, &e.e_start, &e.e_end})
                            if ((*q - p[moved_corner]).norm() < 1e-9)
                                *q = middle;
                    const size_t joins = times == 0 && !turned ? 5 : 2; // corner 2 is made before corner 5
                    const auto in = k.take_in(s, tolerance);
                    check(bool(in) == (joins == moved_corner),
                          "axes " + std::to_string(times) + ", turned " + std::to_string(turned) + ", corner " +
                              std::to_string(moved_corner) + ", step " + std::to_string(step) + ": " +
                              (in ? "taken" : in.error().detail));
                }
}

// A prism with a toothed side takes as long to hand over whichever axis it stands on. Its ends have all their corners
// at one x, y or z, and the teeth theirs in rows along another axis: comparing each corner with all others of the same
// x takes 10 times as long where only one or two different x are left.
static void many_corners_in_a_plane(const Kernel &k) {
    g_test = "many corners in a plane";
    std::array<double, 3> best{};
    for (int again = 0; again < 3; ++again)
        for (int times = 0; times < 3; ++times) {
            std::vector<Vec3> p;
            const int n = 4000;
            for (int i = 0; i < n; ++i)
                p.push_back(renamed({0.1 * i, i % 2 * 0.1, 0}, times));
            p.push_back(renamed({0.1 * n, 5, 0}, times));
            p.push_back(renamed({0, 5, 0}, times));
            const Solid s = prism(p, renamed({0, 0, 1}, times));
            const auto start = std::chrono::steady_clock::now();
            const auto in = k.take_in(s, 1e-6);
            const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            check(bool(in), in ? "" : in.error().detail);
            best[times] = again ? std::min(best[times], took) : took;
        }
    const auto [least, most] = std::minmax_element(best.begin(), best.end());
    char text[120];
    std::snprintf(text, sizeof text, "%.3f s along z, %.3f s along x, %.3f s along y", best[0], best[1], best[2]);
    check(*most < 3 * *least, text);
}

int main() {
    const Kernel *exact = exact_kernel();
    run_cases(exact ? exact->name() : "no kernel", exact, exact ? Code::None : Code::NotAvailable);
    run_cases("lacks it", std::make_unique<Lacks>().get(), Code::NotAvailable);
    run_cases("throws", std::make_unique<Throws>().get(), Code::Failed);
    run_cases("throws anything", std::make_unique<ThrowsAnything>().get(), Code::Failed);
    run_cases("wrong", std::make_unique<Wrong>().get(), Code::CheckFailed);
    overlooked();
    wrong_volumes();
    far_apart();
    bad_input(exact);
    turned_planes(exact);
    default_tolerance(exact);
    read_from_files(exact);
    if (exact) {
        unsupported(*exact);
        parts_of_closed_surfaces(*exact);
        round_faces(*exact);
        without_a_boundary(*exact);
        thin_shells(*exact);
        closed_splines(*exact);
        foreign_shapes(*exact);
        between_two_corners(*exact, 0);
        between_two_corners(*exact, 40);
        many_corners_in_a_plane(*exact);
    }
    std::printf("kernel (%s): %s\n", exact ? exact->name() : "none", g_fail ? "FAILED" : "all passed");
    return g_fail != 0;
}
